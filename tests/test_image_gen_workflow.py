"""Exercise configuration, delivery and accounting without external services."""

import asyncio
import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from hollingsbot import prompt_db
from hollingsbot.cogs import image_gen_cog as images
from hollingsbot.cogs.admin import Admin
from hollingsbot.cogs.credits_cog import CreditsCog
from hollingsbot.image_generators.base import ImageGenerationError


@pytest.fixture
def cog(monkeypatch, tmp_path):
    monkeypatch.setattr(prompt_db, "DB_PATH", tmp_path / "bot.db")
    return images.ImageGenCog(Mock(), config={"!": {"api": "replicate", "model": "test"}})


def test_listing_uses_default_price(cog):
    assert "$0.03" in cog._format_model_listing()


@pytest.mark.parametrize(
    "bad", [[], {"daily_free_budget": -1}, {"!": {"api": "replicate"}}, {"default_price_per_image": "free"}]
)
def test_invalid_reload_preserves_all_previous_config(cog, tmp_path, bad):
    original = cog._prefix_map
    cog._cfg_path = tmp_path / "config.json"
    cog._cfg_path.write_text(json.dumps(bad))
    cog._reload_config()
    assert cog._prefix_map is original
    assert cog._default_price == 0.03
    assert cog._daily_free_budget == 0.5
    assert cog._cost_tracker.daily_free_budget == 0.5
    assert cog._cfg_mtime == 0


def test_accounting_cogs_share_database_and_budget(cog):
    bot = Mock()
    bot.get_cog.return_value = cog
    admin, credits = Admin(bot), CreditsCog(bot)
    assert admin._cost_tracker is cog._cost_tracker
    assert credits._cost_tracker is cog._cost_tracker
    assert cog._cost_tracker.db_path == str(prompt_db.DB_PATH)
    cog._cost_tracker.daily_free_budget = 1.25
    assert credits._cost_tracker.daily_free_budget == 1.25


def message(user=1):
    return SimpleNamespace(
        id=123,
        author=SimpleNamespace(id=user),
        guild=None,
        channel=SimpleNamespace(send=AsyncMock()),
        reply=AsyncMock(),
    )


async def test_partial_delivery_counts_only_successes(cog):
    cog._prepare_discord_files = Mock(return_value=[Mock()])
    cog._send_error_message = AsyncMock()
    msg = message()
    delivered = await cog._process_and_send_results(
        msg,
        [("cat", [b"image"]), RuntimeError("failed")],
        ["cat", "dog"],
        cog._prefix_map["!"],
        42,
        False,
        msg,
    )
    assert delivered == 1
    msg.channel.send.assert_awaited_once()


async def test_batch_charges_delivered_variants_without_downloading_edit_images(cog):
    cog._react = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=images.THINKING)
    cog._collect_images_for_editing = AsyncMock()
    cog._execute_generation_tasks = AsyncMock(return_value=[("cat", [b"img"]), ImageGenerationError("incomplete SVG")])
    cog._prepare_discord_files = Mock(return_value=[Mock()])
    cog._send_error_message = AsyncMock()
    msg = message()
    await cog._handle_generation(msg, "<cat,dog>", cog._prefix_map["!"])
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.03)
    msg.channel.send.assert_awaited_once()
    cog._send_error_message.assert_awaited_once()
    cog._collect_images_for_editing.assert_not_awaited()


@pytest.mark.parametrize("reference", [None, b"attached still"])
async def test_gif_command_preserves_frames_and_charges_ten_cents(cog, tmp_path, reference):
    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    cog._reload_config()
    split = cog._split_prompt("gif: a lantern swings")
    assert split is not None
    prompt, spec = split
    assert cog._split_prompt("gif") is None
    msg = message()
    msg.reference = None
    msg.channel.history = Mock(side_effect=AssertionError("GIF prompts must not search unrelated history"))
    cog._gather_attachment_images = AsyncMock(return_value=[reference] if reference else [])
    cog._get_aspect_ratio_for_prompt = AsyncMock(side_effect=AssertionError("GIF uses the configured square ratio"))
    cog._react = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=images.THINKING)

    data = BytesIO()
    Image.new("RGB", (8, 8), "red").save(
        data, format="GIF", save_all=True, append_images=[Image.new("RGB", (8, 8), "blue")], duration=200, loop=0
    )
    result = tmp_path / "animation.gif"
    result.write_bytes(data.getvalue())
    cog._run_task = AsyncMock(return_value=[str(result)])
    sent = []

    async def send(*, files):
        sent.extend((file.filename, file.fp.read()) for file in files)

    msg.channel.send.side_effect = send
    await cog._generate_for_user(msg, prompt, spec)

    call = cog._run_task.await_args
    assert call.args[2] == "openai/gpt-image-2.6-flare"
    assert call.kwargs["output_format"] == "gif"
    assert call.kwargs["image_input"] == ([reference] if reference else None)
    msg.channel.history.assert_not_called()
    msg.channel.send.assert_awaited_once()
    assert len(sent) == 1 and sent[0][0].endswith(".gif")
    assert sent[0][1] == data.getvalue()
    assert not result.exists()
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.10)


async def test_slow_request_does_not_block_same_user_or_other_users(cog):
    cog._react = AsyncMock()
    first_started, release = asyncio.Event(), asyncio.Event()
    entered = []

    async def generate(msg, prompt, spec):
        entered.append(prompt)
        if prompt == "first":
            first_started.set()
            await release.wait()

    cog._generate_for_user = generate
    spec = cog._prefix_map["!"]
    first = asyncio.create_task(cog._handle_generation(message(), "first", spec))
    await first_started.wait()
    second = asyncio.create_task(cog._handle_generation(message(), "second", spec))
    await cog._handle_generation(message(user=2), "other", spec)
    await asyncio.sleep(0)
    assert entered == ["first", "other", "second"]
    release.set()
    await asyncio.gather(first, second)
    assert entered == ["first", "other", "second"]


async def test_cancellation_during_emoji_lookup_stops_image_job(cog):
    started, stopped = asyncio.Event(), asyncio.Event()

    async def generate(*args):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    cog._react = AsyncMock()

    async def emoji(prompt):
        await asyncio.Event().wait()

    cog._get_thematic_emoji = emoji
    cog._execute_generation_tasks = generate
    cog._cost_tracker = Mock()
    cog._cost_tracker.can_afford.return_value = (True, "")
    cog._cost_tracker.reserve_images.return_value = (True, "")
    request = asyncio.create_task(cog._handle_generation(message(), "cat", cog._prefix_map["!"]))
    await started.wait()
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert stopped.is_set()
    cog._cost_tracker.deduct_cost.assert_not_called()
    assert cog._react.await_args.kwargs == {"remove": True}


async def test_acknowledged_variant_is_settled_before_next_send_and_replay_is_ignored(cog):
    cog._react = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=images.THINKING)
    cog._execute_generation_tasks = AsyncMock(return_value=[("cat", [b"one"]), ("dog", [b"two"])])
    cog._prepare_discord_files = Mock(return_value=[Mock()])
    msg = message()
    msg.channel.send.side_effect = [None, asyncio.CancelledError()]
    spec = cog._prefix_map["!"]
    with pytest.raises(asyncio.CancelledError):
        await cog._handle_generation(msg, "<cat,dog>", spec)

    with prompt_db._connect() as conn:
        rows = conn.execute("SELECT id, status FROM prompts ORDER BY id").fetchall()
    assert [status for _, status in rows] == ["delivered", "outcome_unknown"]
    # A duplicate settlement and replay of the same Discord event do no work.
    cog._cost_tracker.deduct_cost(1, 0.03, prompt_id=rows[0][0])
    await cog._handle_generation(msg, "<cat,dog>", spec)
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.03)
    assert cog._cost_tracker.get_history(1)[0]["generation_count"] == 1
    cog._execute_generation_tasks.assert_awaited_once()
    assert msg.channel.send.await_count == 2


@pytest.mark.parametrize("command", ["zoom in on the dogs nose", "zoom in"])
async def test_zoom_targets_original_once_and_sends_only_crop(cog, monkeypatch, command):
    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    prompt, spec = cog._split_prompt(command)
    assert cog._split_prompt("zoom into") is None
    source = Image.new("RGB", (2000, 1000), "red")
    source.paste("blue", (1400, 150, 1600, 350))
    data = BytesIO()
    source.save(data, "PNG")
    cog._collect_images_for_editing = AsyncMock(return_value=([data.getvalue(), b"other"], None))
    cog._react = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=images.THINKING)
    cog._execute_generation_tasks = AsyncMock(return_value=[("enhance", [b"result"])])
    cog._prepare_discord_files = Mock(return_value=[Mock()])
    client = AsyncMock()
    client.ask.return_value = {"target": {"box": {"left": 0.7, "right": 0.8, "top": 0.35, "bottom": 0.4}}}
    monkeypatch.setattr("hollingsbot.jev.zoom.DecisionsClient", lambda **kw: client)
    msg = message()
    await cog._generate_for_user(msg, prompt, spec)
    await cog._generate_for_user(msg, prompt, spec)
    client.ask.assert_awaited_once()
    detail = client.ask.await_args.args[0]["detail"]
    assert detail == ("the dogs nose" if prompt else spec.default_prompt)
    args = cog._execute_generation_tasks.await_args.args
    assert detail in args[1][0]
    assert cog._build_filename(detail, args[2], 42).startswith("zoom1_")
    assert "_in_1400_150_200_" in cog._build_filename(detail, args[2], 42)
    (crop,) = args[4]
    with Image.open(BytesIO(crop)) as result:
        assert result.size == (200, 200)
        assert result.getcolors() == [(40000, (0, 0, 255, 255))]
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.0015)


async def test_zoom_invalid_location_releases_budget(cog, monkeypatch):
    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    prompt, spec = cog._split_prompt("zoom in")
    data = BytesIO()
    Image.new("RGB", (300, 100)).save(data, "PNG")
    cog._collect_images_for_editing = AsyncMock(return_value=([data.getvalue()], None))
    cog._react = AsyncMock()
    cog._send_error_message = AsyncMock()
    cog._execute_generation_tasks = AsyncMock()
    client = AsyncMock()
    client.ask.return_value = {"target": {"box": {"left": 0, "right": 0.1, "top": 0, "bottom": 0.1}}}
    monkeypatch.setattr("hollingsbot.jev.zoom.DecisionsClient", lambda **kw: client)
    await cog._generate_for_user(message(), prompt, spec)
    cog._execute_generation_tasks.assert_not_awaited()
    cog._send_error_message.assert_awaited_once()
    assert cog._cost_tracker.can_afford(1, cog._daily_free_budget)[0]


@pytest.mark.parametrize("command", ["zoom in x5", "zoom in X5 on nose", "zoom in on nose x5", "zoom out x5"])
async def test_zoom_multiplier_builds_gif_reply_chain(cog, monkeypatch, command):
    from hollingsbot.cogs.gif_chain import GifReplyChainCog, _transition

    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    prompt, spec = cog._split_prompt(command)
    msg = message()
    msg.content = command
    msg.attachments = [SimpleNamespace(content_type="image/png", read=AsyncMock(return_value=b"source"))]
    nodes = {msg.id: msg}
    msg.channel.fetch_message = AsyncMock(side_effect=nodes.__getitem__)

    def add_reply(parent):
        async def send(*, files, mention_author):
            assert not mention_author
            (file,) = files
            child = message(user=2)
            child.id = parent.id + 1
            child.channel = msg.channel
            child.content = ""
            child.reference = SimpleNamespace(message_id=parent.id)
            child.attachments = [
                SimpleNamespace(
                    content_type="image/png", filename=file.filename, read=AsyncMock(return_value=file.fp.getvalue())
                )
            ]
            child.reply = add_reply(child)
            nodes[child.id] = child
            return child

        return send

    msg.reply = add_reply(msg)
    cog._react = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=None)
    cog._collect_images_for_editing = AsyncMock(return_value=([b"source"], None))
    crop = AsyncMock(return_value=(b"crop", (10, 20, 20)))
    monkeypatch.setattr(images, "zoom_crop", crop)
    # Force compression so the bytes posted to Discord differ from provider output.
    msg.guild = SimpleNamespace(filesize_limit=10)
    monkeypatch.setattr(images, "compress_image_to_fit", lambda data, limit: (data[-1:], "png"))
    cog._execute_generation_tasks = AsyncMock(
        side_effect=[[("edit", [b"provider-result" + bytes([i])])] for i in range(5)]
    )
    await cog._generate_for_user(msg, prompt, spec)
    await cog._generate_for_user(msg, prompt, spec)
    assert cog._execute_generation_tasks.await_count == 5
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.0075)
    gif = GifReplyChainCog(SimpleNamespace(user=SimpleNamespace(id=2)))
    gif._find_direct_reply = AsyncMock(return_value=None)
    chain = await gif._collect_chain_images(nodes[msg.id + 5])
    assert [item.data for item in chain] == [b"source", *(bytes([i]) for i in range(5))]
    for i, previous in enumerate(chain[:-1]):
        args = cog._execute_generation_tasks.await_args_list[i].args
        move = _transition(chain[i + 1], previous, (100, 100))
        if spec.zoom_in:
            assert crop.await_args_list[i].args == (previous.data, "nose" if "nose" in command else spec.default_prompt)
            assert args[4] == [b"crop"]
            assert move == (0.1, 0.2, 0.3, 0.4)
        else:
            assert args[4] == [previous.data]
            assert args[1] == [spec.default_prompt]
            assert move == "out"


async def test_zoom_chain_stops_on_failed_second_delivery(cog):
    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    prompt, spec = cog._split_prompt("zoom out x5")
    msg = message()
    child = message()
    msg.reply.return_value = child
    child.reply.side_effect = TimeoutError()
    cog._react = AsyncMock()
    cog._send_error_message = AsyncMock()
    cog._get_thematic_emoji = AsyncMock(return_value=None)
    cog._collect_images_for_editing = AsyncMock(return_value=([b"source"], None))
    cog._execute_generation_tasks = AsyncMock(return_value=[("edit", [b"result"])])
    await cog._generate_for_user(msg, prompt, spec)
    await cog._generate_for_user(msg, prompt, spec)
    assert cog._execute_generation_tasks.await_count == 2
    assert cog._cost_tracker.get_history(1)[0]["total_cost"] == pytest.approx(0.0015)
    assert cog._cost_tracker.can_afford(1, cog._daily_free_budget - 0.0015)[0]


@pytest.mark.parametrize("command", ["zoom in x0", "zoom out x11", "zoom in x1.5"])
async def test_invalid_zoom_multiplier_rejected_before_lookup(cog, command):
    cog._cfg_path = images._DEFAULT_CONFIG_PATH
    cog._react = AsyncMock()
    cog._send_error_message = AsyncMock()
    cog._collect_images_for_editing = AsyncMock()
    await cog._generate_for_user(message(), *cog._split_prompt(command))
    cog._collect_images_for_editing.assert_not_awaited()
    cog._send_error_message.assert_awaited_once()
