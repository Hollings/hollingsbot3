"""Relic's actual command, visit store and HTTP request with fake Discord and provider."""

import asyncio
import json
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import discord
import httpx
import pytest

from hollingsbot.cogs.chat_bots import relic_bot
from hollingsbot.cogs.chat_bots.jev_bot import SPAWNED_REACTION
from hollingsbot.cogs.chat_bots.relic_bot import RelicBot
from hollingsbot.cogs.conversation import ConversationTurn
from hollingsbot.cogs.temp_bot_commands import TempBotCommands
from hollingsbot.jev.spawns import JevSpawns


def incoming(ctx, mid):
    message = MagicMock(spec=discord.Message)
    message.id = mid
    message.channel = ctx.channel
    message.author = ctx.author
    message.content = f"hello {mid}"
    message.reference = message.webhook_id = None
    message.attachments = []
    return message, [ConversationTurn(role="user", content=f"<Sam>: hello {mid}", message_id=mid, author_name="Sam")]


@pytest.fixture
async def room(monkeypatch, temp_db, mock_bot):
    client = httpx.AsyncClient
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Relic: hello!"}}]})

    monkeypatch.setenv("RELIC_API_KEY", "test-only")
    monkeypatch.setattr(
        relic_bot.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw)
    )
    ctx = MagicMock()
    ctx.send = AsyncMock()
    ctx.author.bot = False
    ctx.author.display_name = ctx.author.name = ctx.author.global_name = "Sam"
    ctx.author.nick = None
    ctx.channel = MagicMock(spec=discord.TextChannel)
    ctx.channel.id = 123
    hook = MagicMock(id=555)
    hook.send = AsyncMock(return_value=MagicMock(id=888))
    ctx.channel.webhooks = AsyncMock(return_value=[])
    ctx.channel.create_webhook = AsyncMock(return_value=hook)
    ctx.message, _ = incoming(ctx, 77)
    ctx.message.content = "!spawn 10 relic"
    coordinator = mock_bot.get_cog.return_value
    coordinator.recent_history = AsyncMock(return_value=[])
    coordinator._add_response_to_history = AsyncMock()
    tracker = MagicMock()
    tracker.wait_until_quiet = AsyncMock()
    bot = RelicBot(mock_bot, coordinator, tracker)
    bot.spawns = JevSpawns(temp_db, bot="Relic")
    coordinator.bots = [bot]
    yield bot, TempBotCommands(mock_bot), ctx, hook, requests
    await bot.aclose()


async def test_spawn_answers_only_latest_and_keeps_it_for_followups(room):
    bot, cog, ctx, hook, requests = room
    history = [
        *incoming(ctx, 72)[1],
        ConversationTurn(
            "user", "<Sam>: (Replying to <Lee>: stale)\nfavorite color?", author_name="Sam", message_id=74
        ),
        ConversationTurn("user", "*[Relic leaves]*", author_name="Relic", webhook_id=555, message_id=75),
        *incoming(ctx, 77)[1],
    ]
    bot.coordinator.recent_history.return_value = history
    await cog.spawn_command.callback(cog, ctx, "10", initial_prompt="relic")
    assert len(requests) == 1
    question = {"role": "user", "content": "favorite color?"}
    assert json.loads(requests[0].content)["messages"][1:] == [question]
    hook.send.assert_awaited_once()
    assert bot.spawns.active() == {123: 9}
    bot.coordinator._add_response_to_history.assert_awaited_once_with(123, 888, "hello!", 555, "Relic")
    history.append(ConversationTurn("user", "hello!", author_name="Relic", webhook_id=555, message_id=888))
    msg, latest = incoming(ctx, 889)
    await bot.receive_message(msg, history + latest)
    assert json.loads(requests[1].content)["messages"][1:] == [
        question,
        {"role": "assistant", "content": "hello!"},
        {"role": "user", "content": "hello 889"},
    ]
    ctx.message.id = 890
    bot.coordinator.recent_history.return_value = history + latest
    await bot.spawn(ctx, 3)
    assert json.loads(requests[2].content)["messages"][1:] == [{"role": "user", "content": "hello 889"}]
    assert bot.spawns.active() == {123: 2}


async def test_new_live_message_overtakes_spawn_without_a_second_request(room):
    bot, _, ctx, hook, requests = room
    msg, latest = incoming(ctx, 78)
    bot.coordinator.recent_history.return_value = incoming(ctx, 76)[1] + latest
    await bot.spawn(ctx, 3)
    assert not requests
    await bot.receive_message(msg, bot.coordinator.recent_history.return_value)
    assert json.loads(requests[0].content)["messages"][1:] == [{"role": "user", "content": "hello 78"}]
    hook.send.assert_awaited_once()
    assert bot.spawns.active() == {123: 2}


async def test_ten_replies_start_with_new_chat_if_no_history_and_ignore_own_webhook(room, temp_db):
    bot, cog, ctx, hook, requests = room
    await cog.spawn_command.callback(cog, ctx, "10", initial_prompt="relic")
    ctx.message.add_reaction.assert_awaited_once_with(SPAWNED_REACTION)
    bot.coordinator.recent_history.assert_awaited_once_with(ctx.channel)
    assert not requests
    assert bot.spawned == {123: 10}
    msg, latest = incoming(ctx, 78)
    assert await bot.receive_message(msg, [*incoming(ctx, 76)[1], *incoming(ctx, 77)[1], *latest])
    assert bot.spawned == {123: 9}
    assert JevSpawns(temp_db, bot="Relic").active() == {123: 9}
    assert JevSpawns(temp_db, bot="Jev").active() == {}
    assert str(requests[0].url) == "https://api.gr.inc/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer test-only"
    payload = json.loads(requests[0].content)
    assert payload["model"] == "relic-y2k-20b-chat"
    assert payload["messages"][1:] == [{"role": "user", "content": "hello 78"}]
    persona = payload["messages"][0]
    assert persona["role"] == "system"
    assert "Relic" in persona["content"]
    assert datetime.now(timezone.utc).strftime("%B %Y") in persona["content"]
    assert "last memories are from December 1999" in persona["content"]
    assert "Believe them" in persona["content"]
    assert "new year" not in persona["content"].lower()
    assert ctx.channel.create_webhook.await_args.kwargs["name"] == "Relic"
    assert hook.send.await_args.kwargs["username"] == "Relic"
    assert not hook.send.await_args.kwargs["allowed_mentions"].everyone
    bot.coordinator._add_response_to_history.assert_not_awaited()
    own, history = incoming(ctx, 78)
    own.webhook_id = hook.id
    assert await bot.receive_message(own, history) is None
    for mid in range(79, 88):
        assert await bot.receive_message(*incoming(ctx, mid))
    assert not bot.spawns.active()
    assert await bot.receive_message(*incoming(ctx, 88)) is None
    assert len(requests) == 10
    assert hook.send.await_args.args[0].startswith("*[Relic ")


async def test_provider_error_does_not_use_a_reply_or_retry(room, monkeypatch):
    bot, cog, ctx, hook, _ = room
    post = AsyncMock(side_effect=httpx.ReadTimeout("timeout"))
    monkeypatch.setattr(bot._client, "post", post)
    await cog.spawn_command.callback(cog, ctx, "ReLiC", initial_prompt="2")
    await bot.receive_message(*incoming(ctx, 78))
    post.assert_awaited_once()
    hook.send.assert_not_awaited()
    assert bot.spawns.active() == {123: 2}
    await cog.despawn_command.callback(cog, ctx, "relic")
    assert not bot.spawns.active()


async def test_actual_request_separates_own_turns_and_keeps_latest_question(room):
    bot, cog, ctx, _, requests = room
    # Both webhook echoes and locally recorded replies are stored as "user".
    history = [
        ConversationTurn("user", "<Sam>: earlier", author_name="Sam"),
        ConversationTurn("user", "<Relic>: answer one", author_name="Relic", webhook_id=555),
        ConversationTurn("user", "<Other>: answer two", author_name="Other", webhook_id=777),
        ConversationTurn("user", "<Relic>: human namesake", author_name="Relic", author_id=222),
        ConversationTurn("user", "answer three", author_name="Relic", author_id=bot.bot.user.id, webhook_id=555),
        ConversationTurn("user", "<Sam>: " + "x" * 890 + " last words", author_name="Sam"),
    ]
    await cog.spawn_command.callback(cog, ctx, "10", initial_prompt="relic")
    for mid, turn in enumerate(history, 78):
        turn.message_id = mid
    await bot.receive_message(incoming(ctx, 83)[0], history)
    messages = json.loads(requests[0].content)["messages"]
    assert messages[1:] == [
        {"role": "user", "content": "earlier"},
        {"role": "assistant", "content": "answer one"},
        {"role": "user", "content": "answer two\nhuman namesake"},
        {"role": "assistant", "content": "answer three"},
        {"role": "user", "content": "x" * 890 + " last words"},
    ]
    # A rolling ten-turn conversation may start with Relic.
    for i in range(3):
        history.append(
            ConversationTurn("user", "my reply", author_name="Relic", webhook_id=555, message_id=100 + 2 * i)
        )
        msg, latest = incoming(ctx, 101 + 2 * i)
        history.extend(latest)
        await bot.receive_message(msg, history)
        wire = json.loads(requests[-1].content)["messages"]
        assert wire[-2:] == [
            {"role": "assistant", "content": "my reply"},
            {"role": "user", "content": f"hello {101 + 2 * i}"},
        ]
    assert "earlier" not in str(wire)
    assert len({r.content for r in requests}) == 4


async def test_relic_distinguishes_other_webhooks_and_own_fallback(room):
    bot, _, _, _, _ = room
    turns = [
        ConversationTurn("user", "<Relic>: imitation", author_name="Relic", webhook_id=999),
        ConversationTurn("user", "my fallback", author_name="Relic", author_id=bot.bot.user.id),
    ]
    messages = bot._messages(turns, webhook_id=None)
    assert messages[1] == {"role": "user", "content": "imitation"}
    assert messages[2] == {"role": "assistant", "content": "my fallback"}


async def test_respawn_forgets_old_turns_and_quoted_text_even_on_later_requests(room):
    bot, _, ctx, _, requests = room
    await bot.spawn(ctx, 5)
    await bot.receive_message(*incoming(ctx, 78))
    ctx.message.id = 80
    await bot.spawn(ctx, 4)
    ctx.send.assert_not_awaited()
    assert ctx.message.add_reaction.await_count == 2
    assert await bot.receive_message(*incoming(ctx, 79)) is None
    assert len(requests) == 1
    msg, latest = incoming(ctx, 81)
    latest[0].content = "<Sam>: (Replying to <Other>: old text)\nask Lee"
    history = [*incoming(ctx, 78)[1], ConversationTurn("user", "unknown age"), *latest]
    await bot.receive_message(msg, history)
    assert json.loads(requests[-1].content)["messages"][1:] == [{"role": "user", "content": "ask Lee"}]
    history.append(ConversationTurn("user", "[me] ok", author_name="Relic", webhook_id=555, message_id=82))
    msg, latest = incoming(ctx, 83)
    await bot.receive_message(msg, history + latest)
    assert json.loads(requests[-1].content)["messages"][1:] == [
        {"role": "user", "content": "ask Lee"},
        {"role": "assistant", "content": "ok"},
        {"role": "user", "content": "hello 83"},
    ]


async def test_restored_visit_starts_with_only_new_message(room):
    bot, _, ctx, _, requests = room
    bot.spawns.start(123, 3, by="Sam")
    msg, latest = incoming(ctx, 81)
    await bot.receive_message(msg, incoming(ctx, 78)[1] + latest)
    assert json.loads(requests[0].content)["messages"][1:] == [{"role": "user", "content": "hello 81"}]
    assert bot.spawns.active() == {123: 2}


@pytest.mark.parametrize(
    ("truncated", "visible_reply"),
    [
        ("", "hello"),
        ("<think>private draft", "private draft</think>\n\nRelic: hello"),
        ("[me]", "[relic] hello"),
    ],
)
async def test_reasoning_uses_completion_budget_but_only_visible_text_spends_a_reply(
    room, monkeypatch, caplog, truncated, visible_reply
):
    bot, cog, ctx, hook, _ = room
    limits = []

    async def complete(url, *, json):
        limits.append(json["max_tokens"])
        # Simulate an exhausted first response and then the observed 563-token thinking phase.
        enough = len(limits) > 1 and limits[-1] >= 641
        used = 641 if enough else limits[-1]
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "choices": [
                    {
                        "finish_reason": "stop" if enough else "length",
                        "message": {
                            "content": visible_reply if enough else truncated,
                            "reasoning_content": "private draft",
                        },
                    }
                ],
                "usage": {"completion_tokens": used, "reasoning_tokens": 563 if enough else used},
            },
        )

    monkeypatch.setattr(bot._client, "post", complete)
    await cog.spawn_command.callback(cog, ctx, "10", initial_prompt="relic")
    await bot.receive_message(*incoming(ctx, 78))
    assert len(limits) == 1
    assert "finish=length" in caplog.text
    hook.send.assert_not_awaited()
    assert bot.spawns.active() == {123: 10}
    result = await bot.receive_message(*incoming(ctx, 79))
    assert result["text"] == "hello"
    assert hook.send.await_args.args == ("hello",)
    assert "private draft" not in caplog.text
    assert bot.spawns.active() == {123: 9}


async def test_visit_replaced_during_first_reply_drops_old_answer(room):
    bot, _, ctx, hook, _ = room
    started, release = asyncio.Event(), asyncio.Event()

    async def waiting(*args):
        started.set()
        await release.wait()

    bot.typing_tracker.wait_until_quiet.side_effect = waiting
    await bot.spawn(ctx, 10)
    task = asyncio.create_task(bot.receive_message(*incoming(ctx, 78)))
    await asyncio.wait_for(started.wait(), timeout=5)
    ctx.message.id = 79
    await bot.spawn(ctx, 3)
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    hook.send.assert_not_awaited()
    assert bot.spawns.active() == {123: 3}


async def test_missing_key_does_not_spawn_a_generic_bot(room, monkeypatch):
    bot, cog, ctx, hook, _ = room
    monkeypatch.setattr(bot, "_client", None)
    await cog.spawn_command.callback(cog, ctx, "10", initial_prompt="relic")
    assert "RELIC_API_KEY" in ctx.send.await_args.args[0]
    assert not bot.spawns.active()
    hook.send.assert_not_awaited()


async def test_despawn_while_preparing_history_never_starts_a_paid_request(room, monkeypatch):
    bot, cog, ctx, hook, requests = room
    bot.coordinator.recent_history.return_value = []
    await bot.spawn(ctx, 2)
    started, release = asyncio.Event(), asyncio.Event()

    async def prepare(message):
        started.set()
        await release.wait()

    monkeypatch.setattr(bot, "_learn_from", prepare)
    task = asyncio.create_task(bot.receive_message(*incoming(ctx, 80)))
    await asyncio.wait_for(started.wait(), timeout=5)
    await cog.despawn_command.callback(cog, ctx, "relic")
    await bot.spawn(ctx, 5)
    release.set()
    assert await task is None
    assert requests == []
    hook.send.assert_not_awaited()
    assert bot.spawns.active() == {123: 5}


@pytest.fixture
def cameo_env(monkeypatch):
    monkeypatch.setenv("JEV_CAMEO_CHANNELS", "123,456")
    for name in ("JEV_CAMEO_CHANCE", "RELIC_CAMEO_CHANNELS", "RELIC_CAMEO_CHANCE"):
        monkeypatch.delenv(name, raising=False)


@pytest.mark.usefixtures("cameo_env")
async def test_relic_cameo_stays_for_two_human_turns(room, monkeypatch):
    bot, _, ctx, hook, requests = room
    assert bot.settings.cameo_channels == {123, 456}
    assert bot.settings.cameo_chance == 0.01
    monkeypatch.setattr(bot.rng, "random", lambda: 0.005)
    msg, latest = incoming(ctx, 78)
    assert await bot.receive_message(msg, incoming(ctx, 77)[1] + latest)
    assert json.loads(requests[0].content)["messages"][1:] == [{"role": "user", "content": "hello 78"}]
    hook.send.assert_awaited_once()
    assert hook.send.await_args.kwargs["username"] == "Relic"
    assert bot.spawned == {123: 1} and not bot.spawns.active()
    monkeypatch.setattr(bot.rng, "random", lambda: 0.01)
    assert await bot.receive_message(msg, latest) is None
    other, history = incoming(ctx, 79)
    other.webhook_id = 999
    assert await bot.receive_message(other, history) is None
    msg, followup = incoming(ctx, 80)
    assert await bot.receive_message(msg, latest + followup)
    assert json.loads(requests[1].content)["messages"][1:] == [{"role": "user", "content": "hello 78\nhello 80"}]
    assert not bot.claims_channel(123) and not bot.spawns.active()
    assert await bot.receive_message(*incoming(ctx, 82)) is None
    assert len(requests) == hook.send.await_count == 2


@pytest.mark.usefixtures("cameo_env")
async def test_failed_cameo_opener_does_not_start_followups(room, monkeypatch):
    bot, _, ctx, hook, requests = room
    monkeypatch.setattr(bot.rng, "random", lambda: 0)
    hook.send.side_effect = discord.Forbidden(MagicMock(status=403, reason="Forbidden"), "no")
    assert await bot.receive_message(*incoming(ctx, 78)) is None
    monkeypatch.setattr(bot.rng, "random", lambda: 1)
    assert await bot.receive_message(*incoming(ctx, 79)) is None
    assert len(requests) == 1 and not bot.spawned


@pytest.mark.usefixtures("cameo_env")
async def test_manual_spawn_replaces_cameo(room, monkeypatch):
    bot, _, ctx, hook, _ = room
    monkeypatch.setattr(bot.rng, "random", lambda: 0)
    assert await bot.receive_message(*incoming(ctx, 76))
    await bot.spawn(ctx, 5)
    assert await bot.receive_message(*incoming(ctx, 78))
    assert bot.spawned == bot.spawns.active() == {123: 4}
    assert hook.send.await_count == 2


@pytest.mark.usefixtures("cameo_env")
async def test_relic_skips_bots_direct_replies_and_image_only_cameos(room, monkeypatch):
    bot, _, ctx, hook, requests = room
    monkeypatch.setattr(bot.rng, "random", lambda: 0)
    msg, history = incoming(ctx, 78)
    msg.webhook_id = 999
    await bot.receive_message(msg, history)
    msg.webhook_id = None
    msg.reference = MagicMock()
    msg.reference.resolved = MagicMock(spec=discord.Message)
    msg.reference.resolved.author.bot = True
    msg.reference.resolved.webhook_id = 999
    await bot.receive_message(msg, history)
    msg.reference = None
    msg.content = ""
    msg.attachments = [MagicMock()]
    await bot.receive_message(msg, history)
    assert not requests
    hook.send.assert_not_awaited()


@pytest.mark.usefixtures("cameo_env")
async def test_late_cameo_cannot_post_inside_a_new_visit(room, monkeypatch):
    bot, _, ctx, hook, requests = room
    monkeypatch.setattr(bot.rng, "random", lambda: 0)
    started, release = asyncio.Event(), asyncio.Event()

    async def wait(*args):
        started.set()
        await release.wait()

    monkeypatch.setattr(bot.typing_tracker, "wait_until_quiet", wait)
    task = asyncio.create_task(bot.receive_message(*incoming(ctx, 76)))
    await asyncio.wait_for(started.wait(), timeout=5)
    await bot.spawn(ctx, 2)
    release.set()
    assert await task is None
    hook.send.assert_not_awaited()
    assert bot.spawns.active() == {123: 2}
    assert await bot.receive_message(*incoming(ctx, 78))
    assert bot.spawns.active() == {123: 1}
    assert len(requests) == 2
    hook.send.assert_awaited_once()
