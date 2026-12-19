import hashlib
import json
import shutil
import subprocess
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from PIL import Image

from hollingsbot.cogs.gif_chain import ChainImage, GifReplyChainCog


def png(color, detail=False):
    image = Image.new("RGB", (400, 400), color)
    if detail:
        image.paste("blue", (300, 0, 400, 100))
    output = BytesIO()
    image.save(output, "PNG")
    return output.getvalue()


async def test_reply_chain_zooms_to_saved_corner_and_back():
    cog = GifReplyChainCog(Mock(user=SimpleNamespace(id=42)))
    wide = png("red", True)
    close = png("blue")
    digest = hashlib.sha256(wide).hexdigest()[:16]

    def msg(text, data=None, filename="image.png", author=1):
        attachment = SimpleNamespace(content_type="image/png", filename=filename, read=AsyncMock(return_value=data))
        return SimpleNamespace(
            content=text, attachments=[attachment] if data else [], author=SimpleNamespace(id=author)
        )

    chain = [
        msg("", wide),
        msg("zoom in on the corner"),
        msg("", close, f"zoom1_{digest}_in_300_0_100_test.png", 42),
        msg("zoom out"),
        msg("", png("green", True), author=42),
        msg("edit: orange"),
        msg("", png("orange"), author=42),
    ]
    cog._collect_ancestor_messages = AsyncMock(return_value=chain)
    cog._collect_descendant_messages = AsyncMock(return_value=[])
    items = await cog._collect_chain_images(chain[-1])
    frames = cog._prepare_frames(items)
    assert len(frames) == 28
    assert frames[0].getpixel((200, 200)) == (255, 0, 0)
    assert frames[9].getpixel((200, 200)) == (0, 0, 255)
    assert frames[-2].getpixel((200, 200)) == (0, 128, 0)
    assert frames[-1].getpixel((200, 200)) == (255, 165, 0)
    with Image.open(BytesIO(await cog._build_gif_bytes(frames))) as gif:
        assert gif.n_frames > 4
        assert gif.info["duration"] == cog._frame_ms
        gif.seek(1)
        assert gif.info["duration"] < cog._frame_ms
        gif.seek(gif.n_frames - 1)
        assert gif.convert("RGB").getpixel((200, 200)) == (255, 165, 0)


def test_large_zoom_uses_saved_crop_on_portrait_source():
    from hollingsbot.cogs.gif_chain import _transition

    source = ChainImage(b"original")
    digest = hashlib.sha256(source.data).hexdigest()[:16]
    zoom = ChainImage(b"close", f"zoom1_{digest}_in_800_200_200_test.png")
    assert _transition(zoom, source, (1000, 2000)) == (0.8, 0.1, 1.0, 0.2)


def test_mismatched_source_is_an_ordinary_cut():
    cog = GifReplyChainCog(Mock())
    frames = cog._prepare_frames(
        [
            ChainImage(png("red")),
            ChainImage(png("blue"), "zoom1_0000000000000000_in_10_10_100_test.png", "zoom in"),
        ]
    )
    assert len(frames) == 2


def test_zoom_keeps_single_moving_landmark_in_both_directions():
    from PIL import ImageDraw

    from hollingsbot.cogs.gif_chain import _zoom_frames

    wide = Image.new("RGB", (400, 400))
    ImageDraw.Draw(wide).rectangle((310, 20, 319, 29), fill="white")
    close = wide.crop((300, 0, 400, 100)).resize(wide.size, Image.Resampling.NEAREST)
    args = (wide, close, (300, 0, 400, 100), close.size, 12)
    forward = list(_zoom_frames(*args, False))
    backward = list(_zoom_frames(*args, True))
    for frame, back in zip(forward, reversed(backward), strict=True):
        assert frame.tobytes() == back.tobytes()
        # A stationary crossfade creates a second landmark far from the moving one.
        bounds = frame.convert("L").point(lambda v: 255 if v > 40 else 0).getbbox()
        assert bounds is not None
        assert bounds[2] - bounds[0] <= 46
        assert bounds[3] - bounds[1] <= 46


def test_pullback_finds_displaced_source():
    from PIL import ImageDraw

    from hollingsbot.cogs.gif_chain import _align_crop

    wide = Image.new("RGB", (400, 400), "white")
    draw = ImageDraw.Draw(wide)
    draw.ellipse((150, 90, 290, 215), fill="black")
    draw.rectangle((145, 215, 185, 265), fill="gray")
    close = wide.crop((130, 70, 330, 270))
    box = _align_crop(wide, close, (100, 100, 300, 300), True)
    assert max(abs(a - b) for a, b in zip(box, (130, 70, 330, 270), strict=True)) <= 5


async def test_downloads_overlap_without_reordering_or_losing_slots():
    import asyncio

    cog = GifReplyChainCog(Mock(user=SimpleNamespace(id=42)))
    cog._max_frames = 2
    later_finished = asyncio.Event()

    async def read(index):
        if index == 0:
            await later_finished.wait()
        if index == 1:
            later_finished.set()
            raise OSError("unavailable")
        return bytes([index])

    attachments = [
        SimpleNamespace(id=i, content_type="image/png", filename="test.png", read=lambda i=i: read(i)) for i in range(4)
    ]
    msg = SimpleNamespace(author=SimpleNamespace(id=1), attachments=attachments)
    cog._collect_ancestor_messages = AsyncMock(return_value=[msg])
    cog._collect_descendant_messages = AsyncMock(return_value=[])
    items = await asyncio.wait_for(cog._collect_chain_images(msg), 2)
    assert [item.data for item in items] == [bytes([0]), bytes([2])]


def test_compression_reuses_palettes_without_changing_frames(monkeypatch):
    from hollingsbot.cogs import gif_chain

    cog = GifReplyChainCog(Mock())
    frames = [Image.new("RGB", (64, 64), color) for color in ("red", "blue", "green", "orange")]
    frames[1].info["duration"] = 50
    expected = GifReplyChainCog(Mock())._encode_gif([frames[0], frames[2], frames[3]], 128)
    cog._max_bytes = len(expected)
    monkeypatch.setattr(gif_chain, "PALETTE_SIZES", [128])
    quantize = Image.Image.quantize
    calls = []

    def record(frame, *args, **kwargs):
        calls.append(frame)
        return quantize(frame, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "quantize", record)
    assert cog._build_gif_bytes_sync(frames) == expected
    assert len(calls) == len(frames)


def test_repeat_and_extended_chains_reuse_only_unchanged_pixels(monkeypatch):
    cog = GifReplyChainCog(Mock())
    items = [ChainImage(png("red")), ChainImage(png("blue"))]
    first = cog._render_chain(items, 1000000)
    original = Image.Image.quantize
    calls = []

    def record(frame, *args, **kwargs):
        calls.append(frame.getpixel((0, 0)))
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "quantize", record)
    assert cog._render_chain(items, 1000000) == first
    assert not calls
    items.append(ChainImage(png("orange")))
    extended = cog._render_chain(items, 1000000)
    assert calls == [(255, 165, 0)]
    assert extended == GifReplyChainCog(Mock())._render_chain(items, 1000000)
    assert cog._render_chain(items, 10) == b""
    items[1] = ChainImage(png("green"))
    assert cog._render_chain(items, 1000000) != extended


async def test_guild_limit_and_explicit_ceiling_are_request_local(monkeypatch):
    for ceiling, expected in [(None, 10485760), ("8000000", 8000000)]:
        monkeypatch.delenv("GIF_CHAIN_MAX_BYTES", raising=False)
        if ceiling:
            monkeypatch.setenv("GIF_CHAIN_MAX_BYTES", ceiling)
        cog = GifReplyChainCog(Mock())
        cog._collect_chain_images = AsyncMock(return_value=[ChainImage(b"source")])
        cog._render_chain = Mock(return_value=b"encoded")
        msg = AsyncMock()
        msg.guild.filesize_limit = 10485760
        await cog._create_and_send_animation(msg, Mock())
        assert cog._render_chain.call_args.args[1] == expected
        msg.reply.assert_awaited_once()


async def test_vid_reply_routes_to_mp4_once_even_on_timeout():
    cog = GifReplyChainCog(Mock())
    cog._allowed_channel_ids = set()
    cog._get_target_message = AsyncMock(return_value=Mock())
    cog._collect_chain_images = AsyncMock(return_value=[ChainImage(b"source")])
    cog._render_chain = Mock(return_value=b"encoded")
    msg = AsyncMock()
    msg.guild.filesize_limit = 10485760
    msg.author.bot = False
    msg.content = "vid please"
    await cog.on_message(msg)
    msg.reply.assert_not_awaited()
    msg.content = " VID "
    msg.reply.side_effect = TimeoutError()
    await cog.on_message(msg)
    msg.reply.assert_awaited_once()
    assert msg.reply.await_args.kwargs["file"].filename == "reply_chain.mp4"
    assert cog._render_chain.call_args.args[-1] is True
    msg.remove_reaction.assert_awaited_once()


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg unavailable")
def test_video_preserves_full_zoom_cadence_and_separate_cache(tmp_path):
    cog = GifReplyChainCog(Mock())
    cog._frame_ms = 700
    items = [ChainImage(png("red"))]
    for i in range(6):
        items.append(ChainImage(png("blue" if i % 2 else "green"), command="zoom in" if i % 2 else "zoom out"))
    limit = 2_000_000
    assert cog._render_chain(items, limit).startswith(b"GIF")
    data = cog._render_chain(items, limit, video=True)
    assert 0 < len(data) <= limit
    output = tmp_path / "chain.mp4"
    output.write_bytes(data)
    result = subprocess.check_output(
        [shutil.which("ffprobe"), "-v", "error", "-count_frames", "-show_streams", "-of", "json", str(output)]
    )
    (stream,) = json.loads(result)["streams"]
    assert stream["codec_name"] == "h264"
    assert stream["pix_fmt"] == "yuv420p"
    assert stream["avg_frame_rate"] == "30/1"
    assert int(stream["nb_read_frames"]) == 7 * 21 + 6 * 23
    assert cog._render_chain(items, 10, video=True) == b""
