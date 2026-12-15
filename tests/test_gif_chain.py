import hashlib
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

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


def test_mismatched_source_is_an_ordinary_cut():
    cog = GifReplyChainCog(Mock())
    frames = cog._prepare_frames(
        [
            ChainImage(png("red")),
            ChainImage(png("blue"), "zoom1_0000000000000000_in_10_10_100_test.png", "zoom in"),
        ]
    )
    assert len(frames) == 2
