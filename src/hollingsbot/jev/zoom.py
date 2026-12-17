"""Locate one detail with Jev, then crop the upright source at native resolution."""

import asyncio
from contextlib import aclosing
from io import BytesIO

from PIL import Image, ImageOps

from hollingsbot.jev.client import DecisionsClient, JevError
from hollingsbot.jev.images import preview
from hollingsbot.jev.vision import _edges


def _open(data: bytes):
    with Image.open(BytesIO(data)) as source:
        if source.width * source.height > 20_000_000:
            raise ValueError("Image too large")
        image = ImageOps.exif_transpose(source).convert("RGBA")
        return image, preview(image)


async def zoom_crop(data: bytes, target: str) -> tuple[bytes, tuple[int, int, int]]:
    image, (url, (x, y, width, height)) = await asyncio.to_thread(_open, data)
    async with aclosing(DecisionsClient(timeout=12, retries=1)) as client:
        answers = await client.ask(
            {"image": {"type": "image_url", "image_url": {"url": url}}, "detail": target},
            {
                "target": {
                    "type": "box",
                    "instructions": "Tightly bound the visible detail described by detail in image.",
                }
            },
        )
    edges = _edges(answers.get("target", {}))
    if edges is None:
        raise JevError("Invalid zoom box")
    left, top, right, bottom = edges
    cx = ((left + right) * 256 - x) / width
    cy = ((top + bottom) * 256 - y) / height
    if not (0 <= cx <= 1 and 0 <= cy <= 1):
        raise JevError("Zoom target in preview padding")
    side = max(1, round(min(image.size) * 0.2))
    x0 = max(0, min(image.width - side, round(cx * image.width - side / 2)))
    y0 = max(0, min(image.height - side, round(cy * image.height - side / 2)))
    output = BytesIO()
    image.crop((x0, y0, x0 + side, y0 + side)).save(output, "PNG")
    return output.getvalue(), (x0, y0, side)
