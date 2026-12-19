"""Build GIFs and MP4s from Discord image reply chains."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import io
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import discord
from discord.ext import commands
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps, ImageStat

from hollingsbot.settings import parse_id_set

__all__ = ["GifReplyChainCog"]

_log = logging.getLogger(__name__)

# Constants
THINKING_EMOJI = "\N{THINKING FACE}"
DEFAULT_MAX_FRAMES = 30
DEFAULT_MAX_SIDE_PX = 768
VIDEO_MAX_SIDE = 1080
VIDEO_FPS = 30
VIDEO_TWEENS = 23  # 0.8 seconds between endpoints, independent of chain length
_VIDEO_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chain-video")
DEFAULT_FRAME_MS = 700
DEFAULT_MAX_BYTES = 8 * 1024 * 1024  # fallback when the guild limit is unavailable
DEFAULT_SCAN_LIMIT = 400

# Share the CPU limit across all active GIF requests. The coordinator runs
# in asyncio's separate executor, so it never waits on its own worker pool.
_FRAME_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="gif-frame")

# GIF compression strategies
SCALE_FACTORS = [1.0, 0.85, 0.72, 0.6, 0.5, 0.4, 0.33]
FRAME_DROPS = [1, 2, 3]
PALETTE_SIZES = [128, 64, 32]

# Image processing constants
CANVAS_BACKGROUND_COLOR = (0, 0, 0, 255)  # Black background
SCALE_THRESHOLD = 0.999  # Treat scale factors above this as 1.0


def _is_image_attachment(attachment: discord.Attachment) -> bool:
    """Check if a Discord attachment is an image file.

    Args:
        attachment: Discord attachment to check

    Returns:
        True if the attachment appears to be an image based on content type
        or file extension
    """
    content_type = (attachment.content_type or "").lower()
    if content_type.startswith("image/"):
        return True

    filename = attachment.filename.lower()
    image_extensions = (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".tiff")
    return filename.endswith(image_extensions)


@dataclass(frozen=True)
class ChainImage:
    data: bytes
    filename: str = ""
    command: str = ""


def _transition(item: ChainImage, previous: ChainImage, size: tuple[int, int]):
    """Read the crop only when its source is the preceding attachment."""
    match = re.match(r"zoom1_([a-f0-9]{16})_(out|in_(\d{1,6})_(\d{1,6})_(\d{1,3}))_", item.filename)
    if match:
        if hashlib.sha256(previous.data).hexdigest()[:16] != match[1]:
            return None
        if match[2] == "out":
            return "out"
        x, y, side = map(int, match.groups()[2:])
        w, h = size
        if side > 0 and x + side <= w and y + side <= h:
            return x / w, y / h, (x + side) / w, (y + side) / h
        return None
    # Older edits don't carry crop coordinates. Approximate a centered move.
    if re.match(r"zoom out\b", item.command, re.I):
        return "out"
    if re.match(r"zoom in\b", item.command, re.I):
        return (0.25, 0.25, 0.75, 0.75)
    return None


def _align_crop(wide, close, box, reverse):
    """Refine translation and scale only when the thumbnails agree convincingly."""
    left, top, right, bottom = box
    width, height = right - left, bottom - top
    reference = close.convert("L").resize((24, 24), Image.Resampling.BOX)
    if ImageStat.Stat(reference).stddev[0] < 12:
        return box
    gray = wide.convert("L")
    # Compare at the same spatial frequency even when the source is very large.
    gray = gray.filter(ImageFilter.GaussianBlur(max(width, height) / 60))

    def score(candidate):
        x, y, r, b = candidate
        sample = gray.transform((24, 24), Image.Transform.EXTENT, (x, y, r, b), Image.Resampling.BILINEAR)
        return ImageStat.Stat(ImageChops.difference(sample, reference)).mean[0]

    baseline = best = score(box)
    result = box
    if baseline < 3:
        return box
    for step in (0.10, 0.04, 0.015) if reverse else (0.04, 0.015):
        x, y, r, b = result
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                for ds in range(-2, 3):
                    candidate = (
                        x + (dx - ds / 2) * width * step,
                        y + (dy - ds / 2) * height * step,
                        r + (dx + ds / 2) * width * step,
                        b + (dy + ds / 2) * height * step,
                    )
                    if candidate[0] < 0 or candidate[1] < 0 or candidate[2] > wide.width or candidate[3] > wide.height:
                        continue
                    error = score(candidate)
                    if error < best:
                        best, result = error, candidate
    return result if best < min(32, baseline * 0.85) else box


def _zoom_frames(wide, close, box, close_size, count, reverse):
    """Project both images through one camera, replacing detail inside the moving crop."""
    w, h = wide.size
    cw, ch = close_size
    cx, cy = (w - cw) // 2, (h - ch) // 2
    detail = close.crop((cx, cy, cx + cw, cy + ch))
    left, top, right, bottom = _align_crop(wide, detail, box, reverse)
    sx, sy = (right - left) / cw, (bottom - top) / ch
    mask = Image.new("L", detail.size)
    inset = min(cw, ch) // 14
    ImageDraw.Draw(mask).rectangle((inset, inset, cw - inset - 1, ch - inset - 1), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(inset / 2))

    def render(step):
        t = (count + 1 - step if reverse else step) / (count + 1)
        t = t * t * (3 - 2 * t)
        ratio = max(sx, sy)
        scale = ratio**t
        progress = (1 - scale) / (1 - ratio) if abs(1 - ratio) > 1e-6 else t
        ox = progress * ((left + right) / 2 - (cx + cw / 2) * ratio)
        oy = progress * ((top + bottom) / 2 - (cy + ch / 2) * ratio)
        frame = wide.transform((w, h), Image.Transform.AFFINE, (scale, 0, ox, 0, scale, oy), Image.Resampling.BICUBIC)
        # Introduce the generated detail while it is still small. Its edges
        # follow the original crop until the final frame, even on a pullback.
        opacity = min(1, t / 0.5)
        opacity = opacity * opacity * (3 - 2 * opacity)
        transform = (scale / sx, 0, (ox - left) / sx, 0, scale / sy, (oy - top) / sy)
        # Prefilter before minification. An affine sample on its own skips
        # fine lines as they move across the output pixel grid.
        pw = min(cw, max(1, round(cw * sx / scale)))
        ph = min(ch, max(1, round(ch * sy / scale)))
        filtered = detail.resize((pw, ph), Image.Resampling.LANCZOS)
        projection = (scale / sx * pw / cw, 0, transform[2] * pw / cw, 0, scale / sy * ph / ch, transform[5] * ph / ch)
        overlay = filtered.transform((w, h), Image.Transform.AFFINE, projection, Image.Resampling.BICUBIC)
        edge = max(0, (t - 0.8) / 0.2)
        matte = mask.point(lambda v, a=opacity, e=edge: round(a * (v + (255 - v) * e)))
        alpha = matte.transform((w, h), Image.Transform.AFFINE, transform, Image.Resampling.BILINEAR)
        frame.paste(overlay, mask=alpha)
        if edge and (cw, ch) != (w, h):
            # Fade only the letterbox, never a stationary copy of the subject.
            bars = Image.new("L", (w, h), round(255 * edge))
            bars.paste(0, (cx, cy, cx + cw, cy + ch))
            frame.paste((0, 0, 0), (0, 0, w, h), bars)
        frame.info["duration"] = max(40, round(700 / (count + 1) / 10) * 10)
        return frame

    return _FRAME_POOL.map(render, range(1, count + 1))


class _GifCache:
    """Bounded, in-memory reuse across requests. Only store immutable bytes."""

    def __init__(self, budget=64 * 1024 * 1024):
        self.entries = OrderedDict()
        self.budget = budget
        self.used = 0
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            entry = self.entries.get(key)
            if entry and entry[0] > time.monotonic():
                self.entries.move_to_end(key)
                return entry[1]
            return None

    def put(self, key, data):
        if len(data) > self.budget:
            return
        with self.lock:
            old = self.entries.pop(key, None)
            if old:
                self.used -= len(old[1])
            self.entries[key] = (time.monotonic() + 600, data)
            self.used += len(data)
            while self.used > self.budget or len(self.entries) > 512:
                _, (_, removed) = self.entries.popitem(last=False)
                self.used -= len(removed)


class GifReplyChainCog(commands.Cog):
    """Handle bare gif and vid replies in image channels."""

    def __init__(self, bot: commands.Bot) -> None:
        """Initialize the GIF reply chain cog.

        Args:
            bot: The Discord bot instance
        """
        self.bot = bot
        self._cache = _GifCache()
        self._explicit_limit = "GIF_CHAIN_MAX_BYTES" in os.environ

        # Load configuration from environment
        self._allowed_channel_ids: set[int] = parse_id_set(os.getenv("STABLE_DIFFUSION_CHANNEL_IDS"))

        self._max_frames = int(os.getenv("GIF_CHAIN_MAX_FRAMES", str(DEFAULT_MAX_FRAMES)))
        self._max_side_px = int(os.getenv("GIF_CHAIN_MAX_SIDE", str(DEFAULT_MAX_SIDE_PX)))
        self._frame_ms = int(os.getenv("GIF_CHAIN_FRAME_MS", str(DEFAULT_FRAME_MS)))
        self._max_bytes = int(os.getenv("GIF_CHAIN_MAX_BYTES", str(DEFAULT_MAX_BYTES)))
        self._scan_limit = int(os.getenv("GIF_CHAIN_SCAN_LIMIT", str(DEFAULT_SCAN_LIMIT)))

    def _in_allowed_channel(self, message: discord.Message) -> bool:
        """Check if a message is in an allowed channel for GIF generation.

        Args:
            message: Message to check

        Returns:
            True if the message is in an allowed channel or if no channel
            restrictions are configured
        """
        if message.guild is None:
            return False
        if not self._allowed_channel_ids:
            return True
        return message.channel.id in self._allowed_channel_ids

    async def _add_reaction(self, message: discord.Message, emoji: str) -> None:
        """Add a reaction to a message, ignoring errors.

        Args:
            message: Message to react to
            emoji: Emoji to add as reaction
        """
        with contextlib.suppress(Exception):
            await message.add_reaction(emoji)

    async def _remove_reaction(self, message: discord.Message, emoji: str) -> None:
        """Remove a reaction from a message, ignoring errors.

        Args:
            message: Message to remove reaction from
            emoji: Emoji to remove
        """
        try:
            if self.bot.user is not None:
                await message.remove_reaction(emoji, self.bot.user)
            else:
                await message.clear_reaction(emoji)
        except Exception:
            pass

    async def _resolve_message_reference(
        self, reference: discord.MessageReference, channel: discord.abc.Messageable
    ) -> discord.Message | None:
        """Resolve a message reference to an actual message.

        Args:
            reference: Message reference to resolve
            channel: Channel to fetch message from if needed

        Returns:
            Resolved message, or None if resolution failed
        """
        # Try using the resolved attribute first (cached)
        resolved = getattr(reference, "resolved", None)
        if isinstance(resolved, discord.Message):
            return resolved

        # Fall back to fetching by ID
        message_id = getattr(reference, "message_id", None)
        if message_id:
            try:
                return await channel.fetch_message(message_id)
            except Exception:
                pass

        return None

    async def _find_direct_reply(self, base: discord.Message) -> discord.Message | None:
        """Find the earliest message that directly replies to the given message.

        Scans messages after the base message up to the configured scan limit
        and returns the first message whose reference points to the base message.

        Args:
            base: Message to find reply to

        Returns:
            First message that replies to base, or None if not found
        """
        try:
            async for msg in base.channel.history(limit=self._scan_limit, after=base.created_at, oldest_first=True):  # type: ignore[attr-defined]
                ref = getattr(msg, "reference", None)
                if ref and getattr(ref, "message_id", None) == base.id:
                    return msg
        except Exception:
            pass
        return None

    async def _collect_ancestor_messages(self, start: discord.Message, seen: set[int]) -> list[discord.Message]:
        """Collect all ancestor messages by traversing reply references backward.

        Args:
            start: Message to start from
            seen: Set to track visited message IDs (updated in-place)

        Returns:
            List of ancestor messages in order from root to start
        """
        ancestors = []
        current = start

        while current and current.id not in seen:
            seen.add(current.id)
            ancestors.append(current)

            ref = getattr(current, "reference", None)
            if not ref:
                break

            current = await self._resolve_message_reference(ref, start.channel)
            if current is None:
                break

        ancestors.reverse()  # Return in order: root -> start
        return ancestors

    async def _collect_descendant_messages(self, start: discord.Message, seen: set[int]) -> list[discord.Message]:
        """Collect all descendant messages by traversing replies forward.

        Args:
            start: Message to start from
            seen: Set to track visited message IDs (updated in-place)

        Returns:
            List of descendant messages in order from start to leaf
        """
        descendants: list[discord.Message] = []
        current = start

        while True:
            next_message = await self._find_direct_reply(current)
            if not next_message or next_message.id in seen:
                break

            descendants.append(next_message)
            seen.add(next_message.id)
            current = next_message

        return descendants

    async def _collect_chain_images(self, start: discord.Message) -> list[ChainImage]:
        """Collect all image attachments from a reply chain.

        Traverses both backward (ancestors) and forward (descendants) from the
        start message, collecting all image attachments up to the configured
        maximum frame count.

        Args:
            start: Message in the chain to start collection from

        Returns:
            Attachments and their zoom metadata in chain order
        """
        seen: set[int] = set()

        # Collect backward to root
        ancestors = await self._collect_ancestor_messages(start, seen)

        # Collect forward to leaf
        descendants = await self._collect_descendant_messages(start, seen)

        # Combine into full chain
        chain = ancestors + descendants

        async def download(attachment, own, command):
            try:
                return ChainImage(await attachment.read(), attachment.filename if own else "", command)
            except Exception:
                _log.debug("Could not download attachment %s", attachment.id)
                return None

        # Bound concurrent reads and preserve reply order even if a later
        # attachment finishes first. Failed reads do not consume frame slots.
        pending = []
        for i, message in enumerate(chain):
            own = self.bot.user is not None and message.author.id == self.bot.user.id
            command = (chain[i - 1].content or "").strip() if own and i else ""
            pending.extend((a, own, command) for a in message.attachments if _is_image_attachment(a))
        images: list[ChainImage] = []
        while pending and len(images) < self._max_frames:
            count = min(4, self._max_frames - len(images))
            batch = await asyncio.gather(*(download(*args) for args in pending[:count]))
            images.extend(item for item in batch if item is not None)
            del pending[:count]
        return images

    def _scale_images(self, images: list[Image.Image], max_side: int | None = None) -> list[Image.Image]:
        """Scale images to fit within maximum dimension constraints.

        Args:
            images: List of images to scale

        Returns:
            List of scaled images
        """
        if not images:
            return []

        max_side = max_side or self._max_side_px
        scaled = []
        for image in images:
            width, height = image.size
            max_dimension = max(width, height)

            if max_dimension > max_side:
                scale = max_side / float(max_dimension)
            else:
                scale = 1.0

            new_width = max(1, round(width * scale))
            new_height = max(1, round(height * scale))

            scaled_image = image.resize((new_width, new_height), Image.LANCZOS)
            scaled.append(scaled_image)

        return scaled

    def _create_uniform_canvas(self, images: list[Image.Image]) -> list[Image.Image]:
        """Center all images on uniform-sized canvases.

        Creates canvases sized to the maximum width/height across all images,
        centers each image on its canvas with a black background.

        Args:
            images: List of images to place on canvases

        Returns:
            List of images on uniform-sized canvases
        """
        if not images:
            return []

        # Find maximum dimensions
        max_width = max(img.width for img in images)
        max_height = max(img.height for img in images)

        # Center each image on a uniform canvas
        canvases = []
        for image in images:
            canvas = Image.new("RGBA", (max_width, max_height), CANVAS_BACKGROUND_COLOR)
            x_offset = (max_width - image.width) // 2
            y_offset = (max_height - image.height) // 2
            canvas.paste(image, (x_offset, y_offset), image)

            # Convert to RGB for GIF encoding
            canvases.append(canvas.convert("RGB"))

        return canvases

    def _decode_chain(self, image_blobs: list[ChainImage], max_side: int):
        scaled = []
        moves = []
        previous = None
        previous_size = (0, 0)
        for item in image_blobs:
            try:
                with Image.open(io.BytesIO(item.data)) as source:
                    image = ImageOps.exif_transpose(source).convert("RGBA")
                    scaled.append(self._scale_images([image], max_side)[0])
            except Exception:
                previous = None
                continue
            moves.append(_transition(item, previous, previous_size) if previous else None)
            previous, previous_size = item, image.size

        frames = self._create_uniform_canvas(scaled)
        return frames, [image.size for image in scaled], moves

    def _prepare_frames(self, image_blobs: list[ChainImage]) -> list[Image.Image]:
        frames, sizes, moves = self._decode_chain(image_blobs, self._max_side_px)
        count = min(12, 48 // max(1, sum(move is not None for move in moves)))
        return [frame for frame, _ in self._animation_frames(frames, sizes, moves, count)]

    @staticmethod
    def _animation_frames(frames, sizes, moves, count):
        # Stream a transition at a time so video memory stays bounded.
        for i, (frame, move) in enumerate(zip(frames, moves, strict=True)):
            if move is not None:
                reverse = move == "out"
                index = i if reverse else i - 1
                wide, close = frames[index], frames[i - 1 if reverse else i]
                w, h = sizes[index]
                dx, dy = (wide.width - w) // 2, (wide.height - h) // 2
                left, top, right, bottom = (0.25, 0.25, 0.75, 0.75) if reverse else move
                box = (dx + left * w, dy + top * h, dx + right * w, dy + bottom * h)
                for tween in _zoom_frames(wide, close, box, sizes[i - 1 if reverse else i], count, reverse):
                    yield tween, False
            yield frame, True

    def _encode_video(self, frames, sizes, moves, limit: int) -> bytes:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("FFmpeg is required for vid")
        hold = max(1, round(self._frame_ms * VIDEO_FPS / 1000))
        length = len(frames) * hold + sum(m is not None for m in moves) * VIDEO_TWEENS
        width, height = frames[0].size
        # Reserve container overhead and one second of VBV buffer. Keep
        # resolution and cadence fixed even for the longest allowed chain.
        rate = min(12_000_000, int(limit * 8 * 0.92 / (length / VIDEO_FPS + 1)))
        if rate < 1000:
            return b""
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "chain.mp4"
            args = [
                ffmpeg,
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(VIDEO_FPS),
                "-i",
                "pipe:0",
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-maxrate",
                str(rate),
                "-bufsize",
                str(rate),
                "-movflags",
                "+faststart",
                str(output),
            ]
            with subprocess.Popen(args, stdin=subprocess.PIPE) as encoder:
                try:
                    with encoder.stdin as pipe:
                        for frame, endpoint in self._animation_frames(frames, sizes, moves, VIDEO_TWEENS):
                            pixels = frame.tobytes()
                            for _ in range(hold if endpoint else 1):
                                pipe.write(pixels)
                    if encoder.wait(timeout=60):
                        raise RuntimeError("Video encoder failed")
                finally:
                    if encoder.poll() is None:
                        encoder.kill()
            return output.read_bytes() if output.stat().st_size <= limit else b""

    def _resize_frames(self, frames: list[Image.Image], scale: float) -> list[Image.Image]:
        """Resize all frames by a scale factor.

        Args:
            frames: Frames to resize
            scale: Scale factor (1.0 = no change)

        Returns:
            Resized frames, or original frames if scale is approximately 1.0
        """
        if scale >= SCALE_THRESHOLD:
            return frames

        width, height = frames[0].size
        new_width = max(1, int(width * scale))
        new_height = max(1, int(height * scale))

        return [frame.resize((new_width, new_height), Image.LANCZOS) for frame in frames]

    def _encode_gif(self, frames: list[Image.Image], palette_size: int, cache=None) -> bytes:
        """Encode frames as an animated GIF with palette quantization.

        Args:
            frames: Frames to encode
            palette_size: Number of colors in palette (lower = smaller file)

        Returns:
            Encoded GIF as bytes
        """
        # A smaller frame subset can reuse the exact same palettes. Frame
        # identities are stable while the current resized list is alive.
        if cache is None:
            cache = {}

        def quantize(frame):
            key = (frame.size, palette_size, hashlib.sha256(frame.tobytes()).digest())
            cached = self._cache.get(key)
            if cached is not None:
                size = int.from_bytes(cached[:2], "big")
                indexed = Image.frombytes("P", frame.size, cached[2 + size :])
                indexed.putpalette(cached[2 : 2 + size])
                return indexed
            indexed = frame.quantize(colors=palette_size, method=Image.Quantize.MEDIANCUT)
            palette = bytes(indexed.getpalette())
            self._cache.put(key, len(palette).to_bytes(2, "big") + palette + indexed.tobytes())
            return indexed

        missing = [frame for frame in frames if (id(frame), palette_size) not in cache]
        for frame, indexed in zip(missing, _FRAME_POOL.map(quantize, missing), strict=True):
            cache[id(frame), palette_size] = indexed
        quantized = [cache[id(frame), palette_size] for frame in frames]

        buffer = io.BytesIO()
        quantized[0].save(
            buffer,
            format="GIF",
            save_all=True,
            append_images=quantized[1:],
            duration=[frame.info.get("duration", self._frame_ms) for frame in frames],
            loop=0,
            optimize=False,  # Disable optimize for stability
            disposal=2,
        )
        buffer.seek(0)
        return buffer.getvalue()

    async def _build_gif_bytes(self, frames: list[Image.Image]) -> bytes:
        """Build a GIF from frames in a worker thread (encoding is CPU-heavy)."""
        return await asyncio.to_thread(self._build_gif_bytes_sync, frames)

    def _build_gif_bytes_sync(self, frames: list[Image.Image], limit: int | None = None) -> bytes:
        """Build a GIF from frames, trying compression strategies to fit size limit.

        Attempts multiple combinations of scaling, frame dropping, and palette
        reduction to produce a GIF under the configured size limit. Can run
        dozens of full encodes, so this must not run on the event loop.

        Args:
            frames: Prepared frames to encode

        Returns:
            Encoded GIF bytes, or empty bytes if encoding failed
        """
        if not frames:
            return b""

        # Try progressively aggressive compression strategies
        has_motion = any("duration" in frame.info for frame in frames)
        for scale in SCALE_FACTORS:
            cache = {}
            resized_frames = self._resize_frames(frames, scale)

            for drop_rate in FRAME_DROPS:
                # Thin motion first, preserving every actual edit in zoom chains.
                sampled_frames = [
                    frame
                    for i, frame in enumerate(resized_frames)
                    if i % drop_rate == 0 or (has_motion and "duration" not in frame.info)
                ]

                # Ensure at least one frame
                if not sampled_frames:
                    sampled_frames = [resized_frames[-1]]

                for palette_size in PALETTE_SIZES:
                    try:
                        gif_data = self._encode_gif(sampled_frames, palette_size, cache)

                        if len(gif_data) <= (limit or self._max_bytes):
                            return gif_data
                    except Exception:
                        _log.debug(
                            "Failed to encode GIF with scale=%.2f, drop=%d, palette=%d", scale, drop_rate, palette_size
                        )
                        continue

        # Last resort: single frame with most aggressive compression
        _log.warning("All compression strategies failed, using fallback")
        try:
            smallest_frames = self._resize_frames(frames, SCALE_FACTORS[-1])
            single_frame = [smallest_frames[-1]]
            return self._encode_gif(single_frame, PALETTE_SIZES[-1])
        except Exception:
            _log.error("Failed to encode fallback GIF")
            return b""

    def _validate_gif_request(self, message: discord.Message) -> bool:
        """Validate that a message is a valid animation request.

        Args:
            message: Message to validate

        Returns:
            True if the message is a valid animation request
        """
        if message.author.bot:
            return False

        if not message.guild:
            return False

        if not self._in_allowed_channel(message):
            return False

        if (message.content or "").strip().lower() not in {"gif", "vid"}:
            return False

        return message.reference is not None

    async def _get_target_message(self, message: discord.Message) -> discord.Message | None:
        """Get the target message from a reply reference.

        Args:
            message: Message containing the reference

        Returns:
            Target message, or None if resolution failed
        """
        reference = message.reference
        if not reference:
            return None

        return await self._resolve_message_reference(reference, message.channel)

    def _render_chain(self, items: list[ChainImage], limit: int, video: bool = False) -> bytes | None:
        # Re-read the live chain before lookup. Edits, deletions and branches
        # must not replay stale output, even when the target message is unchanged.
        key = (
            video,
            limit,
            self._max_side_px,
            self._frame_ms,
            tuple((hashlib.sha256(item.data).digest(), item.filename, item.command) for item in items),
        )
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if video:
            frames, sizes, moves = self._decode_chain(items, VIDEO_MAX_SIDE)
            if not frames:
                return None
            data = self._encode_video(frames, sizes, moves, limit)
        else:
            frames = self._prepare_frames(items)
            if not frames:
                return None
            data = self._build_gif_bytes_sync(frames, limit)
        if data and len(data) <= limit:
            self._cache.put(key, data)
            return data
        return b""

    async def _create_and_send_animation(
        self, message: discord.Message, target: discord.Message, *, video: bool = False
    ) -> None:
        """Create a GIF or video from a reply chain and send it.

        Args:
            message: Command message that triggered the request
            target: Target message in the reply chain
        """
        uploading = False
        extension = "mp4" if video else "gif"
        await self._add_reaction(message, THINKING_EMOJI)

        try:
            # Collect images from the chain
            image_blobs = await self._collect_chain_images(target)
            if not image_blobs:
                await message.reply("No images found in the reply chain.", mention_author=False)
                return

            limit = getattr(message.guild, "filesize_limit", None) or self._max_bytes
            if self._explicit_limit:
                limit = min(limit, self._max_bytes)
            if video:
                data = await asyncio.get_running_loop().run_in_executor(
                    _VIDEO_POOL, self._render_chain, image_blobs, limit, True
                )
            else:
                data = await asyncio.to_thread(self._render_chain, image_blobs, limit)
            if data is None:
                await message.reply("Could not decode images from the reply chain.", mention_author=False)
                return

            if not data:
                await message.reply(
                    f"Failed to build {extension.upper()} within the upload limit.", mention_author=False
                )
                return

            with contextlib.closing(discord.File(io.BytesIO(data), filename=f"reply_chain.{extension}")) as attachment:
                uploading = True
                await message.reply(file=attachment, mention_author=False)

        except Exception as exc:
            _log.exception("%s chain creation failed: %s", extension, exc)
            if uploading:
                return  # The upload may have succeeded despite a lost acknowledgement.
            with contextlib.suppress(Exception):
                await message.reply(f"Error creating {extension.upper()} from reply chain.", mention_author=False)
        finally:
            await self._remove_reaction(message, THINKING_EMOJI)

    @commands.Cog.listener("on_message")
    async def on_message(self, message: discord.Message) -> None:
        """Listen for bare gif and vid replies.

        Args:
            message: Message received from Discord
        """
        if not self._validate_gif_request(message):
            return

        target = await self._get_target_message(message)
        if target is None:
            return

        await self._create_and_send_animation(message, target, video=message.content.strip().lower() == "vid")


async def setup(bot: commands.Bot) -> None:
    """Set up the GIF reply chain cog.

    Args:
        bot: Discord bot instance
    """
    await bot.add_cog(GifReplyChainCog(bot))
