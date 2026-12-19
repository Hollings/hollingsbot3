"""Image generation cog for Discord bot.

This cog handles all image generation commands, including:
- Text-to-image generation via multiple providers (Flux, Stable Diffusion, etc.)
- Image-to-image transformations (upscaling, outpainting)
- Cost tracking and rate limiting per user
- Batch generation and prompt enhancement

Commands are triggered by prefixes (e.g., !flux, !sd) which route to different
generation backends. Image generation is offloaded to Celery workers to prevent
blocking the bot.

Configuration is loaded from image_gen_config.json and environment variables.
See docs/CONFIGURATION.md for details.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import random
import re
from contextlib import suppress
from dataclasses import dataclass, field, replace
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Any

import discord
import emoji
from discord.ext import commands

from hollingsbot import prompt_db
from hollingsbot.caption import add_caption
from hollingsbot.cost_tracking import CostTracker, validate_amount
from hollingsbot.image_prompt_rewriter import rewrite_image_prompts
from hollingsbot.jev.zoom import zoom_crop
from hollingsbot.prompt_db import bulk_add_prompts, init_db
from hollingsbot.settings import parse_id_set
from hollingsbot.tasks import generate_image  # celery task
from hollingsbot.text_generators import get_text_generator
from hollingsbot.utils.celery_utils import RemoteOutcomeUnknown, run_task
from hollingsbot.utils.image_utils import compress_image_to_fit
from hollingsbot.utils.outpaint_utils import create_outpaint_images

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping

__all__ = ["ImageGenCog"]

_log = logging.getLogger(__name__)

# Configuration
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "image_gen_config.json"

# Reaction emojis
THINKING = "\N{THINKING FACE}"
SUCCESS = "\N{WHITE HEAVY CHECK MARK}"
FAILURE = "\N{CROSS MARK}"

# Discord file size limits
_MAX_DISCORD_FILESIZE = 25 * 2**20  # 25 MiB (fallback)
_DEFAULT_FILESIZE_LIMIT = 8 * 2**20  # 8 MiB default
_COMPRESSION_SAFETY_FACTOR = 0.95

# Generation defaults
_DEFAULT_OUTPAINT_PROMPT_TIMEOUT = 30.0
_DEFAULT_CELERY_POLL_INTERVAL = 0.5
_HISTORY_SEARCH_LIMIT = 10
_MAX_FILENAME_LENGTH = 32
_MAX_ZOOM_STEPS = 10
_MAX_PROMPT_LENGTH = 10000  # Maximum allowed prompt length to prevent abuse


# ============================================================================
# Utility Functions
# ============================================================================


def detect_mime_type(data: bytes) -> str:
    """
    Detect the MIME type of image data by examining magic bytes.

    Args:
        data: Raw image bytes

    Returns:
        MIME type string (e.g., 'image/png', 'image/jpeg')
    """
    try:
        if data.startswith(b"\x89PNG"):
            return "image/png"
        if data.startswith(b"\xff\xd8"):
            return "image/jpeg"
        if data.startswith(b"RIFF") and len(data) > 12 and data[8:12] == b"WEBP":
            return "image/webp"
        if data.startswith(b"BM"):
            return "image/bmp"
    except Exception:
        pass
    return "application/octet-stream"


def detect_image_extension(data: bytes) -> str:
    """
    Detect the file extension for image data by examining magic bytes.

    Args:
        data: Raw image bytes

    Returns:
        File extension without dot (e.g., 'png', 'jpg')
    """
    try:
        if data.startswith((b"GIF87a", b"GIF89a")):
            return "gif"
        if data.startswith(b"\x89PNG"):
            return "png"
        if data.startswith(b"\xff\xd8"):
            return "jpg"
        if data.startswith(b"RIFF") and len(data) > 12 and data[8:12] == b"WEBP":
            return "webp"
        if data.startswith(b"BM"):
            return "bmp"
    except Exception:
        pass
    return "png"


def bytes_to_data_url(data: bytes) -> str:
    """
    Convert image bytes to a data URL for embedding in JSON.

    Args:
        data: Raw image bytes

    Returns:
        Data URL string (e.g., 'data:image/png;base64,...')
    """
    mime_type = detect_mime_type(data)
    b64_data = base64.b64encode(data).decode("ascii")
    return f"data:{mime_type};base64,{b64_data}"


def bytes_list_to_data_urls(images: list[bytes]) -> list[str]:
    """
    Convert a list of image bytes to data URLs.

    Args:
        images: List of raw image bytes

    Returns:
        List of data URL strings
    """
    return [bytes_to_data_url(img) for img in images]


@dataclass(frozen=True)
class GeneratorSpec:
    """Configuration for a specific image generator."""

    api: str
    model: str
    mode: str = "generate"  # "generate", "edit", or "outpaint"
    zoom_in: bool = False
    zoom_tag: str = ""  # Per-request attachment metadata, never a provider option.
    rewrite_prompt: bool = False
    price_per_image: float | None = None
    quality: str = "medium"  # For OpenAI: "low", "medium", "high"
    aspect_ratio: str | None = None  # For OpenAI: "1:1", "3:2", "2:3", etc.
    default_prompt: str | None = None  # Default prompt if user provides none
    model_options: dict | None = None  # Extra model-specific options (go_fast, safety_tolerance, etc.)
    fallback: GeneratorSpec | None = None  # Tried if this generator raises (refusal, timeout, API error)


@dataclass
class _ImageRequestProgress:
    next_zoom: tuple[discord.Message, bytes] | None = None
    prompt_ids: list[int] = field(default_factory=list)
    working_reactions: set[str] = field(default_factory=lambda: {THINKING})


_SPEC_KNOWN_KEYS = frozenset(
    {
        "api",
        "model",
        "mode",
        "rewrite_prompt",
        "price_per_image",
        "quality",
        "aspect_ratio",
        "default_prompt",
        "zoom_in",
    }
)


def spec_from_dict(
    raw: Mapping[str, Any],
    *,
    parent: GeneratorSpec | None = None,
    prefixes: Mapping[str, Mapping[str, Any]] | None = None,
    _ref_chain: tuple[str, ...] = (),
) -> GeneratorSpec:
    """Build a GeneratorSpec from a config dict.

    Keys outside the known GeneratorSpec fields become ``model_options``. A
    ``fallback`` is either:

    - a nested dict, parsed recursively; it inherits ``mode`` and ``quality`` from
      its parent unless it overrides them, so a config only has to say what differs.
    - a string naming another prefix (e.g. ``"edit low:"``), resolved against
      *prefixes*. That prefix's spec is used as-is - including its own fallback
      chain - so the two stay in sync. Unknown or circular references are logged
      and dropped rather than breaking the whole config.

    ``price_per_image`` is never inherited: the user is charged the prefix's price
    regardless of which generator ends up producing the image.
    """
    spec_kwargs: dict[str, Any] = {k: v for k, v in raw.items() if k in _SPEC_KNOWN_KEYS}
    extra_opts = {k: v for k, v in raw.items() if k not in _SPEC_KNOWN_KEYS and k != "fallback"}
    if extra_opts:
        spec_kwargs["model_options"] = extra_opts
    if parent is not None:
        spec_kwargs.setdefault("mode", parent.mode)
        spec_kwargs.setdefault("quality", parent.quality)
    spec = GeneratorSpec(**spec_kwargs)
    if not isinstance(spec.rewrite_prompt, bool):
        raise ValueError("rewrite_prompt must be a boolean")
    if not all(isinstance(value, str) and value.strip() for value in (spec.api, spec.model)):
        raise ValueError("Image generator api and model must be non-empty strings")
    if spec.mode not in {"generate", "edit", "outpaint"}:
        raise ValueError(f"Unknown image generator mode: {spec.mode}")
    if spec.price_per_image is not None:
        validate_amount(spec.price_per_image)
    fallback_raw = raw.get("fallback")
    if isinstance(fallback_raw, dict):
        fallback = spec_from_dict(fallback_raw, parent=spec, prefixes=prefixes, _ref_chain=_ref_chain)
        spec = replace(spec, fallback=fallback)
    elif isinstance(fallback_raw, str):
        name = fallback_raw.strip()
        target = (prefixes or {}).get(name)
        if name in _ref_chain:
            _log.error("Circular image-gen fallback %s; dropping it", " -> ".join((*_ref_chain, name)))
        elif not isinstance(target, dict):
            _log.error("Image-gen fallback references unknown prefix %r; dropping it", name)
        else:
            fallback = spec_from_dict(target, prefixes=prefixes, _ref_chain=(*_ref_chain, name))
            spec = replace(spec, fallback=fallback)
    return spec


def build_prefix_map(raw_prefixes: Mapping[str, Mapping[str, Any]]) -> dict[str, GeneratorSpec]:
    """Parse every prefix entry, resolving prefix-name fallback references between them."""
    prefixes = {prefix.strip(): raw for prefix, raw in raw_prefixes.items()}
    return {prefix: spec_from_dict(raw, prefixes=prefixes, _ref_chain=(prefix,)) for prefix, raw in prefixes.items()}


# ============================================================================
# Main Cog
# ============================================================================


class ImageGenCog(commands.Cog):
    """
    Discord cog for image generation, editing, and outpainting.

    Supports multiple image generation APIs with configurable prefixes,
    rate limiting, and multiple generation modes.
    """

    _SEED_RE = re.compile(r"^\{\s*(\d+)\s*}", re.ASCII)
    _LIST_RE = re.compile(r"<([^<>]+)>", re.ASCII)

    def __init__(
        self,
        bot: commands.Bot,
        *,
        config: Mapping[str, Mapping[str, str]] | None = None,
        config_path: Path | None = None,
        task_runner: Callable[..., Awaitable[str]] | None = None,
    ) -> None:
        self.bot = bot
        init_db()

        self._allowed_channel_ids: set[int] = parse_id_set(os.getenv("STABLE_DIFFUSION_CHANNEL_IDS"))

        # Optional separate allowlist for the "edit:" command specifically.
        # If set, messages starting with "edit:" are also allowed in these channels
        # in addition to any general image channels above.
        self._edit_channel_ids: set[int] = parse_id_set(os.getenv("EDIT_CHANNEL_IDS"))

        allow_str = os.getenv("STABLE_DIFFUSION_ALLOW_DMS", "1").strip().lower()
        self._allow_dms: bool = allow_str in {"1", "true", "yes", "on"}

        if config is not None:
            self._prefix_map: dict[str, GeneratorSpec] = build_prefix_map(config)
            self._cfg_path: Path | None = None
            self._cfg_mtime: float = 0.0
            self._daily_free_budget: float = 0.50  # Default
            self._default_price: float = 0.03  # Default
        else:
            self._cfg_path = config_path or _DEFAULT_CONFIG_PATH
            self._cfg_mtime = 0.0
            self._prefix_map = {}
            self._daily_free_budget = 0.50  # Will be overridden by config
            self._default_price = 0.03  # Will be overridden by config
            self._reload_config()

        # Initialize cost tracker
        self._cost_tracker = CostTracker(str(prompt_db.DB_PATH), self._daily_free_budget)

        self._run_task = task_runner or self._default_celery_runner
        self._pending: set[asyncio.Task[None]] = set()

    def _reload_config(self) -> None:
        if self._cfg_path is None:
            return
        try:
            mtime = self._cfg_path.stat().st_mtime
        except FileNotFoundError:
            if self._prefix_map:
                _log.warning("Config file vanished; keeping last-known map.")
            return
        if mtime == self._cfg_mtime:
            return
        try:
            raw_cfg: dict = json.loads(self._cfg_path.read_text("utf8"))
            # Validate the entire replacement before changing any live state.
            daily_free_budget = validate_amount(raw_cfg.get("daily_free_budget", 0.50))
            default_price = validate_amount(raw_cfg.get("default_price_per_image", 0.03))
            prefix_map = build_prefix_map(
                {
                    key: spec
                    for key, spec in raw_cfg.items()
                    if key not in ("daily_free_budget", "default_price_per_image") and isinstance(spec, dict)
                }
            )
        except Exception as exc:
            _log.exception("Failed to parse %s: %s; keeping old config", self._cfg_path, exc)
            return

        # Extract global config values
        self._daily_free_budget = daily_free_budget
        self._default_price = default_price
        self._prefix_map = prefix_map

        # Update cost tracker with new budget
        if hasattr(self, "_cost_tracker"):
            self._cost_tracker.daily_free_budget = self._daily_free_budget

        self._cfg_mtime = mtime
        _log.info(
            "Reloaded image-generator config (%d prefixes, budget=$%.2f, default_price=$%.3f).",
            len(self._prefix_map),
            self._daily_free_budget,
            self._default_price,
        )

    def _format_model_listing(self) -> str:
        self._reload_config()
        if not self._prefix_map:
            return "No image generators are configured."
        lines: list[str] = ["Available image generators:"]
        for prefix, spec in sorted(self._prefix_map.items()):
            prefix_display = f"`{prefix}`" if prefix else "(default)"
            mode_display = f" / mode={spec.mode}" if getattr(spec, "mode", "generate") != "generate" else ""
            price = spec.price_per_image if spec.price_per_image is not None else self._default_price
            price_display = f" / ${price:.4f}".rstrip("0") if 0 < price < 0.01 else f" / ${price:.2f}"
            chain: list[str] = []
            fallback = spec.fallback
            while fallback is not None:
                chain.append(f"{fallback.api} / {fallback.model}")
                fallback = fallback.fallback
            fallback_display = f" (falls back to {', then '.join(chain)})" if chain else ""
            processing_display = " / prompt processing with Claude Opus" if spec.rewrite_prompt else ""
            lines.append(
                f"- {prefix_display}: {spec.api} / {spec.model}{mode_display}{price_display}"
                f"{processing_display}{fallback_display}"
            )
        lines.append(f"\nDM support: {'enabled' if self._allow_dms else 'disabled'}")
        allowlist_desc = (
            "all guild channels"
            if not self._allowed_channel_ids
            else f"{len(self._allowed_channel_ids)} whitelisted channel(s)"
        )
        lines.append(f"Guild scope: {allowlist_desc}")
        if self._edit_channel_ids:
            lines.append(f"Edit scope: {len(self._edit_channel_ids)} whitelisted channel(s)")
        return "\n".join(lines)

    async def cog_unload(self) -> None:
        for task in self._pending:
            task.cancel()
        await asyncio.gather(*self._pending, return_exceptions=True)

    async def _default_celery_runner(
        self,
        prompt_id: int,
        api: str,
        model: str,
        prompt: str,
        seed: int | None,
        *,
        image_input: list[bytes] | None = None,
        mask: bytes | None = None,
        output_format: str | None = None,
        quality: str = "medium",
        aspect_ratio: str | None = None,
        model_options: dict | None = None,
        poll_interval: float = _DEFAULT_CELERY_POLL_INTERVAL,
        timeout: float = 300.0,
    ) -> str | list[str]:
        """
        Launch an image-generation task via Celery and poll for results.

        Args:
            prompt_id: Database ID for this prompt
            api: Image generation API name
            model: Model identifier
            prompt: Text prompt for generation
            seed: Random seed (optional)
            image_input: Input images for edit/outpaint modes
            mask: Mask image for inpainting/outpainting
            output_format: Desired output format
            quality: Quality level for OpenAI ('low', 'medium', 'high')
            aspect_ratio: Aspect ratio for OpenAI ('1:1', '3:2', '2:3', etc.)
            model_options: Extra model-specific options
            poll_interval: Seconds between result checks
            timeout: Maximum time to wait for result in seconds (default 5 min)

        Returns:
            File path(s) or base64-encoded image data

        Raises:
            TimeoutError: If task doesn't complete within timeout
            RuntimeError: If Celery task fails
        """
        # Convert images to data URLs for JSON serialization
        payload_images = bytes_list_to_data_urls(image_input) if image_input else None
        payload_mask = bytes_to_data_url(mask) if mask else None

        return await run_task(
            generate_image,
            (prompt_id, api, model, prompt, seed),
            kwargs={
                "image_input": payload_images,
                "mask": payload_mask,
                "output_format": output_format,
                "quality": quality,
                "aspect_ratio": aspect_ratio,
                "model_options": model_options,
            },
            queue="image",
            timeout=timeout,
            poll_interval=poll_interval,
        )

    async def _react(self, msg: discord.Message, emoji: str, *, remove: bool = False) -> None:
        """
        Add or remove a reaction from a message.

        Args:
            msg: Discord message to react to
            emoji: Emoji string or Unicode character
            remove: If True, remove the reaction instead of adding it
        """
        try:
            if remove:
                # Remove only the bot's own reaction to avoid requiring
                # Manage Messages permission (clear_reaction clears all).
                if self.bot.user is not None:
                    await msg.remove_reaction(emoji, self.bot.user)
                else:
                    await msg.clear_reaction(emoji)
            else:
                await msg.add_reaction(emoji)
        except discord.HTTPException:
            _log.debug("Could not %s reaction %s on %s", "remove" if remove else "add", emoji, msg.id)

    async def _get_thematic_emoji(self, prompt: str) -> str:
        """
        Get a thematic emoji for an image generation prompt using Claude Haiku.

        Args:
            prompt: The image generation prompt

        Returns:
            A single emoji string, or THINKING as fallback
        """
        try:
            generator = get_text_generator("anthropic", "claude-haiku-4-5")
            response = await asyncio.wait_for(
                generator.generate(
                    f"Return exactly one emoji shortcode that fits this image prompt. Use Discord format like :fire: or :art:. Just the shortcode, nothing else.\n\nPrompt: {prompt}",
                    temperature=0.7,
                ),
                timeout=3.0,
            )
            shortcode = response.strip()
            _log.info("Haiku returned shortcode: %r for prompt: %s", shortcode, prompt[:50])
            # Ensure it's in :name: format
            if not shortcode.startswith(":"):
                shortcode = f":{shortcode}"
            if not shortcode.endswith(":"):
                shortcode = f"{shortcode}:"
            _log.info("Normalized shortcode: %r", shortcode)
            # Convert shortcode to unicode emoji
            unicode_emoji = emoji.emojize(shortcode, language="alias")
            _log.info("After emojize: %r (changed=%s)", unicode_emoji, unicode_emoji != shortcode)
            # Check if conversion succeeded (emojize returns input unchanged if not found)
            if unicode_emoji != shortcode and len(unicode_emoji) <= 8:
                return unicode_emoji
            _log.info("Emoji conversion failed, falling back to THINKING")
        except Exception as exc:
            _log.warning("Failed to get thematic emoji: %s", exc)
        return THINKING

    async def _send_error_message(
        self,
        message: discord.Message,
        error_text: str,
        *,
        reply_to: discord.Message | None = None,
    ) -> None:
        """
        Send an error message, attempting to reply first, then falling back to channel send.

        Args:
            message: Original message that triggered the error
            error_text: Error message to send
            reply_to: Message to reply to (defaults to original message)
        """
        target = reply_to or message
        try:
            await target.reply(error_text, mention_author=False)
        except Exception:
            await message.channel.send(error_text)

    async def _gather_attachment_images(self, message: discord.Message) -> list[bytes]:
        """
        Collect all image attachments from a Discord message.

        Args:
            message: Discord message to extract images from

        Returns:
            List of image bytes
        """
        collected: list[bytes] = []
        for att in message.attachments:
            ct = (att.content_type or "").lower()
            is_image = ct.startswith("image/") or att.filename.lower().endswith(
                (".png", ".jpg", ".jpeg", ".webp", ".bmp")
            )
            if is_image:
                try:
                    collected.append(await att.read())
                except discord.HTTPException:
                    _log.debug("Could not download attachment %s", att.id)
        return collected

    def _split_prompt(self, content: str) -> tuple[str, GeneratorSpec] | None:
        """Return (prompt_without_prefix, spec) if content starts with a known prefix.
        Matching is case-insensitive for human-friendly prefixes like "edit:".
        """
        self._reload_config()
        content_l = content.lower()
        for prefix in sorted(self._prefix_map, key=len, reverse=True):
            if content_l.startswith(prefix.lower()):
                spec = self._prefix_map[prefix]
                suffix = content[len(prefix) :]
                if spec.zoom_in:
                    if suffix and not (suffix[0].isspace() or suffix.startswith(":")):
                        return None
                    suffix = re.sub(r"^\s*:?\s*(?:on\b\s*)?", "", suffix, flags=re.I)
                if prefix.lower() == "zoom out":
                    spec = replace(spec, zoom_tag="out")
                return suffix.lstrip(), spec
        return None

    async def _generate_outpaint_prompt(self, image_bytes: bytes) -> str:
        """
        Use an LLM to generate a descriptive prompt for outpainting.

        Args:
            image_bytes: Image to analyze

        Returns:
            Generated prompt text (or fallback "." on error)
        """
        try:
            mime_type = detect_mime_type(image_bytes)
            b64_data = base64.b64encode(image_bytes).decode("ascii")

            # Get LLM configuration from environment
            llm_provider = os.getenv("DEFAULT_LLM_PROVIDER", "anthropic").lower()
            llm_model = os.getenv("DEFAULT_LLM_MODEL", "claude-3-5-sonnet-20241022")
            generator = get_text_generator(llm_provider, llm_model)

            # Build message with image
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "Analyze this image and describe what a zoomed-out version of this scene "
                                "would look like. Focus on what surroundings, environment, or context would "
                                "naturally extend beyond the current frame. Be concise and descriptive "
                                "(1-2 sentences). Don't mention that this is a zoomed out version, just "
                                "describe the fuller scene."
                            ),
                        },
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": mime_type,
                                "data": b64_data,
                            },
                        },
                    ],
                }
            ]

            # Generate prompt using LLM
            prompt = await asyncio.wait_for(generator.generate(messages), timeout=_DEFAULT_OUTPAINT_PROMPT_TIMEOUT)

            _log.info("Generated outpaint prompt: %s", prompt)
            return prompt.strip()

        except Exception as exc:
            _log.warning("Failed to generate outpaint prompt: %s", exc)
            return "."  # Fallback to minimal prompt

    async def _get_aspect_ratio_for_prompt(self, prompt: str) -> str:
        """
        Use Claude to determine the best aspect ratio for an image generation prompt.

        Args:
            prompt: The image generation prompt

        Returns:
            Aspect ratio string (defaults to "3:2" on error)
        """
        valid_ratios = {"1:1", "2:3", "3:2", "16:9", "9:16"}
        default_ratio = "3:2"

        try:
            generator = get_text_generator("anthropic", "claude-haiku-4-5")

            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Select the optimal aspect ratio for this AI image generation prompt.\n\n"
                        f"Available ratios:\n"
                        f"- 1:1 = square (centered compositions, profile pics, symmetrical)\n"
                        f"- 2:3 = portrait/tall (people, buildings, standing figures)\n"
                        f"- 3:2 = landscape/wide (scenery, groups, horizontal subjects)\n"
                        f"- 16:9 = ultrawide cinematic (panoramas, epic vistas)\n"
                        f"- 9:16 = vertical/phone (TikTok, tall narrow scenes)\n\n"
                        f"Prompt: {prompt}\n\n"
                        f"Reply with ONLY the ratio. Nothing else."
                    ),
                }
            ]

            response = await asyncio.wait_for(generator.generate(messages), timeout=30.0)
            response_text = response.strip()

            # Extract ratio from response (may contain reasoning text)
            for valid in valid_ratios:
                if valid in response_text:
                    _log.info("Aspect ratio %s for '%s': %s", valid, prompt[:50], response_text)
                    return valid

            _log.warning("Invalid aspect ratio response '%s', using default %s", response_text, default_ratio)
            return default_ratio

        except Exception as exc:
            _log.warning("Failed to get aspect ratio: %s, using default %s", exc, default_ratio)
            return default_ratio

    def _build_filename(
        self,
        prompt: str,
        spec: GeneratorSpec,
        seed: int | None,
        *,
        max_len: int = _MAX_FILENAME_LENGTH,
    ) -> str:
        """
        Build a descriptive filename for generated images.

        Args:
            prompt: Generation prompt
            spec: Generator specification
            seed: Random seed
            max_len: Maximum length for prompt snippet

        Returns:
            Filename string
        """
        snippet = re.sub(r"[^A-Za-z0-9]+", "_", prompt).strip("_")
        if not snippet:
            snippet = "image"
        if len(snippet) > max_len:
            snippet = snippet[:max_len].rstrip("_")
        api_model = f"{spec.api}-{spec.model}".replace("/", "-")
        seed_part = str(seed) if seed is not None else "rand"
        return f"{spec.zoom_tag}{snippet}_{api_model}_seed_{seed_part}.png".lower()

    def _parse_seed_from_prompt(self, raw_prompt: str) -> tuple[str, int]:
        """
        Extract seed from prompt if present in {seed} format.

        Args:
            raw_prompt: Raw prompt text potentially containing seed

        Returns:
            Tuple of (prompt_without_seed, seed_value)
        """
        m_seed = self._SEED_RE.match(raw_prompt)
        if m_seed:
            seed = int(m_seed.group(1))
            prompt = raw_prompt[m_seed.end() :].lstrip()
            return prompt, seed
        return raw_prompt, random.randint(1, 1000)

    def _expand_prompt_list(self, raw_prompt: str) -> list[str]:
        """
        Expand prompt containing <a, b, c> syntax into multiple prompts.

        Args:
            raw_prompt: Prompt potentially containing list syntax

        Returns:
            List of expanded prompts
        """
        m_list = self._LIST_RE.search(raw_prompt)
        if not m_list:
            return [raw_prompt]

        items = [s.strip() for s in m_list.group(1).split(",") if s.strip()]
        if not items:
            return [raw_prompt]

        prefix = raw_prompt[: m_list.start()]
        suffix = raw_prompt[m_list.end() :]
        return [f"{prefix}{item}{suffix}".strip() for item in items]

    async def _collect_images_for_editing(
        self, message: discord.Message, *, search_history: bool = True
    ) -> tuple[list[bytes], discord.Message | None]:
        """
        Collect images from the message, its reply reference, and recent history.

        Args:
            message: Discord message to collect images from

        Returns:
            Tuple of (all_images, history_source_message)
        """
        # Collect from current message
        images = await self._gather_attachment_images(message)

        # Collect from replied-to message
        reply_images: list[bytes] = []
        if message.reference is not None:
            replied_msg: discord.Message | None = None
            resolved = getattr(message.reference, "resolved", None)
            if isinstance(resolved, discord.Message):
                replied_msg = resolved
            else:
                ref_id = getattr(message.reference, "message_id", None)
                if ref_id:
                    try:
                        replied_msg = await message.channel.fetch_message(ref_id)
                    except Exception:
                        replied_msg = None
            if replied_msg is not None:
                reply_images = await self._gather_attachment_images(replied_msg)

        # If no images yet, search recent history
        history_images: list[bytes] = []
        history_source: discord.Message | None = None
        if search_history and not images and not reply_images:
            try:
                async for prev_msg in message.channel.history(limit=_HISTORY_SEARCH_LIMIT, before=message):
                    history_images = await self._gather_attachment_images(prev_msg)
                    if history_images:
                        history_source = prev_msg
                        break
            except Exception:
                _log.debug("Failed to backfill images from history", exc_info=True)

        all_images = images + reply_images + history_images
        return all_images, history_source

    async def _prepare_outpaint(
        self,
        message: discord.Message,
        all_edit_images: list[bytes],
        needs_generated_prompt: bool,
        working_emoji: str = THINKING,
    ) -> tuple[list[str], list[bytes], bytes] | None:
        """
        Prepare images and prompt for outpaint mode.

        Args:
            message: Discord message (for error reporting)
            all_edit_images: Collected images
            needs_generated_prompt: Whether to generate prompt with LLM
            working_emoji: Emoji to remove on error

        Returns:
            Tuple of (prompts, prepared_images, mask) or None on error
        """
        try:
            prompts: list[str]
            if needs_generated_prompt:
                generated_prompt = await self._generate_outpaint_prompt(all_edit_images[0])
                prompts = [generated_prompt]
                _log.info("Using LLM-generated prompt for outpaint: %s", generated_prompt)
            else:
                prompts = []  # Will be filled by caller

            # Prepare outpaint images
            scaled_image, mask = create_outpaint_images(all_edit_images[0])
            return prompts, [scaled_image], mask

        except Exception as exc:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            _log.exception("Failed to prepare outpaint images: %s", exc)
            await self._send_error_message(message, f"Failed to prepare outpaint images: {exc}")
            return None

    def _load_generation_result(self, item: str) -> bytes:
        """
        Load a single generation result (from file path or base64 string).

        Args:
            item: File path or base64-encoded string

        Returns:
            Image bytes
        """
        path = Path(item)
        if path.exists():
            return path.read_bytes()
        return base64.b64decode(item)

    @staticmethod
    def _discard_generation_results(items: list[str]) -> None:
        for item in items:
            path = Path(item)
            # Base64 results also go through this path; only unlink files.
            with suppress(OSError):
                if path.is_absolute() and path.is_file():
                    path.unlink()

    async def _execute_generation_tasks(
        self,
        prompt_ids: list[int],
        prompts: list[str],
        spec: GeneratorSpec,
        seed: int,
        image_input: list[bytes] | None,
        mask: bytes | None,
        use_png_format: bool,
        aspect_ratio_override: str | None = None,
    ) -> list[tuple[str, list[bytes]] | Exception]:
        """
        Execute multiple generation tasks concurrently.

        Args:
            prompt_ids: Database IDs for prompts
            prompts: Text prompts
            spec: Generator specification
            seed: Random seed
            image_input: Input images for edit/outpaint
            mask: Mask for inpainting
            use_png_format: Whether to force PNG output
            aspect_ratio_override: Override aspect ratio (used for dynamic gpt-image aspect ratios)

        Returns:
            List of results (prompt, images) or exceptions
        """

        async def _run_with_spec(prompt_id: int, prompt: str, active: GeneratorSpec) -> list[bytes]:
            aspect_ratio = aspect_ratio_override if aspect_ratio_override else active.aspect_ratio
            result = await self._run_task(
                prompt_id,
                active.api,
                active.model,
                prompt,
                seed,
                image_input=image_input,
                mask=mask,
                output_format=(active.model_options or {}).get("output_format") or ("png" if use_png_format else None),
                quality=active.quality,
                aspect_ratio=aspect_ratio,
                model_options=active.model_options,
            )
            items = result if isinstance(result, list) else [result]
            try:
                images = [self._load_generation_result(item) for item in items]
                if not images or not all(images):
                    raise ValueError("Empty image artifacts")
                return images
            except Exception as exc:
                raise RemoteOutcomeUnknown("The image job returned, but its files could not be retrieved.") from exc
            finally:
                self._discard_generation_results(items)

        async def _launch_single(prompt_id: int, prompt: str) -> tuple[str, list[bytes]] | Exception:
            # Walk the fallback chain: primary first, then each configured fallback
            # in turn. An unknown outcome is not a terminal provider failure;
            # it must not launch another paid prediction.
            active: GeneratorSpec | None = spec
            last_exc: Exception | None = None
            while active is not None:
                try:
                    return prompt, await _run_with_spec(prompt_id, prompt, active)
                except (RemoteOutcomeUnknown, asyncio.TimeoutError, TimeoutError) as exc:
                    return exc
                except Exception as exc:
                    last_exc = exc
                    if active.fallback is not None:
                        _log.warning(
                            "Generator %s/%s failed for %r (%s); falling back to %s/%s",
                            active.api,
                            active.model,
                            prompt[:80],
                            str(exc)[:200],
                            active.fallback.api,
                            active.fallback.model,
                        )
                    active = active.fallback
            assert last_exc is not None
            return last_exc

        return await asyncio.gather(
            *(_launch_single(pid, p) for pid, p in zip(prompt_ids, prompts, strict=False)),
            return_exceptions=True,
        )

    def _prepare_discord_files(
        self,
        images_bytes: list[bytes],
        prompt: str,
        spec: GeneratorSpec,
        seed: int,
        limit_bytes: int,
        skip_caption: bool = False,
    ) -> list[discord.File]:
        """
        Prepare image bytes as Discord File objects with compression if needed.

        Args:
            images_bytes: List of image bytes
            prompt: Prompt text (for filename and caption)
            spec: Generator specification
            seed: Random seed
            limit_bytes: Maximum file size in bytes
            skip_caption: Skip adding caption to images

        Returns:
            List of Discord File objects
        """
        files: list[discord.File] = []
        base_name = self._build_filename(prompt, spec, seed)
        root, _orig_ext = ([*base_name.rsplit(".", 1), "png"])[:2]

        for idx, img_bytes in enumerate(images_bytes, start=1):
            ext = detect_image_extension(img_bytes)
            if ext == "gif":
                # Still-image captioning and compression would discard the animation.
                if len(img_bytes) <= limit_bytes:
                    fname = f"{root}.gif" if len(images_bytes) == 1 else f"{root}_{idx}.gif"
                    files.append(discord.File(BytesIO(img_bytes), filename=fname))
                continue
            # Add caption unless skipped
            processed = img_bytes if skip_caption else add_caption(img_bytes, prompt)

            # Compress if needed
            if len(processed) > limit_bytes:
                processed, new_ext = compress_image_to_fit(processed, limit_bytes)
            else:
                new_ext = detect_image_extension(processed)

            # Try harder compression if still too large
            if len(processed) > limit_bytes:
                processed, new_ext = compress_image_to_fit(processed, int(limit_bytes * _COMPRESSION_SAFETY_FACTOR))

            # Skip if still too large
            if len(processed) > limit_bytes:
                _log.warning(
                    "Image still exceeds limit after compression: %d > %d",
                    len(processed),
                    limit_bytes,
                )
                continue

            # Generate filename with index if multiple results
            fname = f"{root}.{new_ext}" if len(images_bytes) == 1 else f"{root}_{idx}.{new_ext}"
            files.append(discord.File(BytesIO(processed), filename=fname))

        return files

    async def _process_and_send_results(
        self,
        message: discord.Message,
        results: list[tuple[str, list[bytes]] | Exception],
        prompts: list[str],
        spec: GeneratorSpec,
        seed: int,
        skip_caption: bool,
        reply_target: discord.Message,
        *,
        prompt_ids: list[int] | None = None,
        price_per_variant: float | None = None,
        zoom_progress: _ImageRequestProgress | None = None,
    ) -> int:
        """
        Process generation results and send them to Discord.

        Args:
            message: Original Discord message
            results: Generation results or exceptions
            prompts: Original prompts
            spec: Generator specification
            seed: Random seed
            skip_caption: Whether to skip adding captions (for edit/outpaint)
            reply_target: Message to reply to for edit/outpaint modes

        Returns:
            Number of prompt variants successfully delivered to Discord.
        """
        delivered = 0

        # Determine file size limit
        guild_limit = getattr(message.guild, "filesize_limit", None)
        limit_bytes = int(guild_limit) if guild_limit else _DEFAULT_FILESIZE_LIMIT
        limit_bytes = max(1, limit_bytes)

        for index, (prompt_variant, result) in enumerate(zip(prompts, results, strict=False)):
            prompt_id = prompt_ids[index] if prompt_ids is not None else None

            def mark(status: str, prompt_id: int | None = prompt_id) -> bool:
                return prompt_id is None or prompt_db.transition_image_prompt(prompt_id, status)

            if isinstance(result, Exception):
                _log.error("Generation failed for %r: %s", prompt_variant, result, exc_info=result)
                # Tell the user what happened - a bare X reaction after a long
                # wait gives them nothing to act on.
                if isinstance(result, RemoteOutcomeUnknown | asyncio.TimeoutError | TimeoutError):
                    mark("outcome_unknown")
                    detail = "the image service did not confirm the result. No credit was deducted for this result."
                else:
                    mark("failed")
                    detail = "the image service returned an error. Try rewording your prompt or try again."
                await self._send_error_message(
                    message,
                    f"Couldn't generate **{prompt_variant[:200]}** - {detail}",
                    reply_to=reply_target if skip_caption else None,
                )
                continue

            prompt_text, images_bytes = result
            files: list[discord.File] = []
            sending = False
            try:
                # Captioning + compression can run dozens of PIL encodes; keep
                # that CPU work off the event loop.
                files = await asyncio.to_thread(
                    self._prepare_discord_files, images_bytes, prompt_text, spec, seed, limit_bytes, skip_caption
                )

                if not files:
                    raise RuntimeError(
                        f"All generated images exceed Discord limit (>{limit_bytes} bytes) even after compression."
                    )

                # Keep the exact upload (including any compression) for the next
                # crop and its GIF source digest. Discord closes files on send.
                upload = files[0].fp.getvalue() if zoom_progress is not None else None
                # Send files
                if not mark("delivering"):
                    continue  # Closed by recovery; never send from a terminal state.
                sending = True
                if skip_caption:  # Edit/outpaint mode
                    sent = await reply_target.reply(files=files, mention_author=False)
                else:  # Regular generation
                    await message.channel.send(files=files)
                delivered += 1
                # Settle immediately after acknowledgement, before awaiting
                # the next variant. The debit and delivered state share a DB transaction.
                if prompt_id is not None and price_per_variant is not None:
                    try:
                        self._cost_tracker.deduct_cost(message.author.id, price_per_variant, prompt_id=prompt_id)
                    except Exception:
                        _log.exception("Could not settle delivered image variant %s", prompt_id)
                        # Discord has the image; do not report it as failed or resend it.
                        with suppress(Exception):
                            mark("outcome_unknown")
                        continue
                if zoom_progress is not None and upload is not None and skip_caption:
                    zoom_progress.next_zoom = (sent, upload)

            except Exception as exc:
                _log.exception("Post-processing failed: %s", exc)
                definite_rejection = isinstance(exc, discord.HTTPException) and 400 <= exc.status < 500
                mark("outcome_unknown" if sending and not definite_rejection else "failed")
                error_msg = f"Image post-processing failed for **{prompt_variant[:200]}**:\n> {str(exc)[:500]}"
                await self._send_error_message(message, error_msg, reply_to=reply_target if skip_caption else None)
            finally:
                for file in files:
                    file.close()

        return delivered

    async def _handle_generation(
        self,
        message: discord.Message,
        raw_prompt: str,
        spec: GeneratorSpec,
    ) -> None:
        # Budget admission is a short SQLite transaction. Never hold a user
        # lock while a provider runs, so a slow model cannot block their next request.
        try:
            await self._generate_for_user(message, raw_prompt, spec)
        except Exception:
            _log.exception("Image generation failed for message %s", message.id)
            await self._react(message, FAILURE)
            await self._send_error_message(message, "Image generation failed. Please try again.")

    async def _generate_for_user(
        self,
        message: discord.Message,
        raw_prompt: str,
        spec: GeneratorSpec,
    ) -> None:
        if prompt_db.image_request_exists(message.id):
            return
        progress = _ImageRequestProgress()
        try:
            await self._run_image_request(message, raw_prompt, spec, progress)
        finally:
            if progress.prompt_ids:
                try:
                    prompt_db.abandon_image_prompts(progress.prompt_ids)
                except Exception:
                    _log.exception("Could not close unfinished image variants for %s", message.id)
            for emoji in progress.working_reactions:
                await self._react(message, emoji, remove=True)

    async def _run_image_request(
        self,
        message: discord.Message,
        raw_prompt: str,
        spec: GeneratorSpec,
        progress: _ImageRequestProgress,
    ) -> None:
        """
        Handle the complete image generation workflow.

        Args:
            message: Discord message that triggered generation
            raw_prompt: User's prompt text
            spec: Generator specification
        """
        # React instantly so the user knows we're working; the thematic emoji
        # is a nicety that must not gate first feedback (it's an LLM call with
        # a 3s timeout). It's computed in the background and swapped in later.
        working_emoji = THINKING
        await self._react(message, working_emoji)

        # Parse seed and clean prompt
        raw_prompt, seed = self._parse_seed_from_prompt(raw_prompt)

        steps = 1
        if spec.zoom_in or spec.zoom_tag:
            raw_prompt = raw_prompt.removeprefix(":").strip()
            token = r"x([+-]?\d+(?:\.\d+)?)"
            multiplier = re.match(token + r"(?=\s|$)", raw_prompt, re.I) or re.search(
                r"\s" + token + r"$", raw_prompt, re.I
            )
            if multiplier:
                value = multiplier[1]
                if not value.isdecimal() or len(value) > 2 or not 1 <= int(value) <= _MAX_ZOOM_STEPS:
                    await self._react(message, FAILURE)
                    await self._send_error_message(message, f"Choose a zoom multiplier from x1 to x{_MAX_ZOOM_STEPS}.")
                    return
                steps = int(value)
                raw_prompt = (raw_prompt[: multiplier.start()] + raw_prompt[multiplier.end() :]).strip()
                if spec.zoom_in:
                    raw_prompt = re.sub(r"^on\b\s*", "", raw_prompt, flags=re.I)

        # Use default prompt if user provided none and spec has one
        if not raw_prompt and spec.default_prompt:
            raw_prompt = spec.default_prompt

        # Check for outpaint mode with no prompt
        is_outpaint = spec.mode == "outpaint"
        needs_generated_prompt = not raw_prompt and is_outpaint

        # Validate prompt
        if not raw_prompt and not is_outpaint:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            await self._send_error_message(message, "Prompt may not be empty.")
            return

        # Validate prompt length to prevent abuse
        if len(raw_prompt) > _MAX_PROMPT_LENGTH:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            await self._send_error_message(
                message,
                f"Prompt is too long ({len(raw_prompt)} characters). Maximum allowed is {_MAX_PROMPT_LENGTH} characters.",
            )
            return

        # Set placeholder for outpaint mode if needed
        if needs_generated_prompt:
            raw_prompt = "placeholder"

        # Expand prompt list syntax
        prompts = [raw_prompt] * steps if spec.zoom_in or steps > 1 else self._expand_prompt_list(raw_prompt)

        # Collect images for edit/outpaint modes
        is_edit_mode = spec.mode == "edit"
        is_gif = (spec.model_options or {}).get("output_format") == "gif"
        all_edit_images: list[bytes] = []
        history_source = None
        if is_edit_mode or is_outpaint:
            all_edit_images, history_source = await self._collect_images_for_editing(message)
        elif is_gif:
            images, _ = await self._collect_images_for_editing(message, search_history=False)
            all_edit_images = images[:1]

        do_outpaint = bool(all_edit_images) and is_outpaint
        reply_target = history_source or message

        # Validate images for edit mode
        if spec.mode == "edit" and not all_edit_images:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            await self._send_error_message(
                message,
                "Attach an image or reply to one with `zoom in`."
                if spec.zoom_in
                else "No images found to edit. Reply to a message with an image or attach an image with your `edit:` prompt.",
            )
            return

        # Validate images for outpaint mode
        if is_outpaint and not all_edit_images:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            await self._send_error_message(
                message,
                "No images found to outpaint. Reply to a message with an image or attach an image with your `zoom out` prompt.",
            )
            return

        # Prepare outpaint if needed
        outpaint_mask: bytes | None = None
        if do_outpaint and all_edit_images:
            result = await self._prepare_outpaint(message, all_edit_images, needs_generated_prompt, working_emoji)
            if result is None:
                return  # Error already handled
            outpaint_prompts, all_edit_images, outpaint_mask = result
            if needs_generated_prompt:
                prompts = outpaint_prompts

        # Check cost affordability - charge for every prompt in a <a,b,c> expansion
        per_image_cost = spec.price_per_image if spec.price_per_image is not None else self._default_price
        cost = per_image_cost * len(prompts)
        can_afford, error_msg = self._cost_tracker.can_afford(message.author.id, cost)

        if not can_afford:
            await self._react(message, working_emoji, remove=True)
            await self._react(message, FAILURE)
            await self._send_error_message(message, error_msg)
            return

        # Claim this Discord request and its variants together. A replay must
        # not submit another paid job or send the same reply twice.
        prompt_db.recover_stale_image_jobs()
        prompt_ids = bulk_add_prompts(
            prompts,
            str(message.author.id),
            spec.api,
            spec.model,
            request_message_id=message.id,
        )
        progress.prompt_ids = prompt_ids
        if not prompt_ids:
            return
        reserved, error_msg = self._cost_tracker.reserve_images(message.author.id, prompt_ids, per_image_cost)
        if not reserved:
            await self._react(message, FAILURE)
            await self._send_error_message(message, error_msg)
            return

        # Ordinary variants run together. A zoom depends on the previous
        # acknowledged reply, so submit only one reserved variant at a time.
        for index in range(steps):
            last = index == steps - 1
            progress.next_zoom = None
            success = await self._run_reserved_batch(
                message,
                raw_prompt,
                spec,
                progress,
                seed,
                reply_target,
                prompts if steps == 1 else [prompts[index]],
                prompt_ids if steps == 1 else [prompt_ids[index]],
                per_image_cost,
                all_edit_images,
                outpaint_mask,
                first=index == 0,
                last=last,
            )
            if not success or (not last and progress.next_zoom is None):
                await self._react(message, FAILURE)
                return
            if progress.next_zoom is not None:
                reply_target, image = progress.next_zoom
                all_edit_images = [image]
        await self._react(message, SUCCESS)

    async def _run_reserved_batch(
        self,
        message: discord.Message,
        raw_prompt: str,
        spec: GeneratorSpec,
        progress: _ImageRequestProgress,
        seed: int,
        reply_target: discord.Message,
        prompts: list[str],
        prompt_ids: list[int],
        per_image_cost: float,
        all_edit_images: list[bytes],
        outpaint_mask: bytes | None,
        *,
        first: bool,
        last: bool,
    ) -> bool:
        do_edit = spec.mode == "edit"
        do_outpaint = spec.mode == "outpaint"
        is_gif = (spec.model_options or {}).get("output_format") == "gif"
        original_prompts = prompts
        if spec.zoom_in or spec.zoom_tag:
            source_digest = hashlib.sha256(all_edit_images[0]).hexdigest()[:16]
        if spec.zoom_in:
            try:
                crop, (x, y, side) = await zoom_crop(all_edit_images[0], raw_prompt)
            except Exception:
                _log.warning("Zoom targeting failed for %s", message.id, exc_info=True)
                await self._send_error_message(
                    message, "I couldn't locate that detail. Try another image or description."
                )
                return False
            spec = replace(spec, zoom_tag=f"in_{x}_{y}_{side}")
            all_edit_images = [crop]
            prompts = [
                "Enhance this crop into a sharp, full-resolution close-up. Preserve its exact framing, "
                "colors, shapes, lighting and style. Restore fine detail without zooming out or adding objects. "
                f"Focus: {raw_prompt}"
            ]
        if spec.zoom_tag:
            spec = replace(spec, zoom_tag=f"zoom1_{source_digest}_{spec.zoom_tag}_")
        if spec.rewrite_prompt and not (do_edit or do_outpaint or is_gif):
            prompts = await rewrite_image_prompts(prompts)

        # For models that support aspect ratio (non-edit), get dynamic aspect ratio from Claude
        aspect_ratio_override: str | None = None
        model_lower = spec.model.lower()
        supports_dynamic_aspect = (
            "gpt-image" in model_lower
            or "black-forest-labs/" in model_lower
            or "flux" in model_lower
            or "seedream-4" in model_lower
        )
        if supports_dynamic_aspect and spec.aspect_ratio is None and not (do_edit or do_outpaint or is_gif):
            # Use the first prompt for aspect ratio detection (they're usually all similar)
            aspect_ratio_override = await self._get_aspect_ratio_for_prompt(prompts[0])

        # Execute generation tasks (as a task so the thematic-emoji swap below
        # happens while generation runs, not before it)
        for prompt_id in prompt_ids:
            if not prompt_db.transition_image_prompt(prompt_id, "generating"):
                raise RemoteOutcomeUnknown("This image request is no longer active.")
        generation_task = asyncio.create_task(
            self._execute_generation_tasks(
                prompt_ids,
                prompts,
                spec,
                seed,
                all_edit_images or None,
                outpaint_mask if do_outpaint else None,
                do_edit or do_outpaint,
                aspect_ratio_override,
            )
        )

        tasks = [generation_task]
        try:
            # Both child tasks belong to this request, including when it is
            # cancelled while the placeholder reaction is being replaced.
            if first:
                thematic_emoji_task = asyncio.create_task(self._get_thematic_emoji(raw_prompt))
                tasks.append(thematic_emoji_task)
                with suppress(Exception):
                    themed = await thematic_emoji_task
                    if themed and themed != THINKING:
                        progress.working_reactions.add(themed)
                        await self._react(message, themed)
                        await self._react(message, THINKING, remove=True)
                        progress.working_reactions.discard(THINKING)

            results = await generation_task
            # Keep user-facing captions concise; the provider gets the art direction.
            results = [
                (original, result[1]) if not isinstance(result, Exception) else result
                for original, result in zip(original_prompts, results, strict=True)
            ]
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

        # Process and send results
        for prompt_id, result in zip(prompt_ids, results, strict=False):
            if not isinstance(result, Exception):
                prompt_db.transition_image_prompt(prompt_id, "generated")
        delivered = await self._process_and_send_results(
            message,
            results,
            prompts,
            spec,
            seed,
            do_edit or do_outpaint,
            reply_target,
            prompt_ids=prompt_ids,
            price_per_variant=per_image_cost,
            zoom_progress=None if last else progress,
        )
        return delivered == len(prompts)

    def _in_image_scope(self, message: discord.Message) -> bool:
        if message.guild is None:
            return self._allow_dms
        return not self._allowed_channel_ids or message.channel.id in self._allowed_channel_ids

    def _image_request(self, message: discord.Message) -> tuple[str, GeneratorSpec] | None:
        """Use the same command eligibility for image generation and chat routing."""
        if message.author.bot:
            return None
        cleaned = (message.content or "").strip()
        if cleaned.lower() == "!models":
            return None

        # Check if this is a bot command (starts with ! followed by a known command)
        # to prevent treating commands like !usage, !grant, !balance as image prompts
        if cleaned.startswith("!"):
            # Get the potential command word (everything between ! and first space)
            potential_command = cleaned[1:].split()[0].lower() if len(cleaned) > 1 else ""
            # Any registered bot command (or alias) should not trigger image generation
            bot_commands = {cmd.name.lower() for cmd in self.bot.commands}
            bot_commands.update(alias.lower() for cmd in self.bot.commands for alias in cmd.aliases)
            if potential_command in bot_commands:
                return None  # Let the command system handle it

        split = self._split_prompt(cleaned)
        if self._in_image_scope(message):
            return split
        if (
            message.guild is not None
            and split is not None
            and split[1].mode in ("edit", "outpaint")
            and message.channel.id in self._edit_channel_ids
        ):
            return split
        return None

    @commands.Cog.listener()
    async def on_message(self, message: discord.Message) -> None:
        if message.author.bot:
            return
        if (message.content or "").strip().lower() == "!models" and self._in_image_scope(message):
            await message.channel.send(self._format_model_listing())
            return

        split = self._image_request(message)
        if not split:
            return

        prompt, spec = split
        task = asyncio.create_task(self._handle_generation(message, prompt, spec))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)


async def setup(bot: commands.Bot) -> None:
    await bot.add_cog(ImageGenCog(bot))
