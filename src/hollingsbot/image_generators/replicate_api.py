from __future__ import annotations

import asyncio
import contextlib
import io
import logging
import os
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO

import aiohttp
import httpx
import replicate
from PIL import Image
from pydantic import ValidationError
from pydantic.v1 import ValidationError as LegacyValidationError
from replicate.exceptions import ModelError, ReplicateError

from hollingsbot.utils.celery_utils import RemoteOutcomeUnknown

from .base import ImageGenerationError, ImageGeneratorAPI

# Maximum dimension for gpt-image edit input images
_MAX_GPT_IMAGE_DIMENSION = 1024
_UNEXPECTED_ERROR_RETRY_DELAYS = (2.0, 5.0)


class _PredictionCompatibleClient(replicate.Client):
    """Accept unversioned official predictions without retrying their creation.

    Replicate can return version=null, but the SDK's Prediction requires str.
    Normalize only that metadata field, before SDK validation, on create/poll.
    Empty string means unavailable; never substitute an invented version ID.
    """

    async def _async_request(self, method: str, path: str, **kwargs) -> httpx.Response:
        for attempt in range(len(_UNEXPECTED_ERROR_RETRY_DELAYS) + 1):
            try:
                response = await super()._async_request(method, path, **kwargs)
                break
            except ReplicateError as exc:
                # Retry only this explicit creation error, not an entire run:
                # polling/output failures must never create another prediction.
                retryable = (
                    method == "POST"
                    and path.endswith("/predictions")
                    and exc.status == 500
                    and (exc.detail or "").strip().lower().rstrip(".")
                    in {"an unexpected error occurred", "an unexpected error ocurred"}
                )
                if not retryable or attempt == len(_UNEXPECTED_ERROR_RETRY_DELAYS):
                    raise
                delay = _UNEXPECTED_ERROR_RETRY_DELAYS[attempt]
                logging.getLogger(__name__).warning(
                    "Replicate prediction creation returned unexpected HTTP 500; retry %s in %.1fs",
                    attempt + 1,
                    delay,
                )
                await asyncio.sleep(delay)
        if "/predictions" not in path:
            return response
        data = response.json()
        if (
            isinstance(data, dict)
            and data.get("id")
            and "status" in data
            and "version" in data
            and data["version"] is None
        ):
            data["version"] = ""
            headers = {k: v for k, v in response.headers.items() if k not in {"content-length", "content-encoding"}}
            return httpx.Response(response.status_code, headers=headers, json=data, request=response.request)
        return response


def _scale_image_to_max_dimension(image_bytes: bytes, max_dim: int) -> bytes:
    """Scale an image so its longest side is at most max_dim pixels."""
    img = Image.open(io.BytesIO(image_bytes))

    # Convert to RGB if necessary
    if img.mode in ("RGBA", "P"):
        background = Image.new("RGB", img.size, (255, 255, 255))
        if img.mode == "P":
            img = img.convert("RGBA")
        background.paste(img, mask=img.split()[-1] if img.mode == "RGBA" else None)
        img = background
    elif img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    longest_side = max(width, height)

    if longest_side <= max_dim:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    scale = max_dim / longest_side
    new_width = max(1, int(width * scale))
    new_height = max(1, int(height * scale))

    img = img.resize((new_width, new_height), Image.Resampling.LANCZOS)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@dataclass(slots=True)
class ReplicateImageGenerator(ImageGeneratorAPI):
    """
    Async Replicate-backed generator.

    Supports:
      - Text to image: generate(prompt=..., seed=...)
      - Image editing: generate(prompt=..., image_input=[...], output_format="png")
    """

    model: str = "black-forest-labs/flux-schnell"
    quality: str = "auto"  # For gpt-image models: low, medium, high, auto
    aspect_ratio: str | None = None  # For gpt-image models: 1:1, 3:2, 2:3, 16:9, 9:16, etc.
    model_options: dict | None = None  # Extra model-specific options (go_fast, safety_tolerance, etc.)
    api_token: str = field(default_factory=lambda: os.getenv("REPLICATE_API_TOKEN", ""))

    def __post_init__(self) -> None:
        self._log = logging.getLogger(__name__)
        if not self.api_token:
            raise RuntimeError("REPLICATE_API_TOKEN is required. Pass it explicitly or set the environment variable.")
        self._client = _PredictionCompatibleClient(api_token=self.api_token)
        self._session: aiohttp.ClientSession | None = None

    async def __aenter__(self) -> ReplicateImageGenerator:  # type: ignore[override]
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:  # type: ignore[override]
        await self.aclose()

    def _supports_seed(self) -> bool:
        m = self.model.lower()
        # Restrict seed to models known to accept it (e.g., FLUX variants, prunaai).
        return ("black-forest-labs/" in m) or ("flux" in m) or ("prunaai/" in m)

    def _supports_disable_safety(self) -> bool:
        m = self.model.lower()
        if self._is_flux3():
            return False  # FLUX 3 uses safety_tolerance, not this legacy toggle.
        # Safety toggle is known for many FLUX models; avoid sending elsewhere.
        return ("black-forest-labs/" in m) or ("flux" in m)

    def _is_seedream(self) -> bool:
        m = self.model.lower()
        return ("bytedance/seedream-4" in m) or ("seedream-4" in m)

    def _is_flux3(self) -> bool:
        return self.model.lower().split(":", 1)[0] in {
            "black-forest-labs/flux-3-image",
            "black-forest-labs/flux-3.1-image",
        }

    def _is_gpt_image(self) -> bool:
        m = self.model.lower()
        return "openai/gpt-image" in m or "gpt-image-1" in m

    async def _run_model(self, inputs: dict[str, Any]) -> Any:
        model = self.model.lower().split(":", 1)[0]
        if model == "prunaai/p-image-2":
            inputs["mode"] = self.quality
            if "image_input" in inputs:
                inputs["images"] = inputs.pop("image_input")
            if self.aspect_ratio:
                inputs["aspect_ratio"] = self.aspect_ratio
        if model == "black-forest-labs/flux-3.1-image":
            # Provider mode is independent of the bot's generate/edit mode.
            inputs.setdefault("mode", "fast" if self.quality == "fast" else "quality")
        try:
            return await self._client.async_run(self.model, input=inputs)
        except (httpx.TransportError, asyncio.TimeoutError, ValidationError, LegacyValidationError) as exc:
            raise RemoteOutcomeUnknown("Could not confirm the Replicate prediction outcome.") from exc
        except ReplicateError as exc:
            if exc.status is None or exc.status == 408 or exc.status >= 500:
                raise RemoteOutcomeUnknown("Could not confirm the Replicate prediction outcome.") from exc
            raise ImageGenerationError(f"Replicate rejected the request (HTTP {exc.status}).") from exc
        except ModelError as exc:
            raise ImageGenerationError("The Replicate prediction failed.") from exc

    @staticmethod
    def _apply_seedream_defaults(inputs: dict[str, Any], *, n_input_images: int = 0) -> None:
        """Fill in Seedream-4 defaults: max resolution, grouped generation of up to 4 images.

        Values already present (from the config's model options) win, so a prefix can
        opt out, e.g. ``"sequential_image_generation": "disabled"`` for a single image.
        """
        inputs.setdefault("size", "4K")
        inputs.setdefault("sequential_image_generation", "auto")
        if inputs["sequential_image_generation"] != "auto":
            return
        # Seedream requires (input + generated) <= 15
        allowed = 15 - n_input_images
        if allowed >= 1:
            inputs["max_images"] = min(inputs.get("max_images", 4), allowed)
        else:
            # No room to generate a group; disable grouping to avoid an API error
            inputs["sequential_image_generation"] = "disabled"

    async def generate(  # type: ignore[override]
        self,
        prompt: str,
        *,
        seed: int | None = None,
        image_input: Sequence[Any] | None = None,
        mask: str | None = None,
        output_format: str | None = None,
    ) -> bytes:
        """
        Generate, edit, or outpaint an image.
        - When image_input is provided, pass files/URLs to models that expect an `image_input` array (e.g., google/nano-banana).
        - When both image_input and mask are provided, use for outpainting with flux-fill-dev model.
        - For gpt-image models, uses `input_images` parameter and scales images to 1024px.
        """
        try:
            inputs: dict[str, Any] = {"prompt": prompt}

            # Apply model-specific options from config
            if self.model_options:
                inputs.update(self.model_options)

            # Handle gpt-image models specially
            if self._is_gpt_image():
                gpt_inputs, cleanup = self._build_gpt_image_inputs(prompt, image_input, output_format)
                try:
                    self._log.info(
                        "Replicate run (gpt-image) model=%s quality=%s keys=%s",
                        self.model,
                        self.quality,
                        sorted(gpt_inputs.keys()),
                    )
                    raw_output = await self._run_model(gpt_inputs)
                finally:
                    self._cleanup_files(cleanup)
                return await self._normalise_output(raw_output)

            if image_input:
                prepared, cleanup = self._prepare_image_inputs(image_input)
                try:
                    # For flux-fill-dev (outpainting), use 'image' and 'mask' parameters
                    if mask and "flux-fill" in self.model.lower():
                        # flux-fill-dev expects 'image' (not 'image_input') and 'mask'
                        inputs["image"] = prepared[0] if prepared else None
                        # Prepare mask as single input
                        mask_prepared, mask_cleanup = self._prepare_image_inputs([mask])
                        cleanup.extend(mask_cleanup)
                        inputs["mask"] = mask_prepared[0] if mask_prepared else None
                    else:
                        # Standard edit mode with image_input array
                        inputs["images" if self._is_flux3() else "image_input"] = prepared

                    # Seedream has no output_format input
                    if output_format and not self._is_seedream():
                        inputs["output_format"] = output_format
                    if self._is_seedream():
                        self._apply_seedream_defaults(inputs, n_input_images=len(prepared))
                    # Add seed only for models that are known to support it
                    if seed is not None and self._supports_seed():
                        inputs["seed"] = seed
                    self._log.info("Replicate run (single) model=%s keys=%s", self.model, sorted(inputs.keys()))
                    raw_output = await self._run_model(inputs)
                finally:
                    self._cleanup_files(cleanup)
            else:
                if self._supports_disable_safety() and "disable_safety_checker" not in inputs:
                    inputs["disable_safety_checker"] = True
                if self._is_seedream():
                    self._apply_seedream_defaults(inputs)
                if seed is not None and self._supports_seed():
                    inputs["seed"] = seed
                # Pass aspect_ratio for models that support it (FLUX, etc.)
                if self.aspect_ratio and "aspect_ratio" not in inputs:
                    inputs["aspect_ratio"] = self.aspect_ratio
                self._log.info("Replicate run (single) model=%s keys=%s", self.model, sorted(inputs.keys()))
                raw_output = await self._run_model(inputs)

            return await self._normalise_output(raw_output)
        except RemoteOutcomeUnknown:
            raise
        except Exception as exc:
            raise RuntimeError(f"Replicate generation failed: {exc}") from exc

    def _build_gpt_image_inputs(
        self,
        prompt: str,
        image_input: Sequence[Any] | None,
        output_format: str | None,
    ) -> tuple[dict[str, Any], list[tuple[BinaryIO, str | None]]]:
        """Build the input payload for gpt-image models.

        Returns the assembled inputs dict and a cleanup list of any temporary
        files opened for ``input_images`` (caller must pass it to
        :meth:`_cleanup_files` after the model run completes).
        """
        inputs: dict[str, Any] = {"prompt": prompt}
        if self.model_options:
            inputs.update(self.model_options)
        inputs["quality"] = self.quality
        inputs["moderation"] = "low"
        if self.aspect_ratio:
            inputs["aspect_ratio"] = self.aspect_ratio
        cleanup: list[tuple[BinaryIO, str | None]] = []
        if image_input:
            # Scale images to 1024px max dimension for gpt-image, then prepare uploads
            scaled_images = self._scale_images_for_gpt(image_input)
            prepared, cleanup = self._prepare_image_inputs(scaled_images)
            inputs["input_images"] = prepared
        if output_format:
            inputs["output_format"] = output_format
        return inputs, cleanup

    def _scale_images_for_gpt(self, images: Sequence[Any]) -> list[bytes]:
        """Scale images to 1024px max dimension for gpt-image models."""
        scaled = []
        for item in images:
            if isinstance(item, bytes | bytearray):
                scaled.append(_scale_image_to_max_dimension(bytes(item), _MAX_GPT_IMAGE_DIMENSION))
            elif isinstance(item, str) and item.startswith("data:"):
                # Decode data URL and scale
                import base64

                try:
                    _, b64_data = item.split(",", 1)
                    img_bytes = base64.b64decode(b64_data)
                    scaled.append(_scale_image_to_max_dimension(img_bytes, _MAX_GPT_IMAGE_DIMENSION))
                except Exception:
                    self._log.warning("Failed to decode data URL for scaling, using as-is")
                    scaled.append(item)
            else:
                # URLs or other types - pass through (can't scale without downloading)
                scaled.append(item)
        return scaled

    async def aclose(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    _FileOutput = getattr(replicate.helpers, "FileOutput", None)

    async def _normalise_output(self, data: Any) -> bytes:
        if isinstance(data, list | tuple) and data and all(isinstance(x, bytes | bytearray) for x in data):
            return b"".join(data)

        if isinstance(data, bytes | bytearray):
            return bytes(data)

        if self._FileOutput is not None and isinstance(data, self._FileOutput):
            return await self._read_file_output(data)

        if isinstance(data, AsyncIterator) or hasattr(data, "__aiter__"):
            async for chunk in data:
                return await self._normalise_output(chunk)

        if isinstance(data, Sequence) and not isinstance(data, str | bytes | bytearray):
            if not data:
                raise RuntimeError("Model returned an empty sequence.")
            return await self._normalise_output(data[0])

        if isinstance(data, str) and data.startswith(("http://", "https://")):
            return await self._download(data)

        raise RuntimeError(f"Unsupported Replicate output type: {type(data).__name__}")

    async def _collect_all(self, data: Any) -> list[bytes]:
        """Recursively collect all image bytes from Replicate outputs.

        Supports lists/tuples of URLs or file-like objects, async iterators that yield
        results, or single URL/bytes. Non-image scalars are ignored.
        """
        out: list[bytes] = []

        # Bytes directly
        if isinstance(data, bytes | bytearray):
            out.append(bytes(data))
            return out

        # URL or FileOutput-like
        if isinstance(data, str) and data.startswith(("http://", "https://")):
            out.append(await self._download(data))
            return out

        if self._FileOutput is not None and isinstance(data, self._FileOutput):
            out.append(await self._read_file_output(data))
            return out

        # Async iterator / stream
        if isinstance(data, AsyncIterator) or hasattr(data, "__aiter__"):
            async for item in data:  # type: ignore[assignment]
                out.extend(await self._collect_all(item))
            return out

        # Sequences (lists/tuples)
        if isinstance(data, Sequence) and not isinstance(data, str | bytes | bytearray):
            for item in data:
                out.extend(await self._collect_all(item))
            return out

        # Fallback: nothing recognized
        return out

    async def generate_many(
        self,
        prompt: str,
        *,
        seed: int | None = None,
        image_input: Sequence[Any] | None = None,
        mask: str | None = None,
        output_format: str | None = None,
    ) -> list[bytes]:
        """Generate one or more images and return all results as a list of bytes.

        - For multi-image-capable models like Seedream-4 (with
          sequential_image_generation='auto'), this returns all images.
        - For single-image models, the list has a single element.
        - When both image_input and mask are provided, use for outpainting with flux-fill-dev model.
        - For gpt-image models, uses `input_images` parameter and scales images to 1024px.
        """
        inputs: dict[str, Any] = {"prompt": prompt}

        # Apply model-specific options from config
        if self.model_options:
            inputs.update(self.model_options)

        # Handle gpt-image models specially
        if self._is_gpt_image():
            gpt_inputs, cleanup = self._build_gpt_image_inputs(prompt, image_input, output_format)
            try:
                self._log.info(
                    "Replicate run (gpt-image many) model=%s quality=%s keys=%s",
                    self.model,
                    self.quality,
                    sorted(gpt_inputs.keys()),
                )
                raw_output = await self._run_model(gpt_inputs)
            finally:
                self._cleanup_files(cleanup)

            results = await self._collect_all(raw_output)
            return results or [await self._normalise_output(raw_output)]

        if image_input:
            prepared, cleanup = self._prepare_image_inputs(image_input)
            try:
                # For flux-fill-dev (outpainting), use 'image' and 'mask' parameters
                if mask and "flux-fill" in self.model.lower():
                    # flux-fill-dev expects 'image' (not 'image_input') and 'mask'
                    inputs["image"] = prepared[0] if prepared else None
                    # Prepare mask as single input
                    mask_prepared, mask_cleanup = self._prepare_image_inputs([mask])
                    cleanup.extend(mask_cleanup)
                    inputs["mask"] = mask_prepared[0] if mask_prepared else None
                else:
                    # Standard edit mode with image_input array
                    inputs["images" if self._is_flux3() else "image_input"] = prepared

                # Seedream has no output_format input
                if output_format and not self._is_seedream():
                    inputs["output_format"] = output_format
                if self._is_seedream():
                    self._apply_seedream_defaults(inputs, n_input_images=len(prepared))
                if seed is not None and self._supports_seed():
                    inputs["seed"] = seed
                self._log.info("Replicate run (many) model=%s keys=%s", self.model, sorted(inputs.keys()))
                raw_output = await self._run_model(inputs)
            finally:
                self._cleanup_files(cleanup)
        else:
            if self._supports_disable_safety() and "disable_safety_checker" not in inputs:
                inputs["disable_safety_checker"] = True
            if self._is_seedream():
                self._apply_seedream_defaults(inputs)
            if seed is not None and self._supports_seed():
                inputs["seed"] = seed
            # Pass aspect_ratio for models that support it (FLUX, etc.)
            if self.aspect_ratio and "aspect_ratio" not in inputs:
                inputs["aspect_ratio"] = self.aspect_ratio
            self._log.info("Replicate run (many) model=%s keys=%s", self.model, sorted(inputs.keys()))
            raw_output = await self._run_model(inputs)

        results = await self._collect_all(raw_output)
        # Ensure at least one image (raise if empty to keep callers aware)
        if not results:
            # fall back to the single-image normalizer to raise a clearer error
            await self._normalise_output(raw_output)
        return results

    async def _read_file_output(self, data: Any) -> bytes:
        # SDK FileOutput.aread reuses the API-authenticated client. Signed
        # storage URLs authenticate via their query string; adding Authorization
        # makes R2 reject them with HTTP 400 and leaks API credentials to storage.
        url = getattr(data, "url", None)
        if isinstance(url, str) and url.startswith(("https://", "http://")):
            return await self._download(url)
        try:
            return await data.aread()
        except (httpx.HTTPError, aiohttp.ClientError, ConnectionError, asyncio.TimeoutError) as exc:
            raise RemoteOutcomeUnknown("Could not retrieve the finished Replicate output.") from exc

    async def _download(self, url: str) -> bytes:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession()
        try:
            for delay in (0, 1.0):
                if delay:
                    await asyncio.sleep(delay)
                async with self._session.get(url) as rsp:
                    if rsp.status == 200:
                        return await rsp.read()
                    if rsp.status >= 500:
                        continue
                    break
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            raise RemoteOutcomeUnknown("Could not retrieve the finished Replicate output.") from exc
        raise RemoteOutcomeUnknown("Could not retrieve the finished Replicate output.")

    # ---- helpers for editing ----

    def _prepare_image_inputs(self, items: Sequence[Any]) -> tuple[list[Any], list[tuple[BinaryIO, str | None]]]:
        prepared: list[Any] = []
        cleanup: list[tuple[BinaryIO, str | None]] = []
        for item in items:
            if isinstance(item, str) and item.startswith(("http://", "https://", "data:")):
                prepared.append(item)
                continue
            if isinstance(item, bytes | bytearray):
                tmp = NamedTemporaryFile(prefix="nb_", suffix=".png", delete=False)
                tmp.write(item)
                tmp.flush()
                tmp.close()
                fh = open(tmp.name, "rb")
                prepared.append(fh)
                cleanup.append((fh, tmp.name))
                continue
            if hasattr(item, "read"):
                prepared.append(item)
                continue
            try:
                path = os.fspath(item)
                fh = open(path, "rb")
                prepared.append(fh)
                cleanup.append((fh, None))
            except TypeError as exc:
                raise RuntimeError(f"Unsupported image_input element: {type(item)}") from exc
        if not prepared:
            raise RuntimeError("image_input is empty.")
        return prepared, cleanup

    def _cleanup_files(self, cleanup: list[tuple[BinaryIO, str | None]]) -> None:
        for fh, path in cleanup:
            try:
                fh.close()
            finally:
                if path:
                    with contextlib.suppress(OSError):
                        os.unlink(path)
