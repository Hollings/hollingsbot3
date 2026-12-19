"""Tests for the image_generators package (factory + Replicate helpers).

These cover pure/local logic only - no network calls are made.
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from hollingsbot.image_generators import (
    ReplicateImageGenerator,
    SvgGPTImageGenerator,
    get_image_generator,
)
from hollingsbot.image_generators.replicate_api import _scale_image_to_max_dimension

TOKEN = "test-token"


async def test_cheap_command_pins_klein_resolution_and_price():
    from hollingsbot.cogs.image_gen_cog import spec_from_dict

    config = Path(__file__).parents[1] / "src/hollingsbot/image_gen_config.json"
    spec = spec_from_dict(json.loads(config.read_text())["!"])
    assert spec.model == "black-forest-labs/flux-2-klein-4b"
    assert spec.price_per_image == 0.001
    gen = get_image_generator(spec.api, spec.model, aspect_ratio=spec.aspect_ratio, model_options=spec.model_options)
    gen._run_model = AsyncMock(return_value=[b"image"])
    assert await gen.generate_many("cat", seed=42) == [b"image"]
    gen._run_model.assert_awaited_once_with(
        {"prompt": "cat", "seed": 42, "aspect_ratio": "1:1", "output_megapixels": "1", "disable_safety_checker": False}
    )


@pytest.fixture(autouse=True)
def _replicate_token(monkeypatch):
    """Ensure a token is present so the factory/default-factory path works offline."""
    monkeypatch.setenv("REPLICATE_API_TOKEN", TOKEN)


@pytest.mark.parametrize("method", ["generate", "generate_many"])
@pytest.mark.parametrize("with_reference", [False, True])
async def test_flux31_command_payload_and_reference_cleanup(method, with_reference):
    from hollingsbot.cogs.image_gen_cog import spec_from_dict

    config = Path(__file__).parents[1] / "src/hollingsbot/image_gen_config.json"
    spec = spec_from_dict(json.loads(config.read_text())["$$"])
    assert spec.price_per_image == 0.06
    gen = get_image_generator(spec.api, spec.model, quality=spec.quality, model_options=spec.model_options)
    reference = _png_bytes(256, 256)
    handles = []
    calls = []

    async def run(model, input):
        calls.append(model)
        assert model == "black-forest-labs/flux-3.1-image"
        assert input["mode"] == "quality"
        assert input["resolution"] == "2k"
        assert input["safety_tolerance"] == 4
        assert "disable_safety_checker" not in input
        assert "image_input" not in input
        if with_reference:
            handles.extend(input["images"])
            assert len(handles) == 1
            assert handles[0].read() == reference
        else:
            assert "images" not in input
        return [b"generated"]

    gen._client.async_run = run
    result = await getattr(gen, method)("make it blue", image_input=[reference] if with_reference else None)
    assert result == (b"generated" if method == "generate" else [b"generated"])
    assert len(calls) == 1
    assert all(handle.closed for handle in handles)


def _png_bytes(width: int, height: int, mode: str = "RGB") -> bytes:
    img = Image.new(mode, (width, height), "white")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_gen(**kwargs) -> ReplicateImageGenerator:
    kwargs.setdefault("api_token", TOKEN)
    return ReplicateImageGenerator(**kwargs)


@pytest.mark.parametrize("method", ["generate", "generate_many"])
async def test_outpaint_mask_stays_open_until_upload_finishes(method, tmp_path):
    gen = _make_gen(model="black-forest-labs/flux-fill-dev")
    mask = tmp_path / "mask.png"
    mask.write_bytes(_png_bytes(4, 4))
    handles = []

    async def run(model, input):
        handles.extend([input["image"], input["mask"]])
        assert all(not handle.closed for handle in handles)
        assert input["mask"].read() == mask.read_bytes()
        return [b"outpainted"]

    gen._client.async_run = run
    await getattr(gen, method)("extend", image_input=[_png_bytes(4, 4)], mask=str(mask))
    assert all(handle.closed for handle in handles)


def test_one_pixel_outpaint_input():
    from hollingsbot.utils.outpaint_utils import create_outpaint_images

    canvas, mask = create_outpaint_images(_png_bytes(1, 1))
    assert Image.open(io.BytesIO(canvas)).size == (1, 1)
    assert Image.open(io.BytesIO(mask)).size == (1, 1)


class TestGetImageGenerator:
    """Factory dispatch tests."""

    def test_replicate(self):
        gen = get_image_generator("replicate", "black-forest-labs/flux-schnell")
        assert isinstance(gen, ReplicateImageGenerator)
        assert gen.model == "black-forest-labs/flux-schnell"

    def test_replicate_passes_options(self):
        gen = get_image_generator(
            "replicate",
            "some/model",
            quality="high",
            aspect_ratio="16:9",
            model_options={"go_fast": True},
        )
        assert gen.quality == "high"
        assert gen.aspect_ratio == "16:9"
        assert gen.model_options == {"go_fast": True}

    @pytest.mark.parametrize("api", ["svg", "openai-svg"])
    def test_svg(self, api):
        gen = get_image_generator(api, "gpt-5")
        assert isinstance(gen, SvgGPTImageGenerator)
        assert gen.model == "gpt-5"

    def test_unknown_api_raises(self):
        with pytest.raises(ValueError, match="Unknown API"):
            get_image_generator("nope", "model")


class TestReplicateInit:
    def test_requires_token(self, monkeypatch):
        monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
        with pytest.raises(RuntimeError, match="REPLICATE_API_TOKEN"):
            ReplicateImageGenerator(model="x", api_token="")


class TestModelCapabilityFlags:
    @pytest.mark.parametrize(
        "model,expected",
        [
            ("black-forest-labs/flux-schnell", True),
            ("prunaai/hidream-l1-fast", True),
            ("some/flux-thing", True),
            ("openai/gpt-image-2", False),
            ("bytedance/seedream-4.5", False),
        ],
    )
    def test_supports_seed(self, model, expected):
        assert _make_gen(model=model)._supports_seed() is expected

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("black-forest-labs/flux-3-image", False),
            ("black-forest-labs/flux-3.1-image", False),
            ("some/flux-thing", True),
            ("openai/gpt-image-2", False),
            ("bytedance/seedream-4.5", False),
        ],
    )
    def test_supports_disable_safety(self, model, expected):
        assert _make_gen(model=model)._supports_disable_safety() is expected

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("bytedance/seedream-4.5", True),
            ("bytedance/seedream-4", True),
            ("black-forest-labs/flux-schnell", False),
        ],
    )
    def test_is_seedream(self, model, expected):
        assert _make_gen(model=model)._is_seedream() is expected

    @pytest.mark.parametrize(
        "model,expected",
        [
            ("openai/gpt-image-2", True),
            ("openai/gpt-image-1.5", True),
            ("openai/gpt-image-2.5-flare", True),
            ("openai/gpt-image-2.5-sunburst", True),
            ("black-forest-labs/flux-schnell", False),
        ],
    )
    def test_is_gpt_image(self, model, expected):
        assert _make_gen(model=model)._is_gpt_image() is expected


class TestSeedreamDefaults:
    def test_defaults_to_4k_grouped_up_to_four(self):
        inputs: dict = {"prompt": "p"}
        ReplicateImageGenerator._apply_seedream_defaults(inputs)
        assert inputs["size"] == "4K"
        assert inputs["sequential_image_generation"] == "auto"
        assert inputs["max_images"] == 4

    def test_config_can_disable_grouping_for_single_image(self):
        inputs: dict = {"prompt": "p", "sequential_image_generation": "disabled"}
        ReplicateImageGenerator._apply_seedream_defaults(inputs, n_input_images=1)
        assert inputs["sequential_image_generation"] == "disabled"
        assert "max_images" not in inputs

    def test_config_size_and_max_images_win(self):
        inputs: dict = {"prompt": "p", "size": "2K", "max_images": 2}
        ReplicateImageGenerator._apply_seedream_defaults(inputs)
        assert inputs["size"] == "2K"
        assert inputs["max_images"] == 2

    def test_max_images_capped_by_input_count(self):
        inputs: dict = {"prompt": "p"}
        ReplicateImageGenerator._apply_seedream_defaults(inputs, n_input_images=13)
        assert inputs["max_images"] == 2

    def test_grouping_disabled_when_no_room(self):
        inputs: dict = {"prompt": "p"}
        ReplicateImageGenerator._apply_seedream_defaults(inputs, n_input_images=15)
        assert inputs["sequential_image_generation"] == "disabled"
        assert "max_images" not in inputs

    async def test_edit_run_sends_single_image_inputs(self):
        """End to end through generate_many: the `edit low:` options reach Replicate intact."""
        gen = _make_gen(
            model="bytedance/seedream-4.5",
            model_options={"disable_safety_checker": True, "sequential_image_generation": "disabled"},
        )
        captured: dict = {}

        async def fake_run(model, input):
            captured.update(input)
            return [b"edited"]

        gen._client.async_run = fake_run  # type: ignore[method-assign]
        out = await gen.generate_many("make it blue", image_input=[_png_bytes(8, 8)], output_format="png")
        assert out == [b"edited"]
        assert captured["sequential_image_generation"] == "disabled"
        assert captured["size"] == "4K"
        assert "max_images" not in captured
        assert "output_format" not in captured  # not part of Seedream's input schema
        assert len(captured["image_input"]) == 1


class TestScaleImage:
    def test_extreme_aspect_ratio_keeps_one_pixel_dimension(self):
        out = _scale_image_to_max_dimension(_png_bytes(1, 2048), 1024)
        assert Image.open(io.BytesIO(out)).size == (1, 1024)

    def test_no_scale_when_within_limit(self):
        out = _scale_image_to_max_dimension(_png_bytes(100, 80), 1024)
        assert Image.open(io.BytesIO(out)).size == (100, 80)

    def test_scales_down_preserving_aspect(self):
        out = _scale_image_to_max_dimension(_png_bytes(2048, 1024), 1024)
        assert Image.open(io.BytesIO(out)).size == (1024, 512)

    def test_converts_rgba_to_rgb(self):
        out = _scale_image_to_max_dimension(_png_bytes(50, 50, mode="RGBA"), 1024)
        assert Image.open(io.BytesIO(out)).mode == "RGB"


class TestBuildGptImageInputs:
    def test_basic_fields(self):
        gen = _make_gen(model="openai/gpt-image-2", quality="medium")
        inputs, cleanup = gen._build_gpt_image_inputs("a cat", None, None)
        assert inputs["prompt"] == "a cat"
        assert inputs["quality"] == "medium"
        assert inputs["moderation"] == "low"
        assert "input_images" not in inputs
        assert cleanup == []

    def test_includes_aspect_ratio_and_output_format(self):
        gen = _make_gen(model="openai/gpt-image-2", aspect_ratio="3:2")
        inputs, _ = gen._build_gpt_image_inputs("x", None, "png")
        assert inputs["aspect_ratio"] == "3:2"
        assert inputs["output_format"] == "png"

    def test_merges_model_options(self):
        gen = _make_gen(model="openai/gpt-image-2", model_options={"foo": "bar"})
        inputs, _ = gen._build_gpt_image_inputs("x", None, None)
        assert inputs["foo"] == "bar"

    def test_scales_and_prepares_image_input(self):
        gen = _make_gen(model="openai/gpt-image-2")
        big = _png_bytes(2048, 2048)
        inputs, cleanup = gen._build_gpt_image_inputs("x", [big], None)
        try:
            assert "input_images" in inputs
            assert len(inputs["input_images"]) == 1
            assert len(cleanup) == 1
        finally:
            gen._cleanup_files(cleanup)


class TestPrepareImageInputs:
    def test_passthrough_urls_and_data(self):
        gen = _make_gen(model="openai/gpt-image-2")
        items = ["https://example.com/a.png", "data:image/png;base64,AAAA"]
        prepared, cleanup = gen._prepare_image_inputs(items)
        assert prepared == items
        assert cleanup == []

    def test_bytes_written_to_tempfile_and_cleaned(self):
        gen = _make_gen(model="openai/gpt-image-2")
        prepared, cleanup = gen._prepare_image_inputs([b"\x89PNG\r\n"])
        assert len(prepared) == 1
        assert len(cleanup) == 1
        fh, path = cleanup[0]
        assert path is not None
        gen._cleanup_files(cleanup)
        assert fh.closed
        import os

        assert not os.path.exists(path)

    def test_empty_raises(self):
        gen = _make_gen(model="openai/gpt-image-2")
        with pytest.raises(RuntimeError, match="empty"):
            gen._prepare_image_inputs([])


class TestNormaliseOutput:
    async def test_bytes(self):
        gen = _make_gen(model="black-forest-labs/flux-schnell")
        assert await gen._normalise_output(b"abc") == b"abc"

    async def test_list_of_bytes_joined(self):
        gen = _make_gen(model="black-forest-labs/flux-schnell")
        assert await gen._normalise_output([b"ab", b"cd"]) == b"abcd"

    async def test_nested_sequence_takes_first(self):
        gen = _make_gen(model="black-forest-labs/flux-schnell")
        assert await gen._normalise_output([b"first"]) == b"first"

    async def test_empty_sequence_raises(self):
        gen = _make_gen(model="black-forest-labs/flux-schnell")
        with pytest.raises(RuntimeError, match="empty sequence"):
            await gen._normalise_output([])

    async def test_unsupported_type_raises(self):
        gen = _make_gen(model="black-forest-labs/flux-schnell")
        with pytest.raises(RuntimeError, match="Unsupported"):
            await gen._normalise_output(12345)


class TestCollectAll:
    async def test_bytes(self):
        gen = _make_gen(model="bytedance/seedream-4.5")
        assert await gen._collect_all(b"img") == [b"img"]

    async def test_list_of_bytes(self):
        gen = _make_gen(model="bytedance/seedream-4.5")
        assert await gen._collect_all([b"a", b"b"]) == [b"a", b"b"]

    async def test_unrecognized_returns_empty(self):
        gen = _make_gen(model="bytedance/seedream-4.5")
        assert await gen._collect_all(42) == []


@pytest.mark.parametrize("command,ratio", [("zoom in", "1:1"), ("zoom out", "match_input_image")])
@pytest.mark.parametrize("method", ["generate", "generate_many"])
async def test_zoom_edits_use_pruna_cost_mode(command, ratio, method):
    from hollingsbot.cogs.image_gen_cog import spec_from_dict

    config = Path(__file__).parents[1] / "src/hollingsbot/image_gen_config.json"
    spec = spec_from_dict(json.loads(config.read_text())[command])
    assert spec.mode == "edit"
    assert spec.price_per_image == 0.0015
    gen = get_image_generator(
        spec.api, spec.model, quality=spec.quality, aspect_ratio=spec.aspect_ratio, model_options=spec.model_options
    )
    source = _png_bytes(205, 205)

    async def run(model, input):
        assert model == "prunaai/p-image-2"
        (upload,) = input.pop("images")
        assert upload.read() == source
        assert input == {
            "mode": "cost",
            "megapixels": 1,
            "aspect_ratio": ratio,
            "output_format": "png",
            "prompt": "enhance",
            "seed": 412,
        }
        return [b"edited"]

    gen._client.async_run = run
    result = await getattr(gen, method)("enhance", image_input=[source], seed=412, output_format="png")
    assert result == (b"edited" if method == "generate" else [b"edited"])
