import httpx
import pytest

from hollingsbot.image_generators.base import ImageGenerationError
from hollingsbot.image_generators.replicate_api import ReplicateImageGenerator, _PredictionCompatibleClient
from hollingsbot.utils.celery_utils import RemoteOutcomeUnknown


@pytest.mark.parametrize("version", [None, "existing-version"])
@pytest.mark.parametrize("poll", [False, True])
async def test_unversioned_prediction_returns_output_without_resubmitting(version, poll):
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(
            201 if request.method == "POST" else 200,
            json={
                "id": "prediction-1",
                "model": "openai/gpt-image-2.6-flare",
                "version": version,
                "status": "starting" if poll and request.method == "POST" else "succeeded",
                "output": ["image-result"],
            },
        )

    client = _PredictionCompatibleClient(api_token="fake", transport=httpx.MockTransport(respond))
    client.poll_interval = 0
    gen = ReplicateImageGenerator(model="openai/gpt-image-2.6-flare", api_token="fake")
    gen._client = client
    try:
        assert await gen._run_model({"prompt": "test"}) == ["image-result"]
        assert calls == (["POST", "GET"] if poll else ["POST"])
    finally:
        await client._async_client.aclose()


@pytest.mark.parametrize(
    "status,error_type", [("failed", ImageGenerationError), ("unrecognized", RemoteOutcomeUnknown)]
)
async def test_failed_or_unparseable_prediction_never_repeats_paid_post(status, error_type):
    calls = []

    def respond(request):
        calls.append(request.method)
        return httpx.Response(
            201,
            json={
                "id": "prediction-1",
                "model": "openai/gpt-image-2.6-flare",
                "version": None,
                "status": status,
                "error": "provider failure",
            },
        )

    client = _PredictionCompatibleClient(api_token="fake", transport=httpx.MockTransport(respond))
    gen = ReplicateImageGenerator(model="openai/gpt-image-2.6-flare", api_token="fake")
    gen._client = client
    try:
        with pytest.raises(error_type):
            await gen._run_model({"prompt": "test"})
        assert calls == ["POST"]
    finally:
        await client._async_client.aclose()
