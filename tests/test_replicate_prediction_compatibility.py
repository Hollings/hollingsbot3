import asyncio

import httpx
import pytest
from aiohttp import web
from replicate.helpers import FileOutput

from hollingsbot.image_generators import replicate_api
from hollingsbot.image_generators.base import ImageGenerationError
from hollingsbot.image_generators.replicate_api import ReplicateImageGenerator, _PredictionCompatibleClient
from hollingsbot.utils.celery_utils import RemoteOutcomeUnknown


@pytest.mark.parametrize("failures", [1, 2, 3])
async def test_unexpected_creation_error_retries_are_bounded(monkeypatch, failures):
    monkeypatch.setattr(replicate_api, "_UNEXPECTED_ERROR_RETRY_DELAYS", (0, 0))
    requests = []

    def respond(request):
        requests.append(request)
        if len(requests) <= failures:
            return httpx.Response(500, json={"detail": "An unexpected error ocurred"})
        return httpx.Response(
            201,
            json={
                "id": "prediction-1",
                "model": "openai/gpt-image-2.6-flare",
                "version": None,
                "status": "succeeded",
                "output": ["finished-image"],
            },
        )

    client = _PredictionCompatibleClient(api_token="fake", transport=httpx.MockTransport(respond))
    gen = ReplicateImageGenerator(api_token="fake")
    gen._client = client
    try:
        if failures == 3:
            with pytest.raises(RemoteOutcomeUnknown):
                await gen._run_model({"prompt": "test"})
        else:
            assert await gen._run_model({"prompt": "test"}) == ["finished-image"]
        assert len(requests) == min(failures + 1, 3)
        assert all(r.content == requests[0].content for r in requests)
    finally:
        await client._async_client.aclose()


@pytest.mark.parametrize("failure", ["timeout", "moderation", "other500"])
async def test_other_creation_failures_are_not_retried(failure):
    calls = []

    def respond(request):
        calls.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout("uncertain", request=request)
        return httpx.Response(400 if failure == "moderation" else 500, json={"detail": failure})

    client = _PredictionCompatibleClient(api_token="fake", transport=httpx.MockTransport(respond))
    gen = ReplicateImageGenerator(api_token="fake")
    gen._client = client
    try:
        with pytest.raises(ImageGenerationError if failure == "moderation" else RemoteOutcomeUnknown):
            await gen._run_model({"prompt": "test"})
        assert len(calls) == 1
    finally:
        await client._async_client.aclose()


async def test_cancellation_during_backoff_stops_submission(monkeypatch):
    monkeypatch.setattr(replicate_api, "_UNEXPECTED_ERROR_RETRY_DELAYS", (60, 60))
    started = asyncio.Event()
    calls = []

    def respond(request):
        calls.append(request)
        started.set()
        return httpx.Response(500, json={"detail": "An unexpected error occurred"})

    client = _PredictionCompatibleClient(api_token="fake", transport=httpx.MockTransport(respond))
    task = asyncio.create_task(client.async_run("openai/gpt-image-2.6-flare", input={"prompt": "test"}))
    try:
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert len(calls) == 1
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await client._async_client.aclose()


async def test_signed_file_download_does_not_send_api_credentials():
    requests = []

    async def output(request):
        requests.append(request)
        if "Authorization" in request.headers:
            return web.Response(status=400, text="Multiple authentication methods")
        assert request.query["X-Amz-Signature"] == "test-signature"
        return web.Response(body=b"finished-image", content_type="image/webp")

    app = web.Application()
    app.router.add_get("/image", output)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    gen = ReplicateImageGenerator(api_token="test-secret")
    file = FileOutput(f"http://127.0.0.1:{port}/image?X-Amz-Signature=test-signature", gen._client)
    try:
        # Exercise the SDK FileOutput branch used by the real prediction response.
        assert await gen._collect_all([file]) == [b"finished-image"]
        assert len(requests) == 1
        assert "Authorization" not in requests[0].headers
        assert await gen._read_file_output(FileOutput("data:image/png;base64,YWJj", gen._client)) == b"abc"
    finally:
        await gen.aclose()
        await runner.cleanup()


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
