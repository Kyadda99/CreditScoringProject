from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path

import fakeredis
import httpx
import pytest
from fastapi import FastAPI

from nn.inference import Prediction
from nn_service import app as app_module
from nn_service.app import create_app, lifespan
from nn_service.config import NNServiceSettings, get_settings
from nn_service.jobs import JOB_KEY, QUEUE_KEY, JobQueue
from nn_service.worker import Worker

MAX_UPLOAD = 10_000
PREDICTION = Prediction(
    label="car", confidence=0.8, probabilities={"car": 0.8, "x": 0.2}
)


class _StubClassifier:
    def __init__(self, kind: str, fail: bool = False) -> None:
        self.kind = kind
        self.fail = fail

    def predict(self, payload: bytes) -> Prediction:
        if self.fail:
            raise ValueError("bad payload")
        return PREDICTION


@pytest.fixture
def server() -> fakeredis.FakeServer:
    return fakeredis.FakeServer()


@pytest.fixture
def queue(server: fakeredis.FakeServer) -> JobQueue:
    return JobQueue(fakeredis.FakeAsyncRedis(server=server), ttl_seconds=60)


@pytest.fixture
def app(queue: JobQueue) -> FastAPI:
    application = create_app()
    application.state.settings = NNServiceSettings(
        _env_file=None, redis_url="redis://unused", max_upload_bytes=MAX_UPLOAD
    )
    application.state.queue = queue
    return application


@pytest.fixture
async def client(app: FastAPI) -> AsyncIterator[httpx.AsyncClient]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _upload(data: bytes, content_type: str = "image/png") -> dict:
    return {"files": {"file": ("page.png", data, content_type)}}


def _assert_accepted(response: httpx.Response) -> str:
    assert response.status_code == 202
    body = response.json()
    assert body["status"] == "queued"
    uuid.UUID(hex=body["job_id"])
    assert len(body["job_id"]) == 32
    assert response.headers["Location"] == f"/jobs/{body['job_id']}"
    return body["job_id"]


async def test_post_text_returns_202_and_location(client: httpx.AsyncClient) -> None:
    job_id = _assert_accepted(await client.post("/texts", json={"text": "car loan"}))
    job = (await client.get(f"/jobs/{job_id}")).json()
    assert job == {
        "job_id": job_id,
        "kind": "text",
        "status": "queued",
        "result": None,
        "error": None,
    }


async def test_post_document_returns_202_and_location(
    client: httpx.AsyncClient, image_bytes: Callable[..., bytes]
) -> None:
    response = await client.post("/documents", **_upload(image_bytes()))
    _assert_accepted(response)
    job = (await client.get(response.headers["Location"])).json()
    assert job["kind"] == "document"
    assert job["status"] == "queued"


@pytest.mark.parametrize(
    ("data_factory", "content_type"),
    [
        (lambda make: b"plain text", "text/plain"),
        (lambda make: b"not an image", "image/png"),
        (lambda make: make(mode="P", fmt="GIF"), "image/png"),
        (lambda make: b"%PDF-1.4\n%fake", "image/png"),
    ],
    ids=["non-image-type", "undecodable", "gif-as-png", "pdf-as-png"],
)
async def test_unsupported_uploads_are_415(
    client: httpx.AsyncClient,
    queue: JobQueue,
    image_bytes: Callable[..., bytes],
    data_factory: Callable[[Callable[..., bytes]], bytes],
    content_type: str,
) -> None:
    response = await client.post(
        "/documents", **_upload(data_factory(image_bytes), content_type)
    )
    assert response.status_code == 415
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_empty_file_is_422(client: httpx.AsyncClient, queue: JobQueue) -> None:
    response = await client.post("/documents", **_upload(b""))
    assert response.status_code == 422
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_missing_file_field_is_422(client: httpx.AsyncClient) -> None:
    response = await client.post("/documents", data={"other": "x"})
    assert response.status_code == 422


@pytest.mark.parametrize("text", ["", "   \n\t ", "x" * 5001])
async def test_bad_text_is_422(
    client: httpx.AsyncClient, queue: JobQueue, text: str
) -> None:
    response = await client.post("/texts", json={"text": text})
    assert response.status_code == 422
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_oversized_file_is_413(
    client: httpx.AsyncClient, queue: JobQueue, image_bytes: Callable[..., bytes]
) -> None:
    data = image_bytes()
    data += b"\0" * (MAX_UPLOAD + 1 - len(data))
    response = await client.post("/documents", **_upload(data))
    assert response.status_code == 413
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_far_oversized_body_is_413_before_parsing(
    client: httpx.AsyncClient, queue: JobQueue, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_parse(*args: object, **kwargs: object) -> None:
        raise AssertionError("the body was parsed")

    monkeypatch.setattr("starlette.requests.Request.form", no_parse)
    response = await client.post("/documents", **_upload(b"\0" * 200_000))
    assert response.status_code == 413
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_decompression_bomb_is_413(
    app: FastAPI,
    client: httpx.AsyncClient,
    queue: JobQueue,
    image_bytes: Callable[..., bytes],
) -> None:
    app.state.settings = NNServiceSettings(_env_file=None, redis_url="redis://unused")
    bomb = image_bytes(mode="1", size=(6000, 5000))
    assert len(bomb) < 100_000
    response = await client.post("/documents", **_upload(bomb))
    assert response.status_code == 413
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_unknown_job_is_404(client: httpx.AsyncClient) -> None:
    response = await client.get(f"/jobs/{'0' * 32}")
    assert response.status_code == 404
    assert response.json() == {"detail": "Job not found."}


async def test_expired_job_is_404(client: httpx.AsyncClient, queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"car")
    await queue.client.delete(JOB_KEY.format(job.id))
    assert (await client.get(f"/jobs/{job.id}")).status_code == 404


async def test_happy_path_text_and_document(
    client: httpx.AsyncClient, queue: JobQueue, image_bytes: Callable[..., bytes]
) -> None:
    text_id = _assert_accepted(await client.post("/texts", json={"text": "car"}))
    doc_id = _assert_accepted(await client.post("/documents", **_upload(image_bytes())))
    worker = Worker(
        queue,
        {"text": _StubClassifier("text"), "document": _StubClassifier("document")},
    )
    assert await worker.run_once(0.1)
    assert await worker.run_once(0.1)
    for job_id in (text_id, doc_id):
        job = (await client.get(f"/jobs/{job_id}")).json()
        assert job["status"] == "done"
        assert job["result"] == PREDICTION.to_dict()
        assert job["error"] is None


async def test_failed_job_reports_its_error(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    job_id = _assert_accepted(await client.post("/texts", json={"text": "car"}))
    await Worker(queue, {"text": _StubClassifier("text", fail=True)}).run_once(0.1)
    job = (await client.get(f"/jobs/{job_id}")).json()
    assert job["status"] == "failed"
    assert job["result"] is None
    assert job["error"] == "inference failed: ValueError"


async def test_request_id_header_present(client: httpx.AsyncClient) -> None:
    accepted = await client.post("/texts", json={"text": "car"})
    missing = await client.get(f"/jobs/{'0' * 32}")
    for response in (accepted, missing):
        uuid.UUID(response.headers["X-Request-ID"])


async def test_request_id_is_stored_with_the_job(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    response = await client.post(
        "/texts", json={"text": "car"}, headers={"X-Request-ID": "caller-1"}
    )
    job = await queue.get(response.json()["job_id"])
    assert job.request_id == "caller-1"


async def test_health_ok(client: httpx.AsyncClient) -> None:
    response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_health_503_when_redis_down(
    client: httpx.AsyncClient, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    response = await client.get("/health")
    assert response.status_code == 503
    assert response.json() == {"status": "unavailable"}


async def test_redis_down_post_and_get_are_503(
    client: httpx.AsyncClient, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    for response in (
        await client.post("/texts", json={"text": "car"}),
        await client.get(f"/jobs/{'0' * 32}"),
    ):
        assert response.status_code == 503
        assert response.json() == {"detail": "Job store unavailable."}


async def test_lifespan_requires_redis_url(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CS_REDIS_URL", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="CS_REDIS_URL"):
            async with lifespan(create_app()):
                pass
    finally:
        get_settings.cache_clear()


async def test_lifespan_builds_the_queue(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CS_REDIS_URL", "redis://localhost:6399/0")
    get_settings.cache_clear()
    application = create_app()
    try:
        async with lifespan(application):
            assert isinstance(application.state.queue, JobQueue)
            assert application.state.settings.redis_url == "redis://localhost:6399/0"
    finally:
        get_settings.cache_clear()


def test_api_module_does_not_import_torch() -> None:
    code = (
        "import sys, nn_service.app; "
        "print(sorted(m for m in ('torch', 'api.app', 'api.schemas') "
        "if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip() == "[]"


async def test_image_pillow_refuses_is_413(
    client: httpx.AsyncClient,
    queue: JobQueue,
    image_bytes: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pillow raises its own error above twice its pixel limit; that is 413 too."""
    monkeypatch.setattr("PIL.Image.MAX_IMAGE_PIXELS", 1000)
    response = await client.post("/documents", **_upload(image_bytes()))
    assert response.status_code == 413
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_phone_jpeg_with_mpf_is_accepted(client: httpx.AsyncClient) -> None:
    """Pillow reports multi-picture JPEGs (phone photos with a preview) as MPO."""
    import io

    from PIL import Image

    page = Image.new("RGB", (64, 48), "white")
    buffer = io.BytesIO()
    page.save(buffer, format="MPO", save_all=True, append_images=[page.copy()])
    response = await client.post(
        "/documents", **_upload(buffer.getvalue(), "image/jpeg")
    )
    _assert_accepted(response)


async def test_truncated_jpeg_is_415(
    client: httpx.AsyncClient, queue: JobQueue, image_bytes: Callable[..., bytes]
) -> None:
    whole = image_bytes(mode="RGB", fmt="JPEG", size=(640, 480))
    response = await client.post(
        "/documents", **_upload(whole[: len(whole) // 2], "image/jpeg")
    )
    assert response.status_code == 415
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_upload_without_content_length_is_411(
    client: httpx.AsyncClient, queue: JobQueue, image_bytes: Callable[..., bytes]
) -> None:
    boundary = "b0undary"
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            f'filename="page.png"\r\nContent-Type: image/png\r\n\r\n'
        ).encode()
        + image_bytes()
        + f"\r\n--{boundary}--\r\n".encode()
    )

    async def chunks() -> AsyncIterator[bytes]:
        yield body

    response = await client.post(
        "/documents",
        content=chunks(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert response.status_code == 411
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_job_hash_without_kind_is_404(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    job_id = "f" * 32
    await queue.client.hset(JOB_KEY.format(job_id), mapping={"status": "running"})
    assert (await client.get(f"/jobs/{job_id}")).status_code == 404


async def test_thin_image_is_422(
    client: httpx.AsyncClient, queue: JobQueue, image_bytes: Callable[..., bytes]
) -> None:
    """A 1 x 8000 strip is tiny but would be resized to 256 x 2 million pixels."""
    response = await client.post("/documents", **_upload(image_bytes(size=(1, 8000))))
    assert response.status_code == 422
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_text_body_without_content_length_is_411(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    async def chunks() -> AsyncIterator[bytes]:
        yield b'{"text": "car"}'

    response = await client.post(
        "/texts", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 411
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_huge_text_body_is_413_without_echo(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    response = await client.post("/texts", json={"text": "x" * 500_000})
    assert response.status_code == 413
    assert len(response.content) < 1000
    assert await queue.client.llen(QUEUE_KEY) == 0


@pytest.mark.parametrize(
    "body",
    [
        b'{"text": 1e999}',
        b'{"text": NaN}',
        b'{"text": Infinity}',
        b'{"text": "\ud800"}',
        b'{"text": "caf\xe9"}',
        b"not json",
    ],
    ids=["1e999", "nan", "infinity", "lone-surrogate", "latin1-bytes", "not-json"],
)
async def test_malformed_text_body_is_422(
    client: httpx.AsyncClient, queue: JobQueue, body: bytes
) -> None:
    response = await client.post(
        "/texts", content=body, headers={"Content-Type": "application/json"}
    )
    assert response.status_code == 422
    assert "input" not in response.text
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_long_text_422_does_not_echo_the_text(
    client: httpx.AsyncClient,
) -> None:
    response = await client.post("/texts", json={"text": "y" * 6000})
    assert response.status_code == 422
    assert "yyyy" not in response.text


async def test_markup_only_text_is_accepted(client: httpx.AsyncClient) -> None:
    _assert_accepted(await client.post("/texts", json={"text": "<br>"}))


async def test_malformed_multipart_body_is_400(
    client: httpx.AsyncClient, queue: JobQueue
) -> None:
    response = await client.post(
        "/documents",
        content=b"garbage without the boundary",
        headers={"Content-Type": "multipart/form-data; boundary=xyz"},
    )
    assert response.status_code == 400
    assert await queue.client.llen(QUEUE_KEY) == 0


async def test_livez_is_ok_even_when_redis_is_down(
    client: httpx.AsyncClient, server: fakeredis.FakeServer
) -> None:
    server.connected = False
    response = await client.get("/livez")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_main_configures_logging(
    monkeypatch: pytest.MonkeyPatch, restore_root_logging: logging.Logger
) -> None:
    import uvicorn

    from nn_service import app as app_module

    restore_root_logging.setLevel(logging.WARNING)
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: None)
    app_module.main()
    assert restore_root_logging.level == logging.INFO


async def test_image_decodes_are_bounded_across_concurrent_uploads(
    client: httpx.AsyncClient,
    image_bytes: Callable[..., bytes],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each decode can take about 100 MB; the pod's memory limit assumes a few."""
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow_check(data: bytes) -> None:
        with lock:
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.2)
        with lock:
            state["now"] -= 1

    monkeypatch.setattr(app_module, "_check_image", slow_check)
    data = image_bytes()
    responses = await asyncio.gather(
        *(client.post("/documents", **_upload(data)) for _ in range(6))
    )
    assert [r.status_code for r in responses] == [202] * 6
    assert state["peak"] == app_module.MAX_CONCURRENT_DECODES
