"""Job API: accepts documents and texts, reports job status.

Classification itself happens in the worker. This process validates input,
stores jobs in Redis and never loads a network, so it imports no torch.
"""

from __future__ import annotations

import io
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
import redis.asyncio as redis
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import ValidationError
from starlette.datastructures import UploadFile

from api.errors import validation_error_handler
from api.middleware import RequestContextMiddleware
from config import DOCUMENT_MAX_ASPECT_RATIO
from nn_service.config import NNServiceSettings, get_settings
from nn_service.events import emit_job_enqueued
from nn_service.jobs import Job, JobKind, JobQueue, connect
from nn_service.schemas import (
    HealthResponse,
    JobAccepted,
    JobView,
    PredictionView,
    TextJobRequest,
)

logger = logging.getLogger(__name__)

ALLOWED_CONTENT_TYPES = frozenset({"image/png", "image/jpeg", "image/tiff"})
# MPO is how Pillow names a JPEG carrying extra pictures, as phone photos do.
ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "MPO", "TIFF"})
# About 5000 x 5000; scanned pages are around 1000 x 750. Checked from the
# header, before any pixel is decoded.
MAX_IMAGE_PIXELS: int = 25_000_000
# A decode near MAX_IMAGE_PIXELS holds about 100 MB, so the number running at
# once, not the request rate, sets the API's peak memory.
MAX_CONCURRENT_DECODES: int = 2
# Multipart boundaries and part headers on top of the file itself.
MULTIPART_OVERHEAD_BYTES: int = 64 * 1024
REDIS_SOCKET_TIMEOUT_SECONDS: float = 5.0
# 5000 characters, each up to a 6-byte JSON escape, plus the envelope.
MAX_TEXT_BODY_BYTES: int = 32 * 1024

_TEXT_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {"application/json": {"schema": TextJobRequest.model_json_schema()}},
    }
}

_UPLOAD_SCHEMA = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {"file": {"type": "string", "format": "binary"}},
                    "required": ["file"],
                }
            }
        },
    }
}


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Connect the queue once at process start.

    Without a Redis URL no job can be stored, so a missing URL is fatal.
    Reachability is reported by `/health` instead, so the API may start
    before Redis does.

    Args:
        app: Application whose state receives the settings and the queue.

    Yields:
        Nothing; control returns to FastAPI for the life of the process.
    """
    settings = get_settings()
    if not settings.redis_url:
        raise RuntimeError("CS_REDIS_URL is not set; the job queue needs Redis.")
    client = connect(settings.redis_url, socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS)
    queue = JobQueue(client, settings.job_ttl_seconds)
    app.state.settings = settings
    app.state.queue = queue
    logger.info("Job API ready. Job TTL: %d s.", settings.job_ttl_seconds)
    yield
    await queue.aclose()


def _check_image(data: bytes) -> None:
    """Accept only a complete PNG, JPEG or TIFF of bounded size.

    Format and size come from the header, so an oversized image is refused
    before any pixel is decoded. Only then is the image decoded once, which
    catches truncated files that `verify()` lets through.

    Raises:
        HTTPException: 415 when the bytes are not a supported, complete image,
            413 when the image has too many pixels.
    """
    unreadable = HTTPException(status_code=415, detail="File is not a readable image.")
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            width, height = image.size
    except Image.DecompressionBombError:
        raise HTTPException(status_code=413, detail="Image too large.") from None
    except Exception:
        raise unreadable from None
    if image_format not in ALLOWED_FORMATS:
        raise HTTPException(status_code=415, detail="Upload a PNG, JPEG or TIFF image.")
    if width * height > MAX_IMAGE_PIXELS:
        raise HTTPException(status_code=413, detail="Image too large.")
    if max(width, height) > DOCUMENT_MAX_ASPECT_RATIO * min(width, height):
        raise HTTPException(
            status_code=422, detail="Page shape too narrow to classify."
        )
    try:
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except Exception:
        raise unreadable from None


def _decode_limiter(app: FastAPI) -> anyio.CapacityLimiter:
    """Return the app's decode limiter, created inside the running loop."""
    limiter = getattr(app.state, "decode_limiter", None)
    if limiter is None:
        limiter = anyio.CapacityLimiter(MAX_CONCURRENT_DECODES)
        app.state.decode_limiter = limiter
    return limiter


def _require_length(request: Request, limit: int) -> None:
    """Refuse a body without a declared length, or longer than `limit`.

    Raises:
        HTTPException: 411 without `Content-Length`, 413 above `limit`.
    """
    declared = request.headers.get("content-length")
    if declared is None or not declared.isdigit():
        raise HTTPException(status_code=411, detail="Content-Length required.")
    if int(declared) > limit:
        raise HTTPException(status_code=413, detail="Body too large.")


async def _accept(
    request: Request, response: Response, kind: JobKind, payload: bytes
) -> JobAccepted:
    queue: JobQueue = request.app.state.queue
    request_id = request.state.request_id
    job = await queue.enqueue(kind, payload, request_id=request_id)
    emit_job_enqueued(request_id, job.id, kind, len(payload))
    response.status_code = 202
    response.headers["Location"] = f"/jobs/{job.id}"
    return JobAccepted(job_id=job.id)


def _view(job: Job) -> JobView:
    return JobView(
        job_id=job.id,
        kind=job.kind,
        status=job.status,
        result=PredictionView(**job.result) if job.result else None,
        error=job.error,
    )


def create_app() -> FastAPI:
    """Build the application; the queue is attached by `lifespan`."""
    app = FastAPI(
        title="Credit Scoring NN Jobs",
        description="Document type and loan purpose, classified asynchronously.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.add_middleware(RequestContextMiddleware)
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    @app.exception_handler(redis.RedisError)
    async def job_store_unavailable(request: Request, exc: Exception) -> JSONResponse:
        logger.warning("Job store unreachable: %s", exc)
        return JSONResponse(
            status_code=503, content={"detail": "Job store unavailable."}
        )

    @app.get("/livez", response_model=HealthResponse)
    async def livez() -> HealthResponse:
        """Liveness probe: 200 while the process runs, whatever Redis does."""
        return HealthResponse(status="ok")

    @app.get("/health", response_model=HealthResponse)
    async def health(request: Request) -> JSONResponse:
        """Report whether the job store answers."""
        try:
            await request.app.state.queue.ping()
        except redis.RedisError:
            return JSONResponse(status_code=503, content={"status": "unavailable"})
        return JSONResponse(content={"status": "ok"})

    @app.post(
        "/documents",
        status_code=202,
        response_model=JobAccepted,
        openapi_extra=_UPLOAD_SCHEMA,
    )
    async def submit_document(request: Request, response: Response) -> JobAccepted:
        """Queue a scanned page (PNG, JPEG or TIFF) for classification.

        Raises:
            HTTPException: 413 too large, 415 not a supported image,
                422 no file or an empty one.
        """
        settings: NNServiceSettings = request.app.state.settings
        limit = settings.max_upload_bytes
        # Without a length (chunked upload) the parser would spool the whole
        # body to disk before the size could be checked.
        _require_length(request, limit + MULTIPART_OVERHEAD_BYTES)
        try:
            form = await request.form(max_files=1, max_fields=1)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(
                status_code=400, detail="Malformed multipart body."
            ) from None
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                raise HTTPException(status_code=422, detail="Field 'file' is required.")
            content_type = (upload.content_type or "").split(";")[0].strip().lower()
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise HTTPException(
                    status_code=415, detail="Upload a PNG, JPEG or TIFF image."
                )
            data = await upload.read(limit + 1)
        finally:
            await form.close()

        if len(data) > limit:
            raise HTTPException(status_code=413, detail="File too large.")
        if not data:
            raise HTTPException(status_code=422, detail="File is empty.")
        await anyio.to_thread.run_sync(
            _check_image, data, limiter=_decode_limiter(request.app)
        )
        return await _accept(request, response, "document", data)

    @app.post(
        "/texts",
        status_code=202,
        response_model=JobAccepted,
        openapi_extra=_TEXT_SCHEMA,
    )
    async def submit_text(request: Request, response: Response) -> JobAccepted:
        """Queue a borrower's description for loan-purpose classification.

        The body is read only after its declared length passes, so an
        oversized body is refused unread.

        Raises:
            HTTPException: 411 without `Content-Length`, 413 too large.
            RequestValidationError: 422 for anything but `{"text": ...}`.
        """
        _require_length(request, MAX_TEXT_BODY_BYTES)
        try:
            payload = TextJobRequest.model_validate_json(await request.body())
        except ValidationError as exc:
            raise RequestValidationError(exc.errors()) from None
        return await _accept(request, response, "text", payload.text.encode("utf-8"))

    @app.get("/jobs/{job_id}", response_model=JobView)
    async def get_job(job_id: str, request: Request) -> JobView:
        """Report a job's status and, once done, its result.

        Raises:
            HTTPException: 404 when the job is unknown or has expired.
        """
        job = await request.app.state.queue.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        return _view(job)

    return app


app = create_app()


def main() -> None:
    """Run the job API locally."""
    import os

    import uvicorn

    # uvicorn configures only its own loggers; root stays unhandled at WARNING.
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    uvicorn.run(
        "nn_service.app:app",
        host="0.0.0.0",  # noqa: S104 - container must listen beyond localhost
        port=int(os.environ.get("PORT", "8090")),
    )
