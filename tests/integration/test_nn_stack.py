"""Integration tests against a running job service: API, Redis and a worker.

Start it first (the worker reads both bundles from models/nn/):

    docker compose --profile nn up -d --wait

CS_NN_INTEGRATION_REQUIRE_STACK=1 turns an unreachable stack into a failure.
It is separate from the scoring flag because the CI stack job starts only the
scoring service.
"""

from __future__ import annotations

import os
import struct
import time
import zlib
from collections.abc import Iterator
from typing import Any

import httpx
import pytest

from integration.test_stack import stack_required, unreachable_stack

pytestmark = pytest.mark.integration

BASE_URL = os.environ.get("CS_NN_INTEGRATION_BASE_URL", "http://localhost:8090")
REQUIRE_STACK = stack_required(os.environ.get("CS_NN_INTEGRATION_REQUIRE_STACK"))
TIMEOUT = 15.0
JOB_DEADLINE_SECONDS = 60.0
TEXT = "I would like to pay off my credit cards with one loan at a lower rate."


def _png(width: int, height: int) -> bytes:
    """Encode a white 8-bit grayscale PNG with the standard library only."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    rows = b"".join(b"\x00" + b"\xff" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


@pytest.fixture(scope="module")
def client() -> Iterator[httpx.Client]:
    with httpx.Client(base_url=BASE_URL, timeout=TIMEOUT) as client:
        try:
            client.get("/livez")
        except httpx.TransportError as exc:
            unreachable_stack(BASE_URL, exc, required=REQUIRE_STACK)
        yield client


def _wait_until_finished(client: httpx.Client, location: str) -> dict[str, Any]:
    deadline = time.monotonic() + JOB_DEADLINE_SECONDS
    while True:
        body = client.get(location).json()
        if body["status"] in ("done", "failed"):
            return body
        if time.monotonic() > deadline:
            pytest.fail(
                f"{location} still {body['status']} after {JOB_DEADLINE_SECONDS}s"
            )
        time.sleep(0.5)


def _assert_classified(body: dict[str, Any], kind: str) -> None:
    assert body["kind"] == kind
    assert body["status"] == "done", body["error"]
    result = body["result"]
    assert result["label"] in result["probabilities"]
    assert sum(result["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)


def test_health_sees_redis(client: httpx.Client) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_text_job_runs_to_done(client: httpx.Client) -> None:
    response = client.post("/texts", json={"text": TEXT})
    assert response.status_code == 202
    _assert_classified(
        _wait_until_finished(client, response.headers["Location"]), "text"
    )


def test_document_job_runs_to_done(client: httpx.Client) -> None:
    response = client.post(
        "/documents", files={"file": ("page.png", _png(200, 260), "image/png")}
    )
    assert response.status_code == 202
    _assert_classified(
        _wait_until_finished(client, response.headers["Location"]), "document"
    )


def test_hostile_upload_never_becomes_a_job(client: httpx.Client) -> None:
    response = client.post(
        "/documents", files={"file": ("notes.txt", b"not an image", "text/plain")}
    )
    assert response.status_code == 415
