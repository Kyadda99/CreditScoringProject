from __future__ import annotations

import asyncio
import json
import logging
import threading
from collections.abc import Iterator
from pathlib import Path

import fakeredis
import pytest
import redis.asyncio as redis

from nn.inference import Prediction
from nn_service import worker as worker_module
from nn_service.config import get_settings
from nn_service.jobs import Job, JobQueue
from nn_service.worker import Worker

PREDICTION = Prediction(
    label="car", confidence=0.8, probabilities={"car": 0.8, "x": 0.2}
)


class _StubClassifier:
    def __init__(self, kind: str, fail_on: bytes | None = None) -> None:
        self.kind = kind
        self.fail_on = fail_on
        self.threads: list[int] = []

    def predict(self, payload: bytes) -> Prediction:
        self.threads.append(threading.get_ident())
        if payload == self.fail_on:
            raise RuntimeError("secret detail")
        return PREDICTION


@pytest.fixture
def queue() -> JobQueue:
    return JobQueue(fakeredis.FakeAsyncRedis(), ttl_seconds=60)


@pytest.fixture
def stubs() -> dict[str, _StubClassifier]:
    return {"text": _StubClassifier("text"), "document": _StubClassifier("document")}


async def test_success_completes_the_job(
    queue: JobQueue, stubs: dict[str, _StubClassifier]
) -> None:
    job = await queue.enqueue("text", b"car loan")
    assert await Worker(queue, stubs).run_once(0.1) is True
    done = await queue.get(job.id)
    assert done.status == "done"
    assert done.result == PREDICTION.to_dict()


async def test_exception_fails_the_job_and_the_next_job_still_runs(
    queue: JobQueue,
) -> None:
    worker = Worker(queue, {"text": _StubClassifier("text", fail_on=b"bad")})
    first = await queue.enqueue("text", b"bad")
    second = await queue.enqueue("text", b"good")
    await worker.run_once(0.1)
    await worker.run_once(0.1)
    failed = await queue.get(first.id)
    assert failed.status == "failed"
    assert failed.error == "inference failed: RuntimeError"
    assert "secret detail" not in failed.error
    assert (await queue.get(second.id)).status == "done"


async def test_unknown_kind_fails_the_job(queue: JobQueue) -> None:
    job = await queue.enqueue("document", b"page")
    await Worker(queue, {"text": _StubClassifier("text")}).run_once(0.1)
    failed = await queue.get(job.id)
    assert failed.status == "failed"
    assert "'document'" in failed.error


async def test_empty_queue_returns_false(
    queue: JobQueue, stubs: dict[str, _StubClassifier]
) -> None:
    assert await Worker(queue, stubs).run_once(0.1) is False


async def test_inference_runs_off_the_event_loop(
    queue: JobQueue, stubs: dict[str, _StubClassifier]
) -> None:
    await queue.enqueue("text", b"car")
    await Worker(queue, stubs).run_once(0.1)
    assert stubs["text"].threads
    assert stubs["text"].threads[0] != threading.get_ident()


async def test_job_finished_event_is_emitted(
    queue: JobQueue,
    stubs: dict[str, _StubClassifier],
    capsys: pytest.CaptureFixture[str],
) -> None:
    job = await queue.enqueue("text", b"car", request_id="req-7")
    await Worker(queue, stubs).run_once(0.1)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    finished = [e for e in events if e["event"] == "job_finished"]
    assert len(finished) == 1
    assert finished[0]["job_id"] == job.id
    assert finished[0]["request_id"] == "req-7"
    assert finished[0]["status"] == "done"
    assert finished[0]["label"] == "car"
    assert finished[0]["duration_ms"] >= 0


class _FlakyQueue:
    """Claims fail once with a connection error, then delegate."""

    def __init__(self, inner: JobQueue) -> None:
        self.inner = inner
        self.failures = 1

    async def claim(self, timeout: float) -> tuple[Job, bytes] | None:
        if self.failures:
            self.failures -= 1
            raise redis.ConnectionError("connection refused")
        return await self.inner.claim(timeout)

    def __getattr__(self, name: str):  # noqa: ANN204
        return getattr(self.inner, name)


async def test_run_forever_survives_a_redis_outage(
    queue: JobQueue,
    stubs: dict[str, _StubClassifier],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "REDIS_BACKOFF_SECONDS", 0.0)
    job = await queue.enqueue("text", b"car")
    task = asyncio.create_task(Worker(_FlakyQueue(queue), stubs).run_forever(0.05))
    try:
        for _ in range(100):
            if (await queue.get(job.id)).status == "done":
                break
            await asyncio.sleep(0.02)
        assert (await queue.get(job.id)).status == "done"
        assert not task.done()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


@pytest.fixture
def clean_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    # Away from the repository's .env, which may one day set CS_REDIS_URL.
    monkeypatch.chdir(tmp_path)
    for name in ("CS_REDIS_URL", "CS_NN_MODEL_DIR", "CS_READY_FILE"):
        monkeypatch.delenv(name, raising=False)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def test_main_requires_redis_url(
    clean_settings: None, restore_root_logging: logging.Logger
) -> None:
    with pytest.raises(SystemExit, match="CS_REDIS_URL"):
        worker_module.main()


def test_main_fails_when_an_artifact_is_missing(
    clean_settings: None,
    restore_root_logging: logging.Logger,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CS_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("CS_NN_MODEL_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        worker_module.main()


class _BrokenOnceQueue(_FlakyQueue):
    """Claims fail once with an unexpected error, then delegate."""

    async def claim(self, timeout: float) -> tuple[Job, bytes] | None:
        if self.failures:
            self.failures -= 1
            raise KeyError("kind")
        return await self.inner.claim(timeout)


async def test_run_forever_survives_an_unexpected_error(
    queue: JobQueue,
    stubs: dict[str, _StubClassifier],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(worker_module, "REDIS_BACKOFF_SECONDS", 0.0)
    job = await queue.enqueue("text", b"car")
    task = asyncio.create_task(Worker(_BrokenOnceQueue(queue), stubs).run_forever(0.05))
    try:
        for _ in range(100):
            if (await queue.get(job.id)).status == "done":
                break
            await asyncio.sleep(0.02)
        assert (await queue.get(job.id)).status == "done"
        assert not task.done()
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task


async def test_stop_ends_run_forever_after_the_current_job(
    queue: JobQueue, stubs: dict[str, _StubClassifier]
) -> None:
    worker = Worker(queue, stubs)
    job = await queue.enqueue("text", b"car")
    task = asyncio.create_task(worker.run_forever(0.05))
    for _ in range(100):
        if (await queue.get(job.id)).status == "done":
            break
        await asyncio.sleep(0.02)
    worker.stop()
    await asyncio.wait_for(task, timeout=2)
    assert (await queue.get(job.id)).status == "done"


class _DownQueue:
    """A queue whose Redis does not answer."""

    async def ping(self) -> None:
        raise redis.ConnectionError("down")

    async def aclose(self) -> None:
        return None


async def test_ready_file_exists_only_while_the_worker_serves(
    queue: JobQueue, stubs: dict[str, _StubClassifier], tmp_path: Path
) -> None:
    ready = tmp_path / "ready"
    worker = Worker(queue, stubs)
    task = asyncio.create_task(worker_module._serve(queue, worker, ready))
    for _ in range(100):
        if ready.exists():
            break
        await asyncio.sleep(0.02)
    assert ready.exists()
    worker.stop()
    await asyncio.wait_for(task, timeout=3)
    assert not ready.exists()


async def test_no_ready_file_when_redis_does_not_answer(
    stubs: dict[str, _StubClassifier], tmp_path: Path
) -> None:
    ready = tmp_path / "ready"
    down = _DownQueue()
    with pytest.raises(redis.ConnectionError):
        await worker_module._serve(down, Worker(down, stubs), ready)  # type: ignore[arg-type]
    assert not ready.exists()


def test_main_removes_a_stale_ready_file_before_loading(
    clean_settings: None,
    restore_root_logging: logging.Logger,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """A container restart in the same pod keeps /tmp, and with it the old file."""
    ready = tmp_path / "ready"
    ready.touch()
    monkeypatch.setenv("CS_REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv("CS_NN_MODEL_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("CS_READY_FILE", str(ready))
    with pytest.raises(FileNotFoundError):
        worker_module.main()
    assert not ready.exists()
