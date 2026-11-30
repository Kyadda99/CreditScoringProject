from __future__ import annotations

import asyncio
import time

import fakeredis
import pytest
import redis.asyncio as redis

from nn_service.jobs import JOB_KEY, PAYLOAD_KEY, QUEUE_KEY, JobQueue

RESULT = {"label": "x", "confidence": 0.9, "probabilities": {"x": 0.9, "y": 0.1}}


@pytest.fixture
def queue() -> JobQueue:
    return JobQueue(fakeredis.FakeAsyncRedis(), ttl_seconds=60)


async def test_enqueue_returns_a_queued_job_with_ttl(queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"abc")
    assert job.status == "queued"
    assert job.kind == "text"
    assert job.result is None
    assert job.error is None
    assert len(job.id) == 32
    assert 0 < await queue.client.ttl(JOB_KEY.format(job.id)) <= 60
    assert 0 < await queue.client.ttl(PAYLOAD_KEY.format(job.id)) <= 60
    assert await queue.client.llen(QUEUE_KEY) == 1


async def test_claim_returns_the_payload_and_marks_running(queue: JobQueue) -> None:
    queued = await queue.enqueue("document", b"abc")
    claimed = await queue.claim(0.1)
    assert claimed is not None
    job, payload = claimed
    assert job.id == queued.id
    assert job.kind == "document"
    assert job.status == "running"
    assert payload == b"abc"
    assert (await queue.get(queued.id)).status == "running"


async def test_claim_is_fifo(queue: JobQueue) -> None:
    first = await queue.enqueue("text", b"a")
    await queue.enqueue("text", b"b")
    job, payload = await queue.claim(0.1)
    assert job.id == first.id
    assert payload == b"a"


async def test_complete_stores_the_result_and_drops_the_payload(
    queue: JobQueue,
) -> None:
    job = await queue.enqueue("text", b"abc")
    await queue.claim(0.1)
    await queue.complete(job.id, RESULT)
    done = await queue.get(job.id)
    assert done.status == "done"
    assert done.result == RESULT
    assert done.error is None
    assert not await queue.client.exists(PAYLOAD_KEY.format(job.id))
    assert await queue.client.ttl(JOB_KEY.format(job.id)) > 0


async def test_fail_stores_the_error(queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"abc")
    await queue.claim(0.1)
    await queue.fail(job.id, "boom")
    failed = await queue.get(job.id)
    assert failed.status == "failed"
    assert failed.error == "boom"
    assert failed.result is None
    assert not await queue.client.exists(PAYLOAD_KEY.format(job.id))


async def test_claim_on_empty_queue_returns_none_after_timeout(
    queue: JobQueue,
) -> None:
    started = time.perf_counter()
    assert await queue.claim(0.2) is None
    assert time.perf_counter() - started >= 0.15


async def test_unknown_id_is_none(queue: JobQueue) -> None:
    assert await queue.get("0" * 32) is None


async def test_expired_job_is_none(queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"abc")
    await queue.client.pexpire(JOB_KEY.format(job.id), 1)
    await asyncio.sleep(0.05)
    assert await queue.get(job.id) is None


async def test_request_id_round_trips(queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"abc", request_id="req-1")
    assert job.request_id == "req-1"
    assert (await queue.get(job.id)).request_id == "req-1"
    claimed, _ = await queue.claim(0.1)
    assert claimed.request_id == "req-1"


async def test_stale_queue_entry_is_dropped(queue: JobQueue) -> None:
    stale = await queue.enqueue("text", b"a")
    fresh = await queue.enqueue("text", b"b")
    await queue.client.delete(JOB_KEY.format(stale.id))
    assert await queue.claim(0.1) is None
    job, payload = await queue.claim(0.1)
    assert job.id == fresh.id
    assert payload == b"b"


async def test_ping_raises_when_redis_is_down() -> None:
    server = fakeredis.FakeServer()
    server.connected = False
    queue = JobQueue(fakeredis.FakeAsyncRedis(server=server), ttl_seconds=60)
    with pytest.raises(redis.ConnectionError):
        await queue.ping()


async def test_finishing_an_expired_job_does_not_resurrect_it(
    queue: JobQueue,
) -> None:
    job = await queue.enqueue("text", b"abc")
    await queue.claim(0.1)
    await queue.client.delete(JOB_KEY.format(job.id))
    await queue.complete(job.id, RESULT)
    await queue.fail(job.id, "boom")
    assert await queue.get(job.id) is None


async def test_hash_without_kind_reads_as_missing(queue: JobQueue) -> None:
    """A partial hash (an expiry raced a status write) is treated as gone."""
    await queue.client.hset(JOB_KEY.format("a" * 32), mapping={"status": "running"})
    assert await queue.get("a" * 32) is None


async def test_claim_never_leaves_a_hash_without_ttl(queue: JobQueue) -> None:
    job = await queue.enqueue("text", b"abc")
    await queue.claim(0.1)
    assert await queue.client.ttl(JOB_KEY.format(job.id)) > 0


def test_connect_sets_socket_timeouts() -> None:
    from nn_service.jobs import connect

    client = connect("redis://localhost:6399/0", socket_timeout=7.0)
    kwargs = client.connection_pool.connection_kwargs
    assert kwargs["socket_timeout"] == 7.0
    assert kwargs["socket_connect_timeout"] is not None
