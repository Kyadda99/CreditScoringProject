"""Redis job queue shared by the job API and the worker.

Each job is a hash `nn:job:{id}`. Its payload lives in a separate key, so
reading a job's status never transfers the uploaded bytes. Ids wait in the
list `nn:queue`: LPUSH on enqueue, BRPOP on claim, so jobs run in arrival order.
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, cast

import redis.asyncio as redis

logger = logging.getLogger(__name__)

JobKind = Literal["text", "document"]
JobStatus = Literal["queued", "running", "done", "failed"]

JOB_KEY = "nn:job:{}"
PAYLOAD_KEY = "nn:payload:{}"
QUEUE_KEY = "nn:queue"
# A blackholed Redis then fails within seconds instead of the OS TCP timeout.
CONNECT_TIMEOUT_SECONDS: float = 5.0


@dataclass
class Job:
    """One job as stored in Redis.

    Attributes:
        id: 32-character hex id.
        kind: Which classifier the job needs.
        status: Lifecycle state.
        result: The prediction once `done`.
        error: Why the job `failed`.
        request_id: X-Request-ID of the request that created the job.
    """

    id: str
    kind: JobKind
    status: JobStatus
    result: dict[str, Any] | None
    error: str | None
    request_id: str | None = None


def _now() -> str:
    return datetime.now(UTC).isoformat()


def connect(url: str, *, socket_timeout: float) -> redis.Redis:
    """Build a pooled client with connect and read timeouts.

    Args:
        url: Redis URL.
        socket_timeout: Read timeout; must exceed any blocking command's own
            timeout, or BRPOP fails before it returns.

    Returns:
        The client.
    """
    pool = redis.ConnectionPool.from_url(
        url,
        socket_connect_timeout=CONNECT_TIMEOUT_SECONDS,
        socket_timeout=socket_timeout,
    )
    return redis.Redis.from_pool(pool)


def _job_from_hash(job_id: str, fields: dict[bytes, bytes]) -> Job | None:
    values = {key.decode(): value.decode() for key, value in fields.items()}
    if "kind" not in values or "status" not in values:
        return None
    result = values.get("result")
    return Job(
        id=job_id,
        kind=cast(JobKind, values["kind"]),
        status=cast(JobStatus, values["status"]),
        result=json.loads(result) if result else None,
        error=values.get("error") or None,
        request_id=values.get("request_id") or None,
    )


class JobQueue:
    """Stores jobs, hands them to workers and records their outcome.

    Every key expires after `ttl_seconds`. A finished job's expiry restarts
    when it finishes, so its result stays readable for one full TTL.
    """

    def __init__(self, client: redis.Redis, ttl_seconds: int) -> None:
        """Take a client and the expiry applied to every key.

        Args:
            client: Redis client.
            ttl_seconds: Lifetime of a job, its payload and its result.
        """
        self.client = client
        self.ttl_seconds = ttl_seconds

    async def enqueue(
        self, kind: JobKind, payload: bytes, *, request_id: str | None = None
    ) -> Job:
        """Store a job and its payload, then queue its id.

        Args:
            kind: Which classifier the job needs.
            payload: Bytes the classifier receives.
            request_id: X-Request-ID of the creating request.

        Returns:
            The queued job.
        """
        job_id = uuid.uuid4().hex
        now = _now()
        job_key = JOB_KEY.format(job_id)
        async with self.client.pipeline(transaction=True) as pipe:
            pipe.hset(
                job_key,
                mapping={
                    "kind": kind,
                    "status": "queued",
                    "result": "",
                    "error": "",
                    "request_id": request_id or "",
                    "created_at": now,
                    "updated_at": now,
                },
            )
            pipe.expire(job_key, self.ttl_seconds)
            pipe.set(PAYLOAD_KEY.format(job_id), payload, ex=self.ttl_seconds)
            pipe.lpush(QUEUE_KEY, job_id)
            await pipe.execute()
        return Job(job_id, kind, "queued", None, None, request_id)

    async def get(self, job_id: str) -> Job | None:
        """Read one job.

        Args:
            job_id: Id from `enqueue`.

        Returns:
            The job, or `None` when it is unknown or has expired.
        """
        fields = await self.client.hgetall(JOB_KEY.format(job_id))
        return _job_from_hash(job_id, fields) if fields else None

    async def claim(self, timeout: float) -> tuple[Job, bytes] | None:
        """Take the oldest queued job and mark it running.

        Args:
            timeout: Seconds to wait for a job.

        Returns:
            The job and its payload, or `None` when nothing arrived in time
            or the claimed job had already expired.
        """
        popped = await self.client.brpop([QUEUE_KEY], timeout=timeout)
        if popped is None:
            return None
        job_id = popped[1].decode()
        job_key = JOB_KEY.format(job_id)
        async with self.client.pipeline(transaction=False) as pipe:
            pipe.hgetall(job_key)
            pipe.get(PAYLOAD_KEY.format(job_id))
            fields, payload = await pipe.execute()
        job = _job_from_hash(job_id, fields) if fields else None
        if (
            job is None
            or payload is None
            or not await self._update_if_present(
                job_id, {"status": "running"}, finished=False
            )
        ):
            logger.warning("Dropped expired job %s from the queue.", job_id)
            return None
        job.status = "running"
        return job, payload

    async def complete(self, job_id: str, result: dict[str, Any]) -> None:
        """Record a result and release the payload.

        Args:
            job_id: Id of a claimed job.
            result: JSON-serialisable prediction.
        """
        await self._finish(job_id, {"status": "done", "result": json.dumps(result)})

    async def fail(self, job_id: str, error: str) -> None:
        """Record a failure and release the payload.

        Args:
            job_id: Id of a claimed job.
            error: Message shown to the client.
        """
        await self._finish(job_id, {"status": "failed", "error": error})

    async def _finish(self, job_id: str, fields: dict[str, str]) -> None:
        if not await self._update_if_present(job_id, fields, finished=True):
            await self.client.delete(PAYLOAD_KEY.format(job_id))
            logger.warning("Job %s expired before it finished.", job_id)

    async def _update_if_present(
        self, job_id: str, fields: dict[str, str], *, finished: bool
    ) -> bool:
        """Write status fields only while the job still exists.

        WATCH aborts the write if the hash expires after the check; a write to
        an expired job would recreate it without its kind and without a TTL.
        A finished job's TTL restarts and its payload is deleted.

        Returns:
            False when the job had expired and nothing was written.
        """
        job_key = JOB_KEY.format(job_id)
        async with self.client.pipeline(transaction=True) as pipe:
            try:
                await pipe.watch(job_key)
                if not await pipe.exists(job_key):
                    return False
                pipe.multi()
                pipe.hset(job_key, mapping={**fields, "updated_at": _now()})
                if finished:
                    pipe.expire(job_key, self.ttl_seconds)
                    pipe.delete(PAYLOAD_KEY.format(job_id))
                await pipe.execute()
            except redis.WatchError:
                return False
        return True

    async def ping(self) -> None:
        """Check the connection; raises `redis.RedisError` when unreachable."""
        await self.client.ping()

    async def aclose(self) -> None:
        """Close the client and its pool."""
        await self.client.aclose()
