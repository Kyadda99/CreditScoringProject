"""Worker process: claims jobs from the queue and classifies them.

Runs separately from the API so the number of inference processes scales on
its own. Inference is CPU-bound and runs in a thread, keeping the event loop
free to talk to Redis.
"""

from __future__ import annotations

import asyncio
import logging
import signal
import time
from collections.abc import Mapping
from pathlib import Path

import redis.asyncio as redis

from nn.inference import ARTIFACTS, Classifier
from nn_service.config import get_settings
from nn_service.events import emit_classifier_loaded, emit_job_finished
from nn_service.jobs import JobQueue, connect

logger = logging.getLogger(__name__)

# BRPOP timeout; also bounds how long a stop request waits.
POLL_SECONDS: float = 1.0
# Pause after a Redis error, so an outage is not a busy loop.
REDIS_BACKOFF_SECONDS: float = 2.0
# Read timeout; above POLL_SECONDS so an idle BRPOP is not cut short.
REDIS_SOCKET_TIMEOUT_SECONDS: float = POLL_SECONDS + 5.0


class Worker:
    """Takes one job at a time and records its outcome.

    A failing classifier fails only its own job; the worker carries on.
    """

    def __init__(self, queue: JobQueue, classifiers: Mapping[str, Classifier]) -> None:
        """Take the queue and a classifier per job kind.

        Args:
            queue: Job queue.
            classifiers: Classifiers keyed by job kind.
        """
        self.queue = queue
        self.classifiers = classifiers
        self._stopping = asyncio.Event()

    def stop(self) -> None:
        """Ask `run_forever` to return once the current job is finished."""
        self._stopping.set()

    async def run_once(self, timeout: float) -> bool:
        """Process at most one job.

        Args:
            timeout: Seconds to wait for a job.

        Returns:
            False when no job was claimed.
        """
        claimed = await self.queue.claim(timeout)
        if claimed is None:
            return False
        job, payload = claimed
        started = time.perf_counter()
        label: str | None = None
        confidence: float | None = None

        classifier = self.classifiers.get(job.kind)
        if classifier is None:
            status = "failed"
            await self.queue.fail(job.id, f"no classifier for kind '{job.kind}'")
        else:
            try:
                prediction = await asyncio.to_thread(classifier.predict, payload)
            except Exception as exc:
                # The client sees only the exception type; the trace may hold
                # model or input details.
                logger.exception("Job %s failed.", job.id)
                status = "failed"
                await self.queue.fail(job.id, f"inference failed: {type(exc).__name__}")
            else:
                status = "done"
                label, confidence = prediction.label, prediction.confidence
                await self.queue.complete(job.id, prediction.to_dict())

        emit_job_finished(
            request_id=job.request_id,
            job_id=job.id,
            kind=job.kind,
            status=status,
            duration_ms=round((time.perf_counter() - started) * 1000, 3),
            label=label,
            confidence=confidence,
        )
        return True

    async def run_forever(self, timeout: float = POLL_SECONDS) -> None:
        """Process jobs until `stop`, riding out Redis outages and bugs.

        An unexpected error is logged with its trace and the loop continues,
        so one malformed job cannot stop the worker.

        Args:
            timeout: Seconds each claim waits for a job.
        """
        outage = False
        while not self._stopping.is_set():
            try:
                await self.run_once(timeout)
            except redis.RedisError as exc:
                if not outage:
                    logger.warning("Redis unreachable, retrying: %s", exc)
                    outage = True
                await asyncio.sleep(REDIS_BACKOFF_SECONDS)
            except Exception:
                logger.exception("Unexpected error while processing a job.")
                await asyncio.sleep(REDIS_BACKOFF_SECONDS)
            else:
                if outage:
                    logger.info("Redis reachable again.")
                    outage = False


def _install_stop_handlers(worker: Worker) -> None:
    """Stop the worker on SIGTERM (container stop) and SIGINT (Ctrl+C).

    Without a handler, Python as PID 1 ignores SIGTERM and the container is
    killed mid-job after the grace period.
    """
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, worker.stop)
        except NotImplementedError:
            # Windows event loops have no add_signal_handler.
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(worker.stop))


async def _serve(
    queue: JobQueue, worker: Worker, ready_file: Path | None = None
) -> None:
    _install_stop_handlers(worker)
    try:
        await queue.ping()
        if ready_file is not None:
            ready_file.touch()
        logger.info("Worker ready; waiting for jobs.")
        await worker.run_forever()
        logger.info("Worker stopped.")
    finally:
        if ready_file is not None:
            ready_file.unlink(missing_ok=True)
        await queue.aclose()


def main() -> None:
    """Run the worker: load both networks, connect to Redis, process jobs.

    Raises:
        SystemExit: `CS_REDIS_URL` is not set.
        FileNotFoundError: A network bundle is missing.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        force=True,
    )
    settings = get_settings()
    if not settings.redis_url:
        raise SystemExit("CS_REDIS_URL is not set; the worker needs the job queue.")
    if settings.ready_file is not None:
        settings.ready_file.unlink(missing_ok=True)

    classifiers: dict[str, Classifier] = {}
    for cls, filename in ARTIFACTS:
        path = settings.nn_model_dir / filename
        started = time.perf_counter()
        classifiers[cls.kind] = cls.from_artifact(path)
        emit_classifier_loaded(
            cls.kind, str(path), round((time.perf_counter() - started) * 1000, 3)
        )

    client = connect(settings.redis_url, socket_timeout=REDIS_SOCKET_TIMEOUT_SECONDS)
    queue = JobQueue(client, settings.job_ttl_seconds)
    try:
        asyncio.run(_serve(queue, Worker(queue, classifiers), settings.ready_file))
    except KeyboardInterrupt:
        logger.info("Worker stopped.")
