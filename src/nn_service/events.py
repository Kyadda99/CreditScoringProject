"""Job lifecycle events, one JSON line each on stdout."""

from __future__ import annotations

from api.events import emit_event


def emit_job_enqueued(
    request_id: str | None, job_id: str, kind: str, payload_bytes: int
) -> None:
    """Emit when the API has stored a job.

    Args:
        request_id: X-Request-ID of the creating request.
        job_id: Id of the new job.
        kind: Job kind.
        payload_bytes: Size of the stored payload.
    """
    emit_event(
        "job_enqueued",
        request_id=request_id,
        job_id=job_id,
        kind=kind,
        payload_bytes=payload_bytes,
    )


def emit_job_finished(
    request_id: str | None,
    job_id: str,
    kind: str,
    status: str,
    duration_ms: float,
    label: str | None,
    confidence: float | None,
) -> None:
    """Emit when the worker has finished a job, successfully or not.

    Args:
        request_id: X-Request-ID of the request that created the job.
        job_id: Id of the job.
        kind: Job kind.
        status: `done` or `failed`.
        duration_ms: Time from claim to outcome.
        label: Predicted class, when done.
        confidence: Probability of `label`, when done.
    """
    emit_event(
        "job_finished",
        request_id=request_id,
        job_id=job_id,
        kind=kind,
        status=status,
        duration_ms=duration_ms,
        label=label,
        confidence=confidence,
    )


def emit_classifier_loaded(kind: str, model_path: str, load_ms: float) -> None:
    """Emit once per classifier when the worker starts.

    Args:
        kind: Job kind the classifier serves.
        model_path: Bundle it was loaded from.
        load_ms: Time spent loading it.
    """
    emit_event("classifier_loaded", kind=kind, model_path=model_path, load_ms=load_ms)
