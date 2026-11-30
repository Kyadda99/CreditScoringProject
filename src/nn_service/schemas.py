"""Request and response models of the job API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from nn_service.jobs import JobKind, JobStatus

MAX_TEXT_CHARS = 5000


class TextJobRequest(BaseModel):
    """A borrower's description to classify by loan purpose."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=MAX_TEXT_CHARS,
        examples=["I want to pay off my credit cards at a lower interest rate."],
    )

    @field_validator("text")
    @classmethod
    def _not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must contain more than whitespace")
        return value


class JobAccepted(BaseModel):
    """Answer to a submitted job; poll the `Location` header for the outcome."""

    job_id: str = Field(..., examples=["3f2b8c1e9d4a4b6f8e0c2a1d5b7e9f10"])
    status: Literal["queued"] = "queued"


class PredictionView(BaseModel):
    """A finished job's classification."""

    label: str
    confidence: float
    probabilities: dict[str, float]


class JobView(BaseModel):
    """A job's current state."""

    job_id: str
    kind: JobKind
    status: JobStatus
    result: PredictionView | None
    error: str | None


class HealthResponse(BaseModel):
    """Health probe body."""

    status: str
