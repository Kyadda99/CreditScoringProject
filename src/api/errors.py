"""Exception handlers shared by the scoring service and the job service."""

from __future__ import annotations

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


async def validation_error_handler(
    request: Request, exc: RequestValidationError
) -> JSONResponse:
    """Return 422 without echoing the raw input back.

    The default FastAPI handler puts the original value in an `input` field.
    For `Infinity` the JSON encoder fails on it and the client gets a 500
    instead of a 422.

    Args:
        request: Request that failed validation.
        exc: Validation exception carrying the list of errors.

    Returns:
        A 422 response with the location, message and type of each error.
    """
    return JSONResponse(
        status_code=422,
        content={
            "detail": [
                {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
                for error in exc.errors()
            ]
        },
    )
