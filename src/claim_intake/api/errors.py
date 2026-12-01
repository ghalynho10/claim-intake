"""The api layer's typed errors and the one place that maps them to responses.

Each error's message is fixed text written here, so a response never echoes
document text, claim values, secrets or URLs. A body that fails validation gets
each error's location, message and type only: never its input or context, which
would carry the submitted values back.
"""

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


class IntakeRejected(Exception):
    """A request refused before anything is stored or any model call is made."""

    status_code = status.HTTP_400_BAD_REQUEST

    def __init__(self, detail: str) -> None:
        super().__init__(detail)
        self.detail = detail


class ExtractionUnavailable(IntakeRejected):
    """No API key is set, so extraction cannot run (503)."""

    status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    def __init__(self) -> None:
        super().__init__("extraction is not configured")


class DocumentTooLong(IntakeRejected):
    """The document is over `MAX_DOCUMENT_CHARS` (413). States the limit only."""

    status_code = status.HTTP_413_CONTENT_TOO_LARGE

    def __init__(self, limit: int) -> None:
        super().__init__(f"document is longer than {limit} characters")


class EmptyDocument(IntakeRejected):
    """The document has no non blank line, so there is nothing to cite (422)."""

    status_code = status.HTTP_422_UNPROCESSABLE_CONTENT

    def __init__(self) -> None:
        super().__init__("document has no non blank line")


def _rejected(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, IntakeRejected)
    return JSONResponse({"detail": exc.detail}, status_code=exc.status_code)


def _invalid_request(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)
    errors = [
        {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
        for error in exc.errors()
    ]
    return JSONResponse({"detail": errors}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)


def register_error_handlers(app: FastAPI) -> None:
    """Map every typed api error to its response, in this one place."""
    app.add_exception_handler(IntakeRejected, _rejected)
    app.add_exception_handler(RequestValidationError, _invalid_request)
