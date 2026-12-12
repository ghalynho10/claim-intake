"""The one place that maps the review errors to HTML pages (spec 0007, AC-2).

The pages carry fixed text only: never a value, the reviewer's name, a URL or
an exception message. These handlers cover the names `db/review.py` defines,
which share no base class with the `/api` errors, plus Starlette's own 404 and
405 and any unexpected error, but only on the page paths (`/` and `/claims…`).
Every other path keeps the framework's default response, so `/api` still
answers JSON and `/static` a plain 404.
"""

import uuid

from fastapi import FastAPI, Request, status
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import PlainTextResponse, Response
from starlette.exceptions import HTTPException as StarletteHTTPException

from claim_intake.db.review import NotPendingReview, ReviewClaimNotFound, StaleApproval
from claim_intake.ui.pages import (
    CONFLICT_TEXT,
    CONFLICT_TITLE,
    ERROR_TEXT,
    ERROR_TEXT_NO_CLAIM,
    ERROR_TITLE,
    NOT_FOUND_TEXT,
    NOT_FOUND_TITLE,
    STALE_TEXT,
    STALE_TITLE,
    MessagePage,
    message_page,
    render_page,
)


def is_page_path(path: str) -> bool:
    return path == "/" or path == "/claims" or path.startswith("/claims/")


def _message(request: Request, page: MessagePage, status_code: int) -> Response:
    return render_page(request, "message.html", page, status_code)


def _not_found_page(request: Request) -> Response:
    return _message(
        request, message_page(NOT_FOUND_TITLE, NOT_FOUND_TEXT), status.HTTP_404_NOT_FOUND
    )


def _not_found(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ReviewClaimNotFound)
    return _not_found_page(request)


def _conflict(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, NotPendingReview)
    return _message(
        request,
        message_page(CONFLICT_TITLE, CONFLICT_TEXT, exc.claim_id),
        status.HTTP_409_CONFLICT,
    )


def _stale(request: Request, exc: Exception) -> Response:
    """Spec 0009, AC-5: the document changed after the page was drawn."""
    assert isinstance(exc, StaleApproval)
    return _message(
        request,
        message_page(STALE_TITLE, STALE_TEXT, exc.claim_id),
        status.HTTP_409_CONFLICT,
    )


async def _http_error(request: Request, exc: Exception) -> Response:
    """Starlette's own 404 and 405 on a page path show the claim 404 page."""
    assert isinstance(exc, StarletteHTTPException)
    if is_page_path(request.url.path) and exc.status_code in (
        status.HTTP_404_NOT_FOUND,
        status.HTTP_405_METHOD_NOT_ALLOWED,
    ):
        return _not_found_page(request)
    return await http_exception_handler(request, exc)


def _claim_in_path(request: Request) -> uuid.UUID | None:
    raw = request.path_params.get("claim_id")
    try:
        return uuid.UUID(str(raw)) if raw is not None else None
    except ValueError:
        return None


def _server_error(request: Request, exc: Exception) -> Response:
    """Any unexpected error on a page path: a page of fixed text, linking the
    claim when the path names one. Starlette still raises the error after
    this response, so the server logs it as before."""
    if not is_page_path(request.url.path):
        return PlainTextResponse("Internal Server Error", status_code=500)
    # The text points where the page's buttons go: the claim, or the queue.
    claim_id = _claim_in_path(request)
    text = ERROR_TEXT if claim_id is not None else ERROR_TEXT_NO_CLAIM
    return _message(
        request,
        message_page(ERROR_TITLE, text, claim_id),
        status.HTTP_500_INTERNAL_SERVER_ERROR,
    )


def register_review_error_handlers(app: FastAPI) -> None:
    """Map each review error to its page, in this one place."""
    app.add_exception_handler(ReviewClaimNotFound, _not_found)
    app.add_exception_handler(NotPendingReview, _conflict)
    app.add_exception_handler(StaleApproval, _stale)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(Exception, _server_error)
