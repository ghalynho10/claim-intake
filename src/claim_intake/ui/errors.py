"""The one place that maps the review errors to HTML pages.

The pages carry fixed text only: never a value, the reviewer's name, a URL or
an exception message. These handlers cover the names `db/review.py` defines,
which share no base class with the `/api` errors.
"""

from fastapi import FastAPI, Request, status
from fastapi.responses import Response

from claim_intake.db.review import NotPendingReview, ReviewClaimNotFound
from claim_intake.ui.pages import CONFLICT_TEXT, NOT_FOUND_TEXT, templates


def _not_found(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, ReviewClaimNotFound)
    return templates.TemplateResponse(
        request,
        "message.html",
        {"title": "Claim not found", "text": NOT_FOUND_TEXT, "claim_id": None},
        status_code=status.HTTP_404_NOT_FOUND,
    )


def _conflict(request: Request, exc: Exception) -> Response:
    assert isinstance(exc, NotPendingReview)
    return templates.TemplateResponse(
        request,
        "message.html",
        {"title": "Claim not changed", "text": CONFLICT_TEXT, "claim_id": str(exc.claim_id)},
        status_code=status.HTTP_409_CONFLICT,
    )


def register_review_error_handlers(app: FastAPI) -> None:
    """Map each review error to its page, in this one place."""
    app.add_exception_handler(ReviewClaimNotFound, _not_found)
    app.add_exception_handler(NotPendingReview, _conflict)
