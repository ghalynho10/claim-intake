"""The review pages: show a claim, approve it, and retry its save (spec 0005).

Post, redirect, get: each POST ends in a 303 to the claim page, which reads the
result from the database. The checks on approve run in a fixed order: 404
(unknown or malformed id), 409 (not pending review), then 422 (the form).
"""

import logging
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import RedirectResponse, Response

from claim_intake.api.deps import ClaimsSystemDep, GraphDep, SessionsDep
from claim_intake.claims_system.client import SavedRecord
from claim_intake.db.review import (
    NotPendingReview,
    ReviewClaimNotFound,
    ReviewView,
    approve_claim,
    read_review,
)
from claim_intake.db.states import ClaimStatus, EvidenceStatus
from claim_intake.graph.flow import resume_after_approval
from claim_intake.graph.save import save_approved
from claim_intake.logging import claim_id_var, log_event
from claim_intake.ui.forms import FormError, FormRejected, parse_review_form
from claim_intake.ui.pages import (
    CLAIM_STATUS_TEXT,
    SAVE_NOT_FINISHED,
    field_rows,
    templates,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/claims", tags=["review"])


def _parse_id(claim_id: str) -> uuid.UUID:
    # Parsed here, not by FastAPI, so a malformed id is a 404 and not a 422.
    try:
        return uuid.UUID(claim_id)
    except ValueError:
        raise ReviewClaimNotFound() from None


@contextmanager
def _claim_context(claim_id: uuid.UUID) -> Iterator[None]:
    token = claim_id_var.set(str(claim_id))
    try:
        yield
    finally:
        claim_id_var.reset(token)


async def form_items(request: Request) -> list[tuple[str, str]]:
    """Every text pair of the form body in order, repeats kept, so the form
    parser can refuse a repeated or missing key. Uploaded files are dropped."""
    form = await request.form()
    return [(key, value) for key, value in form.multi_items() if isinstance(value, str)]


FormItemsDep = Annotated[list[tuple[str, str]], Depends(form_items)]


def _page(
    request: Request,
    view: ReviewView,
    *,
    record: SavedRecord | None = None,
    refill: Mapping[str, str] | None = None,
    errors: Sequence[FormError] = (),
    status_code: int = status.HTTP_200_OK,
) -> Response:
    by_target = {error.target: error.text for error in errors}
    context: dict[str, Any] = {
        "claim": view,
        "status_text": CLAIM_STATUS_TEXT[view.status],
        "rows": field_rows(view, record, refill, by_target),
        "record": record,
        "errors": errors,
        "reviewer_name": (refill or {}).get("reviewer_name", ""),
        "reviewer_error": by_target.get("reviewer_name"),
        "save_not_finished": SAVE_NOT_FINISHED,
    }
    return templates.TemplateResponse(request, "claim.html", context, status_code=status_code)


@router.get("/{claim_id}")
def get_claim(
    claim_id: str, request: Request, sessions: SessionsDep, claims_system: ClaimsSystemDep
) -> Response:
    """The claim page; what it shows depends on the claim's status."""
    cid = _parse_id(claim_id)
    with sessions() as session:
        view = read_review(session, cid)
        record = (
            claims_system.read(session, cid, view.version)
            if view.status == ClaimStatus.SAVED
            else None
        )
    return _page(request, view, record=record)


@router.post("/{claim_id}/approve")
def approve(
    claim_id: str,
    request: Request,
    items: FormItemsDep,
    sessions: SessionsDep,
    graph: GraphDep,
    claims_system: ClaimsSystemDep,
) -> Response:
    """Decide in one transaction, then resume the paused flow to save."""
    cid = _parse_id(claim_id)
    with _claim_context(cid):
        with sessions() as session:
            view = read_review(session, cid)
        if view.status != ClaimStatus.PENDING_REVIEW:
            raise NotPendingReview(cid)
        found = {f.name for f in view.fields if f.evidence_status == EvidenceStatus.FOUND}
        form = parse_review_form(items, found)
        if isinstance(form, FormRejected):
            # The page shows the reviewer's typed values again so no edit is
            # lost; the messages and the summary name the boxes only.
            return _page(
                request,
                view,
                refill=form.refill,
                errors=form.errors,
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            )

        with sessions.begin() as session:
            approval = approve_claim(session, cid, form.reviewer_name, form.values)
        log_event(logger, "review.approved", corrected=len(approval.corrected))
        resume_after_approval(graph, sessions, claims_system, cid)
    return RedirectResponse(f"/claims/{cid}", status_code=status.HTTP_303_SEE_OTHER)


@router.post("/{claim_id}/save")
def retry_save(claim_id: str, sessions: SessionsDep, claims_system: ClaimsSystemDep) -> Response:
    """Retry: the same save function, the decision's stored payload, the same key."""
    cid = _parse_id(claim_id)
    with _claim_context(cid):
        with sessions() as session:
            view = read_review(session, cid)
        if view.status not in (ClaimStatus.APPROVED, ClaimStatus.SAVED):
            raise NotPendingReview(cid)
        save_approved(sessions, claims_system, cid)
    return RedirectResponse(f"/claims/{cid}", status_code=status.HTTP_303_SEE_OTHER)
