"""The review pages: the queue, a claim's screen, and approve, reject and retry
(spec 0005, spec 0007).

Post, redirect, get: each POST ends in a 303 to the claim page, which reads the
result from the database. The checks on approve and reject run in a fixed
order (spec 0009): 404 (unknown or malformed id), 409 stale (a valid
`claim_version` that is not the claim's current one, whatever the status),
409 not pending review (this includes an invalid `claim_version` on a claim
that is not pending), then 422 (the form, a bad `claim_version` included).
The guarded `UPDATE` in `db/review.py` is the real guard; these early checks
only choose the page. A `GET` of an action path (a bookmark, a typed address,
Back after a form error) answers 303 to the claim page, so it never shows a
bare 405.
"""

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, Request, status
from fastapi.responses import RedirectResponse, Response

from claim_intake.api.deps import ClaimsSystemDep, GraphDep, SessionsDep
from claim_intake.db.queue import read_queue
from claim_intake.db.review import (
    NotPendingReview,
    ReviewClaimNotFound,
    ReviewView,
    StaleApproval,
    approve_claim,
    claim_exists,
    read_review,
    reject_claim,
)
from claim_intake.db.states import ClaimStatus, EvidenceStatus, WriteStatus
from claim_intake.graph.flow import resume_after_decision
from claim_intake.graph.save import SaveOutcome, save_approved
from claim_intake.logging import claim_id_var, log_event
from claim_intake.ui.forms import (
    FormRejected,
    parse_claim_version,
    parse_reject_form,
    parse_review_form,
)
from claim_intake.ui.pages import (
    QUEUE_URL,
    claim_screen,
    claim_url,
    queue_page,
    render_page,
    review_page,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["review"])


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


def _render(
    request: Request,
    template: str,
    page: object,
    status_code: int = status.HTTP_200_OK,
) -> Response:
    return render_page(request, template, page, status_code)


def _check_decidable(view: ReviewView, items: list[tuple[str, str]]) -> None:
    """Steps 2 and 3 of the approve and reject check (spec 0009): a stale
    version first, whatever the status, then the status. A version that does
    not parse is left to the form's 422, or to the not pending 409."""
    seen = parse_claim_version(items)
    if seen is not None and seen != view.version:
        raise StaleApproval(view.id)
    if view.status != ClaimStatus.PENDING_REVIEW:
        raise NotPendingReview(view.id)


def _to_claim(claim_id: uuid.UUID) -> Response:
    return RedirectResponse(claim_url(claim_id), status_code=status.HTTP_303_SEE_OTHER)


@router.get("/")
def home() -> Response:
    """The queue is the start page."""
    return RedirectResponse(QUEUE_URL, status_code=status.HTTP_302_FOUND)


@router.get("/claims")
def queue(request: Request, sessions: SessionsDep) -> Response:
    """What needs action first, then the latest closed claims, from status only."""
    with sessions() as session:
        data = read_queue(session)
    return _render(request, "queue.html", queue_page(data))


@router.get("/claims/{claim_id}")
def get_claim(
    claim_id: str, request: Request, sessions: SessionsDep, claims_system: ClaimsSystemDep
) -> Response:
    """The claim's screen; which one depends on the claim's status."""
    cid = _parse_id(claim_id)
    with sessions() as session:
        view = read_review(session, cid)
        record = (
            claims_system.read(session, cid, view.version)
            if view.status == ClaimStatus.SAVED
            else None
        )
    screen = claim_screen(view, record)
    return _render(request, screen.template, screen.page)


@router.get("/claims/{claim_id}/approve")
@router.get("/claims/{claim_id}/reject")
@router.get("/claims/{claim_id}/save")
def action_get(claim_id: str, sessions: SessionsDep) -> Response:
    """An action path opened with `GET` goes to the claim page."""
    cid = _parse_id(claim_id)
    with sessions() as session:
        if not claim_exists(session, cid):
            raise ReviewClaimNotFound()
    return _to_claim(cid)


@router.post("/claims/{claim_id}/approve")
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
        _check_decidable(view, items)
        found = {f.name for f in view.fields if f.evidence_status == EvidenceStatus.FOUND}
        current = {f.name: (f.value or "").strip() for f in view.fields}
        form = parse_review_form(items, found, current)
        if isinstance(form, FormRejected):
            # The page shows the reviewer's typed values again so no edit is
            # lost; the messages and the summary name the boxes only.
            page = review_page(view, refill=form.refill, errors=form.errors)
            return _render(request, "review.html", page, status.HTTP_422_UNPROCESSABLE_CONTENT)

        with sessions.begin() as session:
            approval = approve_claim(
                session,
                cid,
                form.reviewer_name,
                form.values,
                form.rejected,
                seen_version=form.claim_version,
            )
        log_event(
            logger,
            "review.approved",
            corrected=len(approval.corrected),
            rejected=len(approval.rejected),
        )
        resume_after_decision(graph, sessions, claims_system, cid)
    return _to_claim(cid)


@router.post("/claims/{claim_id}/reject")
def reject(
    claim_id: str,
    request: Request,
    items: FormItemsDep,
    sessions: SessionsDep,
    graph: GraphDep,
    claims_system: ClaimsSystemDep,
) -> Response:
    """Reject in one transaction, then resume the paused flow so it ends; the
    save step finds no approved decision and writes nothing."""
    cid = _parse_id(claim_id)
    with _claim_context(cid):
        with sessions() as session:
            view = read_review(session, cid)
        _check_decidable(view, items)
        form = parse_reject_form(items)
        if isinstance(form, FormRejected):
            page = review_page(view, refill=form.refill, errors=form.errors, reject_open=True)
            return _render(request, "review.html", page, status.HTTP_422_UNPROCESSABLE_CONTENT)

        with sessions.begin() as session:
            reject_claim(session, cid, form.reviewer_name, seen_version=form.claim_version)
        log_event(logger, "review.rejected")
        resume_after_decision(graph, sessions, claims_system, cid)
    return _to_claim(cid)


@router.post("/claims/{claim_id}/save")
def retry_save(claim_id: str, sessions: SessionsDep, claims_system: ClaimsSystemDep) -> Response:
    """Retry: the same save function, the decision's stored payload, the same
    key. A decision in `conflict` can never be saved, so it is not tried: one
    log event with the outcome only, then the claim page (spec 0009, AC-18).
    This early `write_status` read only picks the page; the save itself checks
    the decision again under its locks."""
    cid = _parse_id(claim_id)
    with _claim_context(cid):
        with sessions() as session:
            view = read_review(session, cid)
        if view.status not in (ClaimStatus.APPROVED, ClaimStatus.SAVED):
            raise NotPendingReview(cid)
        if view.decision is not None and view.decision.write_status is WriteStatus.CONFLICT:
            log_event(logger, "review.save_outcome", outcome=SaveOutcome.CONFLICT.value)
        else:
            save_approved(sessions, claims_system, cid)
    return _to_claim(cid)
