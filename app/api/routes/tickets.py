
import logging
from collections.abc import Callable, Coroutine
from typing import Annotated, Any

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Path,
    Query,
    Response,
    status,
)
from fastapi.routing import APIRoute
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError
from starlette.requests import Request

from app.api.dependencies import (
    FORBIDDEN_DETAIL,
    require_admin,
    require_agent,
    require_agent_or_admin,
    require_any_role,
)
from app.core.audit_logging import (
    log_ticket_ai_feedback,
    log_ticket_assignment,
    log_ticket_claim,
    log_ticket_deletion,
    log_ticket_status_change,
)
from app.core.config import settings
from app.core.roles import UserRole
from app.db.database import get_db
from app.db.errors import describe_rollback_failure, rollback_failure_of
from app.ml.explainer import METHOD as EXPLANATION_METHOD
from app.ml.explainer import ExplanationReason, TermContribution
from app.ml.predictor import (
    CategoryModel,
    describe_eligibility,
    describe_suggestion,
    recorded_threshold,
)
from app.models import Ticket, User
from app.schemas.ticket import (
    MAX_DATABASE_INTEGER,
    AIExplanationCandidate,
    AIExplanationRead,
    AIExplanationTerm,
    AIFeedbackCreate,
    AIFeedbackRead,
    AIFeedbackReviewer,
    AIFeedbackSummary,
    AISuggestion,
    AssigneeSummary,
    CustomerTicketRead,
    Priority,
    StaffTicketRead,
    Status,
    TicketAssignmentUpdate,
    TicketClaim,
    TicketCreate,
    TicketEventRead,
    TicketMessageCreate,
    TicketMessageRead,
    TicketRead,
    TicketStatusUpdate,
    TicketUpdate,
)
from app.services.ticket_message_service import (
    DEFAULT_PAGE_SIZE as MESSAGE_PAGE_SIZE,
    MAX_PAGE_SIZE as MAX_MESSAGE_PAGE_SIZE,
    InvalidTicketMessageError,
    TicketMessageView,
    TicketResolvedError,
    create_ticket_message,
    list_ticket_messages,
)
from app.services.ticket_service import (
    count_tickets,
    create_ticket,
    delete_ticket,
    get_ticket_by_id,
    get_tickets,
)
from app.services.ticket_workflow import (
    AIFeedbackNotReviewableError,
    AIFeedbackUnavailableError,
    AssigneeNotAssignableError,
    CurrentReview,
    InvalidAIFeedbackError,
    InvalidStatusTransitionError,
    InvalidTicketEventError,
    InvalidTicketTextError,
    StatusChangeResult,
    TicketAlreadyAssignedError,
    TicketNotClaimableError,
    TicketNotFoundError,
    TicketPermissionError,
    TicketVersionConflictError,
    TicketWorkflowError,
    assign_ticket_with_result,
    change_ticket_status_with_result,
    claim_ticket_with_result,
    edit_ticket_with_result,
    list_ai_feedback,
    list_ticket_events,
    load_current_reviews,
    record_ai_feedback_with_result,
    resulting_category,
    same_category,
)

logger = logging.getLogger(__name__)

TICKET_NOT_FOUND_DETAIL = "Ticket not found."
VERSION_CONFLICT_DETAIL = (
    "The ticket was changed by someone else. Reload and try again."
)
INTERNAL_ERROR_DETAIL = "Internal server error."
ASSIGNED_TO_STAFF_ONLY_DETAIL = "The assigned_to filter is only available to staff."
ASSIGNED_TO_INVALID_DETAIL = "assigned_to must be 'me', 'none' or a user ID."

# "me", "none" or a positive integer of at most 19 digits.
ASSIGNED_TO_PATTERN = r"^(me|none|[1-9][0-9]{0,18})$"


# ---------------------------------------------------------------------------
# Error mapping (one place for every ticket endpoint)
# ---------------------------------------------------------------------------


def _ticket_http_error(error: Exception) -> HTTPException:
    """Translate a workflow error or stale ORM write into a safe response.

    Every detail is fixed text (the workflow errors' messages are fixed,
    and never contain submitted values). A failed rollback recorded on the
    error is logged with the allow-listed diagnostic only.
    """

    rollback_failure = rollback_failure_of(error)

    if rollback_failure is not None:
        logger.error(
            "Rolling back a rejected ticket request failed (%s).",
            describe_rollback_failure(rollback_failure),
        )

    if isinstance(error, TicketNotFoundError):
        return HTTPException(status.HTTP_404_NOT_FOUND, TICKET_NOT_FOUND_DETAIL)

    if isinstance(error, TicketPermissionError):
        return HTTPException(status.HTTP_403_FORBIDDEN, FORBIDDEN_DETAIL)

    if isinstance(error, (TicketVersionConflictError, StaleDataError)):
        return HTTPException(status.HTTP_409_CONFLICT, VERSION_CONFLICT_DETAIL)

    if isinstance(
        error,
        (
            TicketAlreadyAssignedError,
            TicketNotClaimableError,
            InvalidStatusTransitionError,
            TicketResolvedError,
            AIFeedbackNotReviewableError,
        ),
    ):
        return HTTPException(status.HTTP_409_CONFLICT, str(error))

    if isinstance(
        error,
        (
            AssigneeNotAssignableError,
            InvalidTicketMessageError,
            InvalidTicketTextError,
            InvalidAIFeedbackError,
        ),
    ):
        return HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error))

    if isinstance(error, AIFeedbackUnavailableError):
        return HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error))

    if isinstance(error, InvalidTicketEventError):
        logger.error("A ticket history event was rejected (programming error).")
    else:
        logger.error("An unexpected ticket workflow error occurred.")

    return HTTPException(
        status.HTTP_500_INTERNAL_SERVER_ERROR,
        INTERNAL_ERROR_DETAIL,
    )


class TicketRoute(APIRoute):
    """Route that maps ticket workflow errors to HTTP responses.

    Applies to every endpoint of this router only, so other routers'
    error handling is unchanged. A stale versioned write or delete
    (``StaleDataError``, which would otherwise reach the generic database
    error handler as a 500) becomes 409. Every other database error still
    goes to the application's safe database error handler.
    """

    def get_route_handler(
        self,
    ) -> Callable[[Request], Coroutine[Any, Any, Response]]:
        handler = super().get_route_handler()

        async def handler_with_ticket_errors(request: Request) -> Response:
            try:
                return await handler(request)
            except (TicketWorkflowError, StaleDataError) as error:
                raise _ticket_http_error(error) from None

        return handler_with_ticket_errors


router = APIRouter(tags=["Tickets"], route_class=TicketRoute)

# Roles that may access every ticket in the shared support queue.
STAFF_ROLES: frozenset[UserRole] = frozenset(
    {UserRole.ADMIN, UserRole.AGENT}
)

TicketId = Annotated[int, Path(ge=1, le=MAX_DATABASE_INTEGER)]

# Administrators and agents receive StaffTicketRead; customers receive
# CustomerTicketRead, which has no assignee identity. StaffTicketRead's
# fields are all required, so a customer response can never validate as
# a staff one.
TicketResponse = StaffTicketRead | CustomerTicketRead
TicketListResponse = list[StaffTicketRead] | list[CustomerTicketRead]


def _is_staff(user: User) -> bool:
    return user.role in STAFF_ROLES


def _ticket_owner_scope(user: User) -> int | None:
    """Return the creator ID a user's ticket access is restricted to.

    Staff (admin/agent) see all tickets, so no restriction (``None``).
    Everyone else is restricted to tickets they created. This fails
    closed: any role that is not explicitly staff is scoped to its own
    tickets.
    """

    if _is_staff(user):
        return None

    return user.id


def _describe_ticket_suggestion(ticket: Ticket) -> dict[str, object]:
    """The suggestion state of a ticket's stored prediction.

    Against its recorded prediction-time threshold, or the current
    setting for a historical prediction (none recorded).
    """

    return describe_suggestion(
        predicted_category=ticket.predicted_category,
        score=ticket.prediction_confidence,
        model_version=ticket.prediction_model_version,
        min_confidence=settings.ai_category_min_confidence,
        prediction_min_confidence=ticket.prediction_min_confidence,
    )


def _ai_suggestion(ticket: Ticket) -> AISuggestion:
    """The staff-facing suggestion state for a ticket's stored prediction."""

    return AISuggestion(**_describe_ticket_suggestion(ticket))


def _ai_feedback_summary(
    ticket: Ticket,
    review: CurrentReview | None,
) -> AIFeedbackSummary | None:
    """The ticket's current (latest) AI review, or None if never reviewed.

    ``category_differs_from_review`` compares the ticket's current final
    category with the category that review resulted in (ignoring case and
    surrounding whitespace). It says nothing about when or how the
    category changed.
    """

    if review is None:
        return None

    feedback = review.feedback
    result = resulting_category(feedback)

    return AIFeedbackSummary(
        decision=feedback.decision,
        resulting_category=result,
        corrected_category=feedback.corrected_category,
        reviewer=AIFeedbackReviewer.model_validate(feedback.reviewer),
        reviewed_at=feedback.created_at,
        review_count=review.review_count,
        prediction_check=feedback.prediction_check,
        category_differs_from_review=not same_category(ticket.category, result),
    )


def _staff_read(ticket: Ticket, review: CurrentReview | None) -> StaffTicketRead:
    """A staff response. ``review`` is the ticket's current AI review
    (``load_current_reviews``), passed in so a list loads them all at once."""

    assignee = ticket.assignee

    return StaffTicketRead(
        **TicketRead.model_validate(ticket).model_dump(),
        predicted_category=ticket.predicted_category,
        prediction_confidence=ticket.prediction_confidence,
        prediction_model_version=ticket.prediction_model_version,
        # An untrusted stored value is reported as unknown, as everywhere.
        prediction_min_confidence=recorded_threshold(ticket.prediction_min_confidence),
        ai_suggestion=_ai_suggestion(ticket),
        ai_eligibility=describe_eligibility(
            predicted_category=ticket.predicted_category,
            score=ticket.prediction_confidence,
            prediction_min_confidence=ticket.prediction_min_confidence,
        ),
        ai_feedback=_ai_feedback_summary(ticket, review),
        is_assigned=ticket.assigned_to_user_id is not None,
        assigned_to_user_id=ticket.assigned_to_user_id,
        assignee=None if assignee is None else AssigneeSummary.model_validate(assignee),
        assigned_at=ticket.assigned_at,
        version=ticket.version,
    )


def _customer_read(ticket: Ticket) -> CustomerTicketRead:
    return CustomerTicketRead(
        **TicketRead.model_validate(ticket).model_dump(),
        is_assigned=ticket.assigned_to_user_id is not None,
    )


def _staff_reads(db: Session, tickets: list[Ticket]) -> list[StaffTicketRead]:
    """Staff responses for several tickets: their current AI reviews are
    loaded with one query for the whole list (never one per ticket)."""

    reviews = load_current_reviews(db, [ticket.id for ticket in tickets])

    return [_staff_read(ticket, reviews.get(ticket.id)) for ticket in tickets]


def _staff_read_one(db: Session, ticket: Ticket) -> StaffTicketRead:
    return _staff_reads(db, [ticket])[0]


def _ticket_response(
    db: Session,
    ticket: Ticket,
    user: User,
) -> StaffTicketRead | CustomerTicketRead:
    """The response model for ``user``'s role (fails closed to customer).

    Customers' responses never load or contain AI review data.
    """

    return _staff_read_one(db, ticket) if _is_staff(user) else _customer_read(ticket)


def _log_status_change(
    result: StatusChangeResult,
    *,
    actor_id: int,
    ticket_id: int,
) -> None:
    """Audit a committed status change; a no-op is not logged.

    Uses the before/after statuses captured inside the transaction.
    """

    if result.changed:
        log_ticket_status_change(
            actor_id=actor_id,
            ticket_id=ticket_id,
            status_before=result.from_status,
            status_after=result.to_status,
        )


# ---------------------------------------------------------------------------
# Tickets
# ---------------------------------------------------------------------------


def get_category_model(request: Request) -> CategoryModel:
    """The verified AI category model of the application serving this request."""

    return request.app.state.category_model


@router.post(
    "",
    response_model=TicketResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Create a support ticket",
)
def create_ticket_endpoint(
    ticket_data: TicketCreate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_any_role)],
    category_model: Annotated[CategoryModel, Depends(get_category_model)],
):
    """Create a support ticket with an optional AI category prediction.

    The model sees the title and description (normalised, at most 2,000
    characters; the stored ticket is unchanged). Its raw top category,
    score and model version are stored apart from the final ``category``,
    which the model never sets. The suggestion threshold in force is
    stored with the prediction (``prediction_min_confidence``), so whether
    it was a suggestion never changes with the setting. An unavailable or
    failing model never prevents ticket creation: the prediction fields
    and the threshold stay empty.

    The ticket and its ``created`` history event are saved together.
    """

    prediction = category_model.predict(
        title=ticket_data.title,
        description=ticket_data.description,
    )

    # Read once: the logged outcome and the stored threshold always agree.
    min_confidence = settings.ai_category_min_confidence

    if prediction is not None:
        # Model version and outcome only: never the ticket text.
        logger.info(
            "AI category prediction recorded (model %s, %s).",
            prediction.model_version,
            "suggestion"
            if prediction.score >= min_confidence
            else "below the suggestion threshold",
        )

    ticket = create_ticket(
        db=db,
        creator=current_user,
        **ticket_data.model_dump(),
        predicted_category=prediction.category if prediction else None,
        prediction_confidence=prediction.score if prediction else None,
        prediction_model_version=prediction.model_version if prediction else None,
        prediction_min_confidence=min_confidence if prediction else None,
    )

    return _ticket_response(db, ticket, current_user)


@router.get(
    "",
    response_model=TicketListResponse,
    summary="List support tickets",
)
def list_tickets_endpoint(
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_any_role)],
    skip: Annotated[int, Query(ge=0, le=MAX_DATABASE_INTEGER)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 100,
    ticket_status: Status | None = Query(
        default=None,
        alias="status",
    ),
    priority: Priority | None = None,
    category: Annotated[
        str | None,
        Query(min_length=1, max_length=100),
    ] = None,
    search: Annotated[
        str | None,
        Query(min_length=1, max_length=200),
    ] = None,
    assigned_to: Annotated[
        str | None,
        Query(
            pattern=ASSIGNED_TO_PATTERN,
            description=(
                "Staff only: 'me' (assigned to you), 'none' (unassigned) "
                "or a user ID."
            ),
        ),
    ] = None,
) -> list[StaffTicketRead] | list[CustomerTicketRead]:
    """Retrieve support tickets with filtering and pagination.

    The response is a JSON list. ``X-Total-Count`` holds the number of
    tickets matching every filter, before ``skip`` and ``limit``.
    """

    filters: dict[str, Any] = {
        "status": ticket_status,
        "priority": priority,
        "category": category,
        "search": search,
        "created_by_user_id": _ticket_owner_scope(current_user),
    }

    if assigned_to is not None:
        if not _is_staff(current_user):
            raise HTTPException(
                status.HTTP_422_UNPROCESSABLE_CONTENT,
                ASSIGNED_TO_STAFF_ONLY_DETAIL,
            )

        if assigned_to == "me":
            filters["assigned_to_user_id"] = current_user.id
        elif assigned_to == "none":
            filters["unassigned"] = True
        else:
            user_id = int(assigned_to)

            if user_id > MAX_DATABASE_INTEGER:
                raise HTTPException(
                    status.HTTP_422_UNPROCESSABLE_CONTENT,
                    ASSIGNED_TO_INVALID_DETAIL,
                )

            filters["assigned_to_user_id"] = user_id

    total = count_tickets(db, **filters)
    tickets = get_tickets(
        db,
        skip=skip,
        limit=limit,
        load_assignee=_is_staff(current_user),
        **filters,
    )

    response.headers["X-Total-Count"] = str(total)

    if _is_staff(current_user):
        return _staff_reads(db, tickets)

    return [_customer_read(ticket) for ticket in tickets]


@router.get(
    "/{ticket_id}",
    response_model=TicketResponse,
    summary="Retrieve a support ticket",
)
def retrieve_ticket_endpoint(
    ticket_id: TicketId,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_any_role)],
) -> StaffTicketRead | CustomerTicketRead:
    """Retrieve an individual support ticket by its ID.

    Customers only see their own tickets; a ticket owned by someone
    else returns the same 404 as a nonexistent ticket.
    """

    ticket = get_ticket_by_id(
        db=db,
        ticket_id=ticket_id,
        created_by_user_id=_ticket_owner_scope(current_user),
    )

    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TICKET_NOT_FOUND_DETAIL,
        )

    return _ticket_response(db, ticket, current_user)


@router.patch(
    "/{ticket_id}",
    response_model=StaffTicketRead,
    summary="Update a support ticket",
)
def update_ticket_endpoint(
    ticket_id: TicketId,
    ticket_data: TicketUpdate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_agent_or_admin)],
) -> StaffTicketRead:
    """Update permitted fields of a ticket the caller manages.

    Administrators can edit any ticket; agents only tickets assigned to
    them. A status change follows the workflow transition rules and is
    recorded in the ticket history. ``expected_version`` (optional)
    rejects the edit with 409 if the ticket changed since it was read.
    Assignment cannot be changed here.
    """

    updates = ticket_data.model_dump(
        exclude_unset=True,
        exclude={"expected_version"},
    )
    actor_id = current_user.id

    result = edit_ticket_with_result(
        db,
        actor_id=actor_id,
        ticket_id=ticket_id,
        updates=updates,
        expected_version=ticket_data.expected_version,
    )

    # Committed. A status change made here is audited like /status.
    _log_status_change(result, actor_id=actor_id, ticket_id=ticket_id)

    return _staff_read_one(db, result.ticket)


@router.delete(
    "/{ticket_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="Delete a support ticket",
)
def delete_ticket_endpoint(
    ticket_id: TicketId,
    db: Annotated[Session, Depends(get_db)],
    current_admin: Annotated[User, Depends(require_admin)],
) -> None:
    """Delete an existing support ticket and, with it, its history.

    If the ticket changes while it is being deleted, nothing is deleted
    and the response is 409. The ``ticket.delete`` audit record is the
    only record of the deletion that remains, since the ticket's history
    is deleted with it.
    """

    actor_id = current_admin.id

    ticket = get_ticket_by_id(
        db=db,
        ticket_id=ticket_id,
    )

    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TICKET_NOT_FOUND_DETAIL,
        )

    delete_ticket(
        db=db,
        ticket=ticket,
    )

    # Committed (delete_ticket raises otherwise).
    log_ticket_deletion(actor_id=actor_id, ticket_id=ticket_id)

    return None


@router.get(
    "/{ticket_id}/history",
    response_model=list[TicketEventRead],
    summary="List a ticket's activity history",
)
def ticket_history_endpoint(
    ticket_id: TicketId,
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[User, Depends(require_agent_or_admin)],
) -> list[TicketEventRead]:
    """Return the ticket's history events, oldest first.

    Staff only. Events are ordered by time, then by ID; each carries IDs,
    fixed event, status and reason values and its timestamp. Tickets
    created before history was introduced have no ``created`` event.
    """

    if get_ticket_by_id(db=db, ticket_id=ticket_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TICKET_NOT_FOUND_DETAIL,
        )

    return [
        TicketEventRead.model_validate(event)
        for event in list_ticket_events(db, ticket_id)
    ]


# ---------------------------------------------------------------------------
# AI explanation (staff only)
# ---------------------------------------------------------------------------

# Fixed texts; the frontend shows its own fixed texts per reason.
AI_EXPLANATION_MESSAGES: dict[str | None, str] = {
    None: (
        "These terms show how the model ranked the suggested category "
        "against its next candidate. They do not establish whether the "
        "prediction is correct."
    ),
    ExplanationReason.MODEL_UNAVAILABLE: "AI explanation is currently unavailable.",
    ExplanationReason.NO_PREDICTION: (
        "No AI prediction was made for this ticket, so there is nothing to explain."
    ),
    # Covers edited text, a legacy (NULL) or older model version, and a
    # changed category or score: it must not claim the text changed.
    ExplanationReason.PREDICTION_MISMATCH: (
        "Explanation unavailable: stored prediction cannot be verified "
        "against the current model and ticket text."
    ),
    ExplanationReason.INVALID_INPUT: (
        "Explanation unavailable: the ticket text cannot be used by the model."
    ),
    ExplanationReason.UNSUPPORTED_MODEL: "AI explanation is currently unavailable.",
    ExplanationReason.EXPLANATION_FAILED: "AI explanation is currently unavailable.",
}


def _explanation_term(term: TermContribution) -> AIExplanationTerm:
    return AIExplanationTerm(
        term=term.term,
        contribution=term.contribution,
        occurrences=term.occurrences,
    )


@router.get(
    "/{ticket_id}/ai-explanation",
    response_model=AIExplanationRead,
    summary="Explain a ticket's AI category prediction",
)
def ticket_ai_explanation_endpoint(
    ticket_id: TicketId,
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[User, Depends(require_agent_or_admin)],
    category_model: Annotated[CategoryModel, Depends(get_category_model)],
) -> AIExplanationRead:
    """Why the model ranked its top category above the runner-up.

    Staff only. Calculated on demand from the ticket's current text and
    the verified model; nothing is stored or changed. Returned only when
    the stored prediction is reproduced exactly (otherwise
    ``prediction_mismatch``). A low-confidence prediction is explained
    like any other; ``suggestion_status`` says whether it was suggested.
    """

    ticket = get_ticket_by_id(db=db, ticket_id=ticket_id)

    if ticket is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TICKET_NOT_FOUND_DETAIL,
        )

    # The same suggestion state and threshold as the ticket's ai_suggestion.
    suggestion = _describe_ticket_suggestion(ticket)
    min_confidence = suggestion["min_confidence"]

    outcome = category_model.explain(
        title=ticket.title,
        description=ticket.description,
        predicted_category=ticket.predicted_category,
        prediction_score=ticket.prediction_confidence,
        prediction_model_version=ticket.prediction_model_version,
    )

    common = {
        "reason": outcome.reason.value if outcome.reason else None,
        "message": AI_EXPLANATION_MESSAGES[outcome.reason],
        "model_version": outcome.model_version,
        "suggestion_status": suggestion["status"],
        "min_confidence": min_confidence,
        "calibrated": False,
        "method": EXPLANATION_METHOD,
    }

    explanation = outcome.explanation

    if outcome.reason is not None or explanation is None:
        return AIExplanationRead(status="unavailable", **common)

    return AIExplanationRead(
        status="available",
        **common,
        top_candidate=AIExplanationCandidate(
            category=explanation.top_category,
            score=explanation.top_score,
        ),
        compared_with=AIExplanationCandidate(
            category=explanation.runner_up_category,
            score=explanation.runner_up_score,
        ),
        margin=explanation.margin,
        feature_evidence_total=explanation.feature_evidence_total,
        baseline_term=explanation.baseline_term,
        lead_mainly_from=explanation.lead_mainly_from,
        no_recognised_terms=explanation.no_recognised_terms,
        supporting_terms=[_explanation_term(term) for term in explanation.supporting_terms],
        opposing_terms=[_explanation_term(term) for term in explanation.opposing_terms],
        supporting_total=explanation.supporting_total,
        opposing_total=explanation.opposing_total,
        supporting_term_count=explanation.supporting_term_count,
        opposing_term_count=explanation.opposing_term_count,
        input_truncated=outcome.input_truncated,
    )


# ---------------------------------------------------------------------------
# AI suggestion reviews (staff only)
# ---------------------------------------------------------------------------


@router.post(
    "/{ticket_id}/ai-feedback",
    response_model=StaffTicketRead,
    summary="Accept or correct a ticket's AI category suggestion",
)
def record_ai_feedback_endpoint(
    ticket_id: TicketId,
    feedback: AIFeedbackCreate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_agent_or_admin)],
    category_model: Annotated[CategoryModel, Depends(get_category_model)],
) -> StaffTicketRead:
    """Record an explicit staff decision about the AI suggestion.

    ``accepted`` sets the final category to the suggestion; ``corrected``
    sets it to ``corrected_category``. Administrators may review any
    ticket, agents only tickets assigned to them. The ticket must have a
    suggestion to review (409 otherwise) and ``expected_version`` must be
    current (409 otherwise). Repeating the current review returns the
    ticket unchanged. The original prediction is never changed.
    """

    actor_id = current_user.id

    result = record_ai_feedback_with_result(
        db,
        actor_id=actor_id,
        ticket_id=ticket_id,
        decision=feedback.decision,
        corrected_category=feedback.corrected_category,
        expected_version=feedback.expected_version,
        category_model=category_model,
        current_min_confidence=settings.ai_category_min_confidence,
    )

    # Committed. An identical repeat wrote nothing and is not audited.
    if result.changed:
        log_ticket_ai_feedback(
            actor_id=actor_id,
            ticket_id=ticket_id,
            decision=feedback.decision,
            model_version=result.feedback.prediction_model_version,
        )

    return _staff_read_one(db, result.ticket)


@router.get(
    "/{ticket_id}/ai-feedback",
    response_model=list[AIFeedbackRead],
    summary="List a ticket's AI suggestion reviews",
)
def list_ai_feedback_endpoint(
    ticket_id: TicketId,
    db: Annotated[Session, Depends(get_db)],
    _: Annotated[User, Depends(require_agent_or_admin)],
) -> list[AIFeedbackRead]:
    """Every review of the ticket's AI suggestion, newest first (the first
    is the current one). Staff only; reviewers are given by ID and name."""

    if get_ticket_by_id(db=db, ticket_id=ticket_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=TICKET_NOT_FOUND_DETAIL,
        )

    return [
        AIFeedbackRead(
            id=review.id,
            decision=review.decision,
            resulting_category=resulting_category(review),
            corrected_category=review.corrected_category,
            corrected_to_model_label=review.corrected_to_model_label,
            predicted_category=review.predicted_category,
            prediction_confidence=review.prediction_confidence,
            prediction_model_version=review.prediction_model_version,
            prediction_min_confidence=review.prediction_min_confidence,
            review_min_confidence=review.review_min_confidence,
            prediction_check=review.prediction_check,
            reviewer=AIFeedbackReviewer.model_validate(review.reviewer),
            created_at=review.created_at,
        )
        for review in list_ai_feedback(db, ticket_id)
    ]


# ---------------------------------------------------------------------------
# Workflow: assignment, claiming and status
# ---------------------------------------------------------------------------


@router.put(
    "/{ticket_id}/assignment",
    response_model=StaffTicketRead,
    summary="Assign, reassign or unassign a ticket",
)
def assign_ticket_endpoint(
    ticket_id: TicketId,
    payload: TicketAssignmentUpdate,
    db: Annotated[Session, Depends(get_db)],
    current_admin: Annotated[User, Depends(require_admin)],
) -> StaffTicketRead:
    """Assign the ticket to an active agent, or unassign it with null.

    Repeating the current assignment changes nothing.
    """

    actor_id = current_admin.id

    result = assign_ticket_with_result(
        db,
        actor_id=actor_id,
        ticket_id=ticket_id,
        assignee_id=payload.assigned_to_user_id,
        expected_version=payload.expected_version,
    )

    # Committed. Values were captured inside the transaction; a no-op is
    # not an action and is not logged.
    if result.changed:
        log_ticket_assignment(
            actor_id=actor_id,
            ticket_id=ticket_id,
            event_type=result.event_type,
            previous_assignee_id=result.previous_assignee_id,
            new_assignee_id=result.new_assignee_id,
        )

    return _staff_read_one(db, result.ticket)


@router.post(
    "/{ticket_id}/claim",
    response_model=StaffTicketRead,
    summary="Claim an unassigned ticket",
)
def claim_ticket_endpoint(
    ticket_id: TicketId,
    payload: TicketClaim,
    db: Annotated[Session, Depends(get_db)],
    current_agent: Annotated[User, Depends(require_agent)],
) -> StaffTicketRead:
    """Assign an unassigned Open or In Progress ticket to yourself."""

    actor_id = current_agent.id

    result = claim_ticket_with_result(
        db,
        actor_id=actor_id,
        ticket_id=ticket_id,
        expected_version=payload.expected_version,
    )

    # Committed (a claim always changes the ticket, or raises).
    log_ticket_claim(
        actor_id=actor_id,
        ticket_id=ticket_id,
        assignee_id=result.assignee_id,
    )

    return _staff_read_one(db, result.ticket)


@router.patch(
    "/{ticket_id}/status",
    response_model=StaffTicketRead,
    summary="Change a ticket's status",
)
def change_ticket_status_endpoint(
    ticket_id: TicketId,
    payload: TicketStatusUpdate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_agent_or_admin)],
) -> StaffTicketRead:
    """Change the status of a ticket you manage, following the workflow.

    Repeating the current status changes nothing.
    """

    actor_id = current_user.id

    result = change_ticket_status_with_result(
        db,
        actor_id=actor_id,
        ticket_id=ticket_id,
        new_status=payload.status,
        expected_version=payload.expected_version,
    )

    # Committed.
    _log_status_change(result, actor_id=actor_id, ticket_id=ticket_id)

    return _staff_read_one(db, result.ticket)


# ---------------------------------------------------------------------------
# Conversation messages
# ---------------------------------------------------------------------------

MessageCursor = Annotated[
    int | None,
    Query(
        ge=1,
        le=MAX_DATABASE_INTEGER,
        description=(
            "Return only messages older than this message ID (the oldest "
            "ID already loaded)."
        ),
    ),
]


def _message_read(message: TicketMessageView) -> TicketMessageRead:
    """The response for one message, field by field (no User object)."""

    return TicketMessageRead(
        id=message.id,
        ticket_id=message.ticket_id,
        sender_user_id=message.sender_user_id,
        sender_name=message.sender_name,
        sender_role=message.sender_role,
        content=message.content,
        created_at=message.created_at,
    )


@router.get(
    "/{ticket_id}/messages",
    response_model=list[TicketMessageRead],
    summary="List a ticket's conversation messages",
)
def list_ticket_messages_endpoint(
    ticket_id: TicketId,
    response: Response,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_any_role)],
    limit: Annotated[
        int,
        Query(ge=1, le=MAX_MESSAGE_PAGE_SIZE),
    ] = MESSAGE_PAGE_SIZE,
    before_id: MessageCursor = None,
) -> list[TicketMessageRead]:
    """Return one page of the conversation, newest first.

    Administrators and agents can read every ticket's conversation;
    customers only their own tickets' (any other ticket returns the same
    404 as a missing one). Without ``before_id`` the newest ``limit``
    messages are returned; pass the oldest ID already loaded as
    ``before_id`` to load older ones. ``X-Total-Count`` holds the number
    of messages on the ticket.
    """

    page = list_ticket_messages(
        db,
        viewer=current_user,
        ticket_id=ticket_id,
        limit=limit,
        before_id=before_id,
    )

    response.headers["X-Total-Count"] = str(page.total)

    return [_message_read(message) for message in page.messages]


@router.post(
    "/{ticket_id}/messages",
    response_model=TicketMessageRead,
    status_code=status.HTTP_201_CREATED,
    summary="Send a message on a ticket",
)
def create_ticket_message_endpoint(
    ticket_id: TicketId,
    payload: TicketMessageCreate,
    db: Annotated[Session, Depends(get_db)],
    current_user: Annotated[User, Depends(require_any_role)],
) -> TicketMessageRead:
    """Add a message to an unresolved ticket's conversation.

    The sender and their role are always the authenticated user. Who may
    write: administrators on any unresolved ticket; agents only on a
    ticket currently assigned to them (403 otherwise); customers only on
    their own tickets (404 otherwise). A Resolved ticket returns 409 until
    it is reopened. The message content is never logged.
    """

    message = create_ticket_message(
        db,
        actor_id=current_user.id,
        ticket_id=ticket_id,
        content=payload.content,
    )

    return _message_read(message)
