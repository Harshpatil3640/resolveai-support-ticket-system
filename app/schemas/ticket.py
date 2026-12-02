
from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from app.models.ticket import MAX_TICKET_DESCRIPTION_LENGTH
from app.models.ticket_message import MAX_MESSAGE_LENGTH


Priority = Literal["Low", "Medium", "High"]

Status = Literal["Open", "In Progress", "Resolved"]

# SQLite's largest INTEGER; larger values cannot be sent to the driver.
MAX_DATABASE_INTEGER = 2**63 - 1

# A JSON integer only ("3", 3.0 and true are rejected).
ExpectedVersion = Annotated[
    int,
    Field(strict=True, ge=1, le=MAX_DATABASE_INTEGER),
]

UserId = Annotated[
    int,
    Field(strict=True, ge=1, le=MAX_DATABASE_INTEGER),
]


def _reject_nul(value: str | None) -> str | None:
    """Refuse NUL characters; the message never repeats the value."""

    if value is not None and "\x00" in value:
        raise ValueError("Text must not contain NUL characters.")

    return value


class _TicketTextRequest(BaseModel):
    """Configuration and text rules shared by ticket create and update.

    Strings are stripped before their length limits are checked.
    """

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    @field_validator(
        "title",
        "description",
        "requester_name",
        "category",
        # TicketCreate has no category.
        check_fields=False,
    )
    @classmethod
    def reject_nul_characters(cls, value: str | None) -> str | None:
        return _reject_nul(value)


class TicketCreate(_TicketTextRequest):
    """Validate data submitted when creating a ticket."""

    title: str = Field(min_length=3, max_length=200)

    description: str = Field(
        min_length=5,
        max_length=MAX_TICKET_DESCRIPTION_LENGTH,
    )

    requester_name: str | None = Field(
        default=None,
        max_length=100,
    )

    priority: Priority = "Medium"


class TicketUpdate(_TicketTextRequest):
    """Validate fields that can be updated by an agent."""

    title: str | None = Field(
        default=None,
        min_length=3,
        max_length=200,
    )

    description: str | None = Field(
        default=None,
        min_length=5,
        max_length=MAX_TICKET_DESCRIPTION_LENGTH,
    )

    requester_name: str | None = Field(
        default=None,
        max_length=100,
    )

    category: str | None = Field(
        default=None,
        max_length=100,
    )

    priority: Priority | None = None

    status: Status | None = None

    # Optional optimistic-concurrency check: the version the client last
    # read. Not a ticket field; it is never written to the ticket.
    expected_version: ExpectedVersion | None = None

    @model_validator(mode="after")
    def validate_updates(self):
        if not self.model_fields_set - {"expected_version"}:
            raise ValueError("At least one field must be provided.")

        non_nullable_fields = {
            "title",
            "description",
            "priority",
            "status",
        }

        for field in non_nullable_fields:
            if field in self.model_fields_set:
                if getattr(self, field) is None:
                    raise ValueError(
                        f"{field} cannot be null."
                    )

        return self


class TicketRead(BaseModel):
    """The ticket fields every role may see.

    No AI prediction field: predictions are internal staff information
    and are added by ``StaffTicketRead`` only.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int

    title: str

    description: str

    requester_name: str | None

    # The staff-confirmed (final) category; never set by the AI model.
    category: str | None

    priority: Priority

    status: Status

    created_by_user_id: int

    created_at: datetime

    updated_at: datetime


AISuggestionStatus = Literal["suggested", "no_confident_suggestion", "unavailable"]


class AISuggestion(BaseModel):
    """The staff-facing AI category suggestion for one ticket.

    Derived from the stored raw prediction and the configured
    ``AI_CATEGORY_MIN_CONFIDENCE``:

    * ``suggested``: ``category`` is the suggestion (score at or above
      ``min_confidence``).
    * ``no_confident_suggestion``: a score exists but is below
      ``min_confidence``; ``category`` is null and staff classify the
      ticket manually.
    * ``unavailable``: no prediction was made (model unavailable or the
      ticket predates the model); ``category`` is null.

    ``score`` is the model's uncalibrated top-class probability, not a
    probability that the suggestion is correct.
    """

    status: AISuggestionStatus

    category: str | None

    score: float | None

    min_confidence: float

    model_version: str | None

    message: str


AIExplanationStatus = Literal["available", "unavailable"]

AIExplanationReason = Literal[
    "model_unavailable",
    "no_prediction",
    "prediction_mismatch",
    "invalid_input",
    "unsupported_model",
    "explanation_failed",
]


class AIExplanationCandidate(BaseModel):
    """A category and its uncalibrated model score."""

    category: str = Field(max_length=50)

    score: float


class AIExplanationTerm(BaseModel):
    """A term of the ticket text and its signed contribution.

    Positive: toward the top candidate; negative: toward the compared
    category. ``term`` is the lower-cased token as the model sees it
    (punctuation kept); a term too long to display is shortened and ends
    with an ellipsis (U+2026).
    """

    term: str = Field(max_length=50)

    contribution: float

    occurrences: int = Field(ge=1)


class AIExplanationRead(BaseModel):
    """Why the model ranked its top category above the runner-up (staff only).

    ``status`` is ``available`` only when the ticket's stored prediction
    is reproduced exactly from its current text by the current model;
    otherwise ``reason`` says why there is no explanation and every
    explanation field is null or empty.

    For an available explanation, exactly::

        margin = feature_evidence_total + baseline_term
        feature_evidence_total = supporting_total + opposing_total

    in log-odds units (``exp(margin)`` is the ratio of the two scores).
    At most five terms are listed per side; the totals and counts cover
    every term. The explanation describes the model's ranking within this
    text. It is not a causal or counterfactual statement, and the scores
    are uncalibrated.
    """

    status: AIExplanationStatus

    reason: AIExplanationReason | None

    message: str

    model_version: str | None

    suggestion_status: AISuggestionStatus

    min_confidence: float

    calibrated: bool

    method: str

    top_candidate: AIExplanationCandidate | None = None

    compared_with: AIExplanationCandidate | None = None

    margin: float | None = None

    feature_evidence_total: float | None = None

    baseline_term: float | None = None

    lead_mainly_from: Literal["ticket_terms", "model_baseline"] | None = None

    no_recognised_terms: bool | None = None

    supporting_terms: list[AIExplanationTerm] = Field(default_factory=list, max_length=5)

    opposing_terms: list[AIExplanationTerm] = Field(default_factory=list, max_length=5)

    supporting_total: float | None = None

    opposing_total: float | None = None

    supporting_term_count: int | None = None

    opposing_term_count: int | None = None

    input_truncated: bool | None = None


class AssigneeSummary(BaseModel):
    """The assigned agent as staff see it: ID and display name only."""

    model_config = ConfigDict(from_attributes=True)

    id: int

    name: str


class CustomerTicketRead(TicketRead):
    """A ticket as a customer sees it.

    Says whether someone is handling the ticket, never who: no assignee
    ID, name or other agent information. No AI prediction metadata
    (``predicted_category``, ``prediction_confidence``,
    ``prediction_model_version``, ``ai_suggestion``) either.
    """

    is_assigned: bool


class StaffTicketRead(TicketRead):
    """A ticket as administrators and agents see it.

    Every field is required, so a customer response can never be
    validated as this model.

    The AI fields: ``predicted_category`` and ``prediction_confidence``
    are the model's raw top label and score, kept even when they are too
    low to be suggested; ``ai_suggestion`` is what staff are shown. None
    of them is the final category (``category``).

    AI reviews (Phase 13D): ``prediction_min_confidence`` is the
    suggestion threshold recorded when the prediction was made (null: no
    prediction, or a historical prediction whose threshold is unknown);
    ``ai_eligibility`` says from that stored data alone whether the
    prediction was a suggestion; ``ai_feedback`` is the current (latest)
    staff review of it, or null if it has never been reviewed.
    """

    predicted_category: str | None

    prediction_confidence: float | None

    prediction_model_version: str | None

    prediction_min_confidence: float | None

    ai_suggestion: AISuggestion

    ai_eligibility: "AIEligibility"

    ai_feedback: "AIFeedbackSummary | None"

    is_assigned: bool

    assigned_to_user_id: int | None

    assignee: AssigneeSummary | None

    assigned_at: datetime | None

    version: int


class TicketEventRead(BaseModel):
    """One ticket history event, as staff see it.

    IDs, fixed event/status/reason values and the timestamp only: no
    names, emails or ticket content of the actor or the assignees.
    """

    model_config = ConfigDict(from_attributes=True)

    id: int

    ticket_id: int

    event_type: str

    actor_user_id: int

    from_assignee_id: int | None

    to_assignee_id: int | None

    from_status: str | None

    to_status: str | None

    reason: str | None

    created_at: datetime


# ---------------------------------------------------------------------------
# AI suggestion reviews (Phase 13D)
# ---------------------------------------------------------------------------

# Equal to app.models.ticket_ai_feedback.AI_FEEDBACK_DECISIONS.
AIFeedbackDecision = Literal["accepted", "corrected"]

# Equal to app.models.ticket_ai_feedback.PREDICTION_CHECK_STATUSES.
PredictionCheckValue = Literal[
    "matched_current_model",
    "different_current_prediction",
    "model_version_unknown",
    "model_version_different",
    "model_unavailable",
    "check_failed",
]

# Equal to app.ml.predictor.AI_ELIGIBILITIES.
AIEligibility = Literal["no_prediction", "suggested", "below_threshold", "historical"]

# Longest final category (TicketUpdate.category, tickets.category).
MAX_CATEGORY_LENGTH = 100

UnitInterval = Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class AIFeedbackCreate(BaseModel):
    """Accept or correct a ticket's AI suggestion (staff).

    ``accepted`` takes no category (the final category becomes the
    suggestion); ``corrected`` requires one. Like the ticket category it
    is stripped of surrounding whitespace, then 1 to 100 characters with
    no NUL character. Whether a correction differs from the suggestion is
    checked by the service, which reads the stored prediction.
    ``expected_version`` (the ticket version the client last read) is
    required.
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    decision: AIFeedbackDecision

    corrected_category: str | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CATEGORY_LENGTH,
    )

    expected_version: ExpectedVersion

    @field_validator("corrected_category")
    @classmethod
    def reject_nul_characters(cls, value: str | None) -> str | None:
        return _reject_nul(value)

    @model_validator(mode="after")
    def category_matches_decision(self):
        if self.decision == "corrected" and self.corrected_category is None:
            raise ValueError("A correction requires a category.")

        if self.decision == "accepted" and self.corrected_category is not None:
            raise ValueError("An accepted suggestion takes no corrected category.")

        return self


class AIFeedbackReviewer(BaseModel):
    """The staff member who made a review: ID and display name only."""

    model_config = ConfigDict(from_attributes=True)

    id: int

    name: str


def _check_review_consistency(
    decision: str,
    resulting_category: str,
    corrected_category: str | None,
    predicted_category: str | None = None,
) -> None:
    """A review's resulting category follows from its decision."""

    if decision == "accepted":
        if corrected_category is not None:
            raise ValueError("An accepted review has no corrected category.")

        if predicted_category is not None and resulting_category != predicted_category:
            raise ValueError("An accepted review results in the predicted category.")

    elif corrected_category is None or resulting_category != corrected_category:
        raise ValueError("A corrected review results in its corrected category.")


class AIFeedbackRead(BaseModel):
    """One AI suggestion review, as staff see it (the review history).

    ``resulting_category`` is the final category the review set: the
    prediction when accepted, the correction when corrected.
    ``prediction_min_confidence`` is NULL for a historical prediction (its
    threshold was never recorded); ``review_min_confidence`` is the
    threshold in force at review time. ``prediction_check`` says what
    could be established about the stored prediction at review time; it
    never claims the ticket text was edited.
    """

    id: int

    decision: AIFeedbackDecision

    resulting_category: str = Field(max_length=MAX_CATEGORY_LENGTH)

    corrected_category: str | None = Field(max_length=MAX_CATEGORY_LENGTH)

    corrected_to_model_label: bool | None

    predicted_category: str = Field(max_length=MAX_CATEGORY_LENGTH)

    prediction_confidence: UnitInterval

    prediction_model_version: str | None

    prediction_min_confidence: UnitInterval | None

    review_min_confidence: UnitInterval

    prediction_check: PredictionCheckValue

    reviewer: AIFeedbackReviewer

    created_at: datetime

    @model_validator(mode="after")
    def consistent(self):
        _check_review_consistency(
            self.decision,
            self.resulting_category,
            self.corrected_category,
            self.predicted_category,
        )

        if (self.decision == "accepted") != (self.corrected_to_model_label is None):
            raise ValueError("Only a corrected review says whether it is a model label.")

        return self


class AIFeedbackSummary(BaseModel):
    """A ticket's current AI review (its latest), as staff see it.

    ``category_differs_from_review`` is true when the ticket's current
    final category, compared ignoring case and surrounding whitespace,
    is not the category this review resulted in. It compares the two
    current values only: it does not say when, how or by whom the
    category was changed, and no edit history is implied.
    ``review_count`` counts every review of the ticket, this one included.
    """

    decision: AIFeedbackDecision

    resulting_category: str = Field(max_length=MAX_CATEGORY_LENGTH)

    corrected_category: str | None = Field(max_length=MAX_CATEGORY_LENGTH)

    reviewer: AIFeedbackReviewer

    reviewed_at: datetime

    review_count: int = Field(ge=1)

    prediction_check: PredictionCheckValue

    category_differs_from_review: bool

    @model_validator(mode="after")
    def consistent(self):
        _check_review_consistency(self.decision, self.resulting_category, self.corrected_category)

        return self


# StaffTicketRead (above) refers to the AI review types defined here.
StaffTicketRead.model_rebuild()


class _TicketActionRequest(BaseModel):
    """Common configuration for the ticket workflow request bodies."""

    model_config = ConfigDict(extra="forbid")


class TicketAssignmentUpdate(_TicketActionRequest):
    """Assign (agent ID) or unassign (explicit null) a ticket.

    Both fields are required; ``assigned_to_user_id`` must be present even
    when it is null.
    """

    assigned_to_user_id: UserId | None

    expected_version: ExpectedVersion


class TicketClaim(_TicketActionRequest):
    """An agent claims an unassigned ticket."""

    expected_version: ExpectedVersion


class TicketStatusUpdate(_TicketActionRequest):
    """A status change, checked against the workflow transition rules."""

    status: Status

    expected_version: ExpectedVersion


# ---------------------------------------------------------------------------
# Conversation messages
# ---------------------------------------------------------------------------

# A message body: a JSON string only (numbers, booleans and objects are
# rejected, never coerced), stripped of leading and trailing whitespace,
# then 1 to 10,000 characters with no NUL. Whitespace-only text strips to ""
# and is rejected.
MessageContent = Annotated[
    str,
    StringConstraints(
        strict=True,
        strip_whitespace=True,
        min_length=1,
        max_length=MAX_MESSAGE_LENGTH,
    ),
    AfterValidator(_reject_nul),
]


class TicketMessageCreate(BaseModel):
    """A new message on a ticket.

    Only ``content``: the sender, their role, the ticket and the time all
    come from the server (the authenticated user and the URL), so any
    other field (such as ``sender_user_id``) is rejected.
    """

    model_config = ConfigDict(extra="forbid")

    content: MessageContent


class TicketMessageRead(BaseModel):
    """A conversation message as every participant sees it.

    The sender's ID, display name and role snapshot only: never their
    email, password hash or token information.
    """

    id: int

    ticket_id: int

    sender_user_id: int

    sender_name: str

    sender_role: str

    content: str

    created_at: datetime
