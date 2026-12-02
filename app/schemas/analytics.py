from datetime import date
from typing import Annotated, Literal
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class TicketSummary(BaseModel):
    """Represent the overall support ticket statistics."""

    total_tickets: int = Field(ge=0)

    open_tickets: int = Field(ge=0)

    in_progress_tickets: int = Field(ge=0)

    resolved_tickets: int = Field(ge=0)



class CategoryCount(BaseModel):
    """Represent ticket counts for a category."""

    category: str
    count: int = Field(ge=0)


class PriorityCount(BaseModel):
    """Represent ticket counts for a priority level."""

    priority: Literal["Low", "Medium", "High"]
    count: int = Field(ge=0)


class DailyTicketCount(BaseModel):
    """Represent ticket creation counts by date."""

    date: date
    count: int = Field(ge=0)


class CategoryMetrics(BaseModel):
    category: str
    precision: float = Field(ge=0, le=1)
    recall: float = Field(ge=0, le=1)
    f1_score: float = Field(ge=0, le=1)
    support: int = Field(ge=0)


class ConfusionMatrix(BaseModel):
    labels: list[str]
    values: list[list[int]]


class ModelPerformance(BaseModel):
    """Benchmark results of the category model (Bitext test split only).

    ``disclaimer`` must be shown with the figures: they are not real-world
    ResolveAI accuracy.
    """

    benchmark_dataset: str
    disclaimer: str
    model: str
    training_records: int = Field(ge=0)
    test_records: int = Field(ge=0)
    accuracy: float = Field(ge=0, le=1)
    macro_f1: float = Field(ge=0, le=1)
    weighted_f1: float = Field(ge=0, le=1)
    category_metrics: list[CategoryMetrics]
    confusion_matrix: ConfusionMatrix


class ModelStatus(BaseModel):
    """Whether the AI category model is loaded (staff only).

    No file path, checksum, stack trace or ticket information: the
    unavailable reason is a fixed code such as ``artifact_missing``.
    """

    available: bool
    model_version: str | None
    labels: list[str]
    unavailable_reason: str | None
    min_confidence: float = Field(ge=0, le=1)
    calibrated: bool


class OperationsAnalytics(BaseModel):
    """Represent operational analytics for the support system."""

    summary: TicketSummary

    category_distribution: list[CategoryCount]

    ai_prediction_distribution: list[CategoryCount]

    priority_distribution: list[PriorityCount]

    ticket_trends: list[DailyTicketCount]


# ---------------------------------------------------------------------------
# AI feedback monitoring (Phase 13D)
#
# Descriptive figures about how staff responded to AI suggestions. They are
# NOT a measure of model accuracy (see AI_FEEDBACK_DISCLAIMER). The figures
# are calculated by the analytics service; these models fix their shape and
# the rules every rate follows.
# ---------------------------------------------------------------------------

# A rate's value (and interval) is shown only when its own denominator
# reaches this size; below it only the counts are shown.
MIN_RATE_SAMPLE = 30

AI_FEEDBACK_DISCLAIMER = (
    "These figures describe how agents responded to confident AI suggestions. "
    "They are not a measure of model accuracy: only suggestions above the "
    "threshold are reviewed, agents choose which tickets to review and see the "
    "suggestion before deciding, and final categories are not limited to the "
    "model's labels."
)

# How predictions without a recorded model version are labelled.
UNRECORDED_MODEL_VERSION_LABEL = "Unrecorded (before 13B)"

# Equal to app.models.ticket_ai_feedback.PREDICTION_CHECK_STATUSES.
PredictionCheckStatusValue = Literal[
    "matched_current_model",
    "different_current_prediction",
    "model_version_unknown",
    "model_version_different",
    "model_unavailable",
    "check_failed",
]

# Tolerance when checking a reported value against numerator/denominator.
_RATE_TOLERANCE = 1e-12


class _MonitoringModel(BaseModel):
    """Built by the analytics service only: unknown fields are an error."""

    model_config = ConfigDict(extra="forbid")


class RateInterval(_MonitoringModel):
    """A Wilson score 95% confidence interval for a proportion."""

    low: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    high: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def ordered(self):
        if self.low > self.high:
            raise ValueError("An interval's low bound cannot exceed its high bound.")

        return self


class Rate(_MonitoringModel):
    """A proportion, always with the counts it is made of.

    ``value`` is ``numerator / denominator``, or null when the denominator
    is below ``MIN_RATE_SAMPLE`` (including zero): then only the counts
    are shown. ``interval`` is a Wilson 95% interval, given only for
    correction rates and only when the same denominator rule is met.
    """

    numerator: int = Field(ge=0)

    denominator: int = Field(ge=0)

    value: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)

    interval: RateInterval | None = None

    @model_validator(mode="after")
    def consistent(self):
        if self.numerator > self.denominator:
            raise ValueError("A rate's numerator cannot exceed its denominator.")

        sufficient = self.denominator >= MIN_RATE_SAMPLE

        if self.value is None:
            if sufficient:
                raise ValueError("A rate with a sufficient sample must have a value.")
            if self.interval is not None:
                raise ValueError("An interval requires a rate value.")
            return self

        if not sufficient:
            raise ValueError("A rate below the minimum sample size has no value.")

        if abs(self.value - self.numerator / self.denominator) > _RATE_TOLERANCE:
            raise ValueError("A rate's value must equal numerator / denominator.")

        if self.interval is not None and not (
            self.interval.low - _RATE_TOLERANCE
            <= self.value
            <= self.interval.high + _RATE_TOLERANCE
        ):
            raise ValueError("A rate's interval must contain its value.")

        return self


def _no_interval(rate: Rate) -> Rate:
    if rate.interval is not None:
        raise ValueError("Only correction rates carry a confidence interval.")

    return rate


# Review and acceptance rates: never an interval.
PlainRate = Annotated[Rate, AfterValidator(_no_interval)]


def _check_rate(rate: Rate, numerator: int, denominator: int) -> None:
    if (rate.numerator, rate.denominator) != (numerator, denominator):
        raise ValueError("A rate must use the counts it is reported with.")


class AIFeedbackCounts(_MonitoringModel):
    """Counts of reviewed predictions in one group (current reviews only).

    ``category_differs_from_review``: reviewed tickets whose current final
    category is not the one their latest review resulted in (a comparison
    of current values; no edit history is implied). ``review_changed``:
    reviewed tickets with more than one review.
    """

    reviewed: int = Field(ge=0)

    accepted: int = Field(ge=0)

    corrected: int = Field(ge=0)

    corrected_to_model_label: int = Field(ge=0)

    corrected_outside_labels: int = Field(ge=0)

    category_differs_from_review: int = Field(ge=0)

    review_changed: int = Field(ge=0)

    @model_validator(mode="after")
    def consistent(self):
        if self.accepted + self.corrected != self.reviewed:
            raise ValueError("Accepted and corrected must add up to reviewed.")

        if self.corrected_to_model_label + self.corrected_outside_labels != self.corrected:
            raise ValueError("Corrections inside and outside the labels must add up.")

        if self.category_differs_from_review > self.reviewed or self.review_changed > self.reviewed:
            raise ValueError("A subset of reviewed tickets cannot exceed them.")

        return self


class CurrentCohortMetrics(AIFeedbackCounts):
    """Predictions whose suggestion threshold was recorded when they were made.

    ``eligible``: shown as a suggestion (score at or above its recorded
    threshold); ``below_threshold``: not. ``not_reviewed`` is
    ``eligible - reviewed``. ``implicit_matches``: eligible, not reviewed,
    and the final category equals the prediction; for information only,
    never counted as accepted.
    """

    eligible: int = Field(ge=0)

    below_threshold: int = Field(ge=0)

    not_reviewed: int = Field(ge=0)

    implicit_matches: int = Field(ge=0)

    review_rate: PlainRate

    acceptance_rate: PlainRate

    correction_rate: Rate

    @model_validator(mode="after")
    def cohort_consistent(self):
        if self.reviewed > self.eligible or self.not_reviewed != self.eligible - self.reviewed:
            raise ValueError("Reviewed and not reviewed must add up to eligible.")

        if self.implicit_matches > self.not_reviewed:
            raise ValueError("Implicit matches are a subset of the unreviewed.")

        _check_rate(self.review_rate, self.reviewed, self.eligible)
        _check_rate(self.acceptance_rate, self.accepted, self.reviewed)
        _check_rate(self.correction_rate, self.corrected, self.reviewed)

        return self


class HistoricalCohortMetrics(AIFeedbackCounts):
    """Predictions stored before their threshold was recorded (unknown).

    Kept apart from the current cohort and never added to it. There is no
    review rate: how many were shown as suggestions at the time is unknown.
    """

    predictions: int = Field(ge=0)

    acceptance_rate: PlainRate

    correction_rate: Rate

    @model_validator(mode="after")
    def cohort_consistent(self):
        if self.reviewed > self.predictions:
            raise ValueError("Reviewed historical predictions cannot exceed them.")

        _check_rate(self.acceptance_rate, self.accepted, self.reviewed)
        _check_rate(self.correction_rate, self.corrected, self.reviewed)

        return self


class PredictionCheckCount(_MonitoringModel):
    """Reviewed predictions with one recorded prediction-check status."""

    status: PredictionCheckStatusValue

    count: int = Field(ge=0)


class PredictedCategoryRow(_MonitoringModel):
    """The current cohort for one predicted category (model label)."""

    predicted_category: str

    eligible: int = Field(ge=0)

    reviewed: int = Field(ge=0)

    accepted: int = Field(ge=0)

    corrected: int = Field(ge=0)

    corrected_to_model_label: int = Field(ge=0)

    corrected_outside_labels: int = Field(ge=0)

    review_rate: PlainRate

    correction_rate: Rate

    @model_validator(mode="after")
    def consistent(self):
        if self.reviewed > self.eligible or self.accepted + self.corrected != self.reviewed:
            raise ValueError("Category counts do not add up.")

        if self.corrected_to_model_label + self.corrected_outside_labels != self.corrected:
            raise ValueError("Corrections inside and outside the labels must add up.")

        _check_rate(self.review_rate, self.reviewed, self.eligible)
        _check_rate(self.correction_rate, self.corrected, self.reviewed)

        return self


class ConfidenceBandRow(_MonitoringModel):
    """Reviewed current-cohort predictions whose stored confidence lies in
    ``[lower, upper)`` (the last band includes 1.0)."""

    lower: float = Field(ge=0.0, le=1.0)

    upper: float = Field(ge=0.0, le=1.0)

    reviewed: int = Field(ge=0)

    accepted: int = Field(ge=0)

    corrected: int = Field(ge=0)

    correction_rate: Rate

    @model_validator(mode="after")
    def consistent(self):
        if self.lower >= self.upper:
            raise ValueError("A band's lower bound must be below its upper bound.")

        if self.accepted + self.corrected != self.reviewed:
            raise ValueError("Accepted and corrected must add up to reviewed.")

        _check_rate(self.correction_rate, self.corrected, self.reviewed)

        return self


class ModelVersionRow(_MonitoringModel):
    """Both cohorts for one stored model version. ``model_version`` null:
    predictions stored before model versions were recorded (Phase 13B)."""

    model_version: str | None

    current: CurrentCohortMetrics

    historical: HistoricalCohortMetrics

    # The version as shown: "Unrecorded (before 13B)" for null. Derived
    # from model_version when omitted; a given label must agree with it.
    label: str = ""

    @model_validator(mode="after")
    def derive_label(self):
        expected = self.model_version or UNRECORDED_MODEL_VERSION_LABEL

        if self.label not in ("", expected):
            raise ValueError("A model version's label must match the version.")

        self.label = expected

        return self


class AIFeedbackMetrics(_MonitoringModel):
    """AI feedback monitoring (staff only): counts, rates and breakdowns.

    ``total_tickets = no_prediction + total_predictions`` and
    ``total_predictions = current.eligible + current.below_threshold +
    historical.predictions``. The category and confidence-band
    breakdowns cover the current cohort. ``model_version_filter`` is the
    version the figures were limited to; ``unrecorded_version_only`` says
    they were limited to predictions without a recorded version. With
    either filter, only predictions of that version are counted (a ticket
    without a prediction has no version, so ``no_prediction`` is 0). With
    neither, every ticket is counted. The ``disclaimer`` must be shown
    with the figures.
    """

    total_tickets: int = Field(ge=0)

    no_prediction: int = Field(ge=0)

    total_predictions: int = Field(ge=0)

    current: CurrentCohortMetrics

    historical: HistoricalCohortMetrics

    prediction_check_breakdown: list[PredictionCheckCount]

    by_predicted_category: list[PredictedCategoryRow]

    by_confidence_band: list[ConfidenceBandRow]

    by_model_version: list[ModelVersionRow]

    model_version_filter: str | None = None

    unrecorded_version_only: bool = False

    min_rate_sample: Literal[30] = MIN_RATE_SAMPLE

    disclaimer: Literal[AI_FEEDBACK_DISCLAIMER] = AI_FEEDBACK_DISCLAIMER

    @model_validator(mode="after")
    def totals_add_up(self):
        if self.model_version_filter is not None and self.unrecorded_version_only:
            raise ValueError("Filter by one model version, or by unrecorded versions, not both.")

        if self.no_prediction + self.total_predictions != self.total_tickets:
            raise ValueError("Tickets with and without predictions must add up.")

        if (
            self.current.eligible + self.current.below_threshold + self.historical.predictions
            != self.total_predictions
        ):
            raise ValueError("The cohorts must add up to the predictions.")

        statuses = [row.status for row in self.prediction_check_breakdown]

        if len(set(statuses)) != len(statuses):
            raise ValueError("Each prediction-check status appears at most once.")

        if sum(row.count for row in self.prediction_check_breakdown) != (
            self.current.reviewed + self.historical.reviewed
        ):
            raise ValueError("Prediction-check counts must add up to the reviewed predictions.")

        return self