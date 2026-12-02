"""AI feedback monitoring: how staff responded to AI suggestions (Phase 13D).

Descriptive figures only. They are NOT a measure of model accuracy (see
``app.schemas.analytics.AI_FEEDBACK_DISCLAIMER``).

Cohorts
-------
Every ticket with a prediction belongs to exactly one cohort:

* current: its suggestion threshold was recorded when the prediction was
  made (``tickets.prediction_min_confidence``, a number from 0 to 1).
  Eligibility comes from that stored threshold only (``score >=
  threshold``), never from the current setting.
* historical: no trustworthy recorded threshold (NULL, or a stored value
  outside 0..1). Whether these were shown as suggestions is unknown, so
  they have no eligibility, no review rate, and never enter a current
  figure or a current-cohort breakdown.

Definitions (per cohort; the *current review* of a ticket is its feedback
row with the highest id):

* reviewed: current cohort, eligible tickets with at least one review;
  historical cohort, tickets with at least one review. A ticket whose
  final category matches the prediction without a review is NOT reviewed.
* accepted / corrected: by the current review's decision
  (accepted + corrected = reviewed).
* corrected_to_model_label / corrected_outside_labels: the current
  review's ``corrected_to_model_label``.
* category_differs_from_review: the final category is not the current
  review's resulting category (ignoring case and surrounding whitespace).
* review_changed: more than one review.
* implicit_matches (current only): eligible, not reviewed, final category
  equals the prediction. Information only: never counted as accepted.
* prediction_check_breakdown: the current reviews' recorded checks, over
  every reviewed ticket of both cohorts.

Rates: review = reviewed / eligible (current only); acceptance =
accepted / reviewed; correction = corrected / reviewed. Each rate has
its own denominator; its value (and, for correction rates only, its
Wilson 95% interval) is given only when that denominator is at least
``MIN_RATE_SAMPLE``.

Query strategy
--------------
One query, whatever the number of tickets: every ticket's scalar
prediction columns and final category, LEFT JOINed to its current review
through a grouped ``MAX(id)``/``COUNT`` subquery over
``ticket_ai_feedback`` (served by ``ix_ticket_ai_feedback_ticket_id_id``).
No ticket text is selected and no review history is loaded. The counting
is done in Python with the same helpers the review service uses
(``recorded_threshold``, ``describe_eligibility``, ``same_category``), so
the figures cannot drift from how reviews are decided; SQLite's
``lower()`` would not match Python's case folding for non-ASCII text.
"""

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.ml.predictor import (
    AI_ELIGIBILITY_SUGGESTED,
    describe_eligibility,
    recorded_threshold,
)
from app.models import Ticket, TicketAIFeedback
from app.models.ticket_ai_feedback import (
    AI_FEEDBACK_CORRECTED,
    PREDICTION_CHECK_STATUSES,
)
from app.schemas.analytics import (
    MIN_RATE_SAMPLE,
    AIFeedbackMetrics,
    ConfidenceBandRow,
    CurrentCohortMetrics,
    HistoricalCohortMetrics,
    ModelVersionRow,
    PredictedCategoryRow,
    PredictionCheckCount,
    Rate,
    RateInterval,
)
from app.services.ticket_workflow import same_category


# Two-sided 95%: the 0.975 quantile of the standard normal distribution.
WILSON_Z = 1.959963984540054

# Fixed confidence bands [i/10, (i+1)/10); the last one includes 1.0.
CONFIDENCE_BANDS: tuple[tuple[float, float], ...] = tuple(
    (index / 10, (index + 1) / 10) for index in range(10)
)


# ---------------------------------------------------------------------------
# Rates
# ---------------------------------------------------------------------------


def wilson_interval(successes: int, trials: int) -> tuple[float, float]:
    """The Wilson score 95% interval for ``successes`` out of ``trials``."""

    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("Successes must lie between 0 and a positive number of trials.")

    p = successes / trials
    z2 = WILSON_Z * WILSON_Z
    denominator = 1 + z2 / trials
    centre = (p + z2 / (2 * trials)) / denominator
    half_width = (
        WILSON_Z * math.sqrt(p * (1 - p) / trials + z2 / (4 * trials * trials)) / denominator
    )

    # The bounds are exactly 0 (no successes) and 1 (all successes); the
    # formula reaches them only up to rounding.
    low = 0.0 if successes == 0 else max(0.0, centre - half_width)
    high = 1.0 if successes == trials else min(1.0, centre + half_width)

    return low, high


def make_rate(numerator: int, denominator: int, *, with_interval: bool = False) -> Rate:
    """A rate with its counts; a value (and interval) from MIN_RATE_SAMPLE."""

    if denominator < MIN_RATE_SAMPLE:
        return Rate(numerator=numerator, denominator=denominator)

    interval = None

    if with_interval:
        low, high = wilson_interval(numerator, denominator)
        interval = RateInterval(low=low, high=high)

    return Rate(
        numerator=numerator,
        denominator=denominator,
        value=numerator / denominator,
        interval=interval,
    )


# ---------------------------------------------------------------------------
# One row per ticket
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _TicketRow:
    """The scalar data one ticket contributes (never its text), with its
    cohort and review state decided once, when the row is built."""

    predicted_category: str | None
    confidence: float | None
    model_version: str | None
    final_category: str | None
    has_prediction: bool
    is_current: bool
    is_historical: bool
    eligible: bool
    review_count: int
    corrected: bool
    corrected_to_model_label: bool | None
    resulting_category: str | None
    prediction_check: str | None

    @property
    def has_review(self) -> bool:
        return self.review_count > 0


def _build_row(
    predicted_category: str | None,
    confidence: float | None,
    model_version: str | None,
    threshold: object,
    final_category: str | None,
    review_count: int,
    decision: str | None,
    corrected_category: str | None,
    corrected_to_model_label: bool | None,
    reviewed_prediction: str | None,
    prediction_check: str | None,
) -> _TicketRow:
    has_prediction = bool(predicted_category)
    is_current = has_prediction and recorded_threshold(threshold) is not None
    corrected = decision == AI_FEEDBACK_CORRECTED

    return _TicketRow(
        predicted_category=predicted_category,
        confidence=confidence,
        model_version=model_version,
        final_category=final_category,
        has_prediction=has_prediction,
        is_current=is_current,
        is_historical=has_prediction and not is_current,
        eligible=is_current
        and describe_eligibility(
            predicted_category=predicted_category,
            score=confidence,
            prediction_min_confidence=threshold,
        )
        == AI_ELIGIBILITY_SUGGESTED,
        review_count=review_count,
        corrected=corrected,
        corrected_to_model_label=corrected_to_model_label,
        resulting_category=corrected_category if corrected else reviewed_prediction,
        prediction_check=prediction_check,
    )


def _load_rows(
    db: Session,
    *,
    model_version: str | None,
    unrecorded_version_only: bool,
) -> list[_TicketRow]:
    latest = (
        select(
            TicketAIFeedback.ticket_id.label("ticket_id"),
            func.max(TicketAIFeedback.id).label("latest_id"),
            func.count(TicketAIFeedback.id).label("review_count"),
        )
        .group_by(TicketAIFeedback.ticket_id)
        .subquery()
    )
    statement = (
        select(
            Ticket.predicted_category,
            Ticket.prediction_confidence,
            Ticket.prediction_model_version,
            Ticket.prediction_min_confidence,
            Ticket.category,
            func.coalesce(latest.c.review_count, 0),
            TicketAIFeedback.decision,
            TicketAIFeedback.corrected_category,
            TicketAIFeedback.corrected_to_model_label,
            TicketAIFeedback.predicted_category,
            TicketAIFeedback.prediction_check,
        )
        .select_from(Ticket)
        .outerjoin(latest, latest.c.ticket_id == Ticket.id)
        .outerjoin(TicketAIFeedback, TicketAIFeedback.id == latest.c.latest_id)
    )

    # A filter selects predictions of one version (tickets without a
    # prediction have no version and are never included).
    if model_version is not None:
        statement = statement.where(
            Ticket.predicted_category.is_not(None),
            Ticket.prediction_model_version == model_version,
        )
    elif unrecorded_version_only:
        statement = statement.where(
            Ticket.predicted_category.is_not(None),
            Ticket.prediction_model_version.is_(None),
        )

    return [_build_row(*row) for row in db.execute(statement).all()]


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def _review_counts(reviewed: Sequence[_TicketRow]) -> dict[str, int]:
    corrected = [row for row in reviewed if row.corrected]

    return {
        "reviewed": len(reviewed),
        "accepted": len(reviewed) - len(corrected),
        "corrected": len(corrected),
        "corrected_to_model_label": sum(1 for row in corrected if row.corrected_to_model_label),
        "corrected_outside_labels": sum(1 for row in corrected if not row.corrected_to_model_label),
        "category_differs_from_review": sum(
            1 for row in reviewed if not same_category(row.final_category, row.resulting_category)
        ),
        "review_changed": sum(1 for row in reviewed if row.review_count > 1),
    }


def _current_metrics(rows: Iterable[_TicketRow]) -> CurrentCohortMetrics:
    current = [row for row in rows if row.is_current]
    eligible = [row for row in current if row.eligible]
    reviewed = [row for row in eligible if row.has_review]
    unreviewed = [row for row in eligible if not row.has_review]
    counts = _review_counts(reviewed)

    return CurrentCohortMetrics(
        eligible=len(eligible),
        below_threshold=len(current) - len(eligible),
        not_reviewed=len(unreviewed),
        implicit_matches=sum(
            1 for row in unreviewed if same_category(row.final_category, row.predicted_category)
        ),
        review_rate=make_rate(counts["reviewed"], len(eligible)),
        acceptance_rate=make_rate(counts["accepted"], counts["reviewed"]),
        correction_rate=make_rate(counts["corrected"], counts["reviewed"], with_interval=True),
        **counts,
    )


def _historical_metrics(rows: Iterable[_TicketRow]) -> HistoricalCohortMetrics:
    historical = [row for row in rows if row.is_historical]
    reviewed = [row for row in historical if row.has_review]
    counts = _review_counts(reviewed)

    return HistoricalCohortMetrics(
        predictions=len(historical),
        acceptance_rate=make_rate(counts["accepted"], counts["reviewed"]),
        correction_rate=make_rate(counts["corrected"], counts["reviewed"], with_interval=True),
        **counts,
    )


def _reviewed_rows(rows: Sequence[_TicketRow]) -> list[_TicketRow]:
    """Every reviewed ticket of both cohorts, as each cohort defines it."""

    return [
        row
        for row in rows
        if row.has_review and (row.eligible or row.is_historical)
    ]


def _prediction_check_breakdown(rows: Sequence[_TicketRow]) -> list[PredictionCheckCount]:
    counts = Counter(row.prediction_check for row in _reviewed_rows(rows))

    return [
        PredictionCheckCount(status=status, count=counts.get(status, 0))
        for status in PREDICTION_CHECK_STATUSES
    ]


def _by_predicted_category(rows: Sequence[_TicketRow]) -> list[PredictedCategoryRow]:
    """Current cohort, one row per predicted category with a current prediction."""

    by_category: dict[str, list[_TicketRow]] = {}

    for row in rows:
        if row.is_current:
            by_category.setdefault(row.predicted_category, []).append(row)

    result = []

    for category in sorted(by_category):
        eligible = [row for row in by_category[category] if row.eligible]
        reviewed = [row for row in eligible if row.has_review]
        counts = _review_counts(reviewed)

        result.append(
            PredictedCategoryRow(
                predicted_category=category,
                eligible=len(eligible),
                reviewed=counts["reviewed"],
                accepted=counts["accepted"],
                corrected=counts["corrected"],
                corrected_to_model_label=counts["corrected_to_model_label"],
                corrected_outside_labels=counts["corrected_outside_labels"],
                review_rate=make_rate(counts["reviewed"], len(eligible)),
                correction_rate=make_rate(counts["corrected"], counts["reviewed"], with_interval=True),
            )
        )

    return result


def confidence_band(confidence: float) -> int:
    """The index of ``confidence``'s band in ``CONFIDENCE_BANDS``."""

    for index, (lower, upper) in enumerate(CONFIDENCE_BANDS):
        if lower <= confidence < upper:
            return index

    return len(CONFIDENCE_BANDS) - 1  # 1.0 belongs to the last band


def _by_confidence_band(rows: Sequence[_TicketRow]) -> list[ConfidenceBandRow]:
    """Reviewed current-cohort predictions by stored confidence (bands with data)."""

    reviewed = [row for row in rows if row.eligible and row.has_review]
    bands: dict[int, list[_TicketRow]] = {}

    for row in reviewed:
        bands.setdefault(confidence_band(row.confidence), []).append(row)

    result = []

    for index in sorted(bands):
        counts = _review_counts(bands[index])
        lower, upper = CONFIDENCE_BANDS[index]

        result.append(
            ConfidenceBandRow(
                lower=lower,
                upper=upper,
                reviewed=counts["reviewed"],
                accepted=counts["accepted"],
                corrected=counts["corrected"],
                correction_rate=make_rate(counts["corrected"], counts["reviewed"], with_interval=True),
            )
        )

    return result


def _by_model_version(rows: Sequence[_TicketRow]) -> list[ModelVersionRow]:
    """Both cohorts, separately, for every stored version (unrecorded last)."""

    by_version: dict[str | None, list[_TicketRow]] = {}

    for row in rows:
        if row.has_prediction:
            by_version.setdefault(row.model_version, []).append(row)

    ordered = sorted(version for version in by_version if version is not None)

    if None in by_version:
        ordered.append(None)

    result = []

    for version in ordered:
        subset = by_version[version]
        result.append(
            ModelVersionRow(
                model_version=version,
                current=_current_metrics(subset),
                historical=_historical_metrics(subset),
            )
        )

    return result


def get_ai_feedback_metrics(
    db: Session,
    *,
    model_version: str | None = None,
    unrecorded_version_only: bool = False,
) -> AIFeedbackMetrics:
    """The AI feedback monitoring figures (one database query).

    ``model_version`` limits every figure to predictions of that stored
    version; ``unrecorded_version_only`` to predictions without one (the
    two cannot be combined). Without either, every ticket is counted.
    Independent of the current ``AI_CATEGORY_MIN_CONFIDENCE``.
    """

    if model_version is not None and unrecorded_version_only:
        raise ValueError("Filter by one model version, or by unrecorded versions, not both.")

    rows = _load_rows(
        db,
        model_version=model_version,
        unrecorded_version_only=unrecorded_version_only,
    )
    predictions = [row for row in rows if row.has_prediction]

    return AIFeedbackMetrics(
        total_tickets=len(rows),
        no_prediction=len(rows) - len(predictions),
        total_predictions=len(predictions),
        current=_current_metrics(predictions),
        historical=_historical_metrics(predictions),
        prediction_check_breakdown=_prediction_check_breakdown(predictions),
        by_predicted_category=_by_predicted_category(predictions),
        by_confidence_band=_by_confidence_band(predictions),
        by_model_version=_by_model_version(predictions),
        model_version_filter=model_version,
        unrecorded_version_only=unrecorded_version_only,
    )
