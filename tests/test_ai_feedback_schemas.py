"""AI feedback request, review and monitoring schemas (Phase 13D, task 7).

Pure Pydantic validation and serialisation: no database, no API. The
customer ticket response is checked to be unchanged; the staff response
gained three AI review fields in task 8.
"""

from datetime import datetime, timezone
from typing import get_args

import pytest
from pydantic import ValidationError

from app.ml.predictor import AI_ELIGIBILITIES
from app.models import User
from app.models.ticket_ai_feedback import AI_FEEDBACK_DECISIONS, PREDICTION_CHECK_STATUSES
from app.schemas.analytics import (
    AI_FEEDBACK_DISCLAIMER,
    MIN_RATE_SAMPLE,
    AIFeedbackMetrics,
    ConfidenceBandRow,
    CurrentCohortMetrics,
    HistoricalCohortMetrics,
    ModelVersionRow,
    PredictedCategoryRow,
    PredictionCheckStatusValue,
    Rate,
)
from app.schemas.ticket import (
    AIEligibility,
    AIFeedbackCreate,
    AIFeedbackDecision,
    AIFeedbackRead,
    AIFeedbackReviewer,
    AIFeedbackSummary,
    CustomerTicketRead,
    PredictionCheckValue,
    StaffTicketRead,
)


T = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# Shared value sets
# ---------------------------------------------------------------------------


def test_value_sets_match_the_model_and_predictor_constants() -> None:
    assert get_args(AIFeedbackDecision) == AI_FEEDBACK_DECISIONS
    assert get_args(PredictionCheckValue) == PREDICTION_CHECK_STATUSES
    assert get_args(PredictionCheckStatusValue) == PREDICTION_CHECK_STATUSES
    assert get_args(AIEligibility) == AI_ELIGIBILITIES
    assert MIN_RATE_SAMPLE == 30


# ---------------------------------------------------------------------------
# AIFeedbackCreate
# ---------------------------------------------------------------------------


def test_valid_acceptance() -> None:
    request = AIFeedbackCreate.model_validate({"decision": "accepted", "expected_version": 3})

    assert (request.decision, request.corrected_category, request.expected_version) == ("accepted", None, 3)


def test_valid_acceptance_with_explicit_null_category() -> None:
    request = AIFeedbackCreate.model_validate(
        {"decision": "accepted", "corrected_category": None, "expected_version": 1}
    )

    assert request.corrected_category is None


@pytest.mark.parametrize(
    ("supplied", "stored"),
    [
        ("PAYMENT", "PAYMENT"),
        ("Technical issue", "Technical issue"),
        ("  Payment  ", "Payment"),
        ("x" * 100, "x" * 100),
        ("  " + "y" * 100 + "  ", "y" * 100),
    ],
)
def test_valid_correction(supplied: str, stored: str) -> None:
    request = AIFeedbackCreate.model_validate(
        {"decision": "corrected", "corrected_category": supplied, "expected_version": 2}
    )

    assert request.corrected_category == stored


@pytest.mark.parametrize(
    "body",
    [
        {"decision": "corrected", "expected_version": 1},
        {"decision": "corrected", "corrected_category": None, "expected_version": 1},
        {"decision": "corrected", "corrected_category": "", "expected_version": 1},
        {"decision": "corrected", "corrected_category": "    ", "expected_version": 1},
        {"decision": "corrected", "corrected_category": "x" * 101, "expected_version": 1},
        {"decision": "corrected", "corrected_category": "Bad\x00category", "expected_version": 1},
        {"decision": "corrected", "corrected_category": 5, "expected_version": 1},
        {"decision": "accepted", "corrected_category": "PAYMENT", "expected_version": 1},
        {"decision": "accepted", "corrected_category": "   ", "expected_version": 1},
        {"decision": "rejected", "expected_version": 1},
        {"decision": "ACCEPTED", "expected_version": 1},
        {"decision": None, "expected_version": 1},
        {"expected_version": 1},
        {"decision": "accepted"},
        {"decision": "accepted", "expected_version": "1"},
        {"decision": "accepted", "expected_version": 1.0},
        {"decision": "accepted", "expected_version": True},
        {"decision": "accepted", "expected_version": 0},
        {"decision": "accepted", "expected_version": 1, "prediction_min_confidence": 0.1},
        {"decision": "accepted", "expected_version": 1, "category": "PAYMENT"},
    ],
)
def test_invalid_requests(body: dict) -> None:
    with pytest.raises(ValidationError):
        AIFeedbackCreate.model_validate(body)


def test_nul_error_never_repeats_the_value() -> None:
    with pytest.raises(ValidationError) as raised:
        AIFeedbackCreate.model_validate(
            {"decision": "corrected", "corrected_category": "secret\x00value", "expected_version": 1}
        )

    assert "secret" not in str(raised.value.errors(include_input=False))


# ---------------------------------------------------------------------------
# AIFeedbackRead and AIFeedbackSummary
# ---------------------------------------------------------------------------

REVIEWER = {"id": 7, "name": "Alex Morgan"}


def _read(**overrides) -> dict:
    values = {
        "id": 1,
        "decision": "accepted",
        "resulting_category": "REFUND",
        "corrected_category": None,
        "corrected_to_model_label": None,
        "predicted_category": "REFUND",
        "prediction_confidence": 0.953,
        "prediction_model_version": "bitext-char-lr-2026.11.16",
        "prediction_min_confidence": 0.7,
        "review_min_confidence": 0.7,
        "prediction_check": "matched_current_model",
        "reviewer": REVIEWER,
        "created_at": T,
    }
    values.update(overrides)
    return values


@pytest.mark.parametrize("status", PREDICTION_CHECK_STATUSES)
def test_review_accepts_every_prediction_check_status(status: str) -> None:
    assert AIFeedbackRead.model_validate(_read(prediction_check=status)).prediction_check == status


def test_review_serialises_every_history_field() -> None:
    dumped = AIFeedbackRead.model_validate(
        _read(
            decision="corrected",
            corrected_category="Technical issue",
            resulting_category="Technical issue",
            corrected_to_model_label=False,
        )
    ).model_dump(mode="json")

    assert dumped == {
        "id": 1,
        "decision": "corrected",
        "resulting_category": "Technical issue",
        "corrected_category": "Technical issue",
        "corrected_to_model_label": False,
        "predicted_category": "REFUND",
        "prediction_confidence": 0.953,
        "prediction_model_version": "bitext-char-lr-2026.11.16",
        "prediction_min_confidence": 0.7,
        "review_min_confidence": 0.7,
        "prediction_check": "matched_current_model",
        "reviewer": {"id": 7, "name": "Alex Morgan"},
        "created_at": "2026-12-01T10:00:00Z",
    }


def test_historical_review_has_null_threshold_and_version() -> None:
    review = AIFeedbackRead.model_validate(
        _read(
            prediction_min_confidence=None,
            prediction_model_version=None,
            prediction_check="model_version_unknown",
        )
    )

    assert review.prediction_min_confidence is None
    assert review.prediction_model_version is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"corrected_category": "PAYMENT"},  # accepted with a correction
        {"resulting_category": "PAYMENT"},  # accepted but not the prediction
        {"corrected_to_model_label": True},  # accepted with a label flag
        {"decision": "corrected", "corrected_category": None, "corrected_to_model_label": False},
        {"decision": "corrected", "corrected_category": "PAYMENT", "resulting_category": "REFUND",
         "corrected_to_model_label": True},
        {"decision": "corrected", "corrected_category": "PAYMENT", "resulting_category": "PAYMENT",
         "corrected_to_model_label": None},
        {"decision": "rejected"},
        {"prediction_check": "text_changed"},
        {"prediction_confidence": 1.2},
        {"prediction_min_confidence": -0.1},
        {"review_min_confidence": float("nan")},
        {"reviewer": {"id": 7}},
    ],
)
def test_inconsistent_reviews_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        AIFeedbackRead.model_validate(_read(**overrides))


def test_reviewer_exposes_only_id_and_name() -> None:
    user = User(id=7, name="Alex Morgan", email="alex@example.test", password_hash="secret-hash", role="agent")

    dumped = AIFeedbackReviewer.model_validate(user).model_dump()

    assert dumped == {"id": 7, "name": "Alex Morgan"}


def _summary(**overrides) -> dict:
    values = {
        "decision": "corrected",
        "resulting_category": "PAYMENT",
        "corrected_category": "PAYMENT",
        "reviewer": REVIEWER,
        "reviewed_at": T,
        "review_count": 2,
        "prediction_check": "model_version_different",
        "category_differs_from_review": True,
    }
    values.update(overrides)
    return values


def test_summary_serialisation() -> None:
    dumped = AIFeedbackSummary.model_validate(_summary()).model_dump(mode="json")

    assert dumped == {
        "decision": "corrected",
        "resulting_category": "PAYMENT",
        "corrected_category": "PAYMENT",
        "reviewer": {"id": 7, "name": "Alex Morgan"},
        "reviewed_at": "2026-12-01T10:00:00Z",
        "review_count": 2,
        "prediction_check": "model_version_different",
        "category_differs_from_review": True,
    }


def test_summary_describes_a_comparison_not_an_edit_history() -> None:
    field = AIFeedbackSummary.model_fields["category_differs_from_review"]
    doc = AIFeedbackSummary.__doc__

    assert field.annotation is bool
    assert "no edit history is implied" in doc
    assert "edited" not in doc.replace("no edit history", "")


@pytest.mark.parametrize(
    "overrides",
    [
        {"review_count": 0},
        {"corrected_category": None},
        {"decision": "accepted"},  # accepted with a corrected category
        {"resulting_category": "OTHER"},
        {"category_differs_from_review": None},
    ],
)
def test_invalid_summaries(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        AIFeedbackSummary.model_validate(_summary(**overrides))


# ---------------------------------------------------------------------------
# Ticket response contracts (unchanged in task 7)
# ---------------------------------------------------------------------------

CUSTOMER_FIELDS = {
    "id", "title", "description", "requester_name", "category", "priority",
    "status", "created_by_user_id", "created_at", "updated_at", "is_assigned",
}

STAFF_FIELDS = CUSTOMER_FIELDS | {
    "predicted_category", "prediction_confidence", "prediction_model_version",
    "ai_suggestion", "assigned_to_user_id", "assignee", "assigned_at", "version",
    # Task 8:
    "prediction_min_confidence", "ai_eligibility", "ai_feedback",
}


def test_customer_ticket_response_is_unchanged() -> None:
    fields = set(CustomerTicketRead.model_fields)

    assert fields == CUSTOMER_FIELDS
    for internal in ("prediction_min_confidence", "ai_eligibility", "ai_feedback", "ai_suggestion"):
        assert internal not in fields


def test_staff_ticket_response_fields() -> None:
    assert set(StaffTicketRead.model_fields) == STAFF_FIELDS


# ---------------------------------------------------------------------------
# Rate
# ---------------------------------------------------------------------------


def test_small_samples_keep_counts_but_no_value() -> None:
    for numerator, denominator in [(0, 0), (3, 4), (29, 29), (0, 29)]:
        rate = Rate(numerator=numerator, denominator=denominator)

        assert rate.model_dump() == {
            "numerator": numerator,
            "denominator": denominator,
            "value": None,
            "interval": None,
        }


def test_value_is_numerator_over_denominator_from_30() -> None:
    rate = Rate(numerator=6, denominator=30, value=0.2)

    assert rate.model_dump()["value"] == 0.2


@pytest.mark.parametrize(
    "fields",
    [
        {"numerator": 3, "denominator": 4, "value": 0.75},  # below 30: no value
        {"numerator": 6, "denominator": 30},  # from 30: a value is required
        {"numerator": 6, "denominator": 30, "value": 0.25},  # not 6/30
        {"numerator": 31, "denominator": 30, "value": 1.0},
        {"numerator": -1, "denominator": 30},
        {"numerator": 1, "denominator": 4, "interval": {"low": 0.0, "high": 1.0}},
        {"numerator": 6, "denominator": 30, "value": 0.2, "interval": {"low": 0.3, "high": 0.4}},
        {"numerator": 6, "denominator": 30, "value": 0.2, "interval": {"low": 0.4, "high": 0.1}},
        {"numerator": 6, "denominator": 30, "value": 0.2, "interval": {"low": -0.1, "high": 0.4}},
    ],
)
def test_invalid_rates(fields: dict) -> None:
    with pytest.raises(ValidationError):
        Rate.model_validate(fields)


def test_interval_is_nullable_and_allowed_from_30() -> None:
    without = Rate(numerator=6, denominator=30, value=0.2)
    with_interval = Rate.model_validate(
        {"numerator": 6, "denominator": 30, "value": 0.2, "interval": {"low": 0.0951, "high": 0.3714}}
    )

    assert without.interval is None
    assert with_interval.interval.low == 0.0951


# ---------------------------------------------------------------------------
# Monitoring response
# ---------------------------------------------------------------------------


def _rate(numerator: int, denominator: int, interval: dict | None = None) -> dict:
    value = numerator / denominator if denominator >= MIN_RATE_SAMPLE else None
    return {"numerator": numerator, "denominator": denominator, "value": value, "interval": interval}


def _current(**overrides) -> dict:
    values = {
        "eligible": 40, "below_threshold": 10, "reviewed": 32, "accepted": 26, "corrected": 6,
        "not_reviewed": 8, "implicit_matches": 2, "corrected_to_model_label": 4,
        "corrected_outside_labels": 2, "category_differs_from_review": 1, "review_changed": 1,
        "review_rate": _rate(32, 40), "acceptance_rate": _rate(26, 32),
        "correction_rate": _rate(6, 32, {"low": 0.0888, "high": 0.3549}),
    }
    values.update(overrides)
    return values


def _historical(**overrides) -> dict:
    values = {
        "predictions": 9, "reviewed": 3, "accepted": 2, "corrected": 1,
        "corrected_to_model_label": 0, "corrected_outside_labels": 1,
        "category_differs_from_review": 0, "review_changed": 0,
        "acceptance_rate": _rate(2, 3), "correction_rate": _rate(1, 3),
    }
    values.update(overrides)
    return values


def _metrics(**overrides) -> dict:
    values = {
        "total_tickets": 62, "no_prediction": 3, "total_predictions": 59,
        "current": _current(), "historical": _historical(),
        "prediction_check_breakdown": [
            {"status": "matched_current_model", "count": 30},
            {"status": "model_version_unknown", "count": 3},
            {"status": "different_current_prediction", "count": 2},
        ],
        "by_predicted_category": [
            {"predicted_category": "REFUND", "eligible": 31, "reviewed": 30, "accepted": 26,
             "corrected": 4, "corrected_to_model_label": 3, "corrected_outside_labels": 1,
             "review_rate": _rate(30, 31), "correction_rate": _rate(4, 30)},
            # A small category: its rates stay null although the overall
            # sample is large.
            {"predicted_category": "PAYMENT", "eligible": 9, "reviewed": 2, "accepted": 0,
             "corrected": 2, "corrected_to_model_label": 1, "corrected_outside_labels": 1,
             "review_rate": _rate(2, 9), "correction_rate": _rate(2, 2)},
        ],
        "by_confidence_band": [
            {"lower": 0.7, "upper": 0.8, "reviewed": 2, "accepted": 1, "corrected": 1,
             "correction_rate": _rate(1, 2)},
            {"lower": 0.9, "upper": 1.0, "reviewed": 30, "accepted": 25, "corrected": 5,
             "correction_rate": _rate(5, 30)},
        ],
        "by_model_version": [
            {"model_version": "bitext-char-lr-2026.11.16", "current": _current(), "historical": _historical(
                predictions=6, reviewed=1, accepted=1, corrected=0, corrected_outside_labels=0,
                acceptance_rate=_rate(1, 1), correction_rate=_rate(0, 1))},
            {"model_version": None, "current": _current(
                eligible=0, below_threshold=0, reviewed=0, accepted=0, corrected=0, not_reviewed=0,
                implicit_matches=0, corrected_to_model_label=0, corrected_outside_labels=0,
                category_differs_from_review=0, review_changed=0, review_rate=_rate(0, 0),
                acceptance_rate=_rate(0, 0), correction_rate=_rate(0, 0)),
             "historical": _historical(predictions=3, reviewed=2, accepted=1, corrected=1,
                                       acceptance_rate=_rate(1, 2), correction_rate=_rate(1, 2))},
        ],
    }
    values.update(overrides)
    return values


def test_monitoring_response_serialises_with_counts_and_disclaimer() -> None:
    metrics = AIFeedbackMetrics.model_validate(_metrics())
    dumped = metrics.model_dump(mode="json")

    assert dumped["disclaimer"] == AI_FEEDBACK_DISCLAIMER
    assert "not a measure of model accuracy" in dumped["disclaimer"]
    assert dumped["min_rate_sample"] == 30
    assert dumped["model_version_filter"] is None
    assert dumped["current"]["correction_rate"] == {
        "numerator": 6, "denominator": 32, "value": 0.1875,
        "interval": {"low": 0.0888, "high": 0.3549},
    }
    # The small breakdown row shows its counts with a null value.
    payment = dumped["by_predicted_category"][1]
    assert payment["correction_rate"] == {"numerator": 2, "denominator": 2, "value": None, "interval": None}
    assert dumped["by_model_version"][1]["model_version"] is None
    assert AIFeedbackMetrics.model_validate_json(metrics.model_dump_json()) == metrics


def test_historical_group_has_no_review_rate() -> None:
    assert "review_rate" not in HistoricalCohortMetrics.model_fields
    assert "review_rate" in CurrentCohortMetrics.model_fields

    with pytest.raises(ValidationError):
        HistoricalCohortMetrics.model_validate({**_historical(), "review_rate": _rate(3, 9)})


@pytest.mark.parametrize(
    "overrides",
    [
        {"total_tickets": 61},
        {"total_predictions": 58, "total_tickets": 61},
        {"disclaimer": "Model accuracy: 95%"},
        {"min_rate_sample": 10},
        {"prediction_check_breakdown": [{"status": "matched_current_model", "count": 35}]
         + [{"status": "matched_current_model", "count": 0}]},
        {"prediction_check_breakdown": [{"status": "matched_current_model", "count": 34}]},
        {"prediction_check_breakdown": [{"status": "unsupported_model", "count": 35}]},
        {"current": _current(not_reviewed=7)},
        {"current": _current(accepted=25)},
        {"current": _current(review_rate=_rate(31, 40))},
        {"current": _current(review_rate=_rate(32, 40, {"low": 0.6, "high": 0.9}))},
        {"current": _current(acceptance_rate=_rate(26, 32, {"low": 0.6, "high": 0.9}))},
        {"current": _current(implicit_matches=9)},
        {"historical": _historical(reviewed=10, accepted=9, predictions=9)},
    ],
)
def test_inconsistent_monitoring_responses_are_rejected(overrides: dict) -> None:
    with pytest.raises(ValidationError):
        AIFeedbackMetrics.model_validate(_metrics(**overrides))


@pytest.mark.parametrize(
    ("model", "fields"),
    [
        (PredictedCategoryRow, {"predicted_category": "REFUND", "eligible": 1, "reviewed": 2, "accepted": 2,
                                "corrected": 0, "corrected_to_model_label": 0, "corrected_outside_labels": 0,
                                "review_rate": _rate(1, 1), "correction_rate": _rate(0, 2)}),
        (ConfidenceBandRow, {"lower": 0.9, "upper": 0.8, "reviewed": 0, "accepted": 0, "corrected": 0,
                             "correction_rate": _rate(0, 0)}),
        (ModelVersionRow, {"model_version": "v1", "current": _current(), "historical": _historical(reviewed=1)}),
    ],
)
def test_inconsistent_breakdown_rows_are_rejected(model, fields: dict) -> None:
    with pytest.raises(ValidationError):
        model.model_validate(fields)
