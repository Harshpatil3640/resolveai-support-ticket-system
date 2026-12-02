"""CategoryModel.check_prediction: verifying a stored prediction (Phase 13D, task 4).

Every status is exercised with a real, manifest-verified CategoryModel
loading a small fitted pipeline (or a stand-in object for failures). These
tests check what can be *established* about a stored prediction; they say
nothing about whether predictions are correct. resolveai.db is never used.
"""

import hashlib
import json
import logging
import math
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.ml import predictor
from app.ml.explainer import ExplanationReason
from app.ml.predictor import (
    CHECK_FAILURE_INFERENCE_FAILED,
    CHECK_FAILURE_INVALID_INPUT,
    CHECK_FAILURE_INVALID_STORED_PREDICTION,
    MANIFEST_PATH,
    MODEL_PATH,
    PREDICTION_MATCH_TOLERANCE,
    CategoryModel,
    PredictionCheckStatus,
    build_inference_input,
)
from app.models.ticket_ai_feedback import PREDICTION_CHECK_STATUSES


LABELS = ["ACCOUNT", "PAYMENT", "REFUND"]
VERSION = "tiny-check-1"

# Test fixture sentences (not application training data).
TRAINING = [
    ("I cannot log in to my account", "ACCOUNT"),
    ("reset the password of my account", "ACCOUNT"),
    ("change my account email address", "ACCOUNT"),
    ("my card payment was declined", "PAYMENT"),
    ("the payment failed at checkout", "PAYMENT"),
    ("I was charged twice for one payment", "PAYMENT"),
    ("I want a refund for my order", "REFUND"),
    ("where is my refund", "REFUND"),
    ("my refund has not arrived yet", "REFUND"),
]

TITLE = "Refund not received"
DESCRIPTION = "I want a refund for my order"


class FailingModel:
    """Passes the load-time probe, then fails on every ticket text."""

    classes_ = list(LABELS)

    def predict_proba(self, texts):
        if texts != [predictor._PROBE_TEXT]:
            raise RuntimeError("inference failed for secret-token-123")

        return [[0.2, 0.3, 0.5] for _ in texts]


def _pipeline() -> Pipeline:
    texts, labels = zip(*TRAINING)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    ).fit(list(texts), list(labels))


def _verified(directory: Path, model_object, version: str = VERSION) -> CategoryModel:
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_PATH.name
    joblib.dump(model_object, model_path)
    manifest = {
        "manifest_schema_version": 1,
        "model_version": version,
        "artifact": {
            "file": MODEL_PATH.name,
            "sha256": hashlib.sha256(model_path.read_bytes()).hexdigest(),
        },
        "labels": LABELS,
    }
    manifest_path = directory / MANIFEST_PATH.name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    model = CategoryModel(model_path=model_path, manifest_path=manifest_path)

    assert model.load().available

    return model


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    return _pipeline()


@pytest.fixture
def model(tmp_path: Path, pipeline: Pipeline) -> CategoryModel:
    return _verified(tmp_path / "model", pipeline)


@pytest.fixture
def missing_model(tmp_path: Path) -> CategoryModel:
    return CategoryModel(
        model_path=tmp_path / "absent" / MODEL_PATH.name,
        manifest_path=tmp_path / "absent" / MANIFEST_PATH.name,
    )


def _stored(model: CategoryModel, title: str = TITLE, description: str = DESCRIPTION) -> dict:
    """The prediction fields a ticket created from this text would store."""

    prediction = model.predict(title=title, description=description)

    return {
        "title": title,
        "description": description,
        "predicted_category": prediction.category,
        "prediction_score": prediction.score,
        "prediction_model_version": prediction.model_version,
    }


@pytest.fixture
def no_recomputation(monkeypatch: pytest.MonkeyPatch) -> list:
    """Records every inference made through the predictor module."""

    calls: list = []
    original = predictor._top_prediction

    def spy(model, text):
        calls.append(text)
        return original(model, text)

    monkeypatch.setattr(predictor, "_top_prediction", spy)

    return calls


# ---------------------------------------------------------------------------
# Statuses
# ---------------------------------------------------------------------------


def test_statuses_are_exactly_the_stored_codes() -> None:
    assert tuple(status.value for status in PredictionCheckStatus) == PREDICTION_CHECK_STATUSES


def test_identical_prediction_matches_the_current_model(model: CategoryModel) -> None:
    stored = _stored(model)

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.MATCHED_CURRENT_MODEL
    assert check.matched is True
    assert check.model_version == VERSION
    assert check.category == stored["predicted_category"]
    assert check.score == stored["prediction_score"]
    assert check.model_input == build_inference_input(TITLE, DESCRIPTION)
    assert check.failure is None and check.error_type is None


def test_different_category_is_a_different_current_prediction(model: CategoryModel) -> None:
    stored = _stored(model)
    stored["predicted_category"] = "ACCOUNT"

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.DIFFERENT_CURRENT_PREDICTION
    assert check.matched is False
    # The recomputed prediction is reported, the stored one is untouched.
    assert check.category == "REFUND"
    assert stored["predicted_category"] == "ACCOUNT"


@pytest.mark.parametrize(
    "offset",
    [
        PREDICTION_MATCH_TOLERANCE / 10,
        -PREDICTION_MATCH_TOLERANCE / 10,
        PREDICTION_MATCH_TOLERANCE / 2,
        -PREDICTION_MATCH_TOLERANCE / 2,
    ],
)
def test_score_within_the_tolerance_matches(model: CategoryModel, offset: float) -> None:
    stored = _stored(model)
    stored["prediction_score"] += offset

    assert model.check_prediction(**stored).status is PredictionCheckStatus.MATCHED_CURRENT_MODEL


@pytest.mark.parametrize(
    "offset",
    [
        PREDICTION_MATCH_TOLERANCE * 10,
        -PREDICTION_MATCH_TOLERANCE * 10,
        1e-6,
        -0.1,
    ],
)
def test_score_outside_the_tolerance_is_different(model: CategoryModel, offset: float) -> None:
    stored = _stored(model)
    stored["prediction_score"] += offset

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.DIFFERENT_CURRENT_PREDICTION
    assert check.category == stored["predicted_category"]


def test_current_text_that_no_longer_reproduces_the_prediction(model: CategoryModel) -> None:
    stored = _stored(model)
    stored["description"] = "my card payment was declined at checkout"

    check = model.check_prediction(**stored)

    # Reported as "not reproduced", never as "edited".
    assert check.status is PredictionCheckStatus.DIFFERENT_CURRENT_PREDICTION
    assert "edit" not in check.status.value and "changed" not in check.status.value


def test_null_model_version_is_unknown_and_never_recomputed(
    model: CategoryModel,
    no_recomputation: list,
) -> None:
    stored = _stored(model)
    no_recomputation.clear()
    stored["prediction_model_version"] = None

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.MODEL_VERSION_UNKNOWN
    assert no_recomputation == []
    assert check.model_version == VERSION
    assert check.model_input is None and check.category is None and check.score is None


def test_null_model_version_is_unknown_even_without_a_model(
    missing_model: CategoryModel,
    no_recomputation: list,
) -> None:
    check = missing_model.check_prediction(
        title=TITLE,
        description=DESCRIPTION,
        predicted_category="REFUND",
        prediction_score=0.9,
        prediction_model_version=None,
    )

    assert check.status is PredictionCheckStatus.MODEL_VERSION_UNKNOWN
    assert check.model_version is None
    assert no_recomputation == []


def test_other_model_version_is_different_and_never_recomputed(
    model: CategoryModel,
    no_recomputation: list,
) -> None:
    stored = _stored(model)
    no_recomputation.clear()
    stored["prediction_model_version"] = "older-model-0"

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.MODEL_VERSION_DIFFERENT
    assert check.model_version == VERSION
    assert no_recomputation == []
    assert check.category is None and check.score is None


def test_unavailable_model(missing_model: CategoryModel) -> None:
    check = missing_model.check_prediction(
        title=TITLE,
        description=DESCRIPTION,
        predicted_category="REFUND",
        prediction_score=0.9,
        prediction_model_version=VERSION,
    )

    assert check.status is PredictionCheckStatus.MODEL_UNAVAILABLE
    assert check.model_version is None


def test_inference_failure_is_check_failed(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    model = _verified(tmp_path, FailingModel())
    caplog.clear()

    with caplog.at_level(logging.DEBUG):
        check = model.check_prediction(
            title="Refund secret-token-123",
            description=DESCRIPTION,
            predicted_category="REFUND",
            prediction_score=0.5,
            prediction_model_version=VERSION,
        )

    assert check.status is PredictionCheckStatus.CHECK_FAILED
    assert check.failure == CHECK_FAILURE_INFERENCE_FAILED
    assert check.error_type == "RuntimeError"
    assert check.category is None and check.score is None
    # check_prediction never logs; the exception message is not kept.
    assert caplog.records == []
    assert "secret-token-123" not in repr(check)


@pytest.mark.parametrize(
    ("title", "description"),
    [("", "   "), ("Refund", "bad\x00text"), (None, None)],
)
def test_unusable_current_text_is_check_failed(
    model: CategoryModel,
    title: object,
    description: object,
) -> None:
    stored = _stored(model)
    stored.update(title=title, description=description)

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.CHECK_FAILED
    assert check.failure == CHECK_FAILURE_INVALID_INPUT


@pytest.mark.parametrize(
    "change",
    [
        {"predicted_category": None},
        {"predicted_category": ""},
        {"prediction_score": None},
        {"prediction_score": math.nan},
        {"prediction_score": math.inf},
        {"prediction_score": True},
        {"prediction_score": "0.9"},
    ],
)
def test_unusable_stored_prediction_is_check_failed(model: CategoryModel, change: dict) -> None:
    stored = _stored(model)
    stored.update(change)

    check = model.check_prediction(**stored)

    assert check.status is PredictionCheckStatus.CHECK_FAILED
    assert check.failure == CHECK_FAILURE_INVALID_STORED_PREDICTION


def test_checking_never_logs_ticket_text(model: CategoryModel, caplog: pytest.LogCaptureFixture) -> None:
    stored = _stored(model, "Refund secret-token-123", "where is my refund secret-token-123")
    caplog.clear()

    with caplog.at_level(logging.DEBUG):
        for change in (
            {},
            {"predicted_category": "ACCOUNT"},
            {"prediction_model_version": None},
            {"prediction_model_version": "other"},
            {"description": ""},
        ):
            model.check_prediction(**{**stored, **change})

    assert caplog.records == []


# ---------------------------------------------------------------------------
# explain() keeps its Phase 13C behaviour on top of check_prediction()
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({}, None),
        ({"predicted_category": "ACCOUNT"}, ExplanationReason.PREDICTION_MISMATCH),
        ({"prediction_model_version": None}, ExplanationReason.PREDICTION_MISMATCH),
        ({"prediction_model_version": "older-model-0"}, ExplanationReason.PREDICTION_MISMATCH),
        ({"prediction_score": "shift"}, ExplanationReason.PREDICTION_MISMATCH),
        ({"prediction_score": None}, ExplanationReason.PREDICTION_MISMATCH),
        ({"description": "   ", "title": ""}, ExplanationReason.INVALID_INPUT),
        ({"predicted_category": None}, ExplanationReason.NO_PREDICTION),
    ],
)
def test_explain_reasons_follow_the_check(model: CategoryModel, change: dict, reason) -> None:
    stored = _stored(model)

    if change.get("prediction_score") == "shift":
        change = {"prediction_score": stored["prediction_score"] + 10 * PREDICTION_MATCH_TOLERANCE}

    outcome = model.explain(**{**stored, **change})

    assert outcome.reason is reason
    assert (outcome.explanation is None) == (reason is not None)


def test_explain_uses_the_recomputed_prediction(model: CategoryModel) -> None:
    stored = _stored(model)

    check = model.check_prediction(**stored)
    outcome = model.explain(**stored)

    assert outcome.explanation.top_category == check.category
    assert outcome.explanation.top_score == check.score
    assert outcome.input_truncated is check.model_input.truncated


def test_explain_still_logs_inference_failures(
    model: CategoryModel,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored = _stored(model)

    def failing(model, text):
        raise RuntimeError("secret-token-123")

    monkeypatch.setattr(predictor, "_top_prediction", failing)
    caplog.clear()

    with caplog.at_level(logging.WARNING):
        outcome = model.explain(**stored)

    assert outcome.reason is ExplanationReason.EXPLANATION_FAILED
    assert [record.getMessage() for record in caplog.records] == [
        "AI category explanation failed (RuntimeError)."
    ]
    assert "secret-token-123" not in caplog.text


def test_explain_reports_unsupported_model_before_checking(
    tmp_path: Path,
    no_recomputation: list,
) -> None:
    # A stand-in object is verified (it predicts) but is not explainable:
    # Phase 13C reports unsupported_model before any stored-prediction check.
    model = _verified(tmp_path, FailingModel())
    no_recomputation.clear()

    outcome = model.explain(
        title=TITLE,
        description=DESCRIPTION,
        predicted_category="REFUND",
        prediction_score=0.5,
        prediction_model_version=None,
    )

    assert outcome.reason is ExplanationReason.UNSUPPORTED_MODEL
    assert no_recomputation == []


# ---------------------------------------------------------------------------
# Production model (skipped when the artifact is not provisioned)
# ---------------------------------------------------------------------------


def test_production_model_reproduces_its_own_predictions() -> None:
    model = CategoryModel()

    if not model.load().available:
        pytest.skip("The production model artifact is not provisioned here.")

    for title, description in (
        ("Refund not received", "I returned the shoes and want a refund for my order."),
        ("VPN not connecting", "My VPN times out from home."),
    ):
        stored = _stored(model, title, description)

        assert model.check_prediction(**stored).status is PredictionCheckStatus.MATCHED_CURRENT_MODEL
