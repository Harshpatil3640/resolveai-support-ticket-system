"""AI category model: verified loading, inference input and abstention.

Every model here is either a tiny scikit-learn pipeline trained inside the
test (on a handful of fixture sentences, which are test data, not training
data for the application) or a small stand-in class. Nothing here measures
or asserts the accuracy of the production model; the one test that uses
the production artifact is skipped when it is not provisioned (as in CI).
"""

import hashlib
import json
import logging
import threading
import time
from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from app.core.config import settings
from app.core.settings import Settings
from app.main import create_app
from app.ml import predictor
from app.ml.predictor import (
    MANIFEST_PATH,
    MAX_INFERENCE_CHARACTERS,
    MODEL_PATH,
    NO_CONFIDENT_SUGGESTION,
    NO_CONFIDENT_SUGGESTION_MESSAGE,
    PROJECT_ROOT,
    SUGGESTED,
    UNAVAILABLE,
    CategoryModel,
    UnavailableReason,
    build_inference_text,
    describe_suggestion,
)


TINY_LABELS = ["ACCOUNT", "PAYMENT", "REFUND"]

# Test fixture sentences for the tiny model (not application training data).
TINY_TRAINING = [
    ("I cannot log in to my account", "ACCOUNT"),
    ("please delete my account profile", "ACCOUNT"),
    ("reset the password of my account", "ACCOUNT"),
    ("change my account email address", "ACCOUNT"),
    ("my card payment was declined", "PAYMENT"),
    ("which payment methods do you accept", "PAYMENT"),
    ("the payment failed at checkout", "PAYMENT"),
    ("I was charged twice for one payment", "PAYMENT"),
    ("I want a refund for my order", "REFUND"),
    ("where is my refund", "REFUND"),
    ("refund policy for returned items", "REFUND"),
    ("my refund has not arrived yet", "REFUND"),
]

TINY_VERSION = "tiny-test-1"


def _tiny_pipeline() -> Pipeline:
    texts, labels = zip(*TINY_TRAINING)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    ).fit(list(texts), list(labels))


def _manifest(sha256: str, *, labels=TINY_LABELS, version=TINY_VERSION, **changes) -> dict:
    manifest = {
        "manifest_schema_version": 1,
        "model_version": version,
        "artifact": {"file": MODEL_PATH.name, "sha256": sha256},
        "labels": list(labels),
        "calibration": {"status": "uncalibrated"},
    }
    manifest.update(changes)

    return manifest


def _write(directory: Path, model_object, manifest_changes=None) -> CategoryModel:
    """Save ``model_object`` with a matching manifest; return a model for it."""

    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / MODEL_PATH.name
    joblib.dump(model_object, model_path)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    manifest = _manifest(sha, **(manifest_changes or {}))
    (directory / MANIFEST_PATH.name).write_text(json.dumps(manifest), encoding="utf-8")

    return CategoryModel(
        model_path=model_path,
        manifest_path=directory / MANIFEST_PATH.name,
    )


@pytest.fixture(scope="module")
def tiny_pipeline() -> Pipeline:
    return _tiny_pipeline()


@pytest.fixture
def tiny_model(tmp_path: Path, tiny_pipeline: Pipeline) -> CategoryModel:
    return _write(tmp_path / "model", tiny_pipeline)


class FixedScoreModel:
    """A picklable stand-in returning fixed probabilities."""

    def __init__(self, labels, probabilities):
        self.classes_ = list(labels)
        self.probabilities = list(probabilities)

    def predict_proba(self, texts):
        return [list(self.probabilities) for _ in texts]


class RaisingModel(FixedScoreModel):
    def predict_proba(self, texts):
        if texts == ["model integrity probe"]:
            return super().predict_proba(texts)

        raise RuntimeError("secret ticket text must never be logged")


# ---------------------------------------------------------------------------
# Verified loading
# ---------------------------------------------------------------------------


def test_correct_checksum_loads_the_model(tiny_model: CategoryModel) -> None:
    status = tiny_model.load()

    assert status.available is True
    assert status.model_version == TINY_VERSION
    assert status.labels == tuple(TINY_LABELS)
    assert status.unavailable_reason is None


def test_prediction_from_a_verified_model(tiny_model: CategoryModel) -> None:
    prediction = tiny_model.predict(
        title="Refund",
        description="I want a refund for my order",
    )

    assert prediction is not None
    assert prediction.category in TINY_LABELS
    assert 0.0 <= prediction.score <= 1.0
    assert prediction.model_version == TINY_VERSION


def test_checksum_mismatch_is_rejected_before_deserialising(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    manifest = json.loads(model.manifest_path.read_text(encoding="utf-8"))
    manifest["artifact"]["sha256"] = "0" * 64
    model.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    calls = []
    monkeypatch.setattr(predictor, "_deserialise", lambda data: calls.append(data))

    status = model.load()

    assert status.available is False
    assert status.unavailable_reason is UnavailableReason.CHECKSUM_MISMATCH
    assert calls == []  # the unverified bytes were never unpickled
    assert model.predict(title="Refund", description="refund please") is None


def test_tampered_artifact_is_rejected(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _write(tmp_path, tiny_pipeline)

    with model.model_path.open("ab") as file:
        file.write(b"\x00")

    calls = []
    monkeypatch.setattr(predictor, "_deserialise", lambda data: calls.append(data))

    assert model.load().unavailable_reason is UnavailableReason.CHECKSUM_MISMATCH
    assert calls == []


def test_missing_artifact_fails_gracefully(tmp_path: Path, tiny_pipeline: Pipeline) -> None:
    model = _write(tmp_path, tiny_pipeline)
    model.model_path.unlink()

    status = model.load()

    assert status.available is False
    assert status.unavailable_reason is UnavailableReason.ARTIFACT_MISSING
    assert status.model_version is None
    assert status.labels == ()
    assert model.predict(title="Refund", description="refund please") is None


def test_missing_manifest_fails_gracefully(tmp_path: Path, tiny_pipeline: Pipeline) -> None:
    model = _write(tmp_path, tiny_pipeline)
    model.manifest_path.unlink()

    assert model.load().unavailable_reason is UnavailableReason.MANIFEST_MISSING


@pytest.mark.parametrize(
    "manifest_text",
    [
        "not json",
        "[]",
        json.dumps(_manifest("a" * 64, manifest_schema_version=2)),
        json.dumps(_manifest("not-a-checksum")),
        json.dumps(_manifest("A" * 64)),
        json.dumps(_manifest("a" * 64, version="../../etc")),
        json.dumps(_manifest("a" * 64, version="")),
        json.dumps(_manifest("a" * 64, labels=[])),
        json.dumps(_manifest("a" * 64, labels=["PAYMENT", "PAYMENT"])),
        json.dumps(_manifest("a" * 64, labels=["payment"])),
        json.dumps(_manifest("a" * 64, artifact={"file": "other.joblib", "sha256": "a" * 64})),
        json.dumps(_manifest("a" * 64, artifact="x")),
    ],
    ids=[
        "not-json",
        "not-an-object",
        "schema-version",
        "bad-checksum",
        "uppercase-checksum",
        "path-like-version",
        "empty-version",
        "no-labels",
        "duplicate-labels",
        "lowercase-label",
        "other-artifact-file",
        "artifact-not-object",
    ],
)
def test_invalid_manifest_fails_gracefully(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    manifest_text: str,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    model.manifest_path.write_text(manifest_text, encoding="utf-8")

    assert model.load().unavailable_reason is UnavailableReason.MANIFEST_INVALID


@pytest.mark.parametrize(
    ("model_object", "manifest_changes"),
    [
        ({"not": "a model"}, None),
        (FixedScoreModel(["ACCOUNT", "PAYMENT"], [0.5, 0.5]), None),  # labels differ
        (FixedScoreModel(TINY_LABELS, [0.5, 0.5]), None),  # wrong probability count
        (FixedScoreModel(TINY_LABELS, [float("nan"), 0.0, 0.0]), None),
        (FixedScoreModel(TINY_LABELS, [1.5, 0.0, 0.0]), None),
    ],
    ids=["dict", "other-labels", "probability-count", "nan-score", "score-above-one"],
)
def test_invalid_model_object_is_rejected(
    tmp_path: Path,
    model_object,
    manifest_changes,
) -> None:
    model = _write(tmp_path, model_object, manifest_changes)

    status = model.load()

    assert status.available is False
    assert status.unavailable_reason is UnavailableReason.INVALID_MODEL


def test_undeserialisable_artifact_with_matching_checksum_fails_gracefully(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / MODEL_PATH.name
    model_path.write_bytes(b"this is not a joblib file")
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (tmp_path / MANIFEST_PATH.name).write_text(json.dumps(_manifest(sha)), encoding="utf-8")

    model = CategoryModel(model_path=model_path, manifest_path=tmp_path / MANIFEST_PATH.name)

    assert model.load().unavailable_reason is UnavailableReason.LOAD_FAILED


def test_oversized_artifact_is_refused_unread(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    monkeypatch.setattr(predictor, "MAX_MODEL_BYTES", 100)

    assert model.load().unavailable_reason is UnavailableReason.ARTIFACT_TOO_LARGE


def test_failure_logs_a_reason_code_only(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    manifest = json.loads(model.manifest_path.read_text(encoding="utf-8"))
    manifest["artifact"]["sha256"] = "f" * 64
    model.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    real_sha = hashlib.sha256(model.model_path.read_bytes()).hexdigest()

    with caplog.at_level(logging.INFO, logger="app.ml.predictor"):
        model.load()
        model.load()  # not retried, not logged again

    [record] = caplog.records

    assert record.levelno == logging.WARNING
    assert "checksum_mismatch" in record.getMessage()
    assert record.exc_info is None

    for secret in (str(tmp_path), tmp_path.name, MODEL_PATH.name, real_sha, "f" * 64):
        assert secret not in caplog.text


def test_failed_load_is_not_retried(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    model.model_path.rename(tmp_path / "elsewhere.joblib")

    assert model.load().unavailable_reason is UnavailableReason.ARTIFACT_MISSING

    # Provisioning the file later takes effect only after a restart.
    (tmp_path / "elsewhere.joblib").rename(model.model_path)

    assert model.load().unavailable_reason is UnavailableReason.ARTIFACT_MISSING


def test_application_uses_the_fixed_model_location() -> None:
    model = CategoryModel()

    assert model.model_path == PROJECT_ROOT / "models" / "ticket_category_classifier.joblib"
    assert model.manifest_path == (
        PROJECT_ROOT / "models" / "ticket_category_classifier.manifest.json"
    )
    # No setting can redirect the application to another file.
    assert not [name for name in Settings.__dataclass_fields__ if "model" in name or "path" in name]


def test_create_app_builds_its_model_from_the_fixed_location(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    built = []

    def record(**kwargs):
        built.append(kwargs)
        return object()

    monkeypatch.setattr("app.main.CategoryModel", record)

    create_app()

    assert built == [{}]  # no path or other argument is ever passed


def test_committed_manifest_is_valid_and_matches_the_model_path() -> None:
    manifest = predictor.parse_manifest(json.loads(MANIFEST_PATH.read_text(encoding="utf-8")))

    assert manifest.artifact_file == MODEL_PATH.name
    assert len(manifest.labels) == 11


def test_concurrent_first_requests_load_one_model_instance(
    tmp_path: Path,
    tiny_pipeline: Pipeline,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _write(tmp_path, tiny_pipeline)
    original = predictor._deserialise
    calls = []

    def slow_deserialise(data):
        calls.append(threading.get_ident())
        time.sleep(0.2)  # widen the race window
        return original(data)

    monkeypatch.setattr(predictor, "_deserialise", slow_deserialise)

    start = threading.Barrier(8)
    results = []

    def first_request():
        start.wait()
        results.append(model.predict(title="Refund", description="where is my refund"))

    threads = [threading.Thread(target=first_request) for _ in range(8)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    # One deserialisation, and every request was served by that instance.
    assert len(calls) == 1
    assert len(results) == 8
    assert all(result is not None for result in results)
    assert {result.model_version for result in results} == {TINY_VERSION}


# ---------------------------------------------------------------------------
# Inference input
# ---------------------------------------------------------------------------


def test_inference_text_uses_title_and_description() -> None:
    text = build_inference_text("Card declined", "My payment\n\n  failed.")

    assert text == "Card declined My payment failed."


def test_inference_text_is_normalised() -> None:
    # NFKC folds the full-width letters; whitespace runs become one space.
    assert build_inference_text("Ｒｅｆｕｎｄ", "\t x   y ") == "Refund x y"


def test_inference_text_is_capped_without_touching_the_input() -> None:
    description = "word " * 3_000
    original = str(description)

    text = build_inference_text("Title", description)

    assert len(text) <= MAX_INFERENCE_CHARACTERS
    assert text.startswith("Title word word")
    assert description == original


@pytest.mark.parametrize(
    ("title", "description"),
    [("", ""), ("   ", "\n\t"), (None, None)],
)
def test_empty_inference_text_is_rejected(title, description) -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        build_inference_text(title, description)


def test_nul_is_rejected_without_repeating_the_text() -> None:
    with pytest.raises(ValueError) as error:
        build_inference_text("secret\x00title", "body")

    assert "secret" not in str(error.value)


def test_non_text_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_inference_text(123, "body")


def test_model_receives_at_most_2000_characters(tiny_model: CategoryModel) -> None:
    tiny_model.load()
    seen = []
    real = tiny_model._model

    class Spy:
        classes_ = real.classes_

        def predict_proba(self, texts):
            seen.extend(texts)
            return real.predict_proba(texts)

    tiny_model._model = Spy()

    prediction = tiny_model.predict(title="Refund", description="refund " * 5_000)

    assert prediction is not None
    assert [len(text) <= MAX_INFERENCE_CHARACTERS for text in seen] == [True]
    assert seen[0].startswith("Refund refund")


@pytest.mark.parametrize(
    ("title", "description"),
    [("", ""), ("a\x00b", "c"), (None, None)],
)
def test_unusable_input_gives_no_prediction(tiny_model: CategoryModel, title, description) -> None:
    assert tiny_model.predict(title=title, description=description) is None


def test_failing_inference_returns_none_and_logs_no_text(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = _write(tmp_path, RaisingModel(TINY_LABELS, [0.2, 0.3, 0.5]))

    assert model.load().available is True

    with caplog.at_level(logging.INFO, logger="app.ml.predictor"):
        result = model.predict(title="Private title", description="private description")

    assert result is None
    assert "RuntimeError" in caplog.text
    assert "secret" not in caplog.text
    assert "Private" not in caplog.text
    assert "private" not in caplog.text


# ---------------------------------------------------------------------------
# Abstention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score", [0.70, 0.71, 0.99])
def test_score_at_or_above_threshold_is_a_suggestion(score: float) -> None:
    result = describe_suggestion(
        predicted_category="REFUND",
        score=score,
        model_version="v1",
        min_confidence=0.70,
    )

    assert result["status"] == SUGGESTED
    assert result["category"] == "REFUND"
    assert result["score"] == score
    assert result["model_version"] == "v1"


@pytest.mark.parametrize("score", [0.0, 0.31, 0.6999, None, float("nan")])
def test_score_below_threshold_abstains(score) -> None:
    result = describe_suggestion(
        predicted_category="REFUND",
        score=score,
        model_version="v1",
        min_confidence=0.70,
    )

    assert result["status"] == NO_CONFIDENT_SUGGESTION
    assert result["category"] is None  # abstention is never a category
    assert result["message"] == (
        "No confident AI suggestion — manual classification required."
    )


def test_no_prediction_is_unavailable() -> None:
    result = describe_suggestion(
        predicted_category=None,
        score=None,
        model_version=None,
        min_confidence=0.70,
    )

    assert result["status"] == UNAVAILABLE
    assert result["category"] is None
    assert result["score"] is None


def test_out_of_scope_text_with_flat_scores_abstains(tmp_path: Path) -> None:
    """A model with no matching label spreads its probability; that abstains."""

    model = _write(tmp_path, FixedScoreModel(TINY_LABELS, [0.34, 0.33, 0.33]))
    prediction = model.predict(
        title="VPN not connecting",
        description="The VPN client times out from home.",
    )

    assert prediction is not None
    result = describe_suggestion(
        predicted_category=prediction.category,
        score=prediction.score,
        model_version=prediction.model_version,
        min_confidence=settings.ai_category_min_confidence,
    )

    assert result["status"] == NO_CONFIDENT_SUGGESTION
    assert result["message"] == NO_CONFIDENT_SUGGESTION_MESSAGE


def test_default_threshold_is_the_analysed_value() -> None:
    report = json.loads(
        (PROJECT_ROOT / "reports" / "confidence_threshold_analysis.json").read_text(encoding="utf-8")
    )

    assert settings.ai_category_min_confidence == pytest.approx(0.70)
    assert report["selected_threshold"] == pytest.approx(0.70)


# ---------------------------------------------------------------------------
# Production artifact (only where it is provisioned; never in CI)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def production_model() -> CategoryModel:
    model = CategoryModel()

    if not model.load().available:
        pytest.skip("The production model artifact is not provisioned here.")

    return model


@pytest.mark.parametrize(
    ("title", "description"),
    [
        ("Login page error", "The login page shows error 500 after the latest deployment."),
        ("VPN not connecting", "My VPN client times out when I try to connect from home."),
        ("Printer offline", "The printer on the second floor is offline again."),
        ("Random text", "asdf qwerty zxcv lorem ipsum"),
    ],
)
def test_production_model_abstains_on_out_of_scope_probes(
    production_model: CategoryModel,
    title: str,
    description: str,
) -> None:
    """Behaviour check on hand-written probes, not an accuracy claim."""

    prediction = production_model.predict(title=title, description=description)

    assert prediction is not None
    assert prediction.score < settings.ai_category_min_confidence
