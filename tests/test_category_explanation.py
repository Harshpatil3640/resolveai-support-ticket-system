"""Exact AI prediction explanations (Phase 13C): mathematics and guards.

The models are tiny scikit-learn pipelines trained inside the test on a
handful of fixture sentences (test data, not application training data),
with the production structure: ``char_wb`` TF-IDF and a multinomial
``LogisticRegression``. The tests check identities against the fitted
estimator's own ``decision_function`` and ``predict_proba``; none of them
measures or asserts model accuracy. The tests that use the production
artifact are skipped when it is not provisioned (as in CI).
"""

import copy
import hashlib
import json
import logging
import math
from pathlib import Path

import numpy as np
import pytest
import joblib
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline

from app.ml import explainer
from app.ml.explainer import (
    MAX_DISPLAY_TERMS,
    MAX_TERM_CHARACTERS,
    MAX_TERM_JSON_BYTES,
    ExplanationError,
    ExplanationReason,
    explain_text,
    is_explainable,
)
from app.ml.predictor import (
    MANIFEST_PATH,
    MAX_INFERENCE_CHARACTERS,
    MODEL_PATH,
    PREDICTION_MATCH_TOLERANCE,
    CategoryModel,
    build_inference_input,
    build_inference_text,
)


LABELS = ["ACCOUNT", "DELIVERY", "PAYMENT", "REFUND"]

# Test fixture sentences (not application training data).
TRAINING = [
    ("I cannot log in to my account", "ACCOUNT"),
    ("please delete my account profile", "ACCOUNT"),
    ("reset the password of my account", "ACCOUNT"),
    ("change my account email address", "ACCOUNT"),
    ("where is my parcel delivery", "DELIVERY"),
    ("the courier has not delivered my parcel", "DELIVERY"),
    ("delivery is late again", "DELIVERY"),
    ("track the delivery of my parcel", "DELIVERY"),
    ("my card payment was declined", "PAYMENT"),
    ("which payment methods do you accept", "PAYMENT"),
    ("the payment failed at checkout", "PAYMENT"),
    ("I was charged twice for one payment", "PAYMENT"),
    ("I want a refund for my order", "REFUND"),
    ("where is my refund", "REFUND"),
    ("refund policy for returned items", "REFUND"),
    ("my refund has not arrived yet", "REFUND"),
]

VERSION = "tiny-explain-1"

PROBES = [
    "I want a refund for my order",
    "My card payment was declined twice",
    "reset my account password please",
    "where is my parcel",
    "hello",
    "Refund REFUND refund!!",
]


def _pipeline(**tfidf) -> Pipeline:
    texts, labels = zip(*TRAINING)
    options = {"analyzer": "char_wb", "ngram_range": (3, 5), "sublinear_tf": True}
    options.update(tfidf)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(**options)),
            ("classifier", LogisticRegression(max_iter=1000, random_state=0)),
        ]
    ).fit(list(texts), list(labels))


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    return _pipeline()


def _verified(directory: Path, model_object, *, labels=LABELS, version=VERSION) -> CategoryModel:
    """A manifest-verified CategoryModel for ``model_object`` (loaded)."""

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
        "labels": list(labels),
    }
    manifest_path = directory / MANIFEST_PATH.name
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    model = CategoryModel(model_path=model_path, manifest_path=manifest_path)
    model.load()

    return model


@pytest.fixture
def model(tmp_path: Path, pipeline: Pipeline) -> CategoryModel:
    return _verified(tmp_path / "model", pipeline)


def _parts(pipeline: Pipeline):
    return pipeline.steps[0][1], pipeline.steps[1][1]


def _all_terms(pipeline: Pipeline, text: str) -> dict[str, float]:
    """Every grouped term (not only the displayed ones) for ``text``."""

    vectorizer, classifier = _parts(pipeline)
    row = vectorizer.transform([text]).tocsr()
    probabilities = pipeline.predict_proba([text])[0]
    order = sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i))
    k, j = order[0], order[1]
    contributions = row.data * (
        classifier.coef_[k, row.indices] - classifier.coef_[j, row.indices]
    )
    grouped = explainer._group_terms(vectorizer, text, row.indices, contributions)

    return {term: value for term, value, _ in grouped}


def _stored(model: CategoryModel, title: str, description: str) -> dict:
    """The fields a ticket would store for this text."""

    prediction = model.predict(title=title, description=description)

    return {
        "title": title,
        "description": description,
        "predicted_category": prediction.category,
        "prediction_score": prediction.score,
        "prediction_model_version": prediction.model_version,
    }


# ---------------------------------------------------------------------------
# A. Decision reconstruction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", PROBES)
def test_decision_scores_are_x_times_w_plus_b(pipeline: Pipeline, text: str) -> None:
    vectorizer, classifier = _parts(pipeline)
    x = vectorizer.transform([text]).toarray()

    manual = x @ classifier.coef_.T + classifier.intercept_

    np.testing.assert_allclose(manual, pipeline.decision_function([text]), rtol=0, atol=1e-12)


@pytest.mark.parametrize("text", PROBES)
def test_predict_proba_is_the_softmax_of_the_decision_scores(pipeline: Pipeline, text: str) -> None:
    z = pipeline.decision_function([text])[0]
    softmax = np.exp(z - z.max()) / np.exp(z - z.max()).sum()

    np.testing.assert_allclose(softmax, pipeline.predict_proba([text])[0], rtol=0, atol=1e-12)


def test_scores_are_not_one_vs_rest(pipeline: Pipeline) -> None:
    """Normalised sigmoids differ: the model really is multinomial."""

    z = pipeline.decision_function([PROBES[0]])[0]
    sigmoid = 1 / (1 + np.exp(-z))

    assert np.abs(sigmoid / sigmoid.sum() - pipeline.predict_proba([PROBES[0]])[0]).max() > 1e-3


# ---------------------------------------------------------------------------
# B. Pairwise contributions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", PROBES)
def test_margin_is_feature_evidence_plus_baseline(pipeline: Pipeline, text: str) -> None:
    explanation = explain_text(pipeline, text)
    z = pipeline.decision_function([text])[0]
    classes = list(pipeline.classes_)
    k = classes.index(explanation.top_category)
    j = classes.index(explanation.runner_up_category)

    assert explanation.margin == pytest.approx(z[k] - z[j], abs=1e-12)
    assert explanation.feature_evidence_total + explanation.baseline_term == pytest.approx(
        explanation.margin, abs=1e-12
    )
    assert explanation.baseline_term == pytest.approx(
        _parts(pipeline)[1].intercept_[k] - _parts(pipeline)[1].intercept_[j], abs=1e-15
    )


@pytest.mark.parametrize("text", PROBES)
def test_exp_margin_is_the_score_ratio(pipeline: Pipeline, text: str) -> None:
    explanation = explain_text(pipeline, text)

    assert math.exp(explanation.margin) == pytest.approx(
        explanation.top_score / explanation.runner_up_score, rel=1e-9
    )


@pytest.mark.parametrize("text", PROBES)
def test_top_and_runner_up_are_the_two_highest_scores(pipeline: Pipeline, text: str) -> None:
    explanation = explain_text(pipeline, text)
    probabilities = pipeline.predict_proba([text])[0]
    ranked = [pipeline.classes_[i] for i in np.argsort(-probabilities, kind="stable")]

    assert explanation.top_category == ranked[0] == pipeline.predict([text])[0]
    assert explanation.runner_up_category == ranked[1]
    assert explanation.top_score == probabilities.max()
    assert explanation.top_score >= explanation.runner_up_score


def test_pairwise_identity_holds_for_every_pair_of_classes(pipeline: Pipeline) -> None:
    """The decomposition is exact for any two classes, not only the top two."""

    vectorizer, classifier = _parts(pipeline)
    text = PROBES[0]
    row = vectorizer.transform([text]).tocsr()
    z = pipeline.decision_function([text])[0]
    p = pipeline.predict_proba([text])[0]

    for k in range(len(LABELS)):
        for j in range(len(LABELS)):
            features = row.data @ (
                classifier.coef_[k, row.indices] - classifier.coef_[j, row.indices]
            )
            baseline = classifier.intercept_[k] - classifier.intercept_[j]

            assert features + baseline == pytest.approx(z[k] - z[j], abs=1e-12)
            assert math.log(p[k] / p[j]) == pytest.approx(z[k] - z[j], abs=1e-9)


def test_supporting_and_opposing_totals_add_up_to_the_feature_evidence(pipeline: Pipeline) -> None:
    for text in PROBES:
        explanation = explain_text(pipeline, text)

        assert explanation.supporting_total + explanation.opposing_total == pytest.approx(
            explanation.feature_evidence_total, abs=1e-12
        )
        assert explanation.supporting_total >= 0 >= explanation.opposing_total


# ---------------------------------------------------------------------------
# C. Term grouping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", PROBES)
def test_term_totals_reconcile_with_feature_contributions(pipeline: Pipeline, text: str) -> None:
    explanation = explain_text(pipeline, text)

    assert math.fsum(_all_terms(pipeline, text).values()) == pytest.approx(
        explanation.feature_evidence_total, abs=1e-12
    )


def test_terms_are_the_lower_cased_tokens_of_the_text(pipeline: Pipeline) -> None:
    text = "Refund NOT received, order #A-12!"
    terms = _all_terms(pipeline, text)

    assert set(terms) <= {"refund", "not", "received,", "order", "#a-12!"}


def test_repeated_and_differently_cased_tokens_are_one_term(pipeline: Pipeline) -> None:
    text = "Refund REFUND refund payment"
    explanation = explain_text(pipeline, text)
    terms = {t.term: t for t in explanation.supporting_terms + explanation.opposing_terms}

    assert terms["refund"].occurrences == 3
    assert list(_all_terms(pipeline, text)).count("refund") == 1


def test_shared_ngrams_are_split_by_occurrence(pipeline: Pipeline) -> None:
    """Two identical tokens get the same share; the sum is the feature total."""

    vectorizer, classifier = _parts(pipeline)
    text = "refund refund"
    row = vectorizer.transform([text]).tocsr()
    p = pipeline.predict_proba([text])[0]
    order = sorted(range(len(p)), key=lambda i: (-p[i], i))
    contributions = row.data * (
        classifier.coef_[order[0], row.indices] - classifier.coef_[order[1], row.indices]
    )

    grouped = explainer._group_terms(vectorizer, text, row.indices, contributions)

    assert grouped == [("refund", pytest.approx(float(contributions.sum()), abs=1e-12), 2)]


def test_punctuation_stays_part_of_the_term(pipeline: Pipeline) -> None:
    terms = _all_terms(pipeline, "refund!! please")

    assert "refund!!" in terms
    assert "refund" not in terms


def test_very_short_tokens_are_terms_too(pipeline: Pipeline) -> None:
    text = "a I my refund"
    terms = _all_terms(pipeline, text)

    assert math.fsum(terms.values()) == pytest.approx(
        explain_text(pipeline, text).feature_evidence_total, abs=1e-12
    )
    assert set(terms) <= {"a", "i", "my", "refund"}


def test_signs_and_ordering_of_displayed_terms(pipeline: Pipeline) -> None:
    for text in PROBES:
        explanation = explain_text(pipeline, text)
        supporting = [t.contribution for t in explanation.supporting_terms]
        opposing = [t.contribution for t in explanation.opposing_terms]

        assert all(value > 0 for value in supporting)
        assert all(value < 0 for value in opposing)
        assert supporting == sorted(supporting, reverse=True)
        assert opposing == sorted(opposing)


def test_display_limit_keeps_the_full_totals(pipeline: Pipeline) -> None:
    text = " ".join(
        "refund returned items arrived policy where want order account card "
        "payment parcel courier password checkout charged declined".split()
    )
    explanation = explain_text(pipeline, text)
    terms = _all_terms(pipeline, text)
    positive = [value for value in terms.values() if value > 0]
    negative = [value for value in terms.values() if value < 0]

    assert len(explanation.supporting_terms) <= MAX_DISPLAY_TERMS
    assert len(explanation.opposing_terms) <= MAX_DISPLAY_TERMS
    assert explanation.supporting_term_count == len(positive)
    assert explanation.opposing_term_count == len(negative)
    assert max(len(positive), len(negative)) > MAX_DISPLAY_TERMS
    assert explanation.supporting_total == pytest.approx(math.fsum(positive), abs=1e-12)
    assert explanation.opposing_total == pytest.approx(math.fsum(negative), abs=1e-12)


def test_ties_are_ordered_by_term() -> None:
    terms = [("b", 1.0, 1), ("a", 1.0, 1), ("c", -1.0, 1), ("d", -1.0, 2), ("z", 0.0, 1)]

    supporting, supporting_total, supporting_count = explainer._select(terms, supporting=True)
    opposing, opposing_total, opposing_count = explainer._select(terms, supporting=False)

    assert [t.term for t in supporting] == ["a", "b"]
    assert [t.term for t in opposing] == ["c", "d"]
    assert (supporting_total, supporting_count, opposing_total, opposing_count) == (2.0, 2, -2.0, 2)


def test_explanations_are_deterministic(pipeline: Pipeline) -> None:
    assert explain_text(pipeline, PROBES[0]) == explain_text(pipeline, PROBES[0])


# ---------------------------------------------------------------------------
# D. Edge cases
# ---------------------------------------------------------------------------


def test_text_without_known_ngrams_is_explained_by_the_baseline_only(pipeline: Pipeline) -> None:
    text = "zzqx"
    vectorizer, classifier = _parts(pipeline)

    assert vectorizer.transform([text]).nnz == 0

    explanation = explain_text(pipeline, text)

    assert explanation.no_recognised_terms
    assert explanation.recognised_feature_count == 0
    assert explanation.supporting_terms == explanation.opposing_terms == ()
    assert explanation.feature_evidence_total == 0.0
    assert explanation.baseline_term == pytest.approx(explanation.margin, abs=1e-15)
    assert explanation.lead_mainly_from == "model_baseline"
    assert explanation.top_category == LABELS[int(np.argmax(classifier.intercept_))]


def test_lead_source_is_the_larger_part_of_the_margin(pipeline: Pipeline) -> None:
    for text in PROBES:
        explanation = explain_text(pipeline, text)
        expected = (
            "model_baseline"
            if explanation.baseline_term > explanation.feature_evidence_total
            else "ticket_terms"
        )

        assert explanation.lead_mainly_from == expected


@pytest.mark.parametrize(
    ("title", "description"),
    [("", ""), ("   ", "\n\t "), (None, None), ("ok", "with \x00 nul"), (5, "x")],
)
def test_unusable_text_is_invalid_input(model: CategoryModel, title, description) -> None:
    outcome = model.explain(
        title=title,
        description=description,
        predicted_category="REFUND",
        prediction_score=0.9,
        prediction_model_version=VERSION,
    )

    assert outcome.reason is ExplanationReason.INVALID_INPUT
    assert outcome.explanation is None


def test_long_description_is_explained_on_the_first_2000_characters(model: CategoryModel) -> None:
    description = ("my refund has not arrived yet " * 400)[:10_000]
    stored = _stored(model, "Refund", description)

    outcome = model.explain(**stored)

    assert outcome.reason is None
    assert outcome.input_truncated is True
    assert build_inference_input("Refund", description).truncated is True
    assert len(build_inference_text("Refund", description)) <= MAX_INFERENCE_CHARACTERS


def test_short_text_is_not_marked_truncated(model: CategoryModel) -> None:
    outcome = model.explain(**_stored(model, "Refund", "my refund has not arrived"))

    assert outcome.reason is None
    assert outcome.input_truncated is False


def test_partial_final_token_is_the_token_the_model_saw(pipeline: Pipeline) -> None:
    # The cut at 2,000 characters falls inside the last "refund".
    text = build_inference_text("x", "a " * 997 + "refundable")

    assert text.endswith(" refu")

    terms = _all_terms(pipeline, text)

    assert "refu" in terms
    assert "refundable" not in terms


def test_long_terms_are_shortened_for_display(pipeline: Pipeline) -> None:
    text = "refund" * 100
    explanation = explain_text(pipeline, text)
    (term,) = explanation.supporting_terms + explanation.opposing_terms

    assert term.truncated
    assert len(term.term) <= MAX_TERM_CHARACTERS
    assert term.term.endswith("…")
    assert term.term[:-1] == text[: len(term.term) - 1]


def test_display_terms_are_bounded_in_bytes() -> None:
    for raw in ["\U0001f600" * 60, '"' * 60, "\\" * 60, "<img src=x onerror=alert(1)>" * 3]:
        display, truncated = explainer._display_term(raw)

        assert truncated
        assert len(display) <= MAX_TERM_CHARACTERS
        assert len(json.dumps(display, ensure_ascii=False).encode("utf-8")) <= MAX_TERM_JSON_BYTES


def test_short_terms_are_unchanged_for_display() -> None:
    assert explainer._display_term("<b>refund</b>") == ("<b>refund</b>", False)


# ---------------------------------------------------------------------------
# E. Structural guard
# ---------------------------------------------------------------------------


def test_production_structure_is_explainable(pipeline: Pipeline, model: CategoryModel) -> None:
    assert is_explainable(pipeline, LABELS)
    assert model._explainable


class FixedScoreModel:
    """A picklable stand-in returning fixed probabilities."""

    classes_ = LABELS

    def predict_proba(self, texts):
        return [[0.1, 0.1, 0.1, 0.7] for _ in texts]


def _ovr() -> Pipeline:
    texts, labels = zip(*TRAINING)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", OneVsRestClassifier(LogisticRegression(max_iter=1000))),
        ]
    ).fit(list(texts), list(labels))


def _binary() -> Pipeline:
    texts, labels = zip(
        *[(text, label) for text, label in TRAINING if label in ("REFUND", "PAYMENT")]
    )

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    ).fit(list(texts), list(labels))


def _counts() -> Pipeline:
    texts, labels = zip(*TRAINING)

    return Pipeline(
        [
            ("counts", CountVectorizer(analyzer="char_wb", ngram_range=(3, 5))),
            ("classifier", LogisticRegression(max_iter=1000)),
        ]
    ).fit(list(texts), list(labels))


@pytest.mark.parametrize(
    ("build", "labels"),
    [
        (lambda: FixedScoreModel(), LABELS),
        (_ovr, LABELS),
        (_binary, ["PAYMENT", "REFUND"]),
        (_counts, LABELS),
        (lambda: _pipeline(analyzer="word"), LABELS),
        (lambda: _pipeline(analyzer="char"), LABELS),
        (lambda: _pipeline().steps[1][1], LABELS),
    ],
    ids=["stand-in", "one-vs-rest", "binary", "count-vectorizer", "word", "char", "bare-classifier"],
)
def test_unsupported_structures_are_rejected(build, labels) -> None:
    assert not is_explainable(build(), labels)


def test_wrong_labels_are_rejected(pipeline: Pipeline) -> None:
    assert not is_explainable(pipeline, ["ACCOUNT", "DELIVERY", "PAYMENT", "OTHER"])


def test_incorrect_coefficient_shape_is_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    broken.steps[1][1].coef_ = broken.steps[1][1].coef_[:, :-1]

    assert not is_explainable(broken, LABELS)


def test_incorrect_intercept_shape_is_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    broken.steps[1][1].intercept_ = broken.steps[1][1].intercept_[:-1]

    assert not is_explainable(broken, LABELS)


def test_non_finite_coefficients_are_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    broken.steps[1][1].coef_[0, 0] = np.nan

    assert not is_explainable(broken, LABELS)


def test_missing_feature_names_are_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    del broken.steps[0][1].vocabulary_

    assert not is_explainable(broken, LABELS)


def test_custom_preprocessor_is_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    broken.steps[0][1].preprocessor = str.upper

    assert not is_explainable(broken, LABELS)


def test_probabilities_that_are_not_the_softmax_are_rejected(pipeline: Pipeline) -> None:
    broken = copy.deepcopy(pipeline)
    broken.steps[1][1].predict_proba = lambda X: np.full((X.shape[0], len(LABELS)), 0.25)

    with pytest.raises(ExplanationError):
        explain_text(broken, PROBES[0])

    assert not is_explainable(broken, LABELS)


def test_unexplainable_verified_model_reports_unsupported_model(tmp_path: Path) -> None:
    model = _verified(tmp_path, FixedScoreModel())

    assert model.load().available

    outcome = model.explain(
        title="Refund",
        description="my refund",
        predicted_category="REFUND",
        prediction_score=0.7,
        prediction_model_version=VERSION,
    )

    assert outcome.reason is ExplanationReason.UNSUPPORTED_MODEL
    assert outcome.explanation is None


def test_model_broken_after_loading_reports_explanation_failed(
    model: CategoryModel,
    caplog: pytest.LogCaptureFixture,
) -> None:
    stored = _stored(model, "Refund secret-token-123", "my refund has not arrived")
    model._model.steps[1][1].coef_ = model._model.steps[1][1].coef_[:, :-1]

    with caplog.at_level(logging.DEBUG):
        outcome = model.explain(**stored)

    assert outcome.reason is ExplanationReason.EXPLANATION_FAILED
    assert outcome.explanation is None
    assert "secret-token-123" not in caplog.text
    assert "refund" not in caplog.text.lower()


# ---------------------------------------------------------------------------
# Stored prediction checks (stale-prediction protection)
# ---------------------------------------------------------------------------


def test_reproduced_prediction_is_explained(model: CategoryModel) -> None:
    stored = _stored(model, "Refund not received", "I want a refund for my order")

    outcome = model.explain(**stored)

    assert outcome.reason is None
    assert outcome.model_version == VERSION
    assert outcome.explanation.top_category == stored["predicted_category"]
    assert outcome.explanation.top_score == stored["prediction_score"]


def test_no_stored_prediction(model: CategoryModel) -> None:
    outcome = model.explain(
        title="Refund",
        description="my refund",
        predicted_category=None,
        prediction_score=None,
        prediction_model_version=None,
    )

    assert outcome.reason is ExplanationReason.NO_PREDICTION


def test_unavailable_model(tmp_path: Path) -> None:
    missing = CategoryModel(
        model_path=tmp_path / MODEL_PATH.name,
        manifest_path=tmp_path / MANIFEST_PATH.name,
    )

    outcome = missing.explain(
        title="Refund",
        description="my refund",
        predicted_category="REFUND",
        prediction_score=0.9,
        prediction_model_version=VERSION,
    )

    assert outcome.reason is ExplanationReason.MODEL_UNAVAILABLE
    assert outcome.model_version is None


@pytest.mark.parametrize(
    "change",
    [
        {"prediction_model_version": None},
        {"prediction_model_version": "another-model-2"},
        {"predicted_category": "ACCOUNT"},
        {"prediction_score": "shift"},
        {"prediction_score": None},
        {"prediction_score": float("nan")},
        {"description": "my card payment was declined"},
    ],
    ids=["legacy-null-version", "other-version", "category", "score", "no-score", "nan-score", "edited-text"],
)
def test_stored_prediction_that_is_not_reproduced_is_a_mismatch(model: CategoryModel, change) -> None:
    stored = _stored(model, "Refund not received", "I want a refund for my order")

    if change.get("prediction_score") == "shift":
        change = {"prediction_score": stored["prediction_score"] - 10 * PREDICTION_MATCH_TOLERANCE}

    stored.update(change)
    outcome = model.explain(**stored)

    assert outcome.reason is ExplanationReason.PREDICTION_MISMATCH
    assert outcome.explanation is None


def test_score_within_the_tolerance_still_matches(model: CategoryModel) -> None:
    stored = _stored(model, "Refund not received", "I want a refund for my order")
    stored["prediction_score"] -= PREDICTION_MATCH_TOLERANCE / 10

    assert model.explain(**stored).reason is None


# ---------------------------------------------------------------------------
# Production model (skipped when the artifact is not provisioned)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def production_model() -> CategoryModel:
    model = CategoryModel()

    if not model.load().available:
        pytest.skip("The production model artifact is not provisioned here.")

    return model


def test_production_model_is_explainable(production_model: CategoryModel) -> None:
    assert production_model._explainable


@pytest.mark.parametrize(
    ("title", "description"),
    [
        ("Refund not received", "I returned the shoes and want a refund for my order."),
        ("VPN not connecting", "My VPN times out from home."),
        ("Cancel", "how do I cancel my subscription"),
        ("zzqx", "qqzx"),
    ],
)
def test_production_explanations_reconcile(production_model: CategoryModel, title, description) -> None:
    """Identity checks only: says nothing about whether predictions are right."""

    text = build_inference_text(title, description)
    estimator = production_model._model
    explanation = explain_text(estimator, text)
    z = estimator.decision_function([text])[0]
    classes = list(estimator.classes_)
    k = classes.index(explanation.top_category)
    j = classes.index(explanation.runner_up_category)

    assert len(classes) == 11
    assert explanation.margin == pytest.approx(z[k] - z[j], abs=1e-12)
    assert explanation.feature_evidence_total + explanation.baseline_term == pytest.approx(
        explanation.margin, abs=1e-12
    )
    assert math.exp(explanation.margin) == pytest.approx(
        explanation.top_score / explanation.runner_up_score, rel=1e-9
    )
    assert math.fsum(_all_terms(estimator, text).values()) == pytest.approx(
        explanation.feature_evidence_total, abs=1e-12
    )
