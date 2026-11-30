"""Exact explanations of AI category predictions (Phase 13C).

The production classifier is a ``TfidfVectorizer`` (``char_wb``) followed
by a multinomial ``LogisticRegression``. For a ticket text with TF-IDF
vector ``x`` the model's decision score for class ``c`` is::

    z_c = sum_f x_f * W[c, f] + b_c          (decision_function)
    p   = softmax(z)                         (predict_proba)

An explanation compares the top class ``k`` with the runner-up ``j``::

    margin                = z_k - z_j
    contribution_f        = x_f * (W[k, f] - W[j, f])
    feature_evidence_total = sum_f contribution_f
    baseline_term         = b_k - b_j
    margin                = feature_evidence_total + baseline_term
    exp(margin)           = p_k / p_j

Nothing is approximated: every identity is checked against the fitted
estimator's own ``decision_function`` and ``predict_proba`` for the
ticket, and an explanation that does not reconcile is never returned.

Terms
-----
``char_wb`` builds character n-grams inside whitespace-separated tokens
only, so every n-gram comes from a known token. A token's contribution is
the sum of its n-grams' contributions; an n-gram that occurs in several
tokens is shared between them by occurrence count. The term totals
therefore add up exactly to ``feature_evidence_total``. Terms are the
lower-cased tokens as the model sees them (punctuation included). They
are not phrases or concepts.

What an explanation is not
--------------------------
The TF-IDF vector is L2-normalised, so contributions are an additive
attribution *within this text*. They do not say what would happen if a
term were removed, and the uncalibrated score is not a probability that
the prediction is correct.

This module never loads a model: it only receives the already
manifest-verified estimator held by ``CategoryModel``. It never logs.
"""

import json
import math
from collections import Counter
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


METHOD = "linear-logit-margin-v1"

# Terms returned on each side; totals always cover every term.
MAX_DISPLAY_TERMS = 5

# A displayed term is at most this many characters and, JSON-encoded,
# this many UTF-8 bytes (keeps the response small for any text).
MAX_TERM_CHARACTERS = 50
MAX_TERM_JSON_BYTES = 56

TRUNCATION_MARK = "…"

# Absolute tolerance (scaled by the magnitude of the values compared) for
# every reconciliation check against the fitted estimator.
RECONCILIATION_TOLERANCE = 1e-9

# Fixed, non-user text for the structural self-check.
_PROBE_TEXT = "model integrity probe"


class ExplanationReason(StrEnum):
    """Why no explanation is returned. Fixed codes, safe to log and return."""

    MODEL_UNAVAILABLE = "model_unavailable"
    NO_PREDICTION = "no_prediction"
    PREDICTION_MISMATCH = "prediction_mismatch"
    INVALID_INPUT = "invalid_input"
    UNSUPPORTED_MODEL = "unsupported_model"
    EXPLANATION_FAILED = "explanation_failed"


class ExplanationError(ValueError):
    """The explanation did not reconcile with the model (never returned)."""


@dataclass(frozen=True)
class TermContribution:
    """One term of the ticket and its signed contribution to the margin.

    ``term`` is display text (at most ``MAX_TERM_CHARACTERS``);
    ``truncated`` says it was shortened. ``occurrences`` is how often the
    term appears in the model input.
    """

    term: str
    contribution: float
    occurrences: int
    truncated: bool


@dataclass(frozen=True)
class TextExplanation:
    """Why the model ranked ``top_category`` above ``runner_up_category``."""

    top_category: str
    top_score: float
    runner_up_category: str
    runner_up_score: float
    margin: float
    feature_evidence_total: float
    baseline_term: float
    recognised_feature_count: int
    supporting_terms: tuple[TermContribution, ...]
    opposing_terms: tuple[TermContribution, ...]
    supporting_total: float
    opposing_total: float
    supporting_term_count: int
    opposing_term_count: int

    @property
    def no_recognised_terms(self) -> bool:
        """No n-gram of the text is in the vocabulary: baseline only."""

        return self.recognised_feature_count == 0

    @property
    def lead_mainly_from(self) -> str:
        """Which part of the margin is larger: the terms or the baseline."""

        if self.no_recognised_terms or self.baseline_term > self.feature_evidence_total:
            return "model_baseline"

        return "ticket_terms"


# ---------------------------------------------------------------------------
# Structural guard
# ---------------------------------------------------------------------------


def _parts(model: Any) -> tuple[TfidfVectorizer, LogisticRegression]:
    """The vectoriser and classifier of the supported pipeline, or raise."""

    if type(model) is not Pipeline or len(model.steps) != 2:
        raise ExplanationError("Unsupported model structure.")

    vectorizer = model.steps[0][1]
    classifier = model.steps[1][1]

    if type(vectorizer) is not TfidfVectorizer or type(classifier) is not LogisticRegression:
        raise ExplanationError("Unsupported model structure.")

    return vectorizer, classifier


def is_explainable(model: Any, labels: tuple[str, ...] | list[str]) -> bool:
    """Whether ``model`` is the structure this module explains exactly.

    Accepted: a two-step ``Pipeline`` of ``TfidfVectorizer`` (``char_wb``,
    default preprocessing) and a multinomial ``LogisticRegression`` with
    at least three classes (the manifest's labels), one coefficient per
    class and vocabulary feature, one finite intercept per class, and
    ``predict_proba`` equal to the softmax of the reconstructed decision
    scores. Anything else (a different estimator, a binary or
    one-vs-rest classifier, missing feature names) is unsupported, so a
    future model can never be explained with the wrong formula.

    Never raises.
    """

    try:
        vectorizer, classifier = _parts(model)

        if vectorizer.analyzer != "char_wb":
            return False

        if vectorizer.preprocessor is not None:
            return False

        if getattr(classifier, "multi_class", "auto") not in ("auto", "multinomial", "deprecated"):
            return False

        classes = [str(label) for label in classifier.classes_]

        if len(classes) < 3 or len(set(classes)) != len(classes):
            return False

        if [str(label) for label in model.classes_] != classes:
            return False

        if sorted(classes) != sorted(labels):
            return False

        vocabulary = vectorizer.vocabulary_
        feature_names = vectorizer.get_feature_names_out()

        if not isinstance(vocabulary, dict) or len(feature_names) != len(vocabulary):
            return False

        coefficients = np.asarray(classifier.coef_)
        intercepts = np.asarray(classifier.intercept_)

        if coefficients.shape != (len(classes), len(vocabulary)):
            return False

        if intercepts.shape != (len(classes),):
            return False

        if not (np.isfinite(coefficients).all() and np.isfinite(intercepts).all()):
            return False

        # Softmax behaviour and exact reconstruction on a fixed probe.
        explain_text(model, _PROBE_TEXT)

    except Exception:
        return False

    return True


# ---------------------------------------------------------------------------
# Explanation
# ---------------------------------------------------------------------------


def _close(a: float, b: float, scale: float = 1.0) -> bool:
    return abs(a - b) <= RECONCILIATION_TOLERANCE * max(1.0, abs(scale))


def _display_term(term: str) -> tuple[str, bool]:
    """``term`` shortened to the display limits, and whether it was."""

    def fits(text: str) -> bool:
        return (
            len(text) <= MAX_TERM_CHARACTERS
            and len(json.dumps(text, ensure_ascii=False).encode("utf-8")) <= MAX_TERM_JSON_BYTES
        )

    if fits(term):
        return term, False

    cut = min(len(term), MAX_TERM_CHARACTERS - 1)

    while cut > 0 and not fits(term[:cut] + TRUNCATION_MARK):
        cut -= 1

    return term[:cut] + TRUNCATION_MARK, True


def _select(
    terms: list[tuple[str, float, int]],
    *,
    supporting: bool,
) -> tuple[tuple[TermContribution, ...], float, int]:
    """Top terms of one sign (deterministic), with the full total and count."""

    if supporting:
        chosen = sorted(
            (item for item in terms if item[1] > 0),
            key=lambda item: (-item[1], item[0]),
        )
    else:
        chosen = sorted(
            (item for item in terms if item[1] < 0),
            key=lambda item: (item[1], item[0]),
        )

    total = math.fsum(item[1] for item in chosen)
    shown = []

    for term, contribution, occurrences in chosen[:MAX_DISPLAY_TERMS]:
        display, truncated = _display_term(term)
        shown.append(
            TermContribution(
                term=display,
                contribution=contribution,
                occurrences=occurrences,
                truncated=truncated,
            )
        )

    return tuple(shown), total, len(chosen)


def explain_text(model: Any, text: str) -> TextExplanation:
    """The exact top-versus-runner-up explanation of ``model`` for ``text``.

    ``text`` must be the model input (``build_inference_text``). Raises
    ``ExplanationError`` if the model is not the supported structure or
    any identity fails to reconcile with the fitted estimator.
    """

    vectorizer, classifier = _parts(model)

    coefficients = np.asarray(classifier.coef_, dtype=np.float64)
    intercepts = np.asarray(classifier.intercept_, dtype=np.float64)
    classes = [str(label) for label in classifier.classes_]

    row = vectorizer.transform([text]).tocsr()
    indices = row.indices
    values = row.data

    # Decision scores, reconstructed: z = x . W^T + b.
    scores = coefficients[:, indices] @ values + intercepts

    model_scores = np.asarray(model.decision_function([text]), dtype=np.float64).ravel()
    probabilities = np.asarray(model.predict_proba([text]), dtype=np.float64).ravel()

    if scores.shape != model_scores.shape or probabilities.shape != scores.shape:
        raise ExplanationError("Score dimensions do not match the classes.")

    if not np.isfinite(scores).all() or not np.isfinite(probabilities).all():
        raise ExplanationError("Non-finite model scores.")

    scale = float(np.abs(model_scores).max())

    if not all(_close(a, b, scale) for a, b in zip(scores, model_scores)):
        raise ExplanationError("Decision scores do not reconcile.")

    # Multinomial: predict_proba is the softmax of the decision scores.
    shifted = np.exp(scores - scores.max())
    softmax = shifted / shifted.sum()

    if not np.allclose(softmax, probabilities, rtol=0.0, atol=RECONCILIATION_TOLERANCE):
        raise ExplanationError("Probabilities are not the softmax of the scores.")

    # Highest probability first; ties by class order (as _top_prediction).
    order = sorted(range(len(classes)), key=lambda index: (-probabilities[index], index))
    top, runner_up = order[0], order[1]

    margin = float(scores[top] - scores[runner_up])
    contributions = values * (coefficients[top, indices] - coefficients[runner_up, indices])
    feature_evidence_total = math.fsum(float(value) for value in contributions)
    baseline_term = float(intercepts[top] - intercepts[runner_up])

    if not _close(feature_evidence_total + baseline_term, margin, margin):
        raise ExplanationError("The margin does not reconcile.")

    if probabilities[runner_up] > 0.0:
        log_ratio = math.log(probabilities[top]) - math.log(probabilities[runner_up])

        if not _close(log_ratio, margin, margin):
            raise ExplanationError("exp(margin) is not the probability ratio.")

    terms = _group_terms(vectorizer, text, indices, contributions)
    term_total = math.fsum(item[1] for item in terms)
    absolute_total = math.fsum(abs(float(value)) for value in contributions)

    if not _close(term_total, feature_evidence_total, absolute_total):
        raise ExplanationError("Term totals do not reconcile.")

    supporting, supporting_total, supporting_count = _select(terms, supporting=True)
    opposing, opposing_total, opposing_count = _select(terms, supporting=False)

    return TextExplanation(
        top_category=classes[top],
        top_score=float(probabilities[top]),
        runner_up_category=classes[runner_up],
        runner_up_score=float(probabilities[runner_up]),
        margin=margin,
        feature_evidence_total=feature_evidence_total,
        baseline_term=baseline_term,
        recognised_feature_count=int(len(indices)),
        supporting_terms=supporting,
        opposing_terms=opposing,
        supporting_total=supporting_total,
        opposing_total=opposing_total,
        supporting_term_count=supporting_count,
        opposing_term_count=opposing_count,
    )


def _group_terms(
    vectorizer: TfidfVectorizer,
    text: str,
    indices: np.ndarray,
    contributions: np.ndarray,
) -> list[tuple[str, float, int]]:
    """Feature contributions grouped into the text's terms.

    Returns ``(term, contribution, occurrences)`` per distinct term, in
    order of first appearance. Raises ``ExplanationError`` if the
    per-token n-grams do not reproduce the vectoriser's own n-grams.
    """

    vocabulary = vectorizer.vocabulary_
    analyzer = vectorizer.build_analyzer()
    preprocess = vectorizer.build_preprocessor()

    by_feature = {int(index): float(value) for index, value in zip(indices, contributions)}

    # char_wb: n-grams never cross whitespace, so each token's n-grams
    # are exactly what the analyser produces for that token alone.
    tokens = text.split()
    token_counts = [
        Counter(vocabulary[gram] for gram in analyzer(token) if gram in vocabulary)
        for token in tokens
    ]

    occurrences: Counter[int] = Counter()

    for counts in token_counts:
        occurrences.update(counts)

    document_counts = Counter(vocabulary[gram] for gram in analyzer(text) if gram in vocabulary)

    if occurrences != document_counts or set(occurrences) != set(by_feature):
        raise ExplanationError("Token n-grams do not match the vectoriser.")

    grouped: dict[str, list[float | int]] = {}

    for token, counts in zip(tokens, token_counts):
        term = preprocess(token)
        share = math.fsum(
            by_feature[feature] * count / occurrences[feature]
            for feature, count in counts.items()
        )
        entry = grouped.setdefault(term, [0.0, 0])
        entry[0] += share
        entry[1] += 1

    return [(term, float(value), int(count)) for term, (value, count) in grouped.items()]
