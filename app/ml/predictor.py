"""AI ticket category prediction: verified model loading and inference.

The classifier is advisory. It suggests one of the labels it was trained
on (the 11 Bitext categories); staff decide the final category, and the
suggestion is shown to staff only.

Model integrity
---------------
The model artifact is a joblib (pickle) file, and loading a pickle can
run arbitrary code, so it is never loaded unless it is the exact file the
committed manifest describes:

1. The paths are fixed by the application (``MODEL_PATH`` and
   ``MANIFEST_PATH``); no setting, request or upload can change them.
2. The manifest is read and validated (version, SHA-256, labels).
3. The artifact is read into memory once (bounded by ``MAX_MODEL_BYTES``)
   and its SHA-256 compared with the manifest's, in constant time.
4. Only those verified bytes are deserialised, so the file cannot be
   swapped between the check and the load.
5. The loaded object must expose ``predict_proba`` and exactly the
   manifest's labels, and must score a fixed probe sensibly.

Any failure leaves the model *unavailable*: the application still starts,
tickets are still created (without a prediction), and the status reports
a fixed reason code. Log messages name the reason only: never a file
path, a checksum, an exception message or ticket text.

Loading happens once per ``CategoryModel`` (at application start-up, or
on first use), under a lock, so concurrent first requests share one load
and one model instance. A failed load is not retried; restart the
application after provisioning the artifact (see README).

Scores
------
The score is the highest class probability of an uncalibrated
``LogisticRegression``. It ranks predictions but is NOT a probability that
the suggestion is correct. Whether a score is high enough to be shown as a
suggestion is decided by ``describe_suggestion`` and the
``AI_CATEGORY_MIN_CONFIDENCE`` setting.
"""

import hashlib
import hmac
import io
import json
import logging
import math
import re
import threading
import unicodedata
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import joblib

from app.ml.explainer import (
    ExplanationReason,
    TextExplanation,
    explain_text,
    is_explainable,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Fixed locations and limits
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "ticket_category_classifier.joblib"
MANIFEST_PATH = MODEL_DIR / "ticket_category_classifier.manifest.json"

# Larger files are refused before they are read (the current artifact is
# about 1 MB).
MAX_MODEL_BYTES = 64 * 1024 * 1024
MAX_MANIFEST_BYTES = 64 * 1024

# Characters of normalised title + description given to the model. The
# stored ticket is never shortened; only the inference input is.
MAX_INFERENCE_CHARACTERS = 2_000

MODEL_VERSION_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
LABEL_PATTERN = re.compile(r"^[A-Z][A-Z0-9_]{0,49}$")
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

MANIFEST_SCHEMA_VERSION = 1

# Fixed, non-user text used to check that a loaded model really works.
_PROBE_TEXT = "model integrity probe"

_WHITESPACE = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------


class UnavailableReason(StrEnum):
    """Why the model is unavailable. Fixed codes, safe to log and return."""

    NOT_LOADED = "not_loaded"
    MANIFEST_MISSING = "manifest_missing"
    MANIFEST_INVALID = "manifest_invalid"
    ARTIFACT_MISSING = "artifact_missing"
    ARTIFACT_TOO_LARGE = "artifact_too_large"
    CHECKSUM_MISMATCH = "checksum_mismatch"
    LOAD_FAILED = "load_failed"
    INVALID_MODEL = "invalid_model"


@dataclass(frozen=True)
class ModelStatus:
    """Whether the model can be used. Contains no path or checksum."""

    available: bool
    model_version: str | None
    labels: tuple[str, ...]
    unavailable_reason: UnavailableReason | None


@dataclass(frozen=True)
class CategoryPrediction:
    """The model's raw output for one ticket.

    ``category`` is the top label and ``score`` its uncalibrated class
    probability; neither says the suggestion is correct.
    """

    category: str
    score: float
    model_version: str


# A recomputed score may differ from the stored one by at most this much
# for the stored prediction to still be the model's prediction.
PREDICTION_MATCH_TOLERANCE = 1e-9


@dataclass(frozen=True)
class ExplanationOutcome:
    """The explanation of a stored prediction, or why there is none.

    ``explanation`` is set exactly when ``reason`` is None.
    ``input_truncated`` says the model input was the first
    ``MAX_INFERENCE_CHARACTERS`` characters of the ticket text.
    """

    reason: ExplanationReason | None
    explanation: TextExplanation | None = None
    model_version: str | None = None
    input_truncated: bool = False


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


class ManifestError(ValueError):
    """The manifest is missing a field or has an invalid value."""


@dataclass(frozen=True)
class ModelManifest:
    model_version: str
    artifact_file: str
    sha256: str
    labels: tuple[str, ...]


def parse_manifest(data: object) -> ModelManifest:
    """Validate the fields the loader relies on.

    The other manifest fields (training data, library version, feature
    configuration, benchmark references, calibration status) are
    documentation for people and are not interpreted here.
    """

    if not isinstance(data, dict):
        raise ManifestError("The manifest must be a JSON object.")

    if data.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ManifestError("Unsupported manifest schema version.")

    version = data.get("model_version")
    artifact = data.get("artifact", {})
    labels = data.get("labels")

    if not isinstance(version, str) or not MODEL_VERSION_PATTERN.fullmatch(version):
        raise ManifestError("Invalid model_version.")

    if not isinstance(artifact, dict):
        raise ManifestError("Invalid artifact section.")

    file_name = artifact.get("file")
    sha256 = artifact.get("sha256")

    if not isinstance(file_name, str) or not file_name:
        raise ManifestError("Invalid artifact file name.")

    if not isinstance(sha256, str) or not SHA256_PATTERN.fullmatch(sha256):
        raise ManifestError("Invalid artifact sha256.")

    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(label, str) and LABEL_PATTERN.fullmatch(label) for label in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ManifestError("Invalid labels.")

    return ModelManifest(
        model_version=version,
        artifact_file=file_name,
        sha256=sha256,
        labels=tuple(labels),
    )


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Inference input
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InferenceInput:
    """The model input for a ticket and whether it was shortened."""

    text: str
    truncated: bool


def build_inference_text(title: object, description: object) -> str:
    """The model input for a ticket: title and description, normalised.

    Unicode NFKC normalisation, whitespace runs collapsed to one space,
    then at most ``MAX_INFERENCE_CHARACTERS`` characters. Only this copy
    is changed; the stored ticket keeps its text exactly.

    Raises:
        ValueError: a value is not text, contains NUL, or nothing is left
            after normalisation. The message never repeats the text.
    """

    return build_inference_input(title, description).text


def build_inference_input(title: object, description: object) -> InferenceInput:
    """``build_inference_text`` plus whether the text was cut to the limit."""

    parts = []

    for value in (title, description):
        if value is None:
            continue

        if not isinstance(value, str):
            raise ValueError("Ticket text must be a string.")

        if "\x00" in value:
            raise ValueError("Ticket text must not contain NUL characters.")

        parts.append(value)

    text = unicodedata.normalize("NFKC", " ".join(parts))
    text = _WHITESPACE.sub(" ", text).strip()

    if not text:
        raise ValueError("Ticket text cannot be empty.")

    return InferenceInput(
        text=text[:MAX_INFERENCE_CHARACTERS].rstrip(),
        truncated=len(text) > MAX_INFERENCE_CHARACTERS,
    )


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


class _ModelRejected(Exception):
    def __init__(self, reason: UnavailableReason) -> None:
        super().__init__(reason.value)
        self.reason = reason


def _deserialise(data: bytes) -> Any:
    """Deserialise verified artifact bytes (separate so tests can count)."""

    return joblib.load(io.BytesIO(data))


def _read_bounded(path: Path, limit: int, too_large: UnavailableReason) -> bytes:
    with path.open("rb") as file:
        data = file.read(limit + 1)

    if len(data) > limit:
        raise _ModelRejected(too_large)

    return data


class CategoryModel:
    """One verified, lazily loaded category model.

    ``model_path`` and ``manifest_path`` exist so tests can point at a
    temporary model; the application always uses the fixed defaults.
    """

    def __init__(
        self,
        *,
        model_path: Path = MODEL_PATH,
        manifest_path: Path = MANIFEST_PATH,
    ) -> None:
        self.model_path = model_path
        self.manifest_path = manifest_path
        self._lock = threading.Lock()
        self._attempted = False
        self._model: Any = None
        self._manifest: ModelManifest | None = None
        self._reason: UnavailableReason | None = UnavailableReason.NOT_LOADED
        # Whether the verified model has the structure the explainer
        # supports (decided once, at load; never blocks predictions).
        self._explainable = False

    # -- loading -----------------------------------------------------------

    def load(self) -> ModelStatus:
        """Load and verify the model once; later calls return the status.

        Never raises: every failure becomes an unavailable status and one
        warning with a fixed reason code.
        """

        if self._attempted:
            return self.status()

        with self._lock:
            if not self._attempted:
                try:
                    self._manifest, self._model = self._load_verified()
                    self._explainable = is_explainable(self._model, self._manifest.labels)
                    self._reason = None
                    logger.info(
                        "AI category model loaded (version %s).",
                        self._manifest.model_version,
                    )
                except _ModelRejected as rejection:
                    self._reason = rejection.reason
                    logger.warning(
                        "AI category model unavailable (%s). Tickets are "
                        "created without AI suggestions.",
                        rejection.reason.value,
                    )
                finally:
                    self._attempted = True

        return self.status()

    def _load_verified(self) -> tuple[ModelManifest, Any]:
        try:
            raw_manifest = _read_bounded(
                self.manifest_path,
                MAX_MANIFEST_BYTES,
                UnavailableReason.MANIFEST_INVALID,
            )
        except FileNotFoundError:
            raise _ModelRejected(UnavailableReason.MANIFEST_MISSING) from None
        except OSError:
            raise _ModelRejected(UnavailableReason.MANIFEST_INVALID) from None

        try:
            manifest = parse_manifest(json.loads(raw_manifest.decode("utf-8")))
        except (UnicodeDecodeError, ValueError):
            raise _ModelRejected(UnavailableReason.MANIFEST_INVALID) from None

        if manifest.artifact_file != self.model_path.name:
            raise _ModelRejected(UnavailableReason.MANIFEST_INVALID)

        try:
            data = _read_bounded(
                self.model_path,
                MAX_MODEL_BYTES,
                UnavailableReason.ARTIFACT_TOO_LARGE,
            )
        except FileNotFoundError:
            raise _ModelRejected(UnavailableReason.ARTIFACT_MISSING) from None
        except OSError:
            raise _ModelRejected(UnavailableReason.LOAD_FAILED) from None

        # Verified BEFORE deserialising; never load unverified bytes.
        if not hmac.compare_digest(sha256_hex(data), manifest.sha256):
            raise _ModelRejected(UnavailableReason.CHECKSUM_MISMATCH)

        try:
            model = _deserialise(data)
        except Exception:
            raise _ModelRejected(UnavailableReason.LOAD_FAILED) from None

        _check_model(model, manifest)

        return manifest, model

    # -- status and prediction --------------------------------------------

    def status(self) -> ModelStatus:
        manifest = self._manifest if self._reason is None else None

        return ModelStatus(
            available=self._reason is None,
            model_version=manifest.model_version if manifest else None,
            labels=manifest.labels if manifest else (),
            unavailable_reason=self._reason,
        )

    def predict(self, *, title: object, description: object) -> CategoryPrediction | None:
        """The raw top category and score, or None if none can be made.

        Never raises: an unavailable model, unusable input or a failing
        model all return None, so ticket creation is never blocked.
        Nothing about the text is logged.
        """

        if not self.load().available or self._manifest is None:
            return None

        try:
            text = build_inference_text(title, description)
        except ValueError:
            return None

        try:
            category, score = _top_prediction(self._model, text)
        except Exception as error:
            logger.warning(
                "AI category prediction failed (%s).",
                type(error).__name__,
            )
            return None

        return CategoryPrediction(
            category=category,
            score=score,
            model_version=self._manifest.model_version,
        )

    def explain(
        self,
        *,
        title: object,
        description: object,
        predicted_category: str | None,
        prediction_score: float | None,
        prediction_model_version: str | None,
    ) -> ExplanationOutcome:
        """Explain a ticket's *stored* prediction, or say why not.

        The prediction is recomputed from the ticket's current text with
        the verified model, exactly as at ticket creation. It is explained
        only if it is still the stored prediction (same model version,
        category, and score within ``PREDICTION_MATCH_TOLERANCE``);
        otherwise ``prediction_mismatch`` (the text was edited, or the
        prediction came from another or an unrecorded model version), and
        no contribution is returned. Nothing is written anywhere.

        Never raises. Nothing about the text is logged.
        """

        if not predicted_category:
            return ExplanationOutcome(ExplanationReason.NO_PREDICTION)

        if not self.load().available or self._manifest is None:
            return ExplanationOutcome(ExplanationReason.MODEL_UNAVAILABLE)

        version = self._manifest.model_version

        if not self._explainable:
            return ExplanationOutcome(ExplanationReason.UNSUPPORTED_MODEL, model_version=version)

        if (
            prediction_model_version is None
            or prediction_model_version != version
            or prediction_score is None
            or not math.isfinite(prediction_score)
        ):
            return ExplanationOutcome(ExplanationReason.PREDICTION_MISMATCH, model_version=version)

        try:
            model_input = build_inference_input(title, description)
        except ValueError:
            return ExplanationOutcome(ExplanationReason.INVALID_INPUT, model_version=version)

        try:
            category, score = _top_prediction(self._model, model_input.text)
        except Exception as error:
            logger.warning("AI category explanation failed (%s).", type(error).__name__)
            return ExplanationOutcome(ExplanationReason.EXPLANATION_FAILED, model_version=version)

        if (
            category != predicted_category
            or abs(score - prediction_score) > PREDICTION_MATCH_TOLERANCE
        ):
            return ExplanationOutcome(ExplanationReason.PREDICTION_MISMATCH, model_version=version)

        try:
            explanation = explain_text(self._model, model_input.text)
        except Exception as error:
            logger.warning("AI category explanation failed (%s).", type(error).__name__)
            return ExplanationOutcome(ExplanationReason.EXPLANATION_FAILED, model_version=version)

        # The explanation must be of this very prediction.
        if explanation.top_category != category or explanation.top_score != score:
            logger.warning("AI category explanation failed (inconsistent).")
            return ExplanationOutcome(ExplanationReason.EXPLANATION_FAILED, model_version=version)

        return ExplanationOutcome(
            reason=None,
            explanation=explanation,
            model_version=version,
            input_truncated=model_input.truncated,
        )


def _top_prediction(model: Any, text: str) -> tuple[str, float]:
    probabilities = model.predict_proba([text])[0]
    classes = list(model.classes_)

    if len(probabilities) != len(classes):
        raise ValueError("Probability count does not match the labels.")

    best = max(range(len(classes)), key=lambda index: probabilities[index])
    score = float(probabilities[best])

    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise ValueError("The model returned an invalid score.")

    return str(classes[best]), score


def _check_model(model: Any, manifest: ModelManifest) -> None:
    """Reject an object that is not a working model for these labels."""

    try:
        if not callable(getattr(model, "predict_proba", None)):
            raise _ModelRejected(UnavailableReason.INVALID_MODEL)

        classes = [str(label) for label in model.classes_]

        if sorted(classes) != sorted(manifest.labels):
            raise _ModelRejected(UnavailableReason.INVALID_MODEL)

        _top_prediction(model, _PROBE_TEXT)

    except _ModelRejected:
        raise
    except Exception:
        raise _ModelRejected(UnavailableReason.INVALID_MODEL) from None


# ---------------------------------------------------------------------------
# Suggestions (what staff are shown)
# ---------------------------------------------------------------------------

SUGGESTED = "suggested"
NO_CONFIDENT_SUGGESTION = "no_confident_suggestion"
UNAVAILABLE = "unavailable"

SUGGESTED_MESSAGE = "AI suggestion. Staff confirm the final category."
NO_CONFIDENT_SUGGESTION_MESSAGE = (
    "No confident AI suggestion — manual classification required."
)
UNAVAILABLE_MESSAGE = (
    "No AI prediction is available for this ticket — manual "
    "classification required."
)


def describe_suggestion(
    *,
    predicted_category: str | None,
    score: float | None,
    model_version: str | None,
    min_confidence: float,
) -> dict[str, object]:
    """The staff-facing suggestion state for a stored raw prediction.

    ``suggested`` only when a category and a score exist and the score is
    at least ``min_confidence``; then ``category`` is the suggestion.
    Otherwise ``no_confident_suggestion`` (a score exists but is too low)
    or ``unavailable`` (nothing was predicted), and ``category`` is None:
    abstention is never represented as a category.
    """

    if not predicted_category:
        return {
            "status": UNAVAILABLE,
            "category": None,
            "score": None,
            "min_confidence": min_confidence,
            "model_version": model_version,
            "message": UNAVAILABLE_MESSAGE,
        }

    confident = score is not None and math.isfinite(score) and score >= min_confidence

    return {
        "status": SUGGESTED if confident else NO_CONFIDENT_SUGGESTION,
        "category": predicted_category if confident else None,
        "score": score,
        "min_confidence": min_confidence,
        "model_version": model_version,
        "message": SUGGESTED_MESSAGE if confident else NO_CONFIDENT_SUGGESTION_MESSAGE,
    }
