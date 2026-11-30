"""Write the manifest that authorises the local category model artifact.

The application loads ``models/ticket_category_classifier.joblib`` only
if its SHA-256 matches ``models/ticket_category_classifier.manifest.json``
(see ``app/ml/predictor.py``). The artifact is not committed; the
manifest is. After regenerating the model (``python -m ml.prepare_dataset``
then ``python -m ml.evaluate_final_model``) the new file has a new
checksum, so run this script with a NEW version and commit the updated
manifest through a reviewed pull request:

    python -m ml.write_model_manifest --version bitext-char-lr-YYYY.MM.DD

Run it only on an artifact you produced yourself from the documented
pipeline: writing a manifest is what authorises the application to
deserialise (unpickle) that file. The script never loads the artifact.
"""

import argparse
import hashlib
import json
import re
from pathlib import Path

import sklearn

from app.ml.predictor import (
    MANIFEST_PATH,
    MANIFEST_SCHEMA_VERSION,
    MODEL_PATH,
    MODEL_VERSION_PATTERN,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FINAL_METRICS_PATH = PROJECT_ROOT / "reports" / "final_test_metrics.json"
THRESHOLD_REPORT = "reports/confidence_threshold_analysis.json"

TRAINING_DATASET = {
    "identifier": (
        "bitext/Bitext-customer-support-llm-chatbot-training-dataset "
        "(Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv)"
    ),
    "source": (
        "https://huggingface.co/datasets/bitext/"
        "Bitext-customer-support-llm-chatbot-training-dataset"
    ),
    "licence": "CDLA-Sharing-1.0",
    "nature": (
        "Synthetic, templated e-commerce customer-support utterances; not "
        "ResolveAI tickets."
    ),
    "input_column": "instruction",
    "target_column": "category",
    "preparation": (
        "ml/prepare_dataset.py: exact deduplication, group-aware "
        "stratified 64/16/20 train/validation/test split"
    ),
    "training_split": "train + validation (ml/evaluate_final_model.py)",
}

FEATURES = {
    "pipeline": ["TfidfVectorizer", "LogisticRegression"],
    "vectorizer": {
        "analyzer": "char_wb",
        "ngram_range": [3, 5],
        "min_df": 2,
        "max_df": 0.95,
        "sublinear_tf": True,
    },
    "classifier": {
        "algorithm": "LogisticRegression",
        "max_iter": 1000,
        "random_state": 42,
    },
    "inference_input": (
        "NFKC-normalised ticket title + description, whitespace collapsed, "
        "first 2000 characters"
    ),
}


def artifact_sklearn_version(data: bytes) -> str:
    """The scikit-learn version recorded in the pickle, read as bytes.

    Every scikit-learn estimator pickles a ``_sklearn_version`` string;
    it is read with a byte pattern, so nothing is unpickled.
    """

    versions = {
        match.group(1).decode("ascii")
        for match in re.finditer(
            rb"_sklearn_version\x94?\x8c[\x01-\x20]([0-9][0-9A-Za-z.+-]{0,31})",
            data,
        )
    }

    if len(versions) != 1:
        raise SystemExit("Could not read one scikit-learn version from the artifact.")

    return versions.pop()


def build_manifest(version: str) -> dict:
    if not MODEL_VERSION_PATTERN.fullmatch(version):
        raise SystemExit("The version may use letters, digits, '.', '_' and '-'.")

    data = MODEL_PATH.read_bytes()
    metrics = json.loads(FINAL_METRICS_PATH.read_text(encoding="utf-8"))
    trained_with = artifact_sklearn_version(data)

    if trained_with != sklearn.__version__:
        raise SystemExit(
            f"The artifact was written by scikit-learn {trained_with}, but "
            f"{sklearn.__version__} is installed. Regenerate the model with "
            "the pinned version first."
        )

    return {
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "model_version": version,
        "task": "ticket category suggestion (advisory, staff-only)",
        "artifact": {
            "file": MODEL_PATH.name,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
            "format": "joblib",
            "committed": False,
        },
        "labels": list(metrics["categories"]),
        "training_dataset": TRAINING_DATASET,
        "training_library": {"scikit-learn": trained_with},
        "features": FEATURES,
        "benchmark": {
            "scope": (
                "Held-out Bitext test split only. Not a measurement of "
                "accuracy on real ResolveAI tickets."
            ),
            "metrics_report": "reports/final_test_metrics.json",
            "confusion_matrix_report": "reports/final_test_confusion_matrix.csv",
            "threshold_report": THRESHOLD_REPORT,
            "test_records": metrics["test_records"],
            "accuracy": metrics["metrics"]["accuracy"],
            "macro_f1": metrics["metrics"]["macro_f1"],
        },
        "calibration": {
            "status": "uncalibrated",
            "score": (
                "Highest LogisticRegression predict_proba value. Ranks "
                "predictions; it is not a probability of being correct."
            ),
            "analysis": THRESHOLD_REPORT,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    manifest = build_manifest(args.version)
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Wrote {MANIFEST_PATH.relative_to(PROJECT_ROOT)} for version {args.version}.")


if __name__ == "__main__":
    main()
