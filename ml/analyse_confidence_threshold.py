"""Analyse candidate AI_CATEGORY_MIN_CONFIDENCE thresholds.

Writes reports/confidence_threshold_analysis.json. Read-only for every
other file: it never retrains or replaces the application model.

Data used (no ResolveAI ticket is read):

* SELECTION - the Bitext validation split, scored by a model with the
  production configuration trained on the training split only, so the
  threshold is not chosen on the data it is finally reported on.
* CONFIRMATION - the untouched Bitext test split, scored by the verified
  production artifact (trained on train + validation).
* HAND-WRITTEN PROBES - short ticket-style texts written by the developer
  for this analysis (see OUT_OF_SCOPE_PROBES and IN_SCOPE_PROBES). They
  are NOT real customer data, are never used for training, and are far
  too few to measure accuracy; they only show how scores behave on text
  that does not look like Bitext.

Every model input goes through the application's build_inference_text, so
the analysis sees exactly what the API would.

The score is an uncalibrated LogisticRegression probability. The report
includes calibration figures on the Bitext test split, which say nothing
about calibration on real tickets.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from app.ml.predictor import CategoryModel, build_inference_text
from ml.evaluate_final_model import build_model


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORT_PATH = PROJECT_ROOT / "reports" / "confidence_threshold_analysis.json"

THRESHOLDS = [round(0.05 * step, 2) for step in range(0, 20)]

# Selection rule (chosen after reviewing the curves, and stated so): among
# thresholds that keep at least this share of in-distribution (Bitext
# validation) predictions, take the one that abstains on the most
# out-of-scope probes; on a tie, the lowest such threshold, which keeps
# the most in-scope suggestions. Abstaining costs little (staff classify
# manually, as they always may), so the rule favours abstention, but the
# coverage floor stops it from discarding ordinary in-scope requests.
MIN_VALIDATION_COVERAGE = 0.99

# Hand-written by the developer for this analysis. None of these has a
# correct label among the 11 Bitext categories (technical, HR, security,
# facilities or meaningless text). The model must pick one of its 11
# labels anyway, so the useful outcome is abstention.
OUT_OF_SCOPE_PROBES: list[tuple[str, str]] = [
    ("Login page error", "The login page shows error 500 after the latest deployment."),
    ("VPN not connecting", "My VPN client times out when I try to connect from home."),
    ("Printer offline", "The printer on the second floor is offline again."),
    ("Laptop overheating", "My laptop fan is very loud and the machine shuts down."),
    ("Email sync broken", "Outlook stopped syncing my mailbox since this morning."),
    ("Dashboard slow", "The analytics dashboard takes two minutes to load."),
    ("API returns 403", "Our integration receives HTTP 403 from the reporting API."),
    ("Database timeout", "Queries against the reporting database time out at night."),
    ("Password expiry", "Single sign-on keeps asking me to change my password."),
    ("Mobile app crash", "The Android app crashes when I open the settings screen."),
    ("Wi-Fi in meeting room", "The meeting room Wi-Fi drops every few minutes."),
    ("Monitor flicker", "My external monitor flickers when connected by HDMI."),
    ("Software licence", "I need a licence for the design software on my new laptop."),
    ("Calendar invites", "Meeting invites arrive twice in my calendar."),
    ("Phishing email", "I received a suspicious email asking for my credentials."),
    ("Disk space full", "The shared drive says there is no space left."),
    ("Holiday request", "How do I request annual leave for next month?"),
    ("Desk booking", "The desk booking system shows every desk as unavailable."),
    ("Broken chair", "The chair at my desk is broken and needs replacing."),
    ("Build pipeline failing", "The CI pipeline fails at the unit test stage since Friday."),
    ("Certificate warning", "The browser warns that the intranet certificate expired."),
    ("Keyboard not working", "Several keys on my keyboard stopped working."),
    ("Screen sharing", "Screen sharing does not work in video calls."),
    ("Report export", "Exporting the monthly report to Excel produces an empty file."),
    ("Two-factor codes", "My authenticator app codes are always rejected."),
    ("Timezone wrong", "All timestamps in the app are one hour behind."),
    ("Data import error", "Uploading the CSV import fails with an unknown column error."),
    ("Feature question", "Is there a dark mode for the web interface?"),
    ("Random text", "asdf qwerty zxcv lorem ipsum"),
    ("Hello", "Hello, is anyone there?"),
]

# Hand-written by the developer, phrased as tickets rather than Bitext
# chatbot utterances, each with the label a person would choose under the
# Bitext taxonomy (e.g. CANCEL is the cancellation FEE, SUBSCRIPTION the
# newsletter, SHIPPING the shipping address, ORDER includes tracking an
# order). Too few to estimate accuracy; reported only to show the score
# range.
IN_SCOPE_PROBES: list[tuple[str, str, str]] = [
    ("Refund not received", "I returned the shoes two weeks ago and still have no refund.", "REFUND"),
    ("Charged twice", "My credit card was charged twice for the same purchase.", "PAYMENT"),
    ("Card declined", "My card payment keeps getting declined at checkout.", "PAYMENT"),
    ("Cancel my order", "Please cancel order 1234, I ordered the wrong size.", "ORDER"),
    ("Change delivery address", "I need to change the shipping address on my order.", "SHIPPING"),
    ("Parcel late", "My parcel was due on Monday and has not arrived yet.", "DELIVERY"),
    ("Delivery options", "Which delivery options do you offer for next-day delivery?", "DELIVERY"),
    ("Invoice copy", "Can you send me a copy of the invoice for my last purchase?", "INVOICE"),
    ("Invoice wrong amount", "The invoice shows the wrong amount for my order.", "INVOICE"),
    ("Delete my account", "I would like my customer account to be deleted.", "ACCOUNT"),
    ("Cannot reset password", "The password reset link for my account does not work.", "ACCOUNT"),
    ("Update profile email", "How do I change the email address on my profile?", "ACCOUNT"),
    ("Newsletter unsubscribe", "Please unsubscribe me from the newsletter.", "SUBSCRIPTION"),
    ("Cancellation fee", "Is there a fee if I cancel my order now?", "CANCEL"),
    ("Speak to an agent", "How can I talk to a human customer service agent?", "CONTACT"),
    ("Phone number", "What is your customer support phone number?", "CONTACT"),
    ("Complaint about service", "I want to complain about the service I received.", "FEEDBACK"),
    ("Leave a review", "Where can I leave a review of your service?", "FEEDBACK"),
    ("Track my order", "Where can I see the status of my order?", "ORDER"),
    ("Payment methods", "Which payment methods do you accept?", "PAYMENT"),
]


def _inputs(texts) -> list[str]:
    return [build_inference_text(None, text) for text in texts]


def _probe_inputs(probes) -> list[str]:
    return [build_inference_text(title, text) for title, text, *_ in probes]


def _top(model, texts: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    probabilities = model.predict_proba(texts)
    best = probabilities.argmax(axis=1)
    return np.asarray(model.classes_)[best], probabilities.max(axis=1), probabilities


def _selective(labels, predicted, scores, threshold: float) -> dict:
    kept = scores >= threshold
    count = int(kept.sum())
    correct = int((predicted[kept] == np.asarray(labels)[kept]).sum()) if count else 0

    return {
        "coverage": round(count / len(scores), 4),
        "suggested": count,
        "accuracy_when_suggested": round(correct / count, 4) if count else None,
        "wrong_suggestions": count - correct,
    }


def _calibration(labels, classes, predicted, scores, probabilities, bins: int = 10) -> dict:
    labels = np.asarray(labels)
    correct = predicted == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    table, ece = [], 0.0

    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (scores >= low) & ((scores < high) if high < 1 else (scores <= high))
        count = int(in_bin.sum())

        if not count:
            continue

        confidence = float(scores[in_bin].mean())
        accuracy = float(correct[in_bin].mean())
        ece += count / len(scores) * abs(accuracy - confidence)
        table.append(
            {
                "score_range": [round(float(low), 2), round(float(high), 2)],
                "count": count,
                "mean_score": round(confidence, 4),
                "accuracy": round(accuracy, 4),
            }
        )

    one_hot = (labels[:, None] == np.asarray(classes)[None, :]).astype(float)
    brier = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())

    return {
        "expected_calibration_error": round(ece, 4),
        "multiclass_brier_score": round(brier, 4),
        "reliability": table,
        "note": (
            "Measured on the synthetic Bitext test split only. Scores below "
            "observed accuracy mean the model is under-confident there; it "
            "says nothing about real ResolveAI tickets."
        ),
    }


def main() -> None:
    train = pd.read_csv(PROCESSED_DIR / "train.csv")
    validation = pd.read_csv(PROCESSED_DIR / "validation.csv")
    test = pd.read_csv(PROCESSED_DIR / "test.csv")

    # Selection model: production configuration, training split only.
    selection_model = clone(build_model()).fit(
        _inputs(train["instruction"].astype(str)),
        train["category"],
    )
    val_pred, val_scores, _ = _top(
        selection_model, _inputs(validation["instruction"].astype(str))
    )

    # Confirmation model: the verified production artifact.
    production = CategoryModel()
    status = production.load()

    if not status.available:
        raise SystemExit(f"Production model unavailable ({status.unavailable_reason}).")

    model = production._model  # verified by CategoryModel.load()
    test_pred, test_scores, test_proba = _top(
        model, _inputs(test["instruction"].astype(str))
    )
    oos_pred, oos_scores, _ = _top(model, _probe_inputs(OUT_OF_SCOPE_PROBES))
    ins_labels = [label for *_, label in IN_SCOPE_PROBES]
    ins_pred, ins_scores, _ = _top(model, _probe_inputs(IN_SCOPE_PROBES))

    rows = []

    for threshold in THRESHOLDS:
        rows.append(
            {
                "threshold": threshold,
                "bitext_validation": _selective(
                    validation["category"], val_pred, val_scores, threshold
                ),
                "bitext_test": _selective(test["category"], test_pred, test_scores, threshold),
                "out_of_scope_probes_abstained": round(
                    float((oos_scores < threshold).mean()), 4
                ),
                "in_scope_probes": _selective(ins_labels, ins_pred, ins_scores, threshold),
            }
        )

    eligible = [
        row
        for row in rows
        if row["bitext_validation"]["coverage"] >= MIN_VALIDATION_COVERAGE
    ]
    best_abstention = max(row["out_of_scope_probes_abstained"] for row in eligible)
    selected = min(
        row["threshold"]
        for row in eligible
        if row["out_of_scope_probes_abstained"] == best_abstention
    )

    report = {
        "model_version": status.model_version,
        "score": "highest uncalibrated LogisticRegression class probability",
        "selection_rule": (
            "Among thresholds keeping at least "
            f"{MIN_VALIDATION_COVERAGE:.0%} of Bitext validation predictions "
            "(selection model trained on the training split only), the one "
            "abstaining on the most out-of-scope probes; ties go to the "
            "lowest threshold. Rule chosen after reviewing the curves."
        ),
        "selected_threshold": selected,
        "data": {
            "bitext_validation_records": int(len(validation)),
            "bitext_test_records": int(len(test)),
            "out_of_scope_probes": len(OUT_OF_SCOPE_PROBES),
            "in_scope_probes": len(IN_SCOPE_PROBES),
            "probe_note": (
                "Probes are hand-written by the developer for this analysis, "
                "not real tickets; too few to estimate accuracy."
            ),
        },
        "score_summary": {
            name: {
                "min": round(float(values.min()), 4),
                "median": round(float(np.median(values)), 4),
                "max": round(float(values.max()), 4),
            }
            for name, values in {
                "bitext_validation": val_scores,
                "bitext_test": test_scores,
                "out_of_scope_probes": oos_scores,
                "in_scope_probes": ins_scores,
            }.items()
        },
        "thresholds": rows,
        "calibration_bitext_test": _calibration(
            test["category"], model.classes_, test_pred, test_scores, test_proba
        ),
        "limitations": [
            "Bitext texts are synthetic, templated e-commerce utterances; "
            "real ResolveAI tickets differ in length, wording and topic.",
            "No threshold guarantees a correct suggestion on real tickets.",
            "Real-world accuracy can only be measured from staff-confirmed "
            "categories, which do not yet exist in sufficient number.",
        ],
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")

    print(f"{'t':>5} {'val cov':>8} {'val acc':>8} {'test cov':>9} {'test acc':>9} "
          f"{'OOS abst':>9} {'probe cov':>10} {'probe acc':>10}")

    for row in rows:
        val, tst, ins = row["bitext_validation"], row["bitext_test"], row["in_scope_probes"]
        print(
            f"{row['threshold']:>5.2f} {val['coverage']:>8.3f} {val['accuracy_when_suggested'] or 0:>8.4f} "
            f"{tst['coverage']:>9.3f} {tst['accuracy_when_suggested'] or 0:>9.4f} "
            f"{row['out_of_scope_probes_abstained']:>9.3f} {ins['coverage']:>10.3f} "
            f"{ins['accuracy_when_suggested'] or 0:>10.3f}"
        )

    print("score summary:", json.dumps(report["score_summary"]))
    print("calibration:", report["calibration_bitext_test"]["expected_calibration_error"],
          report["calibration_bitext_test"]["multiclass_brier_score"])
    print("selected threshold:", selected)


if __name__ == "__main__":
    main()
