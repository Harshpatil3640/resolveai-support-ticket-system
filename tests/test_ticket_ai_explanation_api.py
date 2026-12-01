"""GET /api/tickets/{id}/ai-explanation (Phase 13C).

Staff (admins and agents) receive an exact explanation of a ticket's
stored AI prediction, calculated on demand; customers never do. The
model is a tiny scikit-learn pipeline trained inside the test (fixture
sentences, not application training data) and loaded through the real,
manifest-verified ``CategoryModel``. Nothing here measures accuracy.
"""

import hashlib
import json
import logging
import math
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sqlalchemy.orm import Session

from app.core.config import settings
from app.main import app
from app.ml.predictor import MANIFEST_PATH, MODEL_PATH, CategoryModel
from app.models import Ticket


LABELS = ["ACCOUNT", "DELIVERY", "PAYMENT", "REFUND"]
VERSION = "tiny-explain-api-1"

TRAINING = [
    ("I cannot log in to my account", "ACCOUNT"),
    ("please delete my account profile", "ACCOUNT"),
    ("reset the password of my account", "ACCOUNT"),
    ("where is my parcel delivery", "DELIVERY"),
    ("the courier has not delivered my parcel", "DELIVERY"),
    ("track the delivery of my parcel", "DELIVERY"),
    ("my card payment was declined", "PAYMENT"),
    ("the payment failed at checkout", "PAYMENT"),
    ("I was charged twice for one payment", "PAYMENT"),
    ("I want a refund for my order", "REFUND"),
    ("where is my refund", "REFUND"),
    ("my refund has not arrived yet", "REFUND"),
]

EXPLANATION_FIELDS = {
    "top_candidate",
    "compared_with",
    "margin",
    "feature_evidence_total",
    "baseline_term",
    "lead_mainly_from",
    "no_recognised_terms",
    "supporting_terms",
    "opposing_terms",
    "supporting_total",
    "opposing_total",
    "supporting_term_count",
    "opposing_term_count",
    "input_truncated",
}

MISMATCH_MESSAGE = (
    "Explanation unavailable: stored prediction cannot be verified "
    "against the current model and ticket text."
)


class FixedScoreModel:
    """A picklable stand-in: predicts, but has no explainable structure."""

    classes_ = LABELS

    def predict_proba(self, texts):
        return [[0.1, 0.1, 0.1, 0.7] for _ in texts]


@pytest.fixture(scope="module")
def pipeline() -> Pipeline:
    texts, labels = zip(*TRAINING)

    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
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

    return CategoryModel(model_path=model_path, manifest_path=manifest_path)


@pytest.fixture
def tiny_model(tmp_path: Path, pipeline: Pipeline) -> CategoryModel:
    """Install a verified tiny model on the app (restored by conftest)."""

    model = _verified(tmp_path / "model", pipeline)
    app.state.category_model = model

    return model


def _create(client: TestClient, headers: dict[str, str], title: str, description: str) -> dict:
    response = client.post(
        "/api/tickets",
        json={"title": title, "description": description},
        headers=headers,
    )

    assert response.status_code == 201, response.text

    return response.json()


def _explain(client: TestClient, ticket_id: int, headers: dict[str, str]):
    return client.get(f"/api/tickets/{ticket_id}/ai-explanation", headers=headers)


def _refund_ticket(client: TestClient, headers: dict[str, str]) -> dict:
    return _create(client, headers, "Refund not received", "I want a refund for my order please")


# ---------------------------------------------------------------------------
# Access
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers"])
def test_staff_receive_an_explanation(
    client: TestClient,
    tiny_model: CategoryModel,
    customer_headers: dict[str, str],
    request: pytest.FixtureRequest,
    role_headers: str,
) -> None:
    headers = request.getfixturevalue(role_headers)
    ticket = _refund_ticket(client, customer_headers)

    response = _explain(client, ticket["id"], headers)

    assert response.status_code == 200, response.text
    body = response.json()

    assert body["status"] == "available"
    assert body["reason"] is None
    assert body["model_version"] == VERSION
    assert body["calibrated"] is False
    assert body["method"] == "linear-logit-margin-v1"
    assert body["min_confidence"] == settings.ai_category_min_confidence
    assert body["top_candidate"]["category"] == "REFUND"


def test_customers_are_refused_even_for_their_own_ticket(
    client: TestClient,
    tiny_model: CategoryModel,
    customer_headers: dict[str, str],
) -> None:
    ticket = _refund_ticket(client, customer_headers)

    response = _explain(client, ticket["id"], customer_headers)

    assert response.status_code == 403
    assert not EXPLANATION_FIELDS & set(response.json())
    assert "supporting_terms" not in response.text


def test_unauthenticated_requests_are_refused(client: TestClient, tiny_model: CategoryModel) -> None:
    assert client.get("/api/tickets/1/ai-explanation").status_code == 401


def test_customers_get_403_not_404_for_unknown_tickets(
    client: TestClient,
    customer_headers: dict[str, str],
) -> None:
    assert _explain(client, 999_999, customer_headers).status_code == 403


def test_unknown_ticket_is_404(client: TestClient, admin_headers: dict[str, str]) -> None:
    response = _explain(client, 999_999, admin_headers)

    assert response.status_code == 404
    assert response.json() == {"detail": "Ticket not found."}


@pytest.mark.parametrize("ticket_id", ["0", "-1", "abc", str(2**63)])
def test_invalid_ticket_ids_are_rejected(
    client: TestClient,
    admin_headers: dict[str, str],
    ticket_id: str,
) -> None:
    assert _explain(client, ticket_id, admin_headers).status_code == 422


def test_ticket_responses_carry_no_explanation_fields(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    customer_headers: dict[str, str],
) -> None:
    ticket = _refund_ticket(client, customer_headers)

    for headers in (admin_headers, customer_headers):
        listed = client.get("/api/tickets", headers=headers).json()
        single = client.get(f"/api/tickets/{ticket['id']}", headers=headers).json()

        for body in [*listed, single]:
            assert not EXPLANATION_FIELDS & set(body)


# ---------------------------------------------------------------------------
# Content
# ---------------------------------------------------------------------------


def test_explanation_reconciles_and_matches_the_stored_prediction(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    body = _explain(client, ticket["id"], admin_headers).json()

    assert body["top_candidate"] == {
        "category": ticket["predicted_category"],
        "score": ticket["prediction_confidence"],
    }
    assert body["compared_with"]["category"] != body["top_candidate"]["category"]
    assert body["feature_evidence_total"] + body["baseline_term"] == pytest.approx(
        body["margin"], abs=1e-12
    )
    assert body["supporting_total"] + body["opposing_total"] == pytest.approx(
        body["feature_evidence_total"], abs=1e-12
    )
    assert math.exp(body["margin"]) == pytest.approx(
        body["top_candidate"]["score"] / body["compared_with"]["score"], rel=1e-9
    )
    assert body["suggestion_status"] == ticket["ai_suggestion"]["status"]
    assert body["input_truncated"] is False
    assert body["no_recognised_terms"] is False
    assert any(term["term"] == "refund" for term in body["supporting_terms"])
    assert all(term["contribution"] > 0 for term in body["supporting_terms"])
    assert all(term["contribution"] < 0 for term in body["opposing_terms"])
    assert len(body["supporting_terms"]) <= 5 and len(body["opposing_terms"]) <= 5


def test_low_confidence_prediction_is_still_explained(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    ticket = _create(client, admin_headers, "Hello there", "Something odd happened today")

    assert ticket["prediction_confidence"] < settings.ai_category_min_confidence

    body = _explain(client, ticket["id"], admin_headers).json()

    assert body["status"] == "available"
    assert body["suggestion_status"] == "no_confident_suggestion"
    assert body["top_candidate"]["category"] == ticket["predicted_category"]
    assert body["top_candidate"]["score"] < body["min_confidence"]


def test_text_without_known_terms_is_attributed_to_the_baseline(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    ticket = _create(client, admin_headers, "zzq", "qqzx zzqx")
    body = _explain(client, ticket["id"], admin_headers).json()

    assert body["status"] == "available"
    assert body["no_recognised_terms"] is True
    assert body["supporting_terms"] == body["opposing_terms"] == []
    assert body["feature_evidence_total"] == 0.0
    assert body["lead_mainly_from"] == "model_baseline"
    assert body["baseline_term"] == pytest.approx(body["margin"], abs=1e-15)


def test_long_description_reports_truncated_input(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    ticket = _create(client, admin_headers, "Refund", ("my refund has not arrived " * 400)[:10_000])
    body = _explain(client, ticket["id"], admin_headers).json()

    assert body["status"] == "available"
    assert body["input_truncated"] is True


def test_html_in_ticket_text_is_returned_as_plain_json_text(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    payload = "<img src=x onerror=alert(1)>"
    ticket = _create(client, admin_headers, "Refund refund", f"refund {payload} refund")
    response = _explain(client, ticket["id"], admin_headers)

    assert response.headers["content-type"].startswith("application/json")

    terms = [t["term"] for t in response.json()["supporting_terms"] + response.json()["opposing_terms"]]

    # Terms are the model's tokens, unchanged: rendering them safely is
    # the frontend's job (textContent only).
    assert set(terms) <= {"refund", "<img", "src=x", "onerror=alert(1)>"}


def test_response_size_is_bounded(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    tokens = " ".join(
        [
            "\U0001f600" * 60,
            '"' * 60,
            "\\" * 60,
            "<script>alert(1)</script>" * 4,
            "refund" * 30,
            "payment" * 30,
            "account" * 30,
            "parcel" * 30,
            "delivery" * 30,
            "declined" * 30,
            "courier" * 30,
            "password" * 30,
        ]
    )
    ticket = _create(client, admin_headers, "Refund payment", tokens)
    response = _explain(client, ticket["id"], admin_headers)

    assert response.json()["status"] == "available"
    assert len(response.content) < 2048
    assert all(len(t["term"]) <= 50 for t in response.json()["supporting_terms"])


def test_explaining_changes_nothing(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    db_session: Session,
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    before = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()

    for _ in range(3):
        assert _explain(client, ticket["id"], admin_headers).status_code == 200

    after = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()

    assert after == before


# ---------------------------------------------------------------------------
# Unavailable states
# ---------------------------------------------------------------------------


def _unavailable(body: dict, reason: str) -> None:
    assert body["status"] == "unavailable"
    assert body["reason"] == reason

    for field in EXPLANATION_FIELDS - {"supporting_terms", "opposing_terms"}:
        assert body[field] is None, field

    assert body["supporting_terms"] == body["opposing_terms"] == []


def test_no_prediction(client: TestClient, admin_headers: dict[str, str]) -> None:
    # Created while the model is unavailable (conftest default).
    ticket = _refund_ticket(client, admin_headers)
    body = _explain(client, ticket["id"], admin_headers).json()

    _unavailable(body, "no_prediction")
    assert body["suggestion_status"] == "unavailable"


def test_missing_model_is_a_safe_unavailable_response(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    no_category_model: CategoryModel,
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    app.state.category_model = no_category_model

    response = _explain(client, ticket["id"], admin_headers)

    assert response.status_code == 200
    body = response.json()
    _unavailable(body, "model_unavailable")
    assert body["message"] == "AI explanation is currently unavailable."
    assert body["model_version"] is None
    assert "models" not in response.text and "sha" not in response.text.lower()


def test_edited_ticket_is_a_mismatch_and_keeps_its_prediction(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    edited = client.patch(
        f"/api/tickets/{ticket['id']}",
        json={"description": "My card payment was declined at checkout"},
        headers=admin_headers,
    )

    assert edited.status_code == 200

    body = _explain(client, ticket["id"], admin_headers).json()

    _unavailable(body, "prediction_mismatch")
    assert body["message"] == MISMATCH_MESSAGE

    stored = client.get(f"/api/tickets/{ticket['id']}", headers=admin_headers).json()

    assert stored["predicted_category"] == ticket["predicted_category"]
    assert stored["prediction_confidence"] == ticket["prediction_confidence"]


@pytest.mark.parametrize(
    "change",
    [
        {"prediction_model_version": None},
        {"prediction_model_version": "older-model-0"},
        {"predicted_category": "ACCOUNT"},
        {"prediction_confidence": "shift"},
    ],
    ids=["legacy-null-version", "version", "category", "score"],
)
def test_stored_prediction_mismatches(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    db_session: Session,
    change: dict,
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    row = db_session.get(Ticket, ticket["id"])

    for field, value in change.items():
        setattr(row, field, row.prediction_confidence - 1e-6 if value == "shift" else value)

    db_session.commit()
    before = (row.predicted_category, row.prediction_confidence, row.prediction_model_version)

    body = _explain(client, ticket["id"], admin_headers).json()

    # No contributions, and a message that does not claim the text changed
    # (for a legacy or older-version ticket it did not).
    _unavailable(body, "prediction_mismatch")
    assert body["message"] == MISMATCH_MESSAGE
    assert "changed" not in body["message"]

    db_session.expire_all()
    row = db_session.get(Ticket, ticket["id"])

    assert (row.predicted_category, row.prediction_confidence, row.prediction_model_version) == before


def test_invalid_stored_text_is_invalid_input(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    db_session: Session,
) -> None:
    ticket = _refund_ticket(client, admin_headers)
    row = db_session.get(Ticket, ticket["id"])
    row.title = "   "
    row.description = "\n\t"
    db_session.commit()

    _unavailable(_explain(client, ticket["id"], admin_headers).json(), "invalid_input")


def test_unexplainable_model_is_unsupported(
    client: TestClient,
    tmp_path: Path,
    admin_headers: dict[str, str],
) -> None:
    app.state.category_model = _verified(tmp_path, FixedScoreModel())

    ticket = _refund_ticket(client, admin_headers)

    assert ticket["predicted_category"] == "REFUND"

    _unavailable(_explain(client, ticket["id"], admin_headers).json(), "unsupported_model")


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------


def test_logs_contain_no_ticket_text_or_terms(
    client: TestClient,
    tiny_model: CategoryModel,
    admin_headers: dict[str, str],
    db_session: Session,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "zebracorn-7731"
    ticket = _create(client, admin_headers, f"Refund {secret}", f"I want a refund {secret}")

    with caplog.at_level(logging.DEBUG):
        available = _explain(client, ticket["id"], admin_headers).json()

        # A failing explanation logs too: only an exception type name.
        tiny_model._model.steps[1][1].coef_ = tiny_model._model.steps[1][1].coef_[:, :-1]
        failed = _explain(client, ticket["id"], admin_headers).json()

    assert available["status"] == "available"
    assert failed["reason"] == "explanation_failed"
    assert secret not in caplog.text
    assert "refund" not in caplog.text.lower()
    assert any("AI category explanation failed" in r.getMessage() for r in caplog.records)
