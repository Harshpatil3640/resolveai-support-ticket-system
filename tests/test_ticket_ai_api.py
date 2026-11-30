"""AI category suggestions through the API (Phase 13B).

Staff (admins and agents) see the raw prediction, its model version and
the derived suggestion state; customers never receive any of it. Ticket
creation never depends on the model. Predictions come from
``FakeCategoryModel`` (conftest) or from a real ``CategoryModel`` loading a
small stand-in object; none of this measures model accuracy.
"""

import hashlib
import json
import logging
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.main import app, create_app
from app.ml.predictor import MANIFEST_PATH, MODEL_PATH, CategoryModel
from app.models import Ticket


AI_FIELDS = {
    "predicted_category",
    "prediction_confidence",
    "prediction_model_version",
    "ai_suggestion",
}

LABELS = ["ACCOUNT", "PAYMENT", "REFUND"]


class FixedScoreModel:
    """A picklable stand-in returning fixed probabilities."""

    def __init__(self, probabilities, fail=False):
        self.classes_ = list(LABELS)
        self.probabilities = list(probabilities)
        self.fail = fail

    def predict_proba(self, texts):
        if self.fail and texts != ["model integrity probe"]:
            raise RuntimeError("inference failed")

        return [list(self.probabilities) for _ in texts]


def _real_model(directory: Path, model_object, version: str = "stand-in-1") -> CategoryModel:
    """A real, manifest-verified CategoryModel for ``model_object``."""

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


def _create(client: TestClient, headers: dict[str, str], **fields) -> dict:
    payload = {"title": "Card payment failed", "description": "My card was declined."}
    payload.update(fields)
    response = client.post("/api/tickets", json=payload, headers=headers)

    assert response.status_code == 201, response.text

    return response.json()


# ---------------------------------------------------------------------------
# Staff see suggestions
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers"])
def test_staff_see_ai_suggestions_on_create_list_and_retrieve(
    client: TestClient,
    fake_category_model,
    request: pytest.FixtureRequest,
    role_headers: str,
) -> None:
    headers = request.getfixturevalue(role_headers)
    fake_category_model("PAYMENT", 0.93)

    created = _create(client, headers)
    listed = client.get("/api/tickets", headers=headers).json()
    retrieved = client.get(f"/api/tickets/{created['id']}", headers=headers).json()

    for ticket in (created, listed[0], retrieved):
        assert AI_FIELDS <= ticket.keys()
        assert ticket["predicted_category"] == "PAYMENT"
        assert ticket["prediction_confidence"] == pytest.approx(0.93)
        assert ticket["prediction_model_version"] == "test-model-1"
        assert ticket["category"] is None
        assert ticket["ai_suggestion"] == {
            "status": "suggested",
            "category": "PAYMENT",
            "score": pytest.approx(0.93),
            "min_confidence": pytest.approx(0.70),
            "model_version": "test-model-1",
            "message": "AI suggestion. Staff confirm the final category.",
        }


def test_low_score_is_kept_raw_but_not_suggested(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("REFUND", 0.42)

    ticket = _create(client, agent_headers)

    # The raw output stays available to staff for evaluation...
    assert ticket["predicted_category"] == "REFUND"
    assert ticket["prediction_confidence"] == pytest.approx(0.42)
    # ...but it is not offered as a suggestion, and is never the category.
    assert ticket["ai_suggestion"]["status"] == "no_confident_suggestion"
    assert ticket["ai_suggestion"]["category"] is None
    assert ticket["ai_suggestion"]["message"] == (
        "No confident AI suggestion — manual classification required."
    )
    assert ticket["category"] is None

    saved = db_session.get(Ticket, ticket["id"])
    assert (saved.predicted_category, saved.prediction_model_version) == (
        "REFUND",
        "test-model-1",
    )


def test_threshold_is_inclusive(
    client: TestClient,
    agent_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("REFUND", 0.70)

    assert _create(client, agent_headers)["ai_suggestion"]["status"] == "suggested"


def test_unavailable_model_creates_ticket_without_prediction(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
) -> None:
    # The autouse no_category_model fixture: the model files do not exist.
    ticket = _create(client, agent_headers)

    assert ticket["predicted_category"] is None
    assert ticket["prediction_confidence"] is None
    assert ticket["prediction_model_version"] is None
    assert ticket["ai_suggestion"]["status"] == "unavailable"

    saved = db_session.get(Ticket, ticket["id"])
    assert saved.prediction_model_version is None


# ---------------------------------------------------------------------------
# Real CategoryModel through the API
# ---------------------------------------------------------------------------


def test_verified_model_version_is_stored(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    app.state.category_model = _real_model(tmp_path, FixedScoreModel([0.1, 0.8, 0.1]))

    ticket = _create(client, agent_headers)

    assert ticket["predicted_category"] == "PAYMENT"
    assert ticket["prediction_model_version"] == "stand-in-1"
    assert ticket["ai_suggestion"]["status"] == "suggested"
    assert db_session.get(Ticket, ticket["id"]).prediction_model_version == "stand-in-1"


def test_failing_inference_never_blocks_ticket_creation(
    client: TestClient,
    agent_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    app.state.category_model = _real_model(
        tmp_path, FixedScoreModel([0.1, 0.8, 0.1], fail=True)
    )

    ticket = _create(client, agent_headers)

    assert ticket["predicted_category"] is None
    assert ticket["prediction_model_version"] is None
    assert ticket["ai_suggestion"]["status"] == "unavailable"


def test_checksum_mismatch_never_blocks_ticket_creation(
    client: TestClient,
    agent_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    model = _real_model(tmp_path, FixedScoreModel([0.1, 0.8, 0.1]))

    with model.model_path.open("ab") as file:
        file.write(b"tampered")

    app.state.category_model = model

    ticket = _create(client, agent_headers)

    assert ticket["predicted_category"] is None
    assert model.load().unavailable_reason.value == "checksum_mismatch"


def test_long_description_is_stored_intact(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    app.state.category_model = _real_model(tmp_path, FixedScoreModel([0.1, 0.8, 0.1]))
    # 10,000 characters (the storage limit), not ending in whitespace,
    # which the request schema strips.
    description = ("Payment problem " * 700)[:9_999] + "."

    ticket = _create(client, agent_headers, description=description)

    assert ticket["description"] == description
    assert db_session.get(Ticket, ticket["id"]).description == description
    assert ticket["predicted_category"] == "PAYMENT"


def test_model_is_given_title_and_full_description(
    client: TestClient,
    agent_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake = fake_category_model("PAYMENT", 0.9)
    description = "x" * 9_000

    _create(client, agent_headers, title="Title text", description=description)

    # The route passes both fields unchanged; CategoryModel caps its copy.
    assert fake.calls == [{"title": "Title text", "description": description}]


def test_creation_log_contains_no_ticket_text(
    client: TestClient,
    agent_headers: dict[str, str],
    fake_category_model,
    caplog: pytest.LogCaptureFixture,
) -> None:
    fake_category_model("PAYMENT", 0.9)

    with caplog.at_level(logging.INFO):
        _create(
            client,
            agent_headers,
            title="Zebra unique title",
            description="Quokka unique description",
        )

    assert "AI category prediction recorded (model test-model-1, suggestion)." in caplog.text
    assert "Zebra" not in caplog.text
    assert "Quokka" not in caplog.text


# ---------------------------------------------------------------------------
# Customers never receive AI metadata
# ---------------------------------------------------------------------------


def test_customer_ticket_responses_have_no_ai_fields(
    client: TestClient,
    customer_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("SUBSCRIPTION", 0.97, model_version="hidden-model-9")

    created_response = client.post(
        "/api/tickets",
        json={"title": "Newsletter", "description": "Please stop the newsletter."},
        headers=customer_headers,
    )
    ticket_id = created_response.json()["id"]
    list_response = client.get("/api/tickets", headers=customer_headers)
    get_response = client.get(f"/api/tickets/{ticket_id}", headers=customer_headers)

    for response, body in (
        (created_response, created_response.json()),
        (list_response, list_response.json()[0]),
        (get_response, get_response.json()),
    ):
        assert response.status_code in (200, 201)
        assert not AI_FIELDS & body.keys()
        assert "is_assigned" in body
        # Not even under another name.
        for leaked in ("SUBSCRIPTION", "hidden-model-9", "0.97", "suggest", "confidence"):
            assert leaked not in response.text


def test_staff_still_see_ai_fields_of_customer_tickets(
    client: TestClient,
    customer_headers: dict[str, str],
    admin_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("SUBSCRIPTION", 0.97)
    ticket_id = _create(client, customer_headers)["id"]

    staff_view = client.get(f"/api/tickets/{ticket_id}", headers=admin_headers).json()

    assert staff_view["predicted_category"] == "SUBSCRIPTION"
    assert staff_view["ai_suggestion"]["status"] == "suggested"


@pytest.mark.parametrize(
    "field",
    ["predicted_category", "prediction_confidence", "prediction_model_version", "ai_suggestion"],
)
def test_clients_cannot_submit_ai_fields(
    client: TestClient,
    agent_headers: dict[str, str],
    field: str,
) -> None:
    created = client.post(
        "/api/tickets",
        json={"title": "Card failed", "description": "Declined card.", field: "PAYMENT"},
        headers=agent_headers,
    )

    assert created.status_code == 422


@pytest.mark.parametrize(
    "field",
    ["predicted_category", "prediction_confidence", "prediction_model_version"],
)
def test_staff_cannot_edit_ai_fields(
    client: TestClient,
    admin_headers: dict[str, str],
    field: str,
) -> None:
    ticket = _create(client, admin_headers)

    response = client.patch(
        f"/api/tickets/{ticket['id']}",
        json={field: "REFUND"},
        headers=admin_headers,
    )

    assert response.status_code == 422


def test_editing_a_ticket_keeps_the_prediction_and_version(
    client: TestClient,
    admin_headers: dict[str, str],
    fake_category_model,
) -> None:
    fake_category_model("PAYMENT", 0.95)
    ticket = _create(client, admin_headers)

    updated = client.patch(
        f"/api/tickets/{ticket['id']}",
        json={"category": "Technical issue", "priority": "High"},
        headers=admin_headers,
    ).json()

    # A category outside the 11 model labels is accepted: model labels do
    # not restrict human classification.
    assert updated["category"] == "Technical issue"
    assert updated["predicted_category"] == "PAYMENT"
    assert updated["prediction_model_version"] == "test-model-1"
    assert updated["ai_suggestion"]["category"] == "PAYMENT"


# ---------------------------------------------------------------------------
# Model status (staff only)
# ---------------------------------------------------------------------------

MODEL_STATUS_URL = "/api/analytics/model-status"


def test_model_status_requires_authentication(client: TestClient) -> None:
    assert client.get(MODEL_STATUS_URL).status_code == 401


def test_customers_cannot_read_model_status(
    client: TestClient,
    customer_headers: dict[str, str],
) -> None:
    assert client.get(MODEL_STATUS_URL, headers=customer_headers).status_code == 403


@pytest.mark.parametrize("role_headers", ["admin_headers", "agent_headers"])
def test_model_status_reports_unavailable_without_internals(
    client: TestClient,
    request: pytest.FixtureRequest,
    role_headers: str,
) -> None:
    response = client.get(MODEL_STATUS_URL, headers=request.getfixturevalue(role_headers))

    assert response.status_code == 200
    assert response.json() == {
        "available": False,
        "model_version": None,
        "labels": [],
        "unavailable_reason": "manifest_missing",
        "min_confidence": pytest.approx(0.70),
        "calibrated": False,
    }


def test_model_status_reports_a_loaded_model_without_paths_or_checksums(
    client: TestClient,
    admin_headers: dict[str, str],
    tmp_path: Path,
) -> None:
    model = _real_model(tmp_path, FixedScoreModel([0.2, 0.5, 0.3]))
    app.state.category_model = model
    sha = json.loads(model.manifest_path.read_text(encoding="utf-8"))["artifact"]["sha256"]

    response = client.get(MODEL_STATUS_URL, headers=admin_headers)

    assert response.json() == {
        "available": True,
        "model_version": "stand-in-1",
        "labels": LABELS,
        "unavailable_reason": None,
        "min_confidence": pytest.approx(0.70),
        "calibrated": False,
    }

    for secret in (sha, str(tmp_path), tmp_path.name, ".joblib", "models"):
        assert secret not in response.text


def test_public_health_endpoint_reveals_nothing_about_the_model(
    client: TestClient,
) -> None:
    response = client.get("/api/health")

    assert response.json() == {"status": "healthy", "application": "ResolveAI"}


# ---------------------------------------------------------------------------
# Start-up
# ---------------------------------------------------------------------------


def test_startup_preloads_the_model(tmp_path: Path) -> None:
    application = create_app()
    model = _real_model(tmp_path, FixedScoreModel([0.2, 0.5, 0.3]))
    application.state.category_model = model

    with TestClient(application):
        # Loaded during start-up, before any request.
        assert model._attempted is True
        assert model.status().available is True


def test_startup_succeeds_when_the_model_is_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    application = create_app()
    missing = CategoryModel(
        model_path=tmp_path / MODEL_PATH.name,
        manifest_path=tmp_path / MANIFEST_PATH.name,
    )
    application.state.category_model = missing

    with caplog.at_level(logging.WARNING, logger="app.ml.predictor"):
        with TestClient(application) as test_client:
            health = test_client.get("/api/health")

    assert health.status_code == 200
    assert missing.status().unavailable_reason.value == "manifest_missing"
    assert "AI category model unavailable (manifest_missing)" in caplog.text
    assert str(tmp_path) not in caplog.text
    assert tmp_path.name not in caplog.text


# ---------------------------------------------------------------------------
# Model performance disclaimer
# ---------------------------------------------------------------------------


def test_model_performance_is_labelled_as_a_bitext_benchmark(
    client: TestClient,
    agent_headers: dict[str, str],
) -> None:
    data = client.get("/api/analytics/model-performance", headers=agent_headers).json()

    assert data["benchmark_dataset"] == "Bitext customer-support dataset, held-out test split"
    assert "do not measure" in data["disclaimer"]
    assert "real ResolveAI tickets" in data["disclaimer"]
    assert "not probabilities of being correct" in data["disclaimer"]


def test_model_performance_is_staff_only(
    client: TestClient,
    customer_headers: dict[str, str],
) -> None:
    response = client.get("/api/analytics/model-performance", headers=customer_headers)

    assert response.status_code == 403


def test_analytics_page_shows_the_benchmark_disclaimer() -> None:
    root = Path(__file__).resolve().parents[1] / "frontend"
    page = (root / "analytics.html").read_text(encoding="utf-8")
    script = (root / "js" / "analytics.js").read_text(encoding="utf-8")

    assert 'id="benchmarkDisclaimer"' in page
    assert "Bitext" in page
    assert "data.disclaimer" in script
    assert 'id="modelStatus"' in page
    assert "/api/analytics/model-status" in script


def test_ticket_pages_never_show_raw_low_scores_as_suggestions() -> None:
    root = Path(__file__).resolve().parents[1] / "frontend" / "js"

    for name in ("tickets.js", "dashboard.js"):
        script = (root / name).read_text(encoding="utf-8")

        # Category badges come from the derived suggestion, not the raw label.
        assert "ai_suggestion" in script
        assert "`AI: ${ticket.predicted_category}`" not in script
