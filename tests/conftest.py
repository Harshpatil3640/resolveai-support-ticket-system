
import logging
import secrets
from collections.abc import Callable, Generator
from pathlib import Path
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
import pytest

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.core.config import ALGORITHM, SECRET_KEY
from app.core.roles import UserRole
from app.core.security import hash_password
from app.db.base import Base
from app.db.database import get_db
from app.main import app
from app.ml.predictor import (
    MANIFEST_PATH,
    MODEL_PATH,
    CategoryModel,
    CategoryPrediction,
    ModelStatus,
    UnavailableReason,
)
from app.models import User


TEST_PASSWORD = "StrongPassword123!"


@pytest.fixture(autouse=True)
def reset_login_rate_limiter() -> Generator[None, None, None]:
    """Give every test a fresh login rate limiter on the shared app.

    All TestClient requests come from the same client ("testclient"), so
    without this, failed sign-ins in one test would count against the
    next and the outcome would depend on test order.
    """

    app.state.login_rate_limiter.reset()

    yield

    app.state.login_rate_limiter.reset()


def unavailable_category_model(directory: Path) -> CategoryModel:
    """A category model whose files do not exist, already loaded (quietly).

    Loading it fails with ``manifest_missing``; the warning is suppressed
    here so tests that inspect logs are unaffected.
    """

    model = CategoryModel(
        model_path=directory / MODEL_PATH.name,
        manifest_path=directory / MANIFEST_PATH.name,
    )
    predictor_logger = logging.getLogger("app.ml.predictor")
    previous_level = predictor_logger.level
    predictor_logger.setLevel(logging.ERROR)

    try:
        model.load()
    finally:
        predictor_logger.setLevel(previous_level)

    return model


@pytest.fixture(autouse=True)
def no_category_model(
    tmp_path_factory: pytest.TempPathFactory,
    monkeypatch: pytest.MonkeyPatch,
) -> Generator[CategoryModel, None, None]:
    """Make the AI category model unavailable unless a test installs one.

    Tests never depend on the local (git-ignored) production artifact,
    which CI does not have: the shared app, and any app built with
    ``create_app()``, get a model that is unavailable. Tests that need
    predictions install a tiny model or a fake on ``app.state``.
    """

    missing = tmp_path_factory.getbasetemp() / "no-category-model"
    model = unavailable_category_model(missing)
    original = app.state.category_model

    monkeypatch.setattr("app.main.CategoryModel", lambda: model)
    app.state.category_model = model

    yield model

    app.state.category_model = original


class FakeCategoryModel:
    """Stands in for ``CategoryModel`` in API tests (no scikit-learn).

    Returns a fixed prediction (or None, as an unavailable model does) and
    records what it was asked to classify.
    """

    def __init__(self, prediction: CategoryPrediction | None) -> None:
        self.prediction = prediction
        self.calls: list[dict[str, object]] = []

    def load(self) -> ModelStatus:
        if self.prediction is None:
            return ModelStatus(False, None, (), UnavailableReason.ARTIFACT_MISSING)

        return ModelStatus(True, self.prediction.model_version, ("PAYMENT",), None)

    def predict(self, *, title: object, description: object) -> CategoryPrediction | None:
        self.calls.append({"title": title, "description": description})
        return self.prediction

    # AI reviews (Phase 13D). ``check_status`` is what check_prediction
    # reports; ``labels`` are the model's category labels.
    check_status = "matched_current_model"

    labels: tuple[str, ...] = (
        "ACCOUNT", "CANCEL", "CONTACT", "DELIVERY", "FEEDBACK", "INVOICE",
        "ORDER", "PAYMENT", "REFUND", "SHIPPING", "SUBSCRIPTION",
    )

    def check_prediction(self, **_: object) -> Any:
        from types import SimpleNamespace

        return SimpleNamespace(status=self.check_status)

    def supported_labels(self) -> tuple[str, ...]:
        return self.labels


@pytest.fixture
def fake_category_model() -> Callable[..., FakeCategoryModel]:
    """Factory installing a ``FakeCategoryModel`` on the shared app.

    ``fake_category_model("PAYMENT", 0.95)`` predicts PAYMENT with score
    0.95; ``fake_category_model(None)`` behaves as an unavailable model.
    The autouse ``no_category_model`` fixture restores the app afterwards.
    """

    def _install(
        category: str | None = "PAYMENT",
        score: float = 0.95,
        model_version: str = "test-model-1",
    ) -> FakeCategoryModel:
        prediction = (
            None
            if category is None
            else CategoryPrediction(category, score, model_version)
        )
        fake = FakeCategoryModel(prediction)
        app.state.category_model = fake

        return fake

    return _install


@pytest.fixture
def db_session() -> Generator[Session, None, None]:
    """Provide an isolated in-memory SQLite session for each test."""

    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    # Enable foreign-key enforcement in the test database.
    @event.listens_for(test_engine, "connect")
    def enable_foreign_keys(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    # Create the tables inside the test database.
    Base.metadata.create_all(bind=test_engine)

    TestingSessionLocal = sessionmaker(
        bind=test_engine,
        autoflush=False,
        autocommit=False,
    )

    try:
        with TestingSessionLocal() as session:
            yield session

    finally:
        Base.metadata.drop_all(bind=test_engine)
        test_engine.dispose()


@pytest.fixture
def client(db_session: Session) -> Generator[TestClient, None, None]:
    """Create a test client using an isolated test database."""

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.pop(get_db, None)


@pytest.fixture
def create_user(db_session: Session) -> Callable[..., User]:
    """Factory that persists a user with the given email and role.

    Passing ``role=None`` leaves the model's default role in place.
    """

    def _create_user(
        *,
        email: str,
        role: str | None,
        name: str = "Test User",
        password: str = TEST_PASSWORD,
    ) -> User:
        user = User(
            name=name,
            email=email,
            password_hash=hash_password(password),
        )

        if role is not None:
            user.role = role

        db_session.add(user)
        db_session.commit()
        db_session.refresh(user)

        return user

    return _create_user


@pytest.fixture
def login_headers(client: TestClient) -> Callable[..., dict[str, str]]:
    """Factory that logs a user in and returns bearer auth headers."""

    def _login_headers(
        email: str,
        password: str = TEST_PASSWORD,
    ) -> dict[str, str]:
        response = client.post(
            "/api/auth/login",
            data={"username": email, "password": password},
        )

        assert response.status_code == 200

        token = response.json()["access_token"]

        return {"Authorization": f"Bearer {token}"}

    return _login_headers


@pytest.fixture
def admin_user(create_user: Callable[..., User]) -> User:
    return create_user(
        email="admin@example.test",
        role=UserRole.ADMIN.value,
        name="Test Admin",
    )


@pytest.fixture
def admin_headers(
    admin_user: User,
    login_headers: Callable[..., dict[str, str]],
) -> dict[str, str]:
    return login_headers(admin_user.email)


@pytest.fixture
def agent_user(create_user: Callable[..., User]) -> User:
    """Support agent created with the model's default role ("agent")."""

    return create_user(
        email="agent@example.test",
        role=None,
        name="Test Agent",
    )


@pytest.fixture
def agent_headers(
    agent_user: User,
    login_headers: Callable[..., dict[str, str]],
) -> dict[str, str]:
    return login_headers(agent_user.email)


@pytest.fixture
def customer_user(create_user: Callable[..., User]) -> User:
    return create_user(
        email="customer@example.test",
        role=UserRole.CUSTOMER.value,
        name="Test Customer",
    )


@pytest.fixture
def customer_headers(
    customer_user: User,
    login_headers: Callable[..., dict[str, str]],
) -> dict[str, str]:
    return login_headers(customer_user.email)


@pytest.fixture
def second_customer_user(create_user: Callable[..., User]) -> User:
    return create_user(
        email="customer2@example.test",
        role=UserRole.CUSTOMER.value,
        name="Second Customer",
    )


@pytest.fixture
def second_customer_headers(
    second_customer_user: User,
    login_headers: Callable[..., dict[str, str]],
) -> dict[str, str]:
    return login_headers(second_customer_user.email)


@pytest.fixture
def forge_access_token() -> Callable[..., str]:
    """Factory for correctly signed access tokens with custom claims.

    Starts from a valid claim set; keyword arguments override claims and
    ``omit`` removes them (e.g. to build a legacy token without a
    ``token_version`` claim).
    """

    def _forge(
        *,
        subject: str,
        omit: tuple[str, ...] = (),
        **overrides: Any,
    ) -> str:
        now = datetime.now(timezone.utc)

        claims: dict[str, Any] = {
            "sub": subject,
            "iat": now,
            "exp": now + timedelta(minutes=5),
            "jti": secrets.token_urlsafe(16),
            "token_type": "access",
            "token_version": 0,
        }
        claims.update(overrides)

        for claim in omit:
            claims.pop(claim, None)

        return jwt.encode(claims, SECRET_KEY, algorithm=ALGORITHM)

    return _forge
