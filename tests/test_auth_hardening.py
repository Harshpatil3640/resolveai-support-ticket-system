"""Authentication hardening (Phase 12): timing, robustness, Argon2, audit log.

Timing protection is tested with spies, never with wall-clock times:
every sign-in outcome must run exactly one Argon2 verification. Argon2
concurrency is tested with a slow fake verifier on many threads. Audit
records are captured with a handler on ``resolveai.audit`` and the whole
standard error is checked for secrets. All databases are in memory;
resolveai.db is never used.
"""

import logging
import threading
import time
from collections.abc import Callable

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.core import audit_logging, security
from app.core.audit_logging import AUTH_EVENT, get_audit_logger
from app.core.config import settings
from app.core.security import (
    ARGON2_MAX_CONCURRENCY,
    hash_password,
    verify_dummy_password,
    verify_password,
)
from app.main import app
from app.models import User
from app.services.auth_service import authenticate_user

# The password the conftest user factory gives every account.
TEST_PASSWORD = "StrongPassword123!"


LOGIN_URL = "/api/auth/login"
EMAIL = "hardening.user@example.test"
WRONG = "Wrong-Password-987!"


@pytest.fixture
def account(create_user: Callable[..., User]) -> User:
    return create_user(email=EMAIL, role="agent")


@pytest.fixture
def verify_calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the stored hash every Argon2 verification is run against."""

    calls: list[str] = []
    real = security.password_hasher.verify

    def spy(password: str, hashed: str, *args, **kwargs):
        calls.append(hashed)
        return real(password, hashed, *args, **kwargs)

    monkeypatch.setattr(security.password_hasher, "verify", spy)

    return calls


# ===========================================================================
# Timing-based enumeration protection
# ===========================================================================


def test_dummy_hash_is_a_real_argon2id_hash_computed_once() -> None:
    assert security._DUMMY_PASSWORD_HASH.startswith("$argon2id$")
    assert "m=65536,t=3,p=4" in security._DUMMY_PASSWORD_HASH
    assert security._DUMMY_PASSWORD_HASH is security._DUMMY_PASSWORD_HASH


def test_unknown_account_runs_one_dummy_verification(
    db_session: Session, verify_calls: list[str]
) -> None:
    assert authenticate_user(db_session, "nobody@example.test", WRONG) is None

    assert verify_calls == [security._DUMMY_PASSWORD_HASH]


def test_wrong_password_runs_one_real_verification(
    db_session: Session, account: User, verify_calls: list[str]
) -> None:
    assert authenticate_user(db_session, EMAIL, WRONG) is None

    assert verify_calls == [account.password_hash]


def test_inactive_account_still_verifies_the_password_first(
    db_session: Session, account: User, verify_calls: list[str]
) -> None:
    account.is_active = False
    db_session.commit()

    assert authenticate_user(db_session, EMAIL, TEST_PASSWORD) is None
    assert authenticate_user(db_session, EMAIL, WRONG) is None

    assert verify_calls == [account.password_hash, account.password_hash]


def test_successful_login_runs_exactly_one_verification(
    db_session: Session, account: User, verify_calls: list[str]
) -> None:
    assert authenticate_user(db_session, EMAIL, TEST_PASSWORD) == account

    assert verify_calls == [account.password_hash]


@pytest.mark.parametrize("stored", ["", "not-a-hash", "$2b$12$abcdefghijklmnopqrstuv"])
def test_unrecognised_stored_hash_falls_back_to_the_dummy_hash(
    db_session: Session, account: User, verify_calls: list[str], stored: str
) -> None:
    account.password_hash = stored
    db_session.commit()

    assert authenticate_user(db_session, EMAIL, TEST_PASSWORD) is None

    # One attempt on the stored value (raises inside pwdlib), then the
    # dummy verification that actually spends Argon2 time.
    assert verify_calls == [stored, security._DUMMY_PASSWORD_HASH]


def test_verify_password_returns_false_for_unrecognised_hash() -> None:
    assert verify_password(TEST_PASSWORD, "garbage") is False


def test_verify_dummy_password_is_always_false() -> None:
    assert verify_dummy_password(TEST_PASSWORD) is False
    assert verify_dummy_password("") is False


@pytest.mark.parametrize(
    ("email", "password", "prepare"),
    [
        ("nobody@example.test", WRONG, None),
        (EMAIL, WRONG, None),
        (EMAIL, TEST_PASSWORD, "inactive"),
        (EMAIL, TEST_PASSWORD, "malformed"),
    ],
    ids=["unknown", "wrong-password", "inactive", "malformed-hash"],
)
def test_every_failure_gets_the_same_401(
    client: TestClient,
    db_session: Session,
    account: User,
    email: str,
    password: str,
    prepare: str | None,
) -> None:
    if prepare == "inactive":
        account.is_active = False
    elif prepare == "malformed":
        account.password_hash = "corrupted-hash-value"
    db_session.commit()

    response = client.post(LOGIN_URL, data={"username": email, "password": password})

    assert response.status_code == 401
    assert response.json() == {"detail": "Incorrect email or password."}
    assert response.headers["www-authenticate"] == "Bearer"


# ===========================================================================
# Argon2 concurrency
# ===========================================================================


def test_default_concurrency_is_conservative() -> None:
    assert ARGON2_MAX_CONCURRENCY == settings.password_hash_max_concurrency
    assert settings.password_hash_max_concurrency == 4


@pytest.fixture
def slow_argon2(monkeypatch: pytest.MonkeyPatch):
    """Replace Argon2 with a slow fake that records peak concurrency."""

    state = {"active": 0, "peak": 0, "calls": 0}
    lock = threading.Lock()

    def slow(*_args, **_kwargs):
        with lock:
            state["active"] += 1
            state["calls"] += 1
            state["peak"] = max(state["peak"], state["active"])

        time.sleep(0.05)

        with lock:
            state["active"] -= 1

        return False

    monkeypatch.setattr(security.password_hasher, "verify", slow)
    monkeypatch.setattr(security.password_hasher, "hash", lambda *_a, **_k: slow() or "h")
    monkeypatch.setattr(security, "_argon2_slots", threading.BoundedSemaphore(2))

    return state


def _run_threads(count: int, action: Callable[[int], object]) -> None:
    barrier = threading.Barrier(count)

    def worker(index: int) -> None:
        barrier.wait()
        action(index)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(timeout=30)


def test_concurrent_verifications_never_exceed_the_limit(slow_argon2: dict) -> None:
    _run_threads(20, lambda _i: verify_password("x", "$argon2id$stored"))

    assert slow_argon2["calls"] == 20
    assert slow_argon2["peak"] == 2


def test_unknown_and_wrong_password_share_the_same_limit(slow_argon2: dict) -> None:
    def mixed(index: int) -> None:
        if index % 3 == 0:
            verify_dummy_password("x")
        elif index % 3 == 1:
            verify_password("x", "$argon2id$stored")
        else:
            hash_password("new-password-value")

    _run_threads(30, mixed)

    assert slow_argon2["calls"] == 30
    assert slow_argon2["peak"] == 2


def test_concurrent_logins_never_exceed_the_argon2_limit(
    slow_argon2: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Through the real login route: unknown accounts on many threads."""

    from app.core.rate_limit import LoginRateLimiter
    import dataclasses

    original = app.state.login_rate_limiter
    app.state.login_rate_limiter = LoginRateLimiter.from_settings(
        dataclasses.replace(settings, login_rate_limit_enabled=False)
    )

    # No database: every account is unknown, so only dummy verifications run.
    import app.api.routes.auth as auth_routes

    def unknown_account(**kwargs) -> None:
        verify_dummy_password(kwargs["password"])

    monkeypatch.setattr(auth_routes, "authenticate_user", unknown_account)
    statuses: list[int] = []

    try:
        clients = [TestClient(app) for _ in range(12)]
        _run_threads(
            12,
            lambda i: statuses.append(
                clients[i]
                .post(LOGIN_URL, data={"username": f"u{i}@x.test", "password": "x"})
                .status_code
            ),
        )
    finally:
        app.state.login_rate_limiter = original

    assert statuses == [401] * 12
    assert slow_argon2["calls"] == 12
    assert slow_argon2["peak"] == 2


def test_slot_is_released_when_argon2_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(security, "_argon2_slots", slots)

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated")

    monkeypatch.setattr(security.password_hasher, "verify", boom)

    for _ in range(3):
        with pytest.raises(RuntimeError):
            verify_password("x", "$argon2id$stored")

    assert slots.acquire(blocking=False)
    slots.release()


# ===========================================================================
# Authentication audit log
# ===========================================================================


class _Collect(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


@pytest.fixture
def auth_records():
    collected = _Collect()
    logger = get_audit_logger()
    logger.addHandler(collected)

    yield collected.records

    logger.removeHandler(collected)


def _events(records: list[logging.LogRecord]) -> list[dict]:
    return [r.auth_event for r in records if hasattr(r, AUTH_EVENT)]


def _login(client: TestClient, email: str, password: str):
    return client.post(LOGIN_URL, data={"username": email, "password": password})


def test_login_success_records_only_the_user_id(
    client: TestClient, account: User, auth_records: list
) -> None:
    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200

    assert _events(auth_records) == [{"action": "login.success", "user_id": account.id}]
    [record] = auth_records
    assert record.levelno == logging.INFO
    assert record.getMessage() == f"auth_event action=login.success user_id={account.id}"


@pytest.mark.parametrize("email", [EMAIL, "nobody@example.test"])
def test_login_failure_records_digest_and_client_only(
    client: TestClient, account: User, auth_records: list, email: str
) -> None:
    assert _login(client, email, WRONG).status_code == 401

    digest = app.state.login_rate_limiter.account_digest(email)

    # testclient is not an IP address, so the client is logged as unknown.
    assert _events(auth_records) == [
        {"action": "login.failure", "account_digest": digest, "client": "unknown"}
    ]


def test_failures_for_known_and_unknown_accounts_look_alike(
    client: TestClient, db_session: Session, account: User, auth_records: list
) -> None:
    _login(client, EMAIL, WRONG)
    _login(client, "nobody@example.test", WRONG)
    account.is_active = False
    db_session.commit()
    _login(client, EMAIL, TEST_PASSWORD)

    events = _events(auth_records)

    assert [set(e) for e in events] == [{"action", "account_digest", "client"}] * 3
    assert {e["action"] for e in events} == {"login.failure"}


def test_ip_clients_are_logged_by_address(
    db_session: Session, account: User, auth_records: list
) -> None:
    from app.db.database import get_db

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db

    try:
        with TestClient(app, client=("2001:db8:5:6::77", 1)) as v6:
            _login(v6, EMAIL, WRONG)
        with TestClient(app, client=("203.0.113.9", 1)) as v4:
            _login(v4, EMAIL, WRONG)
    finally:
        app.dependency_overrides.pop(get_db, None)

    assert [e["client"] for e in _events(auth_records)] == [
        "2001:db8:5:6::/64",
        "203.0.113.9",
    ]
    assert auth_records[0].getMessage().endswith('client="2001:db8:5:6::/64"')


def test_rate_limited_event_records_limit_type(
    client: TestClient, account: User, auth_records: list
) -> None:
    for _ in range(5):
        _login(client, EMAIL, WRONG)

    assert _login(client, EMAIL, WRONG).status_code == 429

    event = _events(auth_records)[-1]

    assert event == {
        "action": "login.rate_limited",
        "limit": "pair",
        "retry_after": 300,
        "account_digest": app.state.login_rate_limiter.account_digest(EMAIL),
        "client": "unknown",
    }


def test_logout_event_records_the_user_id(
    client: TestClient, account: User, auth_records: list
) -> None:
    token = _login(client, EMAIL, TEST_PASSWORD).json()["access_token"]

    response = client.post(
        "/api/auth/logout", headers={"Authorization": f"Bearer {token}"}
    )

    assert response.status_code == 200
    assert _events(auth_records)[-1] == {"action": "logout", "user_id": account.id}


def test_failed_logout_is_not_logged(client: TestClient, auth_records: list) -> None:
    response = client.post("/api/auth/logout", headers={"Authorization": "Bearer nope"})

    assert response.status_code == 401
    assert _events(auth_records) == []


def test_authentication_logs_never_contain_secrets(
    client: TestClient,
    db_session: Session,
    account: User,
    capsys: pytest.CaptureFixture,
) -> None:
    capsys.readouterr()

    token = _login(client, EMAIL, TEST_PASSWORD).json()["access_token"]
    client.post("/api/auth/logout", headers={"Authorization": f"Bearer {token}"})

    for _ in range(6):
        _login(client, EMAIL, WRONG)
    _login(client, "Unknown.Person@Example.Test", WRONG)

    captured = capsys.readouterr()
    output = captured.err + captured.out
    lines = [line for line in output.splitlines() if "auth_event" in line]

    # success, logout, 5 failures, 1 rate-limited, 1 unknown-account failure
    assert len(lines) == 9
    db_session.refresh(account)

    for secret in (
        TEST_PASSWORD,
        WRONG,
        token,
        token.split(".")[2],
        EMAIL,
        "hardening.user",
        "unknown.person",
        "Unknown.Person",
        account.password_hash,
        account.password_hash.split("$")[-1],
        settings.secret_key,
    ):
        assert secret not in output


@pytest.mark.parametrize(
    ("emit", "expected"),
    [
        (
            lambda: audit_logging.log_login_failure(
                account_digest="victim@example.test", client="victim@example.test"
            ),
            {"action": "login.failure", "account_digest": "unrecognised", "client": "unknown"},
        ),
        (
            lambda: audit_logging.log_login_rate_limited(
                limited_by=("pair", "password=hunter2"),
                retry_after="soon",
                account_digest="A" * 32,
                client="1.2.3.4\nforged",
            ),
            {
                "action": "login.rate_limited",
                "limit": "pair",
                "retry_after": None,
                "account_digest": "unrecognised",
                "client": "unknown",
            },
        ),
        (
            lambda: audit_logging.log_login_success(user_id="5"),
            {"action": "login.success", "user_id": None},
        ),
        (
            lambda: audit_logging.log_logout(user_id=True),
            {"action": "logout", "user_id": None},
        ),
    ],
    ids=["failure", "rate-limited", "success", "logout"],
)
def test_auth_helpers_never_echo_unexpected_values(
    auth_records: list, emit, expected: dict
) -> None:
    emit()

    assert _events(auth_records) == [expected]
    assert "hunter2" not in auth_records[0].getMessage()
    assert "victim" not in auth_records[0].getMessage()
