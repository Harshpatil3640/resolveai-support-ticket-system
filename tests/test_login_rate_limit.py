"""Login rate limiting (Phase 12): the limiter itself and POST /api/auth/login.

Unit tests drive ``LoginRateLimiter`` with a fake monotonic clock, so
window expiry is exact and no test sleeps. API tests replace the shared
application's limiter with one on a fake clock and send requests from
chosen client addresses (TestClient's ``client``). Spies prove that a
refused attempt never reaches authentication, the database or Argon2.
All databases are in memory; resolveai.db is never used.
"""

import dataclasses
import threading
from collections.abc import Callable, Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import event
from sqlalchemy.orm import Session

import app.api.routes.auth as auth_routes
from app.core import rate_limit, security
from app.core.config import SECRET_KEY, settings
from app.core.rate_limit import (
    ACCOUNT,
    DEFAULT_MAX_TRACKED_KEYS,
    IP,
    PAIR,
    LoginRateLimiter,
    account_digest,
    client_ip_key,
    derive_digest_key,
)
from app.core.settings import (
    DEFAULT_LOGIN_RATE_LIMIT_ACCOUNT_MAX_ATTEMPTS,
    DEFAULT_LOGIN_RATE_LIMIT_IP_MAX_ATTEMPTS,
    DEFAULT_LOGIN_RATE_LIMIT_MAX_ATTEMPTS,
    DEFAULT_LOGIN_RATE_LIMIT_WINDOW_SECONDS,
)
from app.db.database import get_db
from app.main import RATE_LIMIT_DISABLED_WARNING, app, create_app
from app.models import User

# The password the conftest user factory gives every account.
TEST_PASSWORD = "StrongPassword123!"


LOGIN_URL = "/api/auth/login"
KEY = derive_digest_key("unit-test-secret-key-that-is-long-enough")
WINDOW = 300


class FakeClock:
    """A controllable monotonic clock."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _limiter(
    clock: FakeClock | None = None,
    *,
    pair: int = 5,
    ip: int = 20,
    account: int = 20,
    window: float = WINDOW,
    max_keys: int = DEFAULT_MAX_TRACKED_KEYS,
    enabled: bool = True,
) -> LoginRateLimiter:
    return LoginRateLimiter(
        pair_max_attempts=pair,
        ip_max_attempts=ip,
        account_max_attempts=account,
        window_seconds=window,
        digest_key=KEY,
        enabled=enabled,
        max_tracked_keys=max_keys,
        clock=clock or FakeClock(),
    )


def _digest(email: str) -> str:
    return account_digest(email, KEY)


# ===========================================================================
# Identifiers
# ===========================================================================


def test_account_digest_is_normalised_keyed_and_not_the_email() -> None:
    digest = _digest("Victim@Example.Test")

    assert digest == _digest("  victim@example.test ")
    assert len(digest) == 32
    assert "victim" not in digest
    assert digest != account_digest("victim@example.test", derive_digest_key("x" * 32))
    assert digest != _digest("other@example.test")


def test_digest_key_is_derived_and_is_not_the_secret() -> None:
    key = derive_digest_key(SECRET_KEY)

    assert key == derive_digest_key(SECRET_KEY)
    assert SECRET_KEY.encode() not in key
    assert len(key) == 32


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("203.0.113.7", "203.0.113.7"),
        ("::ffff:203.0.113.7", "203.0.113.7"),
        ("2001:db8:1:2:aaaa:bbbb:cccc:dddd", "2001:db8:1:2::/64"),
        ("2001:db8:1:2::1", "2001:db8:1:2::/64"),
        ("fe80::1%eth0", "fe80::/64"),
        ("testclient", "host:testclient"),
        (None, "unknown"),
        ("", "unknown"),
        ("bad host\nname", "unknown"),
        ("x" * 200, "unknown"),
    ],
)
def test_client_ip_key(host: str | None, expected: str) -> None:
    assert client_ip_key(host) == expected


def test_ipv6_addresses_in_one_64_share_a_bucket() -> None:
    limiter = _limiter(ip=2, pair=100)
    first = client_ip_key("2001:db8:1:2::1")
    second = client_ip_key("2001:db8:1:2:ffff::9")
    other = client_ip_key("2001:db8:1:3::1")

    assert limiter.reserve(first, _digest("a@x.test")).allowed
    assert limiter.reserve(second, _digest("b@x.test")).allowed

    refused = limiter.reserve(first, _digest("c@x.test"))

    assert not refused.allowed
    assert refused.limited_by == (IP,)
    assert limiter.reserve(other, _digest("c@x.test")).allowed


# ===========================================================================
# Limiter unit tests (fake clock)
# ===========================================================================


def test_first_attempt_is_allowed_and_counted() -> None:
    limiter = _limiter()

    decision = limiter.reserve("203.0.113.1", _digest("a@x.test"))

    assert decision.allowed
    assert decision.retry_after == 0
    assert decision.limited_by == ()
    assert limiter.tracked_keys() == 3


def test_attempts_up_to_the_limit_are_allowed_and_the_next_is_refused() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)
    digest = _digest("a@x.test")

    for _ in range(5):
        assert limiter.reserve("203.0.113.1", digest).allowed

    clock.advance(40)
    refused = limiter.reserve("203.0.113.1", digest)

    assert not refused.allowed
    assert refused.limited_by == (PAIR,)
    assert refused.retry_after == WINDOW - 40


def test_refused_attempts_are_not_counted() -> None:
    limiter = _limiter(pair=1, ip=3)
    digest = _digest("a@x.test")

    assert limiter.reserve("203.0.113.1", digest).allowed

    for _ in range(10):
        assert not limiter.reserve("203.0.113.1", digest).allowed

    # The IP bucket holds only the one counted attempt.
    assert limiter.reserve("203.0.113.1", _digest("b@x.test")).allowed
    assert limiter.reserve("203.0.113.1", _digest("c@x.test")).allowed


def test_window_expires_exactly_after_window_seconds() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, pair=2)
    digest = _digest("a@x.test")

    limiter.reserve("203.0.113.1", digest)
    clock.advance(100)
    limiter.reserve("203.0.113.1", digest)

    # The window started with the first attempt.
    clock.advance(WINDOW - 100 - 0.5)
    refused = limiter.reserve("203.0.113.1", digest)
    assert not refused.allowed
    assert refused.retry_after == 1

    clock.advance(0.5)
    assert limiter.reserve("203.0.113.1", digest).allowed


def test_retry_after_is_rounded_up_and_at_least_one_second() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, pair=1)
    digest = _digest("a@x.test")
    limiter.reserve("203.0.113.1", digest)

    clock.advance(WINDOW - 10.2)
    assert limiter.reserve("203.0.113.1", digest).retry_after == 11

    clock.advance(10.1999)
    assert limiter.reserve("203.0.113.1", digest).retry_after == 1


def test_retry_after_is_the_longest_wait_among_full_buckets() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, pair=3, account=3)
    digest = _digest("victim@x.test")

    # The account bucket fills first, from other clients, at t=0..2.
    limiter.reserve("198.51.100.1", digest)
    clock.advance(100)
    limiter.reserve("198.51.100.2", digest)
    limiter.reserve("198.51.100.3", digest)

    # A new client's pair bucket is not full: only the account limit applies.
    refused = limiter.reserve("203.0.113.9", digest)
    assert refused.limited_by == (ACCOUNT,)
    assert refused.retry_after == WINDOW - 100

    # Fill a pair bucket that starts later than the account bucket.
    clock.advance(WINDOW - 100)  # account bucket expires now
    for _ in range(3):
        assert limiter.reserve("203.0.113.9", digest).allowed

    clock.advance(50)
    refused = limiter.reserve("203.0.113.9", digest)
    assert set(refused.limited_by) == {PAIR, ACCOUNT}
    assert refused.retry_after == WINDOW - 50


def test_retry_after_covers_both_buckets_when_two_are_full() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, pair=2, ip=3)
    a, b = _digest("a@x.test"), _digest("b@x.test")

    limiter.reserve("203.0.113.1", b)  # IP window starts at t=0
    clock.advance(60)
    limiter.reserve("203.0.113.1", a)  # pair(a) window starts at t=60
    limiter.reserve("203.0.113.1", a)

    clock.advance(10)
    refused = limiter.reserve("203.0.113.1", a)

    assert refused.limited_by == (PAIR, IP)
    # pair expires at 360, ip at 300: the attempt waits for both.
    assert refused.retry_after == 360 - 70


def test_ip_and_account_counters_are_independent() -> None:
    limiter = _limiter(pair=100, ip=3, account=3)

    # One IP, many accounts: the IP limit trips.
    for index in range(3):
        assert limiter.reserve("203.0.113.1", _digest(f"u{index}@x.test")).allowed

    refused = limiter.reserve("203.0.113.1", _digest("new@x.test"))
    assert refused.limited_by == (IP,)

    # Many IPs, one account: the account limit trips.
    target = _digest("target@x.test")
    for index in range(3):
        assert limiter.reserve(f"198.51.100.{index}", target).allowed

    refused = limiter.reserve("198.51.100.200", target)
    assert refused.limited_by == (ACCOUNT,)

    # Unrelated client and account are unaffected.
    assert limiter.reserve("192.0.2.1", _digest("free@x.test")).allowed


def test_pair_counters_are_independent() -> None:
    limiter = _limiter(pair=2)
    a, b = _digest("a@x.test"), _digest("b@x.test")

    limiter.reserve("203.0.113.1", a)
    limiter.reserve("203.0.113.1", a)

    assert not limiter.reserve("203.0.113.1", a).allowed
    assert limiter.reserve("203.0.113.1", b).allowed
    assert limiter.reserve("203.0.113.2", a).allowed


def test_success_clears_only_the_pair_bucket() -> None:
    limiter = _limiter(pair=3, ip=5, account=5)
    digest = _digest("a@x.test")

    for _ in range(2):
        limiter.reserve("203.0.113.1", digest)

    success = limiter.reserve("203.0.113.1", digest)
    limiter.record_success(success.reservation)

    # The pair bucket is gone: three new attempts fit again.
    for _ in range(3):
        assert limiter.reserve("203.0.113.1", digest).allowed

    # The two earlier failures still count against the IP and the account
    # (2 + 3 = 5): one more attempt from this IP is refused...
    assert limiter.reserve("203.0.113.1", _digest("b@x.test")).limited_by == (IP,)
    # ...and one more for this account from another IP.
    assert limiter.reserve("198.51.100.1", digest).limited_by == (ACCOUNT,)


def test_successful_sign_ins_never_use_up_the_independent_limits() -> None:
    limiter = _limiter(pair=2, ip=2, account=2)
    digest = _digest("a@x.test")

    for _ in range(50):
        decision = limiter.reserve("203.0.113.1", digest)
        assert decision.allowed
        limiter.record_success(decision.reservation)


def test_release_returns_the_reservation_everywhere() -> None:
    limiter = _limiter(pair=1, ip=1, account=1)
    digest = _digest("a@x.test")

    decision = limiter.reserve("203.0.113.1", digest)
    limiter.release(decision.reservation)

    assert limiter.reserve("203.0.113.1", digest).allowed


def test_expired_keys_are_removed() -> None:
    clock = FakeClock()
    limiter = _limiter(clock)

    for index in range(10):
        limiter.reserve(f"203.0.113.{index}", _digest(f"u{index}@x.test"))

    assert limiter.tracked_keys() == 30

    clock.advance(WINDOW - 1)
    limiter.reserve("192.0.2.1", _digest("late@x.test"))
    assert limiter.tracked_keys() == 33

    clock.advance(1)
    assert limiter.tracked_keys() == 3

    clock.advance(WINDOW)
    assert limiter.tracked_keys() == 0


def test_storage_never_exceeds_max_tracked_keys() -> None:
    limiter = _limiter(max_keys=30, ip=10_000, account=10_000)

    for index in range(500):
        assert limiter.reserve(f"10.0.{index // 250}.{index % 250}", _digest(
            f"u{index}@x.test"
        )).allowed
        assert len(limiter._buckets) <= 30

    assert limiter.tracked_keys() <= 30


def test_eviction_removes_the_oldest_buckets_first() -> None:
    clock = FakeClock()
    limiter = _limiter(clock, max_keys=6, pair=1)
    old = _digest("old@x.test")

    limiter.reserve("203.0.113.1", old)
    clock.advance(1)
    limiter.reserve("203.0.113.2", _digest("mid@x.test"))
    assert not limiter.reserve("203.0.113.1", old).allowed

    clock.advance(1)
    limiter.reserve("203.0.113.3", _digest("new@x.test"))  # evicts "old"

    assert limiter.tracked_keys() == 6
    assert limiter.reserve("203.0.113.1", old).allowed


def test_eviction_never_drops_the_buckets_being_reserved() -> None:
    limiter = _limiter(max_keys=4, pair=10, ip=10, account=10)
    digest = _digest("a@x.test")

    limiter.reserve("203.0.113.1", digest)  # 3 buckets, oldest of all
    limiter.reserve("203.0.113.1", _digest("b@x.test"))  # 2 new ones: evicts 1

    # The oldest bucket that is not part of this attempt was evicted; the
    # shared IP bucket (oldest overall) was kept and counted twice.
    assert (PAIR, "203.0.113.1", digest) not in limiter._buckets
    assert limiter._buckets[(IP, "203.0.113.1")].count == 2
    assert limiter.tracked_keys() == 4


def test_disabled_limiter_allows_everything_and_stores_nothing() -> None:
    limiter = _limiter(enabled=False, pair=1, ip=1, account=1)

    for _ in range(20):
        decision = limiter.reserve("203.0.113.1", _digest("a@x.test"))
        assert decision.allowed
        limiter.record_success(decision.reservation)
        limiter.release(decision.reservation)

    assert limiter.tracked_keys() == 0


def test_reset_forgets_everything() -> None:
    limiter = _limiter(pair=1)
    digest = _digest("a@x.test")
    limiter.reserve("203.0.113.1", digest)

    limiter.reset()

    assert limiter.tracked_keys() == 0
    assert limiter.reserve("203.0.113.1", digest).allowed


@pytest.mark.parametrize(
    "overrides",
    [
        {"pair_max_attempts": 0},
        {"ip_max_attempts": -1},
        {"account_max_attempts": True},
        {"window_seconds": 0},
        {"max_tracked_keys": 2},
        {"digest_key": b""},
    ],
)
def test_invalid_limiter_arguments_are_rejected(overrides: dict) -> None:
    options = {
        "pair_max_attempts": 5,
        "ip_max_attempts": 20,
        "account_max_attempts": 20,
        "window_seconds": 300,
        "digest_key": KEY,
    }
    options.update(overrides)

    with pytest.raises(ValueError):
        LoginRateLimiter(**options)


def test_from_settings_uses_the_configured_values() -> None:
    configured = dataclasses.replace(
        settings,
        login_rate_limit_max_attempts=7,
        login_rate_limit_ip_max_attempts=30,
        login_rate_limit_account_max_attempts=40,
        login_rate_limit_window_seconds=60,
        login_rate_limit_enabled=False,
    )

    limiter = LoginRateLimiter.from_settings(configured)

    assert limiter._limits == {PAIR: 7, IP: 30, ACCOUNT: 40}
    assert limiter.window_seconds == 60
    assert limiter.enabled is False
    assert limiter.max_tracked_keys == DEFAULT_MAX_TRACKED_KEYS
    assert limiter.account_digest("a@x.test") == account_digest(
        "a@x.test", derive_digest_key(SECRET_KEY)
    )


# ---------------------------------------------------------------------------
# Concurrency
# ---------------------------------------------------------------------------


def _race(count: int, action: Callable[[int], object]) -> list[object]:
    """Run ``action(i)`` on ``count`` threads released at the same moment."""

    barrier = threading.Barrier(count)
    results: list[object] = [None] * count

    def worker(index: int) -> None:
        barrier.wait()
        results[index] = action(index)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join(timeout=30)

    return results


def test_fifty_concurrent_reservations_pass_exactly_the_limit() -> None:
    limiter = _limiter(pair=5)
    digest = _digest("a@x.test")

    results = _race(50, lambda _i: limiter.reserve("203.0.113.1", digest))
    allowed = [r for r in results if r.allowed]

    assert len(allowed) == 5
    assert all(r.limited_by == (PAIR,) for r in results if not r.allowed)
    assert limiter._buckets[(PAIR, "203.0.113.1", digest)].count == 5


def test_concurrent_reservations_respect_every_dimension() -> None:
    limiter = _limiter(pair=1_000, ip=7, account=1_000)

    results = _race(
        50,
        lambda i: limiter.reserve("203.0.113.1", _digest(f"u{i}@x.test")),
    )

    assert sum(1 for r in results if r.allowed) == 7
    assert limiter._buckets[(IP, "203.0.113.1")].count == 7


def test_concurrent_success_and_failure_keep_counts_consistent() -> None:
    limiter = _limiter(pair=1_000, ip=1_000, account=1_000)
    digest = _digest("a@x.test")

    def attempt(index: int) -> None:
        decision = limiter.reserve("203.0.113.1", digest)

        if index % 2:
            limiter.release(decision.reservation)

    _race(50, attempt)

    # 25 failures kept, 25 released.
    assert limiter._buckets[(IP, "203.0.113.1")].count == 25
    assert limiter._buckets[(ACCOUNT, digest)].count == 25


def test_forwarded_headers_are_never_parsed_by_the_application() -> None:
    for module in (rate_limit, auth_routes):
        code = open(module.__file__, encoding="utf-8").read()

        assert "request.headers" not in code
        assert ".get(\"x-forwarded" not in code.lower()


# ===========================================================================
# POST /api/auth/login
# ===========================================================================


EMAIL = "rate.user@example.test"


@pytest.fixture
def clock() -> Generator[FakeClock, None, None]:
    """Replace the shared app's limiter with a default one on a fake clock.

    (pytest's monkeypatch cannot restore Starlette's ``State`` attributes,
    so the original limiter is restored here.)
    """

    fake = FakeClock()
    original = app.state.login_rate_limiter
    app.state.login_rate_limiter = LoginRateLimiter.from_settings(settings, clock=fake)

    yield fake

    app.state.login_rate_limiter = original


@pytest.fixture
def account(create_user: Callable[..., User]) -> User:
    return create_user(email=EMAIL, role="agent")


@pytest.fixture
def client_from(
    db_session: Session,
) -> Generator[Callable[[str], TestClient], None, None]:
    """Factory of TestClients connecting from a given client address."""

    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    clients: list[TestClient] = []

    def _make(host: str) -> TestClient:
        made = TestClient(app, client=(host, 50000))
        clients.append(made)
        return made

    yield _make

    for made in clients:
        made.close()

    app.dependency_overrides.pop(get_db, None)


def _login(client: TestClient, email: str, password: str):
    return client.post(LOGIN_URL, data={"username": email, "password": password})


@pytest.fixture
def spies(monkeypatch: pytest.MonkeyPatch, db_session: Session) -> dict[str, int]:
    """Count authentication calls, Argon2 operations and SQL statements."""

    counts = {"authenticate": 0, "argon2": 0, "sql": 0}
    real_authenticate = auth_routes.authenticate_user
    real_verify = security.password_hasher.verify

    def authenticate(*args, **kwargs):
        counts["authenticate"] += 1
        return real_authenticate(*args, **kwargs)

    def verify(*args, **kwargs):
        counts["argon2"] += 1
        return real_verify(*args, **kwargs)

    def count_sql(*_args, **_kwargs):
        counts["sql"] += 1

    monkeypatch.setattr(auth_routes, "authenticate_user", authenticate)
    monkeypatch.setattr(security.password_hasher, "verify", verify)

    engine = db_session.get_bind()
    event.listen(engine, "before_cursor_execute", count_sql)

    yield counts

    event.remove(engine, "before_cursor_execute", count_sql)


def test_defaults_match_the_documented_configuration() -> None:
    assert DEFAULT_LOGIN_RATE_LIMIT_MAX_ATTEMPTS == 5
    assert DEFAULT_LOGIN_RATE_LIMIT_WINDOW_SECONDS == 300
    assert DEFAULT_LOGIN_RATE_LIMIT_IP_MAX_ATTEMPTS == 20
    assert DEFAULT_LOGIN_RATE_LIMIT_ACCOUNT_MAX_ATTEMPTS == 20
    assert DEFAULT_MAX_TRACKED_KEYS == 10_000


def test_application_has_an_enabled_limiter_by_default() -> None:
    limiter = app.state.login_rate_limiter

    assert isinstance(limiter, LoginRateLimiter)
    assert limiter.enabled is True


def test_each_application_gets_its_own_limiter() -> None:
    assert create_app().state.login_rate_limiter is not create_app().state.login_rate_limiter


def test_valid_login_still_works(client: TestClient, account: User, clock) -> None:
    response = _login(client, EMAIL, TEST_PASSWORD)

    assert response.status_code == 200
    assert response.json()["token_type"] == "bearer"
    assert "retry-after" not in response.headers


@pytest.mark.parametrize("email", [EMAIL, "nobody@example.test"])
def test_sixth_failed_attempt_returns_429(
    client: TestClient, account: User, clock, email: str
) -> None:
    for _ in range(5):
        response = _login(client, email, "Wrong-Password-123")
        assert response.status_code == 401
        assert response.json() == {"detail": "Incorrect email or password."}

    response = _login(client, email, "Wrong-Password-123")

    assert response.status_code == 429
    assert response.json() == {
        "detail": "Too many sign-in attempts. Please try again later."
    }
    assert response.headers["retry-after"] == "300"


def test_retry_after_is_a_valid_delay_in_seconds(
    client: TestClient, account: User, clock: FakeClock
) -> None:
    for _ in range(5):
        _login(client, EMAIL, "Wrong-Password-123")
        clock.advance(10)

    response = _login(client, EMAIL, "Wrong-Password-123")
    retry_after = response.headers["retry-after"]

    assert retry_after.isdigit()
    # The window began with the first failure, 50 seconds ago.
    assert int(retry_after) == 250


def test_correct_password_is_refused_while_limited(
    client: TestClient, account: User, clock, spies: dict[str, int]
) -> None:
    for _ in range(5):
        _login(client, EMAIL, "Wrong-Password-123")

    spies.update(authenticate=0, argon2=0, sql=0)

    response = _login(client, EMAIL, TEST_PASSWORD)

    assert response.status_code == 429
    assert "access_token" not in response.text
    assert spies == {"authenticate": 0, "argon2": 0, "sql": 0}


def test_unknown_and_known_accounts_get_identical_429_responses(
    client: TestClient, account: User, clock
) -> None:
    responses = {}

    for email in (EMAIL, "nobody@example.test"):
        for _ in range(5):
            _login(client, email, "Wrong-Password-123")

        responses[email] = _login(client, email, "Wrong-Password-123")

    known, unknown = responses[EMAIL], responses["nobody@example.test"]

    assert known.status_code == unknown.status_code == 429
    assert known.content == unknown.content
    assert known.headers["retry-after"] == unknown.headers["retry-after"]
    assert sorted(known.headers.keys()) == sorted(unknown.headers.keys())


def test_ip_limit_applies_across_accounts(
    client_from: Callable[[str], TestClient], account: User, clock
) -> None:
    attacker = client_from("203.0.113.66")

    for index in range(20):
        response = _login(attacker, f"user{index}@example.test", "Wrong-Password-1")
        assert response.status_code == 401

    response = _login(attacker, "user99@example.test", "Wrong-Password-1")
    assert response.status_code == 429

    # The real user, from elsewhere, is unaffected.
    assert _login(client_from("198.51.100.7"), EMAIL, TEST_PASSWORD).status_code == 200


def test_account_limit_applies_across_ips(
    client_from: Callable[[str], TestClient], account: User, clock
) -> None:
    for index in range(20):
        client = client_from(f"198.51.100.{index + 1}")
        assert _login(client, EMAIL, "Wrong-Password-1").status_code == 401

    fresh = client_from("192.0.2.50")

    assert _login(fresh, EMAIL, "Wrong-Password-1").status_code == 429
    assert _login(fresh, EMAIL, TEST_PASSWORD).status_code == 429
    # Another account from the same new IP is not limited.
    assert _login(fresh, "someone@example.test", "Wrong-Password-1").status_code == 401


def test_email_case_and_spaces_do_not_bypass_the_limit(
    client: TestClient, account: User, clock
) -> None:
    variants = [EMAIL, EMAIL.upper(), f"  {EMAIL}", f"{EMAIL} ", "Rate.User@Example.Test"]

    for variant in variants:
        assert _login(client, variant, "Wrong-Password-1").status_code == 401

    assert _login(client, EMAIL.title(), "Wrong-Password-1").status_code == 429


def test_successful_login_clears_the_pair_bucket(
    client: TestClient, account: User, clock
) -> None:
    for _ in range(4):
        _login(client, EMAIL, "Wrong-Password-1")

    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200

    # Five new failures fit in a fresh pair bucket...
    for _ in range(5):
        assert _login(client, EMAIL, "Wrong-Password-1").status_code == 401

    # ...and the sixth is refused again.
    assert _login(client, EMAIL, "Wrong-Password-1").status_code == 429


def test_successful_login_keeps_the_independent_counters(
    client: TestClient, account: User, clock
) -> None:
    limiter = app.state.login_rate_limiter
    digest = limiter.account_digest(EMAIL)

    for _ in range(4):
        _login(client, EMAIL, "Wrong-Password-1")

    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200

    assert limiter._buckets[(IP, "host:testclient")].count == 4
    assert limiter._buckets[(ACCOUNT, digest)].count == 4
    assert (PAIR, "host:testclient", digest) not in limiter._buckets


def test_limit_recovers_after_the_window(
    client: TestClient, account: User, clock: FakeClock
) -> None:
    for _ in range(5):
        _login(client, EMAIL, "Wrong-Password-1")

    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 429

    clock.advance(DEFAULT_LOGIN_RATE_LIMIT_WINDOW_SECONDS)

    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200


def test_many_successful_logins_are_never_limited(
    client: TestClient, account: User, clock
) -> None:
    for _ in range(30):
        assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200


def test_server_errors_release_their_reservations(
    client: TestClient, account: User, clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sqlalchemy.exc import OperationalError

    def failing(**_kwargs):
        raise OperationalError("SELECT", {}, Exception("simulated"))

    real = auth_routes.authenticate_user
    monkeypatch.setattr(auth_routes, "authenticate_user", failing)

    for _ in range(10):
        assert _login(client, EMAIL, TEST_PASSWORD).status_code == 500

    limiter = app.state.login_rate_limiter
    assert all(bucket.count == 0 for bucket in limiter._buckets.values())

    # Ten server errors did not lock the account (the pair limit is 5).
    monkeypatch.setattr(auth_routes, "authenticate_user", real)
    assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200


def test_rate_limiting_can_be_disabled(
    db_session: Session, create_user: Callable[..., User], caplog
) -> None:
    create_user(email=EMAIL, role="agent")
    disabled = create_app(dataclasses.replace(settings, login_rate_limit_enabled=False))

    def override_get_db():
        yield db_session

    disabled.dependency_overrides[get_db] = override_get_db

    with TestClient(disabled) as client:
        for _ in range(12):
            assert _login(client, EMAIL, "Wrong-Password-1").status_code == 401

        assert _login(client, EMAIL, TEST_PASSWORD).status_code == 200

    assert RATE_LIMIT_DISABLED_WARNING not in caplog.text


def test_disabling_in_production_logs_a_warning(caplog) -> None:
    with caplog.at_level("WARNING", logger="app.main"):
        create_app(
            dataclasses.replace(
                settings, app_env="production", login_rate_limit_enabled=False
            )
        )

    assert RATE_LIMIT_DISABLED_WARNING in caplog.text


def test_enabled_in_production_logs_no_warning(caplog) -> None:
    with caplog.at_level("WARNING", logger="app.main"):
        create_app(dataclasses.replace(settings, app_env="production"))

    assert RATE_LIMIT_DISABLED_WARNING not in caplog.text


def test_concurrent_login_burst_cannot_pass_the_limit(
    client_from: Callable[[str], TestClient],
    account: User,
    clock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Simultaneous wrong-password requests: at most 5 reach authentication."""

    reached = {"count": 0}
    lock = threading.Lock()

    # A failed authentication that does not touch the shared test session
    # (a SQLAlchemy Session must not be used from several threads).
    def counting(**_kwargs):
        with lock:
            reached["count"] += 1
        return None

    monkeypatch.setattr(auth_routes, "authenticate_user", counting)
    clients = [client_from("203.0.113.200") for _ in range(25)]

    statuses = _race(
        25,
        lambda i: _login(clients[i], EMAIL, "Wrong-Password-1").status_code,
    )

    assert statuses.count(401) == 5
    assert statuses.count(429) == 20
    assert reached["count"] == 5


# ---------------------------------------------------------------------------
# Form validation and OAuth2 compatibility
# ---------------------------------------------------------------------------


def test_oversized_username_is_rejected_before_rate_limiting(
    client: TestClient, clock, spies: dict[str, int]
) -> None:
    response = _login(client, "a" * 250 + "@x.test", TEST_PASSWORD)

    assert response.status_code == 422
    assert "a" * 50 not in response.text
    assert spies == {"authenticate": 0, "argon2": 0, "sql": 0}
    assert app.state.login_rate_limiter.tracked_keys() == 0


def test_oversized_password_is_rejected_without_echoing_it(
    client: TestClient, clock, spies: dict[str, int]
) -> None:
    secret = "S3cret-" + "p" * 200
    response = _login(client, EMAIL, secret)

    assert response.status_code == 422
    assert secret not in response.text
    assert "p" * 50 not in response.text
    assert spies == {"authenticate": 0, "argon2": 0, "sql": 0}


def test_limits_accept_the_longest_valid_values(
    client: TestClient, create_user: Callable[..., User], clock
) -> None:
    long_email = "e" * (255 - len("@x.test")) + "@x.test"
    long_password = "P" * 128
    create_user(email=long_email, role="agent", password=long_password)

    assert _login(client, long_email, long_password).status_code == 200


def test_missing_fields_are_still_422(client: TestClient, clock) -> None:
    assert client.post(LOGIN_URL, data={"username": EMAIL}).status_code == 422
    assert client.post(LOGIN_URL, data={"password": "x"}).status_code == 422


def test_oauth2_password_grant_fields_are_accepted(
    client: TestClient, account: User, clock
) -> None:
    response = client.post(
        LOGIN_URL,
        data={
            "grant_type": "password",
            "username": EMAIL,
            "password": TEST_PASSWORD,
            "scope": "",
            "client_id": "swagger",
            "client_secret": "",
        },
    )

    assert response.status_code == 200


def test_other_grant_types_are_rejected(client: TestClient, account: User, clock) -> None:
    response = client.post(
        LOGIN_URL,
        data={"grant_type": "client_credentials", "username": EMAIL, "password": TEST_PASSWORD},
    )

    assert response.status_code == 422


def test_json_body_is_still_rejected(client: TestClient, account: User, clock) -> None:
    response = client.post(LOGIN_URL, json={"username": EMAIL, "password": TEST_PASSWORD})

    assert response.status_code == 422


def test_openapi_keeps_the_oauth2_form_contract() -> None:
    schema = create_app(dataclasses.replace(settings, enable_api_docs=True)).openapi()
    body = schema["paths"]["/api/auth/login"]["post"]["requestBody"]
    form = body["content"]["application/x-www-form-urlencoded"]["schema"]

    if "$ref" in form:
        form = schema["components"]["schemas"][form["$ref"].rsplit("/", 1)[1]]

    assert set(form["required"]) == {"username", "password"}
    assert form["properties"]["username"]["maxLength"] == 255
    assert form["properties"]["password"]["maxLength"] == 128
    assert "429" in schema["paths"]["/api/auth/login"]["post"]["responses"]


def test_x_forwarded_for_cannot_dodge_the_limit(
    client: TestClient, account: User, clock
) -> None:
    for index in range(5):
        response = client.post(
            LOGIN_URL,
            data={"username": EMAIL, "password": "Wrong-Password-1"},
            headers={"X-Forwarded-For": f"192.0.2.{index}", "X-Real-IP": f"192.0.2.{index}"},
        )
        assert response.status_code == 401

    response = client.post(
        LOGIN_URL,
        data={"username": EMAIL, "password": "Wrong-Password-1"},
        headers={"X-Forwarded-For": "198.51.100.250"},
    )

    assert response.status_code == 429
