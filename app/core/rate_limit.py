"""In-memory login rate limiting.

Design
======

Every login attempt is counted in three independent buckets:

=============== ====================================== =====================
Bucket          Key                                    Default limit
=============== ====================================== =====================
``pair``        client IP + account identifier         5 per window
``ip``          client IP (IPv6 grouped by /64)        20 per window
``account``     account identifier                     20 per window
=============== ====================================== =====================

The account identifier is the login email, normalised exactly as
authentication normalises it (trimmed, lowercased), stored only as a keyed
HMAC-SHA256 digest (``account_digest``). Raw email addresses are never kept
in memory or written to a log. Unknown and existing accounts are counted
the same way, so a 429 response reveals nothing about whether an account
exists.

Window: each bucket has a fixed window that starts at the first attempt
counted in it and lasts ``window_seconds``. When it ends the bucket is
discarded and the next attempt starts a new window. (A fixed window per
key needs one counter per key, so memory stays small and bounded; a
sliding log would need one timestamp per attempt.)

Reservation (``reserve``): one atomic step, under one lock, BEFORE the
database is queried or a password is hashed. If any bucket is already at
its limit the attempt is refused and nothing is counted; otherwise the
attempt is counted in all three buckets immediately. Concurrent in-flight
attempts therefore each hold a counted slot, and a burst of simultaneous
requests can never pass more attempts than the limit.

Outcome:

* failure: nothing to do, the reservation stays counted;
* success (``record_success``): the ``pair`` bucket is cleared, and the
  successful attempt's own reservation is returned to the ``ip`` and
  ``account`` buckets (their earlier failures stay counted), so the
  limits count failed attempts only and normal sign-ins never lock
  anyone out;
* unexpected error (``release``): the reservation is returned to all
  three buckets, so a server-side fault (for example a database error) is
  not counted against the client.

Retry-After: when several buckets are full, the attempt is refused until
every one of them has expired, so the wait is the longest remaining
window among the full buckets, rounded up to whole seconds (at least 1).

Storage bound and eviction: at most ``max_tracked_keys`` buckets are kept
(default 10,000; three per new client/account combination). Expired
buckets are removed on every call. Because every bucket has the same
window length, insertion order equals expiry order, so expired buckets are
always at the front and are removed in O(expired). If the store is still
full, the OLDEST buckets (those closest to expiring anyway) are evicted to
make room. Eviction never refuses a request; an attacker able to create
that many buckets inside one window (it needs many client IPs, since each
IP may create only ``ip_max_attempts`` buckets per window) can make the
oldest counters be forgotten early. Memory therefore stays bounded at
roughly ``max_tracked_keys`` small entries (about 2-3 MB at the default).

Scope: the state lives in this process only. It is lost on restart, and
with several worker processes each keeps its own counts (the effective
limits multiply by the number of workers). The documented deployment runs
one Uvicorn worker; a shared store is needed before running more.

Client IP: callers pass ``request.client.host``, which Uvicorn has already
replaced with the ``X-Forwarded-For`` address ONLY when the connection
came from an address in ``--forwarded-allow-ips``. Forwarded headers are
never read here.
"""

import hashlib
import hmac
import ipaddress
import math
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass


PAIR = "pair"
IP = "ip"
ACCOUNT = "account"

LIMIT_TYPES = (PAIR, IP, ACCOUNT)

DEFAULT_MAX_TRACKED_KEYS = 10_000

# Every reservation may need a new bucket of each type.
MIN_TRACKED_KEYS = len(LIMIT_TYPES)

# IPv6 clients usually control a whole /64, so it counts as one client.
IPV6_GROUP_PREFIX = 64

# Hex characters of the HMAC kept as the account identifier (128 bits).
ACCOUNT_DIGEST_LENGTH = 32

UNKNOWN_CLIENT = "unknown"

# Domain separation: the HMAC key is derived from SECRET_KEY but is never
# the JWT signing key itself.
_DIGEST_KEY_LABEL = b"resolveai.login-rate-limit.account-digest.v1"

# Non-IP client hosts (for example a Unix socket or a test client) keep a
# bounded, printable key.
_SAFE_HOST = re.compile(r"[A-Za-z0-9_.:-]{1,64}")


def derive_digest_key(secret_key: str) -> bytes:
    """The HMAC key for account digests, derived from ``secret_key``."""

    return hmac.new(
        secret_key.encode("utf-8"),
        _DIGEST_KEY_LABEL,
        hashlib.sha256,
    ).digest()


def normalize_account(identifier: str) -> str:
    """The account identifier as authentication looks it up."""

    return identifier.strip().lower()


def account_digest(identifier: str, key: bytes) -> str:
    """A keyed digest of the normalised identifier (never the raw value)."""

    return hmac.new(
        key,
        normalize_account(identifier).encode("utf-8", "surrogatepass"),
        hashlib.sha256,
    ).hexdigest()[:ACCOUNT_DIGEST_LENGTH]


def client_ip_key(host: str | None) -> str:
    """The rate-limit key for a client address.

    * IPv4: the address itself (``203.0.113.7``).
    * IPv4-mapped IPv6 (``::ffff:203.0.113.7``): the IPv4 address, so a
      client counts the same over either socket family.
    * IPv6: its /64 network (``2001:db8:1:2::/64``); a zone ID such as
      ``%eth0`` is ignored.
    * Anything else (no client, a Unix socket, a test client's name): a
      fixed ``unknown`` or, if short and printable, ``host:<name>``. All
      such clients may share one bucket.
    """

    if not host:
        return UNKNOWN_CLIENT

    try:
        address = ipaddress.ip_address(host.split("%", 1)[0])
    except ValueError:
        if _SAFE_HOST.fullmatch(host):
            return f"host:{host}"

        return UNKNOWN_CLIENT

    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return str(address.ipv4_mapped)

        return str(
            ipaddress.IPv6Network(
                (address, IPV6_GROUP_PREFIX),
                strict=False,
            )
        )

    return str(address)


@dataclass(frozen=True)
class Reservation:
    """A counted attempt, returned by ``LoginRateLimiter.reserve``."""

    keys: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class RateLimitDecision:
    """The result of ``LoginRateLimiter.reserve``."""

    allowed: bool
    reservation: Reservation | None = None
    # Whole seconds until every full bucket has expired (refusals only).
    retry_after: int = 0
    # The full buckets that refused the attempt, in LIMIT_TYPES order.
    limited_by: tuple[str, ...] = ()


_NO_OP_RESERVATION = Reservation(keys=())


class _Bucket:
    __slots__ = ("count", "expires_at")

    def __init__(self, expires_at: float) -> None:
        self.count = 0
        self.expires_at = expires_at


class LoginRateLimiter:
    """Thread-safe, bounded, in-memory login limiter (see module doc)."""

    def __init__(
        self,
        *,
        pair_max_attempts: int,
        ip_max_attempts: int,
        account_max_attempts: int,
        window_seconds: float,
        digest_key: bytes,
        enabled: bool = True,
        max_tracked_keys: int = DEFAULT_MAX_TRACKED_KEYS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        for name, value in (
            ("pair_max_attempts", pair_max_attempts),
            ("ip_max_attempts", ip_max_attempts),
            ("account_max_attempts", account_max_attempts),
        ):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")

        if not window_seconds > 0:
            raise ValueError("window_seconds must be positive.")

        if max_tracked_keys < MIN_TRACKED_KEYS:
            raise ValueError(
                f"max_tracked_keys must be at least {MIN_TRACKED_KEYS}."
            )

        if not digest_key:
            raise ValueError("digest_key must not be empty.")

        self.enabled = enabled
        self.window_seconds = window_seconds
        self.max_tracked_keys = max_tracked_keys
        self._limits = {
            PAIR: pair_max_attempts,
            IP: ip_max_attempts,
            ACCOUNT: account_max_attempts,
        }
        self._digest_key = digest_key
        self._clock = clock
        self._lock = threading.Lock()
        # Insertion order is expiry order (every window has the same length).
        self._buckets: OrderedDict[tuple[str, ...], _Bucket] = OrderedDict()

    @classmethod
    def from_settings(cls, app_settings, **overrides) -> "LoginRateLimiter":
        """A limiter configured from validated ``Settings``."""

        options = {
            "pair_max_attempts": app_settings.login_rate_limit_max_attempts,
            "ip_max_attempts": app_settings.login_rate_limit_ip_max_attempts,
            "account_max_attempts": (
                app_settings.login_rate_limit_account_max_attempts
            ),
            "window_seconds": app_settings.login_rate_limit_window_seconds,
            "digest_key": derive_digest_key(app_settings.secret_key),
            "enabled": app_settings.login_rate_limit_enabled,
        }
        options.update(overrides)

        return cls(**options)

    # -- identifiers ----------------------------------------------------

    def account_digest(self, identifier: str) -> str:
        """The keyed digest used for ``identifier`` (also safe to log)."""

        return account_digest(identifier, self._digest_key)

    @staticmethod
    def _keys(client_key: str, digest: str) -> tuple[tuple[str, ...], ...]:
        # Same order as LIMIT_TYPES.
        return (
            (PAIR, client_key, digest),
            (IP, client_key),
            (ACCOUNT, digest),
        )

    # -- public operations ----------------------------------------------

    def reserve(self, client_key: str, digest: str) -> RateLimitDecision:
        """Atomically check every bucket and, if allowed, count the attempt."""

        if not self.enabled:
            return RateLimitDecision(allowed=True, reservation=_NO_OP_RESERVATION)

        keys = self._keys(client_key, digest)

        with self._lock:
            now = self._clock()
            self._remove_expired(now)

            limited_by: list[str] = []
            longest_wait = 0.0

            for key in keys:
                bucket = self._buckets.get(key)

                if bucket is not None and bucket.count >= self._limits[key[0]]:
                    limited_by.append(key[0])
                    longest_wait = max(longest_wait, bucket.expires_at - now)

            if limited_by:
                return RateLimitDecision(
                    allowed=False,
                    retry_after=max(1, math.ceil(longest_wait)),
                    limited_by=tuple(limited_by),
                )

            missing = sum(1 for key in keys if key not in self._buckets)
            self._make_room(missing, protected=frozenset(keys))

            for key in keys:
                bucket = self._buckets.get(key)

                if bucket is None:
                    bucket = _Bucket(now + self.window_seconds)
                    self._buckets[key] = bucket

                bucket.count += 1

        return RateLimitDecision(allowed=True, reservation=Reservation(keys=keys))

    def record_success(self, reservation: Reservation) -> None:
        """Clear the pair bucket and return this attempt's ip/account slots."""

        if not reservation.keys:
            return

        pair_key, *independent = reservation.keys

        with self._lock:
            self._buckets.pop(pair_key, None)

            for key in independent:
                self._refund(key)

    def release(self, reservation: Reservation) -> None:
        """Return a reservation whose outcome is unknown (server error)."""

        with self._lock:
            for key in reservation.keys:
                self._refund(key)

    def reset(self) -> None:
        """Forget every bucket (tests and operational use)."""

        with self._lock:
            self._buckets.clear()

    def tracked_keys(self) -> int:
        """How many buckets are currently stored (expired ones removed)."""

        with self._lock:
            self._remove_expired(self._clock())
            return len(self._buckets)

    # -- internals (lock held) ------------------------------------------

    def _refund(self, key: tuple[str, ...]) -> None:
        bucket = self._buckets.get(key)

        if bucket is not None and bucket.count > 0:
            bucket.count -= 1

    def _remove_expired(self, now: float) -> None:
        buckets = self._buckets

        while buckets:
            key, bucket = next(iter(buckets.items()))

            if bucket.expires_at > now:
                break

            del buckets[key]

    def _make_room(
        self,
        needed: int,
        *,
        protected: frozenset[tuple[str, ...]],
    ) -> None:
        """Evict the oldest buckets (closest to expiry) beyond the bound.

        Buckets of the attempt being reserved are never evicted, so its
        existing counts are not lost while making room for its new ones.
        """

        excess = len(self._buckets) + needed - self.max_tracked_keys

        if excess <= 0:
            return

        victims = []

        for key in self._buckets:
            if key not in protected:
                victims.append(key)

                if len(victims) == excess:
                    break

        for key in victims:
            del self._buckets[key]


__all__ = [
    "ACCOUNT",
    "ACCOUNT_DIGEST_LENGTH",
    "DEFAULT_MAX_TRACKED_KEYS",
    "IP",
    "IPV6_GROUP_PREFIX",
    "LIMIT_TYPES",
    "LoginRateLimiter",
    "PAIR",
    "RateLimitDecision",
    "Reservation",
    "UNKNOWN_CLIENT",
    "account_digest",
    "client_ip_key",
    "derive_digest_key",
    "normalize_account",
]
