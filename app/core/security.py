
import secrets
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import jwt
from pwdlib import PasswordHash
from pwdlib.exceptions import UnknownHashError

from app.core.config import (
    ACCESS_TOKEN_EXPIRE_MINUTES,
    ALGORITHM,
    SECRET_KEY,
    settings,
)


# Configure the recommended password hashing algorithm (Argon2id with
# pwdlib's defaults: 64 MiB of memory, 3 passes, 4 lanes). The parameters
# are deliberately NOT lowered to save resources; concurrency is bounded
# instead (below).
password_hasher = PasswordHash.recommended()

# Every Argon2 operation (hashing and verification) holds one of these
# slots, so at most PASSWORD_HASH_MAX_CONCURRENCY operations run at once
# in this process, whatever the size of the server's thread pool. With
# the default of 4 that is about 4 x 64 MiB = 256 MiB of Argon2 memory;
# further callers wait their turn instead of exhausting memory. The
# limit is per process: every worker process has its own.
ARGON2_MAX_CONCURRENCY = settings.password_hash_max_concurrency

_argon2_slots = threading.BoundedSemaphore(ARGON2_MAX_CONCURRENCY)


@contextmanager
def _argon2_slot() -> Iterator[None]:
    """Hold one Argon2 slot (blocking until one is free)."""

    with _argon2_slots:
        yield


# A hash of a random, discarded password, computed once at start-up.
# Verifying against it costs the same as verifying a real password, so a
# login for an unknown account (or one whose stored hash is unusable)
# takes as long as a wrong password for an existing account.
_DUMMY_PASSWORD_HASH = password_hasher.hash(secrets.token_urlsafe(32))

# JWT claim carrying the user's token version at issue time.
TOKEN_VERSION_CLAIM = "token_version"


def _is_valid_token_version(value: object) -> bool:
    """Token versions are non-negative integers (bool is not accepted)."""

    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and value >= 0
    )


def hash_password(password: str) -> str:
    """Generate a secure one-way password hash."""

    with _argon2_slot():
        return password_hasher.hash(password)


def verify_password(
    plain_password: str,
    hashed_password: str,
) -> bool:
    """Verify a supplied password against its stored hash.

    A stored hash pwdlib does not recognise (empty, truncated, or from an
    unsupported scheme) never raises: the password is verified against
    the dummy hash instead, so the call takes as long as a normal
    verification, and False is returned.
    """

    with _argon2_slot():
        try:
            return password_hasher.verify(
                plain_password,
                hashed_password,
            )

        except UnknownHashError:
            password_hasher.verify(plain_password, _DUMMY_PASSWORD_HASH)
            return False


def verify_dummy_password(plain_password: str) -> bool:
    """Spend one real Argon2 verification and return False.

    Used when there is no stored hash to check (unknown account), so the
    response time does not reveal whether the account exists.
    """

    with _argon2_slot():
        password_hasher.verify(plain_password, _DUMMY_PASSWORD_HASH)

    return False


def create_access_token(
    subject: str,
    expires_delta: timedelta | None = None,
    *,
    token_version: int,
) -> str:
    """Generate a signed JWT access token.

    ``token_version`` must be the user's current ``User.token_version``;
    tokens carrying any other version are rejected at authentication.
    """

    if not subject or not subject.strip():
        raise ValueError("Token subject cannot be empty.")

    if not _is_valid_token_version(token_version):
        raise ValueError("Token version must be a non-negative integer.")

    now = datetime.now(timezone.utc)

    expiry = now + (
        expires_delta
        or timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    )

    payload = {
        "sub": subject,
        "iat": now,
        "exp": expiry,
        "jti": secrets.token_urlsafe(16),
        "token_type": "access",
        TOKEN_VERSION_CLAIM: token_version,
    }

    token = jwt.encode(
        payload,
        SECRET_KEY,
        algorithm=ALGORITHM,
    )

    return token


def decode_access_token(token: str) -> dict:
    """Verify a JWT signature, expiration and required claims."""

    payload = jwt.decode(
        token,
        SECRET_KEY,
        algorithms=[ALGORITHM],
        options={
            "require": ["sub", "iat", "exp", "jti", TOKEN_VERSION_CLAIM],
        },
    )

    if payload.get("token_type") != "access":
        raise jwt.InvalidTokenError("Invalid token type.")

    if not _is_valid_token_version(payload[TOKEN_VERSION_CLAIM]):
        raise jwt.InvalidTokenError("Invalid token version.")

    return payload
