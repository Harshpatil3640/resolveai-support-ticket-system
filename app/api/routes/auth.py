
from typing import Annotated

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from sqlalchemy.orm import Session

from app.api.dependencies import get_current_user, oauth2_scheme
from app.core.audit_logging import (
    log_login_failure,
    log_login_rate_limited,
    log_login_success,
    log_logout,
)
from app.core.rate_limit import LoginRateLimiter, client_ip_key
from app.core.security import create_access_token
from app.db.database import get_db
from app.models import User
from app.schemas import MessageResponse, TokenResponse, UserRead
from app.services.auth_service import (
    authenticate_user,
    revoke_access_token,
)
from app.services.user_service import MAX_EMAIL_LENGTH, MAX_PASSWORD_LENGTH


router = APIRouter(tags=["Authentication"])

INVALID_CREDENTIALS_DETAIL = "Incorrect email or password."

RATE_LIMITED_DETAIL = "Too many sign-in attempts. Please try again later."

# The longest email an account can have, and the longest password one can
# set (12 to 128 characters). Longer values cannot match any account, so
# they are refused with 422 before rate limiting, the database or Argon2.
MAX_LOGIN_USERNAME_LENGTH = MAX_EMAIL_LENGTH
MAX_LOGIN_PASSWORD_LENGTH = MAX_PASSWORD_LENGTH


class LoginForm:
    """The OAuth2 password-grant form, with bounded field lengths.

    Same contract as FastAPI's ``OAuth2PasswordRequestForm``:
    ``application/x-www-form-urlencoded`` with ``username`` (the email) and
    ``password``, and an optional ``grant_type`` that must be ``password``
    when sent. Other OAuth2 fields (``scope``, ``client_id``,
    ``client_secret``) are accepted and ignored, as before.
    """

    def __init__(
        self,
        username: Annotated[str, Form(max_length=MAX_LOGIN_USERNAME_LENGTH)],
        password: Annotated[str, Form(max_length=MAX_LOGIN_PASSWORD_LENGTH)],
        grant_type: Annotated[str | None, Form(pattern="^password$")] = None,
    ) -> None:
        self.username = username
        self.password = password
        self.grant_type = grant_type


def get_login_rate_limiter(request: Request) -> LoginRateLimiter:
    """The limiter of the application serving this request."""

    return request.app.state.login_rate_limiter


@router.post(
    "/login",
    response_model=TokenResponse,
    responses={
        401: {"description": "Incorrect email or password."},
        429: {"description": "Too many sign-in attempts; see Retry-After."},
    },
)
def login(
    request: Request,
    form_data: Annotated[LoginForm, Depends()],
    db: Annotated[Session, Depends(get_db)],
) -> TokenResponse:
    """Authenticate a support agent and issue an access token.

    The attempt is reserved with the login rate limiter BEFORE the
    database is queried or a password is hashed; a refused attempt is
    answered with 429 and ``Retry-After`` and touches neither.
    """

    limiter = get_login_rate_limiter(request)
    client = client_ip_key(request.client.host if request.client else None)
    digest = limiter.account_digest(form_data.username)

    decision = limiter.reserve(client, digest)

    if not decision.allowed:
        log_login_rate_limited(
            limited_by=decision.limited_by,
            retry_after=decision.retry_after,
            account_digest=digest,
            client=client,
        )

        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=RATE_LIMITED_DETAIL,
            headers={"Retry-After": str(decision.retry_after)},
        )

    try:
        user = authenticate_user(
            db=db,
            email=form_data.username,
            password=form_data.password,
        )

        if user is not None:
            access_token = create_access_token(
                subject=str(user.id),
                token_version=user.token_version,
            )

    except BaseException:
        # A server-side failure is not the client's failed attempt.
        limiter.release(decision.reservation)
        raise

    if user is None:
        log_login_failure(account_digest=digest, client=client)

        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=INVALID_CREDENTIALS_DETAIL,
            headers={"WWW-Authenticate": "Bearer"},
        )

    limiter.record_success(decision.reservation)
    log_login_success(user_id=user.id)

    return TokenResponse(access_token=access_token)


@router.get("/me", response_model=UserRead)
def get_my_profile(
    current_user: Annotated[
        User,
        Depends(get_current_user),
    ],
) -> User:
    """Return the currently authenticated user's profile."""

    return current_user


@router.post("/logout", response_model=MessageResponse)
def logout(
    token: Annotated[str, Depends(oauth2_scheme)],
    current_user: Annotated[
        User,
        Depends(get_current_user),
    ],
    db: Annotated[Session, Depends(get_db)],
) -> MessageResponse:
    """Revoke the current user's access token."""

    revoked = revoke_access_token(
        db=db,
        token=token,
    )

    if not revoked:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token.",
        )

    log_logout(user_id=current_user.id)

    return MessageResponse(
        message="Successfully logged out."
    )
