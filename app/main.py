import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy.exc import SQLAlchemyError
from starlette.concurrency import run_in_threadpool


from app.api.routes.auth import router as auth_router
from app.api.routes.tickets import router as tickets_router
from app.api.routes.analytics import router as analytics_router
from app.api.routes.admin import router as admin_router
from app.api.routes.notifications import router as notifications_router
from app.core.audit_logging import configure_audit_logging
from app.core.config import settings
from app.core.rate_limit import LoginRateLimiter
from app.core.request_limits import MAX_REQUEST_BODY_BYTES, RequestSizeLimitMiddleware
from app.core.settings import Settings
from app.db.database import engine
from app.db.errors import (
    describe_database_error,
    describe_rollback_failure,
    rollback_failure_of,
    separate_rollback_failure,
)
from app.db.safe_logging import sanitised_database_logs
from app.ml.predictor import CategoryModel

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

logger = logging.getLogger(__name__)

DATABASE_ERROR_DETAIL = "Internal server error."

# Longest string kept in a validation error. Long enough for every fixed
# message; it bounds submitted JSON keys, which appear in "loc".
MAX_ERROR_TEXT_LENGTH = 200

# Most entries one 422 response lists (a body of unknown keys can produce
# thousands); the header says when some were left out.
MAX_VALIDATION_ERRORS = 100
VALIDATION_ERRORS_TRUNCATED_HEADER = "X-Validation-Errors-Truncated"

# Administrative actions are logged at INFO, which an unconfigured logger
# (or Uvicorn's default logging configuration) would drop. Configured here
# so the audit log works even if the server does not run the lifespan.
configure_audit_logging()


@asynccontextmanager
async def lifespan(app_: FastAPI) -> AsyncIterator[None]:
    """Application-lifetime setup.

    For as long as the API runs, SQLAlchemy's connection-pool log records
    are sanitised (``app.db.safe_logging``), so a failing rollback or
    connection reset can never print the database driver's message or a
    traceback. The filter is removed on shutdown, and re-attached if the
    application starts again.

    The audit logger is configured again on every start-up (idempotent),
    in case a logging configuration applied after import disabled it.

    The AI category model is loaded and verified here (in a worker thread,
    once per application), so the first ticket is not delayed by it. A
    missing or invalid model only makes AI suggestions unavailable; it
    never stops the application from starting.
    """

    configure_audit_logging()

    await run_in_threadpool(app_.state.category_model.load)

    with sanitised_database_logs(engine):
        yield


API_DOCS_URL = "/docs"
API_REDOC_URL = "/redoc"
API_OPENAPI_URL = "/openapi.json"


def api_documentation_urls(app_settings: Settings) -> dict[str, str | None]:
    """FastAPI's documentation URLs for these settings.

    Development and test serve /docs, /redoc and /openapi.json (FastAPI's
    defaults); production disables all three unless ENABLE_API_DOCS=true.
    ENABLE_API_DOCS=false disables them in any environment. A disabled URL
    is not registered, so the path falls through to the static frontend,
    which answers 404.
    """

    if app_settings.api_docs_enabled:
        return {
            "docs_url": API_DOCS_URL,
            "redoc_url": API_REDOC_URL,
            "openapi_url": API_OPENAPI_URL,
        }

    return {"docs_url": None, "redoc_url": None, "openapi_url": None}


async def database_error_handler(
    _request: Request,
    error: SQLAlchemyError,
) -> JSONResponse:
    """Answer an unhandled database error without leaking its details.

    Without this handler the exception would reach the server, which logs
    it with a full traceback containing the SQL and the driver's message.
    Instead a fixed message with the allow-listed diagnostic is logged (no
    traceback), the original failure kept primary if a rollback also
    failed, and the client receives a generic 500 response.
    """

    primary, rollback_failure = separate_rollback_failure(error)
    rollback_failure = rollback_failure_of(primary) or rollback_failure

    if rollback_failure is None:
        logger.error(
            "Database error while handling a request (%s).",
            describe_database_error(primary),
        )
    else:
        logger.error(
            "Database error while handling a request (%s). "
            "The rollback also failed (%s).",
            describe_database_error(primary),
            describe_rollback_failure(rollback_failure),
        )

    return JSONResponse(
        status_code=500,
        content={"detail": DATABASE_ERROR_DETAIL},
    )


def _json_safe(value: object) -> object:
    """``value`` (already JSON-encodable) made safe to send as UTF-8 JSON.

    Lone surrogates cannot be encoded as UTF-8 and NaN or Infinity are not
    JSON, so either would turn the 422 response into a 500. Long strings
    are shortened.
    """

    if isinstance(value, str):
        text = value[:MAX_ERROR_TEXT_LENGTH]
        return text.encode("utf-8", "replace").decode("utf-8")

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, dict):
        return {_json_safe(key): _json_safe(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_json_safe(item) for item in value]

    return value


async def validation_error_handler(
    _request: Request,
    error: RequestValidationError,
) -> JSONResponse:
    """FastAPI's 422 response, without the submitted values.

    The same ``{"detail": [...]}`` list (type, loc, msg, ctx), but no
    ``input``: it would repeat passwords, ticket text or a whole oversized
    value back to the client. It is removed before encoding, because the
    value itself may not be encodable. ``loc`` still names a rejected
    field, which for an unexpected field is the client's own key.

    Only the first ``MAX_VALIDATION_ERRORS`` errors are listed, in their
    original order; ``X-Validation-Errors-Truncated: true`` is then set.
    """

    all_errors = error.errors()
    errors = [
        {key: value for key, value in item.items() if key != "input"}
        for item in all_errors[:MAX_VALIDATION_ERRORS]
    ]
    headers = None

    if len(all_errors) > MAX_VALIDATION_ERRORS:
        headers = {VALIDATION_ERRORS_TRUNCATED_HEADER: "true"}

    return JSONResponse(
        status_code=422,
        content={"detail": _json_safe(jsonable_encoder(errors))},
        headers=headers,
    )


def health_check() -> dict[str, str]:
    """Return the health status of the ResolveAI API."""

    return {
        "status": "healthy",
        "application": "ResolveAI",
    }


RATE_LIMIT_DISABLED_WARNING = (
    "Login rate limiting is DISABLED (LOGIN_RATE_LIMIT_ENABLED=false) in "
    "production: sign-in attempts are not limited."
)


def create_login_rate_limiter(app_settings: Settings) -> LoginRateLimiter:
    """The application's login rate limiter (see ``app.core.rate_limit``).

    Logs a warning when rate limiting is disabled in production; it is
    never disabled silently.
    """

    if not app_settings.login_rate_limit_enabled and app_settings.is_production:
        logger.warning(RATE_LIMIT_DISABLED_WARNING)

    return LoginRateLimiter.from_settings(app_settings)


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Build the ResolveAI application.

    ``app_settings`` defaults to the validated settings loaded at import
    (``app.core.config.settings``); tests pass their own to check, for
    example, the production behaviour. Only the documentation URLs and the
    login rate limiter depend on the settings: every API route is the same
    in all environments. Each application gets its own limiter, on
    ``app.state.login_rate_limiter``, and its own AI category model, on
    ``app.state.category_model``. The database is never migrated here
    (see docs/database-migrations.md).
    """

    app_settings = app_settings or settings

    application = FastAPI(
        title="ResolveAI API",
        description=(
            "API for the ResolveAI customer support ticket management system."
        ),
        version="0.1.0",
        lifespan=lifespan,
        **api_documentation_urls(app_settings),
    )

    # One in-memory limiter per application instance (per process).
    application.state.login_rate_limiter = create_login_rate_limiter(app_settings)

    # The AI category model, always from the fixed, manifest-verified
    # location (app.ml.predictor). Loaded by the lifespan, or on first use.
    application.state.category_model = CategoryModel()

    application.add_exception_handler(SQLAlchemyError, database_error_handler)
    application.add_exception_handler(
        RequestValidationError,
        validation_error_handler,
    )

    # Runs inside Starlette's ServerErrorMiddleware and outside
    # ExceptionMiddleware and the router, so an oversized request is
    # refused before routing, authentication or any database work.
    # add_middleware() puts each new middleware outermost: anything that
    # must also cover the 413 (such as CORS) has to be added after this.
    application.add_middleware(
        RequestSizeLimitMiddleware,
        max_body_size=MAX_REQUEST_BODY_BYTES,
    )

    application.add_api_route(
        "/api/health",
        health_check,
        methods=["GET"],
        tags=["Health"],
    )

    # Register authentication endpoints.
    application.include_router(
        auth_router,
        prefix="/api/auth",
    )

    # Register ticket management endpoints.
    application.include_router(
        tickets_router,
        prefix="/api/tickets",
    )

    # Register analytics endpoints.
    application.include_router(
        analytics_router,
        prefix="/api/analytics",
    )

    # Register admin-only user management endpoints.
    application.include_router(
        admin_router,
        prefix="/api/admin",
    )

    # Register the authenticated user's notification endpoints.
    application.include_router(
        notifications_router,
        prefix="/api/notifications",
    )

    # Serve the frontend application.
    application.mount(
        "/",
        StaticFiles(directory=FRONTEND_DIR, html=True),
        name="frontend",
    )

    return application


app = create_app()
