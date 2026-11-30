"""The request body size limit (app.core.request_limits).

Starlette's TestClient joins a streamed body into one ASGI message, so
anything that depends on how the body arrives drives the ASGI interface
directly (``_call``).
"""

import asyncio
import json
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session
from starlette.requests import Request
from starlette.responses import PlainTextResponse

from app.core.request_limits import (
    BODY_TOO_LARGE_DETAIL,
    INVALID_CONTENT_LENGTH_DETAIL,
    MAX_REQUEST_BODY_BYTES,
    RequestSizeLimitMiddleware,
)
from app.main import app
from app.models import RevokedToken, Ticket, User
from app.services.ticket_service import create_ticket


LIMIT = MAX_REQUEST_BODY_BYTES
TOO_LARGE = {"detail": BODY_TOO_LARGE_DETAIL}
BAD_LENGTH = {"detail": INVALID_CONTENT_LENGTH_DETAIL}

# A four-byte character that JSON escaping turns into 12 ASCII bytes.
WIDEST = "\U0001f600"


# ---------------------------------------------------------------------------
# ASGI harness
# ---------------------------------------------------------------------------


@dataclass
class Result:
    status: int | None
    headers: dict[str, str]
    body: bytes
    receive_calls: int
    sent: int

    def json(self) -> object:
        return json.loads(self.body)


def _call(
    asgi_app,
    chunks: tuple[bytes, ...] = (b"",),
    *,
    headers: tuple[tuple[bytes, bytes], ...] = (),
    method: str = "POST",
    path: str = "/",
    http_version: str = "1.1",
    disconnect_early: bool = False,
) -> Result:
    """Send one request whose body arrives as ``chunks``, one per message.

    With ``disconnect_early`` the last chunk still announces more data and
    the client then disconnects.
    """

    messages = [
        {
            "type": "http.request",
            "body": chunk,
            "more_body": disconnect_early or index < len(chunks) - 1,
        }
        for index, chunk in enumerate(chunks)
    ]
    sent: list[dict] = []
    receive_calls = 0

    async def receive() -> dict:
        nonlocal receive_calls
        receive_calls += 1

        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message: dict) -> None:
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": http_version,
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"host", b"testserver"), *headers],
        "client": ("127.0.0.1", 12345),
        "server": ("testserver", 80),
    }

    asyncio.run(asgi_app(scope, receive, send))

    start = next((m for m in sent if m["type"] == "http.response.start"), None)

    return Result(
        status=start["status"] if start else None,
        headers={
            name.decode("latin-1"): value.decode("latin-1")
            for name, value in (start["headers"] if start else [])
        },
        body=b"".join(
            m.get("body", b"") for m in sent if m["type"] == "http.response.body"
        ),
        receive_calls=receive_calls,
        sent=len(sent),
    )


class Recorder:
    """A downstream application that records what reached it."""

    def __init__(self) -> None:
        self.calls = 0
        self.body: bytes | None = None
        self.after_body: dict | None = None

    async def __call__(self, scope, receive, send) -> None:
        self.calls += 1
        self.body = await Request(scope, receive).body()
        await PlainTextResponse("ok")(scope, receive, send)


def _limited(downstream, max_body_size: int = LIMIT) -> RequestSizeLimitMiddleware:
    return RequestSizeLimitMiddleware(downstream, max_body_size=max_body_size)


def _length(value: bytes) -> tuple[bytes, bytes]:
    return (b"content-length", value)


def _token_headers(headers: dict[str, str]) -> tuple[tuple[bytes, bytes], ...]:
    return ((b"authorization", headers["Authorization"].encode("ascii")),)


@pytest.fixture
def ticket(db_session: Session, customer_user: User) -> Ticket:
    return create_ticket(
        db_session,
        creator=customer_user,
        title="Payment failed",
        description="My card was declined.",
    )


# ---------------------------------------------------------------------------
# The limit itself
# ---------------------------------------------------------------------------


def test_limit_is_128_kib() -> None:
    assert MAX_REQUEST_BODY_BYTES == 131_072


@pytest.mark.parametrize("declare", [True, False], ids=["with-length", "no-length"])
def test_body_of_exactly_the_limit_passes(declare: bool) -> None:
    downstream = Recorder()
    headers = (_length(str(LIMIT).encode()),) if declare else ()

    result = _call(_limited(downstream), (b"x" * LIMIT,), headers=headers)

    assert result.status == 200
    assert len(downstream.body) == LIMIT


def test_declared_length_over_the_limit_is_refused_without_reading() -> None:
    downstream = Recorder()

    result = _call(
        _limited(downstream),
        (b"x" * (LIMIT + 1),),
        headers=(_length(str(LIMIT + 1).encode()),),
    )

    assert result.status == 413
    assert result.json() == TOO_LARGE
    assert result.receive_calls == 0
    assert downstream.calls == 0


def test_chunked_body_without_length_is_counted_and_reading_stops() -> None:
    downstream = Recorder()
    half = b"x" * (LIMIT // 2)
    # Passes the limit on the third message; the rest must not be read.
    chunks = (half, half, b"x", half, half)

    result = _call(_limited(downstream), chunks)

    assert result.status == 413
    assert result.json() == TOO_LARGE
    assert result.receive_calls == 3
    assert downstream.calls == 0


def test_many_small_chunks_are_counted() -> None:
    downstream = Recorder()

    result = _call(_limited(downstream, 100), (b"x",) * 101)

    assert result.status == 413
    assert downstream.calls == 0


@pytest.mark.parametrize("declared", [b"0", b"5", b"100"])
def test_understated_length_does_not_bypass_the_limit(declared: bytes) -> None:
    downstream = Recorder()

    result = _call(
        _limited(downstream, 100),
        (b"x" * 60, b"x" * 60),
        headers=(_length(declared), (b"transfer-encoding", b"chunked")),
    )

    assert result.status == 413
    assert downstream.calls == 0


def test_overstated_length_within_the_limit_passes_the_real_body() -> None:
    downstream = Recorder()

    result = _call(_limited(downstream, 100), (b"abc",), headers=(_length(b"90"),))

    assert result.status == 200
    assert downstream.body == b"abc"


# ---------------------------------------------------------------------------
# Content-Length values
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "value",
    [
        b"",
        b"abc",
        b"-1",
        b"-0",
        b"+5",
        b"1_000",
        b" 5",
        b"5 ",
        b"1.5",
        b"0x10",
        b"5, 5",
        b"\xb2",
        b"SECRET-header-value",
    ],
)
def test_malformed_length_is_400(value: bytes) -> None:
    downstream = Recorder()

    result = _call(_limited(downstream), (b"{}",), headers=(_length(value),))

    assert result.status == 400
    assert result.json() == BAD_LENGTH
    assert b"SECRET" not in result.body
    assert result.receive_calls == 0
    assert downstream.calls == 0


@pytest.mark.parametrize(
    "values",
    [(b"1", b"2"), (b"2", b"abc"), (b"5", b"05"), (b"0", str(LIMIT * 2).encode())],
)
def test_conflicting_lengths_are_400(values: tuple[bytes, ...]) -> None:
    downstream = Recorder()

    result = _call(
        _limited(downstream),
        (b"{}",),
        headers=tuple(_length(value) for value in values),
    )

    assert result.status == 400
    assert result.json() == BAD_LENGTH
    assert downstream.calls == 0


def test_identical_duplicate_lengths_are_accepted_and_still_limited() -> None:
    downstream = Recorder()

    accepted = _call(
        _limited(downstream), (b"{}",), headers=(_length(b"2"), _length(b"2"))
    )
    oversized = str(LIMIT + 1).encode()
    refused = _call(
        _limited(downstream),
        (b"{}",),
        headers=(_length(oversized), _length(oversized)),
    )

    assert accepted.status == 200
    assert refused.status == 413
    assert downstream.calls == 1


@pytest.mark.parametrize("digits", [b"9" * 100_000, b"1" + b"0" * 5_000])
def test_extremely_long_length_is_413(digits: bytes) -> None:
    downstream = Recorder()

    result = _call(_limited(downstream), (b"{}",), headers=(_length(digits),))

    assert result.status == 413
    assert result.receive_calls == 0
    assert downstream.calls == 0


def test_long_run_of_leading_zeros_is_compared_by_value() -> None:
    downstream = Recorder()

    result = _call(
        _limited(downstream), (b"hello",), headers=(_length(b"0" * 10_000 + b"5"),)
    )

    assert result.status == 200
    assert downstream.body == b"hello"


# ---------------------------------------------------------------------------
# The rejection response
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("http_version", "closes"), [("1.0", True), ("1.1", True), ("2", False)]
)
@pytest.mark.parametrize(
    ("header", "status"), [(b"abc", 400), (b"999999999", 413)]
)
def test_rejection_headers(
    http_version: str, closes: bool, header: bytes, status: int
) -> None:
    result = _call(
        _limited(Recorder()),
        headers=(_length(header),),
        http_version=http_version,
    )

    assert result.status == status
    assert result.headers["content-type"] == "application/json"
    assert result.headers["content-length"] == str(len(result.body))
    assert result.headers.get("connection") == ("close" if closes else None)


def test_streamed_rejection_never_repeats_the_body() -> None:
    result = _call(_limited(Recorder(), 10), (b"SECRET-body ", b"SECRET-body"))

    assert result.status == 413
    assert result.json() == TOO_LARGE
    assert b"SECRET" not in result.body
    assert result.headers["connection"] == "close"


# ---------------------------------------------------------------------------
# Accepted requests
# ---------------------------------------------------------------------------


def test_chunked_body_reaches_the_handler_byte_for_byte() -> None:
    downstream = Recorder()
    every_byte = bytes(range(256)) * 100
    chunks = (b"", every_byte[:1], b"", every_byte[1:9_000], every_byte[9_000:])

    result = _call(_limited(downstream), chunks)

    assert result.status == 200
    assert downstream.body == every_byte


def test_later_receive_calls_reach_the_server() -> None:
    seen: list[dict] = []

    async def downstream(scope, receive, send) -> None:
        seen.append(await receive())
        seen.append(await receive())
        await PlainTextResponse("ok")(scope, receive, send)

    result = _call(_limited(downstream), (b"ab", b"cd"))

    assert seen == [
        {"type": "http.request", "body": b"abcd", "more_body": False},
        {"type": "http.disconnect"},
    ]
    # Two body messages, then the one delegated call.
    assert result.receive_calls == 3


@pytest.mark.parametrize("chunks", [(b"partial",), (b"a", b"b")])
def test_disconnect_while_collecting_does_not_call_the_application(
    chunks: tuple[bytes, ...],
) -> None:
    downstream = Recorder()

    result = _call(_limited(downstream), chunks, disconnect_early=True)

    assert downstream.calls == 0
    assert result.sent == 0


@pytest.mark.parametrize("scope_type", ["lifespan", "websocket"])
def test_non_http_scopes_pass_through_unchanged(scope_type: str) -> None:
    seen: list[tuple] = []

    async def downstream(scope, receive, send) -> None:
        seen.append((scope, receive, send))

    async def receive() -> dict:
        raise AssertionError("the middleware must not receive")

    async def send(_message: dict) -> None:
        raise AssertionError("the middleware must not send")

    scope = {"type": scope_type, "headers": [_length(b"not-a-number")]}

    asyncio.run(_limited(downstream)(scope, receive, send))

    [(seen_scope, seen_receive, seen_send)] = seen
    assert seen_scope is scope
    assert seen_receive is receive
    assert seen_send is send


# ---------------------------------------------------------------------------
# Registered in the application
# ---------------------------------------------------------------------------


def test_limit_runs_outside_exception_handling_and_routing() -> None:
    layer = app.build_middleware_stack()
    names = []

    while layer is not None:
        names.append(type(layer).__name__)
        layer = getattr(layer, "app", None)

    assert (
        names.index("ServerErrorMiddleware")
        < names.index("RequestSizeLimitMiddleware")
        < names.index("ExceptionMiddleware")
    )
    assert names.count("RequestSizeLimitMiddleware") == 1
    assert "RequestBodyLimitMiddleware" not in names
    assert "CORSMiddleware" not in names


def _ticket_json(size: int) -> bytes:
    """A valid ticket body padded with JSON whitespace to ``size`` bytes."""

    raw = json.dumps({"title": "Valid title", "description": "Valid text"}).encode()

    return raw + b" " * (size - len(raw))


def _post_ticket(client: TestClient, raw: bytes, headers: dict[str, str]):
    return client.post(
        "/api/tickets",
        content=raw,
        headers={**headers, "Content-Type": "application/json"},
    )


def test_application_accepts_the_limit_and_refuses_one_byte_more(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
) -> None:
    exact = _post_ticket(client, _ticket_json(LIMIT), agent_headers)
    over = _post_ticket(client, _ticket_json(LIMIT + 1), agent_headers)

    assert exact.status_code == 201
    assert over.status_code == 413
    assert over.json() == TOO_LARGE
    assert db_session.scalar(select(func.count()).select_from(Ticket)) == 1


def test_oversized_json_is_413(
    client: TestClient, agent_headers: dict[str, str]
) -> None:
    response = client.post(
        "/api/tickets",
        json={"title": "Valid title", "description": "x" * 200_000},
        headers=agent_headers,
    )

    assert response.status_code == 413
    assert response.json() == TOO_LARGE


def test_chunked_ticket_is_replayed_to_fastapi(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
) -> None:
    description = "Zażółć \U0001f600 line\nsecond line" * 50
    raw = json.dumps(
        {"title": "Chunked ticket", "description": description},
        ensure_ascii=False,
    ).encode("utf-8")
    # Seven-byte pieces also split multi-byte characters.
    chunks = tuple(raw[i : i + 7] for i in range(0, len(raw), 7))

    result = _call(
        app,
        chunks,
        path="/api/tickets",
        headers=(
            (b"content-type", b"application/json"),
            *_token_headers(agent_headers),
        ),
    )

    assert result.status == 201
    assert db_session.get(Ticket, result.json()["id"]).description == description


@pytest.mark.parametrize("multipart", [False, True], ids=["urlencoded", "multipart"])
def test_oversized_login_is_413(client: TestClient, multipart: bool) -> None:
    data = {"username": "a@example.test", "password": "x" * 20}

    if multipart:
        response = client.post(
            "/api/auth/login",
            data=data,
            files={"junk": ("junk.bin", b"x" * 200_000)},
        )
        assert response.request.headers["content-type"].startswith("multipart/")
    else:
        response = client.post(
            "/api/auth/login", data={**data, "password": "x" * 200_000}
        )

    assert response.status_code == 413
    assert response.json() == TOO_LARGE


def test_small_multipart_login_still_works(
    client: TestClient, agent_user: User
) -> None:
    response = client.post(
        "/api/auth/login",
        files={
            "username": (None, agent_user.email),
            "password": (None, "StrongPassword123!"),
        },
    )

    assert response.status_code == 200


@pytest.mark.parametrize("declare", [True, False], ids=["with-length", "chunked"])
def test_oversized_delete_does_not_delete(
    client: TestClient,
    db_session: Session,
    ticket: Ticket,
    admin_headers: dict[str, str],
    declare: bool,
) -> None:
    headers = _token_headers(admin_headers)

    if declare:
        headers += (_length(str(LIMIT + 1).encode()),)

    result = _call(
        app,
        (b"x" * LIMIT, b"x"),
        method="DELETE",
        path=f"/api/tickets/{ticket.id}",
        headers=headers,
    )

    assert result.status == 413
    db_session.expire_all()
    assert db_session.get(Ticket, ticket.id) is not None


@pytest.mark.parametrize("declare", [True, False], ids=["with-length", "chunked"])
def test_oversized_logout_does_not_revoke_the_token(
    client: TestClient,
    db_session: Session,
    agent_headers: dict[str, str],
    declare: bool,
) -> None:
    headers = _token_headers(agent_headers)

    if declare:
        headers += (_length(str(LIMIT + 1).encode()),)

    result = _call(
        app, (b"x" * LIMIT, b"x"), path="/api/auth/logout", headers=headers
    )

    assert result.status == 413
    assert db_session.scalar(select(func.count()).select_from(RevokedToken)) == 0
    assert client.get("/api/auth/me", headers=agent_headers).status_code == 200


def test_oversized_request_is_refused_before_authentication_and_database(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def must_not_run(*_args, **_kwargs):
        raise AssertionError("must not run for an oversized request")

    monkeypatch.setattr("app.api.dependencies.get_active_user_from_token", must_not_run)
    # Restored by monkeypatch before the client fixture removes it.
    from app.db.database import get_db

    monkeypatch.setitem(app.dependency_overrides, get_db, must_not_run)

    for headers in ({}, {"Authorization": "Bearer not-a-token"}):
        response = client.post("/api/tickets", content=b"x" * 200_000, headers=headers)

        assert response.status_code == 413
        assert response.json() == TOO_LARGE


@pytest.mark.parametrize(
    "path", ["/api/tickets", "/api/auth/logout", "/api/notifications/read-all"]
)
def test_small_unauthenticated_request_is_still_401(
    client: TestClient, path: str
) -> None:
    response = client.post(path, json={})

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


@pytest.mark.parametrize("path", ["/", "/dashboard.html", "/js/common.js"])
def test_static_frontend_is_served(client: TestClient, path: str) -> None:
    response = client.get(path)

    assert response.status_code == 200
    assert response.content


def test_health_endpoint(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


# ---------------------------------------------------------------------------
# The largest valid requests fit
# ---------------------------------------------------------------------------


def _escaped(payload: dict) -> bytes:
    """JSON with every non-ASCII character escaped (the largest encoding)."""

    return json.dumps(payload, ensure_ascii=True).encode("ascii")


def _largest_ticket_fields() -> dict[str, str]:
    return {
        "title": WIDEST * 200,
        "description": WIDEST * 10_000,
        "requester_name": WIDEST * 100,
        "priority": "Medium",
    }


def test_largest_escaped_message_succeeds(
    client: TestClient,
    ticket: Ticket,
    customer_headers: dict[str, str],
) -> None:
    raw = _escaped({"content": WIDEST * 10_000})

    response = client.post(
        f"/api/tickets/{ticket.id}/messages",
        content=raw,
        headers={**customer_headers, "Content-Type": "application/json"},
    )

    assert 120_000 < len(raw) <= LIMIT
    assert response.status_code == 201
    assert response.json()["content"] == WIDEST * 10_000


def test_largest_escaped_ticket_create_and_update_succeed(
    client: TestClient,
    admin_headers: dict[str, str],
) -> None:
    headers = {**admin_headers, "Content-Type": "application/json"}
    created_raw = _escaped(_largest_ticket_fields())

    created = client.post("/api/tickets", content=created_raw, headers=headers)

    assert created.status_code == 201

    update_raw = _escaped(
        {
            **_largest_ticket_fields(),
            "category": WIDEST * 100,
            "status": "Open",
            "expected_version": created.json()["version"],
        }
    )
    updated = client.patch(
        f"/api/tickets/{created.json()['id']}", content=update_raw, headers=headers
    )

    assert 120_000 < len(created_raw) < len(update_raw) <= LIMIT
    assert updated.status_code == 200
    assert updated.json()["category"] == WIDEST * 100
