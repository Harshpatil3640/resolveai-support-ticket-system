"""The application's 422 responses (app.main.validation_error_handler).

They keep FastAPI's ``{"detail": [...]}`` list but never carry the
submitted ``input``, and are always valid UTF-8 JSON. ``client`` raises
server exceptions, so any of these turning into a 500 fails the test.
"""

import asyncio
import json

import pytest
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.main import (
    MAX_ERROR_TEXT_LENGTH,
    MAX_VALIDATION_ERRORS,
    validation_error_handler,
)
from app.models import Ticket, User
from app.services.ticket_service import create_ticket


MARKER = "SECRET-marker-7c2e"

TRUNCATED_HEADER = "X-Validation-Errors-Truncated"

# JSON escapes as sent on the wire (raw strings: Python must not decode them).
LONE_SURROGATE = r"\ud800"


@pytest.fixture
def ticket(db_session: Session, customer_user: User) -> Ticket:
    return create_ticket(
        db_session,
        creator=customer_user,
        title="Payment failed",
        description="My card was declined.",
    )


def _strict_json(response) -> dict:
    """Parse the body as strict UTF-8 JSON (no NaN, no lone surrogates)."""

    def reject_constant(name: str):
        raise AssertionError(f"not valid JSON: {name}")

    data = json.loads(
        response.content.decode("utf-8"), parse_constant=reject_constant
    )
    # Escaped surrogates would parse but could not be encoded again.
    json.dumps(data, ensure_ascii=False).encode("utf-8")

    return data


def _assert_safe_422(response) -> list[dict]:
    assert response.status_code == 422

    errors = _strict_json(response)["detail"]

    assert isinstance(errors, list) and errors

    for error in errors:
        assert {"type", "loc", "msg"} <= set(error)
        assert "input" not in error

    assert MARKER not in response.text

    return errors


def _send(client: TestClient, method: str, url: str, raw: str, headers: dict):
    return client.request(
        method,
        url,
        content=raw.encode("utf-8"),
        headers={**headers, "Content-Type": "application/json"},
    )


# (method, URL template, body template): every JSON body endpoint. "@" is
# replaced with the hostile token.
VALUE_TARGETS = [
    ("POST", "/api/tickets", '{"title": @, "description": "Valid text"}'),
    ("POST", "/api/tickets", '{"title": "Valid", "description": @}'),
    (
        "POST",
        "/api/tickets",
        '{"title": "Valid", "description": "Valid text", "requester_name": @}',
    ),
    ("PATCH", "/api/tickets/{id}", '{"category": @}'),
    ("PATCH", "/api/tickets/{id}/status", '{"status": @, "expected_version": 1}'),
    ("PUT", "/api/tickets/{id}/assignment", '{"assigned_to_user_id": @}'),
    ("POST", "/api/tickets/{id}/messages", '{"content": @}'),
    ("POST", "/api/notifications/read-all", '{"up_to_id": @}'),
    (
        "POST",
        "/api/admin/users",
        '{"name": @, "email": "n@example.test", '
        '"password": "StrongPassword123!", "role": "agent"}',
    ),
]


@pytest.mark.parametrize(
    "token",
    ["NaN", "Infinity", "-Infinity", f'"{MARKER} {LONE_SURROGATE}"'],
    ids=["nan", "infinity", "negative-infinity", "lone-surrogate"],
)
@pytest.mark.parametrize(("method", "url", "body"), VALUE_TARGETS)
def test_unencodable_values_are_422(
    client: TestClient,
    ticket: Ticket,
    admin_headers: dict[str, str],
    method: str,
    url: str,
    body: str,
    token: str,
) -> None:
    response = _send(
        client,
        method,
        url.format(id=ticket.id),
        body.replace("@", token),
        admin_headers,
    )

    _assert_safe_422(response)


@pytest.mark.parametrize(
    "key",
    [LONE_SURROGATE, f"{MARKER}{LONE_SURROGATE}", r"\udfff\ud800"],
)
@pytest.mark.parametrize(
    ("url", "body"),
    [
        ("/api/tickets", '{"title": "Valid", "description": "Valid text", "@": 1}'),
        ("/api/notifications/read-all", '{"@": 1}'),
        ("/api/admin/users", '{"name": "n", "@": 1}'),
    ],
)
def test_lone_surrogate_object_key_is_422(
    client: TestClient,
    admin_headers: dict[str, str],
    url: str,
    body: str,
    key: str,
) -> None:
    response = _send(client, "POST", url, body.replace("@", key), admin_headers)

    _assert_safe_422(response)


@pytest.mark.parametrize(
    "payload",
    [
        {"title": MARKER * 20, "description": "Valid text"},
        {"title": "Valid", "description": MARKER * 1_000},
        {"title": "Valid", "description": f"{MARKER}\x00"},
        {"title": "Valid", "description": "Valid text", "priority": MARKER},
        {"title": "Valid", "description": "Valid text", "unexpected": MARKER},
        {"title": {"nested": MARKER}, "description": [MARKER]},
        {"description": MARKER},
        [MARKER],
        MARKER,
    ],
    ids=[
        "long-title",
        "long-description",
        "nul",
        "enum",
        "extra-field",
        "wrong-types",
        "missing-field",
        "array-body",
        "string-body",
    ],
)
def test_submitted_values_are_never_echoed(
    client: TestClient, agent_headers: dict[str, str], payload: object
) -> None:
    response = client.post("/api/tickets", json=payload, headers=agent_headers)

    _assert_safe_422(response)


def test_query_path_and_form_errors_have_no_input(
    client: TestClient, agent_headers: dict[str, str]
) -> None:
    responses = [
        client.get("/api/tickets", params={"limit": MARKER}, headers=agent_headers),
        client.get("/api/tickets", params={"status": MARKER}, headers=agent_headers),
        client.get(f"/api/tickets/{MARKER}", headers=agent_headers),
        client.post("/api/auth/login", data={"username": MARKER}),
    ]

    for response in responses:
        _assert_safe_422(response)


@pytest.mark.parametrize(
    "content",
    [MARKER.encode(), MARKER.encode() + b"\xff\xfe"],
    ids=["text", "invalid-utf-8"],
)
def test_non_json_content_type_is_422(
    client: TestClient, agent_headers: dict[str, str], content: bytes
) -> None:
    response = client.post(
        "/api/tickets",
        content=content,
        headers={**agent_headers, "Content-Type": "application/octet-stream"},
    )

    _assert_safe_422(response)


@pytest.mark.parametrize(
    "raw",
    ['{"title": ', f'{{"title": "{MARKER}" "x"}}', f"{MARKER}", '{"a": 1,}'],
)
def test_malformed_json_stays_422(
    client: TestClient, agent_headers: dict[str, str], raw: str
) -> None:
    response = _send(client, "POST", "/api/tickets", raw, agent_headers)

    [error] = _assert_safe_422(response)
    assert error["type"] == "json_invalid"
    assert error["loc"][0] == "body"
    assert error["ctx"]["error"]


def test_type_location_message_and_context_are_kept(
    client: TestClient, agent_headers: dict[str, str]
) -> None:
    response = client.post(
        "/api/tickets",
        json={"title": "ab", "description": "Valid text"},
        headers=agent_headers,
    )

    assert _assert_safe_422(response) == [
        {
            "type": "string_too_short",
            "loc": ["body", "title"],
            "msg": "String should have at least 3 characters",
            "ctx": {"min_length": 3},
        }
    ]
    assert TRUNCATED_HEADER not in response.headers


def test_long_rejected_key_is_shortened(
    client: TestClient, agent_headers: dict[str, str]
) -> None:
    response = client.post(
        "/api/tickets",
        json={"title": "Valid", "description": "Valid text", "k" * 50_000: 1},
        headers=agent_headers,
    )

    [error] = _assert_safe_422(response)
    assert error["loc"] == ["body", "k" * MAX_ERROR_TEXT_LENGTH]


def test_admin_validation_response_is_unchanged(
    client: TestClient, admin_headers: dict[str, str]
) -> None:
    response = client.post(
        "/api/admin/users",
        json={
            "name": "New",
            "email": "new@example.test",
            "password": "short",
            "role": "agent",
        },
        headers=admin_headers,
    )

    assert _assert_safe_422(response) == [
        {
            "type": "string_too_short",
            "loc": ["body", "password"],
            "msg": "String should have at least 12 characters",
            "ctx": {"min_length": 12},
        }
    ]


def _unknown_keys(count: int, value: object = MARKER) -> dict:
    """A valid ticket plus ``count`` unexpected keys (one error each)."""

    return {
        "title": "Valid title",
        "description": "Valid text",
        **{f"k{index:04d}": value for index in range(count)},
    }


def test_error_limit_is_100() -> None:
    assert MAX_VALIDATION_ERRORS == 100


@pytest.mark.parametrize(
    ("count", "truncated"),
    [(1, False), (99, False), (100, False), (101, True), (250, True)],
)
def test_at_most_100_errors_are_listed_in_order(
    client: TestClient,
    agent_headers: dict[str, str],
    count: int,
    truncated: bool,
) -> None:
    response = client.post(
        "/api/tickets", json=_unknown_keys(count), headers=agent_headers
    )

    errors = _assert_safe_422(response)

    assert [error["loc"] for error in errors] == [
        ["body", f"k{index:04d}"] for index in range(min(count, 100))
    ]
    assert {error["type"] for error in errors} == {"extra_forbidden"}
    assert response.headers.get(TRUNCATED_HEADER) == ("true" if truncated else None)


def test_field_errors_keep_their_place_before_the_cut(
    client: TestClient, agent_headers: dict[str, str]
) -> None:
    payload = {**_unknown_keys(200), "title": "ab", "description": "abc"}

    response = client.post("/api/tickets", json=payload, headers=agent_headers)

    errors = _assert_safe_422(response)
    assert len(errors) == 100
    assert [error["loc"][-1] for error in errors[:3]] == [
        "title",
        "description",
        "k0000",
    ]
    assert errors[-1]["loc"] == ["body", "k0097"]


@pytest.mark.parametrize(
    "value",
    [f'"{MARKER}"', f'"{MARKER} {LONE_SURROGATE}"', "NaN"],
    ids=["text", "lone-surrogate", "nan"],
)
@pytest.mark.parametrize("url", ["/api/tickets", "/api/admin/users"])
def test_thousands_of_unknown_keys_give_a_small_response(
    client: TestClient,
    admin_headers: dict[str, str],
    url: str,
    value: str,
) -> None:
    count = 2_500
    raw = "{" + ",".join(f'"k{i:04d}":{value}' for i in range(count)) + "}"
    assert len(raw) <= 131_072

    response = _send(client, "POST", url, raw, admin_headers)

    # Strict UTF-8 JSON with no input and no submitted value.
    errors = _assert_safe_422(response)
    assert len(errors) == 100
    assert response.headers[TRUNCATED_HEADER] == "true"
    assert int(response.headers["content-length"]) == len(response.content)
    assert len(response.content) < 20_000


def test_truncated_response_sanitises_the_errors_it_keeps() -> None:
    error = RequestValidationError(
        [
            {
                "type": "value_error",
                "loc": ("body", f"{index}\ud800"),
                "msg": "bad \udfff",
                "input": MARKER,
            }
            for index in range(150)
        ]
    )

    response = asyncio.run(validation_error_handler(None, error))
    body = response.body.decode("utf-8")
    detail = json.loads(body)["detail"]

    assert response.status_code == 422
    assert response.headers[TRUNCATED_HEADER] == "true"
    assert MARKER not in body
    assert detail == [
        {"type": "value_error", "loc": ["body", f"{index}?"], "msg": "bad ?"}
        for index in range(100)
    ]


def test_handler_sanitises_every_response_field() -> None:
    """Values pydantic does not produce today must still be safe to send."""

    error = RequestValidationError(
        [
            {
                "type": "value_error",
                "loc": ("body", "\ud800", 3),
                "msg": "bad \udfff " + "m" * 1_000,
                "input": MARKER,
                "ctx": {
                    "limit": float("nan"),
                    "values": [float("inf"), "\ud800"],
                    "error": ValueError(MARKER),
                    "\ud800": 1,
                },
            }
        ]
    )

    response = asyncio.run(validation_error_handler(None, error))
    body = response.body.decode("utf-8")
    [item] = json.loads(body)["detail"]

    assert response.status_code == 422
    assert MARKER not in body
    assert item["loc"] == ["body", "?", 3]
    assert len(item["msg"]) == MAX_ERROR_TEXT_LENGTH
    assert item["ctx"] == {
        "limit": None,
        "values": [None, "?"],
        "error": {},
        "?": 1,
    }
