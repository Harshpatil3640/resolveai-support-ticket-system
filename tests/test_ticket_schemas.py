
import pytest

from pydantic import ValidationError

from app.models.ticket import MAX_TICKET_DESCRIPTION_LENGTH
from app.schemas import TicketCreate, TicketUpdate
from app.schemas.ticket import TicketMessageCreate, TicketRead


VALID = {"title": "Payment issue", "description": "Customer was charged twice."}


def _create(**fields) -> TicketCreate:
    return TicketCreate(**{**VALID, **fields})


def _update(**fields) -> TicketUpdate:
    return TicketUpdate(**fields)


BOTH = pytest.mark.parametrize("build", [_create, _update], ids=["create", "update"])


def test_ticket_create_defaults() -> None:
    ticket = TicketCreate(
        title="Payment issue",
        description="Customer was charged twice.",
    )

    assert ticket.priority == "Medium"
    assert ticket.requester_name is None


def test_ticket_create_strips_whitespace() -> None:
    ticket = TicketCreate(
        title="  Payment issue  ",
        description="  Customer was charged twice.  ",
    )

    assert ticket.title == "Payment issue"
    assert ticket.description == "Customer was charged twice."


def test_ticket_create_rejects_invalid_priority() -> None:
    with pytest.raises(ValidationError):
        TicketCreate(
            title="Payment issue",
            description="Customer was charged twice.",
            priority="Urgent",
        )


def test_ticket_create_rejects_extra_fields() -> None:
    with pytest.raises(ValidationError):
        TicketCreate(
            title="Payment issue",
            description="Customer was charged twice.",
            predicted_category="Billing",
        )


def test_ticket_update_accepts_partial_data() -> None:
    update = TicketUpdate(
        priority="High",
        status="In Progress",
    )

    result = update.model_dump(exclude_unset=True)

    assert result == {
        "priority": "High",
        "status": "In Progress",
    }


def test_ticket_update_rejects_protected_fields() -> None:
    with pytest.raises(ValidationError):
        TicketUpdate(
            predicted_category="Orders",
        )


def test_ticket_update_rejects_empty_update() -> None:
    with pytest.raises(ValidationError):
        TicketUpdate()


def test_ticket_update_rejects_null_title() -> None:
    with pytest.raises(ValidationError):
        TicketUpdate(title=None)


# ---------------------------------------------------------------------------
# Length limits and text rules
# ---------------------------------------------------------------------------


def test_description_limit_is_10000() -> None:
    assert MAX_TICKET_DESCRIPTION_LENGTH == 10_000


@BOTH
@pytest.mark.parametrize(
    ("field", "length"),
    [("title", 3), ("title", 200), ("description", 5), ("description", 10_000)],
)
def test_boundary_lengths_are_accepted(build, field: str, length: int) -> None:
    # Code points, not bytes or UTF-16 units.
    value = "\U0001f600" * length

    assert getattr(build(**{field: value}), field) == value


@BOTH
@pytest.mark.parametrize(
    ("field", "length"),
    [("title", 2), ("title", 201), ("description", 4), ("description", 10_001)],
)
def test_lengths_outside_the_limits_are_rejected(
    build, field: str, length: int
) -> None:
    with pytest.raises(ValidationError):
        build(**{field: "x" * length})


@BOTH
@pytest.mark.parametrize(("field", "length"), [("title", 200), ("description", 10_000)])
def test_whitespace_is_stripped_before_the_maximum(
    build, field: str, length: int
) -> None:
    ticket = build(**{field: "  \n" + "x" * length + "\t  "})

    assert getattr(ticket, field) == "x" * length


@BOTH
@pytest.mark.parametrize(("field", "core"), [("title", "ab"), ("description", "abcd")])
def test_whitespace_is_stripped_before_the_minimum(
    build, field: str, core: str
) -> None:
    with pytest.raises(ValidationError):
        build(**{field: f"   {core}   "})


@BOTH
@pytest.mark.parametrize("field", ["title", "description"])
@pytest.mark.parametrize(
    "value",
    ["", "          ", "\n\t \r\n  ", 12345, 1.5, True, ["text"], {"a": "b"}],
)
def test_empty_blank_and_non_string_values_are_rejected(
    build, field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        build(**{field: value})


@pytest.mark.parametrize(
    ("build", "field"),
    [
        (_create, "title"),
        (_create, "description"),
        (_create, "requester_name"),
        (_update, "title"),
        (_update, "description"),
        (_update, "requester_name"),
        (_update, "category"),
    ],
)
@pytest.mark.parametrize(
    "value", ["\x00abcdef", "abc\x00def", "abcdef\x00", "\x00" * 6, "  abcdef\x00  "]
)
def test_nul_characters_are_rejected(build, field: str, value: str) -> None:
    with pytest.raises(ValidationError) as error:
        build(**{field: value})

    [item] = error.value.errors()
    assert item["loc"] == (field,)
    assert item["msg"] == "Value error, Text must not contain NUL characters."


def test_optional_fields_keep_their_null_and_blank_handling() -> None:
    created = _create(requester_name="   ")
    updated = _update(requester_name=None, category=None)

    assert created.requester_name == ""
    assert _create(requester_name=None).requester_name is None
    assert updated.model_dump(exclude_unset=True) == {
        "requester_name": None,
        "category": None,
    }
    assert _update(category="  ").category == ""


def test_read_schema_accepts_an_older_over_limit_description() -> None:
    long_text = "x" * (MAX_TICKET_DESCRIPTION_LENGTH * 2)

    ticket = TicketRead(
        id=1,
        title="Old ticket",
        description=long_text,
        requester_name=None,
        predicted_category=None,
        category=None,
        prediction_confidence=None,
        priority="Low",
        status="Open",
        created_by_user_id=1,
        created_at="2026-01-01T00:00:00Z",
        updated_at="2026-01-01T00:00:00Z",
    )

    assert ticket.description == long_text


@pytest.mark.parametrize("content", ["x", "x" * 10_000, f"  {'x' * 10_000}  "])
def test_message_length_limits_are_unchanged(content: str) -> None:
    assert TicketMessageCreate(content=content).content == content.strip()


@pytest.mark.parametrize(
    "content", ["", "    ", "x" * 10_001, "\x00", "\x00hello", "hel\x00lo"]
)
def test_invalid_message_content_is_rejected(content: str) -> None:
    with pytest.raises(ValidationError):
        TicketMessageCreate(content=content)
