"""Migration 0006: tickets.prediction_model_version (Phase 13B).

Every test uses its own temporary SQLite file; the development database
is never opened.
"""

import importlib.util
import sqlite3
from pathlib import Path

import pytest
from alembic import command

from app.db.migrations import build_reference_schema, get_alembic_config, sqlite_url
from app.db.schema_inspection import compare_schemas, describe_schema
from app.models import Ticket
from sqlalchemy import create_engine


MIGRATION_0006 = (
    Path(__file__).resolve().parents[1]
    / "alembic"
    / "versions"
    / "0006_ticket_prediction_model_version.py"
)


def _config(path: Path):
    return get_alembic_config(sqlite_url(path), configure_logging=False)


def _connect(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path)


def _columns(path: Path) -> dict[str, tuple]:
    with _connect(path) as connection:
        return {
            row[1]: (row[2], bool(row[3]), row[4])
            for row in connection.execute("PRAGMA table_info(tickets)")
        }


def _rows(path: Path, table: str) -> list[tuple]:
    with _connect(path) as connection:
        return connection.execute(f"SELECT * FROM {table} ORDER BY 1").fetchall()


def _revision(path: Path) -> list[str]:
    with _connect(path) as connection:
        return [row[0] for row in connection.execute("SELECT version_num FROM alembic_version")]


@pytest.fixture
def database_0005(tmp_path: Path) -> Path:
    """A revision-0005 database with users, predicted tickets and history."""

    path = tmp_path / "phase12.db"
    command.upgrade(_config(path), "0005")

    with _connect(path) as connection:
        connection.execute("PRAGMA foreign_keys = ON")
        connection.executemany(
            "INSERT INTO users (id, name, email, password_hash, role, is_active, "
            "token_version, created_at) VALUES (?, ?, ?, 'x', ?, 1, 0, "
            "'2026-11-01 09:00:00.000000')",
            [
                (1, "Admin", "admin@example.test", "admin"),
                (2, "Agent", "agent@example.test", "agent"),
                (3, "Customer", "customer@example.test", "customer"),
            ],
        )
        connection.executemany(
            "INSERT INTO tickets (id, title, description, requester_name, "
            "predicted_category, category, prediction_confidence, priority, "
            "status, created_by_user_id, created_at, updated_at, "
            "assigned_to_user_id, assigned_at, version) VALUES "
            "(?, ?, ?, NULL, ?, ?, ?, ?, ?, 3, '2026-11-02 10:00:00.000000', "
            "'2026-11-02 10:00:00.000000', ?, NULL, ?)",
            [
                (1, "Refund", "Where is my refund?", "REFUND", "REFUND", 0.6024, "High", "Resolved", 2, 4),
                (2, "Login", "Cannot log in.", "ACCOUNT", None, 0.3069, "Medium", "In Progress", 2, 2),
                (3, "Hello", "No prediction.", None, None, None, "Low", "Open", None, 1),
            ],
        )
        connection.execute(
            "INSERT INTO ticket_events (ticket_id, event_type, actor_user_id, "
            "created_at) VALUES (1, 'created', 3, '2026-11-02 10:00:00.000000')"
        )
        connection.commit()

    return path


def test_revision_metadata() -> None:
    spec = importlib.util.spec_from_file_location("migration_0006", MIGRATION_0006)
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)

    assert migration.revision == "0006"
    assert migration.down_revision == "0005"


def test_upgrade_adds_a_nullable_column_and_keeps_every_row(database_0005: Path) -> None:
    tickets_before = _rows(database_0005, "tickets")
    others_before = {
        table: _rows(database_0005, table)
        for table in ("users", "ticket_events", "ticket_messages", "notifications", "revoked_tokens")
    }

    command.upgrade(_config(database_0005), "0006")

    assert _revision(database_0005) == ["0006"]
    assert _columns(database_0005)["prediction_model_version"] == ("VARCHAR(64)", False, None)
    # Existing tickets keep every value, including their predictions, and
    # receive NULL for the new column.
    assert _rows(database_0005, "tickets") == [row + (None,) for row in tickets_before]

    for table, rows in others_before.items():
        assert _rows(database_0005, table) == rows

    with _connect(database_0005) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []
        # No index: the column is never searched.
        indexes = connection.execute("PRAGMA index_list(tickets)").fetchall()
        assert not [row for row in indexes if "prediction_model_version" in row[1]]


def test_upgraded_schema_matches_the_models_and_keeps_constraints(database_0005: Path) -> None:
    command.upgrade(_config(database_0005), "0006")

    engine = create_engine(sqlite_url(database_0005))

    try:
        assert compare_schemas(build_reference_schema("0006"), describe_schema(engine)) == []
    finally:
        engine.dispose()

    with _connect(database_0005) as connection:
        with pytest.raises(sqlite3.IntegrityError):
            connection.execute("UPDATE tickets SET priority = 'Critical' WHERE id = 1")


def test_model_column_matches_the_migration() -> None:
    column = Ticket.__table__.c.prediction_model_version

    assert column.nullable is True
    assert column.type.length == 64
    assert column.index is not True


def test_new_tickets_can_store_a_model_version(database_0005: Path) -> None:
    command.upgrade(_config(database_0005), "head")

    with _connect(database_0005) as connection:
        connection.execute(
            "UPDATE tickets SET prediction_model_version = 'bitext-char-lr-2026.11.16' "
            "WHERE id = 1"
        )
        connection.execute("UPDATE tickets SET prediction_model_version = NULL WHERE id = 1")
        connection.commit()


def test_downgrade_restores_0005_and_upgrades_again(database_0005: Path) -> None:
    tickets_before = _rows(database_0005, "tickets")
    reference_0005 = build_reference_schema("0005")
    config = _config(database_0005)

    command.upgrade(config, "0006")

    with _connect(database_0005) as connection:
        connection.execute("UPDATE tickets SET prediction_model_version = 'v1' WHERE id = 2")
        connection.commit()

    command.downgrade(config, "0005")

    assert _revision(database_0005) == ["0005"]
    assert "prediction_model_version" not in _columns(database_0005)
    assert _rows(database_0005, "tickets") == tickets_before

    engine = create_engine(sqlite_url(database_0005))

    try:
        assert compare_schemas(reference_0005, describe_schema(engine)) == []
    finally:
        engine.dispose()

    with _connect(database_0005) as connection:
        assert connection.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert connection.execute("PRAGMA foreign_key_check").fetchall() == []

    command.upgrade(config, "0006")

    assert _revision(database_0005) == ["0006"]
    assert _rows(database_0005, "tickets") == [row + (None,) for row in tickets_before]


def test_offline_sql_adds_and_drops_only_the_column(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    config = _config(tmp_path / "never-created.db")

    command.upgrade(config, "0005:0006", sql=True)
    command.downgrade(config, "0006:0005", sql=True)
    output = capsys.readouterr().out

    assert "ALTER TABLE tickets ADD COLUMN prediction_model_version VARCHAR(64)" in output
    assert "ALTER TABLE tickets DROP COLUMN prediction_model_version" in output
    assert "CREATE TABLE _alembic_tmp" not in output
    assert not (tmp_path / "never-created.db").exists()
