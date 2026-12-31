"""Visible queue pagination must not count or skip malformed text rows."""

import json
import sqlite3
from contextlib import closing

import pytest

from driver_voice_verify.verification.template_store import VoiceTemplateStore
from driver_voice_verify.verification.trip_review import TripReviews


@pytest.mark.parametrize("bad_index", [0, 2, 4])
def test_trip_pages_are_complete_when_damaged_row_is_quarantined(tmp_path, bad_index):
    store = TripReviews(tmp_path / "queue.sqlite3")
    with closing(sqlite3.connect(store.path)) as db, db:
        for i in range(5):
            key = f"Q-{i}"
            details = (
                "damaged fixture"
                if i == bad_index
                else json.dumps(
                    {
                        "trip_id": key,
                        "state": "pending",
                        "history": [],
                    }
                )
            )
            db.execute(
                "INSERT INTO trip_reviews VALUES (?,?,?,?,?)",
                (key, "fixture", "pending", details, f"2026-01-01T00:00:0{i}+00:00"),
            )
    expected = [f"Q-{i}" for i in range(5) if i != bad_index]
    first, total = store.pending(2, 0)
    second, total2 = store.pending(2, 2)
    empty, total3 = store.pending(2, 4)
    assert total == total2 == total3 == 4
    assert [r["trip_id"] for r in first + second] == expected
    assert not empty
    with closing(sqlite3.connect(store.path)) as db, db:
        row = db.execute(
            "SELECT state FROM trip_reviews WHERE trip_id=?", (f"Q-{bad_index}",)
        ).fetchone()
    assert row == ("pending",)  # pending 只读，隔离在启动回填时完成


@pytest.mark.parametrize("bad_index", [0, 2, 4])
@pytest.mark.parametrize("status", ["PENDING", None])
def test_ticket_pages_count_only_valid_display_rows(tmp_path, bad_index, status):
    store = VoiceTemplateStore(tmp_path / "tickets.sqlite3")
    with closing(sqlite3.connect(store.db_path)) as db, db:
        for i in range(5):
            # Placeholder numeric schema fields, not produced by any model.
            note = sqlite3.Binary(b"\xff") if i == bad_index else "ordinary fixture"
            db.execute(
                "INSERT INTO review_tickets(ticket_id,driver_id,cosine_similarity,"
                "natural_speech_prob,status,ai_note,reviewer_id,created_at,resolved_at)"
                "VALUES (?,?,?,?,?,?,?,?,?)",
                (
                    f"T-{i}",
                    "fixture",
                    0.0,
                    0.0,
                    "PENDING",
                    note,
                    None,
                    f"2026-01-01T00:00:0{i}+00:00",
                    None,
                ),
            )
    expected = [f"T-{i}" for i in range(5) if i != bad_index]
    first, total = store.list_review_tickets_page(status=status, limit=2, offset=0)
    second, total2 = store.list_review_tickets_page(status=status, limit=2, offset=2)
    empty, total3 = store.list_review_tickets_page(status=status, limit=2, offset=4)
    assert total == total2 == total3 == 4
    assert [r.ticket_id for r in first + second] == expected
    assert not empty
