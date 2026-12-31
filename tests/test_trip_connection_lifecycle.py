"""Connection setup errors must not leak a trip queue SQLite handle."""
from __future__ import annotations

import sqlite3

import pytest

from driver_voice_verify.verification.trip_review import TripReviews


def track_connections(monkeypatch, *, factory=None):
    real_connect = sqlite3.connect
    opened = []

    def connect(path, **kwargs):
        kwargs["timeout"] = 0
        if factory is not None:
            kwargs["factory"] = factory
        db = real_connect(path, **kwargs)
        opened.append(db)
        return db

    monkeypatch.setattr(sqlite3, "connect", connect)
    return opened


def assert_closed_and_release(opened):
    assert len(opened) == 1
    try:
        with pytest.raises(sqlite3.ProgrammingError, match="closed"):
            _ = opened[0].in_transaction
    finally:
        # Clean up even on a failing regression test.
        opened[0].close()


def test_corrupt_database_initialization_closes_connection(tmp_path, monkeypatch):
    path = tmp_path / "corrupt.sqlite3"
    path.write_bytes(b"ordinary invalid database fixture")
    with monkeypatch.context() as context:
        opened = track_connections(context)
        with pytest.raises(sqlite3.DatabaseError):
            TripReviews(path)
        assert_closed_and_release(opened)
    path.unlink()
    assert TripReviews(path).pending(10) == ([], 0)


def test_locked_startup_closes_connection_then_retry_succeeds(tmp_path, monkeypatch):
    path = tmp_path / "locked.sqlite3"
    initial = sqlite3.connect(path)
    try:
        initial.execute("CREATE TABLE fixture (n INTEGER)")
        initial.commit()
        initial.execute("BEGIN EXCLUSIVE")
        with monkeypatch.context() as context:
            opened = track_connections(context)
            with pytest.raises(sqlite3.OperationalError):
                TripReviews(path)
            assert_closed_and_release(opened)
    finally:
        initial.close()
    assert TripReviews(path).pending(10) == ([], 0)


def test_interrupted_setup_closes_connection(tmp_path, monkeypatch):
    class InterruptSetup(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if sql == "PRAGMA busy_timeout=5000":
                raise KeyboardInterrupt("fixture interrupt")
            return super().execute(sql, *args, **kwargs)

    path = tmp_path / "interrupt.sqlite3"
    with monkeypatch.context() as context:
        opened = track_connections(context, factory=InterruptSetup)
        with pytest.raises(KeyboardInterrupt, match="fixture interrupt"):
            TripReviews(path)
        assert_closed_and_release(opened)
    assert TripReviews(path).pending(10) == ([], 0)
