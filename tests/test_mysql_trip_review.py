"""设置 TRIP_TEST_MYSQL_URL 指向独立空测试库后执行。只清理由本次测试写入的行。"""

import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from driver_voice_verify.api.app import create_app
from driver_voice_verify.config import Settings, secret_value
from driver_voice_verify.verification.trip_review import (
    ReviewAction,
    ReviewConflict,
    ReviewCorrupt,
    ReviewMissing,
    TripReviews,
    create_trip_reviews,
)


def test_factory_defaults_to_sqlite_and_masks_url(tmp_path, monkeypatch):
    path = tmp_path / "templates.sqlite3"
    assert type(create_trip_reviews(path)) is TripReviews
    monkeypatch.setenv("TRIP_MYSQL_URL", "mysql://test:sample-secret@localhost:invalid/db")
    cfg = Settings()
    assert "sample-secret" not in repr(cfg) + cfg.model_dump_json()
    with pytest.raises(ValueError, match="TRIP_MYSQL_URL") as exc:
        create_trip_reviews(path, secret_value(cfg.trip_mysql_url))
    assert "sample-secret" not in str(exc.value)


@pytest.fixture
def mysql(tmp_path, monkeypatch):
    url = os.environ.get("TRIP_TEST_MYSQL_URL")
    if not url:
        pytest.skip("需设置独立测试库 TRIP_TEST_MYSQL_URL")
    monkeypatch.setenv("TRIP_MYSQL_URL", url)
    cfg = Settings(store_db_path=tmp_path / "templates.sqlite3")
    store = create_trip_reviews(cfg.store_db_path, secret_value(cfg.trip_mysql_url))
    prefix = f"t{uuid4().hex}-"
    try:
        yield store, prefix, cfg
    finally:
        with store._transaction() as cur:
            cur.execute("DELETE FROM trip_review_refs WHERE trip_id LIKE %s", (prefix + "%",))
            cur.execute("DELETE FROM trip_reviews WHERE trip_id LIKE %s", (prefix + "%",))


def _incident(key):
    return dict(
        trip_id=key,
        driver_id="D-1",
        risk_ref=key + "-risk",
        trigger="passenger_report",
        result=None,
        audio_ref=None,
        encoder="test",
        thresholds=(0.38, 0.62),
    )


def _verify(ref, version=1):
    return ReviewAction(
        version=version, action="verify", evidence_type="identity_recheck", evidence_ref=ref
    )


def test_mysql_concurrent_create_and_version_conflict(mysql):
    store, key, cfg = mysql
    barrier = Barrier(8, timeout=20)

    def submit(_):
        barrier.wait()
        return store.open(**_incident(key))

    def act(i):
        barrier.wait()
        try:
            return store.act(key, _verify(f"{key}-result-{i}"), "alice")["state"]
        except ReviewConflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=8) as workers:
        cases = list(workers.map(submit, range(8)))
        assert cases == [cases[0]] * 8
        with pytest.raises(ReviewConflict):
            store.open(**{**_incident(key), "driver_id": "D-2"})
        results = list(workers.map(act, range(8)))
    assert results.count("verified") == 1 and results.count("conflict") == 7
    reopened = create_trip_reviews(cfg.store_db_path, secret_value(cfg.trip_mysql_url))
    case = reopened.get(key)
    assert case["version"] == 2 and len(case["history"]) == 1
    assert reopened.open(**_incident(key)) == case
    assert not cfg.store_db_path.exists()
    with reopened._transaction() as cur:
        cur.execute("SELECT COUNT(*) FROM trip_review_refs WHERE trip_id=%s", (key,))
        assert cur.fetchone()[0] == 2

    # 另一组独立连接抢占同一凭据，失败者的工单必须一起回滚。
    def claim(i):
        barrier.wait()
        try:
            store.open(**{**_incident(f"{key}claim-{i}"), "risk_ref": key + "shared"})
            return True
        except ReviewConflict:
            return False

    with ThreadPoolExecutor(max_workers=8) as workers:
        assert sum(workers.map(claim, range(8))) == 1
    with reopened._transaction() as cur:
        cur.execute("SELECT COUNT(*) FROM trip_reviews WHERE trip_id LIKE %s", (key + "claim-%",))
        assert cur.fetchone()[0] == 1


def test_mysql_references_history_and_rollback(mysql):
    store, key, _ = mysql
    a, b = key + "a", key + "A"
    store.open(**_incident(a))
    store.open(**_incident(b))
    request = ReviewAction(
        version=1,
        action="request_recheck",
        evidence_type="recheck_request",
        evidence_ref=key + "req",
    )
    assert store.act(a, request, "alice")["state"] == "awaiting_recheck"
    with pytest.raises(ReviewConflict):
        store.act(a, request.model_copy(update={"version": 2}), "alice")
    with pytest.raises(ReviewConflict):
        store.act(b, _verify(key + "req"), "bob")
    refer = ReviewAction(
        version=2,
        action="refer",
        evidence_type="offline_review",
        evidence_ref=key + "evidence",
        referral_ref=b + "-risk",
    )
    with pytest.raises(ReviewConflict):
        store.act(a, refer, "bob")
    assert store.get(a)["version"] == 2
    result = store.act(a, refer.model_copy(update={"referral_ref": key + "receipt"}), "bob")
    assert result["state"] == "referred" and result["version"] == 3
    assert [r["actor"] for r in store.get(a)["history"]] == ["alice", "bob"]
    with pytest.raises(ReviewConflict):
        store.open(**{**_incident(key), "risk_ref": key + "receipt"})
    assert not store.exists(key)
    with pytest.raises(ReviewMissing):
        store.get(key)


def test_mysql_template_version_checked_against_sqlite(mysql):
    store, key, cfg = mysql
    result = SimpleNamespace(
        driver_id="D-1", segments=[], template_version=1, excluded_overlap_count=0
    )
    fields = {**_incident(key), "result": result, "audio_ref": key + "audio"}
    with pytest.raises(ReviewConflict):
        store.open(**fields)
    with closing(sqlite3.connect(cfg.store_db_path)) as db, db:
        db.execute("CREATE TABLE driver_templates(driver_id TEXT PRIMARY KEY, version INTEGER)")
        db.execute("INSERT INTO driver_templates VALUES ('D-1', 2)")
    with pytest.raises(ReviewConflict):
        store.open(**fields)
    assert not store.exists(key)
    result.template_version = 2
    assert store.open(**fields)["template_version"] == 2
    with pytest.raises(ReviewConflict):
        store.open(**{**_incident(key + "other"), "risk_ref": key + "audio"})
    with closing(sqlite3.connect(cfg.store_db_path)) as db:
        assert db.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ("driver_templates",)
        ]


def test_mysql_visible_pagination_ignores_corrupt_rows(mysql):
    store, key, _ = mysql
    for suffix in "cabd":
        store.open(**_incident(key + suffix))
    with store._transaction() as cur:
        cur.execute("UPDATE trip_reviews SET created_at='2000' WHERE trip_id LIKE %s", (key + "%",))
        cur.execute("UPDATE trip_reviews SET details='broken' WHERE trip_id=%s", (key + "b",))
        cur.execute(
            "UPDATE trip_reviews SET state='awaiting_recheck' WHERE trip_id=%s", (key + "d",)
        )
    with pytest.raises(ReviewCorrupt):
        store.get(key + "b")
    first, total = store.pending(1)
    second, repeated = store.pending(1, 1)
    assert total == repeated == 2 and store.pending(1, 2) == ([], 2)
    assert [r["trip_id"] for r in first + second] == [key + "a", key + "c"]
    assert all("history" not in r and "segments" not in r for r in first + second)


async def test_mysql_api_uses_selected_store(mysql):
    store, key, cfg = mysql
    pipe = SimpleNamespace(
        settings=cfg,
        store=SimpleNamespace(db_path=cfg.store_db_path),
        filter_weights_loaded=False,
        vad=SimpleNamespace(mode="mock"),
        campp=SimpleNamespace(mode="mock", encoder_id="test"),
        review_llm=SimpleNamespace(mode="mock"),
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    fields = dict(trip_id=key, driver_id="D-1", trigger="identity_alert", risk_ref=key + "risk")
    app = create_app(pipeline=pipe)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        root = "/api/v1/trip-reviews"
        first = await client.post(root, data=fields)
        retry = await client.post(root, data=fields)
        assert first.status_code == retry.status_code == 201
        assert first.json() == retry.json() == store.get(key)
        conflict = await client.post(root, data={**fields, "driver_id": "D-2"})
        assert conflict.status_code == 409
    assert not cfg.store_db_path.exists()
