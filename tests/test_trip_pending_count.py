"""待办角标遵循复核权限，缓存只保存可见总数。"""

import os
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient

from driver_voice_verify.api.app import create_app
from driver_voice_verify.config import Settings
from driver_voice_verify.verification.pending_count import COUNT_TTL_SECONDS, PendingCount
from driver_voice_verify.verification.trip_review import TripReviews

ROOT = "/api/v1/trip-reviews"
COUNT = ROOT + "/queue/count"
SOURCE = {"Authorization": "Bearer source"}
REVIEW = {"Authorization": "Bearer review"}
CASE = dict(trip_id="queue", driver_id="D-3", risk_ref="R-3", trigger="identity_alert")
ACTION = dict(version=1, action="verify", evidence_ref="E-3", evidence_type="identity_recheck")


def make_app(tmp_path, redis_url=""):
    cfg = Settings(
        api_auth_token="source",
        reviewer_api_token="review",
        store_db_path=tmp_path / "trips.sqlite3",
        trip_redis_url=redis_url,
    )
    pipe = SimpleNamespace(
        settings=cfg,
        store=SimpleNamespace(db_path=cfg.store_db_path),
        filter_weights_loaded=True,
        vad=SimpleNamespace(mode="test"),
        campp=SimpleNamespace(mode="test", encoder_id="test"),
        review_llm=SimpleNamespace(mode="test"),
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    return cfg, create_app(pipeline=pipe)


def test_count_matches_visible_queue_and_preserves_trip_route(tmp_path):
    cfg, app = make_app(tmp_path)
    with TestClient(app) as client:
        assert client.get(COUNT).status_code == 403
        assert client.get(COUNT, headers=SOURCE).status_code == 403
        assert client.post(ROOT, data=CASE, headers=SOURCE).status_code == 201
        assert client.get(ROOT + "/queue", headers=REVIEW).json()["trip_id"] == "queue"
        with closing(sqlite3.connect(cfg.store_db_path)) as db, db:
            db.execute("INSERT INTO trip_reviews VALUES ('broken','D','pending','{','')")
        assert client.get(COUNT, headers=REVIEW).json() == {"total": 1}
        assert client.get(ROOT, headers=REVIEW).headers["X-Total-Count"] == "1"


def test_cache_failure_does_not_fail_committed_operations(tmp_path, monkeypatch, caplog):
    redis = pytest.importorskip("redis")
    failed = Mock()
    failed.get.side_effect = redis.ConnectionError("unavailable")
    failed.set.side_effect = redis.TimeoutError("slow")
    monkeypatch.setattr(redis.Redis, "from_url", Mock(return_value=failed))
    cfg, app = make_app(tmp_path, "redis://:private-value@example.invalid:6379/0")
    with TestClient(app) as client:
        assert client.post(ROOT, data=CASE, headers=SOURCE).status_code == 201
        assert client.get(COUNT, headers=REVIEW).json() == {"total": 1}
        result = client.post(ROOT + "/queue/actions", json=ACTION, headers=REVIEW)
        assert result.json()["state"] == "verified"
        assert client.get(COUNT, headers=REVIEW).json() == {"total": 0}
    assert failed.set.call_count == 2
    failed.close.assert_called_once()
    assert "private-value" not in caplog.text + cfg.model_dump_json()


def test_real_redis_count_and_concurrent_invalidation(tmp_path, monkeypatch):
    url = os.getenv("TRIP_TEST_REDIS_URL")
    if not url:
        pytest.skip("设置 TRIP_TEST_REDIS_URL 后在隔离的 Redis 上执行集成测试")
    cfg, app = make_app(tmp_path, url)
    cache = PendingCount(TripReviews(cfg.store_db_path), cfg)
    redis, key = cache._client, cache._key
    with closing(cache), TestClient(app) as client:
        try:
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 0}
            assert redis.get(key) == b"0"
            assert 0 < redis.ttl(key) <= COUNT_TTL_SECONDS
            redis.set(key, 99, ex=COUNT_TTL_SECONDS)
            assert client.get(COUNT, headers=SOURCE).status_code == 403
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 99}
            assert client.get(ROOT, headers=REVIEW).headers["X-Total-Count"] == "0"
            redis.delete(key)

            def slow_read():
                # 模拟另一个实例在本次数据库快照之后、缓存回填之前完成建单。
                assert client.post(ROOT, data=CASE, headers=SOURCE).status_code == 201
                return 0

            monkeypatch.setattr(cache, "_load", slow_read)
            assert cache.get() == 0
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 1}
            assert client.post(ROOT, data=CASE, headers=SOURCE).status_code == 201
            assert redis.get(key) == b"1"  # 重放没有清除缓存
            path = ROOT + "/queue/actions"
            recheck = dict(
                version=1,
                action="request_recheck",
                evidence_ref="REQ-3",
                evidence_type="recheck_request",
            )
            assert client.post(path, json=recheck, headers=REVIEW).status_code == 200
            assert not redis.get(key)  # 补核仍在可见队列中，成功流转也应失效
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 1}
            verify = {**ACTION, "version": 2}
            assert client.post(path, json=verify, headers=REVIEW).status_code == 200
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 0}
            assert client.post(path, json=verify, headers=REVIEW).status_code == 409
            assert redis.get(key) == b"0"  # 冲突没有清除缓存
            redis.set(key, b"broken", ex=COUNT_TTL_SECONDS)
            assert client.get(COUNT, headers=REVIEW).json() == {"total": 0}
            assert redis.get(key) == b"0"
        finally:
            redis.delete(key)
