"""第 27-51 条 bug 回归测试（API / 配置 / 日志 / 模板库 / 行程复核）。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import io
import json
import logging
import os
import secrets
import sqlite3
import stat
import threading
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from driver_voice_verify.api.app import create_app
from driver_voice_verify.config import Settings, secret_value
from driver_voice_verify.exceptions import AudioValidationError
from driver_voice_verify.logging_utils import redact_secrets, setup_logging
from driver_voice_verify.schemas import RecordingVerificationResponse, ReviewTicket
from driver_voice_verify.verification import template_store as ts_module
from driver_voice_verify.verification.template_store import VoiceTemplateStore
from driver_voice_verify.verification.trip_review import (
    ReviewAction,
    ReviewConflict,
    ReviewCorrupt,
    TripReviews,
)

API_TOKEN = "Api-Token-9f27c1d4e8b6a3057zQ!"
ENC_KEY = "Enc-Key-51bd90a2f7c4e6d8130xY#"
REVIEWER_TOKEN = "Rev-Token-73ac05e9b1d648f2wZ$"


def _vec(index: int = 0) -> np.ndarray:
    vec = np.zeros(192, dtype=np.float32)
    vec[index] = 1.0
    return vec


def _prod_settings(**overrides) -> Settings:
    kwargs = {
        "_env_file": None,
        "app_env": "production",
        "api_auth_token": API_TOKEN,
        "template_encryption_key": ENC_KEY,
    }
    kwargs.update(overrides)
    return Settings(**kwargs)


@contextmanager
def _client(tmp_path: Path, cfg: Settings | None = None, store=None, **pipe_overrides):
    cfg = cfg or Settings(_env_file=None, store_db_path=tmp_path / "api.sqlite3")
    store = store or VoiceTemplateStore(cfg.store_db_path)
    pipe = SimpleNamespace(
        settings=cfg,
        store=store,
        filter_weights_loaded=True,
        vad=SimpleNamespace(mode="stub"),
        campp=SimpleNamespace(mode="stub", encoder_id="stub:1"),
        review_llm=SimpleNamespace(mode="mock"),
        reject_threshold=0.38,
        accept_threshold=0.62,
        **pipe_overrides,
    )
    with TestClient(create_app(settings=cfg, pipeline=pipe)) as client:
        yield client, cfg, store, pipe


# ---------------------------------------------------------------- 27 请求 ID
def test_27_request_id_sanitized(tmp_path: Path) -> None:
    with _client(tmp_path) as (client, *_):
        ok = client.get("/healthz", headers={"X-Request-ID": "req-abc_123"})
        assert ok.headers["x-request-id"] == "req-abc_123"
        for bad in ("中文请求编号", "x" * 500, "bad id with spaces", "a/b"):
            request = client.build_request("GET", "/healthz")
            request.headers.raw.append((b"x-request-id", bad.encode("utf-8")))
            resp = client.send(request)
            assert resp.status_code == 200
            echoed = resp.headers["x-request-id"]
            assert echoed != bad and len(echoed) <= 64
            echoed.encode("latin-1")  # 不再因非 latin-1 变 500


# ---------------------------------------------------------------- 28 配置一致性
def test_28_settings_pipeline_mismatch_rejected(tmp_path: Path) -> None:
    cfg_outer = Settings(_env_file=None, store_db_path=tmp_path / "a.sqlite3")
    cfg_pipe = _prod_settings(store_db_path=tmp_path / "a.sqlite3")
    pipe = SimpleNamespace(settings=cfg_pipe, store=SimpleNamespace(db_path=cfg_pipe.store_db_path))
    with pytest.raises(ValueError, match="不一致"):
        create_app(settings=cfg_outer, pipeline=pipe)
    # 构造后改写字段绕过生产检查同样被复核拦截
    cfg = _prod_settings(store_db_path=tmp_path / "b.sqlite3")
    object.__setattr__(cfg, "api_auth_token", "short")  # 绕过赋值校验
    with pytest.raises(ValueError, match="API_AUTH_TOKEN"):
        create_app(settings=cfg)


# ---------------------------------------------------------------- 29/46 分页
def test_29_reviews_pagination_and_total_header(tmp_path: Path) -> None:
    with _client(tmp_path) as (client, _cfg, store, _pipe):
        for i in range(5):
            store.create_review_ticket(
                driver_id="DRV-1", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note=f"n{i}"
            )
        page1 = client.get("/api/v1/reviews", params={"limit": 2, "offset": 0})
        assert page1.status_code == 200
        assert page1.headers["x-total-count"] == "5"
        assert page1.headers["x-has-more"] == "true"
        assert [t["ai_note"] for t in page1.json()] == ["n0", "n1"]  # 最旧优先
        page3 = client.get("/api/v1/reviews", params={"limit": 2, "offset": 4})
        assert [t["ai_note"] for t in page3.json()] == ["n4"]
        assert page3.headers["x-has-more"] == "false"


def test_46_huge_offset_is_422_not_500(tmp_path: Path) -> None:
    with _client(tmp_path) as (client, *_):
        huge = str(10**30)
        assert client.get("/api/v1/trip-reviews", params={"offset": huge}).status_code == 422
        assert client.get("/api/v1/reviews", params={"offset": huge}).status_code == 422
    reviews = TripReviews(tmp_path / "t.sqlite3")
    assert reviews.pending(10, offset=10**30) == ([], 0)  # store 层钳制不溢出


# ---------------------------------------------------------------- 30/49 损坏行与快照
def _open_trip(reviews: TripReviews, trip_id: str, risk_ref: str) -> None:
    reviews.open(
        trip_id=trip_id,
        driver_id="DRV-1",
        trigger="identity_alert",
        risk_ref=risk_ref,
        audio_ref=None,
        result=None,
        encoder="enc",
        thresholds=(0.38, 0.62),
    )


def test_30_corrupt_row_isolated_not_fatal(tmp_path: Path) -> None:
    db = tmp_path / "trip.sqlite3"
    reviews = TripReviews(db)
    _open_trip(reviews, "TR-GOOD", "RISK-GOOD")
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO trip_reviews VALUES (?,?,?,?,?)",
            ("TR-BAD", "DRV-1", "pending", "{broken json", "2026-01-01T00:00:00+00:00"),
        )
    # 重启构造不崩（回填已完成标记，不再全表扫描）；pending 跳过并隔离损坏行
    reopened = TripReviews(db)
    items, total = reopened.pending(10)
    assert [i["trip_id"] for i in items] == ["TR-GOOD"]
    assert total == 1
    with sqlite3.connect(db) as conn:
        state = conn.execute("SELECT state FROM trip_reviews WHERE trip_id='TR-BAD'").fetchone()[0]
    assert state == "quarantined"
    with pytest.raises(ReviewCorrupt):
        reopened.get("TR-BAD")
    # 存量库首次升级时损坏行同样隔离
    db2 = tmp_path / "legacy.sqlite3"
    with sqlite3.connect(db2) as conn:
        conn.execute(
            "CREATE TABLE trip_reviews (trip_id TEXT PRIMARY KEY, driver_id TEXT NOT NULL,"
            " state TEXT NOT NULL, details TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
        conn.execute(
            "INSERT INTO trip_reviews VALUES ('TR-X','DRV-1','pending','not-json','2026-01-01')"
        )
    legacy = TripReviews(db2)  # 不抛
    assert legacy.pending(10) == ([], 0)


def test_49_pending_total_matches_page_snapshot(tmp_path: Path) -> None:
    reviews = TripReviews(tmp_path / "snap.sqlite3")
    for i in range(3):
        _open_trip(reviews, f"TR-{i}", f"RISK-{i}")
    items, total = reviews.pending(2, offset=2)
    assert total == 3 and len(items) == 1


# ---------------------------------------------------------------- 31 凭据防复用
def test_31_risk_and_audio_refs_globally_unique(tmp_path: Path) -> None:
    reviews = TripReviews(tmp_path / "refs.sqlite3")
    reviews.open(
        trip_id="TR-1",
        driver_id="DRV-1",
        trigger="identity_alert",
        risk_ref="RISK-1",
        audio_ref="AUDIO-1",
        result=None,
        encoder="enc",
        thresholds=(0.38, 0.62),
    )
    with pytest.raises(ReviewConflict, match="跨行程复用"):
        _open_trip(reviews, "TR-2", "RISK-1")
    with pytest.raises(ReviewConflict, match="跨行程复用"):
        reviews.open(
            trip_id="TR-3",
            driver_id="DRV-1",
            trigger="identity_alert",
            risk_ref="RISK-3",
            audio_ref="AUDIO-1",
            result=None,
            encoder="enc",
            thresholds=(0.38, 0.62),
        )
    _open_trip(reviews, "TR-4", "RISK-4")
    with pytest.raises(ReviewConflict, match="跨行程复用"):
        reviews.act(
            "TR-4",
            ReviewAction(
                version=1,
                action="verify",
                evidence_type="identity_recheck",
                evidence_ref="RISK-1",  # 拿别行程的 risk_ref 当核验回执
            ),
            "auditor",
        )


# ---------------------------------------------------------------- 32/38 加密升级与 AAD
def _legacy_cipher(plain: str, version: int) -> str:
    nonce = secrets.token_bytes(16)
    raw = plain.encode()
    if version == 1:
        enc_k = hashlib.pbkdf2_hmac("sha256", ENC_KEY.encode(), b"voice-enc:" + nonce, 10_000, 32)
        mac_k = hashlib.pbkdf2_hmac("sha256", ENC_KEY.encode(), b"voice-mac:" + nonce, 10_000, 32)
        aad = b""
        prefix = "ENCv1:"
    else:
        enc_k = hashlib.pbkdf2_hmac(
            "sha256", ENC_KEY.encode(), b"voice-enc-v2:" + nonce, 120_000, 32
        )
        mac_k = hashlib.pbkdf2_hmac(
            "sha256", ENC_KEY.encode(), b"voice-mac-v2:" + nonce, 120_000, 32
        )
        inner = b"DRV-A:1"
        aad = b"v2|" + len(inner).to_bytes(4, "big") + inner
        prefix = "ENCv2:"
    stream = bytearray()
    counter = 0
    while len(stream) < len(raw):
        stream.extend(hmac.new(enc_k, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest())
        counter += 1
    cipher = bytes(a ^ b for a, b in zip(raw, bytes(stream[: len(raw)]), strict=True))
    tag = hmac.new(mac_k, aad + nonce + cipher, hashlib.sha256).hexdigest()
    return f"{prefix}{nonce.hex()}:{base64.urlsafe_b64encode(cipher).decode()}:{tag}"


@pytest.mark.parametrize("legacy_version", [1, 2])
def test_32_legacy_cipher_auto_upgraded(tmp_path: Path, legacy_version: int) -> None:
    db = tmp_path / f"enc{legacy_version}.sqlite3"
    store = VoiceTemplateStore(db, encryption_key=ENC_KEY)
    store.enroll_driver("DRV-A", [_vec()], encoder_id="enc")
    plain = json.dumps([round(float(x), 6) for x in _vec().tolist()])
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE driver_templates SET embedding_json=? WHERE driver_id='DRV-A'",
            (_legacy_cipher(plain, legacy_version),),
        )
    loaded, version = store.get_template("DRV-A", encoder_id="enc")  # type: ignore[misc]
    assert version == 1 and np.allclose(loaded, _vec(), atol=1e-4)
    with sqlite3.connect(db) as conn:
        stored = conn.execute(
            "SELECT embedding_json FROM driver_templates WHERE driver_id='DRV-A'"
        ).fetchone()[0]
    assert stored.startswith("ENCv3:")  # 读到即升级，不再保留降级格式


def test_38_aad_binds_encoder_and_sample_count(tmp_path: Path) -> None:
    db = tmp_path / "aad.sqlite3"
    store = VoiceTemplateStore(db, encryption_key=ENC_KEY)
    store.enroll_driver("DRV-A", [_vec()], encoder_id="enc-1")
    with sqlite3.connect(db) as conn:
        stored = conn.execute(
            "SELECT embedding_json FROM driver_templates WHERE driver_id='DRV-A'"
        ).fetchone()[0]
    assert stored.startswith("ENCv3:")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE driver_templates SET encoder_id='enc-2' WHERE driver_id='DRV-A'")
    with pytest.raises(AudioValidationError, match="完整性校验失败"):
        store.get_template("DRV-A")  # 不传 encoder_id 也被 AAD 拦截
    with sqlite3.connect(db) as conn:
        conn.execute(
            "UPDATE driver_templates SET encoder_id='enc-1', sample_count=99 WHERE driver_id='DRV-A'"
        )
    with pytest.raises(AudioValidationError, match="完整性校验失败"):
        store.get_template("DRV-A", encoder_id="enc-1")


# ---------------------------------------------------------------- 33 KDF 移出写锁
def test_33_kdf_runs_outside_write_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db = tmp_path / "kdf.sqlite3"
    store = VoiceTemplateStore(db, encryption_key=ENC_KEY)
    encrypt_started = threading.Event()
    real_encrypt = ts_module._encrypt_embedding_json

    def spy(*args, **kwargs):
        encrypt_started.set()
        return real_encrypt(*args, **kwargs)

    monkeypatch.setattr(ts_module, "_encrypt_embedding_json", spy)
    blocker = sqlite3.connect(db)
    blocker.execute("BEGIN IMMEDIATE")
    blocker.execute("UPDATE driver_templates SET version=version WHERE 0")
    result: dict = {}
    thread = threading.Thread(
        target=lambda: result.update(value=store.enroll_driver("DRV-A", [_vec()], encoder_id="enc"))
    )
    thread.start()
    try:
        # 写锁被占时加密已在锁外进行（旧实现会先卡在 BEGIN IMMEDIATE，加密迟迟不开始）
        assert encrypt_started.wait(timeout=5)
    finally:
        blocker.execute("ROLLBACK")
        blocker.close()
    thread.join(timeout=10)
    assert result["value"] == (1, 1)


# ---------------------------------------------------------------- 34 权限
@pytest.mark.skipif(os.name != "posix", reason="POSIX 权限")
def test_34_db_files_chmod_0600(tmp_path: Path) -> None:
    db = tmp_path / "perm.sqlite3"
    store = VoiceTemplateStore(db, encryption_key=ENC_KEY)
    store.enroll_driver("DRV-A", [_vec()], encoder_id="enc")
    TripReviews(db)
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db}{suffix}")
        if candidate.exists():
            assert stat.S_IMODE(candidate.stat().st_mode) == 0o600, candidate


# ---------------------------------------------------------------- 35 SecretStr
def test_35_secrets_masked_in_repr_and_dump() -> None:
    cfg = _prod_settings(reviewer_api_token=REVIEWER_TOKEN, campp_api_key="campp-key-123")
    for rendered in (repr(cfg), str(cfg.model_dump()), cfg.model_dump_json()):
        assert API_TOKEN not in rendered
        assert ENC_KEY not in rendered
        assert REVIEWER_TOKEN not in rendered
        assert "campp-key-123" not in rendered
    assert secret_value(cfg.api_auth_token) == API_TOKEN


# ---------------------------------------------------------------- 36/41 日志脱敏
def test_36_propagate_off_and_existing_handler_wrapped() -> None:
    package = logging.getLogger("driver_voice_verify")
    old_handlers, old_level, old_propagate = package.handlers[:], package.level, package.propagate
    stream = io.StringIO()
    foreign = logging.StreamHandler(stream)
    foreign.setFormatter(logging.Formatter("%(message)s"))
    package.handlers = [foreign]
    try:
        logger = setup_logging("INFO")
        assert logger.propagate is False
        logger.warning("auth failed token=super-secret-value")
        output = stream.getvalue()
        assert "super-secret-value" not in output and "[REDACTED]" in output
    finally:
        package.handlers, package.level, package.propagate = old_handlers, old_level, old_propagate


@pytest.mark.parametrize(
    "raw,secret",
    [
        ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA=="),
        ("Authorization: Bearer abcDEF123+/xyz==", "abcDEF123+/xyz=="),
        ("Bearer abcDEF123+/xyz==", "abcDEF123+/xyz=="),
        ("GET /cb?token=tok-123456&x=1", "tok-123456"),
        ("password=hunter2secret", "hunter2secret"),
        ('{"api_key": "json-secret-1", "model": "m"}', "json-secret-1"),
        ("{'access_token': 'single-secret'}", "single-secret"),
        ("connect https://user:url-pass-1@example.com/v1", "url-pass-1"),
        ("key sk-1234567890abcdef used", "sk-1234567890abcdef"),
    ],
)
def test_41_redaction_coverage(raw: str, secret: str) -> None:
    assert secret not in redact_secrets(raw)


# ---------------------------------------------------------------- 37/42/43 配置校验
def test_37_production_external_url_must_be_https() -> None:
    with pytest.raises(ValidationError, match="https"):
        _prod_settings(campp_endpoint_url="http://inference.example.com/embed")
    with pytest.raises(ValidationError, match="https"):
        _prod_settings(review_llm_base_url="http://llm.example.com/v1")
    _prod_settings(campp_endpoint_url="http://127.0.0.1:8000/embed")  # 回环例外
    _prod_settings(review_llm_base_url="https://llm.example.com/v1")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, campp_endpoint_url="ftp://example.com/x")


def test_42_production_secret_entropy() -> None:
    with pytest.raises(ValidationError, match="多样性|熵|重复"):
        _prod_settings(api_auth_token="a" * 24)
    with pytest.raises(ValidationError, match="多样性|熵|重复"):
        _prod_settings(template_encryption_key="abcd1234" * 4)
    with pytest.raises(ValidationError, match="顺序|多样性|熵"):
        _prod_settings(api_auth_token="abcdefghijklmnopqrstuvwxyz012345")


def test_43_token_charset_validated_at_startup() -> None:
    with pytest.raises(ValidationError, match="可见 ASCII"):
        Settings(_env_file=None, api_auth_token="中文令牌token")
    with pytest.raises(ValidationError, match="可见 ASCII"):
        Settings(_env_file=None, reviewer_api_token="line1\nline2")
    with pytest.raises(ValidationError, match="可见 ASCII"):
        Settings(_env_file=None, api_auth_token="has space token")


# ---------------------------------------------------------------- 44 train_summary
def test_44_train_summary_overflow_and_recursion_fallback(tmp_path: Path) -> None:
    ckpt = tmp_path / "tiny_audio_cnn.pt"
    summary = tmp_path / "train_summary.json"
    summary.write_text(
        json.dumps({"tiny_audio_cnn": {"val_tuned_filter_threshold": 10**400}}),
        encoding="utf-8",
    )
    assert Settings(_env_file=None, filter_checkpoint_path=ckpt).filter_threshold == 0.50
    summary.write_text("[" * 5000 + "]" * 5000, encoding="utf-8")
    assert Settings(_env_file=None, filter_checkpoint_path=ckpt).filter_threshold == 0.50


# ---------------------------------------------------------------- 45 overlap
def test_45_overlap_dedup_merge_and_cap(tmp_path: Path) -> None:
    captured: dict = {}

    def fake_verify(**kwargs):
        captured.update(kwargs)
        return RecordingVerificationResponse(
            driver_id=kwargs["driver_id"],
            total_duration_sec=3.0,
            vad_segments_count=1,
            passed_filter_count=1,
            filtered_out_count=0,
            overall_decision="ACCEPT_MATCH",
            segments=[],
            vad_mode="stub",
            campp_mode="stub",
            review_llm_mode="mock",
            total_latency_ms=1.0,
            excluded_overlap_count=len(kwargs["overlap_intervals"]),
        )

    with _client(tmp_path, verify_recording_bytes=fake_verify) as (client, *_):
        overlaps = json.dumps(
            [
                {"start_sec": 0.0, "end_sec": 1.0},
                {"start_sec": 0.0, "end_sec": 1.0},  # 重复灌水
                {"start_sec": 0.5, "end_sec": 1.5},  # 重叠
                {"start_sec": 2.0, "end_sec": 2.5},
            ]
        )
        resp = client.post(
            "/api/v1/verify/recording",
            data={"driver_id": "DRV-1", "overlap_intervals": overlaps},
            files={"file": ("a.wav", b"RIFF", "audio/wav")},
        )
        assert resp.status_code == 200
        assert resp.json()["excluded_overlap_count"] == 2
        assert [(iv.start_sec, iv.end_sec) for iv in captured["overlap_intervals"]] == [
            (0.0, 1.5),
            (2.0, 2.5),
        ]
        too_many = json.dumps(
            [{"start_sec": i * 0.01, "end_sec": i * 0.01 + 0.005} for i in range(65)]
        )
        resp = client.post(
            "/api/v1/verify/recording",
            data={"driver_id": "DRV-1", "overlap_intervals": too_many},
            files={"file": ("a.wav", b"RIFF", "audio/wav")},
        )
        assert resp.status_code == 422


# ---------------------------------------------------------------- 39/40 删除
def test_39_40_delete_orphans_wal_checkpoint_and_audit_ttl(tmp_path: Path) -> None:
    db = tmp_path / "del.sqlite3"
    store = VoiceTemplateStore(db, encryption_key=ENC_KEY, deletion_audit_retention_days=30)
    store.enroll_driver("DRV-A", [_vec()], encoder_id="enc")
    store.create_review_ticket(
        driver_id="DRV-ORPHAN", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note="orphan"
    )
    # 孤儿工单（模板不存在）仍清理并返回明确状态
    result = store.delete_driver_detailed("DRV-ORPHAN")
    assert result["status"] == "orphan_tickets_cleaned" and result["deleted_tickets"] == 1
    assert store.list_review_tickets() == []
    assert store.delete_driver_detailed("DRV-NONE")["status"] == "not_found"
    assert store.delete_driver("DRV-NONE") is False
    # 过期审计行被 TTL 清理
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO deletion_audit VALUES ('DEL-OLD','DRV-OLD',1,0,'2020-01-01T00:00:00+00:00')"
        )
    assert store.delete_driver("DRV-A") is True
    with sqlite3.connect(db) as conn:
        audits = conn.execute("SELECT driver_id FROM deletion_audit").fetchall()
    assert ("DRV-OLD",) not in audits and ("DRV-A",) in audits
    wal = Path(f"{db}-wal")
    assert not wal.exists() or wal.stat().st_size == 0  # checkpoint(TRUNCATE) 后无残帧


# ---------------------------------------------------------------- 47 数值约束
def test_47_nan_scores_rejected_before_insert(tmp_path: Path) -> None:
    store = VoiceTemplateStore(tmp_path / "nan.sqlite3")
    with pytest.raises(AudioValidationError):
        store.create_review_tickets_batch(
            [
                {
                    "driver_id": "DRV-1",
                    "cosine_similarity": float("nan"),
                    "natural_speech_prob": 0.9,
                    "ai_note": "x",
                }
            ]
        )
    assert store.list_review_tickets() == []
    with pytest.raises(ValidationError):
        ReviewTicket(
            ticket_id="REV-1",
            driver_id="DRV-1",
            cosine_similarity=float("inf"),
            natural_speech_prob=0.9,
            created_at="2026-01-01",
        )
    ticket = store.create_review_ticket(
        driver_id="DRV-1", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note="长" * 5000
    )
    assert len(ticket.ai_note) == 2000


# ---------------------------------------------------------------- 48 存量迁移
def test_48_legacy_schema_migration(tmp_path: Path) -> None:
    db = tmp_path / "legacy.sqlite3"
    plain = json.dumps([round(float(x), 6) for x in _vec().tolist()])
    with sqlite3.connect(db) as conn:
        conn.execute(
            "CREATE TABLE driver_templates (driver_id TEXT PRIMARY KEY, embedding_json TEXT)"
        )
        conn.execute("INSERT INTO driver_templates VALUES ('DRV-A', ?)", (plain,))
        conn.execute("CREATE TABLE review_tickets (ticket_id TEXT PRIMARY KEY, driver_id TEXT)")
    store = VoiceTemplateStore(db)  # 缺列启动期补齐，不等首次注册 500
    loaded, version = store.get_template("DRV-A")  # type: ignore[misc]
    assert version == 1 and np.allclose(loaded, _vec(), atol=1e-4)
    store.enroll_driver("DRV-B", [_vec(1)], encoder_id="enc")
    # 行程库缺列同样迁移
    db2 = tmp_path / "legacy_trip.sqlite3"
    with sqlite3.connect(db2) as conn:
        conn.execute("CREATE TABLE trip_reviews (trip_id TEXT PRIMARY KEY, details TEXT)")
        conn.execute(
            "INSERT INTO trip_reviews VALUES ('TR-1', ?)",
            (json.dumps({"trip_id": "TR-1", "state": "pending", "history": []}),),
        )
    reviews = TripReviews(db2)
    assert reviews.get("TR-1")["trip_id"] == "TR-1"
    # 主键列缺失启动报错而非带病就绪
    db3 = tmp_path / "broken.sqlite3"
    with sqlite3.connect(db3) as conn:
        conn.execute("CREATE TABLE driver_templates (foo TEXT)")
    with pytest.raises(RuntimeError, match="主键"):
        VoiceTemplateStore(db3)


# ---------------------------------------------------------------- 50 路径/reviewer 校验
def test_50_path_and_reviewer_validation(tmp_path: Path) -> None:
    cfg = Settings(
        _env_file=None,
        api_auth_token=API_TOKEN,
        reviewer_api_token=REVIEWER_TOKEN,
        reviewer_id="rev-team",
        store_db_path=tmp_path / "api.sqlite3",
    )
    with _client(tmp_path, cfg=cfg) as (client, _cfg, store, _pipe):
        reviewer = {"Authorization": f"Bearer {REVIEWER_TOKEN}"}
        assert client.get("/api/v1/trip-reviews/bad%20id", headers=reviewer).status_code == 422
        assert (
            client.post(
                "/api/v1/trip-reviews/bad%0Aid/actions",
                headers=reviewer,
                json={
                    "version": 1,
                    "action": "verify",
                    "evidence_type": "identity_recheck",
                    "evidence_ref": "EV-1",
                },
            ).status_code
            == 422
        )
        ticket = store.create_review_ticket(
            driver_id="DRV-1", cosine_similarity=0.5, natural_speech_prob=0.9, ai_note="n"
        )
        # reviewer_id 含换行 422；与服务端绑定身份不一致不再静默忽略
        assert (
            client.post(
                f"/api/v1/reviews/{ticket.ticket_id}/resolve",
                headers=reviewer,
                json={"resolution": "CONFIRMED_MATCH", "reviewer_id": "evil\nid"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/reviews/{ticket.ticket_id}/resolve",
                headers=reviewer,
                json={"resolution": "CONFIRMED_MATCH", "reviewer_id": "someone-else"},
            ).status_code
            == 422
        )
        ok = client.post(
            f"/api/v1/reviews/{ticket.ticket_id}/resolve",
            headers=reviewer,
            json={"resolution": "CONFIRMED_MATCH"},
        )
        assert ok.status_code == 200 and ok.json()["reviewer_id"] == "rev-team"
    with pytest.raises(ValidationError):
        Settings(_env_file=None, reviewer_id="bad\nid")


# ---------------------------------------------------------------- 51 日志级别
def test_51_invalid_log_level_and_app_isolation() -> None:
    with pytest.raises(ValidationError, match="LOG_LEVEL"):
        Settings(_env_file=None, log_level="VERBOSE")
    with pytest.raises(ValueError, match="非法日志级别"):
        setup_logging("VERBOSE")
    package = logging.getLogger("driver_voice_verify")
    first = setup_logging("ERROR", name="driver_voice_verify.app.test-first")
    second = setup_logging("DEBUG", name="driver_voice_verify.app.test-second")
    assert first.level == logging.ERROR  # 第二个 app 不改第一个
    assert second.level == logging.DEBUG
    assert package.level == logging.DEBUG  # 基 logger 跟随配置，模块 INFO 不被吞
