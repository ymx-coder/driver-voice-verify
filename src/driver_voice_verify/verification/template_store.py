"""SQLite 声纹模板与复核工单：支持声纹向量静态认证加密（ENCv2 AAD / 兼容 ENCv1）与显式注销删除。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from driver_voice_verify.exceptions import AudioValidationError, VoiceVerifyError
from driver_voice_verify.schemas import ReviewTicket

_ENC_PREFIX_V1 = "ENCv1:"
_ENC_PREFIX_V2 = "ENCv2:"
_PBKDF2_ITERS_V1 = 10_000
_PBKDF2_ITERS_V2 = 120_000


class ReviewAlreadyResolved(VoiceVerifyError):
    """同一张复核工单已被处理。"""

    status_code = 409
    error_code = "REVIEW_ALREADY_RESOLVED"


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(
            hmac.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        )
        counter += 1
    return bytes(out[:length])


def _aad_bytes(driver_id: str, version: int) -> bytes:
    aad = f"{driver_id}:{version}".encode()
    return b"v2|" + len(aad).to_bytes(4, "big") + aad


def _encrypt_embedding_json(
    plaintext: str,
    secret: str,
    *,
    driver_id: str,
    version: int,
) -> str:
    """ENCv2 认证加密：PBKDF2-HMAC-SHA256 (120,000 次) + 将 driver_id/version 绑定为 AAD。"""
    raw = plaintext.encode("utf-8")
    nonce = secrets.token_bytes(16)
    secret_bytes = secret.encode("utf-8")
    enc_key = hashlib.pbkdf2_hmac(
        "sha256", secret_bytes, b"voice-enc-v2:" + nonce, _PBKDF2_ITERS_V2, 32
    )
    mac_key = hashlib.pbkdf2_hmac(
        "sha256", secret_bytes, b"voice-mac-v2:" + nonce, _PBKDF2_ITERS_V2, 32
    )
    stream = _keystream(enc_key, nonce, len(raw))
    cipher = bytes(a ^ b for a, b in zip(raw, stream, strict=True))
    aad = _aad_bytes(driver_id, version)
    tag = hmac.new(mac_key, aad + nonce + cipher, hashlib.sha256).hexdigest()
    return f"{_ENC_PREFIX_V2}{nonce.hex()}:{base64.urlsafe_b64encode(cipher).decode('ascii')}:{tag}"


def _decrypt_embedding_json(
    stored: str,
    secret: str,
    *,
    driver_id: str,
    version: int,
) -> str:
    """解密 ENCv2（校验 AAD）或向后兼容解密 ENCv1；已配置密钥时拒绝静默读取明文行。"""
    if stored.startswith(_ENC_PREFIX_V2):
        if not secret:
            raise AudioValidationError("声纹模板已加密存储，请配置 TEMPLATE_ENCRYPTION_KEY 后重试。")
        try:
            body = stored[len(_ENC_PREFIX_V2) :]
            nonce_hex, cipher_b64, tag_hex = body.split(":")
            nonce = bytes.fromhex(nonce_hex)
            cipher = base64.urlsafe_b64decode(cipher_b64.encode("ascii"))
        except Exception as exc:
            raise AudioValidationError("加密声纹模板格式损坏，请重新注册。") from exc
        secret_bytes = secret.encode("utf-8")
        enc_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-enc-v2:" + nonce, _PBKDF2_ITERS_V2, 32
        )
        mac_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-mac-v2:" + nonce, _PBKDF2_ITERS_V2, 32
        )
        aad = _aad_bytes(driver_id, version)
        expected_tag = hmac.new(mac_key, aad + nonce + cipher, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, tag_hex):
            raise AudioValidationError(
                "声纹模板完整性校验失败（密钥不匹配、归属上下文不符或数据被篡改）。"
            )
        stream = _keystream(enc_key, nonce, len(cipher))
        return bytes(a ^ b for a, b in zip(cipher, stream, strict=True)).decode("utf-8")

    if stored.startswith(_ENC_PREFIX_V1):
        if not secret:
            raise AudioValidationError("声纹模板已加密存储，请配置 TEMPLATE_ENCRYPTION_KEY 后重试。")
        try:
            body = stored[len(_ENC_PREFIX_V1) :]
            nonce_hex, cipher_b64, tag_hex = body.split(":")
            nonce = bytes.fromhex(nonce_hex)
            cipher = base64.urlsafe_b64decode(cipher_b64.encode("ascii"))
        except Exception as exc:
            raise AudioValidationError("加密声纹模板格式损坏，请重新注册。") from exc
        secret_bytes = secret.encode("utf-8")
        enc_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-enc:" + nonce, _PBKDF2_ITERS_V1, 32
        )
        mac_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-mac:" + nonce, _PBKDF2_ITERS_V1, 32
        )
        expected_tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, tag_hex):
            raise AudioValidationError("声纹模板完整性校验失败（密钥不匹配或数据被篡改）。")
        stream = _keystream(enc_key, nonce, len(cipher))
        return bytes(a ^ b for a, b in zip(cipher, stream, strict=True)).decode("utf-8")

    if secret:
        raise AudioValidationError(
            "当前已启用声纹静态加密，拒绝读取未加密的明文模板，请重新注册。"
        )
    return stored


class VoiceTemplateStore:
    """持久化管理司机 192 维注册模板（支持静态认证加密与注销删除）与待复核队列。"""

    def __init__(self, db_path: Path, *, encryption_key: str = "") -> None:
        self.db_path = Path(db_path)
        self._encryption_key = encryption_key.strip()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @property
    def encryption_enabled(self) -> bool:
        return bool(self._encryption_key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA secure_delete=ON")
        return conn

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS driver_templates (
                    driver_id TEXT PRIMARY KEY,
                    embedding_json TEXT NOT NULL,
                    sample_count INTEGER NOT NULL,
                    version INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    encoder_id TEXT
                );
                CREATE TABLE IF NOT EXISTS review_tickets (
                    ticket_id TEXT PRIMARY KEY,
                    driver_id TEXT NOT NULL,
                    cosine_similarity REAL NOT NULL,
                    natural_speech_prob REAL NOT NULL,
                    status TEXT NOT NULL,
                    ai_note TEXT NOT NULL,
                    reviewer_id TEXT,
                    created_at TEXT NOT NULL,
                    resolved_at TEXT
                );
                CREATE TABLE IF NOT EXISTS deletion_audit (
                    audit_id TEXT PRIMARY KEY,
                    driver_id TEXT NOT NULL,
                    deleted_templates INTEGER NOT NULL,
                    deleted_tickets INTEGER NOT NULL,
                    deleted_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_review_status ON review_tickets(status, created_at DESC);
                CREATE INDEX IF NOT EXISTS idx_review_driver ON review_tickets(driver_id);
                """
            )
            conn.execute("BEGIN IMMEDIATE")
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(driver_templates)")}
            if "encoder_id" not in columns:
                conn.execute("ALTER TABLE driver_templates ADD COLUMN encoder_id TEXT")

    def enroll_driver(
        self, driver_id: str, embeddings: list[np.ndarray], *, encoder_id: str | None = None
    ) -> tuple[int, int]:
        """注册或显式重注册司机 192 维声纹模板，返回 (sample_count, version)。"""
        if not embeddings:
            raise ValueError("至少需要一条语音样本完成声纹注册。")
        stacked = np.stack(
            [np.asarray(e, dtype=np.float32).reshape(-1) for e in embeddings], axis=0
        )
        if stacked.shape[1] != 192 or not np.isfinite(stacked).all():
            raise AudioValidationError("注册语音未能生成有效的 192 维声纹向量。")
        norms = np.linalg.norm(stacked, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise AudioValidationError("注册语音生成了空声纹。")
        centroid = (stacked / norms).mean(axis=0)
        if np.linalg.norm(centroid) < 1e-8:
            raise AudioValidationError("注册样本之间差异过大，请重新录制。")
        centroid /= np.linalg.norm(centroid)

        raw_json = json.dumps([round(float(x), 6) for x in centroid.tolist()])
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT version FROM driver_templates WHERE driver_id = ?",
                (driver_id,),
            ).fetchone()
            new_version = int(row["version"]) + 1 if row else 1
            stored_value = (
                _encrypt_embedding_json(
                    raw_json,
                    self._encryption_key,
                    driver_id=driver_id,
                    version=new_version,
                )
                if self._encryption_key
                else raw_json
            )
            conn.execute(
                """
                INSERT INTO driver_templates (driver_id, embedding_json, sample_count, version, updated_at, encoder_id)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(driver_id) DO UPDATE SET
                    embedding_json = excluded.embedding_json,
                    sample_count = excluded.sample_count,
                    version = excluded.version,
                    updated_at = excluded.updated_at,
                    encoder_id = excluded.encoder_id
                """,
                (
                    driver_id,
                    stored_value,
                    len(embeddings),
                    new_version,
                    now,
                    encoder_id,
                ),
            )
        return len(embeddings), new_version

    def get_template(
        self, driver_id: str, *, encoder_id: str | None = None
    ) -> tuple[np.ndarray, int] | None:
        """读取司机 192 维声纹模板与当前版本号。"""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT embedding_json, version, encoder_id FROM driver_templates WHERE driver_id = ?",
                (driver_id,),
            ).fetchone()
        if not row:
            return None
        if encoder_id is not None and row["encoder_id"] != encoder_id:
            raise AudioValidationError("注册模板与当前声纹模型不匹配，请使用同一权重重新注册。")
        version = int(row["version"])
        plain_json = _decrypt_embedding_json(
            str(row["embedding_json"]),
            self._encryption_key,
            driver_id=driver_id,
            version=version,
        )
        vec = np.asarray(json.loads(plain_json), dtype=np.float32)
        if vec.shape != (192,) or not np.isfinite(vec).all() or np.linalg.norm(vec) < 1e-8:
            raise AudioValidationError("声纹模板无效，请重新注册。")
        vec /= max(float(np.linalg.norm(vec)), 1e-8)
        return vec, version

    def delete_driver(self, driver_id: str) -> bool:
        """注销并物理删除司机的敏感声纹模板及关联片段级复核工单，记录删除审计（保留脱敏 trip_reviews）。"""
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            cur = conn.execute("DELETE FROM driver_templates WHERE driver_id = ?", (driver_id,))
            deleted_templates = cur.rowcount
            if deleted_templates <= 0:
                return False
            ticket_cur = conn.execute(
                "DELETE FROM review_tickets WHERE driver_id = ?", (driver_id,)
            )
            conn.execute(
                """
                INSERT INTO deletion_audit (
                    audit_id, driver_id, deleted_templates, deleted_tickets, deleted_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    f"DEL-{uuid.uuid4().hex[:10].upper()}",
                    driver_id,
                    deleted_templates,
                    ticket_cur.rowcount,
                    now,
                ),
            )
            return True

    def create_review_ticket(
        self,
        *,
        driver_id: str,
        cosine_similarity: float,
        natural_speech_prob: float,
        ai_note: str,
    ) -> ReviewTicket:
        """为复核区间内的片段建单，保持注册模板不变。"""
        return self.create_review_tickets_batch(
            [
                {
                    "driver_id": driver_id,
                    "cosine_similarity": cosine_similarity,
                    "natural_speech_prob": natural_speech_prob,
                    "ai_note": ai_note,
                }
            ]
        )[0]

    def create_review_tickets_batch(self, items: list[dict[str, Any]]) -> list[ReviewTicket]:
        """在单个 SQLite 事务中原子批量写入多张片段复核工单，避免中途异常残留半成品。"""
        if not items:
            return []
        now = datetime.now(UTC).isoformat()
        tickets: list[ReviewTicket] = []
        rows: list[tuple[Any, ...]] = []
        for item in items:
            ticket_id = f"REV-{uuid.uuid4().hex[:10].upper()}"
            ticket = ReviewTicket(
                ticket_id=ticket_id,
                driver_id=str(item["driver_id"]),
                cosine_similarity=float(item["cosine_similarity"]),
                natural_speech_prob=float(item["natural_speech_prob"]),
                status="PENDING",
                ai_note=str(item["ai_note"]),
                reviewer_id=None,
                created_at=now,
                resolved_at=None,
            )
            tickets.append(ticket)
            rows.append(
                (
                    ticket.ticket_id,
                    ticket.driver_id,
                    ticket.cosine_similarity,
                    ticket.natural_speech_prob,
                    ticket.ai_note,
                    now,
                )
            )
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            conn.executemany(
                """
                INSERT INTO review_tickets (
                    ticket_id, driver_id, cosine_similarity, natural_speech_prob,
                    status, ai_note, reviewer_id, created_at, resolved_at
                ) VALUES (?, ?, ?, ?, 'PENDING', ?, NULL, ?, NULL)
                """,
                rows,
            )
        return tickets

    def list_review_tickets(
        self, *, status: str | None = "PENDING", limit: int = 50
    ) -> list[ReviewTicket]:
        with closing(self._connect()) as conn:
            if status:
                rows = conn.execute(
                    "SELECT * FROM review_tickets WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                    (status, max(1, min(limit, 200))),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM review_tickets ORDER BY created_at DESC LIMIT ?",
                    (max(1, min(limit, 200)),),
                ).fetchall()
        return [ReviewTicket(**dict(row)) for row in rows]

    def resolve_review_ticket(
        self,
        *,
        ticket_id: str,
        resolution: Literal["CONFIRMED_MATCH", "CONFIRMED_MISMATCH"],
        reviewer_id: str,
    ) -> ReviewTicket | None:
        """人工复核结案，记录复核人与结案时间。"""
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            cur = conn.execute(
                """
                UPDATE review_tickets
                SET status = ?, reviewer_id = ?, resolved_at = ?
                WHERE ticket_id = ? AND status = 'PENDING'
                """,
                (resolution, reviewer_id, now, ticket_id),
            )
            if cur.rowcount == 0:
                exists = conn.execute(
                    "SELECT 1 FROM review_tickets WHERE ticket_id = ?", (ticket_id,)
                ).fetchone()
                if exists:
                    raise ReviewAlreadyResolved("该复核工单已结案。")
                return None
            row = conn.execute(
                "SELECT * FROM review_tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
        return ReviewTicket(**dict(row)) if row else None
