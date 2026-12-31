"""SQLite 声纹模板与复核工单：声纹向量静态认证加密与显式注销删除。

加密格式：
- ENCv3（当前写入格式）：PBKDF2-HMAC-SHA256 120,000 次单次派生 64 字节
  （前 32 加密、后 32 MAC），AAD 绑定 driver_id/version/encoder_id/sample_count，
  只改 encoder_id/sample_count 列保留密文无法通过完整性校验（bug 38）。
- ENCv2（旧格式，AAD 只绑定 driver_id/version）与 ENCv1（无 AAD）仅兼容读取：
  读到即自动重加密升级为 ENCv3 写回，不再无限期保留降级路径（bug 32）。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import math
import os
import secrets
import sqlite3
import threading
import uuid
from contextlib import closing
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import SecretStr, ValidationError

from driver_voice_verify.exceptions import (
    AudioValidationError,
    EncoderMismatchError,
    TemplateDataError,
    VoiceVerifyError,
)
from driver_voice_verify.schemas import MAX_AI_NOTE_LENGTH, ReviewTicket

logger = logging.getLogger("driver_voice_verify.verification.template_store")

_ENC_PREFIX_V1 = "ENCv1:"
_ENC_PREFIX_V2 = "ENCv2:"
_ENC_PREFIX_V3 = "ENCv3:"
_PBKDF2_ITERS_V1 = 10_000
_PBKDF2_ITERS_V2 = 120_000
_PBKDF2_ITERS_V3 = 120_000
_MAX_PAGE_OFFSET = 1_000_000


class ReviewAlreadyResolved(VoiceVerifyError):
    """同一张复核工单已被处理。"""

    status_code = 409
    error_code = "REVIEW_ALREADY_RESOLVED"


def _tighten_db_permissions(db_path: Path) -> None:
    """把 SQLite 库及 WAL/SHM 收紧为 0600；符号链接一律不跟随 chmod。"""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        try:
            if candidate.exists() and not candidate.is_symlink():
                os.chmod(candidate, 0o600)
        except OSError:
            pass


def _ensure_db_file(db_path: Path) -> None:
    """以 0600 预创建库文件；路径为符号链接时拒绝，防写到预期外并改目标权限。"""
    if db_path.is_symlink():
        raise ValueError(f"数据库路径不得为符号链接: {db_path}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.is_symlink():
        raise ValueError(f"数据库路径不得为符号链接: {db_path}")
    if not db_path.exists():
        flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        try:
            fd = os.open(db_path, flags, 0o600)
            os.close(fd)
        except FileExistsError:
            pass
    _tighten_db_permissions(db_path)


def _validate_table_schema(conn: sqlite3.Connection, table: str, columns: dict[str, str], pk: str) -> None:
    """存量表结构校验：主键约束、列类型、额外 NOT NULL 无默认列启动期暴露。"""
    info = list(conn.execute(f"PRAGMA table_info({table})"))
    by_name = {row["name"]: row for row in info}
    if pk not in by_name:
        raise RuntimeError(f"存量库表 {table} 缺少主键列 {pk}，无法自动迁移，请人工修复后重启。")
    if not by_name[pk]["pk"]:
        raise RuntimeError(f"存量库表 {table} 的 {pk} 无主键约束，请人工修复后重启。")
    for name, ddl in columns.items():
        if name in by_name:
            expected_type = ddl.split()[0]
            actual_type = str(by_name[name]["type"] or "").upper()
            if actual_type and expected_type not in actual_type:
                raise RuntimeError(
                    f"存量库表 {table} 列 {name} 类型 {actual_type} 与预期 {expected_type} 不符。"
                )
    for row in info:
        if row["name"] not in columns and row["notnull"] and row["dflt_value"] is None and not row["pk"]:
            raise RuntimeError(
                f"存量库表 {table} 含额外 NOT NULL 无默认列 {row['name']}，请人工修复后重启。"
            )


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    out = bytearray()
    counter = 0
    while len(out) < length:
        out.extend(hmac.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest())
        counter += 1
    return bytes(out[:length])


def _aad_bytes_v2(driver_id: str, version: int) -> bytes:
    aad = f"{driver_id}:{version}".encode()
    return b"v2|" + len(aad).to_bytes(4, "big") + aad


def _aad_bytes_v3(driver_id: str, version: int, encoder_id: str | None, sample_count: int) -> bytes:
    parts = [driver_id, str(version), encoder_id or "", str(sample_count)]
    out = bytearray(b"v3|")
    for part in parts:
        encoded = part.encode()
        out.extend(len(encoded).to_bytes(4, "big"))
        out.extend(encoded)
    return bytes(out)


def _encrypt_embedding_json(
    plaintext: str,
    secret: str,
    *,
    driver_id: str,
    version: int,
    encoder_id: str | None = None,
    sample_count: int = 0,
) -> str:
    """ENCv3 认证加密：单次 PBKDF2 派生加密/MAC 双钥，AAD 绑定归属上下文。"""
    raw = plaintext.encode("utf-8")
    nonce = secrets.token_bytes(16)
    derived = hashlib.pbkdf2_hmac(
        "sha256", secret.encode("utf-8"), b"voice-v3:" + nonce, _PBKDF2_ITERS_V3, 64
    )
    enc_key, mac_key = derived[:32], derived[32:]
    stream = _keystream(enc_key, nonce, len(raw))
    cipher = bytes(a ^ b for a, b in zip(raw, stream, strict=True))
    aad = _aad_bytes_v3(driver_id, version, encoder_id, sample_count)
    tag = hmac.new(mac_key, aad + nonce + cipher, hashlib.sha256).hexdigest()
    return f"{_ENC_PREFIX_V3}{nonce.hex()}:{base64.urlsafe_b64encode(cipher).decode('ascii')}:{tag}"


def _parse_enc_body(stored: str, prefix: str) -> tuple[bytes, bytes, str]:
    try:
        nonce_hex, cipher_b64, tag_hex = stored[len(prefix) :].split(":")
        return (
            bytes.fromhex(nonce_hex),
            base64.urlsafe_b64decode(cipher_b64.encode("ascii")),
            tag_hex,
        )
    except Exception as exc:
        raise TemplateDataError("加密声纹模板格式损坏，请重新注册。") from exc


def _decrypt_embedding_json(
    stored: str,
    secret: str,
    *,
    driver_id: str,
    version: int,
    encoder_id: str | None = None,
    sample_count: int = 0,
) -> tuple[str, bool]:
    """解密模板，返回 (明文, 是否需升级重加密)。

    ENCv3 校验完整 AAD；ENCv2/ENCv1 兼容解密后标记需升级（bug 32/38）。
    旧格式先派生 MAC 钥验 tag、通过后才派生加密钥，伪造密文只烧一次 KDF（bug 33）。
    已配置密钥时拒绝静默读取明文行。
    """
    if stored.startswith(_ENC_PREFIX_V3):
        if not secret:
            raise TemplateDataError(
                "声纹模板已加密存储，请配置 TEMPLATE_ENCRYPTION_KEY 后重试。"
            )
        nonce, cipher, tag_hex = _parse_enc_body(stored, _ENC_PREFIX_V3)
        derived = hashlib.pbkdf2_hmac(
            "sha256", secret.encode("utf-8"), b"voice-v3:" + nonce, _PBKDF2_ITERS_V3, 64
        )
        enc_key, mac_key = derived[:32], derived[32:]
        aad = _aad_bytes_v3(driver_id, version, encoder_id, sample_count)
        expected_tag = hmac.new(mac_key, aad + nonce + cipher, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, tag_hex):
            raise TemplateDataError(
                "声纹模板完整性校验失败（密钥不匹配、归属上下文不符或数据被篡改）。"
            )
        stream = _keystream(enc_key, nonce, len(cipher))
        return bytes(a ^ b for a, b in zip(cipher, stream, strict=True)).decode("utf-8"), False

    if stored.startswith(_ENC_PREFIX_V2):
        if not secret:
            raise TemplateDataError(
                "声纹模板已加密存储，请配置 TEMPLATE_ENCRYPTION_KEY 后重试。"
            )
        nonce, cipher, tag_hex = _parse_enc_body(stored, _ENC_PREFIX_V2)
        secret_bytes = secret.encode("utf-8")
        mac_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-mac-v2:" + nonce, _PBKDF2_ITERS_V2, 32
        )
        aad = _aad_bytes_v2(driver_id, version)
        expected_tag = hmac.new(mac_key, aad + nonce + cipher, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, tag_hex):
            raise TemplateDataError(
                "声纹模板完整性校验失败（密钥不匹配、归属上下文不符或数据被篡改）。"
            )
        enc_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-enc-v2:" + nonce, _PBKDF2_ITERS_V2, 32
        )
        stream = _keystream(enc_key, nonce, len(cipher))
        return bytes(a ^ b for a, b in zip(cipher, stream, strict=True)).decode("utf-8"), True

    if stored.startswith(_ENC_PREFIX_V1):
        if not secret:
            raise TemplateDataError(
                "声纹模板已加密存储，请配置 TEMPLATE_ENCRYPTION_KEY 后重试。"
            )
        nonce, cipher, tag_hex = _parse_enc_body(stored, _ENC_PREFIX_V1)
        secret_bytes = secret.encode("utf-8")
        mac_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-mac:" + nonce, _PBKDF2_ITERS_V1, 32
        )
        expected_tag = hmac.new(mac_key, nonce + cipher, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_tag, tag_hex):
            raise TemplateDataError("声纹模板完整性校验失败（密钥不匹配或数据被篡改）。")
        enc_key = hashlib.pbkdf2_hmac(
            "sha256", secret_bytes, b"voice-enc:" + nonce, _PBKDF2_ITERS_V1, 32
        )
        stream = _keystream(enc_key, nonce, len(cipher))
        return bytes(a ^ b for a, b in zip(cipher, stream, strict=True)).decode("utf-8"), True

    if secret:
        raise TemplateDataError("当前已启用声纹静态加密，拒绝读取未加密的明文模板，请重新注册。")
    return stored, False


# 存量库列迁移表：缺列在启动期补齐（NOT NULL 列带默认值），主键列缺失则启动报错，
# 不再等首次注册才 500（bug 48）。
_EXPECTED_COLUMNS: dict[str, dict[str, str]] = {
    "driver_templates": {
        "driver_id": "TEXT PRIMARY KEY",
        "embedding_json": "TEXT NOT NULL DEFAULT ''",
        "sample_count": "INTEGER NOT NULL DEFAULT 0",
        "version": "INTEGER NOT NULL DEFAULT 1",
        "updated_at": "TEXT NOT NULL DEFAULT ''",
        "encoder_id": "TEXT",
    },
    "review_tickets": {
        "ticket_id": "TEXT PRIMARY KEY",
        "driver_id": "TEXT NOT NULL DEFAULT ''",
        "cosine_similarity": "REAL NOT NULL DEFAULT 0",
        "natural_speech_prob": "REAL NOT NULL DEFAULT 0",
        "status": "TEXT NOT NULL DEFAULT 'PENDING'",
        "ai_note": "TEXT NOT NULL DEFAULT ''",
        "reviewer_id": "TEXT",
        "created_at": "TEXT NOT NULL DEFAULT ''",
        "resolved_at": "TEXT",
    },
    "deletion_audit": {
        "audit_id": "TEXT PRIMARY KEY",
        "driver_id": "TEXT NOT NULL DEFAULT ''",
        "deleted_templates": "INTEGER NOT NULL DEFAULT 0",
        "deleted_tickets": "INTEGER NOT NULL DEFAULT 0",
        "deleted_at": "TEXT NOT NULL DEFAULT ''",
    },
}
_PRIMARY_KEYS = {
    "driver_templates": "driver_id",
    "review_tickets": "ticket_id",
    "deletion_audit": "audit_id",
}


class VoiceTemplateStore:
    """持久化管理司机 192 维注册模板（支持静态认证加密与注销删除）与待复核队列。"""

    def __init__(
        self,
        db_path: Path,
        *,
        encryption_key: str | SecretStr = "",
        deletion_audit_retention_days: int = 365,
    ) -> None:
        self.db_path = Path(db_path)
        raw_key = (
            encryption_key.get_secret_value()
            if isinstance(encryption_key, SecretStr)
            else str(encryption_key)
        )
        self._encryption_key = raw_key.strip()
        if (
            isinstance(deletion_audit_retention_days, bool)
            or not isinstance(deletion_audit_retention_days, int)
            or not 1 <= deletion_audit_retention_days <= 3650
        ):
            raise ValueError("deletion_audit_retention_days 必须为 1..3650 的整数。")
        self._audit_retention_days = deletion_audit_retention_days
        self._enroll_locks: dict[str, threading.Lock] = {}
        self._enroll_locks_guard = threading.Lock()
        _ensure_db_file(self.db_path)
        self._init_schema()
        _tighten_db_permissions(self.db_path)

    @property
    def encryption_enabled(self) -> bool:
        return bool(self._encryption_key)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
        conn.execute("PRAGMA secure_delete=ON")
        _tighten_db_permissions(self.db_path)
        return conn

    def _purge_expired_audit(self, conn: sqlite3.Connection) -> None:
        cutoff = datetime.now(UTC) - timedelta(days=self._audit_retention_days)
        expired: list[str] = []
        for audit_id, deleted_at in conn.execute(
            "SELECT audit_id, deleted_at FROM deletion_audit"
        ):
            try:
                parsed = datetime.fromisoformat(str(deleted_at).replace("Z", "+00:00"))
            except ValueError:
                continue
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=UTC)
            if parsed < cutoff:
                expired.append(audit_id)
        conn.executemany("DELETE FROM deletion_audit WHERE audit_id = ?", [(a,) for a in expired])

    def _init_schema(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            for table, columns in _EXPECTED_COLUMNS.items():
                definitions = ", ".join(f"{name} {ddl}" for name, ddl in columns.items())
                conn.execute(f"CREATE TABLE IF NOT EXISTS {table} ({definitions})")
                existing = {row["name"] for row in conn.execute(f"PRAGMA table_info({table})")}
                for name, ddl in columns.items():
                    if name not in existing and name != _PRIMARY_KEYS[table]:
                        conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
                _validate_table_schema(conn, table, columns, _PRIMARY_KEYS[table])
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_status "
                "ON review_tickets(status, created_at DESC)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_review_driver ON review_tickets(driver_id)"
            )
            self._purge_expired_audit(conn)

    def enroll_driver(
        self, driver_id: str, embeddings: list[np.ndarray], *, encoder_id: str | None = None
    ) -> tuple[int, int]:
        # 同司机注册进程内串行，避免 CAS 冲突重试放大 PBKDF2。
        with self._enroll_locks_guard:
            lock = self._enroll_locks.setdefault(driver_id, threading.Lock())
        with lock:
            return self._enroll_driver_locked(driver_id, embeddings, encoder_id=encoder_id)

    def _enroll_driver_locked(
        self, driver_id: str, embeddings: list[np.ndarray], *, encoder_id: str | None = None
    ) -> tuple[int, int]:
        """注册或显式重注册司机 192 维声纹模板，返回 (sample_count, version)。

        PBKDF2 在写事务外预计算（bug 33）：先无锁读当前 version 算新版本并加密，
        再 BEGIN IMMEDIATE 复核版本未变后落库；并发改版则释放锁重试，
        写锁持有时间只剩一次 INSERT，不再排队撞 busy_timeout。
        """
        if not embeddings:
            raise ValueError("至少需要一条语音样本完成声纹注册。")
        rows: list[np.ndarray] = []
        for e in embeddings:
            raw = np.asarray(e)
            if raw.dtype.kind not in "fiu" or raw.shape not in {(192,), (1, 192)}:
                raise AudioValidationError(
                    f"注册向量须为 (192,) 实数数组，收到 shape={raw.shape} dtype={raw.dtype}。"
                )
            rows.append(raw.reshape(192).astype(np.float64))
        stacked = np.stack(rows, axis=0)
        if not np.isfinite(stacked).all():
            raise AudioValidationError("注册语音未能生成有效的 192 维声纹向量。")
        scales = np.max(np.abs(stacked), axis=1, keepdims=True)
        if np.any(scales == 0):
            raise AudioValidationError("注册语音生成了空声纹。")
        scaled = stacked / scales
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        centroid = (scaled / norms).mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm < 1e-8:
            raise AudioValidationError("注册样本之间差异过大，请重新录制。")
        centroid = (centroid / centroid_norm).astype(np.float32)

        raw_json = json.dumps([round(float(x), 6) for x in centroid.tolist()])
        sample_count = len(embeddings)
        for _attempt in range(8):
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT version FROM driver_templates WHERE driver_id = ?",
                    (driver_id,),
                ).fetchone()
            current_version = int(row["version"]) if row else 0
            new_version = current_version + 1
            stored_value = (
                _encrypt_embedding_json(
                    raw_json,
                    self._encryption_key,
                    driver_id=driver_id,
                    version=new_version,
                    encoder_id=encoder_id,
                    sample_count=sample_count,
                )
                if self._encryption_key
                else raw_json
            )
            now = datetime.now(UTC).isoformat()
            with closing(self._connect()) as conn, conn:
                conn.execute("BEGIN IMMEDIATE")
                row = conn.execute(
                    "SELECT version FROM driver_templates WHERE driver_id = ?",
                    (driver_id,),
                ).fetchone()
                if (int(row["version"]) if row else 0) != current_version:
                    continue  # 并发已改版，释放写锁后按新版本重算（KDF 仍在锁外）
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
                    (driver_id, stored_value, sample_count, new_version, now, encoder_id),
                )
                return sample_count, new_version
        raise AudioValidationError("注册模板并发更新冲突，请重试。")

    def get_template(
        self, driver_id: str, *, encoder_id: str | None = None
    ) -> tuple[np.ndarray, int] | None:
        """读取司机 192 维声纹模板与当前版本号；旧格式密文读到即升级为 ENCv3。"""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT CASE WHEN length(embedding_json) > 65536 THEN NULL "
                "ELSE embedding_json END AS embedding_json, "
                "length(embedding_json) AS stored_len, version, encoder_id, sample_count "
                "FROM driver_templates WHERE driver_id = ?",
                (driver_id,),
            ).fetchone()
        if not row:
            return None
        if row["stored_len"] is not None and int(row["stored_len"]) > 65536:
            raise TemplateDataError("声纹模板存储值异常过大，疑似损坏，请重新注册。")
        if encoder_id is not None and row["encoder_id"] != encoder_id:
            raise EncoderMismatchError("注册模板与当前声纹模型不匹配，请使用同一权重重新注册。")
        version = int(row["version"])
        sample_count = int(row["sample_count"] or 0)
        stored = str(row["embedding_json"])
        plain_json, needs_upgrade = _decrypt_embedding_json(
            stored,
            self._encryption_key,
            driver_id=driver_id,
            version=version,
            encoder_id=row["encoder_id"],
            sample_count=sample_count,
        )
        try:
            parsed = json.loads(plain_json)
        except ValueError as exc:
            raise TemplateDataError("声纹模板内容损坏，请重新注册。") from exc
        raw_vec = np.asarray(parsed)
        if raw_vec.dtype.kind not in "fiu" or raw_vec.shape != (192,):
            raise TemplateDataError("声纹模板无效，请重新注册。")
        vec64 = raw_vec.astype(np.float64)
        if not np.isfinite(vec64).all() or float(np.max(np.abs(vec64))) == 0.0:
            raise TemplateDataError("声纹模板无效，请重新注册。")
        vec = (vec64 / float(np.max(np.abs(vec64)))).astype(np.float32)
        if needs_upgrade and self._encryption_key:
            # 自动升级（bug 32）：KDF 在事务外，CAS 写回避免覆盖并发重注册。
            upgraded = _encrypt_embedding_json(
                plain_json,
                self._encryption_key,
                driver_id=driver_id,
                version=version,
                encoder_id=row["encoder_id"],
                sample_count=sample_count,
            )
            try:
                with closing(self._connect()) as conn, conn:
                    conn.execute("BEGIN IMMEDIATE")
                    conn.execute(
                        "UPDATE driver_templates SET embedding_json = ? "
                        "WHERE driver_id = ? AND version = ? AND embedding_json = ?",
                        (upgraded, driver_id, version, stored),
                    )
            except sqlite3.Error:
                logger.warning("模板 %s 旧格式升级写回失败，下次读取重试。", driver_id)
        vec = (vec / float(np.linalg.norm(vec))).astype(np.float32)
        return vec, version

    def delete_driver_detailed(self, driver_id: str) -> dict[str, Any]:
        """注销司机模板及关联工单，返回明确状态（bug 39/40）。

        模板不存在但有关联工单（孤儿）时仍清理并记审计，status=orphan_tickets_cleaned；
        两者皆无 status=not_found。删除提交后 wal_checkpoint(TRUNCATE) 清 WAL 残帧，
        并按保留期清理过期 deletion_audit。
        """
        now = datetime.now(UTC).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute("BEGIN IMMEDIATE")
            self._purge_expired_audit(conn)
            cur = conn.execute("DELETE FROM driver_templates WHERE driver_id = ?", (driver_id,))
            deleted_templates = cur.rowcount
            ticket_cur = conn.execute(
                "DELETE FROM review_tickets WHERE driver_id = ?", (driver_id,)
            )
            deleted_tickets = ticket_cur.rowcount
            if deleted_templates > 0 or deleted_tickets > 0:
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
                        deleted_tickets,
                        now,
                    ),
                )
        wal_purged = True
        if deleted_templates > 0 or deleted_tickets > 0:
            wal_purged = False
            for _attempt in range(5):
                try:
                    with closing(self._connect()) as conn:
                        result = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                    if result is not None and int(result[0]) == 0:
                        wal_purged = True
                        break
                except sqlite3.Error:
                    logger.warning("删除 %s 后 WAL checkpoint 失败。", driver_id)
                    break
            if not wal_purged:
                logger.warning("删除 %s 后 WAL 仍被占用，物理清除未完成。", driver_id)
            _tighten_db_permissions(self.db_path)
        status = (
            "deleted"
            if deleted_templates > 0
            else "orphan_tickets_cleaned"
            if deleted_tickets > 0
            else "not_found"
        )
        return {
            "driver_id": driver_id,
            "status": status,
            "deleted_templates": deleted_templates,
            "deleted_tickets": deleted_tickets,
            "physical_purge_complete": wal_purged,
        }

    def delete_driver(self, driver_id: str) -> bool:
        """兼容旧接口：删掉模板或孤儿工单任一即 True，皆无 False。"""
        return self.delete_driver_detailed(driver_id)["status"] != "not_found"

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
        """在单个 SQLite 事务中原子批量写入多张片段复核工单，避免中途异常残留半成品。

        入库前逐条校验分数有限性/范围（bug 47）：NaN/Inf/越界整批以 422 拒绝，
        不再存成 NULL 撞 NOT NULL 整批 500；ai_note 截断到上限。
        """
        if not items:
            return []
        now = datetime.now(UTC).isoformat()
        tickets: list[ReviewTicket] = []
        rows: list[tuple[Any, ...]] = []
        for item in items:
            try:
                cosine = float(item["cosine_similarity"])
                prob = float(item["natural_speech_prob"])
            except (KeyError, TypeError, ValueError) as exc:
                raise AudioValidationError("复核工单分数无效。") from exc
            if not (math.isfinite(cosine) and -1.0 <= cosine <= 1.0) or not (
                math.isfinite(prob) and 0.0 <= prob <= 1.0
            ):
                raise AudioValidationError("复核工单分数必须为有限值且在合法范围内。")
            try:
                ticket = ReviewTicket(
                    ticket_id=f"REV-{uuid.uuid4().hex[:10].upper()}",
                    driver_id=str(item["driver_id"]),
                    cosine_similarity=cosine,
                    natural_speech_prob=prob,
                    status="PENDING",
                    ai_note=str(item.get("ai_note", ""))[:MAX_AI_NOTE_LENGTH],
                    reviewer_id=None,
                    created_at=now,
                    resolved_at=None,
                )
            except (KeyError, ValidationError) as exc:
                raise AudioValidationError("复核工单字段无效。") from exc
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

    def list_review_tickets_page(
        self, *, status: str | None = "PENDING", limit: int = 50, offset: int = 0
    ) -> tuple[list[ReviewTicket], int]:
        """分页查询片段级复核队列，返回 (当前页, 总数)（bug 29）。

        按创建时间升序（最旧优先）避免 PENDING 超一页时最旧工单饿死；
        COUNT 与分页在同一读事务快照内完成。损坏行隔离跳过并记录。
        """
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, min(int(offset), _MAX_PAGE_OFFSET))
        tickets: list[ReviewTicket] = []
        total = 0
        with closing(self._connect()) as conn:
            conn.execute("BEGIN")
            try:
                if status:
                    rows = conn.execute(
                        "SELECT * FROM review_tickets WHERE status = ? "
                        "ORDER BY created_at ASC, rowid ASC",
                        (status,),
                    )
                else:
                    rows = conn.execute(
                        "SELECT * FROM review_tickets ORDER BY created_at ASC, rowid ASC"
                    )
                # Validate before applying pagination so total and offset count
                # the same visible rows. Stream the scan and retain only the page.
                for row in rows:
                    try:
                        ticket = ReviewTicket(**dict(row))
                    except ValidationError:
                        logger.warning("跳过损坏的复核工单行 ticket_id=%s", row["ticket_id"])
                        continue
                    if safe_offset <= total < safe_offset + safe_limit:
                        tickets.append(ticket)
                    total += 1
            finally:
                conn.execute("ROLLBACK")
        return tickets, total

    def list_review_tickets(
        self, *, status: str | None = "PENDING", limit: int = 50, offset: int = 0
    ) -> list[ReviewTicket]:
        """兼容旧接口：只返回当前页工单列表。"""
        return self.list_review_tickets_page(status=status, limit=limit, offset=offset)[0]

    def resolve_review_ticket(
        self,
        *,
        ticket_id: str,
        resolution: Literal["CONFIRMED_MATCH", "CONFIRMED_MISMATCH"],
        reviewer_id: str,
    ) -> ReviewTicket | None:
        """人工复核结案，记录复核人与结案时间。"""
        if resolution not in ("CONFIRMED_MATCH", "CONFIRMED_MISMATCH"):
            raise AudioValidationError("resolution 无效。")
        if (
            not reviewer_id
            or len(reviewer_id) > 64
            or any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in reviewer_id)
        ):
            raise AudioValidationError("reviewer_id 无效。")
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
