"""已触发人车一致性复核的行程。声音提供线索，复核员回填独立核验凭据。"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import sqlite3
from collections.abc import Iterable
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from driver_voice_verify.exceptions import VoiceVerifyError
from driver_voice_verify.schemas import RecordingVerificationResponse

logger = logging.getLogger("driver_voice_verify.verification.trip_review")

Ref = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")]
Trigger = Literal["passenger_report", "identity_alert"]
_REF_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")
_ACTOR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$")
_MAX_PAGE_OFFSET = 1_000_000
_BACKFILL_KEY = "refs_backfill_v2"


class ReviewConflict(VoiceVerifyError):
    status_code = 409
    error_code = "TRIP_REVIEW_CONFLICT"


class ReviewMissing(VoiceVerifyError):
    status_code = 404
    error_code = "TRIP_REVIEW_MISSING"


class ReviewCorrupt(VoiceVerifyError):
    """单行 details 损坏：隔离该行并给出明确错误，不拖垮整队列/服务（bug 30）。"""

    status_code = 500
    error_code = "TRIP_REVIEW_CORRUPT"


class ReviewInvalidInput(VoiceVerifyError):
    status_code = 422
    error_code = "TRIP_REVIEW_INVALID_INPUT"


class ReviewAction(BaseModel):
    """只接受上游核验记录号。提交人由服务端绑定，避免把分数当身份结论。"""

    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1, le=1_000_000)
    action: Literal["request_recheck", "verify", "refer"]
    evidence_type: Literal["recheck_request", "identity_recheck", "offline_review"]
    evidence_ref: Ref
    referral_ref: Ref | None = None

    @model_validator(mode="after")
    def validate_receipts(self):
        if (self.action == "request_recheck") != (self.evidence_type == "recheck_request"):
            raise ValueError("补核申请与独立核验结果须分开登记")
        if (self.action == "refer") != bool(self.referral_ref):
            raise ValueError("仅转交上游处理时必须提供受理单号")
        if self.referral_ref == self.evidence_ref:
            raise ValueError("受理单和复核依据必须能分别追溯")
        return self


def summarize(result: RecordingVerificationResponse | None) -> dict:
    """一个片段不匹配可能只是乘客发言，不累计为司机违规次数。"""
    if result is None:
        return {
            "signal": "no_audio",
            "segments": [],
            "template_version": None,
            "excluded_overlap_count": 0,
            "filtered_broadcast_count": 0,
            "compared_segment_count": 0,
            "recommended_action": "request_external_recheck",
            "policy_notice": "缺少授权音频，不推定违规；请按独立人脸或人工复核流程跟进。",
        }
    segments = [
        {"start_sec": s.start_sec, "end_sec": s.end_sec, "decision": s.decision}
        for s in result.segments
    ]
    labels = {s.decision for s in result.segments}
    # 静音和全程重叠也会生成一条片段说明。用过滤原因和实际得分统计两步各自的处理量。
    filtered_count = sum(
        s.decision == "FILTERED_NON_TARGET"
        and (getattr(s, "review_note", None) or "").startswith("BROADCAST_FILTERED:")
        for s in result.segments
    )
    compared_count = sum(1 for s in result.segments if getattr(s, 'cosine_similarity', None) is not None)
    if "ACCEPT_MATCH" in labels:
        signal = "match_present"
        recommended_action = "verify_after_independent_check"
    elif "MANUAL_REVIEW" in labels:
        signal = "inconclusive"
        recommended_action = "request_external_recheck"
    elif "REJECT_MISMATCH" in labels:
        signal = "no_match_observed"
        recommended_action = "request_external_recheck"
    else:
        signal = "insufficient_audio"
        recommended_action = "request_external_recheck"
    return {
        "signal": signal,
        "segments": segments,
        "template_version": result.template_version,
        "excluded_overlap_count": result.excluded_overlap_count,
        "filtered_broadcast_count": filtered_count,
        "compared_segment_count": compared_count,
        "recommended_action": recommended_action,
        "policy_notice": "声纹仅作争议线索分诊，无法定位驾驶席，严禁单凭声纹自动判罚或改写注册模板。",
    }


def _tighten_db_permissions(db_path: Path) -> None:
    """库及 WAL/SHM 收紧为 0600（POSIX；Windows 尽力而为）（bug 34）。"""
    for suffix in ("", "-wal", "-shm"):
        candidate = Path(f"{db_path}{suffix}")
        try:
            if candidate.exists() and not candidate.is_symlink():
                os.chmod(candidate, 0o600)
        except OSError:
            pass


def _parse_case(raw: object, trip_id: str) -> dict | None:
    """解析一行 details；损坏返回 None 并记录，不抛异常拖垮调用方（bug 30）。"""
    def _reject_constant(value: str) -> object:
        raise ValueError(f"非标准 JSON 常量 {value}")

    try:
        case = json.loads(raw, parse_constant=_reject_constant)  # type: ignore[arg-type]
    except (TypeError, ValueError, RecursionError):
        logger.warning("行程复核单 %s 的 details 不是合法 JSON，已隔离。", trip_id)
        return None
    if not isinstance(case, dict) or not isinstance(case.get("history", []), list):
        logger.warning("行程复核单 %s 的 details 结构损坏，已隔离。", trip_id)
        return None

    def _finite(value: object) -> bool:
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, dict):
            return all(_finite(v) for v in value.values())
        if isinstance(value, list):
            return all(_finite(v) for v in value)
        return True

    if not _finite(case):
        logger.warning("行程复核单 %s 的 details 含非有限数值，已隔离。", trip_id)
        return None
    return case


# 存量库列迁移（bug 48）：缺非主键列启动期补齐，主键缺失启动报错。
_EXPECTED_COLUMNS: dict[str, dict[str, str]] = {
    "trip_reviews": {
        "trip_id": "TEXT PRIMARY KEY",
        "driver_id": "TEXT NOT NULL DEFAULT ''",
        "state": "TEXT NOT NULL DEFAULT 'pending'",
        "details": "TEXT NOT NULL DEFAULT '{}'",
        "created_at": "TEXT NOT NULL DEFAULT ''",
    },
    "trip_review_refs": {
        "ref_value": "TEXT PRIMARY KEY",
        "ref_kind": "TEXT NOT NULL DEFAULT ''",
        "trip_id": "TEXT NOT NULL DEFAULT ''",
        "created_at": "TEXT NOT NULL DEFAULT ''",
    },
    "trip_review_meta": {
        "key": "TEXT PRIMARY KEY",
        "value": "TEXT NOT NULL DEFAULT ''",
    },
}
_PRIMARY_KEYS = {
    "trip_reviews": "trip_id",
    "trip_review_refs": "ref_value",
    "trip_review_meta": "key",
}


def create_trip_reviews(path: Path, mysql_url: str = "") -> TripReviews:
    """按配置选用工单库。显式配置的 MySQL 初始化失败时不切换到另一套数据。"""
    if mysql_url.strip():
        from driver_voice_verify.verification.mysql_trip_review import MySQLTripReviews

        return MySQLTripReviews(path, mysql_url.strip())
    return TripReviews(path)


class TripReviews:
    """一趟行程一张复核单。SQLite 事务同时提交处置状态与全局回执唯一性留痕，避免重复结案。

    全局防复用登记全部四类凭据：risk_ref/audio_ref（建单时）与
    evidence_ref/referral_ref（处置时），任一凭据不得跨行程复用（bug 31）。
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError(f"数据库路径不得为符号链接: {self.path}")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.is_symlink():
            raise ValueError(f"数据库路径不得为符号链接: {self.path}")
        if not self.path.exists():
            flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY
            if hasattr(os, "O_NOFOLLOW"):
                flags |= os.O_NOFOLLOW
            try:
                fd = os.open(self.path, flags, 0o600)
                os.close(fd)
            except FileExistsError:
                pass
        _tighten_db_permissions(self.path)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for table, columns in _EXPECTED_COLUMNS.items():
                definitions = ", ".join(f"{name} {ddl}" for name, ddl in columns.items())
                db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({definitions})")
                existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                for name, ddl in columns.items():
                    if name not in existing and name != _PRIMARY_KEYS[table]:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
                db.row_factory = sqlite3.Row
                try:
                    from driver_voice_verify.verification.template_store import (
                        _validate_table_schema,
                    )

                    _validate_table_schema(db, table, columns, _PRIMARY_KEYS[table])
                finally:
                    db.row_factory = None
            db.execute("CREATE INDEX IF NOT EXISTS review_queue ON trip_reviews(state,created_at)")
            self._backfill_refs_once(db)
        _tighten_db_permissions(self.path)

    def _backfill_refs_once(self, db: sqlite3.Connection) -> None:
        """存量回执回填只跑一次（meta 标记），不再每次启动全表扫描（bug 30）。

        损坏行隔离：记录 trip_id、状态置 quarantined 使其离开待复核队列，
        不让一行损坏拖垮 lifespan。回填含 risk_ref/audio_ref（bug 31）。
        """
        # 每次启动都回填：恢复/导入的旧行也须登记，重复 ref 的后到行程隔离。
        corrupt: list[str] = []
        rows = db.execute("SELECT trip_id, details, created_at FROM trip_reviews").fetchall()
        for trip_id, details_raw, created_at in rows:
            case = _parse_case(details_raw, trip_id)
            if case is None:
                corrupt.append(trip_id)
                db.execute(
                    "UPDATE trip_reviews SET state='quarantined' WHERE trip_id=? "
                    "AND state IN ('pending','awaiting_recheck')",
                    (trip_id,),
                )
                continue
            refs: list[tuple[object, str, object]] = [
                (case.get("risk_ref"), "risk_ref", created_at),
                (case.get("audio_ref"), "audio_ref", created_at),
            ]
            for entry in case.get("history", []):
                if not isinstance(entry, dict):
                    continue
                at = entry.get("at") or created_at
                refs.append((entry.get("evidence_ref"), "evidence_ref", at))
                refs.append((entry.get("referral_ref"), "referral_ref", at))
            for ref_value, ref_kind, at in refs:
                if isinstance(ref_value, str) and ref_value:
                    owner = db.execute(
                        "SELECT trip_id FROM trip_review_refs WHERE ref_value=?", (ref_value,)
                    ).fetchone()
                    if owner is not None and owner[0] != trip_id:
                        corrupt.append(trip_id)
                        db.execute(
                            "UPDATE trip_reviews SET state='quarantined' WHERE trip_id=? "
                            "AND state IN ('pending','awaiting_recheck')",
                            (trip_id,),
                        )
                        logger.warning(
                            "行程 %s 的凭据 %s 与 %s 重复，已隔离。", trip_id, ref_value, owner[0]
                        )
                        continue
                    db.execute(
                        "INSERT OR IGNORE INTO trip_review_refs "
                        "(ref_value, ref_kind, trip_id, created_at) VALUES (?,?,?,?)",
                        (ref_value, ref_kind, trip_id, str(at or created_at)),
                    )
        db.execute(
            "INSERT OR REPLACE INTO trip_review_meta (key, value) VALUES (?,?)",
            (_BACKFILL_KEY, json.dumps({"corrupt_trip_ids": corrupt})),
        )
        if corrupt:
            logger.warning("回填时隔离损坏行程复核单 %d 行: %s", len(corrupt), corrupt)

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=5.0)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("PRAGMA busy_timeout=5000")
            db.execute("PRAGMA secure_delete=ON")
            _tighten_db_permissions(self.path)
        except BaseException:
            # The caller cannot close a connection that never reached it.
            db.close()
            raise
        return db

    @staticmethod
    def _read(db: sqlite3.Connection, trip_id: str) -> dict:
        row = db.execute(
            "SELECT state, details FROM trip_reviews WHERE trip_id=?", (trip_id,)
        ).fetchone()
        return TripReviews._checked_case(row, trip_id)

    @staticmethod
    def _checked_case(row: tuple | None, trip_id: str) -> dict:
        if not row:
            raise ReviewMissing("行程复核单不存在")
        case = _parse_case(row[1], trip_id)
        if case is None or case.get("state") != row[0]:
            raise ReviewCorrupt(
                f"行程复核单 {trip_id} 状态列与 details 不一致，已隔离，请人工处理。"
            )
        return case

    def exists(self, trip_id: str) -> bool:
        """只读检查行程是否已建单，供 API 在高开销推理前快速拦截重复请求。"""
        with closing(self._connect()) as db:
            row = db.execute("SELECT 1 FROM trip_reviews WHERE trip_id=?", (trip_id,)).fetchone()
            return row is not None

    def get(self, trip_id: str) -> dict:
        with closing(self._connect()) as db:
            return self._read(db, trip_id)

    def pending(self, limit: int, offset: int = 0) -> tuple[list[dict], int]:
        """分页查询待复核队列（只读：损坏/状态不一致行跳过，隔离在启动回填时完成）。"""
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            try:
                rows = db.execute(
                    """SELECT trip_id, state, details FROM trip_reviews
                       WHERE state IN ('pending','awaiting_recheck')
                       ORDER BY created_at,trip_id"""
                )
                return self._pending_page(rows, limit, offset)
            finally:
                db.execute("ROLLBACK")

    @staticmethod
    def _pending_page(rows: Iterable[tuple], limit: int, offset: int) -> tuple[list[dict], int]:
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, min(int(offset), _MAX_PAGE_OFFSET))
        items: list[dict] = []
        total = 0
        for trip_id, state, details_raw in rows:
            case = _parse_case(details_raw, trip_id)
            if case is None or case.get("state") != state:
                continue
            if safe_offset <= total < safe_offset + safe_limit:
                items.append({k: v for k, v in case.items() if k not in {"history", "segments"}})
            total += 1
        return items, total

    def open(
        self,
        *,
        trip_id: str,
        driver_id: str,
        trigger: Trigger,
        risk_ref: str,
        audio_ref: str | None,
        result: RecordingVerificationResponse | None,
        encoder: str,
        thresholds: tuple[float, float],
    ) -> dict:
        for name, value in (
            ("trip_id", trip_id),
            ("driver_id", driver_id),
            ("risk_ref", risk_ref),
            ("audio_ref", audio_ref),
        ):
            if value is not None and not _REF_RE.fullmatch(value):
                raise ReviewInvalidInput(f"{name} 格式无效。")
        if audio_ref is not None and audio_ref == risk_ref:
            raise ReviewConflict("风险凭据与音频凭据必须能分别追溯")
        if trigger not in ("passenger_report", "identity_alert"):
            raise ReviewInvalidInput("trigger 格式无效。")
        if result is not None:
            if result.driver_id != driver_id or any(
                s.driver_id != driver_id for s in result.segments
            ):
                raise ReviewInvalidInput("核验结果与 driver_id 不一致。")
            if not isinstance(encoder, str) or not encoder.strip():
                raise ReviewInvalidInput("encoder 无效。")
            try:
                reject_thr, accept_thr = thresholds
            except (TypeError, ValueError) as exc:
                raise ReviewInvalidInput("thresholds 无效。") from exc
            if not (
                math.isfinite(reject_thr)
                and math.isfinite(accept_thr)
                and 0 <= reject_thr < accept_thr <= 1
            ):
                raise ReviewInvalidInput("thresholds 无效。")
        now = datetime.now(UTC).isoformat()
        case = {
            "trip_id": trip_id,
            "driver_id": driver_id,
            "trigger": trigger,
            "risk_ref": risk_ref,
            "audio_ref": audio_ref,
            "version": 1,
            "state": "pending",
            "created_at": now,
            "history": [],
            "encoder": encoder if result else None,
            "thresholds": list(thresholds) if result else None,
            **summarize(result),
        }
        return self._insert_case(case)

    @staticmethod
    def _check_template(db: sqlite3.Connection, case: dict) -> None:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='driver_templates'"
        ).fetchone():
            raise ReviewConflict("模板表不存在，无法核对核验结果的模板版本。")
        template = db.execute(
            "SELECT version FROM driver_templates WHERE driver_id=?", (case["driver_id"],)
        ).fetchone()
        if not template or template[0] != case["template_version"]:
            raise ReviewConflict("核验期间注册模板发生变化，请重新核对")

    def _insert_case(self, case: dict) -> dict:
        trip_id, driver_id, now = case["trip_id"], case["driver_id"], case["created_at"]
        risk_ref, audio_ref = case["risk_ref"], case["audio_ref"]
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if case["signal"] != "no_audio":
                self._check_template(db, case)
            written = db.execute(
                """INSERT INTO trip_reviews (trip_id, driver_id, state, details, created_at) VALUES (?,?,?,?,?) ON CONFLICT(trip_id) DO NOTHING""",
                (trip_id, driver_id, "pending", json.dumps(case), now),
            )
            if not written.rowcount:
                raise ReviewConflict("行程已建单，请查询原处理记录")
            # risk_ref/audio_ref 同事务登记全局防复用表（bug 31）。
            try:
                db.execute(
                    "INSERT INTO trip_review_refs (ref_value, ref_kind, trip_id, created_at) VALUES (?,?,?,?)",
                    (risk_ref, "risk_ref", trip_id, now),
                )
                if audio_ref:
                    db.execute(
                        "INSERT INTO trip_review_refs (ref_value, ref_kind, trip_id, created_at) VALUES (?,?,?,?)",
                        (audio_ref, "audio_ref", trip_id, now),
                    )
            except sqlite3.IntegrityError as exc:
                raise ReviewConflict(
                    "风险凭据号或音频凭据号已被其他行程使用，禁止跨行程复用"
                ) from exc
        return case

    def act(self, trip_id: str, action: ReviewAction, actor: str) -> dict:
        if not _ACTOR_RE.fullmatch(actor or ""):
            raise ReviewInvalidInput("复核人标识格式无效。")
        now = datetime.now(UTC).isoformat()
        return self._save_action(trip_id, action, actor, now)

    @staticmethod
    def _apply_action(case: dict, action: ReviewAction, actor: str, now: str) -> None:
        """在仓储锁定并读取最新版本后执行状态校验和历史变更。"""
        state = case.get("state")
        if case.get("version") != action.version or state not in (
            "pending",
            "awaiting_recheck",
        ):
            raise ReviewConflict("状态已变化或已结案，请刷新")
        if action.action == "request_recheck" and state != "pending":
            raise ReviewConflict("已发起补核")
        used = {case.get("risk_ref"), case.get("audio_ref")}
        history = case.get("history") or []
        for entry in history:
            if isinstance(entry, dict):
                used.add(entry.get("evidence_ref"))
                if entry.get("referral_ref"):
                    used.add(entry["referral_ref"])
        if action.evidence_ref in used or (action.referral_ref and action.referral_ref in used):
            raise ReviewConflict("需要独立的核验或转交回执")
        case["state"] = {
            "request_recheck": "awaiting_recheck",
            "verify": "verified",
            "refer": "referred",
        }[action.action]
        case["version"] += 1
        case["history"] = [
            *history,
            {
                **action.model_dump(),
                "actor": actor,
                "at": now,
                "from_state": state,
                "to_state": case["state"],
            },
        ]

    def _save_action(self, trip_id: str, action: ReviewAction, actor: str, now: str) -> dict:
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            case = self._read(db, trip_id)
            self._apply_action(case, action, actor, now)
            # 全局防复用：校验 evidence_ref 和 referral_ref 未被其他任何行程使用
            # （risk_ref/audio_ref 已在建单时登记，同样会被此表拦截）。
            try:
                db.execute(
                    "INSERT INTO trip_review_refs (ref_value, ref_kind, trip_id, created_at) VALUES (?,?,?,?)",
                    (action.evidence_ref, "evidence_ref", trip_id, now),
                )
                if action.referral_ref:
                    db.execute(
                        "INSERT INTO trip_review_refs (ref_value, ref_kind, trip_id, created_at) VALUES (?,?,?,?)",
                        (action.referral_ref, "referral_ref", trip_id, now),
                    )
            except sqlite3.IntegrityError as exc:
                raise ReviewConflict(
                    "独立核验凭据号或受理单号已被其他行程使用，禁止跨行程复用"
                ) from exc
            db.execute(
                "UPDATE trip_reviews SET state=?,details=? WHERE trip_id=?",
                (case["state"], json.dumps(case), trip_id),
            )
        return case
