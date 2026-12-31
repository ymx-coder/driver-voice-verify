"""已触发人车一致性复核的行程。声音提供线索，复核员回填独立核验凭据。"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from driver_voice_verify.exceptions import VoiceVerifyError
from driver_voice_verify.schemas import RecordingVerificationResponse

logger = logging.getLogger("driver_voice_verify.verification.trip_review")

Ref = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")]
Trigger = Literal["passenger_report", "identity_alert"]
_REF_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")
_ACTOR_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$")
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
    filtered_count = sum(1 for s in result.segments if s.decision == "FILTERED_NON_TARGET")
    compared_count = sum(1 for s in result.segments if s.decision != "FILTERED_NON_TARGET")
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
            if candidate.exists():
                os.chmod(candidate, 0o600)
        except OSError:
            pass


def _parse_case(raw: object, trip_id: str) -> dict | None:
    """解析一行 details；损坏返回 None 并记录，不抛异常拖垮调用方（bug 30）。"""
    try:
        case = json.loads(raw)  # type: ignore[arg-type]
    except (TypeError, ValueError, RecursionError):
        logger.warning("行程复核单 %s 的 details 不是合法 JSON，已隔离。", trip_id)
        return None
    if not isinstance(case, dict) or not isinstance(case.get("history", []), list):
        logger.warning("行程复核单 %s 的 details 结构损坏，已隔离。", trip_id)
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


class TripReviews:
    """一趟行程一张复核单。SQLite 事务同时提交处置状态与全局回执唯一性留痕，避免重复结案。

    全局防复用登记全部四类凭据：risk_ref/audio_ref（建单时）与
    evidence_ref/referral_ref（处置时），任一凭据不得跨行程复用（bug 31）。
    """

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
                os.close(fd)
            except OSError:
                pass
        _tighten_db_permissions(self.path)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            for table, columns in _EXPECTED_COLUMNS.items():
                definitions = ", ".join(f"{name} {ddl}" for name, ddl in columns.items())
                db.execute(f"CREATE TABLE IF NOT EXISTS {table} ({definitions})")
                existing = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
                pk = _PRIMARY_KEYS[table]
                if pk not in existing:
                    raise RuntimeError(
                        f"存量库表 {table} 缺少主键列 {pk}，无法自动迁移，请人工修复后重启。"
                    )
                for name, ddl in columns.items():
                    if name not in existing:
                        db.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            db.execute("CREATE INDEX IF NOT EXISTS review_queue ON trip_reviews(state,created_at)")
            self._backfill_refs_once(db)
        _tighten_db_permissions(self.path)

    def _backfill_refs_once(self, db: sqlite3.Connection) -> None:
        """存量回执回填只跑一次（meta 标记），不再每次启动全表扫描（bug 30）。

        损坏行隔离：记录 trip_id、状态置 quarantined 使其离开待复核队列，
        不让一行损坏拖垮 lifespan。回填含 risk_ref/audio_ref（bug 31）。
        """
        done = db.execute(
            "SELECT value FROM trip_review_meta WHERE key=?", (_BACKFILL_KEY,)
        ).fetchone()
        if done:
            return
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
                    db.execute(
                        "INSERT OR IGNORE INTO trip_review_refs VALUES (?,?,?,?)",
                        (ref_value, ref_kind, trip_id, str(at or created_at)),
                    )
        db.execute(
            "INSERT OR REPLACE INTO trip_review_meta VALUES (?,?)",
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
        row = db.execute("SELECT details FROM trip_reviews WHERE trip_id=?", (trip_id,)).fetchone()
        if not row:
            raise ReviewMissing("行程复核单不存在")
        case = _parse_case(row[0], trip_id)
        if case is None:
            raise ReviewCorrupt(f"行程复核单 {trip_id} 数据损坏，已隔离，请人工处理。")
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
        """分页查询待复核队列，返回 (当前页行程摘要列表, 待复核总数)。

        有效记录计数与分页在同一读事务快照内完成（bug 49）；offset 钳制上界，
        超大值不再触发 SQLite int64 溢出（bug 46）；损坏行跳过并隔离（bug 30）。
        """
        safe_limit = max(1, min(int(limit), 200))
        safe_offset = max(0, min(int(offset), _MAX_PAGE_OFFSET))
        with closing(self._connect()) as db:
            db.execute("BEGIN")
            items: list[dict] = []
            total = 0
            found_corrupt = False
            try:
                rows = db.execute(
                    """SELECT trip_id, details FROM trip_reviews
                       WHERE state IN ('pending','awaiting_recheck')
                       ORDER BY created_at,trip_id"""
                )
                for trip_id, details_raw in rows:
                    case = _parse_case(details_raw, trip_id)
                    if case is None:
                        if not found_corrupt:
                            # Keep quarantine bookkeeping bounded in Python.
                            db.execute(
                                "CREATE TEMP TABLE pending_corrupt_ids (trip_id TEXT PRIMARY KEY)"
                            )
                            found_corrupt = True
                        db.execute(
                            "INSERT INTO pending_corrupt_ids VALUES (?)", (trip_id,)
                        )
                        continue
                    if safe_offset <= total < safe_offset + safe_limit:
                        items.append(
                            {k: v for k, v in case.items() if k not in {"history", "segments"}}
                        )
                    total += 1
                db.commit()
            except BaseException:
                db.rollback()
                raise
            if found_corrupt:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    db.execute(
                        "UPDATE trip_reviews SET state='quarantined' "
                        "WHERE state IN ('pending','awaiting_recheck') "
                        "AND trip_id IN (SELECT trip_id FROM pending_corrupt_ids)"
                    )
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
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if result:
                template = db.execute(
                    "SELECT version FROM driver_templates WHERE driver_id=?", (driver_id,)
                ).fetchone()
                if not template or template[0] != result.template_version:
                    raise ReviewConflict("核验期间注册模板发生变化，请重新核对")
            written = db.execute(
                """INSERT INTO trip_reviews VALUES (?,?,?,?,?) ON CONFLICT(trip_id) DO NOTHING""",
                (trip_id, driver_id, "pending", json.dumps(case), now),
            )
            if not written.rowcount:
                raise ReviewConflict("行程已建单，请查询原处理记录")
            # risk_ref/audio_ref 同事务登记全局防复用表（bug 31）。
            try:
                db.execute(
                    "INSERT INTO trip_review_refs VALUES (?,?,?,?)",
                    (risk_ref, "risk_ref", trip_id, now),
                )
                if audio_ref:
                    db.execute(
                        "INSERT INTO trip_review_refs VALUES (?,?,?,?)",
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
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            case = self._read(db, trip_id)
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
            # 全局防复用：校验 evidence_ref 和 referral_ref 未被其他任何行程使用
            # （risk_ref/audio_ref 已在建单时登记，同样会被此表拦截）。
            try:
                db.execute(
                    "INSERT INTO trip_review_refs VALUES (?,?,?,?)",
                    (action.evidence_ref, "evidence_ref", trip_id, now),
                )
                if action.referral_ref:
                    db.execute(
                        "INSERT INTO trip_review_refs VALUES (?,?,?,?)",
                        (action.referral_ref, "referral_ref", trip_id, now),
                    )
            except sqlite3.IntegrityError as exc:
                raise ReviewConflict(
                    "独立核验凭据号或受理单号已被其他行程使用，禁止跨行程复用"
                ) from exc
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
            db.execute(
                "UPDATE trip_reviews SET state=?,details=? WHERE trip_id=?",
                (case["state"], json.dumps(case), trip_id),
            )
        return case
