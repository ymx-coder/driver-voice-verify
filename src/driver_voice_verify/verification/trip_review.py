"""已触发人车一致性复核的行程。声音提供线索，复核员回填独立核验凭据。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from driver_voice_verify.exceptions import VoiceVerifyError
from driver_voice_verify.schemas import RecordingVerificationResponse

Ref = Annotated[str, Field(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")]
Trigger = Literal["passenger_report", "identity_alert"]


class ReviewConflict(VoiceVerifyError):
    status_code = 409
    error_code = "TRIP_REVIEW_CONFLICT"


class ReviewMissing(VoiceVerifyError):
    status_code = 404
    error_code = "TRIP_REVIEW_MISSING"


class ReviewAction(BaseModel):
    """只接受上游核验记录号。提交人由服务端绑定，避免把分数当身份结论。"""

    model_config = ConfigDict(extra="forbid")
    version: int = Field(ge=1)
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


class TripReviews:
    """一趟行程一张复核单。SQLite 事务同时提交处置状态与留痕，避免重复结案。"""

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS trip_reviews (
                trip_id TEXT PRIMARY KEY, driver_id TEXT NOT NULL, state TEXT NOT NULL,
                details TEXT NOT NULL, created_at TEXT NOT NULL)""")
            db.execute("CREATE INDEX IF NOT EXISTS review_queue ON trip_reviews(state,created_at)")

    @staticmethod
    def _read(db: sqlite3.Connection, trip_id: str) -> dict:
        row = db.execute("SELECT details FROM trip_reviews WHERE trip_id=?", (trip_id,)).fetchone()
        if not row:
            raise ReviewMissing("行程复核单不存在")
        return json.loads(row[0])

    def get(self, trip_id: str) -> dict:
        with closing(sqlite3.connect(self.path)) as db:
            return self._read(db, trip_id)

    def pending(self, limit: int) -> list[dict]:
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                """SELECT details FROM trip_reviews WHERE state IN ('pending','awaiting_recheck')
                   ORDER BY created_at,trip_id LIMIT ?""",
                (limit,),
            )
            return [
                {k: v for k, v in json.loads(row[0]).items() if k not in {"history", "segments"}}
                for row in rows
            ]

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
        with closing(sqlite3.connect(self.path)) as db, db:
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
        return case

    def act(self, trip_id: str, action: ReviewAction, actor: str) -> dict:
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            case = self._read(db, trip_id)
            state = case["state"]
            if case["version"] != action.version or state not in ("pending", "awaiting_recheck"):
                raise ReviewConflict("状态已变化或已结案，请刷新")
            if action.action == "request_recheck" and state != "pending":
                raise ReviewConflict("已发起补核")
            used = {case["risk_ref"], case["audio_ref"]}
            used.update(entry["evidence_ref"] for entry in case["history"])
            if action.evidence_ref in used or (action.referral_ref and action.referral_ref in used):
                raise ReviewConflict("需要独立的核验或转交回执")
            case["state"] = {
                "request_recheck": "awaiting_recheck",
                "verify": "verified",
                "refer": "referred",
            }[action.action]
            case["version"] += 1
            case["history"].append(
                {
                    **action.model_dump(),
                    "actor": actor,
                    "at": datetime.now(UTC).isoformat(),
                    "from_state": state,
                    "to_state": case["state"],
                }
            )
            db.execute(
                "UPDATE trip_reviews SET state=?,details=? WHERE trip_id=?",
                (case["state"], json.dumps(case), trip_id),
            )
        return case
