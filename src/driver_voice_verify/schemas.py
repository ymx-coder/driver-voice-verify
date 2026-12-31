"""核心数据模型（Pydantic v2）。"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

MAX_AI_NOTE_LENGTH = 2000

DecisionLabel = Literal[
    "FILTERED_NON_TARGET",
    "REJECT_MISMATCH",
    "MANUAL_REVIEW",
    "ACCEPT_MATCH",
]


class SpeechInterval(BaseModel):
    """VAD 检出的语音活动区间。"""

    start_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(..., gt=0.0, allow_inf_nan=False)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_order(self) -> Self:
        if self.end_sec <= self.start_sec:
            raise ValueError("语音区间的结束时间必须晚于开始时间。")
        return self


class SegmentMetadata(BaseModel):
    """5,973 音频片段数据集元数据条目。"""

    segment_id: str
    recording_id: str
    speaker_id: str
    speaker_role: Literal["driver", "passenger", "nav_tts"]
    is_natural_speech: int = Field(..., ge=0, le=1)  # 1=自然对话(司机/乘客), 0=非目标(导航播报等)
    split: Literal["train", "val", "cal", "test"]
    duration_sec: float = Field(default=3.0, gt=0.0, allow_inf_nan=False)
    snr_db: float = Field(..., allow_inf_nan=False)
    hard_case: bool = False
    seed: int


class SegmentVerificationResult(BaseModel):
    """单个语音片段的过滤与声纹核验结论。"""

    driver_id: str
    start_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    end_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    natural_speech_prob: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    passed_broadcast_filter: bool
    cosine_similarity: float | None = Field(default=None, ge=-1.0, le=1.0, allow_inf_nan=False)
    decision: DecisionLabel
    template_updated: bool = False
    review_ticket_id: str | None = None
    review_note: str | None = Field(default=None, max_length=MAX_AI_NOTE_LENGTH)
    latency_ms: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)


class RecordingVerificationResponse(BaseModel):
    """整段录音的逐段核验响应。"""

    driver_id: str
    total_duration_sec: float = Field(..., ge=0.0, allow_inf_nan=False)
    vad_segments_count: int = Field(..., ge=0)
    passed_filter_count: int = Field(..., ge=0)
    filtered_out_count: int = Field(..., ge=0)
    overall_decision: DecisionLabel
    segments: list[SegmentVerificationResult]
    vad_mode: str
    campp_mode: str
    review_llm_mode: str
    total_latency_ms: float = Field(..., ge=0.0, allow_inf_nan=False)
    excluded_overlap_count: int = Field(default=0, ge=0)
    template_version: int | None = None


class EnrollDriverResponse(BaseModel):
    """司机声纹注册响应。"""

    driver_id: str
    embedding_dim: int = Field(..., gt=0)
    sample_count: int = Field(..., ge=0)
    template_version: int
    campp_mode: str


class ReviewTicket(BaseModel):
    """分数落入当前双阈值之间时创建的人工复核工单。"""

    ticket_id: str
    driver_id: str
    cosine_similarity: float = Field(..., ge=-1.0, le=1.0, allow_inf_nan=False)
    natural_speech_prob: float = Field(..., ge=0.0, le=1.0, allow_inf_nan=False)
    status: Literal["PENDING", "CONFIRMED_MATCH", "CONFIRMED_MISMATCH"] = "PENDING"
    ai_note: str = Field(default="", max_length=MAX_AI_NOTE_LENGTH)
    reviewer_id: str | None = None
    created_at: str
    resolved_at: str | None = None
