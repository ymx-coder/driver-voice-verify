"""核心数据模型（Pydantic v2）。"""

from __future__ import annotations

from typing import Literal, Self

from pydantic import BaseModel, Field, model_validator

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
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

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
    duration_sec: float = 3.0
    snr_db: float
    hard_case: bool = False
    seed: int


class SegmentVerificationResult(BaseModel):
    """单个语音片段的过滤与声纹核验结论。"""

    driver_id: str
    start_sec: float
    end_sec: float
    natural_speech_prob: float = Field(..., ge=0.0, le=1.0)
    passed_broadcast_filter: bool
    cosine_similarity: float | None = None
    decision: DecisionLabel
    template_updated: bool = False
    review_ticket_id: str | None = None
    review_note: str | None = None
    latency_ms: float = 0.0


class RecordingVerificationResponse(BaseModel):
    """整段录音的逐段核验响应。"""

    driver_id: str
    total_duration_sec: float
    vad_segments_count: int
    passed_filter_count: int
    filtered_out_count: int
    overall_decision: DecisionLabel
    segments: list[SegmentVerificationResult]
    vad_mode: str
    campp_mode: str
    review_llm_mode: str
    total_latency_ms: float
    excluded_overlap_count: int = 0
    template_version: int | None = None


class EnrollDriverResponse(BaseModel):
    """司机声纹注册响应。"""

    driver_id: str
    embedding_dim: int
    sample_count: int
    template_version: int
    campp_mode: str


class ReviewTicket(BaseModel):
    """分数落入当前双阈值之间时创建的人工复核工单。"""

    ticket_id: str
    driver_id: str
    cosine_similarity: float
    natural_speech_prob: float
    status: Literal["PENDING", "CONFIRMED_MATCH", "CONFIRMED_MISMATCH"] = "PENDING"
    ai_note: str = ""
    reviewer_id: str | None = None
    created_at: str
    resolved_at: str | None = None
