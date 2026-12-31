"""司机声纹注册、录音核验和人工复核 API，模型只在服务启动时加载。"""

from __future__ import annotations

import hmac
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

from anyio import CapacityLimiter, to_thread
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
)
from fastapi import Path as FastAPIPath
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from driver_voice_verify.config import Settings, get_settings
from driver_voice_verify.exceptions import VoiceVerifyError
from driver_voice_verify.logging_utils import setup_logging
from driver_voice_verify.schemas import (
    EnrollDriverResponse,
    RecordingVerificationResponse,
    ReviewTicket,
    SpeechInterval,
)
from driver_voice_verify.verification import DriverVoiceVerificationPipeline
from driver_voice_verify.verification.trip_review import (
    ReviewAction,
    ReviewConflict,
    Trigger,
    TripReviews,
)

DRIVER_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,63}$"
MAX_ENROLL_FILES = 16


@dataclass
class VerifyTelemetry:
    requests_total: int = 0
    verifications_total: int = 0
    manual_reviews_created: int = 0
    filtered_segments_total: int = 0
    latencies_ms: list[float] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        avg_lat = (
            round(sum(self.latencies_ms) / len(self.latencies_ms), 2) if self.latencies_ms else 0.0
        )
        return {
            "requests_total": self.requests_total,
            "verifications_total": self.verifications_total,
            "manual_reviews_created": self.manual_reviews_created,
            "filtered_segments_total": self.filtered_segments_total,
            "avg_latency_ms": avg_lat,
        }


class ResolveReviewRequest(BaseModel):
    resolution: Literal["CONFIRMED_MATCH", "CONFIRMED_MISMATCH"]
    reviewer_id: str = Field(..., min_length=2, max_length=64)


def create_app(
    *,
    settings: Settings | None = None,
    pipeline: DriverVoiceVerificationPipeline | None = None,
) -> FastAPI:
    """创建应用。测试可以注入临时模板库和指定的核验管线。"""
    cfg = settings or (pipeline.settings if pipeline else get_settings())
    if (
        cfg.app_env == "production"
        and cfg.template_encryption_key.strip() == cfg.api_auth_token.strip()
    ):
        raise ValueError("生产环境禁止将 TEMPLATE_ENCRYPTION_KEY 与 API_AUTH_TOKEN 设为相同值。")
    logger = setup_logging(cfg.log_level)
    # 延迟模型加载与 SQLite 建表，导入应用工厂不访问驾驶员数据库。
    pipe: DriverVoiceVerificationPipeline
    reviews: TripReviews
    limiter: CapacityLimiter
    spans = TypeAdapter(list[SpeechInterval])
    telemetry = VerifyTelemetry()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        nonlocal pipe, limiter, reviews
        limiter = CapacityLimiter(cfg.inference_concurrency)
        pipe = pipeline or await to_thread.run_sync(
            partial(DriverVoiceVerificationPipeline, settings=cfg)
        )
        app_instance.state.pipeline = pipe
        reviews = await to_thread.run_sync(TripReviews, pipe.store.db_path)
        app_instance.state.ready = True
        logger.info(
            "声纹核验服务启动 | filter_loaded=%s | vad=%s | campp=%s | review_llm=%s",
            pipe.filter_weights_loaded,
            pipe.vad.mode,
            pipe.campp.mode,
            pipe.review_llm.mode,
        )
        try:
            yield
        finally:
            app_instance.state.ready = False

    app = FastAPI(
        title="网约车司机声纹核验与导航播报过滤服务",
        version="0.1.0",
        description="录音逐段比对，灰区进入人工复核队列。实际阈值与模型见 /readyz。",
        lifespan=lifespan,
    )
    app.state.ready = False
    app.state.telemetry = telemetry

    @app.middleware("http")
    async def trace_middleware(request: Request, call_next: Any) -> Any:
        if not app.state.ready and request.url.path != "/healthz":
            return JSONResponse(status_code=503, content={"ready": False})
        request_id = request.headers.get("X-Request-ID") or f"vreq-{uuid.uuid4().hex[:10]}"
        request.state.request_id = request_id
        telemetry.requests_total += 1
        t0 = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        telemetry.latencies_ms.append(elapsed_ms)
        if len(telemetry.latencies_ms) > 500:
            del telemetry.latencies_ms[:-500]
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
        return response

    @app.exception_handler(VoiceVerifyError)
    async def handle_domain_error(request: Request, exc: VoiceVerifyError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error_code": exc.error_code,
                "message": exc.message,
                "details": exc.details,
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )

    @app.exception_handler(Exception)
    async def handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("未捕获异常: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_SERVER_ERROR",
                "message": "声纹服务内部异常，请联系运维人员并附带 request_id。",
                "request_id": getattr(request.state, "request_id", "unknown"),
            },
        )

    def require_api_auth(authorization: str | None = Header(default=None)) -> None:
        expected = cfg.api_auth_token.strip()
        if not expected:
            return
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="缺少 Bearer API 认证令牌。")
        provided = authorization.split(" ", 1)[1].strip()
        # 统一编码为 UTF-8 字节后比对，避免非 ASCII 令牌触发 compare_digest TypeError 变成 500
        if not hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(status_code=401, detail="API 认证令牌无效。")

    AuthDep = Depends(require_api_auth)

    def reviewer(authorization: str | None = Header(default=None)) -> str:
        expected = cfg.reviewer_api_token.strip()
        if not expected:
            if cfg.app_env == "development" and not cfg.api_auth_token.strip():
                return "demo-reviewer"
            raise HTTPException(status_code=403, detail="尚未配置复核员身份")
        scheme, _, supplied = (authorization or "").partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            supplied.strip().encode("utf-8"), expected.encode("utf-8")
        ):
            raise HTTPException(status_code=403, detail="需要独立复核员凭据")
        return cfg.reviewer_id

    # reviewer 是工厂内部的依赖，避免延迟求值把 actor 当作客户端查询参数。
    ReviewerDep = Depends(reviewer)

    _static_index = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    async def reviewer_console() -> HTMLResponse:
        return HTMLResponse(_static_index.read_text(encoding="utf-8"))

    @app.get("/healthz", tags=["ops"])
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz", tags=["ops"])
    async def readyz() -> dict[str, Any]:
        return {
            "ready": bool(app.state.ready),
            "filter_weights_loaded": pipe.filter_weights_loaded,
            "vad_mode": pipe.vad.mode,
            "campp_mode": pipe.campp.mode,
            "review_llm_mode": pipe.review_llm.mode,
            "audio_decoder_backend": cfg.audio_decoder_backend,
            "thresholds_source": pipe.thresholds_source,
            "filter_threshold": cfg.filter_threshold,
            "encoder_id": pipe.campp.encoder_id,
            "auth_enabled": bool(cfg.api_auth_token.strip()),
            "reviewer_auth_enabled": bool(cfg.reviewer_api_token.strip()),
            "template_encryption_enabled": pipe.store.encryption_enabled,
            "thresholds": {
                "reject": pipe.reject_threshold,
                "accept": pipe.accept_threshold,
            },
        }

    @app.get("/metrics", tags=["ops"])
    async def metrics() -> dict[str, Any]:
        return {"service": "driver-voice-verify", **telemetry.snapshot()}

    async def read_audio(file: UploadFile, remaining: int) -> bytes:
        data = await file.read(remaining + 1)
        if len(data) > remaining:
            raise HTTPException(status_code=413, detail="单次请求音频总量超过上限。")
        return data

    max_bytes = int(cfg.max_audio_file_mb * 1024 * 1024)

    def parse_overlaps(value: str) -> list[SpeechInterval]:
        try:
            overlaps = spans.validate_json(value)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail="请传入含起止时间的重叠区间数组") from exc
        if any(iv.end_sec > cfg.max_audio_duration_seconds + 0.05 for iv in overlaps):
            raise HTTPException(status_code=422, detail="重叠区间超出录音时长上限")
        return overlaps

    @app.post("/api/v1/trip-reviews", status_code=201, tags=["trip-review"], dependencies=[AuthDep])
    async def open_trip_review(
        trip_id: Annotated[str, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")],
        driver_id: Annotated[str, Form(pattern=DRIVER_ID_PATTERN)],
        trigger: Annotated[Trigger, Form()],
        risk_ref: Annotated[str, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")],
        audio_ref: Annotated[str | None, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{1,79}$")] = None,
        file: UploadFile | None = None,
        overlap_intervals: Annotated[str, Form(max_length=16384)] = "[]",
    ) -> dict:
        """上游已标记的争议行程。只处理授权片段，一次建单，不按每个说话人重复派单。"""
        overlaps = parse_overlaps(overlap_intervals)
        if bool(file) != bool(audio_ref) or (not file and overlaps):
            raise HTTPException(
                status_code=422, detail="上传时需一并提供音频凭据编号，缺录音时不传两者"
            )
        # 在读取音频与运行模型推理前先做快速查重拦截，避免重复建单浪费算力
        if await to_thread.run_sync(reviews.exists, trip_id):
            raise ReviewConflict("行程已建单，请查询原处理记录")
        result = None
        if file:
            raw = await read_audio(file, max_bytes)
            result = await to_thread.run_sync(
                partial(
                    pipe.verify_recording_bytes,
                    driver_id=driver_id,
                    raw_bytes=raw,
                    filename=file.filename or "trip.wav",
                    overlap_intervals=overlaps,
                    create_review_ticket=False,
                ),
                limiter=limiter,
            )
        return await to_thread.run_sync(
            partial(
                reviews.open,
                trip_id=trip_id,
                driver_id=driver_id,
                trigger=trigger,
                risk_ref=risk_ref,
                audio_ref=audio_ref,
                result=result,
                encoder=pipe.campp.encoder_id,
                thresholds=(pipe.reject_threshold, pipe.accept_threshold),
            )
        )

    @app.get("/api/v1/trip-reviews", tags=["trip-review"], dependencies=[ReviewerDep])
    def pending_trips(
        response: Response,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict]:
        items, total = reviews.pending(limit, offset=offset)
        response.headers["X-Total-Count"] = str(total)
        response.headers["X-Has-More"] = "true" if offset + len(items) < total else "false"
        return items

    @app.get("/api/v1/trip-reviews/{trip_id}", tags=["trip-review"], dependencies=[ReviewerDep])
    def trip_details(trip_id: str) -> dict:
        return reviews.get(trip_id)

    @app.post("/api/v1/trip-reviews/{trip_id}/actions", tags=["trip-review"])
    def review_trip(trip_id: str, body: ReviewAction, actor: str = ReviewerDep) -> dict:
        return reviews.act(trip_id, body, actor)

    @app.post(
        "/api/v1/drivers/enroll",
        response_model=EnrollDriverResponse,
        tags=["voiceprint"],
        dependencies=[AuthDep],
    )
    async def api_enroll_driver(
        driver_id: Annotated[str, Form(pattern=DRIVER_ID_PATTERN)],
        files: Annotated[list[UploadFile], File(...)],
    ) -> EnrollDriverResponse:
        if not files:
            raise HTTPException(status_code=422, detail="请至少上传一条司机注册音频。")
        if len(files) > MAX_ENROLL_FILES:
            raise HTTPException(
                status_code=422, detail=f"单次注册最多上传 {MAX_ENROLL_FILES} 条音频文件。"
            )
        items: list[tuple[str, bytes]] = []
        remaining = max_bytes
        for f in files:
            raw = await read_audio(f, remaining)
            items.append((f.filename or "enroll.wav", raw))
            remaining -= len(raw)
        return await to_thread.run_sync(
            pipe.enroll_driver_from_bytes, driver_id, items, limiter=limiter
        )

    @app.delete("/api/v1/drivers/{driver_id}", tags=["voiceprint"], dependencies=[AuthDep])
    def api_delete_driver(
        driver_id: Annotated[str, FastAPIPath(pattern=DRIVER_ID_PATTERN)],
    ) -> dict[str, Any]:
        deleted = pipe.store.delete_driver(driver_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"司机声纹模板不存在: {driver_id}")
        return {"driver_id": driver_id, "deleted": True}

    @app.post(
        "/api/v1/verify/recording",
        response_model=RecordingVerificationResponse,
        tags=["voiceprint"],
        dependencies=[AuthDep],
    )
    async def api_verify_recording(
        driver_id: Annotated[str, Form(pattern=DRIVER_ID_PATTERN)],
        file: Annotated[UploadFile, File(...)],
        overlap_intervals: Annotated[
            str, Form(description="上游标记的多人重叠区间 JSON，单位为秒", max_length=16384)
        ] = "[]",
    ) -> RecordingVerificationResponse:
        overlaps = parse_overlaps(overlap_intervals)
        raw = await read_audio(file, max_bytes)
        # 解码、PyTorch/ONNX 推理和 SQLite I/O 都在有界工作线程内运行。
        # 调用方断开时仍等待当前任务完成，避免提前释放并发名额。
        result = await to_thread.run_sync(
            partial(
                pipe.verify_recording_bytes,
                driver_id=driver_id,
                raw_bytes=raw,
                filename=file.filename or "recording.wav",
                overlap_intervals=overlaps,
            ),
            limiter=limiter,
        )
        telemetry.verifications_total += 1
        telemetry.filtered_segments_total += result.filtered_out_count
        telemetry.manual_reviews_created += sum(
            1 for seg in result.segments if seg.decision == "MANUAL_REVIEW"
        )
        return result

    @app.get(
        "/api/v1/reviews",
        response_model=list[ReviewTicket],
        tags=["manual-review"],
        dependencies=[ReviewerDep],
    )
    def api_list_reviews(
        status: str | None = Query(default="PENDING"),
        limit: int = Query(default=50, ge=1, le=200),
    ) -> list[ReviewTicket]:
        return pipe.store.list_review_tickets(status=status, limit=limit)

    @app.post(
        "/api/v1/reviews/{ticket_id}/resolve",
        response_model=ReviewTicket,
        tags=["manual-review"],
    )
    def api_resolve_review(
        ticket_id: str,
        body: ResolveReviewRequest,
        actor: str = ReviewerDep,
    ) -> ReviewTicket:
        resolved = pipe.store.resolve_review_ticket(
            ticket_id=ticket_id,
            resolution=body.resolution,
            reviewer_id=actor if cfg.reviewer_api_token.strip() else body.reviewer_id,
        )
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"复核工单不存在: {ticket_id}")
        return resolved

    return app


app = create_app()
