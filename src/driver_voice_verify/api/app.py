"""司机声纹注册、录音核验和人工复核 API，模型只在服务启动时加载。"""

from __future__ import annotations

import asyncio
import hmac
import os
import re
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
from pydantic import BaseModel, Field, SecretStr, TypeAdapter, ValidationError

from driver_voice_verify.config import (
    Settings,
    get_settings,
    secret_value,
    validate_production_secrets,
)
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

DRIVER_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,63}$"
TRIP_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$"
TICKET_ID_PATTERN = r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$"
MAX_ENROLL_FILES = 16
MAX_OVERLAP_INTERVALS = 64
MAX_PAGE_OFFSET = 1_000_000
_REQUEST_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def _sanitize_request_id(raw: str | None) -> str:
    """X-Request-ID 只采纳短 ASCII 标识（bug 27）：中文/超长/控制字符一律换新 ID，
    避免已落库的请求因响应头非 latin-1 编码失败变 500，也避免超长回显。"""
    if raw and _REQUEST_ID_RE.fullmatch(raw):
        return raw
    return f"vreq-{uuid.uuid4().hex[:10]}"


@dataclass
class _TripLockEntry:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


class _TripLocks:
    """Hold an entry until both the owner and all queued users are finished."""

    def __init__(self) -> None:
        self.entries: dict[str, _TripLockEntry] = {}

    @asynccontextmanager
    async def hold(self, key: str) -> AsyncIterator[None]:
        entry = self.entries.get(key)
        if entry is None:
            entry = self.entries[key] = _TripLockEntry()
        # No await between lookup and reference counting: this pool belongs to
        # a single application event loop.
        entry.users += 1
        try:
            async with entry.lock:
                yield
        finally:
            entry.users -= 1
            if entry.users == 0:
                del self.entries[key]


@dataclass
class VerifyTelemetry:
    requests_total: int = 0
    not_ready_total: int = 0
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
            "not_ready_total": self.not_ready_total,
            "verifications_total": self.verifications_total,
            "manual_reviews_created": self.manual_reviews_created,
            "filtered_segments_total": self.filtered_segments_total,
            "avg_latency_ms": avg_lat,
        }


class ResolveReviewRequest(BaseModel):
    resolution: Literal["CONFIRMED_MATCH", "CONFIRMED_MISMATCH"]
    # 配置了复核 token 时身份由服务端绑定，body 里可省略；若提供必须与绑定身份一致，
    # 不再静默忽略（bug 50）。未配置 token 的开发模式下必填。
    reviewer_id: str | None = Field(default=None, pattern=DRIVER_ID_PATTERN)


def create_app(
    *,
    settings: Settings | None = None,
    pipeline: DriverVoiceVerificationPipeline | None = None,
) -> FastAPI:
    """创建应用。测试可以注入临时模板库和指定的核验管线。"""
    pipe_settings = getattr(pipeline, "settings", None) if pipeline is not None else None
    cfg = settings or pipe_settings or get_settings()
    # 外层 settings 与 pipeline.settings 必须一致（bug 28）：鉴权、加密、阈值、DB
    # 不能各取一份，否则可用开发 settings 的鉴权配生产 pipeline（或反之）绕过密钥检查。
    if settings is not None and pipe_settings is not None and settings is not pipe_settings:
        mismatched = []
        for field_name in Settings.model_fields:
            left = getattr(settings, field_name, None)
            right = getattr(pipe_settings, field_name, None)
            if isinstance(left, SecretStr) or isinstance(right, SecretStr):
                same = secret_value(left) == secret_value(right)
            elif isinstance(left, Path) or isinstance(right, Path):
                same = str(left) == str(right)
            else:
                same = left == right
            if not same:
                mismatched.append(field_name)
        if mismatched:
            raise ValueError(
                "create_app 的 settings 与 pipeline.settings 不一致: " + ", ".join(mismatched)
            )
    # 构造后字段可能被改写，两份配置都复核生产凭据边界。
    validate_production_secrets(cfg)
    if pipe_settings is not None and pipe_settings is not cfg:
        validate_production_secrets(pipe_settings)
    # 构造后绕过赋值校验改写的数值边界在此复核（object.__setattr__ 等）。
    for candidate in {id(cfg): cfg, id(pipe_settings): pipe_settings}.values():
        if candidate is not None:
            data = candidate.model_dump()
            for key in list(data):
                raw = getattr(candidate, key, None)
                if isinstance(raw, SecretStr):
                    data[key] = secret_value(raw)
            Settings.model_validate(data)
    # 每个 app 实例独立子 logger，级别互不踩踏（bug 51）。
    logger = setup_logging(cfg.log_level, name=f"driver_voice_verify.app.{uuid.uuid4().hex[:8]}")
    # 延迟模型加载与 SQLite 建表，导入应用工厂不访问驾驶员数据库。
    pipe: DriverVoiceVerificationPipeline
    reviews: TripReviews
    limiter: CapacityLimiter
    db_limiter: CapacityLimiter
    inflight = 0
    trip_locks = _TripLocks()
    spans = TypeAdapter(list[SpeechInterval])
    telemetry = VerifyTelemetry()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        nonlocal pipe, limiter, reviews, db_limiter
        telemetry.__init__()
        limiter = CapacityLimiter(cfg.inference_concurrency)
        db_limiter = CapacityLimiter(8)
        pipe = pipeline or await to_thread.run_sync(
            partial(DriverVoiceVerificationPipeline, settings=cfg)
        )
        app_instance.state.pipeline = pipe
        # 注入的 store 加密状态必须与配置一致，防止生产密钥已配但模板明文落库。
        store_encryption = getattr(pipe.store, "encryption_enabled", None)
        if store_encryption is not None and bool(store_encryption) != bool(
            secret_value(cfg.template_encryption_key)
        ):
            raise ValueError("模板库加密状态与 TEMPLATE_ENCRYPTION_KEY 配置不一致。")
        reviews = await to_thread.run_sync(TripReviews, pipe.store.db_path)
        if os.getenv("JOB_DB_HOST"):
            from driver_voice_verify.jobs.store import Jobs

            job_data_key = os.getenv("JOB_DATA_KEY")
            if not job_data_key:
                raise ValueError("JOB_DATA_KEY must be configured for async verification")
            if (
                not secret_value(cfg.api_auth_token)
                or not pipe.store.encryption_enabled
                or job_data_key == secret_value(cfg.template_encryption_key)
            ):
                raise ValueError("Async verification requires authenticated calls and encrypted templates")
            app_instance.state.jobs = await to_thread.run_sync(Jobs)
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
            # 关闭时排空在途请求（上限 5s），不截断已开始的落库。
            for _ in range(50):
                if inflight <= 0:
                    break
                await asyncio.sleep(0.1)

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
        nonlocal inflight
        request_id = _sanitize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = request_id
        if not app.state.ready and request.url.path != "/healthz":
            telemetry.not_ready_total += 1
            return JSONResponse(
                status_code=503,
                content={"ready": False, "request_id": request_id},
                headers={"X-Request-ID": request_id},
            )
        is_health = request.url.path == "/healthz"
        if not is_health:
            telemetry.requests_total += 1
        inflight += 1
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            inflight -= 1
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not is_health:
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
        expected = secret_value(cfg.api_auth_token)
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
        expected = secret_value(cfg.reviewer_api_token)
        if not expected:
            if cfg.app_env == "development" and not secret_value(cfg.api_auth_token):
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
    static_html = _static_index.read_text(encoding="utf-8")

    @app.get("/", response_class=HTMLResponse, tags=["ui"])
    async def reviewer_console() -> HTMLResponse:
        return HTMLResponse(static_html)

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
            "auth_enabled": bool(secret_value(cfg.api_auth_token)),
            "reviewer_auth_enabled": bool(secret_value(cfg.reviewer_api_token)),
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
        if len(overlaps) > MAX_OVERLAP_INTERVALS:
            raise HTTPException(status_code=422, detail=f"重叠区间最多 {MAX_OVERLAP_INTERVALS} 个")
        if any(iv.end_sec > cfg.max_audio_duration_seconds + 0.05 for iv in overlaps):
            raise HTTPException(status_code=422, detail="重叠区间超出录音时长上限")
        # 去重并合并重叠/相邻区间（bug 45），防止重复区间灌水 excluded_overlap_count。
        merged: list[SpeechInterval] = []
        for iv in sorted(overlaps, key=lambda item: (item.start_sec, item.end_sec)):
            if merged and iv.start_sec <= merged[-1].end_sec:
                last = merged[-1]
                merged[-1] = SpeechInterval(
                    start_sec=last.start_sec,
                    end_sec=max(last.end_sec, iv.end_sec),
                    confidence=max(last.confidence, iv.confidence),
                )
            else:
                merged.append(iv)
        return merged

    @app.post("/api/v1/trip-reviews", status_code=201, tags=["trip-review"], dependencies=[AuthDep])
    async def open_trip_review(
        trip_id: Annotated[str, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")],
        driver_id: Annotated[str, Form(pattern=DRIVER_ID_PATTERN)],
        trigger: Annotated[Trigger, Form()],
        risk_ref: Annotated[str, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")],
        audio_ref: Annotated[str | None, Form(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,79}$")] = None,
        file: UploadFile | None = None,
        overlap_intervals: Annotated[str, Form(max_length=16384)] = "[]",
    ) -> dict:
        """上游已标记的争议行程。只处理授权片段，一次建单，不按每个说话人重复派单。"""
        async with trip_locks.hold(trip_id):
            return await _open_trip_review_locked(
                trip_id=trip_id, driver_id=driver_id, trigger=trigger,
                risk_ref=risk_ref, audio_ref=audio_ref, file=file,
                overlap_intervals=overlap_intervals,
            )

    async def _open_trip_review_locked(
        *, trip_id: str, driver_id: str, trigger: Trigger, risk_ref: str,
        audio_ref: str | None, file: UploadFile | None, overlap_intervals: str,
    ) -> dict:
        overlaps = parse_overlaps(overlap_intervals)
        if bool(file) != bool(audio_ref) or (not file and overlaps):
            raise HTTPException(
                status_code=422, detail="上传时需一并提供音频凭据编号，缺录音时不传两者"
            )
        # 同 trip_id 已在进程内锁串行；锁内复查，相同 payload 幂等返回已有单。
        if await to_thread.run_sync(reviews.exists, trip_id, limiter=db_limiter):
            existing = await to_thread.run_sync(reviews.get, trip_id, limiter=db_limiter)
            if (
                existing.get("driver_id") == driver_id
                and existing.get("trigger") == trigger
                and existing.get("risk_ref") == risk_ref
                and existing.get("audio_ref") == audio_ref
            ):
                return existing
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
    async def pending_trips(
        response: Response,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=MAX_PAGE_OFFSET),
    ) -> list[dict]:
        items, total = await to_thread.run_sync(
            partial(reviews.pending, limit, offset=offset), limiter=db_limiter
        )
        response.headers["X-Total-Count"] = str(total)
        response.headers["X-Has-More"] = "true" if offset + len(items) < total else "false"
        return items

    @app.get("/api/v1/trip-reviews/{trip_id}", tags=["trip-review"], dependencies=[ReviewerDep])
    async def trip_details(
        trip_id: Annotated[str, FastAPIPath(pattern=TRIP_ID_PATTERN)],
    ) -> dict:
        return await to_thread.run_sync(reviews.get, trip_id, limiter=db_limiter)

    @app.post("/api/v1/trip-reviews/{trip_id}/actions", tags=["trip-review"])
    async def review_trip(
        trip_id: Annotated[str, FastAPIPath(pattern=TRIP_ID_PATTERN)],
        body: ReviewAction,
        actor: str = ReviewerDep,
    ) -> dict:
        return await to_thread.run_sync(
            partial(reviews.act, trip_id, body, actor), limiter=db_limiter
        )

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
    async def api_delete_driver(
        driver_id: Annotated[str, FastAPIPath(pattern=DRIVER_ID_PATTERN)],
    ) -> dict[str, Any]:
        detailed = getattr(pipe.store, "delete_driver_detailed", None)
        if detailed is not None:
            result = await to_thread.run_sync(detailed, driver_id, limiter=db_limiter)
            if result["status"] == "not_found":
                raise HTTPException(status_code=404, detail=f"司机声纹模板不存在: {driver_id}")
            return {"driver_id": driver_id, "deleted": True, **result}
        deleted = await to_thread.run_sync(pipe.store.delete_driver, driver_id, limiter=db_limiter)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"司机声纹模板不存在: {driver_id}")
        return {"driver_id": driver_id, "deleted": True}

    if os.getenv("JOB_DB_HOST"):
        from driver_voice_verify.jobs.store import Conflict

        @app.post("/api/v1/verify/jobs", status_code=202, dependencies=[AuthDep])
        async def submit_job(
            driver_id: Annotated[str, Form(pattern=DRIVER_ID_PATTERN)],
            file: Annotated[UploadFile, File(...)],
            idempotency_key: Annotated[str, Header(min_length=1, max_length=128, pattern=r"^[!-~]+$")],
            overlap_intervals: Annotated[str, Form(max_length=16384)] = "[]",
        ) -> dict[str, str]:
            spans = [span.model_dump() for span in parse_overlaps(overlap_intervals)]
            audio = await read_audio(file, max_bytes)
            if not audio:
                raise HTTPException(422, "录音为空")
            try:
                job = await to_thread.run_sync(
                    app.state.jobs.submit, pipe.store, driver_id, idempotency_key, audio, spans,
                    limiter=db_limiter,
                )
            except Conflict as exc:
                raise HTTPException(409, "幂等键已用于其他录音或模板") from exc
            except LookupError as exc:
                raise HTTPException(404, "请先注册司机模板") from exc
            return {"id": job, "url": f"/api/v1/verify/jobs/{job}"}

        @app.get("/api/v1/verify/jobs/{job}", dependencies=[AuthDep])
        async def read_job(job: Annotated[str, FastAPIPath(pattern=r"^[a-f0-9]{32}$")]) -> dict:
            try:
                return await to_thread.run_sync(app.state.jobs.read, pipe.store, job, limiter=db_limiter)
            except LookupError as exc:
                raise HTTPException(404, "任务不存在或模板已变更") from exc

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
    async def api_list_reviews(
        response: Response,
        status: Literal["PENDING", "CONFIRMED_MATCH", "CONFIRMED_MISMATCH", "ALL"] = Query(
            default="PENDING"
        ),
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0, le=MAX_PAGE_OFFSET),
    ) -> list[ReviewTicket]:
        # 片段级复核队列分页 + 总数头（bug 29），最旧工单可经 offset 到达。
        items, total = await to_thread.run_sync(
            partial(
                pipe.store.list_review_tickets_page,
                status=None if status == "ALL" else status, limit=limit, offset=offset,
            ),
            limiter=db_limiter,
        )
        response.headers["X-Total-Count"] = str(total)
        response.headers["X-Has-More"] = "true" if offset + len(items) < total else "false"
        return items

    @app.post(
        "/api/v1/reviews/{ticket_id}/resolve",
        response_model=ReviewTicket,
        tags=["manual-review"],
    )
    async def api_resolve_review(
        ticket_id: Annotated[str, FastAPIPath(pattern=TICKET_ID_PATTERN)],
        body: ResolveReviewRequest,
        actor: str = ReviewerDep,
    ) -> ReviewTicket:
        if secret_value(cfg.reviewer_api_token):
            if body.reviewer_id is not None and body.reviewer_id != actor:
                raise HTTPException(
                    status_code=422, detail="reviewer_id 与服务端绑定复核身份不一致"
                )
            reviewer_id = actor
        else:
            if body.reviewer_id is None:
                raise HTTPException(status_code=422, detail="缺少 reviewer_id")
            reviewer_id = body.reviewer_id
        resolved = await to_thread.run_sync(
            partial(
                pipe.store.resolve_review_ticket,
                ticket_id=ticket_id,
                resolution=body.resolution,
                reviewer_id=reviewer_id,
            ),
            limiter=db_limiter,
        )
        if resolved is None:
            raise HTTPException(status_code=404, detail=f"复核工单不存在: {ticket_id}")
        return resolved

    return app


app = create_app()
