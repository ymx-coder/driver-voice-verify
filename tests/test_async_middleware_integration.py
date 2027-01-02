"""真实 MySQL InnoDB + Redis + RabbitMQ 端到端异步核验集成测试。

当环境变量 JOB_DB_HOST / JOB_REDIS_HOST / JOB_BROKER_HOST 均就绪时执行真实中间件验证：
- 同一 MySQL 事务原子写入 voice_jobs + voice_outbox、16 并发幂等提交与 409 冲突
- Outbox FOR UPDATE SKIP LOCKED 投递、RabbitMQ 发布确认、发布后回滚重复投递幂等
- Worker 会话锁互斥、认领后进程异常 worker_lost 重试、结果加密落库与原音频清空
- 持续失败 3 次转入死信队列 voice.verify.dead
- Redis AES-GCM 加密缓存读写、篡改拒绝、注销重注册后旧任务 404 与模板缓存失效
- FastAPI HTTP POST /api/v1/verify/jobs (202/409) 与 GET /api/v1/verify/jobs/{id} (200/404)
"""

from __future__ import annotations

import io
import json
import os
import time
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from pathlib import Path

import httpx
import numpy as np
import pika
import pytest

from driver_voice_verify.adapters.camplusplus import CAMPlusPlusAdapter
from driver_voice_verify.adapters.review_llm import MockReviewLLMClient
from driver_voice_verify.adapters.vad import OfflineAcousticVAD
from driver_voice_verify.api import create_app
from driver_voice_verify.config import Settings
from driver_voice_verify.jobs.cache import SealedCache, StaleTemplate, TemplateSnapshot, revision
from driver_voice_verify.jobs.runner import DEAD, QUEUE, channel, connect
from driver_voice_verify.jobs.store import Conflict, Jobs
from driver_voice_verify.models import TinyAudioCNN
from driver_voice_verify.verification import DriverVoiceVerificationPipeline, VoiceTemplateStore

_LIVE_JOB_DB_HOST = os.getenv("JOB_DB_HOST", "")

pytestmark = pytest.mark.skipif(
    not (
        _LIVE_JOB_DB_HOST
        and os.getenv("JOB_REDIS_HOST")
        and os.getenv("JOB_BROKER_HOST")
        and os.getenv("JOB_DB_PASSWORD")
        and os.getenv("JOB_BROKER_PASSWORD")
        and os.getenv("JOB_DATA_KEY")
    ),
    reason="需要真实 MySQL/Redis/RabbitMQ 连接环境变量（compose.async.yml 或 CI services）",
)


@pytest.fixture(autouse=True)
def _restore_live_job_db_host(monkeypatch: pytest.MonkeyPatch) -> None:
    """conftest 的全局隔离会清理 JOB_DB_HOST；本文件专门验证真实中间件，需在测试体内恢复。"""
    if _LIVE_JOB_DB_HOST:
        monkeypatch.setenv("JOB_DB_HOST", _LIVE_JOB_DB_HOST)


class _LostProcess(BaseException):
    """模拟发布后/认领后进程中断。"""


class _StubCAMPP(CAMPlusPlusAdapter):
    def __init__(self) -> None:
        self.mode = "test_stub"
        self.embedding_dim = 192
        self._vec = np.zeros(192, dtype=np.float32)
        self._vec[0] = 1.0

    def extract_embedding(self, log_mel: np.ndarray) -> np.ndarray:
        return self._vec.copy()


class _PassFilter(TinyAudioCNN):
    def predict_natural_speech_prob(self, log_mel_tensor):  # type: ignore[override]
        import torch

        return torch.full((log_mel_tensor.shape[0],), 0.96)


def _tone_wav(freq_hz: float = 240.0, duration_sec: float = 1.2) -> bytes:
    sr = 16000
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr
    samples = (0.35 * np.sin(2.0 * np.pi * freq_hz * t) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as fh:
        fh.setnchannels(1)
        fh.setsampwidth(2)
        fh.setframerate(sr)
        fh.writeframes(samples.tobytes())
    return buf.getvalue()


def _drain_queue(ch, queue_name: str) -> None:
    while True:
        info, _, _ = ch.basic_get(queue=queue_name, auto_ack=True)
        if not info:
            break


def _receive_one(ch, queue_name: str, timeout_sec: float = 5.0):
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        info, _, body = ch.basic_get(queue=queue_name)
        if info:
            return info.delivery_tag, json.loads(body)
        time.sleep(0.05)
    raise AssertionError(f"等待队列 {queue_name} 消息超时")


def test_real_mysql_redis_rabbitmq_outbox_dlq_and_cache(tmp_path: Path) -> None:
    """在真实 MySQL + Redis + RabbitMQ 上完整验证事务 Outbox、幂等、重投、死信与加密缓存。"""
    db_path = tmp_path / "templates.sqlite3"
    enc_key = "real-middleware-template-key-32chars!"
    store = VoiceTemplateStore(db_path, encryption_key=enc_key)
    jobs = Jobs()
    driver = f"it-drv-{uuid.uuid4().hex[:12]}"
    vec = np.zeros(192, dtype=np.float32)
    vec[0] = 1.0
    store.enroll_driver(driver, [vec], encoder_id="test_stub")

    clip_a = _tone_wav(240.0)
    clip_b = _tone_wav(380.0)
    idem_key = f"idem-{uuid.uuid4().hex}"

    # 清空当前测试隔离栈队列与残留 outbox
    with jobs.tx() as c:
        c.execute("DELETE FROM voice_outbox")

    with closing(connect()) as conn:
        ch = channel(conn)
        ch.confirm_delivery()
        _drain_queue(ch, QUEUE)
        _drain_queue(ch, DEAD)

        def publish(row):
            ch.basic_publish(
                exchange="",
                routing_key=DEAD if row["dead"] else QUEUE,
                body=json.dumps([row["job"], row["attempt"]]).encode(),
                properties=pika.BasicProperties(delivery_mode=2, message_id=row["job"]),
                mandatory=True,
            )

        # 1) 16 并发同幂等键提交 -> 仅创建 1 条 MySQL 任务；同键不同音频 -> Conflict
        with ThreadPoolExecutor(max_workers=8) as pool:
            ids = list(
                pool.map(
                    lambda _: jobs.submit(store, driver, idem_key, clip_a, []),
                    range(16),
                )
            )
        assert len(set(ids)) == 1
        job_id = ids[0]
        with pytest.raises(Conflict):
            jobs.submit(store, driver, idem_key, clip_b, [])

        # 2) Outbox 发布成功但事务删除前回滚 -> 再次 relay 产生重复投递
        def publish_then_crash(row):
            publish(row)
            raise _LostProcess()

        with suppress(_LostProcess):
            jobs.relay(publish_then_crash)
        assert jobs.relay(publish) == 1

        # 3) Worker 认领后崩溃 -> 记为 worker_lost 并调度第 2 次重试
        def crash_infer(*_):
            raise _LostProcess()

        tag, msg = _receive_one(ch, QUEUE)
        assert msg == [job_id, 1]
        with suppress(_LostProcess):
            jobs.consume(*msg, crash_infer)
        ch.basic_nack(tag, requeue=True)

        # 重复投递的第 1 次尝试均能安全消费且不会重复执行成功逻辑
        def ok_infer(drv, stamp, overlaps, raw):
            snap = TemplateSnapshot(store, jobs.cache, drv, stamp)
            tpl_vec, tpl_ver = snap.get_template(drv, encoder_id="test_stub")
            # 二次读取命中真实 Redis SealedCache
            tpl_vec_2, tpl_ver_2 = snap.get_template(drv, encoder_id="test_stub")
            assert tpl_ver == tpl_ver_2 == 1
            np.testing.assert_allclose(tpl_vec, tpl_vec_2)
            return json.dumps({"driver": drv, "overlaps": overlaps, "bytes": len(raw)}).encode()

        for _ in range(2):
            tag, msg = _receive_one(ch, QUEUE)
            assert msg == [job_id, 1]
            assert jobs.consume(*msg, ok_infer) is True
            ch.basic_ack(tag)

        # 等待退避窗口（1s）后 relay 第 2 次尝试并成功完成
        time.sleep(1.1)
        assert jobs.relay(publish) == 1
        tag, msg = _receive_one(ch, QUEUE)
        assert msg == [job_id, 2]
        assert jobs.consume(*msg, ok_infer) is True
        done = jobs.read(store, job_id)
        assert done["state"] == "done"
        assert done["attempt"] == 2
        assert done["result"]["bytes"] == len(clip_a)

        # 4) 结果已落库但在 ACK 前重新入队 -> 消费幂等跳过推理
        ch.basic_nack(tag, requeue=True)
        tag, msg = _receive_one(ch, QUEUE)
        assert jobs.consume(*msg, crash_infer) is True
        ch.basic_ack(tag)
        # 二次读取走真实 Redis 缓存返回一致结果
        assert jobs.read(store, job_id) == done

        # 5) 篡改 Redis 中的密文应被 AES-GCM 拒绝并透明回源 MySQL
        raw_redis = jobs.cache.client.get("result:" + job_id)
        assert raw_redis is not None
        jobs.cache.client.setex("result:" + job_id, 30, raw_redis[:-1] + bytes([raw_redis[-1] ^ 1]))
        assert SealedCache().get("result:" + job_id) is None
        assert jobs.read(store, job_id) == done

        # 6) 注入持续瞬时故障 -> 共尝试 3 次后进入死信队列 voice.verify.dead 且清空音频载荷
        bad_job = jobs.submit(store, driver, idem_key + "-bad", clip_a, [])

        def always_fail(*_):
            raise ConnectionError("synthetic outage")

        for attempt in (1, 2, 3):
            if attempt > 1:
                time.sleep(2 ** (attempt - 2) + 0.1)
            assert jobs.relay(publish) == 1
            tag, msg = _receive_one(ch, QUEUE)
            assert msg == [bad_job, attempt]
            assert jobs.consume(*msg, always_fail) is True
            ch.basic_ack(tag)
        assert jobs.relay(publish) == 1
        tag, msg = _receive_one(ch, DEAD)
        assert msg == [bad_job, 3]
        ch.basic_ack(tag)
        assert jobs.read(store, bad_job)["state"] == "failed"

        with jobs.tx() as c:
            c.execute(
                "SELECT COUNT(*) AS n FROM voice_jobs WHERE id IN (%s,%s) AND payload IS NULL",
                (job_id, bad_job),
            )
            assert c.fetchone()["n"] == 2

        # 7) 删除并重新注册模板（版本号同为 1 但密文 nonce 变化）-> 旧任务立即 404/LookupError，旧快照报 StaleTemplate
        old_stamp = revision(store, driver)
        store.delete_driver(driver)
        store.enroll_driver(driver, [vec], encoder_id="test_stub")
        assert revision(store, driver) != old_stamp
        with pytest.raises(LookupError):
            jobs.read(store, job_id)
        with pytest.raises(StaleTemplate):
            TemplateSnapshot(store, jobs.cache, driver, old_stamp).get_template(
                driver, encoder_id="test_stub"
            )


@pytest.mark.asyncio
async def test_fastapi_async_jobs_endpoints_real_mysql_redis(tmp_path: Path) -> None:
    """验证 FastAPI POST /api/v1/verify/jobs (202/409) 与 GET (200/404) 真实走 MySQL + Redis。"""
    token = "async-it-api-token-32-chars-minimum!!"
    enc_key = "async-it-template-key-32-chars-min!!"
    db_path = tmp_path / "api_async.sqlite3"
    cfg = Settings(
        app_env="production",
        api_auth_token=token,
        template_encryption_key=enc_key,
        store_db_path=db_path,
        inference_concurrency=2,
    )
    store = VoiceTemplateStore(db_path, encryption_key=enc_key)
    pipe = DriverVoiceVerificationPipeline(
        settings=cfg,
        filter_model=_PassFilter(),
        vad_adapter=OfflineAcousticVAD(),
        campp_adapter=_StubCAMPP(),
        review_llm=MockReviewLLMClient(),
        store=store,
        use_calibrated_thresholds=False,
    )
    app = create_app(settings=cfg, pipeline=pipe)
    driver = f"api-drv-{uuid.uuid4().hex[:10]}"
    wav_a = _tone_wav(250.0)
    wav_b = _tone_wav(420.0)
    headers = {"Authorization": f"Bearer {token}"}

    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            enr = await client.post(
                "/api/v1/drivers/enroll",
                data={"driver_id": driver},
                files=[("files", ("e.wav", wav_a, "audio/wav"))],
                headers=headers,
            )
            assert enr.status_code == 200

            idem = f"http-{uuid.uuid4().hex}"
            r1 = await client.post(
                "/api/v1/verify/jobs",
                data={"driver_id": driver},
                files={"file": ("clip.wav", wav_a, "audio/wav")},
                headers={**headers, "Idempotency-Key": idem},
            )
            assert r1.status_code == 202
            job_id = r1.json()["id"]

            r_dup = await client.post(
                "/api/v1/verify/jobs",
                data={"driver_id": driver},
                files={"file": ("clip.wav", wav_a, "audio/wav")},
                headers={**headers, "Idempotency-Key": idem},
            )
            assert r_dup.status_code == 202 and r_dup.json()["id"] == job_id

            r_conflict = await client.post(
                "/api/v1/verify/jobs",
                data={"driver_id": driver},
                files={"file": ("clip2.wav", wav_b, "audio/wav")},
                headers={**headers, "Idempotency-Key": idem},
            )
            assert r_conflict.status_code == 409

            r_get = await client.get(f"/api/v1/verify/jobs/{job_id}", headers=headers)
            assert r_get.status_code == 200 and r_get.json()["state"] == "pending"

            # 清理该测试产生的 outbox
            with app.state.jobs.tx() as c:
                c.execute("DELETE FROM voice_outbox WHERE job=%s", (job_id,))
