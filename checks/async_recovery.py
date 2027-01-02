"""Exercise a dedicated compose.async.yml stack with its relay and workers paused.

Use only on an idle, isolated test stack: this test consumes messages from its queues.
"""

import json
import os
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from pathlib import Path

import httpx
import pika

from driver_voice_verify.jobs.runner import DEAD, QUEUE, channel, connect, model
from driver_voice_verify.jobs.store import Jobs


class LostProcess(BaseException):
    """Exit the handler before its transaction or message acknowledgment."""


def test_recovery():
    client = httpx.Client(
        base_url="http://api:8090/api/v1/",
        headers={"Authorization": "Bearer " + os.environ["API_AUTH_TOKEN"]},
        timeout=20,
        trust_env=False,
    )
    driver = "test-" + uuid.uuid4().hex
    root = Path("/clips")
    enroll = (root / "SEG-04974.wav").read_bytes()
    clip = (root / "SEG-04975.wav").read_bytes()
    fields = {"driver_id": driver}

    def register():
        client.post(
            "drivers/enroll", data=fields, files={"files": ("enroll.wav", enroll)}
        ).raise_for_status()

    def create(key, audio=clip):
        return client.post(
            "verify/jobs",
            data=fields,
            files={"file": ("sample.wav", audio)},
            headers={"Idempotency-Key": key},
        )

    def fetch(job):
        return client.get("verify/jobs/" + job)

    def publish(row):
        ch.basic_publish(
            exchange="",
            routing_key=DEAD if row["dead"] else QUEUE,
            body=json.dumps([row["job"], row["attempt"]]).encode(),
            properties=pika.BasicProperties(delivery_mode=2),
            mandatory=True,
        )

    def receive(q=QUEUE):
        for _ in range(60):
            info, _, body = ch.basic_get(queue=q)
            if info:
                return info.delivery_tag, json.loads(body)
            time.sleep(0.05)
        raise AssertionError("No delivery for " + q)

    jobs = Jobs()
    infer = model(jobs)
    register()
    with closing(connect()) as conn:
        ch = channel(conn)
        ch.confirm_delivery()
        for name in [QUEUE, DEAD]:
            stats = ch.queue_declare(queue=name, passive=True).method
            assert stats.consumer_count == 0 and stats.message_count == 0, (
                "Use an empty isolated stack"
            )
        with ThreadPoolExecutor(max_workers=8) as pool:
            responses = list(pool.map(create, [driver] * 16))
        assert all(r.status_code == 202 for r in responses)
        ids = {r.json()["id"] for r in responses}
        assert len(ids) == 1
        job = ids.pop()
        assert create(driver, enroll).status_code == 409
        assert fetch(job).json()["state"] == "pending"

        def interrupted(row):
            publish(row)
            raise LostProcess()

        with suppress(LostProcess):
            jobs.relay(interrupted)
        assert jobs.relay(publish) == 1

        # Kill the worker after it commits 'running', before it can write the result.
        def crash(*_):
            raise LostProcess()

        tag, msg = receive()
        assert msg == [job, 1]
        with suppress(LostProcess):
            jobs.consume(*msg, crash)
        ch.basic_nack(tag, requeue=True)
        # Duplicate and redelivery may arrive in either order.
        for _ in range(2):
            tag, msg = receive()
            assert msg == [job, 1] and jobs.consume(*msg, infer)
            ch.basic_ack(tag)
        time.sleep(1.1)
        assert jobs.relay(publish) == 1
        tag, msg = receive()
        assert msg == [job, 2] and jobs.consume(*msg, infer)
        first = fetch(job).json()
        assert first["state"] == "done" and first["attempt"] == 2
        assert first["result"]["campp_mode"] == "campp_onnx"
        ch.basic_nack(tag, requeue=True)
        tag, msg = receive()
        assert jobs.consume(*msg, crash)
        ch.basic_ack(tag)
        assert fetch(job).json() == first
        # An injected persistent error must reach the dedicated dead queue.
        bad = create(driver + "-error").json()["id"]

        def unavailable(*_):
            raise ConnectionError("simulated inference outage")

        for attempt in (1, 2, 3):
            if attempt > 1:
                time.sleep(2 ** (attempt - 2) + 0.1)
            assert jobs.relay(publish) == 1
            tag, msg = receive()
            assert msg == [bad, attempt] and jobs.consume(*msg, unavailable)
            ch.basic_ack(tag)
        assert jobs.relay(publish) == 1
        tag, msg = receive(DEAD)
        assert msg == [bad, 3] and fetch(bad).json()["state"] == "failed"
        ch.basic_ack(tag)
        with jobs.tx() as c:
            c.execute(
                "SELECT COUNT(*) AS n FROM voice_jobs WHERE id IN (%s,%s) AND payload IS NULL",
                (job, bad),
            )
            assert c.fetchone()["n"] == 2
        client.delete("drivers/" + driver).raise_for_status()
        register()
        assert fetch(job).status_code == 404
        client.delete("drivers/" + driver).raise_for_status()
    client.close()
    print(
        "PASS 16 submits / 1 job, 409 conflict, publish rollback, lost worker, duplicate ACK window, 3 attempts / 1 dead letter, payload cleanup, template revocation"
    )


if __name__ == "__main__":
    test_recovery()
