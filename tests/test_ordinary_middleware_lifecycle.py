"""Opt-in ordinary worker lifecycle checks on an isolated service stack."""

import json
import os
import subprocess
import sys
import time
import uuid
from contextlib import closing, contextmanager

import pika
import pytest
from pymysql.constants import SERVER_STATUS

from driver_voice_verify.jobs.runner import QUEUE, channel, connect
from driver_voice_verify.jobs.store import Jobs

_DB_HOST = os.getenv("JOB_DB_HOST", "")
pytestmark = pytest.mark.skipif(
    os.getenv("RUN_ORDINARY_WORKER_INTEGRATION") != "1" or not _DB_HOST,
    reason="Requires a freshly isolated MySQL, Redis, RabbitMQ test stack",
)


def test_worker_deadline_recovers_an_ordinary_job(monkeypatch):
    # These services must be dedicated to this test run; no real audio or
    # model is used. Only the durable task lifecycle is exercised.
    monkeypatch.setenv("JOB_DB_HOST", _DB_HOST)
    jobs = Jobs()
    job = uuid.uuid4().hex
    meta = json.dumps(["fixture-driver", "fixture-revision", []]).encode()
    payload = jobs.cache.seal("input:" + job, meta + b"\nfixture-recording")

    with jobs.tx() as c:
        c.execute(
            """INSERT INTO voice_jobs(id,request_key,digest,driver,revision,state,payload)
            VALUES(%s,%s,%s,%s,%s,'pending',%s)""",
            (job, job.ljust(64, "0"), "a" * 64, "fixture-driver", "fixture-revision", payload),
        )
        jobs.enqueue(c, job, 1)

    def read():
        with jobs.tx() as c:
            c.execute("SELECT state,attempt,result FROM voice_jobs WHERE id=%s", (job,))
            return c.fetchone()

    original_connection = jobs.connection
    active_connection = []

    @contextmanager
    def track_connection():
        with original_connection() as db:
            active_connection.append(db)
            try:
                yield db
            finally:
                active_connection.pop()

    monkeypatch.setattr(jobs, "connection", track_connection)

    with closing(connect()) as conn:
        ch = channel(conn)
        ch.confirm_delivery()

        def publish(row):
            assert row["job"] == job
            assert len(active_connection) == 1
            # MySQL's own server-status flags show the SELECT transaction
            # was committed before broker confirmation begins.
            assert not active_connection[0].server_status & SERVER_STATUS.SERVER_STATUS_IN_TRANS
            ch.basic_publish(
                exchange="",
                routing_key=QUEUE,
                body=json.dumps([row["job"], row["attempt"]]).encode(),
                properties=pika.BasicProperties(delivery_mode=2),
                mandatory=True,
            )

        def temporary_failure(_):
            raise RuntimeError("temporary publisher failure")

        with pytest.raises(RuntimeError, match="temporary publisher failure"):
            jobs.relay(temporary_failure)
        with jobs.tx() as c:
            c.execute("SELECT COUNT(*) AS n FROM voice_outbox WHERE job=%s", (job,))
            assert c.fetchone()["n"] == 1

        assert jobs.relay(publish) == 1
        assert jobs.relay(publish) == 0
        assert read()["state"] == "pending"

        child = subprocess.run(
            [
                sys.executable,
                "-c",
                """import time
from driver_voice_verify.jobs.runner import connect, channel, worker
from driver_voice_verify.jobs.store import Jobs
def infer(*args):
    time.sleep(2.0)
    return b'{"status":"completed"}'
conn = connect()
worker(conn, channel(conn), Jobs(), infer, timeout=0.5)
""",
            ],
            check=False,
            capture_output=True,
            timeout=30,
        )
        assert child.returncode == 1, child.stderr.decode()
        assert b"restarting worker" in child.stderr
        assert read() == {"state": "running", "attempt": 1, "result": None}

        def receive(attempt):
            deadline = time.monotonic() + 10
            while time.monotonic() < deadline:
                info, _, body = ch.basic_get(queue=QUEUE)
                if info:
                    assert json.loads(body) == [job, attempt]
                    return info.delivery_tag
                conn.sleep(0.05)
            pytest.fail("Ordinary job was not delivered")

        delivery = receive(1)

        def completed(*args):
            return b'{"status":"completed"}'

        # An unacknowledged delivery is returned; the durable worker-lost
        # branch records a retry and does not execute inference again yet.
        assert jobs.consume(job, 1, completed)
        ch.basic_ack(delivery)
        assert read()["state"] == "retry"

        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if jobs.relay(publish):
                break
            conn.sleep(0.05)
        else:
            pytest.fail("Ordinary retry did not become due")

        delivery = receive(2)
        assert jobs.consume(job, 2, completed)
        ch.basic_ack(delivery)
        row = read()
        assert row["state"] == "done" and row["attempt"] == 2
        assert json.loads(jobs.cache.open("result:" + job, row["result"])) == {
            "status": "completed"
        }
        assert json.loads(jobs.cache.get("result:" + job))["state"] == "done"
        assert jobs.relay(publish) == 0

    with jobs.tx() as c:
        c.execute("DELETE FROM voice_jobs WHERE id=%s", (job,))
