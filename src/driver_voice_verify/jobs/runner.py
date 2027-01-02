"""Run one outbox relay or one model worker per process."""

import argparse
import copy
import json
import logging
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pika

from .cache import StaleTemplate, TemplateSnapshot, revision
from .store import MAX_ATTEMPTS, Jobs

QUEUE = "voice.verify"
DEAD = QUEUE + ".dead"


def connect():
    params = pika.ConnectionParameters(
        host=os.environ["JOB_BROKER_HOST"],
        port=int(os.getenv("JOB_BROKER_PORT", "5672")),
        credentials=pika.PlainCredentials(
            os.getenv("JOB_BROKER_USER", "voice"),
            os.environ["JOB_BROKER_PASSWORD"],
        ),
        heartbeat=60,
        blocked_connection_timeout=30,
    )
    return pika.BlockingConnection(params)


def channel(conn):
    ch = conn.channel()
    ch.queue_declare(queue=DEAD, durable=True)
    ch.queue_declare(
        queue=QUEUE,
        durable=True,
        arguments={"x-dead-letter-exchange": "", "x-dead-letter-routing-key": DEAD},
    )
    return ch


def relay(conn, ch, jobs):
    ch.confirm_delivery()

    def publish(row):
        ch.basic_publish(
            exchange="",
            routing_key=DEAD if row["dead"] else QUEUE,
            body=json.dumps([row["job"], row["attempt"]]).encode(),
            properties=pika.BasicProperties(delivery_mode=2, message_id=row["job"]),
            mandatory=True,
        )

    idle = 0.001
    next_purge = 0.0
    while True:
        if time.monotonic() >= next_purge:
            jobs.purge()
            next_purge = time.monotonic() + 60
        if jobs.relay(publish):
            idle = 0.001
            conn.process_data_events(time_limit=0)
        else:
            conn.sleep(idle)
            idle = min(0.05, idle * 2)


def model(jobs):
    from driver_voice_verify.config import get_settings
    from driver_voice_verify.schemas import SpeechInterval
    from driver_voice_verify.verification import DriverVoiceVerificationPipeline

    pipeline = DriverVoiceVerificationPipeline(settings=get_settings())

    def infer(driver, stamp, overlaps, raw):
        # Share loaded weights, never a mutable snapshot between recordings.
        pipe = copy.copy(pipeline)
        pipe.store = TemplateSnapshot(pipeline.store, jobs.cache, driver, stamp)
        result = pipe.verify_recording_bytes(
            driver_id=driver,
            raw_bytes=raw,
            overlap_intervals=[SpeechInterval(**span) for span in overlaps],
            create_review_ticket=False,
        )
        if revision(pipeline.store, driver) != stamp:
            raise StaleTemplate
        return result.model_dump_json().encode()

    return infer


def _worker_timeout() -> float:
    seconds = float(os.getenv("JOB_WORKER_TIMEOUT_SECONDS", "300"))
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("JOB_WORKER_TIMEOUT_SECONDS must be a positive finite number")
    return seconds


def _await_inference(conn, future, *, timeout, clock=time.monotonic):
    deadline = clock() + timeout
    while not future.done():
        seconds = deadline - clock()
        if seconds <= 0:
            return False
        conn.process_data_events(time_limit=min(1, seconds))
    return True


def worker(conn, ch, jobs, infer, *, timeout):
    ch.basic_qos(prefetch_count=1)
    with ThreadPoolExecutor(max_workers=1) as pool:
        for envelope, _, body in ch.consume(QUEUE):
            try:
                job, attempt = json.loads(body)
                if (
                    not isinstance(job, str)
                    or not re.fullmatch("[a-f0-9]{32}", job)
                    or type(attempt) is not int
                    or not 1 <= attempt <= MAX_ATTEMPTS
                ):
                    raise ValueError
            except (TypeError, ValueError):
                ch.basic_reject(envelope.delivery_tag, requeue=False)
                continue
            future = pool.submit(jobs.consume, job, attempt, infer)
            # Pika's connection remains owned by this thread, including ACK.
            # Process heartbeats while CPU inference runs on the other thread.
            future.add_done_callback(lambda _: conn.add_callback_threadsafe(lambda: None))
            if not _await_inference(conn, future, timeout=timeout):
                # Python cannot interrupt a running native-model thread.
                # Exit the dedicated worker process without acknowledging this
                # delivery. The supervisor restarts it; MySQL's session lock
                # is released and the existing lost-worker recovery handles it.
                logging.error("Model worker task exceeded %.1f seconds; restarting worker", timeout)
                sys.stdout.flush()
                sys.stderr.flush()
                os._exit(1)
            if future.result():
                ch.basic_ack(envelope.delivery_tag)
            else:
                conn.sleep(0.1)
                ch.basic_nack(envelope.delivery_tag, requeue=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("relay", "worker"))
    mode = parser.parse_args(argv).mode
    timeout = _worker_timeout() if mode == "worker" else None
    jobs = Jobs()
    infer = model(jobs) if mode == "worker" else None
    while True:
        try:
            with closing(connect()) as conn:
                ch = channel(conn)
                if mode == "relay":
                    relay(conn, ch, jobs)
                else:
                    worker(conn, ch, jobs, infer, timeout=timeout)
        except Exception as exc:
            logging.warning("Reopening %s after %s", mode, type(exc).__name__)
            time.sleep(1)


if __name__ == "__main__":
    main()
