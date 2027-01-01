"""Local synthetic no-audio work-order performance and concurrency check."""

import argparse
import asyncio
import collections
import json
import math
import secrets
import sqlite3
import tempfile
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import httpx

from driver_voice_verify.api.app import create_app
from driver_voice_verify.config import Settings


def p95(values):
    return round(sorted(values)[math.ceil(len(values) * 0.95) - 1], 3)


async def run_batch(concurrency, count, path):
    api_token = secrets.token_urlsafe(32)
    reviewer_token = secrets.token_urlsafe(32)
    cfg = Settings(
        _env_file=None,
        api_auth_token=api_token,
        reviewer_api_token=reviewer_token,
        reviewer_id="bench-reviewer",
        store_db_path=path,
    )
    # The no-audio path deliberately does not execute inference. Only pipeline metadata is injected.
    pipe = SimpleNamespace(
        settings=cfg,
        store=SimpleNamespace(db_path=path),
        filter_weights_loaded=False,
        vad=SimpleNamespace(mode="not_exercised"),
        campp=SimpleNamespace(mode="not_exercised", encoder_id="no_audio_benchmark"),
        review_llm=SimpleNamespace(mode="not_exercised"),
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    app = create_app(pipeline=pipe)
    root = "/api/v1/trip-reviews"
    submit = {"Authorization": f"Bearer {api_token}"}
    reviewer = {"Authorization": f"Bearer {reviewer_token}"}
    run_id = uuid.uuid4().hex[:10]
    transport = httpx.ASGITransport(app=app)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=transport, base_url="http://local.test") as c,
    ):
        sem = asyncio.Semaphore(concurrency)

        async def create(i):
            async with sem:
                fields = dict(
                    trip_id=f"{run_id}-{i}",
                    driver_id="demo-driver",
                    trigger="passenger_report",
                    risk_ref=f"{run_id}-risk-{i}",
                )
                t = time.perf_counter()
                response = await c.post(root, headers=submit, data=fields)
                elapsed = (time.perf_counter() - t) * 1000
                assert response.status_code == 201, response.status_code
                body = response.json()
                assert body["state"] == "pending" and body["signal"] == "no_audio"
                return elapsed

        t0 = time.perf_counter()
        times = await asyncio.gather(*(create(i) for i in range(count)))
        elapsed = time.perf_counter() - t0
        fixed = dict(
            trip_id=f"{run_id}-retry",
            driver_id="demo-driver",
            trigger="passenger_report",
            risk_ref=f"{run_id}-risk-retry",
        )
        retry = await asyncio.gather(*(c.post(root, headers=submit, data=fixed) for _ in range(16)))
        assert all(r.status_code == 201 and r.json()["trip_id"] == fixed["trip_id"] for r in retry)
        versions = {r.json()["version"] for r in retry}
        assert versions == {1}, versions
        actions = [
            dict(
                version=1,
                action="request_recheck",
                evidence_type="recheck_request",
                evidence_ref=f"{run_id}-review-{i}",
            )
            for i in range(8)
        ]
        replies = await asyncio.gather(
            *(
                c.post(root + "/" + fixed["trip_id"] + "/actions", headers=reviewer, json=a)
                for a in actions
            )
        )
        outcomes = collections.Counter(r.status_code for r in replies)
        assert outcomes == {200: 1, 409: 7}, outcomes
        detail = await c.get(root + "/" + fixed["trip_id"], headers=reviewer)
        assert (
            detail.status_code == 200
            and detail.json()["version"] == 2
            and len(detail.json()["history"]) == 1
        )
        seen = []
        for offset in range(0, count + 1, 50):
            queue = await c.get(root, headers=reviewer, params={"limit": 50, "offset": offset})
            assert queue.status_code == 200
            assert int(queue.headers["X-Total-Count"]) == count + 1
            items = queue.json()
            assert len(items) == min(50, count + 1 - offset)
            assert queue.headers["X-Has-More"] == str(offset + len(items) < count + 1).lower()
            seen.extend(item["trip_id"] for item in items)
        expected = {f"{run_id}-{i}" for i in range(count)} | {fixed["trip_id"]}
        assert len(seen) == len(expected) and set(seen) == expected
    # Reopen the actual database after application shutdown and verify durable row counts.
    db = sqlite3.connect(path)
    try:
        assert db.execute("SELECT COUNT(*) FROM trip_reviews").fetchone()[0] == count + 1
        assert db.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        db.close()
    return dict(
        concurrency=concurrency,
        unique_requests=count,
        success=count,
        throughput_per_second=round(count / elapsed, 2),
        p95_ms=p95(times),
        mean_ms=round(sum(times) / len(times), 3),
        identical_retries_success=len(retry),
        same_version_outcomes=dict(outcomes),
        persisted_visible_rows=count + 1,
        pagination_unique_rows=len(seen),
        reopened_database_verified=True,
    )


async def main(args):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for concurrency in (1, 8, 32):
            for repeat in range(1, 4):
                r = await run_batch(
                    concurrency, args.count, Path(tmp) / f"{concurrency}-{repeat}.sqlite3"
                )
                r["repeat"] = repeat
                rows.append(r)
                print(json.dumps(r), flush=True)
    report = dict(
        executed_utc=datetime.now(UTC).isoformat(),
        source_revision=args.source_revision,
        scope="FastAPI ASGI in-process, actual route and SQLite WAL writes; synthetic no-audio work orders; no network or model inference",
        runs=rows,
    )
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--source-revision", required=True)
    p.add_argument("--count", default=120, type=int)
    args = p.parse_args()
    if not 1 <= args.count <= 200:
        p.error("--count must be from 1 to 200")
    asyncio.run(main(args))
