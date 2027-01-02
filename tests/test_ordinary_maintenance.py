"""Ordinary configuration, window partitioning and worker lifecycle regressions."""

import asyncio
import json
from concurrent.futures import Future
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from driver_voice_verify.api.app import _TripLocks, create_app
from driver_voice_verify.audio.intervals import verification_windows
from driver_voice_verify.config import Settings
from driver_voice_verify.data.dataset import LogMelFilterDataset
from driver_voice_verify.jobs import runner
from driver_voice_verify.jobs.cache import SealedCache
from driver_voice_verify.jobs.store import InvalidJobRecord, Jobs, _decode_record
from driver_voice_verify.schemas import SpeechInterval


def test_blank_filter_threshold_retains_training_summary_default(tmp_path, monkeypatch):
    path = tmp_path / "tiny_audio_cnn.pt"
    path.with_name("train_summary.json").write_text(
        json.dumps({"tiny_audio_cnn": {"val_tuned_filter_threshold": 0.42}}), encoding="utf-8"
    )
    monkeypatch.setenv("FILTER_THRESHOLD", "")
    assert Settings(_env_file=None, filter_checkpoint_path=path).filter_threshold == 0.42
    monkeypatch.setenv("FILTER_THRESHOLD", "0.65")
    assert Settings(_env_file=None, filter_checkpoint_path=path).filter_threshold == 0.65


def test_review_endpoint_canonical_config(monkeypatch):
    monkeypatch.setenv("REVIEW_LLM_BASE_URL", "https://example.invalid/v1")
    assert Settings(_env_file=None).review_llm_base_url == "https://example.invalid/v1"


def test_fixed_width_nonoverlapping_windows():
    speech = [SpeechInterval(start_sec=0, end_sec=3.1)]
    windows = list(
        verification_windows(
            speech, [], samples=49600, sample_rate=16000, min_seconds=3.0, max_seconds=3.0
        )
    )
    assert windows == [(0, 48000)]


@pytest.mark.parametrize("shape", [(2, 0), (2, 64, 0)])
def test_empty_feature_dimension_is_invalid(shape):
    with pytest.raises(ValueError, match="empty feature dimension"):
        LogMelFilterDataset(np.zeros(shape), np.array([0, 1]))


def test_epoch_contract_and_valid_integer():
    dataset = LogMelFilterDataset(np.zeros((2, 64, 10)), np.array([0, 1]))
    dataset.set_epoch(np.int64(2))
    assert dataset._epoch == 2
    for invalid in (True, 1.9):
        with pytest.raises(TypeError, match="epoch"):
            dataset.set_epoch(invalid)
    with pytest.raises(ValueError, match="epoch"):
        dataset.set_epoch(-1)
    assert dataset._epoch == 2


def test_missing_job_key_is_clear_configuration_error(monkeypatch):
    monkeypatch.delenv("JOB_DATA_KEY", raising=False)
    with pytest.raises(ValueError, match="JOB_DATA_KEY"):
        SealedCache()


@pytest.mark.parametrize("args", [[], ["worker-typo"]])
def test_worker_cli_validates_mode_before_constructing_jobs(monkeypatch, args):
    def unexpected():
        raise AssertionError("Jobs must not be constructed for an invalid mode")

    monkeypatch.setattr(runner, "Jobs", unexpected)
    with pytest.raises(SystemExit) as exc:
        runner.main(args)
    assert exc.value.code == 2


def test_worker_deadline_and_normal_completion():
    now = [0.0]
    future = Future()

    def tick(time_limit):
        now[0] += time_limit

    conn = SimpleNamespace(process_data_events=tick)
    assert not runner._await_inference(conn, future, timeout=2.5, clock=lambda: now[0])
    assert now[0] == 2.5

    def complete(time_limit):
        tick(time_limit)
        future.set_result(True)

    conn.process_data_events = complete
    assert runner._await_inference(conn, future, timeout=2.5, clock=lambda: now[0])
    assert future.result()


@pytest.mark.asyncio
async def test_trip_locks_keep_waiters_and_release_on_normal_completion():
    locks = _TripLocks()
    first_started, release_first = asyncio.Event(), asyncio.Event()
    order = []

    async def first():
        async with locks.hold("trip-a"):
            order.append("first")
            first_started.set()
            await release_first.wait()

    async def second():
        await first_started.wait()
        async with locks.hold("trip-a"):
            order.append("second")

    owner = asyncio.create_task(first())
    waiter = asyncio.create_task(second())
    await first_started.wait()
    await asyncio.sleep(0)
    assert locks.entries["trip-a"].users == 2
    assert order == ["first"]
    release_first.set()
    await asyncio.gather(owner, waiter)
    assert order == ["first", "second"]
    assert locks.entries == {}


def test_decodes_normal_record_and_classifies_incomplete_internal_record():
    parsed, raw = _decode_record(b'["driver", "rev", []]\nrecording')
    assert parsed == ["driver", "rev", []]
    assert raw == b"recording"
    with pytest.raises(InvalidJobRecord):
        _decode_record(b'[]\nrecording')


def test_db_lock_name_is_schema_scoped():
    a, b = Jobs.__new__(Jobs), Jobs.__new__(Jobs)
    a.database, b.database = "voice_a", "voice_b"
    assert a._named_lock("job:one") != b._named_lock("job:one")
    assert a._named_lock("job:one") == a._named_lock("job:one")
    assert len(a._named_lock("job:one")) == 64


def test_relay_publishes_after_select_transaction_ends():
    rows = [{"sequence_id": 1}]
    deleted = []
    state = {"tx": False}

    class Cursor:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def execute(self, sql, args=()):
            if "SELECT *" in sql:
                state["tx"] = True
            elif "DELETE" in sql:
                state["tx"] = True
                deleted.extend(args)

        def fetchone(self):
            return {"acquired": 1}

        def fetchall(self):
            return rows

    class Connection:
        def cursor(self):
            return Cursor()

        def commit(self):
            state["tx"] = False

        def rollback(self):
            state["tx"] = False

    @contextmanager
    def connection():
        yield Connection()

    jobs = Jobs.__new__(Jobs)
    jobs.database = "voice"
    jobs.connection = connection

    def publish(row):
        assert not state["tx"]
        assert row == rows[0]

    assert jobs.relay(publish) == 1
    assert deleted == [1]
    assert not state["tx"]


@pytest.mark.asyncio
async def test_trip_lock_cancelled_waiter_does_not_release_owner():
    locks = _TripLocks()
    async with locks.hold("trip-a"):
        async def waiter():
            async with locks.hold("trip-a"):
                pytest.fail("Owner is still holding this lock")

        queued = asyncio.create_task(waiter())
        await asyncio.sleep(0)
        assert locks.entries["trip-a"].users == 2
        queued.cancel()
        with pytest.raises(asyncio.CancelledError):
            await queued
        assert locks.entries["trip-a"].users == 1
    assert locks.entries == {}


def test_homepage_reads_static_html_once(tmp_path, monkeypatch):
    cfg = Settings(_env_file=None, store_db_path=tmp_path / "voice.sqlite3")
    pipe = SimpleNamespace(
        settings=cfg,
        store=SimpleNamespace(db_path=cfg.store_db_path),
        filter_weights_loaded=True,
        vad=SimpleNamespace(mode="test"),
        campp=SimpleNamespace(mode="test", encoder_id="test"),
        review_llm=SimpleNamespace(mode="test"),
        reject_threshold=0.38,
        accept_threshold=0.62,
    )
    original = Path.read_text
    reads = []

    def capture(path, *args, **kwargs):
        if path.name == "index.html":
            reads.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", capture)
    with TestClient(create_app(settings=cfg, pipeline=pipe)) as client:
        first, second = client.get("/"), client.get("/")
        assert first.status_code == second.status_code == 200
        assert first.text == second.text
    assert len(reads) == 1


def test_internal_record_failure_is_not_retried():
    jobs = Jobs.__new__(Jobs)
    events = []
    updates = []
    jobs.enqueue = lambda *_args, **kwargs: events.append(kwargs)

    class Cursor:
        def execute(self, _sql, args):
            updates.append(args)

    jobs.finish(Cursor(), "fixture", 1, None, "InvalidJobRecord")
    assert events == [{"dead": True}]
    assert updates[0][0] == "failed"
