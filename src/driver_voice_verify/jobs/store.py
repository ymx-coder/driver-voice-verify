"""Short InnoDB transactions for submit, claim, finish and outbox handoff."""

import hashlib
import json
import os
import time
import uuid
from contextlib import contextmanager
from queue import Empty, Full, LifoQueue

import pymysql
from pymysql.cursors import DictCursor

from .cache import SealedCache, revision

MAX_ATTEMPTS = 3
DDL = (
    """CREATE TABLE IF NOT EXISTS voice_jobs (
 id CHAR(32) PRIMARY KEY, request_key CHAR(64) UNIQUE NOT NULL, digest CHAR(64) NOT NULL,
 driver VARCHAR(64) NOT NULL, revision CHAR(64) NOT NULL,
 state ENUM('pending','running','retry','done','failed') NOT NULL,
 attempt INT NOT NULL DEFAULT 0, payload LONGBLOB, result LONGBLOB, reason VARCHAR(50),
 created TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP(6),
 updated TIMESTAMP(6) DEFAULT CURRENT_TIMESTAMP(6) ON UPDATE CURRENT_TIMESTAMP(6),
 INDEX terminal_age(state,updated)
) ENGINE=InnoDB""",
    """CREATE TABLE IF NOT EXISTS voice_outbox (
 sequence_id BIGINT AUTO_INCREMENT PRIMARY KEY, job CHAR(32) NOT NULL,
 attempt INT NOT NULL, dead BOOLEAN NOT NULL DEFAULT FALSE,
 due TIMESTAMP(6) NOT NULL DEFAULT CURRENT_TIMESTAMP(6),
 INDEX ready(due, sequence_id), UNIQUE(job,attempt,dead)
) ENGINE=InnoDB""",
)


class Conflict(Exception):
    """Idempotency key reused for different input."""


class InvalidJobRecord(Exception):
    """Stored job metadata does not satisfy the internal record contract."""


def _decode_record(data: bytes):
    try:
        meta, raw = data.split(b"\n", 1)
        parsed = json.loads(meta)
    except (ValueError, TypeError) as exc:
        raise InvalidJobRecord from exc
    if (
        not isinstance(parsed, list)
        or len(parsed) != 3
        or not isinstance(parsed[0], str)
        or not isinstance(parsed[1], str)
        or not isinstance(parsed[2], list)
    ):
        raise InvalidJobRecord
    return parsed, raw


class Jobs:
    def __init__(self):
        self.cache = SealedCache()
        self.database = os.getenv("JOB_DB_NAME", "voice")
        self.pool = LifoQueue(maxsize=8)
        with self.tx() as c:
            for stmt in DDL:
                c.execute(stmt)

    @contextmanager
    def connection(self):
        try:
            db, last_used = self.pool.get_nowait()
            # A restarted server invalidates an idle session. Reconnect only
            # before the first statement, never inside a transaction.
            if time.monotonic() - last_used > 2.0:
                db.ping(reconnect=True)
        except Empty:
            db = pymysql.connect(
                host=os.environ["JOB_DB_HOST"],
                port=int(os.getenv("JOB_DB_PORT", "3306")),
                user=os.getenv("JOB_DB_USER", "voice"),
                password=os.environ["JOB_DB_PASSWORD"],
                database=self.database,
                cursorclass=DictCursor,
                connect_timeout=5,
                read_timeout=30,
                write_timeout=30,
                autocommit=False,
            )
        try:
            yield db
        except BaseException:
            # Closing a failed session rolls back uncommitted writes and
            # releases any named lock. Never pool an ambiguous transaction.
            db.close()
            raise
        else:
            try:
                self.pool.put_nowait((db, time.monotonic()))
            except Full:
                db.close()

    @contextmanager
    def tx(self):
        with self.connection() as db, db.cursor() as c:
            yield c
            db.commit()

    def submit(self, store, driver, request_key, raw, overlaps):
        stamp = revision(store, driver)
        if not stamp:
            raise LookupError
        meta = json.dumps([driver, stamp, overlaps], sort_keys=True).encode()
        digest = hashlib.sha256(meta)
        digest.update(raw)
        key = hashlib.sha256(request_key.encode()).hexdigest()
        job = uuid.uuid4().hex
        sealed = self.cache.seal("input:" + job, meta + b"\n" + raw)
        with self.tx() as c:
            c.execute(
                """INSERT INTO voice_jobs(id,request_key,digest,driver,revision,state,payload)
            VALUES(%s,%s,%s,%s,%s,'pending',%s) ON DUPLICATE KEY UPDATE id=id""",
                (job, key, digest.hexdigest(), driver, stamp, sealed),
            )
            c.execute("SELECT id,digest FROM voice_jobs WHERE request_key=%s", (key,))
            row = c.fetchone()
            if row["digest"] != digest.hexdigest():
                raise Conflict
            if row["id"] == job:
                self.enqueue(c, job, 1)
            return row["id"]

    @staticmethod
    def enqueue(c, job, attempt, *, dead=False, delay=0):
        c.execute(
            """INSERT INTO voice_outbox(job,attempt,dead,due)
         VALUES(%s,%s,%s,TIMESTAMPADD(SECOND,%s,NOW(6)))""",
            (job, attempt, dead, delay),
        )

    def _named_lock(self, scope: str) -> str:
        # MySQL named locks are server-wide, not schema-local.
        return hashlib.sha256(f"{self.database}:voice:{scope}".encode()).hexdigest()

    def relay(self, publish):
        # A session lock serializes relay batches, but no InnoDB transaction
        # remains open during a broker call. Confirm before deleting; a crash
        # before deletion may repeat a delivery, never lose it.
        name = self._named_lock("outbox")
        with self.connection() as db, db.cursor() as c:
            c.execute("SELECT GET_LOCK(%s,0) AS acquired", (name,))
            if c.fetchone()["acquired"] != 1:
                db.rollback()
                return 0
            try:
                c.execute("""SELECT * FROM voice_outbox WHERE due<=NOW(6)
                ORDER BY due,sequence_id LIMIT 32""")
                rows = c.fetchall()
                db.commit()
                for row in rows:
                    publish(row)
                if rows:
                    placeholders = ",".join(["%s"] * len(rows))
                    c.execute(
                        f"DELETE FROM voice_outbox WHERE sequence_id IN ({placeholders})",
                        [row["sequence_id"] for row in rows],
                    )
                    db.commit()
            finally:
                try:
                    c.execute("SELECT RELEASE_LOCK(%s)", (name,))
                    db.rollback()
                except Exception:
                    pass
        return len(rows)

    def purge(self):
        # Purge only terminal history. Pending deliveries and failed attempts
        # awaiting re-publication must survive relay outages.
        with self.tx() as c:
            c.execute("""DELETE FROM voice_jobs WHERE state IN ('done','failed')
                AND updated < NOW() - INTERVAL 1 DAY
                AND NOT EXISTS (SELECT 1 FROM voice_outbox WHERE job=voice_jobs.id)
                LIMIT 1000""")

    def read(self, store, job):
        key = "result:" + job
        cached = self.cache.get(key)
        if cached:
            row = json.loads(cached)
        else:
            with self.tx() as c:
                c.execute(
                    "SELECT id,state,attempt,driver,revision,result,reason FROM voice_jobs WHERE id=%s",
                    (job,),
                )
                row = c.fetchone()
            if not row:
                raise LookupError
            if row["state"] == "done":
                row["result"] = json.loads(self.cache.open(key, row["result"]))
                self.cache.put(key, json.dumps(row).encode(), 30)
        if row["revision"] != revision(store, row["driver"]):
            raise LookupError
        return {k: row[k] for k in ("id", "state", "attempt", "reason", "result")}

    def consume(self, job, attempt, infer):
        # A session lock has no lease to expire during long inference. It
        # vanishes on disconnect. No InnoDB row lock spans model execution.
        with self.connection() as db, db.cursor() as c:
            lock_name = self._named_lock("job:" + job)
            c.execute("SELECT GET_LOCK(%s,0) AS acquired", (lock_name,))
            if c.fetchone()["acquired"] != 1:
                db.rollback()
                return False
            c.execute("SELECT state,attempt,payload FROM voice_jobs WHERE id=%s FOR UPDATE", (job,))
            row = c.fetchone()
            write_through_payload: bytes | None = None
            if (
                row
                and row["state"] not in ("done", "failed")
                and attempt == row["attempt"] + (row["state"] != "running")
            ):
                if row["state"] == "running":
                    # Previous worker died before persisting an outcome. Charge
                    # that attempt, even for repeat process crashes.
                    self.finish(c, job, attempt, None, "worker_lost")
                else:
                    c.execute(
                        "UPDATE voice_jobs SET state='running',attempt=%s WHERE id=%s",
                        (attempt, job),
                    )
                    db.commit()
                    try:
                        parsed_meta, raw = _decode_record(self.cache.open("input:" + job, row["payload"]))
                        data = infer(*parsed_meta, raw)
                        result = self.cache.seal("result:" + job, data)
                    except Exception as err:
                        self.finish(c, job, attempt, None, type(err).__name__[:50])
                    else:
                        self.finish(c, job, attempt, result, None)
                        write_through_payload = json.dumps(
                            {
                                "id": job,
                                "state": "done",
                                "attempt": attempt,
                                "driver": parsed_meta[0],
                                "revision": parsed_meta[1],
                                "result": json.loads(data),
                                "reason": None,
                            }
                        ).encode()
            db.commit()
            if write_through_payload is not None:
                self.cache.put("result:" + job, write_through_payload, 30)
            c.execute("SELECT RELEASE_LOCK(%s)", (lock_name,))
        return True

    def finish(self, c, job, attempt, result, reason):
        if result is not None:
            state = "done"
        elif attempt < MAX_ATTEMPTS and reason not in {
            "StaleTemplate",
            "AudioValidationError",
            "InvalidTag",
            "InvalidJobRecord",
        }:
            state = "retry"
            self.enqueue(c, job, attempt + 1, delay=2 ** (attempt - 1))
        else:
            state = "failed"
            self.enqueue(c, job, attempt, dead=True)
        c.execute(
            """UPDATE voice_jobs SET state=%s,result=%s,reason=%s,
            payload=IF(%s='retry',payload,NULL) WHERE id=%s""",
            (state, result, reason, state, job),
        )
