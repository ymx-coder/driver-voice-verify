"""InnoDB 只保存行程复核单及四类凭据。声纹模板仍在本机 SQLite。

有音频时在原模板库持有 BEGIN IMMEDIATE 锁，复查版本后再提交 MySQL。
此处不写模板，未引入跨库提交。多个服务实例核对模板时须共用同一模板库。
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pymysql
from pymysql.cursors import Cursor, SSCursor

from driver_voice_verify.verification.trip_review import ReviewAction, ReviewConflict, TripReviews


def _mysql_options(url: str) -> dict:
    try:
        parts = urlsplit(url)
        database = unquote(parts.path.removeprefix("/"))
        if (
            parts.scheme not in {"mysql", "mysql+pymysql"}
            or not parts.hostname
            or not parts.username
            or not parts.password
            or parts.port == 0
            or not database
            or "/" in database
            or parts.query
            or parts.fragment
        ):
            raise ValueError
        return {
            "host": parts.hostname,
            "port": parts.port or 3306,
            "user": unquote(parts.username),
            "password": unquote(parts.password),
            "database": database,
        }
    except ValueError:
        raise ValueError("TRIP_MYSQL_URL 格式应为 mysql://用户:口令@主机:端口/库名") from None


class MySQLTripReviews(TripReviews):
    """每个操作独立连接，在同一事务中更新工单、历史与凭据登记。"""

    def __init__(self, path: Path, mysql_url: str):
        self.path = Path(path)
        if self.path.is_symlink():
            raise ValueError(f"数据库路径不得为符号链接: {self.path}")
        self._options = _mysql_options(mysql_url)
        with self._transaction() as cur:
            # 对齐 SQLite 的大小写敏感比较。使用文本保留与原仓储相同的损坏行检测。
            cur.execute(
                """CREATE TABLE IF NOT EXISTS trip_reviews (
                       trip_id VARCHAR(80) PRIMARY KEY,
                       driver_id VARCHAR(80) NOT NULL,
                       state VARCHAR(32) NOT NULL,
                       details LONGTEXT NOT NULL,
                       created_at VARCHAR(40) NOT NULL,
                       INDEX review_queue (state, created_at, trip_id)
                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin"""
            )
            cur.execute(
                """CREATE TABLE IF NOT EXISTS trip_review_refs (
                       ref_value VARCHAR(80) PRIMARY KEY,
                       ref_kind VARCHAR(32) NOT NULL,
                       trip_id VARCHAR(80) NOT NULL,
                       created_at VARCHAR(40) NOT NULL,
                       FOREIGN KEY (trip_id) REFERENCES trip_reviews (trip_id)
                   ) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_bin"""
            )

    @contextmanager
    def _transaction(self, *, stream: bool = False) -> Iterator[Cursor]:
        with closing(
            pymysql.connect(
                **self._options,
                charset="utf8mb4",
                autocommit=False,
                connect_timeout=5,
                read_timeout=15,
                write_timeout=15,
            )
        ) as db:
            try:
                with db.cursor(SSCursor if stream else Cursor) as cur:
                    yield cur
                db.commit()
            except BaseException:
                db.rollback()
                raise

    def exists(self, trip_id: str) -> bool:
        with self._transaction() as cur:
            cur.execute("SELECT 1 FROM trip_reviews WHERE trip_id=%s", (trip_id,))
            return cur.fetchone() is not None

    def get(self, trip_id: str) -> dict:
        with self._transaction() as cur:
            cur.execute("SELECT state, details FROM trip_reviews WHERE trip_id=%s", (trip_id,))
            return self._checked_case(cur.fetchone(), trip_id)

    def pending(self, limit: int, offset: int = 0) -> tuple[list[dict], int]:
        # 同一快照中流式过滤损坏行，按可见记录计算 offset 和总数。
        with self._transaction(stream=True) as cur:
            cur.execute(
                """SELECT trip_id, state, details FROM trip_reviews
                   WHERE state IN ('pending','awaiting_recheck') ORDER BY created_at, trip_id"""
            )
            return self._pending_page(cur, limit, offset)

    @staticmethod
    def _register_refs(cur: Cursor, trip_id: str, now: str, **refs: str | None) -> None:
        # 按凭据号顺序申请唯一键，避免两个事务以相反顺序占用同一对凭据。
        rows = sorted((value, kind, trip_id, now) for kind, value in refs.items() if value)
        try:
            cur.executemany(
                """INSERT INTO trip_review_refs (ref_value, ref_kind, trip_id, created_at)
                   VALUES (%s, %s, %s, %s)""",
                rows,
            )
        except pymysql.IntegrityError as exc:
            if exc.args[0] != 1062:
                raise
            raise ReviewConflict("凭据号已被其他行程使用，禁止跨行程复用") from exc

    @contextmanager
    def _template_guard(self, case: dict) -> Iterator[None]:
        if case["signal"] == "no_audio":
            yield
            return
        if not self.path.is_file() or self.path.is_symlink():
            raise ReviewConflict("模板库不可用，无法核对核验结果的模板版本。")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._check_template(db, case)
            yield

    def _insert_case(self, case: dict) -> dict:
        trip_id = case["trip_id"]
        with self._template_guard(case), self._transaction() as cur:
            # 多进程均通过 API 的 exists 检查时，主键仲裁并锁住原单。
            cur.execute(
                """INSERT INTO trip_reviews (trip_id, driver_id, state, details, created_at)
                   VALUES (%s, %s, %s, %s, %s) ON DUPLICATE KEY UPDATE trip_id=trip_id""",
                (trip_id, case["driver_id"], case["state"], json.dumps(case), case["created_at"]),
            )
            if cur.rowcount == 0:
                cur.execute(
                    "SELECT state, details FROM trip_reviews WHERE trip_id=%s FOR UPDATE",
                    (trip_id,),
                )
                existing = self._checked_case(cur.fetchone(), trip_id)
                fields = ("driver_id", "trigger", "risk_ref", "audio_ref")
                if all(existing.get(key) == case[key] for key in fields):
                    return existing
                raise ReviewConflict("行程已建单，请查询原处理记录")
            self._register_refs(
                cur,
                trip_id,
                case["created_at"],
                risk_ref=case["risk_ref"],
                audio_ref=case["audio_ref"],
            )
        return case

    def _save_action(self, trip_id: str, action: ReviewAction, actor: str, now: str) -> dict:
        with self._transaction() as cur:
            cur.execute(
                "SELECT state, details FROM trip_reviews WHERE trip_id=%s FOR UPDATE", (trip_id,)
            )
            case = self._checked_case(cur.fetchone(), trip_id)
            self._apply_action(case, action, actor, now)
            self._register_refs(
                cur,
                trip_id,
                now,
                evidence_ref=action.evidence_ref,
                referral_ref=action.referral_ref,
            )
            cur.execute(
                "UPDATE trip_reviews SET state=%s, details=%s WHERE trip_id=%s",
                (case["state"], json.dumps(case), trip_id),
            )
        return case
