"""复核台轮询用的可见待办总数。工单详情、分页和状态流转始终走数据库。"""

from __future__ import annotations

import hashlib
import logging
import re
from urllib.parse import unquote, urlsplit

from driver_voice_verify.config import Settings, secret_value
from driver_voice_verify.verification.trip_review import TripReviews

logger = logging.getLogger(__name__)
COUNT_TTL_SECONDS = 10


class PendingCount:
    def __init__(self, reviews: TripReviews, settings: Settings):
        self._reviews = reviews
        self._client = None
        url = secret_value(settings.trip_redis_url)
        if not url:
            return

        # 同一个 Redis 实例上的不同工单库不能共用计数。键名不包含路径、账号或密码。
        mysql = urlsplit(secret_value(settings.trip_mysql_url))
        scope = (
            f"mysql:{mysql.hostname}:{mysql.port or 3306}{unquote(mysql.path)}"
            if mysql.hostname
            else f"sqlite:{reviews.path.resolve()}"
        )
        namespace = hashlib.sha256(scope.encode()).hexdigest()[:24]
        self._key = f"driver-voice:trip-reviews:{namespace}:pending-count:v1"
        try:
            from redis import Redis
            from redis.backoff import NoBackoff
            from redis.retry import Retry

            # from_url 的 query 能覆盖超时和重试参数，此处仅接受连接地址和库号。
            parts = urlsplit(url)
            if (
                parts.scheme not in ("redis", "rediss")
                or not parts.hostname
                or parts.port == 0
                or parts.query
                or parts.fragment
                or not re.fullmatch(r"/?[0-9]*", parts.path)
            ):
                raise ValueError
            self._client = Redis.from_url(
                url,
                socket_connect_timeout=0.15,
                socket_timeout=0.15,
                retry=Retry(NoBackoff(), 0),
            )
        except (ImportError, ValueError):
            logger.warning("待办计数缓存配置不可用，直接查库。")

    def _load(self) -> int:
        # 沿用分页接口的可见性校验，损坏或状态不一致的记录不计入待办。
        return self._reviews.pending(1)[1]

    def get(self) -> int:
        if self._client is None:
            return self._load()

        from redis.exceptions import RedisError, WatchError

        total = None
        try:
            raw = self._client.get(self._key)
            if raw and len(raw) <= 19 and raw.isdigit():
                return int(raw)
            with self._client.pipeline() as tx:
                tx.watch(self._key)
                total = self._load()
                tx.multi()
                tx.set(self._key, total, ex=COUNT_TTL_SECONDS)
                tx.execute()
        except WatchError:
            # 读库期间发生写入或另一请求已回填，放弃本次缓存写入。
            pass
        except RedisError:
            logger.warning("待办计数缓存读写失败，返回数据库计数。")
        return total if total is not None else self._load()

    def invalidate(self) -> None:
        if self._client is None:
            return

        from redis.exceptions import RedisError

        try:
            # DEL 空键无法触发 WATCH；短暂空值也能阻止并发慢查询回填旧总数。
            self._client.set(self._key, b"", ex=1)
        except RedisError:
            logger.warning("待办计数缓存失效操作失败，等待短期过期。")

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
