"""Bind cache entries to an encrypted template revision, including re-enrollment."""

import hashlib
import json
import os
from contextlib import closing, suppress

import numpy as np
import redis
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM


class SealedCache:
    def __init__(self):
        raw_key = os.getenv("JOB_DATA_KEY")
        if not raw_key:
            raise ValueError("JOB_DATA_KEY must be configured for async verification")
        self.cipher = AESGCM(bytes.fromhex(raw_key))
        self.client = redis.Redis(
            host=os.getenv("JOB_REDIS_HOST", "cache"),
            port=int(os.getenv("JOB_REDIS_PORT", "6379")),
            db=int(os.getenv("JOB_REDIS_DB", "0")),
            socket_timeout=0.2,
            socket_connect_timeout=0.2,
            retry_on_error=[],
            retry=redis.retry.Retry(redis.backoff.NoBackoff(), 0),
        )

    def seal(self, key, data):
        nonce = os.urandom(12)
        return nonce + self.cipher.encrypt(nonce, data, key.encode())

    def open(self, key, blob):
        return self.cipher.decrypt(blob[:12], blob[12:], key.encode())

    def get(self, key):
        try:
            value = self.client.get(key)
            if value:
                return self.open(key, value)
        except (redis.RedisError, InvalidTag, ValueError):
            return None
        return None

    def put(self, key, data, ttl):
        with suppress(redis.RedisError):
            self.client.setex(key, ttl, self.seal(key, data))


def revision(store, driver):
    # A delete followed by re-enrollment can reuse version 1. The encrypted
    # record includes a fresh nonce, so the old cache key cannot be reused.
    with closing(store._connect()) as db:
        row = db.execute(
            "SELECT version,encoder_id,sample_count,embedding_json FROM driver_templates WHERE driver_id=?",
            (driver,),
        ).fetchone()
    if row is None:
        return None
    return hashlib.sha256(json.dumps([driver, *row]).encode()).hexdigest()


class TemplateSnapshot:
    """Resolve one immutable template for a single recording, without ticket side effects."""

    def __init__(self, store, cache, driver, expected):
        self.store, self.cache, self.driver, self.expected = store, cache, driver, expected

    def get_template(self, driver_id, *, encoder_id):
        if driver_id != self.driver or revision(self.store, driver_id) != self.expected:
            raise StaleTemplate
        key = f"template:{self.expected}:{encoder_id}"
        data = self.cache.get(key)
        if data:
            return np.frombuffer(data[8:], dtype="<f4"), int.from_bytes(data[:8], "big")
        value = self.store.get_template(driver_id, encoder_id=encoder_id)
        if value is None or revision(self.store, driver_id) != self.expected:
            raise StaleTemplate
        vector, version = value
        self.cache.put(key, version.to_bytes(8, "big") + vector.astype("<f4").tobytes(), 120)
        return value


class StaleTemplate(Exception):
    """A queued task cannot silently switch to another driver's template."""
