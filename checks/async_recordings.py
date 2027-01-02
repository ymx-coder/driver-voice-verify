"""Time the complete HTTP path on the first 100 test clips, with two warm-ups per worker."""

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import time
import uuid
from pathlib import Path

import httpx


async def measure(root, base, size, runs):
    files = [(root / f"SEG-{i:05}.wav").read_bytes() for i in range(4974, 5075)]
    headers = {"Authorization": "Bearer " + os.environ["API_AUTH_TOKEN"]}
    async with httpx.AsyncClient(
        base_url=base + "/api/v1/", headers=headers, timeout=60, trust_env=False
    ) as client:
        driver = "performance-" + uuid.uuid4().hex
        fields = {"driver_id": driver}
        r = await client.post(
            "drivers/enroll", data=fields, files={"files": ("enroll.wav", files[0])}
        )
        r.raise_for_status()

        async def send(audio):
            req = await client.post(
                "verify/jobs",
                headers={"Idempotency-Key": uuid.uuid4().hex},
                data=fields,
                files={"file": ("clip.wav", audio)},
            )
            req.raise_for_status()
            return req.json()["id"]

        async def complete(job):
            for _ in range(3000):
                response = await client.get("verify/jobs/" + job)
                response.raise_for_status()
                task = response.json()
                if task["state"] == "done":
                    result = task["result"]
                    assert (
                        task["attempt"] == 1
                        and result["campp_mode"] == "campp_onnx"
                        and result["vad_mode"] == "silero_onnx"
                    )
                    return result
                if task["state"] == "failed":
                    raise ValueError(task["reason"])
                await asyncio.sleep(0.02)
            raise TimeoutError(job)

        async def run(batch):
            gate = asyncio.Semaphore(size)

            async def run_one(audio):
                async with gate:
                    return await complete(await send(audio))

            start = time.perf_counter()
            items = await asyncio.gather(*(run_one(audio) for audio in batch))
            dt = time.perf_counter() - start
            lat = sorted(item["total_latency_ms"] for item in items)
            return dict(
                n=len(items),
                seconds=round(dt, 4),
                recordings_per_second=round(len(items) / dt, 3),
                model_path_median_ms=statistics.median(lat),
                model_path_p95_ms=lat[int(0.95 * len(lat)) - 1],
                segments_past_filter=sum(item["passed_filter_count"] for item in items),
                decision_checksum=hashlib.sha256(
                    json.dumps([[v["decision"] for v in i["segments"]] for i in items]).encode()
                ).hexdigest(),
            )

        try:
            await run(files[1:5])
            return [await run(files[1:]) for _ in range(runs)]
        finally:
            (await client.delete("drivers/" + driver)).raise_for_status()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--base", default="http://api:8090")
    parser.add_argument("--clients", type=int, default=8)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(asyncio.run(measure(args.root, args.base, args.clients, args.runs)), indent=2))
