"""Exercise two live work-order APIs on a dedicated, idle MySQL/Redis Compose stack."""

import argparse
import asyncio
import json
import os
import uuid
from collections import Counter
from pathlib import Path

import httpx


def require(condition, label):
    if not condition:
        raise RuntimeError(label)


async def run(first, second, rounds):
    if first == second:
        raise ValueError("Use two independent API containers")
    auth = {"Authorization": "Bearer " + os.environ["API_AUTH_TOKEN"]}
    staff = {"Authorization": "Bearer " + os.environ["REVIEWER_API_TOKEN"]}
    prefix = "service-test-" + uuid.uuid4().hex[:12]
    roots = [base.rstrip("/") + "/api/v1/trip-reviews" for base in (first, second)]
    counts = Counter()
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:

        async def total(node):
            response = await client.get(roots[node] + "/queue/count", headers=staff)
            response.raise_for_status()
            return response.json()["total"]

        for base in (first, second):
            ready = await client.get(base.rstrip("/") + "/readyz")
            ready.raise_for_status()
        before = await total(0)
        require(await total(1) == before, "Different initial queues")
        denied = await client.get(roots[1] + "/queue/count", headers=auth)
        require(denied.status_code == 403, "Expected reviewer-only count")

        for n in range(rounds):
            trip = f"{prefix}-{n}"
            form = dict(
                trip_id=trip,
                driver_id="test-driver",
                trigger="passenger_report",
                risk_ref=trip + "-risk",
            )
            opened = await asyncio.gather(
                *(client.post(roots[i % 2], headers=auth, data=form) for i in range(16))
            )
            require(
                all(
                    x.status_code == 201
                    and x.json()["version"] == 1
                    and x.json()["trip_id"] == trip
                    for x in opened
                ),
                "Identical creates did not converge",
            )
            require(await total(1) == before + 1, "Inconsistent queue after create")
            repeated = await client.post(
                roots[0], headers=auth, data={**form, "risk_ref": trip + "-changed"}
            )
            require(
                repeated.status_code == 409, "Changed payload was accepted as an identical retry"
            )
            counts["create_responses"] += len(opened)
            counts["different_payload_conflicts"] += 1

            actions = await asyncio.gather(
                *(
                    client.post(
                        roots[i % 2] + "/" + trip + "/actions",
                        headers=staff,
                        json={
                            "version": 1,
                            "action": "request_recheck",
                            "evidence_type": "recheck_request",
                            "evidence_ref": f"{trip}-ask-{i}",
                        },
                    )
                    for i in range(8)
                )
            )
            histogram = Counter(r.status_code for r in actions)
            require(histogram == {200: 1, 409: 7}, f"Invalid concurrent writes: {histogram}")
            counts["winning_actions"] += histogram[200]
            counts["stale_conflicts"] += histogram[409]
            require(await total(0) == before + 1, "Recheck should remain visible")
            finish = await client.post(
                roots[1] + "/" + trip + "/actions",
                headers=staff,
                json={
                    "version": 2,
                    "action": "verify",
                    "evidence_type": "identity_recheck",
                    "evidence_ref": trip + "-checked",
                },
            )
            finish.raise_for_status()
            details = await client.get(roots[0] + "/" + trip, headers=staff)
            details.raise_for_status()
            state = details.json()
            require(
                state["state"] == "verified"
                and state["version"] == 3
                and len(state["history"]) == 2,
                "Inconsistent history after close",
            )
            require(
                await total(0) == before and await total(1) == before, "Stale badge after close"
            )
            counts["closed_cases"] += 1

    return {
        "test": "two live API processes, shared work-order store, no audio",
        "rounds": rounds,
        "parallel_creates": 16,
        "parallel_actions": 8,
        "counts": dict(counts),
        "reviewer_only_count": True,
        "queue_returned_to_start": True,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first", default="http://voice-verify-api:8090")
    parser.add_argument("--second", default="http://workorder-secondary:8090")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.rounds <= 0:
        parser.error("Expected positive --rounds")
    result = asyncio.run(run(args.first, args.second, args.rounds))
    report = json.dumps(result, indent=2) + "\n"
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            handle.write(report)
    print(report)
