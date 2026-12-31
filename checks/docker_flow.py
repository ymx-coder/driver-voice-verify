"""本机演示服务验收。使用公开测试集模拟角色，不发送真实订单或身份信息。"""

import atexit
import contextlib
import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    port = int(os.getenv("CHECK_PORT", "8090"))
    clips = Path(os.environ["VOICE_CLIP_DIR"])
    tag = uuid.uuid4().hex[:10]
    driver = "demo-" + tag
    agent = {"Authorization": "Bearer " + os.environ["API_AUTH_TOKEN"]}
    reviewer = {"Authorization": "Bearer " + os.environ["REVIEWER_API_TOKEN"]}
    manifest = json.loads((DATA / "sample_wavs_manifest.json").read_bytes())
    trip = manifest["mixed_vad_eval_trips"][0]
    rows = [json.loads(line) for line in (DATA / "segments.jsonl").read_bytes().splitlines()]
    test = [
        row
        for row in rows
        if row["split"] == "test" and row["speaker_id"] == trip["target_driver_id"]
    ]
    probe_ids = {ev["segment_id"] for ev in trip["ground_truth_intervals"]}
    probe_recordings = {row["recording_id"] for row in rows if row["segment_id"] in probe_ids}
    # 模板必须来自与探测行程不同的录音，避免同录音断言偏乐观
    template = [row for row in test if row["recording_id"] not in probe_recordings][:4]
    assert len(template) == 4, "no cross-recording template segments available"
    assert all(row["segment_id"] not in probe_ids for row in template)

    def upload(path):
        return (path.name, path.read_bytes(), "audio/wav")

    audio = {"file": upload(DATA / trip["path"])}
    report = {"checked_at": datetime.now(UTC).isoformat(), "port": port, "trip": trip["trip_id"]}
    with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=35, trust_env=False) as c:
        def _cleanup():
            with contextlib.suppress(Exception):
                c.request("DELETE", "/api/v1/drivers/" + driver, headers=agent)

        atexit.register(_cleanup)

        def call(method, path, status=200, headers=agent, **kwargs):
            res = c.request(method, path, headers=headers, **kwargs)
            assert res.status_code == status, (path, res.status_code, res.text[:180])
            return res.json()

        report["health"] = call("GET", "/healthz")
        ready = report["ready"] = call("GET", "/readyz")
        assert (
            ready["ready"]
            and ready["reviewer_auth_enabled"]
            and ready["template_encryption_enabled"]
        )
        assert ready["vad_mode"] == "silero_onnx" and ready["campp_mode"] == "campp_onnx"
        enroll = call(
            "POST",
            "/api/v1/drivers/enroll",
            data={"driver_id": driver},
            files=[("files", upload(clips / row["path"])) for row in template],
        )
        assert enroll["embedding_dim"] == 192
        report["enrollment"] = enroll
        path = "/api/v1/trip-reviews"
        payload = dict(
            trip_id="TR-" + tag,
            driver_id=driver,
            trigger="passenger_report",
            risk_ref="feedback-" + tag,
            audio_ref="clip-" + tag,
        )
        case = call("POST", path, 201, data=payload, files=audio)
        assert case["state"] == "pending" and case["signal"] == "match_present"
        assert {"ACCEPT_MATCH", "REJECT_MISMATCH", "FILTERED_NON_TARGET"} <= {
            s["decision"] for s in case["segments"]
        }
        # 同一行程重试时沿用已建的单，换了反馈编号才算冲突。
        replay = call("POST", path, 201, data=payload, files=audio)
        assert replay == case
        report["same_trip_retry"] = {"status": 201, "version": replay["version"]}
        call("POST", path, 409, data={**payload, "risk_ref": "changed-" + tag}, files=audio)
        detail = path + "/" + payload["trip_id"]
        call("GET", detail, 403)
        found = False
        offset = 0
        while not found:
            page = call("GET", f"{path}?limit=50&offset={offset}", headers=reviewer)
            found = any(r["trip_id"] == payload["trip_id"] for r in page)
            if len(page) < 50:
                break
            offset += 50
        assert found, "created trip not found in pending queue pages"

        def act(url, status=200, **kwargs):
            return call("POST", url + "/actions", status, headers=reviewer, json=kwargs)

        act(
            detail,
            409,
            version=1,
            action="verify",
            evidence_type="identity_recheck",
            evidence_ref=payload["audio_ref"],
        )
        request = act(
            detail,
            version=1,
            action="request_recheck",
            evidence_type="recheck_request",
            evidence_ref="REQ-" + tag,
        )
        assert request["state"] == "awaiting_recheck"
        receipt = dict(
            version=2,
            action="verify",
            evidence_type="identity_recheck",
            evidence_ref="RECHECK-" + tag,
        )
        closed = act(detail, **receipt)
        assert closed["state"] == "verified"
        act(detail, 409, **receipt)
        report["with_audio"] = call("GET", detail, headers=reviewer)
        assert report["with_audio"] == closed
        missing = {
            **payload,
            "trip_id": "NOAUDIO-" + tag,
            "trigger": "identity_alert",
            "risk_ref": "risk-" + tag,
        }
        missing.pop("audio_ref")
        no_audio = call("POST", path, 201, data=missing)
        assert no_audio["signal"] == "no_audio" and no_audio["state"] == "pending"
        report["without_audio"] = act(
            path + "/" + missing["trip_id"],
            version=1,
            action="refer",
            evidence_type="offline_review",
            evidence_ref="CHECK-" + tag,
            referral_ref="RISK-" + tag,
        )
        assert report["without_audio"]["state"] == "referred"
        recording = call(
            "POST", "/api/v1/verify/recording", data={"driver_id": driver}, files=audio
        )
        assert not any(seg["template_updated"] for seg in recording["segments"])
        assert recording["template_version"] == enroll["template_version"]
        report["template_version_after_review"] = recording["template_version"]
        # 整段都是多人重叠语音，保留人工复核提示，实际比对次数应为零。
        overlapped = call(
            "POST",
            path,
            201,
            data={
                **payload,
                "trip_id": "OVERLAP-" + tag,
                "risk_ref": "flag-" + tag,
                "audio_ref": "overlap-clip-" + tag,
                "overlap_intervals": '[{"start_sec":0,"end_sec":16}]',
            },
            files=audio,
        )
        assert overlapped["signal"] == "inconclusive"
        assert [s["decision"] for s in overlapped["segments"]] == ["MANUAL_REVIEW"]
        assert overlapped["excluded_overlap_count"] > 0
        assert overlapped["compared_segment_count"] == 0
        assert overlapped["filtered_broadcast_count"] == 0
        report["excluded_overlap"] = overlapped["signal"]
        report["duplicate_wrong_role_reused_evidence_stale"] = [409, 403, 409, 409]
        assert call("DELETE", "/api/v1/drivers/" + driver)["deleted"]
        report["test_template_removed"] = True
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
