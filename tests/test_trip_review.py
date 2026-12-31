"""验证争议订单复核流程独立于声纹片段的分数。"""

from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from driver_voice_verify.verification.trip_review import (
    ReviewAction,
    ReviewConflict,
    TripReviews,
    summarize,
)


def test_reviewer_identity_is_bound_to_server(tmp_path):
    from fastapi.testclient import TestClient

    from driver_voice_verify.api.app import create_app
    from driver_voice_verify.config import Settings

    cfg = Settings(
        _env_file=None,
        api_auth_token="source",
        reviewer_api_token="review",
        reviewer_id="review-team-1",
        store_db_path=tmp_path / "audit.sqlite3",
    )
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
    with TestClient(create_app(pipeline=pipe)) as c:
        ui = c.get("/")
        assert ui.status_code == 200
        assert "网约车争议行程声纹线索复核台" in ui.text
        source = {"Authorization": "Bearer source"}
        reviewer = {"Authorization": "Bearer review"}
        root = "/api/v1/trip-reviews"
        data = dict(trip_id="TR-03", driver_id="D-03", risk_ref="AL-01", trigger="identity_alert")
        assert c.post(root, headers=source, data=data).status_code == 201
        url = root + "/TR-03/actions"
        payload = dict(
            version=1, action="verify", evidence_ref="ID-03", evidence_type="identity_recheck"
        )
        assert c.post(url, headers=source, json=payload).status_code == 403
        res = c.post(url, headers=reviewer, json=payload)
        assert res.status_code == 200
        assert res.json()["history"][0]["actor"] == "review-team-1"


@pytest.mark.parametrize(
    ("labels", "signal"),
    [
        ([], "insufficient_audio"),
        (["FILTERED_NON_TARGET"], "insufficient_audio"),
        (["REJECT_MISMATCH"], "no_match_observed"),
        (["MANUAL_REVIEW", "REJECT_MISMATCH"], "inconclusive"),
        (["ACCEPT_MATCH", "REJECT_MISMATCH"], "match_present"),
    ],
)
def test_segment_signals_do_not_identify_the_driver(labels, signal):
    scores = {
        "FILTERED_NON_TARGET": None,
        "REJECT_MISMATCH": 0.0,
        "MANUAL_REVIEW": 0.5,
        "ACCEPT_MATCH": 0.9,
    }
    segments = [
        SimpleNamespace(
            decision=t,
            start_sec=0,
            end_sec=1,
            cosine_similarity=scores[t],
            review_note="BROADCAST_FILTERED: 合成播报" if t == "FILTERED_NON_TARGET" else None,
        )
        for t in labels
    ]
    summary = summarize(
        SimpleNamespace(segments=segments, template_version=3, excluded_overlap_count=0)
    )
    assert summary["signal"] == signal
    assert "identity" not in summary
    assert summary["filtered_broadcast_count"] == labels.count("FILTERED_NON_TARGET")
    assert summary["compared_segment_count"] == sum(1 for x in labels if x != "FILTERED_NON_TARGET")
    expected_action = (
        "verify_after_independent_check"
        if signal == "match_present"
        else "request_external_recheck"
    )
    assert summary["recommended_action"] == expected_action
    assert "严禁单凭声纹自动判罚" in summary["policy_notice"]


@pytest.mark.parametrize(
    ("reason", "decision", "signal"),
    [
        ("ALL_OVERLAP", "MANUAL_REVIEW", "inconclusive"),
        ("TOO_SHORT", "MANUAL_REVIEW", "inconclusive"),
        ("NO_SPEECH_DETECTED", "FILTERED_NON_TARGET", "insufficient_audio"),
    ],
)
def test_no_window_preserves_signal_without_counting_inference(reason, decision, signal):
    segment = SimpleNamespace(
        start_sec=0,
        end_sec=1,
        decision=decision,
        cosine_similarity=None,
        review_note=f"{reason}: 无可核验语音",
    )
    result = SimpleNamespace(
        segments=[segment], template_version=3, excluded_overlap_count=int(reason == "ALL_OVERLAP")
    )
    summary = summarize(result)
    assert summary["signal"] == signal
    assert summary["segments"] == [{"start_sec": 0, "end_sec": 1, "decision": decision}]
    assert summary["filtered_broadcast_count"] == 0
    assert summary["compared_segment_count"] == 0


def test_followup_requires_separate_evidence_and_receipt(tmp_path):
    path = tmp_path / "cases.sqlite3"
    store = TripReviews(path)
    incident = dict(
        trip_id="TR-3",
        driver_id="D-1",
        risk_ref="R-01",
        trigger="passenger_report",
        result=None,
        audio_ref=None,
        encoder="test",
        thresholds=(0.38, 0.62),
    )
    case = store.open(**incident)
    assert case["signal"] == "no_audio" and case["state"] == "pending"
    with pytest.raises(ReviewConflict):
        store.open(**incident)
    action = ReviewAction(
        version=1, action="request_recheck", evidence_type="recheck_request", evidence_ref="REQ1"
    )
    assert store.act("TR-3", action, "alice")["state"] == "awaiting_recheck"
    with pytest.raises(ReviewConflict):
        store.act("TR-3", action, "alice")
    with pytest.raises(ValidationError):
        ReviewAction(version=2, action="refer", evidence_type="offline_review", evidence_ref="RES1")
    with pytest.raises(ReviewConflict):
        store.act(
            "TR-3",
            ReviewAction(
                version=2, action="verify", evidence_type="identity_recheck", evidence_ref="REQ1"
            ),
            "alice",
        )
    referred = ReviewAction(
        version=2,
        action="refer",
        evidence_type="offline_review",
        evidence_ref="RES1",
        referral_ref="HAND1",
    )
    reopened = TripReviews(path)
    pending_items, pending_total = reopened.pending(10)
    assert len(pending_items) == 1 and pending_total == 1
    assert reopened.act("TR-3", referred, "bob")["state"] == "referred"
    assert [r["actor"] for r in reopened.get("TR-3")["history"]] == ["alice", "bob"]
    after_items, after_total = store.pending(5)
    assert not after_items and after_total == 0
    with pytest.raises(ReviewConflict):
        store.act("TR-3", referred.model_copy(update={"version": 3}), "bob")
