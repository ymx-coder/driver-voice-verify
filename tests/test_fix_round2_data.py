"""第 1–26 条 bug 修复回归测试（数据/评测/脚本轮次）。"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from driver_voice_verify.audio import write_wav_pcm16  # noqa: E402
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.data.dataset import (  # noqa: E402
    LogMelFilterDataset,
    SpeakerLogMelDataset,
    build_balanced_sampler,
)
from driver_voice_verify.data.labeled import FileSegment, import_segments  # noqa: E402
from driver_voice_verify.evaluation import recordings  # noqa: E402
from driver_voice_verify.evaluation.segments import (  # noqa: E402
    calibrate_and_eval_speaker_verification,
    eval_broadcast_filter_on_test,
)
from driver_voice_verify.models import TinyAudioCNN  # noqa: E402
from driver_voice_verify.schemas import SegmentMetadata  # noqa: E402
from driver_voice_verify.verification import (  # noqa: E402
    build_driver_verification_pairs,
    evaluate_dual_thresholds,
    load_calibrated_thresholds,
    save_calibrated_thresholds,
)


def _seg(split, idx, role="driver", **kw):
    return SegmentMetadata(
        segment_id=f"{split}-{idx}",
        recording_id=kw.pop("recording_id", f"{split}-rec-{idx}"),
        speaker_id=kw.pop("speaker_id", f"{split}-{role}-{idx}"),
        speaker_role=role,
        is_natural_speech=int(role != "nav_tts"),
        split=split,
        snr_db=15,
        seed=idx,
        **kw,
    )


# 1. 导航底音池可恢复/可配置，不再截断到每音色 8 条
def test_nav_pool_recovered_and_not_truncated(tmp_path: Path) -> None:
    import fetch_public_audio as fpa

    raw = tmp_path / "raw"
    for split, spec in fpa.SPLIT_SPECS.items():
        for voice in spec["nav_voices"]:
            vdir = raw / "nav_tts" / split / voice
            vdir.mkdir(parents=True)
            count = 11 if (split, voice) == ("test", spec["nav_voices"][0]) else 8
            for j in range(count):
                (vdir / f"nav_{j:03d}.mp3").write_bytes(b"X" * 3000)
    clips = fpa.cached_navigation(raw)
    first_test_voice = fpa.SPLIT_SPECS["test"]["nav_voices"][0]
    assert len(clips["test"][first_test_voice]) == 11
    # 显式池长可截断到指定大小
    clips9 = fpa.cached_navigation(
        raw, pool_sizes={"test": {first_test_voice: 9}}
    )
    assert len(clips9["test"][first_test_voice]) == 9
    # 从已有 segments 清单恢复池长
    rows = []
    for j in range(17):
        rows.append(
            {
                "speaker_role": "nav_tts",
                "speaker_id": f"NAV_{first_test_voice.replace('-', '_')}",
                "source_sha256": hashlib.sha256(f"src{j}".encode()).hexdigest(),
            }
        )
    seg_path = tmp_path / "segments.jsonl"
    seg_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    inferred = fpa.infer_nav_pool_sizes_from_segments(seg_path)
    assert inferred == {"test": {first_test_voice: 17}}


# 2. 注册按 source_sha256 隔离
def test_enroll_excludes_same_source_copies(monkeypatch, tmp_path: Path) -> None:
    segments = [
        SimpleNamespace(segment_id="bench", recording_id="A", speaker_id="a", split="test",
                        source_sha256="src-bench"),
        SimpleNamespace(segment_id="copy", recording_id="B", speaker_id="a", split="test",
                        source_sha256="src-bench"),
        SimpleNamespace(segment_id="free", recording_id="C", speaker_id="a", split="test",
                        source_sha256="src-free"),
    ]
    manifest = {
        "benchmark_3s_wavs": [{"segment_id": "bench", "speaker_role": "driver", "speaker_id": "a"}],
        "mixed_vad_eval_trips": [
            {"target_driver_id": "a", "ground_truth_intervals": [{"segment_id": "bench"}]}
        ],
    }
    pipeline = SimpleNamespace(
        campp=SimpleNamespace(encoder_id="unit"),
        settings=SimpleNamespace(data_dir=tmp_path),
        store=SimpleNamespace(enroll_driver=lambda *a, **k: None),
    )
    monkeypatch.setattr(recordings, "extract_embeddings", lambda *a, **k: np.ones((1, 192)))
    assert recordings.enroll_test_drivers(pipeline, manifest, segments, np.array([])) == {
        "a": ["free"]
    }


def _import_fixture(tmp_path: Path, *, source_sha256: str | None = None) -> Path:
    rows = []
    for split in ("train", "val", "cal", "test"):
        for role in ("driver", "driver", "passenger", "nav_tts"):
            n = len(rows)
            path = tmp_path / f"{n}.wav"
            samples = np.sin(np.arange(16000) * (200 + n) * 2 * np.pi / 16000)
            write_wav_pcm16(path, samples.astype(np.float32) * 0.1, sample_rate=16000)
            row = dict(
                path=path.name, recording_id=f"R{n}", speaker_id=f"{role}-{split}",
                speaker_role=role, split=split, start_sec="0.1", end_sec="0.6",
            )
            if source_sha256 is not None:
                row["source_sha256"] = hashlib.sha256(f"fake{n}".encode()).hexdigest()
            rows.append(row)
    manifest = tmp_path / "labels.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return manifest


# 3 + 9. 假 source_sha256 被拒绝；校验失败不发布且可重导入
def test_import_rejects_fake_source_and_leaves_empty_dir(tmp_path: Path) -> None:
    folder = tmp_path / "out"
    manifest = _import_fixture(tmp_path, source_sha256="a" * 64)
    with pytest.raises(ValueError, match="source_sha256"):
        import_segments(manifest, folder)
    assert folder.is_dir() and not list(folder.iterdir())
    # 修正后可直接重导入同一目录
    manifest2 = _import_fixture(tmp_path)
    summary = import_segments(manifest2, folder)
    assert summary["total_segments"] == 16
    rows, _ = load_dataset(folder)
    assert all(r.source_sha256 == r.sha256 for r in rows)


# 4. 重叠切片/路径别名/end=None 等价/特征行跨集重复
def _labeled_dir(tmp_path: Path, rows: list[FileSegment], features: np.ndarray) -> Path:
    folder = tmp_path / "labeled"
    folder.mkdir(exist_ok=True)
    (folder / "segments.jsonl").write_text(
        "\n".join(r.model_dump_json(exclude_none=True) for r in rows), encoding="utf-8"
    )
    np.save(folder / "features.npy", features)
    return folder


def _file_seg(idx, split, path, start, end, duration=3.0):
    return FileSegment(
        segment_id=f"L-{idx}", recording_id=f"LR-{idx}", speaker_id=f"LS-{idx}",
        speaker_role="driver", is_natural_speech=1, split=split, path=path,
        start_sec=start, end_sec=end, duration_sec=duration, sha256="",
    )


def test_corpus_rejects_overlap_alias_and_duplicate_features(tmp_path: Path) -> None:
    feats = np.random.default_rng(0).normal(size=(4, 64, 149)).astype(np.float16)
    splits = ("train", "val", "cal", "test")
    # 同文件重叠区间跨集（路径别名 ./a.wav vs a.wav）
    rows = [
        _file_seg(0, "train", "./a.wav", 0.0, 2.0),
        _file_seg(1, "val", "a.wav", 1.0, 3.0),
        _file_seg(2, "cal", "b.wav", 0.0, 1.0),
        _file_seg(3, "test", "c.wav", 0.0, 1.0),
    ]
    with pytest.raises(ValueError, match="跨集"):
        load_dataset(_labeled_dir(tmp_path, rows, feats))
    # end_sec=None 与等价显式终点重复
    rows = [
        _file_seg(0, "train", "a.wav", 0.0, None, duration=1.0),
        _file_seg(1, "train", "a.wav", 0.0, 1.0),
        _file_seg(2, "cal", "b.wav", 0.0, 1.0),
        _file_seg(3, "test", "c.wav", 0.0, 1.0),
    ]
    # 需要四 split 齐全才走到重复检查之后；重复检查在 split 完整性之前
    with pytest.raises(ValueError, match="重复的音频切片"):
        load_dataset(_labeled_dir(tmp_path, rows, feats))
    # 特征行跨集逐字节重复
    rows = [_file_seg(i, s, f"{i}.wav", 0.0, 1.0) for i, s in enumerate(splits)]
    dup_feats = feats.copy()
    dup_feats[3] = dup_feats[0]
    with pytest.raises(ValueError, match="特征行跨集重复"):
        load_dataset(_labeled_dir(tmp_path, rows, dup_feats))


# 5. 标定口径标注 + 过滤后条件指标
def test_calibration_scope_and_filtered_conditional(tmp_path: Path) -> None:
    segments = []
    for split in ("cal", "test"):
        segments += [
            _seg(split, 0, "driver", recording_id=f"{split}-trip-0", speaker_id=f"{split}-D"),
            _seg(split, 1, "driver", recording_id=f"{split}-trip-1", speaker_id=f"{split}-D"),
            _seg(split, 2, "passenger", recording_id=f"{split}-trip-1", speaker_id=f"{split}-P"),
        ]
    features = np.zeros((6, 64, 149), dtype=np.float32)

    class Encoder:
        mode = "local_mock"
        encoder_id = "local_mock:unit"
        requires_waveform = False

        def __init__(self):
            self.calls = 0

        def extract_embedding(self, feats):
            index = self.calls % 3
            self.calls += 1
            vector = np.zeros(192)
            vector[0 if index < 2 else 1] = 1
            return vector

    class PassFilter(TinyAudioCNN):
        def predict_natural_speech_prob(self, x):
            return torch.full((x.shape[0],), 0.95)

    artifact = tmp_path / "points.json"
    cal, _test = calibrate_and_eval_speaker_verification(
        campp=Encoder(), segments=segments, features=features, data_dir=tmp_path,
        thresholds_artifact_path=artifact, filter_model=PassFilter(), filter_threshold=0.5,
    )
    assert cal["calibration_scope"] == "ground_truth_natural_speech_pairs_unfiltered"
    assert "不是部署链路" in cal["calibration_scope_note"]
    fc = cal["filtered_conditional"]
    assert fc["available"] is True
    assert fc["conditional_far_at_accept_pct"] is not None
    assert fc["deployment_far_at_accept_pct"] is not None
    payload = json.loads(artifact.read_text(encoding="utf-8"))
    assert payload["calibration_scope"] == "ground_truth_natural_speech_pairs_unfiltered"
    assert payload["source_split_evidence_verified"] is True
    # 无过滤模型时显式不可用
    cal2, _ = calibrate_and_eval_speaker_verification(
        campp=Encoder(), segments=segments, features=features, data_dir=tmp_path,
        thresholds_artifact_path=tmp_path / "points2.json",
    )
    assert cal2["filtered_conditional"]["available"] is False


# 6. generate_dataset 含无关文件拒绝，--force 才放行
def test_generate_dataset_refuses_foreign_files(tmp_path: Path) -> None:
    import generate_dataset

    (tmp_path / "important.docx").write_text("x", encoding="utf-8")
    with pytest.raises(FileExistsError, match="非本工具生成"):
        generate_dataset._check_output_dir_conflict(tmp_path)
    generate_dataset._check_output_dir_conflict(tmp_path, force=True)  # 不抛错
    own = tmp_path / "own"
    own.mkdir()
    (own / "segments_5973.jsonl").write_text("{}", encoding="utf-8")
    generate_dataset._check_output_dir_conflict(own)  # 本工具产物可重生成


# 7. 跨目录发布第二步失败回滚第一目录
def test_cross_dir_publish_rollback(tmp_path: Path) -> None:
    import fetch_public_audio as fpa

    stage_clips, clips = tmp_path / "sc", tmp_path / "clips"
    stage_data, data = tmp_path / "sd", tmp_path / "data"
    for d in (stage_clips, clips, stage_data, data):
        d.mkdir()
    (clips / "train").mkdir()
    (clips / "train" / "old.wav").write_text("old", encoding="utf-8")
    (stage_clips / "train").mkdir()
    (stage_clips / "train" / "new.wav").write_text("new", encoding="utf-8")
    (data / "segments.jsonl").write_text("old-seg", encoding="utf-8")
    # stage_data 缺 segments.jsonl，模拟第二目录发布失败
    published, backups = fpa._swap_entries_atomically(
        stage_clips, clips, ["train"], tmp_path / "backup1"
    )
    with pytest.raises(OSError):
        fpa._swap_entries_atomically(
            stage_data, data, ["segments.jsonl"], tmp_path / "backup2"
        )
    fpa._rollback_swap(published, backups)
    assert (clips / "train" / "old.wav").read_text(encoding="utf-8") == "old"
    assert (data / "segments.jsonl").read_text(encoding="utf-8") == "old-seg"


# 8. run_eval 报告落盘失败时不更新线上阈值
def test_run_eval_report_failure_keeps_checkpoint_thresholds(tmp_path, monkeypatch) -> None:
    import run_eval
    from driver_voice_verify.config import Settings

    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir()
    orig = ckpt_dir / "calibration_thresholds.json"
    orig.write_text('{"sentinel": "original"}', encoding="utf-8")
    filter_ckpt = ckpt_dir / "tiny_audio_cnn.pt"
    torch.save(TinyAudioCNN().state_dict(), filter_ckpt)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cfg = Settings(_env_file=None, data_dir=data_dir, checkpoints_dir=ckpt_dir,
                   reports_dir=tmp_path / "reports", filter_checkpoint_path=filter_ckpt)
    monkeypatch.setattr(run_eval, "get_settings", lambda: cfg)
    monkeypatch.setattr(run_eval, "load_dataset",
                        lambda _: ([], np.zeros((0, 64, 149), np.float32)))
    monkeypatch.setattr(run_eval, "load_manifest",
                        lambda _d, _s: {"benchmark_3s_wavs": [], "mixed_vad_eval_trips": []})
    monkeypatch.setattr(run_eval, "create_vad_adapter",
                        lambda _s: SimpleNamespace(mode="offline_mock"))
    monkeypatch.setattr(run_eval, "create_campp_adapter", lambda _s: SimpleNamespace(
        mode="local_mock", encoder_id="local_mock:abc", embedding_dim=192))

    def fake_cal(*, thresholds_artifact_path, **_kw):
        thresholds_artifact_path.write_text(json.dumps({
            "source_split": "cal", "encoder_id": "local_mock:abc",
            "reject_threshold": 0.4, "accept_threshold": 0.65}), encoding="utf-8")
        cal = {"split": "cal",
               "pair_stats": {"same_pairs": 10, "diff_pairs": 100, "passenger_imposter_pairs": 50},
               "eer_pct": 1.0,
               "calibrated_operating_point": {
                   "reject_threshold": 0.4, "accept_threshold": 0.65,
                   "far_at_accept_pct": 0.0, "frr_at_reject_pct": 0.0,
                   "manual_review_rate_pct": 0.0, "false_accepts": 0,
                   "false_rejects": 0, "targets_met": True},
               "fixed_reference_038_062": {
                   "reject_threshold": 0.38, "accept_threshold": 0.62,
                   "far_at_accept_pct": 0.0, "frr_at_reject_pct": 0.0,
                   "manual_review_rate_pct": 0.0, "false_accepts": 0, "false_rejects": 0}}
        test = {**cal, "split": "test",
                "applied_calibrated_thresholds": cal["calibrated_operating_point"]}
        return cal, test

    monkeypatch.setattr(run_eval, "calibrate_and_eval_speaker_verification", fake_cal)
    monkeypatch.setattr(run_eval, "eval_broadcast_filter_on_test", lambda *_a, **_k: {
        "threshold": 0.5, "natural_speech_recall_pct": 95.0,
        "nontarget_filter_rate_pct": 99.0, "natural_speech_precision_pct": 99.0,
        "confusion_matrix": {"tn": 99, "fp": 1, "fn": 5, "tp": 95}})
    monkeypatch.setattr(run_eval, "enroll_test_drivers", lambda *_a, **_k: {})
    monkeypatch.setattr(run_eval, "eval_end_to_end_vad_trips", lambda *_a, **_k: {
        "trips_evaluated": 1, "applied_thresholds": {"reject": 0.4, "accept": 0.65},
        "counts": {"navigation_missed_by_vad": 0, "navigation_filtered_by_model": 0,
                   "driver_hit_trips": 1, "trips_with_driver": 1,
                   "passenger_hit_without_driver_hit_trips": 0},
        "vad_speech_event_recall_pct": 100.0, "e2e_natural_speech_recall_pct": 100.0,
        "e2e_nontarget_filter_rate_pct": None, "any_match_trip_rate_pct": 100.0,
        "driver_hit_trip_rate_pct": 100.0, "driver_compared_false_reject_rate_pct": 0.0,
        "passenger_event_false_accept_rate_pct": 0.0,
        "passenger_compared_false_accept_rate_pct": 0.0})
    monkeypatch.setattr(run_eval, "benchmark_3s_cpu_latency", lambda *_a, **_k: {
        "cpu_model": "unit", "torch_version": "2.0", "torch_threads": 2,
        "warmups_per_backend": 1, "samples_benchmarked": 1,
        "pyav_ffmpeg_c_api_e2e_ms": {"p50": 10.0, "p95": 12.0, "p99": 12.0},
        "pyav_comparisons": {"completed": 1, "latency_ms": {"p95": 12.0}}})
    monkeypatch.setattr(run_eval, "verify_no_leakage", lambda _s: {
        "total_segments": 4, "split_counts": {"train": 1, "val": 1, "cal": 1, "test": 1},
        "speaker_leakage_pairs": 0, "recording_leakage_pairs": 0})

    def boom(_metrics):
        raise RuntimeError("report render failed")

    monkeypatch.setattr(run_eval, "render_markdown_report", boom)
    with pytest.raises(RuntimeError, match="report render failed"):
        run_eval.run_all_evaluations(output_dir=tmp_path / "out",
                                     threshold_mode="calibrated", save_calibration=True)
    assert json.loads(orig.read_text(encoding="utf-8")) == {"sentinel": "original"}


# 10. 上游 revision 解析与缓存身份校验
def test_cache_identity_and_revision(tmp_path: Path, monkeypatch) -> None:
    import fetch_public_audio as fpa

    monkeypatch.setattr(fpa, "_hf_get_json", lambda url: {"sha": "abc123"})
    assert fpa._resolve_aishell_revision() == "abc123"
    monkeypatch.setattr(fpa, "_hf_get_json", lambda url: {})
    with pytest.raises(RuntimeError, match="commit SHA"):
        fpa._resolve_aishell_revision()

    path = tmp_path / "nav_000.mp3"
    path.write_bytes(b"X" * 3000)
    identity = {"kind": "edge_tts", "voice": "V", "text": "前方", "rate": "+0%"}
    manifest = {"k": {**identity, "sha256": fpa._sha256_file(path)}}
    assert fpa._cache_entry_valid(manifest, "k", path, identity)
    # 文本不同（身份不符）或内容被改（哈希不符）都不复用
    assert not fpa._cache_entry_valid(manifest, "k", path, {**identity, "text": "别的"})
    path.write_bytes(b"Y" * 3000)
    assert not fpa._cache_entry_valid(manifest, "k", path, identity)


# 11. 其他司机注册场次的乘客仍是冒充者，不被全局删除
def test_passenger_in_other_driver_enrollment_retained() -> None:
    # D1 注册 trip-a，D2 注册 trip-b；乘客 P 在 trip-b（D2 注册场次）与 trip-c 各一段。
    vectors = np.zeros((6, 192), dtype=np.float32)
    vectors[:, :2] = [[1, 0], [1, 0], [0, 1], [0, 1], [1, 0], [1, 0]]
    scores, labels, counts = build_driver_verification_pairs(
        vectors,
        ["D1", "D1", "D2", "D2", "P", "P"],
        ["driver", "driver", "driver", "driver", "passenger", "passenger"],
        recording_ids=["trip-a", "trip-a2", "trip-b", "trip-b2", "trip-b", "trip-c"],
        enroll_utts_per_driver=1,
    )
    # D1 的冒充者含 P 两段；D2 的冒充者含 P 一段（trip-c）+ D1 探测一段
    assert counts["passenger_imposter_pairs"] == 3
    assert counts["diff_pairs"] == 5


def _fake_trip_pipeline(segments_out, overall="ACCEPT_MATCH"):
    return SimpleNamespace(
        verify_recording_bytes=lambda **_k: SimpleNamespace(
            overall_decision=overall, segments=segments_out),
        thresholds_source="fixed", reject_threshold=0.38, accept_threshold=0.62,
    )


def _window(start, end, decision="ACCEPT_MATCH", passed=True, cosine=0.9):
    return SimpleNamespace(start_sec=start, end_sec=end, decision=decision,
                           passed_broadcast_filter=passed, cosine_similarity=cosine)


# 12 + 16. 异司机进误接受分母；未归因窗口单独计数
def test_trip_other_driver_and_unattributed(tmp_path: Path) -> None:
    trip_file = tmp_path / "trip.wav"
    trip_file.write_bytes(b"RIFF")
    trips = [{
        "path": trip_file, "target_driver_id": "D1",
        "ground_truth_intervals": [
            {"start_sec": 0.0, "end_sec": 3.0, "speaker_id": "D1",
             "speaker_role": "driver", "is_natural_speech": 1},
            {"start_sec": 4.0, "end_sec": 7.0, "speaker_id": "D2",
             "speaker_role": "driver", "is_natural_speech": 1},
        ],
    }]
    # D1 窗口拒绝、D2 窗口接受、另有一个与任何事件交叠 ≤50% 的接受窗口
    pipeline = _fake_trip_pipeline([
        _window(0.0, 3.0, decision="REJECT_MISMATCH", cosine=0.1),
        _window(4.0, 7.0),
        _window(10.0, 13.0),
    ])
    result = recordings.eval_end_to_end_vad_trips(pipeline, trips)
    assert result["counts"]["other_driver_events"] == 1
    assert result["counts"]["other_driver_accepts"] == 1
    assert result["other_driver_event_false_accept_rate_pct"] == 100.0
    assert result["imposter_event_false_accept_rate_pct"] == 100.0
    assert result["counts"]["unattributed_accept_windows"] == 1
    assert result["any_match_trip_rate_pct"] == 100.0
    assert result["attributed_any_match_trip_rate_pct"] == 100.0


# 13. manifest 缺 is_natural_speech 时补齐，评测不 KeyError
def test_load_manifest_normalizes_is_natural(tmp_path: Path) -> None:
    def write_wav(path: Path, seconds: float) -> None:
        with wave.open(str(path), "wb") as fh:
            fh.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            fh.writeframes(b"\x01\x00" * int(16000 * seconds))

    write_wav(tmp_path / "bench.wav", 3.0)
    write_wav(tmp_path / "trip.wav", 8.0)
    manifest = {
        "benchmark_3s_wavs": [{"segment_id": "test-0", "speaker_id": "D",
                               "speaker_role": "driver", "path": "bench.wav"}],
        "mixed_vad_eval_trips": [{
            "target_driver_id": "D", "path": "trip.wav",
            "ground_truth_intervals": [
                {"start_sec": 0.0, "end_sec": 3.0, "speaker_id": "D",
                 "speaker_role": "driver", "segment_id": "test-0"},
                {"start_sec": 4.0, "end_sec": 7.0, "speaker_id": "NAV",
                 "speaker_role": "nav_tts"},
            ],
        }],
    }
    (tmp_path / "sample_wavs_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    segments = [
        _seg("test", 0, "driver", speaker_id="D"),
        _seg("test", 1, "nav_tts", speaker_id="NAV"),
    ]
    loaded = recordings.load_manifest(tmp_path, segments)
    events = loaded["mixed_vad_eval_trips"][0]["ground_truth_intervals"]
    assert [e["is_natural_speech"] for e in events] == [1, 0]


# 14. 阈值文件编码器绑定与实际 split 证据
def test_threshold_binding_enforced(tmp_path: Path) -> None:
    measurement = evaluate_dual_thresholds(np.array([0.61, 0.65]), np.array([0, 1]))
    artifact = tmp_path / "point.json"
    with pytest.raises(ValueError, match="encoder_id"):
        save_calibrated_thresholds(artifact, reject_threshold=0.38,
                                   accept_threshold=0.62, cal_eval=measurement)
    with pytest.raises(ValueError, match="cal 以外"):
        save_calibrated_thresholds(artifact, reject_threshold=0.38, accept_threshold=0.62,
                                   cal_eval=measurement, encoder_id="model-A",
                                   actual_splits=["cal", "test"])
    save_calibrated_thresholds(artifact, reject_threshold=0.38, accept_threshold=0.62,
                               cal_eval=measurement, encoder_id="model-A",
                               actual_splits=["cal", "cal"])
    with pytest.raises(ValueError, match="encoder_id"):
        load_calibrated_thresholds(artifact)  # 不传编码器拒绝
    assert load_calibrated_thresholds(artifact, encoder_id="model-A") == (0.38, 0.62)
    # 无编码器绑定的旧文件对 local_mock 也不放行
    legacy = tmp_path / "legacy.json"
    legacy.write_text(json.dumps({"source_split": "cal", "encoder_id": None,
                                  "reject_threshold": 0.38, "accept_threshold": 0.62}),
                      encoding="utf-8")
    with pytest.raises(ValueError, match="encoder_id"):
        load_calibrated_thresholds(legacy, encoder_id="local_mock:abc")


# 15 + 18. 空类分母为 None、阈值校验、独立底音口径
def test_filter_metrics_empty_class_and_source_level() -> None:
    class Stub(TinyAudioCNN):
        def predict_natural_speech_prob(self, x):
            return torch.full((x.shape[0],), 0.1)

    segments = [
        FileSegment(segment_id=f"test-{i}", recording_id=f"rec-{i}", speaker_id="NAV",
                    speaker_role="nav_tts", is_natural_speech=0, split="test",
                    path=f"{i}.wav", source_sha256="a" * 64)
        for i in range(4)
    ]
    features = np.zeros((4, 64, 149), dtype=np.float32)
    result = eval_broadcast_filter_on_test(Stub(), segments, features, threshold=0.5)
    assert result["natural_speech_recall_pct"] is None  # 无自然样本不是 0%
    assert result["nontarget_filter_rate_pct"] == 100.0
    assert result["independent_sources"]["navigation"] == 1
    assert result["navigation_segments_per_source"] == 4.0
    assert result["navigation_source_level_filter_rate_pct"] == 100.0
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        eval_broadcast_filter_on_test(Stub(), segments, features, threshold=1.5)


# 17. benchmark/trip/片段交叠披露
def test_evidence_overlap_disclosed() -> None:
    import run_eval

    manifest = {
        "benchmark_3s_wavs": [{"segment_id": f"S{i}"} for i in range(10)],
        "mixed_vad_eval_trips": [{"ground_truth_intervals": [
            {"segment_id": f"S{i}"} for i in range(5, 15)]}],
    }
    segments = [_seg("test", i) for i in range(20)]
    for i, s in enumerate(segments):
        s.segment_id = f"S{i}"
    overlap = run_eval._evidence_overlap(manifest, segments)
    assert overlap["benchmark_trip_overlap_segment_ids"] == 5
    assert "不是相互独立" in overlap["note"]


# 19 + 21. 本地编码器选模传 source 指纹；summary 记录 checkpoint 轮次
def test_local_encoder_val_source_fingerprints(tmp_path: Path, monkeypatch) -> None:
    import train_models

    captured = {}
    real_pairs = train_models.build_driver_verification_pairs

    def spy(*args, **kwargs):
        captured.update(kwargs)
        return real_pairs(*args, **kwargs)

    monkeypatch.setattr(train_models, "build_driver_verification_pairs", spy)
    segments = []
    for split in ("train", "val"):
        for idx in range(8):
            role = "driver" if idx % 2 == 0 else "passenger"
            seg = FileSegment(
                segment_id=f"{split}-{idx}", recording_id=f"{split}-rec-{idx}",
                speaker_id=f"{split}-{role}-{idx // 4}", speaker_role=role,
                is_natural_speech=1, split=split, path=f"{split}-{idx}.wav",
                source_sha256=hashlib.sha256(f"src-{split}-{idx}".encode()).hexdigest(),
            )
            segments.append(seg)
    rng = np.random.default_rng(1)
    features = rng.normal(size=(len(segments), 64, 149)).astype(np.float32)
    summary = train_models.train_local_campp_encoder(
        segments=segments, features=features,
        checkpoint_path=tmp_path / "campp.pt", epochs=1, batch_size=4,
    )
    assert captured.get("source_sha256s")
    assert summary["checkpoint_epoch"] == 1
    assert "不对应交付权重" in str(summary["final_train_loss_note"])


# 20. 训练产物整组发布失败回滚
def test_train_publish_rollback(tmp_path: Path) -> None:
    import train_models

    target = tmp_path / "ckpt"
    target.mkdir()
    (target / "a.pt").write_text("old-a", encoding="utf-8")
    (target / "b.pt").write_text("old-b", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "a.pt").write_text("new-a", encoding="utf-8")
    staged = [(staging / "a.pt", target / "a.pt"),
              (staging / "missing.pt", target / "b.pt")]
    with pytest.raises(OSError):
        train_models._publish_staged_files(staged, tmp_path / "backup")
    assert (target / "a.pt").read_text(encoding="utf-8") == "old-a"
    assert (target / "b.pt").read_text(encoding="utf-8") == "old-b"


# 21. 种子确定性（shuffle generator 可复现）
def test_seed_everything_deterministic() -> None:
    import train_models

    g1 = train_models._seed_everything(7)
    seq1 = torch.randperm(20, generator=g1).tolist()
    g2 = train_models._seed_everything(7)
    seq2 = torch.randperm(20, generator=g2).tolist()
    assert seq1 == seq2


# 22. 输入指纹全路径键，同名不覆盖
def test_input_fingerprints_full_path_keys(tmp_path: Path) -> None:
    import run_eval

    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    (dir_a / "train_summary.json").write_text("{}", encoding="utf-8")
    settings = SimpleNamespace(
        checkpoints_dir=dir_b, data_dir=dir_b,
        silero_vad_onnx_path=str(dir_b / "silero.onnx"), campp_onnx_path="",
    )
    (dir_b / "silero.onnx").write_bytes(b"onnx")
    (dir_b / "calibration_thresholds.json").write_text("{}", encoding="utf-8")
    ckpt = dir_a / "tiny.pt"
    ckpt.write_bytes(b"w")
    fingerprints = run_eval._input_fingerprints(settings, ckpt)
    keys = list(fingerprints)
    assert any(k.endswith("a/train_summary.json") for k in keys)
    assert any(k.endswith("b/silero.onnx") for k in keys)
    assert any(k.endswith("b/calibration_thresholds.json") for k in keys)
    assert len(keys) == len(set(keys))


# 23. source-integrity 证据整组发布失败不留半套
def test_evidence_publish_rollback(tmp_path: Path) -> None:
    import verify_public_sources as vps

    stage, output = tmp_path / "stage", tmp_path / "out"
    stage.mkdir()
    output.mkdir()
    (stage / "summary.json").write_text("{}", encoding="utf-8")
    with pytest.raises(OSError):
        vps._publish_evidence(stage, output, ("summary.json", "missing.tsv"))
    assert not list(output.iterdir())


# 24. 延迟样本截断/补静音构成披露
def test_sample_composition_disclosed(tmp_path: Path) -> None:
    import benchmark_speech

    manifest = [
        {"purpose": "benchmark", "original_seconds": 4.0, "truncated": True,
         "padded_silence_seconds": 0.0},
        {"purpose": "benchmark", "original_seconds": 2.0, "truncated": False,
         "padded_silence_seconds": 1.0},
        {"purpose": "reference", "original_seconds": 3.0, "truncated": False,
         "padded_silence_seconds": 0.0},
    ]
    (tmp_path / "speech_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    comp = benchmark_speech.sample_composition(tmp_path)
    assert comp["benchmark_samples"] == 2
    assert comp["truncated_samples"] == 1
    assert comp["padded_silence_samples"] == 1
    assert comp["mean_padded_silence_seconds"] == 0.5


# 25. Dataset/Sampler 契约校验
def test_dataset_contracts() -> None:
    feats = np.zeros((4, 64, 149), dtype=np.float32)
    with pytest.raises(ValueError, match="长度不一致"):
        LogMelFilterDataset(feats, np.array([0, 1]))
    with pytest.raises(ValueError, match="静默截断"):
        LogMelFilterDataset(feats, np.array([0.0, 1.0, 0.5, 1.0]))
    with pytest.raises(ValueError, match="只能取"):
        LogMelFilterDataset(feats, np.array([0, 1, 2, 1]))
    with pytest.raises(ValueError, match="长度不一致"):
        SpeakerLogMelDataset(feats, np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="静默截断"):
        build_balanced_sampler(np.array([0.0, 1.0, 0.5]))
    with pytest.raises(ValueError, match="两个类别"):
        build_balanced_sampler(np.array([1, 1, 1]))
    # augment 由 (seed, epoch, index) 决定：同 epoch 可复现，换 epoch 不同
    ds = LogMelFilterDataset(np.ones((2, 64, 149), np.float32), np.array([0, 1]),
                             augment=True, seed=3)
    first, _ = ds[0]
    second, _ = ds[0]
    assert torch.equal(first, second)
    ds.set_epoch(1)
    assert not torch.equal(first, ds[0][0])
    with pytest.raises(IndexError):
        ds[5]


# 26. prepare_models 下载上限与增量哈希
def test_prepare_models_download_limit(tmp_path: Path, monkeypatch) -> None:
    import prepare_models

    class FakeResponse:
        headers = {"Content-Length": "999999999"}

        def read(self, _n=-1):
            return b"x" * 1024

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(prepare_models, "urlopen", lambda *a, **k: FakeResponse())
    with pytest.raises(ValueError, match="超过上限"):
        prepare_models._download_verified("https://example.invalid/m.onnx", tmp_path,
                                          "0" * 64, name="m.onnx")
    assert not list(tmp_path.glob("*.part"))

    payload = b"model-bytes" * 100
    digest = hashlib.sha256(payload).hexdigest()

    class GoodResponse:
        headers = {"Content-Length": str(len(payload))}

        def __init__(self):
            self._sent = False

        def read(self, _n=-1):
            if self._sent:
                return b""
            self._sent = True
            return payload

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    monkeypatch.setattr(prepare_models, "urlopen", lambda *a, **k: GoodResponse())
    temp = prepare_models._download_verified("https://example.invalid/m.onnx", tmp_path,
                                             digest, name="m.onnx")
    assert temp.read_bytes() == payload
    # 哈希不符拒绝且清理临时文件
    monkeypatch.setattr(prepare_models, "urlopen", lambda *a, **k: GoodResponse())
    with pytest.raises(ValueError, match="不符"):
        prepare_models._download_verified("https://example.invalid/m.onnx", tmp_path,
                                          "0" * 64, name="m.onnx")
