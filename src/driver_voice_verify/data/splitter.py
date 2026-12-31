"""按说话人和原始录音生成四组相互独立的合成片段。"""

from __future__ import annotations

from collections import Counter

import numpy as np

from driver_voice_verify.audio.synth import SpeakerAcousticProfile, build_speaker_profile
from driver_voice_verify.schemas import SegmentMetadata

# 先分配各组的说话人和录音，再生成片段，避免同一录音的相邻切片跨集。
SPLIT_CONFIG: dict[str, dict[str, int]] = {
    "train": {
        "n_drivers": 35,
        "n_passengers": 35,
        "n_nav_voices": 18,
        "n_recordings": 140,
        "target_segments": 3473,
    },
    "val": {
        "n_drivers": 8,
        "n_passengers": 8,
        "n_nav_voices": 4,
        "n_recordings": 32,
        "target_segments": 750,
    },
    "cal": {
        "n_drivers": 8,
        "n_passengers": 8,
        "n_nav_voices": 4,
        "n_recordings": 32,
        "target_segments": 750,
    },
    "test": {
        "n_drivers": 9,
        "n_passengers": 9,
        "n_nav_voices": 4,
        "n_recordings": 36,
        "target_segments": 1000,
    },
}


def build_grouped_5973_dataset(
    *,
    master_seed: int = 202603,
) -> tuple[list[SegmentMetadata], dict[str, SpeakerAcousticProfile]]:
    """生成 5,973 个片段的元数据与声学档案，其中预留 1,000 个测试片段。"""
    rng = np.random.default_rng(master_seed)
    segments: list[SegmentMetadata] = []
    profiles: dict[str, SpeakerAcousticProfile] = {}

    seg_counter = 1
    rec_counter = 1
    drv_counter = 1
    psg_counter = 1
    nav_counter = 1

    for split_name, cfg in SPLIT_CONFIG.items():
        drivers: list[str] = []
        for _ in range(cfg["n_drivers"]):
            sid = f"DRV-{drv_counter:03d}"
            profiles[sid] = build_speaker_profile(
                sid, "driver", seed=master_seed + drv_counter * 17
            )
            drivers.append(sid)
            drv_counter += 1

        passengers: list[str] = []
        for _ in range(cfg["n_passengers"]):
            sid = f"PSG-{psg_counter:03d}"
            profiles[sid] = build_speaker_profile(
                sid, "passenger", seed=master_seed + 5000 + psg_counter * 19
            )
            passengers.append(sid)
            psg_counter += 1

        nav_voices: list[str] = []
        for _ in range(cfg["n_nav_voices"]):
            sid = f"NAV-{nav_counter:02d}"
            profiles[sid] = build_speaker_profile(
                sid, "nav_tts", seed=master_seed + 9000 + nav_counter * 23
            )
            nav_voices.append(sid)
            nav_counter += 1

        n_recs = cfg["n_recordings"]
        target_total = cfg["target_segments"]
        # 每条原始录音固定绑定 1 位司机 + 1 位同车乘客 + 1 个车载导航音色
        base_per_rec = target_total // n_recs
        remainder = target_total % n_recs

        for r_idx in range(n_recs):
            rec_id = f"REC-{split_name.upper()}-{rec_counter:04d}"
            rec_counter += 1
            drv_id = drivers[r_idx % len(drivers)]
            psg_id = passengers[r_idx % len(passengers)]
            nav_id = nav_voices[r_idx % len(nav_voices)]
            n_seg_in_rec = base_per_rec + (1 if r_idx < remainder else 0)

            for local_i in range(n_seg_in_rec):
                # 约 42% 司机、21% 乘客（合称自然对话 63%）、37% 导航播报（非目标）
                roll = float(rng.random())
                if roll < 0.42:
                    role = "driver"
                    spk_id = drv_id
                    is_natural = 1
                elif roll < 0.63:
                    role = "passenger"
                    spk_id = psg_id
                    is_natural = 1
                else:
                    role = "nav_tts"
                    spk_id = nav_id
                    is_natural = 0

                # 约 11% 自然对话难例、14% 导航播报难例（扩大车厢信道变化范围）
                hard_prob = 0.11 if is_natural == 1 else 0.14
                hard_case = bool(rng.random() < hard_prob)
                snr_db = float(
                    rng.uniform(11.0, 22.0) if is_natural == 1 else rng.uniform(14.0, 26.0)
                )
                segments.append(
                    SegmentMetadata(
                        segment_id=f"SEG-{seg_counter:05d}",
                        recording_id=rec_id,
                        speaker_id=spk_id,
                        speaker_role=role,  # type: ignore[arg-type]
                        is_natural_speech=is_natural,
                        split=split_name,  # type: ignore[arg-type]
                        duration_sec=3.0,
                        snr_db=round(snr_db, 2),
                        hard_case=hard_case,
                        seed=master_seed + seg_counter * 31 + local_i,
                    )
                )
                seg_counter += 1

    verify_no_leakage(segments)
    return segments, profiles


def verify_no_leakage(segments: list[SegmentMetadata]) -> dict[str, object]:
    """严格校验 train / val / cal / test 之间不存在说话人或原始录音跨集泄漏。"""
    splits = ("train", "val", "cal", "test")
    spk_by_split: dict[str, set[str]] = {s: set() for s in splits}
    rec_by_split: dict[str, set[str]] = {s: set() for s in splits}
    counts = Counter(seg.split for seg in segments)

    sources: dict[str, str] = {}
    source_rows = 0
    seen_ids: set[str] = set()
    roles: dict[str, str] = {}
    for seg in segments:
        if seg.segment_id in seen_ids:
            raise ValueError(f"片段编号重复 {seg.segment_id}")
        seen_ids.add(seg.segment_id)
        if roles.setdefault(seg.speaker_id, seg.speaker_role) != seg.speaker_role:
            raise ValueError(f"说话人 {seg.speaker_id} 的身份不一致。")
        if seg.is_natural_speech != int(seg.speaker_role != "nav_tts"):
            raise ValueError(f"片段 {seg.segment_id} 的播报标签与角色不符。")
        source = getattr(seg, "source_sha256", None)
        if source:
            source_rows += 1
            if sources.setdefault(source, seg.split) != seg.split:
                raise ValueError(f"同一源录音跨集复用 {seg.segment_id}")
        spk_by_split[seg.split].add(seg.speaker_id)
        rec_by_split[seg.split].add(seg.recording_id)

    if source_rows and source_rows != len(segments):
        raise ValueError("仅部分片段有源录音指纹，无法核验全量隔离。")
    for i, s1 in enumerate(splits):
        for s2 in splits[i + 1 :]:
            spk_overlap = spk_by_split[s1] & spk_by_split[s2]
            rec_overlap = rec_by_split[s1] & rec_by_split[s2]
            if spk_overlap:
                raise AssertionError(
                    f"检测到说话人跨集泄漏 ({s1} vs {s2}): {sorted(spk_overlap)[:5]}"
                )
            if rec_overlap:
                raise AssertionError(
                    f"检测到原始录音跨集泄漏 ({s1} vs {s2}): {sorted(rec_overlap)[:5]}"
                )

    return {
        "total_segments": len(segments),
        "split_counts": dict(counts),
        "speakers_per_split": {s: len(spk_by_split[s]) for s in splits},
        "recordings_per_split": {s: len(rec_by_split[s]) for s in splits},
        "speaker_leakage_pairs": 0,
        "recording_leakage_pairs": 0,
        "source_hashes_verified": len(sources) if sources else None,
        "source_cross_split_count": 0 if sources else None,
    }
