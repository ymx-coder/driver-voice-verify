"""单独验证三秒计时所用样本、分母与提前退出分支，无需下载语音权重。"""

from __future__ import annotations

import hashlib
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from benchmark_speech import load_plan, measure  # noqa: E402
from generate_speech_samples import RATE, SECONDS, speech_plan  # noqa: E402


def test_complete_plan_and_audio_integrity(tmp_path):
    """模拟离线合成输出，检查注册与计时文件无重合，音频内容被替换时终止。"""
    rows = []
    for voice in speech_plan("中文桌面语音", "English voice"):
        for item in voice["items"]:
            path = tmp_path / Path(item["filename"]).with_suffix(".wav")
            pcm = (len(rows) + 1).to_bytes(2, "little") * (RATE * SECONDS)
            with wave.open(str(path), "wb") as fh:
                fh.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                fh.writeframes(pcm)
            rows.append(
                {
                    **item,
                    "voice": voice["name"],
                    "locale": voice["locale"],
                    "path": path.name,
                    "pcm_sha256": hashlib.sha256(pcm).hexdigest(),
                }
            )
    manifest = tmp_path / "speech_manifest.json"
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    refs, cases, _ = load_plan(tmp_path)
    assert len(refs) == 2 and len(cases) == 100
    assert [target for target, _ in cases] == ["zh", "en"] * 50
    assert set(refs.values()).isdisjoint(path for _, path in cases)
    cases[0][1].write_bytes(refs["zh"].read_bytes())
    with pytest.raises(ValueError, match="校验失败"):
        load_plan(tmp_path)
    manifest.write_text(json.dumps(rows[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="100 条测试"):
        load_plan(tmp_path)


@pytest.mark.parametrize("scored", [True, False])
def test_keep_early_returns_and_ignore_warmups(scored):
    """未产生分数与分数为零不同；预热与计时都必须禁用工单写入。"""
    calls = []

    def verify(*, driver_id, audio_path, create_review_ticket, decoder_backend):
        assert not create_review_ticket and decoder_backend == "pyav"
        calls.append(audio_path)
        return SimpleNamespace(cosine_similarity=0.0 if scored and driver_id == "en" else None)

    cases = [(lang, Path(str(i))) for i, lang in enumerate(["zh", "en"] * 5)]
    output = measure(SimpleNamespace(verify_segment_file=verify), cases)
    assert len(calls) == 15
    assert output["samples"] == 10 and output["warmups"] == 5
    assert output["completed"] == (5 if scored else 0)
    assert ("p95" in output["completed_ms"]) is scored
    assert "p95" in output["all_ms"]
    assert [row["sample"] for row in output["traces"]] == [str(i) for i in range(10)]
