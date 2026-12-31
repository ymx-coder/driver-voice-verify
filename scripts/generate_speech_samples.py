"""在离线 Windows 电脑生成 100 条独立的延迟测试语音。

使用系统已安装的中文和英文桌面语音。合成读音仅检验推理路径的耗时，
不并入训练集、校准集或识别精度评测，也不作为真实司机录音。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

RATE = 16000
SECONDS = 3

# 不依赖命令行代码页传递中文。固定脚本只从临时 JSON 中读取句子和本地音色。
SYNTHESIS_COMMAND = r"""
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$spec = Get-Content -LiteralPath 'plan.json' -Encoding UTF8 -Raw | ConvertFrom-Json
$engine = New-Object System.Speech.Synthesis.SpeechSynthesizer
$format = [System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(
    16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,
    [System.Speech.AudioFormat.AudioChannel]::Mono
)
try {
    foreach ($voice in $spec) {
        try {
            $engine.SelectVoice($voice.name)
        } catch {
            $installed = ($engine.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name }) -join ', '
            throw ("Cannot select '{0}'. Installed voices: {1}" -f $voice.name, $installed)
        }
        foreach ($item in $voice.items) {
            $stream = New-Object System.IO.MemoryStream
            try {
                $engine.SetOutputToAudioStream($stream, $format)
                $engine.Speak($item.text)
                $engine.SetOutputToNull()
                $out = Join-Path -Path (Get-Location).Path -ChildPath $item.filename
                [System.IO.File]::WriteAllBytes($out, $stream.ToArray())
            } finally {
                $stream.Dispose()
            }
        }
    }
} finally {
    $engine.Dispose()
}
"""


def speech_plan(zh_voice: str, en_voice: str) -> list[dict]:
    """两种音色各固定 5×10 个组合，生成顺序和内容均不依赖模型输出。"""
    if not zh_voice.strip() or not en_voice.strip() or zh_voice == en_voice:
        raise ValueError("请分别指定中文和英文桌面音色。")
    zh_starts = ["师傅您好", "请您慢行", "路口有车", "还有一站", "快到了吧"]
    zh_ends = [
        "我在东门下车",
        "我在西门等人",
        "前面靠右停一下",
        "我去车站接人",
        "路边有人骑车",
        "我想从南门进",
        "麻烦您看下路牌",
        "我去机场取行李",
        "过桥以后再停",
        "下个路口左转",
    ]
    en_starts = ["Excuse me", "Good evening", "Hello there", "Just a moment", "By the way"]
    en_ends = [
        "I need the north gate",
        "I'll get out by the park",
        "let's take the next left",
        "please stop by the bridge",
        "there's a bike on our right",
        "I am meeting a friend",
        "my train leaves at seven",
        "please use the side street",
        "is this the last stop",
        "the station is nearby",
    ]
    voices = []
    for locale, name, phrases, reference in [
        (
            "zh",
            zh_voice,
            [f"{a}，{b}。" for a in zh_starts for b in zh_ends],
            "这是一段单独使用的注册样音。",
        ),
        (
            "en",
            en_voice,
            [f"{a}, {b}." for a in en_starts for b in en_ends],
            "This is a separate enrollment sample.",
        ),
    ]:
        items = [{"filename": f"{locale}-reference.pcm", "text": reference, "purpose": "reference"}]
        items.extend(
            {"filename": f"{locale}-{i:03d}.pcm", "text": text, "purpose": "benchmark"}
            for i, text in enumerate(phrases, 1)
        )
        voices.append({"locale": locale, "name": name, "items": items})
    return voices


def generate(output: Path, *, zh_voice: str, en_voice: str) -> None:
    executable = shutil.which("powershell.exe")
    if os.name != "nt" or not executable:
        raise RuntimeError("生成样本需要 Windows PowerShell 和已安装的 System.Speech 桌面音色。")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("语音样本目录应为空，避免改写已有录音。")
    output.parent.mkdir(parents=True, exist_ok=True)
    plan = speech_plan(zh_voice, en_voice)
    expected_total = sum(len(voice["items"]) for voice in plan)
    fingerprints: set[str] = set()
    manifest: list[dict[str, object]] = []
    # 先在同父目录临时区生成全部样本与清单并完成校验，再一次性发布，失败不残留半成品
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".speech_staging_") as scratch:
        root = Path(scratch)
        synth_dir = root / "synth"
        publish_dir = root / "publish"
        synth_dir.mkdir(parents=True, exist_ok=True)
        publish_dir.mkdir(parents=True, exist_ok=True)
        (synth_dir / "plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
        subprocess.run(
            [executable, "-NoProfile", "-NonInteractive", "-Command", SYNTHESIS_COMMAND],
            cwd=synth_dir,
            check=True,
            timeout=300,
        )
        for voice in plan:
            for item in voice["items"]:
                samples = (synth_dir / item["filename"]).read_bytes()
                if len(samples) % 2 or not any(samples):
                    raise ValueError("系统语音输出为空或 PCM 格式无效。")
                # 保留开头，超长裁切，短句尾部补静音。所有样本统一 16 kHz 单声道 3 秒。
                size = RATE * SECONDS * 2
                pcm = samples[:size].ljust(size, b"\x00")
                signature = hashlib.sha256(pcm).hexdigest()
                if signature in fingerprints:
                    raise ValueError("检测到相同的 3 秒音频，请检查系统语音设置。")
                fingerprints.add(signature)
                path = Path(item["filename"]).with_suffix(".wav")
                with wave.open(str(publish_dir / path), "wb") as fh:
                    fh.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    fh.writeframes(pcm)
                manifest.append(
                    {
                        "path": path.name,
                        "text": item["text"],
                        "purpose": item["purpose"],
                        "pcm_sha256": signature,
                        "voice": voice["name"],
                        "locale": voice["locale"],
                        "original_seconds": round(len(samples) / (RATE * 2), 4),
                        # 延迟样本构成披露：截断/补静音会改变 VAD 与过滤的实际工作量，
                        # 必须随清单记录，供 benchmark 报告引用，不得只报统一 3 秒。
                        "truncated": len(samples) > size,
                        "truncated_seconds": round(max(0, len(samples) - size) / (RATE * 2), 4),
                        "padded_silence_seconds": round(
                            max(0, size - len(samples)) / (RATE * 2), 4
                        ),
                        "retained_speech_seconds": round(min(len(samples), size) / (RATE * 2), 4),
                    }
                )
        if len(manifest) != expected_total:
            raise ValueError(f"生成样本总数不完整：预期 {expected_total}，实际 {len(manifest)}。")
        (publish_dir / "speech_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        # 校验全部文件完整写入后再原子发布到目标目录
        for entry in manifest:
            wav_file = publish_dir / str(entry["path"])
            if not wav_file.is_file() or wav_file.stat().st_size <= 44:
                raise ValueError(f"发布的 WAV 样本不完整: {wav_file.name}")
        if output.exists():
            if any(output.iterdir()):
                raise FileExistsError("语音样本目录在发布前被外部写入，已中止。")
            output.rmdir()
        publish_dir.rename(output)
    truncated = sum(1 for entry in manifest if entry["truncated"])
    padded = sum(1 for entry in manifest if float(entry["padded_silence_seconds"]) > 0)
    print(
        f"已生成 100 条 3 秒合成语音和 2 条独立注册样音，目录为 {output.resolve()}；"
        f"其中截断 {truncated} 条、尾部补静音 {padded} 条（逐条见 speech_manifest.json）。"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--zh-voice", default="Microsoft Huihui Desktop")
    parser.add_argument("--en-voice", default="Microsoft Zira Desktop")
    args = parser.parse_args()
    generate(args.output_dir, zh_voice=args.zh_voice, en_voice=args.en_voice)


if __name__ == "__main__":
    main()
