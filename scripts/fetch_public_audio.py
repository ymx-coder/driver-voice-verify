"""抓取公开开源多说话人中文语音（AISHELL-1, Apache-2.0）与多音色神经导航播报（edge-tts），
构建 5,973 条叠加模拟车厢声学的音频片段、20 条模拟多段行程录音与 100 条 3 秒测速样本。

开源合规与实验纪律：
1. 自然对话（司机与乘客）：全部来自公开 Apache-2.0 语料 shenyunhang/AISHELL-1（120 名真实中文说话人，16 kHz 单声道 WAV）；
2. 非目标导航播报：采用 14 个不同的中文神经语音音色（edge-tts），按音色严格隔离于 train / val / cal / test，测试集音色训练期完全未见；
3. 同分布车厢噪声：自然对话与导航播报叠加相同分布的 6–18 dB 车厢路噪/发动机低频噪声，杜绝 SNR 捷径泄漏；
4. 严格分组防泄漏：按说话人与录音编号划分（train=3473, val=750, cal=750, test=1000），跨集说话人/录音泄漏严格为 0。
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import sys
import tempfile
import time
import urllib.request
import uuid
import wave
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import av
import numpy as np
from scipy.signal import butter, sosfilt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from driver_voice_verify.audio.features import extract_log_mel  # noqa: E402
from driver_voice_verify.data.labeled import FileSegment  # noqa: E402
from driver_voice_verify.data.splitter import verify_no_leakage  # noqa: E402

SAMPLE_RATE = 16_000
TARGET_SAMPLES = 3 * SAMPLE_RATE
HF_BASE = "https://huggingface.co"
AISHELL_REPO = "shenyunhang/AISHELL-1"
DEFAULT_CACHE_ROOT = Path.home() / ".cache" / "driver-voice-verify"

# 严格按说话人与音色隔离的四分划分（总计 5,973 段：3473 + 750 + 750 + 1000）
SPLIT_SPECS = {
    "train": {
        "n_drivers": 35,
        "utts_per_driver": 32,       # 1120
        "n_passengers": 35,
        "utts_per_passenger": 32,    # 1120 -> natural=2240
        "nav_total": 1233,           # total=3473
        "nav_voices": [
            "zh-CN-XiaoxiaoNeural",
            "zh-CN-YunxiNeural",
            "zh-CN-YunjianNeural",
            "zh-CN-YunxiaNeural",
            "zh-CN-liaoning-XiaobeiNeural",
            "zh-TW-HsiaoYuNeural",
            "zh-HK-HiuGaaiNeural",
        ],
        "unique_tts_per_voice": 8,
    },
    "val": {
        "n_drivers": 8,
        "utts_per_driver": 30,       # 240
        "n_passengers": 8,
        "utts_per_passenger": 30,    # 240 -> natural=480
        "nav_total": 270,            # total=750
        "nav_voices": [
            "zh-CN-XiaoyiNeural",
            "zh-TW-YunJheNeural",
        ],
        "unique_tts_per_voice": 8,
    },
    "cal": {
        "n_drivers": 8,
        "utts_per_driver": 30,       # 240
        "n_passengers": 8,
        "utts_per_passenger": 30,    # 240 -> natural=480
        "nav_total": 270,            # total=750
        "nav_voices": [
            "zh-CN-shaanxi-XiaoniNeural",
            "zh-HK-WanLungNeural",
        ],
        "unique_tts_per_voice": 8,
    },
    "test": {
        "n_drivers": 9,
        "utts_per_driver": 38,       # 342
        "n_passengers": 9,
        "utts_per_passenger": 30,    # 270 (+2 extra on first passenger = 272) -> natural=614
        "nav_total": 386,            # total=1000
        "nav_voices": [
            "zh-CN-YunyangNeural",
            "zh-TW-HsiaoChenNeural",
            "zh-HK-HiuMaanNeural",
        ],
        "unique_tts_per_voice": 8,
    },
}

NAV_TEMPLATES = [
    "前方{d}米{turn}，进入{road}。",
    "请注意，前方{d}米有{alert}，当前路段限速{spd}公里。",
    "您已偏离规划路线，正在为您重新规划最优路径，请沿当前车道直行{d}米。",
    "前方{road}车多缓行，预计拥堵{m}分钟，建议保持安全车距。",
    "请在前方红绿灯路口靠{side}车道行驶，准备{turn}进入{road}。",
    "前方{d}米驶出高架，请提前并线至最右侧车道，注意后方来车。",
    "已进入{road}，请沿主路直行约{k}公里，途经{m}个信号灯。",
    "前方{d}米有区间测速，终点距您{k}公里，请控制车速不要超过{spd}公里。",
    "导航提示，前方即将通过{road}立交桥，请沿右侧匝道行驶。",
    "前方{d}米到达乘客上车点附近，请注意观察路边安全停靠位置。",
    "当前路线已为您节省{m}分钟，前方{d}米{turn}后继续直行。",
    "注意前方急转弯与礼让行人，减速慢行通过{road}路口。",
    "前方收费站请走左侧ETC车道，保持车距并注意限速提示。",
    "即将到达目的地附近，本次导航即将结束，请提醒乘客携带随身物品。",
    "系统检测到前方{road}发生事故占用右侧车道，建议从左侧车道绕行。",
]
NAV_DISTANCES = ["一百", "两百", "三百", "四百", "五百", "六百", "八百", "一千"]
NAV_TURNS = ["右转", "左转", "掉头", "靠右驶入辅路", "靠左进入主路", "向右前方行驶"]
NAV_ROADS = [
    "北四环中路", "长安大道", "中关村南大街", "京沪高速联络线", "建国门外大街",
    "世纪大道", "中山北路", "延安高架路", "深南大道", "滨海大道",
    "机场高速", "天府大道", "龙翔大道", "江南大道", "解放西路",
]
NAV_ALERTS = ["闯红灯拍照", "违章监控拍照", "流动测速", "应急车道抓拍", "公交专用道监控", "礼让行人抓拍"]
NAV_SPEEDS = ["四十", "五十", "六十", "七十", "八十", "一百"]


def build_nav_sentence(seed_idx: int) -> str:
    tpl = NAV_TEMPLATES[seed_idx % len(NAV_TEMPLATES)]
    return tpl.format(
        d=NAV_DISTANCES[(seed_idx * 3 + 1) % len(NAV_DISTANCES)],
        turn=NAV_TURNS[(seed_idx * 5 + 2) % len(NAV_TURNS)],
        road=NAV_ROADS[(seed_idx * 7 + 3) % len(NAV_ROADS)],
        alert=NAV_ALERTS[(seed_idx * 11 + 4) % len(NAV_ALERTS)],
        spd=NAV_SPEEDS[(seed_idx * 2 + 5) % len(NAV_SPEEDS)],
        m=str(2 + (seed_idx % 9)),
        side="左" if seed_idx % 2 == 0 else "右",
        k=str(1 + (seed_idx % 6)),
    )


def _hf_get_json(path_url: str) -> Any:
    req = urllib.request.Request(path_url, headers={"User-Agent": "DriverVoiceVerifyPublicFetcher/1.0"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=25) as resp:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 16 * 1024 * 1024:
                        raise ValueError("HF JSON 响应超过 16MB 上限。")
                    chunks.append(chunk)
                return json.loads(b"".join(chunks).decode("utf-8"))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError("Unreachable")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _cache_manifest_path(raw_root: Path) -> Path:
    return raw_root / "cache_manifest.json"


def _load_cache_manifest(raw_root: Path) -> dict[str, Any]:
    path = _cache_manifest_path(raw_root)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, json.JSONDecodeError):
            pass
    return {}


def _save_cache_manifest(raw_root: Path, manifest: dict[str, Any]) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)
    path = _cache_manifest_path(raw_root)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")
    tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _cache_entry_valid(
    manifest: dict[str, Any], key: str, path: Path, identity: dict[str, Any]
) -> bool:
    """缓存复用必须同时满足：身份字段一致且文件内容哈希与记录一致（不只看大小）。"""
    entry = manifest.get(key)
    if not isinstance(entry, dict) or not path.is_file():
        return False
    if any(entry.get(field) != value for field, value in identity.items()):
        return False
    return entry.get("sha256") == _sha256_file(path)


def _download_file(url: str, dst: Path) -> Path:
    """无条件从给定 URL 下载并原子替换；是否复用缓存由调用方按身份+哈希判定。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "DriverVoiceVerifyPublicFetcher/1.0"})
    for attempt in range(5):
        tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.part")
        try:
            total = 0
            with urllib.request.urlopen(req, timeout=30) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > 64 * 1024 * 1024:
                        raise ValueError("下载文件超过 64MB 上限。")
                    out.write(chunk)
            if total < 2000:
                raise ValueError(f"Downloaded file too small: {total}")
            tmp.replace(dst)
            return dst
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == 4:
                raise
            time.sleep(1.2 * (attempt + 1))
    return dst


def _decode_to_16k_float32(path: Path) -> np.ndarray:
    """使用 PyAV 进程内 FFmpeg C 库将任意 WAV/MP3 解码为 16 kHz 单声道 float32。"""
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError(f"音频文件超过 64MB 上限: {path.name}")
    chunks: list[np.ndarray] = []
    total_samples = 0
    with av.open(str(path)) as container:
        stream = next(s for s in container.streams if s.type == "audio")
        resampler = av.AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        for frame in container.decode(stream):
            for out_frame in resampler.resample(frame):
                arr = out_frame.to_ndarray().reshape(-1).astype(np.float32)
                total_samples += len(arr)
                if total_samples > 60 * SAMPLE_RATE:
                    raise ValueError(f"音频时长超过 60 秒上限: {path.name}")
                chunks.append(arr)
        for out_frame in resampler.resample(None):
            arr = out_frame.to_ndarray().reshape(-1).astype(np.float32)
            total_samples += len(arr)
            if total_samples > 60 * SAMPLE_RATE:
                raise ValueError(f"音频时长超过 60 秒上限: {path.name}")
            chunks.append(arr)
    if not chunks:
        return np.zeros(TARGET_SAMPLES, dtype=np.float32)
    pcm = np.concatenate(chunks, axis=0)
    return np.clip(pcm, -1.0, 1.0)


def _write_wav_16k(path: Path, pcm: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(pcm, -0.99, 0.99)
    int16 = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(int16.tobytes())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trim_or_pad_speech(pcm: np.ndarray, target_len: int, rng: np.random.Generator) -> np.ndarray:
    """保留核心有效语音段并规整至 3.0 秒（截取能量最高的连续窗口或双侧小静音填充）。"""
    if len(pcm) == target_len:
        return pcm.copy()
    if len(pcm) > target_len:
        # 滑动找能量最高窗口（随机微移避免固定对齐偏差）
        hop = SAMPLE_RATE // 4
        best_start = 0
        best_e = -1.0
        for s in range(0, len(pcm) - target_len + 1, hop):
            e = float(np.mean(pcm[s : s + target_len] ** 2))
            if e > best_e:
                best_e = e
                best_start = s
        jitter = int(rng.integers(-SAMPLE_RATE // 10, SAMPLE_RATE // 10 + 1))
        start = max(0, min(len(pcm) - target_len, best_start + jitter))
        return pcm[start : start + target_len].copy()
    # 短于 3 秒：左右加入自然短静音，居中放置真实语音，不循环复制伪造波形
    pad_total = target_len - len(pcm)
    left = int(rng.integers(0, pad_total + 1))
    right = pad_total - left
    return np.pad(pcm, (left, right), mode="constant").astype(np.float32)


def _generate_cabin_noise(length: int, rng: np.random.Generator) -> np.ndarray:
    """生成逼真的网约车行驶车厢背景噪声（发动机低频轰鸣 + 胎噪/风噪粉红谱 + 空调中频底噪）。"""
    white = rng.standard_normal(length).astype(np.float64)
    sos_low = butter(4, [45.0, 260.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    sos_road = butter(4, [260.0, 3600.0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    engine = sosfilt(sos_low, white)
    road = sosfilt(sos_road, white)
    # 发动机低频周期微调制
    t = np.arange(length, dtype=np.float64) / SAMPLE_RATE
    f_eng = float(rng.uniform(52.0, 96.0))
    rpm_hum = 0.25 * np.sin(2.0 * math.pi * f_eng * t + float(rng.uniform(0, 6.28)))
    noise = 0.62 * engine + 0.35 * road + 0.10 * rpm_hum
    noise /= max(float(np.sqrt(np.mean(noise**2))), 1e-6)
    return noise.astype(np.float32)


def _apply_cabin_acoustics(
    pcm: np.ndarray,
    *,
    role: str,
    snr_db: float,
    hard_case: bool,
    rng: np.random.Generator,
) -> np.ndarray:
    """施加真实车厢声学与同分布信噪比混合：
    - driver / passenger / nav_tts 全部使用相同的 6–18 dB 车厢底噪分布，杜绝 SNR 捷径；
    - nav_tts 模拟车机/手机小扬声器频响（带通 + 轻度动态压缩 + 25% 软提示音），
      hard_case 时放宽频响或对自然人声加入窄带/后排反射增加真实难度。
    """
    sig = pcm.astype(np.float64).copy()
    rms_in = max(float(np.sqrt(np.mean(sig**2))), 1e-5)
    sig /= rms_in

    if role == "nav_tts":
        # 车载小扬声器 / 手机外放信道响应 + 轻度响度压缩
        lo = float(rng.uniform(220.0, 320.0)) if hard_case else float(rng.uniform(340.0, 480.0))
        hi = float(rng.uniform(4400.0, 5600.0)) if hard_case else float(rng.uniform(3100.0, 3900.0))
        sos_spk = butter(4, [lo, hi], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        sig = sosfilt(sos_spk, sig)
        # 车机扬声器轻度动态压缩（播报语音峰均比略低）
        drive = 1.35 if hard_case else 2.1
        sig = np.tanh(drive * sig) / drive
        # 仅 25% 导航播报带短柔和提示音，防止模型仅靠听“叮咚”作弊
        if not hard_case and rng.random() < 0.25 and len(sig) > int(0.35 * SAMPLE_RATE):
            t_chime = np.arange(int(0.18 * SAMPLE_RATE), dtype=np.float64) / SAMPLE_RATE
            env = np.exp(-16.0 * t_chime) * np.sin(math.pi * t_chime / 0.18)
            chime = 0.22 * env * np.sin(2.0 * math.pi * float(rng.uniform(820.0, 1180.0)) * t_chime)
            sig[: len(chime)] += chime
    elif role == "passenger":
        # 后排乘客距离麦克风较远：轻度早期反射 + 轻微高频滚降
        lo = float(rng.uniform(110.0, 220.0)) if hard_case else float(rng.uniform(75.0, 130.0))
        hi = float(rng.uniform(3600.0, 4500.0)) if hard_case else float(rng.uniform(5800.0, 7400.0))
        sos_psg = butter(3, [lo, hi], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        sig = sosfilt(sos_psg, sig)
        delay = int(rng.integers(140, 340))
        if delay < len(sig):
            sig[delay:] += float(rng.uniform(0.12, 0.24)) * sig[:-delay]
    else:
        # 司机主驾位近讲麦克风；难例模拟车窗微开/免提窄带 coloration
        lo = float(rng.uniform(220.0, 320.0)) if hard_case else float(rng.uniform(65.0, 110.0))
        hi = float(rng.uniform(3500.0, 4400.0)) if hard_case else float(rng.uniform(6400.0, 7600.0))
        sos_drv = butter(3, [lo, hi], btype="bandpass", fs=SAMPLE_RATE, output="sos")
        sig = sosfilt(sos_drv, sig)

    # 统一按目标 SNR 叠加同分布车厢噪声
    sig_rms = max(float(np.sqrt(np.mean(sig**2))), 1e-5)
    sig = sig / sig_rms * 0.16
    noise = _generate_cabin_noise(len(sig), rng).astype(np.float64)
    noise_rms = 0.16 / (10.0 ** (snr_db / 20.0))
    mixed = sig + noise * noise_rms
    peak = max(float(np.max(np.abs(mixed))), 1e-5)
    if peak > 0.92:
        mixed = mixed * (0.92 / peak)
    return mixed.astype(np.float32)


def _resolve_aishell_revision() -> str:
    """把 main 解析为不可变 commit SHA，后续 tree/resolve 全部绑定该 revision。"""
    info = _hf_get_json(f"{HF_BASE}/api/datasets/{AISHELL_REPO}")
    revision = info.get("sha") if isinstance(info, dict) else None
    if not revision or not isinstance(revision, str):
        raise RuntimeError("无法从 HuggingFace API 解析 AISHELL-1 的 commit SHA，拒绝按 main 拉取。")
    return revision


def _load_aishell_index(raw_root: Path) -> tuple[dict[str, Any], str | None]:
    """读取说话人索引，兼容旧格式（无 revision）与新格式（{revision, splits}）。"""
    cache_index = raw_root / "aishell1_index.json"
    data = json.loads(cache_index.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "splits" in data:
        return data["splits"], data.get("revision")
    return data, None


def fetch_aishell1_speakers(raw_root: Path) -> dict[str, list[dict[str, Any]]]:
    """从 HuggingFace shenyunhang/AISHELL-1 按划分拉取 120 名真实中文说话人音频。

    上游身份绑定：先把 main 解析为 commit SHA，目录列表与文件下载全部使用该
    revision 并写入索引；缓存复用须身份（repo/revision/相对路径）与内容哈希
    同时与 cache_manifest.json 一致，仅大小合格不再复用。
    """
    cache_index = raw_root / "aishell1_index.json"
    cached_revision = None
    if cache_index.is_file():
        _cached_selected, cached_revision = _load_aishell_index(raw_root)
    if cached_revision is not None:
        selected, revision = _cached_selected, cached_revision
    else:
        # 旧索引无 revision：不得把当前 revision 绑到旧 selected，重新列目录生成。
        if cache_index.is_file():
            print("[AISHELL-1] 旧索引无 revision，丢弃并按当前 revision 重新生成。", flush=True)
        revision = _resolve_aishell_revision()
        print(f"[AISHELL-1] 正在读取公开说话人目录列表（revision={revision}）...", flush=True)
        train_spks = _hf_get_json(
            f"{HF_BASE}/api/datasets/{AISHELL_REPO}/tree/{revision}/data_aishell/wav/train"
        )
        dev_spks = _hf_get_json(
            f"{HF_BASE}/api/datasets/{AISHELL_REPO}/tree/{revision}/data_aishell/wav/dev"
        )
        test_spks = _hf_get_json(
            f"{HF_BASE}/api/datasets/{AISHELL_REPO}/tree/{revision}/data_aishell/wav/test"
        )

        pool = {
            "train": [s["path"] for s in train_spks[:70]],
            "val": [s["path"] for s in dev_spks[:16]],
            "cal": [s["path"] for s in dev_spks[16:32]],
            "test": [s["path"] for s in test_spks[:18]],
        }

        selected = {}

        def _list_spk_files(spk_path: str, need: int) -> tuple[str, list[str]]:
            items = _hf_get_json(
                f"{HF_BASE}/api/datasets/{AISHELL_REPO}/tree/{revision}/{spk_path}"
            )
            wavs = sorted(x["path"] for x in items if x["path"].endswith(".wav"))
            return spk_path, wavs[:need]

        with ThreadPoolExecutor(max_workers=12) as ex:
            for split, spk_paths in pool.items():
                spec = SPLIT_SPECS[split]
                n_drv = spec["n_drivers"]
                selected[split] = []
                futs = []
                for idx, sp in enumerate(spk_paths):
                    role = "driver" if idx < n_drv else "passenger"
                    need = spec["utts_per_driver"] if role == "driver" else spec["utts_per_passenger"]
                    if split == "test" and role == "passenger" and idx == n_drv:
                        need += 2  # 补齐 test 自然对话至 614 条
                    futs.append((role, ex.submit(_list_spk_files, sp, need)))
                for role, fut in futs:
                    sp_path, wavs = fut.result()
                    spk_code = Path(sp_path).name
                    selected[split].append(
                        {"speaker_id": f"AISHELL_{spk_code}", "role": role, "wav_paths": wavs}
                    )
        raw_root.mkdir(parents=True, exist_ok=True)
        cache_index.write_text(
            json.dumps({"revision": revision, "splits": selected}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    # 并发下载全部真实 AISHELL-1 WAV；复用须过身份+哈希校验。
    manifest = _load_cache_manifest(raw_root)
    tasks: list[tuple[str, Path, str, dict[str, Any]]] = []
    for split_rows in selected.values():
        for spk in split_rows:
            for rel_path in spk["wav_paths"]:
                url = f"{HF_BASE}/datasets/{AISHELL_REPO}/resolve/{revision}/{rel_path}"
                dst = raw_root / "aishell1" / Path(rel_path).parent.name / Path(rel_path).name
                key = f"aishell1/{Path(rel_path).parent.name}/{Path(rel_path).name}"
                identity = {
                    "kind": "aishell1",
                    "repo": AISHELL_REPO,
                    "revision": revision,
                    "rel_path": rel_path,
                }
                tasks.append((url, dst, key, identity))

    to_fetch = [
        (u, p, k, ident)
        for u, p, k, ident in tasks
        if not _cache_entry_valid(manifest, k, p, ident)
    ]
    already = len(tasks) - len(to_fetch)
    print(
        f"[AISHELL-1] 共需 {len(tasks)} 条真实中文人声 WAV"
        f"（身份+哈希校验通过的缓存 {already} 条，待下载 {len(to_fetch)} 条）...",
        flush=True,
    )
    if to_fetch:
        t0 = time.perf_counter()
        done = already
        with ThreadPoolExecutor(max_workers=16) as ex:
            futs = [ex.submit(_download_file, u, p) for u, p, _, _ in to_fetch]
            for fut in as_completed(futs):
                fut.result()
                done += 1
                if done % 300 == 0 or done == len(tasks):
                    print(
                        f"  [AISHELL-1] 进度 {done}/{len(tasks)} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
    for _, path, key, identity in tasks:
        manifest[key] = {**identity, "sha256": _sha256_file(path), "size": path.stat().st_size}
    manifest["_aishell_revision"] = revision
    _save_cache_manifest(raw_root, manifest)
    return selected


NAV_RATES = ["-5%", "+0%", "+5%", "+10%"]
# 底音池大小是数据版本的一部分：分配用 (n_idx // 音色数) % 池长，池长变化即
# 改变全部导航片段的底音分配。默认每音色 8 条仅为新生成下限；已交付数据
# 每音色 11–30 条，须从已有 segments 清单恢复池长或显式指定后重放。
DEFAULT_NAV_CLIPS_PER_VOICE = 8


def _nav_voice_base_offset(split: str, voice: str) -> int:
    """文本种子基偏移：按默认池长 8 的历史顺序计算，扩池不改变已有底音文本。"""
    offset = 0
    for spec_split, spec in SPLIT_SPECS.items():
        for v in spec["nav_voices"]:
            if spec_split == split and v == voice:
                return offset
            offset += DEFAULT_NAV_CLIPS_PER_VOICE
    raise ValueError(f"未知导航音色 {split}/{voice}")


def nav_job_spec(split: str, voice: str, index: int) -> tuple[str, str]:
    """第 index 条底音的 (文本, 语速)，与池长无关、可独立复现。"""
    text = build_nav_sentence(_nav_voice_base_offset(split, voice) + index)
    return text, NAV_RATES[index % len(NAV_RATES)]


def _discover_nav_pool_size(vdir: Path) -> int:
    """发现缓存中从 nav_000 起连续存在的底音数（>2000 字节才算有效）。"""
    count = 0
    while True:
        path = vdir / f"nav_{count:03d}.mp3"
        if path.is_file() and path.stat().st_size > 2000:
            count += 1
        else:
            return count


def infer_nav_pool_sizes_from_segments(segments_path: Path) -> dict[str, dict[str, int]] | None:
    """从已有 segments.jsonl 按 (split, 音色) 统计 distinct source_sha256 恢复池长。"""
    if not segments_path.is_file():
        return None
    voice_by_id = {
        f"NAV_{voice.replace('-', '_')}": (split, voice)
        for split, spec in SPLIT_SPECS.items()
        for voice in spec["nav_voices"]
    }
    sources: dict[str, dict[str, set[str]]] = {split: {} for split in SPLIT_SPECS}
    for line in segments_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("speaker_role") != "nav_tts" or not row.get("source_sha256"):
            continue
        mapped = voice_by_id.get(row.get("speaker_id", ""))
        if mapped is None:
            continue
        split, voice = mapped
        sources[split].setdefault(voice, set()).add(row["source_sha256"])
    result = {
        split: {voice: len(hashes) for voice, hashes in voices.items()}
        for split, voices in sources.items()
        if voices
    }
    return result or None


def _resolve_pool_sizes(
    raw_root: Path,
    *,
    nav_clips_per_voice: int | None = None,
    pool_sizes: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, int]]:
    """池长优先级：显式 pool_sizes > nav_clips_per_voice > 缓存已有连续底音 > 默认 8。"""
    resolved: dict[str, dict[str, int]] = {}
    for split, spec in SPLIT_SPECS.items():
        resolved[split] = {}
        for voice in spec["nav_voices"]:
            if pool_sizes and voice in pool_sizes.get(split, {}):
                count = int(pool_sizes[split][voice])
            elif nav_clips_per_voice is not None:
                count = int(nav_clips_per_voice)
            else:
                discovered = _discover_nav_pool_size(raw_root / "nav_tts" / split / voice)
                count = max(DEFAULT_NAV_CLIPS_PER_VOICE, discovered)
            if count < 1:
                raise ValueError(f"导航底音池大小必须为正：{split}/{voice}={count}")
            resolved[split][voice] = count
    return resolved


async def _synth_edge_tts_one(text: str, voice: str, rate: str, dst: Path, sem: asyncio.Semaphore) -> Path:
    """无条件按 (文本, 音色, 语速) 合成并原子替换；复用判定由调用方做身份校验。"""
    dst.parent.mkdir(parents=True, exist_ok=True)
    async with sem:
        for attempt in range(8):
            try:
                tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.part")
                import edge_tts

                comm = edge_tts.Communicate(text=text, voice=voice, rate=rate)
                await asyncio.wait_for(comm.save(str(tmp)), timeout=25.0)
                if tmp.stat().st_size < 1500:
                    raise ValueError("TTS clip too small")
                if tmp.stat().st_size > 64 * 1024 * 1024:
                    raise ValueError("TTS clip 超过 64MB 上限")
                tmp.replace(dst)
                await asyncio.sleep(0.15)
                return dst
            except Exception:
                if attempt == 7:
                    raise
                await asyncio.sleep(2.0 * (attempt + 1))
    return dst


def fetch_navigation_tts_clips(
    raw_root: Path,
    *,
    nav_clips_per_voice: int | None = None,
    pool_sizes: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, list[Path]]]:
    """按划分隔离的 14 种中文神经语音合成真实导航播报音频池。

    池长可配置/可从已有清单恢复（见 _resolve_pool_sizes）；缓存复用须
    (文本, 音色, 语速) 身份与内容哈希同时与 cache_manifest.json 一致。
    """
    nav_root = raw_root / "nav_tts"
    resolved = _resolve_pool_sizes(
        raw_root, nav_clips_per_voice=nav_clips_per_voice, pool_sizes=pool_sizes
    )
    manifest = _load_cache_manifest(raw_root)
    jobs: list[tuple[str, str, str, Path, str, dict[str, Any]]] = []
    for split, spec in SPLIT_SPECS.items():
        for voice in spec["nav_voices"]:
            for j in range(resolved[split][voice]):
                text, rate = nav_job_spec(split, voice, j)
                dst = nav_root / split / voice / f"nav_{j:03d}.mp3"
                key = f"nav_tts/{split}/{voice}/nav_{j:03d}.mp3"
                identity = {
                    "kind": "edge_tts",
                    "split": split,
                    "voice": voice,
                    "text": text,
                    "rate": rate,
                }
                jobs.append((text, voice, rate, dst, key, identity))

    pending = [
        job for job in jobs if not _cache_entry_valid(manifest, job[4], job[3], job[5])
    ]
    already = len(jobs) - len(pending)
    print(
        f"[Edge-TTS 导航播报] 共需 {len(jobs)} 条神经语音播报"
        f"（身份+哈希校验通过的缓存 {already} 条，待合成 {len(pending)} 条）...",
        flush=True,
    )

    async def _run_all() -> None:
        sem = asyncio.Semaphore(3)
        if not pending:
            return
        t0 = time.perf_counter()
        coros = [_synth_edge_tts_one(t, v, r, p, sem) for t, v, r, p, _, _ in pending]
        completed = already
        for fut in asyncio.as_completed(coros):
            await fut
            completed += 1
            if completed % 40 == 0 or completed == len(jobs):
                print(
                    f"  [Edge-TTS] 进度 {completed}/{len(jobs)} ({time.perf_counter() - t0:.1f}s)",
                    flush=True,
                )

    asyncio.run(_run_all())
    for _, _, _, path, key, identity in jobs:
        manifest[key] = {**identity, "sha256": _sha256_file(path), "size": path.stat().st_size}
    manifest["_nav_pool_sizes"] = resolved
    _save_cache_manifest(raw_root, manifest)
    return cached_navigation(raw_root, pool_sizes=resolved)


def cached_navigation(
    raw_root: Path,
    *,
    nav_clips_per_voice: int | None = None,
    pool_sizes: dict[str, dict[str, int]] | None = None,
) -> dict[str, dict[str, list[Path]]]:
    """离线校验导航底音池：池长可恢复/可配置，缺失或身份不符立即报错。

    未指定池长时使用缓存中实际存在的全部连续底音（不再截断到每音色 8 条），
    因此已交付数据的 11–30 条/音色底音池可被完整重放。cache_manifest.json
    存在时逐条核验 (文本, 音色, 语速) 身份与内容哈希；不存在时为旧缓存，
    仅校验存在性，调用方须在 summary 中标注身份未核验。
    """
    nav_root = raw_root / "nav_tts"
    resolved = _resolve_pool_sizes(
        raw_root, nav_clips_per_voice=nav_clips_per_voice, pool_sizes=pool_sizes
    )
    manifest = _load_cache_manifest(raw_root)
    voice_clips: dict[str, dict[str, list[Path]]] = {}
    for split, spec in SPLIT_SPECS.items():
        voice_clips[split] = {}
        for voice in spec["nav_voices"]:
            vdir = nav_root / split / voice
            expected_paths = [vdir / f"nav_{j:03d}.mp3" for j in range(resolved[split][voice])]
            missing = [
                p.name for p in expected_paths if not (p.is_file() and p.stat().st_size > 2000)
            ]
            if missing:
                raise FileNotFoundError(
                    f"导航音色缓存不完整 {split}/{voice}，缺失或损坏文件: {', '.join(missing)}"
                    f"（目标池长 {resolved[split][voice]}，请先 fetch 或调整池长）"
                )
            if manifest:
                for j, path in enumerate(expected_paths):
                    text, rate = nav_job_spec(split, voice, j)
                    key = f"nav_tts/{split}/{voice}/nav_{j:03d}.mp3"
                    identity = {
                        "kind": "edge_tts",
                        "split": split,
                        "voice": voice,
                        "text": text,
                        "rate": rate,
                    }
                    if key in manifest and not _cache_entry_valid(manifest, key, path, identity):
                        raise ValueError(
                            f"导航缓存身份/哈希不符 {key}（文本/音色/语速或内容已变化），"
                            "请重新 fetch 该底音。"
                        )
            voice_clips[split][voice] = expected_paths
    return voice_clips


def _remove_entry(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        import shutil

        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink(missing_ok=True)


def _swap_entries_atomically(
    staging_root: Path,
    target_root: Path,
    entry_names: list[str],
    backup_root: Path,
) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """将 staging 中的条目整体替换到目标目录，任一步失败回滚本目录。

    返回 (已发布条目, [(备份, 目标)])，供跨目录发布在第二目录失败时
    把第一目录一并回滚；备份保留在 backup_root，由调用方临时目录清理。
    """
    target_root.mkdir(parents=True, exist_ok=True)
    moved_backups: list[tuple[Path, Path]] = []
    published: list[Path] = []
    try:
        for name in entry_names:
            src = staging_root / name
            dst = target_root / name
            if dst.exists():
                bkp = backup_root / name
                bkp.parent.mkdir(parents=True, exist_ok=True)
                dst.rename(bkp)
                moved_backups.append((bkp, dst))
            if src.is_dir():
                src.rename(dst)
            else:
                os.replace(src, dst)
            published.append(dst)
    except Exception:
        _rollback_swap(published, moved_backups)
        raise
    return published, moved_backups


def _rollback_swap(published: list[Path], moved_backups: list[tuple[Path, Path]]) -> None:
    for dst in reversed(published):
        _remove_entry(dst)
    for bkp, dst in reversed(moved_backups):
        if bkp.exists() and not dst.exists():
            bkp.rename(dst)


def build_public_dataset(
    raw_root: Path,
    data_dir: Path,
    clips_root: Path,
    *,
    nav_clips_per_voice: int | None = None,
) -> dict[str, Any]:
    """获取缺少的原始文件后，调用与离线重放相同的生成器。

    未显式指定池长时优先从已有 data_dir/segments.jsonl 恢复已交付池长，
    保证重跑能复现已交付的底音分配，而不是退回默认每音色 8 条。
    """
    pool_sizes = None
    if nav_clips_per_voice is None:
        pool_sizes = infer_nav_pool_sizes_from_segments(Path(data_dir) / "segments.jsonl")
    fetch_aishell1_speakers(raw_root)
    fetch_navigation_tts_clips(
        raw_root, nav_clips_per_voice=nav_clips_per_voice, pool_sizes=pool_sizes
    )
    return render_cached_dataset(
        raw_root, data_dir, clips_root,
        nav_clips_per_voice=nav_clips_per_voice, pool_sizes=pool_sizes,
    )


def render_cached_dataset(
    raw_root: Path,
    data_dir: Path,
    clips_root: Path,
    *,
    nav_clips_per_voice: int | None = None,
    pool_sizes: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    """仅读取缓存，不请求网络。全部产物先在 staging 生成校验，再跨目录发布。

    底音池长决定导航片段的取模分配，是数据版本的一部分：未显式指定时先从
    目标 data_dir 已有 segments.jsonl 恢复已交付池长，其次用缓存实际底音数；
    summary 记录实际池长，与已有清单不一致时给出不可复现警告。
    """
    t0 = time.perf_counter()
    aishell_index, aishell_revision = _load_aishell_index(raw_root)
    existing_pool_sizes = infer_nav_pool_sizes_from_segments(Path(data_dir) / "segments.jsonl")
    effective_pool_sizes = pool_sizes
    if effective_pool_sizes is None and nav_clips_per_voice is None:
        effective_pool_sizes = existing_pool_sizes
    nav_clips_map = cached_navigation(
        raw_root, nav_clips_per_voice=nav_clips_per_voice, pool_sizes=effective_pool_sizes
    )
    actual_pool_sizes = {
        split: {voice: len(paths) for voice, paths in voices.items()}
        for split, voices in nav_clips_map.items()
    }
    cache_manifest = _load_cache_manifest(raw_root)
    cache_missing_entries = 0
    if cache_manifest:
        for split_rows in aishell_index.values():
            for spk in split_rows:
                for rel_path in spk["wav_paths"]:
                    key = f"aishell1/{Path(rel_path).parent.name}/{Path(rel_path).name}"
                    path = raw_root / "aishell1" / Path(rel_path).parent.name / Path(rel_path).name
                    identity = {
                        "kind": "aishell1",
                        "repo": AISHELL_REPO,
                        "revision": aishell_revision,
                        "rel_path": rel_path,
                    }
                    if key not in cache_manifest:
                        cache_missing_entries += 1
                    elif not _cache_entry_valid(cache_manifest, key, path, identity):
                        raise ValueError(f"AISHELL 缓存身份/哈希不符 {key}，请重新 fetch。")
        for split, voices in nav_clips_map.items():
            for voice, paths in voices.items():
                for j in range(len(paths)):
                    key = f"nav_tts/{split}/{voice}/nav_{j:03d}.mp3"
                    if key not in cache_manifest:
                        cache_missing_entries += 1
    cache_identity_verified = bool(cache_manifest) and cache_missing_entries == 0

    # 解码缓存（加速重复访问的导航底音）
    decoded_nav_cache: dict[Path, np.ndarray] = {}
    for split_dict in nav_clips_map.values():
        for paths in split_dict.values():
            for p in paths:
                decoded_nav_cache[p] = _decode_to_16k_float32(p)

    rng = np.random.default_rng(20261231)
    rows: list[FileSegment] = []
    # 记录用于构建测试集 20 条多段混合行程与 100 条测速样本的原始干净片段
    test_driver_clips: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    test_passenger_clips: list[tuple[str, str, np.ndarray]] = []
    test_nav_clips: list[tuple[str, str, np.ndarray]] = []

    data_dir = Path(data_dir)
    clips_root = Path(clips_root)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    clips_root.parent.mkdir(parents=True, exist_ok=True)

    with (
        tempfile.TemporaryDirectory(dir=data_dir.parent, prefix=".data_staging_") as data_tmp,
        tempfile.TemporaryDirectory(dir=clips_root.parent, prefix=".clips_staging_") as clips_tmp,
    ):
        data_tmp_path = Path(data_tmp)
        clips_tmp_path = Path(clips_tmp)
        stage_data = data_tmp_path / "payload"
        stage_clips = clips_tmp_path / "payload"
        sample_wavs_dir = stage_data / "sample_wavs"
        stage_data.mkdir(parents=True, exist_ok=True)
        stage_clips.mkdir(parents=True, exist_ok=True)
        sample_wavs_dir.mkdir(parents=True, exist_ok=True)

        # 预分配特征矩阵 [5973, 64, 149] float16
        total_expected = 5973
        feat_path = stage_data / "features.npy"
        feat_mem = np.lib.format.open_memmap(
            feat_path, mode="w+", dtype=np.float16, shape=(total_expected, 64, 149)
        )

        seg_counter = 0
        test_bench_candidates: list[dict[str, Any]] = []

        try:
            for split in ("train", "val", "cal", "test"):
                spec = SPLIT_SPECS[split]
                # 1) 真实自然对话片段（司机 + 乘客）
                for spk in aishell_index[split]:
                    spk_id = spk["speaker_id"]
                    role = spk["role"]
                    wav_paths = spk["wav_paths"]
                    # 每四句一组便于注册与探测，不代表真实录音会话。源文件指纹独立于分组。
                    for u_idx, rel_path in enumerate(wav_paths):
                        sess_idx = u_idx // 4 + 1
                        rec_id = f"REC-{split.upper()}-{spk_id}-S{sess_idx:02d}"
                        src_wav = (
                            raw_root / "aishell1" / Path(rel_path).parent.name / Path(rel_path).name
                        )
                        raw_pcm = _decode_to_16k_float32(src_wav)
                        seg_pcm = _trim_or_pad_speech(raw_pcm, TARGET_SAMPLES, rng)
                        # 自然对话与导航采用完全一致的 6–18 dB SNR 分布
                        snr_db = float(rng.uniform(6.0, 18.0))
                        hard_case = bool(rng.random() < 0.12)
                        mixed_pcm = _apply_cabin_acoustics(
                            seg_pcm, role=role, snr_db=snr_db, hard_case=hard_case, rng=rng
                        )

                        seg_id = f"SEG-{seg_counter + 1:05d}"
                        rel_clip = Path(split) / f"{seg_id}.wav"
                        sha = _write_wav_16k(stage_clips / rel_clip, mixed_pcm)
                        feat_mem[seg_counter] = extract_log_mel(
                            mixed_pcm, target_samples=TARGET_SAMPLES
                        ).astype(np.float16)

                        rows.append(
                            FileSegment(
                                segment_id=seg_id,
                                recording_id=rec_id,
                                speaker_id=spk_id,
                                speaker_role=role,
                                is_natural_speech=1,
                                split=split,
                                duration_sec=3.0,
                                hard_case=hard_case,
                                path=rel_clip.as_posix(),
                                start_sec=0.0,
                                end_sec=3.0,
                                sha256=sha,
                                source_sha256=hashlib.sha256(src_wav.read_bytes()).hexdigest(),
                            )
                        )
                        # 仅非注册会话（sess_idx >= 2）进入多段行程和测速候选
                        if split == "test" and sess_idx >= 2:
                            if role == "driver":
                                test_driver_clips.setdefault(spk_id, []).append(
                                    (seg_id, spk_id, raw_pcm)
                                )
                            else:
                                test_passenger_clips.append((seg_id, spk_id, raw_pcm))
                            test_bench_candidates.append(
                                {
                                    "segment_id": seg_id,
                                    "speaker_id": spk_id,
                                    "speaker_role": role,
                                    "clip_path": stage_clips / rel_clip,
                                }
                            )
                        seg_counter += 1

                # 2) 真实神经导航播报片段（按 split 隔离未见音色）
                nav_voices = spec["nav_voices"]
                nav_total = spec["nav_total"]
                for n_idx in range(nav_total):
                    voice = nav_voices[n_idx % len(nav_voices)]
                    voice_id = f"NAV_{voice.replace('-', '_')}"
                    clips_list = nav_clips_map[split][voice]
                    base_path = clips_list[(n_idx // len(nav_voices)) % len(clips_list)]
                    raw_nav = decoded_nav_cache[base_path]
                    seg_pcm = _trim_or_pad_speech(raw_nav, TARGET_SAMPLES, rng)
                    snr_db = float(rng.uniform(6.0, 18.0))
                    hard_case = bool(rng.random() < 0.14)
                    mixed_pcm = _apply_cabin_acoustics(
                        seg_pcm, role="nav_tts", snr_db=snr_db, hard_case=hard_case, rng=rng
                    )

                    # 相同底音反复加噪后仍然属于同一个原始录音组。
                    source_hash = hashlib.sha256(base_path.read_bytes()).hexdigest()
                    rec_id = f"NAV-{source_hash}"
                    seg_id = f"SEG-{seg_counter + 1:05d}"
                    rel_clip = Path(split) / f"{seg_id}.wav"
                    sha = _write_wav_16k(stage_clips / rel_clip, mixed_pcm)
                    feat_mem[seg_counter] = extract_log_mel(
                        mixed_pcm, target_samples=TARGET_SAMPLES
                    ).astype(np.float16)

                    rows.append(
                        FileSegment(
                            segment_id=seg_id,
                            recording_id=rec_id,
                            speaker_id=voice_id,
                            speaker_role="nav_tts",
                            is_natural_speech=0,
                            split=split,
                            duration_sec=3.0,
                            hard_case=hard_case,
                            path=rel_clip.as_posix(),
                            start_sec=0.0,
                            end_sec=3.0,
                            sha256=sha,
                            source_sha256=source_hash,
                        )
                    )
                    if split == "test":
                        if len(test_nav_clips) < 80:
                            test_nav_clips.append((seg_id, voice_id, raw_nav))
                        test_bench_candidates.append(
                            {
                                "segment_id": seg_id,
                                "speaker_id": voice_id,
                                "speaker_role": "nav_tts",
                                "clip_path": stage_clips / rel_clip,
                            }
                        )
                    seg_counter += 1
        finally:
            del feat_mem

        if seg_counter != total_expected:
            raise ValueError(f"生成片段总数异常：预期 {total_expected}，实际 {seg_counter}")
        integrity = verify_no_leakage(rows)

        # 发布前校验特征矩阵形状与有限值
        check_feat = np.load(feat_path, mmap_mode="r", allow_pickle=False)
        try:
            if check_feat.shape != (total_expected, 64, 149):
                raise ValueError(f"生成特征维度异常: {check_feat.shape}")
            for start in range(0, total_expected, 256):
                if not np.isfinite(check_feat[start : start + 256]).all():
                    raise ValueError("生成特征包含 NaN 或 Inf，已中止发布。")
        finally:
            del check_feat

        # 写入 segments.jsonl（FileSegment 标准格式，兼容 corpus.py 与 evaluate_segments.py）
        (stage_data / "segments.jsonl").write_text(
            "".join(r.model_dump_json(exclude_none=True) + "\n" for r in rows),
            encoding="utf-8",
        )

        # 导出 100 条真实 3 秒测速 WAV（60 司机 + 20 乘客 + 20 导航，均来自 test 独立探测段）
        drv_bench = [c for c in test_bench_candidates if c["speaker_role"] == "driver"][:60]
        psg_bench = [c for c in test_bench_candidates if c["speaker_role"] == "passenger"][:20]
        nav_bench = [c for c in test_bench_candidates if c["speaker_role"] == "nav_tts"][:20]
        bench_entries: list[dict[str, Any]] = []
        for idx, item in enumerate(drv_bench + psg_bench + nav_bench, start=1):
            dst = sample_wavs_dir / f"bench_3s_{idx:03d}.wav"
            dst.write_bytes(Path(item["clip_path"]).read_bytes())
            bench_entries.append(
                {
                    "segment_id": item["segment_id"],
                    "speaker_id": item["speaker_id"],
                    "speaker_role": item["speaker_role"],
                    "path": f"sample_wavs/{dst.name}",
                }
            )

        # 构造 20 条真实多事件混合行程录音（每条 16 秒，含 1 司机 + 2 导航 + 1 乘客 真实语音事件，同分布车厢噪声）
        driver_ids = sorted(test_driver_clips.keys())
        trip_entries: list[dict[str, Any]] = []
        for t_idx in range(20):
            drv_id = driver_ids[t_idx % len(driver_ids)]
            drv_pool = test_driver_clips[drv_id]
            drv_seg, _, drv_raw = drv_pool[(t_idx // len(driver_ids)) % len(drv_pool)]
            nav1_seg, nav1_id, nav1_raw = test_nav_clips[(t_idx * 2) % len(test_nav_clips)]
            nav2_seg, nav2_id, nav2_raw = test_nav_clips[(t_idx * 2 + 1) % len(test_nav_clips)]
            psg_seg, psg_id, psg_raw = test_passenger_clips[t_idx % len(test_passenger_clips)]

            trip_len = 16 * SAMPLE_RATE
            snr_db = float(rng.uniform(10.0, 16.0))
            trip_wav = _generate_cabin_noise(trip_len, rng) * (0.16 / (10.0 ** (snr_db / 20.0)))

            # 4 个清晰间隔的真实语音事件（每段 2.4 秒，间隔 1.3 秒静音让 Silero VAD 清晰切分）
            event_defs = [
                (0.6, 3.0, drv_id, "driver", 1, drv_raw, drv_seg),
                (4.3, 6.7, nav1_id, "nav_tts", 0, nav1_raw, nav1_seg),
                (8.0, 10.4, psg_id, "passenger", 1, psg_raw, psg_seg),
                (11.7, 14.1, nav2_id, "nav_tts", 0, nav2_raw, nav2_seg),
            ]
            gt_intervals: list[dict[str, Any]] = []
            for s_sec, e_sec, spk_id, role, is_nat, raw_clip, segment_id in event_defs:
                seg_len = int(round((e_sec - s_sec) * SAMPLE_RATE))
                seg_clean = _trim_or_pad_speech(raw_clip, seg_len, rng)
                # 仅施加信道特征（不叠加双倍噪声，因为整条行程已含统一车厢底噪）
                processed = _apply_cabin_acoustics(
                    seg_clean, role=role, snr_db=28.0, hard_case=False, rng=rng
                )
                left = int(round(s_sec * SAMPLE_RATE))
                trip_wav[left : left + seg_len] += processed
                gt_intervals.append(
                    {
                        "start_sec": s_sec,
                        "segment_id": segment_id,
                        "end_sec": e_sec,
                        "speaker_id": spk_id,
                        "speaker_role": role,
                        "is_natural_speech": is_nat,
                    }
                )
            peak = max(float(np.max(np.abs(trip_wav))), 1e-5)
            if peak > 0.95:
                trip_wav = trip_wav * (0.95 / peak)
            trip_file = sample_wavs_dir / f"mixed_trip_{t_idx + 1:02d}.wav"
            _write_wav_16k(trip_file, trip_wav)
            trip_entries.append(
                {
                    "trip_id": f"TRIP-{t_idx + 1:02d}",
                    "target_driver_id": drv_id,
                    "path": f"sample_wavs/{trip_file.name}",
                    "ground_truth_intervals": gt_intervals,
                }
            )

        manifest = {
            "audio_root": str(clips_root.resolve()),
            "benchmark_3s_wavs": bench_entries,
            "mixed_vad_eval_trips": trip_entries,
        }
        (stage_data / "sample_wavs_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        bench_ids = {entry["segment_id"] for entry in bench_entries}
        trip_ids = {
            event["segment_id"]
            for trip in trip_entries
            for event in trip["ground_truth_intervals"]
        }
        nav_sources_by_split = {
            split: len(
                {r.source_sha256 for r in rows if r.split == split and not r.is_natural_speech}
            )
            for split in ("train", "val", "cal", "test")
        }
        replay_warning = None
        if existing_pool_sizes is not None and existing_pool_sizes != actual_pool_sizes:
            replay_warning = (
                "本次导航底音池长与目标目录已有 segments 清单不一致，"
                "导航片段底音分配将不同于已交付数据，不能复现已交付 segments/WAV；"
                f"已有={existing_pool_sizes} 本次={actual_pool_sizes}"
            )
        summary = {
            "generated_at_utc": datetime.now(UTC).isoformat(),
            "data_source": {
                "natural_speech": "shenyunhang/AISHELL-1 (Apache-2.0, 120 real Mandarin Chinese speakers, 16kHz mono WAV)",
                "navigation_broadcast": "Microsoft Edge Neural TTS (14 distinct Chinese neural voices, strictly split across train/val/cal/test)",
                "cabin_noise": "Matched-SNR (6-18 dB) identical road+engine+HVAC cabin background noise across all classes (zero SNR shortcut)",
                "audio_root": str(clips_root.resolve()),
                "aishell_revision": aishell_revision,
            },
            "generation_seconds": round(time.perf_counter() - t0, 2),
            "integrity": integrity,
            "sample_wavs_count": len(bench_entries) + len(trip_entries),
            # 与已交付 summary 同字段：重放核验时间由 verify_public_sources 填写，
            # 生成时为 None，不再出现脚本不产生的字段。
            "source_replay_at_utc": None,
            "navigation_pool_sizes": actual_pool_sizes,
            "navigation_pool_total": sum(
                count for voices in actual_pool_sizes.values() for count in voices.values()
            ),
            "navigation_independent_sources_by_split": nav_sources_by_split,
            "navigation_allocation_note": (
                "导航片段按 (序号 // 音色数) % 底音池长 分配底音；池长变化即改变分配，"
                "复现已交付数据必须使用相同池长（可从已有 segments 清单恢复）。"
                "过滤率片段分母为复制片段数，独立底音数见 navigation_independent_sources_by_split。"
            ),
            "replay_warning": replay_warning,
            "cache_identity_verified": cache_identity_verified,
            "cache_missing_entries": cache_missing_entries,
            "cache_identity_note": (
                "cache_manifest.json 存在时缓存按身份+哈希核验；"
                "缺失时为旧缓存，底音身份（文本/音色/语速）未经核验。"
            ),
            "evidence_overlap": {
                "benchmark_segment_ids": len(bench_ids),
                "trip_event_segment_ids": len(trip_ids),
                "benchmark_trip_overlap_segment_ids": len(bench_ids & trip_ids),
                "note": (
                    "benchmark、trip 与片段级评测共用同一批 test 源片段，"
                    "三组结果不是相互独立的证据。"
                ),
            },
        }
        (stage_data / "dataset_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        # 跨两目录发布：clips 与 data 任一失败都回滚另一目录，避免 segments
        # 哈希与 clips 内容不对应。旧版合成归档先移入备份，全部成功后才随
        # 临时目录删除；清理失败不再让已发布数据以失败状态收场。
        stale_backups: list[tuple[Path, Path]] = []
        for stale in ("segments_5973.jsonl", "features_5973.npy", "speakers.json"):
            stale_path = data_dir / stale
            if stale_path.exists():
                backup = data_tmp_path / "stale_backup" / stale
                backup.parent.mkdir(parents=True, exist_ok=True)
                stale_path.rename(backup)
                stale_backups.append((backup, stale_path))
        clips_published: list[Path] = []
        clips_backups: list[tuple[Path, Path]] = []
        try:
            clips_published, clips_backups = _swap_entries_atomically(
                stage_clips,
                clips_root,
                ["train", "val", "cal", "test"],
                clips_tmp_path / "backup",
            )
            _swap_entries_atomically(
                stage_data,
                data_dir,
                [
                    "sample_wavs",
                    "features.npy",
                    "segments.jsonl",
                    "sample_wavs_manifest.json",
                    "dataset_summary.json",
                ],
                data_tmp_path / "backup",
            )
        except Exception:
            _rollback_swap(clips_published, clips_backups)
            for backup, stale_path in stale_backups:
                if backup.exists() and not stale_path.exists():
                    backup.rename(stale_path)
            raise

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT / "public_audio_raw",
        help="公开原始音频缓存目录（默认位于跨平台用户缓存目录，避免仓库大文件与硬编码盘符）",
    )
    parser.add_argument(
        "--clips-root",
        type=Path,
        default=DEFAULT_CACHE_ROOT / "public_audio_clips",
        help="5,973 条处理后 3 秒 WAV 音频根目录（供 FileSegment 与 CAM++ 读取）",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data",
        help="项目元数据与特征输出目录",
    )
    parser.add_argument(
        "--nav-clips-per-voice",
        type=int,
        default=None,
        help="每音色导航底音池大小（默认从已有 segments 清单恢复，其次缓存实际数，再次 8）",
    )
    args = parser.parse_args()
    if args.nav_clips_per_voice is not None and args.nav_clips_per_voice < 1:
        parser.error("--nav-clips-per-voice 必须为正整数")
    build_public_dataset(
        args.raw_root, args.data_dir, args.clips_root,
        nav_clips_per_voice=args.nav_clips_per_voice,
    )


if __name__ == "__main__":
    main()
