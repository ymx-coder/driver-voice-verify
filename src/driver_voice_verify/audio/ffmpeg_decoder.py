"""FFmpeg 音频安全解码封装：支持 PyAV (FFmpeg C 库进程内解码) 主路径与 ffmpeg CLI 子进程对照路径。

限制后缀、体积和录音时长。CLI 另外限制子进程等待时间，上传临时文件随用随清。
"""

from __future__ import annotations

import io
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

import av
import numpy as np

from driver_voice_verify.exceptions import AudioDecodeError, AudioValidationError

logger = logging.getLogger("driver_voice_verify.audio.ffmpeg")

ALLOWED_AUDIO_SUFFIXES: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".aac"}
)
DecoderBackend = Literal["pyav", "ffmpeg_cli"]


def validate_audio_path(path: Path, *, max_file_mb: float = 20.0) -> Path:
    """校验音频文件路径合法性、白名单扩展名与体积上限。"""
    resolved = Path(path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise AudioValidationError(f"音频文件不存在: {path}")
    suffix = resolved.suffix.lower()
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise AudioValidationError(
            f"不支持的音频格式: {suffix}，允许格式: {sorted(ALLOWED_AUDIO_SUFFIXES)}"
        )
    size_mb = resolved.stat().st_size / (1024 * 1024)
    if size_mb <= 0:
        raise AudioValidationError("音频文件为空。")
    if size_mb > max_file_mb:
        raise AudioValidationError(
            f"音频文件大小 {size_mb:.2f} MB 超过安全上限 {max_file_mb:.1f} MB。"
        )
    return resolved


def _decode_with_pyav_source(
    source: str | io.BytesIO,
    *,
    sample_rate: int,
    max_duration_seconds: float,
) -> np.ndarray:
    """直接调用 FFmpeg C 动态库（libavformat/libavcodec/libswresample）进程内解码，消除子进程拉起抖动。"""
    max_samples = int((max_duration_seconds + 0.05) * sample_rate)
    resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sample_rate)
    chunks: list[np.ndarray] = []
    collected = 0
    try:
        with av.open(source, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioDecodeError("媒体文件不包含有效音频流。")
            stream = audio_streams[0]
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    arr = resampled.to_ndarray().reshape(-1).astype(np.int16)
                    chunks.append(arr)
                    collected += len(arr)
                    if collected > max_samples:
                        raise AudioValidationError(
                            f"音频时长超过安全上限 {max_duration_seconds:.1f}s。"
                        )
            for resampled in resampler.resample(None):
                arr = resampled.to_ndarray().reshape(-1).astype(np.int16)
                chunks.append(arr)
                collected += len(arr)
    except AudioValidationError:
        raise
    except AudioDecodeError:
        raise
    except Exception as exc:
        raise AudioDecodeError(f"PyAV (FFmpeg C 库) 解码失败: {exc}") from exc

    if not chunks:
        raise AudioDecodeError("FFmpeg 解码输出为空音频。")
    samples_i16 = np.concatenate(chunks, axis=0)
    duration = len(samples_i16) / float(sample_rate)
    if duration > max_duration_seconds + 0.05:
        raise AudioValidationError(
            f"音频时长 {duration:.2f}s 超出允许上限 {max_duration_seconds:.1f}s。"
        )
    return np.clip(samples_i16.astype(np.float32) / 32768.0, -1.0, 1.0)


def _decode_with_ffmpeg_cli(
    safe_path: Path,
    *,
    sample_rate: int,
    ffmpeg_bin: str,
    max_duration_seconds: float,
    timeout_seconds: float,
) -> np.ndarray:
    """通过外部 ffmpeg 可执行文件子进程解码（保留 CLI 兼容性与对比基准）。"""
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(safe_path),
        "-map",
        "0:a:0",
        "-t",
        f"{max_duration_seconds + 1.0:.2f}",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            timeout=timeout_seconds,
            check=False,
        )
    except FileNotFoundError as exc:
        raise AudioDecodeError(f"未找到 FFmpeg 可执行文件: {ffmpeg_bin}") from exc
    except subprocess.TimeoutExpired as exc:
        raise AudioDecodeError(f"FFmpeg 解码超时（>{timeout_seconds}s）: {safe_path.name}") from exc
    except OSError as exc:
        raise AudioDecodeError(f"启动 FFmpeg 子进程失败: {exc}") from exc

    if proc.returncode != 0:
        stderr_preview = proc.stderr.decode("utf-8", errors="ignore").strip()[:240]
        raise AudioDecodeError(f"FFmpeg 解码失败 (code={proc.returncode}): {stderr_preview}")

    raw_pcm = proc.stdout
    if len(raw_pcm) < 2:
        raise AudioDecodeError("FFmpeg 解码输出为空音频。")

    usable = len(raw_pcm) - (len(raw_pcm) % 2)
    samples_i16 = np.frombuffer(raw_pcm[:usable], dtype="<i2")
    duration = len(samples_i16) / float(sample_rate)
    if duration > max_duration_seconds + 0.05:
        raise AudioValidationError(
            f"音频时长 {duration:.2f}s 超出允许上限 {max_duration_seconds:.1f}s。"
        )
    return np.clip(samples_i16.astype(np.float32) / 32768.0, -1.0, 1.0)


def decode_audio_with_metadata(
    audio_path: Path,
    *,
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
    max_file_mb: float = 20.0,
    max_duration_seconds: float = 60.0,
    timeout_seconds: float = 10.0,
    backend: DecoderBackend = "pyav",
    allow_fallback: bool = True,
) -> tuple[np.ndarray, DecoderBackend]:
    """解码音频文件并返回 (float32 单声道波形, 实际使用的解码器后端)，便于性能基准归因。"""
    safe_path = validate_audio_path(audio_path, max_file_mb=max_file_mb)
    if backend == "ffmpeg_cli":
        return (
            _decode_with_ffmpeg_cli(
                safe_path,
                sample_rate=sample_rate,
                ffmpeg_bin=ffmpeg_bin,
                max_duration_seconds=max_duration_seconds,
                timeout_seconds=timeout_seconds,
            ),
            "ffmpeg_cli",
        )
    try:
        return (
            _decode_with_pyav_source(
                str(safe_path),
                sample_rate=sample_rate,
                max_duration_seconds=max_duration_seconds,
            ),
            "pyav",
        )
    except AudioDecodeError:
        if not allow_fallback:
            raise
        logger.warning("PyAV 解码失败，回退至 ffmpeg CLI 子进程解码: %s", safe_path.name)
        return (
            _decode_with_ffmpeg_cli(
                safe_path,
                sample_rate=sample_rate,
                ffmpeg_bin=ffmpeg_bin,
                max_duration_seconds=max_duration_seconds,
                timeout_seconds=timeout_seconds,
            ),
            "ffmpeg_cli",
        )


def decode_audio_with_ffmpeg(
    audio_path: Path,
    *,
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
    max_file_mb: float = 20.0,
    max_duration_seconds: float = 60.0,
    timeout_seconds: float = 10.0,
    backend: DecoderBackend = "pyav",
    allow_fallback: bool = True,
) -> np.ndarray:
    """将音频文件解码为 16kHz 单声道 float32 波形（默认走 PyAV/FFmpeg C 库，支持 ffmpeg_cli 对照）。"""
    waveform, _ = decode_audio_with_metadata(
        audio_path,
        sample_rate=sample_rate,
        ffmpeg_bin=ffmpeg_bin,
        max_file_mb=max_file_mb,
        max_duration_seconds=max_duration_seconds,
        timeout_seconds=timeout_seconds,
        backend=backend,
        allow_fallback=allow_fallback,
    )
    return waveform


def decode_audio_bytes(
    raw_bytes: bytes,
    *,
    filename: str = "upload.wav",
    sample_rate: int = 16000,
    ffmpeg_bin: str = "ffmpeg",
    max_file_mb: float = 20.0,
    max_duration_seconds: float = 60.0,
    timeout_seconds: float = 10.0,
    backend: DecoderBackend = "pyav",
    allow_fallback: bool = True,
) -> np.ndarray:
    """安全校验上传音频字节并通过 FFmpeg (PyAV 内存流或 CLI 临时文件) 解码。"""
    if not raw_bytes:
        raise AudioValidationError("上传音频内容为空。")
    size_mb = len(raw_bytes) / (1024 * 1024)
    if size_mb > max_file_mb:
        raise AudioValidationError(
            f"上传音频大小 {size_mb:.2f} MB 超过安全上限 {max_file_mb:.1f} MB。"
        )
    suffix = Path(filename).suffix.lower() or ".wav"
    if suffix not in ALLOWED_AUDIO_SUFFIXES:
        raise AudioValidationError(f"不支持的音频后缀: {suffix}")

    if backend == "pyav":
        try:
            return _decode_with_pyav_source(
                io.BytesIO(raw_bytes),
                sample_rate=sample_rate,
                max_duration_seconds=max_duration_seconds,
            )
        except AudioDecodeError:
            if not allow_fallback:
                raise

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            tmp.write(raw_bytes)
        return decode_audio_with_ffmpeg(
            tmp_path,
            sample_rate=sample_rate,
            ffmpeg_bin=ffmpeg_bin,
            max_file_mb=max_file_mb,
            max_duration_seconds=max_duration_seconds,
            timeout_seconds=timeout_seconds,
            backend="ffmpeg_cli",
        )
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
