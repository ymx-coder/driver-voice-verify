"""FFmpeg 音频安全解码封装：支持 PyAV (FFmpeg C 库进程内解码) 主路径与 ffmpeg CLI 子进程对照路径。

限制后缀、体积和录音时长。CLI 另外限制子进程等待时间，上传临时文件随用随清。
PyAV 路径按帧 pts 维护时间轴：丢包/断续形成的间隙插入等长静音、重叠部分裁剪，
不把时间上不连续的两段音频无缝拼进同一核验窗口。
"""

from __future__ import annotations

import io
import logging
import math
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
_VALID_BACKENDS: frozenset[str] = frozenset({"pyav", "ffmpeg_cli"})
# 小于该值的 pts 抖动视为容器取整误差，不插静音也不裁剪。
_PTS_JITTER_SEC = 0.02


def _validate_positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
        raise AudioValidationError(f"{name} 必须为正有限值，收到 {value!r}。")
    number = float(value)
    if not math.isfinite(number) or number <= 0.0:
        raise AudioValidationError(f"{name} 必须为正有限值，收到 {value!r}。")
    return number


def _validate_decode_params(
    *,
    sample_rate: int,
    max_file_mb: float | None = None,
    max_duration_seconds: float | None = None,
    timeout_seconds: float | None = None,
    backend: str | None = None,
    ffmpeg_bin: str | None = None,
) -> None:
    """两个解码入口共用同一套参数校验，非法值在入口一致报错。

    NaN 上限会让所有比较恒假从而绕过限额，必须在比较前拦截。
    """
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, (int, np.integer)):
        raise AudioValidationError(f"sample_rate 必须为正整数，收到 {sample_rate!r}。")
    if int(sample_rate) <= 0:
        raise AudioValidationError(f"sample_rate 必须为正整数，收到 {sample_rate!r}。")
    if max_file_mb is not None:
        _validate_positive_finite("max_file_mb", max_file_mb)
    if max_duration_seconds is not None:
        _validate_positive_finite("max_duration_seconds", max_duration_seconds)
    if timeout_seconds is not None:
        _validate_positive_finite("timeout_seconds", timeout_seconds)
    if backend is not None and backend not in _VALID_BACKENDS:
        raise AudioValidationError(
            f"不支持的解码后端 {backend!r}，允许值: {sorted(_VALID_BACKENDS)}。"
        )
    if ffmpeg_bin is not None and (not isinstance(ffmpeg_bin, str) or not ffmpeg_bin.strip()):
        raise AudioValidationError("ffmpeg_bin 必须为非空字符串。")


def validate_audio_path(path: Path, *, max_file_mb: float = 20.0) -> Path:
    """校验音频文件路径合法性、白名单扩展名与体积上限。"""
    _validate_positive_finite("max_file_mb", max_file_mb)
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


def _choose_audio_stream(audio_streams: list) -> object:
    """多音轨选轨策略：优先 default disposition，其次声道数多者，最后第一轨。

    双轨容器（如原声+解说）只验一轨必须留痕，禁止静默验错轨。
    """
    if len(audio_streams) == 1:
        return audio_streams[0]

    def _is_default(stream: object) -> bool:
        disposition = getattr(stream, "disposition", None)
        return bool(disposition is not None and int(disposition) & 0x1)

    def _channels(stream: object) -> int:
        codec_context = getattr(stream, "codec_context", None)
        return int(getattr(codec_context, "channels", 0) or 0)

    chosen = max(
        audio_streams,
        key=lambda s: (_is_default(s), _channels(s), -audio_streams.index(s)),
    )
    logger.warning(
        "媒体文件包含 %d 条音轨，按策略选择第 %d 条（channels=%d，default=%s）核验，"
        "其余音轨未纳入核验。",
        len(audio_streams),
        audio_streams.index(chosen),
        _channels(chosen),
        _is_default(chosen),
    )
    return chosen


def _decode_with_pyav_source(
    source: str | io.BytesIO,
    *,
    sample_rate: int,
    max_duration_seconds: float,
) -> np.ndarray:
    """直接调用 FFmpeg C 动态库（libavformat/libavcodec/libswresample）进程内解码，消除子进程拉起抖动。

    按帧 pts 维护输出时间轴：间隙 >20 ms 插入等长静音（丢包/断续/edit list
    拼接点两侧不会被无缝拼到一起），pts 回退形成的重叠裁掉已收集的尾部。
    """
    _validate_decode_params(sample_rate=sample_rate, max_duration_seconds=max_duration_seconds)
    max_samples = int((max_duration_seconds + 0.05) * sample_rate)
    chunks: list[np.ndarray] = []
    collected = 0
    head_trim_samples = 0

    def _check_capacity(samples: int) -> None:
        if samples > max_samples - collected:
            raise AudioValidationError(f"音频时长超过安全上限 {max_duration_seconds:.1f}s。")

    def _append(arr: np.ndarray) -> None:
        nonlocal collected, head_trim_samples
        if head_trim_samples > 0:
            skip = min(len(arr), head_trim_samples)
            arr = arr[skip:]
            head_trim_samples -= skip
        if len(arr) == 0:
            return
        _check_capacity(len(arr))
        chunks.append(arr)
        collected += len(arr)

    def _append_silence(samples: int) -> None:
        nonlocal head_trim_samples
        skip = min(samples, head_trim_samples)
        head_trim_samples -= skip
        samples -= skip
        if samples == 0:
            return
        _check_capacity(samples)
        _append(np.zeros(samples, dtype=np.int16))

    def _trim_tail(samples: int) -> None:
        nonlocal collected
        remaining = samples
        while remaining > 0 and chunks:
            last = chunks[-1]
            if len(last) <= remaining:
                remaining -= len(last)
                collected -= len(last)
                chunks.pop()
            else:
                chunks[-1] = last[: len(last) - remaining]
                collected -= remaining
                remaining = 0

    def _new_resampler() -> av.audio.resampler.AudioResampler:
        return av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=sample_rate)

    resampler = _new_resampler()
    prev_end_sec: float | None = None
    seen_frame = False
    try:
        with av.open(source, mode="r") as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise AudioDecodeError("媒体文件不包含有效音频流。")
            stream = _choose_audio_stream(audio_streams)
            for frame in container.decode(stream):
                frame_start_sec: float | None = None
                frame_duration_sec: float | None = None
                if frame.pts is not None and frame.time_base is not None:
                    frame_start_sec = float(frame.pts * frame.time_base)
                    if frame.samples and frame.sample_rate:
                        frame_duration_sec = frame.samples / float(frame.sample_rate)
                    elif frame.duration:
                        frame_duration_sec = float(frame.duration * frame.time_base)

                if frame_start_sec is not None:
                    if not seen_frame:
                        # 首帧 pts 即时间轴起点偏移：正偏移补静音保留绝对时间，
                        # 负偏移（AAC priming）裁掉对应采样。
                        offset_samples = round(frame_start_sec * sample_rate)
                        if offset_samples > _PTS_JITTER_SEC * sample_rate:
                            _append_silence(offset_samples)
                        elif offset_samples < -_PTS_JITTER_SEC * sample_rate:
                            head_trim_samples = -offset_samples
                    elif prev_end_sec is not None:
                        gap_sec = frame_start_sec - prev_end_sec
                        if gap_sec > _PTS_JITTER_SEC:
                            # 先冲刷重采样器缓冲，再插入等长静音，随后重建重采样器，
                            # 保证间隙两侧音频不被重采样滤波器跨界混合。
                            for resampled in resampler.resample(None):
                                _append(resampled.to_ndarray().reshape(-1).astype(np.int16))
                            _append_silence(round(gap_sec * sample_rate))
                            resampler = _new_resampler()
                            logger.warning(
                                "音频时间轴存在 %.3f s 间隙（丢包/断续），已插入等长静音。",
                                gap_sec,
                            )
                        elif gap_sec < -_PTS_JITTER_SEC:
                            for resampled in resampler.resample(None):
                                _append(resampled.to_ndarray().reshape(-1).astype(np.int16))
                            _trim_tail(round(-gap_sec * sample_rate))
                            resampler = _new_resampler()
                            logger.warning(
                                "音频时间轴 pts 回退 %.3f s（重叠/edit list），已裁剪重叠部分。",
                                -gap_sec,
                            )
                    if frame_duration_sec is not None:
                        prev_end_sec = frame_start_sec + frame_duration_sec
                seen_frame = True
                for resampled in resampler.resample(frame):
                    _append(resampled.to_ndarray().reshape(-1).astype(np.int16))
            for resampled in resampler.resample(None):
                _append(resampled.to_ndarray().reshape(-1).astype(np.int16))
    except AudioValidationError:
        raise
    except AudioDecodeError:
        raise
    except Exception as exc:
        raise AudioDecodeError(f"PyAV (FFmpeg C 库) 解码失败: {exc}") from exc

    if collected == 0 or not chunks:
        raise AudioDecodeError("FFmpeg 解码输出为空音频。")
    samples_i16 = np.concatenate(chunks, axis=0)
    if len(samples_i16) == 0:
        raise AudioDecodeError("FFmpeg 解码输出为空音频。")
    duration = len(samples_i16) / float(sample_rate)
    if duration > max_duration_seconds + 0.05:
        raise AudioValidationError(
            f"音频时长 {duration:.2f}s 超出允许上限 {max_duration_seconds:.1f}s。"
        )
    return np.clip(samples_i16.astype(np.float32) / 32768.0, -1.0, 1.0)


def _warn_if_multi_track_cli(safe_path: Path) -> None:
    """CLI 路径固定 -map 0:a:0；多音轨时至少留痕，避免静默验错轨。"""
    try:
        with av.open(str(safe_path), mode="r") as container:
            count = sum(1 for s in container.streams if s.type == "audio")
    except Exception:
        return
    if count > 1:
        logger.warning(
            "媒体文件包含 %d 条音轨，ffmpeg CLI 路径仅解码第一条音轨（-map 0:a:0），"
            "其余音轨未纳入核验；如需按 default/声道数选轨请使用 pyav 后端。",
            count,
        )


def _decode_with_ffmpeg_cli(
    safe_path: Path,
    *,
    sample_rate: int,
    ffmpeg_bin: str,
    max_duration_seconds: float,
    timeout_seconds: float,
) -> np.ndarray:
    """通过外部 ffmpeg 可执行文件子进程解码（保留 CLI 兼容性与对比基准）。"""
    _validate_decode_params(
        sample_rate=sample_rate,
        max_duration_seconds=max_duration_seconds,
        timeout_seconds=timeout_seconds,
        ffmpeg_bin=ffmpeg_bin,
    )
    _warn_if_multi_track_cli(safe_path)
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
    if len(samples_i16) == 0:
        raise AudioDecodeError("FFmpeg 解码输出为空音频。")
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
    _validate_decode_params(
        sample_rate=sample_rate,
        max_file_mb=max_file_mb,
        max_duration_seconds=max_duration_seconds,
        timeout_seconds=timeout_seconds,
        backend=backend,
        ffmpeg_bin=ffmpeg_bin,
    )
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
    _validate_decode_params(
        sample_rate=sample_rate,
        max_file_mb=max_file_mb,
        max_duration_seconds=max_duration_seconds,
        timeout_seconds=timeout_seconds,
        backend=backend,
        ffmpeg_bin=ffmpeg_bin,
    )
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
