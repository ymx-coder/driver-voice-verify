"""音频编解码、特征提取与合成模块导出。"""

from driver_voice_verify.audio.features import (
    build_mel_filterbank,
    extract_log_mel,
    pad_or_trim_waveform,
    spec_augment,
)
from driver_voice_verify.audio.ffmpeg_decoder import (
    ALLOWED_AUDIO_SUFFIXES,
    decode_audio_bytes,
    decode_audio_with_ffmpeg,
    decode_audio_with_metadata,
    validate_audio_path,
)
from driver_voice_verify.audio.synth import (
    SpeakerAcousticProfile,
    build_speaker_profile,
    synthesize_segment_waveform,
    write_wav_pcm16,
)

__all__ = [
    "ALLOWED_AUDIO_SUFFIXES",
    "SpeakerAcousticProfile",
    "build_mel_filterbank",
    "build_speaker_profile",
    "decode_audio_bytes",
    "decode_audio_with_ffmpeg",
    "decode_audio_with_metadata",
    "extract_log_mel",
    "pad_or_trim_waveform",
    "spec_augment",
    "synthesize_segment_waveform",
    "validate_audio_path",
    "write_wav_pcm16",
]
