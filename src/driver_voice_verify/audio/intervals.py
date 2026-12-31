"""在同一条录音的采样轴上切分语音，所有区间采用左闭右开约定。"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

from driver_voice_verify.schemas import SpeechInterval


def verification_windows(
    speech: Sequence[SpeechInterval],
    overlaps: Sequence[SpeechInterval],
    *,
    samples: int,
    sample_rate: int,
    min_seconds: float,
    max_seconds: float,
) -> Iterator[tuple[int, int]]:
    """先扣掉已知多人同时说话的区间，再生成有序、不重叠的核验窗口。

    VAD 只判断是否存在语音。重叠区间须由上游说话人检测或人工标注提供。
    直接在采样轴上做差集，不拼接被遮挡的两侧，避免把不同人的话混在一个片段里。
    """
    minimum = math.ceil(min_seconds * sample_rate)
    maximum = math.floor(max_seconds * sample_rate)
    # 遮挡边界向外取整，不能把重叠区的一两个样本带进相邻的单人片段。
    masks = sorted(
        (math.floor(iv.start_sec * sample_rate), math.ceil(iv.end_sec * sample_rate))
        for iv in overlaps
    )
    previous_end = 0
    for iv in sorted(speech, key=lambda span: span.start_sec):
        start = max(previous_end, round(iv.start_sec * sample_rate))
        end = min(samples, round(iv.end_sec * sample_rate))
        if end <= start:
            continue
        previous_end = end
        for left, right in masks:
            if left >= end:
                break
            if right > start:
                yield from _split(start, min(left, end), minimum, maximum)
                start = max(start, right)
        yield from _split(start, end, minimum, maximum)


def _split(start: int, end: int, minimum: int, maximum: int) -> Iterator[tuple[int, int]]:
    """尽量等分长段，避免 3.1 秒语音被切成 3 秒和无法比对的 0.1 秒。"""
    size = end - start
    if size < minimum:
        return
    parts = math.ceil(size / maximum)
    if size // parts < minimum:
        # 用户将最短时长设得接近窗口时，只保留足够长的完整窗口。
        parts = size // maximum
        size = parts * maximum
    for index in range(parts):
        yield start + size * index // parts, start + size * (index + 1) // parts
