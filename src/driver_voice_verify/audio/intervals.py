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
    参数在调用时立即校验（不是等到迭代时），min>max 等矛盾配置明确报错，
    不产出低于下限的窗口。
    """
    if isinstance(samples, bool) or not isinstance(samples, int) or samples < 0:
        raise ValueError(f"samples 必须为非负整数，收到 {samples!r}。")
    if isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
        raise ValueError(f"sample_rate 必须为正整数，收到 {sample_rate!r}。")
    for name, value in (("min_seconds", min_seconds), ("max_seconds", max_seconds)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{name} 必须为正有限值，收到 {value!r}。")
        if not math.isfinite(float(value)) or float(value) <= 0.0:
            raise ValueError(f"{name} 必须为正有限值，收到 {value!r}。")
    minimum = math.ceil(min_seconds * sample_rate)
    maximum = math.floor(max_seconds * sample_rate)
    if maximum < 1:
        raise ValueError("max_seconds 过小，换算后不足一个采样点。")
    if minimum > maximum:
        raise ValueError(
            f"min_seconds ({min_seconds}) 不可大于 max_seconds ({max_seconds})，"
            "否则无法产出同时满足上下限的窗口。"
        )
    return _windows(
        speech, overlaps, samples=samples, sample_rate=sample_rate, minimum=minimum, maximum=maximum
    )


def _windows(
    speech: Sequence[SpeechInterval],
    overlaps: Sequence[SpeechInterval],
    *,
    samples: int,
    sample_rate: int,
    minimum: int,
    maximum: int,
) -> Iterator[tuple[int, int]]:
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
    if minimum < 1 or maximum < 1:
        raise ValueError("窗口上下限采样点数必须为正整数。")
    if minimum > maximum:
        raise ValueError("窗口最短采样点数不可大于最长采样点数。")
    size = end - start
    if size < minimum:
        return
    parts = math.ceil(size / maximum)
    if size // parts < minimum:
        # No exact non-overlapping partition satisfies both bounds. Keep
        # complete windows and discard the remainder shorter than minimum.
        full = size // maximum
        for index in range(full):
            yield start + index * maximum, start + (index + 1) * maximum
        return
    for index in range(parts):
        yield start + size * index // parts, start + size * (index + 1) // parts
