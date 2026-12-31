"""从实际运行结果生成报告，避免把录音级结果归到预切片评测。"""

from __future__ import annotations

from typing import Any


def _rate(value: float | None) -> str:
    return "无可用样本" if value is None else f"{value}%"


def render_markdown_report(metrics: dict[str, Any]) -> str:
    runtime = metrics["runtime"]
    ds = metrics["dataset_integrity"]
    model = metrics["model_footprint"]
    flt = metrics["broadcast_filter_test"]
    trips = metrics["end_to_end_vad_trips_test"]
    cal = metrics["calibration_verification"]
    test = metrics["test_speaker_verification"]
    latency = metrics["latency_benchmark_3s_cpu"]
    thresholds = trips["applied_thresholds"]
    cm = flt["confusion_matrix"]
    is_public_audio = metrics.get("verification_mode") == "public_audio_onnx"
    heading = (
        "# 网约车司机声纹核验与导航播报过滤 · 公开真实语音评测"
        if is_public_audio
        else "# 网约车司机声纹核验与导航播报过滤 · 合成数据评测"
    )
    corpus_note = (
        "自然对话来自公开 Apache-2.0 中文多说话人语料 AISHELL-1（120 名真实说话人），"
        "导航播报来自 14 种按划分隔离的中文神经语音（edge-tts），两类语音叠加同分布 6–18 dB 车厢背景噪声。"
        if is_public_audio
        else "样本由声学参数合成。以下结果只反映本次模型和语料组合，不能推断真实车内身份核验效果。"
    )
    lines = [
        heading,
        "",
        f"评测开始于 {metrics['evaluated_at_utc']}。语音检测使用 {runtime['vad_mode']}，"
        f"声纹提取使用 {runtime['encoder_id']}，输出 {model['embedding_dim']} 维向量。",
        "",
        corpus_note,
        "",
        "## 导航播报过滤",
        "",
        f"共 {ds['total_segments']:,} 个片段。按说话人和录音分组，"
        f"训练、验证、校准、测试各有 {' / '.join(str(ds['split_counts'][k]) for k in ('train', 'val', 'cal', 'test'))} 个片段。"
        f"跨集重复说话人和录音数分别为 {ds['speaker_leakage_pairs']}、{ds['recording_leakage_pairs']}。",
        "",
        f"TinyAudioCNN 含 {model['residual_blocks']} 个残差块和 {model['param_count']:,} 个参数，"
        f"FP32 权重 {model['fp32_checkpoint_mb']} MB。自然对话概率达到 {flt['threshold']} 时放行。",
        "",
        "| 测试集预切片 | 正确判定数 / 样本数 | 比率 |",
        "| --- | ---: | ---: |",
        f"| 自然对话召回（司机和乘客） | {cm['tp']} / {cm['tp'] + cm['fn']} | {_rate(flt['natural_speech_recall_pct'])} |",
        f"| 导航播报过滤 | {cm['tn']} / {cm['tn'] + cm['fp']} | {_rate(flt['nontarget_filter_rate_pct'])} |",
        f"| 放行片段中自然对话占比 | {cm['tp']} / {cm['tp'] + cm['fp']} | {_rate(flt['natural_speech_precision_pct'])} |",
        "",
        "## 片段级声纹核验",
        "",
        "从标注为自然对话的片段构造样本对。每位司机首次录音中最多 4 段语音用于注册，"
        "整条注册录音退出探测池。乘客和其他司机计入异人对。单阈值 EER 取 ROC 上 FAR 与 FRR 的插值交点。",
        "",
        "| 数据集 | 同人对 | 异人对 | 其中乘客对 | EER |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for part in (cal, test):
        n = part["pair_stats"]
        lines.append(
            f"| {part['split']} | {n['same_pairs']} | {n['diff_pairs']} | {n['passenger_imposter_pairs']} | {part['eer_pct']}% |"
        )
    lines += [
        "",
        "低于下界拒绝，达到上界接受，中间区间转复核。误通过率以异人对为分母，"
        "自动误拒率以同人对为分母，复核占比以全部样本对为分母。",
        "",
        "| 数据集 | 阈值来源 | 复核区间 | 误通过 | 自动误拒 | 复核占比 |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for part, key in ((cal, "calibrated_operating_point"), (test, "applied_calibrated_thresholds")):
        for name, op in (("固定", part["fixed_reference_038_062"]), ("校准", part[key])):
            lines.append(
                f"| {part['split']} | {name} | [{op['reject_threshold']}, {op['accept_threshold']}) "
                f"| {op['false_accepts']} 对（{op['far_at_accept_pct']}%）"
                f"| {op['false_rejects']} 对（{op['frr_at_reject_pct']}%）"
                f"| {op['manual_review_rate_pct']}% |"
            )
    budget = "达到" if cal["calibrated_operating_point"]["targets_met"] else "未同时达到"
    lines += [
        "",
        f"校准集{budget}误通过率 ≤ 1.2% 和自动误拒率 ≤ 1.0% 的目标。"
        "阈值保存在 [calibration_thresholds.json](./calibration_thresholds.json)，测试时冻结。",
        "",
        "## 多段录音",
        "",
        f"{trips['trips_evaluated']} 条交替发声录音使用 {runtime['threshold_mode']} 策略，"
        f"复核区间为 [{thresholds['reject']}, {thresholds['accept']})。"
        f"事件检出率 {_rate(trips['vad_speech_event_recall_pct'])}，"
        f"自然对话召回率 {_rate(trips['e2e_natural_speech_recall_pct'])}，"
        f"导航未放行率 {_rate(trips['e2e_nontarget_filter_rate_pct'])}。"
        f"其中 {trips['counts']['navigation_missed_by_vad']} 个导航事件未被 VAD 检出。",
        "",
        "## 3 秒单条 WAV 耗时",
        "",
        f"{latency['cpu_model']}，PyTorch {latency['torch_version']}，{latency['torch_threads']} 个计算线程，"
        f"并发 1，每种解码路径预热 {latency['warmups_per_backend']} 次。计时从文件解码到判定返回，"
        "不含网络传输、注册与工单写入。全部样本的计时包含 VAD 未检出和导航被过滤时的提前返回。",
        "",
        "| 解码 | 全部样本 | P50 | P95 | P99 | 完成声纹比对 | 完成比对的 P95 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend, key in (
        ("pyav", "pyav_ffmpeg_c_api_e2e_ms"),
        ("ffmpeg_cli", "ffmpeg_cli_subprocess_e2e_ms"),
    ):
        if key not in latency:
            continue
        times = latency[key]
        complete = latency[backend + "_comparisons"]
        subset = complete["latency_ms"]
        p95 = f"{subset['p95']} ms" if subset else "无可用样本"
        lines.append(
            f"| {backend} | {latency['samples_benchmarked']} | {times['p50']} ms | {times['p95']} ms "
            f"| {times['p99']} ms | {complete['completed']} | {p95} |"
        )
    lines.extend(["", "[查看原始计数与运行配置](./metrics.json)", ""])
    return "\n".join(lines)
