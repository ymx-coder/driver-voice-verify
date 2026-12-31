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
    events = trips["counts"]
    cm = flt["confusion_matrix"]
    source = metrics.get("corpus", {})
    heading = "# 网约车司机声纹核验与导航播报过滤"
    if source.get("kind") == "aishell_tts":
        corpus_note = (
            f"清单标记的 AISHELL-1 朗读语音涉及 {source['speakers']} 名说话人，"
            f"导航播报来自 {source['navigation_voices']} 种合成音色。司机、乘客为模拟角色，未用真实订单录音。"
        )
    elif source.get("kind") == "synthetic":
        corpus_note = "样本由声学参数合成，结果仅反映此次模拟实验。"
    else:
        corpus_note = "评测采用导入的标注音频，语料来源请查阅本批次清单。"
    if ds.get("source_hashes_verified"):
        corpus_note += (
            f" 清单含 {ds['source_hashes_verified']:,} 个不同源文件指纹，"
            f"跨集重复 {ds['source_cross_split_count']} 个。"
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
        f"跨集重复说话人和录音分组 ID 数分别为 {ds['speaker_leakage_pairs']}、{ds['recording_leakage_pairs']}。",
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
        (
            f"导航测试片段 {cm['tn'] + cm['fp']} 条来自 "
            f"{flt.get('independent_sources', {}).get('navigation', '未知')} 个独立底音，"
            f"逐底音宏平均过滤率为 "
            f"{_rate(flt.get('navigation_source_level_filter_rate_pct'))}；"
            "片段级比率分母为复制混音片段数，不等于独立样本数。"
        ),
        "",
        "## 片段级声纹核验",
        "",
        "从标注的人声片段构造样本对。每位司机使用首个录音分组中最多4段语音注册，"
        "整组退出探测池。模拟分组不代表真实采集场次。乘客和其他司机计入异人对。"
        "单阈值EER取ROC上FAR与FRR的插值交点。",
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
        "上表配对取自真值自然语音、未经过播报过滤，误通过率为未过滤口径，"
        "不是部署链路 FAR；过滤后条件口径见 metrics.json 的 filtered_conditional。",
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
        f"其中 {events.get('navigation_missed_by_vad', 0)} 个导航事件未被 VAD 检出，"
        f"{events.get('navigation_filtered_by_model', 0)} 个由过滤模型拦截。",
        "",
        f"全部录音中有匹配片段的占 {_rate(trips['any_match_trip_rate_pct'])}"
        f"（含未归因窗口；仅归因到真值事件的占 "
        f"{_rate(trips.get('attributed_any_match_trip_rate_pct'))}，"
        f"未归因接受窗口 {events.get('unattributed_accept_windows', 0)} 个）。"
        f"含目标司机发声的录音中，司机至少命中一次的占 {_rate(trips['driver_hit_trip_rate_pct'])}"
        f"（{events.get('driver_hit_trips', 0)}/{events.get('trips_with_driver', 0)}）。"
        f"乘客误匹配且司机未命中的录音有 {events.get('passenger_hit_without_driver_hit_trips', 0)} 条。",
        "",
        f"{events.get('driver_events', 0)} 个司机事件中，匹配 {events.get('driver_accepted', 0)}，"
        f"复核 {events.get('driver_review', 0)}，自动误拒 {events.get('driver_rejected', 0)}，"
        f"被过滤 {events.get('driver_filtered', 0)}，未检出 {events.get('driver_missed', 0)}。"
        f"在完成比对的 {events.get('driver_compared', 0)} 个司机事件中，"
        f"自动误拒率为 {_rate(trips['driver_compared_false_reject_rate_pct'])}。",
        "",
        f"乘客误匹配 {events.get('passenger_accepts', 0)} 次，"
        f"占全部 {events.get('passenger_events', 0)} 个乘客事件的 {_rate(trips['passenger_event_false_accept_rate_pct'])}，"
        f"占完成比对的 {events.get('passenger_compared', 0)} 个乘客事件的 {_rate(trips['passenger_compared_false_accept_rate_pct'])}。"
        f"异司机事件 {events.get('other_driver_events', 0)} 个，误匹配 "
        f"{events.get('other_driver_accepts', 0)} 次"
        f"（{_rate(trips.get('other_driver_event_false_accept_rate_pct'))}）；"
        f"乘客与异司机合并冒充误接受率为 "
        f"{_rate(trips.get('imposter_event_false_accept_rate_pct'))}。",
        "同一事件切成多段时依次优先统计匹配、复核、拒绝，未完成比对的另计。",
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
