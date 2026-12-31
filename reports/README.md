# 声纹实验记录

[本次Docker固定阈值回放](docker-onnx-20261231/eval_report.md) · [逐条计时](docker-onnx-20261231/metrics.json) · [行程复核实测](docker-onnx-20261231/http_checks.json) · [音源重建核验](source-integrity/summary.json)

下文为历史批次。原Windows报告的性能测试统一使用第一名司机的模板。当前版本按司机本人选模板，并将司机命中与乘客误判分开统计。

[公开真实语音全链路评测](public-audio-onnx-eval/eval_report.md)（[原始指标](public-audio-onnx-eval/metrics.json) / [校准阈值工件](public-audio-onnx-eval/calibration_thresholds.json)）记录基于公开 `AISHELL-1`（120名普通话朗读者）与 14 音色 `edge-tts` 隔离导航播报、叠加同分布 6–18 dB 车厢噪声构造的 5,973 条片段、20 条交替发声多段混合行程录音以及 100 条 3 秒真实 WAV 的全链路实测结果。语音检测采用真实 `Silero VAD ONNX`，声纹提取采用预训练 `CAM++ ONNX`（192 维）。

[三秒语音独立计时](cpu-speech/eval_report.md)（[逐条计时](cpu-speech/metrics.json)）保留独立的 100 条桌面语音合成读音纯处理耗时对照，全部 100 条完成声纹比对。[分段示例](cpu-speech/segment-example.json)对应 `README.md` 中的原理波形图。

早期基于离线参数合成波形与本地替代编码器的旧报告已清理归档，不再与当前预训练 ONNX 实测结果混用；更换声纹编码器后须重新注册模板并重新在校准集拟合阈值。
