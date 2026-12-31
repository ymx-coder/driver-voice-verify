# 用已标注录音训练和评测

这条路径直接读取人工标出的单人语音区间。它分别衡量播报过滤和声纹比对，跳过语音活动检测。长录音中的漏检、多人重叠和行程级误认需要另外评估。

## 准备清单

把已授权录音和 UTF-8 编码的 `labels.csv` 放在同一个根目录。可用子目录区分录音，清单内使用相对路径与去标识化编号。下面列出测试集的部分行，完整清单还需要 `train`、`val` 和 `cal`。

```csv
path,speaker_id,recording_id,speaker_role,split,start_sec,end_sec
audio/enroll.wav,D042,R100,driver,test,0.2,2.9
audio/ride.wav,D042,R101,driver,test,2.0,4.5
audio/ride.wav,P039,R101,passenger,test,5.2,7.8
audio/navigation.wav,N005,R102,nav_tts,test,,
```

- `path` 从 CSV 所在目录解析。单文件上限为 20 MB、60 秒。FFmpeg 先转成 16 kHz 单声道，再按秒截取左闭右开区间。起止列省略或留空时，分别取录音开头或结尾。每段应为 0.4 到 3 秒。
- `speaker_role` 接受 `driver`、`passenger`、`nav_tts`。前两者都标为自然对话。导航音色也需要稳定的 `speaker_id`。
- 同一说话人或同一原始录音只能出现在一个集合。预切分的多个文件若来自同一条录音，沿用同一个 `recording_id`。工具能查出同一文件上的区间重叠和文件字节重复，无法通过哈希识别重新编码的副本。请在标注时排除多人同时发声的区间。
- 每个司机在校准集或测试集首次出现的录音用于注册，最多取该录音中 4 个片段。配对时排除整条注册录音，包括同车乘客。每位司机还需要独立的探测录音。两个集合都要有同人和异人样本对。
- `train`、`val`、`test` 都要有自然对话和导航播报。只在训练集均衡采样和做频谱增强，验证集决定过滤模型及其放行阈值。

## 运行

在项目根目录使用已经安装依赖的 Python。先按 [项目说明](../README.md) 配置 CAM++ ONNX 权重。为每次实验新建一个目录，避免覆盖训练权重。

```powershell
$source = "D:/workspace/driver-voice/authorized"
$run = "D:/workspace/driver-voice/run-" + (Get-Date -Format "yyyyMMdd-HHmmss")

python scripts/import_segments.py --csv "$source/labels.csv" --output-dir "$run/data"
python scripts/train_models.py --data-dir "$run/data" --checkpoints-dir "$run/weights" --filter-only
python scripts/evaluate_segments.py --audio-root $source --data-dir "$run/data" --checkpoints-dir "$run/weights" --output-dir "$run/scores"
```

导入器只在新目录中保存 `segments.jsonl` 与 `features.npy`。CAM++ 需要原始波形，评测时会核对文件指纹、重新解码，再提取独立的 80 维 FBank。请保留源文件，并限制原始音频、特征和模型的访问范围。

## 查看结果

`scores/metrics.json` 包含划分数量、测试集过滤混淆矩阵、声纹样本对分母、固定双阈值 0.38/0.62 的误通过率与复核比例，以及单阈值 EER。校准集另行选出的双阈值保存在 `scores/calibration_thresholds.json`，在测试集上冻结使用。没有乘客样本时，乘客召回率显示为 `null`。

本次用 16 个合成片段验证了 CSV 导入、单轮 TinyAudioCNN 训练、预训练 CAM++ 提取、阈值校准与测试报告生成。样本仅用于验证程序能否运行，真实车厢表现仍待使用授权数据评测。
