"""仅评测已标注的单人片段，分别报告播报过滤和声纹核验。"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_voice_verify.adapters import create_campp_adapter  # noqa: E402
from driver_voice_verify.config import Settings  # noqa: E402
from driver_voice_verify.data.corpus import load_dataset  # noqa: E402
from driver_voice_verify.data.splitter import verify_no_leakage  # noqa: E402
from driver_voice_verify.evaluation.segments import (  # noqa: E402
    calibrate_and_eval_speaker_verification,
    eval_broadcast_filter_on_test,
)
from driver_voice_verify.models import TinyAudioCNN  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True, help="CSV 所在目录")
    parser.add_argument("--checkpoints-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not (args.data_dir / "segments.jsonl").is_file():
        parser.error("请先使用 import_segments.py 导入人工标注。")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any(args.output_dir.iterdir()):
        parser.error("请指定空输出目录。")

    torch.set_num_threads(2)
    rows, features = load_dataset(args.data_dir)
    summary = json.loads((args.checkpoints_dir / "train_summary.json").read_text("utf-8"))
    # 使用同一轮训练在验证集选定的阈值，避免读取到服务的临时覆盖值。
    cfg = Settings(
        campp_mode="onnx",
        filter_checkpoint_path=args.checkpoints_dir / "tiny_audio_cnn.pt",
        filter_threshold=summary["tiny_audio_cnn"]["val_tuned_filter_threshold"],
    )
    model = TinyAudioCNN()
    model.load_state_dict(
        torch.load(cfg.filter_checkpoint_path, map_location="cpu", weights_only=True)
    )
    encoder = create_campp_adapter(cfg)
    cal, test = calibrate_and_eval_speaker_verification(
        campp=encoder,
        segments=rows,
        features=features,
        data_dir=args.data_dir,
        audio_root=args.audio_root,
        thresholds_artifact_path=args.output_dir / "calibration_thresholds.json",
    )
    metrics = {
        "scope": "labeled_segments",
        "encoder_id": encoder.encoder_id,
        "dataset_integrity": verify_no_leakage(rows),
        "broadcast_filter_test": eval_broadcast_filter_on_test(
            model, rows, features, threshold=cfg.filter_threshold
        ),
        "calibration_verification": cal,
        "test_speaker_verification": test,
    }
    target = args.output_dir / "metrics.json"
    target.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(target.resolve())


if __name__ == "__main__":
    main()
