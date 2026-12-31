"""将本地人工标注 CSV 转成训练与评测共用的片段数据集。"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from driver_voice_verify.data.labeled import import_segments  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True, help="以此 CSV 所在目录为音频根目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="新的数据目录")
    args = parser.parse_args()
    print(json.dumps(import_segments(args.csv, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
