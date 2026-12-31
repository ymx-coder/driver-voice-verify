"""下载并核对指定版本的 Silero VAD 和 CAM++，可选生成仅供本机使用的 .env。"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

# 这两个 ONNX 文件的输入协议不同。更换模型时须同步复核适配器和声纹阈值。
MODELS = {
    "silero_vad.onnx": (
        "https://raw.githubusercontent.com/snakers4/silero-vad/v6.2.3/src/silero_vad/data/silero_vad.onnx",
        "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3",
    ),
    "campp.onnx": (
        "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
        "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx",
        "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25",
    ),
}


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != expected:
        raise ValueError(f"{path.name} 与指定版本不符，请检查来源或另选空目录。")
    print(f"{path.name}  SHA-256  {digest}")


# 两个指定 ONNX 均远小于此上限；超限即中止，防止异常/被劫持的响应写满磁盘。
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024
_CHUNK_BYTES = 1024 * 1024


def _download_verified(url: str, directory: Path, expected_sha256: str, *, name: str) -> Path:
    """限额流式下载并增量验哈希，写入已打开的临时文件句柄（不按名重开）。

    NamedTemporaryFile 以 O_EXCL 创建；全程使用同一句柄写入，避免关闭后按
    路径重开时被符号链接替换的窗口。超限或哈希不符立即删除临时文件。
    """
    with NamedTemporaryFile(dir=directory, delete=False, suffix=".part") as handle:
        temp = Path(handle.name)
        try:
            digest = hashlib.sha256()
            total = 0
            with urlopen(url, timeout=120) as response:
                declared = response.headers.get("Content-Length")
                if declared is not None and int(declared) > MAX_DOWNLOAD_BYTES:
                    raise ValueError(
                        f"{name} 声明大小 {declared} 字节超过上限 {MAX_DOWNLOAD_BYTES}，已中止下载。"
                    )
                while True:
                    chunk = response.read(_CHUNK_BYTES)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_DOWNLOAD_BYTES:
                        raise ValueError(
                            f"{name} 下载超过上限 {MAX_DOWNLOAD_BYTES} 字节，已中止。"
                        )
                    digest.update(chunk)
                    handle.write(chunk)
            handle.flush()
            if digest.hexdigest() != expected_sha256:
                raise ValueError(f"{name} 与指定版本不符，请检查来源或另选空目录。")
            print(f"{name}  SHA-256  {digest.hexdigest()}")
            return temp
        except Exception:
            handle.close()  # Windows 下句柄未关无法删除临时文件
            temp.unlink(missing_ok=True)
            raise


def prepare(directory: Path, *, check_only: bool) -> None:
    """下载中断时清除临时文件，避免下次把残缺的模型当作已安装的权重。"""
    directory.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in MODELS.items():
        file = directory / name
        if file.exists() or check_only:
            verify(file, sha256)
            continue
        temp = _download_verified(url, directory, sha256, name=name)
        try:
            temp.replace(file)
        finally:
            temp.unlink(missing_ok=True)


def write_profile(directory: Path, env_file: Path, runtime_dir: Path | None = None) -> None:
    """只新建配置文件，保留用户已有的环境参数。"""
    folder = str(directory.resolve()).replace("\\", "\\\\")
    runtime = str(runtime_dir.resolve()).replace("\\", "\\\\") if runtime_dir else "data"
    if any(ch in folder + runtime for ch in ('"', "\r", "\n", "$")):
        raise ValueError("请使用不含引号、换行和美元符号的目录。")
    profile = (
        f'VOICE_MODEL_DIR="{folder}"\n'
        f'SILERO_VAD_ONNX_PATH="{folder}/silero_vad.onnx"\n'
        f'CAMPP_ONNX_PATH="{folder}/campp.onnx"\n'
        "VAD_MODE=onnx\nCAMPP_MODE=onnx\nTHRESHOLD_MODE=fixed\n"
        "VERIFY_REJECT_THRESHOLD=0.38\nVERIFY_ACCEPT_THRESHOLD=0.62\n"
        f'STORE_DB_PATH="{runtime}/voice_pretrained.sqlite3"\nREVIEW_LLM_MODE=mock\n'
        + (f'REPORTS_DIR="{runtime}/reports"\n' if runtime_dir else "")
    )
    if env_file.exists() and env_file.read_text(encoding="utf-8") == profile:
        return
    with env_file.open("x", encoding="utf-8") as out:
        out.write(profile)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true", help="只核对已有模型，不联网")
    parser.add_argument("--env-file", type=Path, help="新建预训练模式配置，已有配置不会被覆盖")
    parser.add_argument("--runtime-dir", type=Path, help="单独存放 SQLite 模板和运行报告")
    args = parser.parse_args()
    prepare(args.output_dir, check_only=args.check_only)
    if args.env_file:
        write_profile(args.output_dir, args.env_file, args.runtime_dir)


if __name__ == "__main__":
    main()
