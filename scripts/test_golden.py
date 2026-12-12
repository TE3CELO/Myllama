#!/usr/bin/env python3
"""一键 golden 校验：

    1. 跑 C++ 的 --dump-logits，逐步落盘 logits
    2. 跑 NumPy 参考实现，落盘 python_logits_stepN.bin
    3. 逐步比较

用法：
    python scripts/test_golden.py [--model <gguf>] [--prompt "Hello"] [-n 4]

环境变量 MINI_LLAMA_BIN 可以指定二进制（CTest 会传当前构建产物）。
"""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf"


def _scratch_dir():
    """临时目录放在工作区的 artifacts/ 下。

    不直接用系统 %TEMP%：某些受限环境（容器/沙箱）只允许在指定目录建子目录，
    往 %TEMP% 根下 mkdtemp 会得到 Permission denied。
    """
    base = Path(os.environ.get("GOLDEN_TMPDIR", str(ROOT / "artifacts")))
    base.mkdir(parents=True, exist_ok=True)
    return base


def run(cmd):
    print("+ " + " ".join(str(c) for c in cmd))
    # C++ 端输出的是 UTF-8，而中文 Windows 的默认 locale 是 GBK，
    # 不显式指定 encoding 会在解码时抛 UnicodeDecodeError（还会把子进程打断）。
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True,
                       encoding="utf-8", errors="replace")
    if r.stdout:
        print(r.stdout.rstrip())
    if r.returncode != 0:
        if r.stderr:
            print(r.stderr.rstrip())
        raise SystemExit(f"命令失败（{r.returncode}）: {' '.join(str(c) for c in cmd)}")
    return r


def _find_binary():
    """按优先级找一个能用的 mini-llama 可执行文件。

    注意 Windows 上带 .exe 后缀，os.path.exists("build/mini-llama") 会失败。
    """
    env = os.environ.get("MINI_LLAMA_BIN")
    if env:
        p = Path(env)
        if p.exists():
            return p
        raise SystemExit(f"MINI_LLAMA_BIN 指向的文件不存在: {p}")

    candidates = []
    for sub in ("build", "build/Release", "build/Debug", "out/build"):
        for name in ("mini-llama.exe", "mini-llama"):
            candidates.append(ROOT / sub / name)
    for p in candidates:
        if p.exists():
            return p

    tried = "\n".join(f"  {p}" for p in candidates)
    raise SystemExit(
        "找不到 mini-llama 可执行文件，已尝试：\n"
        f"{tried}\n\n"
        "先编译：\n"
        '  cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release\n'
        "  cmake --build build -j4\n\n"
        "或者用环境变量指定路径：\n"
        '  $env:MINI_LLAMA_BIN = "D:\\git_projects\\llama\\build\\mini-llama.exe"'
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--prompt", default="Hello")
    ap.add_argument("-n", "--n-predict", type=int, default=4)
    ap.add_argument("--keep", action="store_true", help="保留 dump 目录便于排查")
    args = ap.parse_args()

    binary = str(_find_binary().resolve())

    # 注意：这里不用 tempfile.mkdtemp()。在受限环境（沙箱）里它建的目录
    # 后续再往里写文件会被拒绝（os.access 说可写，实际 CreateDirectory 报 WinError 5），
    # 普通 makedirs 没有这个问题。
    stamp = f"{os.getpid()}-{int(time.time())}"
    workdir = _scratch_dir() / f"golden-{stamp}"
    dump = workdir / "dump"
    dump.mkdir(parents=True, exist_ok=True)
    try:
        run([binary, "generate", "--model", args.model, "--prompt", args.prompt,
             "--n-predict", str(args.n_predict), "--dump-logits", str(dump)])

        # 旧版二进制不认识 --dump-logits，会静默忽略它、走普通生成路径，
        # 结果是：命令"成功"了，但一个文件都没写。这里把这种情况说清楚。
        if not (dump / "prompt_tokens.txt").exists():
            raise SystemExit(
                f"dump 目录里没有 prompt_tokens.txt：{binary} 可能是不含 --dump-logits 的旧版本。\n"
                "重新编译后再试：\n"
                "  cmake --build build -j4"
            )
        run([sys.executable, "scripts/gguf_reference.py", "--model", args.model,
             "--dump-dir", str(dump)])
        run([sys.executable, "scripts/compare_logits.py", "--dump-dir", str(dump)])
        print("\nPASS golden_logits_alignment")
        return 0
    finally:
        if args.keep:
            print(f"dump 目录保留在: {dump}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
