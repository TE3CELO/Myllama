#!/usr/bin/env python3
"""比较 C++ 和 Python 的逐步 logits。

    python scripts/compare_logits.py --dump-dir <dir> [--abs-tol 1e-3] [--rel-tol 1e-3]

检查三类东西：
  1. 文件集合：两边的 step 编号必须一致（少一步直接失败）
  2. 数值：每步 max_abs_error / max_rel_error
  3. 决策：每步 top-1 token、以及最终生成的 token 序列
"""

import argparse
import glob
import os
import re
import sys

import numpy as np


def fail(msg):
    print(f"ERROR: {msg}")
    sys.exit(1)


def collect(directory, prefix):
    stem = f"{prefix}_logits" if prefix else "logits"
    pattern = re.compile(rf"^{re.escape(stem)}_step(\d+)\.bin$")
    out = {}
    for path in glob.glob(os.path.join(directory, f"{stem}_step*.bin")):
        m = pattern.match(os.path.basename(path))
        if not m:
            continue
        step = int(m.group(1))
        if step in out:
            fail(f"step {step} 有重复文件")
        out[step] = path
    return out


def load(path):
    data = np.fromfile(path, dtype=np.float32)
    if data.size == 0:
        fail(f"{path} 是空文件")
    return data


def load_tokens(path):
    if not os.path.exists(path):
        fail(f"缺少 {path}")
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    return [int(x) for x in text.split()] if text else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump-dir", required=True)
    ap.add_argument("--abs-tol", type=float, default=1e-3)
    ap.add_argument("--rel-tol", type=float, default=1e-3)
    # 相对误差只在"参考值足够大"时才有意义：绝对值接近 0 的元素，
    # 1e-4 的绝对差就能算出 5% 的相对误差，纯属噪声。
    # 用 max(1e-3, rel_floor * max|py|) 当门槛，才是数值分析里的常规做法。
    ap.add_argument("--rel-floor", type=float, default=0.01,
                    help="相对误差的有效区间：|py| >= max(1e-3, rel_floor*max|py|)")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    cpp = collect(args.dump_dir, "")
    py = collect(args.dump_dir, "python")
    if not cpp:
        fail(f"{args.dump_dir} 里没有 logits_step*.bin")
    if not py:
        fail(f"{args.dump_dir} 里没有 python_logits_step*.bin")

    if set(cpp) != set(py):
        missing_py = sorted(set(cpp) - set(py))
        missing_cpp = sorted(set(py) - set(cpp))
        if missing_py:
            print(f"ERROR: Python 缺 step: {missing_py}")
        if missing_cpp:
            print(f"ERROR: C++ 缺 step: {missing_cpp}")
        sys.exit(1)

    print(f"比较 {len(cpp)} 个 step（abs_tol={args.abs_tol:g}, rel_tol={args.rel_tol:g}）\n")

    all_ok = True
    worst_abs = 0.0
    worst_rel = 0.0
    for step in sorted(cpp):
        a = load(cpp[step])
        b = load(py[step])
        if a.size != b.size:
            print(f"  step {step}: FAIL  长度不一致 cpp={a.size} py={b.size}")
            all_ok = False
            continue

        diff = np.abs(a - b)
        max_abs = float(diff.max())
        threshold = max(1e-3, args.rel_floor * float(np.abs(b).max()))
        mask = np.abs(b) >= threshold    # 参考值接近 0 时相对误差没有意义
        max_rel = float((diff[mask] / np.abs(b[mask])).max()) if mask.any() else 0.0
        top1_cpp = int(np.argmax(a))
        top1_py = int(np.argmax(b))
        ok = max_abs <= args.abs_tol and max_rel <= args.rel_tol and top1_cpp == top1_py
        all_ok = all_ok and ok
        worst_abs = max(worst_abs, max_abs)
        worst_rel = max(worst_rel, max_rel)

        if args.quiet:
            print(f"  step {step}: {'PASS' if ok else 'FAIL'}  abs={max_abs:.3e} rel={max_rel:.3e} "
                  f"top1 {top1_cpp}/{top1_py}")
        else:
            print(f"  step {step}: {'PASS' if ok else 'FAIL'}")
            print(f"    max_abs_error = {max_abs:.6e} {'OK' if max_abs <= args.abs_tol else 'FAIL'}")
            print(f"    max_rel_error = {max_rel:.6e} {'OK' if max_rel <= args.rel_tol else 'FAIL'} (仅 |py|>={threshold:.3g})")
            print(f"    top-1: cpp={top1_cpp} py={top1_py} {'match' if top1_cpp == top1_py else 'MISMATCH'}")

    cpp_tok = load_tokens(os.path.join(args.dump_dir, "generation_tokens.txt"))
    py_tok = load_tokens(os.path.join(args.dump_dir, "python_generation_tokens.txt"))
    tok_ok = cpp_tok == py_tok
    all_ok = all_ok and tok_ok
    print(f"\ngeneration tokens: {'PASS' if tok_ok else 'FAIL'}")
    print(f"  cpp = {cpp_tok}")
    print(f"  py  = {py_tok}")

    print(f"\n最差: max_abs_error={worst_abs:.6e}  max_rel_error={worst_rel:.6e}")
    print("RESULT: ALL PASSED" if all_ok else "RESULT: SOME STEPS FAILED")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
