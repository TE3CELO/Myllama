#!/usr/bin/env python3
"""NumPy 参考前向：直接读 GGUF（含 Q8_0/Q4_0/Q4_1/F32/F16 反量化）。

用途：给 C++ 引擎一个独立的"标准答案"，逐步对拍 logits。
    python scripts/gguf_reference.py --model models/chat/xxx.gguf --dump-dir out/

它从 dump 目录读 prompt_tokens.txt（C++ 分词结果），不自己实现 BPE —— 分词另有测试。
"""

import argparse
import glob
import os
import re
import struct
import sys

import numpy as np

# ggml 类型编号（和 gguf.cc 里一致）
GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q8_0 = 8


# ---------------------------------------------------------------------------
# GGUF 解析
# ---------------------------------------------------------------------------
class GGUFReader:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.meta = {}
        self.tensors = {}
        self._parse()

    def _read(self, n):
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError("GGUF 文件意外结束")
        return b

    def _u32(self):
        return struct.unpack("<I", self._read(4))[0]

    def _u64(self):
        return struct.unpack("<Q", self._read(8))[0]

    def _string(self):
        n = self._u64()
        return self._read(n).decode("utf-8", errors="replace")

    def _skip_value(self, t):
        """跳过一个值（只读长度，不构造对象）——词表数组很大，不能整个读进来。"""
        if t in (0, 1, 7):
            self._read(1)
        elif t in (2, 3):
            self._read(2)
        elif t in (4, 5, 6):
            self._read(4)
        elif t in (10, 11, 12):
            self._read(8)
        elif t == 8:
            n = self._u64()
            self.f.seek(n, os.SEEK_CUR)
        elif t == 9:
            et = self._u32()
            n = self._u64()
            for _ in range(n):
                self._skip_value(et)
        else:
            raise ValueError(f"未知的 GGUF 值类型 {t}")

    def _value(self, t):
        if t == 0:
            return struct.unpack("<B", self._read(1))[0]
        if t == 1:
            return struct.unpack("<b", self._read(1))[0]
        if t == 2:
            return struct.unpack("<H", self._read(2))[0]
        if t == 3:
            return struct.unpack("<h", self._read(2))[0]
        if t == 4:
            return self._u32()
        if t == 5:
            return struct.unpack("<i", self._read(4))[0]
        if t == 6:
            return struct.unpack("<f", self._read(4))[0]
        if t == 7:
            return struct.unpack("<?", self._read(1))[0]
        if t == 8:
            return self._string()
        if t == 10:
            return self._u64()
        if t == 11:
            return struct.unpack("<q", self._read(8))[0]
        if t == 12:
            return struct.unpack("<d", self._read(8))[0]
        if t == 9:
            et = self._u32()
            n = self._u64()
            return [self._value(et) for _ in range(n)]
        raise ValueError(f"未知的 GGUF 值类型 {t}")

    def _parse(self):
        magic = self._read(4)
        if magic != b"GGUF":
            raise ValueError("不是 GGUF 文件（magic 不对）")
        version = self._u32()
        if version not in (2, 3):
            raise ValueError(f"只支持 GGUF v2/v3，当前 v{version}")
        n_tensors = self._u64()
        n_meta = self._u64()

        # 只保留关心的键，其余跳过（tokenizer 的两个大数组会占几十 MB）
        wanted_prefix = ("general.", "qwen2.", "llama.", "qwen3.", "gemma.", "phi3.")
        for _ in range(n_meta):
            key = self._string()
            vtype = self._u32()
            if key.startswith(wanted_prefix):
                self.meta[key] = self._value(vtype)
            else:
                self._skip_value(vtype)

        infos = []
        for _ in range(n_tensors):
            name = self._string()
            n_dims = self._u32()
            dims = [self._u64() for _ in range(n_dims)]
            ttype = self._u32()
            offset = self._u64()
            infos.append((name, dims, ttype, offset))

        alignment = int(self.meta.get("general.alignment", 32))
        pos = self.f.tell()
        self.data_start = (pos + alignment - 1) // alignment * alignment

        for name, dims, ttype, offset in infos:
            self.tensors[name] = {"dims": dims, "type": ttype, "offset": offset}

    def raw(self, name):
        info = self.tensors[name]
        numel = int(np.prod(info["dims"])) if info["dims"] else 0
        t = info["type"]
        if t == GGML_F32:
            nbytes = numel * 4
        elif t == GGML_F16:
            nbytes = numel * 2
        elif t == GGML_Q8_0:
            nbytes = (numel // 32) * 34
        elif t == GGML_Q4_0:
            nbytes = (numel // 32) * 18
        elif t == GGML_Q4_1:
            nbytes = (numel // 32) * 20
        else:
            raise ValueError(f"{name}: 暂不支持量化类型 {t}")
        self.f.seek(self.data_start + info["offset"])
        return self._read(nbytes), info

    def tensor(self, name):
        """返回 float32 数组。GGUF 的 ne0 是连续维，所以 reshape 成 [ne1, ne0] = [out, in]。"""
        raw, info = self.raw(name)
        dims = info["dims"]
        t = info["type"]
        if t == GGML_F32:
            data = np.frombuffer(raw, dtype=np.float32)
        elif t == GGML_F16:
            data = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif t == GGML_Q8_0:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            qs = blocks[:, 2:].copy().view(np.int8).reshape(-1, 32).astype(np.float32)
            data = qs * d[:, None]
        elif t == GGML_Q4_0:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 18)
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            q = blocks[:, 2:]
            lo = (q & 0x0F).astype(np.int16) - 8
            hi = (q >> 4).astype(np.int16) - 8
            data = np.concatenate([lo, hi], axis=1).astype(np.float32) * d[:, None]
        elif t == GGML_Q4_1:
            blocks = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 20)
            d = blocks[:, :2].copy().view(np.float16).astype(np.float32).reshape(-1)
            m = blocks[:, 2:4].copy().view(np.float16).astype(np.float32).reshape(-1)
            q = blocks[:, 4:]
            lo = (q & 0x0F).astype(np.int16)
            hi = (q >> 4).astype(np.int16)
            data = np.concatenate([lo, hi], axis=1).astype(np.float32)
            data = data * d[:, None] + m[:, None]
        else:
            raise ValueError(f"{name}: 暂不支持量化类型 {t}")

        shape = [int(x) for x in dims]
        if len(shape) == 1:
            return data.reshape(shape[0])
        return data.reshape(shape[1], shape[0])  # [out, in]

    def config(self):
        m = self.meta
        arch = m.get("general.architecture", "llama")

        def pick(key, default=None):
            v = m.get(f"{arch}.{key}")
            if v is None:
                v = m.get(f"llama.{key}", default)
            return v

        n_heads = int(pick("attention.head_count"))
        dim = int(pick("embedding_length"))
        cfg = {
            "arch": arch,
            "n_layers": int(pick("block_count")),
            "dim": dim,
            "hidden_dim": int(pick("feed_forward_length")),
            "n_heads": n_heads,
            "n_kv_heads": int(pick("attention.head_count_kv")),
            "head_dim": dim // n_heads,   # 和 C++ 的 config.head_dim 算法一致
            "rope_theta": float(pick("rope.freq_base", 10000.0)),
            "rms_norm_eps": float(pick("attention.layer_norm_rms_epsilon", 1e-5)),
            # Qwen2/Qwen3 用 NeoX 风格（前后半区配对），LLaMA 用 Normal（相邻配对）
            "rope_neox": arch in ("qwen2", "qwen3"),
        }
        return cfg


# ---------------------------------------------------------------------------
# 数学
# ---------------------------------------------------------------------------
def rmsnorm(x, weight, eps):
    ss = np.mean(x * x)
    return x / np.sqrt(ss + eps) * weight


def softmax(x):
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_inplace(v, pos, theta, head_dim, neox):
    """v: [n_heads, head_dim]，原地旋转。"""
    half = head_dim // 2
    if neox:
        for h in range(v.shape[0]):
            for i in range(half):
                freq = 1.0 / (theta ** (2.0 * i / head_dim))
                c, s = np.cos(pos * freq), np.sin(pos * freq)
                x0, x1 = v[h, i], v[h, i + half]
                v[h, i] = x0 * c - x1 * s
                v[h, i + half] = x0 * s + x1 * c
    else:
        for h in range(v.shape[0]):
            for i in range(0, head_dim, 2):
                freq = 1.0 / (theta ** (i / head_dim))
                c, s = np.cos(pos * freq), np.sin(pos * freq)
                x0, x1 = v[h, i], v[h, i + 1]
                v[h, i] = x0 * c - x1 * s
                v[h, i + 1] = x0 * s + x1 * c


class Reference:
    def __init__(self, path):
        self.gguf = GGUFReader(path)
        self.cfg = self.gguf.config()
        t = self.gguf.tensor   # 简写
        c = self.cfg

        self.w = {"embedding": t("token_embd.weight")}
        self.w["final_norm"] = t("output_norm.weight")
        # lm_head 可能和词嵌入共享（tied）
        self.w["lm_head"] = t("output.weight") if "output.weight" in self.gguf.tensors else self.w["embedding"]

        self.layers = []
        for i in range(c["n_layers"]):
            p = f"blk.{i}."
            layer = {
                "attn_norm": t(p + "attn_norm.weight"),
                "wq": t(p + "attn_q.weight"),
                "wk": t(p + "attn_k.weight"),
                "wv": t(p + "attn_v.weight"),
                "wo": t(p + "attn_output.weight"),
                "ffn_norm": t(p + "ffn_norm.weight"),
                "w_gate": t(p + "ffn_gate.weight"),
                "w_up": t(p + "ffn_up.weight"),
                "w_down": t(p + "ffn_down.weight"),
            }
            # Qwen2 有 q/k/v 的 bias；没有就留空数组（和 C++ 的 AddBiasInPlace 对齐）
            for key, suffix in (("bq", "attn_q.bias"), ("bk", "attn_k.bias"), ("bv", "attn_v.bias")):
                name = p + suffix
                layer[key] = t(name) if name in self.gguf.tensors else None
            self.layers.append(layer)

        self.k_cache = np.zeros((c["n_layers"], 4096, c["n_kv_heads"], c["head_dim"]), dtype=np.float32)
        self.v_cache = np.zeros_like(self.k_cache)

    def forward(self, pos, token_id):
        c = self.cfg
        dim = c["dim"]
        n_heads = c["n_heads"]
        n_kv = c["n_kv_heads"]
        hd = c["head_dim"]
        eps = c["rms_norm_eps"]
        group = n_heads // n_kv

        x = self.w["embedding"][token_id].copy()

        for li, lw in enumerate(self.layers):
            h = rmsnorm(x, lw["attn_norm"], eps)

            q = lw["wq"] @ h
            k = lw["wk"] @ h
            v = lw["wv"] @ h
            if lw["bq"] is not None:
                q = q + lw["bq"]
            if lw["bk"] is not None:
                k = k + lw["bk"]
            if lw["bv"] is not None:
                v = v + lw["bv"]

            q = q.reshape(n_heads, hd)
            k = k.reshape(n_kv, hd)
            v = v.reshape(n_kv, hd)

            rope_inplace(q, pos, c["rope_theta"], hd, c["rope_neox"])
            rope_inplace(k, pos, c["rope_theta"], hd, c["rope_neox"])

            self.k_cache[li, pos] = k
            self.v_cache[li, pos] = v

            attn = np.zeros((n_heads, hd), dtype=np.float32)
            scale = 1.0 / np.sqrt(hd)
            for head in range(n_heads):
                kvh = head // group
                keys = self.k_cache[li, : pos + 1, kvh]      # [pos+1, hd]
                scores = softmax((keys @ q[head]) * scale)
                attn[head] = scores @ self.v_cache[li, : pos + 1, kvh]

            x = x + lw["wo"] @ attn.reshape(-1)

            h = rmsnorm(x, lw["ffn_norm"], eps)
            gate = silu(lw["w_gate"] @ h)
            up = lw["w_up"] @ h
            x = x + lw["w_down"] @ (gate * up)

        x = rmsnorm(x, self.w["final_norm"], eps)
        return self.w["lm_head"] @ x


# ---------------------------------------------------------------------------
# 主流程：读 C++ 的 prompt_tokens.txt，逐步生成 python_logits_stepN.bin
# ---------------------------------------------------------------------------
def read_tokens(path):
    with open(path, "r", encoding="utf-8") as f:
        return [int(t) for t in f.read().split()]


def count_cpp_steps(dump_dir):
    steps = []
    for p in glob.glob(os.path.join(dump_dir, "logits_step*.bin")):
        m = re.match(r"^logits_step(\d+)\.bin$", os.path.basename(p))
        if m:
            steps.append(int(m.group(1)))
    return max(steps) + 1 if steps else 0


def main():
    ap = argparse.ArgumentParser(description="NumPy 参考前向，输出 logits 供对拍")
    ap.add_argument("--model", required=True, help="GGUF 路径")
    ap.add_argument("--dump-dir", required=True, help="C++ --dump-logits 的输出目录")
    ap.add_argument("--n-predict", type=int, default=-1, help="默认按 C++ 的步数推算")
    args = ap.parse_args()

    prompt_path = os.path.join(args.dump_dir, "prompt_tokens.txt")
    if not os.path.exists(prompt_path):
        print(f"ERROR: 找不到 {prompt_path}（先用 mini-llama --dump-logits 生成）")
        return 1
    tokens = read_tokens(prompt_path)

    cpp_steps = count_cpp_steps(args.dump_dir)
    if cpp_steps == 0:
        print("ERROR: dump 目录里没有 logits_step*.bin")
        return 1

    n_predict = args.n_predict if args.n_predict >= 0 else max(1, cpp_steps - len(tokens) + 1)

    print(f"模型: {args.model}")
    ref = Reference(args.model)
    c = ref.cfg
    print(f"配置: {c}")
    print(f"prompt tokens ({len(tokens)}): {tokens}")
    print(f"C++ 步数: {cpp_steps}，生成 {n_predict} 个 token")

    step = 0
    logits = None
    for i, tok in enumerate(tokens):
        logits = ref.forward(i, tok)
        logits.astype(np.float32).tofile(os.path.join(args.dump_dir, f"python_logits_step{step}.bin"))
        step += 1

    generated = []
    next_tok = int(np.argmax(logits))
    generated.append(next_tok)
    for i in range(1, n_predict):
        if step >= cpp_steps:
            break
        pos = len(tokens) + i - 1
        logits = ref.forward(pos, generated[-1])
        logits.astype(np.float32).tofile(os.path.join(args.dump_dir, f"python_logits_step{step}.bin"))
        step += 1
        next_tok = int(np.argmax(logits))
        generated.append(next_tok)

    with open(os.path.join(args.dump_dir, "python_generation_tokens.txt"), "w") as f:
        f.write(" ".join(str(t) for t in generated) + "\n")

    print(f"写了 {step} 个 step")
    print(f"python generated tokens: {generated}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
