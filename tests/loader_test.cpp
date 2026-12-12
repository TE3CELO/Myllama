// 加载器端到端测试（独立编译，也接进了 ctest）
// 按 GGUF v3 规范现场拼一个"迷你 qwen2 模型"，走完整链路：
//   LoadGgufModel → BuildConfig → MapTensorName → 量化装载 → 形状校验
//   g++ -std=c++17 -O2 -Iinclude tests\loader_test.cpp src\*.cc -o loader_test.exe
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "gguf_loader.h"
#include "model.h"
#include "ops.h"
#include "quant.h"

using namespace llama;

static int g_pass = 0;
static int g_fail = 0;

static void Check(bool ok, const std::string& what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", what.c_str());
  }
}

static void CheckEq(long long got, long long expect, const std::string& what) {
  if (got == expect) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s: got %lld expect %lld\n", what.c_str(), got, expect);
  }
}

namespace {

// ---- 极简 GGUF 写入器（只做本测试需要的事）----
void PutU32(std::string& s, uint32_t v) { s.append(reinterpret_cast<const char*>(&v), 4); }
void PutU64(std::string& s, uint64_t v) { s.append(reinterpret_cast<const char*>(&v), 8); }
void PutF32(std::string& s, float v) { s.append(reinterpret_cast<const char*>(&v), 4); }
void PutStr(std::string& s, const std::string& v) {
  PutU64(s, v.size());
  s.append(v);
}

struct TensorDef {
  std::string name;
  std::vector<uint64_t> dims;  // GGUF 顺序：dims[0] 是最内层
  uint32_t type = 0;
  std::string data;
};

class ModelFile {
 public:
  void MetaU32(const std::string& k, uint32_t v) {
    PutStr(meta_, k);
    PutU32(meta_, 4);
    PutU32(meta_, v);
    ++n_meta_;
  }
  void MetaF32(const std::string& k, float v) {
    PutStr(meta_, k);
    PutU32(meta_, 6);
    PutF32(meta_, v);
    ++n_meta_;
  }
  void MetaStr(const std::string& k, const std::string& v) {
    PutStr(meta_, k);
    PutU32(meta_, 8);
    PutStr(meta_, v);
    ++n_meta_;
  }
  void MetaStrArray(const std::string& k, const std::vector<std::string>& vs) {
    PutStr(meta_, k);
    PutU32(meta_, 9);
    PutU32(meta_, 8);
    PutU64(meta_, vs.size());
    for (const auto& s : vs) PutStr(meta_, s);
    ++n_meta_;
  }

  // F32 张量：按 [dims] 顺序写 numel 个浮点
  void F32Tensor(const std::string& name, std::vector<uint64_t> dims, float fill) {
    TensorDef t;
    t.name = name;
    t.type = 0;
    t.dims = dims;
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    t.data.resize(static_cast<size_t>(numel) * 4);
    for (uint64_t i = 0; i < numel; ++i) {
      const float v = fill;  // 所有元素同值，便于校验
      std::memcpy(&t.data[static_cast<size_t>(i) * 4], &v, 4);
    }
    tensors_.push_back(t);
  }

  // Q8_0：每块 d=1.0，qs[j] = j（所以反量化后就是 0..31 循环）
  void Q80Tensor(const std::string& name, std::vector<uint64_t> dims) {
    TensorDef t;
    t.name = name;
    t.type = 8;  // GGML_TYPE_Q8_0
    t.dims = dims;
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    const uint64_t n_blocks = numel / 32;
    t.data.resize(static_cast<size_t>(n_blocks) * 34);
    BlockQ80 blk{};
    blk.d = 0x3C00;  // fp16 的 1.0
    for (int j = 0; j < 32; ++j) blk.qs[j] = static_cast<int8_t>(j);
    for (uint64_t b = 0; b < n_blocks; ++b) {
      std::memcpy(&t.data[static_cast<size_t>(b) * 34], &blk, 34);
    }
    tensors_.push_back(t);
  }

  // Q4_0：每块 d=1.0，nibble 全 0 → 反量化后全是 -8
  void Q40Tensor(const std::string& name, std::vector<uint64_t> dims) {
    TensorDef t;
    t.name = name;
    t.type = 2;  // GGML_TYPE_Q4_0
    t.dims = dims;
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    const uint64_t n_blocks = numel / 32;
    t.data.resize(static_cast<size_t>(n_blocks) * 18, '\0');
    BlockQ40 blk{};
    blk.d = 0x3C00;
    for (int j = 0; j < 16; ++j) blk.qs[j] = 0;  // (0 - 8) = -8
    for (uint64_t b = 0; b < n_blocks; ++b) {
      std::memcpy(&t.data[static_cast<size_t>(b) * 18], &blk, 18);
    }
    tensors_.push_back(t);
  }

  // Q4_K：每块 d=1.0、dmin=0、8 个子块 scale 都是 1、nibble 全是 1
  //       → 反量化后全是 1.0
  void Q4KTensor(const std::string& name, std::vector<uint64_t> dims) {
    TensorDef t;
    t.name = name;
    t.type = 12;  // GGML_TYPE_Q4_K
    t.dims = dims;
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    const uint64_t n_blocks = numel / 256;
    BlockQ4K blk{};
    blk.d = 0x3C00;     // 1.0
    blk.dmin = 0;       // 不减 min
    std::memset(blk.scales, 0, sizeof(blk.scales));
    // 子块 0..3 的 scale 在 q[0..3] 的低 6 位；子块 4..7 的低 4 位在 q[8..11]
    for (int j = 0; j < 4; ++j) blk.scales[j] = 1;
    for (int j = 8; j < 12; ++j) blk.scales[j] = 1;
    std::memset(blk.qs, 0x11, sizeof(blk.qs));  // 低/高半字节都是 1
    t.data.resize(static_cast<size_t>(n_blocks) * sizeof(BlockQ4K));
    for (uint64_t b = 0; b < n_blocks; ++b) {
      std::memcpy(&t.data[static_cast<size_t>(b) * sizeof(BlockQ4K)], &blk, sizeof(BlockQ4K));
    }
    tensors_.push_back(t);
  }

  // Q6_K：每块 d=1.0、scale 全 1、ql/qh 全 0 → (0 - 32) * 1 * 1 = -32
  void Q6KTensor(const std::string& name, std::vector<uint64_t> dims) {
    TensorDef t;
    t.name = name;
    t.type = 14;  // GGML_TYPE_Q6_K
    t.dims = dims;
    uint64_t numel = 1;
    for (uint64_t d : dims) numel *= d;
    const uint64_t n_blocks = numel / 256;
    BlockQ6K blk{};
    blk.d = 0x3C00;
    std::memset(blk.ql, 0, sizeof(blk.ql));
    std::memset(blk.qh, 0, sizeof(blk.qh));
    for (int i = 0; i < 16; ++i) blk.scales[i] = 1;
    t.data.resize(static_cast<size_t>(n_blocks) * sizeof(BlockQ6K));
    for (uint64_t b = 0; b < n_blocks; ++b) {
      std::memcpy(&t.data[static_cast<size_t>(b) * sizeof(BlockQ6K)], &blk, sizeof(BlockQ6K));
    }
    tensors_.push_back(t);
  }

  bool Save(const std::string& path) const {
    std::string out = "GGUF";
    PutU32(out, 3);  // version
    PutU64(out, tensors_.size());
    PutU64(out, n_meta_);
    out += meta_;

    uint64_t offset = 0;
    for (const auto& t : tensors_) {
      PutStr(out, t.name);
      PutU32(out, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) PutU64(out, d);
      PutU32(out, t.type);
      PutU64(out, offset);
      offset += (t.data.size() + 31) / 32 * 32;  // 32 字节对齐
    }
    while (out.size() % 32 != 0) out.push_back('\0');
    for (size_t i = 0; i < tensors_.size(); ++i) {
      out += tensors_[i].data;
      if (i + 1 < tensors_.size()) {
        while (out.size() % 32 != 0) out.push_back('\0');
      }
    }
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.write(out.data(), static_cast<std::streamsize>(out.size()));
    return f.good();
  }

 private:
  std::string meta_;
  uint64_t n_meta_ = 0;
  std::vector<TensorDef> tensors_;
};

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = (argc > 1) ? argv[1] : ".";
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);

  // ---- 迷你 qwen2：dim=64, 4 头, KV 2 头(头维 16), FFN 128, 词表 8, 1 层 ----
  // 注意：K 系列要求最内层维度是 256 的倍数，所以 dim 必须 >= 256
  const int vocab = 8, dim = 256, hidden = 512, layers = 1;
  const int q_dim = dim;                    // n_heads * head_dim = 4 * 64
  const int kv_dim = (dim / 4) * 2;         // n_kv_heads * head_dim = 2 * 64 = 128

  ModelFile f;
  f.MetaStr("general.architecture", "qwen2");
  f.MetaStr("general.name", "tiny-qwen2");
  f.MetaU32("general.alignment", 32);
  f.MetaU32("qwen2.block_count", static_cast<uint32_t>(layers));
  f.MetaU32("qwen2.embedding_length", static_cast<uint32_t>(dim));
  f.MetaU32("qwen2.feed_forward_length", static_cast<uint32_t>(hidden));
  f.MetaU32("qwen2.attention.head_count", 4);
  f.MetaU32("qwen2.attention.head_count_kv", 2);
  f.MetaU32("qwen2.context_length", 128);
  f.MetaF32("qwen2.rope.freq_base", 1000000.0f);
  f.MetaF32("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
  f.MetaStrArray("tokenizer.ggml.tokens", {"<pad>", "a", "b", "c", "d", "e", "f", "g"});
  f.MetaU32("tokenizer.ggml.bos_token_id", 1);
  f.MetaU32("tokenizer.ggml.eos_token_id", 2);

  // 张量按 GGUF 的 ne 顺序（最内层在前）：attn_q 是 [dim, q_dim]，映射后变成 [q_dim, dim]
  f.F32Tensor("token_embd.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(vocab)}, 0.5f);
  f.F32Tensor("output_norm.weight", {static_cast<uint64_t>(dim)}, 1.0f);
  f.F32Tensor("blk.0.attn_norm.weight", {static_cast<uint64_t>(dim)}, 1.0f);
  f.Q80Tensor("blk.0.attn_q.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(q_dim)});
  f.Q40Tensor("blk.0.attn_k.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(kv_dim)});
  f.F32Tensor("blk.0.attn_v.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(kv_dim)}, 2.0f);
  f.F32Tensor("blk.0.attn_output.weight", {static_cast<uint64_t>(q_dim), static_cast<uint64_t>(dim)}, 0.25f);
  f.F32Tensor("blk.0.ffn_norm.weight", {static_cast<uint64_t>(dim)}, 1.0f);
  f.Q4KTensor("blk.0.ffn_gate.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(hidden)});
  f.F32Tensor("blk.0.ffn_up.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(hidden)}, 0.1f);
  f.Q6KTensor("blk.0.ffn_down.weight", {static_cast<uint64_t>(hidden), static_cast<uint64_t>(dim)});
  // 故意不写 output.weight：走 lm_head 复用 token_embedding 的分支

  const std::string path = dir + "/tiny_qwen2.gguf";
  Check(f.Save(path), "生成迷你模型文件");

  std::printf("[LoadGgufModel]\n");
  MiniLlamaModel model = LoadGgufModel(path);
  Check(model.loaded, "模型加载成功（失败原因: " + model.load_error + "）");
  if (!model.loaded) {
    std::printf("\n通过 %d 项，失败 %d 项\n", g_pass, g_fail);
    return 1;
  }

  // ---- 配置 ----
  CheckEq(model.config.n_layers, layers, "n_layers");
  CheckEq(model.config.dim, dim, "dim");
  CheckEq(model.config.hidden_dim, hidden, "hidden_dim");
  CheckEq(model.config.n_heads, 4, "n_heads");
  CheckEq(model.config.n_kv_heads, 2, "n_kv_heads");
  CheckEq(model.config.head_dim, dim / 4, "head_dim = dim / n_heads");
  CheckEq(model.config.vocab_size, vocab, "vocab_size（来自 tokenizer.ggml.tokens 长度）");
  CheckEq(model.config.max_seq_len, 128, "max_seq_len");
  Check(model.config.rope_type == RopeType::kNeoX, "qwen2 应当自动选 kNeoX");
  Check(std::fabs(model.config.rope_theta - 1000000.0f) < 1.0f, "rope_theta");
  Check(std::fabs(model.config.rms_norm_eps - 1e-6f) < 1e-12f, "rms_norm_eps");

  // ---- 全局权重 ----
  Check(model.token_embedding.shape == std::vector<int>({vocab, dim}), "token_embedding 形状 [vocab, dim]");
  // 词嵌入现在保持压缩态（只反量化被查表用到的那一行）
  Check(model.token_embedding.type == QuantType::kF32, "token_embedding 保留原始类型");
  Tensor emb = ToTensor(model.token_embedding);
  Check(std::fabs(emb.data[0] - 0.5f) < 1e-6f, "token_embedding 数值");
  Check(model.final_norm.shape == std::vector<int>({dim}), "final_norm 形状");

  // ---- 层权重 ----
  CheckEq(static_cast<long long>(model.layers.size()), layers, "层数");
  const LayerWeights& lw = model.layers[0];
  Check(lw.wq.shape == std::vector<int>({q_dim, dim}), "wq 形状 [q_dim, dim]");
  Check(lw.wq.type == QuantType::kQ80, "wq 保留 Q8_0 压缩态");
  Check(lw.wk.shape == std::vector<int>({kv_dim, dim}), "wk 形状 [kv_dim, dim]");
  Check(lw.wk.type == QuantType::kQ40, "wk 保留 Q4_0 压缩态");
  Check(lw.wv.shape == std::vector<int>({kv_dim, dim}), "wv 形状 [kv_dim, dim]");
  Check(lw.wo.shape == std::vector<int>({dim, q_dim}), "wo 形状 [dim, q_dim]");
  Check(lw.w_gate.shape == std::vector<int>({hidden, dim}), "w_gate 形状 [hidden, dim]");
  Check(lw.w_down.shape == std::vector<int>({dim, hidden}), "w_down 形状 [dim, hidden]");
  Check(lw.attention_norm.shape == std::vector<int>({dim}), "attention_norm 形状");
  Check(lw.ffn_norm.shape == std::vector<int>({dim}), "ffn_norm 形状");

  // ---- 反量化抽查 ----
  Tensor wq = ToTensor(lw.wq);
  Check(wq.shape == std::vector<int>({q_dim, dim}), "wq 反量化后形状不变");
  Check(std::fabs(wq.data[0] - 0.0f) < 1e-6f, "Q8_0 第 0 个元素 = qs[0] = 0");
  Check(std::fabs(wq.data[31] - 31.0f) < 1e-6f, "Q8_0 第 31 个元素 = 31");
  Check(std::fabs(wq.data[32] - 0.0f) < 1e-6f, "第二块重新从 0 开始");

  Tensor wk = ToTensor(lw.wk);
  Check(std::fabs(wk.data[0] + 8.0f) < 1e-6f, "Q4_0 nibble=0 时反量化 = -8");

  // ---- K 系列：loader 通路 + 反量化 ----
  Check(lw.w_gate.type == QuantType::kQ4K, "w_gate 保留 Q4_K 压缩态");
  Tensor gate = ToTensor(lw.w_gate);
  Check(gate.shape == std::vector<int>({hidden, dim}), "Q4_K 反量化后形状不变");
  Check(std::fabs(gate.data[0] - 1.0f) < 1e-6f, "Q4_K（scale=1, nibble=1, 无 min）应为 1.0");
  Check(std::fabs(gate.data[255] - 1.0f) < 1e-6f, "Q4_K 超级块末尾也是 1.0");
  Check(std::fabs(gate.data[256 * 7 + 37] - 1.0f) < 1e-6f, "跨超级块抽查");

  Check(lw.w_down.type == QuantType::kQ6K, "w_down 保留 Q6_K 压缩态");
  Tensor down = ToTensor(lw.w_down);
  Check(down.shape == std::vector<int>({dim, hidden}), "Q6_K 反量化后形状不变");
  Check(std::fabs(down.data[0] + 32.0f) < 1e-6f, "Q6_K 全 0 时 (0-32)*1*1 = -32");
  Check(std::fabs(down.data[12345] + 32.0f) < 1e-6f, "Q6_K 中段抽查");

  // ---- lm_head 回退：没有 output.weight 时直接复用 token_embedding（tied weights，零拷贝）----
  Check(model.lm_head_tied, "没有 output.weight 时应当标记为 tied weights");
  Check(model.lm_head.shape.empty(), "tied 时 lm_head 不复制数据（应为空）");
  Tensor lm = ToTensor(model.token_embedding);  // 有效的输出头就是词嵌入表
  Check(std::fabs(lm.data[0] - 0.5f) < 1e-6f, "输出头数值来自 token_embedding");
  // 按行反量化：取第 1 行，验证和整表解出来的对应行一致
  Tensor row1 = DequantizeRow(model.token_embedding, 1);
  Check(row1.shape == std::vector<int>({dim}), "DequantizeRow 形状 [dim]");
  Check(std::fabs(row1.data[0] - lm.data[dim]) < 1e-6f, "DequantizeRow 与整表第 1 行一致");

  // ---- 坏模型：缺张量必须报错而不是崩 ----
  {
    ModelFile bad;
    bad.MetaStr("general.architecture", "qwen2");
    bad.MetaU32("general.alignment", 32);
    bad.MetaU32("qwen2.block_count", 1);
    bad.MetaU32("qwen2.embedding_length", static_cast<uint32_t>(dim));
    bad.MetaU32("qwen2.feed_forward_length", static_cast<uint32_t>(hidden));
    bad.MetaU32("qwen2.attention.head_count", 4);
    bad.MetaU32("qwen2.attention.head_count_kv", 2);
    bad.MetaU32("qwen2.context_length", 128);
    bad.MetaStrArray("tokenizer.ggml.tokens", {"a", "b"});
    bad.F32Tensor("token_embd.weight", {static_cast<uint64_t>(dim), static_cast<uint64_t>(vocab)}, 0.5f);
    const std::string bad_path = dir + "/tiny_missing.gguf";
    Check(bad.Save(bad_path), "生成缺张量的模型");
    MiniLlamaModel m2 = LoadGgufModel(bad_path);
    Check(!m2.loaded, "缺张量时 loaded 应为 false");
    Check(m2.load_error.find("Missing tensor") != std::string::npos ||
              !m2.load_error.empty(),
          "应当给出错误原因: " + m2.load_error);
  }

  std::printf("\n通过 %d 项，失败 %d 项\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
