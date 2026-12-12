// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

// Qwen2 / LLaMA 风格的 decoder-only 前向：
//   x = embedding[token]
//   for layer:
//     h = RmsNorm(x, attn_norm)
//     q,k,v = Wq/Wk/Wv · h (+ bias)
//     RoPE(q, k, pos)
//     attention(q, K[0..pos], V[0..pos])   ← GQA：多个 Q 头共享一组 KV 头
//     x += Wo · attn
//     h = RmsNorm(x, ffn_norm)
//     x += W_down · (SiLU(W_gate·h) * (W_up·h))
//   x = RmsNorm(x, final_norm)
//   logits = lm_head · x

#include "forward.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ops.h"
#include "quant.h"
#include "thread_pool.h"

namespace llama {
namespace {

void AddBiasInPlace(Tensor& y, const Tensor& bias) {
  if (bias.size() == 0) return;  // 没有 bias（llama 就是这种）
  if (bias.size() != y.size()) {
    throw std::runtime_error("bias 长度和输出长度不一致");
  }
  for (size_t i = 0; i < y.size(); ++i) y.data[i] += bias.data[i];
}

// 在 pos+1 个分数上做 softmax（原地）
void SoftmaxInPlace(float* p, int n) {
  float max_v = p[0];
  for (int i = 1; i < n; ++i) max_v = std::max(max_v, p[i]);
  double sum = 0.0;
  for (int i = 0; i < n; ++i) {
    p[i] = std::exp(p[i] - max_v);
    sum += p[i];
  }
  if (!(sum > 0.0)) return;  // 理论上不会发生
  const float inv = static_cast<float>(1.0 / sum);
  for (int i = 0; i < n; ++i) p[i] *= inv;
}

}  // namespace

bool Engine::Init(const MiniLlamaModel* model, const ForwardOptions& options, std::string* error) {
  auto fail = [&](const std::string& msg) {
    if (error != nullptr) *error = msg;
    return false;
  };
  if (model == nullptr || !model->loaded) {
    return fail("Engine::Init: 模型没有加载");
  }
  const ModelConfig& c = model->config;

  if (c.n_heads <= 0 || c.n_kv_heads <= 0 || c.head_dim <= 0) return fail("Engine::Init: head 配置非法");
  if (c.n_heads % c.n_kv_heads != 0) return fail("Engine::Init: n_heads 不是 n_kv_heads 的整数倍");
  if (c.dim != c.n_heads * c.head_dim) return fail("Engine::Init: dim != n_heads * head_dim");
  if (model->layers.size() != static_cast<size_t>(c.n_layers)) return fail("Engine::Init: 层数对不上");
  if (model->token_embedding.shape.size() != 2) return fail("Engine::Init: 词嵌入不是二维");
  if (model->token_embedding.shape[0] != c.vocab_size) return fail("Engine::Init: 词嵌入行数与 vocab 不符");

  model_ = model;
  opt_ = options;
  if (opt_.max_seq_len <= 0) opt_.max_seq_len = 512;
  if (c.max_seq_len > 0 && opt_.max_seq_len > c.max_seq_len) {
    opt_.max_seq_len = c.max_seq_len;  // 不要超过模型训练长度
  }
  n_layers_ = c.n_layers;
  kv_dim_ = c.n_kv_heads * c.head_dim;

  const size_t cache_size = static_cast<size_t>(n_layers_) * static_cast<size_t>(opt_.max_seq_len) *
                            static_cast<size_t>(kv_dim_);
  k_cache_.assign(cache_size, 0.0f);
  v_cache_.assign(cache_size, 0.0f);

  const int q_dim = c.n_heads * c.head_dim;
  x_ = Tensor({c.dim}, 0.0f);
  h_ = Tensor({c.dim}, 0.0f);
  q_ = Tensor({q_dim}, 0.0f);
  k_ = Tensor({kv_dim_}, 0.0f);
  v_ = Tensor({kv_dim_}, 0.0f);
  q2d_ = Tensor({c.n_heads, c.head_dim}, 0.0f);
  k2d_ = Tensor({c.n_kv_heads, c.head_dim}, 0.0f);
  attn_ = Tensor({q_dim}, 0.0f);
  gate_ = Tensor({c.hidden_dim}, 0.0f);
  up_ = Tensor({c.hidden_dim}, 0.0f);
  act_ = Tensor({c.hidden_dim}, 0.0f);
  proj_ = Tensor({c.dim}, 0.0f);
  // 每个注意力头一份分数缓冲：长上下文时可以并行算多个头而互不干扰
  head_scores_.assign(static_cast<size_t>(c.n_heads),
                      std::vector<float>(static_cast<size_t>(opt_.max_seq_len), 0.0f));
  logits_.resize(static_cast<size_t>(c.vocab_size));
  return true;
}

void Engine::Reset() {
  std::fill(k_cache_.begin(), k_cache_.end(), 0.0f);
  std::fill(v_cache_.begin(), v_cache_.end(), 0.0f);
}

const std::vector<float>& Engine::Forward(int token, int pos) {
  if (model_ == nullptr) {
    throw std::runtime_error("Engine::Forward 在 Init 之前被调用");
  }
  const ModelConfig& c = model_->config;
  if (token < 0 || token >= c.vocab_size) {
    throw std::runtime_error("Engine::Forward: token id 越界: " + std::to_string(token));
  }
  if (pos < 0 || pos >= opt_.max_seq_len) {
    throw std::runtime_error("Engine::Forward: pos 越界: " + std::to_string(pos) +
                             "（KV cache 容量 " + std::to_string(opt_.max_seq_len) + "）");
  }

  const int dim = c.dim;
  const int head_dim = c.head_dim;
  const int n_heads = c.n_heads;
  const int n_kv_heads = c.n_kv_heads;
  const int group = n_heads / n_kv_heads;  // 每多少个 Q 头共享一组 KV
  const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

  // 1. 词嵌入：token_embedding 是 [vocab, dim] 的压缩权重，只反量化这一行
  Tensor emb = DequantizeRow(model_->token_embedding, token);
  std::memcpy(x_.data.data(), emb.data.data(), sizeof(float) * static_cast<size_t>(dim));

  for (int layer = 0; layer < n_layers_; ++layer) {
    const LayerWeights& lw = model_->layers[static_cast<size_t>(layer)];

    // 2. attention 前的 RMSNorm
    h_ = RmsNorm(x_, lw.attention_norm, c.rms_norm_eps);

    // 3. Q/K/V 投影（量化权重）+ bias
    q_ = Linear(h_, lw.wq);
    AddBiasInPlace(q_, lw.bq);
    k_ = Linear(h_, lw.wk);
    AddBiasInPlace(k_, lw.bk);
    v_ = Linear(h_, lw.wv);
    AddBiasInPlace(v_, lw.bv);

    // 4. RoPE（GQA：q 有 n_heads 个头，k 只有 n_kv_heads 个）
    std::memcpy(q2d_.data.data(), q_.data.data(), sizeof(float) * q_.size());
    std::memcpy(k2d_.data.data(), k_.data.data(), sizeof(float) * k_.size());
    Rope(q2d_, k2d_, pos, c.rope_theta, c.rope_type);

    // 5. 写进 KV cache（用 KeySlot/ValueSlot 拿指针，避免到处手写下标公式）
    std::memcpy(KLayerSlot(layer, pos), k2d_.data.data(),
                sizeof(float) * static_cast<size_t>(kv_dim_));
    std::memcpy(VLayerSlot(layer, pos), v_.data.data(),
                sizeof(float) * static_cast<size_t>(kv_dim_));

    // 6. 注意力：逐个 Q 头算 [0..pos] 上的加权和
    const int n_ctx = pos + 1;
    auto compute_head = [&](int head) {
      const int kv_head = head / group;
      const float* qh = q2d_.data.data() + static_cast<size_t>(head) * head_dim;
      // 每个头用自己独立的分数缓冲，这样多个头可以真并行，不会互相踩
      float* sc = head_scores_[static_cast<size_t>(head)].data();
      for (int t = 0; t < n_ctx; ++t) {
        const float* kt = KSlot(layer, t, kv_head);
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d) dot += qh[d] * kt[d];
        sc[t] = dot * attn_scale;
      }
      SoftmaxInPlace(sc, n_ctx);
      float* out = attn_.data.data() + static_cast<size_t>(head) * head_dim;
      std::fill(out, out + head_dim, 0.0f);
      for (int t = 0; t < n_ctx; ++t) {
        const float p = sc[t];
        const float* vt = VSlot(layer, t, kv_head);
        for (int d = 0; d < head_dim; ++d) out[d] += p * vt[d];
      }
    };

    // 上下文很长时，14 个头的活才够分摊给线程；短上下文直接串行（省派活开销）
    constexpr int kHeadParallelMinCtx = 128;
    if (n_ctx >= kHeadParallelMinCtx && n_heads >= 4) {
      ParallelForSlices(n_heads, std::min(GetThreadCount(), n_heads), [&](int begin, int end) {
        for (int head = begin; head < end; ++head) compute_head(head);
      });
    } else {
      for (int head = 0; head < n_heads; ++head) compute_head(head);
    }

    // 7. 输出投影 + 残差
    proj_ = Linear(attn_, lw.wo);
    for (int i = 0; i < dim; ++i) x_.data[i] += proj_.data[i];

    // 8. FFN：RmsNorm → SwiGLU → down → 残差
    h_ = RmsNorm(x_, lw.ffn_norm, c.rms_norm_eps);
    gate_ = Linear(h_, lw.w_gate);
    up_ = Linear(h_, lw.w_up);
    act_ = SwiGlu(gate_, up_);
    proj_ = Linear(act_, lw.w_down);
    for (int i = 0; i < dim; ++i) x_.data[i] += proj_.data[i];
  }

  // 9. 最终归一化 + 输出头
  h_ = RmsNorm(x_, model_->final_norm, c.rms_norm_eps);
  // tied weights：文件里没有 output.weight 时，输出头就是词嵌入表本身
  const QuantizedTensor& head = model_->lm_head_tied ? model_->token_embedding : model_->lm_head;
  Tensor lg = Linear(h_, head);
  std::memcpy(logits_.data(), lg.data.data(), sizeof(float) * static_cast<size_t>(c.vocab_size));
  return logits_;
}

}  // namespace llama
