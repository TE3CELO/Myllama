// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_FORWARD_H_
#define INCLUDE_MINI_LLAMA_FORWARD_H_

#include <string>
#include <vector>

#include "model.h"
#include "tensor.h"

namespace llama {

struct ForwardOptions {
  int max_seq_len = 512;  // KV cache 能放多少 token（不能超过模型训练长度）
};

// 单序列推理引擎：一次喂一个 token（prefill 就是循环喂），返回该位置的 logits。
// 内部维护 KV cache，所以第 i 次调用必须传 pos = i（从 0 开始连续）。
class Engine {
 public:
  Engine() = default;

  // 不接管 model 的所有权，model 必须比 Engine 活得久
  bool Init(const MiniLlamaModel* model, const ForwardOptions& options, std::string* error);

  // token ∈ [0, vocab_size)，pos ∈ [0, max_seq_len)
  // 返回值指向内部缓冲区，下一次 Forward 会覆盖，别长期持有。
  const std::vector<float>& Forward(int token, int pos);

  void Reset();
  int max_seq_len() const { return opt_.max_seq_len; }
  int kv_dim() const { return kv_dim_; }
  int n_layers() const { return n_layers_; }
  const ModelConfig& config() const { return model_->config; }

  // 给 debug / benchmark 用的只读视图（KV cache 是以 [layer][pos][kv_dim] 展平存的）
  const std::vector<float>& k_cache() const { return k_cache_; }
  const std::vector<float>& v_cache() const { return v_cache_; }

 private:
  // KV cache 寻址：把 (layer, pos, kv_head) 换算成下标，避免每处都手写乘加公式
  size_t RowOffset(int layer, int pos) const {
    return (static_cast<size_t>(layer) * static_cast<size_t>(opt_.max_seq_len) +
            static_cast<size_t>(pos)) *
           static_cast<size_t>(kv_dim_);
  }
  float* KLayerSlot(int layer, int pos) { return k_cache_.data() + RowOffset(layer, pos); }
  float* VLayerSlot(int layer, int pos) { return v_cache_.data() + RowOffset(layer, pos); }
  float* KSlot(int layer, int pos, int kv_head) {
    return KLayerSlot(layer, pos) + static_cast<size_t>(kv_head) * config().head_dim;
  }
  float* VSlot(int layer, int pos, int kv_head) {
    return VLayerSlot(layer, pos) + static_cast<size_t>(kv_head) * config().head_dim;
  }

  const MiniLlamaModel* model_ = nullptr;
  ForwardOptions opt_;

  // KV cache：按层连续存放，[layer][pos][kv_dim]
  std::vector<float> k_cache_;
  std::vector<float> v_cache_;
  int kv_dim_ = 0;
  int n_layers_ = 0;

  // 复用的中间缓冲区（避免每个 token 反复分配）
  Tensor x_;
  Tensor h_;
  Tensor q_;
  Tensor k_;
  Tensor v_;
  Tensor q2d_;   // [n_heads, head_dim] 视图，喂给 Rope
  Tensor k2d_;   // [n_kv_heads, head_dim]
  Tensor attn_;  // [q_dim]
  Tensor gate_;
  Tensor up_;
  Tensor act_;
  Tensor proj_;
  std::vector<std::vector<float>> head_scores_;  // 每个注意力头一份分数缓冲（可并行）
  std::vector<float> logits_;
};

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_FORWARD_H_
