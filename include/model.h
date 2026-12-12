// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_MODEL_H_
#define INCLUDE_MINI_LLAMA_MODEL_H_

#include <string>
#include <vector>

#include "ops.h"
#include "quant.h"
#include "tensor.h"

namespace llama {

// 模型超参数（由 gguf_loader 从 GGUF 元数据里读出来）
struct ModelConfig {
  int n_layers = 0;     // 层数
  int dim = 0;          // 隐藏层维度（n_embd）
  int hidden_dim = 0;   // FFN 中间维度（n_ff）
  int n_heads = 0;      // Q 的头数
  int n_kv_heads = 0;   // K/V 头数（GQA/MQA 时小于 n_heads）
  int head_dim = 0;     // 每个头的维度 = dim / n_heads
  int max_seq_len = 0;  // 上下文长度
  int vocab_size = 0;
  float rope_theta = 10000.0f;
  float rms_norm_eps = 1e-5f;
  RopeType rope_type = RopeType::kNormal;  // qwen2 用 kNeoX
};

// 一个 transformer 层的权重。形状都按"行主序、[out, in]"存，和 MapShape 的翻转一致。
struct LayerWeights {
  Tensor attention_norm;   // [dim]
  QuantizedTensor wq;      // [q_dim, dim]
  QuantizedTensor wk;      // [kv_dim, dim]
  QuantizedTensor wv;      // [kv_dim, dim]
  Tensor bq;               // [q_dim]   可选（llama 没有，qwen2 有）
  Tensor bk;               // [kv_dim]  可选
  Tensor bv;               // [kv_dim]  可选
  QuantizedTensor wo;      // [dim, q_dim]
  Tensor ffn_norm;         // [dim]
  QuantizedTensor w_gate;  // [hidden_dim, dim]
  QuantizedTensor w_up;    // [hidden_dim, dim]
  QuantizedTensor w_down;  // [dim, hidden_dim]
};

// 整个模型。loaded == false 时 load_error 里是失败原因。
struct MiniLlamaModel {
  ModelConfig config;
  // 词嵌入保持压缩态：查表时只反量化一行（整表解成 F32 要 545MB，白花内存）
  QuantizedTensor token_embedding;   // [vocab, dim]
  std::vector<LayerWeights> layers;  // 长度 = config.n_layers
  Tensor final_norm;                 // [dim]
  QuantizedTensor lm_head;           // [vocab, dim]（文件里没有 output.weight 时留空）
  // true 表示 lm_head 就是 token_embedding（llama/qwen2 的 tied weights），此时 lm_head 为空，
  // 前向直接用 token_embedding 当输出头，省下一整份权重。
  bool lm_head_tied = false;
  bool loaded = false;
  std::string load_error;
};

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_MODEL_H_
