// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_SAMPLER_H_
#define INCLUDE_MINI_LLAMA_SAMPLER_H_

#include <cstdint>
#include <random>
#include <vector>

namespace llama {

// 采样参数。默认值是按"能出人话但又不太发散"调的。
struct SamplerConfig {
  int top_k = 40;              // 只在前 k 个候选里抽（<=0 表示不限制）
  float top_p = 0.95f;         // 核采样：累计概率达到 top_p 就截断（>=1 表示不限制）
  float temperature = 0.7f;    // <=0 表示贪心（直接取最大），否则按 1/T 缩放 logits
  int seed = -1;               // <0 用随机种子；>=0 时同种子同序列，便于复现
};

class Sampler {
 public:
  explicit Sampler(const SamplerConfig& config);
  Sampler() : Sampler(SamplerConfig{}) {}

  // 从 logits 里选一个 token id
  int Sample(const std::vector<float>& logits);

  const SamplerConfig& config() const { return config_; }
  void set_config(const SamplerConfig& c);

 private:
  SamplerConfig config_;
  std::mt19937 rng_;
};

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_SAMPLER_H_
