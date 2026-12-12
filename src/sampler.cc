// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace llama {
namespace {

struct Candidate {
  int id;
  float logit;
};

}  // namespace

Sampler::Sampler(const SamplerConfig& config) : config_(config) {
  if (config_.seed >= 0) {
    rng_.seed(static_cast<uint32_t>(config_.seed));
  } else {
    std::random_device rd;
    rng_.seed(rd());
  }
}

void Sampler::set_config(const SamplerConfig& c) {
  config_ = c;
  if (config_.seed >= 0) {
    rng_.seed(static_cast<uint32_t>(config_.seed));
  }
}

int Sampler::Sample(const std::vector<float>& logits) {
  if (logits.empty()) {
    throw std::runtime_error("Sampler::Sample 收到空的 logits");
  }

  // temperature <= 0：贪心，直接取最大（并列取最靠前的）
  if (!(config_.temperature > 0.0f)) {
    size_t best = 0;
    for (size_t i = 1; i < logits.size(); ++i) {
      if (logits[i] > logits[best]) best = i;
    }
    return static_cast<int>(best);
  }

  // 找最大值做平移，避免 exp 溢出
  float max_logit = logits[0];
  for (float v : logits) max_logit = std::max(max_logit, v);

  std::vector<Candidate> cands;
  cands.reserve(logits.size());
  for (size_t i = 0; i < logits.size(); ++i) {
    // -inf 直接排除（NaN 也一并排除，避免污染分布）
    if (!std::isfinite(logits[i])) continue;
    cands.push_back({static_cast<int>(i), logits[i]});
  }
  if (cands.empty()) {
    throw std::runtime_error("Sampler::Sample 的 logits 里没有任何有限值");
  }

  // top-k：按 logit 从大到小排序后截断
  const int k = config_.top_k;
  if (k > 0 && static_cast<size_t>(k) < cands.size()) {
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const Candidate& a, const Candidate& b) {
                        return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
                      });
    cands.resize(static_cast<size_t>(k));
  } else {
    std::sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
      return a.logit != b.logit ? a.logit > b.logit : a.id < b.id;
    });
  }

  // 温度缩放 + softmax
  const float inv_t = 1.0f / config_.temperature;
  double sum = 0.0;
  for (auto& c : cands) {
    c.logit = std::exp((c.logit - max_logit) * inv_t);
    sum += c.logit;
  }
  if (!(sum > 0.0)) {
    // 极端情况下全部下溢，退回贪心
    return cands.front().id;
  }
  for (auto& c : cands) c.logit = static_cast<float>(c.logit / sum);

  // top-p（核采样）：只保留累计概率刚超过 p 的那些
  if (config_.top_p > 0.0f && config_.top_p < 1.0f) {
    double cum = 0.0;
    size_t keep = 0;
    for (; keep < cands.size(); ++keep) {
      cum += cands[keep].logit;
      if (cum >= config_.top_p) {
        ++keep;
        break;
      }
    }
    if (keep == 0) keep = 1;
    cands.resize(keep);
    // 重新归一化
    double s2 = 0.0;
    for (const auto& c : cands) s2 += c.logit;
    if (s2 > 0.0) {
      for (auto& c : cands) c.logit = static_cast<float>(c.logit / s2);
    }
  }

  // 按权重抽一个（std::discrete_distribution 不能直接传权重数组，手工累积即可）
  std::uniform_real_distribution<double> u(0.0, 1.0);
  double r = u(rng_);
  double acc = 0.0;
  for (const auto& c : cands) {
    acc += c.logit;
    if (r <= acc) return c.id;
  }
  return cands.back().id;
}

}  // namespace llama
