// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "debug.h"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "quant.h"
#include "sampler.h"

namespace llama {
namespace {

// 一个量化权重实际占多少字节（按当前装着的那个 *_data 算）
size_t QuantizedBytes(const QuantizedTensor& q) {
  return q.f32_data.size() * sizeof(float) + q.q8_0_data.size() * sizeof(BlockQ80) +
         q.q4_0_data.size() * sizeof(BlockQ40) + q.q4_1_data.size() * sizeof(BlockQ41) +
         q.q2_k_data.size() * sizeof(BlockQ2K) + q.q3_k_data.size() * sizeof(BlockQ3K) +
         q.q4_k_data.size() * sizeof(BlockQ4K) + q.q5_k_data.size() * sizeof(BlockQ5K) +
         q.q6_k_data.size() * sizeof(BlockQ6K) + q.q8_k_data.size() * sizeof(BlockQ8K);
}

size_t QuantizedNumel(const QuantizedTensor& q) {
  size_t n = 1;
  for (int d : q.shape) {
    n *= static_cast<size_t>(d);
  }
  return n;
}

size_t TensorBytes(const Tensor& t) { return t.size() * sizeof(float); }

double MsBetween(std::chrono::steady_clock::time_point a,
                 std::chrono::steady_clock::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

std::string TokenText(const ITokenizer* tokenizer, int id) {
  if (tokenizer == nullptr) {
    return "";
  }
  return tokenizer->DecodeToken(id);
}

}  // namespace

// ---------------------------------------------------------------------------
// DumpTensorShape
// ---------------------------------------------------------------------------
void DumpTensorShape(const Tensor& t, const std::string& name) {
  std::cout << "  tensor: " << name;
  std::cout << " shape=[";
  for (size_t i = 0; i < t.shape.size(); ++i) {
    if (i > 0) {
      std::cout << ", ";
    }
    std::cout << t.shape[i];
  }
  std::cout << "] dtype=f32 size=" << t.size() << "\n";
}

// ---------------------------------------------------------------------------
// DumpLogitsTopK
// ---------------------------------------------------------------------------
void DumpLogitsTopK(const std::vector<float>& logits, int k,
                    const ITokenizer* tokenizer) {
  const int vocab_size = static_cast<int>(logits.size());
  if (vocab_size == 0) {
    std::cout << "  logits: empty\n";
    return;
  }
  if (k <= 0 || k > vocab_size) {
    k = vocab_size;
  }

  // 收集 (value, index) 对
  std::vector<std::pair<float, int>> pairs;
  pairs.reserve(static_cast<size_t>(vocab_size));
  for (int i = 0; i < vocab_size; ++i) {
    pairs.push_back({logits[static_cast<size_t>(i)], i});
  }

  // 按值从大到小排序（只排前 k 个）
  std::partial_sort(pairs.begin(), pairs.begin() + k, pairs.end(),
                    [](const auto& a, const auto& b) { return a.first > b.first; });

  std::cout << "  logits top-" << k << ":\n";
  for (int i = 0; i < k; ++i) {
    std::cout << "    [" << std::setw(3) << i << "] id=" << std::setw(6) << pairs[i].second
              << " value=" << std::fixed << std::setprecision(6) << pairs[i].first;
    if (tokenizer != nullptr) {
      std::cout << "  token='" << TokenText(tokenizer, pairs[i].second) << "'";
    }
    std::cout << "\n";
  }
}

// ---------------------------------------------------------------------------
// DumpKvCacheInfo
// ---------------------------------------------------------------------------
void DumpKvCacheInfo(const Engine& engine, int current_pos) {
  const ModelConfig& c = engine.config();
  const int n_layers = engine.n_layers();
  const int seq_len = engine.max_seq_len();
  const int kv_dim = engine.kv_dim();
  std::cout << "  KV cache: layers=" << n_layers << " seq_len=" << seq_len
            << " n_kv_heads=" << c.n_kv_heads << " head_dim=" << c.head_dim << "\n";
  if (current_pos >= 0) {
    std::cout << "    current_pos: " << current_pos << "\n";
  }
  // 本项目把 cache 展平成 [layers][seq][kv_dim] 一维存
  std::cout << "    keys shape: [" << n_layers << ", " << seq_len << ", " << kv_dim << "]"
            << " (" << engine.k_cache().size() * sizeof(float) / 1024 << " KB)\n";
  std::cout << "    values shape: [" << n_layers << ", " << seq_len << ", " << kv_dim << "]"
            << " (" << engine.v_cache().size() * sizeof(float) / 1024 << " KB)\n";
}

// ---------------------------------------------------------------------------
// RunBenchmark
// ---------------------------------------------------------------------------
BenchmarkResult RunBenchmark(const MiniLlamaModel& model, const ITokenizer* tokenizer,
                             const std::vector<int>& prompt_tokens, int n_predict,
                             unsigned int seed, bool verbose, int ctx) {
  BenchmarkResult result;
  result.n_prompt_tokens = static_cast<int>(prompt_tokens.size());
  if (prompt_tokens.empty()) {
    std::cout << "[bench] empty prompt, nothing to do\n";
    return result;
  }

  ForwardOptions options;
  options.max_seq_len = ctx;
  Engine engine;
  std::string error;
  if (!engine.Init(&model, options, &error)) {
    throw std::runtime_error("RunBenchmark: " + error);
  }

  // benchmark 用贪心解码：同 seed 同输入结果完全可复现
  SamplerConfig sampling;
  sampling.seed = static_cast<int>(seed);
  sampling.temperature = 0.0f;
  Sampler sampler(sampling);

  // Prefill
  if (verbose) {
    std::cout << "[verbose] prefill " << prompt_tokens.size() << " tokens\n";
  }

  const auto prefill_start = std::chrono::steady_clock::now();
  const std::vector<float>* logits = nullptr;
  for (size_t i = 0; i < prompt_tokens.size(); ++i) {
    logits = &engine.Forward(prompt_tokens[i], static_cast<int>(i));
  }
  const auto prefill_end = std::chrono::steady_clock::now();
  result.prefill_ms = MsBetween(prefill_start, prefill_end);

  if (verbose) {
    std::cout << "  tensor: logits shape=[" << logits->size()
              << "] dtype=f32 size=" << logits->size() << "\n";
    DumpLogitsTopK(*logits, 5, tokenizer);
    DumpKvCacheInfo(engine, static_cast<int>(prompt_tokens.size()) - 1);
  }

  // Decode
  const int max_seq = engine.max_seq_len();
  if (n_predict > 0 && result.n_prompt_tokens < max_seq) {
    std::vector<int> tokens = prompt_tokens;
    int next_token = sampler.Sample(*logits);
    tokens.push_back(next_token);
    ++result.n_generated_tokens;

    if (verbose) {
      std::cout << "[verbose] decode step 0: token=" << next_token;
      if (tokenizer != nullptr) {
        std::cout << " ('" << tokenizer->DecodeToken(next_token) << "')";
      }
      std::cout << "\n";
    }

    const auto decode_start = std::chrono::steady_clock::now();
    for (int i = 1; i < n_predict && static_cast<int>(tokens.size()) < max_seq; ++i) {
      logits = &engine.Forward(tokens.back(), static_cast<int>(tokens.size()) - 1);
      ++result.n_decode_tokens;
      next_token = sampler.Sample(*logits);
      tokens.push_back(next_token);
      ++result.n_generated_tokens;

      if (verbose) {
        std::cout << "[verbose] decode step " << i << ": token=" << next_token;
        if (tokenizer != nullptr) {
          std::cout << " ('" << tokenizer->DecodeToken(next_token) << "')";
        }
        std::cout << "\n";
        DumpLogitsTopK(*logits, 5, tokenizer);
      }
    }
    const auto decode_end = std::chrono::steady_clock::now();
    if (result.n_decode_tokens > 0) {
      result.decode_ms = MsBetween(decode_start, decode_end);
    }
  }

  if (verbose) {
    DumpKvCacheInfo(engine, static_cast<int>(prompt_tokens.size()) - 1 +
                                result.n_decode_tokens);
  }

  return result;
}

// ---------------------------------------------------------------------------
// Weight footprint
// ---------------------------------------------------------------------------
size_t ModelWeightBytes(const MiniLlamaModel& model) {
  size_t total = 0;
  total += QuantizedBytes(model.token_embedding);
  if (!model.lm_head_tied) {
    total += QuantizedBytes(model.lm_head);
  }
  total += TensorBytes(model.final_norm);
  for (const auto& lw : model.layers) {
    total += TensorBytes(lw.attention_norm);
    total += TensorBytes(lw.ffn_norm);
    total += TensorBytes(lw.bq);
    total += TensorBytes(lw.bk);
    total += TensorBytes(lw.bv);
    total += QuantizedBytes(lw.wq);
    total += QuantizedBytes(lw.wk);
    total += QuantizedBytes(lw.wv);
    total += QuantizedBytes(lw.wo);
    total += QuantizedBytes(lw.w_gate);
    total += QuantizedBytes(lw.w_up);
    total += QuantizedBytes(lw.w_down);
  }
  return total;
}

size_t ModelWeightBytesF32(const MiniLlamaModel& model) {
  size_t total = 0;
  total += QuantizedNumel(model.token_embedding) * sizeof(float);
  if (!model.lm_head_tied) {
    total += QuantizedNumel(model.lm_head) * sizeof(float);
  }
  total += TensorBytes(model.final_norm);
  for (const auto& lw : model.layers) {
    total += TensorBytes(lw.attention_norm);
    total += TensorBytes(lw.ffn_norm);
    total += TensorBytes(lw.bq);
    total += TensorBytes(lw.bk);
    total += TensorBytes(lw.bv);
    total += QuantizedNumel(lw.wq) * sizeof(float);
    total += QuantizedNumel(lw.wk) * sizeof(float);
    total += QuantizedNumel(lw.wv) * sizeof(float);
    total += QuantizedNumel(lw.wo) * sizeof(float);
    total += QuantizedNumel(lw.w_gate) * sizeof(float);
    total += QuantizedNumel(lw.w_up) * sizeof(float);
    total += QuantizedNumel(lw.w_down) * sizeof(float);
  }
  return total;
}

}  // namespace llama
