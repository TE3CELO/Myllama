// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_DEBUG_H_
#define INCLUDE_MINI_LLAMA_DEBUG_H_

#include <cstddef>
#include <string>
#include <vector>

#include "forward.h"
#include "model.h"
#include "tensor.h"
#include "tokenizer.h"

namespace llama {

// ---------------------------------------------------------------------------
// Benchmark result
// ---------------------------------------------------------------------------
struct BenchmarkResult {
  int n_prompt_tokens = 0;
  int n_generated_tokens = 0;
  int n_decode_tokens = 0;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;

  double tokens_per_sec() const {
    double total_ms = prefill_ms + decode_ms;
    if (total_ms <= 0.0) {
      return 0.0;
    }
    return n_generated_tokens * 1000.0 / total_ms;
  }

  double decode_tokens_per_sec() const {
    if (decode_ms <= 0.0 || n_decode_tokens <= 0) {
      return 0.0;
    }
    return n_decode_tokens * 1000.0 / decode_ms;
  }
};

// ---------------------------------------------------------------------------
// Debug dump helpers
// ---------------------------------------------------------------------------
void DumpTensorShape(const Tensor& t, const std::string& name);
// logits 在本项目里是裸的 std::vector<float>（Engine::Forward 的返回值），
// 所以这里收 vector 而不是 Tensor；tokenizer 可选，给了就顺带打印 token 文本。
void DumpLogitsTopK(const std::vector<float>& logits, int k,
                    const ITokenizer* tokenizer = nullptr);
void DumpKvCacheInfo(const Engine& engine, int current_pos = -1);

// ---------------------------------------------------------------------------
// Benchmark runner
// ---------------------------------------------------------------------------
// Runs prefill + decode and returns timing stats.
// If verbose is true, prints debug dumps after each step.
BenchmarkResult RunBenchmark(const MiniLlamaModel& model, const ITokenizer* tokenizer,
                             const std::vector<int>& prompt_tokens, int n_predict,
                             unsigned int seed, bool verbose, int ctx = 512);

// 权重占用：实际存储 vs 全 F32 等价（用来算量化压缩比）
size_t ModelWeightBytes(const MiniLlamaModel& model);
size_t ModelWeightBytesF32(const MiniLlamaModel& model);

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_DEBUG_H_
