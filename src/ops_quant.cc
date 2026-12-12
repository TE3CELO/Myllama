// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

// 量化权重的线性变换：y = x · weightᵀ
// 放在单独文件里，是因为它同时要 ops 的接口和 quant 的块结构。

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "ops.h"
#include "quant.h"
#include "thread_pool.h"

#if defined(_M_X64) || defined(__x86_64__)
#include <smmintrin.h>  // SSE4.1：int8 → int32 的符号扩展指令
#define MINI_LLAMA_HAS_SSE41_INTRIN 1
#endif

namespace llama {
namespace {

#if MINI_LLAMA_HAS_SSE41_INTRIN && defined(__GNUC__)
// 只让这一个函数用 SSE4.1 指令集，不影响全局编译选项。
// x64 机器从 2008 年起都有 SSE4.1，运行时会先用 __builtin_cpu_supports 确认。
#pragma GCC push_options
#pragma GCC target("sse4.1")
#endif

// 一行 Q8_0 权重的点积：sum_blocks d_b * sum_j qs[j] * x[j]
// 这是整个前向里最热的循环（每 token 约 5 亿次乘加）。
float DotRowQ80(const BlockQ80* blocks, int nblocks, const float* x) {
#if MINI_LLAMA_HAS_SSE41_INTRIN
  static const bool kHasSse41 = __builtin_cpu_supports("sse4.1");
#endif
  float sum = 0.0f;
  for (int b = 0; b < nblocks; ++b) {
    const float d = HalfToFloat(blocks[b].d);
    const int8_t* q = blocks[b].qs;
    const float* xb = x + static_cast<size_t>(b) * kQ80BlockSize;
    float acc = 0.0f;
#if MINI_LLAMA_HAS_SSE41_INTRIN
    if (kHasSse41) {
      __m128 accv = _mm_setzero_ps();
      for (int j = 0; j < kQ80BlockSize; j += 4) {
        // 4 个 int8 → 4 个 int32 → 4 个 float，再和 x 的 4 个 float 相乘累加
        const __m128i q8 = _mm_cvtsi32_si128(*reinterpret_cast<const int32_t*>(q + j));
        const __m128 qf = _mm_cvtepi32_ps(_mm_cvtepi8_epi32(q8));
        accv = _mm_add_ps(accv, _mm_mul_ps(qf, _mm_loadu_ps(xb + j)));
      }
      accv = _mm_add_ps(accv, _mm_movehl_ps(accv, accv));
      accv = _mm_add_ss(accv, _mm_shuffle_ps(accv, accv, 1));
      acc = _mm_cvtss_f32(accv);
    } else
#endif
    {
      for (int j = 0; j < kQ80BlockSize; ++j) {
        acc += static_cast<float>(q[j]) * xb[j];
      }
    }
    sum += d * acc;
  }
  return sum;
}

#if MINI_LLAMA_HAS_SSE41_INTRIN && defined(__GNUC__)
#pragma GCC pop_options
#endif

float DotRowF32(const float* w, const float* x, int n) {
  float sum = 0.0f;
  for (int i = 0; i < n; ++i) sum += w[i] * x[i];
  return sum;
}

// 把 [begin, end) 这段展平后的输出元素算出来（idx -> row = idx / out, o = idx % out）
void ComputeRange(const float* x, const float* w_f32, const BlockQ80* w_q80, float* y, int in,
                  int out, int begin, int end) {
  const int nblocks = in / kQ80BlockSize;
  for (int idx = begin; idx < end; ++idx) {
    const int row = idx / out;
    const int o = idx % out;
    const float* xr = x + static_cast<size_t>(row) * in;
    if (w_q80 != nullptr) {
      y[idx] = DotRowQ80(w_q80 + static_cast<size_t>(o) * nblocks, nblocks, xr);
    } else {
      y[idx] = DotRowF32(w_f32 + static_cast<size_t>(o) * in, xr, in);
    }
  }
}

}  // namespace

Tensor Linear(const Tensor& x, const QuantizedTensor& weight) {
  if (x.dim() < 1) {
    throw std::runtime_error("Linear(quantized): 输入张量至少要有一维");
  }
  if (weight.shape.size() != 2) {
    throw std::runtime_error("Linear(quantized): 权重必须是二维");
  }
  const int in = weight.shape[1];
  const int out = weight.shape[0];
  if (x.shape.back() != in) {
    throw std::runtime_error("Linear(quantized): 输入最后一维是 " +
                             std::to_string(x.shape.back()) + "，权重要求的输入维度是 " +
                             std::to_string(in));
  }
  if (x.size() % static_cast<size_t>(in) != 0) {
    throw std::runtime_error("Linear(quantized): 输入元素数不是输入维度的整数倍");
  }

  std::vector<int> out_shape = x.shape;
  out_shape.back() = out;
  Tensor y(out_shape, 0.0f);

  const int rows = static_cast<int>(x.size() / static_cast<size_t>(in));
  const int total = rows * out;
  const float* px = x.data.data();
  float* py = y.data.data();

  // 目前只有 Q8_0 有专用内核（demo 模型全是 Q8_0 + F32）。
  // 其它格式先整体反量化成 F32 再算：正确但费内存，以后可以按类型补内核。
  Tensor dequantized;
  const float* w_f32 = nullptr;
  const BlockQ80* w_q80 = nullptr;
  switch (weight.type) {
    case QuantType::kF32:
      if (weight.f32_data.size() != static_cast<size_t>(out) * in) {
        throw std::runtime_error("Linear(quantized): F32 权重数据长度与形状不符");
      }
      w_f32 = weight.f32_data.data();
      break;
    case QuantType::kQ80:
      if (weight.q8_0_data.size() != static_cast<size_t>(out) * (in / kQ80BlockSize)) {
        throw std::runtime_error("Linear(quantized): Q8_0 权重数据长度与形状不符");
      }
      w_q80 = weight.q8_0_data.data();
      break;
    default:
      dequantized = ToTensor(weight);
      w_f32 = dequantized.data.data();
      break;
  }

  const size_t total_mac = static_cast<size_t>(total) * static_cast<size_t>(in);
  // 每个切片至少 512K 次乘加才值得派给线程池（派活本身还有 ~10µs 开销）。
  // 切片数同时受 --threads 控制：GetThreadCount() (线程池会再按自身大小收敛)。
  constexpr size_t kMinMacPerSlice = 1u << 19;
  int slices = static_cast<int>(std::max<size_t>(1, total_mac / kMinMacPerSlice));
  slices = std::min(slices, GetThreadCount());
  ParallelForSlices(total, slices, [&](int begin, int end) {
    ComputeRange(px, w_f32, w_q80, py, in, out, begin, end);
  });
  return y;
}

}  // namespace llama
