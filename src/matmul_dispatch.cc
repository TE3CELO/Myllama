#include "matmul_dispatch.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <thread>
#include <vector>

#include "thread_pool.h"

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__SSE__)
#include <xmmintrin.h>
#endif

namespace llama {
namespace {

// 每个线程至少要有这么多次乘加，才值得真正派活。
// 1M 次乘加在 32 核机器上大约是 0.1ms 级别，低于这个量级调度开销比收益还大。
constexpr size_t kMinMacPerThread = 1u << 20;

// 根据总计算量决定切成几份：不超过用户设定的线程数，也不超过"够分的份数"。
int ChooseThreadCount(size_t total_mac) {
  const int hw = GetThreadCount();
  if (hw < 2 || total_mac < kMinMacPerThread) {
    return 1;
  }
  const size_t by_work = total_mac / kMinMacPerThread;
  return static_cast<int>(std::min<size_t>(static_cast<size_t>(hw), by_work));
}

// ---------------------------------------------------------------------------
// 基础内核：点积 与 行累加(axpy)
// 都是"可选向量化"的：编译时打开了 AVX2 走 AVX2，否则有 SSE 就走 SSE，
// 两者都没有就退化成标量循环。全程用 loadu/storeu，不要求 16/32 字节对齐。
// ---------------------------------------------------------------------------

float Dot(const float* a, const float* b, int n) {
  float sum = 0.0f;
  int i = 0;
#if defined(__AVX2__)
  __m256 acc = _mm256_setzero_ps();
  for (; i + 8 <= n; i += 8) {
    acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_loadu_ps(a + i),
                                           _mm256_loadu_ps(b + i)));
  }
  {
    // 把 8 个通道对折相加，最后取最低位
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    sum = _mm_cvtss_f32(s);
  }
#elif defined(__SSE__)
  __m128 acc = _mm_setzero_ps();
  for (; i + 4 <= n; i += 4) {
    acc = _mm_add_ps(acc, _mm_mul_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i)));
  }
  acc = _mm_add_ps(acc, _mm_movehl_ps(acc, acc));
  acc = _mm_add_ss(acc, _mm_shuffle_ps(acc, acc, 1));
  sum = _mm_cvtss_f32(acc);
#endif
  for (; i < n; ++i) {
    sum += a[i] * b[i];
  }
  return sum;
}

// c[i] += scale * b[i]
void Axpy(float* c, const float* b, float scale, int n) {
  int i = 0;
#if defined(__AVX2__)
  const __m256 vs = _mm256_set1_ps(scale);
  for (; i + 8 <= n; i += 8) {
    _mm256_storeu_ps(c + i, _mm256_add_ps(_mm256_loadu_ps(c + i),
                                          _mm256_mul_ps(vs, _mm256_loadu_ps(b + i))));
  }
#elif defined(__SSE__)
  const __m128 vs = _mm_set1_ps(scale);
  for (; i + 4 <= n; i += 4) {
    _mm_storeu_ps(c + i, _mm_add_ps(_mm_loadu_ps(c + i),
                                    _mm_mul_ps(vs, _mm_loadu_ps(b + i))));
  }
#endif
  for (; i < n; ++i) {
    c[i] += scale * b[i];
  }
}

// ---------------------------------------------------------------------------
// 矩阵乘法内核
//   a: [rows, k] 行主序    b: [k, n] 行主序    c: [rows, n] 行主序
// ---------------------------------------------------------------------------

// 标量参考实现：c[i][j] = dot(a 的第 i 行, b 的第 j 列)。
// 就是教科书三重循环，按列访问 b 缓存不友好，但它是校准其它实现的基准。
void MatmulRowsScalar(const float* a, const float* b, float* c, int k, int n,
                      int row_begin, int row_end) {
  for (int i = row_begin; i < row_end; ++i) {
    const float* arow = a + static_cast<size_t>(i) * k;
    float* crow = c + static_cast<size_t>(i) * n;
    for (int j = 0; j < n; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < k; ++p) {
        sum += arow[p] * b[static_cast<size_t>(p) * n + j];
      }
      crow[j] = sum;
    }
  }
}

// 向量化实现：c 的第 i 行 = Σ_p a[i][p] * b 的第 p 行。
// 每次都是"整行连续读写 + 一个广播标量"，所以自动/手动向量化都很友好。
void MatmulRowsSimd(const float* a, const float* b, float* c, int k, int n,
                    int row_begin, int row_end) {
  for (int i = row_begin; i < row_end; ++i) {
    const float* arow = a + static_cast<size_t>(i) * k;
    float* crow = c + static_cast<size_t>(i) * n;
    std::fill(crow, crow + n, 0.0f);
    for (int p = 0; p < k; ++p) {
      Axpy(crow, b + static_cast<size_t>(p) * n, arow[p], n);
    }
  }
}

// ---------------------------------------------------------------------------
// 线性变换内核：y[idx] = dot(x 的第 (idx/out) 行, weight 的第 (idx%out) 行)
// weight 是 [out, in]，输出按 [rows, out] 展平，所以 idx 直接映射到 (row, out_ch)，
// 只有行号是 1 的时候（单 token 解码）也能把 out 方向切给多线程。
// ---------------------------------------------------------------------------

void LinearRows(const float* x, const float* w, float* y, int in, int out,
                int idx_begin, int idx_end, bool vectorized) {
  for (int idx = idx_begin; idx < idx_end; ++idx) {
    const int row = idx / out;
    const int och = idx % out;
    const float* xr = x + static_cast<size_t>(row) * in;
    const float* wr = w + static_cast<size_t>(och) * in;
    if (vectorized) {
      y[idx] = Dot(xr, wr, in);
    } else {
      float sum = 0.0f;
      for (int i = 0; i < in; ++i) {
        sum += xr[i] * wr[i];
      }
      y[idx] = sum;
    }
  }
}

void RequireMatmulShape(const Tensor& a, const Tensor& b) {
  if (a.dim() != 2 || b.dim() != 2) {
    throw std::runtime_error(
        "MatmulDispatch: a 和 b 都必须是二维张量，当前 a 是 " + a.ShapeString() +
        "，b 是 " + b.ShapeString());
  }
  if (a.shape[1] != b.shape[0]) {
    throw std::runtime_error("MatmulDispatch: 形状不匹配，a 是 " + a.ShapeString() +
                             "，b 是 " + b.ShapeString() +
                             "（要求 a.shape[1] == b.shape[0]）");
  }
}

}  // namespace

MatmulMode DefaultMatmulMode() {
  // 只算一次：核数大于 1 就用"多线程 + 向量化"，单核就纯向量化。
  static const MatmulMode mode = [] {
    return std::thread::hardware_concurrency() > 1 ? MatmulMode::kThreadedSimd
                                                   : MatmulMode::kSimd;
  }();
  return mode;
}

Tensor MatmulDispatch(const Tensor& a, const Tensor& b, MatmulMode mode) {
  RequireMatmulShape(a, b);
  const int m = a.shape[0];
  const int k = a.shape[1];
  const int n = b.shape[1];

  Tensor c({m, n}, 0.0f);
  const float* pa = a.data.data();
  const float* pb = b.data.data();
  float* pc = c.data.data();
  const size_t total_mac = static_cast<size_t>(m) * static_cast<size_t>(n) *
                           static_cast<size_t>(k);

  switch (mode) {
    case MatmulMode::kNaive:
      MatmulRowsScalar(pa, pb, pc, k, n, 0, m);
      break;
    case MatmulMode::kSimd:
      MatmulRowsSimd(pa, pb, pc, k, n, 0, m);
      break;
    case MatmulMode::kThreaded: {
      const int threads = ChooseThreadCount(total_mac);
      ParallelForSlices(m, threads, [&](int begin, int end) {
        MatmulRowsScalar(pa, pb, pc, k, n, begin, end);
      });
      break;
    }
    case MatmulMode::kThreadedSimd: {
      const int threads = ChooseThreadCount(total_mac);
      ParallelForSlices(m, threads, [&](int begin, int end) {
        MatmulRowsSimd(pa, pb, pc, k, n, begin, end);
      });
      break;
    }
    default:
      throw std::runtime_error("MatmulDispatch: 未知的 MatmulMode");
  }
  return c;
}

Tensor LinearDispatch(const Tensor& x, const Tensor& weight, MatmulMode mode) {
  if (x.dim() < 1) {
    throw std::runtime_error("LinearDispatch: 输入张量至少要有一维");
  }
  if (weight.dim() != 2) {
    throw std::runtime_error("LinearDispatch: weight 必须是二维张量，当前是 " +
                             weight.ShapeString());
  }
  const int in = weight.shape[1];
  const int out = weight.shape[0];
  if (x.shape.back() != in) {
    throw std::runtime_error("LinearDispatch: 输入特征数不匹配，x 是 " +
                             x.ShapeString() + "，weight 是 " +
                             weight.ShapeString() + "（要求 x 最后一维 == " +
                             std::to_string(in) + "）");
  }
  if (x.size() % static_cast<size_t>(in) != 0) {
    throw std::runtime_error("LinearDispatch: 输入元素数不是 in 的整数倍");
  }

  // 形状 [..., in] -> [..., out]，其余维度原样保留。
  std::vector<int> out_shape = x.shape;
  out_shape.back() = out;
  Tensor y(out_shape, 0.0f);

  const int rows = static_cast<int>(x.size() / static_cast<size_t>(in));
  const int total_out = rows * out;
  const float* px = x.data.data();
  const float* pw = weight.data.data();
  float* py = y.data.data();
  const size_t total_mac = static_cast<size_t>(in) * static_cast<size_t>(total_out);

  switch (mode) {
    case MatmulMode::kNaive:
      LinearRows(px, pw, py, in, out, 0, total_out, /*vectorized=*/false);
      break;
    case MatmulMode::kSimd:
      LinearRows(px, pw, py, in, out, 0, total_out, /*vectorized=*/true);
      break;
    case MatmulMode::kThreaded:
    case MatmulMode::kThreadedSimd: {
      const bool vectorized = (mode == MatmulMode::kThreadedSimd);
      const int threads = ChooseThreadCount(total_mac);
      ParallelForSlices(total_out, threads, [&](int begin, int end) {
        LinearRows(px, pw, py, in, out, begin, end, vectorized);
      });
      break;
    }
    default:
      throw std::runtime_error("LinearDispatch: 未知的 MatmulMode");
  }
  return y;
}

}  // namespace llama
