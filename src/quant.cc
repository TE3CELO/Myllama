// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "quant.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "ops.h"
#include "thread_pool.h"

namespace llama {
namespace {

std::string ShapeToString(const std::vector<int>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

size_t NumelOf(const std::vector<int>& shape) {
  size_t n = 1;
  for (int d : shape) {
    if (d < 0) {
      throw std::runtime_error("量化张量的形状里出现了负数维度: " + ShapeToString(shape));
    }
    n *= static_cast<size_t>(d);
  }
  return n;
}

void RequireBlockCount(size_t have, size_t need, const char* who) {
  if (have != need) {
    throw std::runtime_error(std::string("反量化 ") + who + " 的数据不完整：有 " +
                             std::to_string(have) + " 个块，按形状需要 " +
                             std::to_string(need) + " 个块");
  }
}

// K 系列的超级块不能被切开：元素总数必须是 256 的整数倍
void RequireWholeSuperBlocks(size_t numel, const char* who) {
  if (numel % static_cast<size_t>(QK_K) != 0) {
    throw std::runtime_error(std::string("反量化 ") + who + " 失败：元素总数 " +
                             std::to_string(numel) + " 不是超级块大小 " +
                             std::to_string(QK_K) + " 的整数倍");
  }
}

// Q4_K / Q5_K 的 12 字节 scales 区：8 个子块，每块 6bit scale + 6bit min。
//   子块 0..3：scale 在 q[j] 的低 6 位，min 在 q[j+4] 的低 6 位
//   子块 4..7：scale 低 4 位在 q[j+4] 的低半字节、高 2 位在 q[j-4] 的最高 2 位；
//              min   低 4 位在 q[j+4] 的高半字节、高 2 位在 q[j]   的最高 2 位
void GetScaleMinK4(int j, const uint8_t* q, uint8_t& sc, uint8_t& mn) {
  if (j < 4) {
    sc = static_cast<uint8_t>(q[j] & 63);
    mn = static_cast<uint8_t>(q[j + 4] & 63);
  } else {
    sc = static_cast<uint8_t>((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
    mn = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

}  // namespace

float HalfToFloat(uint16_t h) {
  // IEEE 754 binary16 → binary32。手写而不是用 _cvtss_sh / F16C，
  // 是为了不依赖编译器开 -mf16c（SSE2 基线就能跑）。
  const uint32_t sign = (h >> 15) & 0x1u;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits = 0;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign << 31;  // ±0
    } else {
      // 次正规数：把它规格化成正规数，指数相应减小
      int e = -1;
      uint32_t m = mant;
      do {
        m <<= 1;
        ++e;
      } while ((m & 0x400u) == 0);
      m &= 0x3FFu;
      bits = (sign << 31) | (static_cast<uint32_t>(127 - 15 - e) << 23) | (m << 13);
    }
  } else if (exp == 0x1Fu) {
    bits = (sign << 31) | 0x7F800000u | (mant << 13);  // inf / nan
  } else {
    bits = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

// ---------------------------------------------------------------------------
// 老式量化（32 元素/块）：按行切块
//
// 关键：块不是"从头到尾线性切"，而是"每行单独切"——第 r 行占 ceil(row_size/32) 个块，
// 行尾不足 32 个元素的补 0。这和 ggml 的约定一致（量化沿最内层维度进行），
// 也是下面 QuantizeToQ80/Q40 写出来的布局。
// ---------------------------------------------------------------------------

namespace {

size_t BlocksPerRow(int row_size, int block_size) {
  return (static_cast<size_t>(row_size) + static_cast<size_t>(block_size) - 1) /
         static_cast<size_t>(block_size);
}

struct RowLayout {
  int row_size = 0;          // 每行多少元素（= shape.back()）
  int n_rows = 0;            // 共几行
  size_t blocks_per_row = 0; // 每行几个块
};

RowLayout SplitRows(const std::vector<int>& shape, size_t total, int block_size) {
  RowLayout out;
  // 一维张量当成只有一行
  out.row_size = shape.size() >= 2 ? shape.back() : static_cast<int>(total);
  out.n_rows = shape.size() >= 2 ? static_cast<int>(total / static_cast<size_t>(out.row_size)) : 1;
  out.blocks_per_row = BlocksPerRow(out.row_size, block_size);
  return out;
}

// 校验形状：每维必须为正，元素总数不溢出
size_t CheckedNumel(const std::vector<int>& shape, const char* who) {
  size_t total = 1;
  for (size_t axis = 0; axis < shape.size(); ++axis) {
    const int dim = shape[axis];
    if (dim <= 0) {
      throw std::runtime_error(std::string(who) + ": 第 " + std::to_string(axis) +
                               " 维必须是正数，实际是 " + std::to_string(dim));
    }
    if (total > std::numeric_limits<size_t>::max() / static_cast<size_t>(dim)) {
      throw std::runtime_error(std::string(who) + ": 形状元素总数溢出");
    }
    total *= static_cast<size_t>(dim);
  }
  return total;
}

// 块内第 idx 个元素的量化值（LinearQ* 的热路径会调用它）
float DequantQ80Elem(const BlockQ80& block, int idx) {
  return HalfToFloat(block.d) * static_cast<float>(block.qs[idx]);
}

float DequantQ40Elem(const BlockQ40& block, int idx) {
  const float d = HalfToFloat(block.d);
  const int q = idx < kQ40BlockSize / 2
                    ? static_cast<int>(block.qs[idx] & 0x0F) - 8
                    : static_cast<int>(block.qs[idx - kQ40BlockSize / 2] >> 4) - 8;
  return d * static_cast<float>(q);
}

float DequantQ41Elem(const BlockQ41& block, int idx) {
  const float d = HalfToFloat(block.d);
  const float m = HalfToFloat(block.m);
  const int q = idx < kQ41BlockSize / 2
                    ? static_cast<int>(block.qs[idx] & 0x0F)
                    : static_cast<int>(block.qs[idx - kQ41BlockSize / 2] >> 4);
  return d * static_cast<float>(q) + m;
}

}  // namespace

// fp32 → fp16 的位模式。量化时缩放系数 d 要按 fp16 存，所以需要这个方向。
uint16_t FloatToFp16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));

  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exponent = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mantissa = bits & 0x7FFFFFu;

  if (exponent <= 0) {
    if (exponent < -10) {  // 太小，直接变 ±0
      return static_cast<uint16_t>(sign);
    }
    mantissa |= 0x800000u;  // 补上隐含的 1
    uint32_t shifted = mantissa >> (1 - exponent);
    if ((shifted & 0x00001000u) != 0) {  // 四舍五入
      shifted += 0x00002000u;
    }
    return static_cast<uint16_t>(sign | (shifted >> 13));
  }

  if (exponent >= 31) {  // 太大，变 ±inf
    return static_cast<uint16_t>(sign | 0x7C00u);
  }

  if ((mantissa & 0x00001000u) != 0) {  // 四舍五入，注意进位溢出到指数
    mantissa += 0x00002000u;
    if ((mantissa & 0x00800000u) != 0) {
      mantissa = 0;
      ++exponent;
      if (exponent >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
      }
    }
  }

  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exponent) << 10) |
                               (mantissa >> 13));
}

Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks, const std::vector<int>& shape) {
  const size_t total = CheckedNumel(shape, "DequantizeFromQ80");
  const RowLayout layout = SplitRows(shape, total, kQ80BlockSize);
  const size_t expected = static_cast<size_t>(layout.n_rows) * layout.blocks_per_row;
  if (blocks.size() != expected) {
    throw std::runtime_error("DequantizeFromQ80: 块数不匹配，期望 " +
                             std::to_string(expected) + "，实际 " + std::to_string(blocks.size()));
  }

  Tensor dst(shape, 0.0f);
  size_t block_idx = 0;
  for (int row = 0; row < layout.n_rows; ++row) {
    const int row_offset = row * layout.row_size;
    for (size_t rb = 0; rb < layout.blocks_per_row; ++rb) {
      const int base = row_offset + static_cast<int>(rb) * kQ80BlockSize;
      const int k_end = std::min(base + kQ80BlockSize, row_offset + layout.row_size);
      const BlockQ80& block = blocks[block_idx++];
      const float d = HalfToFloat(block.d);
      for (int k = base; k < k_end; ++k) {
        dst.data[k] = d * static_cast<float>(block.qs[k - base]);
      }
    }
  }
  return dst;
}

Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks, const std::vector<int>& shape) {
  const size_t total = CheckedNumel(shape, "DequantizeFromQ40");
  const RowLayout layout = SplitRows(shape, total, kQ40BlockSize);
  const size_t expected = static_cast<size_t>(layout.n_rows) * layout.blocks_per_row;
  if (blocks.size() != expected) {
    throw std::runtime_error("DequantizeFromQ40: 块数不匹配，期望 " +
                             std::to_string(expected) + "，实际 " + std::to_string(blocks.size()));
  }

  Tensor dst(shape, 0.0f);
  size_t block_idx = 0;
  const int half = kQ40BlockSize / 2;
  for (int row = 0; row < layout.n_rows; ++row) {
    const int row_offset = row * layout.row_size;
    for (size_t rb = 0; rb < layout.blocks_per_row; ++rb) {
      const int base = row_offset + static_cast<int>(rb) * kQ40BlockSize;
      const int k_end = std::min(base + kQ40BlockSize, row_offset + layout.row_size);
      const BlockQ40& block = blocks[block_idx++];
      const float d = HalfToFloat(block.d);
      // 低半字节 = 这一块的前 16 个元素，高半字节 = 后 16 个（不是交错）
      for (int j = 0; j < half; ++j) {
        const int idx0 = base + j;
        const int idx1 = base + j + half;
        if (idx0 < k_end) dst.data[idx0] = d * static_cast<float>(static_cast<int>(block.qs[j] & 0x0F) - 8);
        if (idx1 < k_end) dst.data[idx1] = d * static_cast<float>(static_cast<int>(block.qs[j] >> 4) - 8);
      }
    }
  }
  return dst;
}

Tensor DequantizeFromQ41(const std::vector<BlockQ41>& blocks, const std::vector<int>& shape) {
  const size_t total = CheckedNumel(shape, "DequantizeFromQ41");
  const RowLayout layout = SplitRows(shape, total, kQ41BlockSize);
  const size_t expected = static_cast<size_t>(layout.n_rows) * layout.blocks_per_row;
  if (blocks.size() != expected) {
    throw std::runtime_error("DequantizeFromQ41: 块数不匹配，期望 " +
                             std::to_string(expected) + "，实际 " + std::to_string(blocks.size()));
  }

  Tensor dst(shape, 0.0f);
  size_t block_idx = 0;
  const int half = kQ41BlockSize / 2;
  for (int row = 0; row < layout.n_rows; ++row) {
    const int row_offset = row * layout.row_size;
    for (size_t rb = 0; rb < layout.blocks_per_row; ++rb) {
      const int base = row_offset + static_cast<int>(rb) * kQ41BlockSize;
      const int k_end = std::min(base + kQ41BlockSize, row_offset + layout.row_size);
      const BlockQ41& block = blocks[block_idx++];
      const float d = HalfToFloat(block.d);
      const float m = HalfToFloat(block.m);
      for (int j = 0; j < half; ++j) {
        const int idx0 = base + j;
        const int idx1 = base + j + half;
        if (idx0 < k_end) dst.data[idx0] = d * static_cast<float>(block.qs[j] & 0x0F) + m;
        if (idx1 < k_end) dst.data[idx1] = d * static_cast<float>(block.qs[j] >> 4) + m;
      }
    }
  }
  return dst;
}

// ---------------------------------------------------------------------------
// 量化方向：F32 -> Q8_0 / Q4_0
//
// Q8_0 的做法（每 32 个元素一块）：
//   1. 找这一块里绝对值最大的元素 max_abs
//   2. d = max_abs / 127    —— 让最大值刚好映射到 int8 的上界 127
//   3. q_i = round(x_i / d) —— 每个元素压成 int8
//   反量化时 x_i ≈ d * q_i。d 用 fp16 存，所以要用"存回去的 d"来算 q，避免误差累积。
// ---------------------------------------------------------------------------

std::vector<BlockQ80> QuantizeToQ80(const Tensor& src) {
  if (src.size() == 0) {
    return {};
  }

  const RowLayout layout =
      SplitRows(src.shape, src.size(), kQ80BlockSize);
  std::vector<BlockQ80> blocks;
  blocks.reserve(static_cast<size_t>(layout.n_rows) * layout.blocks_per_row);

  for (int row = 0; row < layout.n_rows; ++row) {
    const int row_offset = row * layout.row_size;
    for (size_t rb = 0; rb < layout.blocks_per_row; ++rb) {
      const int base = row_offset + static_cast<int>(rb) * kQ80BlockSize;
      const int k_end = std::min(base + kQ80BlockSize, row_offset + layout.row_size);

      float max_abs = 0.0f;
      for (int k = base; k < k_end; ++k) {
        max_abs = std::max(max_abs, std::abs(src.data[k]));
      }

      BlockQ80 block;
      std::memset(&block, 0, sizeof(block));
      if (max_abs > 0.0f) {
        block.d = FloatToFp16(max_abs / 127.0f);
        const float stored_d = HalfToFloat(block.d);  // 用 fp16 存回去的值来算，减少误差
        const float inv_d = stored_d == 0.0f ? 0.0f : 1.0f / stored_d;
        for (int i = 0; i < k_end - base; ++i) {
          int q = static_cast<int>(std::round(src.data[base + i] * inv_d));
          q = std::max(-127, std::min(127, q));
          block.qs[i] = static_cast<int8_t>(q);
        }
      }
      blocks.push_back(block);  // 尾部不足 32 个的元素保持 0（memset 已清零）
    }
  }
  return blocks;
}

std::vector<BlockQ40> QuantizeToQ40(const Tensor& src) {
  if (src.size() == 0) {
    return {};
  }

  const RowLayout layout =
      SplitRows(src.shape, src.size(), kQ40BlockSize);
  std::vector<BlockQ40> blocks;
  blocks.reserve(static_cast<size_t>(layout.n_rows) * layout.blocks_per_row);

  for (int row = 0; row < layout.n_rows; ++row) {
    const int row_offset = row * layout.row_size;
    for (size_t rb = 0; rb < layout.blocks_per_row; ++rb) {
      const int base = row_offset + static_cast<int>(rb) * kQ40BlockSize;
      const int k_end = std::min(base + kQ40BlockSize, row_offset + layout.row_size);

      float max_abs = 0.0f;
      for (int k = base; k < k_end; ++k) {
        max_abs = std::max(max_abs, std::abs(src.data[k]));
      }

      BlockQ40 block;
      std::memset(&block, 0, sizeof(block));
      if (max_abs > 0.0f) {
        // Q4_0 的 4bit 值范围是 0..15，减去零点 8 之后是 -8..7，
        // 所以能把 max_abs 表示的实际上是 7
        block.d = FloatToFp16(max_abs / 7.0f);
        const float stored_d = HalfToFloat(block.d);
        const float inv_d = stored_d == 0.0f ? 0.0f : 1.0f / stored_d;
        for (int j = 0; j < kQ40BlockSize / 2; ++j) {
          const int idx0 = base + j;
          const int idx1 = base + j + kQ40BlockSize / 2;
          const float x0 = idx0 < k_end ? src.data[idx0] * inv_d : 0.0f;
          const float x1 = idx1 < k_end ? src.data[idx1] * inv_d : 0.0f;
          int q0 = static_cast<int>(std::round(x0 + 8.0f));
          int q1 = static_cast<int>(std::round(x1 + 8.0f));
          q0 = std::max(0, std::min(15, q0));
          q1 = std::max(0, std::min(15, q1));
          block.qs[j] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
      }
      blocks.push_back(block);
    }
  }
  return blocks;
}

// ---------------------------------------------------------------------------
// 块级 Linear：权重保持量化态，边算边解，不生成临时 F32 权重
// ---------------------------------------------------------------------------

namespace {

template <typename BlockT, int kBlockSize>
Tensor LinearQuantizedImpl(const Tensor& x, const std::vector<BlockT>& blocks,
                           const std::vector<int>& weight_shape,
                           float (*dequant_elem)(const BlockT&, int)) {
  if (weight_shape.size() != 2) {
    throw std::runtime_error("LinearQ*: 权重形状必须是二维");
  }
  if (x.dim() < 1) {
    throw std::runtime_error("LinearQ*: 输入至少要有一维");
  }

  const int in_features = weight_shape[1];
  if (in_features <= 0) {
    throw std::runtime_error("LinearQ*: 输入维度必须为正");
  }
  if (x.shape.back() != in_features) {
    throw std::runtime_error("LinearQ*: 维度不匹配，输入 " + x.ShapeString() + "，权重 " +
                             ShapeToString(weight_shape));
  }
  const int out_features = weight_shape[0];
  const int rows = static_cast<int>(x.size()) / in_features;

  const int blocks_per_row = static_cast<int>(BlocksPerRow(in_features, kBlockSize));
  const size_t expected = static_cast<size_t>(out_features) * blocks_per_row;
  if (blocks.size() != expected) {
    throw std::runtime_error("LinearQ*: 块数不匹配，期望 " + std::to_string(expected) + "，实际 " +
                             std::to_string(blocks.size()));
  }

  std::vector<int> out_shape = x.shape;
  out_shape.back() = out_features;
  Tensor result(out_shape, 0.0f);

  ParallelFor(rows * out_features, [&](int begin, int end) {
    for (int flat = begin; flat < end; ++flat) {
      const int row = flat / out_features;
      const int j = flat % out_features;
      const float* x_row = x.data.data() + static_cast<size_t>(row) * in_features;
      const int block_base = j * blocks_per_row;
      float sum = 0.0f;
      for (int b = 0; b < blocks_per_row; ++b) {
        const BlockT& block = blocks[block_base + b];
        const int base_k = b * kBlockSize;
        const int k_end = std::min(base_k + kBlockSize, in_features);
        for (int k = base_k; k < k_end; ++k) {
          sum += dequant_elem(block, k - base_k) * x_row[k];
        }
      }
      result.data[static_cast<size_t>(flat)] = sum;
    }
  });

  return result;
}

}  // namespace

Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<int>& weight_shape) {
  return LinearQuantizedImpl<BlockQ80, kQ80BlockSize>(x, weight, weight_shape, DequantQ80Elem);
}

Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<int>& weight_shape) {
  return LinearQuantizedImpl<BlockQ40, kQ40BlockSize>(x, weight, weight_shape, DequantQ40Elem);
}

Tensor LinearQ41(const Tensor& x, const std::vector<BlockQ41>& weight,
                 const std::vector<int>& weight_shape) {
  return LinearQuantizedImpl<BlockQ41, kQ41BlockSize>(x, weight, weight_shape, DequantQ41Elem);
}

// ---------------------------------------------------------------------------
// 老式写法：先整体反量化，再调 matmul（只用来对照，慢）
// ---------------------------------------------------------------------------
Tensor MatmulQ80(const std::vector<BlockQ80>& weight, const Tensor& input,
                 const std::vector<int>& weight_shape) {
  Tensor weight_f32 = DequantizeFromQ80(weight, weight_shape);
  return matmul(weight_f32, input);
}

Tensor MatmulQ40(const std::vector<BlockQ40>& weight, const Tensor& input,
                 const std::vector<int>& weight_shape) {
  Tensor weight_f32 = DequantizeFromQ40(weight, weight_shape);
  return matmul(weight_f32, input);
}

// ---------------------------------------------------------------------------
// benchmark 辅助：量化到底损失了多少
// ---------------------------------------------------------------------------
float CompareMatmulError(const Tensor& weight, const Tensor& input) {
  Tensor f32_result = matmul(weight, input);
  std::vector<BlockQ80> qweight = QuantizeToQ80(weight);
  Tensor q8_result = MatmulQ80(qweight, input, weight.shape);
  if (f32_result.shape != q8_result.shape) {
    throw std::runtime_error("CompareMatmulError: 两次结果形状不一致");
  }
  float max_err = 0.0f;
  for (size_t i = 0; i < f32_result.size(); ++i) {
    max_err = std::max(max_err, std::abs(f32_result.data[i] - q8_result.data[i]));
  }
  return max_err;
}

float CompareQ40Error(const Tensor& weight, const Tensor& input) {
  Tensor f32_result = Linear(input, weight);
  std::vector<BlockQ40> qweight = QuantizeToQ40(weight);
  Tensor q4_result = LinearQ40(input, qweight, weight.shape);
  if (f32_result.shape != q4_result.shape) {
    throw std::runtime_error("CompareQ40Error: 两次结果形状不一致");
  }
  float max_err = 0.0f;
  for (size_t i = 0; i < f32_result.size(); ++i) {
    max_err = std::max(max_err, std::abs(f32_result.data[i] - q4_result.data[i]));
  }
  return max_err;
}

// ---------------------------------------------------------------------------
// K 系列（256 元素/超级块）
//
// 统一的层级：超级块有 fp16 的 d（和 Q2_K~Q5_K 还有 dmin），
// 子块各有自己的小 scale（Q2_K/Q3_K 是 4bit/6bit，Q4_K/Q5_K 是 6bit，Q6_K 是 int8），
// 最终值 = d * 小scale * q - dmin * 小min（Q6_K/Q8_K 没有 min 项）。
// ---------------------------------------------------------------------------

Tensor DequantizeFromQ2K(const std::vector<BlockQ2K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q2_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q2_K");
  Tensor out(shape, 0.0f);
  size_t base = 0;
  for (const BlockQ2K& blk : blocks) {
    const float d = HalfToFloat(blk.d);
    const float dmin = HalfToFloat(blk.dmin);
    const uint8_t* q = blk.qs;
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {  // 超级块分两半，每半 32 个 qs 字节
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        uint8_t sc = blk.scales[is++];
        float dl = d * static_cast<float>(sc & 0x0F);
        float ml = dmin * static_cast<float>(sc >> 4);
        for (int l = 0; l < 16; ++l) {
          out.data[base + l] = dl * static_cast<float>((q[l] >> shift) & 3) - ml;
        }
        base += 16;
        sc = blk.scales[is++];
        dl = d * static_cast<float>(sc & 0x0F);
        ml = dmin * static_cast<float>(sc >> 4);
        for (int l = 0; l < 16; ++l) {
          out.data[base + l] = dl * static_cast<float>((q[l + 16] >> shift) & 3) - ml;
        }
        base += 16;
        shift += 2;
      }
      q += 32;
    }
  }
  return out;
}

Tensor DequantizeFromQ3K(const std::vector<BlockQ3K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q3_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q3_K");
  Tensor out(shape, 0.0f);
  const uint32_t kmask1 = 0x03030303u;  // 每字节取低 2 位
  const uint32_t kmask2 = 0x0f0f0f0fu;  // 每字节取低 4 位
  size_t base = 0;
  for (const BlockQ3K& blk : blocks) {
    const float d_all = HalfToFloat(blk.d);
    // 12 字节里塞了 16 个 6bit 有符号 scale（偏移 32）：
    //   q[0..7] 的低半字节是 scale0..7，高半字节是 scale8..15 的低 4 位
    //   q[8..11] 的每 2 位是 scale0..15 的高 2 位
    // 下面 4 行把它解包成 16 个 int8（用 aux 当 4 个 uint32 的容器）。
    uint32_t aux[4] = {0, 0, 0, 0};
    std::memcpy(aux, blk.scales, K_SCALE_SIZE);
    const uint32_t tmp = aux[2];
    // 顺序很重要：先算 aux[2]/aux[3]（要用原始 aux[0]/aux[1]），再覆盖 aux[0]/aux[1]
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t* scales = reinterpret_cast<const int8_t*>(aux);

    const uint8_t* q = blk.qs;
    const uint8_t* hm = blk.hmask;
    uint8_t m = 1;  // hmask 的位游标，跨两半连续左移
    int is = 0;
    for (int n = 0; n < QK_K; n += 128) {
      int shift = 0;
      for (int j = 0; j < 4; ++j) {
        float dl = d_all * static_cast<float>(scales[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          // hmask 位为 0 时，这个 2bit 值要再减 4（相当于第 3 个 bit 是 0）
          const int val = static_cast<int>((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4);
          out.data[base + l] = dl * static_cast<float>(val);
        }
        base += 16;
        dl = d_all * static_cast<float>(scales[is++] - 32);
        for (int l = 0; l < 16; ++l) {
          const int val = static_cast<int>((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4);
          out.data[base + l] = dl * static_cast<float>(val);
        }
        base += 16;
        shift += 2;
        m = static_cast<uint8_t>(m << 1);
      }
      q += 32;
    }
  }
  return out;
}

Tensor DequantizeFromQ4K(const std::vector<BlockQ4K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q4_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q4_K");
  Tensor out(shape, 0.0f);
  size_t base = 0;
  for (const BlockQ4K& blk : blocks) {
    const float d = HalfToFloat(blk.d);
    const float dmin = HalfToFloat(blk.dmin);
    int qoff = 0;
    // 每 64 个元素一组：32 个 qs 字节，低半字节给子块 2i、高半字节给子块 2i+1
    for (int g = 0; g < QK_K; g += 64) {
      const int is = g / 32;  // 子块号
      uint8_t sc = 0, mn = 0;
      GetScaleMinK4(is + 0, blk.scales, sc, mn);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(mn);
      GetScaleMinK4(is + 1, blk.scales, sc, mn);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = dmin * static_cast<float>(mn);
      const uint8_t* q = blk.qs + qoff;
      for (int l = 0; l < 32; ++l) {
        out.data[base + l] = d1 * static_cast<float>(q[l] & 0x0F) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        out.data[base + 32 + l] = d2 * static_cast<float>(q[l] >> 4) - m2;
      }
      base += 64;
      qoff += 32;
    }
  }
  return out;
}

Tensor DequantizeFromQ5K(const std::vector<BlockQ5K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q5_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q5_K");
  Tensor out(shape, 0.0f);
  size_t base = 0;
  for (const BlockQ5K& blk : blocks) {
    const float d = HalfToFloat(blk.d);
    const float dmin = HalfToFloat(blk.dmin);
    int qoff = 0;
    // qh 的每个 bit 对应一个元素的第 5 位：32 字节 × 8 bit = 256 个元素
    uint8_t u1 = 1, u2 = 2;
    for (int g = 0; g < QK_K; g += 64) {
      const int is = g / 32;
      uint8_t sc = 0, mn = 0;
      GetScaleMinK4(is + 0, blk.scales, sc, mn);
      const float d1 = d * static_cast<float>(sc);
      const float m1 = dmin * static_cast<float>(mn);
      GetScaleMinK4(is + 1, blk.scales, sc, mn);
      const float d2 = d * static_cast<float>(sc);
      const float m2 = dmin * static_cast<float>(mn);
      const uint8_t* ql = blk.qs + qoff;
      for (int l = 0; l < 32; ++l) {
        const int q = static_cast<int>(ql[l] & 0x0F) + ((blk.qh[l] & u1) ? 16 : 0);
        out.data[base + l] = d1 * static_cast<float>(q) - m1;
      }
      for (int l = 0; l < 32; ++l) {
        const int q = static_cast<int>(ql[l] >> 4) + ((blk.qh[l] & u2) ? 16 : 0);
        out.data[base + 32 + l] = d2 * static_cast<float>(q) - m2;
      }
      base += 64;
      qoff += 32;
      u1 = static_cast<uint8_t>(u1 << 2);
      u2 = static_cast<uint8_t>(u2 << 2);
    }
  }
  return out;
}

Tensor DequantizeFromQ6K(const std::vector<BlockQ6K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q6_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q6_K");
  Tensor out(shape, 0.0f);
  size_t base = 0;
  for (const BlockQ6K& blk : blocks) {
    const float d = HalfToFloat(blk.d);
    // 注意：ql/qh/scales 的偏移必须每个块重置，否则第二块开始就会读到块外
    int ql_off = 0;
    int qh_off = 0;
    int sc_off = 0;
    for (int n = 0; n < QK_K; n += 128) {  // 每 128 个元素：64 字节 ql + 32 字节 qh + 8 个 scale
      const uint8_t* ql = blk.ql + ql_off;
      const uint8_t* qh = blk.qh + qh_off;
      const int8_t* sc = blk.scales + sc_off;
      for (int l = 0; l < 32; ++l) {
        const int is = l / 16;
        // 6bit = ql 的 4bit + qh 的 2bit，然后减 32 变成有符号
        const int q1 = static_cast<int>((ql[l + 0] & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
        const int q2 = static_cast<int>((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
        const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
        const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
        out.data[base + l + 0] = d * static_cast<float>(sc[is + 0]) * static_cast<float>(q1);
        out.data[base + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q2);
        out.data[base + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q3);
        out.data[base + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q4);
      }
      base += 128;
      ql_off += 64;
      qh_off += 32;
      sc_off += 8;
    }
  }
  return out;
}

Tensor DequantizeFromQ8K(const std::vector<BlockQ8K>& blocks, const std::vector<int>& shape) {
  const size_t numel = NumelOf(shape);
  RequireWholeSuperBlocks(numel, "Q8_K");
  RequireBlockCount(blocks.size(), numel / QK_K, "Q8_K");
  Tensor out(shape, 0.0f);
  size_t base = 0;
  for (const BlockQ8K& blk : blocks) {
    // 注意 Q8_K 的 d 是 fp32，不是 fp16
    const float d = blk.d;
    for (int j = 0; j < QK_K; ++j) {
      out.data[base + j] = d * static_cast<float>(blk.qs[j]);
    }
    base += QK_K;
  }
  return out;
}

// ---------------------------------------------------------------------------
// 容器相关
// ---------------------------------------------------------------------------

bool QuantizedTensor::empty() const {
  return f32_data.empty() && q8_0_data.empty() && q4_0_data.empty() && q4_1_data.empty() &&
         q2_k_data.empty() && q3_k_data.empty() && q4_k_data.empty() && q5_k_data.empty() &&
         q6_k_data.empty() && q8_k_data.empty();
}

size_t QuantizedTensor::numel() const { return NumelOf(shape); }

void QuantizedTensor::AssertShape(const std::vector<int>& expected, const char* who) const {
  if (shape == expected) {
    return;
  }
  throw std::runtime_error(std::string(who != nullptr ? who : "QuantizedTensor") +
                           " 形状不匹配: 期望 " + ShapeToString(expected) + "，实际 " +
                           ShapeToString(shape));
}

Tensor ToTensor(const QuantizedTensor& q) {
  switch (q.type) {
    case QuantType::kF32: {
      Tensor t(q.shape, 0.0f);
      if (q.f32_data.size() != t.data.size()) {
        throw std::runtime_error("F32 权重数据长度与形状不符: 形状 " + ShapeToString(q.shape) +
                                 " 需要 " + std::to_string(t.data.size()) + " 个元素，实际有 " +
                                 std::to_string(q.f32_data.size()));
      }
      t.data = q.f32_data;
      return t;
    }
    case QuantType::kQ80:
      return DequantizeFromQ80(q.q8_0_data, q.shape);
    case QuantType::kQ40:
      return DequantizeFromQ40(q.q4_0_data, q.shape);
    case QuantType::kQ41:
      return DequantizeFromQ41(q.q4_1_data, q.shape);
    case QuantType::kQ2K:
      return DequantizeFromQ2K(q.q2_k_data, q.shape);
    case QuantType::kQ3K:
      return DequantizeFromQ3K(q.q3_k_data, q.shape);
    case QuantType::kQ4K:
      return DequantizeFromQ4K(q.q4_k_data, q.shape);
    case QuantType::kQ5K:
      return DequantizeFromQ5K(q.q5_k_data, q.shape);
    case QuantType::kQ6K:
      return DequantizeFromQ6K(q.q6_k_data, q.shape);
    case QuantType::kQ8K:
      return DequantizeFromQ8K(q.q8_k_data, q.shape);
  }
  throw std::runtime_error("ToTensor: 未知的量化类型");
}

QuantizedTensor ToQuantizedTensor(const Tensor& t) {
  QuantizedTensor q;
  q.type = QuantType::kF32;
  q.shape = t.shape;
  q.f32_data = t.data;
  return q;
}

Tensor DequantizeRow(const QuantizedTensor& q, int row) {
  if (q.shape.size() != 2) {
    throw std::runtime_error("DequantizeRow 需要二维权重，实际形状 " + ShapeToString(q.shape));
  }
  const int rows = q.shape[0];
  const int dim = q.shape[1];
  if (row < 0 || row >= rows) {
    throw std::runtime_error("DequantizeRow: 行号越界 " + std::to_string(row) + " / " +
                             std::to_string(rows));
  }

  // 每种类型的块结构不同，只能逐个分支取"这一行的块区间"再反量化
  auto slice_of = [&](const auto& blocks, int block_size) {
    using BlockT = typename std::decay<decltype(blocks)>::type::value_type;
    const int nb = dim / block_size;
    if (nb * block_size != dim) {
      throw std::runtime_error("DequantizeRow: 行宽 " + std::to_string(dim) + " 不是块大小 " +
                               std::to_string(block_size) + " 的整数倍");
    }
    const size_t begin = static_cast<size_t>(row) * nb;
    return std::vector<BlockT>(blocks.begin() + begin, blocks.begin() + begin + nb);
  };

  switch (q.type) {
    case QuantType::kF32: {
      Tensor t({dim}, 0.0f);
      const float* src = q.f32_data.data() + static_cast<size_t>(row) * dim;
      std::memcpy(t.data.data(), src, sizeof(float) * static_cast<size_t>(dim));
      return t;
    }
    case QuantType::kQ80:
      return DequantizeFromQ80(slice_of(q.q8_0_data, kQ80BlockSize), {dim});
    case QuantType::kQ40:
      return DequantizeFromQ40(slice_of(q.q4_0_data, kQ40BlockSize), {dim});
    case QuantType::kQ41:
      return DequantizeFromQ41(slice_of(q.q4_1_data, kQ41BlockSize), {dim});
    case QuantType::kQ2K:
      return DequantizeFromQ2K(slice_of(q.q2_k_data, QK_K), {dim});
    case QuantType::kQ3K:
      return DequantizeFromQ3K(slice_of(q.q3_k_data, QK_K), {dim});
    case QuantType::kQ4K:
      return DequantizeFromQ4K(slice_of(q.q4_k_data, QK_K), {dim});
    case QuantType::kQ5K:
      return DequantizeFromQ5K(slice_of(q.q5_k_data, QK_K), {dim});
    case QuantType::kQ6K:
      return DequantizeFromQ6K(slice_of(q.q6_k_data, QK_K), {dim});
    case QuantType::kQ8K:
      return DequantizeFromQ8K(slice_of(q.q8_k_data, QK_K), {dim});
  }
  throw std::runtime_error("DequantizeRow: 未知的量化类型");
}

}  // namespace llama
