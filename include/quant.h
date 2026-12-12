// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_QUANT_H_
#define INCLUDE_MINI_LLAMA_QUANT_H_

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "tensor.h"

namespace llama {

// 本项目支持的权重存储格式。
// 对应关系（GGUF 的 ggml_type → 这里的枚举）见 gguf_loader.cc 的 LoadQuantizedTensor。
enum class QuantType {
  kF32,  // 未量化
  // 老式量化：32 个元素一块
  kQ80,  // GGML_TYPE_Q8_0
  kQ40,  // GGML_TYPE_Q4_0
  kQ41,  // GGML_TYPE_Q4_1
  // K 系列：256 个元素一个"超级块"（super-block），块内再分 16 或 8 个子块
  kQ2K,  // GGML_TYPE_Q2_K
  kQ3K,  // GGML_TYPE_Q3_K
  kQ4K,  // GGML_TYPE_Q4_K
  kQ5K,  // GGML_TYPE_Q5_K
  kQ6K,  // GGML_TYPE_Q6_K
  kQ8K,  // GGML_TYPE_Q8_K
};

// 老式量化：32 个元素一块
constexpr int kQ80BlockSize = 32;
constexpr int kQ40BlockSize = 32;
constexpr int kQ41BlockSize = 32;
// K 系列：256 个元素一个超级块
constexpr int QK_K = 256;
// Q4_K / Q5_K 的 scales 区固定 12 字节（8 个子块的 6bit scale + 6bit min 打包在一起）
constexpr int K_SCALE_SIZE = 12;

#pragma pack(push, 1)

// ---------------- 老式量化（32 元素/块） ----------------
// Q8_0：2 字节 fp16 缩放 d + 32 个 int8，反量化 = d * qs[j]
struct BlockQ80 {
  uint16_t d;
  int8_t qs[kQ80BlockSize];
};
// Q4_0：2 字节 fp16 缩放 d + 16 字节（32 个 4bit）
// 低半字节是这一块的前 16 个元素，高半字节是后 16 个元素，反量化 = d * (nibble - 8)
struct BlockQ40 {
  uint16_t d;
  uint8_t qs[kQ40BlockSize / 2];
};
// Q4_1：2 字节 fp16 缩放 d + 2 字节 fp16 最小值 m + 16 字节 4bit，反量化 = d * nibble + m
struct BlockQ41 {
  uint16_t d;
  uint16_t m;
  uint8_t qs[kQ41BlockSize / 2];
};

// ---------------- K 系列（256 元素/超级块） ----------------
// 注意 scale / min 的层级：超级块的 d、dmin 是 fp16 的"总缩放"，
// 每 16 或 32 个元素还有自己的 4bit/6bit 小 scale，最终值 = d * 小scale * q - dmin * 小min
// （Q2_K/Q3_K/Q4_K/Q5_K 带 min 偏移，Q6_K/Q8_K 只乘 scale）

// Q2_K：16 个子块 × 16 元素，2bit/元素
//   scales[16]：每个字节管一个子块，低 4bit = scale，高 4bit = min
//   qs[64]：每个字节里 4 个 2bit 值，按 shift 0/2/4/6 分给 4 个子块
struct BlockQ2K {
  uint8_t scales[QK_K / 16];
  uint8_t qs[QK_K / 4];
  uint16_t d;
  uint16_t dmin;
};
// Q3_K：16 个子块 × 16 元素，3bit/元素
//   qs[64]：低 2bit；hmask[32]：最高位（1 表示"不变号"，0 表示要再减 4）
//   scales[12]：16 个 6bit 有符号（偏移 32）scale 打包
struct BlockQ3K {
  uint8_t hmask[QK_K / 8];
  uint8_t qs[QK_K / 4];
  uint8_t scales[K_SCALE_SIZE];
  uint16_t d;
};
// Q4_K：8 个子块 × 32 元素，4bit/元素
//   scales[12]：8 个 6bit scale + 8 个 6bit min 打包
//   qs[128]：每个字节两个 4bit（低半给子块 2i，高半给子块 2i+1）
struct BlockQ4K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qs[QK_K / 2];
};
// Q5_K：8 个子块 × 32 元素，5bit/元素 = 低 4bit(qs) + 最高位(qh 的一个 bit)
struct BlockQ5K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[K_SCALE_SIZE];
  uint8_t qh[QK_K / 8];
  uint8_t qs[QK_K / 2];
};
// Q6_K：16 个子块 × 16 元素，6bit/元素 = ql 的 4bit + qh 的 2bit，减去 32 变有符号
//   scales[16]：int8，每个子块一个
struct BlockQ6K {
  uint8_t ql[QK_K / 2];
  uint8_t qh[QK_K / 4];
  int8_t scales[QK_K / 16];
  uint16_t d;
};
// Q8_K：256 个 int8，注意 d 是 fp32（不是 fp16）
struct BlockQ8K {
  float d;
  int8_t qs[QK_K];
  int16_t bsums[QK_K / 16];
};

#pragma pack(pop)

static_assert(sizeof(BlockQ80) == 34, "BlockQ80 必须和 GGUF 里的 34 字节布局一致");
static_assert(sizeof(BlockQ40) == 18, "BlockQ40 必须和 GGUF 里的 18 字节布局一致");
static_assert(sizeof(BlockQ41) == 20, "BlockQ41 必须和 GGUF 里的 20 字节布局一致");
static_assert(sizeof(BlockQ2K) == 84, "BlockQ2K 必须和 GGUF 里的 84 字节布局一致");
static_assert(sizeof(BlockQ3K) == 110, "BlockQ3K 必须和 GGUF 里的 110 字节布局一致");
static_assert(sizeof(BlockQ4K) == 144, "BlockQ4K 必须和 GGUF 里的 144 字节布局一致");
static_assert(sizeof(BlockQ5K) == 176, "BlockQ5K 必须和 GGUF 里的 176 字节布局一致");
static_assert(sizeof(BlockQ6K) == 210, "BlockQ6K 必须和 GGUF 里的 210 字节布局一致");
static_assert(sizeof(BlockQ8K) == 292, "BlockQ8K 必须和 GGUF 里的 292 字节布局一致");

// fp16 → fp32（GGML 的 d / m 都是 fp16，直接当 uint16 存着，用的时候再转）
float HalfToFloat(uint16_t h);

// 保留压缩态的权重。同一时刻只有一个 *_data 有意义，由 type 决定。
struct QuantizedTensor {
  QuantType type = QuantType::kF32;
  std::vector<int> shape;
  std::vector<float> f32_data;
  std::vector<BlockQ80> q8_0_data;
  std::vector<BlockQ40> q4_0_data;
  std::vector<BlockQ41> q4_1_data;
  std::vector<BlockQ2K> q2_k_data;
  std::vector<BlockQ3K> q3_k_data;
  std::vector<BlockQ4K> q4_k_data;
  std::vector<BlockQ5K> q5_k_data;
  std::vector<BlockQ6K> q6_k_data;
  std::vector<BlockQ8K> q8_k_data;

  bool empty() const;    // 没装任何数据（可选张量缺失时返回空对象）
  size_t numel() const;  // 按 shape 算出的元素个数
  // 形状不符直接抛异常；who 用于报错时说明是哪个权重
  void AssertShape(const std::vector<int>& expected, const char* who = nullptr) const;
};

// 反量化：把保存着的数据还原成 float 张量（形状沿用 shape）
Tensor DequantizeFromQ80(const std::vector<BlockQ80>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ40(const std::vector<BlockQ40>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ41(const std::vector<BlockQ41>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ2K(const std::vector<BlockQ2K>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ3K(const std::vector<BlockQ3K>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ4K(const std::vector<BlockQ4K>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ5K(const std::vector<BlockQ5K>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ6K(const std::vector<BlockQ6K>& blocks, const std::vector<int>& shape);
Tensor DequantizeFromQ8K(const std::vector<BlockQ8K>& blocks, const std::vector<int>& shape);

// 统一入口：任意量化的 QuantizedTensor → float 的 Tensor
Tensor ToTensor(const QuantizedTensor& q);
// 只反量化第 row 行（词嵌入查表用：151936×896 的词表整张解成 F32 要 545MB，
// 但每 token 只用得到一行，所以按行取）。
Tensor DequantizeRow(const QuantizedTensor& q, int row);
// float 的 Tensor → 未量化的 QuantizedTensor（用于 lm_head 与 token_embedding 共享权重）
QuantizedTensor ToQuantizedTensor(const Tensor& t);

// ---------------------------------------------------------------------------
// 下面是"量化方向"的能力（之前只有反量化）
// ---------------------------------------------------------------------------

// fp32 → fp16 的位模式（量化时要把缩放系数 d 存成 fp16）
uint16_t FloatToFp16(float value);

// 把一整张 F32 张量压成 Q8_0 / Q4_0 的块序列。
// 块是按"行"切的：第 r 行占 ceil(row_size/32) 个块，行内不足一块的尾部补 0。
std::vector<BlockQ80> QuantizeToQ80(const Tensor& src);
std::vector<BlockQ40> QuantizeToQ40(const Tensor& src);

// 块级 Linear：权重保持压缩态，边算边解，**不**生成临时的 F32 权重数组。
//   x: [in_features] 或 [batch, in_features]；weight_shape = [out_features, in_features]
//   返回张量的秩与 x 一致
Tensor LinearQ80(const Tensor& x, const std::vector<BlockQ80>& weight,
                 const std::vector<int>& weight_shape);
Tensor LinearQ40(const Tensor& x, const std::vector<BlockQ40>& weight,
                 const std::vector<int>& weight_shape);
Tensor LinearQ41(const Tensor& x, const std::vector<BlockQ41>& weight,
                 const std::vector<int>& weight_shape);

// 老式写法：先整体反量化成 F32，再调 matmul（慢，只用于对照/测试）
Tensor MatmulQ80(const std::vector<BlockQ80>& weight, const Tensor& input,
                 const std::vector<int>& weight_shape);
Tensor MatmulQ40(const std::vector<BlockQ40>& weight, const Tensor& input,
                 const std::vector<int>& weight_shape);

// benchmark 辅助：同一份权重，比较"F32 直接算"和"量化后算"的最大绝对误差
float CompareMatmulError(const Tensor& weight, const Tensor& input);
float CompareQ40Error(const Tensor& weight, const Tensor& input);

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_QUANT_H_
