#ifndef INCLUDE_MINI_LLAMA_OPS_H_
#define INCLUDE_MINI_LLAMA_OPS_H_

#include "tensor.h"
namespace llama {

// RoPE 的两种配对方式（旋转的数学含义相同，只是"哪两个维度配成一对"不同）：
//   kNormal: LLaMA 原生风格，相邻配对 (x[2i], x[2i+1])，第 i 对用频率 theta^(-2i/head_dim)
//   kNeoX  : Qwen2 / GPT-NeoX 风格，前后半区配对 (x[i], x[i+head_dim/2])
// 两者位置 0 处都是单位变换（cos=1, sin=0）。
enum class RopeType {
    kNormal = 1,
    kNeoX = 2
};

class QuantizedTensor;  // 量化张量的完整定义在 quant.h，这里只用引用

// 矩阵乘法：a [m,k] × b [k,n] -> [m,n]；a 为一维 [k] 时视为 [1,k]，返回 [n]
Tensor matmul(const Tensor& a, const Tensor& b);
// 线性变换：weight 是 [out,in]；x [in] -> [out]，x [..., in] -> [..., out]
Tensor Linear(const Tensor& x, const Tensor& weight);
Tensor Linear(const Tensor& x, const QuantizedTensor& weight);
// RMSNorm，沿最后一维归一化：y = x / sqrt(mean(x^2) + eps) * weight
// x 可以是任意维（[dim] 或 [..., dim]），weight 必须是长度为 dim 的一维张量
Tensor RmsNorm(const Tensor& x, const Tensor& weight, float eps = 1e-8f);
// 数值稳定 softmax，沿最后一维归一化（先减去最大值，避免 exp 溢出）
Tensor Softmax(const Tensor& x);
// SiLU 激活：x * sigmoid(x)，逐元素，不限维度
Tensor Silu(const Tensor& x);
// 逐元素相乘，要求两个张量形状完全一致
Tensor ElementwiseMul(const Tensor& a, const Tensor& b);
// SwiGLU 门控激活：Silu(gate) * up，要求形状一致（逐元素）
Tensor SwiGlu(const Tensor &gate, const Tensor &up);
// 旋转位置编码，原地修改 q 和 k。
//   q: [heads, head_dim]    或 [seq, heads, head_dim]
//   k: [kv_heads, head_dim] 或 [seq, kv_heads, head_dim]（GQA/MQA：heads 必须是 kv_heads 的整数倍）
//   pos: 第一个 token 的绝对位置（三维输入时第 t 个 token 用 pos + t）
//   theta: 旋转底数（LLaMA 10000，Qwen2 1000000）
void Rope(Tensor &q, Tensor &k, int pos, float theta, RopeType rope_type=RopeType::kNormal);
// 返回一维张量中最大值的下标；空张量或非一维直接抛异常
int Argmax(const Tensor& x);
} // namespace llama
#endif
