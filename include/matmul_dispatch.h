#ifndef INCLUDE_MINI_LLAMA_MATMUL_DISPATCH_H_
#define INCLUDE_MINI_LLAMA_MATMUL_DISPATCH_H_

#include "tensor.h"

namespace llama {
// 矩阵乘法的四种实现路径。数值结果完全一致，只是速度和占用不同：
//   kNaive        : 教科书三重循环（按列取 b，缓存不友好），只当作校准基准
//   kThreaded     : 朴素循环 + 多线程按输出行切分
//   kSimd         : 行累加(axpy) + SSE/AVX 向量化（是否真走 AVX 取决于编译选项）
//   kThreadedSimd : 上面两个的组合，默认选它
enum class MatmulMode {
  kNaive,
  kThreaded,
  kSimd,
  kThreadedSimd,
};

// 默认模式：CPU 核数大于 1 用 kThreadedSimd，单核用 kSimd。
// 结果只算一次（函数内静态变量），不依赖调用顺序。
MatmulMode DefaultMatmulMode();

// 矩阵乘法：a [m,k] × b [k,n] -> [m,n]
// 形状不匹配会抛 std::runtime_error，不会静默返回垃圾结果。
Tensor MatmulDispatch(const Tensor& a, const Tensor& b,
                      MatmulMode mode = DefaultMatmulMode());

// 线性变换：y = x · weightᵀ，weight 是 [out, in]
//   x 为 [in]        -> y 为 [out]
//   x 为 [..., in]   -> y 为 [..., out]（其余维度原样保留）
Tensor LinearDispatch(const Tensor& x, const Tensor& weight,
                      MatmulMode mode = DefaultMatmulMode());
}  // namespace llama
#endif  // INCLUDE_MINI_LLAMA_MATMUL_DISPATCH_H_
