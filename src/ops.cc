#include "ops.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

#include "matmul_dispatch.h"
namespace llama {
namespace {

// 沿最后一维做归一化的公共前置检查。
// 返回"行数"（= 元素总数 / 最后一维长度），顺便把最后一维长度写回 dim。
size_t CheckLastDim(const Tensor& x, int& dim, const char* who) {
    if (x.dim() == 0) {
        throw std::runtime_error(std::string(who) + " 需要至少一维的张量");
    }
    dim = x.shape.back();
    if (dim <= 0) {
        throw std::runtime_error(std::string(who) + " 的最后一维长度必须为正");
    }
    return x.size() / static_cast<size_t>(dim);
}

}  // namespace

Tensor matmul(const Tensor& a, const Tensor& b) {//二维矩阵乘法
    if (b.dim() != 2) {
        throw std::runtime_error("matmul 的 b 必须是二维张量，当前形状是 " + b.ShapeString());
    }
    if (a.dim() == 2) {
        return MatmulDispatch(a, b);
    }
    if (a.dim() == 1) {
        // 一维向量左乘矩阵：当成 [1,k] 参与计算，结果降回一维 [n]
        if (a.shape[0] != b.shape[0]) {
            throw std::runtime_error("matmul 形状不匹配：a 是 " + a.ShapeString() +
                                     "，b 是 " + b.ShapeString());
        }
        Tensor a2({1, a.shape[0]}, 0.0f);
        std::copy(a.data.begin(), a.data.end(), a2.data.begin());
        Tensor c = MatmulDispatch(a2, b);
        c.shape = {b.shape[1]};
        return c;
    }
    throw std::runtime_error("matmul 的 a 必须是一维或二维张量，当前形状是 " + a.ShapeString());
}
Tensor Linear(const Tensor& x, const Tensor& weight){//按照权重线性变换
    return LinearDispatch(x, weight);
}
Tensor RmsNorm(const Tensor& x, const Tensor& weight, float eps){//均方根归一化
    // 契约破坏在这层就拦下，别让 NaN 一路飘到 logits 里
    if (weight.dim() != 1) {
        throw std::runtime_error("RmsNorm 的 weight 必须是一维张量，当前形状是 " + weight.ShapeString());
    }
    if (!(eps >= 0.0f)) {
        throw std::runtime_error("RmsNorm 的 eps 必须是非负数");
    }
    int dim = 0;
    const size_t rows = CheckLastDim(x, dim, "RmsNorm");
    if (weight.shape[0] != dim) {
        throw std::runtime_error("RmsNorm 的形状不匹配：输入最后一维是 " + std::to_string(dim) +
                                 "，weight 长度是 " + std::to_string(weight.shape[0]));
    }

    Tensor result(x.shape, 0.0f);
    const float inv_dim = 1.0f / static_cast<float>(dim);
    for (size_t row = 0; row < rows; ++row) {
        const float* xr = x.data.data() + row * static_cast<size_t>(dim);
        float* yr = result.data.data() + row * static_cast<size_t>(dim);
        // 用 double 累加平方和：维度上千时 float 累加容易丢精度
        double sum_sq = 0.0;
        for (int i = 0; i < dim; ++i) {
            sum_sq += static_cast<double>(xr[i]) * static_cast<double>(xr[i]);
        }
        const float mean_sq = static_cast<float>(sum_sq * static_cast<double>(inv_dim));
        const float scale = 1.0f / std::sqrt(mean_sq + eps);
        for (int i = 0; i < dim; ++i) {
            yr[i] = xr[i] * scale * weight.data[i];
        }
    }
    return result;
}
Tensor Softmax(const Tensor& x){//softmax 函数（获得概率分布）
    int dim = 0;
    const size_t rows = CheckLastDim(x, dim, "Softmax");
    Tensor result(x.shape, 0.0f);
    for (size_t row = 0; row < rows; ++row) {
        const float* xr = x.data.data() + row * static_cast<size_t>(dim);
        float* yr = result.data.data() + row * static_cast<size_t>(dim);
        // 第一遍：找最大值作为平移量，先减去它再 exp，避免 exp(大数) 溢出成 inf
        float max_val = xr[0];
        for (int i = 1; i < dim; ++i) {
            if (xr[i] > max_val) {
                max_val = xr[i];
            }
        }
        double sum = 0.0;
        for (int i = 0; i < dim; ++i) {
            yr[i] = std::exp(xr[i] - max_val);
            sum += static_cast<double>(yr[i]);
        }
        // sum 为 0（整行都是 -inf）或非有限（输入含 NaN）时没有合法的概率分布
        if (!(sum > 0.0) || !std::isfinite(sum)) {
            throw std::runtime_error("Softmax 无法归一化：该行的指数和是 " + std::to_string(sum) +
                                     "（输入里可能全是 -inf 或含 NaN）");
        }
        const float inv_sum = static_cast<float>(1.0 / sum);
        for (int i = 0; i < dim; ++i) {
            yr[i] *= inv_sum;
        }
    }
    return result;
}
Tensor Silu(const Tensor& x){//Silu 激活函数：x * sigmoid(x)
    // 逐元素运算，形状原样保留（1D/2D/3D 都行）
    Tensor result(x.shape, 0.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        const float v = x.data[i];
        result.data[i] = v / (1.0f + std::exp(-v));
    }
    return result;
}
Tensor ElementwiseMul(const Tensor& a, const Tensor& b){//逐元素相乘
    if (a.shape != b.shape) {
        throw std::runtime_error("ElementwiseMul 要求两个张量形状一致：a 是 " + a.ShapeString() +
                                 "，b 是 " + b.ShapeString());
    }
    Tensor result(a.shape, 0.0f);
    for (size_t i = 0; i < a.size(); ++i) {
        result.data[i] = a.data[i] * b.data[i];
    }
    return result;
}
Tensor SwiGlu(const Tensor &gate, const Tensor &up){//SwiGLU 激活函数(带门控的 FFN 激活)
    if (gate.shape != up.shape) {
        throw std::runtime_error("SwiGlu 要求 gate 和 up 形状一致：gate 是 " + gate.ShapeString() +
                                 "，up 是 " + up.ShapeString());
    }
    Tensor result(gate.shape, 0.0f);
    for (size_t i = 0; i < gate.size(); ++i) {
        const float g = gate.data[i];
        // 直接内联 SiLU：省一次中间张量的分配
        result.data[i] = (g / (1.0f + std::exp(-g))) * up.data[i];
    }
    return result;
}

// ---------------------------------------------------------------------------
// RoPE
// ---------------------------------------------------------------------------
namespace {

// 为一个位置预计算所有"配对"的 cos/sin 表，长度 head_dim/2。
// 关键点：同一位置下，所有 head 共用同一张表 —— 只算一次 cos/sin，
// 而不是像逐 head 那样每个 head 重算一遍（head 数 × 维度 次的三角函数）。
void BuildRopeTable(int pos, int head_dim, float theta, std::vector<float>& cos_t,
                    std::vector<float>& sin_t) {
    const int half = head_dim / 2;
    cos_t.resize(static_cast<size_t>(half));
    sin_t.resize(static_cast<size_t>(half));
    for (int i = 0; i < half; ++i) {
        // 第 i 对使用的频率：theta^(-2i/head_dim)
        const float exponent = static_cast<float>(2 * i) / static_cast<float>(head_dim);
        const float freq = 1.0f / std::pow(theta, exponent);
        const float angle = static_cast<float>(pos) * freq;
        cos_t[i] = std::cos(angle);
        sin_t[i] = std::sin(angle);
    }
}

// LLaMA 风格：相邻两维 (x[2i], x[2i+1]) 组成一对做二维旋转
void RotateNormal(float* head, int head_dim, const std::vector<float>& cos_t,
                  const std::vector<float>& sin_t) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float x0 = head[2 * i];
        const float x1 = head[2 * i + 1];
        head[2 * i] = x0 * cos_t[i] - x1 * sin_t[i];
        head[2 * i + 1] = x0 * sin_t[i] + x1 * cos_t[i];
    }
}

// NeoX 风格：前后半区 (x[i], x[i+head_dim/2]) 组成一对做二维旋转
void RotateNeoX(float* head, int head_dim, const std::vector<float>& cos_t,
                const std::vector<float>& sin_t) {
    const int half = head_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float x0 = head[i];
        const float x1 = head[i + half];
        head[i] = x0 * cos_t[i] - x1 * sin_t[i];
        head[i + half] = x0 * sin_t[i] + x1 * cos_t[i];
    }
}

void RotateAllHeads(float* base, int n_heads, int head_dim, RopeType rope_type,
                    const std::vector<float>& cos_t, const std::vector<float>& sin_t) {
    for (int h = 0; h < n_heads; ++h) {
        float* head = base + static_cast<size_t>(h) * static_cast<size_t>(head_dim);
        if (rope_type == RopeType::kNeoX) {
            RotateNeoX(head, head_dim, cos_t, sin_t);
        } else {
            RotateNormal(head, head_dim, cos_t, sin_t);
        }
    }
}

}  // namespace

void Rope(Tensor &q, Tensor &k, int pos, float theta, RopeType rope_type) {//旋转位置编码
    // ---- 契约检查：全部前置，不做半截修改 ----
    if (rope_type != RopeType::kNormal && rope_type != RopeType::kNeoX) {
        throw std::runtime_error("Rope 收到了未知的 RopeType");
    }
    if (q.dim() != 2 && q.dim() != 3) {
        throw std::runtime_error("Rope 的 q 必须是二维 [heads, head_dim] 或三维 [seq, heads, head_dim]，"
                                 "当前形状是 " + q.ShapeString());
    }
    if (q.dim() != k.dim()) {
        throw std::runtime_error("Rope 的 q 和 k 维数必须一致：q 是 " + q.ShapeString() +
                                 "，k 是 " + k.ShapeString());
    }
    if (pos < 0) {
        throw std::runtime_error("Rope 的位置 pos 不能是负数");
    }
    if (!(theta > 0.0f)) {
        throw std::runtime_error("Rope 的 theta 必须是正数");
    }
    const bool batched = (q.dim() == 3);
    const int seq = batched ? q.shape[0] : 1;
    const int n_heads = batched ? q.shape[1] : q.shape[0];
    const int n_kv_heads = batched ? k.shape[1] : k.shape[0];
    const int head_dim = q.shape.back();
    if (k.shape.back() != head_dim) {
        throw std::runtime_error("Rope 要求 q 和 k 的 head_dim 相同：q 是 " + q.ShapeString() +
                                 "，k 是 " + k.ShapeString());
    }
    if (batched && k.shape[0] != seq) {
        throw std::runtime_error("Rope 的 q 和 k 序列长度必须一致：q 是 " + q.ShapeString() +
                                 "，k 是 " + k.ShapeString());
    }
    if (head_dim % 2 != 0) {
        throw std::runtime_error("Rope 要求 head_dim 是偶数，当前是 " + std::to_string(head_dim));
    }
    // GQA/MQA：K/V 的头可以是 Q 的头的约数（比如 Q 28 头、KV 4 头）
    if (n_kv_heads <= 0 || n_heads <= 0 || n_heads % n_kv_heads != 0) {
        throw std::runtime_error("Rope 要求 q 的头数是 k 的头数的整数倍：q 有 " +
                                 std::to_string(n_heads) + " 个头，k 有 " +
                                 std::to_string(n_kv_heads) + " 个头");
    }

    std::vector<float> cos_t;
    std::vector<float> sin_t;
    const int half = head_dim / 2;
    cos_t.reserve(static_cast<size_t>(half));
    sin_t.reserve(static_cast<size_t>(half));
    for (int t = 0; t < seq; ++t) {
        const int cur_pos = pos + t;  // 三维输入时第 t 个 token 用 pos + t
        BuildRopeTable(cur_pos, head_dim, theta, cos_t, sin_t);
        float* q_base = q.data.data() + static_cast<size_t>(t) *
                                           static_cast<size_t>(n_heads) *
                                           static_cast<size_t>(head_dim);
        float* k_base = k.data.data() + static_cast<size_t>(t) *
                                           static_cast<size_t>(n_kv_heads) *
                                           static_cast<size_t>(head_dim);
        RotateAllHeads(q_base, n_heads, head_dim, rope_type, cos_t, sin_t);
        RotateAllHeads(k_base, n_kv_heads, head_dim, rope_type, cos_t, sin_t);
    }
}
int Argmax(const Tensor& x){//返回张量中最大值的索引
    if (x.dim() != 1) {
        throw std::runtime_error("Argmax 只支持一维张量，当前形状是 " + x.ShapeString());
    }
    if (x.size() == 0) {
        throw std::runtime_error("Argmax 不能用于空张量");
    }
    int max_index = 0;
    float max_value = x.data[0];
    for (size_t i = 1; i < x.size(); ++i) {
        if (x.data[i] > max_value) {  // 严格大于：并列时取最靠前的那个
            max_value = x.data[i];
            max_index = static_cast<int>(i);
        }
    }
    return max_index;
}

}
