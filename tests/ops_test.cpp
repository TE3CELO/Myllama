// 算子层验证程序（临时文件，不进入项目仓库）
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include "matmul_dispatch.h"
#include "ops.h"
#include "thread_pool.h"

using namespace llama;

static int g_fail = 0;
static int g_pass = 0;

static void Check(bool ok, const std::string& what, double detail = 0.0) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s (值为 %.9g)\n", what.c_str(), detail);
  }
}

static inline double AbsD(double v) { return std::fabs(v); }

static void CheckNear(double got, double expect, double tol, const std::string& what) {
  const double diff = AbsD(got - expect);
  if (!(diff <= tol)) {
    std::printf("  [FAIL] %s: got %.9g expect %.9g diff %.3g\n", what.c_str(), got,
                expect, diff);
    ++g_fail;
  } else {
    ++g_pass;
  }
}

static bool Throws(const std::function<void()>& fn) {
  try {
    fn();
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

static Tensor RandomTensor(const std::vector<int>& shape, std::mt19937& rng) {
  Tensor t(shape, 0.0f);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (auto& v : t.data) v = dist(rng);
  return t;
}

// ---------------------------------------------------------------- matmul
static void TestMatmul() {
  std::printf("[matmul]\n");
  std::mt19937 rng(1234);
  const int m = 37, k = 53, n = 29;
  Tensor a = RandomTensor({m, k}, rng);
  Tensor b = RandomTensor({k, n}, rng);

  // 用 double 算一份参考结果
  std::vector<double> ref(static_cast<size_t>(m) * n, 0.0);
  for (int i = 0; i < m; ++i)
    for (int j = 0; j < n; ++j) {
      double s = 0;
      for (int p = 0; p < k; ++p)
        s += static_cast<double>(a.data[i * k + p]) * b.data[p * n + j];
      ref[i * n + j] = s;
    }

  const MatmulMode modes[] = {MatmulMode::kNaive, MatmulMode::kSimd,
                              MatmulMode::kThreaded, MatmulMode::kThreadedSimd};
  const char* names[] = {"kNaive", "kSimd", "kThreaded", "kThreadedSimd"};
  for (int t = 0; t < 4; ++t) {
    Tensor c = MatmulDispatch(a, b, modes[t]);
    double worst = 0;
    for (int i = 0; i < m * n; ++i)
      worst = std::max(worst, AbsD(c.data[i] - ref[i]));
    CheckNear(worst, 0.0, 1e-4, std::string("matmul ") + names[t] + " 与 double 参考的最大误差");
    Check(c.shape == std::vector<int>({m, n}), std::string("matmul ") + names[t] + " 形状");
  }

  // 一维向量左乘
  Tensor v({k}, 0.0f);
  for (int i = 0; i < k; ++i) v.data[i] = a.data[i];
  Tensor vr = matmul(v, b);
  Check(vr.shape == std::vector<int>({n}), "matmul 一维输入返回一维");
  double worst = 0;
  for (int j = 0; j < n; ++j) {
    double s = 0;
    for (int p = 0; p < k; ++p) s += static_cast<double>(v.data[p]) * b.data[p * n + j];
    worst = std::max(worst, AbsD(vr.data[j] - s));
  }
  CheckNear(worst, 0.0, 1e-4, "matmul 一维输入结果");

  // 形状错误必须抛
  Check(Throws([&] { matmul(a, Tensor({m, k}, 0.0f)); }), "matmul 形状不匹配抛异常");
  Check(Throws([&] { matmul(Tensor({2, 3, 4}, 0.0f), b); }), "matmul 三维 a 抛异常");
}

// ---------------------------------------------------------------- Linear
static void TestLinear() {
  std::printf("[Linear]\n");
  std::mt19937 rng(99);
  const int in = 41, out = 17;
  Tensor w = RandomTensor({out, in}, rng);

  // 一维输入
  Tensor x1({in}, 0.0f);
  Tensor y1 = Linear(x1, w);
  Check(y1.shape == std::vector<int>({out}), "Linear 一维输入形状");

  // 二维输入：等价于 x × wᵀ
  Tensor x2({5, in}, 0.0f);
  std::uniform_real_distribution<float> dist(-1, 1);
  for (auto& v : x2.data) v = dist(rng);
  Tensor y2 = Linear(x2, w);
  Check(y2.shape == std::vector<int>({5, out}), "Linear 二维输入形状");
  double worst = 0;
  for (int r = 0; r < 5; ++r)
    for (int o = 0; o < out; ++o) {
      double s = 0;
      for (int i = 0; i < in; ++i)
        s += static_cast<double>(x2.data[r * in + i]) * w.data[o * in + i];
      worst = std::max(worst, AbsD(y2.data[r * out + o] - s));
    }
  CheckNear(worst, 0.0, 1e-4, "Linear 二维结果");

  // 三维输入 [b, s, in] -> [b, s, out]
  Tensor x3({2, 3, in}, 0.0f);
  for (auto& v : x3.data) v = dist(rng);
  Tensor y3 = Linear(x3, w);
  Check(y3.shape == std::vector<int>({2, 3, out}), "Linear 三维输入形状");
  double worst3 = 0;
  for (int r = 0; r < 6; ++r)
    for (int o = 0; o < out; ++o) {
      double s = 0;
      for (int i = 0; i < in; ++i)
        s += static_cast<double>(x3.data[r * in + i]) * w.data[o * in + i];
      worst3 = std::max(worst3, AbsD(y3.data[r * out + o] - s));
    }
  CheckNear(worst3, 0.0, 1e-4, "Linear 三维结果");

  // 四种模式结果一致
  for (MatmulMode md : {MatmulMode::kNaive, MatmulMode::kSimd, MatmulMode::kThreaded,
                        MatmulMode::kThreadedSimd}) {
    Tensor y = LinearDispatch(x2, w, md);
    double d = 0;
    for (size_t i = 0; i < y.size(); ++i) d = std::max(d, AbsD(y.data[i] - y2.data[i]));
    CheckNear(d, 0.0, 1e-5, "Linear 各模式一致");
  }

  Check(Throws([&] { Linear(Tensor({3, 5}, 0.0f), w); }), "Linear 特征数不匹配抛异常");
}

// ---------------------------------------------------------------- RmsNorm
static void TestRmsNorm() {
  std::printf("[RmsNorm]\n");
  std::mt19937 rng(7);
  const int dim = 64;
  Tensor w({dim}, 0.0f);
  std::uniform_real_distribution<float> dist(0.5f, 1.5f);
  for (auto& v : w.data) v = dist(rng);

  auto reference = [&](const std::vector<float>& x, float eps) {
    double ss = 0;
    for (float v : x) ss += static_cast<double>(v) * v;
    const double scale = 1.0 / std::sqrt(ss / dim + eps);
    std::vector<double> out(dim);
    for (int i = 0; i < dim; ++i) out[i] = x[i] * scale * w.data[i];
    return out;
  };

  // 一维
  Tensor x1({dim}, 0.0f);
  for (auto& v : x1.data) v = dist(rng);
  Tensor y1 = RmsNorm(x1, w, 1e-6f);
  auto ref1 = reference(x1.data, 1e-6f);
  double worst = 0;
  for (int i = 0; i < dim; ++i) worst = std::max(worst, AbsD(y1.data[i] - ref1[i]));
  CheckNear(worst, 0.0, 1e-5, "RmsNorm 一维结果");

  // 关键回归：旧的实现漏了除以 dim，结果会放大 sqrt(dim) 倍。
  // 这里验算"归一化后的均方根 ≈ 1（weight 全 1 时）"
  Tensor ones({dim}, 1.0f);
  Tensor yw = RmsNorm(x1, ones, 1e-6f);
  double ms = 0;
  for (int i = 0; i < dim; ++i) ms += static_cast<double>(yw.data[i]) * yw.data[i];
  CheckNear(std::sqrt(ms / dim), 1.0, 2e-3, "RmsNorm 输出均方根应接近 1（回归: 漏除 dim）");

  // 二维：逐行归一化
  Tensor x2({3, dim}, 0.0f);
  for (auto& v : x2.data) v = dist(rng);
  Tensor y2 = RmsNorm(x2, w, 1e-6f);
  Check(y2.shape == std::vector<int>({3, dim}), "RmsNorm 二维形状");
  double worst2 = 0;
  for (int r = 0; r < 3; ++r) {
    std::vector<float> row(dim);
    for (int i = 0; i < dim; ++i) row[i] = x2.data[r * dim + i];
    auto ref = reference(row, 1e-6f);
    for (int i = 0; i < dim; ++i)
      worst2 = std::max(worst2, AbsD(y2.data[r * dim + i] - ref[i]));
  }
  CheckNear(worst2, 0.0, 1e-5, "RmsNorm 二维逐行结果");

  Check(Throws([&] { RmsNorm(x1, Tensor({dim + 1}, 1.0f)); }), "RmsNorm weight 长度不符抛异常");
  Check(Throws([&] { RmsNorm(x1, Tensor({2, dim}, 1.0f)); }), "RmsNorm weight 非一维抛异常");
  Check(Throws([&] { RmsNorm(x1, w, -1.0f); }), "RmsNorm 负 eps 抛异常");
}

// ---------------------------------------------------------------- Softmax
static void TestSoftmax() {
  std::printf("[Softmax]\n");
  const int dim = 8;
  Tensor x({dim}, 0.0f);
  const float vals[] = {1.0f, -2.0f, 3.5f, 0.0f, 7.25f, -0.5f, 2.0f, 1e-3f};
  for (int i = 0; i < dim; ++i) x.data[i] = vals[i];
  Tensor y = Softmax(x);
  double sum = 0;
  for (int i = 0; i < dim; ++i) sum += y.data[i];
  CheckNear(sum, 1.0, 1e-6, "Softmax 求和为 1");

  // 与 double 参考对比
  double mx = vals[0];
  for (int i = 1; i < dim; ++i) mx = std::max<double>(mx, vals[i]);
  double denom = 0;
  for (int i = 0; i < dim; ++i) denom += std::exp(vals[i] - mx);
  double worst = 0;
  for (int i = 0; i < dim; ++i)
    worst = std::max(worst, AbsD(y.data[i] - std::exp(vals[i] - mx) / denom));
  CheckNear(worst, 0.0, 1e-6, "Softmax 与参考一致");

  // 数值稳定性：1e30 这种量级不能溢出
  Tensor big({4}, 0.0f);
  big.data = {1e30f, 1e30f, -1e30f, 0.0f};
  Tensor yb = Softmax(big);
  Check(std::isfinite(yb.data[0]) && AbsD(yb.data[0] - 0.5f) < 1e-5,
        "Softmax 大数输入稳定（应为 0.5/0.5/0/0）", yb.data[0]);

  // 二维：逐行
  Tensor x2({2, 3}, 0.0f);
  x2.data = {1, 2, 3, 4, 5, 6};
  Tensor y2 = Softmax(x2);
  CheckNear(y2.data[0] + y2.data[1] + y2.data[2], 1.0, 1e-6, "Softmax 二维第一行求和");
  CheckNear(y2.data[3] + y2.data[4] + y2.data[5], 1.0, 1e-6, "Softmax 二维第二行求和");

  Check(Throws([&] { Softmax(Tensor({3, 3}, -INFINITY)); }), "Softmax 全 -inf 抛异常");
}

// ---------------------------------------------------------------- Silu / SwiGlu / ElementwiseMul / Argmax
static void TestElementwise() {
  std::printf("[Silu/SwiGlu/ElementwiseMul/Argmax]\n");
  Tensor x({5}, 0.0f);
  x.data = {-3.0f, -1.0f, 0.0f, 1.0f, 3.0f};
  Tensor y = Silu(x);
  double worst = 0;
  for (int i = 0; i < 5; ++i) {
    const double ref = x.data[i] / (1.0 + std::exp(-static_cast<double>(x.data[i])));
    worst = std::max(worst, AbsD(y.data[i] - ref));
  }
  CheckNear(worst, 0.0, 1e-6, "Silu 与公式一致");
  CheckNear(y.data[2], 0.0, 1e-9, "Silu(0)=0");

  // Silu 现在支持多维
  Tensor x3({2, 2, 2}, 0.5f);
  Tensor y3 = Silu(x3);
  Check(y3.shape == x3.shape && y3.size() == 8, "Silu 支持多维");

  Tensor gate({4}, 0.0f), up({4}, 0.0f);
  gate.data = {-2.0f, -0.5f, 0.0f, 2.0f};
  up.data = {1.0f, 2.0f, 3.0f, 4.0f};
  Tensor sg = SwiGlu(gate, up);
  double worst2 = 0;
  for (int i = 0; i < 4; ++i) {
    const double g = gate.data[i];
    const double ref = (g / (1.0 + std::exp(-g))) * up.data[i];
    worst2 = std::max(worst2, AbsD(sg.data[i] - ref));
  }
  CheckNear(worst2, 0.0, 1e-6, "SwiGlu 与公式一致");

  Tensor a({3}, 0.0f), b({3}, 0.0f);
  a.data = {1, 2, 3};
  b.data = {4, 5, 6};
  Tensor m = ElementwiseMul(a, b);
  CheckNear(m.data[0], 4.0, 1e-9, "ElementwiseMul 结果");
  CheckNear(m.data[2], 18.0, 1e-9, "ElementwiseMul 结果");

  Tensor lg({4}, 0.0f);
  lg.data = {0.1f, 5.0f, -1.0f, 5.0f};
  Check(Argmax(lg) == 1, "Argmax 并列时取最前");

  Check(Throws([&] { ElementwiseMul(Tensor({2}, 0.0f), Tensor({3}, 0.0f)); }),
        "ElementwiseMul 形状不符抛异常");
  Check(Throws([&] { Argmax(Tensor({2, 2}, 0.0f)); }), "Argmax 非一维抛异常");
  Check(Throws([&] { Argmax(Tensor({0}, 0.0f)); }), "Argmax 空张量抛异常");
}

// ---------------------------------------------------------------- Rope
static double HeadNorm(const Tensor& t, int head, int head_dim) {
  double s = 0;
  for (int i = 0; i < head_dim; ++i) {
    const double v = t.data[head * head_dim + i];
    s += v * v;
  }
  return std::sqrt(s);
}

static void TestRope() {
  std::printf("[Rope]\n");
  std::mt19937 rng(5);
  const int heads = 4, kv_heads = 2, head_dim = 8;

  // 1) pos=0 必须是单位变换（cos=1, sin=0）
  for (RopeType rt : {RopeType::kNormal, RopeType::kNeoX}) {
    Tensor q = RandomTensor({heads, head_dim}, rng);
    Tensor k = RandomTensor({kv_heads, head_dim}, rng);
    Tensor q0 = q, k0 = k;
    Rope(q, k, 0, 10000.0f, rt);
    double worst = 0;
    for (size_t i = 0; i < q.size(); ++i) worst = std::max(worst, AbsD(q.data[i] - q0.data[i]));
    for (size_t i = 0; i < k.size(); ++i) worst = std::max(worst, AbsD(k.data[i] - k0.data[i]));
    CheckNear(worst, 0.0, 1e-6, std::string("Rope pos=0 是单位变换 (") +
                                  (rt == RopeType::kNormal ? "Normal" : "NeoX") + ")");
  }

  // 2) GQA：q 4 头、k 2 头不再抛异常（旧实现直接崩）
  Tensor q({heads, head_dim}, 0.0f), k({kv_heads, head_dim}, 0.0f);
  for (auto& v : q.data) v = std::uniform_real_distribution<float>(-1, 1)(rng);
  for (auto& v : k.data) v = std::uniform_real_distribution<float>(-1, 1)(rng);
  Check(!Throws([&] { Rope(q, k, 3, 10000.0f, RopeType::kNeoX); }), "Rope 支持 GQA（4 头 vs 2 头）");

  // 3) 旋转保长：每个 head 的 L2 范数不变
  {
    Tensor qq({heads, head_dim}, 0.0f), kk({kv_heads, head_dim}, 0.0f);
    for (auto& v : qq.data) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    for (auto& v : kk.data) v = std::uniform_real_distribution<float>(-1, 1)(rng);
    std::vector<double> before;
    for (int h = 0; h < heads; ++h) before.push_back(HeadNorm(qq, h, head_dim));
    Rope(qq, kk, 17, 10000.0f, RopeType::kNormal);
    double worst = 0;
    for (int h = 0; h < heads; ++h)
      worst = std::max(worst, AbsD(HeadNorm(qq, h, head_dim) - before[h]));
    CheckNear(worst, 0.0, 1e-5, "Rope 保持每个 head 的范数");
  }

  // 4) 手工核对第一个 head 的数值（Normal 与 NeoX 两种配对）
  {
    const int pos = 5;
    const float theta = 10000.0f;
    Tensor qn({1, head_dim}, 0.0f), kn({1, head_dim}, 0.0f);
    for (int i = 0; i < head_dim; ++i) qn.data[i] = static_cast<float>(i + 1);
    Tensor kn_copy = kn;
    Tensor q_neox = qn;
    Rope(qn, kn, pos, theta, RopeType::kNormal);
    Rope(q_neox, kn_copy, pos, theta, RopeType::kNeoX);

    // Normal：(1,2) 配对，i=0 时 angle = pos * theta^0 = pos
    double worst_n = 0;
    for (int pair = 0; pair < head_dim / 2; ++pair) {
      const double exponent = 2.0 * pair / head_dim;
      const double angle = pos * std::pow(static_cast<double>(theta), -exponent);
      const double x0 = 2 * pair + 1, x1 = 2 * pair + 2;  // 数据是 1..8
      worst_n = std::max(worst_n, AbsD(qn.data[2 * pair] - (x0 * std::cos(angle) - x1 * std::sin(angle))));
      worst_n = std::max(worst_n, AbsD(qn.data[2 * pair + 1] - (x0 * std::sin(angle) + x1 * std::cos(angle))));
    }
    CheckNear(worst_n, 0.0, 1e-5, "Rope Normal 逐对数值");

    double worst_x = 0;
    for (int pair = 0; pair < head_dim / 2; ++pair) {
      const double exponent = 2.0 * pair / head_dim;
      const double angle = pos * std::pow(static_cast<double>(theta), -exponent);
      const double x0 = pair + 1, x1 = pair + 5;  // x[i] 与 x[i+4]
      worst_x = std::max(worst_x, AbsD(q_neox.data[pair] - (x0 * std::cos(angle) - x1 * std::sin(angle))));
      worst_x = std::max(worst_x, AbsD(q_neox.data[pair + 4] - (x0 * std::sin(angle) + x1 * std::cos(angle))));
    }
    CheckNear(worst_x, 0.0, 1e-5, "Rope NeoX 逐对数值");
  }

  // 5) 三维 [seq, heads, head_dim]：第 t 个 token 等价于单独对它做 pos+t 的二维旋转
  {
    const int seq = 3;
    Tensor q3 = RandomTensor({seq, heads, head_dim}, rng);
    Tensor k3 = RandomTensor({seq, kv_heads, head_dim}, rng);
    Tensor q3_copy = q3;
    Rope(q3, k3, 10, 10000.0f, RopeType::kNeoX);
    double worst = 0;
    for (int t = 0; t < seq; ++t) {
      Tensor qs({heads, head_dim}, 0.0f), ks({kv_heads, head_dim}, 0.0f);
      for (int h = 0; h < heads; ++h)
        for (int i = 0; i < head_dim; ++i)
          qs.data[h * head_dim + i] = q3_copy.data[(t * heads + h) * head_dim + i];
      Tensor ks_dummy({kv_heads, head_dim}, 0.0f);
      Rope(qs, ks_dummy, 10 + t, 10000.0f, RopeType::kNeoX);
      for (int h = 0; h < heads; ++h)
        for (int i = 0; i < head_dim; ++i)
          worst = std::max(worst, AbsD(q3.data[(t * heads + h) * head_dim + i] -
                                           qs.data[h * head_dim + i]));
    }
    CheckNear(worst, 0.0, 1e-6, "Rope 三维输入等价于逐 token 二维旋转");
  }

  // 6) 契约错误
  Check(Throws([&] {
          Tensor a({3, 7}, 0.0f), b({3, 7}, 0.0f);
          Rope(a, b, 0, 10000.0f);
        }),
        "Rope head_dim 为奇数抛异常");
  Check(Throws([&] {
          Tensor a({3, 8}, 0.0f), b({5, 8}, 0.0f);
          Rope(a, b, 0, 10000.0f);
        }),
        "Rope 头数不成整数倍抛异常");
  Check(Throws([&] {
          Tensor a({2, 8}, 0.0f), b({2, 8}, 0.0f);
          Rope(a, b, -1, 10000.0f);
        }),
        "Rope 负位置抛异常");
}

// ---------------------------------------------------------------------------
// 线程池（本轮接入）：线程数 API、不同线程数结果一致、异常回传
// ---------------------------------------------------------------------------
static void TestThreadPool() {
  std::printf("[线程池]\n");
  std::mt19937 rng(2024);

  // SetThreadCount(0) 表示自动
  SetThreadCount(0);
  Check(GetThreadCount() >= 1, "自动模式返回正数");

  SetThreadCount(2);
  Check(GetThreadCount() == 2, "SetThreadCount(2) 生效");
  SetThreadCount(0);
  Check(GetThreadCount() >= 1, "SetThreadCount(0) 恢复自动");

  // 同一次乘法，1 线程和 4 线程结果必须一致（这是并发正确性的底线）
  Tensor a = RandomTensor({128, 896}, rng);
  Tensor b = RandomTensor({896, 128}, rng);
  SetThreadCount(1);
  Tensor r1 = MatmulDispatch(a, b, MatmulMode::kThreaded);
  SetThreadCount(4);
  Tensor r4 = MatmulDispatch(a, b, MatmulMode::kThreaded);
  SetThreadCount(0);
  double worst = 0.0;
  for (size_t i = 0; i < r1.size(); ++i) {
    worst = std::max(worst, static_cast<double>(std::fabs(r1.data[i] - r4.data[i])));
  }
  CheckNear(worst, 0.0, 1e-4, "线程数 1 与 4 的结果一致");

  // 线程里抛出的异常必须回到调用线程，而不是把进程干掉
  bool caught = false;
  try {
    ParallelFor(2000, [](int begin, int) {
      if (begin > 0) {
        throw std::runtime_error("worker boom");
      }
    });
  } catch (const std::exception&) {
    caught = true;
  }
  Check(caught, "ParallelFor 把 worker 线程的异常回传到调用线程");

  // 任务太小的时候不并行（整段交给调用线程跑一次），异常也照样能抛出来
  bool small_caught = false;
  try {
    ParallelFor(4, [](int, int) { throw std::runtime_error("small boom"); });
  } catch (const std::exception&) {
    small_caught = true;
  }
  Check(small_caught, "小任务直接走调用线程，异常正常抛出");
}

int main() {
  TestMatmul();
  TestLinear();
  TestRmsNorm();
  TestSoftmax();
  TestElementwise();
  TestRope();
  TestThreadPool();
  std::printf("\n通过 %d 项，失败 %d 项\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}

