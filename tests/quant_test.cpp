// 量化/反量化单元测试（独立编译，也接进了 ctest）
//   g++ -std=c++17 -O2 -Iinclude tests\quant_test.cpp src\quant.cc src\tensor.cc -o quant_test.exe
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "ops.h"
#include "quant.h"

using namespace llama;

static int g_pass = 0;
static int g_fail = 0;

static void Check(bool ok, const std::string& what) {
  if (ok) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s\n", what.c_str());
  }
}

static void CheckNear(double got, double expect, double tol, const std::string& what) {
  const double diff = std::fabs(static_cast<double>(got) - expect);
  if (!(diff <= tol)) {
    ++g_fail;
    std::printf("  [FAIL] %s: got %.6f expect %.6f\n", what.c_str(), got, expect);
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

// 常用 fp16 常量（IEEE 754 binary16 位模式）
constexpr uint16_t kHalfOne = 0x3C00;      // 1.0
constexpr uint16_t kHalfNegTwo = 0xC000;   // -2.0
constexpr uint16_t kHalfHalf = 0x3800;     // 0.5
constexpr uint16_t kHalfQuarter = 0x3400;  // 0.25

static void TestHalfToFloat() {
  std::printf("[fp16 解码]\n");
  CheckNear(HalfToFloat(kHalfOne), 1.0, 0.0, "1.0");
  CheckNear(HalfToFloat(kHalfNegTwo), -2.0, 0.0, "-2.0");
  CheckNear(HalfToFloat(kHalfHalf), 0.5, 0.0, "0.5");
  CheckNear(HalfToFloat(0x0000), 0.0, 0.0, "+0");
  CheckNear(HalfToFloat(0x8000), 0.0, 0.0, "-0（数值上是 0）");
  Check(std::signbit(HalfToFloat(0x8000)), "-0 的符号位");
  // 最小次正规数 = 2^-24
  CheckNear(HalfToFloat(0x0001), std::ldexp(1.0, -24), 1e-20, "最小次正规数");
  // 0x0400 = 2^-14（最小的正规数）
  CheckNear(HalfToFloat(0x0400), std::ldexp(1.0, -14), 1e-20, "最小正规数");
  // 最大正规数 65504
  CheckNear(HalfToFloat(0x7BFF), 65504.0, 0.0, "最大正规数");
  Check(std::isinf(HalfToFloat(0x7C00)), "+inf");
  Check(std::isnan(HalfToFloat(0x7E00)), "nan");
}

static void TestQ80() {
  std::printf("[Q8_0 反量化]\n");
  // 一块：d = 1.0，qs = -16..15
  std::vector<BlockQ80> blocks(1);
  blocks[0].d = kHalfOne;
  for (int i = 0; i < 32; ++i) blocks[0].qs[i] = static_cast<int8_t>(i - 16);

  Tensor t = DequantizeFromQ80(blocks, {32});
  Check(t.shape == std::vector<int>({32}), "形状");
  bool ok = true;
  for (int i = 0; i < 32; ++i) ok = ok && std::fabs(t.data[i] - (i - 16)) < 1e-6;
  Check(ok, "d=1 时结果应等于 qs 本身");

  // d = 0.25
  blocks[0].d = kHalfQuarter;
  t = DequantizeFromQ80(blocks, {32});
  ok = true;
  for (int i = 0; i < 32; ++i) ok = ok && std::fabs(t.data[i] - 0.25 * (i - 16)) < 1e-6;
  Check(ok, "d=0.25 时整体缩放");

  // 两块 + 形状 [8, 8]
  std::vector<BlockQ80> two(2);
  for (auto& b : two) {
    b.d = kHalfOne;
    for (int i = 0; i < 32; ++i) b.qs[i] = static_cast<int8_t>(i);
  }
  // 注意：块现在是"按行切"的——形状 [2,32] 表示 2 行、每行 1 个块，正好 2 块。
  // 写成 [8,8] 的话是 8 行、每行 1 个块，需要 8 块（会给每行补 24 个零），对不上。
  Tensor t2 = DequantizeFromQ80(two, {2, 32});
  Check(t2.shape == std::vector<int>({2, 32}) && t2.size() == 64, "两块拼成 64 个元素");
  CheckNear(t2.data[32], 0.0, 1e-6, "第二块的第 0 个元素");
  CheckNear(t2.data[33], 1.0, 1e-6, "第二块的第 1 个元素");

  // 块数不对必须抛
  Check(Throws([&] { DequantizeFromQ80(two, {32}); }), "块数多了要抛异常");
  Check(Throws([&] { DequantizeFromQ80(blocks, {64}); }), "块数少了要抛异常");
}

static void TestQ40() {
  std::printf("[Q4_0 反量化]\n");
  // 关键：低半字节填前 16 个元素，高半字节填后 16 个（不是交错）
  std::vector<BlockQ40> blocks(1);
  blocks[0].d = kHalfOne;
  for (int j = 0; j < 16; ++j) {
    const uint8_t lo = static_cast<uint8_t>(j & 0x0F);        // 存 0..15
    const uint8_t hi = static_cast<uint8_t>((15 - j) & 0x0F);  // 存 15..0
    blocks[0].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
  }
  Tensor t = DequantizeFromQ40(blocks, {32});
  bool ok = true;
  for (int j = 0; j < 16; ++j) {
    ok = ok && std::fabs(t.data[j] - (j - 8)) < 1e-6;                 // 前 16 个来自低半字节
    ok = ok && std::fabs(t.data[j + 16] - ((15 - j) - 8)) < 1e-6;      // 后 16 个来自高半字节
  }
  Check(ok, "低/高半字节分别落到前/后 16 个元素");

  // 缩放：d = 0.5
  blocks[0].d = kHalfHalf;
  t = DequantizeFromQ40(blocks, {32});
  CheckNear(t.data[0], 0.5 * (0 - 8), 1e-6, "d 参与缩放");
}

static void TestQ41() {
  std::printf("[Q4_1 反量化]\n");
  std::vector<BlockQ41> blocks(1);
  blocks[0].d = kHalfOne;
  blocks[0].m = kHalfHalf;  // +0.5
  for (int j = 0; j < 16; ++j) {
    const uint8_t lo = static_cast<uint8_t>(j & 0x0F);
    const uint8_t hi = static_cast<uint8_t>((15 - j) & 0x0F);  // 15..0，不会溢出 4bit
    blocks[0].qs[j] = static_cast<uint8_t>(lo | (hi << 4));
  }
  Tensor t = DequantizeFromQ41(blocks, {32});
  bool ok = true;
  for (int j = 0; j < 16; ++j) {
    ok = ok && std::fabs(t.data[j] - (j + 0.5)) < 1e-6;
    ok = ok && std::fabs(t.data[j + 16] - ((15 - j) + 0.5)) < 1e-6;
  }
  Check(ok, "Q4_1 = d*nibble + m");
}

// ---------------------------------------------------------------------------
// K 系列：全部用手工构造的块 + 手算期望值，把每个位域都钉死
// ---------------------------------------------------------------------------

// 统一的 scales 布局（Q4_K / Q5_K 共用）：
//   scale0 = 1, min0 = 1（用来验证减 min）
//   其余 scale = 1 或 2，min = 0
//   q[8..11] = 0x02 → 子块 4..7 的 scale = 2（走 6bit 的高位拼接分支）
static void FillK4Scales(uint8_t scales[12]) {
  std::memset(scales, 0, 12);
  scales[0] = 1;  // 子块 0 的 scale = 1
  scales[1] = 1;  // 子块 1
  scales[2] = 1;  // 子块 2
  scales[3] = 1;  // 子块 3
  scales[4] = 1;  // 子块 0 的 min = 1（会减去 dmin*1）
  // scales[5..7] = 0 → 子块 1..3 的 min = 0
  scales[8] = 0x02;   // 子块 4 的 scale 低 4bit = 2
  scales[9] = 0x02;   // 子块 5
  scales[10] = 0x02;  // 子块 6
  scales[11] = 0x02;  // 子块 7
}

static void TestQ4K() {
  std::printf("[Q4_K 反量化]\n");
  BlockQ4K blk{};
  blk.d = kHalfOne;      // 1.0
  blk.dmin = kHalfHalf;  // 0.5
  FillK4Scales(blk.scales);
  std::memset(blk.qs, 0xFF, sizeof(blk.qs));  // 低/高半字节都是 15

  Tensor t = DequantizeFromQ4K({blk}, {256});
  Check(t.size() == 256, "一块 = 256 个元素");
  // 子块 0：scale=1, min=1 → 1*15 - 0.5*1 = 14.5
  CheckNear(t.data[0], 14.5, 1e-6, "子块 0 带 min 偏移");
  CheckNear(t.data[31], 14.5, 1e-6, "子块 0 的最后一个元素");
  // 子块 1：scale=1, min=0 → 15
  CheckNear(t.data[32], 15.0, 1e-6, "子块 1 换成高半字节且 min=0");
  CheckNear(t.data[127], 15.0, 1e-6, "子块 3 的最后一个元素");
  // 子块 4..7：scale 来自 6bit 的高位拼接 = 2 → 30
  CheckNear(t.data[128], 30.0, 1e-6, "子块 4 的 scale 走 6bit 高位分支");
  CheckNear(t.data[255], 30.0, 1e-6, "子块 7 的最后一个元素");

  // 半字节顺序：把低半字节和高半字节设成不同值，确认前 32 个用低半字节
  blk.qs[0] = 0x0A;  // 低 = 10, 高 = 0
  Tensor t2 = DequantizeFromQ4K({blk}, {256});
  CheckNear(t2.data[0], 10.0 - 0.5, 1e-6, "第 0 个元素取低半字节");
  CheckNear(t2.data[32], 0.0 - 0.0, 1e-6, "第 32 个元素取同一个字节的高半字节");
}

static void TestQ5K() {
  std::printf("[Q5_K 反量化]\n");
  BlockQ5K blk{};
  blk.d = kHalfOne;
  blk.dmin = kHalfHalf;
  FillK4Scales(blk.scales);
  std::memset(blk.qs, 0, sizeof(blk.qs));  // 低 4bit 全 0
  std::memset(blk.qh, 0, sizeof(blk.qh));
  blk.qh[0] = 0x01;  // 只有第 0 个元素的第 5 位是 1（u1 的 bit0）

  Tensor t = DequantizeFromQ5K({blk}, {256});
  // y[0] = d*scale*(0+16) - dmin*min = 1*1*16 - 0.5*1 = 15.5
  CheckNear(t.data[0], 15.5, 1e-6, "第 5 位为 1 的元素 +16");
  CheckNear(t.data[1], -0.5, 1e-6, "紧邻的元素只有 min 偏移");
  // 第二段 32 个元素用 u2(bit1)，qh[0] 的 bit1 是 0
  CheckNear(t.data[32], 0.0, 1e-6, "第二段用 u2 掩码，不该被 bit0 影响");
  // 第 4 组（g=128）用 u1 左移 4 位后的掩码，qh[0] 的 bit4 是 0
  CheckNear(t.data[128], 0.0, 1e-6, "第 4 组的掩码是 u1<<4");

  // 再把第 4 组的位打开，确认 u1 确实左移了 4 位
  blk.qh[0] = 0x10;
  Tensor t2 = DequantizeFromQ5K({blk}, {256});
  CheckNear(t2.data[0], -0.5, 1e-6, "bit4 不该影响第 0 个元素");
  CheckNear(t2.data[128], 2.0 * 16.0, 1e-6, "bit4 让第 4 组的首个元素 +16（scale=2）");
}

static void TestQ6K() {
  std::printf("[Q6_K 反量化]\n");
  BlockQ6K blk{};
  blk.d = kHalfOne;
  std::memset(blk.ql, 0, sizeof(blk.ql));
  std::memset(blk.qh, 0, sizeof(blk.qh));
  for (int i = 0; i < 16; ++i) blk.scales[i] = 1;

  Tensor t = DequantizeFromQ6K({blk}, {256});
  CheckNear(t.data[0], -32.0, 1e-6, "6bit 全 0 时减 32 得到 -32");
  CheckNear(t.data[255], -32.0, 1e-6, "最后一块也是 -32");

  // qh[0] 的低 2 位 = 3 → 第 0 个元素变成 0b110000 = 48 - 32 = 16
  blk.qh[0] = 0x03;
  Tensor t2 = DequantizeFromQ6K({blk}, {256});
  CheckNear(t2.data[0], 16.0, 1e-6, "qh 低 2 位拼到第 5、6 位");
  CheckNear(t2.data[1], -32.0, 1e-6, "相邻元素不受影响");
  CheckNear(t2.data[32], -32.0, 1e-6, "第 32 个元素用的是 qh 的 bit2-3");
  CheckNear(t2.data[64], -32.0, 1e-6, "第 64 个元素用的是 ql 的高半字节");
  CheckNear(t2.data[96], -32.0, 1e-6, "第 96 个元素");

  // qh 的 bit2-3 = 3 → 第 32 个元素变成 16
  blk.qh[0] = 0x0C;
  Tensor t3 = DequantizeFromQ6K({blk}, {256});
  CheckNear(t3.data[0], -32.0, 1e-6, "bit0-1 为 0");
  CheckNear(t3.data[32], 16.0, 1e-6, "bit2-3 拼给第 32 个元素");

  // ql 的低半字节 = 15 → 元素 = 15 - 32 = -17；同一个字节的高半字节是 0 → -32
  blk.qh[0] = 0;
  blk.ql[0] = 0x0F;
  Tensor t4 = DequantizeFromQ6K({blk}, {256});
  CheckNear(t4.data[0], -17.0, 1e-6, "ql 低半字节 15 → 15-32");
  CheckNear(t4.data[64], -32.0, 1e-6, "同一个字节的高半字节是 0 → -32");
  // 反过来：高半字节设为 15，低半字节为 0
  blk.ql[0] = 0xF0;
  Tensor t5 = DequantizeFromQ6K({blk}, {256});
  CheckNear(t5.data[0], -32.0, 1e-6, "低半字节 0 → -32");
  CheckNear(t5.data[64], -17.0, 1e-6, "高半字节 15 → -17（说明高半字节喂给第 64 个元素）");
}

static void TestQ2K() {
  std::printf("[Q2_K 反量化]\n");
  BlockQ2K blk{};
  blk.d = kHalfOne;      // 1.0
  blk.dmin = kHalfHalf;  // 0.5
  std::memset(blk.scales, 0, sizeof(blk.scales));
  blk.scales[0] = 0x13;  // scale=3, min=1 → 3*3 - 0.5 = 8.5
  blk.scales[1] = 0x23;  // scale=3, min=2 → 9 - 1 = 8
  std::memset(blk.qs, 0xFF, sizeof(blk.qs));  // 2bit 全 3

  Tensor t = DequantizeFromQ2K({blk}, {256});
  CheckNear(t.data[0], 8.5, 1e-6, "子块 0 = 3*3 - 0.5*1");
  CheckNear(t.data[15], 8.5, 1e-6, "子块 0 的最后一个元素");
  CheckNear(t.data[16], 8.0, 1e-6, "子块 1 = 3*3 - 0.5*2");
  CheckNear(t.data[31], 8.0, 1e-6, "子块 1 的最后一个元素");
  CheckNear(t.data[32], 0.0, 1e-6, "子块 2 的 scale/min 都是 0");
  CheckNear(t.data[255], 0.0, 1e-6, "最后一个元素");

  // 2bit 值的位序：把某个字节设成 0b11100100，确认 shift 0/2/4/6 依次取到 0,1,2,3
  std::memset(blk.scales, 0, sizeof(blk.scales));
  for (int i = 0; i < 16; ++i) blk.scales[i] = 0x10;  // scale=0? 不，低 4bit=0, min=1
  std::memset(blk.qs, 0, sizeof(blk.qs));
  std::memset(blk.scales, 0, sizeof(blk.scales));
  // 用全部 scale=3, min=0 让结果直接等于 2bit 值 * 3
  for (int i = 0; i < 16; ++i) blk.scales[i] = 0x03;
  blk.qs[0] = 0b11100100;  // shift 0 → 0, shift 2 → 1, shift 4 → 2, shift 6 → 3
  Tensor t2 = DequantizeFromQ2K({blk}, {256});
  CheckNear(t2.data[0], 0.0, 1e-6, "shift 0 取最低 2 位（值 0）");
  CheckNear(t2.data[32], 3.0, 1e-6, "shift 2 取 1 → 1*3");
  CheckNear(t2.data[64], 6.0, 1e-6, "shift 4 取 2 → 2*3");
  CheckNear(t2.data[96], 9.0, 1e-6, "shift 6 取 3 → 3*3");
  CheckNear(t2.data[16], 0.0, 1e-6, "q[l+16] 也在 shift 0 段（字节 16 是 0）");
}

static void TestQ3K() {
  std::printf("[Q3_K 反量化]\n");
  BlockQ3K blk{};
  blk.d = kHalfOne;
  // 16 个 6bit scale 全部 = 40（40-32 = 8）：
  //   低 4bit 放在 q[0..7] 的两个半字节里，高 2bit 放在 q[8..11]
  std::memset(blk.scales, 0, sizeof(blk.scales));
  for (int i = 0; i < 8; ++i) blk.scales[i] = 0x88;
  for (int i = 8; i < 12; ++i) blk.scales[i] = 0xAA;
  std::memset(blk.qs, 0xFF, sizeof(blk.qs));      // 2bit 全 3
  std::memset(blk.hmask, 0xFF, sizeof(blk.hmask));  // 最高位全 1 → 不减 4

  Tensor t = DequantizeFromQ3K({blk}, {256});
  CheckNear(t.data[0], 24.0, 1e-6, "scale 解包成 40 → (40-32)*3");
  CheckNear(t.data[255], 24.0, 1e-6, "末尾也是 24");

  // 把第 0 个元素的 hmask 位清掉 → 值再减 4 → (40-32)*(3-4) = -8
  blk.hmask[0] = 0xFE;
  Tensor t2 = DequantizeFromQ3K({blk}, {256});
  CheckNear(t2.data[0], -8.0, 1e-6, "hmask 位为 0 时 2bit 值减 4");
  CheckNear(t2.data[1], 24.0, 1e-6, "同字节的其他位不受影响（bit0 只作用于第 0 个元素）");
  CheckNear(t2.data[16], 24.0, 1e-6, "第 16 个元素用的是 hmask[16] 的 bit0");

  // 换个 6bit scale 值，确认高位拼接：scale=63 → 63-32=31
  for (int i = 0; i < 8; ++i) blk.scales[i] = 0xFF;  // 低 4bit = 15
  for (int i = 8; i < 12; ++i) blk.scales[i] = 0xFF;  // 高 2bit = 3
  std::memset(blk.hmask, 0xFF, sizeof(blk.hmask));
  Tensor t3 = DequantizeFromQ3K({blk}, {256});
  // 15 | (3<<4) = 63 → 63-32 = 31 → 31*3 = 93
  CheckNear(t3.data[0], 93.0, 1e-6, "6bit scale = 63 的拼接");
  CheckNear(t3.data[255], 93.0, 1e-6, "末尾同样是 93");
}

static void TestQ8K() {
  std::printf("[Q8_K 反量化]\n");
  BlockQ8K blk{};
  blk.d = 0.5f;  // 注意是 fp32
  for (int j = 0; j < QK_K; ++j) blk.qs[j] = static_cast<int8_t>(j - 128);
  Tensor t = DequantizeFromQ8K({blk}, {256});
  CheckNear(t.data[0], -64.0, 1e-6, "0.5 * (-128)");
  CheckNear(t.data[128], 0.0, 1e-6, "0.5 * 0");
  CheckNear(t.data[255], 63.5, 1e-6, "0.5 * 127");
}

static void TestKContract() {
  std::printf("[K 系列的契约检查]\n");
  BlockQ4K blk{};
  blk.d = kHalfOne;
  // 元素数不是 256 的倍数要抛（超级块不能被切开）
  Check(Throws([&] { DequantizeFromQ4K({blk}, {128}); }), "元素数不是 256 的倍数要抛异常");
  // 块数不对要抛
  Check(Throws([&] { DequantizeFromQ4K({blk, blk}, {256}); }), "块数多了要抛异常");
  Check(Throws([&] { DequantizeFromQ4K({}, {256}); }), "块数少了要抛异常");
  // 两块拼起来正常
  Tensor t = DequantizeFromQ4K({blk, blk}, {2, 256});
  Check(t.size() == 512, "两块 = 512 个元素");
}

// ---------------------------------------------------------------------------
// 量化方向（本轮新增）：F32 -> Q8_0/Q4_0 往返、块级 Linear、误差对比
// ---------------------------------------------------------------------------
static void TestQuantizeRoundTrip() {
  std::printf("[QuantizeToQ80 / QuantizeToQ40 往返]\n");

  // 造一张 [2,32] 的张量（2 行，每行 32 个元素 = 1 个块）
  Tensor src({2, 32}, 0.0f);
  float max_abs = 0.0f;
  for (int i = 0; i < 64; ++i) {
    src.data[i] = std::sin(static_cast<float>(i) * 0.3f) * 5.0f;
    max_abs = std::max(max_abs, std::fabs(src.data[i]));
  }

  std::vector<BlockQ80> q80 = QuantizeToQ80(src);
  Check(q80.size() == 2, "Q8_0 块数 = 行数 × 每行块数");
  Tensor back80 = DequantizeFromQ80(q80, src.shape);
  double err80 = 0.0;
  for (size_t i = 0; i < src.size(); ++i) {
    err80 = std::max(err80, std::fabs(static_cast<double>(back80.data[i]) - src.data[i]));
  }
  // int8 有 7 位有效精度，相对误差应该远小于 1%
  Check(err80 / max_abs < 0.01, "Q8_0 往返相对误差 < 1%");

  std::vector<BlockQ40> q40 = QuantizeToQ40(src);
  Check(q40.size() == 2, "Q4_0 块数");
  Tensor back40 = DequantizeFromQ40(q40, src.shape);
  double err40 = 0.0;
  for (size_t i = 0; i < src.size(); ++i) {
    err40 = std::max(err40, std::fabs(static_cast<double>(back40.data[i]) - src.data[i]));
  }
  // 4bit 只有 16 档，相对误差 ~1/15 量级
  Check(err40 / max_abs < 0.15, "Q4_0 往返相对误差 < 15%");

  // 全零张量不能让 d 变成 inf/nan
  Tensor zeros({32}, 0.0f);
  Tensor z80 = DequantizeFromQ80(QuantizeToQ80(zeros), zeros.shape);
  bool all_zero = true;
  for (float v : z80.data) {
    if (v != 0.0f) all_zero = false;
  }
  Check(all_zero, "全零张量往返仍是 0");
}

static void TestLinearQuantized() {
  std::printf("[LinearQ80 / LinearQ40 / 误差对比]\n");

  Tensor w({4, 64}, 0.0f);
  Tensor x({64}, 0.0f);
  for (int i = 0; i < 4 * 64; ++i) w.data[i] = std::sin(static_cast<float>(i) * 0.11f) * 0.5f;
  for (int i = 0; i < 64; ++i) x.data[i] = std::cos(static_cast<float>(i) * 0.07f);

  const Tensor y_f32 = Linear(x, w);
  double scale = 0.0;
  for (float v : y_f32.data) scale = std::max(scale, std::fabs(static_cast<double>(v)));

  std::vector<BlockQ80> q80 = QuantizeToQ80(w);
  Tensor y_q80 = LinearQ80(x, q80, w.shape);
  Check(y_q80.shape == y_f32.shape, "LinearQ80 形状与 F32 一致");
  double err80 = 0.0;
  for (size_t i = 0; i < y_f32.size(); ++i) {
    err80 = std::max(err80, std::fabs(static_cast<double>(y_q80.data[i]) - y_f32.data[i]));
  }
  Check(scale > 0.0 && err80 / scale < 0.02, "LinearQ80 相对误差 < 2%");

  std::vector<BlockQ40> q40 = QuantizeToQ40(w);
  Tensor y_q40 = LinearQ40(x, q40, w.shape);
  Check(y_q40.shape == y_f32.shape, "LinearQ40 形状一致");
  double err40 = 0.0;
  for (size_t i = 0; i < y_f32.size(); ++i) {
    err40 = std::max(err40, std::fabs(static_cast<double>(y_q40.data[i]) - y_f32.data[i]));
  }
  Check(scale > 0.0 && err40 / scale < 0.2, "LinearQ40 相对误差 < 20%");

  // 批量输入：[3, 64] -> [3, 4]
  Tensor xb({3, 64}, 0.0f);
  for (int i = 0; i < 3 * 64; ++i) xb.data[i] = std::sin(static_cast<float>(i) * 0.05f);
  Tensor yb = LinearQ80(xb, q80, w.shape);
  Check(yb.shape == std::vector<int>({3, 4}), "LinearQ80 支持批量输入");

  // 误差辅助函数（matmul 版本要二维输入，Linear 版本要一维）
  Tensor w2({8, 32}, 0.0f);
  for (int i = 0; i < 8 * 32; ++i) w2.data[i] = std::cos(static_cast<float>(i) * 0.17f);
  Tensor batch_in({32, 4}, 0.0f);
  Tensor vec_in({32}, 0.0f);
  for (int i = 0; i < 32 * 4; ++i) batch_in.data[i] = std::sin(static_cast<float>(i) * 0.09f);
  for (int i = 0; i < 32; ++i) vec_in.data[i] = std::cos(static_cast<float>(i) * 0.13f);
  Check(CompareMatmulError(w2, batch_in) >= 0.0f, "CompareMatmulError 可调用");
  Check(CompareQ40Error(w2, vec_in) >= 0.0f, "CompareQ40Error 可调用");
}

static void TestConversions() {
  std::printf("[ToTensor / ToQuantizedTensor / AssertShape]\n");
  // F32 直通
  QuantizedTensor q;
  q.type = QuantType::kF32;
  q.shape = {2, 3};
  q.f32_data = {1, 2, 3, 4, 5, 6};
  Tensor t = ToTensor(q);
  Check(t.shape == std::vector<int>({2, 3}) && t.size() == 6, "F32 → Tensor 形状");
  CheckNear(t.data[5], 6.0, 0.0, "F32 → Tensor 内容");

  // 长度不符要抛
  q.f32_data.pop_back();
  Check(Throws([&] { ToTensor(q); }), "F32 数据长度不符要抛异常");

  // Tensor → QuantizedTensor → Tensor 往返
  Tensor src({2, 2}, 0.0f);
  src.data = {1.5f, -2.5f, 0.0f, 3.25f};
  QuantizedTensor round = ToQuantizedTensor(src);
  Check(round.type == QuantType::kF32, "往返后类型是 F32");
  Check(round.shape == src.shape, "往返后形状不变");
  Tensor back = ToTensor(round);
  bool same = back.size() == src.size();
  for (size_t i = 0; same && i < src.size(); ++i) same = back.data[i] == src.data[i];
  Check(same, "往返后数值一致");

  // AssertShape
  Check(!Throws([&] { round.AssertShape({2, 2}, "wq"); }), "形状一致不抛");
  Check(Throws([&] { round.AssertShape({3, 2}, "wq"); }), "形状不一致要抛");
  Check(round.empty() == false, "有数据时 empty() 为 false");
  Check(QuantizedTensor().empty() == true, "空对象 empty() 为 true");
  Check(round.numel() == 4, "numel 按形状算");
}

int main() {
  TestHalfToFloat();
  std::printf("\n");
  TestQ80();
  std::printf("\n");
  TestQ40();
  std::printf("\n");
  TestQ41();
  std::printf("\n");
  TestQ2K();
  std::printf("\n");
  TestQ3K();
  std::printf("\n");
  TestQ4K();
  std::printf("\n");
  TestQ5K();
  std::printf("\n");
  TestQ6K();
  std::printf("\n");
  TestQ8K();
  std::printf("\n");
  TestKContract();
  std::printf("\n");
  TestQuantizeRoundTrip();
  std::printf("\n");
  TestLinearQuantized();
  std::printf("\n");
  TestConversions();
  std::printf("\n通过 %d 项，失败 %d 项\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}
