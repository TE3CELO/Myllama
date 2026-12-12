// GGUF 解析层验证程序（独立编译，不参与 CMake 构建）
//   g++ -std=c++17 -O2 -Iinclude tests\gguf_test.cpp src\gguf.cc -o gguf_test.exe
//   .\gguf_test.exe <输出目录>
// 会按 GGUF v3 规范现场生成一批 .gguf 文件，再逐个校验解析结果。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "gguf.h"

// 兼容层：修复前 gguf.h 里这几个函数声明的是 (const GgufReader&) 版本，
// 而 gguf.cc 里实现的是 (const std::string& path) 版本，两边对不上。
// 这里显式声明"实现版本"，让测试在修复前后都能编过（修复后与头文件声明相同，重复声明合法）。
namespace llama {
bool GgufGetMetadataInt(const std::string& path, const std::string& key, int64_t& out);
bool GgufGetMetadataFloat(const std::string& path, const std::string& key, double& out);
bool GgufGetMetadataString(const std::string& path, const std::string& key, std::string& out);
bool GgufGetMetadataStringArray(const std::string& path, const std::string& key,
                                std::vector<std::string>& out);
bool GgufGetMetadataIntArray(const std::string& path, const std::string& key,
                             std::vector<int64_t>& out);
}  // namespace llama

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

static void CheckEq(long long got, long long expect, const std::string& what) {
  if (got == expect) {
    ++g_pass;
  } else {
    ++g_fail;
    std::printf("  [FAIL] %s: got %lld expect %lld\n", what.c_str(), got, expect);
  }
}

// ---------------------------------------------------------------------------
// 按 GGUF v3 规范写文件的小工具
// ---------------------------------------------------------------------------
namespace {

void PutU32(std::string& s, uint32_t v) {
  s.append(reinterpret_cast<const char*>(&v), 4);
}
void PutU64(std::string& s, uint64_t v) {
  s.append(reinterpret_cast<const char*>(&v), 8);
}
void PutF32(std::string& s, float v) {
  s.append(reinterpret_cast<const char*>(&v), 4);
}
void PutStr(std::string& s, const std::string& v) {
  PutU64(s, v.size());
  s.append(v);
}
constexpr uint32_t kMetaU32 = 4;
constexpr uint32_t kMetaI32 = 5;
constexpr uint32_t kMetaF32 = 6;
constexpr uint32_t kMetaStr = 8;
constexpr uint32_t kMetaArray = 9;
constexpr uint32_t kMetaU64 = 10;

struct TensorDef {
  std::string name;
  std::vector<uint64_t> dims;
  uint32_t type;
  std::string data;
};

class GgufFile {
 public:
  explicit GgufFile(uint32_t version = 3) : version_(version) {}
  GgufFile& Version(uint32_t v) {
    version_ = v;
    return *this;
  }
  GgufFile& Alignment(uint64_t a) {
    alignment_ = a;
    return *this;
  }

  void Add(const std::string& key, uint32_t v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaU32);
    PutU32(meta_, v);
    ++n_meta_;
  }
  void Add(const std::string& key, uint64_t v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaU64);
    PutU64(meta_, v);
    ++n_meta_;
  }
  void Add(const std::string& key, float v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaF32);
    PutF32(meta_, v);
    ++n_meta_;
  }
  void Add(const std::string& key, const std::string& v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaStr);
    PutStr(meta_, v);
    ++n_meta_;
  }
  void AddStrArray(const std::string& key, const std::vector<std::string>& v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaArray);
    PutU32(meta_, kMetaStr);
    PutU64(meta_, v.size());
    for (const auto& s : v) PutStr(meta_, s);
    ++n_meta_;
  }
  void AddI32Array(const std::string& key, const std::vector<int32_t>& v) {
    const std::string k(key);
    PutStr(meta_, k);
    PutU32(meta_, kMetaArray);
    PutU32(meta_, kMetaI32);
    PutU64(meta_, v.size());
    for (int32_t x : v) PutU32(meta_, static_cast<uint32_t>(x));
    ++n_meta_;
  }

  // 加一个张量；data_bytes 是原始权重字节（测试里用递增纹理填充）
  void AddTensor(const std::string& name, std::vector<uint64_t> dims, uint32_t type,
                 size_t data_bytes, uint8_t seed = 0) {
    TensorDef t;
    t.name = name;
    t.dims = dims;
    t.type = type;
    t.data.resize(data_bytes);
    for (size_t i = 0; i < data_bytes; ++i) {
      t.data[i] = static_cast<char>((i * 31 + seed) & 0xFF);
    }
    tensors_.push_back(t);
  }

  std::string Serialize(bool corrupt_magic = false) const {
    std::string out;
    out.append(corrupt_magic ? "GGUX" : "GGUF", 4);
    PutU32(out, version_);
    PutU64(out, tensors_.size());
    PutU64(out, n_meta_);
    out += meta_;

    uint64_t offset = 0;
    for (const auto& t : tensors_) {
      PutStr(out, t.name);
      PutU32(out, static_cast<uint32_t>(t.dims.size()));
      for (uint64_t d : t.dims) PutU64(out, d);
      PutU32(out, t.type);
      PutU64(out, offset);
      offset = AlignUp(offset + t.data.size());
    }
    // tensor_data 起始位置要对齐
    while (out.size() % alignment_ != 0) out.push_back('\0');
    for (size_t i = 0; i < tensors_.size(); ++i) {
      out += tensors_[i].data;
      if (i + 1 < tensors_.size()) {
        while (out.size() % alignment_ != 0) out.push_back('\0');
      }
    }
    return out;
  }

  bool Save(const std::string& path, size_t truncate_by = 0, bool corrupt_magic = false) const {
    std::string bytes = Serialize(corrupt_magic);
    if (truncate_by > 0) {
      if (truncate_by >= bytes.size()) return false;
      bytes.resize(bytes.size() - truncate_by);
    }
    std::ofstream f(path, std::ios::binary);
    if (!f.is_open()) return false;
    f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return f.good();
  }

  uint64_t AlignUp(uint64_t v) const {
    return (v + alignment_ - 1) / alignment_ * alignment_;
  }

 private:
  uint32_t version_;
  uint64_t alignment_ = 32;
  std::string meta_;
  uint64_t n_meta_ = 0;
  std::vector<TensorDef> tensors_;
};

// 一个"像真模型"的元数据集合：qwen2 架构 + 分词器数组 + 对齐方式
void AddModelMetadata(GgufFile& f, bool with_alignment = true) {
  f.Add("general.architecture", std::string("qwen2"));
  f.Add("general.name", std::string("gguf-test"));
  if (with_alignment) f.Add("general.alignment", static_cast<uint32_t>(32));
  f.Add("general.quantization_version", static_cast<uint32_t>(2));
  f.Add("qwen2.block_count", static_cast<uint32_t>(2));
  f.Add("qwen2.embedding_length", static_cast<uint32_t>(64));
  f.Add("qwen2.feed_forward_length", static_cast<uint32_t>(128));
  f.Add("qwen2.attention.head_count", static_cast<uint32_t>(4));
  f.Add("qwen2.attention.head_count_kv", static_cast<uint32_t>(2));
  f.Add("qwen2.context_length", static_cast<uint32_t>(32768));
  f.Add("qwen2.rope.freq_base", 1000000.0f);
  f.Add("qwen2.attention.layer_norm_rms_epsilon", 1e-6f);
  f.AddStrArray("tokenizer.ggml.tokens", {"<pad>", "hello", "world", "你", "好"});
  f.AddI32Array("tokenizer.ggml.token_type", {1, 1, 1, 1, 3});
  f.AddStrArray("tokenizer.ggml.merges", {"h e", "l l", "he llo"});
  f.Add("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(1));
  f.Add("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(3));
  f.Add("tokenizer.chat_template", std::string("<|im_start|>{{ role }}<|im_end|>"));
}

// 把文件读成字符串，用来做"原始字节一致"比对
std::string ReadAll(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  return s;
}

}  // namespace

// ---------------------------------------------------------------------------
// 正例
// ---------------------------------------------------------------------------
static void TestValidF32(const std::string& dir) {
  std::printf("[正例] v3 + 纯 F32，两个张量\n");
  GgufFile f;
  AddModelMetadata(f);
  f.AddTensor("token_embd.weight", {4, 8}, GGML_TYPE_F32, 4 * 8 * 4);
  f.AddTensor("output_norm.weight", {8}, GGML_TYPE_F32, 8 * 4);
  const std::string path = dir + "\\ok_f32.gguf";
  Check(f.Save(path), "生成文件");

  GgufReader r;
  const bool ok = r.Load(path);
  Check(ok, "Load 成功（失败原因: " + r.load_error + ")");
  if (!ok) return;

  CheckEq(static_cast<long long>(r.version), 3, "版本号");
  CheckEq(static_cast<long long>(r.n_tensors), 2, "header 里的张量数");
  CheckEq(static_cast<long long>(r.n_metadata), 18, "header 里的元数据数");
  CheckEq(static_cast<long long>(r.tensors.size()), 2, "tensors.size()（旧 bug: 这里会是 4）");
  CheckEq(static_cast<long long>(r.metadata.size()), 18, "metadata.size()（旧 bug: 这里会是 36）");
  if (r.tensors.size() == 2) {
    Check(r.tensors[0].name == "token_embd.weight", "第 1 个张量名");
    Check(r.tensors[0].shape == std::vector<uint64_t>({4, 8}), "第 1 个张量形状（旧 bug: n_dims 读错）");
    Check(r.tensors[1].name == "output_norm.weight", "第 2 个张量名");
  }
  // 元数据按顺序、非空
  if (r.metadata.size() == 18) {
    Check(r.metadata[0].key == "general.architecture", "第 1 条元数据的键");
    Check(r.metadata[0].value_str == "qwen2", "字符串元数据的值");
    Check(r.metadata[2].key == "general.alignment", "第 3 条元数据的键");
    Check(r.metadata[2].value_str == "32", "uint32 元数据要变成字符串 \"32\"（旧 bug: 这里是空串）");
    Check(r.metadata[7].value_str == "4", "head_count 的值");
  }
  Check(r.data_offset % 32 == 0, "data_offset 对齐到 32");
  const std::string raw = ReadAll(path);
  CheckEq(static_cast<long long>(r.data_offset) + 4 * 8 * 4 + 8 * 4,
          static_cast<long long>(raw.size()), "data_offset + 张量数据长度 == 文件大小");

  // 张量原始数据能原样读出来
  if (r.tensors.size() == 2) {
    uint64_t size = 0;
    Check(GgufTensorDataSize(r.tensors[0], size), "计算第 1 个张量大小");
    CheckEq(static_cast<long long>(size), 4 * 8 * 4, "第 1 个张量大小 = 128");
    std::vector<uint8_t> data = ReadGgufTensorRaw(path, r.tensors[0], r.data_offset);
    CheckEq(static_cast<long long>(data.size()), 128, "读出的第 1 个张量字节数");
    bool same = true;
    for (size_t i = 0; i < data.size(); ++i) {
      if (data[i] != static_cast<uint8_t>((i * 31) & 0xFF)) same = false;
    }
    Check(same, "第 1 个张量内容与写入一致");
  }

  // ---- 元数据查询接口 ----
  int64_t i64 = 0;
  Check(GgufGetMetadataInt(path, "qwen2.block_count", i64), "GgufGetMetadataInt 能查到（旧 bug: 必失败）");
  CheckEq(i64, 2, "qwen2.block_count 的值");
  Check(!GgufGetMetadataInt(path, "qwen2.not_exist", i64), "查不存在的键返回 false");

  double f64 = 0;
  Check(GgufGetMetadataFloat(path, "qwen2.rope.freq_base", f64), "GgufGetMetadataFloat 能查到");
  Check(std::fabs(f64 - 1000000.0) < 1.0, "rope.freq_base 的值");
  Check(GgufGetMetadataFloat(path, "qwen2.attention.layer_norm_rms_epsilon", f64) &&
            std::fabs(f64 - 1e-6) < 1e-12,
        "rms_eps 的值");

  std::string s;
  Check(GgufGetMetadataString(path, "general.architecture", s) && s == "qwen2", "字符串查询");
  Check(!GgufGetMetadataString(path, "qwen2.block_count", s), "对非字符串类型查询返回 false");

  std::vector<std::string> tokens;
  Check(GgufGetMetadataStringArray(path, "tokenizer.ggml.tokens", tokens), "字符串数组查询");
  CheckEq(static_cast<long long>(tokens.size()), 5, "词表大小");
  Check(!tokens.empty() && tokens[1] == "hello", "词表内容");
  Check(!tokens.empty() && tokens[3] == "你", "词表里的 UTF-8 token");

  std::vector<int64_t> types;
  Check(GgufGetMetadataIntArray(path, "tokenizer.ggml.token_type", types), "int32 数组查询");
  CheckEq(static_cast<long long>(types.size()), 5, "token_type 长度");
  Check(types.size() == 5 && types[4] == 3, "token_type 内容（第 5 个是 control）");
}

static void TestQuantized(const std::string& dir) {
  std::printf("[正例] v3 + 量化张量（Q4_0 / Q6_K / F16）\n");
  GgufFile f;
  AddModelMetadata(f);
  // Q4_0: 块大小 32 元素 / 18 字节；64 元素 = 2 块 = 36 字节
  f.AddTensor("blk.0.attn_q.weight", {64}, GGML_TYPE_Q4_0, 36, 1);
  // Q6_K: 块大小 256 / 210 字节；256 元素 = 1 块
  f.AddTensor("blk.0.ffn_down.weight", {256}, GGML_TYPE_Q6_K, 210, 2);
  // F16: 2 字节/元素
  f.AddTensor("blk.0.ffn_norm.weight", {10}, GGML_TYPE_F16, 20, 3);
  const std::string path = dir + "\\ok_quant.gguf";
  Check(f.Save(path), "生成文件");

  GgufReader r;
  const bool ok = r.Load(path);
  Check(ok, "量化文件 Load 成功（失败原因: " + r.load_error + "）——旧代码会在这里失败");
  if (!ok) return;
  CheckEq(static_cast<long long>(r.tensors.size()), 3, "量化文件的张量数");

  if (r.tensors.size() == 3) {
    uint64_t size = 0;
    Check(GgufTensorDataSize(r.tensors[0], size) && size == 36, "Q4_0 张量大小 = 2 块 × 18 = 36");
    Check(GgufTensorDataSize(r.tensors[1], size) && size == 210, "Q6_K 张量大小 = 210");
    Check(GgufTensorDataSize(r.tensors[2], size) && size == 20, "F16 张量大小 = 20");
    Check(r.tensors[0].type == GGML_TYPE_Q4_0, "类型字节 2 解析成 Q4_0（旧 bug: 枚举编号错位）");
    Check(r.tensors[1].type == GGML_TYPE_Q6_K, "类型字节 14 解析成 Q6_K");
    Check(std::string(GgmlTypeName(r.tensors[1].type)) == "q6_k", "Q6_K 的名字");
    Check(ReadGgufTensorRaw(path, r.tensors[0], r.data_offset).size() == 36, "Q4_0 原始字节读取");
    Check(ReadGgufTensorRaw(path, r.tensors[1], r.data_offset).size() == 210, "Q6_K 原始字节读取");
    Check(ReadGgufTensorRaw(path, r.tensors[2], r.data_offset).size() == 20, "F16 原始字节读取");
    Check(r.tensors[0].offset == 0, "第 1 个张量偏移为 0");
    Check(r.tensors[1].offset % 32 == 0, "后续张量偏移按 32 对齐");
  }
}

static void TestAlignment(const std::string& dir) {
  std::printf("[正例] general.alignment = 64，以及规范允许的 24（非 2 的幂）\n");
  for (uint64_t alignment : {uint64_t{64}, uint64_t{24}}) {
    GgufFile f;
    AddModelMetadata(f, /*with_alignment=*/false);
    f.Add("general.alignment", static_cast<uint32_t>(alignment));
    f.Alignment(alignment);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    const std::string path = dir + "\\align_" + std::to_string(alignment) + ".gguf";
    Check(f.Save(path), "生成文件");

    GgufReader r;
    const bool ok = r.Load(path);
    Check(ok, "alignment=" + std::to_string(alignment) + " 能加载（失败原因: " + r.load_error + "）");
    if (ok) {
      CheckEq(static_cast<long long>(r.data_offset % alignment), 0,
              "data_offset 对齐到 " + std::to_string(alignment));
    }
  }
}

static void TestNoAlignmentKey(const std::string& dir) {
  std::printf("[正例] 没有 general.alignment 时按规范默认 32\n");
  GgufFile f;
  f.Add("general.architecture", std::string("qwen2"));
  f.Add("qwen2.block_count", static_cast<uint32_t>(1));
  f.AddTensor("w", {8}, GGML_TYPE_F32, 32);
  const std::string path = dir + "\\no_align.gguf";
  Check(f.Save(path), "生成文件");
  GgufReader r;
  const bool ok = r.Load(path);
  Check(ok, "能加载（失败原因: " + r.load_error + "）");
  if (ok) CheckEq(static_cast<long long>(r.data_offset % 32), 0, "默认按 32 对齐");
}

// ---------------------------------------------------------------------------
// 反例：坏文件必须被拒绝，且要给得出原因
// ---------------------------------------------------------------------------
static void ExpectReject(const std::string& dir, const std::string& name, const GgufFile& f,
                         const std::string& hint, size_t truncate_by = 0,
                         bool corrupt_magic = false) {
  const std::string path = dir + "\\" + name + ".gguf";
  if (!f.Save(path, truncate_by, corrupt_magic)) {
    Check(false, name + " 生成文件");
    return;
  }
  GgufReader r;
  const bool ok = r.Load(path);
  Check(!ok, name + " 应当被拒绝");
  Check(!r.load_error.empty(), name + " 应给出错误原因");
  // 光"被拒绝"不够：还要确认拒绝的原因就是这个用例想测的缺陷，
  // 否则随便一个早期检查失败都会让测试假通过。
  Check(r.load_error.find(hint) != std::string::npos,
        name + " 的拒绝原因应包含「" + hint + "」，实际是: " + r.load_error);
  std::printf("    %-20s -> %s\n", name.c_str(), r.load_error.c_str());
}

static void TestRejects(const std::string& dir) {
  std::printf("[反例] 坏文件必须拒绝（并且拒绝原因要对得上）\n");

  {  // 版本 1：v1 的计数字段是 uint32，本读取器不支持
    GgufFile f(1);
    AddModelMetadata(f);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "bad_version_v1", f, "GGUF 版本");
  }
  {  // 版本 99：未来版本
    GgufFile f(99);
    AddModelMetadata(f);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "bad_version_99", f, "GGUF 版本");
  }
  {  // magic 不对
    GgufFile f;
    AddModelMetadata(f);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "bad_magic", f, "文件格式", 0, true);
  }
  {  // 重复的元数据键
    GgufFile f;
    AddModelMetadata(f);
    f.Add("general.architecture", std::string("llama"));  // 与前面重复
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "dup_meta_key", f, "重复的元数据键");
  }
  {  // 重复的张量名（旧 bug: n_tensors>=2 时每个文件都会误报这个）
    GgufFile f;
    AddModelMetadata(f);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "dup_tensor_name", f, "重复的张量名称");
  }
  {  // 张量数据被截断：文件比声明的总长度短
    GgufFile f;
    AddModelMetadata(f);
    f.AddTensor("w", {64}, GGML_TYPE_F32, 64 * 4);
    ExpectReject(dir, "truncated_data", f, "超出文件大小", 40);
  }
  {  // alignment 不是 8 的倍数
    GgufFile f;
    AddModelMetadata(f, /*with_alignment=*/false);
    f.Add("general.alignment", static_cast<uint32_t>(7));
    f.Alignment(7);
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "bad_alignment", f, "对齐");
  }
  {  // alignment 为 0
    GgufFile f;
    AddModelMetadata(f, /*with_alignment=*/false);
    f.Add("general.alignment", static_cast<uint32_t>(0));
    f.AddTensor("w", {4}, GGML_TYPE_F32, 16);
    ExpectReject(dir, "zero_alignment", f, "对齐");
  }
  {  // 量化块不能整除：Q4_0 要求最内层维度是 32 的倍数
    GgufFile f;
    AddModelMetadata(f);
    f.AddTensor("w", {48}, GGML_TYPE_Q4_0, 48 / 32 * 18);
    ExpectReject(dir, "quant_not_divisible", f, "无法计算张量数据大小");
  }
}

int main(int argc, char** argv) {
  const std::string dir = (argc > 1) ? argv[1] : ".";
  std::printf("输出目录: %s\n\n", dir.c_str());
  // 自己把输出目录建出来，免得因为路径不存在而出现"生成文件失败"这种假失败
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) {
    std::printf("无法创建输出目录 %s: %s\n", dir.c_str(), ec.message().c_str());
    return 2;
  }
  TestValidF32(dir);
  std::printf("\n");
  TestQuantized(dir);
  std::printf("\n");
  TestAlignment(dir);
  std::printf("\n");
  TestNoAlignmentKey(dir);
  std::printf("\n");
  TestRejects(dir);
  std::printf("\n通过 %d 项，失败 %d 项\n", g_pass, g_fail);
  return g_fail == 0 ? 0 : 1;
}



