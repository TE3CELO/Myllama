// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

// mini-llama 命令行入口。
//   mini-llama inspect-gguf <file.gguf>
//   mini-llama generate --model <file.gguf> --prompt "..." [--n-predict 3] [--seed 42]
//   mini-llama run <dir|file> [-n 10] [--seed 42]
//   mini-llama bench <dir|file> [-p "prompt"] [-n 64] [--verbose]
//   mini-llama make-dummy <file.gguf>     （生成一个极简 GGUF，用来做自测）

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#ifdef _WIN32
// NOMINMAX：windows.h 默认会定义 min/max 宏，会和 std::min/std::max 打架。
// WIN32_LEAN_AND_MEAN：只拉真正用到的部分，缩短编译时间。
// 注意 MinGW 的 libstdc++ 自己已经定义了 NOMINMAX，所以要先判断再定义。
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "debug.h"
#include "forward.h"
#include "gguf.h"
#include "gguf_loader.h"
#include "gguf_tokenizer.h"
#include "model.h"
#include "prompt_builder.h"
#include "sampler.h"
#include "thread_pool.h"
#include "tokenizer.h"

using namespace llama;
namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;

namespace {

double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct Options {
  std::map<std::string, std::string> values;
  std::vector<std::string> positional;

  bool Has(const std::string& k) const { return values.count(k) != 0; }
  std::string Get(const std::string& k, const std::string& def = "") const {
    auto it = values.find(k);
    return it == values.end() ? def : it->second;
  }
  int GetInt(const std::string& k, int def) const {
    auto it = values.find(k);
    if (it == values.end()) return def;
    try {
      return std::stoi(it->second);
    } catch (...) {
      return def;
    }
  }
  float GetFloat(const std::string& k, float def) const {
    auto it = values.find(k);
    if (it == values.end()) return def;
    try {
      return std::stof(it->second);
    } catch (...) {
      return def;
    }
  }
};

Options ParseOptions(int argc, char** argv, int start) {
  Options o;
  // 既支持 --n-predict 也支持 -n：之前只认 "--"，导致教程里的 -n 被当成位置参数、
  // 静默回落到默认值 16，看起来就像"模型说到一半不说了"。
  auto is_option = [](const std::string& s) {
    if (s.size() < 2 || s[0] != '-') return false;
    // 排除 "-1" 这种负数值
    const unsigned char c1 = static_cast<unsigned char>(s[1]);
    if (std::isdigit(c1) != 0) return false;
    return true;
  };
  for (int i = start; i < argc; ++i) {
    const std::string a = argv[i];
    if (is_option(a)) {
      const size_t skip = (a[1] == '-') ? 2 : 1;
      const std::string key = a.substr(skip);
      if (i + 1 < argc && !is_option(argv[i + 1])) {
        o.values[key] = argv[++i];
      } else {
        o.values[key] = "1";  // 布尔开关
      }
    } else {
      o.positional.push_back(a);
    }
  }
  return o;
}

void PrintUsage() {
  std::printf(
      "用法:\n"
      "  mini-llama inspect-gguf <file.gguf>\n"
      "  mini-llama generate --model <file.gguf> --prompt \"...\" [--n-predict 3] [--seed 42]\n"
      "                      [--temp 0.0] [--top-k 40] [--top-p 0.95] [--ctx 512] [--threads 0]\n"
      "                      [--dump-logits <dir>]   逐 token 落盘 logits，供 Python 对拍\n"
      "  mini-llama run <目录或文件> [-n 16] [--seed 42] [--temp 0.7] [--ctx 512] [--threads 0]\n"
      "  mini-llama bench <目录或文件> [-p \"prompt\"] [-n 64] [--ctx 512] [--seed 42]\n"
      "                     [--threads 0] [--verbose]\n"
      "  mini-llama make-dummy <file.gguf>\n"
      "\n"
      "  --threads 0 表示自动（用硬件并发数）\n");
}

// 目录 -> 找里面第一个 .gguf
bool ResolveModelPath(const std::string& arg, std::string* out, std::string* error) {
  std::error_code ec;
  if (fs::is_directory(arg, ec)) {
    for (const auto& entry : fs::directory_iterator(arg, ec)) {
      if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
        *out = entry.path().string();
        return true;
      }
    }
    *error = "目录里没有 .gguf 文件: " + arg;
    return false;
  }
  if (fs::exists(arg, ec)) {
    *out = arg;
    return true;
  }
  *error = "路径不存在: " + arg;
  return false;
}

std::string JoinInts(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) s += ", ";
    s += std::to_string(v[i]);
  }
  s += "]";
  return s;
}

// ---------------------------------------------------------------------------
// make-dummy：手工捏一个合法的最小 GGUF（1 个 F32 张量）
// ---------------------------------------------------------------------------
void CreateDummyGguf(const std::string& path) {
  std::ofstream f(path, std::ios::binary);
  f.write("GGUF", 4);
  uint32_t version = 3;
  f.write(reinterpret_cast<char*>(&version), 4);
  uint64_t n_tensors = 1;
  f.write(reinterpret_cast<char*>(&n_tensors), 8);
  uint64_t n_metadata = 2;
  f.write(reinterpret_cast<char*>(&n_metadata), 8);

  // KV 1: key="test.key", type=Uint32(4), value=123
  uint64_t key_len1 = 8;
  f.write(reinterpret_cast<char*>(&key_len1), 8);
  f.write("test.key", 8);
  uint32_t type1 = 4;
  f.write(reinterpret_cast<char*>(&type1), 4);
  uint32_t value1 = 123;
  f.write(reinterpret_cast<char*>(&value1), 4);

  // KV 2: key="test.arch", type=String(8), value="test_model"
  uint64_t key_len2 = 9;
  f.write(reinterpret_cast<char*>(&key_len2), 8);
  f.write("test.arch", 9);
  uint32_t type2 = 8;
  f.write(reinterpret_cast<char*>(&type2), 4);
  uint64_t val_len2 = 10;
  f.write(reinterpret_cast<char*>(&val_len2), 8);
  f.write("test_model", 10);

  // 张量：dummy_weight，2x2，F32
  uint64_t t_name_len = 12;
  f.write(reinterpret_cast<char*>(&t_name_len), 8);
  f.write("dummy_weight", 12);
  uint32_t n_dims = 2;
  f.write(reinterpret_cast<char*>(&n_dims), 4);
  uint64_t dim0 = 2, dim1 = 2;
  f.write(reinterpret_cast<char*>(&dim0), 8);
  f.write(reinterpret_cast<char*>(&dim1), 8);
  uint32_t t_type = 0;
  f.write(reinterpret_cast<char*>(&t_type), 4);
  uint64_t t_offset = 0;
  f.write(reinterpret_cast<char*>(&t_offset), 8);

  const std::streampos current = f.tellp();
  const uint64_t padding = (32 - (static_cast<uint64_t>(current) % 32)) % 32;
  for (uint64_t i = 0; i < padding; ++i) f.put(0);

  float data[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  f.write(reinterpret_cast<char*>(data), sizeof(data));
  std::printf("[成功] 已生成测试文件: %s\n", path.c_str());
}

int CmdInspect(const Options& o) {
  std::string path = o.Get("model", o.positional.empty() ? "" : o.positional[0]);
  if (path.empty()) {
    std::fprintf(stderr, "错误: 请提供 GGUF 文件路径\n");
    return 1;
  }
  GgufReader reader;
  std::printf("正在加载: %s ...\n", path.c_str());
  if (!reader.Load(path)) {
    std::fprintf(stderr, "加载失败: %s\n", reader.load_error.c_str());
    return 1;
  }
  PrintGgufInfo(reader);
  return 0;
}

// ---------------------------------------------------------------------------
// --dump-logits：把每一步的 logits 落盘，供 Python 参考实现逐步对拍
//
// 为什么需要：推理引擎的 bug 大多不会崩（eps 用错、RoPE 位置偏、GQA 映射歪、
// KV cache 写错位置、lm_head 转置反了），程序照跑但质量下降。把每一步的
// logits 存下来和 NumPy 实现逐个比，才能把"输出不对"定位到"第几步、差多少"。
// ---------------------------------------------------------------------------
static bool WriteFloatBin(const std::string& path, const std::vector<float>& values) {
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    return false;
  }
  f.write(reinterpret_cast<const char*>(values.data()),
          static_cast<std::streamsize>(values.size() * sizeof(float)));
  return static_cast<bool>(f);
}

static bool WriteTextFile(const std::string& path, const std::string& text) {
  std::ofstream f(path);
  if (!f) {
    return false;
  }
  f << text;
  return static_cast<bool>(f);
}

static int ArgMaxOf(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) best = static_cast<int>(i);
  }
  return best;
}

static std::string StepPath(const std::string& dir, int step) {
  char name[64];
  std::snprintf(name, sizeof(name), "logits_step%d.bin", step);
  return dir + "/" + name;
}

// 逐 token 跑一遍并落盘。刻意不用批处理：Python 参考实现是逐 token 的，
// 要逐步对齐就必须每一步都留下 logits（批处理只保留最后一步）。
static int RunDumpLogits(Engine& engine, const ITokenizer& tok, const std::vector<int>& ids,
                         int n_predict, const std::string& dir) {
  const int eos = tok.eos_id();

  // 把 C++ 分词结果写给 Python，省得在 Python 里重写一遍 BPE（分词另有测试覆盖）
  std::string tok_text;
  for (size_t i = 0; i < ids.size(); ++i) {
    if (i > 0) tok_text += " ";
    tok_text += std::to_string(ids[i]);
  }
  tok_text += "\n";
  if (!WriteTextFile(dir + "/prompt_tokens.txt", tok_text)) {
    std::fprintf(stderr, "错误: 无法写 %s/prompt_tokens.txt\n", dir.c_str());
    return 1;
  }

  int step = 0;
  const std::vector<float>* logits = nullptr;

  // prefill：每个 prompt token 落一份 logits
  for (size_t i = 0; i < ids.size(); ++i) {
    logits = &engine.Forward(ids[i], static_cast<int>(i));
    if (!WriteFloatBin(StepPath(dir, step), *logits)) {
      std::fprintf(stderr, "错误: 无法写 step %d\n", step);
      return 1;
    }
    ++step;
  }

  // decode：greedy（和 Python 的 argmax 对齐，不走采样器）
  std::vector<int> generated;
  if (n_predict > 0) {
    int next = ArgMaxOf(*logits);
    generated.push_back(next);
    for (int i = 1; i < n_predict; ++i) {
      if (generated.back() == eos) break;
      const int pos = static_cast<int>(ids.size()) + i - 1;
      if (pos >= engine.max_seq_len()) break;
      logits = &engine.Forward(generated.back(), pos);
      if (!WriteFloatBin(StepPath(dir, step), *logits)) {
        std::fprintf(stderr, "错误: 无法写 step %d\n", step);
        return 1;
      }
      ++step;
      next = ArgMaxOf(*logits);
      generated.push_back(next);
    }
  }

  std::string gen_text;
  for (size_t i = 0; i < generated.size(); ++i) {
    if (i > 0) gen_text += " ";
    gen_text += std::to_string(generated[i]);
  }
  gen_text += "\n";
  if (!WriteTextFile(dir + "/generation_tokens.txt", gen_text)) {
    std::fprintf(stderr, "错误: 无法写 %s/generation_tokens.txt\n", dir.c_str());
    return 1;
  }

  std::printf("dumped %d steps to %s\n", step, dir.c_str());
  std::printf("prompt tokens: %s\n", JoinInts(ids).c_str());
  std::printf("generated tokens: %s\n", JoinInts(generated).c_str());
  return 0;
}

// ---------------------------------------------------------------------------
// generate：跑一次生成，适合脚本化 smoke
// ---------------------------------------------------------------------------
int CmdGenerate(const Options& o) {
  std::string model_path = o.Get("model", o.positional.empty() ? "" : o.positional[0]);
  if (model_path.empty()) {
    std::fprintf(stderr, "错误: 缺少 --model\n");
    return 1;
  }
  const std::string prompt = o.Get("prompt", "Hello");
  const int n_predict = o.GetInt("n-predict", 16);
  const int ctx = o.GetInt("ctx", 512);
  SetThreadCount(o.GetInt("threads", 0));  // 0 = 自动（硬件并发数）

  MiniLlamaModel model = LoadGgufModel(model_path);
  if (!model.loaded) {
    std::fprintf(stderr, "模型加载失败: %s\n", model.load_error.c_str());
    return 1;
  }

  std::unique_ptr<ITokenizer> tok = CreateGgufTokenizer(model_path);
  if (!tok) {
    std::fprintf(stderr, "错误: 无法从 GGUF 里加载 tokenizer\n");
    return 1;
  }

  std::vector<int> ids = tok->Encode(prompt);
  if (ids.empty()) {
    std::fprintf(stderr, "错误: prompt 编码结果为空\n");
    return 1;
  }

  Engine engine;
  ForwardOptions fo;
  fo.max_seq_len = ctx;
  std::string err;
  if (!engine.Init(&model, fo, &err)) {
    std::fprintf(stderr, "引擎初始化失败: %s\n", err.c_str());
    return 1;
  }

  // --dump-logits：走出来做逐步落盘（调试/回归用，慢但可对拍）
  const std::string dump_dir = o.Get("dump-logits", "");
  if (!dump_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(dump_dir, ec);
    if (ec) {
      std::fprintf(stderr, "错误: 无法创建目录 %s: %s\n", dump_dir.c_str(),
                   ec.message().c_str());
      return 1;
    }
    return RunDumpLogits(engine, *tok, ids, n_predict, dump_dir);
  }

  SamplerConfig sc;
  sc.temperature = o.GetFloat("temp", 0.0f);
  sc.top_k = o.GetInt("top-k", 40);
  sc.top_p = o.GetFloat("top-p", 0.95f);
  sc.seed = o.GetInt("seed", -1);
  Sampler sampler(sc);

  const auto t_prefill = Clock::now();
  const std::vector<float>* logits = nullptr;
  for (size_t i = 0; i < ids.size(); ++i) {
    logits = &engine.Forward(ids[i], static_cast<int>(i));
  }
  const double prefill_ms = MsSince(t_prefill);

  std::printf("tokens: %s\n", JoinInts(ids).c_str());

  std::vector<int> generated;
  int pos = static_cast<int>(ids.size());
  const auto t_decode = Clock::now();
  for (int i = 0; i < n_predict; ++i) {
    if (pos >= engine.max_seq_len()) {
      std::fprintf(stderr, "[警告] 达到上下文上限 %d，提前结束\n", engine.max_seq_len());
      break;
    }
    const int next = sampler.Sample(*logits);
    if (next == tok->eos_id()) {
      std::printf("[info] 命中 EOS\n");
      break;
    }
    generated.push_back(next);
    logits = &engine.Forward(next, pos);
    ++pos;
  }
  const double decode_ms = MsSince(t_decode);

  std::printf("generated tokens: %s\n", JoinInts(generated).c_str());
  std::printf("text: %s\n", tok->Decode(generated).c_str());
  // 停止原因说清楚：是模型自己收尾（eos）、还是被 -n 截断、还是被上下文顶住
  const char* stop_reason = "eos";
  if (generated.size() == static_cast<size_t>(n_predict)) {
    stop_reason = "length";  // 达到 --n-predict
  } else if (pos >= engine.max_seq_len()) {
    stop_reason = "context";  // 达到 --ctx
  }
  std::printf("trace summary: status=ok prompt_tokens=%zu generated=%zu prefill_ms=%.1f "
              "decode_ms=%.1f tok_s=%.2f stop=%s\n",
              ids.size(), generated.size(), prefill_ms, decode_ms,
              decode_ms > 0 ? generated.size() * 1000.0 / decode_ms : 0.0, stop_reason);
  return 0;
}

// ---------------------------------------------------------------------------
// run：交互式对话
// ---------------------------------------------------------------------------
int CmdRun(const Options& o) {
  if (o.positional.empty()) {
    std::fprintf(stderr, "错误: 请给出模型目录或 .gguf 路径\n");
    return 1;
  }
  std::string model_path;
  std::string err;
  if (!ResolveModelPath(o.positional[0], &model_path, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  // 默认给足一条完整回复的预算（128 token ≈ 100 个汉字）；不够就 -n 加大
  const int n_predict = o.GetInt("n", o.GetInt("n-predict", 128));
  const int ctx = o.GetInt("ctx", 512);
  SetThreadCount(o.GetInt("threads", 0));  // 0 = 自动（硬件并发数）

  MiniLlamaModel model = LoadGgufModel(model_path);
  if (!model.loaded) {
    std::fprintf(stderr, "模型加载失败: %s\n", model.load_error.c_str());
    return 1;
  }
  std::unique_ptr<ITokenizer> tok = CreateGgufTokenizer(model_path);
  if (!tok) {
    std::fprintf(stderr, "错误: 无法从 GGUF 里加载 tokenizer\n");
    return 1;
  }

  PromptBuilder builder;
  const std::string tmpl = LoadChatTemplateFromGguf(model_path);
  if (!tmpl.empty()) builder.SetChatTemplate(tmpl);

  Engine engine;
  ForwardOptions fo;
  fo.max_seq_len = ctx;
  if (!engine.Init(&model, fo, &err)) {
    std::fprintf(stderr, "引擎初始化失败: %s\n", err.c_str());
    return 1;
  }

  SamplerConfig sc;
  sc.temperature = o.GetFloat("temp", 0.7f);
  sc.top_k = o.GetInt("top-k", 40);
  sc.top_p = o.GetFloat("top-p", 0.95f);
  sc.seed = o.GetInt("seed", -1);
  Sampler sampler(sc);

  std::printf("模型: %s\n", model_path.c_str());
  std::printf("输入 /exit 退出，/stats 看统计，/clear 清空对话\n");

  std::vector<ChatMessage> messages;
  size_t total_generated = 0;
  double total_decode_ms = 0.0;
  int last_ctx_tokens = 0;
  std::string line;
  while (true) {
    std::printf("\n> ");
    std::fflush(stdout);
    if (!std::getline(std::cin, line)) break;
    if (line.empty()) continue;
    if (line == "/exit" || line == "/quit") break;
    if (line == "/clear") {
      messages.clear();
      engine.Reset();
      std::printf("[ok] 对话已清空\n");
      continue;
    }
    if (line == "/stats") {
      double tok_s = total_decode_ms > 0 ? total_generated * 1000.0 / total_decode_ms : 0.0;
      std::printf("[stats] messages=%zu context_tokens=%d generated_total=%zu tok_s=%.2f\n",
                  messages.size(), last_ctx_tokens, total_generated, tok_s);
      continue;
    }

    messages.push_back({std::string("user"), line});
    const std::string prompt = builder.Build(messages);
    std::vector<int> ids = tok->Encode(prompt);
    if (ids.empty()) {
      std::fprintf(stderr, "[错误] 编码结果为空\n");
      continue;
    }
    if (static_cast<int>(ids.size()) >= engine.max_seq_len()) {
      std::fprintf(stderr,
                   "[错误] 上下文太长（%zu token > 上限 %d），请 /clear 或加大 --ctx\n",
                   ids.size(), engine.max_seq_len());
      messages.pop_back();
      continue;
    }

    engine.Reset();  // 每轮从头 prefill，简单可靠（代价是 O(n²)）
    const std::vector<float>* logits = nullptr;
    for (size_t i = 0; i < ids.size(); ++i) {
      logits = &engine.Forward(ids[i], static_cast<int>(i));
    }

    std::printf("assistant: ");
    std::fflush(stdout);
    std::vector<int> generated;
    size_t printed = 0;
    int pos = static_cast<int>(ids.size());
    const auto t0 = Clock::now();
    for (int i = 0; i < n_predict && pos < engine.max_seq_len(); ++i) {
      const int next = sampler.Sample(*logits);
      if (next == tok->eos_id()) break;
      generated.push_back(next);
      // 流式输出：把已生成的部分整体解码，只打印比上次多的那段。
      // 这样多字节字符不会被从中间切断。
      const std::string so_far = tok->Decode(generated);
      if (so_far.size() > printed) {
        std::cout << so_far.substr(printed) << std::flush;
        printed = so_far.size();
      }
      logits = &engine.Forward(next, pos);
      ++pos;
    }
    const double ms = MsSince(t0);
    total_decode_ms += ms;
    total_generated += generated.size();
    last_ctx_tokens = static_cast<int>(ids.size() + generated.size());
    std::printf("\n");
    // 之前这里是静默截断：模型说到一半就停，用户不知道是"它不想说"还是"我们不让说"。
    const bool hit_len = generated.size() == static_cast<size_t>(n_predict);
    const bool hit_ctx = pos >= engine.max_seq_len();
    if (hit_len || hit_ctx) {
      std::printf("[截断] %s（-n %d，--ctx %d）。想让它说完就加大对应参数。\n",
                  hit_len ? "达到单次生成长度上限" : "达到上下文上限", n_predict,
                  engine.max_seq_len());
    }
    messages.push_back({"assistant", tok->Decode(generated)});
  }

  std::printf("[bye]\n");
  return 0;
}

// ---------------------------------------------------------------------------
// bench：跑 prefill + decode 并输出计时/内存指标（debug 部分，见 debug.h）
// ---------------------------------------------------------------------------
int CmdBench(const Options& o) {
  std::string arg = o.Get("model", o.positional.empty() ? "" : o.positional[0]);
  if (arg.empty()) {
    std::fprintf(stderr, "错误: 请给出模型路径（文件或目录）\n");
    return 1;
  }
  std::string model_path;
  std::string resolve_error;
  if (!ResolveModelPath(arg, &model_path, &resolve_error)) {
    std::fprintf(stderr, "%s\n", resolve_error.c_str());
    return 1;
  }

  const std::string prompt = o.Get("prompt", o.Get("p", "hello"));
  int n_predict = o.GetInt("n-predict", o.GetInt("n", 64));
  const int seed = o.GetInt("seed", 42);
  const int ctx = o.GetInt("ctx", 512);
  const bool verbose = o.Has("verbose");
  SetThreadCount(o.GetInt("threads", 0));  // 0 = 自动（硬件并发数）

  MiniLlamaModel model = LoadGgufModel(model_path);
  if (!model.loaded) {
    std::fprintf(stderr, "模型加载失败: %s\n", model.load_error.c_str());
    return 1;
  }
  std::unique_ptr<ITokenizer> tokenizer = CreateGgufTokenizer(model_path);
  if (!tokenizer) {
    std::fprintf(stderr, "错误: 无法从 GGUF 里加载 tokenizer\n");
    return 1;
  }
  std::vector<int> tokens = tokenizer->Encode(prompt);
  if (tokens.empty()) {
    std::fprintf(stderr, "错误: prompt 编码结果为空\n");
    return 1;
  }
  if (static_cast<int>(tokens.size()) >= ctx) {
    std::fprintf(stderr, "错误: prompt 有 %zu 个 token，超过 --ctx %d\n", tokens.size(), ctx);
    return 1;
  }
  // 别让 decode 越过 KV cache 容量
  if (static_cast<int>(tokens.size()) + n_predict > ctx) {
    n_predict = ctx - static_cast<int>(tokens.size());
    std::printf("[warn] n_predict 超出上下文，自动收敛到 %d\n", n_predict);
  }

  std::printf("Benchmark: %s\n", model_path.c_str());
  std::printf("  prompt: \"%s\" (%zu tokens)\n", prompt.c_str(), tokens.size());
  std::printf("  n_predict: %d\n", n_predict);
  std::printf("  seed: %d\n", seed);
  std::printf("  ctx: %d\n", ctx);
  std::printf("  threads: %d\n", GetThreadCount());
  std::printf("  verbose: %s\n\n", verbose ? "true" : "false");

  BenchmarkResult result;
  try {
    result = RunBenchmark(model, tokenizer.get(), tokens, n_predict,
                          static_cast<unsigned int>(seed < 0 ? 0 : seed), verbose, ctx);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "benchmark 失败: %s\n", e.what());
    return 1;
  }

  std::printf("Results:\n");
  std::printf("  prompt tokens:     %d\n", result.n_prompt_tokens);
  std::printf("  generated tokens:  %d\n", result.n_generated_tokens);
  std::printf("  Decode tokens:     %d\n", result.n_decode_tokens);
  std::printf("  prefill time:      %.2f ms\n", result.prefill_ms);
  std::printf("  Decode time:       %.2f ms\n", result.decode_ms);
  std::printf("  total time:        %.2f ms\n", result.prefill_ms + result.decode_ms);
  std::printf("  tokens/s (total):  %.2f\n", result.tokens_per_sec());
  std::printf("  tokens/s (Decode): %.2f\n", result.decode_tokens_per_sec());

  // 内存占用：实际存储 vs 全 F32 等价
  const size_t actual_bytes = ModelWeightBytes(model);
  const size_t f32_bytes = ModelWeightBytesF32(model);
  std::printf("\n  weight memory:\n");
  std::printf("    actual:    %zu bytes (%.2f MB)\n", actual_bytes,
              actual_bytes / (1024.0 * 1024.0));
  std::printf("    f32 equiv: %zu bytes (%.2f MB)\n", f32_bytes,
              f32_bytes / (1024.0 * 1024.0));
  if (actual_bytes > 0) {
    std::printf("    savings:   %.2fx compression\n",
                static_cast<double>(f32_bytes) / static_cast<double>(actual_bytes));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
#ifdef _WIN32
  // Windows 控制台默认用本地代码页（中文系统是 936/GBK），而本项目的源码和字符串
  // 都是 UTF-8。不切的话所有中文都会变成「姝ｅ湪鍔犺浇」这种乱码；
  // 输入方向同理（run 模式里打中文会变成 GBK 字节，tokenizer 拿到就是垃圾）。
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif
  if (argc < 2) {
    PrintUsage();
    return 1;
  }
  const std::string cmd = argv[1];
  const Options o = ParseOptions(argc, argv, 2);

  if (cmd == "inspect-gguf") return CmdInspect(o);
  if (cmd == "generate") return CmdGenerate(o);
  if (cmd == "run") return CmdRun(o);
  if (cmd == "bench") return CmdBench(o);
  if (cmd == "make-dummy") {
    const std::string path = o.positional.empty() ? "test_dummy.gguf" : o.positional[0];
    CreateDummyGguf(path);
    return 0;
  }
  std::fprintf(stderr, "未知命令: %s\n\n", cmd.c_str());
  PrintUsage();
  return 1;
}
