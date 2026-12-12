// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "gguf_loader.h"

#include <cstring>
#include <stdexcept>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "gguf.h"
#include "model.h"
#include "quant.h"

namespace llama {

// ---------------------------------------------------------------------------
// 张量名称映射：GGUF（llama.cpp 风格） -> 我们内部的命名
// ---------------------------------------------------------------------------

/**
 * @brief 名字翻译官：把 GGUF 文件里复杂的长名字，翻译成我们代码里简单的短名字。
 * 比如把 "blk.0.attn_q.weight" 翻译成 "layers.0.wq"。
 */
static std::string MapTensorName(const std::string& gguf_name) {
  // 词嵌入矩阵
  if (gguf_name == "token_embd.weight") {
    return "token_embedding";
  }
  // 最终输出归一化
  if (gguf_name == "output_norm.weight") {
    return "final_norm";
  }
  // 最终输出投影头（lm_head）—— 可能与 token_embd 共享权重
  if (gguf_name == "output.weight") {
    return "lm_head";
  }

  // 层级张量：格式为 blk.{层数}.{名字}.weight
  // 解析 "blk.n.xxx.weight"
  if (gguf_name.rfind("blk.", 0) == 0) { // 如果名字是以 "blk." 开头的
    size_t dot1 = gguf_name.find('.', 4); // 找第一个点
    if (dot1 == std::string::npos) {
      return "";
    }
    std::string layer_str = gguf_name.substr(4, dot1 - 4); // 截取层数，比如 "0"
    size_t dot2 = gguf_name.find('.', dot1 + 1); // 找第二个点
    if (dot2 == std::string::npos) {
      return "";
    }
    std::string op = gguf_name.substr(dot1 + 1, dot2 - dot1 - 1); // 截取操作名，比如 "attn_q"
    std::string suffix = gguf_name.substr(dot2 + 1); // 截取后缀，比如 "weight"
    std::string mapped_op;
    if (suffix == "bias") { // 如果是偏置
      if (op == "attn_q") {
        mapped_op = "bq";
      } else if (op == "attn_k") {
        mapped_op = "bk";
      } else if (op == "attn_v") {
        mapped_op = "bv";
      } else {
        return "";
      }
    } else if (suffix != "weight") { // 既不是偏置也不是权重，不认识
      return "";
    } else if (op == "attn_norm") {
      mapped_op = "attention_norm";
    } else if (op == "attn_q") {
      mapped_op = "wq";
    } else if (op == "attn_k") {
      mapped_op = "wk";
    } else if (op == "attn_v") {
      mapped_op = "wv";
    } else if (op == "attn_output") {
      mapped_op = "wo";
    } else if (op == "ffn_norm") {
      mapped_op = "ffn_norm";
    } else if (op == "ffn_gate") {
      mapped_op = "w_gate";
    } else if (op == "ffn_up") {
      mapped_op = "w_up";
    } else if (op == "ffn_down") {
      mapped_op = "w_down";
    } else {
      return "";
    }

    // 拼装最终名字，比如 "layers.0.wq"
    return "layers." + layer_str + "." + mapped_op;
  }

  return "";
}

// ---------------------------------------------------------------------------
// 将 GGUF 形状转换为我们的行优先（Row-Major）张量视图。
// GGUF 使用 ne0 作为变化最快的维度。对于一个标称为 [in_features, out_features] 
// 的二维权重，原始字节已经按 in_features 个值为一行的形式排布了 out_features 行。
// 我们的 Tensor 需要的是 [out, in] 形状。
// ---------------------------------------------------------------------------

/**
 * @brief 形状翻转官：把 GGUF 里反着的二维形状翻转过来。
 */
static std::vector<int> MapShape(const std::vector<uint64_t>& gguf_shape) {
  std::vector<int> shape;
  shape.reserve(gguf_shape.size());
  if (gguf_shape.size() == 2) { // 如果是二维矩阵
    shape.push_back(static_cast<int>(gguf_shape[1])); // 把第二个维度放前面
    shape.push_back(static_cast<int>(gguf_shape[0])); // 把第一个维度放后面
    return shape;
  }
  for (uint64_t dim : gguf_shape) { // 一维数组原样复制
    shape.push_back(static_cast<int>(dim));
  }
  return shape;
}

// ---------------------------------------------------------------------------
// 从原始字节中加载量化张量（支持 F32、Q8_0、Q4_0、Q4_1 以及 Q2_K~Q8_K）
// ---------------------------------------------------------------------------

/**
 * @brief K 系列超级块（256 元素/块）的装载：算块数、核对字节数、原样拷进容器。
 * 单独抽出来是因为 6 种 K 类型除了块结构体不同，逻辑完全一样。
 */
template <typename BlockT>
static void LoadKSuperBlocks(std::vector<BlockT>& dst, const std::vector<uint8_t>& raw,
                             size_t num_elements, const char* type_name) {
  const size_t n_blocks = (num_elements + QK_K - 1) / QK_K;
  const size_t expected_bytes = n_blocks * sizeof(BlockT);
  if (raw.size() != expected_bytes) {
    throw std::runtime_error(std::string(type_name) + " tensor size mismatch: expected " +
                             std::to_string(expected_bytes) + " bytes, got " +
                             std::to_string(raw.size()));
  }
  dst.resize(n_blocks);
  std::memcpy(dst.data(), raw.data(), expected_bytes);
}

/**
 * @brief 数据分发中心：把原始字节流，按类型装进对应的“保鲜盒”里。
 */
static QuantizedTensor LoadQuantizedTensor(const std::vector<uint8_t>& raw,
                                           const std::vector<int>& shape,
                                           int ggml_type) {
  size_t num_elements = 1;
  for (int d : shape) {
    num_elements *= static_cast<size_t>(d); // 算出总共有多少个元素
  }

  QuantizedTensor q;
  q.shape = shape;

  switch (ggml_type) {
    case GGML_TYPE_F32: { // 如果是 32 位浮点数
      q.type = QuantType::kF32;
      size_t expected_bytes = num_elements * sizeof(float); // 4 字节 * 元素个数
      if (raw.size() != expected_bytes) { // 检查字节数对不对
        throw std::runtime_error("F32 tensor size mismatch: expected " +
                                 std::to_string(expected_bytes) +
                                 " bytes, got " + std::to_string(raw.size()));
      }
      q.f32_data.resize(num_elements); // 准备保鲜盒
      // 蒙眼搬运机：把生肉原样倒进保鲜盒
      std::memcpy(q.f32_data.data(), raw.data(), expected_bytes);
      break;
    }
    case GGML_TYPE_Q8_0: { // 如果是 8 位量化
      q.type = QuantType::kQ80;
      // 算出需要多少个 block（向上取整）
      size_t n_blocks = (num_elements + kQ80BlockSize - 1) / kQ80BlockSize;
      size_t expected_bytes = n_blocks * sizeof(BlockQ80); // 块数 * 每块大小
      if (raw.size() != expected_bytes) {
        throw std::runtime_error("Q8_0 tensor size mismatch: expected " +
                                 std::to_string(expected_bytes) +
                                 " bytes, got " + std::to_string(raw.size()));
      }
      q.q8_0_data.resize(n_blocks);
      std::memcpy(q.q8_0_data.data(), raw.data(), expected_bytes);
      break;
    }
    case GGML_TYPE_Q4_0: { // 如果是 4 位量化
      q.type = QuantType::kQ40;
      size_t n_blocks = (num_elements + kQ40BlockSize - 1) / kQ40BlockSize;
      size_t expected_bytes = n_blocks * sizeof(BlockQ40);
      if (raw.size() != expected_bytes) {
        throw std::runtime_error("Q4_0 tensor size mismatch: expected " +
                                 std::to_string(expected_bytes) +
                                 " bytes, got " + std::to_string(raw.size()));
      }
      q.q4_0_data.resize(n_blocks);
      std::memcpy(q.q4_0_data.data(), raw.data(), expected_bytes);
      break;
    }
    case GGML_TYPE_Q4_1: { // 如果是 4 位量化（带偏移）
      q.type = QuantType::kQ41;
      size_t n_blocks = (num_elements + kQ41BlockSize - 1) / kQ41BlockSize;
      size_t expected_bytes = n_blocks * sizeof(BlockQ41);
      if (raw.size() != expected_bytes) {
        throw std::runtime_error("Q4_1 tensor size mismatch: expected " +
                                 std::to_string(expected_bytes) +
                                 " bytes, got " + std::to_string(raw.size()));
      }
      q.q4_1_data.resize(n_blocks);
      std::memcpy(q.q4_1_data.data(), raw.data(), expected_bytes);
      break;
    }
    // ---- K 系列：256 个元素一个超级块 ----
    case GGML_TYPE_Q2_K: {
      q.type = QuantType::kQ2K;
      LoadKSuperBlocks(q.q2_k_data, raw, num_elements, "Q2_K");
      break;
    }
    case GGML_TYPE_Q3_K: {
      q.type = QuantType::kQ3K;
      LoadKSuperBlocks(q.q3_k_data, raw, num_elements, "Q3_K");
      break;
    }
    case GGML_TYPE_Q4_K: {
      q.type = QuantType::kQ4K;
      LoadKSuperBlocks(q.q4_k_data, raw, num_elements, "Q4_K");
      break;
    }
    case GGML_TYPE_Q5_K: {
      q.type = QuantType::kQ5K;
      LoadKSuperBlocks(q.q5_k_data, raw, num_elements, "Q5_K");
      break;
    }
    case GGML_TYPE_Q6_K: {
      q.type = QuantType::kQ6K;
      LoadKSuperBlocks(q.q6_k_data, raw, num_elements, "Q6_K");
      break;
    }
    case GGML_TYPE_Q8_K: {
      q.type = QuantType::kQ8K;
      LoadKSuperBlocks(q.q8_k_data, raw, num_elements, "Q8_K");
      break;
    }
    default:
      throw std::runtime_error("Unsupported GGUF tensor type: " +
                               std::to_string(ggml_type));
  }

  return q;
}

// ---------------------------------------------------------------------------
// 形状校验辅助函数
// ---------------------------------------------------------------------------

/**
 * @brief 检查普通张量的形状是否完全符合预期，不符合直接报错。
 */
static void RequireShape(const Tensor& tensor, const std::vector<int>& expected,
                         const std::string& name) {
  tensor.AssertShape(expected, name.c_str());
}

/**
 * @brief 检查量化张量的形状是否完全符合预期。
 */
static void RequireShape(const QuantizedTensor& tensor,
                         const std::vector<int>& expected,
                         const std::string& name) {
  tensor.AssertShape(expected, name.c_str());
}

/**
 * @brief 检查可选张量的形状（如果张量是空的就跳过，不报错）。
 */
static void RequireOptionalShape(const Tensor& tensor,
                                 const std::vector<int>& expected,
                                 const std::string& name) {
  if (tensor.data.empty()) { // 如果是空的，直接通过
    return;
  }
  RequireShape(tensor, expected, name); // 如果有数据，必须严格检查
}

/**
 * @brief 终极质检员：模型加载完后，把所有零件的尺寸全部核对一遍。
 */
static void ValidateLoadedShapes(const MiniLlamaModel& model) {
  const ModelConfig& c = model.config;
  const int q_dim = c.n_heads * c.head_dim;   // Q 的总维度
  const int kv_dim = c.n_kv_heads * c.head_dim; // KV 的总维度

  // 检查全局零件
  RequireShape(model.token_embedding, {c.vocab_size, c.dim},
               "GGUF token_embedding");
  RequireShape(model.final_norm, {c.dim}, "GGUF final_norm");
  // tied weights 时 lm_head 就是 token_embedding，不用单独检查
  if (!model.lm_head_tied) {
    RequireShape(model.lm_head, {c.vocab_size, c.dim}, "GGUF lm_head");
  }

  // 检查层数对不对
  if (model.layers.size() != static_cast<size_t>(c.n_layers)) {
    throw std::runtime_error("GGUF layer count mismatch: expected " +
                             std::to_string(c.n_layers) + ", got " +
                             std::to_string(model.layers.size()));
  }

  // 逐层检查所有零件
  for (int layer = 0; layer < c.n_layers; ++layer) {
    const LayerWeights& lw = model.layers[layer];
    const std::string prefix = "GGUF layers." + std::to_string(layer) + ".";
    RequireShape(lw.attention_norm, {c.dim}, prefix + "attention_norm");
    RequireShape(lw.wq, {q_dim, c.dim}, prefix + "wq");
    RequireShape(lw.wk, {kv_dim, c.dim}, prefix + "wk");
    RequireShape(lw.wv, {kv_dim, c.dim}, prefix + "wv");
    RequireOptionalShape(lw.bq, {q_dim}, prefix + "bq");
    RequireOptionalShape(lw.bk, {kv_dim}, prefix + "bk");
    RequireOptionalShape(lw.bv, {kv_dim}, prefix + "bv");
    RequireShape(lw.wo, {c.dim, q_dim}, prefix + "wo");
    RequireShape(lw.ffn_norm, {c.dim}, prefix + "ffn_norm");
    RequireShape(lw.w_gate, {c.hidden_dim, c.dim}, prefix + "w_gate");
    RequireShape(lw.w_up, {c.hidden_dim, c.dim}, prefix + "w_up");
    RequireShape(lw.w_down, {c.dim, c.hidden_dim}, prefix + "w_down");
  }
}

// ---------------------------------------------------------------------------
// 从 GGUF 元数据构建 ModelConfig
// ---------------------------------------------------------------------------

/**
 * @brief 查表填字：去文件里把各种尺寸参数查出来，填进 config 表里。
 */
static ModelConfig BuildConfig(const std::string& path) {
  ModelConfig config;

  // 查整数的秘书
  auto get_u32 = [&](const std::string& key, int fallback) -> int {
    int64_t v = 0;
    if (GgufGetMetadataInt(path, key, v)) {
      return static_cast<int>(v);
    }
    return fallback;
  };

  // 查浮点数（小数）的秘书
  auto get_f32 = [&](const std::string& key, float fallback) -> float {
    double v = 0.0;
    if (GgufGetMetadataFloat(path, key, v)) {
      return static_cast<float>(v);
    }
    return fallback;
  };

  // 先尝试 qwen2.* 的键，找不到再尝试 llama.* 的键
  std::string arch;
  if (GgufGetMetadataString(path, "general.architecture", arch) &&
      arch == "qwen2") {
    config.rope_type = RopeType::kNeoX; // 如果是 Qwen2，强制把旋转类型改为 NeoX
  }

  config.n_layers = // 查层数
      get_u32("qwen2.block_count", get_u32("llama.block_count", 0));
  config.dim = // 查隐藏维度
      get_u32("qwen2.embedding_length", get_u32("llama.embedding_length", 0));
  config.hidden_dim = // 查 FFN 中间维度
      get_u32("qwen2.feed_forward_length",
              get_u32("llama.feed_forward_length", 0));
  config.n_heads = // 查 Q 头数
      get_u32("qwen2.attention.head_count",
              get_u32("llama.attention.head_count", 0));
  config.n_kv_heads = // 查 KV 头数
      get_u32("qwen2.attention.head_count_kv",
              get_u32("llama.attention.head_count_kv", 0));
  config.max_seq_len = // 查最大序列长度
      get_u32("qwen2.context_length", get_u32("llama.context_length", 0));
  config.rope_theta = // 查 RoPE 旋转底数
      get_f32("qwen2.rope.freq_base",
              get_f32("llama.rope.freq_base", 10000.0f));
  config.rms_norm_eps = // 查归一化极小数
      get_f32("qwen2.attention.layer_norm_rms_epsilon",
              get_f32("llama.attention.layer_norm_rms_epsilon", 1e-5f));

  // 词表大小通过统计 tokenizer 词表数组的长度来确认
  std::vector<std::string> tokens;
  if (GgufGetMetadataStringArray(path, "tokenizer.ggml.tokens", tokens)) {
    config.vocab_size = static_cast<int>(tokens.size());
  }

  // 合法性检查
  if (config.n_layers <= 0 || config.dim <= 0 || config.hidden_dim <= 0 ||
      config.n_heads <= 0 || config.n_kv_heads <= 0 ||
      config.max_seq_len <= 0 || config.vocab_size <= 0) {
    throw std::runtime_error(
        "Invalid model config from GGUF: dim=" + std::to_string(config.dim) +
        " layers=" + std::to_string(config.n_layers) +
        " heads=" + std::to_string(config.n_heads) +
        " vocab=" + std::to_string(config.vocab_size));
  }
  // 检查整除关系
  if (config.dim % config.n_heads != 0) {
    throw std::runtime_error("dim not divisible by n_heads");
  }
  if (config.n_heads % config.n_kv_heads != 0) {
    throw std::runtime_error("n_heads not divisible by n_kv_heads");
  }

  // 算出每个头的维度
  config.head_dim = config.dim / config.n_heads;

  // 打印一遍确认
  std::cout << "GGUF config: vocab=" << config.vocab_size
            << " dim=" << config.dim << " layers=" << config.n_layers
            << " heads=" << config.n_heads << " kv_heads=" << config.n_kv_heads
            << " head_dim=" << config.head_dim
            << " hidden_dim=" << config.hidden_dim
            << " max_seq_len=" << config.max_seq_len
            << " rope_theta=" << config.rope_theta
            << " rms_norm_eps=" << config.rms_norm_eps << std::endl;

  return config;
}

// 【第一部分结束】
// ---------------------------------------------------------------------------
// 总装车间：LoadGgufModel
// ---------------------------------------------------------------------------

/**
 * @brief 模型总装入口：把前面所有的工具串联起来，真正把模型从文件加载进内存。
 */
MiniLlamaModel LoadGgufModel(const std::string& gguf_path) {
  MiniLlamaModel model; // 创建一个空的模型对象

  // 1. 解析文件头（建立目录索引）
  GgufReader reader;
  if (!reader.Load(gguf_path)) {
    model.load_error = "GGUF parse error: " + reader.load_error;
    return model; // 如果解析失败，带着错误信息直接返回
  }

  // 2. 构建配置（查表填字）
  try {
    model.config = BuildConfig(gguf_path);
  } catch (const std::exception& e) {
    model.load_error = std::string("Failed to build config: ") + e.what();
    return model; // 如果配置读取失败，直接返回
  }

  const ModelConfig& c = model.config; // 给配置起个短别名，方便后面用
  // 打印一遍配置信息，让你心里有数
  std::cout << "GGUF config: vocab=" << c.vocab_size << " dim=" << c.dim
            << " layers=" << c.n_layers << " heads=" << c.n_heads
            << " kv_heads=" << c.n_kv_heads << " head_dim=" << c.head_dim
            << " hidden_dim=" << c.hidden_dim
            << " max_seq_len=" << c.max_seq_len << std::endl;

  // 3. 建立张量字典（把翻译后的名字和原信息绑定）
  std::map<std::string, const GgufTensorInfo*> tensor_map;
  for (const auto& t : reader.tensors) { // 遍历文件里所有的张量
    std::string mapped = MapTensorName(t.name); // 把洋名翻译成中文名
    if (mapped.empty()) {
      continue; // 如果翻译不出来（不认识），跳过
    }
    tensor_map[mapped] = &t; // 记入字典：比如 "layers.0.wq" 对应它的所有信息
  }

  // 4. 核心搬运工：根据名字读取权重张量（保留压缩态）
  auto load_weight = [&](const std::string& mapped_name) -> QuantizedTensor {
    auto it = tensor_map.find(mapped_name); // 在字典里找这个名字
    if (it == tensor_map.end()) {
      throw std::runtime_error("Missing tensor: " + mapped_name); // 找不到直接报错
    }
    const GgufTensorInfo* info = it->second; // 拿到这个张量的描述信息
    std::vector<int> shape = MapShape(info->shape); // 把形状翻转过来

    // 调用之前写的读取函数，跳到文件的正确位置，把二进制生肉读出来
    std::vector<uint8_t> raw =
        ReadGgufTensorRaw(gguf_path, *info, reader.data_offset);
    
    // 防御：如果读出来是空的，且它本来不是空张量，说明读取失败
    if (raw.empty() && info->type != GGML_TYPE_F32) {
      throw std::runtime_error("Failed to read tensor: " + mapped_name);
    }

    // 把生肉扔进分发中心，装进对应的保鲜盒（量化容器）并返回
    return LoadQuantizedTensor(raw, shape, info->type);
  };

  // 6. 浮点数转换工：把压缩的数据解压成普通的 F32 浮点数张量
  // 为什么需要？因为 norm（归一化）和 embedding（词嵌入）不能用压缩数据直接算。
  // 统一走 ToTensor：它按 type 分派，9 种格式都覆盖到了，
  // 以后再加量化格式只需要改 quant.cc 一处。
  auto load_f32 = [&](const std::string& mapped_name) -> Tensor {
    QuantizedTensor q = load_weight(mapped_name);  // 先拿出（可能是压缩的）数据
    try {
      return ToTensor(q);
    } catch (const std::exception& e) {
      throw std::runtime_error("Cannot convert tensor to F32: " + mapped_name + "（" + e.what() + "）");
    }
  };

  // 7. 可选浮点数转换工：如果没这个零件，返回空；有就转成 F32
  auto load_optional_f32 = [&](const std::string& mapped_name) -> Tensor {
    if (tensor_map.find(mapped_name) == tensor_map.end()) {
      return Tensor(); // 没有返回空
    }
    return load_f32(mapped_name); // 有就转
  };

  // 8. 真正开始组装（核心部分）
  try {
    // 第一步：装载词嵌入表（保持压缩态，查表时只反量化一行）
    model.token_embedding = load_weight("token_embedding");

    // 第二步：按层数组装
    model.layers.resize(c.n_layers); // 根据配置的层数，提前给每一层留好空位
    for (int layer = 0; layer < c.n_layers; ++layer) {
      LayerWeights& lw = model.layers[layer]; // 拿到当前这一层的空位
      const std::string prefix = "layers." + std::to_string(layer) + "."; // 拼前缀，比如 "layers.0."

      // 装载归一化参数（F32）
      lw.attention_norm = load_f32(prefix + "attention_norm");
      // 装载 Q、K、V 权重（保留压缩态，省显存）
      lw.wq = load_weight(prefix + "wq");
      lw.wk = load_weight(prefix + "wk");
      lw.wv = load_weight(prefix + "wv");
      // 装载偏置（可选，有些模型没有）
      lw.bq = load_optional_f32(prefix + "bq");
      lw.bk = load_optional_f32(prefix + "bk");
      lw.bv = load_optional_f32(prefix + "bv");
      // 装载 Attention 输出投影（保留压缩态）
      lw.wo = load_weight(prefix + "wo");
      // 装载 FFN 归一化（F32）
      lw.ffn_norm = load_f32(prefix + "ffn_norm");
      // 装载 FFN 三大矩阵（保留压缩态）
      lw.w_gate = load_weight(prefix + "w_gate");
      lw.w_up = load_weight(prefix + "w_up");
      lw.w_down = load_weight(prefix + "w_down");
    }

    // 第三步：装载最终的归一化参数（F32）
    model.final_norm = load_f32("final_norm");

    // 第四步：装载最终输出头（lm_head）
    // 如果文件里没有单独的 output.weight，就用词嵌入表（tied weights）。
    // 这里只置一个标志位，不复制数据：复制一份 Q8_0 词表要额外 136MB，
    // 而前向直接拿 token_embedding 当输出头就行。
    auto it = tensor_map.find("lm_head");
    if (it != tensor_map.end()) {
      model.lm_head = load_weight("lm_head");  // 文件里单独给了，正常装载
      model.lm_head_tied = false;
    } else {
      model.lm_head_tied = true;
    }

    // 第五步：终极质检！把所有零件尺寸核对一遍
    ValidateLoadedShapes(model);

  } catch (const std::exception& e) {
    // 如果组装过程中有任何异常（比如尺寸不对、找不到零件），记录错误并返回空模型
    model.load_error = std::string("Failed to load GGUF weights: ") + e.what();
    return model;
  }

  // 走到这里，说明一切顺利！
  model.loaded = true; // 标记模型已经加载完成
  std::cout << "GGUF model loaded successfully from " << gguf_path << std::endl;
  return model; // 把组装好的完整模型交出去！
}

}  // namespace mini_llama