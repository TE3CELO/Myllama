// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_
#define INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "tokenizer.h" // 引入分词器的基础接口类

namespace llama {

// ---------------------------------------------------------------------------
// GgufTokenizer 类说明：直接从 GGUF 文件的元数据中加载分词器数据。
//
// 它会读取以下数据：
//   - tokenizer.ggml.tokens      (词表碎片)
//   - tokenizer.ggml.merges      (BPE 合并规则)
//   - tokenizer.ggml.token_type  (用于识别特殊/控制标记)
//   - tokenizer.ggml.bos_token_id (句首标记 ID)
//   - tokenizer.ggml.eos_token_id (句尾标记 ID)
//
// 它实现了带有字节级回退机制的 GPT-2 风格 BPE 算法。
// ---------------------------------------------------------------------------
class GgufTokenizer : public ITokenizer {
 public:
  GgufTokenizer() = default;
  ~GgufTokenizer() override = default;

  // 从 GGUF 文件加载分词器。
  // 如果文件缺少必要的分词器元数据，则返回 false。
  bool Load(const std::string& gguf_path);

  // 重写父类的三个核心方法：编码、解码单个 token、解码一串 token
  std::vector<int> Encode(const std::string& text) const override;
  std::string DecodeToken(int token) const override;
  std::string Decode(const std::vector<int>& tokens) const override;

  // 重写父类的查询接口
  int vocab_size() const override {
    return static_cast<int>(id_to_token_.size());
  }
  int bos_id() const override { return bos_id_; }
  int eos_id() const override { return eos_id_; }
  int unk_id() const override { return unk_id_; }

 private:
  // --- 核心数据结构 ---
  
  // 词 -> ID 的字典（用于 Encode 加速查找）
  std::unordered_map<std::string, int> vocab_;
  
  // ID -> 词 的数组（用于 Decode 加速查找）
  std::vector<std::string> id_to_token_;
  
  // BPE 合并规则字典：(左词, 右词) -> 优先级排名
  std::map<std::pair<std::string, std::string>, int> merge_ranks_;
  
  // 特殊标记列表（比如 <|im_start|>），按字符串长度降序排列
  std::vector<std::pair<std::string, int>> special_tokens_;

  // --- 安全外衣映射表 ---
  
  // 字节 -> 安全 Unicode 字符串
  std::vector<std::string> b2u_;
  
  // 安全 Unicode 字符串 -> 字节
  std::unordered_map<std::string, uint8_t> u2b_;

  // --- 特殊标记 ID ---
  int bos_id_ = -1;
  int eos_id_ = -1;
  int unk_id_ = -1;

  // 初始化 b2u_ 和 u2b_ 字典的内部函数
  void BuildByteMappings();
};

// ---------------------------------------------------------------------------
// 工厂函数：从 GGUF 文件创建一个 GgufTokenizer 对象。
// 如果 GGUF 缺少分词器元数据，则返回 nullptr（空指针）。
// ---------------------------------------------------------------------------
std::unique_ptr<ITokenizer> CreateGgufTokenizer(const std::string& gguf_path);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_GGUF_TOKENIZER_H_