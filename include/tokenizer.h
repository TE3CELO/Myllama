// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_TOKENIZER_H_
#define INCLUDE_MINI_LLAMA_TOKENIZER_H_

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace llama {

// ---------------------------------------------------------------------------
// Tokenizer 接口（所有分词器必须遵守的“总纲”）
// ---------------------------------------------------------------------------
/**
 * @brief 这是一个抽象基类（接口）。
 * 它规定了所有分词器（不管是多高级的 BPE 还是最简陋的 ASCII）都必须具备哪些能力。
 */
class ITokenizer {
 public:
  // 虚析构函数，保证通过父类指针删除子类对象时，不会发生内存泄漏
  virtual ~ITokenizer() = default;

  // 将文本编码成 token ID 数组。注意：是否加 BOS（开头标记）由具体的子类决定。
  virtual std::vector<int> Encode(const std::string& text) const = 0;

  // 将单个 token ID 解码成字符串。
  virtual std::string DecodeToken(int token) const = 0;

  // 将一串 token ID 解码成字符串。
  virtual std::string Decode(const std::vector<int>& tokens) const = 0;

  // 下面四个是只读的查询接口，用来获取词表信息
  virtual int vocab_size() const = 0; // 词表大小
  virtual int bos_id() const = 0;     // 句首标记 ID (Begin of Sentence)
  virtual int eos_id() const = 0;     // 句尾标记 ID (End of Sentence)
  virtual int unk_id() const = 0;     // 未知词标记 ID (Unknown)
};

// ---------------------------------------------------------------------------
// 玩具版 ASCII 分词器：只处理 0 到 127 的最基础字符
// ---------------------------------------------------------------------------
/**
 * @brief 青铜段位的分词器。只认最基础的英文字母和标点，遇到中文直接歇菜。
 * 适合早期用来跑通代码逻辑。
 */
class AsciiTokenizer : public ITokenizer {
 public:
  static constexpr int kVocabSize = 128; // 固定词表大小就是 128

  AsciiTokenizer() = default;

  // 下面这三个是重写（override）父类的虚函数
  std::vector<int> Encode(const std::string& text) const override;
  std::string DecodeToken(int token) const override;
  std::string Decode(const std::vector<int>& tokens) const override;

  // 直接返回写死的值
  int vocab_size() const override { return kVocabSize; }
  int bos_id() const override { return 1; }
  int eos_id() const override { return 2; }
  int unk_id() const override { return 0; }
};

// ---------------------------------------------------------------------------
// JSON 词表分词器：从外部 JSON 文件加载词表。
// 文件格式: [{"id": 0, "content": "<unk>", "special": true}, ...]
// 编码方式：贪心字符级回退（先尝试最长匹配，找不到就返回未知标记 UNK）
// ---------------------------------------------------------------------------
/**
 * @brief 白银段位的分词器。从外部 JSON 里读词表，支持最长匹配。
 */
class JsonVocabTokenizer : public ITokenizer {
 public:
  // explicit 防止隐式类型转换，要求必须显式传入路径
  explicit JsonVocabTokenizer(const std::string& vocab_path);

  std::vector<int> Encode(const std::string& text) const override;
  std::string DecodeToken(int token) const override;
  std::string Decode(const std::vector<int>& tokens) const override;

  int vocab_size() const override { return vocab_size_; }
  int bos_id() const override { return bos_id_; }
  int eos_id() const override { return eos_id_; }
  int unk_id() const override { return unk_id_; }

 private:
  // 描述词表里的一个条目
  struct VocabEntry {
    int id = 0;                 // 词的 ID
    std::string content;        // 词的内容（字符串）
    bool special = false;       // 是否是特殊标记
  };

  int vocab_size_ = 0;
  int bos_id_ = 1;
  int eos_id_ = 2;
  int unk_id_ = 0;

  // ID -> 词条（用于 Decode）
  std::vector<VocabEntry> id_to_entry_;

  // 词条内容 -> ID（用于 Encode）
  // 使用最长匹配策略：存储长度，优先尝试最长的。
  std::vector<std::pair<std::string, int>> content_to_id_;
};

// ---------------------------------------------------------------------------
// BPE 分词器（GPT-2 风格）
// 加载 vocab.json + merges.txt + special_tokens.json。
// ---------------------------------------------------------------------------
/**
 * @brief 王者段位的分词器。真正的大模型用它。严格执行 BPE 合并算法。
 */
class BpeTokenizer : public ITokenizer {
 public:
  BpeTokenizer() = default;
  ~BpeTokenizer() override = default;

  // 加载三个文件，成功返回 true
  bool Load(const std::string& vocab_path, const std::string& merges_path,
            const std::string& special_path);

  std::vector<int> Encode(const std::string& text) const override;
  std::string DecodeToken(int token) const override;
  std::string Decode(const std::vector<int>& tokens) const override;

  int vocab_size() const override {
    return static_cast<int>(id_to_token_.size());
  }
  int bos_id() const override { return bos_id_; }
  int eos_id() const override { return eos_id_; }
  int unk_id() const override { return unk_id_; }

 private:
  // 词 -> ID 的哈希字典（用于 Encode 时快速查表）
  std::unordered_map<std::string, int> vocab_;
  // ID -> 词的数组（用于 Decode 时快速查表）
  std::vector<std::string> id_to_token_;
  // 合并规则字典：(左词, 右词) -> 优先级排名
  std::map<std::pair<std::string, std::string>, int> merge_ranks_;
  
  int bos_id_ = -1;
  int eos_id_ = -1;
  int unk_id_ = -1;

  // 特殊标记列表（比如 <|im_start|>），按字符串长度降序排列，保证最长匹配优先。
  std::vector<std::pair<std::string, int>> special_tokens_;

  // 安全外衣映射：字节 -> 安全的 Unicode 字符串
  std::vector<std::string> b2u_;
  // 脱衣映射：安全的 Unicode 字符串 -> 字节
  std::unordered_map<std::string, uint8_t> u2b_;

  // 初始化上述映射字典
  void BuildByteMappings();
};

// ---------------------------------------------------------------------------
// 工厂函数（负责帮你造出具体的分词器对象）
// ---------------------------------------------------------------------------
// 如果 vocab_path 不是空的且文件存在，就加载 JsonVocabTokenizer。
// 否则，回退到最基础的 AsciiTokenizer。
std::unique_ptr<ITokenizer> CreateTokenizer(const std::string& vocab_path);

// 从 vocab.json + merges.txt + special_tokens.json 加载 BPE 分词器。
std::unique_ptr<ITokenizer> CreateBpeTokenizer(const std::string& vocab_path,
                                               const std::string& merges_path,
                                               const std::string& special_path);

}  // namespace mini_llama

#endif  // INCLUDE_MINI_LLAMA_TOKENIZER_H_