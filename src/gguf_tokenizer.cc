// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "gguf_tokenizer.h"
#include "gguf.h"
#include "gpt2_pretokenize.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <vector>



namespace llama {

// ---------------------------------------------------------------------------
// UTF-8 辅助函数（与 bpe_tokenizer.cc 中的实现相同）
// ---------------------------------------------------------------------------

/**
 * @brief 把 Unicode 编号（码点）转换成电脑里实际存储的 UTF-8 字节串。
 */
static std::string CodepointToUtf8(char32_t cp) {
  std::string result;
  if (cp <= 0x7F) { // 1字节：英文字母、数字等
    result += static_cast<char>(cp);
  } else if (cp <= 0x7FF) { // 2字节：部分欧洲字符
    result += static_cast<char>(0xC0 | (cp >> 6));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp <= 0xFFFF) { // 3字节：绝大多数汉字、日文等
    result += static_cast<char>(0xE0 | (cp >> 12));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else { // 4字节：Emoji 表情等
    result += static_cast<char>(0xF0 | (cp >> 18));
    result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return result;
}

/**
 * @brief 从长字符串里抠出一个完整的 UTF-8 字符。
 * 根据第一个字节的最高位，判断这个字占 1 到 4 个字节。
 * @param pos 当前读到的位置，抠完后 pos 会自动加上该字符的长度。
 */
static std::string NextUtf8Codepoint(const std::string& s, size_t& pos) {
  if (pos >= s.size()) {
    return "";
  }
  unsigned char first = s[pos];
  size_t len = 1;
  if ((first & 0x80) == 0) {
    len = 1;
  } else if ((first & 0xE0) == 0xC0) {
    len = 2;
  } else if ((first & 0xF0) == 0xE0) {
    len = 3;
  } else if ((first & 0xF8) == 0xF0) {
    len = 4;
  } else {
    // 非法 UTF-8 字节，跳过一个字节
    ++pos;
    return "";
  }
  if (pos + len > s.size()) {
    ++pos;
    return "";
  }
  std::string result = s.substr(pos, len);
  pos += len;
  return result;
}

// ---------------------------------------------------------------------------
// GPT-2 字节到 Unicode 的映射（穿安全外衣）
// ---------------------------------------------------------------------------

/**
 * @brief 核心工程魔法：把 0-255 共 256 个底层字节，映射成 256 个安全的、可见的 Unicode 字符。
 * 这样做的目的是避免 BPE 算法处理到不可见的控制字符（如换行符、空字符）时出现 Bug。
 */
static std::vector<std::string> BuildBytesToUnicode() {
  std::vector<std::string> map(256);

  std::vector<int> bs; // 存原始字节（好孩子）
  // 挑出可见的、安全的标点和英文字符
  for (int c = '!'; c <= '~'; ++c) {
    bs.push_back(c);
  }
  for (int c = 0xA1; c <= 0xAC; ++c) {
    bs.push_back(c);
  }
  for (int c = 0xAE; c <= 0xFF; ++c) {
    bs.push_back(c);
  }

  std::vector<int> cs = bs; // 存对应的安全字符编号
  int n = 0;
  // 遍历所有 256 个字节，把剩下的坏孩子挑出来
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);           // 把坏孩子也加进队列
      cs.push_back(256 + n);     // 给坏孩子分配一个新编号（256, 257...）
      ++n;
    }
  }

  // 把新编号转换成实际可见的字符，存入字典
  for (size_t i = 0; i < bs.size(); ++i) {
    map[bs[i]] = CodepointToUtf8(static_cast<char32_t>(cs[i]));
  }
  return map;
}

// ---------------------------------------------------------------------------
// GgufTokenizer 实现
// ---------------------------------------------------------------------------

/**
 * @brief 构建双向映射表：字节->安全字符 (b2u_)，安全字符->字节 (u2b_)。
 */
void GgufTokenizer::BuildByteMappings() {
  b2u_ = BuildBytesToUnicode();
  u2b_.clear();
  for (int b = 0; b < 256; ++b) {
    u2b_[b2u_[b]] = static_cast<uint8_t>(b);
  }
}

/**
 * @brief 从 GGUF 文件加载 Tokenizer 所需的所有数据。
 */
bool GgufTokenizer::Load(const std::string& gguf_path) {
  // 先清空所有成员变量，防止上一次加载残留的数据影响
  vocab_.clear();
  id_to_token_.clear();
  merge_ranks_.clear();
  special_tokens_.clear();
  bos_id_ = -1;
  eos_id_ = -1;
  unk_id_ = -1;

  BuildByteMappings();

  // 1. 读取词表 (token pieces)
  std::vector<std::string> tokens;
  if (!GgufGetMetadataStringArray(gguf_path, "tokenizer.ggml.tokens", tokens)) {
    std::cerr << "GGUF missing tokenizer.ggml.tokens" << std::endl;
    return false;
  }

  // 2. 读取词的类型（用来识别哪些是特殊/控制标记）
  std::vector<int64_t> token_types;  // GGUF 里是 array[int32]，查询接口统一按 int64 返回
  bool has_token_types = GgufGetMetadataIntArray(
      gguf_path, "tokenizer.ggml.token_type", token_types);

  // 3. 建立双向查表：词 -> ID，以及 ID -> 词
  id_to_token_.resize(tokens.size());
  for (size_t i = 0; i < tokens.size(); ++i) {
    vocab_[tokens[i]] = static_cast<int>(i);
    id_to_token_[i] = tokens[i];
  }

  // 4. 根据 type==3 挑出特殊标记（如 <|im_start|>）
  if (has_token_types && token_types.size() == tokens.size()) {
    for (size_t i = 0; i < tokens.size(); ++i) {
      if (token_types[i] == 3) {
        special_tokens_.push_back({tokens[i], static_cast<int>(i)});
      }
    }
  }
  // 极其重要：按字符串长度从长到短排序，保证匹配时长的优先（防呆）
  std::sort(special_tokens_.begin(), special_tokens_.end(),
            [](const auto& a, const auto& b) {
              return a.first.size() > b.first.size();
            });

  // 5. 读取合并规则
  std::vector<std::string> merges;
  if (GgufGetMetadataStringArray(gguf_path, "tokenizer.ggml.merges", merges)) {
    for (int rank = 0; rank < static_cast<int>(merges.size()); ++rank) {
      const std::string& m = merges[rank];
      size_t space_pos = m.find(' '); // 规则是用空格隔开的两个词
      if (space_pos == std::string::npos) {
        continue;
      }
      std::string left = m.substr(0, space_pos);
      std::string right = m.substr(space_pos + 1);
      merge_ranks_[{left, right}] = rank; // 排名越小，优先级越高
    }
  }

  // 6. 读取 BOS / EOS 的 ID
  int64_t bos = -1, eos = -1;
  if (GgufGetMetadataInt(gguf_path, "tokenizer.ggml.bos_token_id", bos)) {
    bos_id_ = static_cast<int>(bos);
  }
  if (GgufGetMetadataInt(gguf_path, "tokenizer.ggml.eos_token_id", eos)) {
    eos_id_ = static_cast<int>(eos);
  }

  // 读取未知词标记 ID（某些 GGUF 分词器可选）
  int64_t unk = -1;
  if (GgufGetMetadataInt(gguf_path, "tokenizer.ggml.unknown_token_id", unk)) {
    unk_id_ = static_cast<int>(unk);
  }

  // 打印加载结果
  std::cout << "GGUF tokenizer loaded: vocab=" << vocab_.size()
            << " merges=" << merge_ranks_.size()
            << " special=" << special_tokens_.size() << " bos=" << bos_id_
            << " eos=" << eos_id_ << " unk=" << unk_id_ << std::endl;
  return true;
}

/**
 * @brief 核心方法：把人类输入的文本编码成 token ID 数组。
 */
std::vector<int> GgufTokenizer::Encode(const std::string& text) const {
  if (text.empty()) {
    return {};
  }

  std::vector<int> result;
  size_t pos = 0; // 游标：当前扫描到文本的第几个字节

  while (pos < text.size()) {
    // 第一步：尝试匹配特殊标记（最长匹配优先）
    bool matched = false;
    for (const auto& st : special_tokens_) {
      const std::string& token_str = st.first;
      // 内存比对，看当前位置的文本是否和特殊标记一模一样
      if (pos + token_str.size() <= text.size() &&
          std::memcmp(text.data() + pos, token_str.data(), token_str.size()) ==
              0) {
        result.push_back(st.second); // 命中了，直接把特殊标记的 ID 塞进结果
        pos += token_str.size();     // 游标跳过这段特殊标记
        matched = true;
        break;
      }
    }
    if (matched) {
      continue; // 如果切走了特殊标记，直接进入下一次循环（跳过 BPE）
    }

    // 第二步：划分普通文本段（找下一个特殊标记在哪）
    size_t end = text.size(); // 默认终点是结尾
    for (const auto& st : special_tokens_) {
      size_t p = text.find(st.first, pos); // 从当前位置往后找特殊标记
      if (p != std::string::npos && p < end) {
        end = p; // 如果找到了，就把那个位置当作普通文本的终点
      }
    }

    // 切下这段绝对安全的普通文本，并把游标移到终点
    std::string segment = text.substr(pos, end - pos);
    pos = end;

    // 第三步：按 GPT-2 正则做预分词，得到若干片段
    // 关键：BPE 合并必须只在片段内部进行。整段直接合并会把 " of" 和 " France"
    // 粘到一起，切出来的 token 和模型训练时不一致，生成结果就会是乱的。
    std::vector<std::string> pretokens;
    SplitGpt2Pretokens(segment, pretokens);

    for (const std::string& piece : pretokens) {
      // 第四步：给片段穿安全外衣 (字节 -> Unicode 映射)
      std::vector<std::string> word;
      bool bad_byte = false;
      for (unsigned char c : piece) {
        if (c >= b2u_.size()) {
          std::cerr << "ERROR: byte " << static_cast<int>(c) << " >= b2u_ size "
                    << b2u_.size() << "\n";
          bad_byte = true;
          break;
        }
        word.push_back(b2u_[c]); // 把每个底层字节查表换成安全字符
      }
      if (bad_byte) return {};

      // 第五步：执行 BPE 合并（只在这个片段内部）
      while (word.size() > 1) {
        int best_rank = std::numeric_limits<int>::max(); // 初始化最优排名为最大整数
        size_t best_idx = word.size();                   // 初始化最优位置为无效索引

        // 扫视所有相邻的碎片对
        for (size_t i = 0; i + 1 < word.size(); ++i) {
          auto it = merge_ranks_.find({word[i], word[i + 1]});
          // 如果能合并，并且排名比当前 best_rank 更小（优先级更高）
          if (it != merge_ranks_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = i;
          }
        }

        if (best_idx >= word.size()) {
          break; // 如果扫了一圈都没找到能合并的，跳出循环
        }

        // 执行合并：把右边的碎片拼到左边，并删掉右边的
        word[best_idx] += word[best_idx + 1];
        word.erase(word.begin() + static_cast<std::ptrdiff_t>(best_idx) + 1);
      }

      // 第六步：合并完的碎片，查词表换成数字 ID
      for (const auto& w : word) {
        auto it = vocab_.find(w);
        if (it != vocab_.end()) {
          result.push_back(it->second); // 查到了，塞入 ID
        } else {
          result.push_back(unk_id_);    // 没查到，塞入 UNK 未知标记 ID
        }
      }
    }
  }

  return result;
}

/**
 * @brief 把单个 token ID 解码成字符串（仅返回词表中的原始字符串，未脱外衣）。
 */
std::string GgufTokenizer::DecodeToken(int token) const {
  if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
    return id_to_token_[token];
  }
  return "";
}

/**
 * @brief 把一串 token ID 解码成人类可读的最终文本（脱掉安全外衣）。
 */
std::string GgufTokenizer::Decode(const std::vector<int>& tokens) const {
  // 第一步：把所有 ID 换成词，拼成一长串字符串
  std::string text;
  for (int id : tokens) {
    if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
      text += id_to_token_[id];
    }
  }

  // 第二步：脱外衣（Unicode 字符 -> 原始字节）
  std::string result;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t start = pos;
    std::string cp = NextUtf8Codepoint(text, pos); // 抠出一个完整的字符
    if (cp.empty()) {
      if (pos == start) {
        ++pos;
      }
      continue;
    }
    auto it = u2b_.find(cp); // 去反向字典查
    if (it != u2b_.end()) {
      result += static_cast<char>(it->second); // 查到了，还原成原始字节
    } else {
      result += cp; // 普通字符（不需要脱外衣的），原样保留
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// 工厂函数
// ---------------------------------------------------------------------------

/**
 * @brief 创建并加载 GgufTokenizer 对象。成功返回指针，失败返回 nullptr。
 */
std::unique_ptr<ITokenizer> CreateGgufTokenizer(const std::string& gguf_path) {
  auto tok = std::make_unique<GgufTokenizer>();
  if (tok->Load(gguf_path)) {
    return tok;
  }
  return nullptr;
}

}  // namespace mini_llama