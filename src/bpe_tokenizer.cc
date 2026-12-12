// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

// BPE 分词器实现的主头文件。
// clang-format off
#include "tokenizer.h"

#include "gpt2_pretokenize.h"// clang-format on

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace llama {

// ---------------------------------------------------------------------------
// UTF-8 辅助函数
// ---------------------------------------------------------------------------

/**
 * @brief 把 Unicode 编号转成实际存储的 UTF-8 字节串（防止底层乱码）。
 */
static std::string CodepointToUtf8(char32_t cp) {
  std::string result;
  if (cp <= 0x7F) {
    result += static_cast<char>(cp);
  } else if (cp <= 0x7FF) {
    result += static_cast<char>(0xC0 | (cp >> 6));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else if (cp <= 0xFFFF) {
    result += static_cast<char>(0xE0 | (cp >> 12));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  } else {
    result += static_cast<char>(0xF0 | (cp >> 18));
    result += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
    result += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
    result += static_cast<char>(0x80 | (cp & 0x3F));
  }
  return result;
}

/**
 * @brief 从长字符串里抠出一个完整的 UTF-8 字符；如果不合法则返回空。
 */
static std::string NextUtf8Codepoint(const std::string& s, size_t& pos) {
  if (pos >= s.size()) return "";
  unsigned char first = s[pos];
  size_t len = 1;
  if ((first & 0x80) == 0) len = 1;
  else if ((first & 0xE0) == 0xC0) len = 2;
  else if ((first & 0xF0) == 0xE0) len = 3;
  else if ((first & 0xF8) == 0xF0) len = 4;
  else {
    // 非法的 UTF-8 字节，跳过一个字节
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

static std::vector<std::string> BuildBytesToUnicode() {
  std::vector<std::string> map(256);
  std::vector<int> bs;
  // 挑出可见的“好孩子”字节
  for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
  for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
  for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);

  std::vector<int> cs = bs;
  int n = 0;
  // 把不可见的“坏孩子”强行分配新编号
  for (int b = 0; b < 256; ++b) {
    if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
      bs.push_back(b);
      cs.push_back(256 + n);
      ++n;
    }
  }
  // 生成最终映射
  for (size_t i = 0; i < bs.size(); ++i) {
    map[bs[i]] = CodepointToUtf8(static_cast<char32_t>(cs[i]));
  }
  return map;
}

// ---------------------------------------------------------------------------
// 极简 JSON 数字解析辅助函数
// ---------------------------------------------------------------------------

static bool ParseJsonInt(const std::string& s, size_t& pos, int& out) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  if (pos >= s.size()) return false;
  size_t start = pos;
  if (s[pos] == '-') ++pos; // 允许负数
  while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
  if (start == pos) return false;
  try {
    out = std::stoi(s.substr(start, pos - start)); // 转成真正的整数
    return true;
  } catch (...) { return false; }
}

// 极简 JSON 字符串解析辅助函数（处理转义字符）
static bool ParseJsonString(const std::string& s, size_t& pos, std::string& out) {
  while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) ++pos;
  if (pos >= s.size() || s[pos] != '"') return false;
  ++pos; // 跳过开头的双引号
  out.clear();
  while (pos < s.size() && s[pos] != '"') {
    if (s[pos] == '\\' && pos + 1 < s.size()) {
      char esc = s[pos + 1];
      switch (esc) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': { // 处理 \uXXXX 格式的 Unicode
          if (pos + 5 < s.size()) {
            std::string hex = s.substr(pos + 2, 4);
            try {
              char32_t cp = static_cast<char32_t>(std::stoul(hex, nullptr, 16));
              out += CodepointToUtf8(cp);
            } catch (...) { out += '?'; }
            pos += 4;
          }
          break;
        }
        default: out += esc; break;
      }
      pos += 2;
    } else {
      out += s[pos];
      ++pos;
    }
  }
  if (pos < s.size() && s[pos] == '"') ++pos; // 跳过结尾双引号
  return true;
}

// ---------------------------------------------------------------------------
// BPE 分词器实现
// ---------------------------------------------------------------------------

void BpeTokenizer::BuildByteMappings() {
  b2u_ = BuildBytesToUnicode();
  u2b_.clear();
  for (int b = 0; b < 256; ++b) {
    u2b_[b2u_[b]] = static_cast<uint8_t>(b);
  }
}

/**
 * @brief 从三个外挂文件（词表、合并规则、特殊标记）加载分词器数据。
 */
bool BpeTokenizer::Load(const std::string& vocab_path,
                        const std::string& merges_path,
                        const std::string& special_path) {
  BuildByteMappings();

  // --- 1. 加载 vocab.json：{ "token": id, ... } ---
  {
    std::ifstream f(vocab_path);
    if (!f.is_open()) {
      std::cerr << "Failed to open vocab: " << vocab_path << std::endl;
      return false;
    }
    // 把整个文件一口气读进内存
    std::stringstream buf;
    buf << f.rdbuf();
    std::string content = buf.str();

    size_t pos = 0;
    while (pos < content.size() && std::isspace(static_cast<unsigned char>(content[pos]))) ++pos;
    if (pos < content.size() && content[pos] == '{') ++pos;

    // 疯狂循环解析 JSON 的键值对
    while (pos < content.size()) {
      while (pos < content.size() && std::isspace(static_cast<unsigned char>(content[pos]))) ++pos;
      if (pos < content.size() && content[pos] == '}') break;
      
      std::string key;
      if (!ParseJsonString(content, pos, key)) break;
      
      while (pos < content.size() && std::isspace(static_cast<unsigned char>(content[pos]))) ++pos;
      if (pos >= content.size() || content[pos] != ':') break;
      ++pos;
      
      int val = 0;
      if (!ParseJsonInt(content, pos, val)) break;
      
      vocab_[key] = val; // 存入字典：词 -> ID
      
      while (pos < content.size() && std::isspace(static_cast<unsigned char>(content[pos]))) ++pos;
      if (pos < content.size() && content[pos] == ',') ++pos;
    }

    if (vocab_.empty()) {
      std::cerr << "Vocab is empty" << std::endl;
      return false;
    }

    // 找出最大的 ID，方便分配反向查表数组的空间
    int max_id = 0;
    for (const auto& kv : vocab_) {
      if (kv.second > max_id) max_id = kv.second;
    }
    id_to_token_.resize(max_id + 1);
    for (const auto& kv : vocab_) {
      id_to_token_[kv.second] = kv.first; // 存入数组：ID -> 词
    }

    // 靠“长相”提取特殊标记 (如 <|im_start|>)
    for (const auto& kv : vocab_) {
      if (kv.first.size() >= 4 && kv.first.front() == '<' &&
          kv.first[1] == '|' && kv.first[kv.first.size() - 2] == '|' &&
          kv.first.back() == '>') {
        special_tokens_.push_back({kv.first, kv.second});
      }
    }
    // 按长度降序排列，保证最长匹配优先
    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) {
                return a.first.size() > b.first.size();
              });
  }

  // --- 2. 加载 merges.txt：每行 "token1 token2" ---
  {
    std::ifstream f(merges_path);
    if (!f.is_open()) {
      std::cerr << "Failed to open merges: " << merges_path << std::endl;
      return false;
    }
    std::string line;
    int rank = 0;
    while (std::getline(f, line)) {
      std::stringstream ss(line);
      std::string a, b;
      if (ss >> a >> b) {
        merge_ranks_[{a, b}] = rank++; // 排名越小，优先级越高
      }
    }
  }

  // --- 3. 加载 special_tokens.json（读 BOS/EOS/UNK 的 ID） ---
  {
    std::ifstream f(special_path);
    if (f.is_open()) {
      std::stringstream buf;
      buf << f.rdbuf();
      std::string content = buf.str();
      
      // 定义一个找数字的小 Lambda 函数
      auto find_int = [&](const std::string& key) -> int {
        size_t p = content.find('"' + key + '"');
        if (p == std::string::npos) return -1;
        p = content.find(':', p);
        if (p == std::string::npos) return -1;
        size_t start = p + 1;
        while (start < content.size() && std::isspace(static_cast<unsigned char>(content[start]))) ++start;
        size_t end = start;
        while (end < content.size() && (std::isdigit(static_cast<unsigned char>(content[end])) || content[end] == '-')) ++end;
        if (start == end) return -1;
        try {
          return std::stoi(content.substr(start, end - start));
        } catch (...) { return -1; }
      };
      
      bos_id_ = find_int("bos_id");
      eos_id_ = find_int("eos_id");
      unk_id_ = find_int("unk_id");
    }
  }

  std::cout << "BPE tokenizer loaded: vocab=" << vocab_.size()
            << " merges=" << merge_ranks_.size() << " bos=" << bos_id_
            << " eos=" << eos_id_ << " unk=" << unk_id_ << std::endl;
  return true;
}

/**
 * @brief 核心编码：把文字变数字 ID（特殊拦截 + 穿外衣 + BPE合并 + 查表）。
 */
std::vector<int> BpeTokenizer::Encode(const std::string& text) const {
  if (text.empty()) return {};

  std::vector<int> result;
  size_t pos = 0;

  while (pos < text.size()) {
    // 1. 尝试匹配特殊标记（最长匹配）
    bool matched = false;
    for (const auto& st : special_tokens_) {
      const std::string& token_str = st.first;
      if (pos + token_str.size() <= text.size() &&
          std::memcmp(text.data() + pos, token_str.data(), token_str.size()) == 0) {
        result.push_back(st.second);
        pos += token_str.size();
        matched = true;
        break;
      }
    }
    if (matched) continue; // 是特殊标记，直接跳过 BPE

    // 2. 划分普通文本段（找下一个特殊标记在哪）
    size_t end = text.size();
    for (const auto& st : special_tokens_) {
      size_t p = text.find(st.first, pos);
      if (p != std::string::npos && p < end) {
        end = p;
      }
    }

    std::string segment = text.substr(pos, end - pos);
    pos = end;

    // 3. 按 GPT-2 正则预分词：BPE 只在片段内部合并
    std::vector<std::string> pretokens;
    SplitGpt2Pretokens(segment, pretokens);

    for (const std::string& piece : pretokens) {
      // 4. 转换文本为初始词块（字节 -> Unicode 映射）
      std::vector<std::string> word;
      bool bad_byte = false;
      for (unsigned char c : piece) {
        if (c >= b2u_.size()) {
          std::cerr << "ERROR: byte " << static_cast<int>(c) << " >= b2u_ size "
                    << b2u_.size() << "\n";
          bad_byte = true;
          break;
        }
        word.push_back(b2u_[c]);
      }
      if (bad_byte) return {};

      // 5. 应用 BPE 合并
      while (word.size() > 1) {
        int best_rank = std::numeric_limits<int>::max();
        size_t best_idx = word.size();  // 无效索引

        // 扫视相邻碎片，找最优合并
        for (size_t i = 0; i + 1 < word.size(); ++i) {
          auto it = merge_ranks_.find({word[i], word[i + 1]});
          if (it != merge_ranks_.end() && it->second < best_rank) {
            best_rank = it->second;
            best_idx = i;
          }
        }

        if (best_idx >= word.size()) break;  // 没有能合并的了

        // 执行合并
        word[best_idx] += word[best_idx + 1];
        word.erase(word.begin() + best_idx + 1);
      }

      // 6. 映射为 token ID
      for (const auto& w : word) {
        auto it = vocab_.find(w);
        if (it != vocab_.end()) {
          result.push_back(it->second);
        } else {
          result.push_back(unk_id_);
        }
      }
    }
  }

  return result;
}

/**
 * @brief 解码单个 ID 为词（未脱外衣）。
 */
std::string BpeTokenizer::DecodeToken(int token) const {
  if (token >= 0 && token < static_cast<int>(id_to_token_.size())) {
    return id_to_token_[token];
  }
  return "";
}

/**
 * @brief 解码一串 ID 为最终文本（脱掉安全外衣）。
 */
std::string BpeTokenizer::Decode(const std::vector<int>& tokens) const {
  // 1. 把 ID 换成词并拼接
  std::string text;
  for (int id : tokens) {
    if (id >= 0 && id < static_cast<int>(id_to_token_.size())) {
      text += id_to_token_[id];
    }
  }

  // 2. 转换 Unicode 字符回原始字节
  std::string result;
  size_t pos = 0;
  while (pos < text.size()) {
    size_t start = pos;
    std::string cp = NextUtf8Codepoint(text, pos);
    if (cp.empty()) {
      if (pos == start) ++pos; // 非法 UTF-8，跳过
      continue;
    }
    auto it = u2b_.find(cp);
    if (it != u2b_.end()) {
      result += static_cast<char>(it->second); // 脱外衣
    } else {
      // 不是字节 token，原样保留（标准 BPE 不会发生）
      result += cp;
    }
  }

  return result;
}

// ---------------------------------------------------------------------------
// 工厂函数
// ---------------------------------------------------------------------------

std::unique_ptr<ITokenizer> CreateBpeTokenizer(
    const std::string& vocab_path, const std::string& merges_path,
    const std::string& special_path) {
  auto tok = std::make_unique<BpeTokenizer>();
  if (tok->Load(vocab_path, merges_path, special_path)) {
    return tok;
  }
  return nullptr;
}

}  // namespace mini_llama