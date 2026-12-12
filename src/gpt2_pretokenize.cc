// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "gpt2_pretokenize.h"

#include <cctype>
#include <cstddef>
#include <cstring>

namespace llama {
namespace {

enum class CharClass { kLetter, kDigit, kSpace, kOther };

// 读一个 UTF-8 字符并分类。多字节字符一律当"字母"（CJK、emoji 都归到这类）。
CharClass Classify(const std::string& s, size_t pos, size_t* len) {
  const unsigned char c = static_cast<unsigned char>(s[pos]);
  *len = 1;
  if (c < 0x80) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f') {
      return CharClass::kSpace;
    }
    if (std::isdigit(c) != 0) return CharClass::kDigit;
    if (std::isalpha(c) != 0) return CharClass::kLetter;
    return CharClass::kOther;
  }
  if ((c & 0xE0) == 0xC0) {
    *len = 2;
  } else if ((c & 0xF0) == 0xE0) {
    *len = 3;
  } else if ((c & 0xF8) == 0xF0) {
    *len = 4;
  }
  if (pos + *len > s.size()) *len = 1;  // 截断的 UTF-8，按单字节处理
  return CharClass::kLetter;
}

bool StartsWith(const std::string& s, size_t pos, const char* lit) {
  const size_t n = std::strlen(lit);
  return pos + n <= s.size() && s.compare(pos, n, lit) == 0;
}

// 从 pos 开始，取一段连续的同类型字符（不含前导空格）
size_t ScanRun(const std::string& s, size_t pos, CharClass want) {
  size_t i = pos;
  while (i < s.size()) {
    size_t len = 1;
    const CharClass cls = Classify(s, i, &len);
    if (cls != want) break;
    i += len;
  }
  return i;
}

}  // namespace

void SplitGpt2Pretokens(const std::string& text, std::vector<std::string>& out) {
  static const char* kContractions[] = {"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"};

  size_t i = 0;
  const size_t n = text.size();
  while (i < n) {
    // 1) 缩写：'s / 't / 're ...
    bool contraction = false;
    for (const char* c : kContractions) {
      if (StartsWith(text, i, c)) {
        const size_t len = std::strlen(c);
        out.push_back(text.substr(i, len));
        i += len;
        contraction = true;
        break;
      }
    }
    if (contraction) continue;

    // 2) " ?字母+"  3) " ?数字+"  4) " ?其它非空白"+ —— 共同点是允许最多一个前导空格
    size_t start = i;
    size_t p = i;
    size_t len = 1;
    if (Classify(text, p, &len) == CharClass::kSpace && len == 1 && p + 1 < n) {
      size_t next_len = 1;
      const CharClass next_cls = Classify(text, p + 1, &next_len);
      if (next_cls == CharClass::kLetter || next_cls == CharClass::kDigit ||
          next_cls == CharClass::kOther) {
        p += 1;  // 吞掉这个空格（它属于后面的词）
      }
    }

    size_t q = p;
    size_t qlen = 1;
    const CharClass cls = Classify(text, q, &qlen);
    if (cls != CharClass::kSpace) {
      const size_t end = ScanRun(text, q, cls);
      if (end > q) {
        out.push_back(text.substr(start, end - start));
        i = end;
        continue;
      }
    }

    // 5) 空白段：\s+(?!\S) —— 如果后面还有非空白，则整段里最后一个空白留给后面的词
    const size_t ws_end = ScanRun(text, i, CharClass::kSpace);
    if (ws_end > i) {
      if (ws_end < n && ws_end - i > 1) {
        out.push_back(text.substr(i, ws_end - i - 1));
        i = ws_end - 1;
      } else {
        out.push_back(text.substr(i, ws_end - i));
        i = ws_end;
      }
      continue;
    }

    // 兜底：单个字符前进，避免死循环
    size_t step = 1;
    Classify(text, i, &step);
    out.push_back(text.substr(i, step));
    i += step;
  }
}

}  // namespace llama
