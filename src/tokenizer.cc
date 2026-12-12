// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "tokenizer.h"

#include <string>
#include <vector>

namespace llama {

/**
 * @brief 编码函数：把人类输入的纯英文字符串，转换成数字 ID 列表。
 */
std::vector<int> AsciiTokenizer::Encode(const std::string& text) const {
  std::vector<int> tokens;
  // 1. 强制在最前面塞入 BOS (句首标记)，ID 固定为 1
  tokens.push_back(bos_id()); 
  
  // 2. 遍历字符串里的每一个字节（因为 ASCII 字符刚好占 1 个字节）
  for (unsigned char c : text) {
    int id = static_cast<int>(c); // 直接把字符的底层数值（ASCII码）当成 ID
    
    // 3. 判断这个 ID 是否超出了我们这个小词表的范围（0-127）
    if (id >= kVocabSize) {
      // 如果超出了（比如碰到了中文或特殊符号），就塞入未知标记 UNK (ID 0)
      tokens.push_back(unk_id());
    } else {
      // 如果在范围内，直接把这个 ASCII 码塞进结果列表
      tokens.push_back(id);
    }
  }
  return tokens;
}

/**
 * @brief 解码单个数字：把一个 ID 变回对应的字符串。
 */
std::string AsciiTokenizer::DecodeToken(int token) const {
  // 如果碰到的 ID 是特殊标记，直接返回它们的名字标签
  if (token == bos_id()) {
    return "<bos>";
  }
  if (token == eos_id()) {
    return "<eos>";
  }
  if (token == unk_id()) {
    return "<unk>";
  }
  
  // 如果数字超出了词表范围（大于等于 128），依然当做未知词处理
  if (token >= kVocabSize) {
    return "<unk>";
  }
  
  // 过滤掉不可见的控制字符（比如换行符 10、制表符 9、删除键 127）
  if (token < 32 || token == 127) {
    // 控制字符：表示为空（防止打印时导致控制台乱码）
    return "";
  }
  
  // 正常的可见字符，直接把数字强转成一个单字节的字符串返回（比如 65 变回 "A"）
  return std::string(1, static_cast<char>(token));
}

/**
 * @brief 解码一串数字：把模型吐出的一长串 ID，拼回人类能看懂的句子。
 */
std::string AsciiTokenizer::Decode(const std::vector<int>& tokens) const {
  std::string result;
  // 遍历这一串数字，挨个调用上面的 DecodeToken 进行转换
  for (int token : tokens) {
    result += DecodeToken(token); // 把转换出来的字符拼接到结果里
  }
  return result;
}

}  // namespace mini_llama