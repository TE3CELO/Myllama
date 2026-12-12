// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_GPT2_PRETOKENIZE_H_
#define INCLUDE_MINI_LLAMA_GPT2_PRETOKENIZE_H_

#include <string>
#include <vector>

namespace llama {

// GPT-2 的预分词正则（Qwen2 用的就是这一套）：
//   's | 't | 're | 've | 'm | 'll | 'd
//   | ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+
//   | \s+(?!\S) | \s+
//
// 为什么必须有这一步：BPE 合并规则是在"片段"内部生效的，直接对整句做字节级合并，
// 会把 " of" 和 " France" 粘成一个片段的候选，切出来的 token 与模型训练时不一致，
// 结果就是生成的文本是乱的。
//
// 说明：这里用"非 ASCII 字节都算字母"来近似 \p{L}，对中英文混排够用；
// 严格的 Unicode 分类需要引入字符表，暂时不值得。
void SplitGpt2Pretokens(const std::string& text, std::vector<std::string>& out);

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_GPT2_PRETOKENIZE_H_
