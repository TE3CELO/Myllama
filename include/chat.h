// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#ifndef INCLUDE_MINI_LLAMA_CHAT_H_
#define INCLUDE_MINI_LLAMA_CHAT_H_

#include <string>

namespace llama {

// 一条聊天消息。
// role 目前只认 "system" / "user" / "assistant"（PromptBuilder 里按这三个分支拼提示词）。
struct ChatMessage {
  std::string role;
  std::string content;
};

}  // namespace llama

#endif  // INCLUDE_MINI_LLAMA_CHAT_H_
