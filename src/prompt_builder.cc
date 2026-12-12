// Copyright (c) 2026 yus3nable
// SPDX-License-Identifier: MIT

#include "prompt_builder.h"

#include <cctype>
#include <stack>
#include <string>
#include <vector>

#include "gguf.h"

namespace llama {

// ===========================================================================
// 用于聊天模板的极简 Jinja2 模板引擎
// ===========================================================================

namespace {

// 👉 上下文环境：相当于一个“案卷袋”，装着执行模板时需要的所有状态数据
struct EvalContext {
  const std::vector<ChatMessage>* messages = nullptr; // 所有的聊天记录
  const ChatMessage* current_message = nullptr;       // 当前正在处理的那条聊天记录
  size_t message_index = 0;                           // 当前处理到第几条记录了
  bool add_generation_prompt = false;                 // 是否要在末尾添加“请回复”的提示语
};

// 去除字符串首尾的空白字符
static std::string Trim(const std::string& s) {
  size_t a = 0;
  while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
    ++a;
  }
  size_t b = s.size();
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
    --b;
  }
  return s.substr(a, b - a);
}

// 剥离 Jinja2 的修剪标记（如 {%- xxx -%} 中的减号）
static std::string StripJinjaTrimMarkers(const std::string& raw) {
  std::string value = Trim(raw);
  if (!value.empty() && value.front() == '-') {
    value = Trim(value.substr(1)); // 去掉开头的减号并清理空格
  }
  if (!value.empty() && value.back() == '-') {
    value.pop_back();              // 去掉结尾的减号
    value = Trim(value);
  }
  return value;
}

// 对 Jinja2 表达式求值（支持字符串字面量、变量、下标访问、+ 号拼接）
static std::string EvalExpr(const std::string& expr_raw,
                            const EvalContext& ctx) {
  std::string expr = Trim(expr_raw);
  if (expr.empty()) {
    return "";
  }

  // 处理使用 + 号拼接的字符串
  std::vector<std::string> parts; // 存放拆解出的每一部分字符串
  size_t pos = 0;
  while (pos < expr.size()) {
    // 跳过空格
    while (pos < expr.size() &&
           std::isspace(static_cast<unsigned char>(expr[pos]))) {
      ++pos;
    }
    if (pos >= expr.size()) {
      break;
    }

    // 处理字符串字面量（被单引号包围的）
    if (expr[pos] == '\'') {
      ++pos;
      std::string lit;
      while (pos < expr.size() && expr[pos] != '\'') {
        // 处理 '\n' / '\t' 之类的转义：Qwen2 的模板里就有 '<|im_start|>system\n'
        if (expr[pos] == '\\' && pos + 1 < expr.size()) {
          const char esc = expr[pos + 1];
          switch (esc) {
            case 'n': lit += '\n'; break;
            case 't': lit += '\t'; break;
            case 'r': lit += '\r'; break;
            case '\\': lit += '\\'; break;
            case '\'': lit += '\''; break;
            case '"': lit += '"'; break;
            default: lit += esc; break;
          }
          pos += 2;
          continue;
        }
        lit += expr[pos];
        ++pos;
      }
      if (pos < expr.size() && expr[pos] == '\'') {
        ++pos;
      }
      parts.push_back(lit);
    } else {
      // 读取一个 token（变量名、数字或访问链）
      size_t start = pos;
      while (pos < expr.size() && expr[pos] != '+' && expr[pos] != '\'') {
        if (expr[pos] == '[') {
          // 吞掉中括号里的内容 [...]
          ++pos;
          while (pos < expr.size() && expr[pos] != ']') {
            ++pos;
          }
          if (pos < expr.size()) {
            ++pos;
          }
        } else if (expr[pos] == '.') {
          // 吞掉点号后面的内容 .xxx
          ++pos;
          while (pos < expr.size() &&
                 !std::isspace(static_cast<unsigned char>(expr[pos])) &&
                 expr[pos] != '+' && expr[pos] != '\'' && expr[pos] != '[' &&
                 expr[pos] != '.') {
            ++pos;
          }
        } else {
          ++pos;
        }
      }
      std::string token = Trim(expr.substr(start, pos - start));
      if (!token.empty()) {
        // 👉 核心逻辑：识别 token 并替换成真实数据
        if (token == "add_generation_prompt") {
          parts.push_back(ctx.add_generation_prompt ? "true" : "false");
        } else if (token == "message['role']" || token == "message[\"role\"]") {
          parts.push_back(ctx.current_message ? ctx.current_message->role : "");
        } else if (token == "message['content']" ||
                   token == "message[\"content\"]") {
          parts.push_back(ctx.current_message ? ctx.current_message->content
                                              : "");
        } else if (token.find("messages[") == 0) {
          // 处理 messages[0]['role'] 这种写法
          size_t close = token.find(']');
          if (close != std::string::npos && close + 1 < token.size() &&
              token[close + 1] == '[') {
            std::string idx_str = Trim(token.substr(9, close - 9));
            std::string key;
            size_t key_start = close + 2;
            size_t key_end = token.find(']', key_start);
            if (key_end != std::string::npos) {
              key = token.substr(key_start, key_end - key_start);
              // 去除引号
              if ((key.front() == '\'' && key.back() == '\'') ||
                  (key.front() == '"' && key.back() == '"')) {
                key = key.substr(1, key.size() - 2);
              }
            }
            try {
              int idx = std::stoi(idx_str);
              if (ctx.messages && idx >= 0 &&
                  idx < static_cast<int>(ctx.messages->size())) {
                const ChatMessage& msg = (*ctx.messages)[idx];
                if (key == "role") {
                  parts.push_back(msg.role);
                } else if (key == "content") {
                  parts.push_back(msg.content);
                } else {
                  parts.push_back("");
                }
              } else {
                parts.push_back("");
              }
            } catch (...) {
              parts.push_back("");
            }
          } else {
            parts.push_back("");
          }
        } else if (token == "loop.first") {
          parts.push_back(ctx.message_index == 0 ? "true" : "false");
        } else {
          parts.push_back("");
        }
      }
    }

    // 跳过 + 号
    while (pos < expr.size() &&
           std::isspace(static_cast<unsigned char>(expr[pos]))) {
      ++pos;
    }
    if (pos < expr.size() && expr[pos] == '+') {
      ++pos;
    }
  }

  // 拼接所有部分
  std::string result;
  for (const auto& p : parts) {
    result += p;
  }
  return result;
}

// 对 Jinja2 条件表达式求值
static bool EvalCondition(const std::string& cond_raw, const EvalContext& ctx) {
  std::string cond = Trim(cond_raw);
  if (cond.empty()) {
    return false;
  }

  // 处理 'and' (逻辑与)
  size_t and_pos = cond.find(" and ");
  while (and_pos != std::string::npos) {
    std::string left = Trim(cond.substr(0, and_pos));
    std::string right = Trim(cond.substr(and_pos + 5));
    return EvalCondition(left, ctx) && EvalCondition(right, ctx);
  }

  // 处理 'or' (逻辑或)
  size_t or_pos = cond.find(" or ");
  while (or_pos != std::string::npos) {
    std::string left = Trim(cond.substr(0, or_pos));
    std::string right = Trim(cond.substr(or_pos + 4));
    return EvalCondition(left, ctx) || EvalCondition(right, ctx);
  }

  // 处理 == 和 !=
  size_t neq_pos = cond.find(" != ");
  if (neq_pos != std::string::npos) {
    std::string left = EvalExpr(cond.substr(0, neq_pos), ctx);
    std::string right = EvalExpr(cond.substr(neq_pos + 4), ctx);
    return left != right;
  }
  size_t eq_pos = cond.find(" == ");
  if (eq_pos != std::string::npos) {
    std::string left = EvalExpr(cond.substr(0, eq_pos), ctx);
    std::string right = EvalExpr(cond.substr(eq_pos + 4), ctx);
    return left == right;
  }

  // 单个变量
  std::string val = EvalExpr(cond, ctx);
  if (val == "true" || val == "True") {
    return true;
  }
  if (val == "false" || val == "False") {
    return false;
  }
  return !val.empty();
}

// 模板指令结构体（相当于汇编语言的一条指令）
struct Instr {
  enum Type { kText, kOutput, kIf, kEndIf, kFor, kEndFor } type;
  std::string text;  // 文本内容，或 OUTPUT/IF/FOR 的表达式
  size_t jump = 0;   // 用于 IF 和 ENDFOR 的跳跃目标索引
};

// For 循环的栈帧（用来记录当前循环的状态）
struct ForFrame {
  size_t pc = 0;     // FOR 指令在数组中的位置
  size_t index = 0;  // 当前循环到了第几次
};

// 将 Jinja2 模板字符串编译成指令序列
static std::vector<Instr> CompileTemplate(const std::string& tmpl) {
  std::vector<Instr> instrs;     // 存放编译后的指令
  std::stack<size_t> if_stack;   // 用来匹配 if 和 endif
  std::stack<size_t> for_stack;  // 用来匹配 for 和 endfor

  size_t pos = 0;
  while (pos < tmpl.size()) {
    if (pos + 1 < tmpl.size() && tmpl[pos] == '{' && tmpl[pos + 1] == '%') {
      // 遇到 Jinja2 语句块 {% ... %}
      pos += 2;
      size_t end = tmpl.find("%}", pos);
      if (end == std::string::npos) {
        break;
      }
      std::string stmt = StripJinjaTrimMarkers(tmpl.substr(pos, end - pos));
      pos = end + 2;

      if (stmt.rfind("for ", 0) == 0) {
        // 编译 {% for message in messages %}
        instrs.push_back({Instr::kFor, stmt});
        for_stack.push(instrs.size() - 1); // 记住这条 FOR 指令的位置
      } else if (stmt == "endfor") {
        // 编译 {% endfor %}
        if (for_stack.empty()) {
          continue;
        }
        size_t for_pc = for_stack.top();
        for_stack.pop();
        instrs.push_back({Instr::kEndFor, "", for_pc});
        instrs[for_pc].jump =
            instrs.size();  // 循环结束后，跳到 ENDFOR 之后的位置
      } else if (stmt.rfind("if ", 0) == 0) {
        // 编译 {% if cond %}
        instrs.push_back({Instr::kIf, stmt.substr(3)});
        if_stack.push(instrs.size() - 1);
      } else if (stmt == "endif") {
        // 编译 {% endif %}
        if (if_stack.empty()) {
          continue;
        }
        size_t if_pc = if_stack.top();
        if_stack.pop();
        instrs.push_back({Instr::kEndIf, "", 0});
        instrs[if_pc].jump =
            instrs.size();  // 如果条件为假，直接跳到 ENDIF 之后的位置
      }
    } else if (pos + 1 < tmpl.size() && tmpl[pos] == '{' &&
               tmpl[pos + 1] == '{') {
      // 遇到 Jinja2 表达式 {{ ... }}
      pos += 2;
      size_t end = tmpl.find("}}", pos);
      if (end == std::string::npos) {
        break;
      }
      std::string expr = StripJinjaTrimMarkers(tmpl.substr(pos, end - pos));
      pos = end + 2;
      instrs.push_back({Instr::kOutput, expr}); // 编译成输出指令
    } else {
      // 遇到普通文本
      size_t end = pos;
      while (end < tmpl.size() &&
             !(tmpl[end] == '{' && end + 1 < tmpl.size() &&
               (tmpl[end + 1] == '%' || tmpl[end + 1] == '{'))) {
        ++end;
      }
      std::string text = tmpl.substr(pos, end - pos);
      pos = end;
      if (!text.empty()) {
        instrs.push_back({Instr::kText, text}); // 编译成纯文本指令
      }
    }
  }

  // 处理未闭合的 if 和 for，把它们的 jump 指向末尾
  while (!if_stack.empty()) {
    instrs[if_stack.top()].jump = instrs.size();
    if_stack.pop();
  }

  while (!for_stack.empty()) {
    instrs[for_stack.top()].jump = instrs.size();
    for_stack.pop();
  }

  return instrs;
}

// 执行编译好的模板指令
static std::string ExecuteTemplate(const std::vector<Instr>& instrs,
                                   const std::vector<ChatMessage>& messages,
                                   bool add_gen) {
  std::string output; // 最终生成的字符串
  EvalContext ctx;
  ctx.messages = &messages;
  ctx.add_generation_prompt = add_gen;

  std::stack<ForFrame> for_stack; // 运行时的 for 循环栈
  size_t pc = 0;                  // 程序计数器（指向当前执行到的指令索引）

  while (pc < instrs.size()) {
    const Instr& instr = instrs[pc];
    switch (instr.type) {
      case Instr::kText:
        output += instr.text; // 纯文本直接拼接
        ++pc;
        break;
      case Instr::kOutput:
        output += EvalExpr(instr.text, ctx); // 表达式求值并拼接
        ++pc;
        break;
      case Instr::kIf:
        if (!EvalCondition(instr.text, ctx)) {
          pc = instr.jump;  // 条件不成立，跳跃到 ENDIF 之后
        } else {
          ++pc; // 条件成立，顺序执行
        }
        break;
      case Instr::kEndIf:
        ++pc;
        break;
      case Instr::kFor: {
        // 检查是首次进入循环，还是后续的迭代
        if (for_stack.empty() || for_stack.top().pc != pc) {
          // 首次进入该循环
          ForFrame frame;
          frame.pc = pc;
          frame.index = 0;
          for_stack.push(frame);
          if (messages.empty()) {
            for_stack.pop();
            pc = instr.jump;  // 如果消息列表为空，直接跳过循环体
          } else {
            ctx.current_message = &messages[0];
            ctx.message_index = 0;
            ++pc;
          }
        } else {
          // 继续下一次迭代
          ForFrame& frame = for_stack.top();
          ++frame.index;
          if (frame.index >= messages.size()) {
            for_stack.pop();
            pc = instr.jump;  // 所有迭代完成，退出循环
          } else {
            ctx.current_message = &messages[frame.index];
            ctx.message_index = frame.index;
            ++pc;
          }
        }
        break;
      }
      case Instr::kEndFor:
        pc = instr.jump;  // 跳回 FOR 指令处，进行下一次判断
        break;
    }
  }

  return output;
}

}  // 匿名命名空间结束

// ===========================================================================
// PromptBuilder 类的实现
// ===========================================================================

void PromptBuilder::SetChatTemplate(const std::string& template_str) {
  chat_template_ = template_str;
}

std::string PromptBuilder::Build(
    const std::vector<ChatMessage>& messages) const {
  if (chat_template_.empty()) {
    return BuildPlain(messages); // 没有设置模板，使用最普通的拼接
  }

  // 如果模板字符串以 {% 开头，说明它是完整的 Jinja2 模板
  // 否则它可能是类似 "qwen2" 的简写，代表内置模板
  if (chat_template_.size() >= 2 && chat_template_[0] == '{' &&
      (chat_template_[1] == '%' || chat_template_[1] == '{')) {
    auto instrs = CompileTemplate(chat_template_); // 1. 编译模板
    return ExecuteTemplate(instrs, messages, true); // 2. 执行指令生成最终提示词
  }

  if (chat_template_ == "qwen2") {
    return BuildQwen2(messages); // 使用专用的 Qwen2 硬编码模板
  }

  return BuildPlain(messages); // 回退到普通拼接
}

std::string PromptBuilder::BuildPlain(
    const std::vector<ChatMessage>& messages) const {
  std::string prompt;
  for (const auto& msg : messages) {
    if (msg.role == "system") {
      prompt += "System: " + msg.content + "\n";
    } else if (msg.role == "user") {
      prompt += "User: " + msg.content + "\n";
    } else if (msg.role == "assistant") {
      prompt += "Assistant: " + msg.content + "\n";
    }
  }
  prompt += "Assistant:";
  return prompt;
}

// Qwen2 聊天模板（内置回退方案）：
//   如果没有 system 消息，就注入一条默认的 system 消息。
//   每条消息格式：<|im_start|>{role}\n{content}<|im_end|>\n
//   最后留给助手的提示：<|im_start|>assistant\n
std::string PromptBuilder::BuildQwen2(
    const std::vector<ChatMessage>& messages) const {
  std::string prompt;

  bool has_system = false;
  for (const auto& msg : messages) {
    if (msg.role == "system") {
      has_system = true;
      break;
    }
  }

  if (!has_system) {
    prompt += "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n";
  }

  for (const auto& msg : messages) {
    if (msg.role != "system" && msg.role != "user" && msg.role != "assistant") {
      continue;
    }
    prompt += "<|im_start|>" + msg.role + "\n" + msg.content + "<|im_end|>\n";
  }

  prompt += "<|im_start|>assistant\n";
  return prompt;
}

// ===========================================================================
// 从 GGUF 文件加载聊天模板
// ===========================================================================

std::string LoadChatTemplateFromGguf(const std::string& gguf_path) {
  std::string tmpl;
  // 去 GGUF 文件里找 "tokenizer.chat_template" 这个键
  if (!GgufGetMetadataString(gguf_path, "tokenizer.chat_template", tmpl)) {
    // 如果没找到，检查架构是不是 qwen2
    std::string architecture;
    if (GgufGetMetadataString(gguf_path, "general.architecture",
                              architecture) &&
        architecture == "qwen2") {
      return "qwen2"; // 返回暗号，上层会使用内置的 BuildQwen2
    }
    return "";
  }

  // 对于已知模板，我们仍可以使用优化的内置路径。
  // 检查这是否是标准的 Qwen2 模板。
  if (tmpl.find("{% for message in messages %}") != std::string::npos &&
      tmpl.find("<|im_start|>") != std::string::npos &&
      tmpl.find("<|im_end|>") != std::string::npos) {
    // 返回原始模板，让 Jinja2 引擎执行。
    // 引擎能够正确处理 Qwen2 模板。
    return tmpl;
  }

  // 返回模板字符串给 Jinja2 引擎
  return tmpl;
}

}  // namespace mini_llama