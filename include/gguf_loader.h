#ifndef INCLUDE_MINI_LLAMA_GGUF_LOADER_H_
#define INCLUDE_MINI_LLAMA_GGUF_LOADER_H_

#include <string>

#include "model.h"


namespace llama{

    MiniLlamaModel LoadGgufModel(const std::string& gguf_path);
}

#endif