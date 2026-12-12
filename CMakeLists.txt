cmake_minimum_required(VERSION 3.16)

# 默认 Release：算子层的向量化和多线程只有在开优化时才真正有效
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "构建类型 (Debug/Release/RelWithDebInfo)" FORCE)
endif()

project(mini_llama CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/W3)
else()
    add_compile_options(-Wall -Wextra)
endif()

# ---------------------------------------------------------------------------
# 核心库：除 main.cc 以外的全部实现
# 新增 .cc 时记得加到这里，否则会出现"定义了却链接不到"的问题
# ---------------------------------------------------------------------------
add_library(mini_llama_core STATIC
    # 张量 + 算子层
    src/tensor.cc
    src/ops.cc
    src/ops_quant.cc
    src/matmul_dispatch.cc
    # 权重层
    src/gguf.cc
    src/quant.cc
    src/gguf_loader.cc
    # 分词 + 提示词
    src/tokenizer.cc
    src/bpe_tokenizer.cc
    src/gpt2_pretokenize.cc
    src/gguf_tokenizer.cc
    src/prompt_builder.cc
    # 推理
    src/forward.cc
    src/sampler.cc
    # 调试 / benchmark
    src/debug.cc
)
target_include_directories(mini_llama_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

# 线程：matmul_dispatch 用了 std::thread。
# Windows/MinGW 和 glibc >= 2.34 都不需要额外链接；老 glibc 才要 -pthread。
# 这里不用 find_package(Threads)，因为它在配置期会跑一次编译探测，能省就省。
if(UNIX AND NOT APPLE)
    target_link_libraries(mini_llama_core PUBLIC pthread)
endif()

# ---------------------------------------------------------------------------
# 主程序
# ---------------------------------------------------------------------------
add_executable(mini-llama src/main.cc)
target_link_libraries(mini-llama PRIVATE mini_llama_core)

# ---------------------------------------------------------------------------
# 测试（ctest 或直接跑 exe 都行）
# ---------------------------------------------------------------------------
enable_testing()

add_executable(ops_test tests/ops_test.cpp)
target_link_libraries(ops_test PRIVATE mini_llama_core)

add_executable(gguf_test tests/gguf_test.cpp)
target_link_libraries(gguf_test PRIVATE mini_llama_core)

add_executable(quant_test tests/quant_test.cpp)
target_link_libraries(quant_test PRIVATE mini_llama_core)

add_executable(loader_test tests/loader_test.cpp)
target_link_libraries(loader_test PRIVATE mini_llama_core)

add_test(NAME ops COMMAND ops_test)
add_test(NAME gguf COMMAND gguf_test ${CMAKE_CURRENT_BINARY_DIR}/gguf_fixtures)
add_test(NAME quant COMMAND quant_test)
add_test(NAME loader COMMAND loader_test ${CMAKE_CURRENT_BINARY_DIR}/loader_fixtures)

# ---------------------------------------------------------------------------
# golden-logits：C++ 与 NumPy 参考实现逐步对拍（需要 Python3 + numpy + 真实模型）
#
# 只在模型文件存在时才注册，避免缺模型的机器上 ctest 直接红。
# 手动跑：python scripts/test_golden.py
# ---------------------------------------------------------------------------
find_package(Python3 COMPONENTS Interpreter QUIET)
set(GOLDEN_MODEL "${CMAKE_SOURCE_DIR}/models/chat/Qwen2-0.5B-Instruct-Q8_0.gguf")
if(Python3_Interpreter_FOUND AND EXISTS "${GOLDEN_MODEL}")
  add_test(
      NAME golden-logits
      COMMAND ${CMAKE_COMMAND} -E env
          MINI_LLAMA_BIN=$<TARGET_FILE:mini-llama>
          ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/scripts/test_golden.py
      WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
  )
  set_tests_properties(golden-logits PROPERTIES TIMEOUT 900)
  message(STATUS "golden-logits: 已注册（模型 + Python3 都在）")
else()
  message(STATUS "golden-logits: 跳过（缺 Python3 或模型文件）")
endif()
