# mini_llama 面试准备手册

> 用法：第 0、2、3 节背熟；第 4 节挑两个故事练到能脱口而出；第 6 节面试前 10 分钟过一遍。
> 原则：**数字要准，边界要清，不会就说不会。** 面试官最反感的是把参考代码说成自己从零写的。

---

## 0. 先背三段话

### 0.1 30 秒版（自我介绍里用）

> 我写了一个纯 C++17 的 LLM 推理引擎，叫 mini_llama。它不依赖 llama.cpp 和 PyTorch，直接解析 GGUF 权重，在 CPU 上跑 Qwen2-0.5B 做对话。整条链路——GGUF 解析、量化反量化、Transformer 前向、KV cache、BPE 分词、采样——都是自己实现的，大概一万行。4 线程解码 27 tokens/s，输出和参考实现逐 token 一致。

### 0.2 两分钟版

按这个顺序讲，每块一两句，不要展开细节（等追问）：

1. **是什么 + 为什么**：想搞清楚大模型推理到底在算什么；llama.cpp 优化太密不适合学习，所以从零写一遍。
2. **架构四层**：张量层（行主序 float 数组 + 形状）→ 算子层（matmul / RMSNorm / RoPE / Softmax / SwiGLU）→ 权重层（GGUF 解析 + 量化）→ 推理层（KV cache / 采样 / CLI）。
3. **三个技术点**：
   - 权重保持 Q8_0 压缩态，矩阵乘边算边解，不生成临时 F32 权重，内存省 4 倍；
   - 矩阵乘用"按行累加"而不是"点积"，缓存和 SIMD 都更友好；
   - 常驻线程池 + SSE4.1，解码从 7.4 提到 27.6 tok/s。
4. **结果**：Qwen2-0.5B / Q8_0 / 24 层 / 896 维 / 14 Q 头 / 2 KV 头；4 线程 27.65 tok/s，1 线程 14.81。
5. **收获与不足**：理解了 decode 是内存带宽瓶颈不是算力瓶颈；prefill 还没做批处理，这是下一步。

### 0.3 为什么做这个 / 为什么不用 llama.cpp

- **学习目的**：把黑盒拆开，知道每个 token 是怎么算出来的。
- **llama.cpp 是工业级优化**：mmap、几十种量化 kernel、CUDA/Metal、连续批处理，代码量大，直接读会被优化细节淹没。
- **我的取舍**：可读性优先、正确性可验证、性能够用。
- **格式和算法是公开标准**：GGUF / ggml 的格式文档、RoPE / GQA / K-quant 的定义都是公开的，我按规范实现，并和参考实现对拍。

> ⚠️ 如果项目里用过参考代码，主动说清楚边界："核心模块是我写的，部分工具函数参考了公开实现。" 被追问却说不清，比性能差严重得多。

---

## 1. 项目全景

### 1.1 分层与文件

| 层 | 文件 | 职责 |
|---|---|---|
| 张量 | `tensor.h/cc` | `Tensor`：`std::vector<float>` + `shape`，行主序；`At/At1..At4`、`RowPtr`、`Reshape`、`AssertShape` |
| 算子 | `ops.h/cc`、`matmul_dispatch.h/cc` | matmul、Linear、RMSNorm、Softmax、SiLU、SwiGLU、RoPE、Argmax |
| 量化 | `quant.h/cc`、`ops_quant.cc` | Q8_0/Q4_0/Q4_1/Q2_K~Q8_K 反量化；量化方向；块级 Linear |
| 权重 | `gguf.h/cc`、`gguf_loader.h/cc` | GGUF 头/元数据/张量信息解析；名字与形状映射；装载成 `MiniLlamaModel` |
| 推理 | `forward.h/cc` | 单序列前向 + KV cache |
| 分词 | `tokenizer.h/cc`、`bpe_tokenizer.cc`、`gpt2_pretokenize.cc`、`gguf_tokenizer.cc` | 接口 + BPE + GPT-2 预分词 + 从 GGUF 取词表 |
| 提示词 | `prompt_builder.h/cc` | 迷你 Jinja 引擎，执行 chat template |
| 采样 | `sampler.h/cc` | greedy / temperature / top-k / top-p，seed 可复现 |
| 入口 | `main.cc` | `inspect-gguf` / `generate` / `run` / `bench` / `make-dummy` |
| 调试 | `debug.h/cc` | 计时、权重占用、logits top-k、KV cache dump |

### 1.2 一次 `generate` 的完整流程（要能白板画）

```
CLI 解析
  → 读 GGUF 头（magic/version/n_tensors/n_metadata）
  → 读元数据 KV（模型超参、词表、chat template）
  → 读张量信息（名字/维度/类型/偏移）
  → 按 alignment 对齐，得到 data_offset
  → 按类型把每个张量装进 QuantizedTensor（保持压缩态）
  → 名字映射：blk.0.attn_q.weight → layers.0.wq
  → 形状映射：[in, out] → [out, in]
  → Tokenizer：chat template → 文本 → 预分词 → 字节映射 → BPE → token ids
  → Engine::Init：校验配置、分配 KV cache 和复用缓冲
  → prefill：对每个 prompt token 调 Forward(t, pos)
  → decode 循环：Forward → logits → Sampler → 下一个 token
  → 遇到 EOS 或 n_predict 停止 → detokenize 输出
```

### 1.3 一次 `Forward` 的计算图

```
x = embedding[token]                     （只反量化这一行）
for layer in 0..L-1:
    h = RMSNorm(x, attn_norm)
    q = Wq·h + bq;  k = Wk·h + bk;  v = Wv·h + bv
    RoPE(q, k, pos)
    K_cache[layer][pos] = k;  V_cache[layer][pos] = v
    attn = softmax(q·K[0..pos]ᵀ / √d) · V[0..pos]     （GQA：多个 q 头共享 kv 头）
    x += Wo·attn
    h = RMSNorm(x, ffn_norm)
    x += Wdown · ( SiLU(Wgate·h) * (Wup·h) )
x = RMSNorm(x, final_norm)
logits = lm_head · x                      （tied 时就是 token_embedding）
```

---

## 2. 数字卡（必须记）

| 项 | 数值 |
|---|---|
| 模型 | Qwen2-0.5B-Instruct，Q8_0 |
| 文件大小 | 506.5 MB（531,065,536 字节） |
| 层数 / 隐藏维 / FFN 维 | 24 / 896 / 4864 |
| 头数 | 14 个 Q 头，2 个 KV 头（GQA，group = 7），head_dim = 64 |
| 词表 | 151,936 |
| 上下文 | 模型 32768，引擎默认 512 |
| 张量数 / 元数据数 | 290 / 26 |
| 解码速度 | 4 线程 27.65 tok/s；1 线程 14.81 |
| 线程数扫描 | 1:14.81 / 2:22.59 / **4:27.65** / 8:25.74 / 32:26.08 |
| 每 token 读权重 | ≈ 506 MB |
| 有效带宽 | 28 tok/s × 506 MB ≈ 14 GB/s |
| 算术强度 | 2 FLOP / 1.06 B ≈ **1.9 FLOP/byte**（远低于 CPU 的 ridge point） |
| prefill | 26 token 1.06 s；209 token 8.48 s（40.6 ms/token） |
| KV cache | 2 × 24 × 512 × 128 × 4 B ≈ **12 MB** |
| 测试 | 4 个套件，约 280 项断言（55/86/86/50） |
| 代码量 | 约 1 万行（核心 ~6k，测试 ~2k，头文件 ~2k） |

> 这些数字不是背给面试官听的，是用来**支撑结论**的。比如"4 线程到顶"必须能接一句"因为每 token 要读 506MB，14GB/s 已经打满带宽"。

---

## 3. 高频问题与回答骨架

### A. 项目与动机

**Q1. 介绍一下这个项目。**
→ 用 0.2 的两分钟版。先给结论（是什么、多大、多快），再展开一层，等追问。

**Q2. 为什么不用 llama.cpp / 为什么重复造轮子？**
→ 0.3。补一句："我不是要替代它，是想具备读懂它、改它的能力。"

**Q3. 项目里最难的部分是什么？**
不要说"某个算子"，说**方法论**：
> 最难的是没有参考输出时怎么定位错在哪。我的办法是分层验证：先用手算的小张量测单个算子，再用 dummy GGUF 测解析，再用真模型看 logits top-5 是否符合预期，最后看生成文本。每一层都能独立证伪，就不会出现"全链路一起错、不知道从哪查"。

**Q4. 怎么保证正确性？**
- 4 个测试套件：ops 55、gguf 86、quant 86、loader 50，约 280 项断言；
- 量化往返误差阈值：Q8_0 相对误差 < 1%，Q4_0 < 15%；
- 真模型逐 token 对拍：`[785, 6722, 315, 9625, 374, 12095, 13]` → "The capital of France is Paris."；
- GGUF 解析和独立的 Python 解析对拍：数据偏移 5,945,536，和 Python 算的 5,945,515 向上对齐 32 后一致。

**Q5. 代码都是你写的吗？**
→ 诚实划边界。核心（张量/算子/量化/前向/分词/线程池）自己写；格式规范参考 ggml 文档；个别工具函数参考公开实现并重写进自己的结构。**不要含糊。**

**Q6. 如果重做，你会怎么改？**
→ 见 Q31/Q55：先做 mmap + prefill 批处理 + 统一 Tensor 视图（避免拷贝）。

### B. GGUF 与加载

**Q7. GGUF 文件结构是什么？**
```
magic "GGUF" (4B) | version u32 | n_tensors u64 | n_metadata u64
metadata KV × n_metadata:
    key:   u64 长度 + 字节
    type:  u32
    value: 按 type 解释（含数组）
tensor info × n_tensors:
    name:  u64 长度 + 字节
    n_dims: u32
    dims:   u64 × n_dims
    type:   u32（ggml_type）
    offset: u64（相对数据区）
padding 到 alignment（默认 32）
data block
```
所有多字节整数都是**小端**。

**Q8. 为什么要对齐？**
→ 张量数据按 32 字节对齐，方便 SIMD 加载和 mmap 直接映射；`data_offset = align_up(头部结束位置, alignment)`。Qwen2 这个文件是 5,945,536。

**Q9. 维度顺序有什么坑？（高频）**
→ ggml 的 `ne[0]` 是**变化最快**的维度。一个逻辑上 `[out, in]` 的权重，在文件里是 `ne = [in, out]`，字节本身已经按"每行 in 个元素"排好了。所以读出来要把形状翻转成 `[out, in]`，数据不用动。这是 `MapShape` 干的事，也是最容易搞反的地方。

**Q10. 解析层踩过哪些 bug？**
挑 2~3 个讲，体现"能定位"：
- 版本号写死成 `version != 1`，真文件是 v3，直接判损坏；
- `n_dims` 按 u64 读，实际是 u32，后面全错位；
- `resize(n)` 之后又 `push_back`，数据重复、长度翻倍；
- 读字符串忘了 `out = oss.str()`，返回空；
- 查元数据的函数没先读文件头，偏移全错。

**Q11. 500MB 怎么加载？mmap 行不行？**
→ 现在是一次性读进 `std::vector`，简单但多一次 500MB 拷贝，启动慢、常驻内存高。更好的做法是 `mmap`：省拷贝、按需换页、多进程共享 page cache。llama.cpp 就是这么干的。这是我明确的下一步。

**Q12. tied weights 是什么？为什么重要？**
→ Qwen2 文件里没有 `output.weight`，输出头就是词嵌入表。如果按"复制一份 F32"处理，要多 151936×896×4 ≈ **545MB**，而且每 token 多读 545MB。用 `lm_head_tied` 标志直接复用 `token_embedding`，读写量降到 136MB（Q8_0）。

**Q13. 模型超参从哪来？**
→ 全部从 GGUF 元数据读：`block_count`、`embedding_length`、`feed_forward_length`、`attention.head_count`、`attention.head_count_kv`、`rope.freq_base`、`attention.layer_norm_rms_epsilon`、`context_length`、`vocab_size`。不写死，才能换模型。

### C. 量化

**Q14. 为什么要量化？**
→ 两个收益：**内存**和**带宽**。decode 阶段每生成一个 token 要把全部权重读一遍，速度 ≈ 带宽 / 权重大小。Q8_0 比 F32 小 4 倍，理论快 4 倍；Q4 再小一倍。精度损失用 per-block scale 控制。

**Q15. Q8_0 的布局和反量化公式？**
```
struct BlockQ80 {
    uint16_t d;          // fp16 的 scale
    int8_t   qs[32];     // 32 个 int8
};                       // 34 字节 / 32 个元素
x[j] = d * qs[j]
```
`static_assert(sizeof(BlockQ80) == 34)` 保证和 GGUF 布局一致。

**Q16. Q4_0 呢？**
```
struct BlockQ40 {
    uint16_t d;
    uint8_t  qs[16];     // 32 个 4bit
};                       // 18 字节
低半字节 = 前 16 个元素，高半字节 = 后 16 个元素
x[j] = d * (nibble - 8)     // 4bit 无符号，减 8 变有符号
```

**Q17. Q4_1 和 Q4_0 的区别？**
→ Q4_1 多一个 fp16 的 `m`（最小值），`x = d*q + m`，比 Q4_0 多 2 字节/块，精度更好。

**Q18. K 系列（Q4_K 等）复杂在哪？**
→ 256 个元素一个超级块，块内再分 8 或 16 个子块；**两级 scale**：超级块一个 fp16 的 `d`/`dmin`，每个子块还有 4bit/6bit 的小 scale/min，6bit 还要打包进 12 字节。最终 `x = d * 小scale * q - dmin * 小min`（Q6_K/Q8_K 只有 scale）。Q2_K 还有 2bit 打包、Q3_K 有 hmask、Q5_K 有 qh 高位。

**Q19. 量化误差怎么评估？**
→ 两个层面：单元测试做"量化→反量化"往返，Q8_0 相对误差 < 1%、Q4_0 < 15%；端到端看真模型输出是否仍然是 "Paris."。还有 `CompareMatmulError` 对比同一份权重 F32 算和量化算的最大绝对误差。

**Q20. 为什么只有 Q8_0 有专用 kernel？**
→ demo 模型就是 Q8_0；Q4_0 要解 nibble，指令更多，而且 decode 的瓶颈是带宽不是算力，收益没有想象中大。先把正确性做扎实，其他格式走"整体反量化 → F32 算"的兜底路径（正确但费内存）。

**Q21. "边算边解"具体怎么做的？**
→ 不生成临时 F32 权重数组，而是在内积循环里：读一个 block 的 `d`，把 32 个 int8 转成 float 和 x 对应元素乘累加，最后乘 `d` 汇总。这样权重始终是 1 字节/参数，缓存里放得下更多行。如果先整体解压，500MB 会变成 2GB，直接把内存打爆。

**Q22. 量化对模型效果影响大吗？**
→ Q8_0 基本无损；Q4 有损但在困惑度上可接受；关键是 per-block scale 和 block size。更细的还有 K-quant 的分级 scale。

### D. 矩阵乘与性能（重点区）

**Q23. matmul 怎么实现的？为什么不用教科书三重循环？**
```
朴素：c[i][j] = Σ_p a[i][p] * b[p][j]     // b 按列访问，跨步 n，缓存不友好
我的：c[i][:] = Σ_p a[i][p] * b[p][:]     // 行累加(axpy)，全部连续访问
```
后者每次都是"一整行连续读写 + 一个标量广播"，对缓存、预取、SIMD 都友好。朴素版保留为 `kNaive`，当校准基准。

**Q24. 为什么行累加对缓存友好？**
→ `b` 的第 p 行、`c` 的第 i 行都是连续内存，顺序扫描能命中预取器；标量 `a[i][p]` 在寄存器里广播。朴素版每次取 `b[p][j]` 要跨 n 个 float，一个 cache line 只用一次。

**Q25. SIMD 怎么写的？**
→ `#if defined(__AVX2__)` 走 8 宽，`#elif defined(__SSE__)` 走 4 宽，否则标量。全程 `loadu/storeu`，不要求 16/32 字节对齐。点积最后要**横向求和**：把 8 个 lane 两两对折，最后取最低位。没开 `-mavx2` 也能跑，加了自动变快，不改代码。

**Q26. 为什么 4 线程就到顶了？（必问）**
→ 因为 decode 是**内存带宽瓶颈**：每 token 读 506MB，27.65 tok/s 对应约 14GB/s，已经吃满双通道内存带宽。加线程只能增加算力，不能增加带宽。数据也印证：1→2→4 是 14.8→22.6→27.7，4→8 反而降到 25.7（线程调度和争抢）。

**Q27. 什么叫算术强度 / Roofline？**
→ 算术强度 = FLOP / Byte。Q8_0 每权重 1 字节、2 次浮点运算 → 约 1.9 FLOP/byte。CPU 的 ridge point 大约 7~10 FLOP/byte（峰值算力 / 带宽），远高于 1.9，所以落在"带宽受限"区。这就是为什么优化方向是"少读权重"（量化、mmap、批处理复用），而不是"多算"。

**Q28. 线程池怎么设计的？**
- 单例，构造时建 `min(核数-1, 32)` 个常驻 worker；
- 条件变量 + `generation_` 计数唤醒，避免虚假唤醒和上一轮残留；
- worker 用 `next_++` 抢 slice，天然负载均衡；
- 调用线程 `done_cv_` 等全部完成；
- worker 里的异常 `catch(...)` 存 `exception_ptr`，全部结束后在调用线程重抛（否则 `std::terminate`）；
- 两个阈值：`kMinMacPerThread = 1M` 次乘加才开线程；`total < threads*16` 不并行。

**Q29. 为什么"每次新建线程"反而更慢？**
→ 24 层 × 6 个矩阵乘 × 32 线程，线程创建/销毁的开销比计算本身还大。实测 7.4 tok/s；换常驻池 15.7；再加 SSE4.1 到 20.2；最后 4 线程 27.65。

**Q30. 注意力按头并行为什么只有不到 2% 收益？**
→ 算一下就知道：attention 的乘加 ≈ 2 × 24 层 × 209 ctx × 14 头 × 64 dim ≈ 9M，而线性层 ≈ 500M，占 1.8%。Amdahl 定律：优化一个占 1.8% 的部分，上限就是 1.8%。这是"先算占比再优化"的最好例子。

**Q31. 还能怎么优化？按收益排序。**
1. **prefill 批处理**：现在 26 个 token 是 26 次单 token 前向，权重读了 26 遍；改成矩阵乘一次算完，预计 5~10 倍；
2. **mmap 权重**：省 500MB 拷贝和常驻内存；
3. **cache blocking / register tiling**：prefill 变成 GEMM 后必需；
4. **AVX-512 / VNNI**：int8 点积指令，Q8_0 直接受益；
5. **多轮对话复用 KV cache**：现在每轮重新 prefill；
6. 换 OpenBLAS/oneDNN 做 prefill 的 GEMM。

**Q32. 为什么不用 BLAS？**
→ 学习目的，不想把核心变成调库；而且 batch=1 时是 GEMV，BLAS 的 GEMM 分块优化用不上太多。但 prefill 批处理之后，GEMM 会成为主流，那时候接 BLAS 是合理选择。

### E. Transformer 前向

**Q33. 讲一下一次 forward 的流程。**
→ 背 1.3 的伪代码。重点说清：embedding 只解一行、每层两个残差、GQA、RoPE 在注意之前、最后 lm_head。

**Q34. KV cache 多大？怎么寻址？**
→ `2 × L × max_seq × kv_dim × 4B` = 2×24×512×128×4 ≈ 12MB。布局 `[layer][pos][kv_dim]`，偏移 `(layer*max_seq + pos)*kv_dim + head*head_dim`。封装成 `RowOffset/KLayerSlot/KSlot`，避免到处手写乘加。

**Q35. GQA 是什么？为什么用？**
→ 多个 Q 头共享一组 K/V 头。Qwen2 是 14 个 Q 头、2 个 KV 头，group=7。KV cache 和 K/V 投影的计算量都省 7 倍，效果接近 MHA。代码里 `kv_head = head / group`。

**Q36. RoPE 的原理？两种实现区别？**
→ 把 q/k 的维度两两配对做旋转，旋转角与位置成正比，从而让点积携带相对位置信息。两种配对：LLaMA 原生是相邻 `(x[2i], x[2i+1])`；Qwen2/GPT-NeoX 是前后半区 `(x[i], x[i+d/2])`。数学等价，只是维度排列不同。theta 也不同（LLaMA 1e4，Qwen2 1e6）。每个位置只算 `head_dim/2` 个 cos/sin，所有头复用。

**Q37. 因果掩码怎么处理的？**
→ decode 时第 pos 个 token 只对 `0..pos` 做 attention，天然就是因果的，不需要显式 mask。prefill 是逐个 token 调 Forward，所以也成立。代价是 O(n²) 且没有并行。

**Q38. softmax 为什么先减最大值？**
→ 防止 `exp` 溢出。`exp(x - max)` 最大是 1，不会 inf；分母用 double 累加减少误差。`if (!(sum > 0))` 兜底。

**Q39. RMSNorm 公式？踩过什么坑？**
→ `y = x / sqrt(mean(x²) + eps) * w`。曾经漏了"除以 dim"，变成 `x / sqrt(sum(x²))`，输出放大 `sqrt(896) ≈ 30` 倍，logits 直接爆。修的时候顺手把平方和改成 double 累加，并加了形状校验。

**Q40. SwiGLU 是什么？**
→ FFN 用三个矩阵：`down( SiLU(gate(x)) * up(x) )`。比传统 FFN 多一个 gate，效果更好，参数量按 8/3 倍隐藏维设计。

**Q41. prefill 和 decode 有什么区别？**
→ prefill 一次处理 N 个 token，是 GEMM，算力密集，可并行；decode 一次 1 个 token，是 GEMV，带宽密集。我现在 prefill 没批处理，退化成 N 次 decode，所以 26 token 要 1.06s，209 token 要 8.5s——这正是最该优化的地方。

### F. 分词与采样

**Q42. BPE 的流程？**
→ 字节级 BPE：先把每个字节映射成"安全"的 Unicode 字符（空格 → `Ġ`），避免控制字符；再用 GPT-2 的正则预分词切成词/数字/符号/空白块；块内按 merge 规则（rank 小的先合）反复合并；最后查词表成 id。特殊 token（`<|im_start|>`）先按最长匹配切出来，不参与 BPE。

**Q43. 为什么预分词是必须的？**
→ BPE 只在"块"内合并。不预分词的话，`" of"` 这种带前导空格的 token 永远切不出来。我补上预分词后，`"The capital of France is"` 才切出 `[785, 6722, 315, 9625, 374]`，和 Qwen2 词表对得上。

**Q44. chat template 怎么处理的？**
→ 模板存在 GGUF 元数据里，是 Jinja 语法。我写了个迷你 Jinja 解释器，支持 `{% for %}`、`{% if %}`、`{{ }}` 变量和字符串拼接。不执行模板的话，Instruct 模型看到的输入分布是错的，输出会是下划线乱码。

**Q45. 采样怎么做的？**
→ 顺序是：temperature 缩放 → top-k 排序截断（`partial_sort`，O(n log k)）→ softmax → top-p 累计截断 → 重新归一化 → 按权重抽。temperature ≤ 0 直接贪心。seed 固定时 `mt19937` 可复现。

**Q46. top-k 和 top-p 的区别？**
→ top-k 固定保留 k 个候选，简单但不同分布下不合适；top-p 按累计概率截断，候选数自适应。两者可以叠加，一般先 top-k 再 top-p。

### G. 工程与 C++

**Q47. 为什么用 C++17？**
→ `std::filesystem`、`if constexpr`、inline 变量、结构化绑定、`std::optional`；工具链成熟（GCC/Clang/MSVC 都完整）。再往上 C++20 的 concepts/ranges 对这个项目收益不大。

**Q48. 错误处理策略？**
→ 配置错误、形状错误、文件损坏用异常，在 CLI 层统一 catch 并打印；热路径（每 token 的前向）不抛异常，靠前置校验保证。量化块大小、结构体布局用 `static_assert` 在编译期卡死。

**Q49. RAII 用在哪？**
→ 文件流、`vector`、线程池的 join、Engine 的缓冲。C++ 的价值就是"配对操作交给析构函数"，不靠人记。

**Q50. 测试怎么做的？**
→ 4 个独立可执行文件（不引 gtest，减少依赖），自带断言宏；用 `make-dummy` 生成最小 GGUF 当 fixture；覆盖形状错误、量化往返、边界值、线程数一致性。

**Q51. 性能怎么测的？**
→ `steady_clock` 计时，分开统计 prefill 和 decode；`bench` 子命令输出 tok/s、权重占用；线程数扫描是手跑的（1/2/4/8/32）。诚实说：还没有自动化 benchmark，这是欠缺。

**Q52. 内存占用多少？**
→ 权重 506MB + KV cache 12MB + 中间缓冲 < 10MB + 词表/merges 几 MB。

**Q53. 你觉得代码里最丑/最该改的地方？**
→ 三个：
1. `Tensor` 用 `std::vector<float>` 按值返回，虽然有 RVO，但语义上容易产生拷贝，应该改成视图/`span`；
2. 非 Q8_0 权重每次 `Linear` 都整体反量化，一次几百 MB，必须补专用 kernel；
3. 线程池不可重入，worker 里再调 `ParallelFor` 会踩坏共享状态。

**Q54. 怎么保证不越界？**
→ 每个算子入口 `AssertShape`，错误信息带具体形状；`static_assert` 校验块大小；测试里跑边界用例；开发时开 ASan。

### H. 压力题

**Q55. 你这个和 llama.cpp 差多少？**
→ 单线程大概差 2~3 倍，差在 mmap、量化 kernel 的成熟度（AVX2/AVX512/VNNI）、BLAS、批处理。但我的目标是"每个环节都能讲清楚"，不是刷榜。

**Q56. 0.5B 模型能干什么？**
→ 学习和小 demo；真实场景要 7B 以上，或者 4bit 量化 + 更强硬件。这个项目证明的是链路正确，不是产品能力。

**Q57. 模型和数据哪来的？**
→ ModelScope 公开的 Qwen2-0.5B-Instruct-GGUF；格式是 ggml 公开规范。下载脚本带断点续传和大小校验。

**Q58. 你负责哪部分？**
→ 诚实回答，说清楚自己写的模块和参考的部分。

---

## 4. 三个能讲成故事的点（STAR）

面试官问"讲一个你调试/优化的经历"时，从这三个里挑一个，按 **S 背景 → T 目标 → A 动作 → R 结果 → 反思** 讲。

### 故事 1：RMSNorm 漏除 dim（数值 bug）

- **S**：真模型 logits 爆掉、出现 NaN。
- **T**：定位是哪个算子错了。
- **A**：不猜，先分层。写单算子测试，喂已知输入手算期望值，发现输出整体大 `sqrt(896)≈30` 倍；对照公式发现是 `sum(x²)` 而不是 `mean(x²)`；顺带发现形状检查用了 `&&`（等于没检查）。
- **R**：修复后 logits 正常；补了 55 项断言、double 累加、N 维支持。
- **反思**：单测要测"数值对不对"，不能只测"跑不跑得通"。

### 故事 2：`-n` 参数静默失效（工程 bug）

- **S**：用户反馈"模型说到一半就停"。
- **T**：判断是模型问题还是参数问题。
- **A**：对比 `-n 8` 和 `-n 120`，生成长度一样 → 参数根本没生效。查 `ParseOptions`，只认 `--` 开头，`-n` 被当成位置参数，`GetInt` 找不到键就**静默回落默认值 16**。
- **R**：支持单横线；未知参数不再静默；截断时明确提示；默认值调到 128。
- **反思**：**静默失败比崩溃更难查**；CLI 解析应该"不认识就报错"。

### 故事 3：线程池 7.4 → 27.6 tok/s（性能）

- **S**：每层新建 32 个线程，越并越慢（7.4 tok/s）。
- **T**：把解码速度提上来。
- **A**：先测基线，确认线程创建/销毁是瓶颈 → 换常驻线程池（15.7）→ Q8_0 内积加 SSE4.1（20.2）→ 扫线程数，发现 4 线程最好（27.65）→ 算一下：506MB × 28/s ≈ 14GB/s，带宽打满，加线程没用。
- **R**：27.65 tok/s，且不同线程数输出完全一致。
- **反思**：**优化前先算这块占总时间多少**；加线程不总是更快，瓶颈可能在内存不在 CPU。

---

## 5. 如果面的是嵌入式岗，怎么讲出关联

不要硬吹"这是嵌入式项目"，讲**可迁移的能力**：

| 这个项目里的做法 | 对应嵌入式能力 |
|---|---|
| 500MB 权重 / 20KB RAM 都是"资源受限"，都要算带宽和容量 | 资源预算思维 |
| 热路径零分配、复用中间缓冲、内存池思想 | 避免堆、确定性 |
| SIMD intrinsics、`loadu`、cache 友好布局、对齐 | 底层优化 |
| 线程池的临界区、条件变量、异常回传 | 并发/中断语义 |
| `#if defined(__AVX2__)` + 运行时检测 | 可移植性与特性探测 |
| `static_assert` 卡结构体布局 | 编译期契约 |

一句话总结："这个项目让我习惯了**先算预算、再看汇编、用数据说话**，这套方法在 MCU 上是一样的。"

---

## 6. 面试前 10 分钟速查卡

**一句话定位**：纯 C++17 手写 LLM 推理引擎，读 GGUF，跑 Qwen2-0.5B，4 线程 27.6 tok/s。

**五个数字**：506MB / 24 层 / 14Q+2KV / 12MB KV / 27.65 tok/s。

**一个公式**：decode 速度 ≈ 内存带宽 ÷ 每 token 权重字节数。

**三个结论**：
1. decode 是带宽瓶颈，不是算力瓶颈（算术强度 1.9 FLOP/byte）；
2. 加线程有上限，4 线程到顶；
3. 优化前先算占比（attention 只占 1.8%）。

**三个坑**：RmsNorm 漏除 dim、`-n` 静默失效、线程创建比计算还贵。

**三个不足（主动说）**：prefill 没批处理、没 mmap、非 Q8_0 没专用 kernel。

**反问三个**：
1. 团队现在的推理栈是什么？主要瓶颈在延迟还是吞吐？
2. 有没有端侧/边缘部署的场景？
3. 这个岗位更看重 kernel 优化还是系统设计？

---

## 7. 绝对不要说的话

- "这个很简单"——面试官会立刻追问细节。
- "我参考了 llama.cpp 的代码"却说不出哪些是自己的。
- "性能还能优化很多"却说不出优化哪个、预计多少。
- 把 27 tok/s 说成"很快"——要给参照系（llama.cpp 同机器大概多少）。
- 被问"为什么不用 GPU"时答"没必要"——应该说"目标是理解 CPU 路径，GPU 是另一套优化体系"。
