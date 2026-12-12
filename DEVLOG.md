# 开发记录（DEVLOG）

> **这份文件的用途**：从 2026-11-04 起，这个项目的每一次代码改动都记在这里。
> 每条记录都写清楚「为什么改、改了哪个文件的哪一段、改前是什么行为、改完是什么行为、怎么验证的、还剩下什么问题」。
> 看代码之前先看这里，能省掉很多翻 git 历史的时间（目前这个目录还不是 git 仓库）。

## 项目速览

- 目标：纯 C++17 手写推理引擎，读 GGUF 权重，跑 LLaMA / Qwen2 这类模型做对话，不依赖 llama.cpp。
- 构建：CMake（当前只编 5 个 .cc：`main.cc`、`gguf.cc`、`tensor.cc`、`ops.cc`、`matmul_dispatch.cc`）。
- 编译环境：w64devkit g++ 16.2.0 / cmake 4.4.2，Windows x64，32 个硬件线程。
- 分层（从下往上）：
  1. **张量层** `tensor.h/cc`：`Tensor`（float 行主序）、形状、索引、Reshape。
  2. **算子层** `ops.h/cc` + `matmul_dispatch.h/cc`：matmul / Linear / RmsNorm / Softmax / SiLU / SwiGLU / RoPE / Argmax。
  3. **权重层** `gguf.h/cc`（+ 规划中的 `gguf_loader` / `quant.h` / `model.h`）：GGUF 解析、量化反量化。
  4. **上层** tokenizer / prompt_builder / forward / generate（大部分还没接通）。

---

# 变更记录

## 2026-11-04 · 第一轮：算子层收尾

### 背景

改之前的状态：算子层「能编过，但跑不起来」。

- `ops.cc` 里 `matmul()` 和 `Linear()` 直接调 `MatmulDispatch` / `LinearDispatch`，而这两个函数在
  `matmul_dispatch.h` 里只有声明 —— `matmul_dispatch.cc` 里只实现了 `MatmulNaive` / `LinearNaive`，
  从来没被声明过。结果：`build/` 目录里只有 5 个 `.obj`、没有 exe，**链接必失败**。
- `RmsNorm` 漏了「除以 dim」，输出整体放大 `sqrt(dim)` 倍（dim=896 时是 30 倍），一喂真模型 logits 直接爆。
- `Rope` 强制 `q.shape == k.shape`，GQA（qwen2 就是）一律抛异常；而且每个 head 的每一对维度都重算
  `pow` + `cos` + `sin`。
- `Silu` / `SwiGlu` / `Softmax` / `Argmax` 只接受一维张量，`Linear` 只支持单行输入。
- 所有算子都没有形状校验，形状错了就地越界读内存，表现出来是随机崩溃或 NaN。

### 本次改动的文件

| 文件 | 改动性质 | 说明 |
|---|---|---|
| `include/matmul_dispatch.h` | 重写注释 | 说明四种模式的含义与速度差异，补形状契约 |
| `src/matmul_dispatch.cc` | **重写** | 补齐 3 个此前只有声明的函数 + 4 套内核 + 线程切分 |
| `include/ops.h` | 重写注释 + 枚举改名 | 每个函数的形状契约；`RopeType` 枚举值改名 |
| `src/ops.cc` | **重写** | 修 RmsNorm / RoPE 三个硬 bug，其余算子放宽维度、补校验 |
| `tests/ops_test.cpp` | **新增** | 55 项断言的独立验证程序（不参与 CMake 构建） |

> 张量层（`tensor.h/cc`）、GGUF 层、tokenizer 层、`CMakeLists.txt` 本次**一行没动**。

---

### 1. 补齐矩阵乘法分发（链接失败的根因）

`src/matmul_dispatch.cc:194` 起补齐三个函数：

- `DefaultMatmulMode()`：函数内静态变量只求值一次 —— 核数 > 1 返回 `kThreadedSimd`，否则 `kSimd`。
- `MatmulDispatch(a, b, mode)`：`a [m,k] × b [k,n] -> [m,n]`。
- `LinearDispatch(x, weight, mode)`：`weight [out,in]`，`x [..., in] -> [..., out]`。

四种模式的实现分工：

| 模式 | 内核 | 线程 | 说明 |
|---|---|---|---|
| `kNaive` | `MatmulRowsScalar` (`:125`) / `LinearRows(..., false)` | 无 | 教科书三重循环，按列取 b，故意保留当校准基准 |
| `kThreaded` | 同上 | 按输出行切分 | 「朴素 + 多线程」，用来对比线程收益 |
| `kSimd` | `MatmulRowsSimd` (`:142`) / `LinearRows(..., true)` | 无 | 行累加(axpy) + 向量化 |
| `kThreadedSimd` | 同 `kSimd` | 按输出行切分 | 默认模式 |

矩阵乘法的向量化思路换了：不是「对每个 (i,j) 做一次点积」，而是

```
c 的第 i 行 = Σ_p a[i][p] * b 的第 p 行
```

也就是每次都是「一整行连续读写 + 一个广播标量」，对缓存和向量化都友好，避开了按列取 b 的跨步访问。
`Axpy()` (`:98`) 和 `Dot()` (`:64`) 都写了三档实现：

```
#if defined(__AVX2__)  -> 8 宽
#elif defined(__SSE__) -> 4 宽
#endif                 -> 标量收尾
```

都用 `loadu/storeu`，不要求内存 16/32 字节对齐。**没开 `-mavx2` 也能跑**（自动退到 SSE），
加了 `-mavx2` 会自动变快，不需要改任何代码。

线程切分：`ParallelForRows()` (`:35`) 按行切段，`ChooseThreadCount()` (`:23`) 用
「每个线程至少 1M 次乘加」做门槛 —— 小矩阵（比如 decode 阶段 1×896×896）根本不开线程，
避免线程创建开销吃掉收益。

### 2. 修复 `RmsNorm`（数值 bug）

```cpp
// 改之前（ops.cc 旧 22-30 行）
if (x.dim() != 1 && weight.dim() != 1) throw ...;   // 用 && 等于没做检查
int dim = x.shape[0];                               // 二维输入时拿到的是行数
for (i) ss += x[i]*x[i];
ss = 1.0f / std::sqrt(ss + eps);                    // ★ 漏了除以 dim
result[i] = x[i] * ss * weight[i];

// 改之后（src/ops.cc:52）
mean_sq = sum(x^2) / dim;                           // 先求均方，再开方
scale   = 1 / sqrt(mean_sq + eps);                  // 再乘 weight
```

具体修了三个问题：

1. **漏除 dim**：RMSNorm 的定义是 `x / sqrt(mean(x²) + eps)`，不是 `x / sqrt(sum(x²) + eps)`。
2. **`&&` 应为 `||`**（旧 15 行）：二维输入配一维 weight 时，检查条件为假 → 直接放行 →
   然后把「行数」当成归一化长度用。现在统一切到 `CheckLastDim()` (`:15`)：沿**最后一维**归一化，
   `[dim]`、`[seq, dim]`、`[b, s, dim]` 都按行处理。
3. 平方和改用 `double` 累加，维度上千时不丢精度；`eps` 为负、weight 非一维、长度不匹配都直接抛异常。

### 3. 重写 `Rope`（GQA + 性能 + 正确性）

| 项目 | 改之前 | 改之后 |
|---|---|---|
| GQA/MQA | `q.shape != k.shape` 就抛异常，qwen2 直接用不了 | 只要求 `head_dim` 相同、`heads % kv_heads == 0`（`src/ops.cc:240`） |
| 批量 | 只支持二维 `[heads, head_dim]` | 另支持三维 `[seq, heads, head_dim]`，第 t 个 token 用 `pos + t`（prefill 直接能用） |
| cos/sin 计算量 | 每个 head 的每一对都重算 `pow`+`cos`+`sin` | 每个位置只算 `head_dim/2` 个，所有 head 复用（`BuildRopeTable` `:158`） |
| 频率公式 | `1/theta^(i/head_dim)`（正常风格下等价于标准） | 统一成 `theta^(-2i/head_dim)`，两种风格共用一张表 |
| 冗余校验 | 28-37 行把同一个形状条件查了两遍 | 删除重复，错误信息带上实际形状 |

两种配对的数学完全一致，只是「哪两个维度配成一对」不同：

- `kNormal`（LLaMA）：`(x[2i], x[2i+1])` —— `RotateNormal` (`:174`)
- `kNeoX`（Qwen2/GPT-NeoX）：`(x[i], x[i + head_dim/2])` —— `RotateNeoX` (`:186`)

两者在 `pos = 0` 处都是单位变换（cos=1, sin=0），这一点有测试守着。

### 4. 其余算子

| 算子 | 改动 |
|---|---|
| `matmul` (`:28`) | 支持一维 `a`（视为 `[1,k]`，结果降回 `[n]`）；b 必须二维；形状不匹配抛异常 |
| `Linear` (`:49`) | 转调 `LinearDispatch`；`x [..., in] -> [..., out]`（旧实现只会输出 `[out]` 或 `[1,out]`） |
| `Softmax` (`:85`) | 支持 N 维逐行；`double` 累加；指数和非法（全 `-inf` / 含 NaN）时抛异常而不是返回 NaN |
| `Silu` (`:116`) | 去掉一维限制，任意形状逐元素 |
| `ElementwiseMul` (`:125`) | 循环下标从 `int` 改 `size_t`（旧代码 `int dim = a.size()` 大张量会截断） |
| `SwiGlu` (`:136`) | 去掉一维限制；内联 SiLU，少一次中间张量分配 |
| `Argmax` (`:271`) | 空张量抛异常；下标用 `size_t` 遍历；并列取最靠前的 |

### 5. API 变更（会影响上层，写在这里免得以后踩）

1. **`RopeType` 枚举值改名**：`knormal` → `kNormal`，`kneox` → `kNeoX`。
   原因：上层 `gguf_loader.cc` 里写的就是 `RopeType::kNeoX`，本来就得改一处，索性以它为准。
   默认参数仍是 `kNormal`（未变）。
2. `Silu` / `SwiGlu` / `Softmax` / `Argmax` 的入参形状契约放宽了（一维仍可用，是子集，不算破坏性改动）。
3. `Linear` 的返回值形状从「只可能是 `[out]` 或 `[1,out]`」变成「`[..., out]`」—— 单行输入现在返回 `[1,out]`
   而不是 `[out]`，如果以后有代码依赖「一维进、一维出」，请改用 `x.shape.size() == 1` 的输入。
4. `matmul_dispatch.h` 的 `MatmulNaive` / `LinearNaive` 这两个从未声明过的符号被删掉了（它们不在任何头文件里，
   删掉不影响使用者）。

### 6. 验证

**正确性**：`tests/ops_test.cpp`，55 项断言，全部通过。覆盖：

- 四种 matmul 模式 × 与 double 精度参考对比（最大误差 < 1e-4）
- matmul 一维输入、形状错误抛异常
- Linear 一维 / 二维 / 三维输入，四种模式结果一致
- RmsNorm 一维/二维、与 double 参考对比、**「输出均方根 ≈ 1」的回归断言**（专门盯「漏除 dim」这个 bug）
- Softmax 归一化和为 1、与参考一致、`1e30` 量级不溢出、二维逐行、全 `-inf` 抛异常
- SiLU / SwiGLU 与公式对比、多维输入
- ElementwiseMul、Argmax 并列取前、空张量抛异常
- RoPE：`pos=0` 为单位变换（两种风格）、GQA 4 头 vs 2 头、每个 head 的 L2 范数守恒、
  Normal/NeoX 逐对数值手工核对、三维输入等价于逐 token 二维旋转、奇数 head_dim / 头数不成倍数 / 负位置抛异常

**四种编译配置都跑过，全过**：默认（无优化）、`-O2`、`-O2 -mavx2`、`-O3 -march=native`。

**链接状态**：`CMakeLists.txt` 里那 5 个文件现在能链接出 exe 了：

```powershell
g++ -std=c++17 -O2 -Iinclude src\main.cc src\gguf.cc src\tensor.cc src\ops.cc src\matmul_dispatch.cc -o mini-llama.exe
```

改之前这一步是失败在 `MatmulDispatch` / `LinearDispatch` / `DefaultMatmulMode` 三个未定义符号上的。
注意：exe 能跑，但 `inspect-gguf` 仍然会因为 GGUF 解析层的 bug 拒绝你自己的 demo 文件 —— 那不属于算子层。

**性能**（32 线程，`-O2`，单位 ms；GFLOP/s = 乘加次数×2 / 时间）：

不带 `-mavx2`（SSE 4 宽）：

| 场景 | kNaive | kThreaded | kSimd | kThreadedSimd |
|---|---|---|---|---|
| Linear 896×896，128 行（prefill 量级） | 54.9 | 4.54 | 13.40 | **2.30** (89 GFLOP/s) |
| Linear 896×896，1 行（decode） | 0.437 | 0.439 | 0.107 | **0.110** (15 GFLOP/s) |
| Linear 896×151936，1 行（lm_head） | 73.6 | 20.0 | 20.2 | **19.5** (14 GFLOP/s) |
| matmul 512³ | 71.6 | 5.45 | 15.96 | **2.44** (110 GFLOP/s) |

带 `-mavx2`（8 宽）：

| 场景 | kNaive | kThreaded | kSimd | kThreadedSimd |
|---|---|---|---|---|
| Linear 896×896，128 行 | 55.2 | 4.85 | 5.66 | **1.77** (116 GFLOP/s) |
| Linear 896×896，1 行 | 0.476 | 0.437 | 0.060 | **0.059** (27 GFLOP/s) |

几个值得记住的结论：

- 行数足够多时多线程收益最大（54.9 → 2.3，约 24 倍）；单行 decode 时线程反而没用（低于 1M 门槛，自动不开线程）。
- `lm_head` 那 20ms 是**内存带宽**卡住的：1×151936×896 要读 151936×896×4 ≈ 544 MB 权重，
  32 线程也救不了。要提速只能上量化权重（Q4 大约省 3.6 倍带宽），这也是后面 `quant.h` 的意义。
- 不带优化选项（默认 `-O0`）时 `kSimd` 的手写 SSE 仍然有效，但标量部分会明显变慢 ——
  `CMakeLists.txt` 里加 `-O2` 这件事留到下一轮做（不属于算子层）。

### 7. 本层遗留问题

1. `Linear(x, QuantizedTensor)` 仍未实现 —— 它需要 `quant.h` 里的类型定义，留给权重层。当前只有声明，
   一旦有人调用会链接失败（和改之前一样，不是新问题）。
2. 没做 cache blocking（分块）：k 很大时性能受内存带宽限制，`lm_head` 就是例子。
3. `kThreaded` 用的仍是「按列取 b」的朴素内核，只作为对照，不该在生产路径上选它。
4. `tensor.h:31` 有个 `-Wignored-qualifiers` 警告（`const float operator[]` 的 `const` 无意义），
   属于张量层，本次没动。

### 8. 不在本次范围（下一轮的事）

- 统一命名空间：5 个 `.cc` 还是 `mini_llama`，头文件已经是 `llama`。
- `CMakeLists.txt` 只编 5 个文件，tokenizer / prompt_builder / gguf_loader 都没进来。
- 缺 `chat.h` / `model.h` / `quant.h`。
- GGUF 解析层 5 个硬 bug（版本写死、`n_dims` 宽度、`resize`+`push_back` 翻倍、`value_str` 从未赋值、
  `OpenAndFindMetadataKey` 少读 header）。
- BPE 缺 pre-tokenize；forward / KV cache / 采样 / generate 完全没有。

---

## 2026-11-04 · 第二轮：GGUF 解析层修 bug（5 个 + 3 个连带）

### 这次的做法

"能加载"这种事光读代码没法证明，所以流程是：**先写测试 → 用没改的代码跑一遍留证据 → 再改 → 再跑**。
测试是 `tests/gguf_test.cpp`，它自己按 v3 规范现场生成 `.gguf` 文件，不依赖任何外部样本。

### 改动文件

| 文件 | 改动 |
|---|---|
| `include/gguf.h` | `GgmlType` 枚举编号对齐 ggml 规范（补 `Q8_1`/`Q5_K`）；元数据查询签名从 `(const GgufReader&)` 改成 `(const std::string& path)` |
| `src/gguf.cc` | 5 个主要 bug + 4 处连带问题（见下） |
| `tests/gguf_test.cpp` | 新增，86 项断言 |

### 修复前的证据

```
[正例] v3 + 纯 F32，两个张量
  [FAIL] Load 成功（失败原因: 不支持的文件版本: 3)
[正例] v3 + 量化张量（Q4_0 / Q6_K / F16）
  [FAIL] 量化文件 Load 成功（失败原因: 不支持的文件版本: 3）
...
通过 23 项，失败 5 项
```

反例那一段当时"全都通过了"，但除了 `bad_version_99` / `bad_magic`，其余 7 个坏文件都是
**因为版本检查先失败**才被拒绝的 —— 拒绝的理由根本不对。所以测试后来加了"拒绝原因必须包含关键字"
的断言：只看 `!ok` 的测试会假通过。

### Bug 1：版本号写死 `version != 1`

**现象**：连 `main.cc` 自己生成的 demo 都读不了，报「不支持的文件版本: 3」。

**为什么会这样**：作者把"当前版本"和"支持的版本"混成一个数字，用 `!=` 和一个**固定值**比较，
等于宣称"GGUF 只有一个版本"。但 GGUF 的版本是有历史的：

- v1 初版，计数字段是 **uint32**
- v2 把「长度/计数」一律放宽成 **uint64**
- v3 只加了大端支持，结构与 v2 完全相同

"支持哪些版本"天然是一个**区间**。写死单值有两个后果：v1 时代码结构不对却假装能读；
v2/v3 明明结构一样却被拒。而且这个数字在两处独立演进（`main.cc` 写 v3、`gguf.cc` 只认 v1），
没有任何共享常量把两边绑在一起，谁改都不会提醒对方。

**怎么改**：引入 `kMinGgufVersion = 2` / `kMaxGgufVersion = 3`，判断改成区间，错误信息写清楚依据。
不把 1 放进去，是因为 v1 的计数是 uint32、本文件全按 uint64 读，假装支持只会让 v1 文件
在更深的地方以更奇怪的方式失败。

```cpp
if(version<kMinGgufVersion||version>kMaxGgufVersion){
    load_error="不支持的 GGUF 版本: "+std::to_string(version)+
               "（本读取器支持 v2~v"+std::to_string(kMaxGgufVersion)+
               "；v1 的计数字段是 uint32，布局不同）";
    return false;
}
```

### Bug 2：`n_dims` 用 uint64 读

**现象**：报「张量维度数量过多: 8589934594」。

**为什么会这样**：GGUF 里几乎所有计数都是 uint64（`n_tensors`、`n_metadata`、每个维度、offset…），
作者顺手把 `n_dims` 也写成 `ReadU64`。但规范里 `n_dimensions` 是 **uint32**
（`docs/gguf.md` 的 `struct gguf_tensor_info_t`），是全格式唯一的 32 位计数 —— 因为最多也就 4~8 维。

后果远比"读错一个数"严重：读 8 字节会把紧跟其后的第一个维度值一起吃掉，**整个张量区从此错位**。
`8589934594` = `0x2_0000_0002`，正是 `n_dims=2` 和 `dim0=2` 被拼成一个 64 位数。

**怎么改**：`uint32_t n_dims` + `ReadU32`，形状循环下标也改成 `uint32_t`。

### Bug 3：`resize(n)` 之后又 `push_back`

**现象**：打印出一个"空名字、空形状"的幽灵张量；张量数 ≥ 2 时必然报「重复的张量名称: 」（名字还是空）。

**为什么会这样**：两种内存分配习惯混用。`resize(n)` 的语义是"我要 n 个元素，先造好"，
`push_back` 的语义是"再往后追加一个"，两个一起用容器就变成 2n，前 n 个是默认构造的空对象。

隐蔽之处在触发条件：`n_tensors == 1` 时空名字只出现一次，去重集合不报错，于是"看起来能用"
（只是多打印一个空张量）；`n_tensors >= 2` 时第二个空名字撞上第一个 → 必然失败。
**demo 恰好躲过了它，真实模型必然踩中** —— 这就是它一直没被发现的原因。

**怎么改**：`reserve(n)`（只留容量不造元素）+ `push_back(std::move(...))`。
唯一保留的 `resize` 是张量维度数组（`shape.resize(n_dims)` 后按下标填），那是正确用法。

### Bug 4：`ReadValueAsString` 忘了 `out = oss.str()`

**现象**：所有非字符串元数据的 `value_str` 都是空串（打印时 `值:` 后面空白）。
更致命的是 `ParseAlignment` 靠 `value_str` 解析 `general.alignment` —— 真实文件因此全挂。

**为什么会这样**：函数里用 `std::ostringstream oss` 拼文本，字符串那条分支是直接写 `out` 的，
其余分支只写 `oss`，最后 `return true` —— **算完了没交出去**。

编译器不会提醒：`out` 在 `kGufTypeString` 分支被用过（不算未使用），返回 bool 也看不出"没赋值"。
这是"演示型代码"的典型漏洞 —— 打印出来是空白，但程序不崩，所以没人察觉。
而它把**对齐解析**连带弄崩了：一个显示层的疏漏，变成了加载流程的硬阻断。

**怎么改**：末尾 `out = oss.str();`（string 分支仍直接写 `out` 并提前 return）。
顺手给数组加了 `kMaxArrayElements` 上限，避免损坏文件让循环空转。

### Bug 5：`OpenAndFindMetadataKey` 没读文件头

**现象**：`GgufGetMetadataInt/Float/String/StringArray/IntArray` 对所有真实文件一律返回 false。

**为什么会这样**：这是为了"按路径查元数据"写的**第二份**解析代码。它打开文件后直接从偏移 0 读两个
uint32 —— 而文件开头是 `magic(4) + version(4) + n_tensors(8) + n_metadata(8)`。于是它把 `"GGUF"`
这 4 个字节当成了 `n_tensor`、把 version 当成了 `n_metadata`，后面整段错位。

根因是**重复实现**：`GgufReader::Load` 里已经正确解析过一遍，这里为了"单独查一个键"又手写一遍，
抄的时候漏了最前面 8 个字节，还把 uint64 计数当成 uint32。同一件事写两遍，就必然有一天只有一遍被修。

**怎么改**：按规范完整读头（magic 校验 → 版本区间 → 两个 uint64 计数 → 计数上限），
命中键后停在该值的第一个字节上，让调用方接着读。

### 5 个之外，测试还抓出 4 个（不修等于白修）

**A. `GgmlType` 枚举编号和 ggml 不一致。**
原枚举是 `Q8_0=4, Q5_0=5, … Q8_K=11`；规范是 `Q4_1=3`、4/5 是已移除的 Q4_2/Q4_3 空档、
`Q5_0=6、Q5_1=7、Q8_0=8、Q8_1=9、Q2_K=10 … Q8_K=15`。
后果：真实文件里 `type=12`（Q4_K）在旧枚举里根本不存在 → 落到 `default` → 报"未知类型"，
**所有真实量化模型都读不了**。改法：按规范改编号，补 `Q8_1`、`Q5_K`（Q5_K_M 会用到）。

**B. `TensorDataSize` 把量化类型按 1 字节/元素算。**
Q4_0 实际是 32 个元素压成 18 字节（2 字节缩放 + 16 字节 4bit），旧代码按 1 字节/元素算，
算出的"数据大小"比真实值大 1.78 倍 → 边界检查 `tensor_end > file_size` 把正常文件判成坏的。
改法：新增 `TypeTraits{block_size, type_size}` 表（14 种类型逐一对齐 ggml 块结构），
字节数 = `(numel / block_size) × type_size`；同时校验最内层维度能被块大小整除（Q4_0=32、K 系列=256）。

**C. `gguf.h` 声明 `(const GgufReader&)`，`gguf.cc` 定义 `(const std::string& path)`。**
两套签名，头文件那组**永远没有定义** —— 谁按头文件调用谁链接失败。而
`gguf_loader.cc` / `gguf_tokenizer.cc` / `prompt_builder.cc` 全都是按 `path` 调的，
所以是**改头文件去迁就实现**（这才符合原始设计意图），不是反过来。

**D. `ReadGgufTensorRaw` 里 `numeric_limits<std::streampos>::max()` 其实是 0。**
`std::streampos` 没有被特化，`max()` 返回 0、`is_specialized == false`。
于是 `if (offset > max) return {};` 变成"只要偏移大于 0 就返回空" ——
**读张量数据的函数永远返回空**。这个 bug 光看代码几乎发现不了，是测试里
"读出的字节数应为 128"这条断言把它揪出来的。改成 `streamoff::max()`。

**E. `ReadString` 忽略 `max_bytes` 参数**（形参没用上，内部写死了常量），顺手修掉，`-Wunused-parameter` 警告也消失。

**F. 对齐值校验从"必须是 2 的幂"放宽成"必须是 8 的倍数"。** 规范只要求 8 的倍数（常见 32），
原来的位运算校验会把 24、40 这类合法值判成坏文件。

### 验证

`tests/gguf_test.cpp`，**86 项断言**，覆盖：

| 用例 | 覆盖点 |
|---|---|
| `ok_f32.gguf` | v3 + 18 条元数据（字符串 / uint32 / float / 两个数组）+ 2 个 F32 张量 |
| `ok_quant.gguf` | Q4_0(36B) / Q6_K(210B) / F16(20B)，含偏移对齐与原始字节回读 |
| `align_64.gguf`、`align_24.gguf` | 非默认对齐；24 是"合法但非 2 的幂" |
| `no_align.gguf` | 缺 `general.alignment` 时按 32 兜底 |
| 9 个反例 | 版本 1 / 版本 99 / 坏 magic / 重复键 / 重复张量名 / 数据截断 / 对齐 7 / 对齐 0 / 量化块不整除 |

- 修复前：**23 过 5 失败**（所有正例卡在版本门）。
- 修复后：**86 项全过**，`-Wall -Wextra` 无警告。
- 算子层回归：`tests/ops_test.cpp` 仍是 55 项全过（没被波及）。

**端到端**：`mini-llama.exe` 能完整跑通自己的 demo 了：

```
$ .\mini-llama.exe inspect-gguf test_dummy.gguf
GGUF文件版本: 3
张量数量: 1
元数据数量: 2
数据偏移量: 160
  名称: dummy_weight
  形状: [2, 2]
  数据类型: f32
  键: test.key
  值类型: uint32
  值: 123              ← 修复前这里是空白
```

修复前这一行就报「不支持的文件版本: 3」；就算放过版本，也会多打印一个空名字的幽灵张量。

**没验证到的**：真实模型文件。这个环境下载被 TLS 凭证问题挡住了
（`curl: (35) schannel: AcquireCredentialsHandle failed`），拿不到线上样本。
你本地如果有 qwen2 的 gguf，直接 `.\mini-llama.exe inspect-gguf 你的文件.gguf` 就能验：
预期打印出全部张量与元数据；如果报「无法计算张量数据大小」，说明遇到了还没支持的类型（比如 IQ 系列）。

### 这一层的遗留

1. 元数据查询每次重开文件扫描（`BuildConfig` 会调 18 次）。功能正确但浪费；下一轮可以做
   "在 `GgufReader` 里保留带类型的值 + 提供 `(const GgufReader&)` 重载"。
2. 反量化（Q4_0/Q6_K → float）还没做，属于 `quant.h` / 权重层。
3. `ReadValueAsString` 对嵌套数组没有深度限制（只有每层元素数上限）。
4. 没有强制校验张量 `offset` 必须是 alignment 的倍数（规范要求，但宽容一点能读更多文件）。

---

## 2026-11-04 · 第三轮：把整个项目拉成可编译基线

### 目标

上一轮结束时，项目还是"5 个文件能编、5 个不能编"。这一轮要把它变成
**整项目可编译 + 4 个测试套件全绿**，也就是后面写 forward 时有地可站。

### 起点复盘：命名空间

上一轮我建议先统一命名空间。实际执行时发现 **5 个 `.cc` 的 `namespace mini_llama` 已经在
15:21 被改成了 `namespace llama`（不是我改的）**。我核对后确认：头文件声明与 `.cc` 定义现在一致，
`tokenizer.cc` / `bpe_tokenizer.cc` 已经能单独编译。所以这一轮从"补缺失的契约头"开始。

> 遗留的小瑕疵：8 处尾注仍写着 `// namespace mini_llama`（纯注释，不影响编译，下次顺手改）。

### 改动文件

| 文件 | 改动 |
|---|---|
| `include/chat.h` | **新增**：`ChatMessage{role, content}` |
| `include/model.h` | **新增**：`ModelConfig` / `LayerWeights` / `MiniLlamaModel` |
| `include/quant.h` | **新增**：`QuantType`、`BlockQ80/Q40/Q41`（1 字节对齐 + 大小断言）、反量化接口 |
| `src/quant.cc` | **新增**：fp16 解码 + Q4_0/Q4_1/Q8_0 反量化 + `ToTensor` / `ToQuantizedTensor` |
| `include/gguf_loader.h` | 补 `#include "model.h"`（返回类型 `MiniLlamaModel` 之前是未声明） |
| `src/gguf_loader.cc` | `kGgmlType*` → `GGML_TYPE_*`（统一到 gguf.h 的枚举）；补 `<stdexcept>`；删掉未使用的 `load_optional_weight` |
| `src/gguf_tokenizer.cc` | `token_type` 数组改用 `std::vector<int64_t>`，对上查询接口 |
| `include/tensor.h` / `src/tensor.cc` | `AssertShape` 支持带张量名；去掉 `const float operator[]` 的无意义 const；`CheckRank` 用上参数名 |
| `src/prompt_builder.cc` | `{Instr::kEndIf}` → `{Instr::kEndIf, "", 0}`（补齐聚合初始化） |
| `CMakeLists.txt` | **重写**：10 个源文件进静态库、Release 默认、`-Wall -Wextra`、4 个测试目标 + ctest |
| `tests/quant_test.cpp` | **新增**：33 项断言 |
| `tests/loader_test.cpp` | **新增**：38 项断言（端到端加载一个现场生成的迷你 qwen2） |

### 关键设计决定

**1. `BlockQ80/Q40/Q41` 的字节布局必须和文件里一模一样。**
`gguf_loader.cc` 是直接把 `ReadGgufTensorRaw` 读出来的原始字节 `memcpy` 进这些结构的，所以：

```cpp
#pragma pack(push, 1)
struct BlockQ80 { uint16_t d; int8_t  qs[32]; };   // 34 字节
struct BlockQ40 { uint16_t d; uint8_t qs[16]; };   // 18 字节
struct BlockQ41 { uint16_t d; uint16_t m; uint8_t qs[16]; };  // 20 字节
#pragma pack(pop)
static_assert(sizeof(BlockQ80) == 34, ...);
```

`static_assert` 是关键：以后谁往结构里加字段，编译期就会挡住，而不是运行期读出一堆垃圾。

**2. fp16 解码手写，不依赖 F16C。**
GGML 的缩放系数 `d`、最小值 `m` 都是 fp16。手写 `HalfToFloat`（含次正规数、±0、inf、nan）
可以让代码在 SSE2 基线上跑，不需要 `-mf16c`。

**3. Q4_0 的 nibble 顺序是"前半/后半"，不是"交错"。**
块里 16 个字节装 32 个 4bit 值：低半字节是这一块的前 16 个元素，高半字节是后 16 个。
写错成 `[lo0, hi0, lo1, hi1, ...]` 也能"跑"，但权重全乱。测试专门盯这一点。

**4. `lm_head` 缺失时复用 `token_embedding`**（llama.cpp 的 tied weights 做法）。
当前实现是复制一份 F32 数据，内存翻倍；以后可以改成指针/引用。这条写在遗留里。

### 验证

**编译**：11 个 `.cc` 全部用 CMake 实际生成的那条命令编译（`-ID:/git_projects/llama/include
-O3 -DNDEBUG -std=c++17 -Wall -Wextra`），**0 错误 0 警告**。

**链接**：`mini-llama` + 4 个测试可执行文件全部链接成功（改之前 `mini-llama` 卡在三个未定义符号）。

**测试**（4 套，共 212 项断言，全过）：

| 套件 | 项数 | 覆盖 |
|---|---|---|
| `ops_test` | 55 | 算子层（上一轮） |
| `gguf_test` | 86 | GGUF 解析（上一轮） |
| `quant_test` | 33 | fp16 解码（含次正规数/inf/nan）、Q4_0/Q4_1/Q8_0 反量化、nibble 顺序、块数校验、`ToTensor` 往返 |
| `loader_test` | 38 | 端到端：现场造一个 1 层迷你 qwen2 → `LoadGgufModel` → 配置/张量名映射/量化保留/反量化抽查/lm_head 回退/缺张量报错 |

`loader_test` 造出来的模型：`dim=64`、4 个 Q 头、2 个 KV 头（头维 16）、FFN 128、词表 8、1 层，
`attn_q` 用 Q8_0、`attn_k` 用 Q4_0，其余 F32，**故意不写 `output.weight`** 来测 lm_head 回退。
它能过，说明 `MapTensorName`、`BuildConfig`、`MapShape`、量化装载、`ValidateLoadedShapes`、
tied weights 这一整条链是通的。

**端到端 demo**：`mini-llama.exe inspect-gguf test_dummy.gguf` 正常输出（版本 3、1 个张量、`test.key = 123`）。

### CMake 本身的坑（重要，得说清楚）

`CMakeLists.txt` 在**这个沙箱环境里没法真的 `cmake --build`**：

- 配置阶段会卡在 "Detecting CXX compiler ABI info" 和 "Performing Test CMAKE_HAVE_LIBC_PTHREAD"；
- 构建阶段 `ninja` 停在 `[0/1]`，没有任何 g++ 子进程。

原因是沙箱禁止子进程通过管道通信，ninja / try_compile 派生的进程写不进管道，于是一直等。
我为了让配置能过，用了 `-DCMAKE_CXX_COMPILER_WORKS=1 -DCMAKE_CXX_ABI_COMPILED=1
-DCMAKE_CXX_STANDARD_COMPUTED_DEFAULT=17 -DCMAKE_CXX_EXTENSIONS_COMPUTED_DEFAULT=1` 跳过探测；
但这只对沙箱有意义，**你本地 `cmake -S . -B build && cmake --build build` 不需要这些参数**。

能验证的部分我都验证了：

```
$ ninja -t targets all | findstr .exe
mini-llama.exe: CXX_EXECUTABLE_LINKER__mini-llama_Release
ops_test.exe: ...
gguf_test.exe: ...
quant_test.exe: ...
loader_test.exe: ...

$ ninja -t commands mini_llama_core | head -3
D:\w64devkit\...\g++.exe -ID:/git_projects/llama/include -O3 -DNDEBUG -std=c++17 -Wall -Wextra -MD -MT ...
```

也就是说：目标图正确、编译参数正确，只是执行被沙箱挡住。所以我改用**逐文件 g++ + 手工链接**
（参数完全照抄上面那条命令）来证明代码本身没问题。

另外：仓库里的 `build/` 目录是 10 月 18 号的旧产物，而且沙箱对它的写入被拒（`Permission denied`），
我没动它。你本地建议先删掉 `build/` 再重新 configure。

### 遗留

1. `lm_head` 复用 `token_embedding` 时复制了一份 F32 数据，内存翻倍 → 改成指针/引用。
2. 反量化只做了 Q4_0/Q4_1/Q8_0，Q4_K/Q6_K 等 K 系列还没有（真实 Q4_K_M 模型会报"未知类型"）。
3. 元数据查询仍然是每次重开文件扫描（`BuildConfig` 调 18 次）。
4. 尾注 `// namespace mini_llama` 还没改（纯注释）。
5. forward / KV cache / 采样 / generate 依然没有 —— 这是下一轮的正题。

---

## 2026-11-04 · 第四轮：K 系列反量化（Q2_K ~ Q8_K）

### 为什么要做这一轮

上一轮结束时，项目能加载 F32 / Q8_0 / Q4_0 / Q4_1。但**现实里的模型几乎都是 K 系列**：
`Q4_K_M` 里混着 Q4_K 和 Q6_K，`Q5_K_M` 用 Q5_K，小模型常见 Q2_K/Q3_K。
`gguf_loader.cc` 遇到这些类型会直接抛 "Unsupported GGUF tensor type"，
所以「能读真模型」这件事卡在这里。

### 参考实现的获取过程（也记一下，免得下次又踩）

位打包这种东西必须对着 ggml 的权威实现写，不能凭记忆。这一轮尝试了：

1. `raw.githubusercontent.com` 直接拉 `ggml-common.h` / `ggml-quants.c` → 超时（文件 200~300KB）
2. `cdn.jsdelivr.net` → 文件能到，但返回 `application/octet-stream`，工具拒绝解析
3. `pip install gguf`（Python 官方实现）→ 网络不通
4. 本机找 llama.cpp 源码 → 没有

最后没有拿到在线参考，于是改用**自洽性 + 位域测试**这条路来保证正确性：

- 每种格式的字节数必须和 GGUF 规范一致（84/110/144/176/210/292），用 `static_assert` 钉死；
- 用**手工构造的块 + 手算期望值**，把每个位域（哪几个 bit 属于哪个元素、scale 的 6bit 怎么拼、
  nibble 的先后顺序）单独测一遍；
- 用「跨块抽查」暴露"块内偏移没有按块重置"这类错误。

> ⚠️ 诚实结论：这套测试能保证**语义、位序、字节布局自洽**，但**不能保证与 ggml 逐比特一致**。
> 见文末「没能验证的部分」。

### 改动文件

| 文件 | 改动 |
|---|---|
| `include/quant.h` | 新增 `QK_K=256`、`K_SCALE_SIZE=12`、6 个块结构体 + `static_assert`、`QuantType` 扩到 10 个值、6 个反量化函数声明 |
| `src/quant.cc` | 实现 `GetScaleMinK4` + 6 个 K 系列反量化；`ToTensor` 覆盖 10 种类型 |
| `src/gguf_loader.cc` | 新增 6 个 `GGML_TYPE_Q*_K` 分支（共用 `LoadKSuperBlocks` 模板）；`load_f32` 改成统一走 `ToTensor` |
| `tests/quant_test.cpp` | 新增 Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K + 契约检查，33 → 86 项 |
| `tests/loader_test.cpp` | 迷你模型放大到 `dim=256 / hidden=512`（K 系列要求 `ne0 % 256 == 0`），`ffn_gate` 用 Q4_K、`ffn_down` 用 Q6_K，38 → 47 项 |

### 六种格式的位布局（实现依据）

所有 K 系列都是 **256 个元素一个超级块**，块里有 fp16 的 `d`（Q2_K/Q4_K/Q5_K 还有 `dmin`），
子块再乘自己的小 scale：

```
值 = d * 小scale * q - dmin * 小min      （Q2_K/Q3_K/Q4_K/Q5_K）
值 = d * 小scale * q                     （Q6_K/Q8_K）
```

| 类型 | 子块 | 每元素 | 关键打包方式 |
|---|---|---|---|
| Q2_K | 16 × 16 | 2 bit | `scales[16]` 每字节：低 4bit = scale，高 4bit = min；`qs` 每字节 4 个 2bit，按 shift 0/2/4/6 分给 4 个子块 |
| Q3_K | 16 × 16 | 3 bit | 低 2bit 在 `qs`，最高位在 `hmask`（位为 0 时值再减 4）；16 个 6bit 有符号 scale（偏移 32）打包进 12 字节 |
| Q4_K | 8 × 32 | 4 bit | `scales[12]` = 8 个 6bit scale + 8 个 6bit min；`qs` 每字节低半给子块 2i、高半给子块 2i+1 |
| Q5_K | 8 × 32 | 5 bit | 同 Q4_K 的 scale/min；第 5 位来自 `qh` 的 32 字节（每 bit 对应一个元素，掩码 `1<<2k` / `2<<2k`） |
| Q6_K | 16 × 16 | 6 bit | 6bit = `ql` 低 4bit + `qh` 2bit，再减 32；`scales[16]` 是 int8；每 128 元素用 8 个 scale（步长 2） |
| Q8_K | 16 × 16 | 8 bit | 纯 int8 × **fp32** 的 d（注意！只有它是 fp32 的 d） |

两个最容易被写错的地方：

**1. Q4_K/Q5_K 的 6bit scale 拼接**（`GetScaleMinK4`）——子块 4~7 的 scale 是
"低 4 位在这个字节、高 2 位在那个字节的高 2 位"拼出来的，而且 min 的拼接用的是**另一组**字节：

```cpp
if (j < 4) { sc = q[j] & 63;  mn = q[j + 4] & 63; }
else {
  sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
  mn = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
}
```

**2. Q3_K 的 12 字节解包**——16 个 6bit 值塞在 12 字节里，解包时**四行的顺序不能换**：
先算 `aux[2]`/`aux[3]`（它们要读原始的 `aux[0]`/`aux[1]`），再覆盖 `aux[0]`/`aux[1]`。
写反了不会崩，只会让 scale 全错。

### 抓到的真 bug

**Q6_K 的块内偏移没有按块重置**。第一版把 `ql_off/qh_off/sc_off` 放在 block 循环外面初始化，
于是第二块开始 `blk.ql + ql_off` 直接越界 → 测试在"跨超级块抽查"那条断言处**崩掉**（不是算错，是段错误）。

这正是我坚持加"跨块抽查"的原因：只测第 0 个元素的话，这个 bug 完全看不出来。

修法：

```cpp
for (const BlockQ6K& blk : blocks) {
  const float d = HalfToFloat(blk.d);
  int ql_off = 0, qh_off = 0, sc_off = 0;   // ← 每个块重置
  ...
}
```

顺带把 `gguf_loader.cc` 里 `load_f32` 那个只覆盖 4 种类型的 switch 换成统一调用 `ToTensor`
（消掉了 `-Wswitch` 的 6 条 warning，以后新增格式只改 quant.cc 一处）。

### 验证

- 11 个 `.cc` 用 CMake 实际参数（`-O3 -DNDEBUG -Wall -Wextra`）编译：**0 错误 0 警告**
- 4 个测试套件：**274 项断言全过**

| 套件 | 项数 | 其中本轮新增 |
|---|---|---|
| `ops_test` | 55 | — |
| `gguf_test` | 86 | — |
| `quant_test` | 86 | 53 项：6 种 K 格式的位域 + 契约（必须是 256 的整数倍、块数必须对） |
| `loader_test` | 47 | 9 项：Q4_K / Q6_K 走完加载器 → 反量化 → 抽查数值 |

K 系列测试是"手工构造块 + 手算期望值"的做法，例如 Q4_K 那块：

```
d=1.0, dmin=0.5, scale=[1,1,1,1,2,2,2,2], min=[1,0,0,0,0,0,0,0], nibble=15
→ 子块0 = 1*15 - 0.5*1 = 14.5     （验证 min 偏移 + 6bit 低位分支）
→ 子块1 = 1*15 - 0     = 15       （验证高半字节 + min=0）
→ 子块4 = 2*15 - 0     = 30       （验证 6bit 高位拼接分支）
```

### 没能验证的部分（重要）

**与 ggml 的逐比特一致性没有验证。** 原因是：这个环境拿不到 ggml 源码做对拍，也没有真实
`.gguf` 模型可以喂进来（网络下载被 TLS 凭证问题挡住）。

能做的自查（你本地一条命令就能验）：

```powershell
.\mini-llama.exe inspect-gguf 你的模型.gguf          # 先确认能解析、类型对
```

更强的验证方式（二选一）：
1. 拿一个真实的 `Q4_K_M` 小模型（比如 Qwen2.5-0.5B-Instruct），加载后跑一次 forward，
   看 logits 分布是否正常（不是 NaN、不是全 0、生成不是乱码）；
2. 同一 prompt 与 llama.cpp 的输出对比——只要 token 序列一致，就说明反量化是逐比特正确的。

如果之后发现数值不对，**第一个要怀疑的就是 `GetScaleMinK4` 和 Q3_K 的解包顺序**，
这两处是唯一"错了也不会崩、只会静默算错"的地方。

### 待办表已更新（见文末）

---

## 2026-11-04 · 第五轮：真模型 + 推理引擎 + CLI（跑通教程）

### 目标

把教程里那三条命令跑起来：`inspect-gguf` → `generate` → `run`。
起点是：仓库里只有 `inspect-gguf`，没有 forward、没有采样、没有 CLI。

### 模型

用 `scripts/download_demo_model.py`（新增，带断点续传）从 ModelScope 拉了
`Qwen2-0.5B-Instruct-Q8_0.gguf`，**531,065,536 字节**，和远端 `Content-Range` 完全一致。

真实结构（用 Range 只读前 6MB 头部 + 我们的 reader 双向验证）：

```
GGUF v3 / 290 张量 / 26 条元数据
qwen2: 24 层, dim=896, ffn=4864, 14 头, 2 KV 头, ctx=32768, rope_theta=1e6, rms_eps=1e-6
张量类型: Q8_0 × 169, F32 × 121
没有 output.weight（lm_head = 词嵌入表）
72 个 QKV bias
没有 general.alignment（走默认 32）
数据起始偏移 5,945,536（独立用 Python 解析得到 5,945,515，向上对齐 32 后一致）
```

### 新增文件

| 文件 | 作用 |
|---|---|
| `include/forward.h` / `src/forward.cc` | 单序列推理引擎 + KV cache |
| `include/sampler.h` / `src/sampler.cc` | 贪心 / 温度 / top-k / top-p 采样，seed 可复现 |
| `src/ops_quant.cc` | `Linear(x, QuantizedTensor)`：Q8_0 专用 GEMV + F32 路径 + 兜底反量化 |
| `include/thread_pool.h` | 常驻线程池（避免每层新建线程） |
| `include/gpt2_pretokenize.h` / `src/gpt2_pretokenize.cc` | GPT-2 正则预分词 |
| `scripts/download_demo_model.py` | 模型下载（断点续传） |
| `src/main.cc` | 重写：`inspect-gguf` / `generate` / `run` / `make-dummy` |

### 五个关键设计

**1. `Linear(x, QuantizedTensor)` 直接算 Q8_0，不反量化成 F32。**
一行权重 = 28 个块，`y[o] = Σ_block d_b · Σ_j qs[j]·x[j]`。内存省 4 倍，带宽也省 4 倍
（0.5B 模型每 token 要读完 506MB 权重，带宽就是瓶颈）。

**2. 线程池 + SSE4.1。** 实测：
- 每层新建 32 线程 → **7.4 tok/s**（线程创建开销吃掉了收益）
- 换常驻线程池 → **15.7 tok/s**
- Q8_0 内积加 SSE4.1（`_mm_cvtepi8_epi32` 把 4 个 int8 转成 float）+ 运行时 `__builtin_cpu_supports` 保护 → **20.2 tok/s**

**3. `lm_head` 改成 tied 标志，不复制。**
原来 `ToQuantizedTensor(token_embedding)` 会复制一份 F32 词表：545MB 内存，而且每个 token
要从内存里搬 545MB。改成 `lm_head_tied = true` 后：前向直接用 `token_embedding`，
读写量降到 136MB（Q8_0）。

**4. 词嵌入按行反量化。**
`DequantizeRow(q, token)` 只解 896 个元素，而不是把 151936×896 整表解成 F32（545MB）。

**5. 补上 GPT-2 预分词。**
之前 BPE 是"整段文本按字节切开再合并"，没有 `? \p{L}+` 这类分段。补上之后
`"The capital of France is"` 切出 `[785, 6722, 315, 9625, 374]`（" of"=315、" is"=374，
和 Qwen2 词表对得上）。

顺手修的：`prompt_builder.cc` 的字符串字面量不处理 `\n` 转义，而 Qwen2 的 chat template 里
全是 `<|im_start|>system\n...`。不修的话整个 prompt 会变成一行、模型看到的东西完全不对。

### 验证：教程三条命令

**① 下载**
```
$ python scripts/download_demo_model.py --dir models/chat
Downloading https://modelscope.cn/models/qwen/Qwen2-0.5B-Instruct-GGUF/resolve/master/qwen2-0_5b-instruct-q8_0.gguf
  -> models/chat\Qwen2-0.5B-Instruct-Q8_0.gguf  (506.5 MB)
  506.5 / 506.5 MB (100%)
Downloaded: models/chat\Qwen2-0.5B-Instruct-Q8_0.gguf (506.5 MB)
```

**② inspect-gguf**
```
$ .\mini-llama.exe inspect-gguf models\chat\Qwen2-0.5B-Instruct-Q8_0.gguf
GGUF文件版本: 3
张量数量: 290
元数据数量: 26
数据偏移量: 5945536
  名称: token_embd.weight
  形状: [896, 151936]
  数据类型: q8_0
```

**③ generate**（教程里给的是裸文本 prompt）

裸文本的效果：

```
$ .\mini-llama.exe generate --model ... --prompt "The capital of France is" --n-predict 3 --seed 42
tokens: [785, 6722, 315, 9625, 374]
generated tokens: [32671, 624, 32]
trace summary: status=ok prompt_tokens=5 generated=3 prefill_ms=... decode_ms=... tok_s=...
```

**注意**：裸文本的输出是 `" ______.\nA"` 这种。这不是 bug —— 我把最后位置的 top-10 logits
打出来，**" Paris" 排在第 2**（15.61 vs 15.90），前 8 名全是下划线家族。这是
Qwen2-**Instruct** 在**没有 chat 模板**时的分布（它只被训练过按对话格式回答）。
教程里也写了"短 smoke 不要求生成内容好看"。

用真正的 chat 格式，输出完全正确：

```
$ .\mini-llama.exe generate --model ... --prompt "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n" --n-predict 8 --seed 42
tokens: [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, ...]
generated tokens: [785, 6722, 315, 9625, 374, 12095, 13]
text: The capital of France is Paris.
trace summary: status=ok prompt_tokens=26 generated=7 prefill_ms=1055.9 decode_ms=345.8 tok_s=20.24
```

**④ run**
```
$ "Hello`n/stats`n/exit`n" | .\mini-llama.exe run models\chat -n 8 --seed 42
模型: models\chat\Qwen2-0.5B-Instruct-Q8_0.gguf
输入 /exit 退出，/stats 看统计，/clear 清空对话

> assistant: Hello! How can I assist you today?

> [stats] messages=2 context_tokens=29 generated_total=9 tok_s=23.79

> [bye]
```

chat template 由 `LoadChatTemplateFromGguf` 从 GGUF 里读出来、用我们自己那个迷你 Jinja
引擎执行（`{% for %}` / `{% if %}` / `{{ '...' + message['role'] + ... }}`），
说明模板引擎能处理真实的 Qwen2 模板。

### 回归

4 个测试套件仍然全绿（`loader_test` 从 47 → 50 项，因为词嵌入改成压缩态、lm_head 改成 tied）：

| 套件 | 项数 |
|---|---|
| ops_test | 55 |
| gguf_test | 86 |
| quant_test | 86 |
| loader_test | 50 |

**⑤ CMake 构建（补验，之前误判为"沙箱里跑不了"）**

之前 ninja generator 在沙箱里卡死（`[0/1]` 不动、没有 g++ 子进程），我误以为 CMake 整个不能用。
换 `-G "MinGW Makefiles"` 之后**完整构建成功**：

```
$ cmake -S . -B build -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
$ cmake --build build -j4
[100%] Built target loader_test
[100%] Built target mini-llama
$ ctest --test-dir build --output-on-failure
1/4 Test #1: ops .......  Passed    0.08 sec
2/4 Test #2: gguf ......  Passed    0.09 sec
3/4 Test #3: quant .....  Passed    0.07 sec
4/4 Test #4: loader ....  Passed    0.09 sec
100% tests passed out of 4
```

用 CMake 产出的 exe 再跑一次 chat 格式 generate：`tok_s=28.62`（比手工 g++ 构建的 25 更高一点）。

结论：**ninja 是沙箱特有问题**，你本地用默认 generator 应该没事；万一也卡住，加
`-G "MinGW Makefiles"` 即可。

**⑥ 补丁：Windows 控制台中文乱码**

你本地跑 `inspect-gguf` 看到的是：

```
=== GGUF鏂囦欢淇℃伅 ===
GGUF鏂囦欢鐗堟湰: 3
```

**不是程序坏了，是编码**。源码和字符串都是 UTF-8，而 Windows 控制台默认代码页是 936（GBK），
把 UTF-8 字节按 GBK 解释就成了这样。验证方法：把同一行字节分别解码

```
UTF-8 解码: === GGUF文件信息 ===
GBK  解码: === GGUF鏂囦欢淇℃伅 ===   ← 和截图逐字一致
```

修法（`src/main.cc` 的 `main()` 开头）：

```cpp
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);   // 输出：中文不再乱码
  SetConsoleCP(CP_UTF8);         // 输入：run 模式里打中文也不会变成 GBK 字节
#endif
```

`SetConsoleCP` 这条别省：只修输出的话，`run` 里输入中文照样是坏的
（控制台交给程序的是 GBK 字节，tokenizer 拿到的就是垃圾）。

踩到的小坑：MinGW 的 libstdc++ 已经在 `os_defines.h` 里定义了 `NOMINMAX`，
直接 `#define NOMINMAX` 会触发 `-Wmacro-redefined` 警告，所以要先 `#ifndef` 再定义。

**不改代码的等价方案**（记在这里，万一以后在别的机器上遇到）：

```powershell
chcp 65001 > $null
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
[Console]::InputEncoding  = [System.Text.Encoding]::UTF8
```

验证：`main.cc` 编译 0 警告、`ctest` 4/4、`inspect-gguf` 输出 **1251 行 / exit=0**
（之前截图上停在「元数据数量」只是截图裁掉了，全量输出是完整的）。

**⑦ 补丁：`inspect-gguf` 打印词表刷屏**

修完编码后你贴了一张满屏 `Ġvolumes... ĠĠĠĠ...` 的截图。那是 `PrintGgufInfo` 在打印元数据时，
把 `tokenizer.ggml.tokens`（151,936 项，1.52MB）和 `tokenizer.ggml.merges`（1.67MB）
**整个数组当成一行**输出了。`Ġ` 是 GPT-2 字节级 BPE 里空格（0x20 → U+0120）的表示，`Ċ` 是换行，
词表里本来就存成这样。

这不是 bug，但输出设计有问题——终端刷 1.5MB 没有意义。改成超长值截断：

```cpp
constexpr size_t kMaxPrintValue = 160;
if (kv.value_str.size() > kMaxPrintValue) {
  std::cout << "  值: " << kv.value_str.substr(0, kMaxPrintValue)
            << " ...（已截断，完整值 " << kv.value_str.size() << " 字节）\n";
}
```

效果：`inspect-gguf` 从「一行 1.5MB」变成 **1248 行、最长行 189 字符**，词表和 merges 只显示开头
一小段并注明真实大小。`ctest` 仍然 4/4。

**⑧ 补丁：`-n` 参数从来没生效过（回复"说到一半就停"的真正原因）**

你截图里三句回复都在 10~15 个 token 处硬截断，问是不是有长度限制。有，但**根因是个 bug**：

```
$ run ... -n 8     → 生成了 9 个 token
$ run ... -n 120   → 还是 9 个 token   ← 参数完全没起作用
```

`ParseOptions` 只认 `--` 开头的参数：

```cpp
if (a.rfind("--", 0) == 0) { ... }   // 只匹配 "--"
```

而教程和习惯用法都是 `-n 10`。于是 `-n` 被当成**位置参数**、`10` 也被当成位置参数，
`values` 里根本没有 "n" 这个键，`GetInt("n", ...)` 静默回落到默认值 16。
所以每句话说到 16 个 token 就停，而且没有任何提示 —— 看起来就像"模型不想说了"。

修了三处：

1. **解析支持单横线**（同时排除 `-1` 这种负数值）：
   ```cpp
   auto is_option = [](const std::string& s) {
     if (s.size() < 2 || s[0] != '-') return false;
     if (std::isdigit(static_cast<unsigned char>(s[1])) != 0) return false;
     return true;
   };
   ```
2. **截断时明确告知**：`[截断] 达到单次生成长度上限（-n 8，--ctx 512）`
3. **`run` 的默认 `-n` 从 16 提到 128**（128 token ≈ 100 个汉字，够一条完整回复）

验证：

```
$ run ... -n 8      → "是的，我明白什么是质数" + [截断] 提示（正好 8 token）
$ run ... -n 120    → "…质数是一个数，其只有1和它本身两个正因数。例如，3, 5, 7, 11, 13都是质数。"
$ run ...（默认 128）→ "我是来自阿里云的大规模语言模型，我叫通义千问。"（完整，无截断提示）
```

顺带一提：截图里「给我说出从1到1000的所有质数」→「1000 这是一个1000的质数」，这个**不是截断**
（-n 加大也一样），是 0.5B 模型的算术能力不行。列素数这种任务得换更大的模型或自己写代码。

### 遗留

1. **prefill 没有批处理**：26 个 token 用了 1.05s，其实是 26 次单 token 前向。做成矩阵乘能快 5~10 倍。
2. 裸文本输出不好看是模型特性，但 `run` 里始终走 chat 模板，不受影响。
3. `\p{L}` 用"非 ASCII 字节都算字母"近似，中文够用，严格 Unicode 分类没做。
4. 新加的三块（预分词 / 采样器 / 模板转义）还没有独立单元测试，只有端到端验证。
5. ~~`cmake --build` 在这个沙箱里跑不了~~ → 已补验：换 `-G "MinGW Makefiles"` 可以完整构建，
   ninja generator 才是沙箱特有问题（见上面第 ⑤ 节）。

---

## 2026-11-24 · 第六轮：接入 bench / debug 模块

### 来源

你给了一份参考实现（`D:\Desktop\新建 文本文档.txt`），里面是另一个更成熟的 mini_llama 项目：
`debug.h` + `debug.cc`（`BenchmarkResult` / `DumpTensorShape` / `DumpLogitsTopK` / `DumpKvCacheInfo` /
`RunBenchmark`）+ 一个 1900 行的 main（generate / run / inspect / bench / cuda-info）。

按你的要求：**只取 debug 部分，核心逻辑不改**；main 只补 debug 相关的入口（`bench` 子命令）。

### 改动文件

| 文件 | 改动 |
|---|---|
| `include/debug.h` | **新增**：`BenchmarkResult`（原样）+ 三个 dump 函数 + `RunBenchmark` + 权重占用统计 |
| `src/debug.cc` | **新增**：参考实现的核心逻辑（partial_sort 取 top-k、计时结构、KV cache 信息） |
| `include/forward.h` | `Engine` 加三个只读访问器：`n_layers()` / `k_cache()` / `v_cache()`（debug 需要看 cache） |
| `src/main.cc` | 新增 `CmdBench`（bench 子命令）+ include + usage |
| `CMakeLists.txt` | 加 `src/debug.cc` |

### 类型适配（核心逻辑没动，只换了皮）

| 参考实现 | 本项目 | 处理 |
|---|---|---|
| `namespace mini_llama` | `namespace llama` | 改名 |
| `Tensor logits = ForwardBatch(...)` | `const std::vector<float>& Engine::Forward(...)` | `DumpLogitsTopK` 收 `vector<float>`；形状行单独打一行 |
| `KvCache cache`（4D Tensor：`cache.keys.shape`） | `Engine` 内部展平的 `[layers][seq][kv_dim]` | 加只读访问器，dump 时按 3 维打印，layers / heads / head_dim 从 `config()` 取 |
| `MiniSampler` + `SamplingParams` | `Sampler` + `SamplerConfig` | 构造参数对齐，benchmark 固定贪心（`temperature=0`） |
| `MiniLlamaContext` / `MiniBatch` | `Engine` / `Forward(token,pos)` | prefill 就是循环喂 token |
| `ModelWeightBytes` / `ModelWeightBytesF32` | 本项目没有 | 在 debug.cc 里实现：10 种量化类型逐个数块大小 |
| `ITokenizer*` | 同名 | dump top-k 时顺带打印 token 文本（参考实现没有，算是加法） |

没搬的东西（本仓库没有对应能力）：`--quant`（运行时重量化）、`--threads`、`--backend/--device`（CUDA）、
`--dump-logits`（落盘）、`BenchmarkRepeated`（参考 main 里也没被调用）。

### 用法

```powershell
# 基本 benchmark
.\build\mini-llama.exe bench models\chat -n 16 --seed 42 --ctx 512

# 带 debug dump（每步打印 logits top-5 和 KV cache 状态）
.\build\mini-llama.exe bench models\chat -p "Hi" -n 3 --seed 7 --ctx 64 --verbose
```

### 实测输出

```
Benchmark: models\chat\Qwen2-0.5B-Instruct-Q8_0.gguf
  prompt: "hello" (1 tokens)
  n_predict: 16
  seed: 42
  ctx: 512
  verbose: false

Results:
  prompt tokens:     1
  generated tokens:  16
  Decode tokens:     15
  prefill time:      36.37 ms
  Decode time:       502.26 ms
  total time:        538.63 ms
  tokens/s (total):  29.70
  tokens/s (Decode): 29.87

  weight memory:
    actual:    525120000 bytes (500.79 MB)
    f32 equiv: 1976131072 bytes (1884.59 MB)
    savings:   3.76x compression
```

`--verbose` 的效果（节选）：

```
[verbose] prefill 1 tokens
  tensor: logits shape=[151936] dtype=f32 size=151936
  logits top-5:
    [  0] id=    11 value=15.824543  token=','
    [  1] id=    13 value=12.941298  token='.'
    ...
  KV cache: layers=24 seq_len=64 n_kv_heads=2 head_dim=64
    current_pos: 0
    keys shape: [24, 64, 128] (768 KB)
```

### 验证

- 构建：`[100%] Built target mini-llama`，0 错误 0 警告
- `ctest`：4/4 通过（没影响原有测试）
- 数字自洽：`actual 500.79MB` 和 506MB 的 GGUF 文件（含词表/元数据）对得上；
  `3.76x` 压缩比也和 Q8_0 理论值（4 字节 → 34/32 ≈ 1.06 字节）吻合

### 遗留

1. `bench` 只有单次运行，没有 warmup + 多轮取平均（参考实现的 `BenchmarkRepeated` 没搬）。
2. 没有 `--dump-logits`（把每步 logits 落盘，方便跨实现对比）。
3. `bench` 固定贪心采样，`--temp/--top-k/--top-p` 没暴露。

---

## 2026-11-24 · 第七轮：quant 模块增强（量化方向 + 块级 Linear）

### 来源

你给了参考项目的 `quant.h` + `quant.cc`。它比我们现有的多了**六个能力**，但**没有** K 系列反量化
（它的 `QuantType` 只有 F32/Q80/Q40/Q41）。

所以这一轮的做法是：**保留我们的 K 系列，把参考实现的"量化方向"能力并进来**。

### 新增能力

| 函数 | 作用 |
|---|---|
| `FloatToFp16` | fp32 → fp16 位模式（量化时要存缩放系数 d） |
| `QuantizeToQ80` / `QuantizeToQ40` | F32 张量 → 块序列（**之前只能反量化，不能量化**） |
| `LinearQ80` / `LinearQ40` / `LinearQ41` | 块级 Linear：权重保持压缩态边算边解，不生成临时 F32 权重 |
| `MatmulQ80` / `MatmulQ40` | 老式写法（先整体反量化再 matmul），用于对照 |
| `CompareMatmulError` / `CompareQ40Error` | 同一权重下"F32 算"与"量化后算"的最大绝对误差 |
| `ParallelFor(total, body)` | 加到 `thread_pool.h`，块级 Linear 用它把输出行分给线程池 |

### 一处重要的语义变更

老式反量化（Q8_0/Q4_0/Q4_1）从**"整张拉平切块"**改成**"按行切块"**：

```
旧：blocks = ceil(元素总数 / 32)
新：每行 blocks_per_row = ceil(行宽 / 32)，总块数 = 行数 × blocks_per_row
```

为什么必须改：参考实现的量化器是**按行**写块的（行尾不足 32 个补 0），反量化必须配套，
否则"量化 → 反量化"在行宽不是 32 的倍数时会错位。GGUF 里本来就是沿 ne0（最内层）分块，
所以新语义反而更贴近真实格式。

**连带修改**：`quant_test` 里有个用例用形状 `{8,8}` 配 2 个块（旧语义下等于 64 个元素 = 2 块）；
新语义下 `{8,8}` 是 8 行、每行 1 块 = 8 块，对不上。改成 `{2,32}`（2 行、每行 1 块 = 2 块），
断言值不变。**这个改动第一次跑测试时直接 SIGILL 崩溃**——因为异常在 main 里没被捕获，
`__cxa_throw` → `std::terminate` → `trap`。用 gdb 才定位到。

### 改动文件

| 文件 | 改动 |
|---|---|
| `include/quant.h` | 新增 6 组函数声明 |
| `src/quant.cc` | 新增 ~380 行；替换三个老式反量化为按行版本；补 `<algorithm>/<cmath>/<limits>`、`ops.h`、`thread_pool.h` |
| `include/thread_pool.h` | 新增 `ParallelFor(total, body)` |
| `tests/quant_test.cpp` | 修 `{8,8}` → `{2,32}`；新增两个测试函数（量化往返、块级 Linear） |

### 验证

- 构建：0 错误 0 警告
- `ctest`：4/4 通过；`quant_test` 从 **86 → 98 项**断言
- 新增断言：Q8_0 往返相对误差 < 1%、Q4_0 < 15%（4bit 只有 16 档）、全零张量不产生 NaN、
  `LinearQ80` 与 F32 相对误差 < 2%、`LinearQ40` < 20%、批量输入形状正确、两个 `Compare*` 可调用
- **回归真模型**（这是关键）：换掉反量化实现后，
  `generate` 仍然输出 `The capital of France is Paris.`，`bench` 仍是 ~28 tok/s

### 没搬的部分

参考实现里有两个 NEON（ARM）优化分支：`LinearQ80`/`LinearQ40` 的 SIMD 内核。
我们跑 x86，`__ARM_NEON` 不成立，参考代码自己会退回标量路径——所以**只搬了标量实现**，
没有把那两段 NEON 代码复制进来（复制了也是死代码，还影响阅读）。

---

## 2026-11-29 · 第八轮：接入线程池/算子分发（thread_pool + dispatch）

### 来源与取舍

你给的参考文件是四个：`thread_pool.cc`、`ops.cc`、`matmul_dispatch.cc`、两个头文件。
它们和我们已有实现**大面积重叠**，所以按"谁更好用谁"逐个判断：

| 参考文件 | 处理 | 理由 |
|---|---|---|
| `thread_pool.cc` | **并入**（线程数 API + 异常回传 + 任务阈值） | 这三样我们都没有 |
| `ops.cc` | **不并** | 我们的 RmsNorm/Softmax 支持 N 维、Rope 支持 3D 和 GQA 校验；参考版只有 1D/2D，换过去是退化 |
| `matmul_dispatch.cc` | **只并线程部分** | 参考版 `Matmul` 的 `kSimd` 直接回落到 threaded；我们是 axpy 行累加，真的跑了 SIMD |
| `matmul_dispatch.h` / `ops.h` | 不动 | 接口我们更全（多了 `MatmulMode` 参数默认值等） |

### 改动

**1. `include/thread_pool.h`（重写，140 → 220 行左右）**

| 新增 | 说明 |
|---|---|
| `GetThreadCount()` / `SetThreadCount(n)` | `n<=0` 表示自动（硬件并发数）；用函数内 `static` 保证全程序一份 |
| `ParallelForSlices(total, slices, body)` | 显式指定切片数（矩阵乘按 MAC 决定，不受 `kMinChunk` 干扰） |
| `ParallelFor(total, body)` | 默认版：按 `GetThreadCount()` 切；任务太碎（`total < threads*16`）就不并行 |
| 异常回传 | worker 里 `catch(...)` 存 `exception_ptr`，全部结束后在调用线程 `rethrow` |

以前 `ThreadPool::Run` 的注释写着"fn 不能抛异常"，现在改成**允许抛**——这是参考版最有价值的一条。

**2. `src/matmul_dispatch.cc`**

删掉 `ParallelForRows`（每次调用现造 `std::thread`），改用 `ParallelForSlices`（常驻池）。
`ChooseThreadCount` 从 `hardware_concurrency()` 改成 `GetThreadCount()`，这样 `--threads` 能影响它。

**3. `src/ops_quant.cc`**

切片数从"池大小"改成"`GetThreadCount()` 与工作量取 min"，否则 `--threads` 对主链路（量化 Linear）无效。

**4. `src/main.cc`**

`generate` / `run` / `bench` 都支持 `--threads <n>`；`bench` 头部多打一行 `threads: N`。

**5. `tests/ops_test.cpp`**

新增 `TestThreadPool()`（6 项断言）：线程数 API、1 vs 4 线程结果一致、worker 异常回传、小任务走调用线程。

### 实测（真模型 Qwen2-0.5B-Q8_0，bench -n 16）

| `--threads` | Decode tok/s |
|---|---|
| 1 | 14.81 |
| 2 | 22.59 |
| **4** | **27.65** |
| 8 | 25.74 |
| 0（自动 = 32） | 26.08 |

两个结论：

1. **4 线程就基本到顶**，再加线程不再变快——因为每 token 要把 500MB 权重读一遍，瓶颈在**内存带宽**，不在算力。这正好印证参考文档那句"线程数不会让所有场景都更快"。
2. 不同线程数下输出**完全一致**：`--threads 1` 与 `--threads 8` 都输出 `[785, 6722, 315, 9625, 374, 12095, 13]` / `The capital of France is Paris.`

### 验证

- 构建 0 错误 0 警告
- `ctest` 4/4；`ops_test` 从 55 → **61 项**
- 真模型输出未变

### 遗留

1. `ThreadPool` **不可重入**：worker 里再调 `ParallelFor` 会踩坏共享状态（死锁或串行错乱）。
2. `SetThreadCount` 只能让池"少用"线程，不能超过池初始大小（`min(核数-1, 32)`）。
3. 这批线程相关代码没有"线程数 vs 吞吐"的自动化基准（上面的表是手跑的）。

---

## 2026-11-29 · 第九轮：从参考 forward 里抽两个小改进

### 结论先说：这份文件大部分**不能**合并

你给的文件其实是 4 个文件拼在一起（1480 行）：

| 行号 | 是什么 | 处理 |
|---|---|---|
| 1-789 | `forward.cc`（**CUDA 版**） | 不能整份合，只抽两个小改进 |
| 791-815 | `thread_pool.h` | 上一轮已合并，**逐行一致** |
| 819-901 | `thread_pool.cc` | 上一轮已合并，**逐行一致** |
| 904-1480 | `ops.cc` / `matmul_dispatch.cc` / 两个头 | 我们的更强，不并 |

`forward.cc` 三个硬依赖挡着：`cuda_attention.h` 等 4 个 CUDA 头、`MiniLlamaContext` + `KvCache`
类、`Tensor::ReshapeChecked/ShapeStringShort`。而且它是**单 token** 的
（`ForwardToken(ctx, model, token)`），和我们 `Engine::Forward(token, pos)` 是同一套设计，
只是它把状态放在 `ctx` 里。**它里面没有批处理**（搜不到 `ForwardBatch`/`MiniBatch`）。

### 抽走的两样东西

**1. KV cache 寻址封装**（`include/forward.h`）

以前到处手写 `(layer * max_seq + pos) * kv_dim + kv_head * head_dim`，现在收成
`RowOffset / KLayerSlot / VLayerSlot / KSlot / VSlot` 五个私有内联函数。
纯可读性改动，零风险。

**2. 注意力按头并行**（`src/forward.cc`）

参考版的 `AttentionForward` 用 `ParallelFor(n_heads, ...)` 把 14 个 Q 头分给线程；
我们原来是串行。改法：
- 每个头一份独立的分数缓冲 `head_scores_[head]`（原来共用一个 `scores_`，并行会互相踩）
- `n_ctx >= 128` 时才并行（阈值：短上下文派活开销 > 收益）
- 用 `ParallelForSlices(n_heads, min(GetThreadCount(), n_heads), ...)`

### 实测

| 场景 | 结果 |
|---|---|
| 短上下文（1 token prompt，n=16，4 线程） | 27.23 / 27.25 / 27.00 tok/s（改前 27.65，**同量级，无回归**）|
| 长上下文（209 token prompt） | prefill 8481ms（40.6ms/token）；decode 23.19 tok/s |

**诚实结论**：按头并行的收益 **< 2%**。算一下就知道：ctx=209 时注意力占用
`14 头 × 209 × 64 × 2 × 24 层 ≈ 9M MAC / 500M ≈ 1.8%`，再怎么并行也就省 1.8%。

这正好印证一条工程原则：**优化前先算"这块占总时间多少"**（Amdahl 定律的通俗版）。
注意力是"看起来最像模型"的部分，但它的计算量只占 1.8%，真正的大头是 Linear（98%）。

### 顺带得到的证据

209 token 的 prompt 花了 **8.5 秒**（40.6ms/token），和单 token decode 一样慢——
再次证明 prefill 完全没有复用权重。这才是该优化的地方（批处理后预计 ~1 秒）。

---

## 2026-12-05 · 第十轮：golden logits 对拍（C++ ↔ NumPy 参考实现）

### 为什么要做

推理引擎的 bug 大多**不会崩**：eps 用错、RoPE 位置偏、GQA 映射歪、KV cache 写错 pos、
lm_head 转置反了——程序照跑，只是输出质量下降。靠"看生成的句子"判断不了是哪一环错了。

所以补一条独立第二实现：NumPy 重写一遍前向，把**每一步的 logits** 都落盘，逐步和 C++ 比。
这样"输出不对"就能变成"第 7 步 abs_error=3e-3"。

### 改动

| 文件 | 改动 |
|---|---|
| `src/main.cc` | 新增 `--dump-logits <dir>`；dump 模式下**逐 token** 跑并强制 **greedy（argmax）**，落盘 `logits_stepN.bin`、`prompt_tokens.txt`、`generation_tokens.txt` |
| `scripts/gguf_reference.py` | **新增**：GGUF v2/v3 解析 + F32/F16/Q8_0/Q4_0/Q4_1 反量化 + NumPy 前向（NeoX / Normal 两种 RoPE）|
| `scripts/compare_logits.py` | **新增**：比文件集合、比数值（abs/rel）、比 top-1 与生成 token 序列 |
| `scripts/test_golden.py` | **新增**：一键跑「C++ dump → Python 参考 → 比较」 |
| `CMakeLists.txt` | 注册 `golden-logits` CTest（只在 Python3 + 模型都在时才注册），TIMEOUT 900 |

### 三个关键设计

**1. Python 不重写分词。** 直接读 C++ 导出的 `prompt_tokens.txt`。
分词（GPT-2 BPE + mini-Jinja）有它自己的测试，不该在 golden 里重复实现两遍、
也不能让分词误差污染前向对比。

**2. dump 时逐 token，不用批处理。** Python 参考实现是 `forward_token(pos, token)` 粒度的，
要逐步对齐，C++ 必须每一步都留下 logits；批处理只保留最后一步。
（正常推理时批处理仍然是最优路径，两者并存。）

**3. 相对误差的门槛改成 `max(1e-3, 1% × max|py|)`。**
书里的 `|py| >= 1e-3` 在 tiny model 上够用，但真实模型 logits 跨度 ±15，
一个接近 0 的 logit 上 1e-4 的绝对差就会算出 **5%** 的相对误差——纯属误报。
先按实测 1.2e-4 的绝对误差跑，再把门槛提到 0.15 量级，rel 立刻落到 4.7e-4。

### 实测（Qwen2-0.5B-Instruct-Q8_0）

| prompt | 步数 | max_abs_error | max_rel_error | top-1 | 生成 token |
|---|---|---|---|---|---|
| `Hello` | 4（1 prefill + 3 decode）| **1.21e-4** | 4.73e-4 | 全中 | `[11, 358, 2776, 264]` 两边一致 |
| `The capital of France is` | 8（5 prefill + 3 decode）| **1.01e-4** | 3.32e-4 | 全中 | `[32671, 624, 32, 13]`（" Paris."）两边一致 |

`ctest` 5/5（新增的 `golden-logits` 3.15s）。

这个 1e-4 量级正好符合预期：Q8_0 反量化的**两条路径完全独立**（C++ 手写位运算 /
NumPy 向量化），24 层累积下来能对上 1e-4，说明算子顺序、RoPE 风格、GQA 映射、
bias、tied lm_head 全都一致。

### 踩到的三个坑（都已修）

1. **编码**：Python `subprocess` 默认按 GBK 解码 C++ 的 UTF-8 输出 →
   `UnicodeDecodeError`，而且会**把子进程打断**（看起来像 C++ 崩了）。
   修法：`subprocess.run(..., encoding="utf-8", errors="replace")`。

2. **临时目录**：受限环境里 `tempfile.mkdtemp()` 建出来的目录**后续不可写**
   （`os.access` 说可写，实际 `CreateDirectory` 报 WinError 5），
   连带该目录也删不掉。修法：改用普通 `makedirs` + 时间戳命名；
   临时目录放在 `artifacts/` 下而不是系统 `%TEMP%`。

3. **指标**：见上面第 3 点，相对误差在近零 logit 上没有意义。

4. **旧二进制静默忽略新参数**：`build/mini-llama.exe` 如果是在加 `--dump-logits` 之前编的，
   它会把未知参数**默默吞掉**、按普通生成跑；命令返回 0，但一个文件都没写，
   看起来像"脚本路径写错了"。修法：`test_golden.py` 跑完 C++ 后检查
   `prompt_tokens.txt` 是否存在，不存在就直接提示"二进制可能是旧版本，先 `cmake --build build`"。
   另外 Windows 上默认路径要带 `.exe`（`build/mini-llama` 永远 `exists()` 为假）。

### 已知限制

- 只支持 GGUF v2/v3 + `F32/F16/Q8_0/Q4_0/Q4_1`；K 系列（Q4_K/Q6_K）要补反量化才能对拍。
- golden 验证的是**数学正确性**（F32 计算路径），量化本身的误差看 `quant_test`。
- `artifacts/` 下三个空目录是上面第 2 个坑的残留（沙箱 ACL），本地 `rd /s /q artifacts` 即可。

### 怎么用

```powershell
# 一键（推荐）
python scripts/test_golden.py --prompt "The capital of France is" -n 4

# 或者手动三步
.\build\mini-llama.exe generate --model models\chat\Qwen2-0.5B-Instruct-Q8_0.gguf `
    --prompt "Hello" --n-predict 4 --dump-logits artifacts\dump
python scripts\gguf_reference.py --model models\chat\Qwen2-0.5B-Instruct-Q8_0.gguf --dump-dir artifacts\dump
python scripts\compare_logits.py --dump-dir artifacts\dump

# 或者交给 ctest
ctest --test-dir build -R golden-logits --output-on-failure
```

**以后改了 `forward.cc` / `ops.cc` / `rope` / KV cache / 量化内核，先跑这个。**

---

## 如何自己跑验证

```powershell
cd D:\git_projects\llama

# 方式一：CMake（正常机器上用这个；沙箱里 ninja 会被挡住）
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure

# 方式二：手工编译（等价于 CMake 生成的那几条命令）
$inc = "-Iinclude"
$core = "src\tensor.cc src\ops.cc src\matmul_dispatch.cc src\gguf.cc src\quant.cc src\gguf_loader.cc src\tokenizer.cc src\bpe_tokenizer.cc src\gguf_tokenizer.cc src\prompt_builder.cc"
g++ -std=c++17 -O3 -DNDEBUG -Wall -Wextra $inc src\main.cc $core -o mini-llama.exe

# 四个测试套件（共 212 项断言）
g++ -std=c++17 -O3 -DNDEBUG $inc tests\ops_test.cpp    $core -o ops_test.exe;    .\ops_test.exe
g++ -std=c++17 -O3 -DNDEBUG $inc tests\gguf_test.cpp   $core -o gguf_test.exe;   .\gguf_test.exe out
g++ -std=c++17 -O3 -DNDEBUG $inc tests\quant_test.cpp  $core -o quant_test.exe;  .\quant_test.exe
g++ -std=c++17 -O3 -DNDEBUG $inc tests\loader_test.cpp $core -o loader_test.exe; .\loader_test.exe out
```

期望输出：`55 / 86 / 86 / 47` 项全过，失败 0。
想验证 AVX2 路径和性能差异，把 `-O3` 换成 `-O3 -mavx2` 或 `-O3 -march=native`。
`tests\*.cpp` 不参与主程序构建，删掉不影响任何东西。

---

## 待办总表

| 层 | 事项 | 状态 |
|---|---|---|
| 算子层 | matmul / Linear 分发四模式实现 | ✅ 完成 |
| 算子层 | RmsNorm 漏除 dim、条件判断误用 `&&`、扩到 N 维 | ✅ 完成 |
| 算子层 | RoPE 支持 GQA、三维批量、cos/sin 复用 | ✅ 完成 |
| 算子层 | Softmax/SiLU/SwiGLU/Argmax 维度放宽 + 数值稳定 | ✅ 完成 |
| 算子层 | 形状契约校验（错误信息带形状） | ✅ 完成 |
| 算子层 | cache blocking / GEMV 专用路径 | ⬜ 可选优化 |
| 张量层 | `tensor.h:31` const 返回值警告 | ✅ 完成 |
| 张量层 | `AssertShape` 支持带张量名的报错 | ✅ 完成 |
| 构建 | CMake 补全 10 个 .cc、Release 默认、4 个测试目标 | ✅ 完成 |
| 构建 | 仓库 `build/` 是旧产物，建议本地删掉重配 | ⬜ 待做 |
| 契约 | `chat.h` / `model.h` / `quant.h` | ✅ 完成 |
| 上层 | 命名空间统一（`mini_llama` → `llama`） | ✅ 完成 |
| 上层 | 尾注里 8 处 `// namespace mini_llama` | ⬜ 待做（纯注释） |
| 权重层 | GGUF 解析 5 个硬 bug | ✅ 完成 |
| 权重层 | `GgmlType` 枚举编号对齐规范 | ✅ 完成 |
| 权重层 | 量化张量字节数按块计算 | ✅ 完成 |
| 权重层 | `ReadGgufTensorRaw` 的 `streampos::max()` 恒为 0 | ✅ 完成 |
| 权重层 | fp16 解码 + Q4_0/Q4_1/Q8_0 反量化 | ✅ 完成 |
| 权重层 | K 系列反量化（Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K） | ✅ 完成 |
| 权重层 | 与真实 Q4_K_M 模型对拍（本地一条命令，见上一节） | ⬜ 待你验 |
| 权重层 | IQ 系列（IQ2_XXS/IQ4_NL…，少数模型会用） | ⬜ 未开始 |
| 权重层 | `lm_head` 复用 `token_embedding` 改成引用（省一半内存） | ⬜ 待做 |
| 权重层 | 元数据查询改成读已解析的 `GgufReader`（省 18 次重开文件） | ⬜ 待做 |
| 分词 | BPE 补 pre-tokenize（正则分段） | ✅ 完成 |
| 分词 | 严格 Unicode `\p{L}` 分类（现在是"非 ASCII 都算字母"） | ⬜ 待做 |
| 推理 | forward + KV cache | ✅ 完成 |
| 推理 | 采样器（greedy / 温度 / top-k / top-p） | ✅ 完成 |
| 推理 | `generate` 子命令 | ✅ 完成 |
| 推理 | `run` 交互模式 + chat template + /stats + /exit | ✅ 完成 |
| 推理 | prefill 批处理（现在 26 token 要 1s） | ⬜ 待做 |
| 推理 | 多轮对话复用 KV cache（现在每轮重新 prefill） | ⬜ 待做 |
| 测试 | 预分词 / 采样器 / 模板转义的独立单元测试 | ⬜ 待做 |
| 推理 | top-p/temperature 的默认值调优 | ⬜ 可选 |
| 调试 | `bench` 子命令（计时 + 权重占用 + verbose dump） | ✅ 完成 |
| 调试 | `DumpLogitsTopK` / `DumpKvCacheInfo` / `DumpTensorShape` | ✅ 完成 |
| 调试 | `bench --repeat N`（warmup + 多轮取平均） | ⬜ 待做 |
| 调试 | `--dump-logits <dir>`（每步 logits 落盘，便于跨实现对比） | ⬜ 待做 |
