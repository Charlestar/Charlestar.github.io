---
layout: post
title: "FlashInfer：面向 LLM Serving 的可组合 GPU Kernel 库"
subtitle: "从动态请求形状到 plan/run、JIT 与后端分派"
date: 2026-05-13
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 70
technology_year: 2025
mathjax: true
tags: [GPU优化, FlashInfer, LLM推理]
---

FlashAttention 证明了改变数据搬运方式可以显著加速精确注意力，但在线 LLM serving 面对的问题远比一组规则的 $$Q, K, V$$ 矩阵复杂：每个请求的长度不同，KV Cache（键值缓存）分散在非连续的物理页中，batch 组成每轮都在变化，prefill（预填充）与 decode（解码）阶段的 Query 长度迥异，而且还可能同时叠加 GQA（Grouped-Query Attention，分组查询注意力）、MLA（Multi-head Latent Attention，多头潜在注意力）、低精度缓存、滑动窗口和自定义 mask。

FlashInfer 的定位，正是为这类高度动态的推理负载提供可组合的 GPU kernel 与生成基础设施。它专注于底层计算与调度，不负责 HTTP 接口、请求队列或业务路由；上层的 vLLM、SGLang 等推理引擎（serving runtime）可以把核心算子委托给它执行。

理解 FlashInfer 的关键不在于死记一串 API 名称，而是看清三层边界：上层 runtime 提供什么 metadata，FlashInfer 怎样据此规划并选择/生成 kernel，以及 GPU 又如何高效执行异构请求的注意力计算。

## Kernel、Kernel Library 与 Serving Engine

这三个概念经常被混在一起：

| 层次 | 负责什么 | 例子 |
| --- | --- | --- |
| GPU kernel | 完成一次具体并行计算 | attention、sampling、grouped GEMM |
| kernel library | 提供多类 kernel、生成和分派 | FlashInfer |
| serving engine | 管理请求、缓存、调度、API 和 worker | vLLM、SGLang |

可以类比餐厅：kernel 是某位厨师完成一道工序，kernel library 是后厨的菜谱和工位集合，serving engine 则负责接单、排队、备料、组合工序和上菜。

安装了 FlashInfer，不代表每次 attention 都会自动调用它；上层引擎往往会根据具体形状和硬件条件，在 FlashInfer、FlashAttention、cuDNN、Triton 或 TensorRT-LLM kernel 等多个后端（backend）之间分派。反过来，单独调用 FlashInfer 也不会自带 continuous batching（连续批处理）或 prefix cache（前缀缓存），因为这些属于上层 runtime 的请求与缓存状态管理。

## 为什么 Serving 需要很多 Attention Kernel

训练中的 batch 常被 padding 成规则矩形，每个样本序列长度接近。在线服务则可能在同一轮出现：

```text
request A: prefill 2048 new tokens, KV length 0
request B: decode 1 new token,    KV length 8192
request C: chunked prefill 256,   KV length 4096
request D: speculative verify 5,  KV length 1200
```

即使数学上都在计算缩放点积注意力 $$\operatorname{softmax}\!\left(\frac{QK^T}{\sqrt{d}}\right)V$$（其中 $$d$$ 为 `head_dim`，并按需叠加 causal 等 mask），不同形状下的最优并行与访存方式也截然不同：

- **长 Query 的 prefill**：多条 Query 共享同一批 KV，矩阵规模大、数据复用高，容易吃满 Tensor Core 算力（偏计算受限）；
- **单 token decode**：1 个 Query 向量要扫描很长的历史 KV，数据复用极低，瓶颈主要落在显存带宽（偏内存带宽受限）；
- **GQA**：Query head 数多于 KV head 数（多组 Query 共享同一份 KV），将共享同一 KV head 的多个 Query head 打包到同一个计算分块（tile）中，可以复用片上加载的 K/V、显著抬高算术强度；
- **Paged KV**：物理缓存按页分散存储，kernel 必须通过 page table 做间接寻址；
- **Ragged batch**（变长不规则批次）：把不同长度请求紧凑拼在一起而非补齐（padding）到统一长度，每条请求的有效起止边界各不相同；
- **MLA**：将 K/V 压缩为低维潜在向量（latent cache），矩阵吸收后 Q/K 与 V/O 的维度及内存布局均不同于标准 MHA/GQA；
- **低精度 KV（如 FP8/NVFP4）**：读取缓存的同时还需读取缩放因子（scale）并在片上反量化。

显然，不存在一个固定分块（tile）和固定线程网格的 kernel 能在所有组合上都达到最优。FlashInfer 所强调的“可定制（customizable）”，正是在这片庞大的组合空间中，通过规划、模板化生成与后端分派给出匹配的 GPU 实现。

## Paged KV Cache 的输入长什么样

假设 page size 为 4，物理 KV pool 中有许多 pages。三个请求使用的页表可能是：

```text
request 0 -> page [7,  2], last_page_len = 3
request 1 -> page [9],     last_page_len = 4
request 2 -> page [1, 5, 8], last_page_len = 1
```

为了把这些不等长的页表紧凑存进一维张量，推理引擎通常采用 CSR（Compressed Sparse Row，压缩稀疏行）风格的 `indptr + indices` 表示：

```text
paged_kv_indptr = [0, 2, 3, 6]
paged_kv_indices = [7, 2, 9, 1, 5, 8]
last_page_len = [3, 4, 1]
```

其中 `indptr[i]:indptr[i+1]` 切片给出第 $$i$$ 个请求占用的物理 page IDs。对至少占用 1 页的请求，其有效 KV token 总长度为 `kv_len = (num_pages - 1) * page_size + last_page_len`（空 KV 时页数为 0）：

```text
request 0 pages = indices[0:2] = [7, 2]    -> 1*4 + 3 = 7 KV tokens
request 1 pages = indices[2:3] = [9]       -> 0*4 + 4 = 4 KV tokens
request 2 pages = indices[3:6] = [1, 5, 8] -> 2*4 + 1 = 9 KV tokens
```

Query 侧同样用 `qo_indptr`（`qo` 指 Query 与 Attention Output，二者 token 数一一对应）描述每个请求本轮包含多少新 token。例如 `qo_indptr = [0, 1, 2, 258]` 表示前两个请求各解码 1 个 token，第三个请求在做长度为 256 的 chunked prefill。Kernel 读取这些 metadata 后，才能精准定位每条请求的 Query 片段与对应的 KV 页序列。

物理 KV pool（以单个 K 或 V 张量为例；部分接口也支持将 K、V 合并为带维度 2 的 5D 张量）常见有两种内存布局：

```text
NHD: [num_pages, page_size, num_kv_heads, head_dim]
HND: [num_pages, num_kv_heads, page_size, head_dim]
```

字母 `N`、`H`、`D` 分别对应页内 token 维（`page_size`）、KV head 维（`num_kv_heads`）和通道维（`head_dim`）。NHD 在写入单个新 token 时跨 head 连续，与投影层输出格式自然衔接；HND 则让同一 KV head 在一页内的多个 token 连续排布，在 `page_size > 1` 时往往更契合按 head 沿序列扫描的注意力访存模式。最佳布局取决于具体 kernel 实现，调用方必须确保实际 tensor 内存排布与 wrapper 声明的 `kv_layout` 严格一致，否则轻则数值错误，重则显存越界。

## Ragged KV 与 Paged KV 的差别

Ragged 表示把各请求的有效 K/V 紧凑拼接：

```text
K/V storage: [request0 tokens][request1 tokens][request2 tokens]
kv_indptr:    [0, len0, len0+len1, len0+len1+len2]
```

它适合已经有连续拼接数据、一次性 prefill 等场景。Paged 表示则通过 page IDs 指向长期 KV pool，更适合请求动态增长和释放的 serving。

两者都避免了把整个 batch pad 到统一最大长度，但底层的地址结构截然不同：ragged 只需一次偏移即可连续读写，paged 则要经过页表间接寻址。Runtime 负责决定缓存的物理组织方式，FlashInfer 则为两种模式提供各自对应的 wrapper 接口与 metadata 契约。

## 为什么接口分成 plan 和 run

执行一个动态 batch 前，需要完成不少不属于核心矩阵乘的工作：解析 indptr、估计每条序列的工作量、把任务分配给 thread blocks、准备临时 buffer 和选择 kernel variant。

FlashInfer 的许多 wrapper 将过程分成两步：

```text
qo_indptr + page table + lengths + heads + dtype
                      │
                      ▼
                    plan()
          scheduling metadata / workspace
                      │
               can be reused when valid
                      ▼
             run(query, kv_cache)
                      │
                      ▼
                 attention output
```

`plan()` 负责解析问题规格并生成辅助调度信息，`run()` 则留在热路径上专注执行 GPU 计算。在一次典型的 LLM 前向步骤中，几十层 Transformer 往往共享完全相同的 batch 组成、Query 长度与 KV 页表；因此只需在步首执行一次 `plan()`，即可让所有注意力配置相同的层直接复用这份计划，大幅分摊调度准备开销。

不过，“可复用”以 metadata 未变化为前提。一旦新请求加入、旧请求结束、页表新增物理页或 Query 长度改变，上层 runtime 必须按 API 契约重新执行 `plan()` 或更新对应的固定缓冲区。若拿过期的计划去执行新布局，kernel 会按旧的偏移与任务划分读写显存，造成结果错误或越界访问。

官方文档也明确划清了 CUDA Graph 与 `torch.compile` 的捕获边界：`plan()` 包含主机侧解析与划分逻辑，通常留在图外执行；`run()` 则依赖预分配且地址稳定的 workspace 和 metadata buffer 进入图捕获路径。

## 用工作量规划解决长短不一

如果简单地让“一个请求对应一个 CTA（Cooperative Thread Array，即 CUDA 中的 thread block）”，在长短请求混跑时极易出现严重的负载不均：假设请求 A 的 KV 长度为 128，请求 B 为 128k，负责 A 的 SM（Streaming Multiprocessor，流多处理器）很快空闲，整轮耗时会被 B 的单个 CTA 拖死。

更合理的调度器（scheduler）会综合 Query 数量、KV 长度与 head 数做负载均衡：把超长请求沿 KV 维切分成多个分块，分配给多个 CTA 并行计算，最后再把各分块的局部注意力结果合并；对于极短请求，则可以合并调度以减少发射浪费。

这正是 serving attention 与规则训练 attention 的核心差异：GPU 工作划分不仅取决于张量总尺寸，更取决于批内每条请求的长度分布。FlashInfer 论文提出的 load-balanced scheduling，目标就是在动态长度分布下维持较高的硬件并行度，同时兼容需要静态资源配置的 CUDA Graph。而长请求之所以能安全地拆给多个 CTA 分别计算，背后的数学基础就是下一节要说的注意力状态可合并性。

## Attention State 为什么可以合并

对于同一个固定 Query 向量 $$q$$，把它的 KV 集合拆成互不重叠的两段 $$A$$ 和 $$B$$。记注意力打分为 $$s_j = q \cdot k_j / \sqrt{d}$$，在子集 $$A$$ 上执行局部注意力时，只需保存**两个状态**，就能无损保留合并所需的全部信息：

- 局部归一化输出向量：$$O_A = \dfrac{\sum_{j \in A} e^{s_j} v_j}{\sum_{j \in A} e^{s_j}}$$；
- 局部对数归一化因子（log-sum-exp）：$$\mathrm{LSE}_A = \log \sum_{j \in A} e^{s_j}$$。

这与 FlashAttention 在线 Softmax 内部维护的 $$(o, m, l)$$（局部输出、当前最大打分、平移后的指数和）完全等价——因为 $$\mathrm{LSE} = m + \log l$$ 把两个标量统计量压缩成了一个数值稳定的标量（实现中常使用以 2 为底的 $$\log_2$$ 以匹配硬件 `exp2` 指令）。

已知两段各自的状态 $$S(A) = (O_A, \mathrm{LSE}_A)$$ 和 $$S(B) = (O_B, \mathrm{LSE}_B)$$ 后，合集 $$A \cup B$$ 的精确注意力状态可以直接解析合成：

$$
\mathrm{LSE}_{A\cup B} = \log\left(e^{\mathrm{LSE}_A} + e^{\mathrm{LSE}_B}\right)
$$

$$
O_{A\cup B} = e^{\mathrm{LSE}_A - \mathrm{LSE}_{A\cup B}} O_A + e^{\mathrm{LSE}_B - \mathrm{LSE}_{A\cup B}} O_B
$$

抽象地写成状态合并算子，就是：

$$
S(A\cup B)=\operatorname{merge}(S(A),S(B))
$$

这个满足结合律的递归合并性质，直接支撑了多种 serving 优化：

- **Split-KV 并行**：超长 KV 由多个 CTA 分段计算，再归约合并；
- **前缀/后缀分离**：多个请求共享的系统提示词前缀与各自的私有后缀分开计算后再合并；
- **分层存储注意力**：位于不同显存/缓存层级的 KV 分别计算后再合并；
- **Cascade Attention**：将共享前缀的访问合并成一次批量扫描，减少重复读 HBM（高带宽显存）。

需要注意的是，合并绝不是对 $$O_A$$ 与 $$O_B$$ 做简单平均：Softmax 的分母跨越整个 KV 集合，公式中的权重 $$e^{\mathrm{LSE}_A - \mathrm{LSE}_{A\cup B}}$$ 恰好代表子集 $$A$$ 在全局分母中的占比，只有按此重标定才能得到与一次性扫描完全等价的精确注意力。

## Cascade Attention 解决什么

假设一批请求共享同一段很长的系统前缀 $$(K_s, V_s)$$，同时各自带有不同的私有后缀 $$(K_i, V_i)$$。朴素做法会为每条请求独立扫一遍共享前缀：

```text
Q0 attends [shared prefix + suffix0]
Q1 attends [shared prefix + suffix1]
Q2 attends [shared prefix + suffix2]
```

当批内有 $$B$$ 条 decode 请求时，同一份 $$(K_s, V_s)$$ 要从 HBM 重复读取 $$B$$ 次。Cascade Attention 把共享前缀与私有后缀拆成两级：先将多条请求的 Query 打包在一起，对共享前缀 $$(K_s, V_s)$$ 做一次批量注意力，把多次内存带宽受限的扫描合并为一次数据复用更高的加载，分别算出每条 Query 各自的前缀状态 $$S_{q_i}(\text{prefix})$$；再与每条请求独立算出的私有后缀状态 $$S_{q_i}(\text{suffix}_i)$$ 合并。

这里要分清共享的边界：**Cascade Attention 共享的是前缀 $$(K_s, V_s)$$ 的显存读取机会，而不是不同 Query 的注意力输出**。每条 Query 对应的状态 $$S_{q_i}(\text{prefix})$$ 仍依赖各自的 $$q_i$$，不能因为前缀相同就把请求 A 的注意力状态直接套给请求 B；正如官方[递归注意力定义](https://docs.flashinfer.ai/tutorials/recursive_attention.html)所强调的，状态合并始终发生在“同一个固定 Query + 互不重叠 KV 子集”的前提下。

它与 RadixAttention 等前缀缓存机制正好分工互补：上层 runtime 负责识别哪些请求的 KV 前缀物理共享，底层 FlashInfer kernel 负责利用这份共享树结构把重复访存压下来。

实际收益取决于共享前缀长度、共享同一前缀的请求数量、私有后缀占比以及具体 wrapper 实现。如果前缀很短，或者同一前缀只被极少数请求共享，额外增加的状态合并开销可能会抵消访存节省，因此命中 prefix cache 并不代表总能获得同等比例的 kernel 加速。

## JIT 为什么适合 Attention 变体

一个 attention variant 可能在 score 上加入：

- causal/sliding-window/custom mask；
- RoPE（旋转位置编码）或其他位置处理；
- logits soft cap（对注意力打分施加 `tanh` 软上限，如 Gemma 2）；
- KV scale 与反量化；
- 自定义 score transform。

如果为每种 head dimension、dtype、page size、mask 和 GPU 架构预编译全部组合，包体、编译时间和维护成本都会急剧膨胀。JIT（Just-In-Time compilation，即时编译）在首次遇到具体规格时生成并编译专用 kernel，把静态配置固化为编译期常量：

```text
variant = hash(
  GPU architecture,
  CUDA/toolchain,
  head dimensions,
  q/kv/output dtype,
  page size,
  mask/position variant,
  compile options
)
```

编译器由此可以消除不需要的分支、选择 tile 和生成对应指令。但 JIT 把成本移到了首次使用：冷启动可能出现明显延迟，多进程同时编译还会争抢资源。

生产环境应：

- 枚举允许上线的模型与 variant，提前预热；
- 持久化并验证编译缓存；
- 将缓存键与 GPU、驱动、CUDA、PyTorch 和 FlashInfer 版本绑定；
- 限制用户输入直接制造无限 variant；
- 编译失败时记录 backend 回退，而不是静默忽略。

## Workspace 与 CUDA Graph

许多 wrapper 需要由调用方传入或由内部持有一块 workspace（辅助工作区显存，用于存放分段归约的中间输出和调度元数据）。预分配的价值在于避免每个 decode step 动态申请显存，同时保证 CUDA Graph 所需的指针地址稳定。

动态 serving 与静态 graph 的矛盾通常通过“固定容量 buffer + 动态有效范围”来化解：

```text
buffer capacity: max_batch / max_pages / max_tokens
actual workload: indptr + lengths + valid counts
```

每轮只更新 buffer 里的实际 metadata，而张量地址和最大容量保持不变。Workspace 过小会导致无法规划大负载；设置过大又会挤压 KV Cache 空间，降低并发上限。因此它应与模型权重、KV pool 和其他图缓冲区一并纳入显存预算。

使用 CUDA Graph 并不意味着所有 CPU 开销都会消失。请求调度、物理页分配、tokenization 以及 `plan()` 本身往往仍位于图外，性能剖析（profile）时必须同时观察 CPU timeline 与 GPU timeline。

## FlashInfer 不只包含 Attention

项目当前还覆盖 sampling、speculative sampling（推测采样验证）、RoPE/page 操作、量化、grouped GEMM（分组矩阵乘法）与 MoE（Mixture of Experts，混合专家模型）等 serving kernel。它们遵循同一设计逻辑：针对 LLM runtime 中高频出现、但输入形状动态多变的算子，提供可组合的优化实现与调度接口。

这不意味着上层 engine 会整套绑定 FlashInfer。一个生产系统完全可能组合使用 FlashInfer attention、另一套 MoE 通信库以及 PyTorch sampling；排查后端分派（backend dispatch）时，需要逐算子、逐阶段确认。

## 如何确认实际调用了什么

“依赖列表中有 FlashInfer”不能证明热点走了 FlashInfer。确认路径可按以下层次：

1. 查看引擎启动日志中的 attention/sampling/MoE backend；
2. 在已知不支持的形状上强制 backend，观察是否明确报错；
3. 用 PyTorch profiler/Nsight Systems 查看实际 kernel 名和时间线；
4. 使用 FlashInfer 提供的调用日志/转储能力定位 wrapper；
5. 将目标 backend 与 reference/backend-off 基线做 A/B。

常见回退原因包括 GPU 架构、head dimension、dtype、mask、KV layout、量化 scale 或功能组合尚未覆盖。回退本身未必是错误，但静默回退会让性能归因完全失真。

## 正确性测试应该覆盖哪些边界

先用小尺寸 FP32/PyTorch attention 建立 reference（参考基准），再测试实际低精度路径。测试矩阵至少应包括：

- prefill、decode、append 与 speculative verify；
- causal、non-causal、sliding window、自定义 mask；
- MHA、GQA，以及 Q/K 与 V/O 拥有不同 `head_dim` 的结构（如 MLA）；
- ragged 与 paged KV、NHD 与 HND；
- 空/极短序列、非整页尾部、极长序列；
- BF16/FP16/FP8/NVFP4 及 scale 边界；
- CUDA Graph 下多轮 page table 更新；
- 多 GPU 架构与软件版本。

低精度计算和不同的归约顺序不要求逐 bit 相等，但必须满足预先定义的误差预算，并检查 NaN/Inf、全 mask 行和越界 page index。

## Microbenchmark 怎样避免误导

单个规则 shape 的 kernel latency 只是起点。Serving 评测应扫描：

```text
batch size
query length distribution
context length distribution
num_qo_heads / num_kv_heads
head dimensions
page size and last-page utilization
dtype / quantization
prefill-decode mixture
shared-prefix ratio
```

先预热 JIT 与 allocator，再用 CUDA Event 或官方 benchmark 测 GPU 时间；单独记录 `plan()` 耗时与首次编译时间，避免与稳态 kernel latency 混在一起。随后按线上 shape 频率加权，最终落回到 TTFT（Time To First Token，首字延迟）、TPOT（Time Per Output Token，单 token 生成延迟）、吞吐、峰值显存和 SLO goodput（满足服务等级目标的有效吞吐）。

如果 profiler 显示主要时间耗在 tokenizer、MoE all-to-all、CPU scheduler 或网络流式输出上，更换 attention backend 很难带来显著端到端收益；单算子微基准的第一名，也不自动转化为完整引擎的端到端领先。

## 小结

FlashInfer 位于 serving runtime 与 GPU 硬件之间：runtime 把动态请求压成 indptr、page table、长度和 layout，FlashInfer 用 plan 建立工作划分，再通过专用或 JIT kernel 执行 attention、sampling 与其他算子。

它的技术主线是处理异构：不同 Query/KV 长度、不同缓存布局、不同注意力变体和不同硬件。掌握 paged/ragged metadata、attention state 合并、plan/run 边界和 backend dispatch 后，就能判断一次性能变化究竟来自 kernel、本轮形状，还是上层调度与缓存。

## 参考资料

- [FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving](https://arxiv.org/abs/2501.01005)
- [FlashInfer 官方文档](https://docs.flashinfer.ai/)
- [FlashInfer Attention API](https://docs.flashinfer.ai/api/attention.html)
- [FlashInfer KV Cache Layout 教程](https://docs.flashinfer.ai/tutorials/kv_layout.html)
- [FlashInfer 官方仓库](https://github.com/flashinfer-ai/flashinfer)
