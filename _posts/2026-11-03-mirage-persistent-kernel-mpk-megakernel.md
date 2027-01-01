---
layout: post
title: "Mirage Persistent Kernel（MPK）：把整张 LLM 推理图编译进单个 Megakernel"
subtitle: "从跨算子 HBM 往返到片上 CTA 任务图与事件同步，拆解常驻 Megakernel 的编译与运行时"
date: 2026-11-03
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: gpu-runtime-precision
series_order: 85
technology_year: 2026
tags: [GPU优化, LLM推理, 工程实践]
---

在前面的 [CUDA Graph 静态图回放]({% post_url 2026-01-30-cuda-graph-llm-serving-static-replay %})、[算子融合]({% post_url 2026-04-13-residual-rmsnorm-kernel-fusion %})、[torch.compile]({% post_url 2026-05-29-torch-compile-llm-serving-graph-breaks %}) 和 [FlashInfer]({% post_url 2026-08-17-flashinfer-deep-dive %}) 里，我们一直在传统的 **kernel-per-operator（单算子单内核）** 范式内做极致优化：把零碎逐元素算子融进相邻大算子，再把剩下的百余次内核启动打包进 CUDA Graph，消除 CPU 侧逐个下发的驱动延迟。

但只要切入 **低批量、延迟敏感的 LLM 解码场景**（例如单路交互、实时 Agent 推理或小模型高响应服务），用 [Nsight Systems]({% post_url 2026-10-23-gpu-profiling-nsight-systems-compute %}) 拉开时间线，立刻就会看到一连串刺眼的缝隙——即便已经开了 CUDA Graph 与 `torch.compile`，GPU 仍远远跑不满理论显存带宽。

2025 年 5 月，Stanford Hazy Research 在 [Llama-1B Megakernel 工程实验](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) 里把这笔账算得很直白：Llama-3.2-1B（1.24B 参数，BF16 权重约 2.48 GB）在单张 H100（3.35 TB/s 带宽）上的纯带宽极限是每秒约 1350 次前向（单 token 约 0.74 ms）；可实测一个极简空 Kernel 在 CUDA Stream 上启动约需 **2.1 μs**，放进 CUDA Graph 里仍要约 **1.3 μs**。全模型 16 层、每层约 7 个 Kernel 共 112 次切换，只要每次边界加上尾波拖尾与冷启动取数停顿凑出 5 μs 气泡，吞吐就会从 1350 直接腰斩到 **~770 token/s**，vLLM 与 SGLang 在该负载下的有效显存带宽利用率甚至不超过 50%。他们通过手工编写单个常驻 **Megakernel**，把 H100 带宽利用率推到 **78%**（单步压入 **1 ms** 以内，B200 上压到 **< 680 μs**）。

然而手工为每个模型、每种硬件写一整套常驻解释器工程代价太高。CMU Zhihao Jia 团队与清华大学、NVIDIA、密歇根大学等合作提出的 **Mirage Persistent Kernel（MPK）**（[arXiv:2512.22219](https://arxiv.org/abs/2512.22219)，2025 年 12 月发布 v1、2026 年 6 月更新 v2 并发表于 **[OSDI ’26](https://www.usenix.org/conference/osdi26/presentation/cheng)**，开源于 [mirage-project/mirage](https://github.com/mirage-project/mirage)），给出了第一个**自动把多卡 PyTorch LLM 推理图编译并执行进单个常驻 Megakernel** 的编译器与运行时系统。

本文沿着“**为什么 CUDA Graph 仍拆不掉核间栅栏 → MPK 的 SM 级任务图（`tGraph`）编译变换 → 核内并行运行时、混合派发与分页共享内存 → 实测与批量权衡边界**”拆清整套设计。

## 一、从 CUDA Graph 到 Megakernel：核间隐式栅栏到底锁死了什么？

传统 GPU 编程模型把每个算子封装成一个独立 Kernel：硬件调度器把该 Kernel 的所有线程块（CTA）动态派发到各颗 SM（Streaming Multiprocessor）上执行；由于不同 CTA 之间不保证同时驻留，GPU 运行时必须在同一条 CUDA Stream 的相邻 Kernel 之间强制插入**隐式全局内核栅栏（implicit kernel barrier）**——前一个 Kernel 的最后一条 CTA 彻底退场前，后一个 Kernel 的第一条 CTA 绝不能启动。

CUDA Graph 只是把 CPU 下发命令的开销压缩了，**它并没有改变“算子级全局栅栏”这一硬件执行契约**。这导致四项结构性损耗同时存在：

1. **尾波空转（Tail-Wave Stragglers）**：当某个算子切出的线程块数量不能整除物理 SM 数时，最后一波只有部分 SM 在跑，其余 SM 只能干等全局栅栏放行。以 Hazy Research 给出的直观例子来说：Llama-1B 的 Down-Projection 切出 512 个线程块，放到拥有 148 颗 SM 的 B200 上跑，$$512 = 3 \times 148 + 68$$，最后一波只有 68 颗 SM 干活，其余 **80 颗 SM** 在栅栏前整片空转。
2. **跨算子软件流水被硬切断**：现代 Hopper / Blackwell GPU 靠异步拷贝（TMA）与 Tensor Core / CUDA Core 交错执行隐藏访存延迟。传统模式只能在**单个 Kernel 内部**做任务内流水（intra-task pipelining）；一旦跨算子边界，共享内存（SMEM）随 Kernel 退出即刻销毁，前一个算子收尾时无法提前预取下一个算子的权重，下一个算子启动时必须从冷态重新填满流水线，在每个边界反复制造“内存流水气泡”。
3. **计算与通信只能整算子串行**：在张量并行（TP）中，`MatMul` 后面紧跟 `AllReduce` 或 `AllGather`。从真实数据依赖看，集合通信的每一个输出分片只依赖 `MatMul` 对应的那一块输出 Tile；但内核级依赖迫使 `AllReduce` 等**整块 `MatMul` 的全部 SM 算完**才能启动。即便是 NVIDIA 的 Programmatic Dependent Launch（PDL，`cudaGridDependencySynchronize`），同步粒度依然停留在整网格级别，且需要大幅改动 Kernel 控制流。
4. **中间激活被迫反复往返 HBM 与 CPU 步间同步**：相邻算子只要未被融进同一 Kernel，上一个算子的中间激活就必须落地到片外 HBM、再由下一个算子重新读回；同时 vLLM/SGLang 在每一步解码之间还要回到 CPU 做连续批处理（continuous batching）与分页 KV 元数据更新，引入额外的 CPU–GPU 同步延迟。

![传统多 Kernel / CUDA Graph 串行回放与 MPK 单常驻 Megakernel 架构对比](/assets/images/diagrams/mpk-megakernel-vs-cudagraph.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：上部展示传统多 Kernel 与 CUDA Graph 回放的算子级全局栅栏、尾波空转及片外 HBM 往返；下部展示 MPK 单常驻 Megakernel 将 SM 静态划分为 Scheduler Warps 与 Worker SMs，在 Tile 级事件计数器驱动下通过分页共享内存预取与 NVSHMEM 异步任务重叠计算与通信。

**常驻 Megakernel（Persistent Kernel）** 用一种看似激进却极符合硬件直觉的方式打破了这四道墙：只发起**一次** Kernel 启动，让每颗物理 SM 恰好常驻一个永不退出的线程块（CTA），整张模型的多层计算、KV 元数据更新与跨卡 NVSHMEM 通信，全部化作细粒度任务在核内靠设备端事件计数器接力推进。

## 二、MPK 编译器：把张量计算图降维成 SM 级线性化 `tGraph`

要把任意 PyTorch 模型自动编译成常驻 Megakernel（用户侧只需 `torch.compile(backend=MPK)` 或数行接口声明），MPK 首先需要一种比“算子级计算图”更贴近硬件的中间表示。论文 [§3](https://arxiv.org/html/2512.22219v2) 提出了 **SM 级任务图 `tGraph`**：

- 图是严格的**二分交替结构**，节点只有两类：**Task（任务）** 与 **Event（事件）**。
- 每个 **Task** 是运行在**单颗物理 SM** 上的计算或通信工作单元（例如某块 `MatMul` Tile、某个 `Attention` 分片或一块 `NVSHMEM AllReduce` 分片）。
- 每个 **Event** 是任务间的轻量同步点：Task 只能从它所依赖的 Event 接收启动边，并在完成后向它所触发的 Event 发出通知边；当某 Event 累计收齐所有前驱 Task 的完成计数时即被激活。

把计算图编译成能被 GPU 核内运行时零间接寻址高效执行的 `tGraph`，MPK 编译器（论文 §4.1）依次执行五道关键变换：

### 1. 算子分解（Operator Decomposition）与细粒度依赖分析

编译器沿每个算子的输出张量维度切分出互不重叠的输出 Tile，每个 Tile 对应一个 SM 级 Task；切分策略以**最小化设备显存（HBM）到共享内存的数据搬运量**为目标，默认生成数量与物理 SM 数成正比的任务以保证负载均衡。

接着对共享同一张量的任意两个算子，编译器检查每一对任务 $$(t_1, t_2)$$：当且仅当 $$t_1$$ 的输出张量区域与 $$t_2$$ 的输入张量区域存在交集时，才插入一个同步事件 $$e$$ 与两条有向边 $$(t_1, e)$$、$$(e, t_2)$$。例如当 `MatMul` 紧接逐元素 `AllReduce` 时，每个 `AllReduce` 任务只与产出该分片的单个 `MatMul` 任务连边——**天然把“全算子等待”拆解成了“单 Tile 级流水”**。

### 2. 两类对称事件融合（Event Fusion）

朴素逐对建边会产生大量冗余同步点。对任意事件 $$e$$，记触发它的前驱任务集合为 $$\operatorname{InTasks}(e)$$，依赖它的后继任务集合为 $$\operatorname{OutTasks}(e)$$。MPK 定义了两条精确等价的事件融合规则（论文 Definition 4.1 & 4.2）：

- **后继集融合（Successor-Set Fusion）**：若两个事件满足 $$\operatorname{OutTasks}(e_1) = \operatorname{OutTasks}(e_2)$$，说明下游消费者本来就必须同时等两者全完成，分开计数毫无调度增益，直接合并为单一事件 $$e'$$：

$$
\operatorname{InTasks}(e') = \operatorname{InTasks}(e_1) \cup \operatorname{InTasks}(e_2), \qquad \operatorname{OutTasks}(e') = \operatorname{OutTasks}(e_1)
$$

- **前驱集融合（Predecessor-Set Fusion）**：若两个事件满足 $$\operatorname{InTasks}(e_1) = \operatorname{InTasks}(e_2)$$，说明两者在同一时刻被同一批生产者激活，直接合并为单一事件 $$e'$$：

$$
\operatorname{InTasks}(e') = \operatorname{InTasks}(e_1), \qquad \operatorname{OutTasks}(e') = \operatorname{OutTasks}(e_1) \cup \operatorname{OutTasks}(e_2)
$$

### 3. 图规范化（Normalization）与 BFS 线性化（Linearization）

事件融合精简了图规模，却给 GPU 核内数据结构留下两个硬骨头：第一，单个 Task 可能同时依赖或触发多个 Event，若为每个任务描述符预留变长数组，显存和访存开销都太大；第二，融合后单个 Event 可能一次扇出触发几十上百个 Task，存储显式邻接表同样昂贵。

MPK 用两道极为优雅的图论变换把运行时的任务/事件描述符压缩成了**定长结构**：

1. **`tGraph` 规范化（Normalization）**：一旦某个任务 $$T_0$$ 触发多个事件 $$e_1, \dots, e_k$$（或依赖多个事件），编译器引入一个过渡事件 $$e'$$ 和 $$k$$ 个不做计算的空任务（dummy tasks）做扇出/扇入中转，从而保证**规范化后每个任务最多只有 1 个依赖事件 ID 和 1 个触发事件 ID**。因为 LLM 推理图本质上是“深而窄”的链式结构（极少宽并行分支），论文实测规范化引入的额外开销始终 **< 1%**。
2. **`tGraph` 线性化（Linearization，论文 Algorithm 1）**：基于广度优先搜索（BFS）为所有任务重排全局编号。每当一个事件 $$e$$ 出队时，算法立刻把所有以 $$e$$ 为依赖事件的任务连续追加到任务数组 $$T$$ 中，并在某个下游事件 $$e'$$ 的全部前驱任务均已入队后将 $$e'$$ 推入事件队列。

这一步的数学结果非常漂亮：**任意事件 $$e$$ 所要派发的全部下游任务，在最终任务数组 $$T$$ 里一定占据一段连续区间 $$[\text{first\_task}, \text{last\_task})$$！** 因此 GPU 设备显存中每个 Event 描述符只需存三个整数：`trigger_needed`、`first_task` 和 `last_task`——彻底消灭了指针追踪与变长邻接表。

至于每个计算 Task 在单颗 SM 上跑的具体 CUDA 代码，MPK（§4.2）调用了 **Mirage 线程块级超优化器（superoptimizer）** 自动搜索最优的共享内存布局、寄存器复用与任务内软件流水；跨卡通信 Task 则直接生成调用 **NVSHMEM** 的设备端原语。

## 三、核内并行运行时：SM 静态分区、混合派发与分页共享内存

编译出线性化 `tGraph` 后，MPK 仅发起**一次** CUDA Kernel 启动，整个核内并行运行时（论文 §5）直接在 GPU 内部接管全部调度与同步。

### 1. SM 静态角色划分：Worker SM 与 Scheduler Warp

MPK 在 Kernel 启动时就将整张 GPU 的物理 SM 静态划分为两类角色，总 CTA 数与物理 SM 数严格 1:1 对齐，消除任何运行期上下文切换或重映射开销（论文 Table 1）：

| GPU 型号 | 物理 SM 总数 | Worker SM 数（1 CTA/SM） | Scheduler SM 数（每 SM 4 Warp） | 调度器保留 SM 占比 | 分页 SMEM 容量（32 KB/页） |
| --- | ---: | ---: | ---: | ---: | --- |
| **NVIDIA A100** | 108 | 104 | 4 SM（16 调度 Warp） | 3.70% | 5 页 / SM（160 KB） |
| **NVIDIA H100** | 132 | 128 | 4 SM（16 调度 Warp） | 3.03% | 7 页 / SM（224 KB） |
| **NVIDIA B200** | 148 | 144 | 4 SM（16 调度 Warp） | 2.70% | 7 页 / SM（224 KB） |

- **Worker**：每个 Worker 独占一颗物理 SM，维护自己的任务队列，循环执行“取任务 → 执行计算或 NVSHMEM 通信 → 用轻量级 `atomicAdd` 递增触发事件计数器”的极简状态机。
- **Scheduler**：以 **Warp**（32 线程）为调度单元，每颗调度 SM 常驻 4 个调度 Warp，全卡固定保留 4 颗 SM 共 16 个去中心化调度器。事件队列与任务队列均实现为设备显存上的无锁环形缓冲区（circular buffer）；某个事件计数器一达到阈值，即被推入调度器事件队列，调度器仅凭局部状态把 $$[\text{first\_task}, \text{last\_task})$$ 派发给 Worker，完全避免全局锁争用。

更妙的是，这套事件驱动架构让**跨卡通信天然适应异构互联拓扑**：通信与计算在同一个 `tGraph` 里一视同仁，快的 NVLink 链路先完成、先触发对应事件、下游计算立刻开跑，慢的链路只拖延依赖它自己的那几个分片，调度器完全不需要硬编码拓扑带宽模型。

### 2. JIT 与 AOT 混合任务派发（Hybrid Task Launch）

如果所有任务都等前置事件触发后再经由调度器转发，每次任务交接都要走两跳同步（`Worker → Scheduler → Worker`），在微秒级小任务上显得偏重；可如果全部任务启动前就静态绑死到固定 Worker，遇到耗时高度依赖数据分布的算子（例如变长序列的 Attention 或负载倾斜的 MoE），又会出现严重的 SM 负载不均。

MPK（§5.2）给出了非常干净的**混合派发（Hybrid Task Launch）**策略：

- **JIT 模式（2 跳同步，动态均衡）**：针对耗时随输入动态变化的算子（如 Attention）以及它后面直到下一个全局栅栏之前的依赖链，标记为 JIT。事件激活后由调度器把任务动态塞给空闲 Worker，先算完短序列的 SM 自动接手更多下游工作。
- **AOT 模式（1 跳同步，极低延迟）**：针对计算量高度规整的算子（如稠密 MatMul、RMSNorm），在 Kernel 启动前直接以轮询（round-robin）方式预入队到各 Worker 的 AOT 队列。执行时 Worker 只需本地轮询前置事件计数器是否达标，**省去经过调度器的中转跳数**，单次任务切换开销压低至微秒级（Zhihao Jia 博客实测约 1–2 μs）。
- **双队列优先级**：每个 Worker 同时维护一条 JIT 队列与一条 AOT 队列，**永远优先消费 JIT 队列**（因为 JIT 队列里的任务前置依赖已 100% 满足、立即可跑）；JIT 队列空了才检查队首 AOT 任务的事件是否激活，确保只要还有就绪工作，Worker 就绝不空等。

### 3. 分页共享内存、跨任务流水与描述符预取

光把算子放进同一个 Kernel 还不够——如果前一个任务 `T1` 独占整块 SMEM 直到结束，后一个任务 `T2` 依然没地方提前存放预取的权重，跨任务软件流水还是泡汤。

MPK（§5.3）引入了与 Hazy Research 异曲同工但面向编译自动化的**分页共享内存（Paged Shared Memory）**机制：

1. **固定 32 KB 分页 + 单调释放纪律**：每颗 SM 的共享内存按 32 KB 切页（A100 得 5 页，H100/B200 得 7 页）。任务按需申请页并在数据用完后释放；**关键不变量在于单调性——一旦某任务释放了任意一页，就绝不允许再申请新页**。这一规则直接从源头杜绝了同一 SM 上两个重叠任务互相占页等待的死锁风险。
2. **两阶段跨任务软件流水（Cross-Task Pipelining）**：编译器把每个任务拆成**预载阶段（pre-loading）**与**计算阶段（compute）**。只要当前任务 $$T_1$$ 已经发完自己的全部 HBM→SMEM 异步传输指令，且已释放出足够容纳 $$T_2$$ 预载阶段的空闲 SMEM 页，Worker 立即在同一颗 SM 上把 $$T_2$$ 的预载与 $$T_1$$ 的尾部计算重叠起来，配合片内同步栅栏保证读写不冲突。
3. **352 字节任务描述符预取**：每个任务的输入/输出指针与配置占 **352 字节**，存于全局显存；Worker 在计算当前任务的同时提前把下一个任务的描述符预取进 SMEM，掩盖全局访存延迟。

## 四、动态推理支持、MoE 案例与论文实测剖析

面对“静态任务图如何扛住真实在线 LLM 服务动态性”这一核心质疑，MPK 在 §6.1 与 §6.4 做了两层工程闭环：

1. **核内连续批处理与多档 `tGraph` 选择**：每轮解码迭代的起始事件会触发一个极轻量的核内调度任务，直接在 GPU 显存里完成“剔除已结束请求 → 接纳新请求 → 更新 PagedAttention 的 KV 页表元数据”，彻底免去步间回到 CPU 的同步停顿。针对动态变化的 Batch Size，编译器预先按 **2 的幂次**生成多套特化 `tGraph`，核内调度器根据当前活批大小直接切换对应任务图。
2. **MoE 动态路由的双重优化（Qwen3-30B-A3B on B200）**：
   - **混合负载均衡器（Hybrid Workload Balancer）**：纯静态把专家绑给固定 SM 在路由倾斜时会严重不均，而完全动态的持久化 Grouped-GEMM 又伴随高昂的细粒度原子同步。MPK 编译期先按专家建好任务骨架，运行期由 `topk-softmax` 产出的全局 meta-tensor（记录每个专家实际命中多少 token）指导各任务动态重切分片，兼顾低同步与负载均衡。
   - **Fused Gather-GEMM**：常规 Hopper/Blackwell MoE 实现为了喂给 TMA 连续内存，必须先跑一个独立的 `gather` 预处理 Kernel 把同一专家的 token 打包连续——论文测得在 B200 上服务 Qwen3-30B-A3B（batch size 1）时，仅这个 `gather` 预处理就吃掉了 **高达 11%** 的 MoE 总耗时。MPK 直接把异步 token 级拷贝融进 GEMM 任务的数据加载阶段，彻底砍掉独立 `gather` Kernel 与额外的调度同步点。

在论文 §6.3–6.6 横跨 A100、H100、B200 三代 GPU、覆盖 5 个主流稠密与 MoE LLM（batch size 1–16，输入 64 / 生成 1024 token）的系统评测中，关键数据呈现清晰的物理规律：

- **单卡低批量加速 1.0–1.7×**：相比深度调优且启用 CUDA Graph 的 SGLang 与 vLLM，MPK 在单批解码上取得 **1.0–1.7×** 端到端提速（相比原生 PyTorch + CUDA Graph + `torch.compile` 超过 **10×**）；其中 A100 上跑 **Qwen3-8B**（batch 1）的单 token 延迟从 vLLM/SGLang 的 **14.5 ms** 压到 **12.5 ms**，已经非常贴近按 16 GB 权重 / 1.6 TB/s 带宽估算的 **~10 ms** 硬件下界。
- **多卡张量并行加速 1.1–1.4×**：在最多 8 卡 H100 上跑 Qwen3-1.7B TP 推理，相比 SGLang 与 vLLM 提升 **1.1–1.4×**；消融实验显示，仅启用细粒度计算–通信重叠一项即可把单步迭代延迟压低 **1.1×**。
- **越新的硬件、越小的模型，Megakernel 收益越猛**：当 GPU 算力与带宽翻倍（A100 → H100 → B200）或模型单步计算变短时，固定微秒级的核间切换气泡、尾波空转和 CPU 步间同步在总时间里的占比急剧膨胀，Megakernel 的“去气泡”红利随之放大。

## 五、可执行 CPU 算例：验证 SM 分区、无死锁 `tGraph` 执行、HBM 流量与批量边界

下面这段可在本地 CPU 上直接执行的 JavaScript 算例，严格复现并量化验证 MPK 的四条核心工程账：
1. **SM 静态分区与尾波浪费核算**：核验 A100/H100/B200 的 Worker/Scheduler 分区（Table 1）、32 KB 分页 SMEM 页数，以及 B200 上 512 个非持久化 CTA 引发的 80 颗空闲 SM 尾波浪费；
2. **`tGraph` 事件融合、BFS 线性化与混合 JIT/AOT 事件驱动仿真**：构造一个含 `MatMul_O → NVSHMEM_AllReduce → RMSNorm` 的 4-Tile 子图，先执行前驱集事件融合与 Algorithm 1 线性化（断言每个事件的触发任务严格连续），再用事件计数器驱动模拟运行，验证**零死锁、严格满足依赖拓扑，且 Tile 级计算–通信重叠较全算子栅栏显著缩短 Makespan**；
3. **跨算子融合的片外 HBM 流量账本**：计算单层 Transformer 解码（$$H = 4096, d_{\mathrm{ff}} = 11008$$，BF16）在“多 Kernel 落地 HBM”与“片上融合常驻”之间的中间激活字节往返节省；
4. **延迟与批量大小（Batch Size）的权衡边界**：建立融合了 [Roofline]({% post_url 2026-01-03-roofline-gpu-performance-model %})、核间气泡与 **4 SM 调度保留税（3.03% on H100）** 的解析模型，扫描 $$B \in \{1, 16, 64, 128, 256, 512, 1024, 2048\}$$，精确定位 MPK 从显著领先收敛到与传统独立内核打平乃至反超的临界区间。

<!-- example: mpk-megakernel-runtime-sim -->
```javascript
// 1) SM static partitioning (MPK Table 1) & non-persistent tail-wave SM waste
const GPU_SPECS = [
  { name: 'A100', totalSms: 108, schedulerSms: 4, warpsPerSchedSm: 4, smemKb: 164, pageKb: 32 },
  { name: 'H100', totalSms: 132, schedulerSms: 4, warpsPerSchedSm: 4, smemKb: 228, pageKb: 32 },
  { name: 'B200', totalSms: 148, schedulerSms: 4, warpsPerSchedSm: 4, smemKb: 228, pageKb: 32 },
];
const analyzePartition = s => ({
  gpu: s.name,
  totalSms: s.totalSms,
  workerSms: s.totalSms - s.schedulerSms,
  schedulerWarps: s.schedulerSms * s.warpsPerSchedSm,
  pagesPerSm: Math.floor(s.smemKb / s.pageKb),
  schedulerTaxPct: Number(((s.schedulerSms / s.totalSms) * 100).toFixed(2)),
});
const tailWaveWaste = (blocks, sms) => {
  const rem = blocks % sms;
  return { waves: Math.ceil(blocks / sms), activeLastWave: rem || sms, idleSmsLastWave: rem ? sms - rem : 0 };
};
const partitionDemo = {
  gpus: GPU_SPECS.map(analyzePartition),
  b200DownProjTail: tailWaveWaste(512, 148), // 512 blocks on 148 SMs -> 80 idle SMs in last wave
};

// 2) tGraph Event Fusion (Def 4.1 & 4.2), Algorithm 1 BFS Linearization & Event-Driven Overlap Sim
function fuseEvents(events) {
  let evs = events.map(e => ({ id: e.id, inTasks: [...e.inTasks].sort(), outTasks: [...e.outTasks].sort() }));
  const mergeBy = (list, keyField, unionField) => {
    const seen = new Map(), out = [];
    let merged = false;
    for (const e of list) {
      const k = e[keyField].join(',');
      if (e[keyField].length > 0 && seen.has(k)) {
        const tgt = seen.get(k);
        tgt[unionField] = [...new Set([...tgt[unionField], ...e[unionField]])].sort();
        merged = true;
      } else {
        const c = { id: e.id, inTasks: [...e.inTasks], outTasks: [...e.outTasks] };
        if (e[keyField].length > 0) seen.set(k, c);
        out.push(c);
      }
    }
    return [out, merged];
  };
  let changed = true;
  while (changed) {
    let c1, c2;
    [evs, c1] = mergeBy(evs, 'inTasks', 'outTasks');  // Predecessor-set fusion
    [evs, c2] = mergeBy(evs, 'outTasks', 'inTasks');  // Successor-set fusion
    changed = c1 || c2;
  }
  return evs;
}

function linearizeTGraph(tasks, events) {
  // MPK Algorithm 1: BFS ensures every event's OutTasks form a contiguous slice [first, last) in T
  const taskMap = new Map(tasks.map(t => [t.id, t]));
  const eventMap = new Map(events.map(e => [e.id, e]));
  const trigEventOf = new Map();
  for (const e of events) for (const tid of e.inTasks) trigEventOf.set(tid, e.id);
  const T = [], inT = new Set(), eventRanges = {};
  const E = events.filter(e => e.inTasks.length === 0).map(e => e.id);
  const enqueuedE = new Set(E);
  while (E.length > 0) {
    const eid = E.shift(), ev = eventMap.get(eid), first = T.length;
    for (const tid of ev.outTasks) if (!inT.has(tid)) { T.push(taskMap.get(tid)); inT.add(tid); }
    const last = T.length;
    eventRanges[eid] = { first, last, triggerNeeded: ev.inTasks.length };
    for (let i = first; i < last; i += 1) {
      const nextEid = trigEventOf.get(T[i].id);
      if (nextEid && !enqueuedE.has(nextEid) && eventMap.get(nextEid).inTasks.every(p => inT.has(p))) {
        E.push(nextEid); enqueuedE.add(nextEid);
      }
    }
  }
  return { orderedTasks: T, eventRanges, trigEventOf };
}

function simulateTGraph(tasks, events, numComputeWorkers, numCommWorkers) {
  const { orderedTasks, eventRanges, trigEventOf } = linearizeTGraph(tasks, events);
  const startMap = new Map(), endMap = new Map();
  const trigCount = new Map(events.map(e => [e.id, 0])), evReadyAt = new Map();
  const compFree = new Array(numComputeWorkers).fill(0), commFree = new Array(numCommWorkers).fill(0);
  const ready = [];
  for (const e of events) if (e.inTasks.length === 0) {
    const { first, last } = eventRanges[e.id];
    for (let i = first; i < last; i += 1) ready.push({ task: orderedTasks[i], readyAt: 0 });
  }
  while (ready.length > 0) {
    ready.sort((a, b) => (a.readyAt - b.readyAt) || ((a.task.launch === 'JIT' ? 0 : 1) - (b.task.launch === 'JIT' ? 0 : 1)));
    const { task: t, readyAt } = ready.shift();
    const pool = t.kind === 'comm' ? commFree : compFree;
    const w = pool.indexOf(Math.min(...pool));
    const start = Math.max(pool[w], readyAt + (t.launch === 'JIT' ? 1.5 : 0.6)); // JIT 2-hop vs AOT 1-hop
    const end = start + t.durUs;
    pool[w] = end; startMap.set(t.id, start); endMap.set(t.id, end);
    const te = trigEventOf.get(t.id);
    if (te) {
      const cnt = trigCount.get(te) + 1;
      trigCount.set(te, cnt);
      evReadyAt.set(te, Math.max(evReadyAt.get(te) || 0, end));
      if (cnt === eventRanges[te].triggerNeeded) {
        const { first, last } = eventRanges[te];
        for (let i = first; i < last; i += 1) ready.push({ task: orderedTasks[i], readyAt: evReadyAt.get(te) });
      }
    }
  }
  let depsValid = endMap.size === tasks.length;
  for (const e of events) for (const p of e.inTasks) for (const s of e.outTasks) {
    if (!(endMap.get(p) <= startMap.get(s))) depsValid = false;
  }
  return {
    completed: endMap.size,
    deadlockFree: endMap.size === tasks.length,
    depsValid,
    orderedCount: orderedTasks.length,
    makespanUs: Number(Math.max(...endMap.values()).toFixed(2)),
    ar0StartUs: Number(startMap.get('AR0').toFixed(2)),
    mmLastFinishUs: Number(Math.max(endMap.get('MM0'), endMap.get('MM1'), endMap.get('MM2'), endMap.get('MM3')).toFixed(2)),
  };
}

const tgraphDemo = (() => {
  const tasks = [
    { id: 'MM0', kind: 'compute', launch: 'AOT', durUs: 10 }, { id: 'MM1', kind: 'compute', launch: 'AOT', durUs: 14 },
    { id: 'MM2', kind: 'compute', launch: 'AOT', durUs: 18 }, { id: 'MM3', kind: 'compute', launch: 'AOT', durUs: 22 },
    { id: 'AR0', kind: 'comm', launch: 'JIT', durUs: 12 },    { id: 'AR1', kind: 'comm', launch: 'JIT', durUs: 12 },
    { id: 'AR2', kind: 'comm', launch: 'JIT', durUs: 12 },    { id: 'AR3', kind: 'comm', launch: 'JIT', durUs: 12 },
    { id: 'NORM0', kind: 'compute', launch: 'AOT', durUs: 4 }, { id: 'NORM1', kind: 'compute', launch: 'AOT', durUs: 4 },
  ];
  const rawFineEvents = [
    { id: 'e_start', inTasks: [], outTasks: ['MM0', 'MM1', 'MM2', 'MM3'] },
    { id: 'e_mm0', inTasks: ['MM0'], outTasks: ['AR0'] }, { id: 'e_mm1', inTasks: ['MM1'], outTasks: ['AR1'] },
    { id: 'e_mm2', inTasks: ['MM2'], outTasks: ['AR2'] }, { id: 'e_mm3', inTasks: ['MM3'], outTasks: ['AR3'] },
    { id: 'e_norm0', inTasks: ['AR0', 'AR1', 'AR2', 'AR3'], outTasks: ['NORM0'] },
    { id: 'e_norm1', inTasks: ['AR0', 'AR1', 'AR2', 'AR3'], outTasks: ['NORM1'] },
  ];
  const fusedFineEvents = fuseEvents(rawFineEvents);
  const coarseBarrierEvents = [
    { id: 'e_start', inTasks: [], outTasks: ['MM0', 'MM1', 'MM2', 'MM3'] },
    { id: 'e_mm_all', inTasks: ['MM0', 'MM1', 'MM2', 'MM3'], outTasks: ['AR0', 'AR1', 'AR2', 'AR3'] },
    { id: 'e_ar_all', inTasks: ['AR0', 'AR1', 'AR2', 'AR3'], outTasks: ['NORM0', 'NORM1'] },
  ];
  const fineSim = simulateTGraph(tasks, fusedFineEvents, 2, 2);
  const coarseSim = simulateTGraph(tasks, coarseBarrierEvents, 2, 2);
  return {
    rawEventCount: rawFineEvents.length,
    fusedEventCount: fusedFineEvents.length,
    fineSim,
    coarseSim,
    overlappedCommStartedBeforeAllMmDone: fineSim.ar0StartUs < fineSim.mmLastFinishUs,
    overlapSpeedup: Number((coarseSim.makespanUs / fineSim.makespanUs).toFixed(3)),
  };
})();

// 3) HBM intermediate activation traffic savings per Transformer decode layer (BF16 = 2 B)
function layerIntermediateHbmTrafficBytes(B, H, F, elemBytes = 2) {
  // Unfused kernel-per-operator materializes Pre-Attn Norm(H), QKV(3H), RoPE(2H), Attn(H),
  // O+Res(H), Pre-FFN Norm(H), Gate+Up(2F), SiLU*Up(F) -> 1 write + 1 read each
  const unfused = 2 * B * (H * 9 + F * 3) * elemBytes;
  const fused = 2 * (B * H * 2) * elemBytes; // only 2 layer-boundary residual checkpoints
  return {
    batchSize: B,
    unfusedKB: Number((unfused / 1024).toFixed(1)),
    fusedKB: Number((fused / 1024).toFixed(1)),
    savedPct: Number((((unfused - fused) / unfused) * 100).toFixed(1)),
  };
}
const hbmTrafficDemo = [1, 16, 128].map(b => layerIntermediateHbmTrafficBytes(b, 4096, 11008, 2));

// 4) Latency vs Batch-Size tradeoff boundary (8B BF16 on H100: Roofline + bubbles + 4-SM scheduler tax)
function compareDecodeStepLatency(batchSize) {
  const memUs = 16e9 / (3.35e6 * 0.85);                       // 16 GB weights @ 85% of 3.35 TB/s
  const computeUs = (batchSize * 2 * 8e9) / (989e6 * 0.70);   // 2*8B FLOPs/tok @ 70% of 989 TFLOP/s
  const cudaGraphUs = Math.max(memUs, computeUs) + (32 * 7 * 4.5 + 180); // 224 boundaries + CPU sync
  const mpkUs = Math.max(memUs * 1.005, computeUs / (128 / 132)) + 120;  // 4/132 SM tax + in-kernel dispatch
  return {
    batchSize,
    regime: computeUs > memUs ? 'compute-bound' : 'memory-bound',
    cudaGraphMs: Number((cudaGraphUs / 1000).toFixed(3)),
    mpkMs: Number((mpkUs / 1000).toFixed(3)),
    mpkSpeedup: Number((cudaGraphUs / mpkUs).toFixed(3)),
  };
}
const batchTradeoffDemo = [1, 16, 64, 128, 256, 512, 1024, 2048].map(compareDecodeStepLatency);
```

对照这套本地 CPU 算例（仅用于验证图变换算法、事件依赖仿真与 Roofline 趋势模型，不代表物理 GPU 硬件实测），可以把 MPK 背后的系统账看得分毫毕现：

1. **SM 分区与尾波账**：在 A100/H100/B200 上固定划出 4 颗 SM 承载 16 个调度 Warp，调度 SM 占比随硬件规模扩大从 **3.70%** 降到 **2.70%**；相比之下，B200 上一次 512 块的非持久化算子启动仅最后一波就会让 **80 颗 SM（54% 芯片面积）** 陷入空转。
2. **`tGraph` 融合、线性化与无死锁重叠**：示例里原本 7 个事件经前驱集融合压缩为 **6 个**，Algorithm 1 保证全部 10 个任务线性化后每个事件对应一段连续区间；仿真器确认零死锁且 100% 满足前置依赖，并且第一个通信分片 `AR0` 在 **`12.1 μs`** 就已启动——远早于整批 `MatMul` 全部收工的 **`36.6 μs`**——把整段子图总耗时从全局栅栏模式的 **`66.7 μs`** 压到 **`54.7 μs`**（纯重叠提速 **`1.219×`**）。
3. **跨算子融合的片外激活流量节省**：以 $$H = 4096, d_{\mathrm{ff}} = 11008$$ 的单层解码为例，把 Norm、RoPE、Residual 与 SwiGLU 中间结果留在片上而不落盘 HBM，能将每层中间激活的片外读写流量削减 **88.3%**（从单批 `273.0 KB` 降至 `32.0 KB`；在 `B = 128` 时从每层 `34,944.0 KB` 降至 `4,096.0 KB`）。
4. **批量大小与算力饱和的临界边界**：在 8B 模型的 H100 解析模型中，低到中批量内存受限区间（$$B = 1 \sim 128$$）消除核间气泡与 CPU 同步稳定带来 **`1.180×`** 的延迟收益（`6.807 ms → 5.767 ms`）；进入算力受限区（compute-bound）后，加速比沿 `B = 256`（**`1.142×`**）→ `B = 512`（**`1.057×`**）→ `B = 1024`（**`1.013×`**）一路收窄；到了超大计算量 **`B = 2048`**，4 颗调度 SM 的 **3.03% 算力保留税** 彻底反超省下的固定启动气泡，净比值跌破 1（**`0.992×`**）。

## 六、工程落地边界与在 GPU 执行栈中的定位

把整张模型塞进一个常驻 Kernel 并非没有代价。论文 §7 与实际工程实践提示了四条清晰的边界：

1. **大批量计算受限与 Prefill 场景收益收敛**：正如上面算例所验证的，当系统处于大批量解耦解码或长 Prompt Prefill 阶段、单次 GEMM Kernel 本身就能跑满全卡数百微秒时，核间启动气泡占比微乎其微，固定划出 4 颗 SM 给调度器反而会损失约 3% 的峰值 Tensor Core 吞吐。因此 MPK 最锋利的刀口在**低到中批量、延迟敏感的 Decode 推理与细粒度多卡并行**。
2. **统一资源上限（Resource Footprint）约束**：传统多 Kernel 模型里，每个算子各自向硬件申请最适合自己的寄存器数与共享内存；而在单个 Megakernel 里，CUDA 编译产物必须在每颗 Worker SM 上预留**所有被融合任务所需资源的最大包络**。如果某个冷门重算子推高了整核的寄存器峰值，可能触发寄存器溢出（register spilling）或压低单 SM 活跃 Warp 数。MPK 通过分页共享内存（32 KB/页）缓解了 SMEM 的叠加占用，但寄存器预算与指令缓存（I-Cache）压力仍要求任务实现高度精炼。
3. **动态形状编译成本与图爆炸**：靠 2 的幂次预编译多份 `tGraph` 足以覆盖常规在线服务的 Batch Size 波动，但若工作负载包含高度多变的视觉分辨率或极端异构控制流，静态 `tGraph` 集合的编译时间与显存元数据体积就会上升。
4. **排障与可观测性门槛**：传统 [Nsight Systems]({% post_url 2026-10-23-gpu-profiling-nsight-systems-compute %}) 习惯以 Kernel 边界划分时间线，而常驻 Megakernel 在驱动眼里只是一条漫长的单一 Kernel 时间条——定位内部哪个 `tGraph` 任务掉队或哪个事件锁竞争，必须依赖核内轻量事件追踪（如设备端时间戳记录）。

把 MPK 放回 `gpu-runtime-precision` 系列的演进脉络来看，它标志着 GPU 执行栈的一次范式跃迁：**从“让 Host 用 [CUDA Graph]({% post_url 2026-01-30-cuda-graph-llm-serving-static-replay %}) 更快地发射一串小内核”，走向“把整个调度器与依赖图搬进 GPU 芯片内部，用 SM 级 `tGraph` 统一编排计算、片上内存与跨卡通信”**。

## 参考资料

1. Xinhao Cheng, Zhihao Zhang, Yu Zhou, Jianan Ji, Jinchen Jiang, Zepeng Zhao, Ziruo Xiao, Zihao Ye, Yingyi Huang, Ruihang Lai, Hongyi Jin, Bohan Hou, Mengdi Wu, Yixin Dong, Anthony Yip, Songting Wang, Wenqin Yang, Xupeng Miao, Tianqi Chen, Zhihao Jia. *MPK: A Compiler and Runtime for Mega-Kernelizing Tensor Programs*. [arXiv:2512.22219](https://arxiv.org/abs/2512.22219)（v1: 2025-12-22; v2: 2026-06-10），20th USENIX Symposium on Operating Systems Design and Implementation（[OSDI ’26](https://www.usenix.org/conference/osdi26/presentation/cheng)，2026 年 7 月，pp. 1909–1926）。
2. Mirage Persistent Kernel 官方代码仓库：<https://github.com/mirage-project/mirage>。
3. Zhihao Jia. *Compiling LLMs into a MegaKernel: A Path to Low-Latency Inference*（2025-06-19）：<https://zhihaojia.medium.com/compiling-llms-into-a-megakernel-a-path-to-low-latency-inference-cf7840913c17>。
4. Benjamin Spector, Jordan Juravsky, Stuart Sul, Owen Dugan, Dylan Lim, Dan Fu, Simran Arora, Chris Ré（Stanford Hazy Research）. *Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B*（2025-05-27）：<https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles>。
