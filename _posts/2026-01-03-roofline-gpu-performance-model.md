---
layout: post
title: "Roofline：从计算量、数据流量到可信的 GPU 性能判断"
subtitle: "推导算术强度与两类资源上限，再用 GEMM、缓存层级和串行阶段解释性能测量的边界"
date: 2026-01-03
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 5
technology_year: 2009
mathjax: true
tags: [GPU优化, 工程实践]
---

同一份大权重矩阵，乘一个 token 的向量和乘几百个 token 的矩阵，单个 token 的成本可能差很多。权重没变，主要运算也还是乘加，区别来自数据被多少计算复用。

Roofline 把这个问题压缩成两个账本：要执行多少运算，要搬运多少字节。它不预测每个 kernel 的精确时间，而是给出资源上限，帮助判断下一步该减少搬运、增加复用，还是改善计算执行。

使用 Roofline 之前，必须先划清计时与记账的范围：单次矩阵乘法（GEMM）、一段存在前后依赖的流水线，以及一条端到端请求，对应的分析对象并不相同。本文先从单个范围推导出基础模型，再把它放回包含多级缓存与串行依赖的完整时间线里；文中数值算例均基于假想硬件参数做原理推导，用于拆解模型口径，而非特定 GPU 的实测基准。

## 两本账怎样推导出一条屋顶

设一次明确范围内完成 $$F$$ 个浮点运算，跨某个存储边界搬运 $$Q$$ 字节，实际耗时为 $$t$$ 秒。定义：

$$
P=\frac Ft,
\qquad
I=\frac FQ
$$

$$P$$ 是实际达到的计算速率，单位为 FLOP/s；$$I$$ 是算术强度（arithmetic intensity），单位为 FLOP/byte。注意 FLOP 是浮点操作计数，FLOP/s 才是计算速率。下文沿用通行口径，将一次融合乘加指令（FMA，fused multiply-add）按乘法与加法合计为 2 FLOP。

若所选计算路径的上限为 $$C$$ FLOP/s，所选存储边界的带宽上限为 $$B$$ byte/s，那么无论怎样调度，都至少要支付这两类资源时间：

$$
t\ge\frac FC,
\qquad
t\ge\frac QB
$$

两者共同给出：

$$
t\ge\max\left(\frac FC,\frac QB\right)
$$

取两者较大值对应的是最乐观的并行假设——计算与数据搬运在时间上完全重叠（overlap）。现实执行中，指令依赖、线程同步、核函数发射以及访存延迟都会打破完全重叠，实际耗时往往高于这一理想下界。

把时间不等式转换成吞吐上界：

$$
P\le\min(C,BI)
$$

水平线 $$C$$ 与斜线 $$BI$$ 取较小值，就形成了“屋顶”。它们的交点称为 ridge point：

$$
I^*=\frac CB
$$

```text
P (FLOP/s, log scale)
^
|                 +-------------------  C
|               / |
|             /   |
|           /     |     P <= min(C, B I)
|         /       |
|       /         |
+-----------------+-------------------> I (FLOP/byte, log scale)
                  I* = C / B
```

在双对数坐标中（因为 $$\log P = \log B + \log I$$），带宽斜线的斜率恒为 1：在交点左侧，算术强度每翻一倍，带宽允许的吞吐上限也随之翻倍；一旦越过交点 $$I^*$$，继续提高数据复用便无法把吞吐推过所选的计算上限 $$C$$。

Roofline 模型最早由 Williams 等人在 2008 年技术报告与 2009 年经典论文中系统提出（详见[原作者文档 §3](https://digital.library.unt.edu/ark:/67531/metadc934195/m1/1/)），其原始定义明确把字节流量限定在缓存与 DRAM 之间，并采用实测可持续带宽。今天沿用“算术强度”这一概念时，同样必须先声明字节究竟跨越了哪一层存储边界。

## 给一次 GEMM 逐项记账

考虑：

$$
Y_{M\times N}=X_{M\times K}W_{K\times N}
$$

共有 $$MN$$ 个输出，每个输出需要沿 $$K$$ 维乘加。按前述 FMA 口径，主要计算量为：

$$
F=2MKN
$$

假设三个张量均为两字节元素（如 FP16/BF16），且输出直接覆盖写入——对应一般 BLAS 形式 $$Y = \alpha XW + \beta Y_{\text{old}}$$ 中的 $$\beta=0$$，无需先读取旧输出矩阵。再引入一个明确的冷缓存模型假设：输入在计时前未驻留更近的片上缓存，每个输入元素只从外存读一次，每个输出元素只写回一次。于是：

$$
Q_{\text{model}}=2(MK+KN+MN)
$$

三项分别对应读输入、读权重、写输出。[NVIDIA 的矩阵乘法指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)正是用同样的运算与字节账本分析 GEMM 的算力与访存边界。

这个账本有严格的适用前提。若 $$\beta\ne0$$，就必须先读入旧输出，额外增加 $$2MN$$ 字节；混合精度 dtype、bias、epilogue（矩阵乘末尾融合的逐元素后处理，如加偏置或激活函数）、量化 scale 与 workspace 同样会改写公式。真实分块调度可能多次重复加载输入或产生非对齐事务；而在暖缓存条件下，部分输入又可能直接命中 L2 而不经过 HBM。因此 $$Q_{\text{model}}$$ 是冷缓存理想模型下的理论下界，而非任意运行条件下的实测 HBM 流量。

现在固定 $$K=N=4096$$，并构造一台**假想设备**：匹配该数值路径的计算上限为 120 TFLOP/s，HBM 带宽上限为 2 TB/s。这里的 T 使用十进制 $$10^{12}$$，不是具体硬件规格或测量结果。

这台假想设备的交点为 $$I^*=60\ \mathrm{FLOP/byte}$$。矩阵账本化简为：

$$
F=33{,}554{,}432M
$$

$$
Q_{\text{model}}=33{,}554{,}432+16{,}384M
$$

$$
I_{\text{model}}=\frac{2048M}{2048+M}
$$

代入三种行数：

| $$M$$ | 强度，FLOP/byte | 计算下界 $$F/C$$ | 搬运下界 $$Q/B$$ | 两者最大值 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 0.9995 | 0.280 μs | 16.785 μs | 16.785 μs |
| 32 | 31.5077 | 8.948 μs | 17.039 μs | 17.039 μs |
| 128 | 120.4706 | 35.791 μs | 17.826 μs | 35.791 μs |

当 $$M$$ 较小时，固定的权重读取占据大部分流量。更多输入行复用同一份权重，$$F$$ 随 $$M$$ 增长，$$Q$$ 却只小幅增长，算术强度因此上升。在这套假设里，前两行是带宽给出较低吞吐上限，第三行则换成计算上限。

注意第三行的整个矩阵乘时间下界比第一行更长，只是平均每行成本更低。增加 batch 可以提升吞吐，不代表每个等待凑批的请求都具有更低延迟。这里的 $$M$$ 还是“这次 GEMM 的行数”，未必等于请求数：prefill 可把多个 token 展成行，decode、分块与 MoE 路由又会形成不同 shape。

这张表解释了权重复用，不能据此宣布整个 prefill 必然计算受限、整个 decode 必然带宽受限。它们还包含 attention、norm、采样、通信与主机调度，每一段可能面对另一种约束。

![GPU Roofline 双对数模型与 M=1、32、128 GEMM 算例示意图](/assets/images/diagrams/gpu-roofline-model.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：在假想设备（$$C=120\ \mathrm{TFLOP/s}$$、$$B=2\ \mathrm{TB/s}$$、拐点 $$I^*=60\ \mathrm{FLOP/byte}$$）的双对数 Roofline 图中，横轴为算术强度 $$I=F/Q$$，纵轴为可达计算速率 $$P$$。拐点左侧为带宽受限斜坡（斜率恒为 1，如 $$M=1$$ 对应小 batch GEMV / Decode 线性层与 $$M=32$$ 过渡点），拐点右侧进入计算受限水平屋顶（如 $$M=128$$ 对应大 batch GEMM / Prefill 线性层）；实测点与屋顶之间的垂直落差提示需进一步排查并发度、访存延迟或布局退化。

## 在屋顶左边，不等于带宽已经跑满

假设某个点的强度只有 1 FLOP/byte。在上述假想设备上，它的带宽上限是 2 TFLOP/s，比 120 TFLOP/s 的计算上限低得多。但这只说明两个候选上限中哪条更低，不证明真实 HBM 正在以 2 TB/s 工作。

如果工作量过小、并发内存访问不足，GPU 可能连足以打满带宽的访存请求都发不出来；如果存在串行指针追踪，下一次读取必须苦等前一次返回；如果发生非合并访存（uncoalesced load，同一 warp 内线程访问分散地址，被迫拆成多次内存事务），同样的有效数据会消耗多倍实际流量。因此，低算术强度与低带宽利用率完全可能同时出现。

屋顶右边也是如此。理论计算量很高，并不保证 Tensor Core 持续饱和：输入 shape 或内存布局可能退化到其他指令路径，分块（tile）边缘存在无效填充计算，或者最后一波 thread blocks 数量不足以铺满全部 SM（尾部波次效应，wave quantization）。更大的 tile 通常提高片上数据复用，却会减少可并行调度的 tile 总数，并增加寄存器与 shared memory 压力——这是复用与并行度之间的权衡，而不是“tile 越大越好”。

[NVIDIA GPU 性能背景](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)将瓶颈区分为计算（math）、内存（memory）与延迟（latency）三类。诊断时也应保留这层视角：横坐标位置指明潜在的资源天花板，实测点与屋顶的垂直落差则引出真正的问题——“实现为何没能触及上限”。

排查时还要分清三个经常被混用的指标：

- **`GPU utilization`**（如 `nvidia-smi` 报告的百分比）：仅统计采样窗口内 GPU 上至少有一个 kernel 在运行的时间比例；哪怕只有一个极轻的 kernel 占满时间轴，它也可能显示接近 100%，但实际有效算力极低；
- **[occupancy](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#occupancy)**（占用率）：衡量 SM 上驻留的活跃 warp 数占硬件最大允许数的比例，且需区分编译期静态估算的理论值与运行期采样得到的实际平均值。活跃 warp 数量多有助于隐藏延迟，但“驻留活跃”只是前提——这些 warp 仍可能集体阻塞在访存返回或指令依赖上，无法立即发射；
- **计算峰值利用率**（$$P/C$$）：反映实际达成的有效计算速率占对应指令路径上限的比例。

前两者是定位瓶颈的辅助线索，最终判断仍要回到端到端耗时以及实测的计算与带宽速率。

## 算术强度必须带着存储层级

一个值可能从 HBM 进入 L2 一次，却被多个 thread blocks 从 L2 多次读取。于是同一 kernel 的 $$Q_{HBM}$$ 与 $$Q_{L2}$$ 不同，定义的强度也不同：

$$
I_{HBM}=\frac F{Q_{HBM}},
\qquad
I_{L2}=\frac F{Q_{L2}}
$$

如果分别建立对应层级的带宽上限，可以得到分层约束：

$$
P\le\min
\left(C,B_{HBM}I_{HBM},B_{L2}I_{L2},\ldots\right)
$$

每条线都必须使用同一层级的流量与带宽；用 HBM 强度乘 L2 带宽，会制造一个没有对应物理边界的数字。[NERSC 的 Roofline 说明](https://docs.nersc.gov/tools/performance/roofline/)把这种 hierarchical Roofline 作为区分不同数据搬运限制的方法。

还要区分算法需要的逻辑字节与实际事务字节。一次只使用很少元素但跨越许多 cache lines 的访问，逻辑流量很小，实际搬运却可能很多。反过来，重复运行同一个小矩阵时，权重留在 L2，HBM 计数可能低于冷缓存张量账本。若忽略这一点，就容易把缓存命中解释成“超过物理带宽”。

这也解释了为什么三类常见优化需要重新标点，而不只是看点垂直上移：tiling 改变片上局部复用；fusion 省去中间张量的写回与重读；[FlashAttention]({% post_url 2026-03-10-FlashAttention原理与实现详解 %}) 避免将庞大的注意力分数矩阵物化（materialization，显式写回 HBM 再读出）。它们都会改变 $$Q$$，有时还会改变 $$F$$，因此优化前后往往落在不同的横坐标上。

减少 HBM 流量以后，新的瓶颈还可能转移到 L2、shared memory、寄存器依赖或计算执行。原来的带宽优化成功，不意味着继续沿同一方向就仍然有效；需要重新确认当前限制来自哪一级。

## 计算量减少了，FLOP/s 反而可能下降

选择水平屋顶之前，必须回答这里的 $$C$$ 属于哪种指令路径。FP32 CUDA Core、BF16 Tensor Core、FP8、稠密与结构化稀疏运算有不同峰值；INT8 的操作吞吐也不能直接当作任意 FP32 工作的 FLOP/s 上限。累加精度与有效工作量口径同样需要匹配。

再区分两种 $$F$$：完成问题所需的有用算法运算，和硬件实际执行的运算。Padding、重复计算、转换和某些算法改写会让两者不同。按有用运算报告 throughput，适合比较完成同一个问题的效率；按实际执行运算分析指令利用率，适合解释硬件在做什么，但不能在一张图里悄悄切换分子。

设某实现执行 100 单位工作、耗时 10 单位，速率为 10；优化后只需 40 单位工作、耗时 5 单位，速率变为 8。它虽然 FLOP/s 更低，实际已经快了一倍。更高吞吐可能来自做了更多工作，而不一定来自更快完成目标，这也是 [Time-Based Roofline](https://arxiv.org/html/2009.04598v1)所强调的分析动机。

对量化尤其需要重算账本。[FP8]({% post_url 2026-03-01-fp8-formats-scaling-llm-inference %})可能同时改变字节与可用计算路径；[W4A8]({% post_url 2026-09-06-w4a8-progressive-quantization-kernel %})还要支付解包、scale 和格式转换成本。权重保存成 4 bit，并不能让所有工作都落在一个名为“4-bit 峰值”的水平线上。

因此性能比较先固定可接受的结果精度、shape、输出语义和统计范围，再比较耗时。若优化改变了算法近似或模型质量，应把这个变化单列出来，不能只在速度图上把它当成同一个问题的等价实现。

## 先取得可信的时间，再计算坐标

CUDA 提交通常是异步的。CPU 上围住一次 kernel launch 的计时，可能主要测到提交耗时；GPU 仍在执行时，CPU 的计时已经结束。若要测 CPU 观察到的完成时间，需要明确同步边界；若要测 GPU stream 上的区间，可以使用 CUDA events。[CUDA 12.8 Best Practices 的计时章节](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#timing)说明了两类计时的差别。

单 stream 的概念顺序是：

```text
预热与准备输入
→ 在目标 stream 记录 start event
→ 提交需要测量的工作
→ 在同一 stream 记录 stop event
→ 等待 stop 完成
→ 读取两个 event 之间的时间
```

CUDA event 区间只覆盖目标 stream 上两个事件之间的时间跨度：它不会自动包含其他尚未同步汇合的 stream 工作，但会把目标 stream 内各 kernel 之间的依赖等待和主机提交空隙一并计入。计时工具本身不能代替对执行范围的明确定义。

常规稳态测量应先预热库初始化、编译和 autotune，并预先准备好输入与工作缓冲区；如果研究的是冷启动，则应有意保留这些一次性开销，并以独立的指标名称报告。测量时应多次采样观察分位数与波动，避免只摘取最快一次掩盖抖动，也避免把首次编译混进稳态后再只报平均值。

数值正确性验证应始终排在性能计时之前，并覆盖与优化相关的维度、非对齐尾部 shape 和极端数据条件。误差容差需符合对应 dtype 与算法数值特性，不能凭单组随机输入通过就断言全定义域正确。遵循上述口径，才能确保进入 Roofline 模型的耗时与计数处于同一可信基线。

## 分析工具提供计数，也会改变运行条件

获得正常运行的时间线后，先挑出位于关键路径且代表真实 shape 的热点 kernel，再采集硬件资源计数。拿到 $$F, Q, t$$ 后既可以标出 Roofline 坐标点，也能直接核对实测带宽 $$Q/t$$ 与有效计算速率 $$F/t$$，确认当前资源距离对应屋顶还有多远。

工具给出的每个指标都必须回到定义本身：统计的是哪类浮点指令、是否包含 Tensor Core 运算；字节统计跨越的是 HBM、L2 还是其他总线接口；是否同时计入了读写与无效事务。不同 GPU 架构和工具版本的计数器名称会随代际变化，实操时应先查询本机工具支持的 sections、sets 与 metrics，而不要把某篇旧教程里的 counter 名直接套用。

正如 [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) 对 replay（重放采集）、缓存控制与 kernel 序列化机制的说明：单次硬件执行只能采集有限数量的计数器，为了凑齐完整指标集，分析工具往往要多次重放目标 kernel；因此 profiling 期间程序运行明显变慢，并不代表目标 kernel 在正常执行时同样耗时。

更重要的是，分析工具本身会改写运行条件。多次 replay 前可能自动清空缓存，kernel 序列化可能消除原本存在的多流并发，而 GPU 锁定频率或温控降频也会改变实际吞吐。把分析工具在冷缓存下测出的字节计数，直接除以正常暖缓存运行时的耗时，拼出的只是一个并不存在的“假坐标”。

是否关闭清缓存没有一刀切的答案，而取决于你要回答的问题：评估稳态复用时，应匹配并显式报告暖缓存条件；评估独立请求的冷数据成本时，则应保持冷缓存口径。总之，正常运行、计数器采集与经验屋顶测量三者，至少应在 shape、工作量、缓存状态和硬件频率条件上保持可比。

理论峰值与经验屋顶也要区分。经验屋顶来自特定 microbenchmark 的可持续结果，通常比数据手册更有解释力，但不是不可越过的物理定律。一个 kernel 超过某条经验线，可能来自不同条件或更有效的数据路径；应先核对口径。所有带宽比值还要统一单位：GB 为 $$10^9$$ byte，GiB 为 $$2^{30}$$ byte，不能把两者不加换算地相除。

## 汇总全程序，为什么会丢掉真正的等待

继续使用前面的**假想 120 TFLOP/s、2 TB/s 设备**。构造两个必须严格串行的阶段：B 依赖 A 完成，不能让一个阶段的计算隐藏另一个阶段的访存。下表的 MB、GFLOP 均采用十进制：

| 阶段 | 运算量 | 流量 | 计算下界 | 搬运下界 | 阶段下界 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.12 GFLOP | 200 MB | 1 μs | 100 μs | 100 μs |
| B | 12 GFLOP | 2 MB | 100 μs | 1 μs | 100 μs |

按阶段保持依赖，端到端资源下界是：

$$
t_{serial}\ge
\max\left(\frac{F_A}{C},\frac{Q_A}{B}\right)
+\max\left(\frac{F_B}{C},\frac{Q_B}{B}\right)
=200\ \mathrm{\mu s}
$$

若先把两本账各自求和，再只画一个总量 Roofline，就得到：

$$
t_{aggregate}\ge
\max\left(
\frac{12.12\ \mathrm{GFLOP}}{120\ \mathrm{TFLOP/s}},
\frac{202\ \mathrm{MB}}{2\ \mathrm{TB/s}}
\right)
=101\ \mathrm{\mu s}
$$

101 μs 仍是合法下界，但比保留阶段顺序的 200 μs 松得多，不能解释成可达到的端到端时间。汇总把第一阶段闲置的算力与第二阶段闲置的带宽混在一起，却没有保留“它们发生在不同时间”的约束。

真实程序未必全部串行；独立 streams、异步通信和流水线可以重叠。正确做法不是一律相加，也不是一律取最大值，而是从时间线和依赖图确定关键路径，对能重叠的工作再施加资源限制。

这也说明 [CUDA Graph]({% post_url 2026-01-30-cuda-graph-llm-serving-static-replay %})为何可能让端到端变快，却没有让某个 GEMM 的点明显移动：它主要减少主机提交与执行间隙。Fusion 则可能同时减少间隙和中间流量，改变 kernel 边界本身。单 kernel 的屋顶只是完整性能图景中的一部分。

## 让模型提出问题，让测量作出判断

一条有用的 Roofline 结论应当能够还原成具体证据：在什么工作范围、什么精度和缓存条件下，多少运算对应多少实际流量，耗时多少，离匹配的计算或带宽参考还有多远。

如果屋顶较低是因为复用少，可以尝试 batching、tiling 或减少物化；如果点离屋顶很远，应继续检查并行度、依赖、指令路径与启动开销；如果局部已经很好而端到端仍慢，就返回时间线寻找通信、调度和串行等待。每次优化都重新计算其改变的工作量与流量，再验证同一目标下的时间收益。

Roofline 最有用的地方，不是把程序贴上“计算受限”或“带宽受限”的标签，而是把一个笼统的“GPU 为什么不快”拆成可核算的问题。计算量给出工作，字节流量给出搬运，执行依赖给出顺序；这三者放在同一口径下，性能判断才真正可解释。

博客仓库中的 `node scripts/reviews/new-roofline-examples.mjs` 可以复算文中的 GEMM 算术强度表、分层带宽约束、串行两阶段的 200 μs 与汇总 101 μs 下界，以及计算速率下降但耗时减半的例子。该脚本仅使用 Node 标准库验证算术推导与模型边界关系，不涉及实际 GPU 执行或硬件计数测量。

## 参考资料

- [Roofline 原作者文档：模型定义与 DRAM 流量口径](https://digital.library.unt.edu/ark:/67531/metadc934195/m1/1/)
- [NVIDIA: Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
- [NVIDIA: GPU Performance Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-gpu-background/index.html)
- [NERSC: Roofline Performance Model](https://docs.nersc.gov/tools/performance/roofline/)
- [CUDA C++ Best Practices Guide 12.8.0](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html)
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [Time-Based Roofline for Deep Learning Performance Analysis](https://arxiv.org/abs/2009.04598)
