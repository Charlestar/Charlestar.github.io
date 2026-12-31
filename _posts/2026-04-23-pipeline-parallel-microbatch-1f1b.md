---
layout: post
title: "Pipeline Parallel：Micro-batch 怎样流过 Transformer Stages"
subtitle: "从 GPipe、1F1B 到 Interleaving，理解流水气泡、Activation 生命周期与并行组合"
date: 2026-04-23
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: distributed-training
series_order: 50
technology_year: 2018
mathjax: true
tags: [分布式训练, GPU优化]
---

Tensor Parallel 沿 Transformer layer 的宽度切矩阵，一个 layer 由多张 GPU 共同完成；Pipeline Parallel（PP）沿模型深度切层，让不同 GPU 分别持有连续的 layer stages。前者每层都要进行 collective，后者主要在相邻 stages 之间传递 activation 与 activation gradient。

如果只是把前 20 层放在 GPU 0、后 20 层放在 GPU 1，然后按顺序执行，GPU 0 做完 forward 后就会等待 GPU 1，GPU 1 做 backward 时 GPU 0 也在等待。模型虽然放下了，设备利用率却很低。Pipeline Parallel 真正解决的问题不是“怎样把层分开”，而是怎样用多个 micro-batches 填满这些 stages，同时保持同步训练的梯度语义。

一条最简数据流是：

```text
tokens
  → stage 0: embedding + layers 0..N0
  → send activation
  → stage 1: layers N0+1..N1
  → send activation
  → ...
  → last stage: final norm + LM head + loss

backward 沿相反方向传回 activation gradients
```

本文从时间线开始，依次回答四个问题：micro-batch 为什么能形成流水、bubble 怎样估算、1F1B 为什么比全 Forward/全 Backward 更省显存，以及 PP 怎样与 TP、DP、Sequence/Context Parallel 组合。

## 先区分 Mini-batch 与 Micro-batch

假设一次 optimizer step 的 global batch 被 Data Parallel replicas 和 Pipeline micro-batches 共同拆分。忽略额外的 gradient accumulation 层级时：

$$
B_{global}
=
B_{micro}
\times m
\times p_{DP}
$$

其中：

- $$B_{micro}$$ 是一次进入 pipeline 的样本数；
- $$m$$ 是一个 optimizer step 内的 micro-batch 数；
- $$p_{DP}$$ 是 Data Parallel degree。

在本文后续讨论的同步 flush schedules 中，同一条 pipeline 上的 $$m$$ 个 micro-batches 使用同一版本参数，分别完成 forward/backward，梯度累加后才执行一次 optimizer step。拆成 micro-batches 的目标不是改变数学 batch，而是让不同 stages 同时处理不同 micro-batches。

例如 4 个 stages 可以在同一时刻执行：

```text
stage 0: micro-batch 3 forward
stage 1: micro-batch 2 forward
stage 2: micro-batch 1 forward
stage 3: micro-batch 0 forward
```

每个 micro-batch 仍按 stage 0→1→2→3 的依赖顺序前进，但整个系统已经并行工作。

## 为什么一定会出现 Pipeline Bubble

设 pipeline 有 $$p$$ 个 stages。第一个 micro-batch 到达 stage $$p-1$$ 前，后面的 stages 没有输入，这是 warmup（预热填充）；最后一个 micro-batch 离开前面的 stages 后，前面 stages 又会提前空闲，这是 drain/cooldown（排空收尾）。两端的空闲区就是 pipeline bubble（流水气泡）。

假设各 stage 之间的前向耗时 $$t_F$$ 近似相等、反向耗时 $$t_B$$ 也近似相等（**无需假设 $$t_F = t_B$$**，典型 Transformer 中常有 $$t_B \approx 2t_F$$），且忽略通信延迟。在同步 flush 调度下，每个 stage 都要完成 $$m$$ 组有效前反向工作，总有效计算时间为 $$m(t_F+t_B)$$；同时首尾填充与排空会引入 $$(p-1)(t_F+t_B)$$ 的气泡时间，整步总耗时为 $$(m+p-1)(t_F+t_B)$$。分子分母的 $$(t_F+t_B)$$ 恰好消去，因此气泡占比可写为：

$$
f_{\mathrm{bubble}}
\approx
\frac{(p-1)(t_F+t_B)}{(m+p-1)(t_F+t_B)}
=
\frac{p-1}{m+p-1}
$$

需要留意的是，Megatron-LM 等论文有时用“气泡时间 / 理想有效计算时间”来衡量额外开销，写为 $$\frac{p-1}{m}$$；它与上面的“气泡时间 / 总耗时”口径分母不同，对比数据时需先对齐定义。

增大 $$m$$ 能有效摊薄固定的 $$p-1$$，但也会带来新的代价：

- global batch 随 $$m$$ 增大，可能改变优化与收敛语义；
- 若保持 global batch 不变，$$B_{\mathrm{micro}}$$ 会被迫缩小，单次 GEMM 利用率可能下降；
- 更多未完成 micro-batches 会增加 activation、RNG 与调度状态；
- step latency 变长，故障时可能损失更多未提交工作。

所以“micro-batch 越多越好”并不成立。目标是让 $$m$$ 足够大以把 bubble 压到可接受范围，同时让 local GEMM shape、global batch 和 activation memory 仍处于健康区间。

## GPipe：先完成全部 Forward，再完成全部 Backward

GPipe 的经典同步 schedule 可以概括为：先依次跑完所有 micro-batches 的前向 `F0, F1, ..., F(m-1)`，再依次跑完反向 `B(m-1), ..., B0`，最后统一执行 `optimizer.step()`。

以 $$p=4$$ 个 stages、$$m=6$$ 个 micro-batches、且 $$t_F=1, t_B=2$$ 为例，一条严格满足跨 stage 数据依赖的时间轴如下（每个 `..` 表示 1 个空闲时间片，每个 `Bi` 占 2 格）：

```text
GPipe (p=4, m=6, tF=1, tB=2; total=27, ideal=18, bubble=9/27=33.3%)
S0: F0 F1 F2 F3 F4 F5 .. .. .. .. .. .. .. .. .. B5 B5 B4 B4 B3 B3 B2 B2 B1 B1 B0 B0
S1: .. F0 F1 F2 F3 F4 F5 .. .. .. .. .. .. B5 B5 B4 B4 B3 B3 B2 B2 B1 B1 B0 B0 .. ..
S2: .. .. F0 F1 F2 F3 F4 F5 .. .. .. B5 B5 B4 B4 B3 B3 B2 B2 B1 B1 B0 B0 .. .. .. ..
S3: .. .. .. F0 F1 F2 F3 F4 F5 B5 B5 B4 B4 B3 B3 B2 B2 B1 B1 B0 B0 .. .. .. .. .. ..
```

所有 micro-batches 完成 backward 前都不更新参数，因此天然保持同步 SGD 语义，执行关系也很直观。但从时间轴一眼就能看出它的问题：activation 生命周期过长。Stage 0 在第 1 拍就完成了 `F0`，却要一直等到 `F5` 穿过整条流水线、Stage 3 反向一路传回，直到最后一拍 `B0` 结束才释放 `F0` 的激活。不做重算时，每个 stage 峰值都会同时存下全部 $$m$$ 份前向激活（上例中每个 stage 都是 6 份）：

$$
M_{\mathrm{activation,GPipe}}
\propto
m\times M_{\mathrm{activation,micro}}
$$

Activation Checkpointing 可以少存中间结果、在 backward 前重算，但它用额外计算换显存，并没有缩短 micro-batch 在流水线里的逻辑存活时间。

## 1F1B：让 Forward 与 Backward 在稳态交替

同步 1F1B（One Forward, One Backward）把一个 step 拆成三段：

1. **Warmup**：第 $$i$$ 个 stage（$$i=0,1,\dots,p-1$$）先执行若干次 Forward，把最早的 micro-batch 推到最后一级；
2. **Steady state**：每完成一个新 micro-batch 的 Forward，就立刻执行一个最早到达的 Backward，及时释放旧激活；
3. **Cooldown**：不再注入新 Forward，清空剩余 Backward。

仍用完全相同的参数（$$p=4, m=6, t_F=1, t_B=2$$）画出依赖对齐的 1F1B 时间轴：

```text
1F1B  (p=4, m=6, tF=1, tB=2; total=27, ideal=18, bubble=9/27=33.3%)
S0: F0 F1 F2 F3 .. .. .. .. .. .. B0 B0 F4 B1 B1 F5 B2 B2 .. B3 B3 .. B4 B4 .. B5 B5
S1: .. F0 F1 F2 .. .. .. .. B0 B0 F3 B1 B1 F4 B2 B2 F5 B3 B3 .. B4 B4 .. B5 B5 .. ..
S2: .. .. F0 F1 .. .. B0 B0 F2 B1 B1 F3 B2 B2 F4 B3 B3 F5 B4 B4 .. B5 B5 .. .. .. ..
S3: .. .. .. F0 B0 B0 F1 B1 B1 F2 B2 B2 F3 B3 B3 F4 B4 B4 F5 B5 B5 .. .. .. .. .. ..
```

![4-Stage 流水线并行下 GPipe 与同步 1F1B 的调度时间轴与峰值激活对比](/assets/images/diagrams/pipeline-parallel-gpipe-vs-1f1b.svg){: width="960" height="552" loading="lazy" decoding="async"}

> **图注**：在相同配置（$$p=4$$ 个 Stages、$$m=6$$ 个 Micro-batches、$$t_F=1, t_B=2$$）下对比 GPipe 与同步 1F1B 时间轴。两种调度的总耗时均为 27 拍、气泡率均为 $$9/27 = 33.3\%$$；但 GPipe 须同时驻留全部 $$m=6$$ 份在途激活，而 1F1B 在 Warmup 后尽快启动最早 micro-batch 的反向并进入稳态交替，将第 $$i$$ 个 Stage 的峰值激活封顶于 $$p-i \le p$$ 份，使显存上限与 $$m$$ 彻底脱钩。

注意稳态里交替执行的是**不同 micro-batch**（例如 Stage 0 稳态为 `F3 → B0 → F4 → B1 → F5 → B2`），而不是同一张 GPU 并行跑前向和反向。对比上面两张图可以直接得出两条核心结论：

1. **气泡率完全相同**：总耗时同样是 27、有效计算同样是 18、气泡占比同样是 $$9/27 = 33.3\%$$。在理想等时模型中，同步 1F1B 不会凭空消除 flush bubble；
2. **激活显存上限与 $$m$$ 脱钩**：当 $$m \ge p$$ 时，第 $$i$$ 个 stage 最多只同时持有 **$$p-i$$** 份在途激活（上例中 S0~S3 的峰值分别为 `4, 3, 2, 1` 份，而 GPipe 全是 `6` 份）。即使把 $$m$$ 增大到 32 来压低气泡，1F1B 在 Stage 0 的在途激活仍封顶在 $$p$$ 份，而 GPipe 会暴涨到 32 份。

因此 1F1B 带来的端到端吞吐提升，通常来自较低的峰值显存释放了更大的 micro-batch / 更高的 $$m$$ 空间、更及时的显存复用，以及更好的通信与计算重叠。

## Flush 为什么关系到参数版本正确性

同步 1F1B 常被称为 1F1B-Flush：一个 optimizer step 的全部 micro-batches 都完成 backward，pipeline 排空后才更新参数。于是这些 micro-batches 的 Forward 和 Backward 使用同一参数版本。

早期 PipeDream 一类异步 pipeline 可以跨 optimizer steps 持续运行，减少 flush，但会出现某个 micro-batch 的 Forward 使用旧参数、Backward 时当前参数已经变化的问题。系统需要 weight stashing 或其他一致性机制，这已经不是普通同步训练的简单调度替换。

因此看到“无 bubble”或“不 flush”的 schedule 时，应先问：

1. 参数何时更新；
2. Forward 与 Backward 使用哪个版本；
3. 梯度应用到哪个版本；
4. 该算法是否仍与目标 synchronous SGD 等价。

不能只比较设备时间线的空白面积。

## Interleaved 1F1B：一个物理 Rank 放多个 Virtual Stages

普通 PP 把连续的一大段 layers 放在每个 rank。Interleaved Pipeline Parallel 再把每个物理 rank 的 layers 切成多个 model chunks，也称 virtual pipeline stages。

假设 4 个物理 ranks、每个 rank 2 个 chunks，逻辑顺序可以是：

```text
rank 0 chunk 0 → rank 1 chunk 0 → rank 2 chunk 0 → rank 3 chunk 0
→ rank 0 chunk 1 → rank 1 chunk 1 → rank 2 chunk 1 → rank 3 chunk 1
```

模型不是简单地在 rank 3 结束，而会绕回 rank 0 继续下一块。假设每个物理 rank 持有 $$v$$ 个虚拟阶段（要求 $$m$$ 能被 $$p$$ 整除且 $$m \ge p$$），每个虚拟阶段的计算耗时缩短为原来的 $$1/v$$，理想气泡时间随之缩为原来的 $$1/v$$，气泡占比降至：

$$
f_{\mathrm{bubble,interleaved}}
\approx
\frac{p-1}{v m + p - 1}
$$

（对应 Megatron-LM 论文的“气泡/有效计算”比值 $$\frac{p-1}{vm}$$）。例如 $$p=4, m=8$$ 时，普通 1F1B 的气泡占比为 $$\frac{3}{11}\approx 27.3\%$$，而取 $$v=2$$ 的 interleaved 1F1B 可将其压到 $$\frac{3}{19}\approx 15.8\%$$。

代价也很直接：

- stage 边界增多：单次前向的跨卡 P2P（Point-to-Point，点对点 `send`/`recv`）次数从 $$p-1$$ 增至 $$vp-1$$（约增加 $$v$$ 倍）；
- 首个 micro-batch 需要绕行多轮 chunk 才能回到 rank 0 释放全部激活，峰值激活显存通常会比普通 1F1B 略有上升；
- 调度表、buffer ownership 与 chunk id 更复杂；
- 小 chunk 可能让计算粒度过碎，且 rank 间形成首尾回环（`rank p-1 → rank 0`），对物理网络拓扑更敏感；
- checkpoint 必须记录 layer 到 physical rank/chunk 的 logical mapping。

只有当减少的 bubble 收益大于额外 P2P 通信与调度成本时，interleaving 才有净收益。

## Stage 不能只按 Layer 数量平均切

若 80 层 Transformer 分到 8 个 stages，直接每 stage 10 层只是起点。实际耗时还包括：

- 第一 stage 的 embedding、position/RoPE 准备和数据输入；
- 最后一 stage 的 final norm、vocab projection 与 distributed loss；
- 不同 layer 的 dense/MoE、attention 形式和 sequence shape；
- activation checkpointing 带来的重算；
- 跨 stage tensor layout conversion；
- 与 TP、CP、EP collectives 的竞争；
- pipeline send/recv 的拓扑路径。

Pipeline throughput 由最慢 stage 决定。若各 stage 单个 micro-batch 的时间为 $$t_i$$，稳态节拍近似受：

$$
t_{stage}=\max_i t_i
$$

限制。一个 stage 比其他 stages 慢 20%，其余 ranks 会周期性等待，即使理论 bubble 已经很小。

合理切分应先 profile 单层或 layer groups，再按执行时间、显存峰值和通信边界联合分区。Embedding 与 loss 也应计入，而不是只平分 Transformer block 数。

## Stage 边界到底传多少数据

若 stage 边界 activation 的逻辑 shape 是：

$$
[S,B_{\mathrm{micro}},H]
$$

其中 $$S$$ 为序列长度（sequence length）、$$B_{\mathrm{micro}}$$ 为单卡 micro-batch 样本数、$$H$$ 为隐藏层维度（hidden size），则单个 micro-batch 的一次 Forward 发送量约为：

$$
V_F=S\times B_{\mathrm{micro}}\times H\times \mathrm{bytes}(\mathrm{dtype})
$$

Backward 需要反向传递同 shape 的 activation gradient，因而还有等量的 $$V_B = V_F$$。跨单个逻辑 stage 边界时，一次 optimizer step（共 $$m$$ 个 micro-batches）的流量约为：

$$
V_{\mathrm{step,one\ boundary}}\approx m(V_F+V_B)
$$

对普通 $$p$$-stage pipeline 的 $$p-1$$ 个边界求和，整条流水线每步累计的 P2P 逻辑流量近似为：

$$
V_{\mathrm{step,all\ boundaries}}\approx (p-1)m(V_F+V_B)
$$

这是全流水线跨边界传输的 payload 总量（并非串行关键路径耗时，各边界通信在稳态下可并行执行）；若启用 $$v$$ 个 virtual stages，逻辑边界数则变为 $$vp-1$$。

实际单卡发送字节数还会受 TP/SP/CP layout 影响。例如 boundary tensor 已沿 sequence 或 hidden sharded 时，每个 rank 只发送自己的 shard；如果下游要求不同 placement，则还可能伴随 AllGather、ReduceScatter 或 layout transform。

PP 常被称为“通信量低于 TP”，因为它只在 stage 边界而非每个 layer 都做通信，但这不代表跨节点发送可以忽略。长 sequence、大 hidden 或多层 virtual stages 会让 P2P 流量重新进入关键路径。

## PP、TP 与 DP 怎样组成设备网格

只考虑三种并行时：

$$
W=p_{TP}\times p_{PP}\times p_{DP}
$$

例如 64 张 GPU 使用 TP=4、PP=4、DP=4：

- 每个 TP group 用 4 张卡共同完成一个 stage 内的 layers；
- 4 个 PP positions 组成一条 16-GPU model pipeline；
- 整条 model pipeline 再复制 4 份，处理不同 data shards。

每个 rank 同时属于多个 process groups，但通信语义不同：

```text
TP group: 同一个 layer/stage 内合并 feature shards
PP group: 相邻 stages 传 activation/gradient
DP group: 相同 TP×PP position 的 replicas 同步梯度或模型状态
```

常见 placement 是把高频 TP collective 放在单节点 NVLink/NVSwitch 域内，让 PP 的相邻 stage 跨节点，再用 DP 扩展 replicas。但最优映射取决于 topology、message size 和 overlap，不能只根据 global rank 连号分组。

## Gradient Accumulation 与 Loss Normalization

Pipeline stages 不应各自独立执行 optimizer step。Last stage 计算每个 micro-batch 的 loss，并沿 backward 把梯度传回；所有 stages 累积同一个 step 的参数梯度，最后共同更新。

若 micro-batches 的有效 token 数不同，简单对每个 micro-batch loss 先求平均、再对 $$m$$ 次梯度等权相加，可能与对全局有效 tokens 求平均不等价。更稳妥的方式是累积 loss numerator 和 token count，按全局有效 token 数归一化，或明确让每个 micro-batch gradient 按 token count 加权。

此外要保证：

- gradient clipping 使用所有 model shards 的全局 norm；
- GradScaler overflow/skip 决策在 PP、TP、DP ranks 上一致；
- 任一 stage 出现 NaN/Inf 时，所有 stages 都跳过同一次 update；
- learning-rate scheduler 的 step 数只随 optimizer commit 前进。

否则 pipeline 仍会运行，但不同 stages 已不再属于同一个参数版本。

## Activation Checkpointing 与 PP 的关系

PP 减少每张卡保存的 layers，1F1B 减少同时存活的 micro-batches；Activation Checkpointing 减少每个 micro-batch、每个 stage 内保存的中间 activations。三者作用在不同维度：

$$
M_{activation}
\approx
N_{live\ microbatches}
\times
N_{local\ layers}
\times
M_{saved\ per\ layer}
$$

- PP 降低 $$N_{local\ layers}$$；
- 1F1B 控制 $$N_{live\ microbatches}$$；
- recomputation 降低 $$M_{saved\ per\ layer}$$。

它们可以组合，但重算会改变 stage Forward/Backward 耗时，原来均衡的 layer partition 可能重新失衡。做完显存优化后必须重新测 stage time。

## 变长序列会破坏静态节拍

若 micro-batches 的 token 数差异很大，attention 与 MLP 计算时间也会变化。某个超长 micro-batch 会像“慢车”一样依次阻塞所有 stages，bubble 不再是规则三角形。

训练系统通常需要组合：

- 按 token 数而不是样本数构造 micro-batch；
- sequence packing 减少 padding；
- 让同一步内 micro-batches 的计算量尽量接近；
- 对 variable shapes 明确交换 P2P tensor metadata；
- 为不同 shape 准备通信 buffer 与 kernel plan；
- 记录 per-micro-batch、per-stage latency，而不是只看 step 平均值。

静态 shape 假设不一致是 PP hang 的常见来源：发送方发出 `[S,B,H]`，接收方却按另一组维度分配 buffer，结果可能是错误、越界或所有 ranks 永久等待。

## Deadlock 为什么比普通 OOM 更难定位

Pipeline schedule 是分布式状态机。每个 rank 的 send/recv 顺序必须与邻居严格匹配。常见死锁来源包括：

- 某个 rank 因数据耗尽少执行了一个 micro-batch；
- Forward 抛错后其他 ranks 仍在等待 P2P recv；
- last stage 的 loss 分支改变了 backward 次数；
- activation checkpoint 重算走了不同控制流；
- variable sequence length 的 shape handshake 不一致；
- interleaved chunks 的 send/recv tag 或顺序不一致；
- 一个 rank 发现 overflow 并提前跳过，其他 ranks 继续执行。

调试时应为每个事件记录：

```text
global step
micro-batch id
physical rank
pipeline rank
virtual chunk id
forward/backward
peer rank
tensor shape and dtype
send/recv issue and completion time
```

只打印“rank 3 卡住”通常不足以定位是哪一对状态机失配。

## Checkpoint 必须保存完整训练边界

最安全的 checkpoint 时刻是 pipeline 已 flush、optimizer step 已提交、所有 ranks 对 global step 达成一致之后。除了模型参数，还要保存：

- optimizer moments 与 master weights；
- LR scheduler、GradScaler 和 global step；
- data sampler/cursor 与 consumed tokens；
- RNG states，包括 DP/TP/PP 下的 tracker；
- parallel layout 与每个 tensor 的 logical placement；
- checkpoint 是否完整提交的 metadata。

如果在 pipeline 中途保存，还要捕获所有 in-flight micro-batches、activation、gradient 和通信状态，复杂度远高于从 step boundary 恢复。生产系统通常选择一致的 step boundary，再用异步 I/O 缩短停顿，而不是尝试序列化整个流水状态机。

## 怎样读 Pipeline Profiler

端到端平均 MFU（Model FLOPs Utilization，模型算力利用率）不能说明到底是 bubble、stage 失衡还是通信在浪费时间。至少应同时观察：

1. 每个 physical/virtual stage 的 Forward 与 Backward 时间；
2. warmup、steady 1F1B、cooldown 的 slots；
3. P2P send/recv 的 issue、wait 与实际 overlap；
4. 每个 stage outstanding activations 与峰值显存；
5. 最慢 stage 以及其他 stages 的等待时间；
6. micro-batch shape 与 token 数分布；
7. TP/DP collectives 是否与 PP P2P 争用链路；
8. optimizer step、checkpoint 与 data loading 是否形成额外 flush。

可以先从一个简单利用率估算开始：

$$
U_{\mathrm{pipeline}}
\approx
(1-f_{\mathrm{bubble}})
\times
U_{\mathrm{balance}}
\times
U_{\mathrm{compute}}
$$

其中 $$U_{\mathrm{balance}}=\bar{t}_{\mathrm{stage}}/\max_i t_i\in(0,1]$$ 描述各 stage 的负载均衡度（平均 stage 耗时与最慢 stage 耗时之比），$$U_{\mathrm{compute}}$$ 描述每个 stage 内 kernel 的实际算力效率。即使理论 bubble 只有 5%，local GEMM 太小或某 stage 慢 20%，整体仍不会接近满载。

## 一条可执行的配置路径

1. **单卡建立数值基线**：固定 data、dropout 与 optimizer，保存 loss/gradient；
2. **先做两段 Pipeline**：验证 activation 与 gradient 的 shape、dtype 和数值；
3. **使用 Flush Schedule**：先保证一个 step 内参数版本一致；
4. **增加 Micro-batches**：观察 bubble、local GEMM 与 global batch；
5. **切换 1F1B**：验证 loss parity，并测 activation 峰值；
6. **按时间重新分层**：把 embedding、loss、recompute 和 MoE 成本计入；
7. **加入 TP**：显式生成 TP×PP groups，验证 boundary placement；
8. **再加入 DP/FSDP**：只在相同 model-position replicas 间同步或分片；
9. **尝试 Interleaving**：比较减少的 bubble 与增加的 P2P；
10. **覆盖异常路径**：数据耗尽、NaN、OOM、rank failure 与恢复；
11. **用 tokens/s、显存和收敛共同验收**：不能只比较 schedule 图是否更满。

## 常见误区

### “把 Layers 平均分给 GPU 就完成了 PP”

模型只是在显存上放下了。没有 micro-batch schedule、均衡分区和匹配的 P2P 状态机，设备大部分时间仍会等待。

### “1F1B 会消除所有 Bubble”

同步 flush 仍有填充与排空成本。1F1B 首先改善 activation 生命周期；interleaving 和更多 micro-batches 才进一步摊薄 bubble。

### “Micro-batch 越多，吞吐越高”

更多 micro-batches 会减小 bubble，但也可能让单次 GEMM 太小、global batch 过大、step latency 和调度开销上升。

### “PP 只需传一份 Activation”

每个 micro-batch 的 Forward 要传 activation，Backward 还要反向传 gradient；virtual stages 会增加边界次数。

### “不 Flush 只是更激进的性能优化”

跨 step 持续运行会触及参数版本与梯度一致性，需要 weight stashing 或新的训练算法，不能默认与同步 SGD 等价。

## 小结

Pipeline Parallel 沿模型深度切分 layers，并用 micro-batches 把不同 stages 填成流水。理解它需要同时看四条线：

1. **计算线**：Forward/Backward 如何经过 warmup、steady 1F1B 与 cooldown；
2. **显存线**：每个 micro-batch 的 activation 从 Forward 存活到对应 Backward；
3. **通信线**：相邻 stages 传 activation/gradient，TP/DP collectives 还会共享拓扑；
4. **一致性线**：所有 micro-batches 完成后才提交 optimizer step，保证参数版本一致。

GPipe 的全 Forward/全 Backward 容易理解，但 activation 驻留多；同步 1F1B 更早回收 activation；interleaved 1F1B 用多个 virtual stages 进一步降低 bubble，却增加调度与 P2P 复杂度。真正的性能取决于 micro-batch shape、最慢 stage、网络映射和 local kernel 效率，而不只是一张理想时间线。

至此，我们从模型深度维度看清了 Pipeline Parallel 的流水调度、气泡率与激活生命周期。如果想进一步把反向传播拆成输入梯度与权重梯度来逼近零气泡，可以继续阅读同系列的[《Zero-Bubble Pipeline Parallel：为什么 Weight Gradient 可以延后计算》]({% post_url 2026-09-19-zero-bubble-pipeline-parallelism %})；而当超长上下文让单层激活本身撑爆显存时，则需配合 [Sequence Parallel 与 Context Parallel]({% post_url 2026-08-27-sequence-context-parallel-long-context-training %}) 沿 token 维切分激活。

## 参考资料

- [GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism](https://arxiv.org/abs/1811.06965)
- [PipeDream: Fast and Efficient Pipeline Parallel DNN Training](https://arxiv.org/abs/1806.03377)
- [Memory-Efficient Pipeline-Parallel DNN Training](https://arxiv.org/abs/2006.09503)
- [Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM](https://arxiv.org/abs/2104.04473)
- [NVIDIA Megatron Core: Pipeline Parallel Schedules](https://docs.nvidia.com/megatron-core/developer-guide/latest/apidocs/core/core.pipeline_parallel.schedules.html)
- [NVIDIA Megatron Core: Parallelism Strategies Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
