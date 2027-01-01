---
layout: post
title: "DeepSeek 底层架构双探：mHC 流形约束超连接与 Engram 条件记忆"
subtitle: "一边用双随机矩阵流形驯服宽残差流的信号爆炸，一边用可扩展 N-gram 查表将静态记忆剥离出条件计算"
date: 2026-10-21
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: distributed-training
series_order: 125
technology_year: 2026
tags: [分布式训练, MoE, GPU优化]
---

过去十年里，无论 Transformer 内部微观算子如何演进——从标准多头注意力到 [MLA 多头潜在注意力]({% post_url 2026-05-16-multi-head-latent-attention-kv-compression %})，从稠密 FFN 到细粒度 [MoE 混合专家]({% post_url 2026-04-29-moe-expert-load-balancing-eplb %})——大语言模型的**宏观骨架**却几乎纹丝未动，始终站在两根支柱上：

1. **单流恒等残差连接**（$$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$$）：用固定宽度 $$C$$ 的单通道高速路保证跨层信号守恒，但通道宽度与单层 FLOPs 强耦合；
2. **条件计算（Conditional Computation）**：通过 MoE 稀疏激活专家扩展模型容量，却缺乏原生的**静态知识查表原语**，迫使早期 Transformer 层不断消耗宝贵的注意力与 FFN 算力去“现场重建”常见短语与命名实体。

2025 年底至 2026 年初，DeepSeek 团队在两周内连续发布了两篇直指这两根底层支柱的架构论文：
- **mHC**（[*mHC: Manifold-Constrained Hyper-Connections*，`arXiv:2512.24880v2`](https://arxiv.org/abs/2512.24880)，2025 年 12 月发布 v1、2026 年 1 月更新 v2）：将字节跳动提出的宽残差超连接（Hyper-Connections, HC）残差混合矩阵投影到 **Birkhoff 双随机矩阵流形**上，把 27B 模型的跨层复合增益峰值从无约束 HC 的约 **3,000** 压回到 **1.6**，并借助 TileLang 算子融合、分块重算与 DualPipe 通信重叠，在展开倍率 $$n = 4$$ 时将额外训练时间开销控制在 **6.7%**；
- **Engram**（[*Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models*，`arXiv:2601.07372v2`](https://arxiv.org/abs/2601.07372)，DeepSeek × 北京大学，2026 年 1 月发布 v1、2026 年 7 月更新 v2，代码开源于 [`deepseek-ai/Engram`](https://github.com/deepseek-ai/Engram)）：提出与 MoE 互补的第二条稀疏轴——**条件记忆（Conditional Memory）**，以 $$O(1)$$ 多头哈希 $$N$$-gram 查表剥离静态记忆，揭示了 MoE 与 Engram 之间 **75%–80% : 20%–25%** 的 U 型稀疏分配定律，且能将 **100B 参数记忆表全量卸载至 CPU Host DRAM** 而只带来 **< 3%** 的推理吞吐损耗。

更关键的是，这两篇工作并非孤立实验——Engram 论文中全部 27B 与 40B 主实验正是**直接搭建在 `mHC (M = 4) + MLA + DeepSeekMoE` 骨干之上**，二者共同拼出了下一代稀疏大模型的宏观拓扑蓝图。

本文按“**mHC 数学稳态机制 → mHC 系统工程与 6.7% 账本 → Engram 条件记忆架构与 mHC 融合 → U 型稀疏定律、等效深度与 CPU 预取 → 可执行 CPU 算例核验 → 工程边界**”的顺序彻底拆解这两项底层架构突破。

## 一、mHC：宽残差流为何会爆炸，Birkhoff 流形如何驯服它？

先回看标准残差连接（He et al., 2016）为何能让百层网络稳定训练。将单层递推 $$\mathbf{x}_{l+1} = \mathbf{x}_l + \mathcal{F}(\mathbf{x}_l, \mathcal{W}_l)$$ 跨层展开，浅层 $$l$$ 到深层 $$L$$ 满足：

$$
\mathbf{x}_L = \mathbf{x}_l + \sum_{i=l}^{L-1} \mathcal{F}(\mathbf{x}_i, \mathcal{W}_i)
$$

其中直通项 $$\mathbf{x}_l$$ 的系数严格等于单位阵 $$\mathbf{I}$$——这正是**恒等映射（Identity Mapping）**守恒性，保证前向激活均值与反向梯度都能无失真穿越任意深度。

### 1.1 超连接（HC）的红利与 12k 步崩溃

字节跳动在 [Hyper-Connections（`arXiv:2409.19606`）](https://arxiv.org/abs/2409.19606) 中提出打破单流宽度限制：把隐状态从 $$\mathbb{R}^{1 \times C}$$ 扩宽 $$n$$ 倍为 $$n$$ 条并行残差流 $$\mathbf{x}_l \in \mathbb{R}^{n \times C}$$，并引入三组可学习线性映射——聚合读取 $$\mathcal{H}_l^{\mathrm{pre}} \in \mathbb{R}^{1 \times n}$$、写回分发 $$\mathcal{H}_l^{\mathrm{post}} \in \mathbb{R}^{1 \times n}$$ 以及残差流内部混合矩阵 $$\mathcal{H}_l^{\mathrm{res}} \in \mathbb{R}^{n \times n}$$：

$$
\mathbf{x}_{l+1} = \mathcal{H}_l^{\mathrm{res}}\mathbf{x}_l + \mathcal{H}_l^{\mathrm{post}\,\top}\mathcal{F}\!\left(\mathcal{H}_l^{\mathrm{pre}}\mathbf{x}_l, \mathcal{W}_l\right)
$$

由于 $$n$$ 很小（典型取 $$n = 4$$），层计算单元 $$\mathcal{F}$$ 的输入输出维度仍维持 $$C$$，几乎不增加 FLOPs 就能大幅扩充残差流的信息容量。mHC 论文 Table 1 的组件消融证实：在三组映射中，**仅开启 $$\mathcal{H}_l^{\mathrm{res}}$$ 就贡献了 `-0.022` 的绝对 Loss 降幅**（完整三组总降幅为 `-0.027`），说明跨流信息重组是性能跃升的核心动力。

然而，一旦将 HC 递推展开到多层（mHC Eq. 4），致命漏洞立刻暴露：

$$
\mathbf{x}_L = \left(\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}\right)\mathbf{x}_l + \sum_{i=l}^{L-1}\left(\prod_{j=1}^{L-1-i}\mathcal{H}_{L-j}^{\mathrm{res}}\right)\mathcal{H}_i^{\mathrm{post}\,\top}\mathcal{F}\!\left(\mathcal{H}_i^{\mathrm{pre}}\mathbf{x}_i, \mathcal{W}_i\right)
$$

由于 $$\mathcal{H}_l^{\mathrm{res}}$$ 不受约束，跨层连乘矩阵 $$\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$$ 会迅速偏离恒等映射，丧失跨流均值守恒与范数有界性。mHC §3.1 定义了两个极其直观的量化指标——**复合映射的最大绝对增益幅度（Amax Gain Magnitude）**：
- **前向信号增益**：复合矩阵的最大行绝对值和（即 $$\infty$$-范数 $$\max_i \sum_j \lvert M_{ij} \rvert$$），刻画前向信号的最坏放大倍数；
- **反向梯度增益**：复合矩阵的最大列绝对值和（即 $$1$$-范数 $$\max_j \sum_i \lvert M_{ij} \rvert$$），刻画反向梯度的最坏放大倍数。

在 DeepSeek 的 27B MoE 实测中（mHC Fig. 2 & Fig. 3），无约束 HC 尽管单层增益偏离不大，但跨层连乘后 **Amax Gain Magnitude 峰值飙升至接近 3,000**，直接导致训练在约 **12k 步** 附近爆发剧烈的 Loss 尖峰与梯度范数失控。

### 1.2 Sinkhorn–Knopp 投影到 Birkhoff 双随机流形

既然问题出在 $$\mathcal{H}_l^{\mathrm{res}}$$ 破坏了跨层守恒，mHC 的解法干净利落到令人拍案：**将每层残差混合矩阵强制投影到双随机矩阵流形（Birkhoff Polytope）$$\mathcal{M}^{\mathrm{res}}$$ 上**（mHC Eq. 6）：

$$
\mathcal{P}_{\mathcal{M}^{\mathrm{res}}}\!\left(\mathcal{H}_l^{\mathrm{res}}\right) \coloneqq \left\{\, M \in \mathbb{R}^{n \times n} \;\middle|\; M\mathbf{1}_n = \mathbf{1}_n,\; \mathbf{1}_n^\top M = \mathbf{1}_n^\top,\; M \ge 0 \,\right\}
$$

所有元素非负、且**每行之和与每列之和严格等于 1**，这一约束一次带来了三条硬数学性质（当 $$n = 1$$ 时自动退化为标量 $$1$$，精确恢复经典 ResNet）：

1. **范数不扩张与均值守恒**：任意双随机矩阵的谱范数严格满足 $$\lVert \mathcal{H}_l^{\mathrm{res}} \rVert_2 \le 1$$，且前向行和与反向列和均为 $$1$$。乘以 $$\mathbf{x}_l$$ 等价于对 $$n$$ 条残差流做凸组合，严格保持跨流特征均值不变，从根源切断信号爆炸；
2. **矩阵乘法组合封闭（Compositional Closure）**：两个双随机矩阵的乘积依然是双随机矩阵！这意味着无论网络堆到 30 层还是 100 层，复合矩阵 $$\prod_{i=1}^{L-l}\mathcal{H}_{L-i}^{\mathrm{res}}$$ 始终留在 Birkhoff 多面体内部，恒等守恒性跨越任意深度不衰减；
3. **Birkhoff–von Neumann 几何直觉**：Birkhoff 多面体恰好是所有 $$n \times n$$ 置换矩阵的凸包，因此残差混合等价于不同通道置换的凸组合，随着深度推进单调促进多流特征融合。

具体参数化（mHC Eq. 7–9）中，mHC 先将 $$\mathbf{x}_l \in \mathbb{R}^{n \times C}$$ 展平为完整上下文向量 $$\vec{\mathbf{x}}_l \in \mathbb{R}^{1 \times nC}$$，经 RMSNorm 与动态/静态映射生成未约束 logits $$\tilde{\mathcal{H}}_l^{\mathrm{pre}}, \tilde{\mathcal{H}}_l^{\mathrm{post}}, \tilde{\mathcal{H}}_l^{\mathrm{res}}$$，再分别施加非负与流形投影：

$$
\mathcal{H}_l^{\mathrm{pre}} = \sigma\!\left(\tilde{\mathcal{H}}_l^{\mathrm{pre}}\right), \qquad \mathcal{H}_l^{\mathrm{post}} = 2\sigma\!\left(\tilde{\mathcal{H}}_l^{\mathrm{post}}\right), \qquad \mathcal{H}_l^{\mathrm{res}} = \mathrm{Sinkhorn\text{-}Knopp}\!\left(\tilde{\mathcal{H}}_l^{\mathrm{res}}\right)
$$

对 $$\mathcal{H}_l^{\mathrm{pre}}$$ 与 $$\mathcal{H}_l^{\mathrm{post}}$$ 施加非负 Sigmoid 约束避免了正负系数相互抵消导致的信号坍塌（$$\mathcal{H}_l^{\mathrm{post}}$$ 乘以系数 $$2$$ 使其在零初始化附近保持均值约 $$1$$）。而 Sinkhorn–Knopp 迭代先通过指数映射保证严格正性 $$\mathbf{M}^{(0)} = \exp(\tilde{\mathcal{H}}_l^{\mathrm{res}})$$，随后交替执行列归一化 $$\mathcal{T}_c$$ 与行归一化 $$\mathcal{T}_r$$：

$$
\mathbf{M}^{(t)} = \mathcal{T}_r\!\left(\mathcal{T}_c\!\left(\mathbf{M}^{(t-1)}\right)\right), \qquad t = 1, \dots, t_{\max}
$$

工程上 mHC 取 **$$t_{\max} = 20$$**。这里有一个非常值得品味的数值细节（mHC §5.4）：由于实际迭代次数有限，最后一步以行归一化收尾，所以单层前向行和精确等于 $$1$$，而反向列和会存在极轻微的截断残差；跨 60 个子层连乘后，复合映射的反向增益峰值被稳稳压在约 **1.6**——相比无约束 HC 接近 **3,000** 的爆炸峰值，直接**压低了三个数量级**！

## 二、mHC 的系统工程：如何把 n=4 访存墙压回 6.7% 时间开销？

如果只看论文公式直接用原生 PyTorch 跑 mHC，训练吞吐会大跌——因为宽残差流把原本轻量的残差加法变成了严重的**访存墙（Memory Wall）**。对比 [Residual 与 RMSNorm 算子融合]({% post_url 2026-04-13-residual-rmsnorm-kernel-fusion %}) 中标准单流残差只需 `2C` 读 + `C` 写，mHC §3.2 Table 2 精算了未融合 $$n$$-流超连接每 Token 的单层访存账单：
- **读取元素**：$$(5n + 1)C + n^2 + 2n$$（$$n = 4$$ 时达 `21C + 24`，暴涨逾 **10×**）；
- **写入元素**：$$(3n + 1)C + n^2 + 2n$$（$$n = 4$$ 时达 `13C + 24`，暴涨逾 **13×**）；
- 此外，中间动态映射激活导致显存占用剧增，流水线并行（PP）跨阶段通信量也随宽度放大 $$n$$ 倍。

为了把系统开销打回工业可用区间，DeepSeek 在 mHC §4.3 落地了三板斧：

1. **TileLang 混合精度算子融合（§4.3.1）**：
   - 将高维 $$\vec{\mathbf{x}}_l \in \mathbb{R}^{1 \times nC}$$ 的 RMSNorm 除范数操作**重排到线性投影 $$\vec{\mathbf{x}}_l \varphi_l$$ 之后**（利用线性齐次性保持数学完全等价），并把 RMSNorm 权重吸收进 $$\varphi_l$$，在一个融合核函数内完成 BF16 读取、TF32 矩阵乘与 FP32 范数归约，避免重复搬运 $$\vec{\mathbf{x}}_l$$；
   - 将 20 步 Sinkhorn–Knopp 封装进单个片上核函数，并编写定制反向核函数在片上重算中间迭代步；
   - 将 $$\mathcal{H}_l^{\mathrm{post}}$$、$$\mathcal{H}_l^{\mathrm{res}}$$ 与残差合并融合成单一核函数 $$\mathcal{F}_{\mathrm{post,res}}$$，把读取从 $$(3n+1)C$$ 压降至 $$(n+1)C$$（$$n = 4$$ 时直降 **2.6×**），写入从 $$3nC$$ 压降至 $$nC$$（直降 **3×**）。
2. **分块选择性重算（Selective Recomputing，§4.3.2 & Eq. 20）**：
   类似 [激活检查点与重算]({% post_url 2026-02-09-activation-checkpointing-rematerialization %}) 的思路，前向丢弃 mHC 轻量中间激活，反向时按 $$L_r$$ 层一块仅重跑 mHC 核函数（**不重算**昂贵的 Attention/MoE 主干 $$\mathcal{F}$$）。对总计 $$L$$ 层，持久缓存块首输入需 $$nC \lceil L / L_r \rceil$$ 元素，块内瞬态重算峰值需 $$(n + 2)C \cdot L_r$$ 元素，最小化总显存直接给出最优分块深度：

   $$
   L_r^* = \arg\min_{L_r}\left[nC\left\lceil\frac{L}{L_r}\right\rceil + (n + 2)C \cdot L_r\right] \approx \sqrt{\frac{nL}{n + 2}}
   $$

   实际训练中该最优值恰好与单个流水线阶段（Pipeline Stage）的层数接近，因此直接对齐到 Stage 边界，避免重算跨越 PP 阶段。
3. **DualPipe 扩展通信重叠（§4.3.3）**：
   面向 $$n$$-流跨阶段激活传输变重与边界重算开销，DeepSeek 扩展了 [零气泡/双向流水线调度]({% post_url 2026-09-19-zero-bubble-pipeline-parallelism %}) 中的 DualPipe：将 MLP 层的 $$\mathcal{F}_{\mathrm{post,res}}$$ 放到**专用高优先级计算流**执行以防阻塞通信流，同时对长耗时 Attention 层弃用持久化核函数（Persistent Kernel）以允许通信流随时抢占，最终在内部大规模集群上将 $$n = 4$$ 的额外训练步时开销压到了仅 **6.7%**。

在 27B MoE（30 块、$$n = 4$$）的完整对照评测中（mHC Table 4），mHC 不仅彻底消除了 12k 步失稳、相比基线取得 **`-0.021`** 的最终 Loss 下降，还在 8 项下游基准上全面领先单流基线，并在 7/8 项上反超无约束 HC：

| 27B 模型配置（Table 4） | BBH (3-shot) | DROP (3-shot) | GSM8K (8-shot) | HellaSwag | MATH (4-shot) | MMLU (5-shot) | PIQA | TriviaQA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B Baseline | 43.8 | 47.0 | 46.7 | 73.7 | 22.0 | 59.0 | 78.5 | 54.3 |
| 27B w/ HC（无约束） | 48.9 | 51.6 | 53.2 | 74.3 | **26.4** | 63.0 | 79.9 | 56.3 |
| **27B w/ mHC（$$n=4$$）** | **51.0** | **53.9** | **53.8** | **74.7** | 26.0 | **63.4** | **80.5** | **57.6** |

值得留意其中诚实报告的细节：mHC 在 MATH 上略低于无约束 HC `0.4` 分（`26.0` vs `26.4`），且 BBH 总计 `+7.2` 增幅中 `+5.1` 来自宽残差超连接本身、`+2.1` 来自流形稳态增益——这精准点出了 mHC 的真正定位：**让宽残差流在大规模长程预训练下稳定存活、不再发散，同时保住并放大其推理红利**。

## 三、Engram 条件记忆：MoE 之外的第二条稀疏轴

解决完“宽残差流怎么稳态传播”，DeepSeek 与北京大学团队紧接着在 **`arXiv:2601.07372v2`（Engram）** 里追问了一个更本质的建模问题：

> 语言信号天然包含两类截然不同的工作负载——需要动态深度计算的**组合推理**，以及局部固定、高度模式化的**静态知识与命名实体**。既然标准 Transformer 没有原生查表原语，它究竟浪费了多少层算力在“假装查表”？

论文 Table 3 引用了 PatchScope 的经典解剖案例：仅仅为了识别固定多词实体 `"Diana, Princess of Wales"`，标准 LLM 必须接连消耗**前 6 层**的 Attention 与 FFN，才能把末尾 token `"Wales"` 从“英国构成国”一步步拼装成“威尔士王妃戴安娜”。这本质上是用昂贵的深度矩阵乘在运行时反复模拟一张静态哈希表！

下图把 **mHC**（左侧：拓宽并稳态化残差主干）与 **Engram**（右侧：剥离静态知识到确定性 $$O(1)$$ 查表与主机内存预取）以及二者的多分支原生融合机制放在同一视角下对照：

![DeepSeek mHC 流形约束超连接与 Engram 条件记忆双架构对比及协同图](/assets/images/diagrams/deepseek-mhc-engram-architecture.svg){: width="960" height="540" loading="lazy" decoding="async"}

> **图注**：左侧展示了 mHC（`arXiv:2512.24880v2`）如何将 $$n = 4$$ 宽残差流的混合矩阵 $$\tilde{\mathcal{H}}_l^{\mathrm{res}}$$ 经 20 步 Sinkhorn–Knopp 投影至 Birkhoff 双随机流形，守住谱范数上界与跨层乘法封闭性，把 27B 复合增益峰值从无约束 HC 的约 3,000 压至约 1.6；右侧展示了 Engram（`arXiv:2601.07372v2`）如何通过词表压缩、多头乘异或 $$N$$-gram 哈希、CPU Host DRAM 异步 PCIe 预取与上下文感知门控将静态记忆剥离出 MoE 计算；底部展示了 Engram 在 `mHC (M = 4)` 骨干上共享稀疏记忆表与 $$W_V$$、独立分配分支键投影 $$W_K^{(m)}$$ 并融合为单次 FP8 GEMM 的协同设计。

### 3.1 Engram 模块的四步解剖

给定输入 token 序列 $$X = (x_1, \dots, x_T)$$ 与第 $$\ell$$ 层隐状态 $$\mathbf{H}^{(\ell)} \in \mathbb{R}^{T \times d}$$，Engram 在每个位置 $$t$$ 执行四个紧凑步骤（§2.2–2.4）：

1. **词表压缩（Tokenizer Compression）**：现代子词分词器为了无损重建，会把语义等价的词元分到不同 ID（如 `Apple` 与带空格的 `␣apple`）。Engram 预先构建满射投影 $$\mathcal{P}: V \to V'$$（经 NFKC 规范化、转小写等），将 128k 词表的有效基数压缩 **23%**，大幅提升 $$N$$-gram 语义密度。位置 $$t$$ 的压缩后后缀 $$n$$-gram 记作 $$g_{t,n} = (x'_{t-n+1}, \dots, x'_t)$$。
2. **多头乘异或哈希（Multi-Head Hashing）**：对每种 $$n$$-gram 阶数（如 2-gram、3-gram，即 $$n \in \{2, \dots, N\}$$），使用 $$K$$ 个独立哈希头（典型 $$K = 8$$）分别通过轻量级乘异或哈希 $$\varphi_{n,k}$$ 映射到**素数大小** $$M_{n,k}$$ 的嵌入表 $$\mathbf{E}_{n,k}$$ 中，最后将所有查回向量拼接成静态记忆向量 $$\mathbf{e}_t \in \mathbb{R}^{d_{\mathrm{mem}}}$$：

   $$
   z_{t,n,k} = \varphi_{n,k}(g_{t,n}), \qquad \mathbf{e}_{t,n,k} = \mathbf{E}_{n,k}[z_{t,n,k}], \qquad \mathbf{e}_t = \mathop{\Vert}_{n=2}^{N}\mathop{\Vert}_{k=1}^{K}\mathbf{e}_{t,n,k}
   $$

   使用多头 + 互异素数表长，即便某两个不同 $$N$$-gram 偶然在某个头上发生哈希碰撞，其余 $$K - 1$$ 个头仍能将其干净区分开。
3. **上下文感知门控与短因果卷积（Context-Aware Gating）**：静态查表无法区分一词多义，也难免带有极少量哈希碰撞噪声。Engram 借用 Attention 思想，以已经聚合了全局上下文的当前隐状态 $$\mathbf{h}_t$$ 为动态 Query，以 $$\mathbf{e}_t$$ 投影出的 $$\mathbf{k}_t = \mathbf{W}_K \mathbf{e}_t$$、$$\mathbf{v}_t = \mathbf{W}_V \mathbf{e}_t$$ 为 Key/Value，经 RMSNorm 稳定后计算标量门控 $$\alpha_t \in (0, 1)$$（Engram Eq. 4）：

   $$
   \alpha_t = \sigma\!\left(\frac{\mathrm{RMSNorm}(\mathbf{h}_t)^\top \mathrm{RMSNorm}(\mathbf{k}_t)}{\sqrt{d}}\right), \qquad \tilde{\mathbf{v}}_t = \alpha_t \cdot \mathbf{v}_t
   $$

   若查回的静态记忆与当前上下文语义冲突，$$\alpha_t$$ 自动趋近 0 将噪声滤除。随后对门控输出序列 $$\tilde{\mathbf{V}}$$ 施加一层短深度因果卷积（kernel size $$w = 4$$，空洞率 $$\delta = N$$，卷积核**零初始化**以保证训练起点严格恒等映射）与 SiLU 残差，再注入主干 $$\mathbf{H}^{(\ell)} \leftarrow \mathbf{H}^{(\ell)} + \mathbf{Y}$$：

   $$
   \mathbf{Y} = \mathrm{SiLU}\!\left(\mathrm{Conv1D}\!\left(\mathrm{RMSNorm}(\tilde{\mathbf{V}})\right)\right) + \tilde{\mathbf{V}}
   $$

4. **与 mHC 多分支骨架的原生融合（§2.4）**：当主干采用 $$M = 4$$ 路 mHC 时，Engram 并不为每条分支复制 4 份嵌入表，而是让 4 条分支**共享同一套稀疏嵌入表与值投影 $$\mathbf{W}_V$$**，仅为每条分支 $$m$$ 配备独立的键投影 $$\mathbf{W}_K^{(m)}$$ 算出各自的分支门控 $$\alpha_t^{(m)}$$（Eq. 6）。于是 1 个 $$\mathbf{W}_V$$ 与 $$M$$ 个 $$\mathbf{W}_K^{(m)}$$ 可以直接打包融合成**单次密集 FP8 GEMM**，同时拿下分支表达力与 Tensor Core 算力利用率！

## 四、稀疏分配 U 型定律、等效深度与确定性主机预取

### 4.1 U 型稀疏分配定律与无限记忆幂律（§3）

既然 MoE（条件计算）和 Engram（条件记忆）都可以在不增加激活 FLOPs 的前提下扩充总参数量，那么固定总参数 $$P_{\mathrm{tot}}$$ 与每 Token 激活参数 $$P_{\mathrm{act}}$$，该如何把非激活的“稀疏参数预算” $$P_{\mathrm{sparse}} \triangleq P_{\mathrm{tot}} - P_{\mathrm{act}}$$ 分配给两者？

论文定义分配比例 $$\rho \in [0, 1]$$，令 MoE 路由专家占 $$\rho P_{\mathrm{sparse}}$$、Engram 嵌入表占 $$(1 - \rho) P_{\mathrm{sparse}}$$。在 $$C = 2 \times 10^{20}$$（5.7B/568M）与 $$C = 6 \times 10^{20}$$（9.9B/993M）两档计算预算下，验证集 Loss 随 $$\rho$$ 呈现出极为清晰的 **U 型曲线**（Engram Fig. 3 Left）：
- **纯 MoE（$$\rho = 100\%$$）并非最优**：把 **20%–25%** 的稀疏参数从 MoE 专家划拨给 Engram（即 **$$\rho \approx 75\%\text{--}80\%$$**）取得最低 Loss（10B 档位验证 Loss 从 `1.7248` 降至 `1.7109`，$$\Delta = -0.0139$$）；
- **互补性极强**：即便把 MoE 专家狠砍到只剩 $$\rho \approx 40\%$$，搭配 Engram 依然能追平纯 MoE 基线；但当 $$\rho \to 0\%$$ 时缺乏动态计算容量，Loss 同样恶化——记忆无法取代推理，计算也不该浪费在死记硬背上。

而在“无限记忆”扫描（§3.2，固定 3B MoE 骨干、将 Engram 槽位从 $$2.58 \times 10^5$$ 扩至 $$1.0 \times 10^7$$，额外增加约 13B 记忆参数）中，验证 Loss 随槽位数呈现干净的**对数线性幂律下降**，且显著优于直接把 $$N$$-gram 与词嵌入求平均的 OverEncoding 基线——为模型提供了一条**零额外 FLOPs 的可预测扩展旋钮**。

### 4.2 27B/40B 预训练实测与“等效深化网络”机理

按 U 型定律指导，DeepSeek 在 262B Token 上训练了严格**等激活算力（3.8B 激活）**的四组 30 块 MLA + mHC（$$n = 4$$）模型（Engram Table 1）：其中 **Engram-27B** 严格与 **MoE-27B** 等总参数（均为 `26.7B`），仅把路由专家从 72 个减为 55 个，腾出 `5.7B` 参数（$$\rho = 74.3\%$$）在第 2 层与第 15 层实例化 Engram（$$N = 3, K = 8, d_{\mathrm{mem}} = 1280$$，嵌入表使用 5× 学习率且无权重衰减的 Adam 优化）：

| 模型（3.8B 激活 / 262B Tokens） | 总参数 | Val Loss | MMLU | MMLU-Redux | CMMLU | BBH | ARC-C | DROP | HumanEval | GSM8K | MATH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense-4B | 4.1B | 1.768 | 48.6 | 50.7 | 47.9 | 42.8 | 59.3 | 41.6 | 26.8 | 35.5 | 15.2 |
| MoE-27B（72 路由专家） | 26.7B | 1.634 | 57.4 | 60.6 | 57.9 | 50.9 | 70.1 | 55.7 | 37.8 | 58.4 | 28.3 |
| **Engram-27B（55 专家 + 5.7B）** | **26.7B** | **1.622** | **60.4** | **64.0** | **61.9** | **55.9** | **73.8** | **59.0** | **40.8** | **60.6** | **30.7** |
| Engram-40B（55 专家 + 18.5B） | 39.5B | **1.610** | **60.6** | **64.5** | **63.4** | **57.5** | **76.4** | **60.7** | 38.4 | **62.6** | 30.6 |

最令人意外的现象跃然纸上：Engram-27B 相对严格等参等算力的 MoE-27B，在知识题上固然大涨（MMLU `+3.0`、MMLU-Redux `+3.4`、CMMLU `+4.0`），但在**通用推理与代码/数学上涨幅甚至更大**（BBH **`+5.0`**、ARC-Challenge **`+3.7`**、DROP **`+3.3`**、HumanEval **`+3.0`**、MATH **`+2.4`**、GSM8K **`+2.2`**）！

为什么“查表”反而让推理和长上下文变强？论文用两项可解释性证据（§6.1）给出了令人信服的机理解释：
1. **等效加深网络（Effective Depth）**：用 LogitLens 观察逐层输出分布与最终输出的 KL 散度，Engram 在早期层的散度下降明显更陡；用 CKA 软对齐追踪各层表征相似度，**Engram-27B 第 5 层的隐状态在功能上已经等价于 MoE-27B 的约第 12 层**！因为静态短语与实体不再占用前几层做特征拼接，同等物理层数的网络凭空多出了大约 7 层可用于高阶逻辑推理；
2. **解放长上下文注意力带宽（Table 2）**：扩展至 32K 上下文（YaRN 5k 步）后，即便在**严格等 Loss（Iso-Loss）**条件下对比预训练 Loss 同为 `1.63` 的 `Engram-27B (46k)` 与 `MoE-27B (50k)`，Engram 在 RULER **Multi-Query NIAH 上直接从 `84.2` 跃升至 `97.0`**，Variable Tracking 从 `77.0` 升至 `87.2`（等算力 50k 步更达 **`89.0`**）；甚至只跑 **82% 预训练算力（41k 步）**的 Engram 就在 LongPPL 上追平并在 RULER 上全面超越跑满 50k 步的 MoE 基线！

### 4.3 确定性寻址：为什么 Engram 能把 100B 记忆表塞进 CPU 内存？

从系统基础设施视角看，Engram 与 MoE 存在一条本质分水岭：
- **MoE 是运行时动态路由**：第 $$\ell$$ 层激活哪些专家，必须等第 $$\ell$$ 层 Attention 算完、拿到当前隐状态 $$\mathbf{h}_t^{(\ell)}$$ 经过门控 Router 才能知道，因此推理期几乎无法跨 PCIe 从主机内存提前预取专家权重；
- **Engram 是纯静态确定性寻址**：哈希索引 $$z_{t,n,k}$$ **只取决于输入 Token ID 序列本身**，在整条前向流水线刚启动时就已 100% 已知！

这一特性彻底解耦了计算与显存容量（§2.5）：
- **训练期**：按模型并行把百亿级嵌入表切分到集群 GPU，利用类似 [DeepEP All-to-All]({% post_url 2026-10-03-deepep-moe-dispatch-combine %}) 的集合通信原语在前向拉取激活行、反向回传稀疏梯度；
- **推理期**：可将整张百亿乃至千亿参数的静态表**卸载至廉价的 CPU Host DRAM**（并顺着自然语言 $$N$$-gram 的 Zipf 幂律分布构建 `GPU HBM → Host DRAM → NVMe SSD` 多级热点缓存），在 GPU 计算前序 Transformer 层的同时，经 PCIe **异步预取（Prefetch-and-Overlap）**即将用到的嵌入行。

这里还有一处精妙的**算法–系统协同权衡**：建模消融（§6.2）表明单层插入越早（如第 2 层）越能及早卸除局部重组负担，而系统延迟则希望前置层数足够多以掩盖 PCIe 传输窗口——因此 Engram-27B 最终选在**第 2 层与第 15 层**双点注入。论文 §6.4 Table 4 实测将一张 **100B 参数的 Engram 表全量卸载到主机内存**，吞吐下降极小：
- **4B-Dense 骨干**：`9,031.62 → 8,858.28 tokens/s`（损耗仅 **1.92%**）；
- **8B-Dense 骨干**：`6,315.52 → 6,140.02 tokens/s`（损耗仅 **2.78%**），全部稳稳压在 **3%** 以内。

## 五、可执行 CPU 算例：验证 mHC 双随机流形稳态与 Engram 多头哈希预取账本

下面这段零依赖纯 JavaScript CPU 算例（仅做线性代数谱不变量、哈希碰撞抑制与传输重叠预算核验，不替代大规模 GPU 训练或真实 PCIe 实测），从零验证本文两大架构的核心机制：
1. **30 层宽残差连乘对比（$$n = 4$$）**：构造单层增益仅约 `1.36×`、表面温和的无约束 HC 矩阵与强非对称 logits 的 mHC 矩阵，用独立 Jacobi 特征分解精确测算 30 层连乘后的谱范数、前向/反向 Amax Gain Magnitude 与跨流均值守恒误差，同时对比 $$t_{\max} = 2$$ 与 $$t_{\max} = 20$$ 的有限步反向列和漂移，并核验 mHC Eq. (20) 最优重算块大小 $$L_r^*$$ 与融合读放大比；
2. **Engram 词表压缩、8 头素数乘异或哈希、上下文门控与 PCIe 预取窗口**：验证变体词元规范化坍缩、显式构造 Head 0 真实冲突对以验证其余 7 个头的抗碰撞能力、验证 RMSNorm 门控对匹配/冲突上下文的开关分离度，以及 `d_mem = 1280` BF16 查表在 PCIe Gen4 x16（`24 GB/s` 有效带宽）下相对第 2 层与第 15 层计算窗口的异步重叠占比。

<!-- example: mhc-engram-verification -->
```javascript
// Pure-JS dense matrix helpers (row-major 2D arrays)
function matMul(A, B) {
  const m = A.length;
  const k = A[0].length;
  const n = B[0].length;
  const C = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i += 1) {
    for (let t = 0; t < k; t += 1) {
      const a = A[i][t];
      for (let j = 0; j < n; j += 1) C[i][j] += a * B[t][j];
    }
  }
  return C;
}

function transpose(A) {
  return A[0].map((_, j) => A.map(row => row[j]));
}

function matVec(A, v) {
  return A.map(row => row.reduce((acc, val, j) => acc + val * v[j], 0));
}

function identity(n) {
  return Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i === j ? 1 : 0)),
  );
}

// Exact spectral norm (largest singular value) via symmetric Jacobi on A * A^T
function spectralNorm(A) {
  const G = matMul(A, transpose(A));
  const m = G.length;
  for (let iter = 0; iter < 80; iter += 1) {
    let p = 0;
    let q = 1;
    let maxOff = 0;
    for (let i = 0; i < m; i += 1) {
      for (let j = i + 1; j < m; j += 1) {
        if (Math.abs(G[i][j]) > maxOff) {
          maxOff = Math.abs(G[i][j]);
          p = i;
          q = j;
        }
      }
    }
    if (maxOff < 1e-13) break;
    const tau = (G[q][q] - G[p][p]) / (2 * G[p][q]);
    const t = Math.sign(tau || 1) / (Math.abs(tau) + Math.sqrt(1 + tau * tau));
    const c = 1 / Math.sqrt(1 + t * t);
    const s = t * c;
    for (let i = 0; i < m; i += 1) {
      if (i !== p && i !== q) {
        const gip = G[i][p];
        const giq = G[i][q];
        G[i][p] = c * gip - s * giq;
        G[p][i] = G[i][p];
        G[i][q] = s * gip + c * giq;
        G[q][i] = G[i][q];
      }
    }
    const gpp = G[p][p];
    const gqq = G[q][q];
    const gpq = G[p][q];
    G[p][p] = c * c * gpp - 2 * s * c * gpq + s * s * gqq;
    G[q][q] = s * s * gpp + 2 * s * c * gpq + c * c * gqq;
    G[p][q] = 0;
    G[q][p] = 0;
  }
  return Math.sqrt(Math.max(...G.map((row, i) => Math.max(0, row[i]))));
}

// mHC §3.1 Amax Gain Magnitude: forward (max abs row sum) & backward (max abs col sum)
function amaxRowGain(M) {
  return Math.max(...M.map(row => row.reduce((acc, v) => acc + Math.abs(v), 0)));
}

function amaxColGain(M) {
  const n = M[0].length;
  let best = 0;
  for (let j = 0; j < n; j += 1) {
    let s = 0;
    for (let i = 0; i < M.length; i += 1) s += Math.abs(M[i][j]);
    if (s > best) best = s;
  }
  return best;
}

// mHC Eq. (9): M^(0) = exp(H_tilde), M^(t) = T_r(T_c(M^(t-1)))
function sinkhornKnopp(logits, iters = 20) {
  const n = logits.length;
  const maxVal = Math.max(...logits.flat());
  const M = logits.map(row => row.map(v => Math.exp(v - maxVal)));
  for (let t = 0; t < iters; t += 1) {
    for (let j = 0; j < n; j += 1) {
      let colSum = 0;
      for (let i = 0; i < n; i += 1) colSum += M[i][j];
      for (let i = 0; i < n; i += 1) M[i][j] /= colSum;
    }
    for (let i = 0; i < n; i += 1) {
      const rowSum = M[i].reduce((a, b) => a + b, 0);
      for (let j = 0; j < n; j += 1) M[i][j] /= rowSum;
    }
  }
  return M;
}

// 1) 30-layer composite residual propagation: unconstrained HC vs mHC (n = 4)
const mhcStabilityDemo = (() => {
  const n = 4;
  const L = 30;
  let compHC = identity(n);
  let compMHC = identity(n);
  let compMHCShort = identity(n);
  let maxSingleHC = 0;
  let maxSingleMHC = 0;

  for (let l = 0; l < L; l += 1) {
    // Mild unconstrained HC layer matrix (single-layer gain ~1.36x)
    const Hhc = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => {
        const base = i === j ? 1.06 : 0.08;
        const osc = 0.06 * Math.sin((l + 1) * 0.7 + i * 1.3 + j * 2.1);
        return base + osc;
      }),
    );
    maxSingleHC = Math.max(maxSingleHC, amaxRowGain(Hhc), amaxColGain(Hhc));
    compHC = matMul(Hhc, compHC);

    // Strongly asymmetric logits projected onto the Birkhoff doubly-stochastic manifold
    const logits = Array.from({ length: n }, (_, i) =>
      Array.from({ length: n }, (_, j) => {
        const diag = i === j ? 2.4 : -0.6;
        const asym = (i === 0 ? 1.8 : 0) - (j === 3 ? 1.4 : 0);
        return diag + asym + 0.9 * Math.cos((l + 1) * 0.9 + i * 1.7 - j * 1.1);
      }),
    );
    const Hmhc20 = sinkhornKnopp(logits, 20);
    const Hmhc2 = sinkhornKnopp(logits, 2);
    maxSingleMHC = Math.max(maxSingleMHC, spectralNorm(Hmhc20));
    compMHC = matMul(Hmhc20, compMHC);
    compMHCShort = matMul(Hmhc2, compMHCShort);
  }

  const x0 = [1.2, -0.4, 0.8, 2.4]; // stream mean = 1.0
  const mean = v => v.reduce((a, b) => a + b, 0) / v.length;
  const yHC = matVec(compHC, x0);
  const yMHC = matVec(compMHC, x0);

  // mHC Eq. (20): optimal recomputation block size for L_sub = 60 sub-layers (30 Transformer blocks), n = 4
  const Lsub = 60;
  const lrExact = Math.sqrt((n * Lsub) / (n + 2));
  const memFor = lr => n * Math.ceil(Lsub / lr) + (n + 2) * lr;
  let bestLr = 1;
  let bestMem = Infinity;
  for (let lr = 1; lr <= Lsub; lr += 1) {
    const m = memFor(lr);
    if (m < bestMem) {
      bestMem = m;
      bestLr = lr;
    }
  }

  return {
    hcSingleMaxGain: Number(maxSingleHC.toFixed(4)),
    hcCompositeRowGain: Number(amaxRowGain(compHC).toFixed(2)),
    hcCompositeColGain: Number(amaxColGain(compHC).toFixed(2)),
    hcCompositeSpecNorm: Number(spectralNorm(compHC).toFixed(2)),
    hcOutputMean: Number(mean(yHC).toFixed(2)),
    mhcSingleMaxSpecNorm: Number(maxSingleMHC.toFixed(6)),
    mhcCompositeRowGain: Number(amaxRowGain(compMHC).toFixed(6)),
    mhcCompositeColGain: Number(amaxColGain(compMHC).toFixed(6)),
    mhcCompositeSpecNorm: Number(spectralNorm(compMHC).toFixed(6)),
    mhcOutputMean: Number(mean(yMHC).toFixed(6)),
    mhcShort2IterColGain: Number(amaxColGain(compMHCShort).toFixed(4)),
    optimalLrApprox: Number(lrExact.toFixed(2)),
    optimalLrInt: bestLr,
    optimalMemElementsPerC: bestMem,
    unfusedPostResReadOverFused: Number(((3 * n + 1) / (n + 1)).toFixed(2)),
  };
})();

// 2) Engram: Tokenizer compression, K=8 prime multi-head mul-XOR hash, RMSNorm gating & PCIe prefetch budget
const engramPrimes = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049];
const engramMultipliers = [
  [2654435761, 2246822519, 3266489917],
  [1597334677, 3812015801, 2891336453],
  [2971215073, 1103515245, 2140135717],
  [3121712351, 1664525123, 2794702731],
  [1836311903, 2531011457, 3541289113],
  [2178309121, 1414213567, 3141592653],
  [2718281829, 1618033989, 2345678917],
  [3321928095, 1987654321, 2654435789],
];

function hashNgram(ids, headIdx) {
  let mix = 0;
  for (let i = 0; i < ids.length; i += 1) {
    mix = (mix ^ Math.imul(ids[i] + 1, engramMultipliers[headIdx][i])) >>> 0;
  }
  return mix % engramPrimes[headIdx];
}

function multiHeadLookup(ids) {
  return engramPrimes.map((_, k) => hashNgram(ids, k));
}

const engramDemo = (() => {
  const canonicalize = s => s.normalize('NFKC').trim().toLowerCase();
  const variants = ['Apple', ' apple', 'Ａｐｐｌｅ', 'APPLE'];
  const allCollapsed = new Set(variants.map(canonicalize)).size === 1;

  // Locate a genuine Head-0 collision against bigram [42, 137] and check separation across the other 7 heads
  const targetBigram = [42, 137];
  const targetIdx = multiHeadLookup(targetBigram);
  let collidingBigram = null;
  for (let b = 1; b < 50000; b += 1) {
    if (b === targetBigram[1]) continue;
    if (hashNgram([42, b], 0) === targetIdx[0]) {
      collidingBigram = [42, b];
      break;
    }
  }
  const collidingIdx = multiHeadLookup(collidingBigram);
  const distinctHeadsOnCollision = targetIdx.filter((v, k) => v !== collidingIdx[k]).length;

  // Context-aware RMSNorm gating (Engram Eq. 4)
  function rmsNorm(v) {
    const rms = Math.sqrt(v.reduce((a, x) => a + x * x, 0) / v.length + 1e-8);
    return v.map(x => x / rms);
  }
  function contextGate(h, k) {
    const hn = rmsNorm(h);
    const kn = rmsNorm(k);
    const dot = hn.reduce((acc, val, i) => acc + val * kn[i], 0);
    return 1 / (1 + Math.exp(-dot / Math.sqrt(h.length)));
  }
  const kMem = [1.4, -0.8, 1.1, -1.3, 0.9, -0.6, 1.2, -1.0];
  const hAligned = [1.2, -0.9, 1.0, -1.1, 0.8, -0.7, 1.3, -0.8];
  const hConflict = [-1.1, 0.9, -1.2, 1.0, -0.8, 0.7, -1.1, 0.9];

  // Host-DRAM PCIe Gen4 x16 (24 GB/s effective) prefetch overlap budget for d_mem = 1280, BF16 (2560 B/token)
  const bytesPerToken = 1280 * 2;
  const pcieGBs = 24;
  function prefetchBudget(batchTokens, precedingLayers, msPerLayer) {
    const transferBytes = batchTokens * bytesPerToken;
    const transferMs = transferBytes / (pcieGBs * 1e6);
    const computeWindowMs = precedingLayers * msPerLayer;
    return {
      batchTokens,
      transferKB: Number((transferBytes / 1024).toFixed(1)),
      transferMs: Number(transferMs.toFixed(4)),
      computeWindowMs: Number(computeWindowMs.toFixed(3)),
      overlapRatio: Number((transferMs / computeWindowMs).toFixed(4)),
      hidden: transferMs < computeWindowMs,
    };
  }

  return {
    allCollapsed,
    targetBigram,
    collidingBigram,
    head0Collides: targetIdx[0] === collidingIdx[0],
    distinctHeadsOnCollision,
    gateAligned: Number(contextGate(hAligned, kMem).toFixed(4)),
    gateConflict: Number(contextGate(hConflict, kMem).toFixed(4)),
    decodeL2Prefetch: prefetchBudget(64, 1, 0.35),
    prefillL2Prefetch: prefetchBudget(4096, 1, 1.2),
    prefillL15Prefetch: prefetchBudget(4096, 13, 1.2),
  };
})();
```

拆看这组纯 CPU 算例的精确数值输出，两篇论文的核心机制一览无余：

1. **无约束 HC 的指数级失控 vs mHC 的双随机守恒**：单层最大增益看似温和（仅 **`1.3599`**）的无约束 HC，经 30 层连乘后前向行增益飙升至 **`2739.9`**、反向列增益达 **`2809.41`**、复合谱范数达 **`2605.03`**，跨流特征均值从 `1.0` 失真爆炸至 **`2611.89`**；反观经 `20` 步 Sinkhorn–Knopp 投影的 mHC，30 层复合前向行增益精确保持 **`1.000000`**，反向列增益为 **`1.001337`**，复合谱范数为 **`1.000001`**，跨流输出均值严格守恒在 **`1.000312`**！若把 Sinkhorn 步数刻意砍到仅 2 步，反向复合列增益立刻漂移至 **`1.3896`**，精准复现了 mHC §5.4 讨论的有限迭代非对称残差效应。
2. **mHC 重算与融合账本**：在 30 个 Transformer 块（$$L_{\mathrm{sub}} = 60$$ 个子层，$$n = 4$$）下，公式 $$L_r^* \approx \sqrt{nL/(n+2)}$$ 给出 **`6.32`**，离散最小化恰好落在 **`L_r* = 6`**（总缓冲仅 `76C` 元素，相比全存 `240C` 直省 68%）；融合 $$\mathcal{F}_{\mathrm{post,res}}$$ 将单次读取量压缩了 **`2.6×`**（`13C → 5C`）。
3. **Engram 多头抗冲突、上下文门控与 PCIe 预取包络**：
   - `['Apple', ' apple', 'Ａｐｐｌｅ', 'APPLE']` 全部坍缩至唯一规范词元；
   - 两个不同 2-gram `[42, 137]` 与 `[42, 1248]` 虽然在 Head 0（`mod 1009`）上真实发生哈希碰撞，却在其余 **7/7 个头** 上全部映射到不同槽位；
   - RMSNorm 门控将匹配上下文的权重打开到 **`0.9431`**，而把冲突/碰撞噪声压制到 **`0.0574`**；
   - 按 `d_mem = 1280`（BF16 每 Token `2,560 B`）与 PCIe Gen4 x16（`24 GB/s` 有效带宽）估算：Decode 批次 `64` Token 仅需传输 `160.0 KB`（**`0.0068 ms`**），相对 Layer 2 前置 1 层的 `0.35 ms` 计算窗口只占 **`1.95%`**；即便 Prefill `4,096` Token 需传 `10,240.0 KB`（**`0.4369 ms`**），在第 2 层前置 1 层窗口（`1.20 ms`）内占比仅 **`36.41%`**，到第 15 层前置 13 层窗口（`15.60 ms`）更降至 **`2.80%`**——全部可被异步完全掩盖。

## 六、必须看清的工程边界与选型判断

在考虑将 mHC 或 Engram 引入自研大模型训练与推理栈之前，有三条来自一手论文的现实边界不可回避：

1. **mHC 的 6.7% 开销强绑定于算子融合与流水线调度**：6.7% 是在 TileLang 混合精度融合、选择性块重算与 DualPipe 高优先级流调度三位一体下的大集群实测数字。若直接在标准未融合 PyTorch 训练循环里套 4 路残差与 20 步 Sinkhorn–Knopp，仅 Table 2 所示的十倍级逐 Token 残差 I/O 就足以让步时大幅膨胀——**没有底层 Kernel 与调度协同，切勿盲目加宽残差流**。
2. **Engram 查表与词表强耦合，且超大容量仍需足够 Token 充分喂饱**：Engram 的 $$N$$-gram 哈希索引直接绑定在特定分词器的压缩词表投影 $$\mathcal{P}: V \to V'$$ 上，切换分词器意味着静态记忆表无法直接复用；同时 Table 1 显示，在 262B Token 预算下，将记忆表从 `5.7B`（Engram-27B）猛增至 `18.5B`（Engram-40B）虽持续压低验证 Loss（`1.622 → 1.610`），但在部分代码任务上（HumanEval `38.4` vs `40.8`）反出现欠训练迹象——海量静态记忆槽位依然需要与之匹配的语料覆盖度。
3. **插入层位是算法收益与系统预取窗口的硬约束交点**：Engram §6.2 证实单点注入放在极浅层（如 Layer 2）建模收益最高，但系统上前置层越少、可用来掩盖 Host DRAM PCIe 传输的计算时间窗口就越窄（正如上面算例对比 Layer 2 的 `36.4%` 与 Layer 15 的 `2.8%`）。多点早/中层搭配（如 Layer 2 + Layer 15）加 Zipf 热数据 HBM 缓存，才是兼顾质量与延迟的务实落点。

## 七、小结

把 mHC 与 Engram 放在一起回看，DeepSeek 实际上在 **残差拓扑** 与 **记忆稀疏性** 两条正交轴上同时重构了 Transformer 底层范式：

- **mHC（宽残差拓扑轴）**：用 Birkhoff 双随机矩阵流形与 20 步 Sinkhorn–Knopp 投影恢复宽残差流的恒等守恒与组合封闭性，把 27B 复合增益峰值从 ~3,000 压回 ~1.6，并以 TileLang + DualPipe 把 $$n = 4$$ 的额外时间开销压在 **6.7%**；
- **Engram（条件记忆稀疏轴）**：把静态局部知识从动态 MoE 计算中剥离到 $$O(1)$$ 多头哈希查表，按 **75%–80% MoE + 20%–25% Engram** 的 U 型定律分配稀疏参数，释放早期层有效深度与长上下文注意力容量，并靠确定性寻址把 **100B 记忆表卸载至 CPU DRAM 而吞吐开销不足 3%**。

两条轴在 `mHC (M = 4)` 骨架上通过“共享稀疏表 + 独立分支键投影 + 单次融合 FP8 GEMM”无缝咬合，为未来突破 HBM 显存墙与深层推理瓶颈提供了极具启发性的系统–算法协同范式。

## 参考资料

1. Zhenda Xie, Yixuan Wei, Huanqi Cao, Chenggang Zhao, Chengqi Deng, Jiashi Li, Damai Dai, Huazuo Gao, Jiang Chang, Kuai Yu, Liang Zhao, Shangyan Zhou, Zhean Xu, Zhengyan Zhang, Wangding Zeng, Shengding Hu, Yuqing Wang, Jingyang Yuan, Lean Wang, Wenfeng Liang (DeepSeek-AI). *mHC: Manifold-Constrained Hyper-Connections* (`arXiv:2512.24880v2`, Dec 2025 / Jan 2026). <https://arxiv.org/abs/2512.24880>
2. Xin Cheng, Rui Tian, Wangding Zeng, Damai Dai, Qinyu Chen, Bingxuan Wang, Zhenda Xie, Kezhao Huang, Xingkai Yu, Chengqi Deng, Shangyan Zhou, Chenggang Zhao, Zhewen Hao, Yukun Li, Han Zhang, Zhengyan Zhang, Yixuan Wei, M.Y Xu, Huishuai Zhang, Dongyan Zhao, Wenfeng Liang (Peking University & DeepSeek-AI). *Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models* (`arXiv:2601.07372v2`, Jan 2026 / Jul 2026). <https://arxiv.org/abs/2601.07372>；官方开源仓库：<https://github.com/deepseek-ai/Engram>
3. Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou. *Hyper-Connections* (`arXiv:2409.19606`, Sep 2024 / ICLR 2025). <https://arxiv.org/abs/2409.19606>
4. Richard Sinkhorn, Paul Knopp. *Concerning Nonnegative Matrices and Doubly Stochastic Matrices*. Pacific Journal of Mathematics, 21(2):343–348, 1967.
