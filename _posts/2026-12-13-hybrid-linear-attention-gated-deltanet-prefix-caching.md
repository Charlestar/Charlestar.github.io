---
layout: post
title: "混合线性注意力与前缀缓存：Gated DeltaNet 为什么让 RadixAttention 失效"
subtitle: "从原地覆写的循环状态到稀疏锚点与 SuffixReplay，拆解 Hybrid LLM 的推理状态管理"
date: 2026-12-13
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: attention-long-context
series_order: 85
technology_year: 2026
tags: [注意力机制, KV Cache, SGLang]
---

在前面的 [Mamba-2 与 SSD]({% post_url 2026-06-08-mamba2-ssd-state-chunk-matrix %}) 中，我们推导了线性循环状态怎样通过分块矩阵乘在 GPU 上高效训练；在 [NSA 与 MoBA]({% post_url 2026-08-12-native-sparse-attention-nsa-moba %}) 中，我们看到原生稀疏注意力虽把每步读写的 KV 算力压低了一个数量级，但完整历史 KV Cache 仍需常驻显存或分级存储池以供随时召回。于是从 2025 年下半年到 2026 年，大模型架构界掀起了一股更激进的浪潮——**3:1 混合线性注意力（Hybrid Linear Attention）成为主流范式**：

- **Qwen3-Next（2025 年 9 月）** 与 **Qwen3.5 系列（2026 年 2 月）** 将 75% 的解码器层替换为 **Gated DeltaNet（GDN）**、仅保留 25% 的层作为带输出门控的 Full Attention（例如 `Qwen3-Next-80B-A3B` 的 48 层为 `36 GDN + 12 FA`，`Qwen3.5-397B-A17B` 的 60 层为 `45 GDN + 15 FA`）；
- **Kimi Linear（[`arXiv:2510.26692v1`](https://arxiv.org/abs/2510.26692)，2025 年 10 月）** 同样采用 **3:1 混合比例**（3 层带通道级细粒度遗忘门的 Kimi Delta Attention + 1 层 NoPE MLA），在 48B 总参 / 3B 激活规模下将 KV Cache 占用最高压缩 **75%**，并在 1M 上下文将解码 TPOT 加速达 **`6.3×`**（`1.84 ms` vs `11.48 ms`），同时在 MMLU-Pro（`51.0` vs `47.2`）与 RULER@128K（`84.3` vs `81.3`）上反超纯 MLA。

模型架构师欢呼雀跃，可把这些 Hybrid 模型接进线上推理引擎（如 SGLang、vLLM）服务多轮对话、RAG 和工具调用 Agent 时，推理系统工程师迎面撞上了一记闷棍——**原本在纯 Transformer 上无往不利的 [RadixAttention]({% post_url 2026-03-24-SGLang与RadixAttention详解 %}) 前缀缓存突然“失灵”了！**

准确地说，并不是前缀匹配树坏了，而是**线性注意力层的状态本质上与 Token 级前缀切片水火不容**：Full Attention 的 KV Cache 是逐 Token 独立编址的“增量日志”，想在任意页边界 $$j$$ 分叉，直接切片复用前 $$j$$ 个 KV 页即可；而 Gated DeltaNet 的循环状态 $$\mathbf{S}_t$$ 是一块固定大小的“原地覆写白板”，一旦推演到位置 $$n$$，第 $$j < n$$ 步的历史状态就已经在衰减与擦写中灰飞烟灭，既不能代数回滚，又因为单份快照高达数十 MiB（约单 Token KV 的 **1,500×**）而根本存不起密集检查点！

本文沿着 **Gated DeltaNet 的数学机理与 Chunkwise WY/UT 并行推导 → 为什么原地循环状态摧毁 RadixAttention 连续性并引爆检查点困境 → SuffixReplay（[`arXiv:2609.33477v1`](https://arxiv.org/abs/2609.33477)，2026 年 9 月）的“遗忘远距历史”洞见、两级稀疏锚点与 SGLang 流水线协同设计 → CPU 算例验证与工程边界**，系统拆解 Hybrid LLM 时代的推理状态管理难题。

## 一、Gated DeltaNet：为什么 3:1 混合架构能同时拿捏效率与召回

在剖析缓存失效之前，先看清楚 Gated DeltaNet（Songlin Yang、Jan Kautz、Ali Hatamizadeh，[`arXiv:2412.06464v3`](https://arxiv.org/abs/2412.06464)，ICLR 2025）到底在循环状态里做了什么数学运算。

### 1. Mamba-2 与 DeltaNet 的互补短板

标准线性注意力把历史键值外积累加到固定尺寸的关联记忆矩阵 $$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$$ 中（单头无衰减形式 $$\mathbf{S}_t = \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top,\; \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t$$）。因为矩阵容量受限于头维 $$d_k$$，一旦序列长度超过正交键的容量上限，必然发生“记忆碰撞（Memory Collision）”。此前两条改进路线各有偏科：

- **Mamba-2 的标量门控衰减**：$$\mathbf{S}_t = \alpha_t \mathbf{S}_{t-1} + \mathbf{v}_t \mathbf{k}_t^\top$$（$$\alpha_t \in (0, 1)$$）。它在上下文切换时能靠调小 $$\alpha_t$$ 一键清空旧记忆，但代价是**无差别全局遗忘**——想忘掉一条过期信息时，所有仍需保留的记忆都被迫同比例打折；
- **DeltaNet 的精准擦写（Delta Rule）**：把记忆矩阵视为在线回归的快权重（Fast Weight），对目标 $$\mathcal{L}(\mathbf{S}) = \frac{1}{2}\lVert \mathbf{S}\mathbf{k}_t - \mathbf{v}_t \rVert_2^2$$ 执行一步步长为 $$\beta_t \in (0, 1)$$ 的在线随机梯度下降（SGD），先沿键方向 $$\mathbf{k}_t$$ 抹除旧值 $$\mathbf{v}_t^{\mathrm{old}} = \mathbf{S}_{t-1}\mathbf{k}_t$$，再写入新值：

$$
\mathbf{S}_t = \mathbf{S}_{t-1} - \beta_t\bigl(\mathbf{S}_{t-1}\mathbf{k}_t - \mathbf{v}_t\bigr)\mathbf{k}_t^\top = \mathbf{S}_{t-1}\bigl(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top
$$

DeltaNet 在合成检索基准上极其精准，但每次更新只动一个秩-1（Rank-1）方向 $$\mathbf{k}_t$$，面对真实长文档的频繁话题切换时**缺乏快速清盘能力**，导致记忆堆积饱和。

### 2. Gated Delta Rule：把自适应权重衰减写进广义 Householder 转移

Gated DeltaNet 用一行极其凝练的公式（[§3.1 Eq. 10](https://arxiv.org/abs/2412.06464)）统一了两者——在在线 SGD 的 Delta 更新里引入数据依赖的衰减门 $$\alpha_t \in (0, 1)$$（等价于测试时 SGD 的自适应 Weight Decay）：

$$
\mathbf{S}_t = \mathbf{S}_{t-1}\Bigl(\alpha_t\bigl(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top\bigr)\Bigr) + \beta_t \mathbf{v}_t \mathbf{k}_t^\top, \qquad \mathbf{o}_t = \mathbf{S}_t \mathbf{q}_t
$$

这条公式兼具两种极端控制模式：当 $$\alpha_t \to 0$$ 时，瞬间完成整盘记忆清理；当 $$\alpha_t \to 1$$ 时，无缝退化为纯 Delta Rule，只针对 $$\mathbf{k}_t$$ 方向做精准外科手术式覆写而不伤及其余正交记忆。实际模块中还会对 $$\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t$$ 施加短深度卷积（ShortConv，窗口常为 4）与 SiLU，并对 $$\mathbf{q}_t, \mathbf{k}_t$$ 做 $$L_2$$ 归一化（$$\lVert \mathbf{k}_t \rVert_2 = 1$$）以保住广义 Householder 矩阵 $$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$$ 的特征值稳定性。

（注：后来 Kimi Linear 中的 **Kimi Delta Attention（KDA）** 进一步把标量衰减 $$\alpha_t$$ 细化为按通道独立的对角矩阵 $$\operatorname{Diag}(\boldsymbol{\alpha}_t)$$，并采用转置记法 $$\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$$；本文下文统一遵循 Gated DeltaNet 原始记法 $$\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$$。）

### 3. Chunkwise WY / UT 并行算法与 3:1 混合红利

如何让带秩-1 转移矩阵的递推在训练与 Prefill 阶段跑满 Tensor Core？Gated DeltaNet [§3.3](https://arxiv.org/abs/2412.06464) 扩展了数值线性代数中的 **WY 表示与 UT 变换**：将序列切分为长度为 $$C$$ 的块，令块内累积衰减为 $$\gamma_{[t]}^r = \prod_{i=1}^{r} \alpha_{[t]}^i$$、衰减掩码为 $$(\Gamma_{[t]})_{ij} = \gamma_{[t]}^i / \gamma_{[t]}^j$$（$$i \ge j$$），只需解一个小尺寸 $$C \times C$$ 下三角矩阵求逆即可构造辅助块矩阵 $$\mathbf{W}_{[t]} \in \mathbb{R}^{C \times d_k}$$ 与 $$\widetilde{\mathbf{U}}_{[t]} \in \mathbb{R}^{C \times d_v}$$：

$$
\mathbf{T}_{[t]}^{\mathrm{w}} = \Bigl[\mathbf{I} + \mathrm{strictLower}\bigl(\mathrm{diag}(\boldsymbol{\beta}_{[t]})\mathbf{K}_{[t]}\mathbf{K}_{[t]}^\top\bigr)\Bigr]^{-1}\mathrm{diag}(\boldsymbol{\beta}_{[t]}), \qquad \mathbf{W}_{[t]} = \mathbf{T}_{[t]}^{\mathrm{w}}\mathbf{K}_{[t]}
$$

$$
\widetilde{\mathbf{U}}_{[t]} = \Bigl[\mathbf{I} + \mathrm{strictLower}\bigl(\mathrm{diag}(\boldsymbol{\beta}_{[t]})(\Gamma_{[t]} \odot \mathbf{K}_{[t]}\mathbf{K}_{[t]}^\top)\bigr)\Bigr]^{-1}\mathrm{diag}(\boldsymbol{\beta}_{[t]})\mathbf{V}_{[t]}
$$

随后整个块的状态转移与输出就化归为标准高算术强度矩阵乘：

$$
\mathbf{S}_{[t+1]} = \gamma_{[t]}^{C}\,\mathbf{S}_{[t]} + \Bigl(\widetilde{\mathbf{U}}_{[t]} - \overleftarrow{\mathbf{W}}_{[t]}\,\mathbf{S}_{[t]}^\top\Bigr)^\top \overrightarrow{\mathbf{K}}_{[t]}, \qquad
\mathbf{O}_{[t]} = \overleftarrow{\mathbf{Q}}_{[t]}\,\mathbf{S}_{[t]}^\top + \bigl(\mathbf{Q}_{[t]}\mathbf{K}_{[t]}^\top \odot \Gamma_{[t]}\bigr)\Bigl(\widetilde{\mathbf{U}}_{[t]} - \overleftarrow{\mathbf{W}}_{[t]}\,\mathbf{S}_{[t]}^\top\Bigr)
$$

其中左箭头表示向块首衰减（$$\overleftarrow{\mathbf{q}}_{[t]}^r = \gamma_{[t]}^r \mathbf{q}_{[t]}^r,\; \overleftarrow{\mathbf{w}}_{[t]}^r = \gamma_{[t]}^r \mathbf{w}_{[t]}^r$$），右箭头表示向块尾衰减（$$\overrightarrow{\mathbf{k}}_{[t]}^r = (\gamma_{[t]}^C / \gamma_{[t]}^r)\mathbf{k}_{[t]}^r$$；注：论文 §3.3 输出式将 $$\Gamma_{[t]}$$ 简记为下三角掩码 $$\mathbf{M}$$，但精确展开块内第 $$r$$ 步贡献 $$\sum_{i=1}^r (\gamma_{[t]}^r/\gamma_{[t]}^i)(\mathbf{q}_{[t]}^r{}^\top \mathbf{k}_{[t]}^i)(\tilde{\mathbf{u}}_{[t]}^i - \gamma_{[t]}^i \mathbf{S}_{[t]}\mathbf{w}_{[t]}^i)$$ 时，块内因子恰好携带相对衰减比 $$\gamma_{[t]}^r / \gamma_{[t]}^i = (\Gamma_{[t]})_{ri}$$——这一点我们将在后文的 CPU 精确核验脚本中直接证明误差低于 `1e-12`！）。

在 1.3B / 100B tokens 公平评测中，Gated DeltaNet 在 S-NIAH-2@4K 取得 **`92.2%`**（Mamba-2 `56.2%`、DeltaNet `18.6%`），在 LongBench 14 项任务均分达 **`16.6`**（Mamba-2 `13.5`、DeltaNet `13.6`），而混入注意力层的混合版本 `Gated DeltaNet-H1/H2` 进一步跃升至 **`17.8 / 18.4`**。随后 Qwen3-Next、Qwen3.5 与 Kimi Linear 将其固化为工业界通用的 **3:1 混合堆叠**——既把 75% 层的 KV Cache 压缩成恒定状态，又用每隔 3 层插 1 层的 Full Attention 兜底精确全局检索。

## 二、为什么 Gated DeltaNet 会让 RadixAttention 失效

问题来了：在 [PagedAttention]({% post_url 2026-02-15-PagedAttention与vLLM内存管理 %}) 与 [SGLang RadixAttention]({% post_url 2026-03-24-SGLang与RadixAttention详解 %}) 里，所有基础设施都建立在一个极少被明言、却至关重要的隐含假设之上——**前缀状态是逐 Token 可加、可独立寻址的（Continuous Prefix Caching）**。

### 1. 代数不可逆：原地覆写的状态无法回滚到历史分支点

把任意线性注意力层的状态更新写成统一算子形式（SuffixReplay [`arXiv:2609.33477v1`](https://arxiv.org/abs/2609.33477) §2.1 Eq. 4–5）：

$$
\mathbf{S}_t = \mathcal{A}_t(\mathbf{S}_{t-1}) + \mathbf{B}_t, \qquad \mathbf{S}_0 = \mathbf{0}
$$

展开到第 $$n$$ 步：

$$
\mathbf{S}_n = f(h_1, \dots, h_n) = \sum_{i=1}^{n} \Phi_{n, i}(\mathbf{B}_i), \qquad \Phi_{n, i} = \mathcal{A}_n \circ \cdots \circ \mathcal{A}_{i+1}
$$

设请求 A 刚跑完一段长度为 $$n = 16000$$ 的上下文，随后请求 B 携带相同的前 $$j = 7500$$ 个 Token（例如 Agent 在第 7500 Token 的工具返回处产生新分支、或用户在对话中间点击重试编辑）。

- 在 **Full Attention 层**：前 $$j = 7500$$ 个 Token 的 $$K_{1:j}, V_{1:j}$$ 原封不动躺在对应页里，Radix Tree 顺着边走到深度 $$j$$，直接截断复用即可；
- 在 **Gated DeltaNet 层**：显存里此刻只保留了不断原地覆写（In-place Update）得到的终态 $$\mathbf{S}_{16000}$$（以及短卷积缓存）。我们能不能从 $$\mathbf{S}_n$$ 倒推出 $$\mathbf{S}_j$$？**数学上完全行不通！**
  - 一方面，对已做 $$L_2$$ 归一化的键向量 $$\lVert \mathbf{k}_t \rVert_2 = 1$$，转移矩阵 $$\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top$$ 的行列式恰好为 $$\det(\mathbf{I} - \beta_t \mathbf{k}_t \mathbf{k}_t^\top) = 1 - \beta_t$$：当写入强度 $$\beta_t = 1$$ 时，该矩阵**严格奇异（特征值为 0）**，旧状态沿 $$\mathbf{k}_t$$ 方向的分量被彻底清零，多个截然不同的历史状态 $$\mathbf{S}_{t-1}^{(1)} \neq \mathbf{S}_{t-1}^{(2)}$$ 会坍缩成同一个 $$\mathbf{S}_t$$，根本不存在逆映射；
  - 另一方面，即便 $$\beta_t < 1$$，反向乘以 $$\alpha_t^{-1} > 1$$ 也会在成百上千步内把 BF16/FP32 舍入误差指数级放大到彻底发散。

### 2. 现有系统的权宜之计：检查点网格的“存储–粒度”死结

为了强行把 Hybrid 模型塞进前缀缓存，SGLang 原生混合缓存与 Marconi（2025）等系统采取的办法是**物化循环状态检查点（State Checkpointing）**：在预填充过程中每隔固定间隔（例如 SGLang 默认每 `8192` Token 的 Chunked Prefill 边界、请求末尾按 `256` Token 向下对齐、以及首次分支点）把所有线性层的循环状态与卷积状态完整拷贝存成一份快照。

然而，这种离散检查点立刻撞上一堵冷酷的显存算术墙（SuffixReplay [§1 & §3.1](https://arxiv.org/abs/2609.33477)）：

- 以 **`Qwen3.5-4B`** 为例：1 个 Token 的 Full Attention KV Cache 仅占约 **`32 KiB`**，但 **1 份完整的线性注意力状态检查点高达约 `49 MiB`**——单次快照体积是单 Token KV 的 **`~1,500×`**（精确 `49 × 1024 / 32 = 1,568×`）！
- 如果你为了追上 RadixAttention 的 64-Token 页级连续复用，把检查点间隔加密到每 64 Token 存 1 份，仅检查点就会吃掉 `49 MiB / 64 = 784 KiB/token`，瞬间把 Hybrid 架构辛苦省下的显存红利败光还倒贴二十多倍；
- 如果你为了控制显存开销，被迫保持 SGLang 默认的 `8192`-Token 稀疏检查点网格（均摊 `49 MiB / 8192 ≈ 6.1 KiB/token`），前缀复用就从**连续退化为粗糙离散**：只要分支点 $$j$$ 落在两个网格之间（比如 $$j = 7500$$），哪怕 Full Attention 层的 KV 页 100% 命中，线性层也因为没有 $$j$$ 处的快照，只能退回上一个检查点（`0`），把 `7500` 个 Token 的全模型 Prefill 白白重算一遍！平均而言，随机分支请求每次都会浪费半个网格间距（`4096` Token）的已缓存前缀；
- 更棘手的是**显存槽池锁死（Slot Pool Exhaustion）**：SGLang 把跟踪的线性状态检查点放在 GPU 上固定大小的 HBM 槽池里，即便开启了 128 GB Host DRAM 卸载 KV 页，检查点槽位依然卡死在 HBM 中，高并发下迅速触发准入阻塞与吞吐饱和。

## 三、SuffixReplay：让线性状态“遗忘遥远过去”，恢复页级连续复用

面对这个看似无解的三角矛盾（复用粒度 vs 检查点显存 vs 重算延迟），来自中国电信人工智能研究院（TeleAI）、上海交大与清华的 Yirui Liu、Ruoling Qi 等人在 **[SuffixReplay（`arXiv:2609.33477v1`，2026 年 9 月）](https://arxiv.org/abs/2609.33477)** 中抛出了一个拍案叫绝的逆向洞察——直接写进了论文主标题：**Just Let Linear States Forget the Distant Past（干脆让线性状态忘掉遥远的过去）**。

![混合线性注意力前缀缓存：RadixAttention 失效与 SuffixReplay 稀疏锚点架构](/assets/images/diagrams/hybrid-deltanet-suffix-replay.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：上方左右对比纯 Full Attention 的连续 KV 页切片（RadixAttention 在任意分支点 $$j$$ 零浪费复用）与 Hybrid Gated DeltaNet 线性层原地覆写导致 $$S_n \nRightarrow S_j$$ 不可回滚、被迫依赖 `8192`-Token 稀疏检查点网格的困境；下方展示 SuffixReplay 的三大协同组件——层间 3:1 组入口锚点与页尾稠密采样（$$\rho = 1/16$$，将 `Qwen3.5-4B` 额外存储压至 `2.2 KiB/tok`，仅为 SGLang@8192 的 `0.36×`）、与 Radix Tree 同生命周期但物理放置解耦的 Host Anchor Sidecar，以及借衰减门遗忘远距历史的有界后缀重放与逐组流水交接。

### 1. 核心算法洞见：用有界后缀重放替代全量状态快照

虽然 $$\mathbf{S}_n$$ 无法回滚到 $$\mathbf{S}_j$$，但 $$\mathbf{S}_j = f(h_1, \dots, h_j)$$ 是层输入隐藏态的确定性函数；更重要的是，像 Gated DeltaNet 这类现代线性注意力自带数据依赖遗忘门 $$\alpha_t \in (0, 1)$$ 与擦除项，展开式 $$\mathbf{S}_j = \sum_{i=1}^j \Phi_{j, i}(\mathbf{B}_i)$$ 中**距离 $$j$$ 越遥远的输入 $$h_i$$，其传播算子 $$\Phi_{j, i}$$ 的范数衰减得越快**！

因此，根本不需要在每个边界 $$j$$ 存储庞大的状态快照，也不需要从第 1 个 Token 重放到 $$j$$（$$O(j)$$ 计算）；只需缓存轻量的层输入隐藏态作为**锚点（Anchor）**，在命中边界 $$j$$ 时从零状态起步，**仅重放紧邻 $$j$$ 之前的有界近尾片段（长度 $$k$$）**即可高精度逼近真实状态（[§1 Eq. 2](https://arxiv.org/abs/2609.33477)）：

$$
\mathbf{S}_j \approx \mathbf{S}'_j = f\bigl(h_{j-k+1}, \dots, h_j\bigr)
$$

不过，魔鬼全在账本里：如果天真地把**每一层线性层、每一个 Token** 的输入隐藏态都存下来（Naive Replay），表 1 的账单会吓你一跳——`OLMo-7B` 要 `180 KiB/tok`、`Qwen3.5-4B` 要 `120 KiB/tok`、`Qwen3.6-27B-FP8` 要 `480 KiB/tok`，反而是 SGLang@8192 检查点均摊存储的 **`19.5–27.6×`**！

SuffixReplay 用三板斧把额外存储硬生生砍到了 SGLang@8192 的 **一半以下**（[§4](https://arxiv.org/abs/2609.33477)）：

1. **层间稀疏锚点（Layer-wise Sparse Anchors，§4.1）**：利用 3:1 混合模型天然被 Full Attention 切成若干“连续线性层组”的结构，**每组只在入口层存 1 份输入隐藏态**（首组输入即为 Token Embedding 无需额外存；因此 `OLMo-7B` 与 `Qwen3.5-4B` 仅需锚定 $$A = 7$$ 层，`Qwen3.6-27B-FP8` 仅需锚定 $$A = 15$$ 层）。重放时各线性组彼此独立、**完全跳过二次方 Full Attention 层**，既把层维存储从 $$O(L_{\mathrm{lin}})$$ 压缩约 3–4 倍，又把近似误差牢牢锁死在每个小组内部，不会跨全模型深度雪崩放大。
2. **词间页尾稠密锚点（Token-wise Dense Sparse Anchors，§4.2）**：既然前缀缓存引擎本来就只在 KV 页边界（$$p = 64$$ Token）暴露命中点，就没必要逐 Token 存锚点。SuffixReplay 取锚点密度 $$\rho = 1/16$$，每 64-Token 页只留 $$p\rho = 4$$ 个锚点。对比“均匀每隔 16 Token 采 1 个”与“**页尾稠密采样（保留每页最后 4 个连续 Token）**”，作者发现相同存储下页尾稠密布局重建质量更稳——因为这 4 个连续锚点紧贴最常触发的页边界，保住了短卷积（ShortConv）和最近步的精确局部连贯性！每 Token 额外存储（BF16，2 字节）由此落入极简公式（[Table 2](https://arxiv.org/abs/2609.33477)）：

   $$
   B_{\mathrm{anchor}} = A \cdot d \cdot 2\rho \quad (\text{bytes/token})
   $$

   按此算账，三个代表模型的额外存储全部**大幅低于 SGLang 默认 8192-Token 检查点**：

   | 模型 | 锚定入口层数 $$A$$ | SGLang@8192（KiB/tok） | Naive 逐层逐词（KiB/tok） | SuffixReplay $$\rho=1/16$$（KiB/tok） | 相对 SGLang@8192 |
   | --- | ---: | ---: | ---: | ---: | ---: |
   | `OLMo-Hybrid-7B` | `7` | `6.5` | `180`（`27.6×`） | **`3.3`** | **`0.50×`** |
   | `Qwen3.5-4B` | `7` | `6.1` | `120`（`19.5×`） | **`2.2`** | **`0.36×`** |
   | `Qwen3.6-27B-FP8` | `15` | `18.4` | `480`（`26.2×`） | **`9.4`** | **`0.51×`** |

3. **有界重放预算（Bounded Replay Budget，§4.3）**：以保留锚点数计量，命中长度 $$n$$ 时的重放预算定为 $$k = \min(0.05\,n,\, k_{\max})$$。校准实验（Table 3）给出了一个令人惊喜的架构差异：`Qwen3.5-4B` 与 `Qwen3.6-27B-FP8` 仅需 **`k = 128`** 个锚点，就能在 LongBench QA 和 RULER 上分别保住 **`100% / 99.7%`** 与 **`99.1% / 100%`** 的完整 Prefill 质量（哪怕压到 `k = 16` 仍有 `94.2%–99.4%`）；而 `OLMo-Hybrid-7B` 的线性衰减偏慢，需要 `k = 512` 才达到 **`95.9%` QA / `91.4%` RULER**。线上服务中，作者为 Qwen3.5-4B / 27B 分别采用保守上限 `k_max = 512 / 256`。

### 2. SGLang 系统协同设计：如何把重放隐藏进服务流水线

仅有算法还远远不够——如果每次 Decode 都要向 CPU 同步写锚点、每次缓存命中都在主前向流上串行等重放，延迟收益很快就会被系统开销吃光。SuffixReplay 在 SGLang（v0.5.18，约 1.2K 行增量代码，不改任何底层 Attention/GDN Kernel）里构建了四项教科书级的系统工程设计（[§5–§6](https://arxiv.org/abs/2609.33477)）：

1. **逻辑绑定、物理隔离的 Anchor Sidecar（§5.1）**：每个锚点块挂在 Radix Tree 的同一个 KV 页节点上，共享准入与 LRU 淘汰决策；但物理池与 KV 页彻底解耦——KV 页在续写期反复读取需常驻 HBM，而锚点只在命中瞬间读一次，完全可以异步落到 **Host Pinned DRAM**（在 `Qwen3.5-4B` 上，一个满 64-Token 页的锚点块仅 **`~140 KB`**），彻底废除 SGLang 原生卡死并发的 HBM 固定检查点槽池！
2. **消除同步的图内直写（In-Graph Anchor Writes，§5.1）**：朴素的每步 D2H 拷贝曾因大量 Host 同步调用把 Decode 吞吐拉低 `3.3%`（$$\rho=1/8$$）至 `12.1%`（$$\rho=1/2$$）。由于页尾稀疏布局是静态已知的，Host 提前算好每步的目标地址表（未采样位置指向可忽略的 Scratch 槽），随输入异步上传，由已捕获的 **CUDA Graph 直接执行索引写入**，等整页 4 个锚点齐备后再在旁路流异步刷盘并发布。
3. **预取 + 批打包重放图 + 逐组交接（Pipelined Fetch & Layer-wise Handoff，§5.2 & §6）**：一旦 Radix Tree 匹配出命中页，专用 Copy Stream 立刻抢在 KV 回填前异步预取近尾 $$k$$ 个锚点（页尾稠密布局让它们集中在少量连续区间）；进入 Extend 批时，多个命中请求按总打包长度（上限 `T_max = 4096` 锚点，Qwen3.5-4B 预捕获 48 张重放图，仅占约 `1.1 GB` 显存）合并进一张 **Batched Replay CUDA Graph** 在旁路流顺序重放各线性组；主前向流只在抵达某组首个线性层时通过轻量指针检查等待该组就绪——于是**第 2、3 组正在旁路重放时，主前向流已经开跑第 1 组与随后的 Full Attention 层**！
4. **多轮热态直通 + 故障闭环（Fail-Closed，§5.2–§5.3）**：未分叉的多轮连续对话如果上一轮的活跃线性状态仍在显存，直接走零重放快路径；若遇到未页对齐、锚点尚未发布或队列满等任何异常，严格 Fail-Closed 退回完整 Prefill，绝不以脏状态静默污染输出。

### 3. 单卡 H800 实测收益（`arXiv:2609.33477v1` §7）

在单张 NVIDIA H800 80GB 上对比原版 SGLang 混合前缀缓存（8192-Token Chunked Prefill，128 GB Host KV 卸载预算）：

- **分支工作负载 TTFT 暴降 `15%–70%`**：ShareGPT 降 `15–20%`，ToolMind（中位续写 ~5K）降 `20–40%`，ToolMind 长上下文（`>16K`）降 **`55–70%`**；
- **消除 HBM 检查点槽池饱和**：高负载 ShareGPT 下原版 SGLang 在 `4 sessions/s`（4B）和 `0.5 sessions/s`（27B）即触发饱和，而 SuffixReplay 在 `8` 与 `1 sessions/s` 仍保持稳定；
- **超显存工作集吞吐提升 `2.3–4.3×`**：当活跃文档集超出 GPU HBM 需借助 128 GB Host KV 缓存时，SuffixReplay 可将仅 4.7–8 GB 锚点随 KV 页一起平滑换出/换入，避免原版 SGLang 因 HBM 固定检查点槽池耗尽而频繁重算；而在 98% 高命中无分叉续写流上与原版持平无回退。

## 四、可执行 CPU 算例：验证 Gated DeltaNet 块并行等价、不可逆性与 SuffixReplay 账本

下面这段本地 CPU 可执行的 JavaScript 算例，依次用严格数值检验验证本文的四大数学与系统核心（仅用于算法恒等式、存储账本与分支开销模型核验，不替代真实 H800 / SGLang 实测）：

1. **DeltaNet vs Gated DeltaNet 逐 Token 递推与 Chunkwise WY/UT 并行等价性**：在长度为 `16`、分块 `C = 4`、`d_k = d_v = 4` 的序列上，分别核对纯 DeltaNet（$$\alpha_t \equiv 1$$）与 Gated DeltaNet（$$\alpha_t \in (0, 1)$$）的逐 Token 递推和分块 UT 矩阵乘算法，验证最终状态 $$\mathbf{S}_{16}$$ 与全部输出 $$\mathbf{O}$$ 的最大误差均小于 `1e-12`；
2. **代数不可逆与指数遗忘误差衰减**：构造单位键 $$\lVert \mathbf{k}_t \rVert_2 = 1, \beta_t = 1$$ 证明两个截然不同的前序状态经一步 Delta 更新后完全重合（差值范数为 `0`，证明代数回滚不可能）；同时验证固定衰减下从零态重放最后 $$k \in \{4, 8, 16, 32, 64\}$$ 步的状态逼近误差 $$\lVert \mathbf{S}_j - \mathbf{S}'_j(k) \rVert_F$$ 呈严格指数衰减；
3. **状态快照 vs 单 Token KV 比例与稀疏锚点存储账本**：复现 `Qwen3.5-4B`（32 层 = 24 GDN + 8 FA，$$d = 2560, A = 7, \rho = 1/16, p = 64$$，单快照 `49 MiB`，单 Token KV `32 KiB`）的完整存储对比，验证检查点/单 Token 比（`1,568×`）、SGLang@8192（`6.125 KiB/tok`）、Naive Replay（`120.0 KiB/tok`）、SuffixReplay（`2.1875 KiB/tok`，`0.357×`）与单页刷新量（`140.0 KiB`），并扫描检查点加密到 `64` Token 时的存储爆炸（`784 KiB/tok`）；
4. **离散检查点网格浪费 vs SuffixReplay 有界重放权衡**：在分支点 $$j \in [1024, 32768]$$（按 64-Token 页对齐）上模拟均匀分支查询，对比 `G = 8192` 离散网格的平均全模型重算浪费与 SuffixReplay 仅重放线性层的有界锚点代价（`k_max = 256`）。

<!-- example: hybrid-deltanet-suffix-replay -->
```javascript
// Linear algebra helpers (pure JS, double precision)
function matMul(A, B) {
  const m = A.length, k = A[0].length, n = B[0].length;
  const C = Array.from({ length: m }, () => new Array(n).fill(0));
  for (let i = 0; i < m; i += 1) {
    for (let t = 0; t < k; t += 1) {
      const a = A[i][t];
      if (a === 0) continue;
      for (let j = 0; j < n; j += 1) C[i][j] += a * B[t][j];
    }
  }
  return C;
}

function transpose(A) {
  const m = A.length, n = A[0].length;
  return Array.from({ length: n }, (_, j) => Array.from({ length: m }, (__, i) => A[i][j]));
}

function invertLowerUnitPlusStrict(L) {
  // Forward substitution for M = I + strictLower(L), returns M^{-1}
  const n = L.length;
  const inv = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (__, j) => (i === j ? 1 : 0)),
  );
  for (let col = 0; col < n; col += 1) {
    for (let row = col + 1; row < n; row += 1) {
      let sum = 0;
      for (let k = col; k < row; k += 1) sum += L[row][k] * inv[k][col];
      inv[row][col] = -sum;
    }
  }
  return inv;
}

function maxAbsDiff(A, B) {
  let err = 0;
  for (let i = 0; i < A.length; i += 1) {
    for (let j = 0; j < A[0].length; j += 1) {
      err = Math.max(err, Math.abs(A[i][j] - B[i][j]));
    }
  }
  return err;
}

function frobNormDiff(A, B) {
  let sq = 0;
  for (let i = 0; i < A.length; i += 1) {
    for (let j = 0; j < A[0].length; j += 1) {
      const d = A[i][j] - B[i][j];
      sq += d * d;
    }
  }
  return Math.sqrt(sq);
}

// 1) Step-by-step recurrence vs Chunkwise WY/UT parallel algorithm (Gated DeltaNet Sec 3.3)
function runGatedDeltaNetStepwise({ Q, K, V, alpha, beta, S0 }) {
  const L = Q.length, dk = K[0].length, dv = V[0].length;
  let S = S0 ? S0.map(r => [...r]) : Array.from({ length: dv }, () => new Array(dk).fill(0));
  const O = [];
  for (let t = 0; t < L; t += 1) {
    const a = alpha[t], b = beta[t], k = K[t], v = V[t], q = Q[t];
    // v_old = S_{t-1} k_t
    const vOld = new Array(dv).fill(0);
    for (let i = 0; i < dv; i += 1) {
      for (let j = 0; j < dk; j += 1) vOld[i] += S[i][j] * k[j];
    }
    // S_t = alpha_t * (S_{t-1} - beta_t * vOld k_t^T) + beta_t * v_t k_t^T
    for (let i = 0; i < dv; i += 1) {
      for (let j = 0; j < dk; j += 1) {
        S[i][j] = a * (S[i][j] - b * vOld[i] * k[j]) + b * v[i] * k[j];
      }
    }
    const o = new Array(dv).fill(0);
    for (let i = 0; i < dv; i += 1) {
      for (let j = 0; j < dk; j += 1) o[i] += S[i][j] * q[j];
    }
    O.push(o);
  }
  return { S, O };
}

function runGatedDeltaNetChunkwise({ Q, K, V, alpha, beta, chunkSize = 4 }) {
  const L = Q.length, dk = K[0].length, dv = V[0].length;
  let S = Array.from({ length: dv }, () => new Array(dk).fill(0));
  const O = [];
  for (let start = 0; start < L; start += chunkSize) {
    const C = Math.min(chunkSize, L - start);
    const Qc = Q.slice(start, start + C);
    const Kc = K.slice(start, start + C);
    const Vc = V.slice(start, start + C);
    const ac = alpha.slice(start, start + C);
    const bc = beta.slice(start, start + C);

    // Cumulative intra-chunk decay gamma[r] = prod_{i=0..r} ac[i]
    const gamma = new Array(C);
    gamma[0] = ac[0];
    for (let r = 1; r < C; r += 1) gamma[r] = gamma[r - 1] * ac[r];

    // Decay-aware lower-triangular mask Gamma_{i,j} = gamma[i] / gamma[j] for i >= j
    const Gamma = Array.from({ length: C }, (_, i) =>
      Array.from({ length: C }, (__, j) => (i >= j ? gamma[i] / gamma[j] : 0)),
    );
    const KK = matMul(Kc, transpose(Kc));

    // UT transforms: T_w for W (no decay), T_u for U_tilde (with Gamma decay)
    const strictW = Array.from({ length: C }, (_, i) =>
      Array.from({ length: C }, (__, j) => (i > j ? bc[i] * KK[i][j] : 0)),
    );
    const strictU = Array.from({ length: C }, (_, i) =>
      Array.from({ length: C }, (__, j) => (i > j ? bc[i] * Gamma[i][j] * KK[i][j] : 0)),
    );
    const invW = invertLowerUnitPlusStrict(strictW);
    const invU = invertLowerUnitPlusStrict(strictU);

    // W = invW * diag(beta) * K, U_tilde = invU * diag(beta) * V
    const bK = Kc.map((row, i) => row.map(x => bc[i] * x));
    const bV = Vc.map((row, i) => row.map(x => bc[i] * x));
    const W = matMul(invW, bK);
    const Utilde = matMul(invU, bV);

    // Left-decayed Q_left, W_left and right-decayed K_right
    const Qleft = Qc.map((row, i) => row.map(x => gamma[i] * x));
    const Wleft = W.map((row, i) => row.map(x => gamma[i] * x));
    const gammaEnd = gamma[C - 1];
    const Kright = Kc.map((row, i) => row.map(x => (gammaEnd / gamma[i]) * x));

    // Pseudo-value delta = U_tilde - W_left * S^T
    const WS = matMul(Wleft, transpose(S));
    const pseudoV = Utilde.map((row, i) => row.map((x, j) => x - WS[i][j]));

    // Chunk output O_c = Q_left * S^T + (Q_c K_c^T * Gamma) * pseudoV
    const QSt = matMul(Qleft, transpose(S));
    const QK = matMul(Qc, transpose(Kc));
    const QKdecay = QK.map((row, i) => row.map((x, j) => x * Gamma[i][j]));
    const intraO = matMul(QKdecay, pseudoV);
    for (let i = 0; i < C; i += 1) {
      O.push(QSt[i].map((x, j) => x + intraO[i][j]));
    }

    // State update: S_{next} = gammaEnd * S + pseudoV^T * K_right
    const deltaS = matMul(transpose(pseudoV), Kright);
    S = S.map((row, i) => row.map((x, j) => gammaEnd * x + deltaS[i][j]));
  }
  return { S, O };
}

// Deterministic normalized toy sequence (L = 64, dk = dv = 4)
function buildToySeq(L) {
  const Q = [], K = [], V = [], alpha = [], beta = [];
  for (let t = 0; t < L; t += 1) {
    const rawK = [Math.sin(t * 0.7 + 1), Math.cos(t * 1.1), Math.sin(t * 1.7 + 2), Math.cos(t * 0.5 + 3)];
    const normK = Math.hypot(...rawK);
    K.push(rawK.map(x => x / normK));
    const rawQ = [Math.cos(t * 0.9), Math.sin(t * 1.3 + 1), Math.cos(t * 0.4 + 2), Math.sin(t * 0.8)];
    const normQ = Math.hypot(...rawQ);
    Q.push(rawQ.map(x => x / normQ));
    V.push([Math.sin(t * 0.6), Math.cos(t * 0.8), Math.sin(t * 1.2), Math.cos(t * 0.3)]);
    alpha.push(0.86 + 0.08 * Math.sin(t * 0.5)); // in [0.78, 0.94]
    beta.push(0.35 + 0.25 * (0.5 + 0.5 * Math.cos(t * 0.9))); // in [0.35, 0.60]
  }
  return { Q, K, V, alpha, beta };
}

const gdnEquivalence = (() => {
  const seq = buildToySeq(16);
  const ones = new Array(16).fill(1.0);
  const deltaStep = runGatedDeltaNetStepwise({ ...seq, alpha: ones });
  const deltaChunk = runGatedDeltaNetChunkwise({ ...seq, alpha: ones, chunkSize: 4 });
  const gdnStep = runGatedDeltaNetStepwise(seq);
  const gdnChunk = runGatedDeltaNetChunkwise({ ...seq, chunkSize: 4 });
  return {
    deltaMaxStateErr: maxAbsDiff(deltaStep.S, deltaChunk.S),
    deltaMaxOutErr: maxAbsDiff(deltaStep.O, deltaChunk.O),
    gdnMaxStateErr: maxAbsDiff(gdnStep.S, gdnChunk.S),
    gdnMaxOutErr: maxAbsDiff(gdnStep.O, gdnChunk.O),
  };
})();

// 2) Non-invertibility proof (singular Householder projection) & exponential forgetting decay
const nonInvertAndForgetting = (() => {
  // Two distinct prior states S_A != S_B differing along unit key k = [1, 0, 0, 0]
  const S_A = [[3, 1, 0, 0], [2, 0, 1, 0], [-1, 0, 0, 1], [4, 2, -1, 0]];
  const S_B = [[-9, 1, 0, 0], [7, 0, 1, 0], [5, 0, 0, 1], [-2, 2, -1, 0]];
  const priorDiff = frobNormDiff(S_A, S_B);
  const stepCfg = { Q: [[1, 0, 0, 0]], K: [[1, 0, 0, 0]], V: [[0.5, -0.5, 0.25, 1]], alpha: [0.9], beta: [1.0] };
  const afterA = runGatedDeltaNetStepwise({ ...stepCfg, S0: S_A }).S;
  const afterB = runGatedDeltaNetStepwise({ ...stepCfg, S0: S_B }).S;
  const collapsedDiff = frobNormDiff(afterA, afterB);

  // SuffixReplay error decay as replay suffix length k grows on a 96-token sequence
  const seq96 = buildToySeq(96);
  const trueState = runGatedDeltaNetStepwise(seq96).S;
  const trueNorm = frobNormDiff(trueState, Array.from({ length: 4 }, () => [0, 0, 0, 0]));
  const replayDecayCurve = [4, 8, 16, 32, 64].map(k => {
    const sub = {
      Q: seq96.Q.slice(96 - k),
      K: seq96.K.slice(96 - k),
      V: seq96.V.slice(96 - k),
      alpha: seq96.alpha.slice(96 - k),
      beta: seq96.beta.slice(96 - k),
    };
    const approxS = runGatedDeltaNetStepwise(sub).S;
    return {
      k,
      relStateErr: Number((frobNormDiff(trueState, approxS) / trueNorm).toFixed(6)),
    };
  });
  return { priorDiff: Number(priorDiff.toFixed(4)), collapsedDiff, replayDecayCurve };
})();

// 3) Qwen3.5-4B Storage Accounting (SuffixReplay v1 Sec 1 & Tables 1-2)
function analyzeHybridStorage({
  ckptMiB = 49,
  faKvKiBPerTok = 32,
  linearLayers = 24,
  anchorGroupEntriesA = 7,
  hiddenDim = 2560,
  bytesPerElem = 2,
  pageSize = 64,
  anchorDensityRho = 1 / 16,
  sglangInterval = 8192,
}) {
  const ckptKiB = ckptMiB * 1024;
  const ckptToTokenKvRatio = ckptKiB / faKvKiBPerTok;
  const sglangPerTokKiB = ckptKiB / sglangInterval;
  const naivePerTokKiB = (linearLayers * hiddenDim * bytesPerElem) / 1024;
  const suffixReplayPerTokKiB = (anchorGroupEntriesA * hiddenDim * bytesPerElem * anchorDensityRho) / 1024;
  const anchorPageTransferKiB = suffixReplayPerTokKiB * pageSize;

  const gridSweep = [64, 512, 2048, 4096, 8192].map(interval => ({
    interval,
    ckptPerTokKiB: Number((ckptKiB / interval).toFixed(2)),
    ratioVsSuffixReplay: Number(((ckptKiB / interval) / suffixReplayPerTokKiB).toFixed(2)),
  }));

  return {
    ckptToTokenKvRatio,
    sglangPerTokKiB: Number(sglangPerTokKiB.toFixed(3)),
    naivePerTokKiB: Number(naivePerTokKiB.toFixed(1)),
    naiveVsSglangRatio: Number((naivePerTokKiB / sglangPerTokKiB).toFixed(1)),
    suffixReplayPerTokKiB: Number(suffixReplayPerTokKiB.toFixed(4)),
    suffixReplayVsSglang: Number((suffixReplayPerTokKiB / sglangPerTokKiB).toFixed(3)),
    anchorPageTransferKiB: Number(anchorPageTransferKiB.toFixed(1)),
    gridSweep,
  };
}

const storageAccounting = analyzeHybridStorage({});

// 4) Checkpoint Grid Recompute Waste vs SuffixReplay Bounded Linear-Only Replay
function simulateBranchReuse({
  minBranch = 1024,
  maxBranch = 32768,
  pageSize = 64,
  ckptInterval = 8192,
  replayFrac = 0.05,
  kMax = 256,
  linearComputeShare = 0.6, // fraction of prefill compute in linear+MLP groups (skipping quadratic FA)
}) {
  let count = 0;
  let totalCkptRecomputeTok = 0;
  let totalSuffixReplayEqTok = 0;
  let ckptExactAlignedHits = 0;

  for (let j = minBranch; j <= maxBranch; j += pageSize) {
    count += 1;
    const remainder = j % ckptInterval;
    if (remainder === 0) ckptExactAlignedHits += 1;
    // Discrete checkpoint grid must roll back to floor(j / ckptInterval) * ckptInterval
    totalCkptRecomputeTok += remainder;

    // SuffixReplay reconstructs only k = min(0.05 * j, kMax) retained anchor rows across linear groups
    const replayAnchors = Math.min(replayFrac * j, kMax);
    totalSuffixReplayEqTok += replayAnchors * linearComputeShare;
  }

  return {
    sampledBranchPoints: count,
    ckptAlignedHitRatePct: Number(((ckptExactAlignedHits / count) * 100).toFixed(2)),
    avgCkptWastedTokens: Number((totalCkptRecomputeTok / count).toFixed(1)),
    avgSuffixReplayEqTokens: Number((totalSuffixReplayEqTok / count).toFixed(1)),
    effectiveRecomputeReduction: Number((totalCkptRecomputeTok / totalSuffixReplayEqTok).toFixed(1)),
  };
}

const branchSimulation = simulateBranchReuse({});
```

把这四组 CPU 验证结果（仅验证数学等价性、存储账本与离散网格模型，不替代真实 H800 上 SGLang 端到端基准）逐条摊开，整条技术逻辑严丝合缝：

1. **Chunkwise WY/UT 精确等价**：无论是纯 DeltaNet（$$\alpha_t \equiv 1$$）还是带动态衰减门的 Gated DeltaNet（$$\alpha_t \in [0.78, 0.94]$$），分块大小 `C = 4` 的矩阵并行算法与逐 Token 串行递推相比，最终状态 $$\mathbf{S}_{16}$$ 与全部输出 $$\mathbf{O}$$ 的最大绝对误差均落在 IEEE-754 双精度机器精度 **`< 3e-16`** 级别；
2. **代数不可逆与指数遗忘**：当两个截然不同的前序状态（Frobenius 距离高达 **`15.5242`**）遇到单位键与 $$\beta_t = 1$$ 的 Delta 更新后，二者的后续状态差值瞬间坍缩为精确 **`0`**——证明信息已被物理擦除、绝无可能从 $$\mathbf{S}_n$$ 倒推出 $$\mathbf{S}_j$$；反过来，在 96-Token 序列上从零态启动 SuffixReplay，随着重放长度 $$k$$ 按 `4 → 8 → 16 → 32 → 64` 递增，状态相对误差单调雪崩式下降（从 `k = 4` 的 **`60.42%`** 降至 `k = 8` 的 **`26.95%`**、`k = 16` 的 **`1.14%`**、`k = 32` 的 **`0.024%`**，到 `k = 64` 已跌破 `5e-7`），直观印证了“让线性状态遗忘遥远过去”的数学基础；
3. **存储账本与加密网格爆炸**：在 `Qwen3.5-4B` 配置下，1 份状态快照（`49 MiB`）恰好是单 Token FA KV（`32 KiB`）的 **`1,568×`**；若将检查点加密到 64-Token 页粒度，均摊存储飙升至 **`784.00 KiB/tok`**（是 SuffixReplay 的 **`358.4×`**）；而 SuffixReplay 以 $$A = 7, d = 2560, \rho = 1/16$$ 仅耗 **`2.1875 KiB/tok`**（正好是 SGLang@8192 `6.125 KiB/tok` 的 **`0.357×`**，与论文表 2 报告的 `2.2 KiB / 0.36×` 及单页传输 **`140.0 KiB`** 严丝合缝）；
4. **离散网格浪费 vs 有界重放**：在 `[1024, 32768]` 范围内对全部 `497` 个 64-Token 页边界分支点做扫描，8192-Token 离散网格精确对齐率仅为 **`0.80%`**（仅 4 个整倍数边界），平均每次分支命中被迫白白重算 **`4,171.2` Token** 的全模型 Prefill；而 SuffixReplay（`k_max = 256` 锚点，跳过二次方 FA）将等效重算量锁死在均值 **`145.6` Token**，等效重算削减达 **`28.7×`**！

## 五、工程落地边界与架构演进展望

虽然 SuffixReplay 首次让 Hybrid LLM 追平了纯 Transformer 的连续页级前缀复用粒度，但在生产部署前必须清醒识别它的四道工程边界：

1. **它是有损近似，而非位级精确复原**：重放质量直接取决于模型自身的线性层遗忘速率。像 Qwen3.5 系列由于衰减门训练得较果断，`k = 128` 即可稳居 `>99%` 质量；但衰减较慢的模型（如 `OLMo-Hybrid-7B`）需要把重放预算拉到 `k = 512`，且在极端依赖超长距离线性状态追踪的合成任务（例如 RULER `VT@128K`）上仍会出现可观掉点（OLMo 在 `k = 512` 下为 `81.7%`，Qwen3.5-4B 在 `k = 128` 下为 `93.3%`）。对要求 100% 确定性位一致（Bit-exact）的金融/审计场景，仍需权衡精确检查点或全重算；
2. **依赖显式页对齐与预捕获图显存余量**：SuffixReplay 的连续粒度与 KV 页大小绑定（默认 `p = 64`），非页对齐的命中会 Fail-Closed 回退；同时，分桶预捕获的 Batched Replay CUDA Graph 需要预留约 `~1 GB` 级别的显存余量（论文对 Qwen3.5-4B 实测 48 张图约 `1.1 GB`，并设 `2.5 GB` 安全红线防 OOM）；
3. **短上下文分支的盈亏平衡**：如果分支点本身非常短（例如 $$j < 512$$），重放近尾锚点叠加图调度与 H2D 拷贝的固定开销可能接近直接重算，此时按前缀长度动态判定直接重算更划算；
4. **多架构演进的共同启示**：不论是 vLLM 对 Qwen3-Next 采取的“自动对齐 FA 逻辑块大小与线性状态物理页大小以消除内存碎片”（vLLM 2025 年 9 月博客），还是 SGLang + SuffixReplay 的“Host Anchor Sidecar + 有界重放”，本质上都在做同一件事——**重新定义 KV Cache 的抽象边界**。未来的推理引擎缓存层不再只是单纯存放 `K/V` 张量的被动页表，而必须成为能够同时编排 **Token 级精确 KV、原地循环状态、异步锚点 Sidecar 与轻量状态重建算子** 的异构状态运行时。

## 六、小结

回看全文，Hybrid Linear Attention 与前缀缓存之间的这场碰撞，恰恰折射了 2025–2026 年大模型“算法–系统”深度耦合的缩影：

- **算法侧**：Gated DeltaNet 用“标量/对角衰减门 + 秩-1 Delta 擦写”与 Chunkwise WY/UT 并行算法，配合 3:1 混合堆叠（Qwen3-Next、Qwen3.5、Kimi Linear），一举砍掉了 75% 的 KV Cache 占用与长上下文解码瓶颈；
- **系统侧**：这一改变打破了 RadixAttention 赖以成立的“历史逐 Token 可切片”前提，把前缀缓存推入“单快照 `49 MiB` 存不起密集点、稀疏网格又丢掉大量分支命中”的死胡同；
- **协同破局**：SuffixReplay 顺势借用线性注意力自己的数学特性——**既然衰减门天然会让循环状态遗忘遥远过去，就不要强行冻结庞大的历史状态快照，而是用更省空间的层间/页尾稀疏锚点，在命中瞬间仅重放有界近尾片段**，最终以不到原版检查点一半的存储，为 Hybrid LLM 夺回了真正的连续前缀缓存能力。

## 参考资料

1. Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule* (ICLR 2025, `arXiv:2412.06464v3`, Mar 2025). <https://arxiv.org/abs/2412.06464>
2. Qwen Team. *Qwen3-Next: Towards Ultimate Training & Inference Efficiency* (Sep 2025). <https://qwen.ai/blog?id=qwen3-next>
3. vLLM Team. *vLLM Now Supports Qwen3-Next: Hybrid Architecture with Extreme Efficiency* (Sep 2025). <https://vllm.ai/blog/2025-09-11-qwen3-next>
4. Kimi Team. *Kimi Linear: An Expressive, Efficient Attention Architecture* (`arXiv:2510.26692v1`, Oct 2025). <https://arxiv.org/abs/2510.26692>
5. Qwen Team. *Qwen3.5: Towards Native Multimodal Agents* (Feb 2026). <https://qwen.ai/blog?id=qwen3.5>
6. Yirui Liu, Ruoling Qi, Xuaner Wu, et al. *Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs* (`arXiv:2609.33477v1`, Sep 2026). <https://arxiv.org/abs/2609.33477>
