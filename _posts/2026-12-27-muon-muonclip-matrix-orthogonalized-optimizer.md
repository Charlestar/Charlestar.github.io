---
layout: post
title: "Muon 与 MuonClip：用矩阵正交化打破 AdamW 垄断，把 2 倍训练效率推向万亿参数规模"
subtitle: "从谱范数最速下降与 5 步 BF16 Newton–Schulz 迭代，到 RMS 对齐、ZeRO-1 分布式通信改写与 Kimi K2 零尖峰的 QK-Clip 稳态护栏"
date: 2026-12-27
last_modified_at: 2026-12-27
author: iStar
catalog: true
series: distributed-training
series_order: 115
technology_year: 2025
mathjax: true
tags: [分布式训练, 机器学习, GPU优化]
---

在之前的 [AdamW 优化器状态与权重衰减]({% post_url 2026-11-10-adamw-optimizer-state-weight-decay %})、[混合精度训练]({% post_url 2026-09-13-mixed-precision-training-loss-scaling %}) 与 [ZeRO / FSDP 显存分片]({% post_url 2026-08-06-data-parallel-zero-fsdp-memory-sharding %}) 中，我们看到 **AdamW** 几乎垄断了过去十年所有大语言模型的预训练。它简单、皮实、每个元素独立更新，天然契合分布式分片。

但从数学与系统的双重视角看，AdamW 藏着两块沉重的包袱：
1. **结构盲区**：Transformer 绝大多数算力和参数都住在二维线性投影矩阵 $$W \in \mathbb{R}^{A \times B}$$ 里，而 AdamW 把它暴力拍扁成 $$A \cdot B$$ 个彼此无关的标量，只做逐坐标二阶矩归一化，完全无视矩阵自身的奇异值谱结构；
2. **显存税**：每个参数都必须维护一阶动量 $$m$$ 和二阶原始矩 $$v$$ 两份 FP32 状态，直接吃掉可观的集群显存。

2024 年底，Keller Jordan 等人在小模型竞速实验上提出了基于 Newton–Schulz 迭代的矩阵正交化优化器 **Muon（MomentUm Orthogonalized by Newton–Schulz）**；2025 年 2 月，Moonshot AI 与 UCLA 发表的 **[Moonlight（*Muon is Scalable for LLM Training*，`arXiv:2502.16982v1`）](https://arxiv.org/abs/2502.16982)** 首次补齐了 Muon 迈向大规模 LLM 所需的数学修正与 ZeRO-1 分布式实现，证实了相对 AdamW 约 **2× 的计算效率**；紧接着 2025 年 7 月（2026 年 2 月更新 v2），**[Kimi K2（`arXiv:2507.20534v2`）](https://arxiv.org/abs/2507.20534)** 进一步引入 **MuonClip（Muon + QK-Clip）**，在 **1.04 万亿总参数（32B 激活）MoE、15.5T Token** 上实现了**全程零 Loss Spike（零损失尖峰）**，正式把矩阵级优化器送入万亿参数主流工程栈。

本文按“**谱范数几何直觉与 5 步 BF16 Newton–Schulz → Moonlight 的两块缩放补丁 → ZeRO-1 分布式通信改写 → Kimi K2 的 QK-Clip 稳态护栏 → CPU 算例核验与实测边界**”彻底拆解 Muon 家族。

## 一、几何直觉与算法本体：为什么正交化更新能跑出 2× 效率？

把优化器看成“在某种范数球约束下寻找最速下降方向”，SGD、AdamW 与 Muon 之间的本质代差瞬间清晰：

| 优化器 | 步长约束球 | 最速下降方向 | 几何效应 |
| --- | --- | --- | --- |
| **SGD / Momentum** | 欧几里得球 $$\lVert \Delta W \rVert_F \le \eta$$ | 梯度/动量本身 $$M$$ | 最大奇异值方向独占步长，小奇异方向几乎不动 |
| **SignSGD / AdamW** | 逐坐标 $$\ell_\infty$$ 盒 $$\lVert \Delta W \rVert_{\max} \le \eta$$ | 逐元素符号（AdamW 为其平滑版） | 拉平每个标量坐标的步幅，但**依然看不见矩阵奇异值谱** |
| **Muon** | **谱范数球 $$\lVert \Delta W \rVert_2 \le \eta$$** | **极因子正交化 $$O = U V^\top$$** | **把所有有效奇异方向拉平到相同步长，充分激活隐藏子空间！** |

设二维动量矩阵的奇异值分解为 $$M_t = U \Sigma V^\top$$。在深度神经网络训练中，$$M_t$$ 的奇异值通常极度病态——排名前几的主奇异值比尾部奇异值大出几十上百倍。用普通动量更新时，权重只会沿着那寥寥几个主方向剧烈摆动，承载丰富细粒度表征的次要方向长期被淹没。

而 Muon 的目标更新方向是把 $$\Sigma$$ 替换为单位阵，得到与 $$M_t$$ 最近的半正交矩阵：

$$
O_t = U V^\top = (M_t M_t^\top)^{-1/2} M_t
$$

Moonlight 论文 [§3.4](https://arxiv.org/abs/2502.16982) 用 **SVD 熵（SVD Entropy）** 直接验证了这一物理图景：将权重矩阵的**奇异值平方**归一化为能量分布，再除以 $$\log n$$ 计算归一化香农熵（取值落于 $$[0, 1]$$），Muon 训出的模型在 **超过 90%** 的权重矩阵上都拥有比 AdamW 更高的 SVD 熵——其中熵值提升最剧烈的恰好是决定稀疏激活多样性的 **MoE 路由器权重（Router Weights）**！

### 不用 SVD：5 步纯 BF16 五次 Newton–Schulz 迭代

直接对每个参数矩阵求真实 SVD 不仅太慢，还极难吃满 GPU 的低精度张量核心。Muon 用 5 步纯矩阵乘法的 **五次 Newton–Schulz 迭代** 近似极因子（Moonlight [§2.1](https://arxiv.org/abs/2502.16982)）：

1. 先按 Nesterov 动量（典型 $$\mu = 0.95$$）合成更新矩阵 $$M_t$$，再用 Frobenius 范数归一化，确保初始奇异值全部落入 $$(0, 1]$$：

   $$
   X_0 = \frac{M_t}{\lVert M_t \rVert_F + \epsilon}
   $$

2. 连续迭代 $$N = 5$$ 步（全程在 **BF16 Tensor Core** 上执行 GEMM；若行数大于列数则先转置，使 Gram 矩阵 $$X X^\top$$ 落在较小维度以降低矩阵乘开销）：

   $$
   X_k = a X_{k-1} + b (X_{k-1} X_{k-1}^\top) X_{k-1} + c (X_{k-1} X_{k-1}^\top)^2 X_{k-1}
   $$

其中 Jordan 等人数值优化出的五次多项式系数为：

$$
a = 3.4445, \qquad b = -4.7750, \qquad c = 2.0315
$$

注意一个非常精妙的工程取舍：这组系数并**不是**为了把所有奇异值死板收敛到精确的 `1.0000`（标准三次迭代 $$1.5 X - 0.5 X^3$$ 在原点斜率只有 1.5，把极小奇异值拉起来需要十多步）；相反，它刻意拉高原点斜率至 $$a = 3.4445$$，在短短 **5 步**内就能把绝大多数非零奇异值一口气抬升并收束到 **$$\approx [0.7, 1.3]$$** 的高效区间。Moonlight [§2.2](https://arxiv.org/abs/2502.16982) 的消融实验证实：迭代 10 步虽然能让奇异值更贴近 1，但对最终训练 Loss 几乎没有额外提升——**5 步就是精度与算力的绝佳甜点**！

## 二、走出玩具规模：Moonlight 补齐的两块关键数学拼图

如果把小模型上的原版 Muon 直接拿去训百亿参数、上万亿 Token 的大模型，很快就会出问题。Moonlight [§2.2](https://arxiv.org/abs/2502.16982) 精准定位并补齐了两个致命缺口：

### 补丁 1：加入解耦权重衰减（Decoupled Weight Decay）

原版 Muon 没有权重衰减。在短步数实验里这看不出毛病，但一旦进入现代大模型常见的**过训练区间**（例如论文中 `800M 参数 / 100B Tokens`），权重矩阵与各层激活的 RMS 会持续单调膨胀，最终越过 BF16 高精度表示甜点区，引发后期训练精度劣化。在更新公式中补上 AdamW 同款的解耦权重衰减项 $$-\eta_t \lambda W_{t-1}$$ 后，长周期训练的权重范数立刻收敛在健康区间。

### 补丁 2：按形状缩放，把更新 RMS 精准对齐到 AdamW（Lemma 1 & Eq. 4）

这是 Moonlight 最具实用价值的推导——它解释了**为什么 Muon 能零成本直接复用现成的 AdamW 学习率调度与权重衰减超参**。

考察任意一个满秩二维权重矩阵 $$W \in \mathbb{R}^{A \times B}$$。经正交化后，$$O_t$$ 共有 $$\min(A, B)$$ 个近似等于 $$1$$ 的奇异值，其余奇异值为 $$0$$，因此其 Frobenius 范数平方满足：

$$
\lVert O_t \rVert_F^2 = \sum_{i=1}^{\min(A, B)} \sigma_i^2 \approx \min(A, B)
$$

将它除以矩阵总元素个数 $$A \cdot B$$ 再开方，立刻得到正交化更新矩阵的**理论逐元素均方根（RMS）**（Moonlight Lemma 1）：

$$
\mathrm{RMS}(O_t) = \sqrt{\frac{\lVert O_t \rVert_F^2}{A B}} \approx \sqrt{\frac{\min(A, B)}{A B}} = \frac{1}{\sqrt{\max(A, B)}}
$$

问题一下暴露无遗：**同一个 Transformer 里，不同层的矩阵形状悬殊巨大！** 比如 `[4096, 4096]` 的注意力投影与 `[4096, 16384]` 的 FFN 宽矩阵，$$\sqrt{\max(A, B)}$$ 直接差出 **2 倍**——如果不做形状修正，越宽的矩阵每个元素的实际步长反而越小，导致网络不同模块学习节奏严重失调。

更巧的是，作者实测发现成熟大模型训练中 **AdamW 的逐元素更新 RMS 经验值稳定在 `0.2–0.4`** 之间。于是 Moonlight 直接给 Muon 更新乘上缩放因子 **`0.2 * sqrt(max(A, B))`**：

$$
W_t = W_{t-1} - \eta_t \Bigl(0.2 \cdot O_t \cdot \sqrt{\max(A, B)} + \lambda W_{t-1}\Bigr)
$$

这一项公式一石二鸟：
1. 乘上 $$\sqrt{\max(A, B)}$$ 彻底抵消了 Lemma 1 的 $$\frac{1}{\sqrt{\max(A, B)}}$$ 形状偏差，让不同长宽比的矩阵拥有完全一致的逐元素更新幅度；
2. 乘上系数 `0.2` 将 Muon 的更新 RMS 精准钉死在 AdamW 的工作区，使得**混合优化器方案（所有 2D 隐藏层线性矩阵用 Muon；Embedding、LM Head、RMSNorm 与 1D 偏置继续用 AdamW）可以直接套用成熟的 AdamW 超参曲线，彻底免去了万卡集群重新扫参的巨额算力税！**

## 三、分布式 Muon：优化器显存砍半，通信只多 25% 上界

在 [ZeRO / FSDP]({% post_url 2026-08-06-data-parallel-zero-fsdp-memory-sharding %}) 与 [Megatron 张量并行]({% post_url 2026-08-08-megatron-tensor-parallel-transformer %}) 里，AdamW 之所以好做分布式分片，是因为它的每个参数更新都是**完全逐元素独立**的——把所有参数拉成一条一维长数组随便切给各个 DP Rank，每张卡在本地算完自己的那截就完事了。

可 Muon 打破了这个假设：**Newton–Schulz 迭代里的 $$X X^\top$$ 矩阵乘法需要看到一张完整的 2D 矩阵！** 如果盲目在每张卡上全量复制优化器状态，ZeRO-1 的显存红利就全毁了。

Moonlight [§2.3（Algorithm 1）](https://arxiv.org/abs/2502.16982) 在 ZeRO-1 + Megatron-LM 架构上给出了极干净的 **Distributed Muon** 设计：

```text
Distributed AdamW (ZeRO-1, 每参数):
  FP32 Grad ReduceScatter (4B) ─▶ 本地更新 m, v (8B 状态) ─▶ 更新主权重 ─▶ FP32 AllGather (4B)
  [总通信: 8 B/param, 优化器状态: 8 B/param]

Distributed Muon (ZeRO-1, 每参数):
  FP32 Grad ReduceScatter (4B) ─▶ 本地更新唯一动量 M (4B 状态!)
                                ─▶ BF16 DP Gather (≤ 2B) 拼出本卡负责的完整 2D 矩阵
                                ─▶ 本地跑 5 步 BF16 Newton–Schulz (约占步时 1–3%)
                                ─▶ 仅保留本卡负责的切片更新主权重 ─▶ FP32 AllGather (4B)
  [总通信: ≤ 10 B/param (仅 1.25× 上界!), 优化器状态: 4 B/param (直降 50%!)]
```

这套数据流账本非常漂亮：
- **优化器显存直接减半**：Muon 只需要维护 **1 份** 动量状态 $$M$$（对比 AdamW 需同时存 $$m$$ 和 $$v$$），**优化器状态显存直降 50%**；
- **通信增量严格封顶在 1.25×**：所有额外的矩阵拼装通信全部在 **BF16（2 字节/参数）** 下完成，总通信字节相对 Distributed AdamW 的比值严格落在 **$$(1, 1.25]$$** 区间（若叠加张量并行 TP，对被 TP 切开的权重再额外做一次机内高速 NVLink 上的 BF16 TP Gather 即可）；
- **算力开销极小且可重叠**：5 步 BF16 Newton–Schulz GEMM 算力仅占单步训练总时间的约 **1%–3%**，并且按参数矩阵分块异步调度时，可以与梯度规约和参数广播充分重叠。

> **跨篇口径说明**：上表沿用 Moonlight §2.3 口径，仅统计优化器矩缓冲（`8B -> 4B`，降幅 `50%`）并假设参数 AllGather 为 FP32（`4B + 4B = 8B -> ≤ 10B`，上界 `1.25×`）。若按本系列前文 [ZeRO / FSDP 显存分片]({% post_url 2026-08-06-data-parallel-zero-fsdp-memory-sharding %}) 把 `4B` FP32 master weights 一并计入优化器分片状态（`12P` 口径），则 Muon 总分片状态为 `12P -> 8P`（降幅 `33.3%`，其中矩缓冲本身仍降 `50%`）；且在标准 BF16 参数 AllGather（`2B`）下，基线通信为 `4B + 2B = 6B`，叠加 `≤ 2B` BF16 DP Gather 后上界为 `≤ 8B`（`1.33×`）。

## 四、推向万亿参数：Kimi K2 与 MuonClip（QK-Clip）如何驯服注意力爆炸？

在将 Moonlight 的分布式 Muon 进一步推向超大规模 MoE 之前，Kimi 团队在 **`arXiv:2507.20534v2`（§2.1 & Figure 2）** 中先于**中等规模 MoE（9B 激活 / 53B 总参数）**上进行了 vanilla Muon 试验，随即迎头撞上了一个棘手的稳定性障碍：**注意力 Logit 爆炸（Exploding Attention Logits）**。

在这组中等规模 MoE 的 vanilla Muon 试验中（Figure 2 Left），部分注意力头的最大点积分数 $$S_{\max}^h = \max \frac{Q_h K_h^\top}{\sqrt{d}}$$ 一路飙破 **1,000**，引发 Softmax 梯度尖峰与发散风险（论文特别强调，该现象在中等规模 Muon 训练中即已显现，并非万亿参数专属）。原因与 Muon 的优势互为表里：正是因为矩阵正交化强力放大了此前沉睡的奇异方向，部分注意力头的 $$W_Q^h$$ 和 $$W_K^h$$ 更容易在早期快速同向对齐，把内积上界顶爆。因此，在正式启动 **Kimi K2（1.04 万亿总参数、32B 激活、384 专家 Top-8、61 层 [MLA]({% post_url 2026-06-20-multi-head-latent-attention-kv-compression %})、15.5T Token）** 预训练前，团队从第一步起全程启用了全新的稳态护栏（Figure 2 Right）。

为了不改推理前向算子（不像加软截断 Softcap 那样改变线上 Attention Kernel 语义），Kimi 团队在 Muon（含 RMS 缩放与解耦权重衰减）之上叠加了一道轻巧的后置稳态护栏——**QK-Clip**，合称 **MuonClip**（注意：QK-Clip 是针对注意力投影权重的专门稳态干预，并不改动 Newton–Schulz 本体）：

1. 前向计算时，顺手统计当前步每个注意力头 $$h$$ 出现的最大注意力 Logit $$S_{\max}^h$$；
2. 每步 Muon 参数更新完成后，仅对**越过安全阈值 $$\tau$$** 的注意力头（Kimi K2 取 **$$\tau = 100$$**），计算缩放因子：

   $$
   \gamma_h = \min\!\left(1,\; \frac{\tau}{S_{\max}^h}\right)
   $$

3. 仅缩放这些越界头的 Query 与 Key 投影权重：在标准多头注意力下，对 $$W_Q^h, W_K^h$$ 对称各乘 $$\sqrt{\gamma_h}$$，使缩放后的最大点积直接落回 $$\le \tau$$；在 MLA 架构下（Kimi K2 §2.1 Algorithm 1），则精准施加在头专属投影上——对头专属内容投影 $$W_{qc}^h, W_{kc}^h$$ 各乘 $$\sqrt{\gamma_h}$$，对头专属 RoPE Query 投影 $$W_{qr}^h$$ 乘完整 $$\gamma_h$$，仅保留跨头共享的低秩主干与共享 RoPE Key $$k^R$$ 不动；所有 $$S_{\max}^h \le \tau$$ 的健康头**零改动**！

最令人惊叹的是 Kimi K2 在 **15.5T Token** 预训练上呈现出的**瞬态自愈（Transient Self-Stabilization）**现象：
- **全程 0 次 Loss Spike（零损失尖峰）**；
- 在前 `70,000` 个训练步中，全模型只有 **12.7%** 的注意力头曾经触发过 QK-Clip；
- 训过约 **30%** 进度之后，所有注意力头的最大 Logit 全部**自然回落并稳稳留在 $$\tau = 100$$ 以内**，QK-Clip 自动完全休眠！
- 团队还在小规模受控模型（`0.5B 激活 / 3B 总参 MoE`）上做了消融验证：哪怕把阈值压到极其激进的 $$\tau = 30$$，最终训练 Loss 相比未裁剪基线也**没有任何退化**。

## 五、可执行 CPU 算例：验证 Newton–Schulz 谱拉平、Lemma 1 RMS 对齐与 QK-Clip

下面这段可在本地 CPU 上直接运行的 JavaScript 算例，不依赖任何第三方库，用独立 Jacobi 对称特征分解从零验证 Muon 与 MuonClip 的四大数学核心：
1. **5 步五次 Newton–Schulz 正交化**：对一个条件数高达 `50:1` 的病态 `[4, 8]` 动量矩阵执行 `a = 3.4445, b = -4.7750, c = 2.0315` 的 5 步迭代，核验条件数如何被迅速压平、全部非零奇异值收束到窄区间，以及 **SVD 熵** 如何大幅跃升；
2. **Lemma 1 形状 RMS 偏差与 `0.2 * sqrt(max(A, B))` 对齐**：对比 `[4, 4]` 方阵与 `[4, 8]` 宽矩形矩阵的未缩放 RMS（验证严格相差 $$\sqrt{2}$$ 倍），再验证乘上 Moonlight 修正系数后，两种不同形状矩阵的更新 RMS 完全消除形状偏差并对齐到同一量级；
3. **ZeRO-1 分布式账本**：核验每参数优化器状态显存（`0.5×`）与通信量上界（`1.25×`）；
4. **Kimi K2 逐头 QK-Clip（$$\tau = 100$$）**：核验超限头（$$S_{\max} = 250$$）经对称 $$\sqrt{\gamma_h}$$ 缩放后最大 Logit 精确回落至 `100.0`，而安全头（$$S_{\max} = 64$$）权重严格零扰动。

<!-- example: muon-ns-and-muonclip -->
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

function frobeniusNorm(A) {
  let s = 0;
  for (const row of A) for (const v of row) s += v * v;
  return Math.sqrt(s);
}

function elementwiseRms(A) {
  return frobeniusNorm(A) / Math.sqrt(A.length * A[0].length);
}

// Symmetric Jacobi eigensolver on A * A^T (m x m, where m <= n) to extract exact singular values
function singularValues(A) {
  const M = A.length <= A[0].length ? A : transpose(A);
  const G = matMul(M, transpose(M)); // symmetric PSD m x m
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
  return G.map((row, i) => Math.sqrt(Math.max(0, row[i]))).sort((x, y) => y - x);
}

// Moonlight §3.4 normalized SVD entropy: squared singular values, divided by log(n) in [0, 1]
function svdEntropy(sigmas) {
  const energies = sigmas.map(s => s * s);
  const sum = energies.reduce((a, b) => a + b, 0);
  const h = -energies.reduce((acc, e) => {
    const p = e / sum;
    return p > 1e-15 ? acc + p * Math.log(p) : acc;
  }, 0);
  return sigmas.length > 1 ? h / Math.log(sigmas.length) : 0;
}

// 1) 5-step quintic Newton-Schulz orthogonalization (Moonlight §2.1-2.2)
function newtonSchulz5(G, steps = 5) {
  const a = 3.4445;
  const b = -4.7750;
  const c = 2.0315;
  const transposed = G.length > G[0].length;
  let X = transposed ? transpose(G) : G.map(r => [...r]);
  const norm = frobeniusNorm(X) + 1e-7;
  X = X.map(row => row.map(v => v / norm));

  for (let s = 0; s < steps; s += 1) {
    const A = matMul(X, transpose(X));
    const A2 = matMul(A, A);
    const B = A.map((row, i) => row.map((v, j) => b * v + c * A2[i][j]));
    const BX = matMul(B, X);
    X = X.map((row, i) => row.map((v, j) => a * v + BX[i][j]));
  }
  return transposed ? transpose(X) : X;
}

// Build an ill-conditioned matrix U * diag(sigmas) * V^T using deterministic orthogonal bases
function buildIllConditionedMatrix(rows, cols, targetSigmas) {
  // Deterministic orthonormal rows via Gram-Schmidt on a well-conditioned seed basis
  function orthoRows(r, dim, shift) {
    const basis = [];
    for (let i = 0; i < r; i += 1) {
      const v = Array.from({ length: dim }, (_, j) => Math.sin((i + 1) * (j + 1 + shift) * 1.37));
      for (const prev of basis) {
        const dot = v.reduce((acc, val, j) => acc + val * prev[j], 0);
        for (let j = 0; j < dim; j += 1) v[j] -= dot * prev[j];
      }
      const nrm = Math.sqrt(v.reduce((acc, val) => acc + val * val, 0));
      basis.push(v.map(val => val / nrm));
    }
    return basis;
  }
  const U = transpose(orthoRows(rows, rows, 0));
  const Vt = orthoRows(rows, cols, 5);
  const scaledVt = Vt.map((row, i) => row.map(v => v * targetSigmas[i]));
  return matMul(U, scaledVt);
}

const muonSpectrumDemo = (() => {
  // Rectangular [4, 8] ill-conditioned momentum (50:1 singular value spread) & square [4, 4]
  const rectM = buildIllConditionedMatrix(4, 8, [50, 12, 3, 1]);
  const squareM = buildIllConditionedMatrix(4, 4, [50, 12, 3, 1]);

  const rectO = newtonSchulz5(rectM, 5);
  const squareO = newtonSchulz5(squareM, 5);

  const rawSigmas = singularValues(rectM);
  const nsSigmas = singularValues(rectO);

  const rectRawRms = elementwiseRms(rectO);
  const squareRawRms = elementwiseRms(squareO);
  // Moonlight Eq. (4) shape-consistent RMS matching: 0.2 * sqrt(max(A, B))
  const rectMatchedRms = rectRawRms * 0.2 * Math.sqrt(Math.max(4, 8));
  const squareMatchedRms = squareRawRms * 0.2 * Math.sqrt(Math.max(4, 4));

  return {
    rawSigmas: rawSigmas.map(v => Number(v.toFixed(3))),
    nsSigmas: nsSigmas.map(v => Number(v.toFixed(4))),
    rawEntropy: Number(svdEntropy(rawSigmas).toFixed(4)),
    nsEntropy: Number(svdEntropy(nsSigmas).toFixed(4)),
    rectRawRms: Number(rectRawRms.toFixed(4)),
    rectTheoreticalRms: Number((1 / Math.sqrt(8)).toFixed(4)),
    squareRawRms: Number(squareRawRms.toFixed(4)),
    squareTheoreticalRms: Number((1 / Math.sqrt(4)).toFixed(4)),
    rectMatchedRms: Number(rectMatchedRms.toFixed(4)),
    squareMatchedRms: Number(squareMatchedRms.toFixed(4)),
  };
})();

// 2) ZeRO-1 Distributed Muon vs AdamW memory & communication accounting (§2.3)
const distributedAccounting = (() => {
  const adamwStateBytesPerParam = 4 + 4; // FP32 m + FP32 v
  const muonStateBytesPerParam = 4;      // FP32 momentum M only
  const adamwCommBytesPerParam = 4 + 4;  // FP32 reduce_scatter + FP32 all_gather
  const muonCommUpperBytesPerParam = 4 + 2 + 4; // + BF16 DP gather for 2D NS
  return {
    stateMemoryRatio: muonStateBytesPerParam / adamwStateBytesPerParam,
    commUpperRatio: muonCommUpperBytesPerParam / adamwCommBytesPerParam,
  };
})();

// 3) Kimi K2 per-head QK-Clip (tau = 100): rescale only offending heads
function applyQkClip(heads, tau = 100) {
  return heads.map(head => {
    const gamma = Math.min(1, tau / head.maxLogit);
    const scale = Math.sqrt(gamma);
    const newWq = head.wq.map(v => v * scale);
    const newWk = head.wk.map(v => v * scale);
    const newMaxLogit = head.maxLogit * scale * scale;
    return {
      headId: head.headId,
      triggered: head.maxLogit > tau,
      gamma: Number(gamma.toFixed(4)),
      oldMaxLogit: head.maxLogit,
      newMaxLogit: Number(newMaxLogit.toFixed(4)),
      wqChanged: newWq.some((v, i) => v !== head.wq[i]),
    };
  });
}

const qkClipDemo = applyQkClip([
  { headId: 0, maxLogit: 250, wq: [1.2, -0.8], wk: [0.9, 1.1] },
  { headId: 1, maxLogit: 64, wq: [0.5, 0.4], wk: [-0.3, 0.7] },
  { headId: 2, maxLogit: 1024, wq: [2.0, 1.5], wk: [1.8, -1.2] },
], 100);
```

把这组纯 CPU 数值算例（仅验证线性代数谱特性、分布式字节账本与裁剪恒等式，不替代大规模 GPU 训练实测）拆开看，核心机制跃然纸上：

1. **5 步 Newton–Schulz 的强力谱拉平**：原始 `[4, 8]` 动量矩阵的奇异值跨度高达 `[50, 12, 3, 1]`（条件数 `50`，Moonlight 平方归一化 SVD 熵仅 `0.1707`）；仅仅经过 5 步纯矩阵乘五次多项式迭代，四个奇异值迅速收束为 **`[0.9494, 0.7515, 0.7368, 0.6875]`**（条件数从 `50` 骤降至 **`1.38`**），**归一化 SVD 熵跃升至 `0.9760`**（已非常逼近满秩理论极值 **`1.0`**）；
2. **Lemma 1 与 `0.2 * sqrt(max(A, B))` 校准**：未修正时，`[4, 4]` 方阵的更新 RMS 为 `0.3938`，而 `[4, 8]` 宽矩阵只有 `0.2785`——两者恰好严格相差 $$\sqrt{2}$$ 倍！（比精确正交阵的 $$1/\sqrt{\max(A, B)}$$ 略低约 21%，是因为 Jordan 五次多项式满足 $$p(1) = 3.4445 - 4.7750 + 2.0315 = 0.701$$，5 步后的奇异值均方根落在 `~0.79` 而非死板的 `1.0`。）乘上 Moonlight 的 `0.2 * sqrt(max(A, B))` 后，**两种不同形状矩阵的更新 RMS 完全消除长宽比差异，精准对齐到完全一致的 `0.1575`**，无缝兼容 AdamW 超参体系；
3. **Distributed Muon 账本与 QK-Clip 精准止血**：优化器状态显存严格砍半（`0.5×`），DP 通信量上界仅增加 `25%`（`1.25×`）；QK-Clip 精准把 `S_max = 250` 和 `1024` 两个越界头拉回 `100.0`，同时对 `S_max = 64` 的安全头保持 **0 扰动**。

## 六、实测 Scaling Law 与必须看清的工程边界

在两篇一手论文的大规模 GPU 集群实测中，Muon 家族展现了极具统治力的效率收益：

- **计算最优 Scaling Law（Moonlight [§3.2 Table 2–3](https://arxiv.org/abs/2502.16982)）**：在 `399M` 到 `1.5B` 稠密模型计算最优扫描中，Muon 拟合的损失前沿 $$2.506\,C^{-0.052}$$ 显著低于 AdamW 的 $$2.608\,C^{-0.054}$$——达到同等验证集 Loss，**Muon 仅消耗约 52% 的训练 FLOPs（约 2× 计算效率）**；
- **Moonlight MoE（2.24B 激活 / 15.29B 非嵌入总参，含嵌入约 3B/16B，5.7T Tokens）**：在 `1.2T` 严格控制变量对照点上，Muon 在 Table 4 评测的 **11 项基准中有 10 项领先**同构 AdamW 模型 `Moonlight-A@1.2T`（例如 HumanEval `37.2` vs `29.3`，MATH `19.8` vs `16.1`，C-Eval `59.9` vs `57.2`，仅 BBH 略低：`43.2` vs `45.3`）；训满 `5.7T` 后 MMLU 达 `70.0`、HumanEval 达 `48.1`、MATH 达 `45.3`；
- **Kimi K2（1.04T 总参 / 32B 激活 MoE，15.5T Tokens，MuonClip）**：在万亿规模长程预训练上实现**全程零 Loss Spike**，证明矩阵级优化器不再只是小模型的竞速玩具，而是具备工业级万亿预训练的绝对稳定性。

但决定要不要在自己的项目里换掉 AdamW 之前，务必看清三条**真实工程边界**：

1. **后训练 SFT 的“优化器失配”陷阱（Moonlight [§3.5 Table 6–7](https://arxiv.org/abs/2502.16982)）**：论文非常坦诚地报告了一个容易踩雷的实验结论——如果基座本身是 Muon 预训练的，继续用 Muon 做 SFT 效果最佳；但**如果你拿一个 AdamW 预训练好的开源权重（如论文测试的 Qwen2.5-7B）直接切到 Muon 做 SFT，下游表现反而略逊于继续用 AdamW 做 SFT（例如 GSM8K `85.8` vs `89.8`）！** 不同优化器雕琢出的参数几何地形不同，预训练与后训练跨优化器切换至今仍是需要谨慎评估的开放问题。
2. **必须采用混合优化器（Hybrid Muon + AdamW）**：Embedding 查表层、LM Head 输出头、RMSNorm 缩放向量以及所有 1D 偏置并不适合矩阵正交化，工程上必须只把 2D 隐藏线性层交给 Muon，其余参数保留 AdamW（好在有了 `0.2 * sqrt(max(A, B))` 对齐，两套优化器可直接共用同一条学习率与权重衰减调度）。
3. **小模型与极慢互联上的通信权衡**：在超大规模计算主导集群里，Distributed Muon 多出来的那次 BF16 Gather（上界 `1.25×`）与 `1%–3%` 的 Newton–Schulz 算力微不足道；但如果模型很窄、跨机网络极度拮据，仍需核实 BF16 Gather 是否落在通信瓶颈上。

## 七、小结

把 Muon 与 MuonClip 放回 `distributed-training` 系列，我们看到了一次罕见的“算法–线性代数–分布式系统”三维协同破壁：

- **数学层面**：从逐元素 $$\ell_\infty$$ 迈向矩阵谱范数正交化，并用 5 步 BF16 Newton–Schulz 替代昂贵 SVD，把训练效率推高至约 **2×**；
- **系统层面**：用 `0.2 * sqrt(max(A, B))` 无缝兼容 AdamW 超参生态，把优化器显存砍半（`0.5×`），并在 ZeRO-1 上仅用 `≤ 1.25×` 通信代价完成 2D 矩阵重构；
- **万亿稳态层面**：用瞬态自愈的 QK-Clip 封死注意力 Logit 爆炸，让万亿参数 MoE 跑完 `15.5T` Token 全程零尖峰。

## 参考资料

1. Jingyuan Liu, Jianlin Su, Xingcheng Yao, Zhejun Jiang, Guokun Lai, Yulun Du, Yidao Qin, Weixin Xu, Enzhe Lu, Junjie Yan, Yanru Chen, Huabin Zheng, Yibo Liu, Shaowei Liu, Bohong Yin, Weiran He, Han Zhu, Yuzhi Wang, Jianzhou Wang, Mengnan Dong, Zheng Zhang, Yongsheng Kang, Hao Zhang, Xinran Xu, Yutao Zhang, Yuxin Wu, Xinyu Zhou, Zhilin Yang. *Muon is Scalable for LLM Training* (`arXiv:2502.16982v1`, Feb 2025). <https://arxiv.org/abs/2502.16982>；开源仓库：<https://github.com/MoonshotAI/Moonlight>
2. Kimi Team. *Kimi K2: Open Agentic Intelligence* (`arXiv:2507.20534v2`, Jul 2025 / Feb 2026). <https://arxiv.org/abs/2507.20534>
3. Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. *Muon: An optimizer for hidden layers in neural networks* (2024). <https://kellerjordan.github.io/posts/muon/>
