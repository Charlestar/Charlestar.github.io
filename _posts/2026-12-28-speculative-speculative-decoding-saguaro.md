---
layout: post
title: "Speculative Speculative Decoding（SSD）：把 Draft 藏进验证时间里，用异步推测缓存实现零草稿开销"
subtitle: "当普通推测解码仍卡在“草稿→验证”串行依赖里，几何扇出缓存、Saguaro 残差塑形采样与批量感知回退如何在 100% 无损前提下再提速 30%"
date: 2026-12-28
last_modified_at: 2026-12-28
author: iStar
catalog: true
series: speculative-decoding
series_order: 90
technology_year: 2026
mathjax: true
tags: [推测解码, LLM推理, GPU优化]
---

在之前的 [推测解码基础]({% post_url 2026-07-11-推测解码SpeculativeDecoding原理与实践 %})、[EAGLE]({% post_url 2026-07-18-eagle-feature-level-speculative-decoding %})、[EAGLE-3]({% post_url 2026-07-31-speculative-decoding-thinking-budget-eagle3 %})、[DFlash]({% post_url 2026-08-24-dflash-block-diffusion-speculative-decoding %}) 与 [DSpark]({% post_url 2026-11-05-dspark-confidence-scheduled-speculative-decoding %}) 中，我们沿着“提升草稿命中率 → 并行扩散发草 → 动态控制验证长度”的路线一路压榨推测解码（Speculative Decoding，SD）的速度。可只要你把一次真实推理请求放进时间轴里看，就会发现一条始终未被打破的串行死结：

**普通推测解码里，草稿阶段（Draft）和验证阶段（Verify）仍然是严格串行交替的。** 目标大模型（例如跑在 `4×H100 TP=4` 上的 70B 模型）做验证时，轻量草稿模型闲着没事干；等目标模型吐出验证结果，昂贵的 `4×H100` 又必须全员停下来干等草稿模型一个接一个把下一轮 $$K$$ 个 Token 吐出来。更糟的是，如果想靠树形推测（Tree-based SD）多砸一些草稿算力来换接受长度，目标模型一次要并行验证的候选节点数就会成倍膨胀，反而把目标侧算力与显存带宽拖慢。

由 Stanford、Princeton 与 Together AI 的 Tanishq Kumar、Tri Dao、Avner May 提出的 **[Speculative Speculative Decoding（SSD / Saguaro）](https://arxiv.org/abs/2603.03251)**（`arXiv:2603.03251v3`，2026 年 5 月；开源实现 [tanishqkumar/ssd](https://github.com/tanishqkumar/ssd)）提出了一个极具计算机体系结构美感的破局思路——**像现代 CPU 做分支预测执行一样，对“推测解码的验证结果”再做一层推测**：

**把草稿模型部署在独立的轻量硬件上（例如 `1×H100` 旁挂 `4×H100` 目标集群），在目标模型验证第 $$T$$ 轮草稿的同时，草稿模型异步并行预测这一轮最可能出现的验证结果，并提前把第 $$T+1$$ 轮的续写草稿算好放进推测缓存（Speculation Cache）。** 等目标模型算完第 $$T$$ 轮，一旦真实结果命中缓存，立刻取走现成的下一轮草稿无缝开算——**草稿延迟直接归零、目标侧零额外验证算力、输出分布 100% 与目标模型严格一致**。

本文按“**异步执行流水与加速比理论 → 几何扇出缓存（Theorem 12） → 反直觉的 Saguaro 残差塑形采样（Theorem 15） → 大 Batch 木桶效应与临界回退（Theorem 17） → CPU 算例验证与实测边界**”完整拆解 SSD 的数学原理与系统工程。

## 一、打破 Draft–Verify 串行墙：异步推测流水与理论收益

先看时间轴上的本质差异：

```text
传统同步推测解码（SD）：
Target (4×H100): [  Verify T  ][ 空等 Draft ][  Verify T+1  ][ 空等 Draft ]
Draft  (1×H100): [    空等    ][  Draft T+1 ][     空等     ][  Draft T+2 ]

异步推测的推测解码（SSD）：
Target (4×H100): [  Verify T  ][  Verify T+1 (命中零等待!)  ][  Verify T+2  ]
Draft  (1×H100): [ 预测 v^T 并并行预推缓存 S^T ][ 预测 v^{T+1} 并预推 S^{T+1} ]
```

每一轮验证结束时，目标模型返回的结果可以精确写成二元组 $$v^T = (k, t^*)$$：其中 $$k \in \{0, 1, \dots, K\}$$ 表示前 $$k$$ 个草稿 Token 被接受，$$t^*$$ 则是位置 $$k$$ 处由目标模型采样出的修正/奖励 Token（当 $$k < K$$ 时，第 $$k$$ 个草稿被拒，$$t^*$$ 采自残差分布 $$r(\cdot) \propto \max(p_{\mathrm{target}}(\cdot) - p_{\mathrm{draft}}(\cdot), 0)$$；当 $$k = K$$ 全数通过时，$$t^*$$ 直接采自位置 $$K$$ 的目标分布 $$p_{\mathrm{target}}$$）。

在目标模型验证第 $$T$$ 轮期间，草稿端挑出一组最有可能发生的验证结果集合，**批量并行地为每个候选结果 $$(k, t^*)$$ 预推下一轮草稿**，存入推测缓存 $$\mathcal{S}^T$$：

- **缓存命中（概率 $$p_{\mathrm{hit}}$$）**：真实结果 $$v^T \in \mathcal{S}^T$$，目标端立即取走预推好的 $$\mathcal{S}^T(v^T)$$ 开始第 $$T+1$$ 轮验证，整轮耗时为 $$\max(1, T_p)$$（以单次目标验证时间为单位 $$1$$，$$T_p$$ 为主推测器异步预推耗时）；
- **缓存未命中（概率 $$1 - p_{\mathrm{hit}}$$）**：目标端同步调用一个**回退推测器（Backup Speculator）**现算一轮草稿（耗时 $$T_b$$），整轮耗时为 $$1 + T_b$$。

论文 [§3.2 Theorem 7](https://arxiv.org/abs/2603.03251) 直接给出了单请求稳态下的期望加速比：

$$
\mathrm{speedup}_{\mathrm{SSD}} = \frac{p_{\mathrm{hit}} \cdot E_{\mathrm{hit}} + (1 - p_{\mathrm{hit}}) \cdot E_{\mathrm{miss}}}{p_{\mathrm{hit}} \cdot \max(1, T_p) + (1 - p_{\mathrm{hit}}) \cdot (1 + T_b)}
$$

其中 $$E_{\mathrm{hit}}$$ 与 $$E_{\mathrm{miss}}$$ 分别是命中主推测器与触发回退推测器时每轮期望生成的 Token 数。这个看似简洁的分式立刻引出两条极强的推论：

1. **严格占优性（Corollary 8）**：哪怕你什么花活都不玩，直接把主推测器和回退推测器都设为同一个标准 SD 草稿模型（$$E_{\mathrm{hit}} = E_{\mathrm{miss}} = E_{\mathrm{SD}}$$、$$T_p = T_b = T_{\mathrm{SD}}$$），只要命中率 $$p_{\mathrm{hit}} > 0$$ 且原本草稿耗时 $$T_{\mathrm{SD}} > 0$$，分母在命中分支就从 $$1 + T_{\mathrm{SD}}$$ 严格下降到 $$\max(1, T_{\mathrm{SD}})$$，**SSD 必然严格快于传统 SD**。
2. **加速比三明治界（Corollary 9）**：当异步预推能在一次验证时间内算完（$$T_p < 1$$）、配备近零延迟的快速回退（$$T_b = 0$$）且回退产出不高于主推测器（$$E_{\mathrm{miss}} \le E_{\mathrm{hit}}$$）时，SSD 相对传统 SD 的倍率被夹在一条清晰的三明治界内：

$$
(1 + T_{\mathrm{SD}}) \frac{E_{\mathrm{hit}}}{E_{\mathrm{SD}}} \, p_{\mathrm{hit}} \;\le\; \frac{\mathrm{speedup}_{\mathrm{SSD}}}{\mathrm{speedup}_{\mathrm{SD}}} \;\le\; (1 + T_{\mathrm{SD}}) \frac{E_{\mathrm{hit}}}{E_{\mathrm{SD}}}
$$

这条不等式藏着一层很容易被忽略的系统红利：**不仅白赚了把草稿延迟藏起来的 $$(1 + T_{\mathrm{SD}})$$ 倍时间收益，而且只要 $$T_p \le 1$$，草稿端就不再拖慢主线——你甚至可以趁着目标验证的空档，用更长、更强的主推测器把每轮期望产出 $$E_{\mathrm{hit}}$$ 拉高到超过传统 SD 的 $$E_{\mathrm{SD}}$$！**

更重要的是，与树形推测不同，目标模型每一轮依然**只验证一条长度为 $$K$$ 的链**，目标侧计算量零膨胀，把多算力全部消化在了廉价的异步草稿卡上。

## 二、挑战一：如何用有限预算猜中 O(KV) 的验证结果？几何扇出缓存

理论很丰满，但落地第一关非常现实：验证结果 $$v^T = (k, t^*)$$ 的可能组合共有 $$(K + 1) \cdot V$$ 种（词表 $$V \approx 128\text{K}$$，即便 $$K = 5$$ 也有超过 76 万种可能）。草稿硬件一次并行预推的批大小预算（Cache Budget）$$B$$ 通常只有几十到一百出头——**该如何把总预算 $$\sum_{k=0}^{K} F_k \le B$$ 精准砸在最可能发生的 $$(k, t^*)$$ 上？**

论文 [§4.1](https://arxiv.org/abs/2603.03251) 给出了两步极其干净的解法。

### 1. 单位置候选筛选：先剔除“绝对不可能的草稿 Token”

假设本轮送去验证的草稿序列是 $$d_0, d_1, \dots, d_{K-1}$$。如果目标模型恰好在位置 $$k < K$$ 拒绝了草稿 $$d_k$$，那么按无损推测解码的残差采样规则，$$t^*$$ 采自

$$
r_k(t) \propto \max\bigl(p_{\mathrm{target}, k}(t) - p_{\mathrm{draft}, k}(t),\, 0\bigr)
$$

注意一个关键事实：**被拒绝的那个 Token $$d_k$$，必然满足它被拒掉才进入残差采样，而在该位置上如果 $$p_{\mathrm{draft}, k}(d_k) \ge p_{\mathrm{target}, k}(d_k)$$（这正是发生拒绝的必要条件），则 $$r_k(d_k) = 0$$！** 也就是说，一旦在位置 $$k < K$$ 停下来，$$t^*$$ 绝对不可能是刚送去验证的 $$d_k$$。

因此，在位置 $$k < K$$ 分配 $$F_k$$ 个扇出槽位时，草稿模型直接从该位置的 Draft 概率分布里**剔除 $$d_k$$ 后再取前 $$F_k$$ 个最高概率 Token**；而在全数通过的末尾位置 $$k = K$$，则直接取 Draft 预测下一词的 Top-$$F_K$$。论文实测表明，仅凭这种轻巧的 Draft Logit 预测，Bonus Token 命中率最高可达 **90%**！

### 2. 跨位置预算分配：Theorem 12 的截断几何级数

接下来的问题是：预算 $$B$$ 在 $$k = 0, 1, \dots, K$$ 这 $$K+1$$ 个位置间该怎么分？均匀平分（$$F_k \equiv B / (K+1)$$）显然很浪费——如果草稿单步接受率只有 $$a_p = 0.6$$，走到第 4 步才被拒绝的概率远低于第 0 步就被拒绝的概率。

论文首先在实证中发现，单位置分配 $$F$$ 个扇出槽位时的未命中率服从清晰的幂律关系：

$$
1 - p_{\mathrm{hit}, *}(F) = \frac{1}{F^r}, \qquad r > 0
$$

同时，设每步独立接受率为 $$a_p$$，验证过程停在位置 $$k$$ 的概率为几何分布：$$P(k) = a_p^k (1 - a_p)$$（$$k < K$$），而全数通过停在末尾的概率汇集了整个右尾，为 $$P(K) = a_p^K$$。我们的目标是最小化总未命中率：

$$
\min_{F_0, \dots, F_K} \;\sum_{k=0}^{K-1} a_p^k (1 - a_p) F_k^{-r} + a_p^K F_K^{-r}
\qquad \text{s.t.} \quad \sum_{k=0}^{K} F_k = B
$$

对每个 $$F_k$$ 写拉格朗日一阶条件 $$-r P(k) F_k^{-(r+1)} + \lambda = 0$$，立刻得到 $$F_k \propto P(k)^{1/(1+r)}$$。代入 $$P(k)$$，便是论文 [§4.1 Theorem 12](https://arxiv.org/abs/2603.03251) 的核心闭式解——**带末项跃升的截断几何扇出（Geometric Fan-Out）**：

$$
F_k = F_0 \cdot a_p^{k / (1 + r)} \quad (\forall k < K), \qquad F_K = F_0 \cdot a_p^{K / (1 + r)} (1 - a_p)^{-1 / (1 + r)}
$$

这个公式的工程直觉一目了然：
- 从 $$k = 0$$ 到 $$K - 1$$，扇出数按公比 $$a_p^{1/(1+r)}$$ 逐级衰减，把宝贵的预推名额集中在更容易发生拒绝的靠前位置；
- 唯独最后一个位置 $$k = K$$ 没有 $$(1 - a_p)$$ 折扣因子，反而要乘上 $$(1 - a_p)^{-1/(1+r)} > 1$$ 补回一大块预算——因为“前 $$K$$ 个全部通过”是一个很常发生的高概率大分支！
- 在温度较高（$$T > 0$$，分布更平坦、幂律指数 $$r$$ 较小）时，几何扇出相比均匀扇出的命中率优势尤为明显。

![SSD / Saguaro 异步推测流水与截断几何扇出缓存架构](/assets/images/diagrams/ssd-saguaro-async-cache.svg){: width="960" height="556" loading="lazy" decoding="async"}

> **图注**：上方时间轴对比同步 SD（Target 与 Draft 双向串行空等，每轮耗时 $$1 + T_{\mathrm{SD}}$$）与异步 SSD（旁挂草稿卡在目标验证期间并行预推推测缓存 $$\mathcal{S}^T$$，命中后零等待进入下一轮 Verify，相同时间内由 3 轮推进至 4 轮）；下方左图展示 Theorem 12 在 $$K=5, B=36$$ 下的截断几何扇出分布 `[8, 7, 6, 4, 4, 7]`（前 5 位几何衰减、末尾 $$k=5$$ 跃升兜住全过分支），右图展示目标端依据结果 $$v^T=(k,t^*)$$ 查表命中直通或未命中触发批量感知回退的完整路径。

## 三、挑战二：接受率与命中率的隐秘拉锯——Saguaro Sampling

这是整篇 SSD 论文里最令人拍案叫绝的发现（论文 [§4.2](https://arxiv.org/abs/2603.03251)）。

按直觉，大家都以为草稿分布 $$p_{\mathrm{draft}}$$ 离目标分布 $$p_{\mathrm{target}}$$ 越近越好。但放进 SSD 的缓存机制里一算，会撞上一堵反直觉的墙：**假如草稿模型在最热门的 Top-$$F$$ 候选词上押得非常准甚至略有高估（$$p_{\mathrm{draft}}(t) \ge p_{\mathrm{target}}(t)$$），一旦发生拒绝，这些已经被提前算好放进缓存的 Top-$$F$$ 词在残差 $$\max(p_{\mathrm{target}}(t) - p_{\mathrm{draft}}(t), 0)$$ 里全部归零！** 于是残差分布的所有概率质量全被挤到了缓存**没覆盖**的冷门长尾词上，导致每次拒绝必发缓存未命中（Cache Miss）！

怎么破解这个死结？作者提出 **Saguaro Sampling（Definition 14）**：记草稿在当前位置的原始 logits 为 $$z$$，将其排名前 $$F$$（即打算放进推测缓存的集合 $$\mathrm{top}_F(z)$$）的未归一化概率统一乘上一个缩放常数 $$C \in [0, 1]$$，构成新的草稿分布：

$$
p_{\mathrm{draft}}^{(C)}(t) = \sigma_{F, C}(z)_t \propto \begin{cases} C \cdot \exp(z_t), & t \in \mathrm{top}_F(z) \\ \exp(z_t), & \text{otherwise} \end{cases}
$$

这一构造把两条互补的数学性质严丝合缝地拼在了一起：

1. **绝对 100% 无损（承自标准推测解码定理，论文 §2.1 & §3.1）**：标准推测解码的接受–残差校验定理对**任意合法草稿概率分布 $$q$$** 都保证最终边际输出严格等于 $$p_{\mathrm{target}}$$：

   $$
   P_{\mathrm{out}}(t) = \min\bigl(p_{\mathrm{target}}(t),\, q(t)\bigr) + \bigl(1 - \alpha\bigr)\,\frac{\max\bigl(p_{\mathrm{target}}(t) - q(t),\, 0\bigr)}{\sum_{u} \max\bigl(p_{\mathrm{target}}(u) - q(u),\, 0\bigr)} = p_{\mathrm{target}}(t)
   $$

   （当 $$q = p_{\mathrm{target}}$$ 时拒绝概率 $$1 - \alpha = 0$$，不进入残差分支）。只要 $$q = p_{\mathrm{draft}}^{(C)}$$ 仍是合法概率分布（特别地，取边界 $$C = 0$$ 时需满足 $$F < V$$ 以避免归一化分母为零），Saguaro Sampling 就绝不破坏目标模型的精确分布！
2. **$$C \to 0$$ 时缓存命中率单调递增（论文 [Theorem 15](https://arxiv.org/abs/2603.03251) 严格证明的核心性质）**：刻意压低 $$\mathrm{top}_F(z)$$ 上的草稿概率 $$q(t)$$ 后，那些原本因为 $$q(t) \ge p_{\mathrm{target}}(t)$$ 而被挤出残差的头部高频词，现在变成 $$p_{\mathrm{target}}(t) \gg q(t)$$——**残差概率质量被精准“吸”回了缓存所覆盖的 Top-$$F$$ 集合中！**

这本质上是在 **Token 接受率**（$$\alpha = 1 - \frac{1}{2}\lVert p_{\mathrm{target}} - q \rVert_1$$）与 **缓存命中率**（$$p_{\mathrm{hit}}$$）之间打开了一根全新的连续调节旋钮 $$C$$：稍微牺牲一点点单步接受率（当草稿从头采出 $$t$$ 时的通过率略降），换来拒绝后残差命中率的大幅跳升，只要缓存未命中的同步等待代价远大于这一点接受率折损，端到端吞吐与延迟就会净赚一大截。

## 四、挑战三：大 Batch 下的木桶坍缩与临界批量回退

以上都在单请求（$$b = 1$$）下推导。可一旦放到线上多并发服务的批大小 $$b > 1$$ 场景里，异步推测立刻面临严重的**全批同步木桶效应（Straggler Bottleneck）**（论文 [§4.3](https://arxiv.org/abs/2603.03251)）。

由于常规推理引擎按统一批（Lockstep Batch）同步执行目标验证与回退草稿，只要批次里 **哪怕只有 1 条请求发生缓存未命中**，整批 $$b$$ 条请求都得停下来等回退推测器跑完。假设各条请求的命中相互独立，全批命中的概率会随批大小 $$b$$ 指数坍缩为 $$p_{\mathrm{hit}}^b$$！论文 [Corollary 16](https://arxiv.org/abs/2603.03251) 给出批量加速比公式：

$$
\mathrm{speedup}(b) = \frac{p_{\mathrm{hit}} E_{\mathrm{hit}} + (1 - p_{\mathrm{hit}}) E_{\mathrm{miss}}}{p_{\mathrm{hit}}^b \max(1, T_p) + (1 - p_{\mathrm{hit}}^b)(1 + T_b)} \xrightarrow{b \to \infty} \frac{p_{\mathrm{hit}} E_{\mathrm{hit}} + (1 - p_{\mathrm{hit}}) E_{\mathrm{miss}}}{1 + T_b}
$$

举个直观数字：就算单条命中率高达 $$p_{\mathrm{hit}} = 0.85$$，当批大小 $$b = 16$$ 时，全批同时命中的概率只剩 $$0.85^{16} \approx 7.4\%$$——也就是说 **92.6% 的轮次都会触发回退分支**！此时如果你还傻傻地在回退分支里同步跑一个耗时 $$T_b = 0.5$$ 的神经网络草稿，分母就几乎永远被锁死在 $$1 + T_b = 1.5$$，辛辛苦苦并行预推出来的零延迟红利瞬间化为乌有！

**论文 [Theorem 17](https://arxiv.org/abs/2603.03251) 给出了精准的临界批大小（Critical Batch Size $$b^*$$）切换策略：**

- 设两种可选回退策略：
  - **高准确慢回退（Slow Backup）**：例如现跑一轮神经草稿，耗时 $$T_{\mathrm{slow}} > 0$$、期望产出较高（$$E_{\mathrm{slow}}$$）；
  - **近零延迟快回退（Fast Backup）**：例如极廉价的 N-gram / 后缀匹配甚至直接补零开销占位草稿，耗时 $$T_{\mathrm{fast}} \approx 0$$、期望产出较低（$$E_{\mathrm{fast}}$$，至少产出 1 个目标模型自身给出的 Token）。
- **当 $$b < b^*$$ 时**：全批命中概率还不低，偶尔未命中时用慢回退保住 $$E_{\mathrm{slow}}$$ 更划算；
- **当 $$b \ge b^*$$ 时**（自临界点 $$b^*$$ 起快回退开始追平或反超慢回退）：未命中已成常态，但注意**每轮里仍然有高达 $$p_{\mathrm{hit}}$$ 比例的请求是命中缓存的**（分子里的权重是单条命中率 $$p_{\mathrm{hit}}$$，而不是 $$p_{\mathrm{hit}}^b$$！）。此时立刻切换为近零延迟的快回退（$$T_b \approx 0$$），让未命中的少数请求不再拖慢整批节奏，分母瞬间从 $$1 + T_{\mathrm{slow}}$$ 砸回 $$1$$，而占大头的命中请求继续享受 $$E_{\mathrm{hit}}$$ 的高产出！

哪怕到了大批量场景，这种批量感知的快回退策略依然能比强 SD 基线再快 **20%**。

## 五、可执行 CPU 算例：验证几何扇出、Saguaro 无损塑形与临界批大小

下面这段可在本地 CPU 上直接运行的 JavaScript 算例，依次复现并数值验证 SSD 的三大数学核心：
1. **Theorem 12 截断几何扇出 vs 均匀扇出**：在幂律未命中模型下，验证含末尾跃升项的几何扇出在相同预算 $$B$$ 下显著降低整体未命中率；
2. **Definition 14 & Theorem 15 Saguaro Sampling**：验证在 $$C$$ 从 `1.0` 降至 `0.15` 的过程中，**(a) 边际采样分布与目标分布 $$p_{\mathrm{target}}$$ 的最大误差恒小于 `1e-12`（100% 无损）**，同时 **(b) 拒绝后的残差缓存命中率严格单调递增**；
3. **Theorem 7 / Corollary 16 / Theorem 17 批量加速比与临界批大小 $$b^*$$**：计算 $$b = 1 \dots 20$$ 下的加速比曲线，精确定位慢神经回退与近零延迟快回退的交叉拐点 $$b^*$$。

<!-- example: ssd-saguaro-core -->
```javascript
// 1) Theorem 12: Geometric fan-out allocation vs uniform fan-out under power-law miss rate 1 / F^r
function allocateGeometricFanOut({ K, budget, acceptRate, powerR }) {
  const weights = [];
  for (let k = 0; k < K; k += 1) {
    weights.push(Math.pow(acceptRate, k / (1 + powerR)));
  }
  // Last slot k = K aggregates all-accepted tail probability a_p^K (no (1 - a_p) factor).
  weights.push(Math.pow(acceptRate, K / (1 + powerR)) * Math.pow(1 - acceptRate, -1 / (1 + powerR)));

  const wSum = weights.reduce((a, b) => a + b, 0);
  const continuous = weights.map(w => (budget * w) / wSum);

  // Integer projection with at least 1 slot per position and exact total = budget.
  const floorAlloc = continuous.map(v => Math.max(1, Math.floor(v)));
  let remaining = budget - floorAlloc.reduce((a, b) => a + b, 0);
  const order = continuous
    .map((v, idx) => ({ idx, frac: v - Math.floor(v) }))
    .sort((a, b) => b.frac - a.frac);
  while (remaining > 0) {
    for (const item of order) {
      if (remaining <= 0) break;
      floorAlloc[item.idx] += 1;
      remaining -= 1;
    }
  }
  while (remaining < 0) {
    const widest = floorAlloc.reduce((best, val, idx) => (val > floorAlloc[best] ? idx : best), 0);
    floorAlloc[widest] -= 1;
    remaining += 1;
  }
  return { continuous, integer: floorAlloc };
}

function expectedCacheHitRate({ fanOut, acceptRate, powerR }) {
  const K = fanOut.length - 1;
  let missProb = 0;
  for (let k = 0; k <= K; k += 1) {
    const stopProb = k < K ? Math.pow(acceptRate, k) * (1 - acceptRate) : Math.pow(acceptRate, K);
    missProb += stopProb * Math.pow(fanOut[k], -powerR);
  }
  return 1 - missProb;
}

const fanOutDemo = (() => {
  const K = 5;
  const budget = 36;
  const acceptRate = 0.72;
  const powerR = 0.65;
  const uniform = new Array(K + 1).fill(budget / (K + 1));
  const geom = allocateGeometricFanOut({ K, budget, acceptRate, powerR });
  return {
    uniform,
    geomInteger: geom.integer,
    uniformHitRate: Number(expectedCacheHitRate({ fanOut: uniform, acceptRate, powerR }).toFixed(4)),
    geomHitRate: Number(expectedCacheHitRate({ fanOut: geom.integer, acceptRate, powerR }).toFixed(4)),
  };
})();

// 2) Definition 14 & Theorem 15: Saguaro Sampling exact lossless check + monotonic residual hit rate
function softmax(logits) {
  const maxZ = Math.max(...logits);
  const exps = logits.map(z => Math.exp(z - maxZ));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}

function saguaroDraftProbs(draftLogits, topFIndices, C) {
  const topSet = new Set(topFIndices);
  const maxZ = Math.max(...draftLogits);
  const weights = draftLogits.map((z, i) => (topSet.has(i) ? C : 1) * Math.exp(z - maxZ));
  const sum = weights.reduce((a, b) => a + b, 0);
  return weights.map(w => w / sum);
}

function analyzeSaguaroPoint(targetProbs, draftLogits, topFIndices, C) {
  const q = saguaroDraftProbs(draftLogits, topFIndices, C);
  const topSet = new Set(topFIndices);

  let acceptRate = 0;
  const residualUnnorm = targetProbs.map((pt, i) => {
    acceptRate += Math.min(pt, q[i]);
    return Math.max(pt - q[i], 0);
  });
  const rejectMass = residualUnnorm.reduce((a, b) => a + b, 0);

  // Exact speculative decoding marginal distribution: P_out(i) = min(p_i, q_i) + (1 - alpha) * r_i
  const marginalOut = targetProbs.map((pt, i) => {
    const r = rejectMass > 0 ? residualUnnorm[i] / rejectMass : 0;
    return Math.min(pt, q[i]) + (1 - acceptRate) * r;
  });
  const maxDistributionError = Math.max(
    ...marginalOut.map((pm, i) => Math.abs(pm - targetProbs[i])),
  );

  // Conditional probability that the bonus token sampled from residual falls in cached top-F set
  const residualHitRate = rejectMass > 0
    ? residualUnnorm.reduce((acc, rv, i) => acc + (topSet.has(i) ? rv : 0), 0) / rejectMass
    : 1;

  return {
    C,
    acceptRate: Number(acceptRate.toFixed(4)),
    residualHitRate: Number(residualHitRate.toFixed(4)),
    maxDistributionError,
  };
}

const saguaroSweep = (() => {
  // Toy vocab of 8 tokens; draft aligns closely with target overall, with mild over-confidence
  // on top-2 tokens and a heavier tail surprise at token 3.
  const targetProbs = softmax([2.1, 1.9, 1.35, 1.45, 0.7, 0.4, 0.1, -0.3]);
  const draftLogits = [2.25, 2.05, 1.3, 0.55, 0.65, 0.35, 0.05, -0.35];
  const topFIndices = [0, 1, 2]; // Top-3 cached bonus candidates
  return [1.0, 0.7, 0.5, 0.35, 0.15].map(C =>
    analyzeSaguaroPoint(targetProbs, draftLogits, topFIndices, C),
  );
})();

// 3) Theorem 7, Corollary 16 & Theorem 17: Batch speedup & critical batch size b*
function ssdBatchSpeedup({ batchSize, pHit, eHit, eMiss, tPrimary, tBackup }) {
  const allHitProb = Math.pow(pHit, batchSize);
  const numerator = pHit * eHit + (1 - pHit) * eMiss;
  const denominator = allHitProb * Math.max(1, tPrimary) + (1 - allHitProb) * (1 + tBackup);
  return numerator / denominator;
}

const batchCrossover = (() => {
  const pHit = 0.88;
  const eHit = 4.2;
  const tPrimary = 0.85; // hidden inside target verify latency (1.0)
  // Standard synchronous SD baseline (draft time T_SD = 0.45, expected tokens E_SD = 3.8)
  const sdBaseline = 3.8 / (1 + 0.45);
  // Slow neural backup vs near-zero-latency fast backup
  const slowCfg = { pHit, eHit, eMiss: 3.8, tPrimary, tBackup: 0.45 };
  const fastCfg = { pHit, eHit, eMiss: 1.4, tPrimary, tBackup: 0.02 };

  let criticalBatchSize = null;
  const curve = [];
  for (let b = 1; b <= 20; b += 1) {
    const slow = ssdBatchSpeedup({ batchSize: b, ...slowCfg });
    const fast = ssdBatchSpeedup({ batchSize: b, ...fastCfg });
    if (criticalBatchSize === null && fast > slow) criticalBatchSize = b;
    curve.push({
      b,
      slowSpeedup: Number(slow.toFixed(3)),
      fastSpeedup: Number(fast.toFixed(3)),
      gainOverSdAtBest: Number((Math.max(slow, fast) / sdBaseline).toFixed(3)),
    });
  }
  return { sdBaseline: Number(sdBaseline.toFixed(3)), criticalBatchSize, curve };
})();
```

把这三组局部 CPU 数值结果（仅验证数学恒等式与模型公式，不代表 H100 真实时延）摊开来看，物理机制立刻透明：

1. **几何扇出分配**（$$K = 5, B = 36, a_p = 0.72, r = 0.65$$）：均匀分配是 `[6, 6, 6, 6, 6, 6]`（命中率 `0.6880`），而 Theorem 12 给出的截断几何整数解是 **`[8, 7, 6, 4, 4, 7]`**（命中率 **`0.6977`**）——前五位按概率逐级递减，末尾 $$k = 5$$ 骤然回升至 7 个槽位兜住“全数通过”的大概率尾分支，不花一分额外算力就抬高了缓存命中率；
2. **Saguaro Sampling 扫描**：当 $$C = 1.0$$（原始草稿分布）时，由于草稿在 Top-2 词上略微高估，拒绝后的残差质量几乎全部漏向缓存外的长尾词（残差命中率仅 `4.06%`）；随着 $$C$$ 从 `1.0` 依次降至 `0.7 → 0.5 → 0.35 → 0.15`，**拒绝后的残差缓存命中率严格单调攀升直至 `100%`**，同时对每一个 $$C$$，精确边际输出分布与 $$p_{\mathrm{target}}$$ 的最大误差都稳稳控制在浮点精度 `1e-16` 级别——真正做到“只调命中率，绝不损分布”；
3. **临界批大小 $$b^* = 2$$**：在 $$p_{\mathrm{hit}} = 0.88$$ 的简化定常命中模型（此处固定 $$p_{\mathrm{hit}}$$，忽略论文 Definition 6 中主推测命中率 $$p_{\mathrm{hit,p}}$$ 与回退路径命中率 $$p_{\mathrm{hit,b}}$$ 的差异）下，算例实算得临界批大小恰好为 **$$b^* = 2$$**——仅在 $$b = 1$$ 时慢神经回退凭借更高的 $$E_{\mathrm{miss}}$$ 以 `3.939 > 3.855` 占优，自 $$b = 2$$ 起近零延迟快回退（$$T_b = 0.02$$）即以 `3.847 > 3.769` 反超；随着 $$b$$ 增大，全批命中概率 $$p_{\mathrm{hit}}^b$$ 从 $$b = 2$$ 时的 `0.774` 持续衰减至 $$b = 16\text{–}20$$ 时的 `0.13–0.08`，快回退将分母牢牢压在 `1.02` 附近，即便到 $$b = 20$$ 依然保持同步 SD 基线 `1.448×` 的加速优势！

## 六、论文实测表现与工程落地边界

在论文 [§1、§5 与 Appendix F](https://arxiv.org/abs/2603.03251) 的真实 GPU 评测中，作者构建了端到端异步推理框架 **Saguaro**，在 Llama-3.1-70B（`4×H100 TP=4` 目标）+ Llama-3.2-1B（`1×H100` 异步草稿）以及 Qwen-3 系列模型上，横跨 Alpaca、GSM8K、UltraFeedback、HumanEval 四个数据集，对比了 SGLang、vLLM 与 EAGLE-3 等最强同步 SD 基线：

- **延迟与速度**：在同等无损精度下，Saguaro 平均比最强同步推测解码基线再快 **30%**，相比标准自回归解码最高加速达 **5×**；
- **大批量韧性**：配合批量感知的快速回退机制，在较大批大小下依然保持相对 SD 基线 **20%** 的稳定优势；
- **硬件帕累托前沿**：即便把旁挂的那张草稿 GPU 算入总硬件资源（如 `5×H100` vs `4×H100`），SSD 依然把延迟–吞吐帕累托前沿整体向外推进了一大步。

不过，把 SSD 搬进真实生产集群前，必须看清它的三道**工程适用边界**：

1. **草稿端延迟需满足 $$T_p \le 1$$ 与独立硬件供给**：异步隐藏的前提是“草稿并行预推一个缓存批次的总时间不超过一次目标验证时间”。如果目标模型本身很轻（例如小参数量单卡部署，验证极快）或者没有富余的旁挂 GPU / 独立 SM 切片，草稿预推就会反过来变成瓶颈（$$\max(1, T_p) = T_p > 1$$）。
2. **分支 KV Cache 与跨卡异步协调开销**：草稿端需要在一轮内批量预推 $$B$$ 条共享不同前缀长度 $$k$$ 的续写分支，并做好分支 KV Cache 回收、跨进程/跨卡低延迟消息同步与过期缓存作废；这比传统单机同步 SD 明显增加了运行时复杂度。
3. **极端吞吐满载区（超大并发 Compute-bound）**：当在线服务为了压低单 Token 成本把批大小推到极高、目标模型自身已进入纯算力受限区时，所有推测解码方案（包括 SSD）的边际吞吐收益都会收窄；SSD 最耀眼的战场依然是**低延迟敏感的交互式推理、代码补全、长链条 Agent 思考以及中低批量高 SLA 场景**。

## 七、小结：推测解码的四维演进图谱

把 SSD 放回整个 `speculative-decoding` 系列里，我们刚好能看到推测解码演进的四条清晰坐标轴：

| 演进维度 | 代表工作 | 解决的核心瓶颈 |
| --- | --- | --- |
| **草稿质量轴** | [EAGLE]({% post_url 2026-07-18-eagle-feature-level-speculative-decoding %}) / [EAGLE-3]({% post_url 2026-07-31-speculative-decoding-thinking-budget-eagle3 %}) | 用特征层轻量预测头拉高草稿接受率 $$a_p$$ |
| **草稿并行轴** | [DFlash]({% post_url 2026-08-24-dflash-block-diffusion-speculative-decoding %}) | 用块扩散一次性并行吐出 $$K$$ 个草稿 Token，削减草稿串行步数 |
| **动态预算轴** | [DSpark]({% post_url 2026-11-05-dspark-confidence-scheduled-speculative-decoding %}) | 按实时置信度动态截断验证窗口（验证长度），减少无效验证浪费 |
| **异步流水轴** | **SSD / Saguaro（本文）** | **彻底拆除 Draft–Verify 串行依赖，用几何扇出缓存 + Saguaro 采样 + 临界回退将草稿延迟归零** |

尤为迷人的是，SSD 的“异步预推 + 缓存塑形”思想与前三条轴几乎正交——无论你手里用的是独立小模型、EAGLE 头还是块扩散草稿器，只要它能吐出草稿分布并并行预推续写，都可以放进 SSD 的异步推测缓存框架里，把最后一段原本只能干等的草稿时间彻底藏进目标验证之中。

## 参考资料

1. Tanishq Kumar, Tri Dao, Avner May. *Speculative Speculative Decoding* (`arXiv:2603.03251v3`, May 2026). <https://arxiv.org/abs/2603.03251>
2. Saguaro / SSD 官方开源仓库：<https://github.com/tanishqkumar/ssd>
