---
layout: post
title: "FlashInfer Sorting-Free Sampling：无需显式排序的 GPU 采样"
subtitle: "从目标分布到 Dual Pivot Rejection Sampling"
date: 2026-05-24 12:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 80
technology_year: 2025
mathjax: true
tags: [GPU优化, FlashInfer, LLM推理]
---

大模型每生成一个 token，最后都要从词表分布中选出一个索引。Greedy decoding 只取最大值；随机生成则常先应用 temperature、top-k、top-p 或 min-p，再按剩余概率采样。

这一步看似比 Transformer 前向小得多，却处在每个 decode step 的串行路径上。词表可能有十几万项，动态 batch 中每个请求的过滤参数又不同。如果实现先对整行 logits 排序、累计、mask、恢复原顺序并再次采样，中间读写和 kernel launch 会成为可见开销。

FlashInfer 的 Sorting-Free Sampling 换了一个视角：**采样最终只需要一个服从过滤后分布的 token，并不需要完整的有序词表。** 它通过 inverse transform sampling、rejection sampling 与双 pivot 收缩，在一个 fused kernel 内找到合法样本，避免显式全排序。

这篇文章从分布语义出发，逐步推导算法为什么正确、dual pivot 为什么收敛，再讨论 GPU 实现、随机数状态和服务集成。

## 采样流水线究竟在计算什么

模型对词表中的 $$V$$ 个候选 token 输出未归一化打分（logits）$$z_i$$。应用温度系数 $$T > 0$$（$$T \to 0^+$$ 趋近于贪心解码）后得到概率分布：

$$
p_i
= \frac{\exp(z_i/T)}{\sum_j\exp(z_j/T)}
$$

随后过滤器定义一个允许集合 $$S$$，最终目标分布为：

$$
\tilde p_i
=
\begin{cases}
\dfrac{p_i}{\sum_{j\in S}p_j}, & i\in S\\
0, & i\notin S
\end{cases}
$$

Sampling kernel 的合同是从 $$\tilde p$$ 采出一个 token。排序只是一种构造 $$S$$ 的手段，并不是输出要求。

### Top-k

令 $$S_k$$ 是概率最大的 $$k$$ 个 token：

$$
S_k=\operatorname{TopK}(p,k)
$$

最终只在 $$S_k$$ 内按原概率比例采样。$$k=1$$ 等价于 greedy 的候选集合，$$k=V$$ 则不做过滤。

### Top-p

将 $$V$$ 个概率按从大到小排列，记 1-indexed 顺序统计量为：

$$
p_{(1)}\ge p_{(2)}\ge\cdots\ge p_{(V)}
$$

Top-p（nucleus sampling，核采样）取累计概率首次达到阈值 $$p_{\text{nucleus}}$$ 的最小前缀：

$$
m
= \min\left\{r:\sum_{j=1}^{r}p_{(j)}\ge p_{\text{nucleus}}\right\}
$$

$$
S_p=\{(1),\ldots,(m)\}
$$

分布尖锐时候选很少，分布平坦时需要更多 token。

### Min-p

Min-p 不看累计和，而是相对最大概率设置动态门槛（$$p_{\text{base}} \in (0, 1]$$）：

$$
S_{\text{min-p}}
= \{i:p_i\ge p_{\text{base}}\cdot \max_j p_j\}
$$

它随本轮最大概率线性缩放，与 top-p 的累计核语义不同。

## Top-k 与 top-p 的组合顺序会改变分布

常见的 `top_k_first` 语义是：

1. 先保留 top-k；
2. 将这 $$k$$ 项重新归一化，再计算累计概率并应用 top-p；
3. 对最终集合归一化采样。

`joint` 则不在中间重新归一化，而是直接在原始概率上同时要求候选满足 top-k 与 top-p 条件（即在 rejection 每一轮联合检验两个过滤条件）。两者的候选集合并不总是相同，因此服务配置、回归测试和缓存 key 都应记录 `filter_apply_order`，而不能只记录 $$k, p$$ 两个参数。

用一个简单的 4-token 分布对比就能看清差别：

```text
token: A    B    C    D
prob : .40  .30  .20  .10
```

取 `top-k = 2`、`top-p = 0.5`：

- **`top_k_first`**：先保留 top-2 得到 `{A: 0.40, B: 0.30}`（总和 0.70），重新归一化为 `{A: 4/7 ≈ 0.571, B: 3/7 ≈ 0.429}`；此时仅 A 的概率就已经超过 `0.5`，最终**只保留 `{A}`**。
- **`joint`**（基于原始概率联合过滤）：top-2 为 `{A, B}`；原始分布上 A 单独为 `0.40 < 0.5`，加上 B 后达到 `0.70 >= 0.5`，因此 top-p 同样为 `{A, B}`，最终**保留 `{A, B}`**（再按 `4/7` 与 `3/7` 归一化采样）。

可见即便 $$k$$ 和 $$p$$ 完全相同，是否先做归一化也会直接改变可采集合与最终分布。

## 传统排序路径为什么昂贵

下面的伪码明确采用 `top_k_first`：输入是一行合法的归一化概率，$$1\le k\le V$$，$$0<\text{top\_p}\le1$$。先把 Top-k 集合归一化，再保留累计质量首次达到或超过阈值的最小前缀：

```python
sorted_probs, sorted_idx = sort(probs, descending=True)
keep_k = arange(vocab_size) < top_k
p_k = where(keep_k, sorted_probs, 0)
p_k = p_k / p_k.sum()
cumulative = cumsum(p_k)
previous_cumulative = concatenate([zeros(1), cumulative[:-1]])
mask = keep_k & (previous_cumulative < top_p)
if top_p == 1:
    mask = keep_k
filtered = where(mask, p_k, 0)
sampled_sorted_index = multinomial(filtered)
token_id = sorted_idx[sampled_sorted_index]
```

比较的是当前 token **之前**的累计概率，因此跨过阈值的那个 token 仍会保留。例如不做 Top-k 截断时，`[.4, .3, .2, .1]` 在 `top_p=.6` 下应保留 A、B，最终概率为 `4/7`、`3/7`；若误用 `cumsum <= top_p`，就会只留下 A，改变采样分布。`top_p=1` 分支表示不做 nucleus 截断，也避免累计浮点误差影响这个边界。

这个示意实现直接把采样得到的排序位置映射回 token ID，不必恢复整张词表 mask；只有在需要输出原词表顺序的过滤概率时才做逆映射。上述伪码对应的是 `top_k_first` 语义，边界同分（ties）行为以及 `joint` 模式的具体规则，实际接入时应结合 FlashInfer 的[采样算法说明](https://flashinfer.ai/2025/03/10/sampling.html)与[组合采样接口](https://docs.flashinfer.ai/generated/flashinfer.sampling.top_k_top_p_sampling_from_probs.html)核对。

对词表大小 $$V$$，全排序通常需要 $$O(V\log V)$$ 工作以及多轮全局内存交换。即使 radix sort 的渐进形式不同，它仍会为了得到完整顺序搬运远多于“一个样本”所需的数据。

GPU 上额外问题包括：

- 小 batch 时可并行的 row 数少；
- sort、cumsum、mask 与 multinomial 之间有多个 launch；
- 中间 tensor 多次写入 HBM；
- 每请求不同 $$k,p$$ 造成动态控制；
- 每步都在 latency-critical decode path 重复。

Sorting-free 的目标不是证明排序永远慢，而是让采样成本更接近“扫描并选一个 token”，而不是“把整个词表排好再选一个 token”。

## 不带过滤时：inverse transform sampling

无过滤的类别分布采样（categorical sampling）可以直接通过累积分布函数（CDF）反演完成。先生成均匀随机数：

$$
u\sim \operatorname{Uniform}(0,1)
$$

按 0-indexed token ID（$$0, \dots, V-1$$）定义前缀和（prefix sum）：

$$
F_j=\sum_{i=0}^{j}p_i
$$

找到第一个满足 $$F_j>u$$ 的位置 $$j$$。该位置对应的半开区间 $$[F_{j-1}, F_j)$$（记 $$F_{-1}=0$$）长度恰好为 $$p_j$$，且严格大于号自动跳过所有 $$p_j=0$$ 的项，因此：

$$
\Pr(\text{sample}=j)=p_j
$$

在 GPU 上，FlashInfer 让一个 thread block 处理一条概率分布，借助 CUB（CUDA UnBound，NVIDIA 并行原语库）的 block reduce/scan 原语并行求和。当词表长度 $$V$$ 大于单次处理的 tile 时，按块顺序扫描：

```text
running_sum = 0
for tile in vocabulary:
    tile_sum = reduce(tile.probs)
    if running_sum + tile_sum > u:
        block_scan(tile) -> locate exact token
        return token
    running_sum += tile_sum
```

一旦累计质量跨过 $$u$$ 即可提前终止，不必每次都扫描完整词表。

## 如何在不知道 top-k 边界时拒绝错误样本

Top-k 采样的难点在于：不排序时，第 $$k$$ 大概率的阈值 $$\tau_k$$ 是未知的。FlashInfer 的思路是动态维护并逐步抬高一个下界阈值 pivot $$\tau$$。

每一轮只在所有满足 $$p_i > \tau$$ 的候选 token 中按原概率比例做逆变换采样（实现中只需把均匀随机数缩放到 $$u \cdot S(\tau)$$，其中 $$S(\tau)=\sum_{i:p_i>\tau} p_i$$ 可在上一轮归约校验时顺带算出，无需额外遍历归一化）。抽到样本 $$j$$ 后检验它是否合法：若属于目标集合，直接接受并返回；否则把它的概率 $$p_j$$ 设为新的更高 pivot，下一轮自动排除所有不高于 $$p_j$$ 的 token。

```text
round 1: pivot = 0
         在全部 token 中采样 -> 抽到非 top-k r1

round 2: pivot = p[r1]
         只在 p_i > pivot 中采样 -> 抽到非 top-k r2

round 3: pivot = p[r2]
         候选继续缩小 -> 抽到 top-k j -> accept
```

不同过滤器只需替换合法性判定：
- **Top-k**：统计严格大于当前 pivot $$\tau = p_j$$ 的 token 数量，少于 $$k$$ 个即接受；
- **Top-p**：计算严格大于当前 pivot $$\tau = p_j$$ 的累计质量 $$q = \sum_{i:p_i>\tau} p_i$$；若 $$q \ge p_{\text{nucleus}}$$，说明前序概率之和已达到阈值、当前样本在 nucleus 之外，予以拒绝；若 $$q < p_{\text{nucleus}}$$，则样本落在所需的最小前缀内，予以接受；
- **Min-p**：直接检查 $$p_j \ge p_{\text{base}} \cdot \max_i p_i$$。

这些迭代轮次全部融合在单个 CUDA kernel 内完成，避免了 CPU 反复发起多轮 kernel launch。

## 拒绝采样为什么不会改变 top-k 分布

为了看清核心机理，下面在有限词表、已排除零概率项、$$1 \le k \le V$$ 且 top-k 边界没有同分（ties）的设定下做推导（边界同分需要结合后文的 tie-break 规则处理）。在这一前提下，任何被拒绝的样本都严格低于第 $$k$$ 大概率，因此抬高 pivot 永远不会误删真正的 top-k 候选。

设真正的 top-k 集合为 $$T$$，其总概率质量为：

$$
Z=\sum_{j\in T}p_j
$$

在当前 pivot $$\tau$$ 下，仍可能被抽到的非 top-k 质量记作：

$$
W(\tau)
= \sum_{r\notin T,\ p_r>\tau}p_r
$$

总可采质量为：

$$
S(\tau)=Z+W(\tau)
$$

对任意 $$j\in T$$，本轮直接抽中并接受它的概率是 $$p_j/S(\tau)$$；抽到坏样本 $$r \notin T$$ 时将其拒绝、把 pivot 抬高到 $$p_r$$ 并进入下一轮。设从当前阈值 $$\tau$$ 出发最终返回 $$j$$ 的概率为 $$Q_j(\tau)$$，则满足递推关系：

$$
Q_j(\tau)
= \frac{p_j}{S(\tau)}
+ \sum_{r\notin T,\ p_r>\tau}
\frac{p_r}{S(\tau)}Q_j(p_r)
$$

当 $$\tau$$ 增大到不低于所有非 top-k 概率时，剩余坏质量 $$W(\tau)=0$$、$$S(\tau)=Z$$，边界情形直接给出 $$Q_j(\tau)=p_j/Z$$。由于每次拒绝都会使 pivot 严格增大（$$p_r > \tau$$），顺着有限个坏概率值从大到小反向归纳，将 $$Q_j(p_r)=p_j/Z$$ 代入递推式即得唯一解：

$$
Q_j(\tau)
= \frac{p_j}{S(\tau)}
+ \frac{W(\tau)}{S(\tau)}\frac{p_j}{Z}
= \frac{p_j}{S(\tau)}\left(1+\frac{W(\tau)}{Z}\right)
= \frac{p_j}{Z}
$$

因此，最终输出分布精确等于 top-k 集合内按原概率重新归一化后的分布。被拒绝的轮次只增加计算量，不会给被排除的 token 漏出任何最终概率。

这也解释了正确性验证的核心准则：sorting-free sampler 与 sorting reference 应当服从完全相同的目标分布，但即使使用相同的随机种子（seed），两者的逐 token 输出也不必一致——因为两类算法消耗随机数的方式和次数不同。

## 单 pivot 的尾延迟问题

单 pivot 方案在常见分布上通常几轮就能收敛，但在最坏情况下，它的轮数上界随词表规模 $$V$$ 线性增长：在前述无同分前提下，每次拒绝至少淘汰当前这个非 top-k 项，至多经历 $$V-k$$ 次拒绝后再接受 1 次，最坏需要 $$V-k+1$$ 轮。对于十几万词表的大模型，如果连续抽到仅比当前 pivot 略高的尾部坏 token，搜索区间会收缩得非常缓慢。

这会导致平均 kernel latency 看起来很理想，少数请求却因为多轮重试拖出长尾，直接拉高 TPOT（单 token 生成延迟）的 P99。在线 serving 系统对尾延迟非常敏感。

为此，FlashInfer v0.2.3 引入了 Dual Pivot Rejection Sampling（双枢轴拒绝采样），通过增加第二个中点 pivot，确保每一次拒绝都能把搜索区间大幅折半。

## Dual Pivot 怎样收缩范围

先定义一个随阈值 $$x$$ 单调不减（从 0 跃变到 1）的合法性指示函数 $$f(x)$$：

- 对 top-k：$$f(x) = \mathbf{1}\!\left[\lvert\{i : p_i > x\}\rvert < k\right]$$（严格高于 $$x$$ 的候选不足 $$k$$ 个）；
- 对 top-p：$$f(x) = \mathbf{1}\!\left[\sum_{i:p_i>x} p_i < p_{\text{nucleus}}\right]$$（严格高于 $$x$$ 的累计概率低于核阈值）。

算法维护一对概率上下界：

$$
\text{low}\leftarrow 0,\qquad \text{high}\leftarrow\max_i p_i
$$

如果初始就有 $$f(0)=1$$（说明全部正概率 token 本身都合法，无需过滤），第一轮采样出的任意正概率 token 都会直接通过并返回。否则整个搜索过程始终维持不变量：

$$
f(\text{low})=0,\qquad f(\text{high})=1
$$

每一轮按四步执行：

1. 在所有满足 $$p_i > \text{low}$$ 的候选中做逆变换采样，得到 token $$j$$；
2. 令 $$\text{pivot}_1 = p_j$$ 并检验 $$f(\text{pivot}_1)$$；
3. 若 $$f(\text{pivot}_1) = 0$$，由 $$f$$ 的单调性与 $$f(\text{high})=1$$ 必有 $$\text{pivot}_1 < \text{high}$$，于是取中点 $$\text{pivot}_2 = (\text{pivot}_1 + \text{high})/2$$；
4. 根据两个 pivot 的检验结果更新区间：

```text
f(pivot1) = 1
  -> sampled token valid, return j

f(pivot1) = 0, f(pivot2) = 1
  -> low = pivot1, high = pivot2

f(pivot1) = 0, f(pivot2) = 0
  -> low = pivot2
```

注意两条关键性质：第一，只有在 $$f(x)=0$$ 时才会把 $$\text{low}$$ 抬高到 $$x$$，这意味着新的 $$\text{low}$$ 仍然严格低于所有合法 token 的概率，绝不会误删任何目标集合成员，因此前述递推归纳依然成立，输出分布保持精确不变；第二，只要本轮未接受，无论落在后两种情况的哪一种，新的不确定区间长度都等于 $$(\text{high} - \text{pivot}_1)/2 < (\text{high} - \text{low})/2$$，至少缩小一半。

当区间宽度收缩到小于边界处合法项与非法项之间的概率间隔（最坏受限于浮点数的最小可区分尺度 $$\epsilon$$）时，所有非法 token 都已被 $$\text{low}$$ 排除，下一轮必能直接命中合法样本。因此，最坏迭代轮数从与词表大小相关的 $$O(V)$$ 降为仅与浮点精度相关的：

$$
O\left(\log\frac{1}{\epsilon}\right)
$$

Dual Pivot 的核心价值不在于改变目标分布，而在于给拒绝采样补上确定、可控的最坏情况收敛上界，消除长尾抖动。

## 一个简化的 top-k 例子

来看一个 5-token 分布：

```text
token: A    B    C    D    E
prob : .35  .28  .18  .12  .07
top-k = 2
```

目标集合是 `{A, B}`，归一化后的精确目标概率为：

$$
P(A)=\frac{0.35}{0.63},\qquad
P(B)=\frac{0.28}{0.63}
$$

初始化 $$\text{low}=0, \text{high}=0.35$$。第一轮在全部候选上采样，假设运气不好抽到 D（$$0.12$$）：

- **单 pivot 路径**：检查严格大于 $$0.12$$ 的 token 有 `{A, B, C}` 共 3 个（$$\ge 2$$），拒绝 D 并把 $$\text{low}$$ 提高到 $$0.12$$，排除了 D 和 E；但下一轮仍可能抽到 C（$$0.18$$），再把 $$\text{low}$$ 抬到 $$0.18$$ 后才只剩 `{A, B}`。
- **Dual Pivot 路径**：发现 $$f(0.12)=0$$ 后，顺手测试中点 $$\text{pivot}_2 = (0.12 + 0.35)/2 = 0.235$$。严格大于 $$0.235$$ 的 token 为 `{A, B}`，数量为 2（不小于 $$k=2$$），所以 $$f(0.235)=0$$，算法直接把 $$\text{low}$$ 一步跨到 $$0.235$$——C、D、E 在同一轮被全部排除，下一轮直接在 `{A, B}` 中按 `0.35 : 0.28` 采样并必然接受。

实际 GPU kernel 并不会先排序来判断 D 或 C 是否在前 2 名，而是直接在片上归约统计“严格大于 pivot 的 token 个数与概率和”，用一次遍历完成判定与区间收缩。

## GPU kernel 的关键不是公式，而是数值细节

一次 fused kernel 要完成：

- 每请求初始化/读取 RNG state；
- 分块读取概率；
- 按 pivot 过滤并 reduce 总质量或计数；
- inverse transform 定位 token；
- 评估 top-k/top-p/min-p 条件；
- 更新两个 pivot 并在 kernel 内重试；
- 输出 sample 与可选 valid 标志。

### 浮点 prefix sum 可能不单调

理论上非负概率的 CDF 单调递增；并行浮点加法不满足结合律，不同 reduction 顺序可能产生微小回退或边界错位。FlashInfer 官方博客特别指出，这会导致无效 token，必须在 token 定位逻辑中显式保护，而不是假设 block scan 天然满足实数算术性质。

### Tie 需要明确定义

当多个 token 概率恰好等于 top-k 边界，集合身份取决于 tie-break 规则。Sorting reference、selection predicate 与统计验证必须一致，否则两边都“看似合理”却不是同一个分布。

### 退化分布必须可报告

全零、含 NaN、过滤后没有有效质量的 row 不应悄悄返回 token 0。当前 API 提供 `check_nan` 和某些接口的 `return_valid`，调用方应依据业务契约处理无效行。

## 当前 FlashInfer API 应怎样选择

官方 sampling 模块同时提供不同输入和输出语义的函数，不能只按名字里有 `top_k` 就互换。

### 直接采样

- `top_k_sampling_from_probs`
- `top_p_sampling_from_probs`
- `top_k_top_p_sampling_from_probs`
- `top_k_top_p_sampling_from_logits`
- `min_p_sampling_from_probs`

`from_probs` 版本要求输入已经是合法概率；当前文档中 fused top-k/top-p probability 接口期望 float32。`from_logits` 版本会承担 logits 到采样路径的相应处理，具体融合和 dtype 以安装版本为准。

### 只过滤/归一化

- `top_k_renorm_probs`
- `top_p_renorm_probs`
- `top_k_mask_logits`

这些函数返回过滤后的 tensor，适合后面还要执行其他 logits processor 或返回处理后 logprobs 的路径。`renorm + sampling_from_probs` 应与对应 fused sampler 在分布语义上等价，但性能和随机数消耗不一定相同。

### 选择 top-k 值本身

当前 FlashInfer 还有 radix-based `flashinfer.top_k`，它是 top-k selection API，可以返回 values/indices，和 sorting-free categorical sampling 不是同一个问题。需要返回完整 top-k 列表时，rejection sampler 只输出一个 token，自然无法替代 selection。

## Seed、offset 与 deterministic 的边界

Sampling API 可接收 `torch.Generator`，也可以显式传 `seed` 与 `offset`。CUDA Graph 场景中，tensor 形式的 seed/offset 更容易在不改变捕获图 shape 的情况下更新。

显式管理时有一个硬要求：每次调用必须推进随机状态。反复使用相同 seed 与 offset，会重复相同随机序列，使不同 decode step 高度相关。

`deterministic=True` 表示选择确定性的 kernel 路径，帮助同一环境重放；完整可重现性仍依赖：

- 相同输入 logits/probs；
- 相同每请求 seed 和 offset；
- 相同 batch 到 row 的映射；
- 相同过滤顺序与参数；
- 相同 FlashInfer/CUDA/GPU 环境；
- 相同的随机数消费路径。

不要把它扩展成“跨实现、跨 GPU、跨版本的 token 序列必然 bitwise 相同”。排序版与 rejection 版即使目标分布相同，也可能消费不同数量的随机数。

## 动态 batch 中的 RNG 所有权

服务系统每一轮都会重新组合 batch。若 RNG state 只绑定 row index，而不是 request ID，就会发生：

```text
step t:   row 0 -> request A
step t+1: row 0 -> request B
```

B 意外继承 A 的随机状态。正确设计应让每个 sequence/request 持有独立的 seed/offset，再在形成 batch 时收集到对应 row。Beam、parallel samples 和 speculative decoding 还需要为每个分支划分不重叠的 counter 空间。需要特别注意一条底层实现边界：FlashInfer 默认采样 kernel 会把输出 row index 喂入 Philox PRNG 的 subsequence 参数，因此即便每条请求持有各自的 `(seed, offset)` tensor，也只能防止跨请求串用，而**不保证 batch 槽位重排后的逐样本输出不变（非 batch-invariant）**；若业务要求同一请求落入不同 batch 槽位时抽样序列严格一致，必须显式启用对应接口的 `batch_invariant=True` 路径（按所装版本文档核对支持范围）。

FlashInfer 的 `indices` 参数允许多个输出映射到同一行概率分布，这对 parallel sampling 很有用；但 RNG 仍要按输出实例独立推进，不能因为共享 probs 就共享同一随机样本。

## 统计正确性应该怎样测试

随机 sampler 不能用“一次输出与 reference 相同”验证。适合的测试分四层。

### 精确枚举目标分布

使用很小的词表，手工计算 top-k/top-p/min-p 过滤后的 $$\tilde p$$。覆盖：

- $$k=1$$ 与 $$k=V$$；
- $$p$$ 接近 0 与 $$p=1$$；
- 最大概率已经超过 top-p；
- 大量相同概率；
- top-k-first 与 joint；
- 每个 batch row 使用不同参数。

### 硬支持集检查

任何被 mask 的 token 都不应出现。这个检查不需要大量样本，一次非法输出就说明 predicate、tie 或数值边界错误。

### 比较经验分布

重复采样得到频率 $$\hat p$$，使用 total variation distance：

$$
\operatorname{TVD}(\tilde p,\hat p)
=\frac{1}{2}\sum_i \lvert\tilde p_i-\hat p_i\rvert
$$

也可结合卡方或置信区间。阈值应随样本数与低概率类别调整，不能给所有分布套固定而无统计依据的容差。

### 重放与批次重排

分别验证：相同状态可重放、offset 按实现约定推进而不复用随机数区间、batch row 重排不会串用每个 request 的 RNG 流（若需验证严格跨槽位输出一致，应在 `batch_invariant=True` 路径下测试，默认路径因将 row index 纳入 Philox subsequence 会随槽位变化）、CUDA Graph replay 时 seed tensor 能生效。独立随机样本仍可能选中相同 token，不能用“输出必须不同”判断 offset 是否正确。

## 性能测试需要构造不同概率形状

Rejection round 数依赖分布形态，只随机生成一组 logits 不够。至少应覆盖：

- 尖锐分布：一个 token 占大部分质量；
- 平坦分布：大量概率接近；
- 长尾分布；
- top-k 很小/很大；
- top-p 很低/接近 1；
- 混合 batch，每行参数不同；
- 32K、128K 及目标模型真实词表；
- batch size 从 1 到线上上限。

记录 mean/P95/P99 kernel latency、平均/最大 rejection rounds、HBM 流量与 occupancy。Dual pivot 的价值应在尾延迟上体现，而不只是平均值。

随后在完整服务中测 TPOT、吞吐与 scheduler overhead。Sampling 只占 decode step 的一部分，kernel-level 大幅加速会受 Amdahl 定律限制；当模型前向或跨 GPU 通信占主导时，端到端变化可能较小。

## 与 vLLM 等引擎集成时

推理引擎通常还要处理：

- repetition/presence/frequency penalty；
- bad words 与 allowed token mask；
- grammar/structured output；
- temperature；
- top-k/top-p/min-p；
- logprobs 返回；
- speculative verification；
- greedy 与 random request 混批。

这些 processor 的顺序就是 API 语义。若先用 FlashInfer fused sampler，后面又要应用 grammar mask，就已经太晚；若为了返回 processed logprobs 必须物化过滤后分布，则“直接输出一个 token”的路径也未必适用。

因此，采样后端的选择必须服从完整的 logits processor 流水线语义。当前 vLLM 源码中已经集成了 FlashInfer sampling 路径，但是否实际命中取决于版本、环境依赖、硬件架构与本轮采样参数；上线前应通过核对对应版本源码与运行时监控指标来确认命中情况，而非假定存在统一的通用开关。

## 小结

FlashInfer Sorting-Free Sampling 的关键不是把 sort 换成另一个 selection API，而是意识到最终目标只是从过滤后分布取一个样本：

1. inverse transform sampling 在概率质量上定位 token；
2. rejection sampling 逐步排除不满足 top-k/top-p/min-p 的候选；
3. dual pivot 保证失败时显著缩小阈值区间；
4. fused CUDA kernel 在一次 launch 内完成多轮搜索；
5. 正确性表现为目标分布等价，而非跨算法 token-by-token 相同。

真正落地还依赖浮点 scan 的数值保护、tie 语义、每请求 RNG state、过滤器顺序与统计测试。只有这些条件都对齐，“无需排序”才既更快，也仍然是在采样同一个分布。

## 参考资料

- [Sorting-Free GPU Kernels for LLM Sampling](https://flashinfer.ai/2025/03/10/sampling.html)
- [FlashInfer Sampling API](https://docs.flashinfer.ai/api/sampling.html)
- [Top-k + Top-p Sampling API](https://docs.flashinfer.ai/generated/flashinfer.sampling.top_k_top_p_sampling_from_probs.html)
- [FlashInfer Top-k Selection API](https://docs.flashinfer.ai/api/topk.html)
- [The Curious Case of Neural Text Degeneration（Nucleus Sampling）](https://arxiv.org/abs/1904.09751)
- [FlashInfer sampling source](https://github.com/flashinfer-ai/flashinfer/tree/main/include/flashinfer/sampling.cuh)
