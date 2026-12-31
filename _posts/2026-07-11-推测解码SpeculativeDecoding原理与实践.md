---
layout: post
title: "推测解码：从拒绝采样到工程实践"
subtitle: "用并行验证减少大模型的串行解码轮次"
date: 2026-07-11
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: speculative-decoding
series_order: 10
technology_year: 2022
mathjax: true
tags: [推测解码, LLM推理]
---

自回归模型生成第 $$t+1$$ 个 token 之前，必须先知道第 $$t$$ 个 token。生成 100 个 token，目标模型通常要串行执行约 100 轮；每轮都要把海量模型权重从显存（HBM，高带宽显存）搬进计算单元，却只计算极少的新位置。尤其在低并发 decode（解码）阶段，GPU 算力大量空转，瓶颈主要落在显存带宽和 kernel 启动开销上。

推测解码（Speculative Decoding）并没有打破自回归依赖，而是把工作拆成“低成本串行提出候选”和“高成本并行验证候选”：先由一个更快的草稿提议器（proposer）连续猜出若干 token，目标模型再用一次前向计算（forward）同时评估这些位置。只要前几个候选被接受，一轮目标模型调用就能正式推进多个 token。

常见比喻是“助理先写草稿、专家批量审稿”，但在随机采样下，核心难题在于制定一套精确的概率接受与替换规则，让最终输出分布与只跑目标模型完全一致。本文推导经典的 $$\min(1,p/q)$$ 接受规则及其配套的正残差修正；后文也会对比另一种无需计算残差的精确匹配方案。

术语上，这套机制通常称为 speculative sampling，Chen 等人则称其为 modified rejection sampling。它与统计学里经典的拒绝采样（rejection sampling）有一个关键区别：经典拒绝采样需要预先找一个包络常数 $$M$$，候选被拒后要反复从提议分布重新采样直到通过；而推测采样只需做一次接受/拒绝测试，一旦被拒就直接从归一化的正残差分布 $$\max(0,p-q)$$ 中补采一个 token 并结束本轮，不存在循环重试。

## 为什么目标模型能一次验证多个位置

标准 decode 在上下文 $$x_{<t}$$ 上计算目标分布：

$$
p(x_t\mid x_{<t})
$$

采样出 $$x_t$$ 后，下一轮才能得到 $$p(x_{t+1}\mid x_{\le t})$$。串行性来自“下一位置的上下文必须包含刚才生成的 token”。

现在让草稿模型 $$q$$ 先按自回归方式生成 $$k$$ 个候选：

$$
\tilde{x}_1,\tilde{x}_2,\ldots,\tilde{x}_k
$$

这些候选已经组成一条完整假设路径。将整条路径接到原上下文后输入目标模型，causal attention 会在一次 forward 中同时算出：

```text
p(· | context)
p(· | context, x̃1)
p(· | context, x̃1, x̃2)
...
p(· | context, x̃1, ..., x̃k)
```

矩阵计算可以并行处理这些位置。目标模型并不是“相信”候选，而是暂时把它们当作已知输入来评分；一旦某个位置被拒绝，其后的分布都建立在错误前缀上，必须丢弃。

## 一轮推测解码

设目标模型为 $$p$$，草稿模型为 $$q$$，一轮最多提出 $$k$$ 个 token。本文沿用 Leviathan 等人的记号；Chen 等人的论文恰好用 $$q$$ 表示目标、$$p$$ 表示草稿，阅读公式时需要交换两者。

下文的 $$p_i$$、$$q_i$$ 都指实际参与采样的归一化概率分布，使用时需满足三项前提：

- **分布口径一致**：$$p_i$$ 必须与关闭推测解码时的目标采样分布完全一致，$$q_i$$ 必须与实际产生候选时的草稿采样分布完全一致。
- **样本空间一致**：两者定义在同一个离散词表上。经典公式要求目标与草稿模型使用兼容的 tokenizer（分词器）和词表；若词表不同，需要额外定义共同样本空间或对齐映射，并重新证明分布无损。
- **后处理与状态同步**：若系统启用了 temperature、top-k/top-p、grammar（语法约束）或其他 logits processor（对数几率后处理器），公式中的 $$p_i, q_i$$ 指的是经过相应处理和归一化之后的分布，而非原始 logits；有状态的处理器必须与当前条件前缀严格同步，其暂态更新只随已接受前缀正式提交。

### 1. 草稿阶段

$$q$$ 串行采样候选，并保留每一步的草稿分布 $$q_i$$，或保留足以在验证时无损恢复它的信息。接受测试只查询候选点的概率，但首次拒绝后的残差修正需要全词表上的 $$q_i$$：

$$
\tilde{x}_i\sim q_i,\qquad q_i=q(\cdot\mid x_{<t},\tilde{x}_{<i})
$$

### 2. 验证阶段

目标模型并行计算对应条件下的分布：

$$
p_i=p(\cdot\mid x_{<t},\tilde{x}_{<i})
$$

从算法视角看，一轮验证需要取得 $$p_1,\ldots,p_{k+1}$$。在稳态解码轮次中，上一轮刚采出的修正 token 或奖励（bonus）token 尚未作为输入送入目标模型，因此既未物化对应的 KV，也不存在以该新提交 token 为条件的既有 logits $$p_1$$；实际引擎（如 vLLM、SGLang）通常将上一轮新提交的 1 个边界 token 与本轮 $$k$$ 个草稿拼成共 $$k+1$$ 个输入一并送入目标前向，同步物化边界 KV 并产出完整的 $$p_1,\ldots,p_{k+1}$$（仅在 prefill 后未先采样首词就直接起草的首轮等特例下，才可直接复用既有的边界分布 $$p_1$$）。其中 $$p_{k+1}$$ 用于在 $$k$$ 个候选全部通过时多采一个奖励（bonus）token。

### 3. 逐位置接受

对候选 $$\tilde{x}_i$$，生成一个与草稿采样以及其他接受测试相互独立的均匀随机数 $$u_i\sim U(0,1)$$，当

$$
u_i<\min\left(1,
\frac{p_i(\tilde{x}_i)}{q_i(\tilde{x}_i)}
\right)
$$

时接受。若被接受，就继续检查下一位置。

### 4. 首次拒绝后的修正

若第 $$i$$ 个候选首次被拒绝，使用新的独立随机数从正残差分布采样一个修正 token：

$$
p'_i(x)=
\frac{\max(0,p_i(x)-q_i(x))}
{\sum_y\max(0,p_i(y)-q_i(y))}
$$

本轮提交前 $$i-1$$ 个已接受候选和这个修正 token，候选 $$i+1\ldots k$$ 全部作废。

### 5. 全部接受

若 $$k$$ 个候选全部通过，并且尚未触发 EOS（结束符，End-of-Sequence）、stop 条件或最大长度，再从目标模型已经算出的 $$p_{k+1}$$ 采样一个额外 token。若已满足停止条件，就按正式输出边界结束，不再追加 token。于是一次目标验证最多可以推进 $$k+1$$ 个 token。

![一轮推测解码（Speculative Decoding）串行起草、并行验证与无损拒绝采样流程](/assets/images/diagrams/speculative-decoding-draft-verify.svg){: width="960" height="552" loading="lazy" decoding="async"}

> **图注**：沿纵向三阶段阅读一轮 $$k=4$$ 的推测解码：Stage 1 由小模型 $$q$$ 串行生成 4 个候选并保留草稿分布；Stage 2 将边界词与候选拼成 $$k+1=5$$ 个输入，目标模型 $$p$$ 仅执行一次前向即并行产出 $$p_1 \dots p_5$$；Stage 3 按 $$u_i < \min(1, p_i/q_i)$$ 逐位校验——前两位通过并提交 KV，第 3 位首次拒绝后从正残差分布补采修正词 $$x_3^*$$ 并回滚后续临时 KV（若全部通过则额外从 $$p_5$$ 采样 Bonus token），严格保持输出分布与 $$p$$ 无损一致。

## 用一个三词词表手算接受过程

假设当前位置只有 `{A, B, C}` 三个 token：

| token | 草稿分布 $$q$$ | 目标分布 $$p$$ |
| --- | ---: | ---: |
| A | 0.50 | 0.40 |
| B | 0.30 | 0.50 |
| C | 0.20 | 0.10 |

如果草稿采到了 A，接受概率为：

$$
\min(1,0.40/0.50)=0.8
$$

如果草稿采到 B，$$p(B)>q(B)$$，接受概率为 1。采到 C 的接受概率是 $$0.10/0.20=0.5$$。

拒绝发生时，正残差为：

```text
max(0, p - q)
A: max(0, 0.40 - 0.50) = 0
B: max(0, 0.50 - 0.30) = 0.20
C: max(0, 0.10 - 0.20) = 0
```

归一化后残差分布把 100% 的概率都给了 B。直观上可以把这个过程看作两张概率柱状图之间的**“削峰填谷”**：

- 草稿对 A、C 的估计偏高（A 多估 0.10、C 多估 0.10），接受规则按 $$p/q$$ 把这两处“溢出的波峰”削掉——A 被拒的概率质量为 $$0.50\times(1-0.8)=0.10$$，C 被拒的概率质量为 $$0.20\times(1-0.5)=0.10$$，合计 0.20；
- 草稿对 B 的估计偏低（少了 0.20），因此草稿只要猜中 B 就以概率 1 放行，而 A、C 被拒绝后省下来的 0.20 概率质量全部经由正残差分布流向 B，刚好填平草稿在 B 上的“缺口”，使最终产出 A、B、C 的总概率精确还原为 $$(0.40, 0.50, 0.10)$$。

## 为什么最终分布仍等于目标模型

固定一个待验证位置、此前已提交的前缀及其采样状态，令 $$Y\sim q$$ 表示该位置的草稿 token，$$A$$ 表示它被接受，$$X$$ 表示该位置最终提交的 token。对于 $$q(x)>0$$ 的候选，接受概率是 $$\min(1,p(x)/q(x))$$；$$q(x)=0$$ 的 token 不会被草稿采到，无需计算这个比值。因此，对任意 token $$x$$，接受路径贡献的概率质量为：

$$
P(A,Y=x)=
\begin{cases}
q(x)\min\left(1,\dfrac{p(x)}{q(x)}\right), & q(x)>0,\\
0, & q(x)=0
\end{cases}
=\min(q(x),p(x))
$$

这一步的总接受概率于是为：

$$
\beta=P(A)=\sum_y\min(q(y),p(y))
$$

再记正残差的归一化常数为：

$$
Z=\sum_y\max(0,p(y)-q(y))
$$

由于 $$p$$、$$q$$ 都是归一化概率分布，$$\sum_y(p(y)-q(y))=0$$，即正、负两侧的差值总量相等；再结合恒等式 $$q(y)=\min(q(y),p(y))+\max(0,q(y)-p(y))$$ 对所有 $$y$$ 求和，立得：

$$
Z
=\sum_y\max(0,q(y)-p(y))
=1-\sum_y\min(q(y),p(y))
=1-\beta
$$

这正是“当前草稿 token 被拒绝”的总概率 $$P(A^c)$$。当 $$Z>0$$ 时，修正路径先把所有触发拒绝的草稿事件汇总成 $$P(A^c)=1-\beta$$，再独立地从正残差分布 $$p'$$ 采样。它对任意最终输出 token $$x$$ 贡献的概率质量为：

$$
\begin{aligned}
P(A^c, X=x)
&=P(A^c)P(X=x\mid A^c)\\
&=(1-\beta)\frac{\max(0,p(x)-q(x))}{Z}\\
&=\max(0,p(x)-q(x))
\end{aligned}
$$

将接受与修正两条互斥路径相加，即得：

$$
\begin{aligned}
P(X=x)
&=P(A,Y=x)+P(A^c,X=x)\\
&=\min(q(x),p(x))+\max(0,p(x)-q(x))\\
&=p(x)
\end{aligned}
$$

回到“削峰填谷”的直觉来看这个等式会很清楚：凡是能被残差分布 $$p'$$ 采出的 token $$x$$，必然满足 $$p(x)>q(x)$$（草稿低估了它），因此草稿若原本就提出 $$x$$ 会直接以概率 1 通过；触发拒绝并进入修正分支的一定是那些被草稿高估的其他 token $$y\ne x$$，$$P(A^c)$$ 正好把它们削掉的溢出概率全部汇集起来，再按缺口比例重新分配给 $$x$$。而当 $$Z=0$$ 时，$$p$$ 与 $$q$$ 处处相等，拒绝概率为 0，算法不会进入残差分支。

这个等式是在任意已提交前缀及其正式采样状态所确定的条件分布上成立的。记最终生成序列为 $$X_{1:n}$$，对任意固定序列 $$x_{1:n}$$，概率的链式分解给出：

$$
\begin{aligned}
P(X_{1:n}=x_{1:n})
&=\prod_{t=1}^{n}P(X_t=x_t\mid X_{<t}=x_{<t})\\
&=\prod_{t=1}^{n}p(x_t\mid x_{<t})
\end{aligned}
$$

若某轮走修正分支，系统会基于修正后已提交的前缀重新起草；若候选被接受，后续候选原本就是在这个已接受前缀下从对应 $$q_i$$ 采出的；若全部候选通过，额外 token 直接从 $$p_{k+1}$$ 采样。所以上面的单步结论可以沿位置连续应用，保证的是整条序列的联合分布，而不只是某个位置的边缘分布。

在本文的 $$\min(1,p/q)$$ 接受方案中，这也解释了两个看似合理但错误的简化：

- 拒绝后直接从完整 $$p$$ 采样，会重复分配接受路径已经覆盖的概率质量；
- 只比较草稿与目标的 argmax，不能保持有温度采样时的目标分布。

另一种同样保持分布无损、但接受率通常更低的方案，是在每个位置独立采样 $$Y\sim q$$、$$W\sim p$$：若两者恰好相等就继续验证下一位置，首次不同时直接提交**这一次已经采出的 $$W$$** 并结束本轮。无论是否匹配，该位置最终输出的都是 $$W$$，因此分布自然等于 $$p$$；它的单步匹配概率是 $$\sum_x p(x)q(x)$$，总是小于或等于前面 $$\min(1,p/q)$$ 方案的 $$\sum_x\min(p(x),q(x))$$（例如 $$p=q=(0.5,0.5)$$ 时，独立匹配率只有 $$0.5$$，而经典推测采样的接受率是 $$1.0$$）。注意该方案的关键在于失配时直接复用刚才的 $$W$$，若丢弃 $$W$$ 重新采样或与正残差规则混用，无损证明就不再成立。相关实现示例见 [Transformers v4.57.1 的 assisted generation](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/generation/utils.py)。

论文中的“无损”指分布在数学上保持一致。有限精度、batch shape 与非确定性 kernel 可能造成数值差异，因此工程上不保证相同随机种子必然逐 token 复现同一条采样序列。

## Greedy 模式更简单

当 temperature 为 0 时，基线目标模型每步选择：

$$
x_i^*=\arg\max_x p_i(x)
$$

验证可以直接比较候选是否等于目标 argmax：

```text
draft:  A  B  C  D
target: A  B  X  ?
        ✓  ✓  ✗
```

提交 A、B 和目标 token X，D 作废。若全部候选相同，再提交目标模型额外算出的下一个 argmax。正确实现应与不开推测解码的 greedy 序列一致，数值 tie 和底层非确定性需要单独处理。

## 加速来自减少串行轮数

推测解码没有减少目标模型参数，也没有跳过目标验证。它利用一个实际硬件现象：在低 batch 下，目标模型一次验证几个连续位置的耗时，可能没有比验证一个位置高出同样倍数。

设：

- 一轮草稿耗时为 $$T_d(k)$$；
- 目标批量验证耗时为 $$T_v(k)$$；
- 本轮正式推进 token 数的期望为 $$E[L]$$；
- 缓存提交、采样等开销为 $$T_o$$。

平均每个输出 token 的生成耗时（TPOT，Time Per Output Token）近似为多轮总耗时与总推进 token 数的比值：

$$
\operatorname{TPOT}_{spec}
\approx\frac{T_d(k)+T_v(k)+T_o}{E[L]}
$$

基线自回归解码的单 token 耗时为 $$T_p(1)$$。只有上式明显小于 $$T_p(1)$$，推测解码才有实际收益。

`acceptance rate`（接受率）不能单独代表加速。假设接受率很高，但草稿模型几乎和目标模型一样慢，总耗时仍可能增加；反之，一个几乎零成本的 n-gram proposer 接受率不算高，也可能在重复文本中划算。

## 草稿长度并非越大越好

若简化假设每个位置以独立概率 $$\alpha$$ 被接受，连续接受至少 $$j$$ 个候选的概率为 $$\alpha^j$$；算上每次验证必得的 1 个修正或额外 token（不计 EOS 截断），本轮期望推进的 token 数为：

$$
E[L]=1+\sum_{j=1}^{k}\alpha^j=\frac{1-\alpha^{k+1}}{1-\alpha}
$$

（闭合形式适用于 $$\alpha<1$$；若 $$\alpha=1$$，则由前式直接得 $$E[L]=k+1$$）。候选越往后，前缀仍存活的概率按指数衰减，而草稿生成、目标验证宽度和临时 KV 都在线性增长。例如 $$\alpha=0.7$$ 时（无限长草稿的理论推进上限仅为 $$\frac{1}{1-0.7}\approx 3.33$$）：

```text
第 1 个候选被接受的概率约 0.70   (k=1 时 E[L] ≈ 1.70)
前 2 个都被接受的概率约 0.49     (k=2 时 E[L] ≈ 2.19)
前 4 个都被接受的概率约 0.24     (k=4 时 E[L] ≈ 2.77)
前 8 个都被接受的概率约 0.06     (k=8 时 E[L] ≈ 3.20)
```

从 $$k=4$$ 翻倍到 $$k=8$$，起草轮数翻倍，期望推进量却只多了约 0.43 个 token。真实接受事件并不严格独立，但边际收益快速递减的规律同样成立。最佳 $$k$$ 取决于 prompt、领域、采样温度、batch 大小和硬件。动态推测解码可以根据历史轮次的接受情况或系统负载自适应调整候选长度；不过一旦长度决策查看了本轮已采出但尚未验证的候选信息，就必须警惕选择偏差——事后只挑“看起来容易通过”的候选送验会扭曲提议分布 $$q$$。严谨做法是使用不偷看当前结果的非前瞻（non-anticipating）停止规则，或针对筛选后的提议分布重新证明无损性，详见 [DSpark 的 §3.2.2 与附录 A](https://arxiv.org/html/2607.05147v1)。

## Proposer 不一定是另一台小模型

### 独立 draft model

使用与目标模型词表兼容的小模型，概念最接近原始算法。优点是通用，缺点是额外权重、KV Cache 和调度；草稿模型过小又可能接受率不足。

### EAGLE 与特征级草稿

EAGLE 系列利用目标模型的特征来预测后续 token/特征，试图用较小的草稿头获得更贴近目标的候选。它需要配套训练与 checkpoint，不能把任意模型名称填入配置就启用。

### Multi-Token Prediction

部分目标模型在训练时就内置了多词元预测（MTP，Multi-Token Prediction）模块，可从当前隐藏状态直接预测多个未来 token。部署引擎需要适配对应的权重结构和验证路径。

### Medusa/多头预测

在目标模型上增加若干预测头并构造候选树。目标验证可能不只是一条线性候选，而要处理树形 attention 与接受规则。

### N-gram、prompt lookup 与 suffix

从当前 prompt、已生成文本或全局后缀结构中查找重复模式，不需要额外神经网络。代码补全、模板文本和重复短语更容易命中，开放式创作中的覆盖会低一些。

这些方法不能只按论文中的最大 speedup 排序。需要同时考虑 checkpoint 可得性、额外显存、候选质量、运行时支持和目标流量。

## KV Cache 是实现正确性的核心

目标模型批量验证 $$k$$ 个候选时，会为这些临时位置产生 K/V。验证完成后，cache manager 必须像事务一样处理：

```text
reserve slots for draft inputs
        │
        ▼
target forward writes tentative KV for verified draft positions
        │
        ▼
verify candidates
        │
        ├─ accepted prefix ─► commit corresponding slots
        └─ rejected suffix ─► free / overwrite slots
```

修正 token 或全部接受后的额外 token 是从目标 logits 采出的，这不等于本轮 target forward 已经产生了它的 K/V；通常要等它在后续 forward 中作为输入时才物化，除非引擎显式融合了额外计算。

草稿模型也必须回到相同的正式位置。若目标接受了 2 个候选并生成 1 个修正 token，下一轮的逻辑上下文只能包含这 3 个正式 token；被拒候选之后的草稿 K/V 不能继续使用，而修正 token 对应的目标 K/V 也不能误用被拒 token 的缓存槽。

下列状态也要按正式提交长度推进：

- EOS、stop token 与最大长度；
- grammar/FSM（有限状态机）状态；
- repetition penalty 和 logits processor 历史；
- beam/sequence 状态；
- 流式输出缓冲区。

如果先把候选流式返回给用户，之后才发现拒绝，协议就需要“撤回 token”；多数文本 API 没有这种语义。因此系统通常只流式发送已经验证并提交的 token。

## 何时容易加速，何时可能变慢

推测解码更适合：

- 中低 QPS（每秒请求数），目标 decode 明显受显存带宽限制；
- 单请求或小 batch 的交互式延迟优化；
- 草稿便宜且与目标分布接近；
- 文本有较强可预测性或重复结构；
- 目标验证多个 token 能充分利用 GPU。

收益可能很小甚至为负的情况包括：

- 高 QPS 下基线 continuous batching（连续批处理）已把 GPU 算力填满；
- 草稿模型占用额外 GPU 或通信成为瓶颈；
- 高温度、跨领域 prompt 导致接受率下降；
- 上下文极长，草稿和目标都要读取昂贵 KV；
- 与 pipeline parallel（流水线并行）、grammar 或某些量化 backend 的组合尚不成熟。

因此，推理引擎官方文档通常将推测解码定位为降低中低 QPS、访存受限（memory-bound）负载下词元间延迟（ITL，Inter-Token Latency）的手段，而非所有高并发场景下的总吞吐万能加速器。

## 在 vLLM 中配置时应注意什么

配置 schema 会随版本演进，下面只展示当前文档中的结构，不应复制后长期不核对：

```bash
vllm serve <target-model> \
  --speculative-config '{
    "method": "draft_model",
    "model": "<draft-model>",
    "num_speculative_tokens": 5
  }'
```

上线前先从引擎日志确认 proposer 类型、草稿 checkpoint、候选数和并行配置确实生效。还要查目标版本的 known incompatibility：引擎支持“speculative decoding”不等于与任意 PP、量化、prefix cache、structured output 和模型架构组合都经过验证。

## 一组能解释收益的实验

准备对话、代码、摘要和推理四类 prompt，在完全相同的目标模型与 sampling 参数下比较基线。分别测试 greedy 和 temperature sampling：

### 正确性

- Greedy：比较输出 token 序列与无推测基线；
- Sampling：在小词表/可控 logits 上做拒绝采样统计检验，再做任务质量分布比较；
- 边界：EOS、stop string、最大长度、grammar 和取消；
- 状态：人工制造首个、中间和全部候选通过的情况，检查 KV 长度。

### 性能

扫描不同 `num_speculative_tokens` 和请求率，记录：

- 每轮 draft token 数、accepted token 数和平均推进长度；
- proposer、target verify、sampler 各自耗时；
- TTFT（首词元延迟，Time To First Token）、TPOT/ITL、E2E（端到端延迟）；
- output tokens/s 与 SLO goodput（满足服务等级目标的有效吞吐）；
- 目标/草稿 KV Cache 和峰值显存；
- 高并发下与基线的交叉点。

最终结论应锚定具体边界，例如“在代码与对话混合流量且请求率低于某阈值时，TPOT 降低多少”，而不能脱离负载谈固定倍数。原始论文（Leviathan 等人与 Chen 等人）在各自实验模型与硬件上测得的 2—3 倍加速，只反映当时基准环境下的潜力，上线前仍需在当前 serving 栈上实测。

## 小结

推测解码把昂贵目标模型的串行步骤换成便宜 proposer 的串行草稿和目标模型的并行验证。它能够保持 greedy 结果或目标采样分布，关键在于逐位置接受、首次拒绝后的正残差修正，以及对临时 KV 状态的正确提交与回滚。

它是否更快则是另一件事。平均接受长度必须足以覆盖草稿、宽验证、额外缓存和采样开销；高并发时，基线 batch 本来已经充分利用 GPU，收益还可能缩小。正确的评估顺序始终是：先验证分布与状态，再分解每个阶段耗时，最后在真实 QPS 下比较 SLO goodput。

## 参考资料

- [Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Accelerating Large Language Model Decoding with Speculative Sampling](https://arxiv.org/abs/2302.01318)
- [EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty](https://arxiv.org/abs/2401.15077)
- [vLLM Speculative Decoding 文档](https://docs.vllm.ai/en/stable/features/speculative_decoding/)
