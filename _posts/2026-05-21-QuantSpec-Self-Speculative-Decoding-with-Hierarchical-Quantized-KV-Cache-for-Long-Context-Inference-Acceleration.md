---
layout: post
title: "QuantSpec：分层量化 KV Cache 的自推测解码"
subtitle: "用同一份位平面同时服务 INT4 草稿与 INT8 验证"
date: 2026-05-21 12:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: speculative-decoding
series_order: 30
technology_year: 2025
mathjax: true
tags: [推测解码, KV Cache, 模型量化]
---

推测解码通常让一个小模型连续提出多个 token，再由目标模型一次并行验证。只要草稿便宜、接受率又足够高，一次昂贵的目标模型前向就能提交多个 token。

长上下文改变了这笔账。此时 decode 不仅要加载模型权重，还要在每一层读取一条很长的 KV Cache。独立草稿模型也需要自己的 KV Cache；它即使参数更少，额外缓存仍会迅速消耗显存。更麻烦的是，小模型对长文档的理解常常弱于目标模型，候选 token 更容易被拒绝。

QuantSpec 给出的方案很有针对性：**草稿与目标使用同一模型架构，但读取同一份 KV Cache 的不同精度视图。草稿只读上 4 bit，验证同时读上、下两个 4-bit 位平面以恢复 INT8。** 最近尚未稳定提交的 token 则留在双 full-precision buffer 中，避免频繁量化和回滚。

这不是简单地“把旧 KV 量化、新 KV 保持高精度”，而是一套为推测解码事务设计的共享缓存格式。

## 为什么长上下文需要不同的草稿模型

先看普通 autoregressive decode。每生成一个 token，模型都要执行所有层，并在 attention 中读取此前的 K/V：

$$
q_tK_{0:t}^{T}\quad\text{和}\quad \operatorname{softmax}(\cdot)V_{0:t}
$$

当上下文很短时，模型权重往往是高带宽显存（HBM）搬运的主力；当上下文增长到数万甚至十几万 token，KV Cache 的读取占比持续上升。论文用算术强度（arithmetic intensity，即每从显存搬运 1 字节数据所做的浮点计算量）分析指出，长上下文 decode 的注意力计算属于典型的访存受限（memory-bound）负载：实际乘加计算并不繁重，耗时主要花在反复搬运庞大的 KV 字节上。

传统大小模型组合面对两个矛盾：

- 小草稿模型仍要维护与上下文长度成正比的缓存；
- 小模型可能无法理解完整长上下文，导致接受率下降。

一些 self-speculative 方法让同一个目标模型只读取稀疏 KV 来生成草稿。这样不需要另一个模型，但删除历史 token 可能恰好丢掉摘要、长距离引用或检索证据。

QuantSpec 不删除 KV 条目，而是用较少 bit 近似它们。草稿仍能看到完整上下文位置，只是数值精度更低。

## 推测解码的收益由什么决定

设草稿一次提出 $$\gamma$$ 个 token：

$$
g_1,g_2,\ldots,g_\gamma
$$

目标模型将上一轮新提交的边界 token 与整段候选一并做一次前向，得到各位置的分布 $$p_1,\ldots,p_{\gamma+1}$$（其中 $$p_{\gamma+1}$$ 用于全部候选通过时采样额外 bonus token）。草稿生成时的分布记为 $$q_1,\ldots,q_\gamma$$。经典随机采样验证会以：

$$
\min\left(1,\frac{p_i(g_i)}{q_i(g_i)}\right)
$$

的概率接受 $$g_i$$；首次拒绝时从修正分布采样，并丢弃后续候选。若全部接受，还可以从 $$p_{\gamma+1}$$ 额外得到一个 token。

于是每轮时间可以粗略写成：

$$
T_{round}
= \gamma T_{draft}
+ T_{verify}(\gamma)
+ T_{bookkeeping}
$$

而收益取决于每轮平均提交多少 token。草稿很快但候选大量被拒绝，或接受率很高但草稿与目标一样昂贵，都不会带来理想加速。

QuantSpec 同时在两个方向调整这笔账：

1. 用 INT4 权重与 INT4 KV 视图降低 $$T_{draft}$$；
2. 草稿与目标共享架构、保留全部上下文位置，以维持较高接受率。

## “自推测”不是再加载一个模型

QuantSpec 的 draft path 与 target path 使用相同架构和参数语义，但执行精度不同：

| 路径 | 权重/计算角色 | 历史 KV 视图 | 目的 |
| --- | --- | --- | --- |
| Draft | 4-bit 量化权重的快速近似路径 | upper INT4 | 连续提出候选 |
| Target | 目标验证路径 | upper + lower，恢复 INT8 | 计算接受/修正分布 |
| Recent buffer | 两条路径都可访问 | full precision | 保存近期与未提交 KV |

“同一个模型”带来的是参数和长上下文能力对齐，不代表 draft 与 target 的 logits 完全相等。量化正是二者速度差和分布差的来源。

## 一份 KV 怎样同时表示 INT4 与 INT8

QuantSpec 的核心是 hierarchical quantization。对已经量化的历史 KV，不分别保存一份 draft INT4 cache 和一份 target INT8 cache，而是拆成两个 4-bit 分量：

- $$C_U^{\text{INT4}}$$：上 4-bit，也是草稿直接使用的粗粒度表示；
- $$C_L^{\text{INT4}}$$：对上 4-bit 量化残差再次量化得到的下 4-bit；
- 目标路径把二者组合，得到更细的 INT8 表示。

论文将二者拼合为 8-bit 整数表示：

$$
C^{\text{INT8}}
= 2^4 C_U^{\text{INT4}} + C_L^{\text{INT4}}
$$

沿用 QuantSpec 论文的参数化约定，把 INT8 反量化的缩放因子（scale）和浮点域加性偏置分别记为 $$S^{\text{INT8}}$$ 与 $$Z^{\text{INT8}}$$（论文称后者为 zero point），重构浮点值的公式写作：

$$
C^{\text{FP}}
= C^{\text{INT8}}S^{\text{INT8}}+Z^{\text{INT8}}
$$

如果工程实现习惯保存**整数域**零点 $$z$$，反量化形式则会写成：

$$
C^{\text{FP}}=(C^{\text{INT8}}-z)S^{\text{INT8}}
$$

当 $$Z^{\text{INT8}}=-zS^{\text{INT8}}$$ 时两式完全等价。对接 kernel、checkpoint 或量化工具时，先确认元数据里保存的是整数零点 $$z$$，还是已经乘过 scale 的浮点偏置 $$Z^{\text{INT8}}$$ 即可。

为什么要把两层 4-bit 设计成 $$2^4 C_U^{\text{INT4}} + C_L^{\text{INT4}}$$？从反量化直觉来看非常清楚：

1. 上层 $$C_U^{\text{INT4}}$$ 使用步长 $$S_U$$ 和浮点偏置 $$Z_U$$ 做非对称（asymmetric）四舍五入量化，给出粗近似 $$C_U^{\text{INT4}} S_U + Z_U$$；
2. 这一步留下的量化残差 $$r = C^{\text{FP}} - (C_U^{\text{INT4}} S_U + Z_U)$$ 大致以 0 为中心，幅度落在 $$\pm \frac{1}{2} S_U$$ 附近；
3. 下层 $$C_L^{\text{INT4}}$$ 用更细的步长 $$S^{\text{INT8}} = S_U / 2^4$$ 对残差 $$r$$ 做对称（symmetric）量化，相当于把粗糙的 4-bit 网格再细分成 16 份；
4. 把粗近似与残差补偿相加，恰好得到 $$(C_U^{\text{INT4}}\cdot 2^4 + C_L^{\text{INT4}})S^{\text{INT8}} + Z_U$$，令 $$Z^{\text{INT8}} = Z_U$$ 即与上式严丝合缝。

因此，draft 路径只需读取 $$C_U^{\text{INT4}}$$ 就能拿到可用的 INT4 近似，target 路径同时读取 $$C_U^{\text{INT4}}$$ 与 $$C_L^{\text{INT4}}$$ 就能无额外重算地恢复出 INT8 精度。两条路径共享位平面（bit plane），不必在每轮开始时把 INT8 重新量化成另一份 INT4 cache。

可以把同一个缓存条目想象成两层叠加的精度视图：

```text
目标视图： [ upper 4-bit | lower 4-bit ]  -> INT8 reconstruction
草稿视图： [ upper 4-bit ]                -> INT4 approximation
```

这里的“hierarchical（分层）”指的是**精度位平面的嵌套复用**，而不仅仅是按 token 新旧分配不同位宽。

### 为什么上、下 4-bit 的量化方式不同

由上面的构造可以看出：原始 KV 值本身分布往往不对称，所以上层 $$C_U^{\text{INT4}}$$ 采用 asymmetric round-to-nearest；扣除上层粗近似后，残差围绕 0 对称分布，因此下层 $$C_L^{\text{INT4}}$$ 采用 symmetric round-to-nearest 更贴合残差形态。

这与直接截取普通 INT8 整数的高 4 位有所不同：QuantSpec 从四舍五入残差出发构造两层位平面，确保单独拿出上层就已经是误差受控的 INT4 近似，下层再精准补偿被舍去的小数部分。

## K 与 V 为什么采用不同量化轴

Key 和 Value 的异常值结构并不相同。QuantSpec 延续 KV 量化研究中的常见观察：

- K 使用 channel-wise 分组量化：固定 channel，在一组连续 token 中估计尺度；
- V 使用 token-wise 分组量化：固定 token，在一组 channel 中估计尺度；
- 两者都采用 per-group asymmetric quantization；
- 论文实验把 group size $$G$$ 设为 head dimension，以平衡误差与 metadata/执行开销。

一个普通对称量化公式可以帮助理解 scale 的含义：

$$
s=\frac{\max \lvert x \rvert}{2^{b-1}-1},\qquad
q=\operatorname{clip}\left(\operatorname{round}\left(\frac{x}{s}\right)\right)
$$

不过 QuantSpec 的实际实现还包含上层非对称量化、下层对称残差量化以及 K/V 不同轴分组，落盘和反量化需按论文细节实现。

量化轴还影响缓存布局。若 scale 所属维度与 attention kernel 的读取方向不一致，反量化会产生额外转置、非连续访问或大量 metadata load，理论上的字节节省就未必能兑现。

## 为什么最近的 KV 不能立刻量化

推测解码具有“先写候选、后决定是否提交”的事务特征。假设草稿提出四个 token：

```text
confirmed prefix | g1 | g2 | g3 | g4
                         ^ target rejects here
```

只有 $$g_1$$ 被接受；$$g_2$$ 需要替换为修正 token，$$g_3,g_4$$ 必须丢弃。如果每生成一个候选就把 KV 合并进分组量化 cache，拒绝时就要：

1. 找到候选所在量化 group；
2. 解包或反量化整组；
3. 删除被拒绝位置；
4. 写入修正 token；
5. 重新计算 scale 并量化。

这些操作发生在 decode 热路径，且拒绝越频繁，重复工作越多。

另一方面，如果只为凑满 channel-wise group 临时保留一小段 recent KV，但一满就立即量化，最靠近当前 query 的 token 会很快失去 full precision，也可能放大量化引起的分布差异，降低 draft/target 接受率。

QuantSpec 用 double full-precision buffer 同时解决这两个问题。

## 双缓冲如何维护可提交边界

Full-precision 区总容量为 $$2G$$，分成两个长度为 $$G$$ 的部分：

$$
[C_{F_1}, C_{F_2}]
$$

它们的职责不同：

- $$C_{F_1}$$ 保存已经确认、但暂未量化的最近一组 token；
- $$C_{F_2}$$ 接收本轮及后续 decode 新产生的 token，其中可能包含未验证候选。

在长前缀场景下，prefill（预填充）完成后较早的历史前缀会压缩为 $$C_U,C_L$$，最近 $$G$$ 到 $$2G$$ 个 token 保持全精度：其中 $$C_{F_1}$$ 固定容纳已确认的一组 $$G$$ 个 token，其余由 $$C_{F_2}$$ 容纳；decode 时新产生的 KV 追加到 $$C_{F_2}$$。若整个输入前缀本身不足 $$G$$ 个 token，则先全部留在全精度缓冲区中，等累积足够多的已确认 token 后再进入分组量化与轮换流程。

一次推测轮次的状态变化可以写成：

```text
1. draft(g1...gγ)
   quantized history | F1 confirmed | F2 tentative candidates

2. target verify
   找到接受前缀，产生修正/额外 token

3. rollback
   只保留已接受候选对应的有效 KV，截断首个拒绝候选及其后的 KV

4. commit
   提交接受 token 与修正/额外输出；后者的 KV 留待下一次 forward 计算

5. F2 接近容量边界时，先等待验证/回滚
   若 F2 已有 G 个有效、已确认 KV，才 quantize(F1) 并轮换
   否则保留 F1，继续填充 F2；不能把未确认候选当作已满的一组
```

上述流程显式加入了容量边界约束：计入上一轮刚提交、尚未物化 KV 的修正/奖励边界 token 后，本轮目标前向实际需向 $$C_{F_2}$$ 写入 $$1+\gamma$$ 个新 KV 槽位，因此 $$1+\gamma$$ 不能超过 $$C_{F_2}$$ 的剩余空间（或须提前为该边界 token 预留槽位），防止越过 $$2G$$ 的总缓冲容量。由于所有未确认候选都隔离在全精度缓冲区 $$C_{F_2}$$ 中，回滚只需修改逻辑长度指针，无需触碰已经打包的量化历史；同时量化频率从“每生成一步都量化”摊销为“大约每确认 $$G$$ 个 token 量化一次”。

当有效前缀不少于 $$G$$ 时，最近至少 $$G$$ 个 token 始终保持全精度，这也能显著缩小草稿与目标在局部上下文上的 logits 差异。对自然语言生成而言，近期上下文通常对下一词影响很强；而较远的历史信息则继续完整保存在分层量化缓存中，避免了稀疏淘汰丢掉远端证据的问题。

## 一轮 QuantSpec 的完整流程

将各组件放到一起，流程如下：

### 1. Prefill

目标模型处理完整 prompt，生成初始 KV。除 recent buffer 外的前缀被量化为 upper/lower 两个 INT4 位平面；长前缀的最近 $$G$$ 至 $$2G$$ 个条目保留 full precision，不足 $$G$$ 时保留实际全部条目。

### 2. Draft

量化权重路径连续运行 $$\gamma$$ 次。Attention 对旧历史只加载 $$C_U$$，对近期部分读取 $$C_{F_1},C_{F_2}$$。每次生成的候选 KV 追加到 $$C_{F_2}$$，并保存草稿概率 $$q_i$$。

### 3. Verify

目标路径一次处理候选序列。旧历史同时读取 $$C_U$$ 与 $$C_L$$ 恢复 INT8，近期仍用 full precision buffer，得到目标分布 $$p_i$$。

### 4. Accept 或 correct

从第一个候选开始按推测采样规则检查。连续接受的 token 被提交；首次拒绝时采样修正 token，并停止接受后续候选。若全部候选通过，可提交目标路径额外给出的 token。

### 5. KV rollback

把 $$C_{F_2}$$ 的逻辑长度截到目标模型已经为之计算出有效 KV 的接受前缀；首个被拒候选及其后的候选 KV 都要丢弃。拒绝时采样出的修正 token、以及全接受时产生的额外 token，此刻只是已经提交的输出 token：验证 forward 并没有以它为输入，因此它的 KV 要在下一次 forward（或显式的额外 forward）中计算，不能把被拒候选的 KV 改名后继续使用。量化历史不受影响。

### 6. Buffer rotation

当 recent 区达到容量条件且本轮验证已经结束，量化稳定的 $$C_{F_1}$$ 并追加到 $$C_U,C_L$$；再把 $$C_{F_2}$$ 中已确认部分向前移动，为下轮候选腾出空间。

这套顺序体现了一个关键不变量：**任何进入不可逆量化历史的 KV，都必须对应已经提交的上下文 token，并且由 target path 对该 token 作为输入完成过计算。**

## 分布正确性应该怎样表述

经典 speculative sampling 在接受、拒绝与修正公式都正确时，可以保持**目标路径定义的分布**。QuantSpec 的 target path 使用 INT8 hierarchical KV，而不是 FP16 KV baseline；因此需要分开两层准确性：

1. 推测算法是否严格采样自 QuantSpec target distribution；
2. INT8 KV target distribution 与原 FP16 模型有多大差异。

第一层由验证概率、修正采样和 KV rollback 保证。第二层属于量化误差，需要通过困惑度（perplexity）、logits 偏差和下游任务评测来衡量。论文在 Llama-2-7B 上报告 INT8 KV 的 WikiText-2/C4 困惑度与 FP16 很接近，但不同模型与长上下文检索任务仍需实测确认。

若工程实现为了提速而近似 target logits、跳过修正分布，或让被拒 KV 泄漏到下一轮，就不再满足第一层的分布一致保证。

## 为什么 custom kernel 不可缺少

把 4-bit KV 存进显存，只解决容量问题。若 attention 前先用独立 kernel 把完整 KV 解压成 FP16 workspace，HBM 又会写入并读取一份大缓存，带宽优势会大幅缩水。

有效实现要把以下操作融合或流式化：

- 读取打包后的上/下 4-bit 半字节（nibble）；
- 加载 group scale 与 zero point；
- 在寄存器中反量化；
- 计算 query-key score；
- 在线 softmax；
- 与 value 累积；
- 合并 full-precision recent buffer 对应的 attention 分块。

论文将量化历史视作多个 Flash Decoding chunk，再把最长 $$2G$$ 的 full-precision 区作为额外 chunk，最后用 log-sum-exp 语义合并各块结果。这让双缓冲不会破坏 Flash Decoding 的分块并行方式。

论文报告自定义 kernel 在其测试配置下，相对 FP16 FlashAttention kernel 有显著加速；这是 kernel-level 对比，不能直接当成端到端生成倍数。端到端还包括权重层、draft 多轮、target verify、sampling 和 buffer 管理。

## 上下文长度改变最有效的优化

QuantSpec 的消融提供了一个比“量化总能加速”更细的结论：

- 短上下文 decode 时，加载模型权重占比高，weight quantization 更重要；
- 中等上下文中，权重与 KV 量化都能贡献收益；
- 长上下文中，KV Cache 流量成为主导，hierarchical KV 的价值更大。

这也解释了 self-speculation 为什么在长上下文特别合理。同一套量化草稿权重在各长度都能减少 weight traffic，而共享的 INT4/INT8 KV 视图避免了上下文越长、两份 cache 惩罚越大的问题。

## 如何阅读论文里的 2.49 倍

论文在 RTX A6000 节点上评测 Llama-2-7B-32K-Instruct 与 LWM-Text-Chat-128k，batch size 为 1，覆盖 PG19、Multi-LexSum 与 $$\infty\text{BENCH Sum}$$ 等长上下文摘要数据。报告的最高约 $$2.49\times$$ 是 128K 特定设置相对自回归目标基线的结果，同时该设置下多个稀疏 KV 对比基线出现了显存溢出（OOM）。

这个数字成立于论文配置，不能直接外推到：

- 更大的 batch 或 continuous batching（连续批处理）；
- GQA/MQA（分组/多查询注意力）与不同 head dimension；
- H100/Blackwell 等不同带宽和低精度指令；
- 已经使用 paged KV、prefix cache 的服务系统；
- 不同 weight quantization kernel；
- 低接受率的开放式采样或结构化输出。

更有意义的是复现完整分解，而不只复现最终 tok/s。

## 一套可定位问题的复现顺序

### 阶段一：只实现 hierarchical KV

关闭推测解码，分别运行 FP16 KV、upper+lower INT8 target view 和 upper INT4 draft view。检查：

- K/V 重构误差及异常值分布；
- 单层 attention output；
- 最终 logits KL 散度、perplexity 与长距离检索；
- 每 token 实际 KV 字节，包括 scale、zero point 和对齐 padding。

### 阶段二：验证量化 kernel

与 PyTorch/reference dequantize 实现逐 shape 比对，覆盖不同序列长度、head dimension、group 尾部和 batch。随后记录 INT4/INT8 kernel latency、HBM 吞吐和 workspace。

### 阶段三：加入 self-draft

先不做随机接受，只记录相同 prefix 下 draft 与 target 的 top-1 一致率、概率 KL 和接受长度分布。调整 $$\gamma$$ 时同时观察 draft 成本与 wasted verify work。

### 阶段四：加入事务式 KV

为这些情况建立测试：

- 第一个候选就拒绝；
- 中间候选拒绝；
- 全部接受并追加 extra token；
- $$C_{F_2}$$ 恰好跨过容量边界；
- 客户端取消发生在 draft 与 verify 之间；
- batch 中不同请求接受长度不同。

每轮结束后，验证缓存正确性的标准做法是构造一条“相同缓存数值契约”的参考路径：使用相同的已确认 token、相同的 target 量化精度、分组边界和双缓冲轮换历史，再去比对后续 logits（允许已知浮点舍入容差）。如果只是把已确认文本重新跑一遍全精度 prefill 来做对照，由于历史分组边界、量化时机和激活误差都已改变，正常量化偏差也会引发差异；全精度重算适合评估模型质量，而同契约参考路径才适合精准定位位置错乱、回滚遗漏或脏 KV（stale KV）缺陷（详见[论文 §4.2–4.3](https://arxiv.org/html/2502.10424#S4.SS2) 对 INT8 历史区与全精度近期区的区分）。

### 阶段五：端到端服务评测

报告：

- acceptance rate 与 accepted tokens/target step；
- draft、verify、sampling、rollback、quantize/rotate 各阶段耗时；
- TTFT（首词元延迟）、TPOT（每输出 token 耗时）、tok/s 和 goodput（有效吞吐）；
- 峰值显存及 batch capacity；
- 从 4K 到目标最大长度的性能曲线；
- greedy、低温和高温采样的差异。

## 落地到现有推理框架的边界

QuantSpec 论文给出的是面向研究验证的系统原型，并非 vLLM 或 SGLang 中开箱即用的配置开关。真正将其接入分页注意力（paged）推理引擎，需要协同改造的不只是一个量化参数：

- 一个 logical KV block 要关联 upper、lower 与 recent buffer 状态；
- block allocator 必须知道两种 packed plane 的物理地址；
- scheduler 要为 draft/verify 预留 lookahead slots；
- batch 中每个请求有独立的 speculative frontier；
- CUDA Graph 要覆盖不同 $$\gamma$$ 和 rollback 长度，或建立有限 shape bucket；
- prefix cache 命中条目需要兼容量化 scale 与模型配置；
- tensor parallel 下 cache plane 与验证结果必须一致提交。

若上游框架没有原生 hierarchical KV backend 和事务式 buffer，这仍然是自定义 model runner、attention backend 与 scheduler 的联合工程，而不是一个命令行参数。

## 小结

QuantSpec 的设计可以归结为三个相互依赖的选择：

1. 同一模型用 4-bit 权重路径生成草稿，避免小模型长上下文能力不足；
2. KV 以 upper/lower 两个 INT4 位平面存储，draft 读 upper，target 读两者恢复 INT8；
3. 最近与未确认 token 留在双 full-precision buffer，验证后才量化进入稳定历史。

Hierarchical cache 节省了 draft/target 重复存储，double buffer 则为接受、拒绝、修正和量化提供了清晰的提交边界。二者缺一，QuantSpec 都容易退化成“省了 cache，却在反量化、回滚或低接受率上把时间花回来”的系统。

## 参考资料

- [QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache](https://arxiv.org/html/2502.10424)
- [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
- [Speculative Decoding with Big Little Decoder](https://arxiv.org/abs/2302.07863)
- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750)
- [Flash-Decoding for Long-Context Inference](https://crfm.stanford.edu/2023/10/12/flashdecoding.html)
