---
layout: post
title: "KV Cache：自回归推理为什么必须保存历史状态"
subtitle: "从重复计算、每 Token 显存到 MHA/GQA/MQA 与缓存生命周期"
date: 2026-06-26 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: kv-cache-memory
series_order: 10
technology_year: 2017
mathjax: true
tags: [KV Cache, LLM推理]
---

大语言模型生成一个 token 后，会把它追加到已有序列，再运行一次模型生成下一个 token。如果每一轮都重新计算整个前缀，已经处理过的 token 会被反复投影成 Key 和 Value，解码长度越长，浪费越严重。

KV Cache 保存每一层历史 token 的 Key/Value。下一轮只为新增 token 计算一组 Q/K/V，再让新 Query 读取缓存中的所有历史 K/V：

```text
without cache:
  step 1 -> compute token 1..L
  step 2 -> compute token 1..L+1 again
  step 3 -> compute token 1..L+2 again

with KV cache:
  prefill -> compute and store K/V for token 1..L
  step 1  -> compute new token, append one K/V
  step 2  -> compute new token, append one K/V
```

它把大量重复计算换成持续增长的显存状态，推理也随之从“不断重算前缀”转变为“每轮读取越来越长的缓存”。这项转换决定了现代 LLM Serving 的许多核心特征：decode 常受显存带宽限制，并发上限常由 KV Cache 而非模型权重决定，调度器必须跟踪每条请求的显存块（block），prefix caching（前缀缓存）和 P/D 分离（Prefill/Decode 分离）则进一步围绕这些状态展开共享与跨机搬运。

本文从一层 attention 的公式开始，推导 KV Cache 为什么正确、每个 token 占多少显存、MHA/GQA/MQA（多头/分组查询/多查询注意力）如何改变容量，再沿请求的完整生命周期讨论位置语义、batch 重排、分页、复用、量化和回收。

## 自回归生成究竟重复了什么

设 prompt token 为：

$$
x_1,x_2,\ldots,x_L
$$

模型第一次前向得到下一个 token $$x_{L+1}$$。为了生成 $$x_{L+2}$$，输入变成：

$$
x_1,x_2,\ldots,x_L,x_{L+1}
$$

在 decoder-only Transformer 的第 $$\ell$$ 层，输入隐藏状态矩阵 $$X^{(\ell)}$$ 分别乘以线性投影权重 $$W_Q^{(\ell)}, W_K^{(\ell)}, W_V^{(\ell)}$$，得到 Query、Key 和 Value：

$$
Q^{(\ell)}=X^{(\ell)}W_Q^{(\ell)}
$$

$$
K^{(\ell)}=X^{(\ell)}W_K^{(\ell)},\qquad
V^{(\ell)}=X^{(\ell)}W_V^{(\ell)}
$$

为什么可以直接复用历史位置的 K 和 V？直觉来自**因果掩码（causal mask）**：在标准 decoder-only 模型中，位置 $$i$$ 只能关注自己及更早的位置 $$1\ldots i$$，完全看不到未来的新 token $$x_{L+1}$$。因此，只要处于确定性推理路径（关闭训练时的 dropout 等随机操作），且模型权重、前缀 token、位置编码与 mask 配置保持不变，历史位置 $$1\ldots L$$ 的隐藏状态与 K/V 数值就不会因序列变长而改变。反之，若某些特殊位置编码会随总序列长度变化而改写旧位置，或模型包含非因果的全序列操作，就不能仅凭文本前缀相同就认定历史缓存等价。

在满足因果复用条件时，新一轮真正新增的只有位置 $$L+1$$ 对应的：

$$
k_{L+1}^{(\ell)},v_{L+1}^{(\ell)}
$$

因此没有必要重新计算：

$$
K_{1:L}^{(\ell)},V_{1:L}^{(\ell)}
$$

这就是可以缓存的依据。Query 则不同：普通增量 decode 只需要新位置的 $$q_{L+1}$$ 来预测下一个 token，历史 Query 不会在未来步骤再次使用，所以通常不保存 Q Cache。

“KV Cache”这个名字不是随意省略 Q；它反映了自回归 attention 的真实复用方向。

## 一轮 Decode 如何使用缓存

对单个 attention head（单头维度记为 $$d$$），当前第 $$t$$ 个新 token 的 query 为：

$$
q_t\in\mathbb{R}^{1\times d}
$$

历史加当前的缓存为：

$$
K_{1:t}\in\mathbb{R}^{t\times d},\qquad
V_{1:t}\in\mathbb{R}^{t\times d}
$$

本轮 attention 先计算新 query 对全部 $$t$$ 个位置的相似度打分 $$s_t \in \mathbb{R}^{1\times t}$$，再归一化成注意力权重 $$p_t$$，最后对历史 Value 加权求和得到输出 $$o_t \in \mathbb{R}^{1\times d}$$：

$$
s_t=\frac{q_tK_{1:t}^T}{\sqrt d}
$$

$$
p_t=\operatorname{softmax}(s_t)
$$

$$
o_t=p_tV_{1:t}
$$

执行前后缓存变化是：

```text
before: K[1:t-1], V[1:t-1]
append: k[t], v[t]
read  : K[1:t],   V[1:t]
after : same cache becomes input state for next step
```

每个 Transformer layer 都有自己的 K/V，因为每层 hidden state 和投影权重不同。某一层的 cache 不能直接被另一层使用。

对于 $$L_{layers}$$ 层模型，一个请求实际上维护的是：

```text
layer 0:          K/V for all cached positions
layer 1:          K/V for all cached positions
...
layer L_layers-1: K/V for all cached positions
```

这也是为什么序列只有几万个 token，KV Cache 总量却可能达到数 GiB 乃至数十 GiB。

## Prefill 如何一次建立 Cache

Prompt 阶段不需要逐 token 串行执行。Causal attention 允许所有 prompt positions 的 Q/K/V 并行计算，只在 attention mask 中阻止未来信息。

Prefill 对每层执行：

1. 为全部 prompt tokens 计算 Q/K/V；
2. 运行 causal attention；
3. 将每个位置的 K/V 写入 cache；
4. 将输出送入下一层；
5. 最后用末位置 logits 采样第一个输出 token。

所以 prefill 同时产生两类结果：

- 用于采样第一个生成 token 的 logits；
- 面向后续 decode 的完整层级状态。

Prefill 计算量大、token 并行度高，通常偏计算密集；decode 每轮只增加一个 token，却反复扫描长 KV，通常偏显存带宽受限。KV Cache 没有让 attention 对历史的读取消失，它消除的是历史 K/V projection 和前面层输出的重复计算。

## 不使用 Cache 时，复杂度怎样增长

考虑标准自回归采样（不含推测解码验证与提前终止）：设输入 prompt 长度为正整数 $$L\ge1$$，需要生成 $$T\ge1$$ 个输出 token。把输出第一个生成 token 的 prompt 前向记为第 $$t=0$$ 步（输入长度为 $$L$$），后续每步的输入长度依次为 $$L+1,\ldots,L+T-1$$。

先看线性投影与 MLP 的 token 计算次数。不使用 cache 时，每步都要把当前整个序列重算一遍，累计处理的 token 总数为：

$$
\sum_{t=0}^{T-1}(L+t)
=TL+\frac{T(T-1)}{2}
$$

启用 KV Cache 后，总共只需为

$$
L+T-1
$$

个 token 各算一次投影与 MLP：prompt 的 $$L$$ 个 token 在 prefill 阶段算一次，前 $$T-1$$ 个已生成 token 在各自进入下一步 decode 时各算一次；最后一个返回给用户的输出 token 不必再送回模型前向。

再看 Dense attention 的 Query-Key 配对计算量。对于长度为 $$n$$ 的因果注意力，第 $$i$$ 个位置关注前 $$i$$ 个位置，完整因果下三角恰好包含 $$\frac{n(n+1)}{2}$$ 次点积配对。不使用 cache 时，每一步都要把迄今为止的整个下三角重算一遍：

$$
\sum_{t=0}^{T-1}\frac{(L+t)(L+t+1)}{2}
=\Theta\!\left(TL^2+LT^2+T^3\right)
$$

启用 KV Cache 后，prefill 阶段先算完边长为 $$L$$ 的因果下三角，随后 $$T-1$$ 步 decode 每次只为新来的那一行 Query 计算 $$L+t$$ 次点积：

$$
\frac{L(L+1)}{2}+\sum_{t=1}^{T-1}(L+t)
=\frac{(L+T-1)(L+T)}{2}
=\Theta\!\left(L^2+TL+T^2\right)
$$

这个恒等式非常直观：**有缓存时，整次生成恰好只算了一遍边长为 $$L+T-1$$ 的因果下三角；没缓存时，每生成一个新 token 都要把不断变大的下三角从头重算一遍。** 端到端量级对比为：

```text
recompute:  O(TL² + LT² + T³)
cached:     O(L² + TL + T²)
```

只有当 $$L$$ 与 $$T$$ 随总序列长度同阶增长时，二者才常被粗略简称为“累计三次”与“累计二次”；在长输入、短输出（$$T\ll L$$）场景下，保留 $$L$$ 与 $$T$$ 的展开式能更清楚地看出瓶颈落在何处。以上讨论聚焦算法工作量，不包含具体 kernel 融合、prefill 并行度与批处理效应。KV Cache 让增量生成从不可接受的重复前缀重算，收敛为每步随上下文线性增长的 attention 读取。

## 每个 Token 的 KV Cache 占多少显存

设：

- 层数为 $$L_{layers}$$；
- KV head 数为 $$H_{kv}$$；
- 每个 head 维度为 $$d$$；
- cache dtype 每元素字节数为 $$b$$；
- token 数为 $$N$$。

每层每 token 有 K 和 V 两份，因此：

$$
Bytes_{token}
=2\cdot L_{layers}\cdot H_{kv}\cdot d\cdot b
$$

总 KV Cache：

$$
Bytes_{KV}
=N\cdot2L_{layers}H_{kv}db
$$

如果 batch 内有多个请求 $$r$$，长度各为 $$N_r$$：

$$
Bytes_{batch}
=\sum_r N_r\cdot2L_{layers}H_{kv}db
$$

这还没有加入 block 对齐浪费、allocator metadata、scale、临时 workspace 和 prefix sharing。它是容量规划的理论基线。

## 用一个 32 层模型算一遍

假设：

```text
layers       = 32
query heads  = 32
KV heads     = 8
head dim     = 128
cache dtype  = BF16 = 2 bytes
```

每 token：

$$
2\times32\times8\times128\times2
=131072\text{ bytes}
=128\text{ KiB}
$$

一条 8K（8192）token 序列的理论缓存约为：

$$
8192\times128\text{ KiB}=1\text{ GiB}
$$

32 条平均 8192 token 的并发请求，仅理论 KV 就约占 32 GiB，模型权重、CUDA Graph pools 和临时激活尚未计入。

如果同模型使用 32 个 KV heads 的 MHA，每 token 变为 512 KiB，8192 token 序列约 4 GiB。GQA 从 32 个 KV heads 降到 8 个，容量恰好降到四分之一。

这个例子直观说明了为什么“模型权重放得进 GPU”绝不代表服务就能承载目标并发（在 70B 等更大参数模型上同样如此）：权重是静态开销，KV Cache 却随并发数与上下文长度持续膨胀。

## MHA、GQA、MQA 如何改变 Cache

设 Query head 数为 $$H_q$$。

### Multi-Head Attention

MHA 通常：

$$
H_{kv}=H_q
$$

每个 Q head 拥有独立 K/V head，表达能力强，cache 和 decode 带宽也最大。

### Multi-Query Attention

MQA 让所有 Q heads 共享一组 K/V：

$$
H_{kv}=1
$$

2019 年的 MQA 工作强调，增量 decode 的主要成本之一是反复读取大型 K/V tensors；共享 K/V 能显著减少 cache 和显存带宽。

### Grouped-Query Attention

GQA 取中间值：

$$
1<H_{kv}<H_q
$$

每组 Query heads 共享一个 KV head。例如 $$H_q=32,H_{kv}=8$$，每 4 个 Q heads 共用 K/V。

容量相对 MHA 的比例为：

$$
\frac{Bytes_{GQA}}{Bytes_{MHA}}
=\frac{H_{kv}}{H_q}
$$

GQA 的目标是在 MHA 质量和 MQA 推理效率之间折中。博客已有 [GQA 分组查询注意力详解]({% post_url 2026-03-17-GQA分组查询注意力详解 %}) 专门讨论其训练与模型质量；这里最需要记住的是：**KV head 数直接进入每 token 显存和每轮读取字节数。**

## Decode 为什么常受显存带宽限制

普通 decode 阶段，每条请求每轮只新增一个 query。线性投影和 MLP 可以把整个 batch 拼成较大的矩阵乘法来吃满算力，但每条请求的注意力历史各不相同，attention 必须把该请求全部历史 K/V 从 HBM（高带宽显存）搬进芯片。

从计算强度（arithmetic intensity，即每搬运 1 字节数据所执行的浮点运算次数）看，1 个 query 读入每个历史 K/V 元素，只做极少次乘加（MHA 在 FP16 下约 1 FLOP/byte 量级；GQA 会因 $$H_q / H_{kv}$$ 个 Query head 共享同一组 KV head 而把单 KV 复用的计算强度抬升同等倍率，例如 4 FLOP/byte），但仍远低于现代 GPU 动辄数百 FLOP/byte 的算力带宽比。因此 Tensor Core 大部分时间都在等显存供数。设本轮需读取的历史缓存总量为 $$M_{KV,read}$$，有效显存带宽为 $$BW$$，单看读取下界就有：

$$
T_{attention}\gtrsim\frac{M_{KV,read}}{BW}
$$

随着 context 变长，计算量和读取字节同步增长，但单 query 的矩阵形状极窄，难以像 prefill 那样压满 Tensor Core；读取 K/V、反量化、地址查表以及 softmax 归约（reduction，如求最大值与指数和）会成为耗时主导。

这解释了几项常见优化为什么直接瞄准 KV：

- MQA/GQA 减少 KV heads；
- FP8/FP4 KV 量化减少每元素 bytes；
- sliding-window attention 只保留/读取有限历史；
- sparse attention 只选择部分 blocks；
- prefix caching 避免重复写入相同前缀；
- P/D 分离让 cache 在不同阶段和设备间转移；
- paged allocation 提高可用于 cache 的实际显存比例。

模型权重量化能释放显存空间，却不会直接减少每轮 KV read；KV 量化则同时压缩显存占用与 decode 读取带宽。

## Cache 的 Tensor Layout 长什么样

概念上，一层 cache 可以写成：

```text
K: [request, kv_head, sequence, head_dim]
V: [request, kv_head, sequence, head_dim]
```

实际 kernel 可能采用：

- sequence/head 维交换；
- vectorized head_dim packing；
- K 与 V 分离或交错；
- blocks/pages 在物理内存中不连续；
- 每 block/layer 独立 scale；
- TP（Tensor Parallel，张量并行）rank 只保存本地 KV heads；
- MLA（Multi-head Latent Attention，多头潜在注意力）保存压缩 latent 与位置相关分量。

Layout 的选择服务于读写路径。Prefill 偏向连续写入大量 token，decode 偏向为一个 query 读取很多历史 blocks；两者的最佳 tile 与访问顺序不完全相同。

因此从一个引擎导出的 KV Cache 往往不能直接交给另一个引擎。即使模型相同，还要匹配：

- dtype 与 scale granularity；
- layer/head sharding；
- RoPE（旋转位置编码）是否已经应用；
- block size 和物理排列；
- token position 与有效长度；
- attention backend 的 vectorization。

KV transfer connector 的重要工作正是定义或转换这些布局，而不只是“把一段 GPU memory 复制过去”。

## RoPE 在写 Cache 前还是读 Cache 时应用

Rotary Position Embedding（RoPE，旋转位置编码）通常作用于 Q/K，而不作用于 V。常见路径是：

```text
project q, k, v
-> apply RoPE to q and k for absolute position t
-> write rotated k and raw v into cache
```

下一轮直接读取已经按原位置旋转的 K。这样避免每轮对整个历史 K 重做 RoPE。

但某些 backend 或模型变体可能缓存未旋转 K，在 attention kernel 内根据 position 处理。无论选择哪种，cache identity 必须包含相关语义：同一 token IDs 在不同 RoPE scaling、position offset 或模型配置下，不一定可以共享同一 K。

Chunked prefill、prefix reuse 和 P/D transfer 都要保持全局 position 连续。若接收端把 transferred cache 当作从 position 0 开始，数值不会因 shape 错误而立刻崩溃，却会产生错误 attention。

## Cache Position 为什么不能等同于数组下标

最简单单请求 cache 可以用 `cache_position=t` 写入第 $$t$$ 行。但在线引擎中：

- batch 中请求长度不同；
- 已完成请求会离开，新请求进入同一 batch row；
- paged blocks 物理地址不连续；
- sliding window 会循环覆盖旧位置；
- prefix cache 让多个请求共享 blocks；
- beam/parallel sampling 会产生共享后再分叉。

稳定身份应是：

```text
request/sequence ID
logical token position
layer/KV group
physical block ID + block offset
```

Batch row 只是本轮 kernel 中的临时槽位。若 cache 直接把当前 batch index 当作长期归属，Continuous Batching（连续批处理）一旦在请求结束或加入时重排 batch，就可能让请求读到别人的历史。

[PagedAttention]({% post_url 2026-03-17-PagedAttention与vLLM内存管理 %}) 的 block table 正是把逻辑位置映射到物理 blocks；本系列下一篇会专门解释这层虚拟内存式映射。

## 为什么预分配最大长度会浪费显存

一种连续布局是为每个请求预留：

$$
[L_{layers},2,H_{kv},N_{max},d]
$$

如果 `max_model_len=128K`，一个只生成到 2K 的请求也占用 128K 容量。在线请求的输出长度又无法提前知道，按最大长度预留会产生巨大内部浪费。

另一种做法按当前长度连续扩容，类似动态数组。但 GPU 上许多不同大小、不同生命周期的请求会造成外部碎片；扩容还可能需要移动已存在的 cache，破坏稳定地址和 kernel 并行。

分页将 cache 切成固定 token 数的 blocks：

```text
logical tokens 0..15   -> physical block 42
logical tokens 16..31  -> physical block 7
logical tokens 32..47  -> physical block 105
```

请求按需领取 blocks，完成后归还 pool。最后一个 block 仍可能有少量内部浪费，但不再为整条最大序列预留连续空间。

KV Cache 是状态本身；PagedAttention 是管理状态物理空间的方法，二者不能互换概念。

## Block Size 是容量与 Kernel 的共同参数

若每 block 容纳 $$B_t$$ 个 token，请求长度 $$N$$ 需要：

$$
N_{blocks}=\left\lceil\frac{N}{B_t}\right\rceil
$$

尾块内部浪费最多：

$$
B_t-1
$$

个 token slot。Block 越小，平均尾部浪费越少，prefix reuse/eviction 粒度也更细；但 block table 更长，allocator metadata 更多，attention kernel 要处理更多地址片段。

Block 越大，寻址和 metadata 更简单、连续访问更长，却可能增加尾部浪费，并让一个很短 prefix 也占完整大块。

因此 block size 不是只由内存管理器决定。Attention kernel 的 page size 支持、vectorization、TP layout 和量化 scale granularity 都会约束它。

生产参数必须用目标 backend 验证，不能看到“更小碎片更少”就无限缩小。

## Prefix Caching 与普通 KV Cache 的区别

普通 KV Cache 是**同一个请求跨 decode steps**复用自身历史。Prefix caching 是**不同请求或不同时刻的请求**复用相同前缀已经计算好的 K/V。

```text
request A: [system prompt][user A]
request B: [system prompt][user B]
                 ^
          shared prefix blocks
```

要安全共享，至少需要确认：

- token IDs 完全一致；
- 模型权重/revision 相同；
- adapter/LoRA 身份相同；
- position 与 RoPE 配置相同；
- 多模态输入内容/hash 相同；
- cache dtype/scale/layout 相同；
- 影响 hidden state 的其他条件相同。

引擎通常以 block token 内容、父 block hash 和额外 identity 生成 cache key。只按原始文本字符串比较不够，因为 tokenizer/chat template 可能不同；只按 token IDs 比较在带 adapter 或多模态条件时也不够。

Prefix reuse 减少 prefill 计算和 TTFT（首 Token 延迟），但不会减少后续 decode 对这些历史 K/V 的读取量。[RadixAttention]({% post_url 2026-05-12-SGLang与RadixAttention详解 %}) 会把不同长度的共享 prefix 组织成 radix tree，本系列已有文章单独展开这套数据结构。

## Copy-on-Write 为什么会出现在 KV Cache 中

Beam search、parallel sampling 或共享 prefix 的请求开始时可以引用同一组 blocks：

```text
prefix blocks: [A][B][C]
branch 1 -> shares A/B/C
branch 2 -> shares A/B/C
```

当两个分支追加不同 token，完整 blocks 仍可共享，但可写尾块可能需要复制：

```text
branch 1: [A][B][C1]
branch 2: [A][B][C2]
```

如果直接让两个请求写同一物理尾块，会互相覆盖。Copy-on-Write（写时复制）在首次分叉写入时复制必要 block，并更新各自 block table；引用计数（refcount）保证共享 blocks 在所有 owner 完成前不被回收。

这引入类似文件系统/虚拟内存的并发问题：refcount、hash、block table 和 GPU 写入必须有一致提交边界。一个迟到的 kernel 不能在 block 已重新分配给其他请求后继续写入。

## 请求取消时必须释放哪些状态

客户端取消不是只停止输出。请求可能持有：

- 私有 KV blocks；
- 共享 prefix blocks 的引用；
- 正在分配但尚未提交的 blocks；
- offload/transfer 中的 blocks；
- CUDA Graph input slots；
- encoder cache 或 speculative state。

安全生命周期近似：

```text
ACTIVE
-> cancellation requested
-> stop future scheduling
-> mark future outputs as discardable
-> wait for relevant GPU work to finish
-> cancel or drain transfers
-> confirm no in-flight GPU/DMA access remains
-> release private blocks
-> decrement shared refs
-> FINISHED
```

正在执行的 GPU kernel 通常无法中途剔除单条请求，本轮写入仍可能继续发生；应用层丢弃输出也不会自动中止已经发出的 RDMA 传输。因此，allocator 必须确认所有相关 GPU 计算与 DMA 传输均已结束、不再访问目标显存，才能把 block 回收给新请求，否则就会发生 use-after-free（释放后使用）。[GPUDirect RDMA 文档 §3.3](https://docs.nvidia.com/cuda/gpudirect-rdma/index.html#unpin-callback)在底层驱动同样要求撤销映射前处理尚未完成的 DMA，上层服务运行时只需沿着上述生命周期顺序做好排空与隔离即可，无需直接操作驱动回调 API。

压力测试应在 prefill 中间、decode 中间、block 边界和 transfer 中分别取消，检查 cache usage 最终回落。

## KV Cache 满了以后有哪些选择

显存 pool 用尽时，调度器通常在以下策略间选择。

### 等待

不接纳新请求，等 running 请求完成释放 blocks。最安全，但 TTFT 上升。

### Preemption + Recompute

回收某个请求的 cache，将其移回 waiting；恢复时重新计算被丢弃前缀。省去 CPU transfer，却重复 GPU 算术。

### Swap/Offload

把 KV 移到 host memory、其他 GPU、远端内存或存储层，恢复时传回。避免重算，但受 PCIe/网络带宽和延迟影响。

### Evict Reusable Prefix

对已经没有 active request 引用、仅为未来命中保留的 prefix blocks 做 eviction。不会影响当前请求正确性，只降低未来 hit rate。

### 限制窗口或压缩

模型支持 sliding window 时可淘汰窗口外状态；量化可让相同 pool 容纳更多 token。若模型本身需要全局 dense attention，随意删除历史 K/V 会改变输出。

选择应考虑 block 的 recompute cost、复用概率、传输成本、请求 SLO（服务等级目标）和优先级，而不只是最近最少使用。

## KV Cache 量化省下了什么，又付出什么

若从 BF16 2 bytes 降到 FP8 1 byte，理论 cache 容量减半；降到 4 bit，payload 理论再减半。

但真实大小还包含 scales 和对齐：

$$
Bytes_{quantized}
=N_{elements}\cdot\frac{bits}{8}
+N_{scales}\cdot bytes_{scale}
+padding
$$

量化收益有两类：

1. 相同显存容纳更多 tokens/requests；
2. decode attention 从 HBM 读取更少 bytes。

成本包括：

- 写入时 quantize 与 scale 统计；
- 读取时 dequantize 或低精度 kernel；
- 数值误差随层数和上下文传播；
- per-tensor/per-head/per-block scale 的精度与 metadata 取舍；
- kernel/backend 对 dtype 和 page layout 的限制。

如果 attention kernel 先把 4-bit cache 全量解压到大临时 buffer，再计算，显存峰值和带宽收益可能下降。真正有效的路径应在读取 tile 时融合解量化，或直接使用低精度计算。

[NVFP4 KV Cache]({% post_url 2026-06-02-nvfp4-kv-cacheblackwell %}) 文章会继续讨论 Blackwell 上的 4-bit 格式和硬件路径；这里先把它放在 KV 容量公式中的 `b` 项理解。

## Sliding Window 为什么可以限制 Cache 长度

若模型每层只允许当前 token 关注最近 $$W$$ 个位置，那么更旧 K/V 对该层未来输出不再可见，可以使用 cyclic buffer：

$$
slot=t\bmod W
$$

每层最大缓存从 $$N$$ 限制为 $$W$$。但现代模型可能混合：

- 部分层 full attention；
- 部分层 sliding window；
- 不同层使用不同 window；
- attention sink/global tokens 永久保留。

Cache manager 因此可能需要多个 pools，按 KV heads、head dim、window 和 dtype 分组。不能因为某几层 local attention 就全局删除旧 blocks；full-attention layers 仍需要它们。

此外，训练时定义的 mask 决定哪些状态可安全淘汰。服务端自行把 full attention 改成窗口 attention 属于模型近似，不是无损内存优化。

## Tensor Parallel 下 Cache 如何分片

在 head-wise Tensor Parallel 中，Q/K/V heads 分给不同 ranks。若 $$H_{kv}$$ 能被 TP size 整除，每张卡只保存本地 KV heads：

$$
Bytes_{KV,rank}\approx\frac{Bytes_{KV,total}}{TP}
$$

但 GQA/MQA 会出现 $$H_{kv}<TP$$。此时可能：

- 复制某些 KV heads 到多个 ranks；
- 使用不同 attention parallel layout；
- 限制 TP size；
- 在运行时增加 collective；
- 将对应的 Q heads 分配到持有该组 KV 的 rank。

所以简单用总 KV 除以 TP 不总是正确。容量估算必须读取目标模型和引擎的 KV sharding 规则。

P/D 分离时，发送端与接收端 TP/PP（流水线并行）拓扑若不同，还可能需要 KV layout transformation。传输字节之外，reshape/all-to-all 也会进入 TTFT。

## Context Parallel 下 Cache 又怎样变化

Context Parallel（上下文并行，CP）将同一条序列沿 token 维分到多卡，每卡只保存部分 positions。Prefill 可用 Ring Attention 等方法完成全局 attention。

Decode 时新 Query 需要读取分布在多个 ranks 的 KV：

- 广播 Q 到 KV shards；
- 每卡计算局部 score、max、sum 和 output partial；
- 跨卡合并 online Softmax statistics；
- 将最终 attention output 交给后续层。

Cache 容量随 CP 分摊，但单 token 延迟会因跨卡通信（collective/P2P）而增加。长上下文是否值得开启 CP，取决于单卡容量、KV read 时间和网络延迟。

这与 [Ring Attention]({% post_url 2026-06-17-ring-attention-sequence-parallelism %}) 文章形成连接：训练/prefill 的长 Q 可以用大量本地计算隐藏 K/V 通信，decode 的 Q 很短，通信更容易暴露。

## Prefix Cache、Session Cache 与模型状态不要混用

工程系统里“缓存”可能指：

- tokenizer/chat template 结果；
- prompt embedding；
- encoder output；
- KV Cache；
- prefix block hash index；
- response/result cache；
- Agent 会话历史文本。

只有 KV Cache 是每层 attention 的数值状态。保存对话文本后重新发送，可以重新计算出 KV，但不等于保存了 KV；response cache 命中则可能完全跳过模型，语义和失效策略又不同。

监控和 API 命名应明确层级。例如 `cache_hit` 如果没有说明是 tokenizer、prefix KV 还是完整响应，无法判断它节省了多少 GPU 工作。

## 如何估算一个部署能容纳多少 Token

先从显存预算分解：

$$
M_{GPU}
=M_{weights}
+M_{KVpool}
+M_{activations}
+M_{runtime}
+M_{reserve}
$$

将除 KV 之外的各项合计为 $$M_{other}=M_{weights}+M_{activations}+M_{runtime}+M_{reserve}$$，即可得到可分配的 KV pool 大小：

$$
M_{KVpool}
=M_{GPU}-M_{other}
$$

理论 token capacity：

$$
Capacity_{tokens}
=\left\lfloor
\frac{M_{KVpool}}
{2L_{layers}H_{kv}db}
\right\rfloor
$$

再按实际引擎修正：

- TP/CP sharding 或 replication；
- block padding；
- hybrid layer pools；
- quantization scale；
- speculative lookahead slots；
- prefix blocks 的引用共享；
- encoder/cross-attention reserve；
- graph capture 和 temporary workspace。

最后用 runtime 报告的 `num_gpu_blocks × tokens_per_block` 校准。公式用于解释，初始化后的实际 blocks 才是调度器能分配的容量。

## 请求并发不能只用总 Token 相除

若 KV pool 可容纳 100 万个 token，平均请求长度为 8000 token，简单相除会得到 125 条并发。但线上长度远非静态常数：

- prompt/output 有长尾；
- 请求在生成中持续增长；
- prefix cache 可能共享部分 blocks；
- partial prefills 同时占用半成品状态；
- 调度器可能为最大增长保留安全水位线（watermark）；
- 请求结束时间不同，blocks 动态回收。

容量规划应使用长度分布和到达过程做仿真或 trace replay，观察：

- active tokens；
- allocated slots 与实际有效 tokens；
- KV utilization 分位数；
- allocation failure；
- preemption/recompute；
- waiting queue 与 TTFT；
- prefix hit saved tokens；
- 不同租户的 block 占用。

平均长度只能估一个中心点，P99 长请求可能在短时间吞掉大量 blocks，触发全局抖动。

## 监控 KV Cache 应看哪些指标

### 容量

- total/free/used blocks；
- effective token capacity；
- active、reusable、offloaded blocks；
- tail-block internal waste；
- 每类 KV pool 的 usage。

### 生命周期

- allocation/free rate；
- refcount 和 copy-on-write 次数；
- cancellation 后释放延迟；
- orphan/leaked block 检测；
- preemption、recompute、swap 次数与 bytes。

### 复用

- request hit rate；
- matched token rate；
- 实际跳过的 prefill tokens；
- cache lookup time；
- eviction 后的 missed reuse value。

### 性能

- prefill cache write bandwidth；
- decode KV read bandwidth；
- attention kernel duration vs context length；
- dequantize/transfer 时间；
- block-table preparation 和 scheduler CPU 时间。

一个命中 1 个 16-token block 的请求和命中 100K token 的请求都算一次 hit，所以 request hit rate 不能单独衡量收益。

## 常见正确性错误

### Position Off-by-One

把当前 token 写入 slot $$t+1$$，或 attention 只读到 $$t-1$$，会造成输出偏差。需要用逐 token reference 比较每层 K/V 和 logits。

### Batch Row 串线

Continuous Batching 重排后，block table 未同步更新，请求 A 读取请求 B 的 cache。错误可能只在某个请求提前结束时出现。

### Cache 未包含模型身份

相同 tokens 在不同 LoRA、RoPE scaling 或 multimodal input 下错误共享，返回数值看似合理却属于另一个模型状态。

### Tail Block 复用错误

未填满的 block 被当作完整 prefix 共享，后续写入发生覆盖。需要 copy-on-write 或只 hash/reuse 已确认稳定的范围。

### 量化 Scale 错配

Block 数据复用后使用了新请求或新 layer 的 scale；结果不会 OOM，却会产生严重数值错误。

### 异步释放

GPU kernel 或 KV transfer 尚未完成，allocator 已把 block 分给其他请求。压力下出现偶发输出污染或非法访问。

### Sliding Window 物理位置混淆

循环 slot 已覆盖，但逻辑 position/mask 仍当作旧 token，导致 RoPE 和 attention window 错误。

## 一套可执行的验证方法

### 单请求逐步对照

使用小模型和 greedy decoding，分别运行：

- 每轮完整重算；
- 连续 KV Cache；
- paged KV Cache；
- 量化 KV Cache。

逐 step 对比 logits、selected token 和各层 cache，先定位第一个发生差异的位置。

### 变长批次

让请求在不同 step 结束和加入：

```text
A: short output
B: long output
C: arrives after A finishes
D: cancelled mid-step
```

检查 batch compaction 后 request ID、logical position 和 blocks 仍一致。

### 容量边界

- 正好填满一个 block；
- 多一个 token 触发新 block；
- pool 只剩一个 block；
- allocation 失败和 preemption；
- 释放后立即复用；
- 大量 partial prefills。

### 复用边界

- 完整相同 prefix；
- 只差最后一个 token；
- 同 token 不同 adapter；
- 不同 cache salt；
- 多模态 hash 不同；
- 分叉后 copy-on-write。

### 长时间压力

持续混合 add、decode、finish、abort、evict 和 offload，验证 used blocks 最终回到基线，并对每个 physical block 检查唯一写 owner 与合法 refcount。

## 怎样判断优化是在省计算还是省带宽

不同 KV 技术解决的问题不同，可以按资源路径分类：

| 技术 | 主要减少 Prefill 计算 | 主要减少 KV 容量 | 主要减少 Decode 读取 | 引入的主要成本 |
| --- | --- | --- | --- | --- |
| 普通 KV Cache | 不减少首次 prefill；避免 decode 时重算历史前缀 | 否，反而保存状态 | 相对重算大幅更合理，但仍读全历史 | 显存容量 |
| MQA/GQA | 间接 | 是 | 是 | 模型结构/质量折中 |
| PagedAttention | 否 | 减少预留和碎片浪费 | 读取有效 blocks | block table 寻址 |
| Prefix caching | 是 | 共享时减少重复物理块 | 通常仍读共享历史 | hash/refcount/eviction |
| KV 量化 | 否 | 是 | 是 | 量化误差与转换 |
| Offload | 否 | 降低 GPU 常驻 | 可能增加传输 | PCIe/网络延迟 |
| 滑动窗口 attention | 可减少窗口外计算，取决于实现 | 是，可淘汰以后不再访问的窗口外 KV | 是，读取窗口内 KV | 模型的固定可见窗口约束 |
| 内容相关的动态稀疏 attention（如 DeepSeek Sparse Attention，DSA） | 可减少主 attention 计算，仍有索引成本 | 不一定；通常仍保存全历史主 KV，并新增索引 cache | 可减少主 KV 读取，另有索引扫描 | 索引、选择开销及模型质量折中 |

这两种“稀疏”不能用同一套容量假设。滑动窗口规则可以保证某些历史位置今后永远不会再被该层访问，因此能够回收它们的 KV（混合全局层与窗口层的模型仍需分别计数）。动态稀疏选择则依赖当前 query，本步未被选中的 token 下一轮可能再次进入 Top-k；例如 DeepSeek-V3.2-Exp 的[官方参考实现](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py)既为 indexer 分配了覆盖 `max_seq_len` 的 `k_cache`，也为 MLA 保存全历史的 `kv_cache` 与 `pe_cache`。因此稀疏主 attention 的算量或读取量下降，不能直接等同于同倍率的常驻缓存节省。

明确资源路径后，才能选正确指标。例如 PagedAttention 的主要收益是提升可用 token capacity 和并发，不必期待单请求短上下文 kernel 一定更快。

## 小结

KV Cache 来自 causal Transformer 的一个稳定性质：历史 token 的 K/V 不会因未来 token 到来而改变。Prefill 一次建立每层缓存，decode 每轮只追加新 token 的 K/V，并用新 Q 读取整个历史。

它把重复计算问题转换成显存与带宽问题（其中 $$b$$ 为 cache dtype 每元素字节数）：

$$
Bytes_{token}
=2L_{layers}H_{kv}db
$$

这个公式连接了模型结构和 Serving 容量。层数、KV heads、head dim、cache dtype 任一项变化，都会改变可承载 token 数；decode 每轮又要读取随上下文增长的状态，所以 GQA/MQA 和 KV 量化同时影响容量与速度。

工程上，cache 还必须拥有比 batch row 更稳定的身份：request ID、逻辑 position、layer/KV group 和物理 block mapping。取消、分叉、prefix sharing、offload 和异步 kernel 都要求 allocator 在正确时刻提交或释放引用。

有了这些基础，本系列后续文章的分工会更清晰：

```text
PagedAttention   -> KV blocks 如何按需分配和映射
RadixAttention   -> 不同请求的公共 prefix 如何组织与复用
SnapKV           -> 长提示词下如何用观察窗口筛选保留位置
Mooncake/NIXL    -> KV blocks 如何跨节点、跨存储层流动与交接
NVFP4 KV         -> 每个 cache element 如何进一步压缩至 4-bit 级别
分离式 KV 隔离   -> 异步 RDMA 传输中止时如何以延迟释放避免跨请求 Use-After-Free
```

KV Cache 并不是 attention 的附属数组，而是 LLM Serving 中最重要的动态状态。调度、内存、网络和 kernel 的许多设计，最终都在回答同一个问题：下一 token 所需的历史状态放在哪里、由谁拥有、何时读取、何时可以安全回收。

## 参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [Fast Transformer Decoding: One Write-Head is All You Need](https://arxiv.org/abs/1911.02150)
- [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [TensorRT-LLM KV Cache System](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)
- [TensorRT-LLM Attention](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/features/attention.md)
