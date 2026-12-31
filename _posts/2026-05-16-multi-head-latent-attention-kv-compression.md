---
layout: post
title: "MLA：为什么一份 Latent 可以代替多头 KV Cache"
subtitle: "从联合低秩压缩、矩阵吸收到 Decoupled RoPE 与 FlashMLA 执行模式"
date: 2026-05-16
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: attention-long-context
series_order: 50
technology_year: 2024
mathjax: true
tags: [注意力机制, KV Cache, LLM推理]
---

自回归生成每次只产生一个新 token，却要让它关注此前所有 token。为了避免重复计算历史 Key 和 Value，推理引擎会为每层保存 KV Cache。上下文越长、并发越高，这份缓存越容易成为显存容量和 Decode 带宽的主要成本。

GQA 与 MQA 通过减少 KV heads 来缩小缓存：多个 Query heads 共享一组 K/V。Multi-head Latent Attention（MLA）走了另一条路线：不直接缓存每个 head 的完整 K/V，而是先把 Key 与 Value 联合压缩到每 token 一份低维 latent，推理时通过矩阵吸收直接在 latent 表示上完成 attention 的主要计算。

MLA 的执行逻辑可以先概括为：

```text
hidden state h_t
  ├─ down projection → joint KV latent c_t^KV ───────┐
  └─ small positional projection → RoPE key k_t^R ──┤→ cache
                                                     │
new query → absorbed query × cached latent/RoPE key ┘
          → attention probabilities
          → weighted latent sum
          → absorbed output projection
```

真正被缓存的是 $$c_t^{KV}$$ 与 $$k_t^R$$ 的拼接 $$[c_t^{KV}; k_t^R]$$，不是先压缩、使用时再无条件还原出的完整多头 K/V。理解矩阵吸收为何成立、RoPE 为何要单独拆出，才算理解 MLA 的系统价值。

## 先计算标准 MHA 的 KV 成本

设 attention 有 $$n_h$$ 个 heads，每个 Key/Value head 的维度为 $$d_h$$，层数为 $$L$$，上下文长度为 $$T$$，batch 中有 $$B$$ 条序列，缓存 dtype 占 $$b$$ bytes。

标准 MHA 每 token、每层要保存：

$$
N_{MHA}=2n_hd_h
$$

其中系数 2 对应 Key 与 Value。整个 batch 的理论主体为：

$$
M_{KV}=B\cdot T\cdot L\cdot2n_hd_h\cdot b
$$

例如 $$n_h=32$$、$$d_h=128$$、$$L=32$$、BF16 时，每 token 跨全模型需要：

$$
32\cdot2\cdot32\cdot128\cdot2
=524{,}288\ \text{bytes}
$$

即精确为 512 KiB。单条 32K（32,768）上下文仅 KV 主体就达 16 GiB；paged allocator、block metadata、padding 和碎片还会进一步增加实际占用。

这个例子不是某个 DeepSeek 模型的配置，只用于展示为什么“每 token 少存一些元素”会直接改变可承载并发。

## MQA 与 GQA 压缩的是 Head 数量

若只有 $$n_{kv}$$ 个 KV heads，而 Query 仍有 $$n_h$$ 个 heads，则：

$$
N_{GQA}=2n_{kv}d_h
$$

当 $$n_{kv}=1$$ 时就是 MQA。它们把多个 Query heads 映射到相同 K/V heads：

```text
MHA:  one K/V head per Query head
GQA:  one K/V head per Query group
MQA:  one K/V head shared by all Query heads
```

好处是缓存 layout 与普通 attention 相近，很多 kernel 容易扩展支持。代价是减少了独立 KV 表示的数量，模型容量与质量可能受到影响。已有 MHA checkpoint 也不能只改一个 `num_key_value_heads` 就无损转换。

MLA 保留多头 Query 的表达能力，但把每个 token 的 K/V 信息先放进一个共享的低秩 latent，再由各 head 的投影解释这份 latent。它压缩的是 **joint representation rank**，不是简单减少 KV heads。

## Joint KV Compression 保存什么

下文沿用 DeepSeek-V2 论文的**列向量约定**，设当前层输入隐藏状态为：

$$
h_t\in\mathbb{R}^{d}
$$

MLA 先用 down-projection 矩阵 $$W^{DKV}\in\mathbb{R}^{d_c\times d}$$ 将其压成低维 KV latent：

$$
c_t^{KV}=W^{DKV}h_t,
\qquad
c_t^{KV}\in\mathbb{R}^{d_c}
$$

其中 $$d_c$$ 远小于把所有 heads 的 K/V 展开后的总维度 $$2n_hd_h$$。实际 checkpoint（如 DeepSeek-V2/V3）通常在 down-projection 之后还包含一层 RMSNorm：因为 RMSNorm 是非线性操作，必须在写入 KV Cache 之前执行完毕，所以真正存入缓存并送入后续 up-projection 的 $$c_t^{KV}$$ 指的是**完成归一化后的潜向量**。这也确保了后续的 up-projection 保持纯线性，从而让矩阵吸收严格成立。

在直接展开的表达中，再用两个 up-projection 矩阵（按第 $$i$$ 个 head 切片为 $$W_i^{UK}, W_i^{UV}\in\mathbb{R}^{d_h\times d_c}$$，此处设 content Key 与 Value 的单头维度均为 $$d_h$$）恢复各 head 的 content Key 与 Value：

$$
k_t^C=W^{UK}c_t^{KV}
$$

$$
v_t^C=W^{UV}c_t^{KV}
$$

$$W^{UK}$$ 与 $$W^{UV}$$ 的不同头切片仍可为不同 heads 产生各自独立的 Key/Value 表示，因此这与所有 heads 共享同一套完整 K/V 向量的 MQA 有本质区别。

关键在于，$$k_t^C$$ 和 $$v_t^C$$ 并不需要写入 KV Cache：只要保留每 token 一份紧凑的 $$c_t^{KV}$$，它们在数学上即可随时恢复；更进一步，借助下面的两次矩阵吸收，推理时甚至无需显式恢复它们。

## Query 也可以经过低秩投影

MLA 还对 Query 使用单独的低秩路径（中间维度记为 $$d_c'$$，通常与 $$d_c$$ 不同，例如 DeepSeek-V2 中 $$d_c'=1536$$ 而 $$d_c=512$$；实际实现同样在 $$c_t^Q$$ 上做 RMSNorm）：

$$
c_t^Q=W^{DQ}h_t\in\mathbb{R}^{d_c'}
$$

$$
q_t^C=W^{UQ}c_t^Q
$$

Query compression 主要降低训练期间 Query 投影相关的激活显存与计算成本，并不是 KV Cache 节省的直接来源。历史 Query 不会被后续 token 重读，缓存关注的仍是 KV 路径。

这两个 latent 也不能混为一谈：

- $$c_t^{KV}$$ 属于历史状态，会进入每层 KV Cache；
- $$c_t^Q$$ 只服务当前 token/query 的计算，生命周期更短；
- 它们使用不同的 down/up projection 与维度。

## 第一次矩阵吸收：不还原 Content Key

对长度为 $$T$$ 的历史序列，如果每步 Decode 都把所有历史 $$c_j^{KV}$$ 逐一乘以 $$W_i^{UK}$$ 还原成多头 Key，就需要做 $$O(T)$$ 次矩阵投影。第一次矩阵吸收的直觉很直接：利用矩阵乘法结合律，把与历史位置无关的权重 $$W_i^{UK}$$ 挪到只包含当前 1 个 token 的 Query 侧，把投影次数从 $$O(T)$$ 压到 $$O(1)$$。

具体来说，对第 $$i$$ 个 head，设当前 content Query 为 $$q_{t,i}^C\in\mathbb{R}^{d_h}$$，其 content Key up-projection 为 $$W_i^{UK}\in\mathbb{R}^{d_h\times d_c}$$。若先还原 Key，attention score 的 content 部分为：

$$
(q_{t,i}^C)^T k_{j,i}^C
=
(q_{t,i}^C)^T W_i^{UK}c_j^{KV}
$$

改写结合顺序：

$$
(q_{t,i}^C)^T W_i^{UK}c_j^{KV}
=
\left((W_i^{UK})^Tq_{t,i}^C\right)^Tc_j^{KV}
$$

定义吸收后的 Query 向量 $$\tilde q_{t,i}^C\in\mathbb{R}^{d_c}$$：

$$
\tilde q_{t,i}^C=(W_i^{UK})^Tq_{t,i}^C
$$

于是：

$$
(q_{t,i}^C)^Tk_{j,i}^C
=
(\tilde q_{t,i}^C)^Tc_j^{KV}
$$

运行时只需对当前 Query 做一次线性变换，就可以直接拿 $$\tilde q_{t,i}^C$$ 与所有历史 latent $$c_j^{KV}$$ 做点积，完全无需为每个历史 token、每个 head 物化 $$k_{j,i}^C$$。

这把 Decode 阶段反复读取的 Key 数据从“多头展开表示”缩成“每 token 一份共享 latent”。若推理框架仍对每步历史 cache 执行 `latent → full K`，就会重新引入随历史长度增长的计算与临时显存，失去矩阵吸收的主要价值。

## 第二次矩阵吸收：延后 Value Up-projection

同理，设 attention probability 为 $$p_{t,j,i}$$。传统写法先为每个历史位置 $$j$$ 还原 Value，再按权重求和：

$$
o_{t,i}
=
\sum_jp_{t,j,i}v_{j,i}^C
=
\sum_jp_{t,j,i}W_i^{UV}c_j^{KV}
$$

因为 $$W_i^{UV}$$ 与历史位置 $$j$$ 无关，可以直接提到求和号之外：

$$
o_{t,i}
=
W_i^{UV}
\left(
\sum_jp_{t,j,i}c_j^{KV}
\right)
= W_i^{UV} u_{t,i}
$$

其中 $$u_{t,i}=\sum_j p_{t,j,i}c_j^{KV}\in\mathbb{R}^{d_c}$$ 是历史 latent 的加权聚合。也就是说，attention kernel 先直接在 latent 空间内汇总出唯一向量 $$u_{t,i}$$，只对聚合后的结果执行一次投影；进一步地，将第 $$i$$ 个 head 的 $$W_i^{UV}\in\mathbb{R}^{d_h\times d_c}$$ 与最终输出投影矩阵切片 $$W_i^O\in\mathbb{R}^{d\times d_h}$$ 合并：

$$
y_t
= \sum_{i=1}^{n_h} W_i^O o_{t,i}
= \sum_{i=1}^{n_h} \left(W_i^O W_i^{UV}\right) u_{t,i}
$$

就能把 Value 还原直接吸收到输出投影路径中，避免在中间物化每个历史位置的多头 Value。

不过在工程实现上，上述合并并不意味着必须**物理预乘**并物化融合大矩阵 $$W_i^O W_i^{UV}$$。以 DeepSeek-V2/V3 的典型比例 $$d_c = 512 = 4d_h$$ 为例，若把 $$W_i^O \in \mathbb{R}^{d\times d_h}$$ 与 $$W_i^{UV} \in \mathbb{R}^{d_h\times d_c}$$ 离线乘成一个 $$d \times (n_h d_c)$$ 的大矩阵，输出投影的权重显存与 FLOPs 都会膨胀约 **4×**（相对原始 $$d \times (n_h d_h)$$ 的 $$W^O$$）。因此，DeepSeek 官方 `model.py`、FlashMLA、vLLM、SGLang 等生产实现多在 latent 空间聚合出 $$u_{t,i}$$ 后，先执行一次轻量的 per-head BMM（$$o_{t,i} = W_i^{UV} u_{t,i}$$），再乘以原始输出投影 $$W^O$$——既保住了“历史 Value 零展开、仅 $$O(1)$$ 次投影”的吸收收益，又避免了权重与计算量膨胀。

两次吸收共同改变了 Decode 的数据流：

```text
naive:
  read latent history
  → expand full per-head K/V for every position  (O(T) projections)
  → attention

absorbed:
  transform current Q once                       (O(1) projection)
  → attend directly over latent history
  → transform aggregated result once             (O(1) projection)
```

MLA 的低秩设计并非只为减少权重参数，而是专门服务于这条推理数据流。

## RoPE 为什么破坏普通矩阵吸收

Rotary Position Embedding 对 Query/Key 应用随 token position 变化的旋转矩阵 $$R_t$$。若直接对 content Key 使用 RoPE：

$$
k_{j,i}=R_jW_i^{UK}c_j^{KV}
$$

score 变成：

$$
q_{t,i}^TR_t^TR_jW_i^{UK}c_j^{KV}
= q_{t,i}^TR_{j-t}W_i^{UK}c_j^{KV}
$$

夹在中间的相对旋转矩阵 $$R_{j-t}=R_t^TR_j$$ 随历史位置 $$j$$ 动态变化，且一般不与 $$W_i^{UK}$$ 交换，因此无法把 $$R_{j-t}W_i^{UK}$$ 合并进只依赖当前位置 $$t$$ 的 Query 侧。若强行吸收，就会破坏相对位置信息；若为每个历史位置 $$j$$ 单独组合矩阵，又退回到了 $$O(T)$$ 次矩阵投影。

这不是代码实现上的小障碍，而是“静态线性权重固定、位置旋转随 token 改变”造成的代数边界。

## Decoupled RoPE 把 Content 与 Position 分开

MLA 的解决方式是只让一小段专门的 Query/Key 维度承载 RoPE，把可吸收的 content path 保持为无位置旋转的线性映射。

可以写成：

$$
q_{t,i}=[q_{t,i}^C;q_{t,i}^R]
$$

$$
k_{j,i}=[k_{j,i}^C;k_j^R]
$$

其中：

$$
q_{t,i}^R=\operatorname{RoPE}_t(W_i^{QR}c_t^Q)
$$

$$
k_j^R=\operatorname{RoPE}_j(W^{KR}h_j)
$$

注意位置 Key $$k_j^R\in\mathbb{R}^{d_R}$$ 不带头下标 $$i$$——它在所有 $$n_h$$ 个 heads 之间共享，而 content Key $$k_{j,i}^C$$ 仍由 joint latent 经各头投影解释。拼接向量的 dot product 自然分解为两项之和：

$$
q_{t,i}^Tk_{j,i}
=
(q_{t,i}^C)^Tk_{j,i}^C
+
(q_{t,i}^R)^Tk_j^R
$$

第一项使用前述矩阵吸收，在 latent 空间中计算；第二项保留 RoPE 的相对位置语义，直接与缓存的小维度 positional Key 计算。

还需要保持与显式路径一致的 Softmax 缩放。设 content Q/K 维度为 $$d_h$$、RoPE 维度为 $$d_R$$，未经额外长上下文修正的 MLA score 为：

$$
s_{t,j,i}=\frac{(\tilde q_{t,i}^C)^Tc_j^{KV}+(q_{t,i}^R)^Tk_j^R}
{\sqrt{d_h+d_R}},\qquad
p_{t,j,i}=\operatorname{softmax}_{j\le t}(s_{t,j,i})
$$

这里有一个容易踩坑的细节：矩阵吸收把 content 点积的向量长度从 $$d_h$$ 变成了 $$d_c$$，但**分母仍必须是 $$\sqrt{d_h+d_R}$$，不能改为 $$\sqrt{d_c+d_R}$$**。因为 $$(\tilde q_{t,i}^C)^Tc_j^{KV}$$ 在数值上与原始 $$d_h$$ 维空间的 $$(q_{t,i}^C)^Tk_{j,i}^C$$ 严格相等，改动分母会直接扭曲 attention 温度。DeepSeek-V2 [附录 C 的公式 (46)](https://arxiv.org/html/2405.04434v5)明确给出该分母；[DeepSeek 官方推理实现的 `MLA`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)也让显式与吸收两条路径共用同一个 `softmax_scale`（并在长上下文配置下叠加对应的缩放修正），同时保留 Query 与 KV 低秩路径各自的 RMSNorm。

所以 MLA 每 token 的核心缓存不是只有 $$c_j^{KV}$$，而是：

$$
\operatorname{cache}_j=[c_j^{KV};k_j^R]
$$

省略 $$k_j^R$$ 会让位置语义不完整；把 $$k_j^R$$ 误认为传统全维 Key，又会高估缓存大小。

## 每 Token 到底缓存多少元素

忽略 scale、对齐与 page padding，MLA 每 token、每层缓存的元素数为：

$$
N_{MLA}=d_c+d_R
$$

其中 $$d_c$$ 是 joint KV latent dimension，$$d_R$$ 是 decoupled RoPE Key dimension。与 MHA/GQA 对比：

| Attention | 每 token、每层 KV 元素数 |
| --- | ---: |
| MHA | $$2n_hd_h$$ |
| GQA | $$2n_{kv}d_h$$ |
| MQA | $$2d_h$$ |
| MLA | $$d_c+d_R$$ |

以 DeepSeek-V2 的具体配置为例：$$d_h=128$$、$$d_c=4d_h=512$$、$$d_R=d_h/2=64$$，每 token 每层共缓存 $$d_c+d_R=576$$ 个元素；而 1 组 GQA（一对 K/V head）需缓存 $$2d_h=256$$ 个元素，两者之比恰好为 $$576/256=2.25$$，这就是论文称其缓存量“约等于 2.25 个 GQA groups”的由来。官方同时报告相对 DeepSeek 67B 的整体 KV Cache 减少 93.3%；该数字还受两代模型层数与配置差异影响，不应当成所有 MLA 相对任意 MHA 的固定压缩比。

![MLA 联合低秩 KV 压缩、Decoupled RoPE 与 Decode 推理期矩阵吸收数据流](/assets/images/diagrams/mla-kv-compression-absorption.svg){: width="960" height="550" loading="lazy" decoding="async"}

> **图注**：上方对比 MHA、GQA 与 MLA 每 token 每层的 KV Cache 元素占用（以 DeepSeek-V2 的 $$d_h=128, d_c=512, d_R=64$$ 为例，合计 576 元素约合 2.25 组 GQA）；下方左侧展示联合低秩压缩与 Decoupled RoPE 缓存槽位 $$[c_j^{KV}; k_j^R]$$，右侧展示 Decode 阶段（MQA Mode）如何把 $$W_i^{UK}$$ 吸收到当前 Query 侧并延后 $$W_i^{UV}$$ 投影，在同一份缓存 $$c_j^{KV}$$ 上以 $$O(1)$$ 次投影完成精确注意力计算。

部署自己的模型时，应直接从 checkpoint config 读取 $$d_c$$、$$d_R$$、层数和 dtype，再加上：

- page/block padding；
- cache scale 与量化 metadata；
- block table；
- speculative decoding 的额外 tokens；
- prefix cache 的引用与淘汰开销；
- tensor/context parallel 的复制或分片。

## MHA Mode 与 MQA Mode 指的是执行形态

MLA 在数学上可以用不同方式执行。工程文档中的 `MHA mode` 与 `MQA mode` 往往描述 kernel 如何组织 operands，不表示 checkpoint 临时变成了传统 MHA 或 MQA。

### MHA Mode

显式或局部展开 per-head K/V，再调用接近标准 multi-head attention 的 kernel。Prefill 中 Query 数量大，矩阵化展开与高吞吐 attention kernel 可能更合适。

### MQA Mode

使用吸收后的 Query，直接把共享 latent cache 视为一个 KV head；不同 Query heads 对同一 latent history 计算。Decode 中历史长而 Query 很短，这能避免反复展开完整 K/V。

FlashMLA 当前官方支持矩阵也明确区分 dense decoding 的 MQA mode，以及不同硬件上的 dense/sparse prefill 形态。具体支持会随版本变化，部署时应查目标版本而不是从概念推导。

一个 runtime 可以在 Prefill 使用 MHA mode、Decode 使用 MQA mode，只要两条路径与同一 MLA 数学语义一致。

## Prefill 为什么未必使用与 Decode 相同的吸收方式

Prefill 一次处理许多 Query tokens，计算量大，通常更接近 compute-bound。显式生成某些 K/V tiles 的成本可以被大矩阵乘摊薄，并能复用成熟的 FlashAttention 风格 kernel。

Decode 每序列通常只有一个 Query，却要读取很长历史。若展开历史多头 K/V：

```text
small current query
  → read latent history
  → expand every historical position
  → run attention
```

扩展工作与历史长度一起增长，极不划算。吸收后只转换当前 Query，并读取紧凑 latent cache，更符合 Decode 的 memory-bound 特性。

因此 MLA kernel selection 不应只有一个静态开关。需要至少考虑：

- Query length；
- KV length；
- batch 中变长序列分布；
- Query head 数量；
- latent 与 RoPE 维度；
- speculative decoding 一次验证的 token 数；
- GPU architecture 与可用 kernel。

## FlashMLA 解决的不是模型公式本身

MLA 定义“算什么”，FlashMLA 一类 kernel 库负责“怎样在具体 GPU 上高效算”。Dense Decode 的输入通常包括：

```text
absorbed query
paged latent/RoPE KV cache
cache sequence lengths
block table
tile scheduler metadata
```

变长 batch 中，每条序列的 KV 长度不同。若静态地给每个 request 分配相同 tile 数，短序列浪费计算，长序列又可能成为 straggler。FlashMLA 的接口会预先生成 tile scheduler metadata 和 split 信息，再让 kernel 对 cache pages 做调度。

它仍需要 FlashAttention 的 online Softmax 思路：不同 KV tiles 分别产生局部最大值、归一化和与输出，最后稳定合并。Paged cache、split-KV 和 latent head dimensions 会影响 tile 设计，但不会改变 attention 的精确语义。

安装 FlashMLA 并不会把任意 MHA 模型转换成 MLA。模型必须具有对应 projection weights、decoupled RoPE 和训练语义；kernel 只消费这类 checkpoint 已经定义的计算。

## Paged KV Cache 的 Block 里放什么

对 MLA，page 不再保存传统 `[K heads, V heads, head_dim]`，而是保存每 token 的 joint latent 与 RoPE Key。逻辑上可以表示为：

```text
page
  token 0: [c_KV | k_R]
  token 1: [c_KV | k_R]
  ...
```

具体 layout 可能交错、分区、对齐或量化。Runtime 必须让以下组件对同一 layout 达成一致：

- cache writer；
- block allocator / block table；
- prefix cache hashing；
- attention kernel；
- KV transfer connector；
- KV quantization/dequantization；
- checkpoint restore 或 fault recovery。

若采用 Prefill/Decode 分离部署（P/D 分离），节点间传输的是 MLA latent cache 与 RoPE segment，而不是 full MHA K/V。NIXL、Mooncake 等分布式 KV 传输引擎只负责高效搬运字节，并不会自动理解模型的 cache schema；schema、dtype、layer/shard ownership 与 checksum 必须由 runtime contract 提供。

## Tensor Parallel 下矩阵应该怎样放

传统 MHA/GQA 常按 heads 对 Q/K/V 投影与 cache 分片。MLA 的 latent 被多个 Query heads 共享，分片策略多了一层选择：

- 每个 TP rank 复制完整 $$c^{KV}$$，本地持有一部分 Query heads；
- 按 latent dimension 分片，在 score/value 聚合中增加 collective；
- 在某些阶段使用不同的并行方式；
- Decode 使用 data parallel，避免短 Query 上的 TP collective。

复制 latent 会增加总集群 KV bytes，却可能避免每一步跨 rank 交换 latent；分片节省副本，但会引入 reduction 或 gather。最优选择取决于 latent 大小、TP size、互联和 batch。

还要区分 weight sharding 与 cache sharding。$$W^{UK}$$ 被吸收到 Query 路径后，导出的 absorbed weights 必须与 Query-head ownership 一致；$$W^{UV}$$ 与 output projection 的组合也要遵守相同 rank 布局。只把原 checkpoint 按传统 MHA 轴切分，可能在数值上或通信上都不成立。

## MLA 与 KV Cache 量化可以叠加

MLA 减少每 token 保存的元素数，KV quantization 减少每个元素的 bytes：

$$
M_{cache}
\propto
(d_c+d_R)\times\text{bytes per element}
$$

两者是正交维度，可以组合，但 latent 和 RoPE segment 的分布可能不同，未必适合共用一个 scale。量化时至少要明确：

- $$c^{KV}$$ 与 $$k^R$$ 是否分别量化；
- scale 是 per-token、per-block 还是更粗；
- cache write 时何时计算 scale；
- attention kernel 是否直接消费低精度 cache；
- dequantization 是否融合进 load/main loop；
- 长上下文检索和位置敏感任务是否退化。

FlashMLA 的不同 dense/sparse kernel 对 BF16/FP8 cache 的支持并不完全相同。不能因为模型是 MLA 就默认 FP8 KV 一定可用，也不能把某个 sparse kernel 的格式用于 dense kernel。

## MLA 改变了容量规划中的哪些项

使用传统 KV 公式估算 MLA 模型会严重高估缓存；只用 `d_c` 又会漏掉 RoPE segment 和 metadata。容量模型应按实际 cache schema 计算：

$$
M_{\text{request}}
=
T\cdot L\cdot
\left(
d_c b_c+d_R b_R+m_{\text{scale}}+m_{\text{padding}}
\right)
$$

其中 $$b_c, b_R$$ 分别为 $$c^{KV}$$ 与 $$k^R$$ 的单元素字节数，$$m_{\text{scale}}, m_{\text{padding}}$$ 为每 token 分摊的量化缩放因子与页对齐开销。然后再加入 runtime 固定成本：

```text
weights
+ MLA cache pages
+ block tables
+ attention workspaces
+ graph pools
+ MoE dispatch buffers
+ communication buffers
+ fragmentation reserve
```

MLA 让单请求 KV 更小，但 DeepSeek 类 MoE 模型可能有很大的总权重、expert buffers 和通信开销。缓存省下的显存是否能全部转化为并发，要看其他部分是否成为新的容量上限。

## 不能直接把 MHA Checkpoint 改成 MLA

MLA 的 down/up projections、joint latent rank、decoupled RoPE 和多头表达都是训练得到的模型架构。将已有 MHA 的 K/V 权重做一次低秩分解，通常只能得到近似初始化：

- 截断 SVD 会丢失信息；
- K 与 V 需要联合考虑，而不是分别压缩；
- 原模型的全维 RoPE 与 decoupled RoPE 不同；
- output projection 与 absorbed Value path 需要重新适配；
- 不同 layers 的可压缩程度不同。

可以研究转换与继续训练方法，但这属于 model surgery 与训练任务，不是 serving runtime 的无损优化开关。推理引擎只能忠实执行 checkpoint 已定义的 MLA。

## 正确性验证应该从两种实现互证

MLA 很适合建立一个清晰但较慢的 reference：显式还原 content K/V，拼接 RoPE segment，再用普通 attention 计算。优化实现则使用 absorbed MQA mode 与 paged latent cache。

验证链可以分为：

### 1. Projection

比较 joint latent、显式 $$k^C/v^C$$、Query content 与 RoPE segments，确认维度、转置和 head reshape。

### 2. Absorption

对同一组 Q/latent 验证：

$$
(q^C)^TW^{UK}c
\approx
((W^{UK})^Tq^C)^Tc
$$

并比较显式 Value 聚合与延后 up-projection 的结果。

### 3. Position

覆盖不同绝对位置、长上下文、prefill/decode 边界和 RoPE scaling。混用 interleaved（相邻偶奇维配对）与 non-interleaved（前后半段配对）布局时，张量形状完全合法、代码仍能正常运行，却会让位置语义悄然失效。

### 4. Cache

逐 token 比较 contiguous reference cache 与 paged cache，覆盖 block 边界、prefix reuse、eviction、fork 和 P/D transfer。

### 5. Kernel

比较 MHA mode、absorbed MQA mode 和 FlashMLA 等目标 kernel 的 outputs 与 log-sum-exp，覆盖变长 batch、不同 Query/KV lengths 和 speculative tokens。

### 6. End to End

使用 greedy decoding 比较 token/logits，再覆盖长上下文检索、代码、数学、多语言与结构化输出。若加入 KV quantization，要单独测它的增量误差。

## 性能验证要防止“缓存小但算得更多”

MLA artifact 加载成功并不代表执行高效。Profiler 中至少要回答：

1. Decode 是否直接读取 latent cache，还是 materialize full K/V？
2. Query/Value absorption 是否在 engine build 时完成，还是每步重复转换 weights？
3. Prefill 和 Decode 分别选择了哪种 MLA mode？
4. Paged cache load 是否合并，RoPE/latent layout 是否导致额外 transpose？
5. 变长 batch 的 tile scheduler 是否均衡？
6. Split-KV 合并、online Softmax 与 output projection 是否融合合理？
7. TP collective 或 latent replication 是否抵消缓存收益？
8. 低精度 cache 的 scale/dequant 是否进入关键路径？

Serving 指标则要同时记录：

- KV bytes/token 与最大 resident tokens；
- TTFT（首字延迟）、TPOT（单 token 生成延迟）和 tokens/s；
- 相同服务等级目标（SLO）下的有效吞吐（goodput）；
- Prefill/Decode 各阶段 attention latency；
- prefix cache hit 后的复用成本；
- P/D KV transfer bytes 与时间；
- 实际 GPU 显存，而不仅是理论 tensor 大小。

官方论文的压缩比和吞吐倍数来自特定模型与系统对比。自己的部署应把 MHA/GQA/MLA 模型质量差异与 runtime 效率分开，不能用架构变化后的端到端结果替代 kernel 消融。

## 一条可执行的 Runtime 集成路径

1. **解析 checkpoint contract**：读取 $$d_c$$、$$d_R$$、Query heads、projection 与 RoPE 配置；
2. **实现显式 reference**：先还原 K/V，验证模型语义与已有 logits；
3. **实现 latent cache schema**：定义 page layout、dtype、scale、padding 与 block table；
4. **离线构造或切分吸收侧权重**：按目标 TP/DP placement 生成并版本化 Query 侧吸收权重（Value 侧通常保留每头 $$W_i^{UV}$$ 配合 per-head BMM 再乘 $$W^O$$，避免物理预乘 $$W_i^O W_i^{UV}$$ 导致权重与 FLOPs 膨胀）；
5. **实现 Decode MQA mode**：直接对 latent/RoPE cache 做精确 attention；
6. **实现 Prefill 路径**：按 shape 选择 MHA mode 或匹配的优化实现；
7. **逐层互证**：显式、absorbed、paged 与目标 kernel 四条路径对齐；
8. **接入 scheduler**：支持变长 batch、split-KV、speculative tokens 与 graph capture；
9. **接入 prefix/P-D 数据面**：让缓存复用、传输与恢复理解 MLA schema；
10. **再加入 KV 低精度**：一次只改变一个 segment 或 dtype；
11. **建立 shape benchmark**：按真实流量分布比较 kernel selection；
12. **发布监控与回退**：记录 backend coverage、cache bytes、质量和 SLO。

## 常见误区

### “MLA 就是把 K 和 V 各自做低秩分解”

MLA 使用联合 KV latent；K/V 共享被缓存的低维表示，再由不同 up-projections 解释。

### “每一步仍要恢复所有历史 K/V”

优化推理通过 Query-side 和 output-side 矩阵吸收直接在 latent 上计算。完整恢复只是易懂的 reference，不是理想 Decode 路径。

### “MLA Cache 里只有一个 latent”

还要保存 decoupled RoPE Key segment，位置相关部分不能被普通静态权重吸收。

### “MLA 等价于 MQA”

MLA 的某种执行形式称为 MQA mode，但模型仍通过多头 projections 从 joint latent 获得多头表达；它不是传统单 KV head 架构的同义词。

### “MLA 是推理引擎可以给任意模型打开的选项”

它改变 checkpoint 架构与训练语义。Kernel 只能加速已有 MLA 模型，不能无损改写普通 MHA/GQA 模型。

### “缓存压缩 93.3% 是固定公式”

这是 DeepSeek-V2 官方相对其指定基线的模型级报告。通用压缩比必须用双方的 heads、dimensions、dtype 和 metadata 重新计算。

## 小结

MLA 的核心不是“低秩”三个字，而是一条围绕自回归 Decode 设计的代数与系统闭环：

1. K/V 先联合压缩为每 token 一份 $$c^{KV}$$；
2. content Key projection 吸收到当前 Query 侧，历史 Key 无需展开；
3. Value projection 移到 attention 聚合之后，并可与 output projection 组合；
4. RoPE 因位置相关无法普通吸收，所以拆成小维度 $$k^R$$ 单独缓存；
5. 实际 cache 是 $$[c^{KV};k^R]$$，而不是完整多头 K/V；
6. Prefill 可以偏向 MHA mode，Decode 更适合 absorbed MQA mode；
7. Paged layout、tile scheduling、TP placement 和低精度决定理论压缩能否转化为性能；
8. MLA 是模型架构，不能由 runtime 给任意 checkpoint 无损开启。

MLA 先减少“每个历史 token 存多少、读多少”。本系列下一篇 [Mamba-2 与 SSD]({% post_url 2026-06-08-mamba2-ssd-state-chunk-matrix %}) 会转向另一条路线，用固定维度的循环状态替代随序列增长的 KV Cache；随后的 [FlashAttention-3]({% post_url 2026-07-02-flashattention-3-hopper-asynchrony-fp8 %}) 会回到单次 dense attention kernel，在 Hopper 上用 TMA、WGMMA 和异步 warp pipeline 提高这些数据进入 Tensor Core 后的执行效率；再往后，[DeepSeek Sparse Attention]({% post_url 2026-08-30-deepseek-v3-2-sparse-attention %}) 会继续减少“究竟访问多少历史 token”。

## 参考资料

- [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- [DeepSeek-V2 Official Repository](https://github.com/deepseek-ai/DeepSeek-V2)
- [FlashMLA: Efficient Multi-head Latent Attention Kernels](https://github.com/deepseek-ai/FlashMLA)
- [FlashMLA New Kernel Deep Dive](https://github.com/deepseek-ai/FlashMLA/blob/main/docs/20250422-new-kernel-deep-dive.md)
- [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437)
- [DeepSeek-V3.2 Technical Report: MLA Execution Modes and Sparse Attention](https://arxiv.org/abs/2512.02556)
