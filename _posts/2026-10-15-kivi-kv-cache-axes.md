---
layout: post
title: "KIVI：Key 和 Value 为什么选择不同的量化轴"
subtitle: "从 2-bit 分组误差到 residual buffer、混合缓存注意力与真实容量预算"
date: 2026-10-15
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 80
technology_year: 2024
mathjax: true
tags: [模型量化, KV Cache, LLM推理]
---

权重量化压缩的是静态的模型参数，而 KV Cache 量化压缩的是推理过程中每个请求不断膨胀的历史状态。即便模型权重已经压到 4-bit，长上下文和高并发依然容易撑爆显存：在自回归解码（decode）阶段，每生成一个新 token，Attention 都要从头到尾读取前面所有层积累的 Key 和 Value，显存容量与读取带宽很快就会成为主瓶颈。

2024 年提出的 KIVI 选择了一条不丢弃历史 token 的路线：把大部分历史 KV 压到极低的 2-bit，同时只在末尾保留一小段高精度残留窗口（residual buffer）。它最核心、也最反直觉的设计决策是：**Key 按通道（per-channel）量化，Value 按 token（per-token）量化。**

明明在显存里 Key 和 Value 的张量形状一模一样，为什么不能套用同一套分组方式？要回答这个问题，必须同时看清三件事：数值异常值分布在不同维度上、Key 与 Value 在 Attention 公式里扮演的角色不同，以及流式解码时缓存沿时间轴不断增长的工程约束。

## 1. Key 改变注意力分布，Value 改变加权内容

先聚焦到单个注意力头（head），省去 batch 和层索引。假设当前已有 $$T$$ 个可见历史 token，每个头的通道维（head dimension）为 $$D$$，缓存张量与当前步的查询向量为：

$$
K,V\in\mathbb R^{T\times D},\qquad q\in\mathbb R^{1\times D}.
$$

单步 decode 的注意力计算可以拆成三步：

$$
s=\frac{qK^T}{\sqrt D},\qquad
p=\operatorname{softmax}(s),\qquad o=pV.
$$

其中 $$s\in\mathbb R^{1\times T}$$ 是各历史 token 的注意力打分（logits），$$p\in\mathbb R^{1\times T}$$ 是归一化后总和为 1 的注意力概率分布，$$o\in\mathbb R^{1\times D}$$ 是该头的输出。注意这里的 $$K$$ 指的是实际参与点积的 Key；若模型使用旋转位置编码（RoPE），$$K$$ 需按对应框架约定保持旋转前后的缓存语义一致。

现在把量化误差引入公式。记反量化重建后的缓存为 $$\widehat K=K+E_K$$、$$\widehat V=V+E_V$$，其中 $$E_K,E_V$$ 分别是 Key 和 Value 的量化误差。首先，Key 误差直接扰动注意力打分：

$$
\widehat s-s=\frac{qE_K^T}{\sqrt D}.
$$

打分再经过非线性的 softmax，就会改变模型“把注意力分给哪些历史 token”。而 Value 决定的则是被选中 token 贡献出的具体内容。记受扰动后的注意力分布为 $$\widehat p=\operatorname{softmax}(\widehat s)$$，最终输出误差满足一个精确的代数分解：

$$
\widehat o-o=(\widehat p-p)V+\widehat pE_V.
$$

第一项 $$(\widehat p-p)V$$ 源于注意力权重分错对象，第二项 $$\widehat pE_V$$ 源于读取了失真的 Value 内容。这一分解说明，孤立地看 $$K$$ 或 $$V$$ 各自的均方误差（MSE）并不足以判断 Attention 输出是否稳定：比如如果 Key 误差恰好给所有 token 的打分加上了同一个常数，softmax 的平移不变性会把它完全抵消；反过来，某个 Value 行即便在整个 $$T\times D$$ 矩阵里只占极小比例，只要它恰好拿走绝大部分注意力权重，它的一点误差就会被直接放大进输出。

KIVI 对主流大语言模型（如 Llama 系列）的缓存分布做实证分析后发现了一个鲜明的分化规律：**Key 矩阵中往往有少数固定通道在几乎所有 token 上持续出现大幅异常值，而 Value 矩阵缺乏这种稳定的通道级异常模式，反而是不同 token 之间的整体幅值差异更为明显。** 这正是 KIVI 对 Key 和 Value 采取不同量化轴的出发点——它是顺应真实模型激活分布的经验设计，而非“对任意矩阵都成立”的普遍数学定理。[KIVI v2，§3.1–3.2](https://arxiv.org/html/2402.02750v2#S3.SS2)

## 2. 2-bit 量化保存的原点不是整数 zero point

进入轴选择对比前，先把单个量化分组（group）的数值定义写准确。对一组有限实数 $$\{x_i\}$$，KIVI 采用非对称 min-max 均匀量化：

$$
m=\min_i x_i,\qquad
\Delta=\frac{\max_i x_i-m}{2^b-1},
$$

$$
c_i=\operatorname{RNE}\!\left(\frac{x_i-m}{\Delta}\right),\qquad
\widehat x_i=m+\Delta c_i.
$$

其中 $$b$$ 是位宽，$$\operatorname{RNE}$$ 表示最近偶数舍入（Round-to-Nearest-Even，即中点向偶数格点舍入）。当 $$b=2$$ 时，$$2^b-1=3$$，离散编码 $$c_i$$ 只能取 $$0,1,2,3$$ 四个整数。需要特别留意术语差异：KIVI 论文沿用习惯把 $$m$$ 称作 zero-point，但在这里 $$m$$ 是**以原始浮点数值为单位的下界原点**，不同于 [仿射量化基础]({% post_url 2026-10-15-quantization-numerical-foundations %}) 中以整数码为单位的 $$z$$。

举个直观例子：对范围 $$[-1,1]$$ 做 2-bit 量化，$$m=-1,\ \Delta=2/3$$，四个重建格点是 $$-1,-1/3,1/3,1$$，网格里并不包含精确的 0（因为 $$-m/\Delta=1.5$$ 不是整数）。如果把浮点原点 $$m$$ 误换成整数零点 $$z$$ 而不调整公式，重建网格就会整体错位。

当整个分组内所有元素完全相等时，$$\max_i x_i - m = 0$$，步长 $$\Delta$$ 会变成 0。下文 CPU 参考代码对此作了显式安全分支：常量组保存浮点原点 $$m$$，设步长为 1、所有编码为 0，从而无损还原该常量。需要说明，这是本文参考代码的防御性约定；官方固定版本 `new_pack.py` 的对应路径直接相减做除法，并未设置同类常量分支，阅读或迁移真实核函数时需单独核对零跨度输入的行为。[固定版 new_pack.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py)

顺便厘清 KIVI 标题中 “asymmetric（非对称）” 的双重含义：在**数值层面**，每组独立记录最小值和最大值，不要求区间关于 0 正负对称；在**策略层面**，Key 与 Value 选用截然不同的量化轴与缓存刷新机制。

## 3. 同一个大通道为什么会污染一整行

提到“按通道”或“按 token”，在二维 $$T\times D$$ 缓存矩阵上最容易把“固定哪一维”和“沿哪一维凑够一组”说混。本文严格采用下表的切片定义（设每组含 $$G$$ 个元素）：

| 量化方式 | 共享一套 $$(m,\Delta)$$ 的元素切片 | 固定哪一维 | 沿哪一维收集 $$G$$ 个元素 |
| --- | --- | --- | --- |
| Key 按通道（per-channel） | $$K[t:t+G,\,d]$$ | 固定通道 $$d$$ | 沿时间轴收集 $$G$$ 个连续 token |
| Value 按 token（per-token） | $$V[t,\,d:d+G]$$ | 固定 token $$t$$ | 沿通道轴收集 $$G$$ 个连续通道 |

用两个 $$4\times 4$$ 的极简矩阵就能看清两种轴为什么各有所长。先构造一个带有持续大通道（第 0 列约为 100）的 Key 矩阵：

$$
K=\begin{bmatrix}
100&0&1&-1\\
101&1.5&1.5&-0.5\\
102&0.5&2&0\\
103&1&2.5&0.5
\end{bmatrix}.
$$

假设我们错误地对 Key 按 token（逐行）做 2-bit 量化：第一行 4 个通道共享一套参数，最小值 $$-1$$、最大值 $$100$$，步长一下子被拉宽到 $$101/3\approx 33.67$$。结果同一行里原本精细的普通通道数值 $$0$$ 和 $$1$$ 全被挤进最低码，整行崩塌成 $$[100,-1,-1,-1]$$——**一个异常大通道毁掉了同 token 的所有其余通道**。

换成按通道（逐列）跨 4 个 token 共享参数后，大通道被关进了自己的列里：第 0 列独立使用格点 $$100,101,102,103$$，第 1 列独立使用格点 $$0,0.5,1,1.5$$，其余两列也各自保有极窄的动态范围。在这个特意挑选的算例里，按通道量化甚至能无损还原整个 $$K$$。

当然，真实模型权重与激活不会恰好踩在均匀格点上，这里的“零误差”旨在凸显隔离效应：持续偏大的通道不再拉宽其他通道的量化步长。再配一个查询向量 $$q=[0,1,0,0]$$（关注第 1 列）来观察注意力分布：原始矩阵的最高注意力落在第 2 个 token（索引 1）；按 token 量化后，最高注意力竟偏移到了第 4 个 token（索引 3）；按通道量化则完整保住了原始注意力排序。

再看另一面的 Value 矩阵，这里构造跨 token 幅值剧烈跳变的情形（第 0 行全为 $$-100$$，第 2 行全为 $$+100$$）：

$$
V=\begin{bmatrix}
-100&-100&-100&-100\\
1&0&1&0\\
100&100&100&100\\
0&0&0&0
\end{bmatrix},\qquad p=[0,1,0,0].
$$

这里直接把注意力权重设为 one-hot 向量 $$p=[0,1,0,0]$$，以便把观察焦点隔离在 Value 误差上（实际有限 logits 经 softmax 后不会产生严格零概率，但高置信度注意力非常接近这一极端）。显然真实输出应为第二行 $$[1,0,1,0]$$。

如果对 Value 按 token（逐行）量化，第二行独立使用 $$[0,1]$$ 区间，能够精准重建 $$[1,0,1,0]$$。但如果改成按通道（逐列）跨 token 共享参数，另外两行毫无注意力权重的 $$-100$$ 和 $$+100$$ 会把每一列的步长撑到 $$200/3$$，导致第二行里的 $$1$$ 和 $$0$$ 全部被扭曲成 $$100/3\approx 33.3333$$——**完全没被注意到的无关 token，反而决定了关键 token 的重建分辨率。**

由此可见，对 Value 按 token 分组的核心价值在于**切断无关历史 token 对当前重要 token 的幅值污染**。当然，单个 token 内部不同通道之间依然可能存在分布不均，所以 KIVI 仍需配合更细的通道分组 $$G$$ 和末尾高精度残留，而不是仅凭切换量化轴就能无条件保证质量。

下面的纯标准库参考脚本以 $$G=4$$ 复现上述 Key、Value 对比，并附带一个“低位在前、每字节装 4 个 2-bit 编码”的教学打包函数（显式保存逻辑长度；注意这不同于官方基于 INT32 容器的物理打包布局）。参考函数聚焦于有限、非空的规则小矩阵，在步长不可表示或中间量非有限时直接抛出异常，用来透明核对分组数值逻辑（不替代 FP16/BF16 GPU 后端）。

<!-- example: kivi-axes-and-2bit-reconstruction -->
```python
from math import exp, isclose, isfinite, sqrt

def quantize_group(values):
    if not values or not all(isfinite(v) for v in values):
        raise ValueError("finite nonempty group required")
    origin, top = min(values), max(values)
    if top == origin:
        codes, step = [0] * len(values), 1.0
    else:
        step = (top - origin) / 3
        if not isfinite(step) or step <= 0:
            raise ValueError("step is outside this float reference's range")
        codes = [min(3, max(0, round((v - origin) / step))) for v in values]
    restored = [origin + step * c for c in codes]
    if not all(isfinite(v) for v in restored):
        raise ValueError("reconstruction is outside this float reference's range")
    return codes, origin, step, restored

def check_matrix(matrix):
    if (not matrix or not matrix[0]
            or any(len(row) != len(matrix[0]) for row in matrix)
            or not all(isfinite(v) for row in matrix for v in row)):
        raise ValueError("finite nonempty rectangular matrix required")

def qdq_rows(matrix):
    check_matrix(matrix)
    return [quantize_group(row)[3] for row in matrix]

def qdq_columns(matrix):
    check_matrix(matrix)
    columns = [quantize_group(list(col))[3] for col in zip(*matrix)]
    return [list(row) for row in zip(*columns)]

def weighted(probabilities, rows):
    check_matrix(rows)
    if (len(probabilities) != len(rows)
            or not all(isfinite(p) and p >= 0 for p in probabilities)):
        raise ValueError("finite nonnegative probabilities must match Value")
    result = [sum(p * row[d] for p, row in zip(probabilities, rows))
              for d in range(len(rows[0]))]
    if not all(isfinite(v) for v in result):
        raise ValueError("weighted result is outside this float reference's range")
    return result

def pack2(codes):
    if any(type(c) is not int or not 0 <= c <= 3 for c in codes):
        raise ValueError("2-bit integer codes required")
    data = bytearray((len(codes) + 3) // 4)
    for i, c in enumerate(codes):
        data[i // 4] |= c << (2 * (i % 4))
    return bytes(data), len(codes)

def unpack2(data, length):
    if (not isinstance(data, (bytes, bytearray)) or type(length) is not int
            or not 0 <= length <= 4 * len(data)):
        raise ValueError("invalid logical length")
    return [(data[i // 4] >> (2 * (i % 4))) & 3 for i in range(length)]

key = [[100.0, 0.0, 1.0, -1.0], [101.0, 1.5, 1.5, -0.5],
       [102.0, 0.5, 2.0, 0.0], [103.0, 1.0, 2.5, 0.5]]
key_token, key_channel = qdq_rows(key), qdq_columns(key)
assert key_channel == key
assert key_token[0] == [100.0, -1.0, -1.0, -1.0]
print("Key per-token first row:", key_token[0])
print("Key per-channel first row:", key_channel[0])

query = [0.0, 1.0, 0.0, 0.0]
def attention_probabilities(keys):
    check_matrix(keys)
    if len(keys[0]) != len(query):
        raise ValueError("Key and Query dimensions differ")
    logits = [sum(q * k for q, k in zip(query, row)) / sqrt(len(query))
              for row in keys]
    if not all(isfinite(v) for v in logits):
        raise ValueError("logits are outside this float reference's range")
    peak = max(logits)
    shifted = [v - peak for v in logits]
    if not all(isfinite(v) for v in shifted):
        raise ValueError("logit differences are outside this float reference's range")
    unnormalized = [exp(v) for v in shifted]
    return [v / sum(unnormalized) for v in unnormalized]

p_original = attention_probabilities(key)
p_token = attention_probabilities(key_token)
p_channel = attention_probabilities(key_channel)
assert p_channel == p_original
assert max(range(4), key=p_original.__getitem__) == 1
assert max(range(4), key=p_token.__getitem__) == 3
assert max(abs(a - b) for a, b in zip(p_original, p_token)) > 0.1
print("Key attention, original / per-token:", p_original, p_token)

value = [[-100.0] * 4, [1.0, 0.0, 1.0, 0.0],
         [100.0] * 4, [0.0] * 4]
p = [0.0, 1.0, 0.0, 0.0]
out_token = weighted(p, qdq_rows(value))
out_channel = weighted(p, qdq_columns(value))
assert out_token == [1.0, 0.0, 1.0, 0.0]
assert all(isclose(v, 100 / 3, abs_tol=1e-12) for v in out_channel)
print("Value output, per-token:", out_token)
print("Value output, per-channel:", out_channel)

codes = quantize_group([100.0, 101.0, 102.0, 103.0])[0]
packet, length = pack2(codes)
assert packet == bytes([0xE4]) and unpack2(packet, length) == codes
packet, length = pack2([0, 1, 2])
assert unpack2(packet, length) == [0, 1, 2]  # padding is not a fourth value
assert quantize_group([5.0] * 4)[3] == [5.0] * 4
assert quantize_group([0.0] * 4)[3] == [0.0] * 4
print("first-column codes:", codes)
```

上面的静态示例刚好凑齐了完整分组。一旦进入真实自回归生成的流式缓存，没凑够一组的新 Key 不会被勉强量化，而是先暂存在高精度残留区（residual buffer）里；Value 则因为每次到达都是完整的一行通道，只要头维度 $$D$$ 能按 $$G$$ 整除（或遵循后端约定的补齐规则）即可随时成组。

## 4. 时间分组带来了一个流式问题

静态分析完量化轴，马上就会撞上一个工程难题：**decode 阶段 token 是一个一个冒出来的。**

对按 token 量化的 Value 来说，这毫不费力：新 token 刚算出来，它的全部 $$D$$ 个通道已经齐备，随时可以算出本行的最小、最大值并分组量化。但按通道量化的 Key 需要把时间轴上连续 $$G$$ 个 token 凑成一组——刚来的新 token，同组后面那几个 token 压根还没生成呢！如果每多生成一个 token 就把全部历史重新扫描、重新量化一遍，既浪费算力，又会不断推翻已写入显存的旧编码和参数，彻底破坏只追加（append-only）的缓存布局。

KIVI 用一套**双区混合缓存**优雅地化解了这个矛盾：把每层的 Key 和 Value 各自拆成“已封存的 2-bit 量化历史”与“末尾的高精度浮点残留区”。这里的“高精度（full precision）”指的是模型原有的 FP16/BF16 推理精度，而非升格成 FP32。

理解这套状态机，必须分清两个容易混淆的超参数：
- **量化分组大小 $$G$$（group size）**：决定每多少个元素共享一套 $$(m,\Delta)$$。对 Key 是同一通道上连续 $$G$$ 个 token，对 Value 是同一 token 内连续 $$G$$ 个通道。
- **残留窗口长度 $$R$$（residual length）**：控制高精度残留区的封存周期或保留上限。为了保证整段封存时刚好切出整数个 Key 分组，要求 $$R$$ 能被 $$G$$ 整除，但 $$R$$ 通常大于 $$G$$（例如论文主实验取 $$G=32,\ R=128$$）。[KIVI v2，§3.3 与 §4.1](https://arxiv.org/html/2402.02750v2#S3.SS3)

由于两个张量成组所需的维度不同，它们的残留区刷新策略天生是不对称的：

```text
Key（凑满整段再批量封存）：
  新 K 追加进 residual → 长度满 R 时整段按每 G 个 token 分组量化并入历史 → residual 清空
  ⇒ 持久化后的 Key residual 长度周期性在 0, 1, ..., R-1 之间锯齿波动

Value（滑动窗口 FIFO）：
  新 V 追加进 residual → 长度超过 R 时将最老的 1 行按每 G 个通道量化并入历史
  ⇒ 预热满之后，持久化后的 Value residual 长度恒定保持为 R
```

这种不对称直接影响了对最近上下文的保护窗口：Value 始终稳稳保留最近 $$R$$ 个 token 的浮点状态；而 Key 在刚完成一次整段封存后，持久化残留区瞬间归零。论文提到的“Key 平均拥有约 $$R/2$$ 的高精度窗口”指的是长期平均值——更精确地说，在单 token decode 持久化后的完整周期里均匀采样（长度依次取 $$1,2,\ldots,R-1,0$$），平均长度是 $$(R-1)/2$$，绝不能误解为每一步都至少保留 $$R/2$$ 个浮点 Key。

## 5. 当前计算和持久状态是两个时点

光知道残留区怎么刷新，还不足以精确还原单步 decode 的 Attention 计算。还有一个容易被忽略的时序问题：**当新 token 触发封存或 FIFO 弹出时，是先算完当前步 Attention 再封存，还是先封存再算 Attention？**

论文 Appendix A 的 Algorithm 1 与固定官方实现（commit `876b4d2` 的 `LlamaFlashAttention_KIVI`）在这点上选择了不同顺序：

```text
论文 Algorithm 1：
  追加新 K/V → 立刻触发 K 封存与 V FIFO → 用更新后的混合缓存算 Attention → 保存状态

固定版 Flash decode 实现：
  追加新 K → 立刻用含新 K 的缓存算当前 logits → 若满 R 则封存 K → 全局 softmax
  → 追加新 V → 立刻用含新 V 的缓存算当前输出 → 若超 R 则移走最老的 V → 保存状态
```

别小看这一先一后的差别：在固定版 Flash decode 实现中，刚好把 Key residual 填满到 $$R$$ 的那个新 token，在**当次计算 logits 时**仍走浮点高精度分支，直到算完 logits 才随整段一起封存进 2-bit 历史；同理，Value 在当次计算输出时也会短暂出现 $$R+1$$ 行浮点状态，算完输出才把最老那一行挤出 FIFO。[论文 Algorithm 1](https://arxiv.org/html/2402.02750v2#A1)、[固定版 llama_kivi.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py)

用 $$R=4,\ G=2$$ 追踪固定版 Flash decode 从空缓存起步的前 9 步，能一目了然地看到“当前计算快照”与“落盘持久化状态”之间的错位（下表只列浮点分支长度，量化历史与浮点分支合起来始终覆盖全部已生成 token）：

| 总 token 数 | 当前 logits 用到的 K 浮点长度 | 保存后的 K 浮点长度 | 当前输出用到的 V 浮点长度 | 保存后的 V 浮点长度 |
| ---: | ---: | ---: | ---: | ---: |
| 3 | 3 | 3 | 3 | 3 |
| 4 | 4 | 0 | 4 | 4 |
| 5 | 1 | 1 | 5 | 4 |
| 8 | 4 | 0 | 5 | 4 |
| 9 | 1 | 1 | 5 | 4 |

请重点盯住第 9 步：计算这一步 Attention 时，Key 的分界线是 **“8 个量化历史 + 1 个浮点残留”**，而 Value 的分界线却是 **“4 个量化历史 + 5 个浮点残留”**。两者边界完全不同，因此绝不能拿 Key 的切分点去切 Value 的注意力权重！

下面这段纯状态机脚本只追踪 token 编号，专门核对 `k_compute`、`v_compute`（当前步计算快照）与 `kq/kr/vq/vr`（持久化状态）的转移关系。其中 $$R=4,\ G=2$$ 仅作状态演示尺寸——实际官方原生 2-bit 打包将 16 个 2-bit 编码装进一个 INT32 容器，核函数对 $$G$$ 和 $$R$$ 还有相应的对齐要求。

<!-- example: kivi-streaming-compute-versus-persist -->
```python
def trace(residual_length=4, group_size=2, steps=9):
    if (type(group_size) is not int or type(residual_length) is not int
            or group_size <= 0 or residual_length <= 0
            or residual_length % group_size):
        raise ValueError("positive G and R with R divisible by G required")
    if type(steps) is not int or steps < 0:
        raise ValueError("nonnegative integer step count required")
    kq, kr, vq, vr = [], [], [], []
    snapshots = []
    for token in range(1, steps + 1):
        kr.append(token)
        k_compute = (kq.copy(), kr.copy())  # current logits are formed now
        if len(kr) == residual_length:
            assert len(kr) % group_size == 0
            kq.extend(kr)
            kr = []
        # global softmax belongs here, after the logits have been formed
        vr.append(token)
        v_compute = (vq.copy(), vr.copy())  # current output is formed now
        if len(vr) > residual_length:
            assert len(vr) == residual_length + 1
            vq.append(vr.pop(0))

        expected = list(range(1, token + 1))
        assert k_compute[0] + k_compute[1] == expected
        assert v_compute[0] + v_compute[1] == expected
        assert kq + kr == expected and vq + vr == expected
        assert len(kq) % residual_length == 0
        assert 0 <= len(kr) < residual_length
        assert len(vr) == min(token, residual_length)
        snapshots.append((k_compute, v_compute, kr.copy(), vr.copy()))
        print(token, "compute K/V full:", len(k_compute[1]), len(v_compute[1]),
              "persist K/V full:", len(kr), len(vr))
    return snapshots

states = trace()
assert [len(s[2]) for s in states] == [1, 2, 3, 0, 1, 2, 3, 0, 1]
assert [len(s[3]) for s in states] == [1, 2, 3, 4, 4, 4, 4, 4, 4]
key_compute, value_compute, _, _ = states[-1]
assert key_compute == (list(range(1, 9)), [9])
assert value_compute == (list(range(1, 5)), list(range(5, 10)))
```

在首阶段预填充（prefill，一次性并行处理整段输入 prompt）时，同样需要区分“当前计算”与“留给后续 decode 的缓存”。固定版 Flash 路径会先用完整的原始浮点 K/V 完成 prompt 自注意力计算，之后再把产生的 K/V 切分打包成量化历史与浮点残留供 decode 使用，从而保证首阶段输出不受 KV 量化影响。[固定版 prefill 分支](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py)

## 6. 混合缓存也只能有一个全局 softmax

当 Key 被拆成量化历史 $$\widehat K_q$$ 与浮点残留 $$K_r$$ 两段存放时，点积打分可以拆开各算各的：

$$
s_q=\frac{q\widehat K_q^T}{\sqrt D},\qquad
s_r=\frac{qK_r^T}{\sqrt D}.
$$

但到了 softmax 这一步，归一化分母必须横跨全部可见 token：

$$
p=\operatorname{softmax}\!\left(\operatorname{Concat}(s_q,s_r)\right).
$$

如果图省事分别算 $$\operatorname{softmax}(s_q)$$ 和 $$\operatorname{softmax}(s_r)$$ 再把两段结果直接相加，就会酿成大错：两段各自归一化成总和为 1 的概率分布，相当于直接抹掉了“量化历史区”与“浮点残留区”之间的真实打分高低对比（总权重还变成了 2）。工程上固然可以用类似在线 softmax（online softmax）的分块融合核函数来避免显式拼接，但无论怎样分块，最终数学上都必须等价于一次全局归一化。

算完统一的全局注意力分布 $$p$$ 之后，再**按照 Value 自己的历史/残留分界线**把 $$p$$ 切成 $$p_{vq}$$ 和 $$p_{vr}$$ 两段，分别与量化 Value 和浮点 Value 加权求和：

$$
o=p_{vq}\widehat V_q+p_{vr}V_r.
$$

固定版官方实现正是如此操作：先拼起 Key 两路打分做统一 softmax，再按 `value_full_length` 切分概率权重；针对量化历史部分的矩阵乘则通过融合反量化核函数在寄存器内边解包边乘加，无需先把整个 2-bit 缓存完整解压回显存。[固定版模型路径](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py)、[固定版 matmul.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/matmul.py)

延续上节第 9 步的分界（Key 拆为 8+1，Value 拆为 4+5），构造一个能手算到底的数值例子：假设前 8 个历史 token 的打分都是 0，第 9 个最新 token 的打分是 $$\ln 9$$。全局 softmax 的分母为 $$8\cdot e^0 + e^{\ln 9} = 8+9=17$$，因此前 8 个 token 各占权重 $$1/17$$，第 9 个占 $$9/17$$。若 9 个 token 的 Value 第 0 维依次取 $$1,2,\ldots,9$$，则正确加权输出为：

$$
\frac{1+\cdots+8+9\times9}{17}=\frac{117}{17}
\approx6.882353.
$$

反之，如果错把两段各自独立 softmax 再相加，前 8 个的均值为 $$4.5$$、第 9 个独占权重 1 贡献 $$9$$，总和暴涨成 $$13.5$$，偏差超过一倍。下面的参考代码假设量化历史已解出为给定浮点块，专门验证“全局 softmax + 按 Value 独立分界切分”的计算逻辑（同时断言用 Key 分界去切 Value 会直接报错）。

<!-- example: kivi-global-softmax-and-value-boundary -->
```python
from math import exp, isclose, isfinite, log, sqrt

def dot(a, b):
    if not a or len(a) != len(b) or not all(isfinite(v) for v in a + b):
        raise ValueError("finite vectors with equal nonzero dimensions required")
    result = sum(x * y for x, y in zip(a, b))
    if not isfinite(result):
        raise ValueError("dot product is outside this float reference's range")
    return result

def softmax(logits):
    if not logits or not all(isfinite(v) for v in logits):
        raise ValueError("finite nonempty logits required")
    peak = max(logits)
    shifted = [v - peak for v in logits]
    if not all(isfinite(v) for v in shifted):
        raise ValueError("logit differences are outside this float reference's range")
    exponentials = [exp(v) for v in shifted]
    total = sum(exponentials)
    return [v / total for v in exponentials]

def weighted(probabilities, rows):
    if (not rows or not rows[0] or len(probabilities) != len(rows)
            or any(len(row) != len(rows[0]) for row in rows)
            or not all(isfinite(v) for row in rows for v in row)
            or not all(isfinite(p) and p >= 0 for p in probabilities)):
        raise ValueError("probabilities must match this Value partition")
    result = [sum(p * row[d] for p, row in zip(probabilities, rows))
              for d in range(len(rows[0]))]
    if not all(isfinite(v) for v in result):
        raise ValueError("weighted result is outside this float reference's range")
    return result

query = [sqrt(2), 0.0]
key_quant_restored = [[0.0, 0.0] for _ in range(8)]
key_full = [[log(9), 0.0]]
value_quant_restored = [[float(t), -float(t)] for t in range(1, 5)]
value_full = [[float(t), -float(t)] for t in range(5, 10)]
old_logits = [dot(query, k) / sqrt(2) for k in key_quant_restored]
new_logits = [dot(query, k) / sqrt(2) for k in key_full]
probabilities = softmax(old_logits + new_logits)
v_boundary = len(value_quant_restored)  # 4, not the Key boundary 8
old_out = weighted(probabilities[:v_boundary], value_quant_restored)
new_out = weighted(probabilities[v_boundary:], value_full)
mixed = [a + b for a, b in zip(old_out, new_out)]
dense = weighted(probabilities, value_quant_restored + value_full)
assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(mixed, dense))
assert isclose(mixed[0], 117 / 17, abs_tol=1e-12)
assert isclose(sum(probabilities), 1.0, abs_tol=1e-12)

wrong_p = softmax(old_logits) + softmax(new_logits)
wrong = weighted(wrong_p, value_quant_restored + value_full)
assert isclose(sum(wrong_p), 2.0, abs_tol=1e-12)
assert isclose(wrong[0], 13.5, abs_tol=1e-12)
try:
    weighted(probabilities[:len(key_quant_restored)], value_quant_restored)
except ValueError:
    pass
else:
    raise AssertionError("the Key boundary was incorrectly accepted for Value")
print("global probabilities:", probabilities)
print("mixed output:", mixed, "separate-softmax error:", wrong)
```

需要说明，分段混合路径与完整解压后的参考结果一致，只说明分段切分与全局 softmax 实现无误；前文分解中的量化误差 $$E_K$$ 与 $$E_V$$ 依然存在于量化历史中，不会因为归一化正确而消失。

## 7. 2-bit 不等于整个服务显存缩小八倍

看到“FP16 压到 2-bit”，很容易下意识除以 8 得出“省 8 倍显存”。实际落地前，必须把元数据、残留区以及头数结构算清。

先看未量化 KV Cache 的基线占用。设模型有 $$L$$ 层、并发批大小为 $$B$$、每层实际保存 $$H_{kv}$$ 个 KV 头、头维度为 $$D$$、每个浮点元素占 $$f$$ 字节（FP16/BF16 时 $$f=2$$），上下文长度为 $$T$$，则 K 和 V 两份缓存的主体字节数为：

$$
M_{\mathrm{full}}=2LBH_{kv}TDf.
$$

注意公式里乘的是实际缓存的 KV 头数 $$H_{kv}$$，而非 Query 头数 $$H_q$$：在采用分组查询注意力（GQA）或多查询注意力（MQA）的现代模型里，多个 Query 头共享一组 KV 头，$$H_{kv}$$ 远小于 $$H_q$$，千万别按 $$H_q$$ 重复算账（同时也要核对所选代码分支是否完整支持 GQA）。

再看 2-bit 量化区自身的真实位宽。每个分组除了 2-bit 编码，还要配套存一个浮点原点 $$m$$ 和一个浮点步长 $$\Delta$$。以最常见的 $$G=32$$ 且原点与步长均用 FP16（各 16 bit）为例，均摊到每个元素的真实成本是：

$$
2+\frac{16+16}{32}=3\ \text{bits}.
$$

哪怕完全不计残留区和对齐填充，量化历史相对于 16-bit 基线的理论上限也只是 $$16/3\approx 5.33$$ 倍，而不是 8 倍。查看固定版 `new_pack.py` 可知，其 min/max 与步长张量默认跟随输入张量的 dtype，因此核算元数据时应按实际数据类型计入，不能漏算或一律假设为 FP32。[固定版 new_pack.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py)

把残留区也纳进账本：记持久化后 Key、Value 的浮点残留长度分别为 $$r_K,r_V$$，编码位宽为 $$b$$，原点与步长各占 $$e$$ 字节，浮点残留每元素占 $$f$$ 字节。在 Key 量化历史长度与 Value 通道维都恰好整除 $$G$$、且暂不计对齐填充的前提下，单层、单 KV 头、单请求的 KV 缓存字节数为：

$$
M=D\left[
(2T-r_K-r_V)\left(\frac b8+\frac{2e}{G}\right)
+(r_K+r_V)f
\right].
$$

整批推理的总占用再乘上 $$LBH_{kv}$$ 即可。代入一组典型长上下文数字感受一下：取 $$T=4096,\ D=128,\ G=32,\ R=128$$，在恰好完成一次 Key 封存的持久状态下有 $$r_K=0,\ r_V=128$$，取 $$b=2,\ e=f=2$$：
- **未量化基线**：单层单 KV 头占用 $$2\times 4096\times 128\times 2 = 2\ \text{MiB}$$；
- **KIVI 混合缓存**：量化历史占 $$378\ \text{KiB}$$，浮点残留占 $$32\ \text{KiB}$$，合计 $$410\ \text{KiB}$$，实际压缩比约 $$5.0\times$$。

真实推理引擎中还要额外留出打包对齐填充、张量元数据、临时 logits 缓冲和核函数工作区，而且模型权重本身并不会因为压缩了 KV Cache 而同步缩小。上下文较短时，固定大小的浮点残留区占比高，显存节省会进一步打折；上下文很长时容量优势才真正凸显，但最终能否转化为端到端延迟或吞吐收益，还要看在线量化写入、融合反量化读取与 Attention 核函数的执行效率。论文报道的高吞吐提升很大程度上来自显存释放后得以拉大并发 batch size，不能直接换算为固定单请求的纯延迟加速比。[KIVI v2，§4.2.4](https://arxiv.org/html/2402.02750v2#S4.SS2.SSS4)

## 8. KIVI 保留了历史位置，但改变了历史数值

从系统设计维度看，KIVI 与其他 KV 优化手段处于不同正交轴上：它不像 KV 驱逐（eviction）那样直接删除历史 token，也不像 GQA/MQA 那样修改模型架构减少 KV 头数，而是完整保留全部历史位置、以更低位宽近似历史数值。这些技术以及 PagedAttention 分页显存管理在理念上互补，但组合落地时必须重新适配缓存物理布局与核函数入口，无法只靠叠加配置开关直接生效。

落到具体源码实现时，也要把“算法原理”、“容量公式”和“某一版本代码的全路径支持”区分开。例如固定版源码中的普通 `LlamaAttention_KIVI` 分支对 KV 头分组数有显式约束；Flash 分支虽在多处引入了 `repeat_kv`，仍需针对短序列、量化历史为空等边界条件逐一验证 GQA 兼容性。本文全部脚本仅以 Python 标准库验证数值、状态转移与容量公式，不代表对 Torch/Triton/CUDA 真实核函数、下游任务精度或 GPU 实测性能的复现。[固定版模型实现](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py)

此外，论文强调的 **tuning-free（免调优/免校准）** 指的是无需像 AWQ、GPTQ 那样提前准备离线校准集或搜索量化缩放系数——每组到达后直接在线计算 min/max 即可完成量化。这并不意味着超参数 $$G,R$$ 可以随意设定，也不意味着 2-bit 量化对所有任务都无损。长文本大海捞针检索、位置敏感任务以及超长自回归解码中的误差累积，都必须在量化后的完整模型上实测评估，不能仅凭单矩阵的静态重构 MSE 拍板。

若希望沿这条主线继续深入，可对比 [NVFP4 KV Cache]({% post_url 2026-06-02-nvfp4-kv-cacheblackwell %})，看新一代 4-bit 浮点编码、微块缩放与 Blackwell 硬件执行如何改写权衡；或者延伸阅读 [QuantSpec]({% post_url 2026-05-21-QuantSpec-Self-Speculative-Decoding-with-Hierarchical-Quantized-KV-Cache-for-Long-Context-Inference-Acceleration %})，了解当量化 KV Cache 遇上推测解码（speculative decoding）时，草稿与目标模型如何维护不同缓存视图并处理 token 接受、拒绝与回滚（这超出了 KIVI 单向追加状态机的范围）。

回顾全篇，KIVI 真正值得记住的远不止“KV 能压到 2-bit”这一句口号，而是环环相扣的三层设计对齐：**数值轴上**，Key 按通道隔离异常大列，Value 按 token 隔离无关行的幅值污染；**时间轴上**，Key 攒满整段 $$R$$ 再批量封存，Value 用 FIFO 恒定保留最近 $$R$$ 行；**计算时点上**，两路 Key 打分必须合并做一次全局 softmax，再按 Value 各自的分界线加权聚合。只有把数值轴、时间轴和计算时点全部对齐，一套流式 KV 量化方案才算真正自洽。

## 参考资料

- [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache，arXiv v2](https://arxiv.org/html/2402.02750v2)：方法、实验与 Appendix A；该修订为 2024-07-25，研究首发于 2024 年 2 月。
- [固定版 models/llama_kivi.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py)：prefill、decode、两种缓存边界与状态更新顺序。
- [固定版 quant/new_pack.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py)：min-max 量化、分组轴与 packing。
- [固定版 quant/matmul.py](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/matmul.py)：量化缓存矩阵乘法入口。上述代码引用均固定在同一 commit，不代表其他版本或其他后端的兼容性矩阵。
