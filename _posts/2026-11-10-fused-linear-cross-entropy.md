---
layout: post
title: "融合 LM Head 与交叉熵：不保存整张 Logits 怎样仍算对损失和梯度"
subtitle: "从词表投影的张量寿命出发，推导稳定归一化、分块梯度与提前反向计算的接口边界"
date: 2026-11-10
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 60
technology_year: 2024
mathjax: true
tags: [GPU优化, 分布式训练]
---

在大型语言模型训练中，Transformer 主体输出的隐藏状态（hidden states）宽度通常只有几千，但最后一层的 **LM head**（语言模型输出投影头）却要为每一个 token 位置打出覆盖整个词表的分数（**logits**，送入 softmax 之前的未归一化实数打分）。当词表高达十几万、单批训练包含数千个 token 时，这最后一步投影会骤然炸出一张比隐藏状态大几十倍的巨型 logits 张量。

在 PyTorch 默认的自动微分路径里，直接写 `F.cross_entropy(x @ w.T, targets)` 会把这张完整的 logits（甚至转成 FP32 的副本）一直囤在显存里，等到 `loss.backward()` 计算完交叉熵梯度后才释放——尽管 `mean` 或 `sum` 归约最终只输出一个标量！**融合 LM head 与交叉熵（Fused Linear Cross Entropy, FLCE）**的核心思路正是打断这种囤积：既然每个位置的交叉熵可以独立算出，就按块生成一小片 logits，立刻算完损失和该块对输入与权重的梯度，随即释放这一片 logits，绝不让全部位置的词表分数同时驻留显存。

需要明确的是，融合并不会跳过其他词表项——完整 softmax 的分母依然依赖全词表分数。下文先推导前向归一化与反向梯度为何允许“即产即消”，再拆解 [Liger Kernel 的 FLCE 路线](https://arxiv.org/html/2410.10989v1#S3)如何按 token 维分块，以及更细粒度的词表 tile 路线（Cut Cross-Entropy）又改变了哪一层存储。

## 从 Hidden States 到词表，形状怎样放大

假设已经完成自回归 next-token 标签对齐，共有 $$R$$ 个参与计算的 token 位置，隐藏层宽度为 $$H$$，词表大小为 $$V$$。沿用 PyTorch `nn.Linear` 的权重布局约定（暂不计 bias）：

$$
X\in\mathbb R^{R\times H},\qquad
W\in\mathbb R^{V\times H},\qquad
Z=XW^T\in\mathbb R^{R\times V}
$$

权重 $$W$$ 的第 $$j$$ 行对应词表中第 $$j$$ 个词元的分类向量，$$z_{ij}$$ 就是第 $$i$$ 个位置对词元 $$j$$ 的未归一化打分（logit）。

用一组现代 LLM 的典型数字感受一下体积爆炸：取 $$R=8192$$、$$H=4096$$、$$V=131072$$，存储格式为 BF16（每元素 2 字节）。隐藏状态 $$X$$ 只有 **64 MiB**，整张 LM head 权重 $$W$$ 是 **1 GiB**，而完整 $$Z$$ 一下子飙到 **2 GiB**；如果交叉熵为了数值稳定再把整张 logits 物化成一份 FP32 副本，单是这张中间张量就会吞掉 **4 GiB** 显存。很多时候前面几十层 Transformer 都跑得好好的，恰恰在最后一层的这个显存尖峰上触发 OOM。

问题的突破口就藏在数据依赖里：每个 token 行的损失和梯度，真的必须等全部 $$R$$ 行的 $$R\times V$$ 矩阵都算完才能开始吗？并非如此。只要各行损失可以各自独立计算，就能把 $$R$$ 行切成小块，边投影、边算梯度、边释放。

## 一行交叉熵需要什么信息

先限定最标准的训练目标：**hard-label**（每个位置只有一个唯一正确的目标类别 $$y_i$$）、无类别权重（class weights）、无标签平滑（label smoothing）。第 $$i$$ 行的 softmax 概率与负对数似然损失为：

$$
p_{ij}=\frac{e^{z_{ij}}}{\sum_{k=0}^{V-1}e^{z_{ik}}},
\qquad
\ell_i=-\log p_{i,y_i}
$$

直接对 $$z_{ij}$$ 取指数极易上溢或下溢。工业实现都会先减去该行最大值 $$m_i=\max_j z_{ij}$$，求出缩放后的指数和 $$s_i=\sum_{j=0}^{V-1} e^{z_{ij}-m_i}$$，从而得到数值稳定的等价形式：

$$
\ell_i=(m_i-z_{i,y_i})+\log s_i,
\qquad
p_{ij}=\frac{e^{z_{ij}-m_i}}{s_i}
$$

可以看到，尽管分子只取目标词元 $$z_{i,y_i}$$，分母 $$s_i$$ 仍要扫遍全部 $$V$$ 个词表项。因此融合只是重构了中间张量的生命周期，保持的仍是精确的稠密交叉熵，而不是只抽样部分负类的 sampled softmax。

更进一步，这对归一化统计量 $$(m, s)$$ 还支持**分块在线合并**。假设词表被切成两段，分别算出了各自的最大值与局部指数和 $$(m, s)$$ 与 $$(\widetilde m, \widetilde s)$$，令共同最大值 $$m'=\max(m,\widetilde m)$$，只要把两段指数和各自乘上修正系数换算到新刻度 $$m'$$ 下再相加（因为 $$e^{z-m}\cdot e^{m-m'}=e^{z-m'}$$）：

$$
m'=\max(m,\widetilde m),\qquad
s'=s e^{m-m'}+\widetilde s e^{\widetilde m-m'}
$$

合并后的 $$(m', s')$$ 与一口气扫完整个词表在数学上完全一致。这就是 [Online Normalizer](https://arxiv.org/html/1805.02867v2#S3) 能够沿词表维切片流式累加的代数基础，也为后文更细粒度的片上 tile 路线提供了核心工具。

在公式落地时，保留 $$(m, s)$$ 还有一个隐蔽的精度细节：如果某一行所有 logits 都很大（例如全是 $$10^{16}$$），真实损失应当精确等于 $$\log V$$。如果代码先把 `log_sum_exp = m + log(s)` 舍入成一个浮点数，再减去同样巨大的 $$z_{i,y_i}$$，巨大的 $$m$$ 会把小数部分 $$\log s$$ 直接吞掉，相减后丢光精度；而直接按 $$(m-z_{i,y_i})+\log s$$ 计算，大数先相消，就能稳稳保住 $$\log s$$ 的有效位（当然，它无法挽回输入 logits 在上游运算中已经损失的差异）。

## 梯度说明了哪些大张量可以及时消费

设全部 $$R$$ 行中未被忽略的有效标签行集合为 $$\mathcal I$$，有效行数 $$N_{\mathrm{valid}}=\lvert\mathcal I\rvert>0$$。采用有效行均值归约时，整体标量损失为：

$$
\mathcal L=\frac1{N_{\mathrm{valid}}}\sum_{i\in\mathcal I}\ell_i
$$

对每个位置 $$i$$、词表类 $$j$$ 的 logit 求偏导：因为 **log-sum-exp**（$$\log\sum_k e^{z_{ik}}$$）的导数恰好是 softmax 概率 $$p_{ij}$$，目标项 $$-z_{i,y_i}$$ 的导数是负的 **one-hot** 指示函数 $$-\mathbf1[j=y_i]$$，所以整张 logits 梯度矩阵 $$D \in \mathbb R^{R\times V}$$ 的元素非常简洁：

$$
D_{ij}=\frac{\partial\mathcal L}{\partial z_{ij}}
=\frac{\mathbf1[i\in\mathcal I]}{N_{\mathrm{valid}}}
\left(p_{ij}-\mathbf1[j=y_i]\right)
$$

这个“预测概率减真实 one-hot”正是最小化负对数似然的梯度方向。顺着线性层 $$Z=XW^T$$ 继续反传，就能得到隐藏状态和输出权重的梯度：

$$
\frac{\partial\mathcal L}{\partial X}=DW,
\qquad
\frac{\partial\mathcal L}{\partial W}=D^TX
$$

（若带 bias，其梯度就是把 $$D$$ 沿行维度求和。）

这两条矩阵乘公式直接点破了优化的关键：**只要算出一小块行的 logits 梯度 $$D_c$$，就能当场把它乘上 $$W$$ 产出对应行的输入梯度，并乘上 $$X_c$$ 累加进共享的权重梯度。** 这块 $$D_c$$ 消费完即可扔掉，完全不必攒齐全部 $$R$$ 行。

另外留意一下被忽略行（如 `ignore_index=-100` 的 prompt 或 padding 位置）的语义：被忽略只意味着在 LM head 分支中该行梯度 $$D_i=0$$，并不意味着对应 token 从模型上下文中消失——在前面的 Transformer 层里，它仍可以通过自注意力机制影响后续 token 的预测，并顺着注意力路径收到梯度。Loss mask 管的是“哪些位置计入监督损失”，和注意力可见性 mask 是两回事。

## 按 Token 分块，改变的是张量寿命

把 $$R$$ 行输入切成若干小块，每块最多含 $$C$$ 行。对第 $$c$$ 块（子矩阵 $$X_c \in \mathbb R^{C\times H}$$），一气呵成走完投影、损失与局部梯度计算：

$$
Z_c=X_cW^T
\longrightarrow
(\mathcal L_c,D_c)
\longrightarrow
\left(D_cW,D_c^TX_c\right)
$$

各块算出的输入梯度 $$D_cW$$ 互不重叠，直接填入全局 $$\nabla_X\mathcal L$$ 对应的行区间；权重梯度则跨块原地累加到同一张 $$\nabla_W\mathcal L$$ 中：

$$
\nabla_W\mathcal L=\sum_c D_c^TX_c
$$

整个循环里的数据生死一目了然：

```text
当前 X_c 块 (C × H)
  │
  ├──► 投影得到局部 logits Z_c (C × V)
  │
  ├──► 稳定归一化与交叉熵 ──► 累加标量损失 L_c，原地/局部产出梯度 D_c (C × V)
  │
  ├──► dX_c = D_c · W（写入对应行），dW += D_c^T · X_c（跨块累加）
  │
  └──► 释放当前块 C × V 中间张量，进入下一块
```

真正省下显存的不是“写了 `for` 循环”，而是**缩短了 $$C\times V$$ 中间张量的存活跨度**。两个常见误区都会让显存省不下来：一是先在循环外算完完整 $$Z$$ 再切片求 loss（2 GiB 的 $$Z$$ 依然完整存在）；二是虽逐块投影，却仍把每块交给普通 PyTorch autograd 建图、攒完所有块再统一 `.backward()`（autograd 会替每一块把反向所需的 logits 或概率全留在显存里，峰值照旧飙升）。

以 [Liger Kernel v0.5.2 的 FLCE 实现](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/ops/fused_linear_cross_entropy.py)为例：它通过自定义 `torch.autograd.Function`，在 `forward` 循环中逐块算出局部输入梯度与权重梯度并立即释放块 logits，只把体量小得多的最终梯度留到 `backward` 返回。可见这里的“融合”指的是扩大自定义算子联合规划生命周期的边界，底层依然由多组 kernel 协作完成（分块 GEMM 投影、融合交叉熵 Triton kernel、以及两次反向梯度 GEMM），并非把整段逻辑硬塞进单一 kernel。

## 提前计算局部梯度，不等于上游梯度永远是 1

既然 `forward` 里已经提前算好了 $$\nabla_X\mathcal L$$ 和 $$\nabla_W\mathcal L$$，那到了 `backward` 阶段难道直接把它们原样返回就行了吗？不行——因为交叉熵 $$\mathcal L$$ 未必是整个计算图的唯一终点。

真实训练中，外层经常会对 $$\mathcal L$$ 再做一层变换构造最终目标 $$\mathcal J=f(\mathcal L)$$，例如多任务损失加权、除以梯度累积步数 `loss / grad_accum_steps`，或者混合精度训练中的动态 loss scaling。此时框架传回 `backward` 的上游梯度标量 $$a=\partial\mathcal J/\partial\mathcal L$$ 并不等于 1。由链式法则：

$$
\frac{\partial\mathcal J}{\partial X}=a\nabla_X\mathcal L,
\qquad
\frac{\partial\mathcal J}{\partial W}=a\nabla_W\mathcal L
$$

因此，自定义 `backward` 必须用实际收到的上游标量 $$a$$ 去缩放保存好的局部梯度。如果漏掉这一步，单跑裸 `loss.backward()` 看不出任何异常，一旦接入梯度累积或多损失组合就会默默算错梯度。

顺便看清这一设计的工程边界：在 Liger v0.5.2 中，前向保存的是从计算图剥离（`detach`）后的局部梯度张量，且当 $$a\neq 1$$ 时会**原地缩放**保存区以省内存。这意味着该接口专服务于常规一阶、标量损失的单次反向传播，不能直接用于二阶高阶求导或对同一前向图反复 `retain_graph=True` 多次 backward；同时，提前算出局部梯度也不代表可以提前更新权重，整个反向传播、分布式梯度同步与优化器更新的时序仍必须严格遵守。

## 每块平均以后，为什么还要重新加权

采用 `reduction="mean"` 时，全局均值的分母是整批所有有效标签的总数 $$N_{\mathrm{valid}}$$，而不是块数，也不等于总行数 $$R$$。

假如第 $$c$$ 块内有 $$n_c$$ 个有效标签，局部算出了该块均值 $$\overline\ell_c$$，那么把各块合并成全局均值时，**必须按有效样本数加权**：

$$
\mathcal L=\sum_{c:n_c>0}\frac{n_c}{N_{\mathrm{valid}}}\overline\ell_c
$$

举个极简例子就能避坑：第 1 块有 2 个有效位置、块均值是 1，第 2 块只有 1 个有效位置、块均值是 4。正确的全局均值是 $$(2\times 1 + 1\times 4)/3 = 2$$；如果直接把两个块均值简单平均，就会错算成 $$(1+4)/2 = 2.5$$。只要遇到不能整除的尾块、对话微调里大量被掩盖的 prompt 标签，或者某一整块全是忽略标签，简单的“块均值平均”就会立刻出错。

工程上，Liger v0.5.2 先按块算均值再乘比例系数 $$n_c / N_{\mathrm{valid}}$$ 修正；下文的 CPU 参考实现则更直接——提前统计全局有效数 $$N_{\mathrm{valid}}$$，把每条有效行的损失和梯度直接除以它，两者在数学上完全等价。遇到整块都没有有效标签（$$n_c=0$$）时，直接跳过该块贡献零，绝不能先除出一个 `0/0 = NaN` 再指望后面乘零消掉。

还有三条标签预处理边界值得单独钉死：

- **`ignore_index` 只过滤行，不删词表列**：忽略目标等于 `ignore_index` 的样本行，并不会把该索引对应的词元从其他有效行的 softmax 分母里剔除。若整批输入没有任何有效标签（$$N_{\mathrm{valid}}=0$$），均值无定义，训练循环应显式跳过或拒绝更新（带 class weights 或软标签时，需另行遵循 [PyTorch `CrossEntropyLoss` 的归约定义](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/loss.py)）。
- **先在样本内 shift，再展平（flatten）**：自回归语言模型的 next-token 对齐发生在送入 FLCE 之前——必须先在每条独立样本内部把第 $$t$$ 个隐藏状态对齐到第 $$t+1$$ 个标签，然后再把批次和序列维展平为 $$R$$ 行。如果顺序搞反、先拼成一条长数组再整体移位，就会把上一条样本的结尾 token 错误地监督去预测下一条样本的开头 token。
- **Packed sequence 需隔离段边界**：在把多条短文本打包（pack）进同一序列时，同样要在文档衔接处打断监督与注意力，细节可参考[序列打包与变长注意力]({% post_url 2026-09-13-sequence-packing-variable-length-attention %})。

## 显存与计算量需要分别记账

回到开头 $$R=8192, H=4096, V=131072$$ 的 BF16 场景。设分块大小为 $$C=256$$，单块 logits 体积立刻从整张的 **2 GiB** 骤降至 **64 MiB**。但评估整体收益时，必须把所有仍在场的必备张量一起入账：

| 对象 | 形状 | 本例大小（BF16） |
| --- | --- | ---: |
| 完整 logits（未融合） | $$R\times V$$ | 2 GiB |
| 单份块 logits（分块 $$C=256$$） | $$C\times V$$ | 64 MiB |
| 输入 $$X$$ 及同 dtype 输入梯度 $$\nabla_X\mathcal L$$（各一份） | $$R\times H$$ | 各 64 MiB |
| 权重 $$W$$ 及同 dtype 权重梯度 $$\nabla_W\mathcal L$$（各一份） | $$V\times H$$ | 各 1 GiB |

如果权重梯度保留为 FP32，单份 $$\nabla_W\mathcal L$$ 就会占 2 GiB；再加上模型主体保留的激活值、库 workspace 以及缓存分配器开销，所以“2 GiB 降到 64 MiB”刻画的是 logits 这一类中间张量的峰值压缩，并不能简单说成“整个训练显存少了 32 倍”。另外，Liger v0.5.2 在原地算出块内 logits 梯度后还会分配一份缩放后的块送去算输入梯度，且梯度张量的实际 dtype 取决于输入/权重精度（loss 统计用 FP32 不代表全部梯度都自动用 FP32），因此 64 MiB 是逻辑基准量，而非某具体版本的精确峰值字节数。

再看计算量账本。当 $$X$$ 与 $$W$$ 都需要梯度时，主导运算依然是前向投影、输入梯度和权重梯度这三次全词表矩阵乘：

$$
F_{\mathrm{GEMM}}\approx 2RHV+2RHV+2RHV=6RHV
$$

分块**不会减少**总乘加运算量。把 $$C$$ 切得太小，虽然块 logits 更省显存，却可能让每次 GEMM 的 $$M$$ 维过窄导致 Tensor Core 算力利用率下滑，同时拉高核函数启动次数与权重 $$W$$ 从 HBM 重复加载的流量；把 $$C$$ 设得太大，又会削弱省显存的效果。最优分块大小必须在目标 shape、dtype 和 GPU 上权衡带宽、算力与显存余量后选定。

## 一个可以逐项检查的分块实现

下面用纯 Python 标准库实现上述完整数学契约（假定标签已对齐、无 bias、支持标量 `mean` 与 `sum` 归约）。代码对输入及中间累加做严格的有限浮点数检查（即便输入本身有限，超大点积或梯度累加溢出也会立刻报错），跳过被忽略行的投影（全忽略时 `mean` 报错拒绝、`sum` 返回零损失与零梯度），并在每块内用在线统计 $$(m, s)$$ 计算损失与局部梯度后立即释放临时量：

<!-- example: flce-reference -->
```python
import math


def checked_real(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("real number required")
    try:
        value = float(value)
    except OverflowError as error:
        raise ValueError("number exceeds float range") from error
    if not math.isfinite(value):
        raise ValueError("finite number required")
    return value


def finite_sum(values):
    try:
        return checked_real(math.fsum(values))
    except (OverflowError, ValueError) as error:
        raise ValueError("non-finite sum") from error


def online_stats(values):
    m, s = -math.inf, 0.0
    for value in values:
        new_m = max(m, value)
        s = s * math.exp(m - new_m) + math.exp(value - new_m)
        m = new_m
    return m, s


def linear_ce_chunked(x, weight, targets, chunk_size=2,
                      reduction="mean", ignore_index=-100):
    if (isinstance(chunk_size, bool) or not isinstance(chunk_size, int)
            or chunk_size <= 0 or reduction not in ("mean", "sum")):
        raise ValueError("invalid chunk or reduction")
    if not weight or not weight[0]:
        raise ValueError("nonempty weight required")
    vocab, hidden = len(weight), len(weight[0])
    if (len(x) != len(targets)
            or any(len(row) != hidden for row in weight + x)):
        raise ValueError("shape mismatch")
    for row in weight + x:
        for value in row:
            checked_real(value)
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise ValueError("integer ignore_index required")
    if any(isinstance(y, bool) or not isinstance(y, int)
           or (y != ignore_index and not 0 <= y < vocab) for y in targets):
        raise ValueError("invalid target")
    count = sum(y != ignore_index for y in targets)
    if reduction == "mean" and count == 0:
        raise ValueError("mean needs an effective target")
    denominator = count if reduction == "mean" else 1
    dx = [[0.0] * hidden for _ in x]
    dw = [[0.0] * hidden for _ in weight]
    losses = []
    for start in range(0, len(x), chunk_size):
        stop = min(start + chunk_size, len(x))
        logits = [[finite_sum(a*b for a, b in zip(x[i], w))
                   for w in weight] if targets[i] != ignore_index else None
                  for i in range(start, stop)]
        for offset, scores in enumerate(logits):
            i, target = start + offset, targets[start + offset]
            if target == ignore_index:
                continue
            m, s = online_stats(scores)
            losses.append(checked_real(
                ((m - scores[target]) + math.log(s)) / denominator))
            dz = [(math.exp(z-m)/s - (j == target)) / denominator
                  for j, z in enumerate(scores)]
            dx[i] = [finite_sum(dz[j]*weight[j][h] for j in range(vocab))
                     for h in range(hidden)]
            for j in range(vocab):
                for h in range(hidden):
                    dw[j][h] = checked_real(dw[j][h] + dz[j] * x[i][h])
            del dz
        del scores, logits
    return finite_sum(losses), dx, dw


def scale_saved_gradients(dx, dw, upstream):
    upstream = checked_real(upstream)
    return ([[checked_real(upstream*checked_real(v)) for v in row] for row in dx],
            [[checked_real(upstream*checked_real(v)) for v in row] for row in dw])
```

用三行输入检查目标行、忽略行和尾块：

<!-- example: flce-small-example -->
```python
x = [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
weight = [[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]]
targets = [0, -100, 1]
loss, dx, dw = linear_ce_chunked(x, weight, targets, chunk_size=2)
assert math.isclose(loss, 0.5626709415555414)
assert dx[1] == [0.0, 0.0]
scaled_dx, scaled_dw = scale_saved_gradients(dx, dw, 0.3)
assert math.isclose(scaled_dx[0][0], 0.3 * dx[0][0])
print(loss, dx, dw)
```

在这个三行算例中，第 1 行损失约为 0.407606，第 2 行被忽略（梯度全零），第 3 行损失约为 0.717736，全局均值约为 0.562671。无论怎么调整 `chunk_size`，算出的损失和梯度在数学上都应严格一致。测试时可以进一步用中心差分逐元素核对 $$X$$ 和 $$W$$ 的梯度，并覆盖 `sum` 归约、不均匀有效计数、全忽略子块以及非 1 上游标量，把归一化、梯度方向和块间累加的潜在 Bug 一次打穿。

在仓库根目录运行 `node scripts/reviews/fused-linear-ce-examples.mjs`，会自动提取并运行这两段代码，与独立稠密矩阵参考及有限差分全面对拍（该脚本为纯 CPU 有限算例数学检验，不测量 GPU 显存或 Triton/CUDA 性能）。

## 沿词表切 Tile 与沿 Token 分块有什么不同

前面讨论的“按 token 分块”依然会在 HBM 里短暂物化一块 $$C\times V$$ 的 logits，只是把同时存活的行数从 $$R$$ 缩到了 $$C$$。另一条更彻底的路线，是连同**词表维 $$V$$ 一起切成片上 tile**：在 SRAM/寄存器内一边做小块矩阵乘、一边用前文的在线合并公式更新每行 $$(m, s)$$ 统计，根本不把整块 $$C\times V$$ logits 写回 HBM。

[Cut Cross-Entropy（CCE）](https://arxiv.org/html/2411.09009v2#S4)走的正是这条路线：前向只为每行保存极小的标量统计（如 log-sum-exp），到了 backward 再在片上重算对应词表 tile 进而累加梯度。这样做的本质是**拿反向重算投影换掉连 $$C\times V$$ 都不写回 HBM 的更极致显存占用**——它消除的是更细粒度的全局中间物化，全词表归一化计算本身仍然一分不少。

评估 CCE 时还要注意一个额外变量：CCE 论文中引入的梯度过滤（跳过极小概率词表项的梯度贡献）属于近似数值策略，而非稠密交叉熵在实数上的恒等变换。正如论文后续的[预训练讨论](https://arxiv.org/html/2411.09009v2#S5)所探讨的，过滤阈值与低精度累加会影响大规模预训练收敛，不能把某些微调实验的无损结论直接推广到任意预训练。横向对比“token 分块（Liger 路线）”与“词表 tile（CCE 路线）”时，务必先对齐损失定义、梯度精确度和精度契约，再谈峰值显存与吞吐。

## 接入模型时，必须保持哪些接口

把融合 LM head + 交叉熵接入真实训练代码前，建议逐条核对以下四条接口边界：

1. **确认下游没有其他消费者需要完整 logits**：FLCE 最适合只需要标量损失及其对 $$X, W$$ 梯度的标准训练路径。如果任务里同时要做知识蒸馏、KL 散度正则或全词表分布监控，强行替换就会丢掉下游所需的 logits；此时需要同步重设计整个损失消费者。
2. **正确处理权重共享（Tied Embedding）**：许多语言模型让输入词嵌入层与输出 LM head 共享同一张权重表。此时 FLCE 算出的 $$\nabla_W\mathcal L$$ 只是输出头这一条分支的梯度贡献，必须与输入 embedding 分支及其他共享路径的梯度正确累加，绝不能直接覆写掉最终的 `.grad`。
3. **跨卡词表并行仍需全局归一化通信**：在张量并行下，若词表 $$V$$ 被切分到多个 rank 上，每张卡只看见局部词表，无法各自独立做 softmax——必须通过跨卡通信汇聚全局最大值与指数和（完整推导见 [Tensor Parallel 的词表交叉熵]({% post_url 2026-08-08-megatron-tensor-parallel-transformer %})）。单卡省去 logits 物化，并不能替代跨 rank 的全局归一化。
4. **逐项核对所选库版本的特性支持**：数学上可推广，不代表具体版本已经支持。标准标量 `mean`/`sum` 与一阶单次反向之外，`reduction="none"`、高阶求导、重复 backward、class weights 或辅助正则项都属于不同契约。上线前务必对照所选库版本源码，并用完整训练 step 验证前向 loss、输入梯度、共享权重梯度以及一步优化器参数更新完全吻合，而不只是核对前向标量。

归根结底，融合 LM head 与交叉熵利用的是交叉熵结构与张量生命周期之间的时间差：全词表分数都必须参与计算，却完全没必要让所有位置的分数同时挤在显存里。只要守住全局分母、局部导数与上游链式法则这三条底线，就能把一张数 GiB 的巨型中间矩阵，拆解成一条按块生成、即算即消的轻量数据流。

## 参考资料

- [Liger Kernel: Efficient Triton Kernels for LLM Training](https://arxiv.org/html/2410.10989v1)
- [Liger v0.5.2 Fused Linear Cross Entropy](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/ops/fused_linear_cross_entropy.py)
- [Liger v0.5.2 Cross Entropy Kernel](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/ops/cross_entropy.py)
- [Online Normalizer Calculation for Softmax](https://arxiv.org/html/1805.02867v2)
- [PyTorch v2.8.0 CrossEntropyLoss](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/loss.py)
- [Cut Your Losses in Large-Vocabulary Language Models v2](https://arxiv.org/html/2411.09009v2)
