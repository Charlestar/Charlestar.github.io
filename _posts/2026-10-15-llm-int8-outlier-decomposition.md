---
layout: post
title: "LLM.int8()：异常通道为什么需要单独计算"
subtitle: "从逐向量量化到混合精度分解，理解少数大幅度特征怎样影响整行 INT8 表示"
date: 2026-10-15
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 20
technology_year: 2022
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

先看一个令人意外的三维点积：假设一次线性层的输入只有三个特征 $$[0.11,0.2,100]$$，三个权重都是 $$1$$，原始点积等于 $$100.31$$。如果把这三个输入放进同一把对称 INT8 量化尺子里，大数 $$100$$ 会被精准保住，但前面两个小数 $$0.11$$ 和 $$0.2$$ 却双双归零，最终输出只剩下 $$100$$。

这揭示了大模型激活异常值（outlier）真正致命的地方：**问题往往不是“那个大数本身装不下”，而是它强行撑大了整组数共享的量化步长，把同一组里的普通特征全都挤没了**。大数自己毫发无损，小数的贡献却静默消失。

2022 年提出的 **LLM.int8()** 给出了一个直击要害的解法：**逐向量（vector-wise）INT8 量化 + 异常列混合精度分解**——让绝大多数正常特征维度继续走高效的 INT8 矩阵乘，只把触发异常大值的少数几个特征列拆出来走浮点计算，最后把两条支路的结果相加。要看透它的巧思与代价，我们先从“逐向量量化”的能力边界说起。

## 每个点积分别拥有自己的尺度

沿用 [量化数值基础]({% post_url 2026-10-15-quantization-numerical-foundations %}) 的矩阵记号：输入激活 $$X\in\mathbb{R}^{M\times K}$$，静态权重 $$W\in\mathbb{R}^{K\times N}$$，输出 $$Y=XW\in\mathbb{R}^{M\times N}$$。其中：

- $$M$$：输入行数（每个 token 占一行，batch 中多条序列展平拼在一起）；
- $$K$$：输入特征维，也是矩阵乘的归约维；
- $$N$$：输出通道维（权重矩阵的每一列对应一个输出通道）。

如果整张输入矩阵共用一个全局 scale（per-tensor），那么只要某一个 token 冒出极大值，就会连累同批次里所有其他 token 的分辨率。**逐向量量化（vector-wise quantization）**把这把全局尺子拆开：为输入的**每一行 $$m$$** 和权重的**每一列 $$n$$** 各自独立计算对称 absmax scale：

$$
s_{x,m}=\frac{\max_k\lvert X_{mk}\rvert}{127},
\qquad
s_{w,n}=\frac{\max_k\lvert W_{kn}\rvert}{127}
$$

若遇到全零行或全零列，则约定 scale 为 1、编码全为 0 以避开除零。请留意方向约定：本文的 scale 是反量化乘子；原论文中的归一化常数（normalization constant）按倒数定义，阅读源码或论文时需注意区分方向。

接着采用对称码域 $$[-127,127]$$ 与最近偶数舍入（RNE，ties-to-even）完成编码：

$$
(Q_X)_{mk}=\operatorname{RNE}(X_{mk}/s_{x,m}),
\qquad
(Q_W)_{kn}=\operatorname{RNE}(W_{kn}/s_{w,n})
$$

因为 $$s_{x,m}$$ 与 $$s_{w,n}$$ 在沿归约维 $$k$$ 求和的过程中都是常数，矩阵乘可以先做完纯整数点积，最后一次性恢复尺度：

$$
\hat{Y}_{mn}
=s_{x,m}s_{w,n}\sum_{k=1}^{K}(Q_X)_{mk}(Q_W)_{kn}
$$

如果把行尺度 $$s_x\in\mathbb{R}^{M\times 1}$$ 和列尺度 $$s_w\in\mathbb{R}^{N\times 1}$$ 写成列向量，整张输出矩阵的尺度恢复就是一个漂亮的外积逐元素乘法：

$$
\hat{Y}=(s_xs_w^\top)\odot(Q_XQ_W)
$$

其中 $$\odot$$ 表示逐元素相乘，外积 $$s_xs_w^\top$$ 构成一个 $$M\times N$$ 的缩放系数矩阵。这正是 LLM.int8() 的第一块基石——逐向量量化。[论文 §3.1](https://arxiv.org/html/2208.07339v2#S3.SS1)

它干净地隔离了不同 token 之间、不同输出通道之间的极值干扰，同时保持了硬件友好的执行流：每条点积沿整个 $$K$$ 维共用一对尺度，归约结束再恢复，无需在主循环里频繁加载缩放参数。

## 一行里的大数仍然会挤掉普通特征

逐向量量化隔开了不同行，却拦不住**同一行内部**的特征互相挤压。回到开头的一行三维向量 $$x=[0.11,0.2,100]$$：即便只为这一行单独定标，三个特征依然被迫共享：

$$
s_x=\frac{100}{127}\approx0.787402
$$

除以步长后，三个数变成约 $$[0.1397,0.2540,127]$$，就近取整直接得到编码 $$[0,0,127]$$。即便权重 $$[1,1,1]^\top$$ 能够零误差重建，前两个特征的信息也早在输入量化那一步彻底抹平了。

下面用几行纯 Python 复算这个现象：

<!-- example: llm-int8-single-row -->
```python
from math import fsum, isclose

x = [0.11, 0.2, 100.0]
w = [1.0, 1.0, 1.0]
sx = max(abs(v) for v in x) / 127
sw = max(abs(v) for v in w) / 127
qx = [round(v / sx) for v in x]
qw = [round(v / sw) for v in w]
original = fsum(a * b for a, b in zip(x, w))
quantized = sx * sw * sum(a * b for a, b in zip(qx, qw))
assert qx == [0, 0, 127]
assert isclose(original, 100.31)
assert isclose(quantized, 100.0)
print({"codes": qx, "original": original, "int8": quantized})
```

也许有人会想：能不能给激活值的每个输入通道分别配一个 scale？理论上可行，但这些 scale 会沿矩阵乘的归约维 $$K$$ 逐元素变化，无法再像行列尺度那样提到纯整数点积之外，必须重写整套硬件数据流。

LLM.int8() 换了一个更直接的思路：论文对所测大参数 Transformer 的实证分析发现，系统性大幅度异常值高度集中在**极少数固定的特征通道**上（这是面向所测架构的经验现象，不同模型家族和规模的异常通道比例仍需实测）。[论文 §4](https://arxiv.org/html/2208.07339v2#S4) 既然真正“捣乱”的列只有寥寥几列，不如把它们直接请出 INT8 主路！

## 先按列分解再决定计算精度

按 0 起始的列下标（与后文代码一致），给定正阈值 $$\alpha$$，把本批次输入矩阵中**至少有一个 token 触发阈值**的所有特征列收进异常集合 $$O$$，其余列构成常规集合 $$R$$：

$$
O=\{k:\exists m,\ \lvert X_{mk}\rvert\ge\alpha\},
\qquad
R=\{0,\ldots,K-1\}\setminus O
$$

论文 §3.2 口头描述为“幅度大于阈值”，而 bitsandbytes 0.47.0 与本文参考代码均显式采用 $$\ge\alpha$$ 作为列触发边界，并约定 `threshold=0` 表示禁用拆分（即全列归入 $$R$$）。

这一步拆分借用了矩阵乘法沿归约维的**分块加法恒等式**——在进入任何量化之前，原矩阵乘严格等于两条互补支路之和：

$$
XW=X_{:,R}W_{R,:}+X_{:,O}W_{O,:}
$$

```text
           X (M x K)                   W (K x N)
      ┌─────────────┬───────┐      ┌───────────────┐
      │   X_{:,R}   │X_{:,O}│  x   │    W_{R,:}    │  --> 常规列：逐向量 INT8 矩阵乘 (Ŷ_R)
      │  (regular)  │ (out) │      ├───────────────┤
      └─────────────┴───────┘      │    W_{O,:}    │  --> 异常列：窄矩阵浮点矩阵乘 (Y_O)
                                   └───────────────┘
                                           │
                                           ▼
                                Ŷ = Ŷ_R + Y_O  (M x N)
```

它既不丢弃任何特征，也不需要训练补偿：只需对宽大的常规支路 $$(X_{:,R},W_{R,:})$$ 做逐向量 INT8 量化，再对窄小的异常支路 $$(X_{:,O},W_{O,:})$$ 做浮点乘法，最后将两张 $$M\times N$$ 输出相加即可：

$$
\hat{Y}=\hat{Y}_R+Y_O,
\qquad
Y_O=X_{:,O}W_{O,:}
$$

（公式中 $$Y_O$$ 以精确乘法说明分解结构，实际 FP16 计算同样带有常规浮点舍入。）[论文 §3.2、图 2](https://arxiv.org/html/2208.07339v2#S3.SS2)

这里最容易混淆的一点是**“按整列并集拆分”而非“按单个超阈值元素拆分”**。看一个两行输入矩阵：

$$
X=\begin{bmatrix}
0.11&0.2&100\\
0.2&-0.3&0.5
\end{bmatrix}
$$

设阈值 $$\alpha=6$$。第一行的 $$100$$ 触发了第 3 列（下标 2），因此**整条第 3 列**都归入异常集合 $$O=\{2\}$$——哪怕第二行该列上的数值 $$0.5$$ 远低于阈值，也会跟着列索引一起进入浮点支路计算，同时从 INT8 常规支路中排除。正是这种严格的互斥列划分，既避免了同一元素被双支路重复累加，又保证了漏算不会发生。

## 同一个点积怎样从 100 恢复到接近 100.31

回到最初的三维行向量 $$[0.11,0.2,100]$$。把下标 2 拆入 $$O=\{2\}$$ 后，常规支路只剩 $$[0.11,0.2]$$，立即重新计算该行的激活步长：

$$
s_{x,R}=\frac{0.2}{127}\approx0.001575
$$

步长一口气缩小了 500 倍！两个小数分别量化成整数编码 $$[70,127]$$，配合权重 $$[1,1]^\top$$ 算出常规支路输出：

$$
\hat{y}_R=\frac{0.2}{127}(70+127)
=\frac{197}{635}\approx0.3102362205
$$

再加上异常支路的浮点贡献 $$100\times 1=100$$，合并结果为 $$\hat{y}\approx100.3102362205$$：

| 计算方式 | 输出 | 相对原始点积的误差 |
| --- | ---: | ---: |
| 原始点积 | 100.31 | 0 |
| 不拆分的逐向量 INT8 | 100 | -0.31 |
| 按列混合精度分解 | 100.3102362205 | 约 +0.0002362205 |

误差一下子缩小了 **1300 倍以上**！请留意背后真正的功臣：异常值 $$100$$ 本来在不拆分的路径里就已被精确表示，精度飞跃是因为**把 $$100$$ 请出去后，普通特征 $$0.11$$ 和 $$0.2$$ 终于夺回了细腻的量化步长**。同时，常规支路仍会留下微小的舍入残差；并且换到某些特殊误差抵消样本上，重算步长也可能打破原本偶然的正负抵消，因此真实收益仍需在目标模型的下游任务上评估。

## 一份能看见两条支路的矩阵参考

下面的纯 Python 标准库代码完整实现了上述教学级按列分解：先找出异常列并集 $$O$$，再在常规列 $$R$$ 上重算每行输入尺度与每列权重尺度，异常列直接走原始浮点乘加，最后合并输出（支持空支路、全零向量返回合法 scale 1，并对非有限数及尺度乘积下溢提前校验）。

<!-- example: llm-int8-matrix-decomposition -->
```python
from math import fsum, isfinite, isclose


def checked_matrix(a):
    if not isinstance(a, (list, tuple)) or not a:
        raise ValueError("nonempty matrix required")
    if any(not isinstance(row, (list, tuple)) or not row for row in a):
        raise ValueError("nonempty rows required")
    if any(len(row) != len(a[0]) for row in a):
        raise ValueError("rectangular matrix required")
    try:
        result = [[float(v) for v in row] for row in a]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("finite numeric entries required") from exc
    if any(not isfinite(v) for row in result for v in row):
        raise ValueError("finite entries required")
    return result


def finite_sum(values):
    try:
        value = fsum(values)
    except (ValueError, OverflowError) as exc:
        raise ValueError("nonfinite accumulation") from exc
    if not isfinite(value):
        raise ValueError("nonfinite accumulation")
    return value


def quant_vector(values):
    maximum = max((abs(v) for v in values), default=0.0)
    scale = maximum / 127 if maximum else 1.0
    if scale <= 0 or not isfinite(scale):
        raise ValueError("unrepresentable scale")
    codes = [min(127, max(-127, round(v / scale))) for v in values]
    return codes, scale


def int8_branch(x, w, columns):
    # x and w have already passed matrix and dimension validation.
    m, n = len(x), len(w[0])
    qx = [quant_vector([row[k] for k in columns]) for row in x]
    qw = [quant_vector([w[k][j] for k in columns]) for j in range(n)]
    result = []
    for i in range(m):
        row = []
        for j in range(n):
            acc = sum(a * b for a, b in zip(qx[i][0], qw[j][0]))
            scale_product = qx[i][1] * qw[j][1]
            if not isfinite(scale_product) or (scale_product == 0 and acc != 0):
                raise ValueError("unrepresentable scale product")
            value = scale_product * acc
            if not isfinite(value):
                raise ValueError("nonfinite rescaling")
            row.append(value)
        result.append(row)
    return result


def mixed_mm(x, w, threshold=6.0):
    x, w = checked_matrix(x), checked_matrix(w)
    if len(x[0]) != len(w):
        raise ValueError("matrix dimensions do not match")
    try:
        threshold = float(threshold)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("finite nonnegative threshold required") from exc
    if not isfinite(threshold) or threshold < 0:
        raise ValueError("finite nonnegative threshold required")
    k, n = len(w), len(w[0])
    outliers = [j for j in range(k) if threshold > 0
                and any(abs(row[j]) >= threshold for row in x)]
    selected = set(outliers)
    regular = [j for j in range(k) if j not in selected]
    low = int8_branch(x, w, regular)
    high = [[finite_sum(row[j] * w[j][c] for j in outliers)
             for c in range(n)] for row in x]
    output = [[finite_sum([low[i][c], high[i][c]])
               for c in range(n)] for i in range(len(x))]
    return {"outlier_cols": outliers, "regular": low,
            "outlier": high, "output": output}


x = [[0.11, 0.2, 100.0], [0.2, -0.3, 0.5]]
w = [[1.0], [1.0], [1.0]]
result = mixed_mm(x, w)
assert result["outlier_cols"] == [2]
assert result["outlier"] == [[100.0], [0.5]]
assert isclose(result["output"][0][0], 100.31023622047244)
assert mixed_mm([[6.0]], [[2.0]], 6.0)["outlier_cols"] == [0]
assert mixed_mm([[6.0]], [[2.0]], 0.0)["outlier_cols"] == []
assert mixed_mm([[0.0, 0.0]], [[1.0], [2.0]])["output"] == [[0.0]]
assert mixed_mm([[7.0]], [[2.0]])["regular"] == [[0.0]]
assert mixed_mm([[1.0]], [[2.0]])["outlier"] == [[0.0]]
print(result)
```

运行输出清晰地印证了整列并集语义：第二行的 `0.5` 同样进入了 `outlier` 浮点支路，两条支路严格共享同一组互补列索引。排错时也建议沿用两步法——先关掉常规支路的量化验证拆分相加在容差内还原原矩阵乘，再开启量化确认误差来源。

## 论文里的浮点支路不等于任意运行时都保留原始权重

上面的参考代码忠实呈现了论文原理图，但真正部署到生产运行时，还得权衡显存驻留、权重缓存与 GPU 算子调度。以广为使用的 **bitsandbytes 0.47.0** 固定源码为例，它的实际工程实现与教学原理之间存在三处关键差异：

1. **异常列权重来自反量化而非另存原始 FP16**：在 `int8_mixed_scaled_mm` 的 default 路径中，运行时虽然从原始输入抽取出浮点异常列，但对应的权重是从**已经量化的 INT8 权重张量 `CB`** 现场反量化回来的，随后调用浮点 `addmm` 乘加（源码中线性层权重按 $$N\times K$$ 存储，与本文 $$K\times N$$ 互为转置）。也就是说，这条浮点支路绕开了异常激活的 INT8 量化，但所用的权重本身依然经历过一次 INT8 量化——换来的好处是不必在显存里额外常驻一份完整的 FP16 原始权重副本。[0.47.0 的混合路径](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/default/ops.py#L30)
2. **行级 `absmax` 统计的过滤集合不同**：同版本的 default `int8_vectorwise_quant` 会先只把**单个超阈值元素**临时置零来统计每行 `absmax`，随后才把整个异常列集合 $$O$$ 的 INT8 编码整列置零；而教学参考是先整体剔除列集合 $$O$$ 再统计常规列。回到前面两行输入例子，第二行第 3 列的 $$0.5$$ 没有超过阈值 6，因此在该 default 路径里仍参与了第二行统计（行 `absmax` 为 `0.5`），而在教学参考中它随整列移除（常规列 `absmax` 为 `0.3`），两者会产生不同的量化编码。[0.47.0 default 量化路径](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/default/ops.py#L102)
3. **存储为 INT8 不代表底层总走 INT8 Tensor Core**：例如同一版本的 CUDA matmul 实现在归约维 $$K$$ 不能被 4 整除时，会退回到把编码转为 FP32 做矩阵乘、再转回 INT32 输出的 fallback 路径。[0.47.0 CUDA matmul](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/cuda/ops.py#L23)

因此，评估 `load_in_8bit` 等实际部署时，不能只看接口开关，必须把“显存里存了什么”“实际参与乘法的是什么类型”“累加和输出精度是什么”三件事分别核实。

## 少数异常维怎样影响容量和延迟

当异常列确实只占极小比例时，绝大部分计算留在 INT8 主路，浮点支路只是个很窄的小矩阵，从而有机会兼顾精度与显存节省。但工程落地必须警惕三个动态变量：

- **异常列数随 batch 增长单调不减**：固定阈值下，往同一批次里追加更多 token 行，异常列并集 $$O$$ 只可能保持不变或继续扩大——只要有一行触发了某个通道，同批次所有行都要跟着切列。线上 batch 大小、序列长度和领域分布变化后，异常列比例可能远超离线静态估计。
- **显存账本取决于权重驻留方案**：单看 INT8 权重本体，$$KN$$ 个参数约占 $$KN$$ 字节，外加行/列 scale 与布局元数据。如果运行时为了走纯 FP16 异常支路而长期驻留整份 FP16 主权重，显存收益就会大打折扣；像 bitsandbytes 那样从 `CB` 现场反量化，则无需双份存储。整卡显存峰值还需计入激活张量、KV Cache 与临时缓冲区。
- **额外调度开销在小矩阵上更明显**：动态扫描阈值、提取异常列索引、拆分搬运、发起第二次小矩阵乘以及合并输出都要耗费真实时间。在足够大的矩阵上，INT8 算力增益有机会覆盖这笔额外开销；但在小 batch Decode 等小形状场景下，端到端延迟反而可能慢于 FP16。原论文附录 D 也坦诚记录了不同尺寸下的加速与减速区间，因此切忌把“任务质量接近 FP16（perplexity / 零样本分数）”等同于“延迟更快或 logits 逐位一致”。[论文附录 D](https://arxiv.org/html/2208.07339v2#A4)

## LLM.int8() 改变的是精度分配而不是所有算子的类型

最后界定一下作用范围：LLM.int8() 改造的是 Transformer 中的**线性投影与前馈网络矩阵乘**。量化 Q、K、V 线性投影权重，并不意味着注意力内部完整的 $$QK^\top$$、Softmax 和注意力加权求和 $$PV$$ 也被量化，更不会自动把 KV Cache 压缩成 INT8。[论文 §6](https://arxiv.org/html/2208.07339v2#S6)

把它放回整个 8-bit 量化技术谱系里，路线差异一目了然：

- **对比 [SmoothQuant]({% post_url 2026-08-02-smoothquant-w8a8-activation-outliers %})**：LLM.int8() 在运行时把少数异常列分流给浮点支路，免去了离线平滑折叠，但引入了动态拆分调度开销；SmoothQuant 则离线通过等价缩放把异常通道压平迁移给权重，让运行时保持单一整齐的 INT8 GEMM。
- **对比 [FP8]({% post_url 2026-08-01-fp8-formats-scaling-llm-inference %})**：LLM.int8() 主路仍是等距格点的均匀整数，靠异常列隔离解决量级悬殊；FP8 则依靠自带指数位的浮点网格原生跨越多个数量级。

贯穿全文的三维算例浓缩了 LLM.int8() 最核心的洞察：**异常值不需要自己出错，光靠撑大共享步长就足以毁掉所有普通特征**。把极少数异常列请出 INT8 主路，本质上是在为绝大多数普通维度夺回精细刻度；而这套思路能否在生产中同时兑现显存、速度与质量，则取决于具体模型上的异常列比例与底层运行时的融合实现。

## 参考资料

- [LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale](https://arxiv.org/html/2208.07339v2)，§2–4、§6、附录 D；[首次公开日期与版本历史](https://arxiv.org/abs/2208.07339)。
- [bitsandbytes 0.47.0 functional API](https://huggingface.co/docs/bitsandbytes/v0.47.0/en/reference/functional)。
- [bitsandbytes 0.47.0 default 算子](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/default/ops.py) 与 [CUDA 算子](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/cuda/ops.py)。
