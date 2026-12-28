---
layout: post
title: "AWQ：为什么 4-bit 权重量化要先观察 Activation"
subtitle: "从两通道算例理解等价缩放、组内耦合、前向搜索与真实 W4A16 执行"
date: 2026-08-03 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 70
technology_year: 2023
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

把一组权重压缩到 4-bit 整数，首要难题是“仅有的十几个离散格点该怎样分配”。按最大绝对值定步长、再就近取整，看起来合情合理：大权重不会溢出，其余权重也都在区间内。但权重数值接近，并不代表量化它们对模型造成的伤害接近——一个本身很小的权重，只要恰好乘在幅度很大的输入激活通道上，微小的舍入误差也会被瞬间放大，显著改写输出。

**AWQ（Activation-aware Weight Quantization，激活感知权重量化）**正是从这一观察切入：先离线统计线性层的输入激活分布，通过等价的通道缩放重塑各权重通道的数值尺度，再执行规则的分组 4-bit 量化。它的巧思在于——**既重点保护关键通道，又避免在硬件中引入“到处夹杂少量 FP16 权重”的不规则混合精度布局**。

这里也顺带澄清名字带来的常见误解：Activation-aware 的意思是**做权重量化决策时参考激活分布**，而不是把激活值也压到 4-bit。AWQ 的典型部署形态是 **W4A16**（4-bit 权重配 FP16/BF16 高精度激活）。下面我们从手算一次 4-bit 取整出发，看通道缩放怎样起作用、为什么不能无限放大，以及它如何落到真实计算图与 CUDA kernel 中。

## 1. 权重误差为什么必须放回输入中衡量

沿用本系列的矩阵方向约定：

$$
X\in\mathbb{R}^{M\times K},\qquad
W\in\mathbb{R}^{K\times N},\qquad Y=XW.
$$

其中 $$M$$ 是本次参与计算的 token 行数，$$K$$ 是输入通道（归约维），$$N$$ 是输出通道。记量化再反量化（Q/DQ）后的重建权重为 $$\widehat{W}$$，定义权重误差 $$E_W=W-\widehat{W}$$，则线性层的输出误差为：

$$
Y-\widehat{Y}=XE_W.
$$

可见，第 $$j$$ 个输入通道对输出误差的贡献，取决于权重偏差与输入幅值的乘积。假设两个通道的权重误差同为 $$0.02$$，但对应的输入幅值分别是 $$0.2$$ 和 $$8$$，它们造成的输出误差就相差 40 倍（$$0.004$$ 与 $$0.16$$）。如果只盯着权重自身的均方误差（MSE）调参，就会完全忽视这种放大效应。

为了衡量各个输入通道的活跃程度，AWQ 离线统计校准样本上每个输入通道的**平均绝对幅值**：

$$
a_j=\frac{1}{M}\sum_{t=1}^{M}\lvert X_{t,j}\rvert.
$$

AWQ 原论文的先导实验发现：按激活幅值（而非权重幅值）挑出约 1% 的显著通道保留 FP16，就能在 OPT 模型的 INT3（group size 128）等设置下大幅挽回困惑度。[AWQ v5，§3.1](https://arxiv.org/html/2306.00978v5#S3.SS1) 需要区分的是，“保护约 1%”是启发算法设计的实证线索，而不是固定写死的百分比阈值；最终的 AWQ 算法会用统一缩放替代混精存储，从而保持规整的纯低比特格式。

不过，单看逐通道平均幅值 $$a_j$$ 还不足以完整刻画输出误差。来看一个极简反例：

$$
X_1=[1,1],\qquad X_2=[1,-1],\qquad
E_W=\begin{bmatrix}1\\-1\end{bmatrix}.
$$

$$X_1$$ 与 $$X_2$$ 在两个通道上的平均绝对值完全一致（都是 $$[1,1]$$），但代入 $$XE_W$$ 后的输出误差却一个是 $$0$$（正负抵消），一个是 $$2$$（同向叠加）。严格来说，整层输出误差的平方和（矩阵所有元素平方和，即 Frobenius 范数平方 $$\lVert\cdot\rVert_F^2$$）可由矩阵迹（主对角线元素之和 $$\operatorname{tr}$$）写成：

$$
\lVert XE_W\rVert_F^2
=\operatorname{tr}\!\left(E_W^TX^TXE_W\right).
$$

其中输入自相关矩阵 $$X^TX$$ 的非对角线项记录了不同通道之间的相关性与抵消效应。正因如此，AWQ 采用两步配合：先用低成本的 $$a_j$$ 构造一族通道缩放候选，再把候选放回真实前向计算，依据输出误差选优。

## 2. 先固定一个能手算的 4-bit 量化合同

为了把通道缩放与组内耦合算透，前几节先采用一套自包含的**对称 4-bit 教学量化器**：对每个非零权重分组共享步长 $$\Delta$$，映射到对称整数区间 $$[-7,7]$$，舍入遵循最近偶数规则（RNE，ties-to-even）：

$$
\Delta=\frac{\max_i\lvert w_i\rvert}{7},\qquad
q_i=\operatorname{clip}\!\left(
\operatorname{RNE}(w_i/\Delta),-7,7\right),\qquad
\widehat{w}_i=\Delta q_i.
$$

这套教学规则使用了 4-bit 容器中的 15 个对称码值（留空了 $$-8$$），全零组单独设 $$\Delta=1$$、编码全为 0 以避开除零，且仅接受有限实数（NaN/Inf 显式拒绝）。它在机制分析上透明简洁；至于官方 `llm-awq` 实际部署使用的无符号 $$[0,15]$$ 编码、零点及打包布局，将在第 7 节单独拆解。

现在构造一个极简的 1-token、2-输入通道、1-输出通道算例：

$$
X=[10,1],\qquad
W=\begin{bmatrix}0.1\\1\end{bmatrix},\qquad
Y=10\times0.1+1\times1=2.
$$

两个权重落在同一个量化分组内，最大值为 1，因此步长 $$\Delta=1/7$$。归一化并取整后得到：

$$
q=\begin{bmatrix}1\\7\end{bmatrix},\qquad
\widehat{W}=\begin{bmatrix}1/7\\1\end{bmatrix},\qquad
\widehat{Y}=\frac{10}{7}+1\approx2.428571.
$$

输出产生了超过 $$0.42$$ 的显著偏差，罪魁祸首恰好是数值更小的权重 $$0.1$$：它因步长受大权重 $$1$$ 牵制而舍入成 $$1/7\approx 0.143$$，误差又被幅值为 $$10$$ 的大输入放大了 10 倍。单看权重大小根本发现不了它的重要性。

## 3. 等价缩放能改善结果，也能把结果重新变差

既然不想把这一个权重单独留成 FP16，能不能在保持数学等价的前提下，帮它在 4-bit 格点里“争得更高的分辨率”？

答案是借鉴通道等价缩放：为每个输入通道 $$j$$ 选定正数 $$s_j$$，构成对角矩阵 $$S=\operatorname{diag}(s)$$。在实数代数中：

$$
XW=(XS^{-1})(SW).
$$

即输入的第 $$j$$ 列除以 $$s_j$$，权重的第 $$j$$ 行乘以 $$s_j$$。量化前两者严格抵消；加入权重量化再反量化算子 $$\mathcal{Q}$$ 后，推理计算变为：

$$
\widehat{Y}_S=(XS^{-1})\mathcal{Q}(SW).
$$

把 $$S=\operatorname{diag}(10,1)$$ 代入刚才的两通道算例：

$$
XS^{-1}=[1,1],\qquad
SW=\begin{bmatrix}1\\1\end{bmatrix}.
$$

奇迹发生了：缩放后两个权重变成了 $$[1,1]^T$$，组步长仍为 $$1/7$$，但原本的小权重现在稳稳落在最大格点 7 上，重建输出精确恢复为 $$2$$！关键不在于“把 10 缩小成 1”这个动作本身，而在于**放大通道 1 的权重后，同一组内两个权重的相对量级变得均衡，让 4-bit 格点得以物尽其用**。

那是不是把重要通道的 $$s_j$$ 设得越大越好？试着把缩放拉大到 $$S=\operatorname{diag}(100,1)$$：

$$
XS^{-1}=[0.1,1],\quad
SW=\begin{bmatrix}10\\1\end{bmatrix},\quad
\Delta'=10/7.
$$

此时通道 1 的缩放权重冲到了 10，把整组的共享步长 $$\Delta'$$ 硬生生拉高了 10 倍！重建权重变为 $$[10,10/7]^T$$，输出重新跌回 $$2.428571\ldots$$。过度放大第一个通道，反而反噬了同组里其他原本健康的权重通道。

| 通道缩放 $$s$$ | 变换后权重 $$SW$$ | 组步长 $$\Delta'$$ | 量化后的输出 $$\widehat{Y}_S$$ |
| --- | --- | --- | --- |
| $$[1,1]$$ | $$[0.1,1]^T$$ | $$1/7$$ | $$2.428571\ldots$$ |
| $$[10,1]$$ | $$[1,1]^T$$ | $$1/7$$ | $$2$$ |
| $$[100,1]$$ | $$[10,1]^T$$ | $$10/7$$ | $$2.428571\ldots$$ |

用公式可以一眼看透这种**组内耦合效应**。在无截断、就近舍入的前提下，变换域内单个权重 $$s_jW_{j,n}$$ 的舍入误差不超过 $$\Delta'_g/2$$；两边同除以 $$s_j$$ 还原到原始权重单位后，单元素误差上界为：

$$
\left\lvert W_{j,n}-\frac{\mathcal{Q}(SW)_{j,n}}{s_j}\right\rvert
\le\frac{\Delta'_g}{2s_j}.
$$

决定保护效果的是比值 $$\Delta'_g/s_j$$，而不是 $$s_j$$ 的绝对大小：只要放大 $$s_j$$ 时没有把所在分组的步长 $$\Delta'_g$$ 同步顶高，这个误差界就会有效缩小；一旦 $$s_j$$ 过大拉高了 $$\Delta'_g$$，不仅自身保护遇到天花板，同组其他未放大的通道（$$s_k$$ 较小）的误差界 $$\Delta'_g/(2s_k)$$ 也会直接恶化。同时，由于实际舍入误差会随格点位置非单调跳变，最终缩放因子必须通过搜索权衡确定。[AWQ v5，§3.2](https://arxiv.org/html/2306.00978v5#S3.SS2)

下面的纯 Python 标准库代码完整复算上述三组缩放，并演示下一节介绍的 20 候选网格搜索（使用教学对称量化器以便清晰核验数值机制，不调用官方校准或 GPU kernel）。

<!-- example: awq-channel-scaling-and-grid -->
```python
from math import isclose, isfinite, sqrt

def sym_qdq(values):
    if not values or not all(isfinite(v) for v in values):
        raise ValueError("a group must contain finite values")
    peak = max(abs(v) for v in values)
    step = peak / 7.0 if peak else 1.0
    if not isfinite(step) or step <= 0:
        raise ValueError("step is outside this float reference's range")
    codes = [min(7, max(-7, round(v / step))) for v in values]
    restored = [step * q for q in codes]
    if not all(isfinite(v) for v in restored):
        raise ValueError("nonfinite reconstruction")
    return codes, restored, step

def scaled_forward(x, w, scales):
    if not (len(x) == len(w) == len(scales)):
        raise ValueError("channel counts must match")
    if not x or not all(isfinite(v) for v in x + w):
        raise ValueError("finite nonempty inputs required")
    if not all(isfinite(s) and s > 0 for s in scales):
        raise ValueError("scales must be finite and positive")
    scaled_x = [a / s for a, s in zip(x, scales)]
    scaled_w = [a * s for a, s in zip(w, scales)]
    for original, transformed in [(x, scaled_x), (w, scaled_w)]:
        if any(not isfinite(v) or (old != 0 and v == 0)
               for old, v in zip(original, transformed)):
            raise ValueError("transform outside this float reference's range")
    codes, restored, step = sym_qdq(scaled_w)
    products = [a * b for a, b in zip(scaled_x, restored)]
    if any(not isfinite(v) or (a != 0 and b != 0 and v == 0)
           for a, b, v in zip(scaled_x, restored, products)):
        raise ValueError("product outside this float reference's range")
    y = sum(products)
    if not isfinite(y):
        raise ValueError("nonfinite output")
    return y, codes, step

x, w = [10.0, 1.0], [0.1, 1.0]
target = sum(a * b for a, b in zip(x, w))
for scales, expected in [([1.0, 1.0], 17 / 7),
                         ([10.0, 1.0], 2.0),
                         ([100.0, 1.0], 17 / 7)]:
    y, codes, step = scaled_forward(x, w, scales)
    assert isclose(y, expected, abs_tol=1e-12)
    print("scales", scales, "codes", codes, "step", step, "y", y)

activation_meanabs = [abs(v) for v in x]  # one calibration token here
history = []
for i in range(20):
    ratio = i / 20
    raw = [max(a ** ratio, 1e-4) for a in activation_meanabs]
    normalizer = sqrt(max(raw) * min(raw))
    scales = [v / normalizer for v in raw]
    y, _, _ = scaled_forward(x, w, scales)
    history.append(((y - target) ** 2, ratio, y))
best = min(history, key=lambda item: item[0])
assert len(history) == 20 and history[-1][1] == 0.95
assert best[0] < history[0][0]
print("best (MSE, ratio, output):", best)

assert sym_qdq([0.0, 0.0]) == ([0, 0], [0.0, 0.0], 1.0)
assert sym_qdq([-1.0, 1.0])[0] == [-7, 7]
assert sym_qdq([0.5, 1.5, 7.0])[0] == [0, 2, 7]  # ties-to-even
for common in [0.1, 3.0, 10.0]:
    y, _, _ = scaled_forward(x, w, [common, common])
    assert isclose(y, 17 / 7, abs_tol=1e-12)
try:
    sym_qdq([float("nan")])
except ValueError:
    pass
else:
    raise AssertionError("non-finite input was accepted")
```

运行结果表明，20 个候选网格搜索最终选中 $$\alpha=0.85$$，重建输出约为 $$2.008955$$，相对未缩放（$$2.428571$$）大幅改善，但没有达到手工构造 $$[10,1]$$ 的精确值 $$2$$——原因很简单，网格搜索只在给定的 20 个离散候选里择优，这里最大通道比值仅为 $$10^{0.95}\approx 8.91$$，并未包含比值 $$10$$。

代码末尾的公共缩放断言还点出了一个核心性质：在理想 absmax 量化器下，给整组权重同乘任意正标量 `common`，组步长会同比缩放，相对分辨率纹丝不动。AWQ 真正依赖的是**通道之间存在差异的相对缩放**。此外，该教学函数在遇到运算溢出或非零值下溢归零时会主动抛错，边界清晰，用来核验有限算例而非替代完整 FP16/BF16 量化库。

## 4. 20 个候选怎样从统计量变成量化参数

线性层通常有几千个输入通道，如果逐通道自由优化缩放向量 $$s\in\mathbb{R}^K$$，搜索空间会爆炸且极易过拟合校准集。AWQ 的做法非常干脆——把高维向量压缩成一个**单参数搜索族**：

$$
s_j=a_j^{\alpha}.
$$

唯一的超参数 $$\alpha$$ 控制“按激活幅值分配缩放权重”的激进程度。它不需要反向传播训练逐元素参数，也无需人工挑选哪些通道保留 FP16。

具体来看固定到官方 `llm-awq` commit `d6e797a` 的 `_search_module_scale` 实现：它遍历 20 个等距网格点 $$\alpha\in\{0,0.05,\ldots,0.95\}$$（不含 $$1$$），对每个候选先施加正下界保护，再除以最大、最小值的几何平均进行居中归一化：

$$
u_j=\max(a_j^{\alpha},10^{-4}),\qquad
s_j=\frac{u_j}{\sqrt{\max_i u_i\;\min_i u_i}}.
$$

这里除以几何平均是为了把缩放向量居中到 $$1$$ 附近（让缩放最大值与最小值互为倒数），避免整组 $$s_j$$ 过大或过小在低精度浮点乘除中溢出或下溢。实现上有两个细节值得留意：第一，下界截断 `1e-4` 发生在归一化之前，因此最终的 $$s_j$$ 仍可能小于 $$10^{-4}$$；第二，全零激活通道在 $$\alpha>0$$ 时会被下界托起为正值，而 $$\alpha=0$$ 时候选退化为全 1 向量（表示不做缩放）。

评价每个候选时，源码临时把对应线性层的输入通道权重乘上 $$s$$，做一次伪量化（pseudo quantization），再立刻把权重除回 $$s$$——这样就能在**完全不改动缓存输入 $$X$$** 的前提下，直接算得等效变换输出 $$X(S^{-1}\mathcal{Q}(SW))$$。接着将候选模块输出与原浮点输出的差转为 FP32 计算均方误差，选出最佳 $$\alpha$$ 后恢复模块原状，防止候选之间污染状态。评价粒度可以是单个 Linear，也可以是包含多组投影的完整 Attention 或 MLP 块。[固定版 auto_scale.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py)

这也澄清了业界常说“AWQ 不做重构（reconstruction）”的准确含义：与 [GPTQ]({% post_url 2026-10-15-gptq-second-order-reconstruction %}) 借助二阶海森信息逐列修改未量化权重不同，AWQ 既不反向传播训练参数，也不做逐元素误差补偿；但它**确实依赖校准集的前向输出误差**来挑选最优缩放与截断系数。激活幅值负责大幅压缩候选空间，前向 MSE 负责把通道间的交叉相关性重新纳入择优；当然，如果某语种、多模态输入或稀疏 MoE 专家未出现在校准集中，局部最优候选同样可能失真。

## 5. Clipping 优化的是哪一种误差

完成通道缩放后，单个权重分组里仍可能混入少数极端大权重，把整组步长拉宽。**权重截断（Clipping）**允许适度裁掉这些孤立端点，换取组内绝大多数权重更细密的刻度。在教学对称量化器下，给定分组截断阈值 $$c_g>0$$：

$$
w_i^{\mathrm{clip}}=\operatorname{clip}(w_i,-c_g,c_g),\qquad
\widehat{w}_i=\mathcal{Q}(w_i^{\mathrm{clip}}).
$$

注意它的评价指标不是“截断后的权重像不像原权重”，而是**“截断量化后的线性层输出像不像原输出”**。

在固定版 `auto_clip.py` 中，默认配置为 `n_grid=20, max_shrink=0.5`，实际搜索 10 个收缩比例（原分组 absmax 的 $$1,0.95,\ldots,0.55$$ 倍，不含 $$0.5$$）。它针对每个输出通道、每个输入分组，分别计算该组局部点积在采样 token 上的输出 MSE，独立选出最优阈值；同时按模块名跳过包含 `q_`、`k_`、`query`、`key`、`Wqkv` 的注意力查询/键投影层。[固定版 auto_clip.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py)

按组独立搜索大幅加快了校准速度，但它的代理目标与**整层总输出 MSE**之间存在一条隐蔽鸿沟。记某输出通道第 $$g$$ 个分组的部分输出误差为：

$$
e_g=X_{:,G_g}\left(W_{G_g,n}-\widehat{W}_{G_g,n}\right).
$$

按组独立优化压低的是各组误差平方和 $$\sum_g\lVert e_g\rVert_2^2$$，而整层真实输出误差平方为：

$$
\left\lVert\sum_g e_g\right\rVert_2^2
=\sum_g\lVert e_g\rVert_2^2
+2\sum_{g<h}e_g^Te_h.
$$

独立搜索丢掉了组间交叉项 $$2\sum_{g<h}e_g^Te_h$$。我们可以用教学量化器构造一个简洁的 4 维两分组反例：

$$
X=[1,2,-1,0.5],\qquad
W=[0.1,0.2,0.1,0.2]^T,
$$

每 2 个权重分为一组，原始输出为 $$0.5$$。为直观体现“高估”与“低估”，下表展示带符号的预测偏差 $$\widehat{y}_g-y_g=-e_g$$（符号取反不影响平方误差）：

| 分组 | 不裁剪时的部分偏差 | 独立搜索选中的收缩系数 | 搜索后的部分偏差 |
| --- | --- | --- | --- |
| 组 1：$$w=[0.1,0.2]$$，输入 $$[1,2]$$ | $$+1/70$$ | $$0.95$$ | $$-2/175$$ |
| 组 2：$$w=[0.1,0.2]$$，输入 $$[-1,0.5]$$ | $$-1/70$$ | $$0.8$$ | $$-2/175$$ |

反直觉的一幕出现了：每组的局部绝对误差确实都从约 $$0.014286$$ 降到了 $$0.011429$$，但原本一正一负、恰好互相抵消的两组偏差，裁剪后变成了同号叠加，导致整层总输出反而从精确的 $$0.5$$ 偏移到 $$0.477142857\ldots$$！下面用标准库完整遍历这 10 个候选验证该现象。

<!-- example: awq-clipping-local-versus-global -->
```python
from math import isclose, isfinite

def quantize_clipped(group, factor):
    if not group or not all(isfinite(v) for v in group):
        raise ValueError("finite nonempty group required")
    if not isfinite(factor) or not 0 < factor <= 1:
        raise ValueError("invalid clipping factor")
    peak = max(abs(v) for v in group)
    if peak == 0:
        return [0.0 for _ in group]
    threshold = peak * factor
    if threshold == 0 or not isfinite(threshold):
        raise ValueError("threshold is outside this float reference's range")
    step = threshold / 7
    if not isfinite(step) or step <= 0:
        raise ValueError("step is outside this float reference's range")
    clipped = [min(threshold, max(-threshold, v)) for v in group]
    restored = [step * min(7, max(-7, round(v / step))) for v in clipped]
    if not all(isfinite(v) for v in restored):
        raise ValueError("nonfinite reconstruction")
    return restored

def dot(a, b):
    assert len(a) == len(b)
    return sum(x * y for x, y in zip(a, b))

groups = [([1.0, 2.0], [0.1, 0.2]),
          ([-1.0, 0.5], [0.1, 0.2])]
original, baseline, selected = [], [], []
local_before = local_after = 0.0
for x, w in groups:
    reference = dot(x, w)
    original.append(reference)
    base = dot(x, quantize_clipped(w, 1.0))
    baseline.append(base)
    candidates = []
    for i in range(10):
        factor = 1 - i / 20
        prediction = dot(x, quantize_clipped(w, factor))
        candidates.append(((prediction - reference) ** 2, factor, prediction))
    loss, factor, prediction = min(candidates, key=lambda item: item[0])
    selected.append(prediction)
    local_before += (base - reference) ** 2
    local_after += loss
    print("factor", factor, "before", base - reference,
          "after", prediction - reference)

target = sum(original)
assert isclose(target, 0.5, abs_tol=1e-12)
assert isclose(sum(baseline), target, abs_tol=1e-12)
assert isclose(sum(selected), 0.5 - 4 / 175, abs_tol=1e-12)
assert local_after < local_before
assert (sum(selected) - target) ** 2 > (sum(baseline) - target) ** 2
print("group proxy:", local_before, "->", local_after)
print("whole output:", target, "->", sum(baseline), "->", sum(selected))
```

这个反例说明的不是“AWQ 裁剪有害”，而是一条重要的优化边界：**独立分组代理误差的下降，并不严格等价于整层输出误差单调下降**（同理，单层 MSE 下降也需由完整下游任务检验）。分清代理目标与真实目标之间的差异，才能在精度异常时找准排查方向。

## 6. 逆缩放放在哪里，取决于计算图

前面在公式中把输入逆缩放 $$XS^{-1}$$ 显式写了出来。如果在推理时每个线性层前面都单独插入一次除法，反而会多出 kernel 启动与显存读写。实际导出时，AWQ 会尽可能把 $$S^{-1}$$ **吸收（fold）进上游算子参数**，具体怎么吸收完全取决于计算图拓扑：

- **上游是 LayerNorm / RMSNorm**：对于 LayerNorm 输出 $$X=Z\odot\gamma+\beta$$，将 $$\gamma$$ 和 $$\beta$$ 同步除以 $$s$$，再让所有消费该输出的下游 Linear 输入通道权重乘以 $$s$$（Q、K、V 共享输入时必须同时改写三者；RMSNorm 无 $$\beta$$ 项则只需改缩放参数）。当前 Linear 自身的输出偏置 $$b$$ 不受输入通道变换影响，保持原样。
- **上游是另一个直接相连的 Linear**：在没有分叉、reshape 或门控干扰的直连边界上，可以把 $$S^{-1}$$ 吸收到前一层 Linear 的输出通道权重与偏置中；若存在多路分叉或门控乘法（如 SwiGLU），则必须按具体分支结构单独判断。
- **上游是非线性激活函数（如 GELU / SiLU）**：由于 GELU 不是正齐次函数，**缩放不能随意穿过激活函数**：

$$
\operatorname{GELU}(h/s)\ne\operatorname{GELU}(h)/s
$$

通用等价写法是**先算完非线性激活，再对激活输出做逆缩放**。固定版 `llm-awq` 中的 `ScaledActivation.forward` 正是实现为 `act(x) / scales`，下游 Linear 权重再相应乘上 `scales`。[固定版 qmodule.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py)

下面用纯浮点示例验证这一图变换边界：正确写法输出完全一致，错把缩放移到 GELU 之前则会改变原函数语义。

<!-- example: awq-scaled-activation-folding -->
```python
from math import erf, isclose, sqrt

def gelu(value):
    return 0.5 * value * (1 + erf(value / sqrt(2)))

def linear(row, weights):
    assert len(row) == len(weights)
    return [sum(row[k] * weights[k][n] for k in range(len(row)))
            for n in range(len(weights[0]))]

h = [-1.0, 0.5]
scales = [2.0, 0.5]
weights = [[0.4, -0.3], [0.7, 0.8]]  # K x N
scaled_weights = [[scales[k] * v for v in row]
                  for k, row in enumerate(weights)]
reference = linear([gelu(v) for v in h], weights)
correct = linear([gelu(v) / s for v, s in zip(h, scales)], scaled_weights)
wrong = linear([gelu(v / s) for v, s in zip(h, scales)], scaled_weights)
assert all(isclose(a, b, abs_tol=1e-12) for a, b in zip(reference, correct))
assert max(abs(a - b) for a, b in zip(reference, wrong)) > 0.01
print("reference:", reference)
print("after activation, correct:", correct)
print("before activation, wrong:", wrong)
```

可见，等价缩放并非在图里任何位置都能“零成本静态消失”：凡能参数重写的地方直接折叠，跨不过非线性边界的地方则通过显式缩放层或融合 kernel 承担。

## 7. 从浮点 Q/DQ 到真正的 AWQ Artifact

前面为了手算清晰采用了对称 $$[-7,7]$$ 量化器；真正导出部署文件时，必须对齐目标推理实现的精确编码契约。在固定版 `llm-awq`（commit `d6e797a`）中，`real_quantize_model_weight` 强制启用非对称零点（`zero_point=True`），对应的 `WQLinear` 仅支持 4-bit。其逐组量化公式为：

$$
\Delta=\frac{\max(\max(w)-\min(w),10^{-5})}{15},\qquad
z=\operatorname{clip}\!\left(-\operatorname{RNE}(\min(w)/\Delta),0,15\right).
$$

编码时按固定顺序执行：先对 $$w/\Delta$$ 取最近偶数整数，再加上零点 $$z$$ 并截断到无符号区间 $$[0,15]$$，重建时计算 $$\Delta(q-z)$$（下界 $$10^{-5}$$ 负责保护全零分组不除零）。[固定版 quantizer.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/quantizer.py)

顺带补充一条源码排查细节：该固定版本中 `quantizer.py` 的 `zero_point=False`（对称）分支存在一处断言缺陷，它在 `min_val` 尚未赋值前就引用了该变量，因此在默认开启断言时无法直接运行。本文前面编写的对称教学代码是完全独立的数值参考，不受该源码分支影响。

从模拟到落地，还要跨过**伪量化与真实打包**的分界：伪量化（pseudo quantization）只是把浮点权重投影到 4-bit 格点上再存回浮点张量，方便评估误差，并不会减少半个字节显存；真实导出则要生成整数编码、按 kernel 要求重排打包、写入分组元数据，并把浮点线性层替换成专用量化算子。

落实到代码与内存布局，有三处极易踩坑的契约细节：

1. **矩阵转置方向**：本文公式中权重为 $$W\in\mathbb{R}^{K\times N}$$，而 PyTorch `nn.Linear` 权重以 $$N\times K$$ 存储。因此源码沿最后一维连续分组对应本文沿输入通道 $$K$$ 轴分组；本文左乘对角矩阵 $$S$$ 在源码中对应每个输出行的各输入列乘以对应通道 scale。
2. **专用重排与打包格式**：固定版 `WQLinear` 并不是简单地把 8 个 4-bit 半字节（nibble）顺序拼进一个 `int32`，而是针对 TinyChat CUDA kernel 做了输入维重排、组内次序重排与输出行交错（interleave），最终将打包权重存为 `int16` 张量；`scales` 与 `scaled_zeros`（保存为 $$-\Delta z$$ 形式的浮点偏移）也经过转置与对齐填充（padding）。执行 `forward` 时，再按输入行数自动分发至适合小 batch 解码的 GEMV（矩阵向量乘）或大 batch 的 GEMM CUDA kernel。[固定版 qmodule.py 的 packing 与 forward](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py)
3. **形状整除与对齐约束**：该量化入口要求 `group_size` 整除输入维 $$K$$，打包与元数据缓存也有额外对齐要求。因此，不同框架导出的 “AWQ” 文件可能采用不同打包次序与零点表示，不能仅凭名字相同就直接互换加载器。

遇到真实 kernel 输出异常时，最可靠的排错方式是分段核对：先按产物格式手工解包一小块权重，与搜索阶段使用的 Q/DQ 浮点参考逐项比对，再对照同一输入下的 CUDA 算子输出。只要 Q/DQ 参考正常而打包路径偏离，问题就锁定在布局或 kernel 契约，而非 AWQ 算法本身。

## 8. W4A16 节省的是什么，不能从名字推导什么

`W4A16` 声明的是“4-bit 权重存储 + 16-bit 激活”，至于底层累加器精度、最终输出 dtype 以及是否融合反量化，完全由目标推理 kernel 决定。以 AWQ 论文配套的 TinyChat 为例，它采用**即时反量化（on-the-fly dequantization）**：直接在 GPU 寄存器/片上缓存里把 4-bit 权重解包还原成 FP16 并紧接着做矩阵乘，避免把庞大重建权重写回片外显存（DRAM/HBM），从而真正省下显存带宽。[AWQ v5，§4.2](https://arxiv.org/html/2306.00978v5#S4.SS2)

算一笔细致的存储账：单看权重本体，从 16-bit 压到 4-bit 是 4 倍压缩；但把元数据算进去后，压缩比会略低于 4 倍。以上述固定实现、group size 为 128、scale 和 `scaled_zeros` 均用 FP16 且忽略对齐 padding 为例，平均每个权重占用：

$$
4+\frac{16+16}{128}=4.25\ \text{bits}.
$$

相对 16-bit 权重主体的压缩比约为 $$16/4.25\approx 3.76$$ 倍。若再计入元数据 padding、保持高精度的 embedding / norm / lm_head、偏置以及运行时 workspace，整卡显存压缩比还会进一步变化。此外，AWQ 聚焦权重压缩，**并不自动量化 KV Cache**——释放出来的权重显存可以腾给更大并发的 KV Cache，但单个 token 消耗的 KV 字节数仍由模型结构与 KV 精度决定。

在计算性能上，Prefill 与 Decode 的收益特征同样分化：

- **Decode（小 batch 生成）**：每步只需算少量 token，主要受限于反复从显存搬运庞大权重，4-bit 权重把读取字节数砍去近四分之三，带宽红利最为直接；
- **Prefill（大 batch / 长 prompt）**：大量 token 复用同一份权重，瓶颈转向算力，此时 4-bit 解包、即时反量化开销与 W4A16 kernel 的算力利用率将主导最终提速。

分组大小（group size）同样牵动精度与系统开销：更小的分组可以更精细地隔离局部大权重，但元数据增多、内存索引与解包也更复杂，需要结合具体模型和硬件实测权衡。论文中 TinyChat 的加速倍数绑定于特定模型、GPU 与基线实现；落地到自家推理引擎时，应把“数值对齐”“模型任务质量”与“目标负载下的 Prefill/Decode 延迟及显存”三件事分开验收。

## 9. 把 AWQ 放回量化方法之间的关系

把 AWQ 放进整个低比特量化版图里，各路线的分工非常清晰：

- **对比 [SmoothQuant]({% post_url 2026-08-02-smoothquant-w8a8-activation-outliers %})**：两者使用了完全相同的通道缩放恒等式 $$XW=(XS^{-1})(SW)$$，但服务于不同瓶颈。SmoothQuant 面向 **W8A8**，目标是压平激活异常值以送入 INT8 GEMM；AWQ 面向 **W4A16**，激活维持 FP16/BF16 不变，缩放是为了在 4-bit 权重分组里给高活跃通道腾出更精细的刻度。
- **对比 [GPTQ]({% post_url 2026-10-15-gptq-second-order-reconstruction %})**：GPTQ 利用二阶海森信息在逐列量化过程中持续补偿尚未量化的权重；AWQ 则用激活统计把搜索约束在单参数缩放族与分组截断候选中，纯前向评价而不做逐元素补偿。二者虽都常产出分组 4-bit 权重，但打包格式与 kernel 契约各自独立，选型时需连同推理后端支持一并考量。

回头梳理 AWQ，整套方法是一条环环相扣的因果链：权重误差会被大输入放大，所以先观察激活；激活幅值用来构造通道缩放，但缩放会抬高同组共享步长，所以引入前向网格搜索权衡；分组截断等局部代理优化会忽略组间交叉项，所以最终要回到整体任务验证；而数值精度要兑现成推理显存与延迟收益，还必须配上严丝合缝的打包布局与即时反量化 W4A16 kernel。

AWQ 真正的价值，是在**规整 4-bit 格式与高效硬件执行**的约束下，巧用输入信息重新分配有限格点。理清它与混合精度存储、KV Cache 压缩以及端到端算子加速的边界，就能在工程选型中用得恰到好处。

## 参考资料

- [AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration，arXiv v5](https://arxiv.org/html/2306.00978v5)：本文依据的方法与系统说明；该修订发布于 2024-07-18，研究最初发表于 2023 年。
- [固定版 auto_scale.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_scale.py)：通道统计、20 候选搜索、模块输出目标与参数折叠。
- [固定版 auto_clip.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/auto_clip.py)：分组部分输出误差与 clipping 候选。
- [固定版 quantizer.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/quantizer.py)、[qmodule.py](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py)：Q/DQ、zero-point、packing 和执行入口；全文源码边界固定在同一个 commit，不代表其他版本的支持矩阵。
