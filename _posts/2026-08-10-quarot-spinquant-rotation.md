---
layout: post
title: "QuaRot 与 SpinQuant：为什么换一个坐标系能改善低比特量化"
subtitle: "从 Hadamard 算例到归一化与 Attention 的等价条件，再到受正交约束的旋转学习"
date: 2026-08-10
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 90
technology_year: 2024
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

在低比特量化里，只要同组中冒出一个异常巨大的坐标，就会把整组的量化步长撑得很粗，顺带把其他小数值全压扁成零。前几篇我们见过两条应对思路：[LLM.int8()]({% post_url 2026-02-02-llm-int8-outlier-decomposition %}) 把异常通道拆到高精度分支单独算，[SmoothQuant]({% post_url 2026-04-26-smoothquant-w8a8-activation-outliers %}) 和 [AWQ]({% post_url 2026-06-05-awq-activation-aware-weight-quantization %}) 则通过对角缩放把难度在激活与权重之间腾挪。

现在看第三条更具几何美感的路线：**换一个坐标系。** 与其只放大或缩小单个坐标，不如用一个正交变换把所有坐标重新线性混合——只要把原本集中在一个尖峰坐标上的巨大能量，均匀摊平到全部维度上，低比特均匀网格就能从容容纳它们。

**QuaRot（Quantization with Rotations）** 利用随机 Hadamard 等正交变换同时平滑权重、激活和 KV Cache，并把绝大多数变换离线融合进权重里；**SpinQuant** 则进一步追问：随机挑的坐标系未必最优，能不能用梯度下降直接学出一套最贴合量化网格的正交坐标系？

读懂这两种方法，核心要同时抓住两件事：**未量化时，为什么整座网络换了坐标系还能保持数学等价；启用量化后，为什么同一套等价计算会产生截然不同的误差。** 光证明单个矩阵乘等价远远不够，归一化层、残差连接、非线性激活与旋转位置编码（RoPE）共同划定了旋转能够自由穿行的边界。

## 1. 正交变换保留能量，但不保留最大坐标

继续沿用行向量线性层约定：设输入激活为 $$X\in\mathbb R^{M\times K}$$（$$M$$ 个 token，$$K$$ 个输入通道），权重为 $$W\in\mathbb R^{K\times N}$$（$$N$$ 个输出通道）。任取一个 $$K\times K$$ 的正交矩阵 $$R$$（满足 $$R^TR=RR^T=I$$），同时对输入右乘 $$R$$、对权重左乘 $$R^T$$：

$$
X'=XR,\qquad W'=R^TW,
$$

两者相乘时，中间的 $$RR^T$$ 恰好消成单位阵，输出丝毫不变：

$$
X'W'=(XR)(R^TW)=XW.
$$

如果希望输出 $$Y=XW$$ 也顺势切换到另一套 $$N\times N$$ 的正交坐标系 $$S$$，只需把权重改写成 $$W'=R^TWS$$ 即可得到 $$X'W'=XWS=YS$$。（注意这里是行向量数学布局；PyTorch 的 `nn.Linear.weight` 按 $$N\times K$$ 转置存储，读源码时左右乘的顺序需要相应转置。）

从几何直觉上看，正交变换就是高维空间里的刚体旋转或镜像反射——它严格保持每个向量的长度（二范数）和向量间的点积夹角：

$$
\lVert xR\rVert_2=\lVert x\rVert_2.
$$

**但它绝不保持向量的最大绝对坐标 $$\lVert x\rVert_\infty$$！** 举个最直观的二维例子，取归一化的 2 阶 Hadamard 矩阵：

$$
H_2=\frac1{\sqrt2}
\begin{bmatrix}1&1\\1&-1\end{bmatrix}
$$

把极端尖峰向量 $$[10,0]$$ 乘上 $$H_2$$，就变成了均匀平稳的 $$[10/\sqrt2,10/\sqrt2]\approx[7.07,7.07]$$。向量的总能量（平方和均为 100）一分未少，但最大坐标从 10 降到了约 7.07。高维空间下这种摊平效应更加剧烈：对 $$d$$ 维单点尖峰 $$[10,0,\ldots,0]$$ 施加归一化 Hadamard 变换，峰值会直接压低到 $$10/\sqrt d$$。对于按绝对最大值（absmax）定步长的量化器来说，这能让原本被异常值挤死的小数值重新分到精细格点。

这里要特别留意归一化因子：$$d$$ 阶未归一化 Hadamard 矩阵 $$B$$ 的元素为 $$\pm 1$$，满足 $$B^TB=dI$$，会放大向量长度；只有除以 $$\sqrt d$$ 得到的 $$H=B/\sqrt d$$（元素为 $$\pm1/\sqrt d$$）才是真正的正交矩阵。另外，量化文献习惯统称这类正交矩阵为“旋转（rotation）”，实际上它允许包含行列式为 $$-1$$ 的反射变换，不强制限定为纯旋转（$$\det R=+1$$）。[QuaRot v2，§3.1](https://arxiv.org/html/2404.00456v2#S3.SS1)

反过来也要保持清醒：正交变换既能把尖峰摊平，也能把平坦向量聚成尖峰——例如 $$[1,1]H_2=[\sqrt2,0]$$，最大坐标反而从 1 涨到了 $$\sqrt2$$。因此“旋转消除异常值”是对真实大模型稀疏尖峰分布成立的统计效果，而非对任意向量必然降低最大值的无条件定理。

## 2. 同一个旋转可以让量化更好，也可以更差

不仅最大坐标可能变大，就算输入和权重的最大坐标**同时变小**，量化后的点积误差依然可能变大。下面用两个手算二维点积例子把这件事看透。

我们先约定一个独立的对称 4-bit 伪量化（Q/DQ）教学模型：对向量 $$v$$ 取对称子码域 $$[-7,7]$$（共 15 个格点，全零向量约定步长为 1、编码全 0），采用最近偶数舍入（RNE）：

$$
\Delta_v=\frac{\max_i\lvert v_i\rvert}{7},\qquad
\mathcal Q(v)_i=\Delta_v\operatorname{clip}\!\left(
\operatorname{RNE}(v_i/\Delta_v),-7,7\right).
$$

这里 $$\mathcal Q$$ 直接输出浮点重建值，聚焦于观察坐标系对量化舍入的影响（与实际压缩打包的 16 码值存储格式相互独立）。

**情形一（旋转显著改善）**：取带异常值的激活 $$x=[10,0.2]$$ 与权重 $$w=[1,1]^T$$，真实点积是 $$10.2$$。不旋转直接量化时，$$x$$ 的大坐标 10 把步长拉到 $$10/7\approx 1.43$$，小坐标 0.2 直接归零变成 $$[10,0]$$，点积结果掉到 $$10$$（误差 0.2）。

现在同时对激活和权重施加 $$H_2$$ 旋转：

$$
xH_2=\left[\frac{10.2}{\sqrt2},\frac{9.8}{\sqrt2}\right],\qquad
H_2^Tw=\begin{bmatrix}\sqrt2\\0\end{bmatrix}.
$$

旋转后激活两维幅值非常接近，都被舍入成 $$10.2/\sqrt2$$；而旋转后的权重第二维恰好为 0，与旋转后激活一乘，点积竟精确还原为 $$10.2$$！

**情形二（旋转反而变差）**：只把权重换成 $$w=[0.1,1]^T$$，真实点积变为 $$1.2$$。此时未旋转量化得到约 $$1.428571$$（误差约 0.229），但同样用 $$H_2$$ 旋转后，结果却跌到约 $$0.801429$$（误差扩大到约 0.399）：

| 权重 $$w$$ | 真实点积 | 不旋转的 Q/DQ 点积 | 同时旋转后的 Q/DQ 点积 |
| --- | ---: | ---: | ---: |
| $$[1,1]^T$$ | $$10.2$$ | $$10$$ | $$10.2$$ |
| $$[0.1,1]^T$$ | $$1.2$$ | $$1.428571\ldots$$ | $$0.801429\ldots$$ |

耐人寻味的是，在情形二中，旋转后激活峰值从 10 降到约 7.21、权重峰值从 1 降到约 0.78，两者的最大坐标**都变小了**，可点积误差不降反升。原因在于旋转后 $$H_2^Tw\approx[0.78,-0.64]^T$$ 一正一负，点积变成两个大数正负相抵，单维舍入误差在相减时被相对放大。这说明最终量化精度取决于数据与新坐标网格的整体契合度，单看 absmax 下降不足以保证点积更准。

下面这段纯标准库脚本直接复现上述两个正反算例，并同步验证正交性、保范数与保点积恒等式（聚焦于有限小向量数值原理，遇到不可表示步长或非有限中间结果时抛出异常）。

<!-- example: rotation-helpful-and-harmful-quantization -->
```python
from math import isclose, isfinite, sqrt

def dot(a, b):
    if not a or len(a) != len(b) or not all(isfinite(v) for v in [*a, *b]):
        raise ValueError("finite vectors with equal nonzero dimensions required")
    result = sum(x * y for x, y in zip(a, b))
    if not isfinite(result):
        raise ValueError("dot product is outside this float reference's range")
    return result

def hadamard2(row):
    if len(row) != 2 or not all(isfinite(v) for v in row):
        raise ValueError("a finite two-element vector is required")
    a, b = row
    result = [(a + b) / sqrt(2), (a - b) / sqrt(2)]
    if not all(isfinite(v) for v in result):
        raise ValueError("Hadamard intermediate is outside this float reference's range")
    return result

def qdq(vector):
    if not vector or not all(isfinite(v) for v in vector):
        raise ValueError("finite nonempty vector required")
    peak = max(abs(v) for v in vector)
    step = peak / 7 if peak else 1.0
    if not isfinite(step) or step <= 0:
        raise ValueError("step is outside this float reference's range")
    result = [step * min(7, max(-7, round(v / step))) for v in vector]
    if not all(isfinite(v) for v in result):
        raise ValueError("reconstruction is outside this float reference's range")
    return result

x = [10.0, 0.2]
rotated_x = hadamard2(x)
assert isclose(dot(x, x), dot(rotated_x, rotated_x), abs_tol=1e-12)
assert max(map(abs, rotated_x)) < max(map(abs, x))
assert max(map(abs, hadamard2([1.0, 1.0]))) > 1.0
for w, expected_plain, expected_rotated in [
        ([1.0, 1.0], 10.0, 10.2),
        ([0.1, 1.0], 10 / 7, 0.8014285714285716)]:
    reference = dot(x, w)
    rotated_w = hadamard2(w)  # H is symmetric; column H^T w has these entries
    assert isclose(dot(rotated_x, rotated_w), reference, abs_tol=1e-12)
    plain = dot(qdq(x), qdq(w))
    rotated = dot(qdq(rotated_x), qdq(rotated_w))
    assert isclose(plain, expected_plain, abs_tol=1e-12)
    assert isclose(rotated, expected_rotated, abs_tol=1e-12)
    if w == [1.0, 1.0]:
        assert abs(rotated - reference) < abs(plain - reference)
    else:
        assert abs(rotated - reference) > abs(plain - reference)
    print("w", w, "true / plain / rotated:", reference, plain, rotated)

raw_x = [x[0] + x[1], x[0] - x[1]]
raw_w = [1.0 + 1.0, 1.0 - 1.0]
assert isclose(dot(raw_x, raw_w), 2 * dot(x, [1.0, 1.0]), abs_tol=1e-12)
assert qdq([0.0, 0.0]) == [0.0, 0.0]
```

小结一下刚才的核心认知：未量化时，换坐标系是严格的代数等价；一旦接上量化器，不同坐标系就把同一组向量投进了截然不同的离散网格。这正是 QuaRot 用旋转重塑网格、SpinQuant 进一步学习最优坐标系的理论舞台。

## 3. 全网络等价需要保持同一套残差坐标

单个线性层里乘一次 $$R$$、再乘一次 $$R^T$$ 很容易抵消，但在真实 Transformer 中，层与层之间横亘着**残差连接（residual stream）**和**归一化层（RMSNorm / LayerNorm）**。如果每一层各自随意换一套基，上下游的残差根本加不到一起。

QuaRot 的全网改写思路非常优雅：**让贯穿整座模型的残差主干全程活在旋转后的同一套坐标系 $$R$$ 里。** 具体来说，对任意一个 pre-norm 残差块（设隐藏维度为 $$d$$），如果输入残差状态已经表示为 $$h'=hR$$，我们只需要让子层函数满足等变关系：

$$
F'(hR)=F(h)R.
$$

那么残差相加自然就闭合在旋转坐标系内：

$$
hR+F'(hR)=(h+F(h))R.
$$

只要每层如此接力，就不需要在残差流上做任何在线旋转与反旋转。

这一招在现代 LLM 普遍使用的 **RMSNorm** 上能顺畅落地，秘诀在于把 RMSNorm 拆成“纯归一化”和“逐通道缩放增益 $$\gamma$$”两步。先看去掉可学习增益后的纯 RMS 算子（保留原始稳定项 $$\epsilon$$）：

$$
\operatorname{RMS}_{\epsilon}(h)
=\frac{h}{\sqrt{\lVert h\rVert_2^2/d+\epsilon}}.
$$

因为分母只依赖向量的二范数，而正交变换严格保持 $$\lVert hR\rVert_2=\lVert h\rVert_2$$，所以纯 RMS 算子天然与旋转交换（即旋转等变）：

$$
\operatorname{RMS}_{\epsilon}(hR)
=\operatorname{RMS}_{\epsilon}(h)R.
$$

只要保持原始 $$\epsilon$$ 不变，这一等变性精确成立。但原始 RMSNorm 还带着逐通道对角缩放矩阵 $$\Gamma=\operatorname{diag}(\gamma)$$——因为一般旋转矩阵与对角缩放不交换（$$R\Gamma\ne\Gamma R$$），带 $$\gamma$$ 的完整 RMSNorm 并不旋转等变。

化解方法十分干净：**先把 $$\Gamma$$ 提前离线吸进所有紧接其后的下游输入投影权重中。** 原始子层入口计算的是：

$$
u=\operatorname{RMS}_{\epsilon}(h)\Gamma W_{\mathrm{in}}+b_{\mathrm{in}}.
$$

在旋转残差基下，把 norm 换成不带 $$\gamma$$ 的纯 $$\operatorname{RMS}_\epsilon$$，同时把所有消费这份 norm 输出的下游权重统一改写为：

$$
W'_{\mathrm{in}}=R^T\Gamma W_{\mathrm{in}},
$$

代入验证立得 $$\operatorname{RMS}_\epsilon(hR)W'_{\mathrm{in}}+b_{\mathrm{in}}=\operatorname{RMS}_\epsilon(h)RR^T\Gamma W_{\mathrm{in}}+b_{\mathrm{in}}=u$$，一模一样！在实际 Transformer 中，Attention 里的 $$W_Q,W_K,W_V$$ 共用同一个前序 RMSNorm，MLP 里的 `gate_proj` 与 `up_proj` 也共用同一个前序 RMSNorm，所有这些下游消费者都必须同步融合 $$\Gamma$$ 并左乘 $$R^T$$，缺一不可。到了子层末尾，把输出投影权重改写为 $$W'_{\mathrm{out}}=W_{\mathrm{out}}R$$、输出偏置改写为 $$b'_{\mathrm{out}}=b_{\mathrm{out}}R$$，子层输出就重新回到旋转残差基 $$R$$ 中，与主干残差无缝相加。[QuaRot v2，§3.4 与 Stage 1a](https://arxiv.org/html/2404.00456v2#S3.SS4)

首尾两端也必须闭合：最开头的词嵌入矩阵（Embedding）输出先右乘 $$R$$ 送入旋转残差流；最末尾的最终 RMSNorm 先将自身增益融进 LM Head，LM Head 再左乘 $$R^T$$ 把隐状态还原回原始词表 logits。特别注意，若模型采用了词表权重共享（tied embeddings，即 Embedding 与 LM Head 共享同一张权重表），在将最终 RMSNorm 增益融进 LM Head 并分别施加旋转前，必须先解除共享（untie），否则改写一端会直接破坏另一端的等价性。任何直接注入残差流的附加向量、共享参数或偏置，都必须遵守这套坐标约定。

需要注意的是，这套简洁的等变性质不能原样套用到标准 **LayerNorm** 上。LayerNorm 多了一步“减去各通道均值”，几何上等价于向“全 1 向量”的正交补空间投影；而一般正交矩阵并不保持全 1 方向，去均值与旋转通常不交换（对 OPT 这类 LayerNorm 架构，需先单独把去均值操作吸收进前驱线性层权重再做旋转）。实际校验预处理脚本时，必须逐项核对原始缩放参数、$$\epsilon$$、全部消费者分支与首尾残差基是否完整闭合。[固定版 QuaRot 融合与旋转代码](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)、[norm 实现](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/model_utils.py)

## 4. 不能随意跨过非线性和 RoPE

全局残差旋转已经离线照顾好了残差流与子层入口，但网络内部还有几处“屏障”会让旋转无法直接穿透——**逐元素非线性激活**与 **RoPE 位置编码**。

先看门控 MLP（如 SwiGLU）：

$$
Z=\operatorname{SiLU}(U_{\mathrm{gate}})\odot U_{\mathrm{up}},\qquad
Y=ZW_{\mathrm{down}},
$$

其中 $$\odot$$ 表示逐元素相乘。即使入口激活已经被旋转平滑，经过非线性激活和门控相乘后，中间状态 $$Z$$ 里仍可能冒出新的异常尖峰。我们在 $$Z$$ 与 `down_proj` 之间插入一对正交变换 $$H$$ 和 $$H^T$$：

$$
Y=(ZH)(H^TW_{\mathrm{down}}).
$$

右侧的 $$H^T$$ 可以离线融合进 $$W_{\mathrm{down}}$$，但左侧的 $$ZH$$ 必须作为**在线 Hadamard 变换**保留在推理路径上——因为矩阵乘法混合了不同通道，而 SiLU、GELU 与逐元素乘法 $$\odot$$ 是按单坐标独立作用的，二者不交换，无法把 $$H$$ 继续往前推穿过非线性层去和 `gate_proj`、`up_proj` 融合。[QuaRot v2，Stage 1b](https://arxiv.org/html/2404.00456v2#S4)

再看 Attention 内部，这里存在两处不同的配对。

**Value 与输出投影 $$W_O$$ 之间**：在每个注意力头内对 Value 施加 $$V'=VH$$，同时把输出投影对应位置改写为 $$W'_O=H^TW_O$$，由于注意力加权 $$P$$ 作用在 token 维、$$H$$ 作用在通道维，两者互不干扰，满足 $$PV'W'_O=PVW_O$$，因此这一对变换也能完全离线融合（多头拼接时需按分块对角或 Kronecker 结构正确对齐 `reshape` 与通道索引）。

**Query 与 Key 的点积之间**：在同一注意力头内，对 $$Q$$ 和 $$K$$ 右乘同一个头内正交矩阵 $$H$$ 可保持注意力打分不变：

$$
(QH)(KH)^T=QK^T.
$$

注意这必须是对单个头内的 $$Q,K$$ 成对施加（只旋一边会破坏点积，跨头混合则会把各自独立的 softmax 打分搅乱）。更棘手的是 **RoPE（旋转位置编码）** 的顺序问题：如果记经过 RoPE 位置变换后的张量为 $$Q_{\mathrm{pos}},K_{\mathrm{pos}}$$，把 Hadamard 放在 RoPE **之后**是完全安全的：

$$
(Q_{\mathrm{pos}}H)(K_{\mathrm{pos}}H)^T
=Q_{\mathrm{pos}}K_{\mathrm{pos}}^T.
$$

但如果企图把 $$H$$ 挪到 RoPE **之前**（以便离线融进 $$W_Q,W_K$$），等价性就会被打破。直觉很简单：RoPE 是按不同位置对通道两两配对做不同角度的二维旋转，而混合通道的正交变换（例如含反射的 Hadamard 或跨对混合旋转）一般不与这些二维位置旋转矩阵交换。二维空间就能直接给出反例：取 $$q=[1,0]$$、$$k=[0,1]$$，令 Query 的位置旋转为单位阵，Key 的位置旋转为 $$90^\circ$$ 旋转矩阵：

$$
P=\begin{bmatrix}0&1\\-1&0\end{bmatrix}.
$$

原始点积为 $$q(kP)^T=-1$$；在位置变换**之后**同时右乘 $$H_2$$，点积依然是 $$-1$$；但如果先右乘 $$H_2$$ 再对 Key 施加位置旋转 $$P$$，点积竟然直接翻号变成 $$+1$$！（即便乘上标准的 $$1/\sqrt{D_{\mathrm{head}}}$$ 缩放因子，符号依然相反。）

因此，固定版 QuaRot 代码用 `QKRotationWrapper` 包在 RoPE 输出之后，在线对 $$Q,K$$ 各自执行归一化 Hadamard 变换（带正交归一化系数 $$1/\sqrt{D_{\mathrm{head}}}$$），同时保留 Attention 原有的 logits 缩放系数 $$1/\sqrt{D_{\mathrm{head}}}$$ 和因果掩码（mask）。留意这两个长相一样的 $$1/\sqrt{D_{\mathrm{head}}}$$ 司职不同：前者保证 Hadamard 正交，后者控制点积方差，不能互相抵消或遗漏。[QuaRot v2，Stage 1d](https://arxiv.org/html/2404.00456v2#S4)、[固定版 wrapper](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)

下面这段未量化的极简网络验证代码将上述所有图改写规则串在一起：从 Embedding 出发，经过两个含不同 $$\gamma$$、不同 $$\epsilon$$、双分支（gate/up）和输出偏置的 RMSNorm 门控残差块，最后经由终层 RMSNorm 和 LM Head 输出 logits，同时单独检验 LayerNorm、SiLU 与 RoPE 错序反例（在浮点容差内校验数学等价）。

<!-- example: rotation-norm-residual-graph-and-rope -->
```python
from math import exp, isclose, isfinite, sqrt

def check_vector(row):
    if not row or not all(isfinite(v) for v in row):
        raise ValueError("finite nonempty vector required")
    return row

def check_matrix(matrix):
    if (not matrix or not matrix[0]
            or any(len(row) != len(matrix[0]) for row in matrix)):
        raise ValueError("nonempty rectangular matrix required")
    for row in matrix:
        check_vector(row)

def transpose(a):
    check_matrix(a)
    return [list(col) for col in zip(*a)]

def right(row, matrix):
    check_vector(row)
    check_matrix(matrix)
    if len(row) != len(matrix):
        raise ValueError("vector and matrix dimensions differ")
    return check_vector([sum(row[k] * matrix[k][n] for k in range(len(row)))
                         for n in range(len(matrix[0]))])

def mm(a, b):
    check_matrix(a)
    return [right(row, b) for row in a]

def add(a, b):
    check_vector(a)
    check_vector(b)
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    return check_vector([x + y for x, y in zip(a, b)])

def close(a, b):
    return len(a) == len(b) and all(isclose(x, y, abs_tol=1e-11)
                                   for x, y in zip(a, b))

def rms(row, epsilon):
    check_vector(row)
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("finite positive epsilon required")
    denominator = sqrt(sum(v * v for v in row) / len(row) + epsilon)
    if not isfinite(denominator) or denominator <= 0:
        raise ValueError("RMS intermediate is outside this float reference's range")
    return [v / denominator for v in row]

def gain(row, gamma):
    check_vector(row)
    check_vector(gamma)
    if len(row) != len(gamma):
        raise ValueError("gamma dimensions differ")
    return check_vector([x * g for x, g in zip(row, gamma)])

def scale_rows(matrix, gamma):
    check_matrix(matrix)
    check_vector(gamma)
    if len(matrix) != len(gamma):
        raise ValueError("gamma and matrix dimensions differ")
    return [check_vector([g * v for v in row]) for g, row in zip(gamma, matrix)]

def silu(v):
    if not isfinite(v):
        raise ValueError("finite SiLU input required")
    if v >= 0:
        return v / (1 + exp(-v))
    e = exp(v)
    return v * e / (1 + e)

h = 1 / sqrt(2)
rotation = [[h, h], [h, -h]]
inverse = transpose(rotation)
blocks = [dict(gamma=gamma, epsilon=epsilon,
               wg=[[0.2, -0.4], [0.6, 0.3]],
               wu=[[0.7, 0.1], [-0.2, 0.5]],
               wd=[[0.8, -0.1], [0.4, 0.9]],
               bg=[0.1, -0.2], bu=[-0.05, 0.2], bd=[0.03, -0.04])
          for gamma, epsilon in [([1.2, 0.7], 1e-5), ([0.8, 1.3], 1e-4)]]

def block_forward(state, block):
    normalized = gain(rms(state, block["epsilon"]), block["gamma"])
    gates = add(right(normalized, block["wg"]), block["bg"])
    up = add(right(normalized, block["wu"]), block["bu"])
    if len(gates) != len(up):
        raise ValueError("gate and up dimensions differ")
    z = [silu(g) * u for g, u in zip(gates, up)]
    return add(state, add(right(z, block["wd"]), block["bd"]))

def rotate_block(block):
    result = dict(block)
    for name in ["wg", "wu"]:  # both consumers must receive fused gamma
        result[name] = mm(inverse, scale_rows(block[name], block["gamma"]))
    result["wd"] = mm(block["wd"], rotation)
    result["bd"] = right(block["bd"], rotation)
    result["gamma"] = [1.0] * len(block["gamma"])
    assert result["epsilon"] == block["epsilon"]
    return result

embedding = [[0.3, -0.7], [1.2, 0.4], [-0.8, 1.1]]
rotated_embedding = [right(row, rotation) for row in embedding]
state, rotated_state = embedding[1], rotated_embedding[1]
for block in blocks:
    state = block_forward(state, block)
    rotated_state = block_forward(rotated_state, rotate_block(block))
    assert close(rotated_state, right(state, rotation))

head_gamma, head_epsilon = [0.9, 1.1], 3e-5
head = [[0.2, -0.3, 0.7], [0.6, 0.4, -0.2]]
head_bias = [0.1, -0.05, 0.02]
logits = add(right(gain(rms(state, head_epsilon), head_gamma), head), head_bias)
rotated_head = mm(inverse, scale_rows(head, head_gamma))
rotated_logits = add(right(rms(rotated_state, head_epsilon), rotated_head), head_bias)
assert close(logits, rotated_logits)
print("original / rotated graph logits:", logits, rotated_logits)

x, gamma, epsilon = [1.0, 3.0], [2.0, 0.5], 1e-5
assert close(rms(right(x, rotation), epsilon), right(rms(x, epsilon), rotation))
assert not close(gain(rms(right(x, rotation), epsilon), gamma),
                 right(gain(rms(x, epsilon), gamma), rotation))
centered = [v - sum(x) / len(x) for v in x]
rotated_x = right(x, rotation)
rotated_centered = [v - sum(rotated_x) / len(rotated_x) for v in rotated_x]
assert not close(rms(rotated_centered, epsilon), right(rms(centered, epsilon), rotation))
assert not close([silu(v) for v in right(x, rotation)],
                 right([silu(v) for v in x], rotation))

q, k = [1.0, 0.0], [0.0, 1.0]
position = [[0.0, 1.0], [-1.0, 0.0]]
def dot(a, b):
    check_vector(a)
    check_vector(b)
    if len(a) != len(b):
        raise ValueError("vector dimensions differ")
    result = sum(x * y for x, y in zip(a, b))
    if not isfinite(result):
        raise ValueError("dot product is outside this float reference's range")
    return result
original_score = dot(q, right(k, position)) / sqrt(2)
post_score = dot(right(q, rotation), right(right(k, position), rotation)) / sqrt(2)
pre_score = dot(right(q, rotation), right(right(k, rotation), position)) / sqrt(2)
assert isclose(post_score, original_score, abs_tol=1e-12)
assert isclose(pre_score, -original_score, abs_tol=1e-12)
print("RoPE score, original / post / pre:", original_score, post_score, pre_score)
```

## 5. QuaRot 的旋转与量化是两个阶段

弄清图改写后，整个 QuaRot 的流程就水落石出了：**旋转负责重塑数值分布，量化器再在旋转后的坐标系上完成压缩**，二者分属两个串联阶段。按推理时是否产生在线计算，所有操作可以归为三类：

| 操作 | 作用 | 推理时是否需要显式执行 |
| --- | --- | --- |
| 残差基旋转、Value/$$W_O$$ 配对 | 摊平残差激活与相邻权重的异常尖峰 | 离线直接融合进权重，无额外在线矩阵乘 |
| MLP 内部、RoPE 之后的 Q/K Hadamard | 消除被非线性与 RoPE 挡住的内部异常值 | 需在对应位置保留轻量的在线变换 |
| 权重、激活与 KV 的低比特量化 | 映射到低位离散网格与硬件执行格式 | 权重离线量化打包，激活与 KV 在线动态量化 |

之所以在线位置特意选用归一化 Walsh-Hadamard 变换，是因为它在维度 $$d=2^n$$ 时可以借助类似 FFT 的蝶形结构在 $$O(d\log d)$$ 次加减法内算完，远远快于 $$O(d^2)$$ 的稠密矩阵乘法。遇到隐藏维不是 2 的幂（例如 11008 或 14336）的模型时，论文借助已知尺寸的小 Hadamard 矩阵做 Kronecker 分解来逼近快速计算，但这也意味着特定核函数通常只支持预设维度清单（固定版 Q/K wrapper 对头维度同样存在尺寸约束）。[QuaRot v2，§3.1](https://arxiv.org/html/2404.00456v2#S3.SS1)、[固定版在线变换配置](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py)

在第二阶段的权重量化上，QuaRot 默认继续搭配 [GPTQ]({% post_url 2026-03-17-gptq-second-order-reconstruction %})（同时也评测了直接 RTN）：旋转先改善坐标系的数值分布，GPTQ 再进一步最小化该坐标系下的层输出重建误差，两者相辅相成。

同时，读论文时也要看清不同算子里“4-bit”的执行方式：Linear 层可以走原生 INT4 激活 × INT4 权重矩阵乘（累加到 INT32 后乘缩放系数还原浮点）；而在论文 Stage 2c 的 Attention 路径中，KV Cache 虽然以低比特存储以节省显存带宽，读取后仍会反量化回 FP16，与保持 FP16 的 Query 做点积。因此“W4A4 + 4-bit KV”并不代表全网所有算子都跑在原生 INT4 Tensor Core 指令上。[QuaRot v2，Stage 2a–2c](https://arxiv.org/html/2404.00456v2#S4)

## 6. SpinQuant 学习的是哪些坐标系

回头看第 2 节的二维反例就会产生一个自然的念头：既然正交性只保证了未量化时的等价性，而不同正交坐标系下的量化误差差别很大——哪怕都用随机 Hadamard，换一组随机符号就会让精度起伏明显——那我们为什么不干脆**把正交矩阵当成可学习参数，直接针对量化后的损失函数去优化它？**

这就是 **SpinQuant** 的核心动机。[SpinQuant v4，§2.2](https://arxiv.org/html/2405.16406v4#S2.SS2) 但它并没有把所有位置的旋转全都放开学成昂贵的稠密矩阵，而是精确区分了“能离线融合”与“必须在线执行”的四类位置：

| 名称 | 作用位置与共享方式 | 在 SpinQuant 中是否学习 |
| --- | --- | --- |
| $$R_1$$ | 全模型共用的全局残差坐标系（$$d\times d$$ 方阵） | **学习**（离线融合进所有相邻权重） |
| $$R_2^{(\ell)}$$ | 第 $$\ell$$ 层 Attention 专属的头内坐标系（$$D_{\mathrm{head}}\times D_{\mathrm{head}}$$，在该层所有头间共享，配对 Value 与 $$W_O$$） | **各层分别学习**（离线融合） |
| $$R_3$$ | RoPE 之后作用于 Q/K 的在线 Hadamard | **固定**（不学习稠密矩阵） |
| $$R_4$$ | MLP 中间层进入 `down_proj` 前的在线 Hadamard | **固定**（不学习稠密矩阵） |

请特别留意 $$R_2^{(\ell)}$$ 的共享粒度：它是**每层一套、层内所有头共享**，而不是每个注意力头各自独立学一套。在固定版 `optimize_rotation.py` 中，脚本会先冻结全部基础模型权重，再注册全局 `model.R1` 和每层 Attention 的 `R2` 交给优化器更新。[SpinQuant v4，§3.1–3.2](https://arxiv.org/html/2405.16406v4#S3.SS1)、[固定版 optimize_rotation.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py)

把 $$R_3,R_4$$ 维持为固定 Hadamard 的考量非常务实：它们留在推理在线路径上，必须依靠快速 $$O(d\log d)$$ 蝶形算法控制延迟，一旦换成任意学出来的稠密矩阵，在线开销就会飙升；而 $$R_1,R_2^{(\ell)}$$ 最终都会离线融进权重，推理阶段零额外矩阵乘，因此可以放心地在大得多的正交矩阵空间里搜索最优坐标系。

整个旋转学习可以写成带正交约束的校准集优化问题：

$$
\min_{R_1^TR_1=I,\;(R_2^{(\ell)})^TR_2^{(\ell)}=I}
\mathcal L_{\mathcal Q}\!\left(W_{\mathrm{fixed}},R_1,
\{R_2^{(\ell)}\};\mathcal D_{\mathrm{cal}}\right).
$$

其中 $$W_{\mathrm{fixed}}$$ 是冻结的原模型权重，$$\mathcal D_{\mathrm{cal}}$$ 是小规模校准集，$$\mathcal L_{\mathcal Q}$$ 是插入伪量化算子后的任务损失。尽管基础权重保持冻结，这个学习过程依然要跑完整网络的前向、反向和梯度更新，因此比 QuaRot 的纯随机旋转多出一笔校准优化时间。反向传播时，量化器里的离散舍入操作导数处处为零，源码中的 `STEQuantize` 与 `AsymSTEQuantize` 借助直通估计器（STE）直接把输出梯度透传给输入，并对 scale/zero 返回 `None`——这是一种工程代理梯度，而非阶梯函数的精确微商。[固定版 quant_utils.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py)

实际配置中，旋转学习阶段开启哪些量化器，也要与最终选用的权重量化方案配套。例如论文 §4.3.2 的 SpinQuant + GPTQ 流程中，优化旋转时先不启用权重量化，只针对激活（及对应实验设定的 KV）量化损失来训练旋转矩阵，待旋转确定并融合后，再由 GPTQ 接手完成权重量化。落地方案需将旋转学习时的量化开关与后端实际部署配置保持一致。[SpinQuant v4，§4.3.2](https://arxiv.org/html/2405.16406v4#S4.SS3.SSS2)

## 7. Cayley 变换为什么能约束正交性

最后一个关键数学工具：怎么用梯度下降去更新一个正交矩阵 $$R$$？

所有满足 $$R^TR=I$$ 的正交矩阵在高维空间里构成一个弯曲的曲面（正交群流形）。如果像普通神经网络参数那样直接走一步欧氏梯度下降 $$R\leftarrow R-\eta G$$，新矩阵会沿着切线直接偏离曲面，不再满足 $$R^TR=I$$，整个网络的等价抵消基础也就垮了。

**Cayley 变换**给出了一个非常漂亮的流形保正交更新法：任取一个反对称矩阵 $$A$$（满足 $$A^T=-A$$，直觉上它正好张成正交矩阵曲面在单位阵处的切空间），构造变换矩阵：

$$
C(t)=(I-tA)^{-1}(I+tA),\qquad R_{\mathrm{new}}=C(t)R.
$$

为什么 $$C(t)$$ 必然正交？因为反对称性带来 $$(I+tA)^T=I-tA$$，且 $$(I-tA)$$ 与 $$(I+tA)$$ 都是 $$A$$ 的多项式、彼此可交换，于是：

$$
C(t)^TC(t)=(I-tA)(I+tA)^{-1}(I-tA)^{-1}(I+tA)=I.
$$

既然 $$C(t)$$ 严格正交，只要旧的 $$R$$ 正交，乘出来的 $$R_{\mathrm{new}}$$ 就必然还稳稳留在正交曲面上！这里我们先剥离梯度与动量如何构造 $$A$$ 的细节，聚焦于保正交的核心代数结构。

以二维旋转生成元 $$A=\begin{bmatrix}0&-1\\1&0\end{bmatrix}$$、步长 $$t=0.1$$ 为例，可直接写出闭式解：

$$
C(t)=\frac1{1+t^2}
\begin{bmatrix}1-t^2&-2t\\2t&1-t^2\end{bmatrix}
\approx\begin{bmatrix}
0.980198&-0.198020\\
0.198020&0.980198
\end{bmatrix}.
$$

下面的纯标准库代码验证这个二维 Cayley 矩阵在连续复合 100 次后依然高度正交，并对比普通加性更新 $$I+tA$$ 立刻产生的 $$O(t^2)$$ 正交偏离（这里演示的是保正交原理，不模拟完整模型的梯度计算）。

<!-- example: rotation-cayley-orthogonality-principle -->
```python
from math import isclose, isfinite

def check_matrix(matrix):
    if (not matrix or not matrix[0]
            or any(len(row) != len(matrix[0]) for row in matrix)
            or not all(isfinite(v) for row in matrix for v in row)):
        raise ValueError("finite nonempty rectangular matrix required")

def transpose(a):
    check_matrix(a)
    return [list(col) for col in zip(*a)]

def mm(a, b):
    check_matrix(a)
    check_matrix(b)
    if len(a[0]) != len(b):
        raise ValueError("matrix dimensions differ")
    result = [[sum(a[i][k] * b[k][j] for k in range(len(b)))
               for j in range(len(b[0]))] for i in range(len(a))]
    check_matrix(result)
    return result

def gram_error(matrix):
    gram = mm(transpose(matrix), matrix)
    return max(abs(gram[i][j] - float(i == j))
               for i in range(len(gram)) for j in range(len(gram)))

t = 0.1
denominator = 1 + t * t
cayley = [[(1 - t * t) / denominator, -2 * t / denominator],
          [2 * t / denominator, (1 - t * t) / denominator]]
additive = [[1.0, -t], [t, 1.0]]  # I + tA, not a Cayley transform
assert gram_error(cayley) < 1e-12
assert isclose(gram_error(additive), t * t, abs_tol=1e-12)
composed = [[1.0, 0.0], [0.0, 1.0]]
for _ in range(100):
    composed = mm(cayley, composed)
assert gram_error(composed) < 1e-11
print("Cayley matrix:", cayley)
print("Gram error, Cayley / additive:", gram_error(cayley), gram_error(additive))
print("Gram error after 100 compositions:", gram_error(composed))
```

落到大规模矩阵的实际优化时，精确求逆 $$(I-tA)^{-1}$$ 的计算开销太大。因此固定版 SpinQuant 优化器（Cayley SGDG）结合负梯度与动量构造更新方向后，在 `Cayley_loop` 中只做 5 次轻量固定点迭代来近似求逆，并辅以行归一化、步长截断和随机触发的 QR 修正来控制漂移。这意味着工程实现中矩阵的正交性在浮点下存在细微近似——导出前直接检查正交残差 $$\lVert R^TR-I\rVert$$ 以及关闭量化时的全网输出偏差，才能真正确认融合后的网络没有引入系统性偏移。[SpinQuant v4，§3.2](https://arxiv.org/html/2405.16406v4#S3.SS2)、[固定版 optimizer.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py)

## 8. 换坐标系与高效执行需要分别成立

验收一套旋转量化方案，需要把“数学等价”“量化精度”和“硬件速度”三条判断链拆开来看：
- **浮点等价性**：先关闭所有量化开关，确认权重融合、RMSNorm、残差流和在线 Hadamard 变换完全闭合，模型输出与原浮点模型在数值容差内一致；
- **量化质量**：再打开量化器，检验新坐标系下的离散网格是否在目标模型和下游任务上真正保住了精度（浮点等价不自动推出量化更优，反过来，个别指标偶然变好也不能掩盖图改写 bug）；
- **实际执行性能**：离线融合进权重的 $$R_1,R_2$$ 零在线矩阵乘开销，但残留在网络内部的在线 Hadamard（$$R_3,R_4$$）、类型转换和动态量化依然消耗算力与带宽，能否跑出净加速取决于核函数融合度与张量布局。阅读论文性能数据时也需留意测试口径：例如 QuaRot §5.2 的 GPU 延迟剖析基于 RTX 3090 上单个 Transformer block 的微基准（microbenchmark），实际端到端吞吐需在目标硬件和完整模型上重新实测。[QuaRot v2，§5.2](https://arxiv.org/html/2404.00456v2#S5.SS2)

把它和上一篇的 [KIVI]({% post_url 2026-07-05-kivi-kv-cache-axes %}) 放在一起对照也很有启发：KIVI 不改动数据坐标系，而是顺着现有异常值方向挑选更合适的分组轴与流式缓存策略；QuaRot 与 SpinQuant 则直接旋转数据坐标系，让异常值在进入量化器之前就被摊平。若打算把两者结合使用，必须重新观察旋转后的 KV 分布并适配分组布局与核函数路径，而不能想当然地把两者的收益简单相乘。

回顾全文，QuaRot 演示了如何把一个局部的 $$RR^T=I$$ 恒等式严谨推演成覆盖整座 Transformer 的坐标变换，SpinQuant 则通过流形上的 Cayley 优化把“选坐标系”变成数据驱动的学习问题。旋转无法让量化误差凭空消失，但只要配对严格、离线与在线分工得当，就能在不改动原模型数学语义的前提下，为低比特量化争取到宽敞得多的表示空间。

## 参考资料

- [QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs，arXiv v2](https://arxiv.org/html/2404.00456v2)：正交表示、网络改写与两阶段量化；首发为 2024-03-30，本文引用修订日期为 2024-10-29。
- [SpinQuant: LLM Quantization with Learned Rotations，arXiv v4](https://arxiv.org/html/2405.16406v4)：旋转学习、Cayley 优化与 GPTQ 配置；首发为 2024-05-26，本文引用修订日期为 2025-02-20。引用后续修订不意味着其中所有实验和实现细节都已包含在 2024 初版。
- [QuaRot 固定版 rotation_utils.py](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)、[model_utils.py](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/model_utils.py)、[main.py](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/main.py)：融合、norm、在线 wrapper 与量化配置的固定实现。
- [SpinQuant 固定版 optimize_rotation.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py)、[rotation_utils.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py)、[quant_linear.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/quant_linear.py)：可学习对象与旋转权重的使用方式。
- [SpinQuant 固定版 optimizer.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py)、[quant_utils.py](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py)：迭代更新与 STE 代理反向。本文标准库例子只验证各自的数学关系，不代表上述 Torch 实现、模型训练或 GPU kernel 的复现。
