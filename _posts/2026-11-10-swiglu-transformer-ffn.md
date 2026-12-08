---
layout: post
title: "SwiGLU：三次投影的门控结构与反向传播"
subtitle: "从逐 token 的通道变换推导 SwiGLU 前后向，区分参数预算、逐元素融合与 Tensor Parallel 配对"
date: 2026-11-10
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 30
technology_year: 2020
mathjax: true
tags: [GPU优化, 机器学习]
---

在 Transformer 架构里，Attention 负责在不同 token 位置之间交换上下文信息，而 **FFN**（Feed-Forward Network，前馈神经网络）则专注对每个 token 自身的特征通道做非线性变换。所有位置共享同一组 FFN 权重，计算本身不会混合不同 token（当然，送入 FFN 的向量已经汇聚了前面 Attention 带来的上下文）。

现代大语言模型普遍用 **SwiGLU** 取代了传统的两层 FFN。它最核心的变化在于引入了“双路门控乘法”：不再只做一次上投影后过激活函数，而是把输入同时投影出两路中间表示——其中一路经过 **SiLU** 激活后作为门控去逐元素调制另一路，最后再投影回模型隐藏宽度。多出来的这第三份权重不仅引入了更强的乘法交互，也一并改写了参数预算、反向传播的显存依赖、算子融合边界，以及多卡并行时的切分规则。

把这条数据流从公式推到底层，就能彻底看懂三个高频工程问题：一个叫 `fused_swiglu` 的算子究竟融合了哪几步？为什么 LLaMA 等模型的 FFN 中间宽度总是接近模型宽度的 $$8/3$$？以及做张量并行时，gate 和 up 两路权重为什么必须按通道严格成对切分？

## 从两层 FFN 到两路投影相乘

把当前批次参与计算的 token 展平成二维矩阵 $$X\in\mathbb R^{N\times d}$$，其中 $$N$$ 是 token 总行数，$$d$$ 是模型隐藏宽度（hidden size）。先看传统的无 bias 两层 FFN：

$$
Y=\phi(XW_1)W_2,
\qquad
W_1\in\mathbb R^{d\times h_0},\quad
W_2\in\mathbb R^{h_0\times d}
$$

第一层把通道数从 $$d$$ 扩展到 $$h_0$$，经过逐元素激活 $$\phi$$（如 ReLU 或 GELU），再由第二层压回 $$d$$。

SwiGLU 则使用三份权重矩阵——**gate 投影** $$W_g$$、**up 投影** $$W_u$$ 和 **down 投影** $$W_d$$：

$$
A=XW_g,\qquad B=XW_u,
\qquad
W_g,W_u\in\mathbb R^{d\times h}
$$

$$
S=\operatorname{SiLU}(A),\qquad
U=S\odot B,\qquad
Y=UW_d,
\qquad W_d\in\mathbb R^{h\times d}
$$

整个前向通路与张量形状一目了然：

```text
                ┌── W_g (d×h) ──► A (N×h) ──► SiLU ──► S (N×h) ──┐
X (N×d) ────────┤                                                ├──► ⊙ ──► U (N×h) ──► W_d (h×d) ──► Y (N×d)
                └── W_u (d×h) ───────────────────────► B (N×h) ──┘
```

式中 $$\odot$$ 表示逐元素乘法（Hadamard 积），$$A, B, S, U$$ 形状均为 $$N\times h$$：同一 token、同一中间通道的 $$S_{ij}$$ 与 $$B_{ij}$$ 两两相乘，再由 $$W_d$$ 线性汇总回输出宽度 $$d$$。这里的 gate、up、down 只是对三路矩阵角色的命名，并不假设单个通道对应特定的人类可解释语义。

这一结构源自 [GLU Variants §2](https://arxiv.org/html/2002.05202v1#S2)。本文沿用最常见的 $$\beta=1$$ 形式，即 **SiLU**（Sigmoid Linear Unit，也称 Swish-1）：

$$
\sigma(a)=\frac1{1+e^{-a}},
\qquad
s(a)=\operatorname{SiLU}(a)=a\sigma(a)
$$

读代码时注意一个常见维度习惯：PyTorch 的 `nn.Linear(in_features, out_features)` 计算的是 $$x W_{\mathrm{stored}}^T$$，因此实际存储形状与本文右乘记号 $$XW$$ 互为转置——gate/up 权重存成 $$[h, d]$$，down 权重存成 $$[d, h]$$。阅读 [Transformers v4.46.3 的 `LlamaMLP`](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llama/modeling_llama.py) 时，把 `linear(x)` 对应回 $$XW$$ 即可避免方向错位。

## 门控不是概率，也不是把 GELU 换成 SiLU

听到“门控（gate）”这个词，初学者容易把它想成取值在 $$[0, 1]$$ 之间的开关概率。其实不然：Sigmoid 确实落在 $$(0, 1)$$，但真正乘到 $$B$$ 上的是 $$s(A)=A\sigma(A)$$——当 $$A<0$$ 时它可以取负值（改变 $$B$$ 的符号），当 $$A$$ 较大时它可以远大于 1（放大 $$B$$ 的幅值）。看三个具体数值：

$$
s(1)\approx0.731059,\qquad
s(-1)\approx-0.268941,\qquad
s(2)\approx1.761594
$$

因此 SwiGLU 的门控既不是概率或二值开关，也不带 softmax 归一化；它与混合专家架构里挑选少数专家的 **MoE router** 更是两回事——稠密 SwiGLU FFN 依然会完整计算全部 $$h$$ 个中间通道，并不会因为名字带 gate 就自动变成稀疏计算。

另一个高频误解是把 SwiGLU 简称为“把 FFN 里的 GELU 换成 SiLU”。只换激活函数得到的 $$\operatorname{SiLU}(XW_1)W_2$$ 依然只有两份矩阵，少了独立的 $$XW_u$$ 分支，表达能力完全不同。另外，由于门控乘法和 SiLU 夹在投影之间，三份权重绝不能在推理前预先合并成一张 $$d\times d$$ 矩阵——即便把 sigmoid 去掉，$$(XW_g)\odot(XW_u)$$ 已经是关于 $$X$$ 的二次项，不再是线性变换。

## 中间宽度为什么常接近模型宽度的三分之八

传统 Transformer 的 FFN 习惯把中间宽度设为 $$h_0=4d$$，为什么换成 SwiGLU 后，主流模型常常把 $$h$$ 缩到约 $$8d/3$$？答案很简单：**为了在“两矩阵”和“三矩阵”之间拉平参数量与主导计算量预算**。

忽略 bias，传统 FFN 共有两份权重，参数总量为：

$$
P_{\mathrm{FFN}}=2dh_0=8d^2
$$

SwiGLU 共有三份权重，参数总量为 $$P_{\mathrm{SwiGLU}}=3dh$$。令二者相等：

$$
3dh=2dh_0
\quad\Longrightarrow\quad
h=\frac23h_0=\frac83d
$$

这只是等参数对比导出的常见经验尺度（[原论文 §2](https://arxiv.org/html/2002.05202v1#S2) 与 [LLaMA §2.2](https://arxiv.org/html/2302.13971v1#S2.SS2) 均沿此思路缩减了中间宽度），而非 SwiGLU 结构本身的硬性要求；具体模型完全可以根据容量和算力目标自由选取 $$h$$。

落地到硬件时，还会把理论值向上对齐到 Tensor Core 友好的倍数（常见 128 或 256）。以 $$d=4096$$ 为例，$$\frac{8}{3}\times 4096 \approx 10922.6667$$，向上对齐到 256 的倍数即得 $$h=11008$$（这恰好也是 [LlamaConfig 的默认中间宽度](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llama/configuration_llama.py)，不过它是人工配置好的超参，并非配置类自动套公式算出）：

| 无 bias 结构 | 中间宽度 | 参数元素数 | BF16 权重 |
| --- | ---: | ---: | ---: |
| 普通 FFN（$$h_0=4d$$） | 16,384 | 134,217,728 | 256 MiB |
| SwiGLU（向上对齐 256） | 11,008 | 135,266,304 | 258 MiB |

对齐后参数比传统 FFN 略多出 **0.78125%**，因此核算预算时要区分理想实数比与对齐后的实际整数形状。

从计算量看，按一次乘加 2 FLOP 计，普通 FFN 前向主导矩阵乘为 $$4Ndh_0$$，SwiGLU 为 $$6Ndh$$。代入 $$h=\frac{2}{3}h_0$$，二者的主导 GEMM 运算量恰好持平。但相同的主导 FLOP 不自动等于相同的实测延迟——多出的一路 sigmoid、逐元素乘法、中间张量读写、kernel 启动次数与不同矩阵长宽比效率，都会左右最终耗时（分析框架见 [Roofline 模型]({% post_url 2026-09-09-roofline-gpu-performance-model %})）。

## 沿乘积法则推导完整反向

理解 SwiGLU 训练时到底要存哪些中间激活，最稳妥的方法是把反向传播逐项推一遍。设从下游传回的梯度为 $$G=\partial\mathcal L/\partial Y\in\mathbb R^{N\times d}$$。

第一步穿过 down projection（$$Y=UW_d$$）：

$$
D=\frac{\partial\mathcal L}{\partial U}=GW_d^T,
\qquad
\frac{\partial\mathcal L}{\partial W_d}=U^TG
$$

第二步穿过门控乘法（$$U=s(A)\odot B$$）。先对 $$s(a)=a\sigma(a)$$ 求导（利用 $$\sigma'(a)=\sigma(a)(1-\sigma(a))$$）：

$$
s'(a)=\sigma(a)+a\sigma(a)(1-\sigma(a))
$$

再按乘积法则拆给两条分支：

$$
\nabla_A\mathcal L=D\odot B\odot s'(A),
\qquad
\nabla_B\mathcal L=D\odot s(A)
$$

这两条式子非常关键：**gate 分支的梯度依赖 up 分支的值 $$B$$，而 up 分支的梯度依赖 gate 分支的激活 $$s(A)$$**。两条通路在反向阶段深度交叉耦合，绝不是算完前向乘积就能随手扔掉或互换的独立支路。

第三步穿过两条上投影（$$A=XW_g$$ 与 $$B=XW_u$$），汇总回输入梯度与两份权重梯度：

$$
\nabla_{W_g}\mathcal L=X^T\nabla_A\mathcal L,
\qquad
\nabla_{W_u}\mathcal L=X^T\nabla_B\mathcal L
$$

$$
\nabla_X\mathcal L
=(\nabla_A\mathcal L)W_g^T
+(\nabla_B\mathcal L)W_u^T
$$

（注意这里算的是裸 FFN 分支：如果完整模块带残差连接 $$X+\operatorname{FFN}(X)$$，总输入梯度还需额外加上跳连的 $$G$$；若前方还有 RMSNorm，则继续穿过归一化层反传。）

看一个能打破直觉的**零点例子**：令 $$A=0, B=3, D=1$$。虽然此时 $$s(0)=0$$ 导致门控输出 $$U=0$$，但因为 $$s'(0)=\sigma(0)=1/2$$，代入上式会发现 $$\nabla_A\mathcal L=1\times 3\times 0.5=1.5$$，而 $$\nabla_B\mathcal L=0$$。**输出为零并不意味着输入梯度全为零**——如果反向只存了 $$U$$ 而没存（或不重算）$$A, B$$，根本无法从 $$U=0$$ 反推出 gate 的梯度到底是 1.5 还是别的值！

再顺手盘一下反向计算量：三份权重与输入都要梯度时，反向包含 6 次主要 GEMM，约 $$12Ndh$$ FLOP；前后向合计 $$18Ndh$$（省略逐元素操作）。冻结部分权重可以省掉对应的权重梯度 GEMM，但只要上游还需要输入梯度 $$\nabla_X\mathcal L$$，相应的反向传播路径仍须保留。

## 把公式放进一个小矩阵例子

用一个手算友好的二维小矩阵把前向与反向数值钉实：

$$
X=\begin{bmatrix}1&-1\end{bmatrix},\quad
W_g=W_d=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
W_u=\begin{bmatrix}2&1\\1&-1\end{bmatrix}
$$

容易算出 $$A=(1,-1)$$、$$B=(1,2)$$，进而得到前向输出：

$$
Y\approx(0.731058579,-0.537882843)
$$

若标量损失取 $$\mathcal L=Y_0+2Y_1$$，上游梯度 $$G=(1,2)$$，代入反向公式可得输入梯度：

$$
\nabla_X\mathcal L
\approx(1.851904826,1.558259374)
$$

下面用纯 Python 标准库实现完整的前向与全部一阶梯度（沿用本文行向量记号，面向有限、数值适中的教学输入，不模拟低精度饱和；调用 `swiglu_backward` 需传入同一次前向的输入、权重与保存状态）：

<!-- example: swiglu-reference -->
```python
import math


def shape(a):
    if not a or not a[0] or any(len(row) != len(a[0]) for row in a):
        raise ValueError("nonempty rectangular matrix required")
    return len(a), len(a[0])


def transpose(a):
    return [list(column) for column in zip(*a)]


def mm(a, b):
    n, inner = shape(a)
    rows, cols = shape(b)
    if inner != rows:
        raise ValueError("matmul shape mismatch")
    return [[math.fsum(a[i][k] * b[k][j] for k in range(inner))
             for j in range(cols)] for i in range(n)]


def sigmoid(a):
    if a >= 0:
        return 1.0 / (1.0 + math.exp(-a))
    e = math.exp(a)
    return e / (1.0 + e)


def silu(a):
    return a * sigmoid(a)


def silu_prime(a):
    p = sigmoid(a)
    return silu(a) * (1.0 - p) + p


def swiglu_forward(x, wg, wu, wd):
    n, d = shape(x)
    gate_in, h = shape(wg)
    if gate_in != d or shape(wu) != (d, h) or shape(wd) != (h, d):
        raise ValueError("FFN shape mismatch")
    a, b = mm(x, wg), mm(x, wu)
    u = [[silu(a[i][j]) * b[i][j] for j in range(h)] for i in range(n)]
    return mm(u, wd), (a, b, u)


def swiglu_backward(x, wg, wu, wd, saved, grad_y):
    n, d = shape(x)
    if shape(grad_y) != (n, d):
        raise ValueError("upstream shape mismatch")
    a, b, u = saved
    h = len(a[0])
    grad_u = mm(grad_y, transpose(wd))
    grad_a = [[grad_u[i][j] * b[i][j] * silu_prime(a[i][j])
               for j in range(h)] for i in range(n)]
    grad_b = [[grad_u[i][j] * silu(a[i][j])
               for j in range(h)] for i in range(n)]
    dx_a = mm(grad_a, transpose(wg))
    dx_b = mm(grad_b, transpose(wu))
    dx = [[dx_a[i][j] + dx_b[i][j] for j in range(d)] for i in range(n)]
    return (dx, mm(transpose(x), grad_a), mm(transpose(x), grad_b),
            mm(transpose(u), grad_y))
```

<!-- example: swiglu-small-example -->
```python
x = [[1.0, -1.0]]
wg = [[1.0, 0.0], [0.0, 1.0]]
wu = [[2.0, 1.0], [1.0, -1.0]]
wd = [[1.0, 0.0], [0.0, 1.0]]
g = [[1.0, 2.0]]
y, saved = swiglu_forward(x, wg, wu, wd)
dx, dwg, dwu, dwd = swiglu_backward(x, wg, wu, wd, saved, g)
assert math.isclose(y[0][1], -0.5378828427399902)
assert math.isclose(dx[0][0], 1.8519048263915063)
assert math.isclose(silu_prime(0.0) * 3.0, 1.5)
print(y, dx, dwg, dwu, dwd)
```

校验手推反向时，可以令标量损失 $$\mathcal L=\sum_{ij}G_{ij}Y_{ij}$$，逐个元素对 $$X, W_g, W_u, W_d$$ 做中心有限差分对拍。记得多测非方形矩阵——只测单位矩阵或方阵时，写错的转置方向往往会被对称形状凑巧掩盖。

在仓库根目录运行 `node scripts/reviews/swiglu-examples.mjs`，会自动提取并运行以上两段代码，利用独立标量循环与全元素中心差分核对前向、反向梯度，同时检验合并投影、通道分片、通道一致置换和错配反例（该脚本检验纯 CPU 标准库算例，不涉及 GPU 性能或低精度内核实测）。

## Fused SwiGLU 究竟融合了哪一段

工程库里名字都叫 `fused_swiglu`，实际融合的边界却可能有三种不同层级，使用前务必看清源码究竟合并了哪几步：

**层级一：逐元素门控融合（只融 `SiLU(A) * B`）。** 单个 kernel 读入 $$A, B$$，在寄存器里以高精度算完 `SiLU(A)` 直接乘上 $$B$$ 写出 $$U$$，省掉把中间激活 $$S$$ 写回再读出的整轮 HBM 流量。[Liger Kernel v0.5.2 的 SwiGLU 算子](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/ops/swiglu.py)就属于这一类（前向在 FP32 中计算 sigmoid 相关项，再按输出 dtype 写回）。注意这类融合会改变低精度舍入位置——“把 $$S$$ 舍回 BF16 再乘 $$B$$”与“高精度乘完再舍回 BF16”在末位上可能差 1 ULP，属正常舍入位置差异而非公式错误。

**层级二：合并 gate/up 权重矩阵（宽 GEMM）。** 把两份上投影权重沿输出通道维拼成一张 $$d\times 2h$$ 矩阵，用一次更宽的 GEMM 同步算出 $$A$$ 和 $$B$$，再按约定切开：

$$
[A\ B]=X[W_g\ W_u]
$$

这减少了矩阵乘发射次数并提升输入 $$X$$ 的片上复用，但总权重大小和乘加量并未减少。[Liger v0.5.2 的 MLP 封装](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/transformers/swiglu.py)里同时提供了独立三份 Linear 与合并 gate/up 两种组织方式。

**层级三：跨投影的大区域融合。** 进一步把上投影、门控甚至 down projection 揉进更少的 kernel 中（或融入矩阵乘 epilogue）。能融多深取决于片上寄存器/shared memory 容量、tile 大小和下游消费关系——光看函数名带 `fused`，并不能默认整个 FFN 已经变成单 kernel。

替换模型模块时还要核对接口契约。例如 Liger v0.5.2 的 `LigerSwiGLUMLP` 写死了 `bias=False`，而同版本 Hugging Face `LlamaMLP` 可通过 `config.mlp_bias` 启用 bias；带 bias 的模型不能直接无缝替换。此外，输入是否需要 **contiguous copy**（把非连续张量重新拷贝成连续内存的开销）、支持哪些 dtype 和中间宽度，都会直接影响实际走到的后端路径。

## 省去一个激活结果，不等于省去所有反向状态

回头对照前文的反向公式，看看训练时到底哪些大张量躲不开：

- 算 $$\nabla_{W_g}, \nabla_{W_u}$$ 需要保存输入 $$X$$；
- 算 $$\nabla_A, \nabla_B$$ 需要 $$A$$ 和 $$B$$；
- 算 $$\nabla_{W_d}$$ 需要门控输出 $$U$$。

最常见的折中策略是**保存 $$X, A, B, U$$，但省掉 $$S$$**——反向时直接从 $$A$$ 重新计算 sigmoid 与 SiLU 即可。

按 $$N=8192, d=4096, h=11008$$ 的 BF16 训练批次算一笔账：每张 $$N\times h$$ 张量占 **172 MiB**，$$A+B+U$$ 三张合计 **516 MiB**，加上 $$X$$（$$N\times d$$）占 **64 MiB**。不单独存 $$S$$ 可以省下 172 MiB 规模的中间激活，不过端到端峰值显存究竟下降多少，仍取决于缓冲区复用、其他保留状态与 workspace。

为了进一步压低峰值，Liger v0.5.2 的自定义 `backward` 会在用 $$A$$ 重建 sigmoid/SiLU 并算完两路梯度后，**直接原地把保存的 $$A, B$$ 显存覆写为 $$\nabla_A, \nabla_B$$**。这一技巧以“$$A, B$$ 再无其他消费者”为前提，仅适用于常规一阶单次 backward，不能随意搬进多分支 autograd 图，也不支持重复 backward 或高阶求导。

那能不能更激进一点，连 $$A, B$$ 都不保存？可以，但代价天差地别：反向重算 `sigmoid(A)` 只是 $$O(Nh)$$ 的廉价逐元素计算，而重算 $$A=XW_g, B=XW_u$$ 则要重做两次大矩阵乘，凭空增加约 $$4Ndh$$ 的主导 GEMM 计算量。要不要省这 344 MiB 激活，应该放进整层的[激活 Checkpointing]({% post_url 2026-09-09-activation-checkpointing-rematerialization %})方案里统筹权衡重计算比例，而不是只盯着少存了几张张量。

## Tensor Parallel 必须让两路门控共享通道身份

把 SwiGLU 放到多卡 **Tensor Parallel**（张量并行，按通道切分权重矩阵到多张 GPU）下运行时，最核心的约束只有一条：**同一编号的中间通道，它的 gate、up、down 参数必须落在同一张卡上**。

沿中间宽度 $$h$$ 切分给多个 rank 时，第 $$r$$ 张卡同时持有 $$W_g$$ 与 $$W_u$$ 的同一批列切片 $$W_{g,r}, W_{u,r}$$，以及 $$W_d$$ 对应的同一批行切片 $$W_{d,r}$$。于是每张卡在本地独立完成自己的门控乘法并算出完整输出形状的部分和，最后跨卡求和归约（All-Reduce）：

$$
Y=\sum_r
\left[s(XW_{g,r})\odot(XW_{u,r})\right]W_{d,r}
$$

反向输入梯度同样在各卡算出部分和再跨卡汇总（完整分布式通信分析见 [Megatron Tensor Parallel]({% post_url 2026-08-08-megatron-tensor-parallel-transformer %})）。

之所以容易在这里踩坑，是因为 gate 和 up 形状完全一样，错配之后程序照常跑通不报错！如果只打乱其中一路的通道顺序，乘法依然合法，算出的却是 $$s(A_j)B_{\pi(j)}$$，直接变成另一个错误网络（反之，若把 gate 列、up 列和 down 行按同一排列同步重排，则只是内部隐通道重编号，函数完全不变）。

合并了 `[W_g, W_u]` 权重之后，这个陷阱更加隐蔽。假设单卡权重按 `[全部 gate 列 | 全部 up 列]` 拼接成宽度 $$2h$$，做 2 卡切分时如果机械地把 $$2h$$ 从正中间一刀切两半，就会立刻酿成大错：

```text
权重拼接布局：[ g_0, g_1, ..., g_{h-1}  |  u_0, u_1, ..., u_{h-1} ]

✗ 错误切法（对 2h 直接对半切）：
  Rank 0 拿到：[ g_0 .. g_{h-1} ]   ← 全是 gate，没有配对的 up！
  Rank 1 拿到：[ u_0 .. u_{h-1} ]   ← 全是 up，没有配对的 gate！

✓ 正确切法（分别切两段，再各卡配对）：
  Rank 0 拿到：[ g_0 .. g_{h/2-1}   | u_0 .. u_{h/2-1}   ] + W_d 前半行
  Rank 1 拿到：[ g_{h/2} .. g_{h-1} | u_{h/2} .. u_{h-1} ] + W_d 后半行
```

可见，并行切分器必须显式理解拼接权重内部的投影角色——shape 能被卡数整除，绝不代表语义切对了。顺带一提，若模型启用了 down bias，bias 只能在 All-Reduce 之后加一次（或只放在一个 rank 上），绝不能在每张卡的部分和上重复加一遍再求和。

## 架构变化与等价执行优化要分开验证

讨论 SwiGLU 收益时，务必把两类性质完全不同的改动拆开评估：

- **架构替换（两矩阵 FFN → SwiGLU）**：这改变了网络结构与函数族，并非无损加速技巧。原始 GLU Variants 在 T5 上的受控实验说明了该架构在从头训练配方下的质量优势，但并不能直接推论任意已有 checkpoint 换结构都能无条件变好。
- **等价执行优化（同为 SwiGLU 的工程提速）**：合并 gate/up 投影、逐元素融合 `SiLU * up`、以及张量并行通道切分，都在实数意义下严格保持同一个函数。验证这类改动时，应固定权重与输入，先用负值、零点、非方形矩阵、非对齐尾部通道以及“故意打乱一路通道”的反例核对输出和全部四份梯度，再进入目标低精度 dtype、底层内核后端与多卡环境联调。

做性能评测时，别只盯着孤立的逐元素 `SiLU * up` kernel 耗时，应把三次投影与门控放回同一条端到端时间线里一起量：少写一次中间激活固然有益，但更宽 GEMM 的形状效率、潜在的 contiguous copy、反向重算以及梯度累加方式，都会影响真实收益。完整记录模型宽度、token 行数、精度、激活保存策略与计时边界，比笼统报告一句“开启了 fused SwiGLU”更有说服力。

SwiGLU 的一切特性都长在同一条骨架上：两路投影在相同中间通道汇合，一路经 SiLU 调制另一路，再由 down projection 压回模型宽度。$$8/3$$ 的宽度预算、反向必须留存或重算的耦合激活、以及张量并行里雷打不动的成对切分，全都由这条骨架自然推出。沿着它把前向与反向逐项算明白，哪些改动严守模型等价、哪些改动已经重写了计算语义，自然一目了然。

## 参考资料

- [GLU Variants Improve Transformer](https://arxiv.org/html/2002.05202v1)
- [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/html/2302.13971v1)
- [Transformers v4.46.3 LlamaMLP](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llama/modeling_llama.py)
- [Transformers v4.46.3 LlamaConfig](https://github.com/huggingface/transformers/blob/v4.46.3/src/transformers/models/llama/configuration_llama.py)
- [Liger v0.5.2 SwiGLU Kernel](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/ops/swiglu.py)
- [Liger v0.5.2 SwiGLU MLP Wrappers](https://github.com/linkedin/Liger-Kernel/blob/v0.5.2/src/liger_kernel/transformers/swiglu.py)
