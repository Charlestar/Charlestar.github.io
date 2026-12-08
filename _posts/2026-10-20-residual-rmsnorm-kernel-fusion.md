---
layout: post
title: "Residual + RMSNorm：一次融合里的数值契约与数据流"
subtitle: "从两个必须保留的输出理解残差归一化，再沿 FP32 中间值、行归约与共享内存分析融合到底省了什么"
date: 2026-10-20
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 18
technology_year: 2019
mathjax: true
tags: [GPU优化, FlashInfer, LLM推理]
---

“把 residual add（残差相加）和 RMSNorm 融合成一个 kernel，就能少读写一次中间张量。”这句话指出了优化方向，却跳过实现里最关键的两个问题：

1. **哪份中间结果可以省掉，哪份残差必须留下来传给后面的网络？**
2. **当输入是 FP16/BF16 时，相加后的和应该先舍入回低精度，还是保留 FP32 直接参加归一化？**

第一个问题决定**数据流与访存下限**，第二个问题决定**数值语义契约**。只盯着“两个 kernel 合并成了一个”，并不能确认融合前后算的还是同一个函数。

在大语言模型常见的 **Pre-Norm** 架构（如 LLaMA，归一化位于每个子层输入之前）中，上一个子层（Attention 或 FFN）的输出 $$X$$ 先与主干残差 $$R$$ 相加更新残差流，紧接着就会送入下一个子层前的 RMSNorm。下文就围绕这一局部算子展开剖析：RMSNorm 算法源自 [2019 年原论文](https://arxiv.org/abs/1910.07467)，具体融合实现则锚定 FlashInfer v0.7.2 的固定提交 `d84335d8`。

## 相加之后，为什么有两个输出

设子层输出 $$X$$ 与主干残差 $$R$$ 的形状均为 $$M\times D$$（$$M$$ 为 token 行数，$$D$$ 为隐藏维宽度），可学习的逐通道缩放参数（增益）$$\gamma$$ 的形状为 $$D$$，在所有行之间共享。

暂不考虑浮点舍入时，这段局部计算包含两条分叉输出：

$$
Z=X+R,
\qquad
R_{\mathrm{new}}=Z,
\qquad
Y=\operatorname{RMSNorm}(Z;\gamma,\epsilon)
$$

用数据流画出来非常清楚：

```text
X ----+
      +--> Z = X + R --+--> R_new  保留在残差路径
R ----+                |
                       +--> RMSNorm --> Y  送给下一算子
```

可见它必须产出**两个用途不同的张量**：$$R_{\mathrm{new}}$$ 会沿跳跃连接（skip connection）继续向后传递，$$Y$$ 则是下一个子层的归一化输入。算子融合只能在保留原有网络语义的前提下搬动中间数据——不能为了少写显存把 $$R_{\mathrm{new}}$$ 删掉，也不能拿归一化后的 $$Y$$ 顶替未归一化的主干残差（这同样只是实现既定的网络片段，而非改变 Pre-Norm 或 Post-Norm 的模型结构）。

落实到工程接口上，FlashInfer 的 `fused_add_rmsnorm(input, residual, weight, eps)` 采用了**原地（in-place）覆写**设计：`residual` 会被原地更新为 $$R_{\mathrm{new}}$$，`input` 会被原地覆写为 $$Y$$，函数本身返回 `None`，`weight`（即 $$\gamma$$）保持只读。其 [Python 接口声明与后端分派](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/flashinfer/norm/__init__.py#L267-L305)明确标注了这两个会被修改的张量。

因此，如果调用后还有下游逻辑需要旧的 $$X$$ 或旧的 $$R$$，必须提前做好生命周期管理或显式拷贝，切忌把它当成普通“返回新张量、不动输入”的函数使用。

## RMSNorm 归一化的是均方根，不是方差

对第 $$m$$ 行的向量 $$z_m = (z_{m,0}, \dots, z_{m,D-1})$$，RMSNorm 先求整行的**均方值** $$q_m$$，再取倒数平方根得到该行共用的缩放因子 $$\rho_m$$，最后逐列乘上对应的增益 $$\gamma_j$$：

$$
q_m=\frac1D\sum_{j=0}^{D-1}z_{mj}^{2},
\qquad
\rho_m=\frac1{\sqrt{q_m+\epsilon}},
\qquad
y_{mj}=z_{mj}\rho_m\gamma_j
$$

读懂这套公式，最关键的是避开四个常见误解：

**没有减均值步骤。** $$q_m$$ 是均方值（Root Mean Square 的平方），不是去均值后的方差——哪怕某些源码习惯把变量名写成 `variance`，它算的依然是平方均值。取 $$z=[1,1]$$ 为例：它的方差是 0，均方值却是 1。LayerNorm 去均值后结果为全零，RMSNorm 则保留非零输出，二者并非等价算子。

**输出均方根不严格等于 1。** 在 $$\gamma_j=1$$ 且不计舍入误差时，归一化结果的均方值为：

$$
\frac1D\sum_j y_j^2=\frac{q}{q+\epsilon}
$$

只要 $$\epsilon>0$$ 且 $$q$$ 有限，该比值就严格小于 1；再乘上非全 1 的 $$\gamma$$ 后，输出自然也没有“单位方差”或“均方根恒为 1”的约束。

**正数 $$\epsilon$$ 会打破近零处的严格缩放不变性。** 理想情况下当 $$\epsilon=0$$ 时，把非零向量整体放大 $$c>0$$ 倍，归一化输出不变；加入固定 $$\epsilon>0$$ 后，缩放输入会改变 $$q$$ 与 $$\epsilon$$ 的相对比例，仅在 $$q \gg \epsilon$$ 时近似保持不变。

**$$\epsilon$$ 的位置与默认值必须显式对齐。** $$\epsilon$$ 位于根号内部，`sqrt(q + eps)` 与 `sqrt(q) + eps` 在近零处偏差极大。此外，不同框架的默认 `eps` 并不一致——FlashInfer 默认 `1e-6`，而 [PyTorch 2.8 `nn.RMSNorm`](https://docs.pytorch.org/docs/2.8/generated/torch.nn.RMSNorm.html) 在 `eps=None` 时会取输入 dtype 的机器精度 `finfo.eps`（例如 FP16 下约为 `9.77e-4`）。做数值对拍前务必显式传入相同 `eps`。

## FP16 存下来的残差，不一定是归一化使用的值

实际推理里，张量存储类型 $$T$$ 通常是 FP16（IEEE binary16）或 BF16，而归约累加往往提升到 FP32（binary32）以防溢出和精度崩塌。在本文锚定的 FlashInfer 实现中，输入与残差会先提升到 FP32 再相加：

$$
Z_{32}=\operatorname{FP32}(X_T)+\operatorname{FP32}(R_T)
$$

接着，同一个 FP32 和 $$Z_{32}$$ 走向两条不同分支（$$\operatorname{rsqrt}(u)=1/\sqrt{u}$$ 表示倒数平方根）：

$$
R_{\mathrm{new},T}=\operatorname{cast}_T(Z_{32})
$$

$$
Y_T=\operatorname{cast}_T\left(
Z_{32}\cdot
\operatorname{rsqrt}\left(\frac1D\sum_j Z_{32,j}^{2}+\epsilon\right)
\cdot\operatorname{FP32}(\gamma_T)
\right)
$$

注意这个微妙但决定性的设计：**写回残差时把 $$Z_{32}$$ 舍入回低精度 $$T$$，但送去做平方和归约与归一化的，却是尚未舍入的 FP32 中间值 $$Z_{32}$$**。这与“先做低精度原地 `residual.add_(input)`，再把已经舍入过的 `residual` 升成 FP32 做 RMSNorm”在数学上并不等价！

来看一个能精准击穿这种差异的极小算例：

$$
X=[1,2],\quad R=[2^{-11},0],\quad\gamma=[1,1],\quad\epsilon=10^{-6}
$$

在 FP16 中，数值 1 附近相邻两个可表示数的间隔（1 ULP）是 $$2^{-10}$$。因此第一项的 FP32 和 $$1+2^{-11}$$ 恰好落在 `1.0` 和 `1.0 + 2^-10` 的正中点；按照 IEEE 754 **就近舍入且中点取偶**（round-to-nearest-ties-to-even）规则，它会被舍回 `1.0`。于是两条路径保存下来的新残差完全一致，但送进 RMSNorm 的输入却差了 $$2^{-11}$$，最终导致输出产生可观测的分歧：

| 计算路径 | 保存的 FP16 残差 | 最终 FP16 输出 |
| --- | --- | --- |
| 直接用未舍回 FP16 的 $$Z_{32}$$ 做 norm（FlashInfer 契约） | `[1.0, 2.0]` | `[0.6328125, 1.2646484375]` |
| 先将和舍回 FP16，再升 FP32 做 norm | `[1.0, 2.0]` | `[0.63232421875, 1.2646484375]` |

如果测试时只核对 `residual`，或者给 $$Y$$ 放了一个过于宽松的容差，就会把两种不同的数值契约混为一谈。[FlashInfer 同版本的官方参考实现](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/tests/utils/test_norm.py#L85-L94)同样采用保留 $$Z_{32}$$ 的契约，因此对拍前必须先统一这条语义规则。

下面用纯 Python 标准库复现这两种舍入路径：`struct` 的 `"e"` 与 `"f"` 分别执行 IEEE binary16 与 binary32 舍入，归约按顺序累加，`rsqrt` 用宿主开方取倒数后再舍入至 FP32。该脚本用于清晰演示舍入位置的影响（不同于 GPU 上的并行树形归约、**FMA** 融合乘加或硬件快速 `rsqrt`，不追求与设备逐 bit 相同）：

<!-- example: residual-rmsnorm-rounding -->
```python
import math
import struct


def f16(value):
    return struct.unpack("e", struct.pack("e", value))[0]


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def finite_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("finite numerical inputs are required")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("input exceeds floating-point range") from exc
    if not math.isfinite(value):
        raise ValueError("finite numerical inputs are required")
    return value


def residual_rmsnorm_fp16(x, residual, weight, eps=1e-6,
                         round_before_norm=False):
    if not x or len(x) != len(residual) or len(x) != len(weight):
        raise ValueError("one nonempty row and matching weight are required")
    if not isinstance(round_before_norm, bool):
        raise ValueError("round_before_norm must be a boolean")
    eps32 = f32(finite_number(eps))
    if not math.isfinite(eps32) or eps32 <= 0:
        raise ValueError("eps must stay finite and positive in FP32")

    # Inputs first acquire the FP16 storage dtype.
    x16, r16, w16 = [[f16(finite_number(v)) for v in row]
                     for row in (x, residual, weight)]
    z32 = [f32(f32(a) + f32(b)) for a, b in zip(x16, r16)]
    r_new = [f16(z) for z in z32]
    norm_input = r_new if round_before_norm else z32
    sum_sq = 0.0
    for z in norm_input:
        sum_sq = f32(sum_sq + f32(z * z))
    mean_sq = f32(sum_sq / len(norm_input))
    inverse_rms = f32(1.0 / math.sqrt(f32(mean_sq + eps32)))
    y = [f16(f32(f32(z * inverse_rms) * f32(w)))
         for z, w in zip(norm_input, w16)]
    return y, r_new


x, residual, weight = [1, 2], [2**-11, 0], [1, 1]
fused_y, fused_r = residual_rmsnorm_fp16(x, residual, weight)
rounded_y, rounded_r = residual_rmsnorm_fp16(
    x, residual, weight, round_before_norm=True)
assert fused_r == rounded_r == [1.0, 2.0]
assert fused_y == [0.6328125, 1.2646484375]
assert rounded_y == [0.63232421875, 1.2646484375]
print(fused_y, rounded_y)
```

该示例限定有限、可由 binary16 表示的输入与输出，并要求 $$\epsilon$$ 在 FP32 下仍为有限正数（超出范围直接报错，不处理 Inf/NaN 溢出传播）。生产级 kernel 验证时还需单独测试极大值溢出、极小值下溢与非有限值传播边界。

## 一行归约要先跨过所有列，才能输出任何一列

单纯把两个逐元素算子融合很容易，读一个元素算完立刻写回就行；但 Residual + RMSNorm 的难点在于：**加法是逐元素独立的，RMSNorm 却需要跨整行所有 $$D$$ 列做归约**。在算出整行的均方值 $$q_m$$ 之前，任何一列都无法写出最终结果 $$y_{mj}$$。

典型的 GPU 实现让一个线程块（block / CTA）负责一行，把 $$D$$ 列分摊给块内各线程：

1. 各线程读取自己负责的列，完成 $$Z_{32}$$ 相加并累加局部平方和；
2. 先在 warp 内通过 shuffle 交换局部和，再跨 warp 合并并同步，得出整行平方和与缩放因子 $$\rho_m$$；
3. 所有线程拿到同一个 $$\rho_m$$ 后，再取出先前算好的 $$Z_{32}$$ 乘以 $$\rho_m\gamma_j$$ 写回输出。

这就引出了融合 kernel 最核心的工程抉择：**在等待全行归约完成期间，已经算出来的 $$Z_{32}$$ 暂存在哪里？** 无外乎三种策略——常驻寄存器、暂存到片上 **shared memory**（同一 block 共享的高速片上 SRAM），或者归约结束后重新读取/重算。三种路线对应截然不同的寄存器压力、共享内存容量与延迟折中。

另外，若采用补齐到 $$B\ge D$$ 列的定宽分块实现（例如 Triton 中把列数补到 2 的幂次），越界列可以用 0 参与平方和累加，但求均方时的分母**必须依然是真实行宽 $$D$$**：

$$
q=\frac{\sum_{j=0}^{B-1}\widetilde z_j^2}{D},
\qquad
\widetilde z_j=0\quad\text{for }j\ge D
$$

比如 $$z=[1,2,3]$$ 补零成 `[1,2,3,0]` 后平方和仍是 14，正确均方值是 $$14/3$$，而不是 $$14/4$$。Mask 既要拦住越界访存，也要保住统计口径。

## 沿 FlashInfer 的 CUDA 路径追踪中间值

在锚定的 FlashInfer 提交中，[CUDA kernel 与 launch 配置](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/include/flashinfer/norm.cuh#L416-L542)选择了一条清晰的路径：一个 block 负责一行，线程以 128-bit 向量化方式加载 `input` 与 `residual`，升为 FP32 相加后立刻分作三路——舍入回低精度写回全局显存的 `residual`、把未舍入的 FP32 和暂存进 **shared memory**，并同步累加局部平方和。

完成 warp 内及跨 warp 归约后，把总平方和除以真实 $$D$$、加上 $$\epsilon$$ 并求 `rsqrt` 得到 $$\rho_m$$；随后线程再从 shared memory 读回刚才的 FP32 和，加载 $$\gamma$$ 乘完转回低精度，原地覆写回 `input`：

```text
global X, R --load--> FP32 sum --+--> cast T --> global R_new
                                 |
                                 +--> FP32 shared memory --read--+
                                 |                               |
                                 +--> square/reduce --> rho -----+--> gamma --> cast T --> global Y
```

看清这张图就能打破一个常见误解：这条 CUDA 路径消除的是**跨 kernel 落盘到全局显存（HBM）的中间张量**，而并非“一切都在寄存器里零成本完成”。片上 shared memory 的读写、块内同步和容量占用都是实打实的成本，只是它比反复穿透全局显存快得多。

顺着源码还可以直接算出每 block 的动态 shared memory 需求。该配置按元素字节数 $$s$$ 与隐藏宽 $$D$$ 选定 16 字节向量化长度（$$\gcd(16/s, D)$$）。以 $$D=4096$$、FP16/BF16（$$s=2$$ 字节）为例：向量宽度为 8，每行需 $$4096/8=512$$ 条线程（即 16 个 warps）。动态 shared memory 依次存放“跨 warp 归约暂存区”和“整行 FP32 数据”，前者为了保证紧随其后的 FP32 行数据满足 16 字节（4 个 float）对齐，会把 warp 数向上取整到 4 的倍数：

$$
Q_{\mathrm{smem,capacity}}
=4\left(4\left\lceil\frac{16}{4}\right\rceil+4096\right)
=16{,}448\ \mathrm{bytes}
$$

这是单个 block 在片上申请的动态 shared memory 容量（约 16 KiB），与整次算子的 HBM 访存量是两个概念。它决定了单颗 SM 上最多能同时驻留多少个 block 的其中一条约束——实际 occupancy 还要与线程数、寄存器数及硬件上限共同求最小值。

此外，调用公共 API `fused_add_rmsnorm` 时也需留意后端分派：[同一版本的分派逻辑](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/flashinfer/norm/__init__.py#L58-L101)会根据 **CuTe DSL**（NVIDIA CUTLASS 生态的 Python 底层内核描述语言）可用性、GPU 架构与开关选择后端；其 [CuTe 实现](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/flashinfer/norm/kernels/fused_add_rmsnorm.py#L381-L411)同样保留 FP32 中间和参与归一化，但采用了不同的寄存器暂存、加载与行调度组织。实际排查性能时，应先确认本机真正命中的是哪条后端路径。

## 融合减少多少字节，必须先固定同一数值契约

估算融合能省多少全局显存流量，必须先建立一套**逻辑 global-memory 账本**，并确保拆分与融合两条路径遵守**完全相同的数值契约**。设总元素数 $$N=MD$$，存储类型每元素占 $$s$$ 字节，账本按每行读取一次 $$\gamma$$ 计数（暂不计跨行 L2 缓存复用、事务粒度放大或寄存器溢出）。

**融合实现**只需读入 $$X, R, \gamma$$（$$3Ns$$）并写回 $$R_{\mathrm{new}}, Y$$（$$2Ns$$），合计：

$$
Q_{\mathrm{fused,logical}}=3Ns+2Ns=5Ns
$$

**保持相同 FP32 中间值契约的拆分实现**则分为两步：第一个加法 kernel 读 $$X, R$$，同时写低精度 $$R_{\mathrm{new}}$$ 和完整 FP32 中间张量 $$Z_{32}$$；第二个 RMSNorm kernel 读 $$Z_{32}$$ 和 $$\gamma$$，写回 $$Y$$，合计：

$$
Q_{\mathrm{split,logical}}
=\underbrace{(2Ns+Ns+4N)}_{\text{add and two outputs}}
+\underbrace{(4N+Ns+Ns)}_{\text{norm}}
=5Ns+8N
$$

两式相减一目了然：融合真正省掉的，正是 FP32 中间张量 $$Z_{32}$$ 的一次全局写和一次全局读，总共 $$8N$$ 字节；至于后续网络还要用的新残差 $$R_{\mathrm{new}}$$，无论融合与否都必须写回。

代入 $$M=128, D=4096, s=2$$（此时 $$N=524{,}288$$，单张低精度张量恰好 1 MiB）：

| 同一 FP32 中间值契约下的逻辑账本 | 字节数 | 直观大小 |
| --- | ---: | ---: |
| 拆分实现（$$5Ns+8N$$） | 9,437,184 | 9 MiB |
| 融合实现（$$5Ns$$） | 5,242,880 | 5 MiB |
| 省去的 global 中间张量读写（$$8N$$） | 4,194,304 | 4 MiB |

对账时还要把两件事分清：

- **流量转移不等于凭空消失**：在前述 CUDA 路径里，这 $$8N$$ 字节只是从全局显存转移到了片上 shared memory（另加少量归约暂存）；同时所有行共享的 $$\gamma$$ 往往高度命中缓存，所以表中数字是逻辑全局流量，而非实测 HBM 计数器读数。
- **不同基线对应不同账本**：如果拆分的基线采用先低精度 `residual.add_(input)` 再做 RMSNorm，其逻辑流量是 $$6Ns \to 5Ns$$（省去的是 norm 对低精度残差的一次重读）。这种对比同样有意义，但如前所述，它改变了舍入语义——做收益汇报时必须把“省了多少字节”与“守住了哪种数值契约”配套说明，切忌拿低精度基线的字节账本去配高精度契约的结论。

此外，实际加速比也不能直接拿 $$9/5$$ 线性换算：减少一次 kernel 启动开销、缓存冷热变化、块内同步和 SM 驻留度都会共同作用，最终收益仍需在相同输入与精度契约下实测。

## 数据少搬了，也可能被资源和形状限制

融合省下全局访存之后，瓶颈可能转而落到片上资源与并行形状上：

- **宽行（大 $$D$$）下的片上压力**：行越宽，暂存整行 FP32 中间值所需的寄存器或 shared memory 就越大。资源吃紧会压低单 SM 可同时驻留的 block 数，严重时还会逼出寄存器溢出（spill），抵消一部分全局带宽红利。
- **小行数（小 $$M$$）或极窄行（小 $$D$$）的并行度问题**：当采用“一个 block 负责一行”的映射时，推理 decode 阶段若 batch 很小（$$M$$ 只有几行），启动的 block 数甚至填不满整张 GPU，再怎么抠单行算子也很难跑满整卡带宽；反过来，若有很多极短的行，让单个 CTA 一次处理多行往往比每行独占一堆空闲线程更划算。不同后端针对形状切换调度策略，正是为了应对这些区间差异。
- **全局关键路径视角**：融合改变了算子边界与张量生命周期。局部 kernel 提速后能否真正压低端到端请求延迟，还需要配合 [Nsight Systems 到 Compute 的剖析方法]({% post_url 2026-10-20-gpu-profiling-nsight-systems-compute %})在完整时间线上复验。

## 正确性检查要覆盖两个输出和原地行为

落地或自研 Residual + RMSNorm 融合算子时，验收必须围绕接口前提、双输出语义与原地副作用展开：

1. **严核张量布局与内存别名（alias）**：真实 kernel 通常要求最后一维连续，并对 dtype、行 stride、向量化对齐和 64 位宽索引防溢出做出限制；不要把一个后端支持的非连续 view 未经核对就传给另一个后端。此外，`input`、`residual` 与 `weight` 必须指向互不重叠的独立存储——“支持原地更新”仅表示各自输出覆写各自对应的输入位置，CUDA 路径里的 `__restrict__` 指针修饰符（向编译器承诺指针指向内存互不重叠）并不允许不同输入之间存在内存别名或部分重叠。
2. **双输出对照与边界用例**：测试前先留存输入快照，调用后分别核对 $$R_{\mathrm{new}}$$ 和 $$Y$$，并验证 `weight` 未被改动。行宽应覆盖 `1`、`3`、`111` 等非对齐边界及 `4096` 等典型宽度；数据应包含全零、近零、正负混合、跨量级输入以及前文的 $$1+2^{-11}$$ 舍入分歧用例，同时显式对齐 `eps` 与输出 dtype。
3. **合理看待浮点容差**：不同归约顺序与硬件 `rsqrt` 近似会引入微小差异，因此不要求逐 bit 一致；但容差必须随 dtype 和数值尺度收紧，避免用过宽的阈值掩盖掉前文提到的“先舍入 vs 保留 FP32”的契约差异。
4. **防范基准测试中的原地状态污染**：原地接口每次调用都会改写 `input` 和 `residual`。如果在计时循环里反复把同一组 buffer 喂给 kernel，第 2 轮以后算的就已经不是原始输入分布，甚至可能逐步累积溢出。想要测固定分布的稳态耗时，应预先准备多组独立 buffer 轮流执行，或在计时窗口之外重置数据；若把重置算进计时，则须明确说明统计的是含重置的总成本。

## 融合的核心是保留语义，改变中间数据的去向

Residual + RMSNorm 表面只有寥寥几行公式，却浓缩了 GPU 算子融合中最典型的四重约束：双输出决定了持久残差不能被优化掉，FP32/低精度转换位置锁定了数值契约，行归约划定了线程同步边界，而中间和的暂存去向直接左右着片上资源与全局流量。

把这四层关系拆透之后，融合就从一句笼统的口号变成了可计算的工程权衡：在严格守住双输出与既定数值契约的前提下，把一份跨 kernel 的全局显存中间张量收拢进片上处理，再结合具体形状、后端与实测数据，判断节省的全局访存与发射开销是否真正压过了新增的片上资源与同步成本。

本文配套的 [标准库复算脚本](https://github.com/Charlestar/Charlestar.github.io/blob/master/scripts/reviews/residual-rmsnorm-examples.mjs)会提取并运行文中的 FP16 舍入示例，验证归一化性质、真实行宽分母、shared memory 对齐公式以及逻辑字节账本（纯 CPU 逻辑复核，不执行 FlashInfer GPU kernel，不输出实测速度）。

## 参考资料

- [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467)
- [FlashInfer fused_add_rmsnorm API](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html)
- [FlashInfer 固定版本 CUDA 融合实现](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/include/flashinfer/norm.cuh#L416-L542)
- [FlashInfer 固定版本 Python API 与后端分派](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/flashinfer/norm/__init__.py)
- [FlashInfer 固定版本 CuTe 融合实现](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/flashinfer/norm/kernels/fused_add_rmsnorm.py)
- [FlashInfer 固定版本数值参考](https://github.com/flashinfer-ai/flashinfer/blob/d84335d8c54e0c8f9f7e22faa15c7e34a58abf94/tests/utils/test_norm.py#L85-L94)
- [PyTorch 2.8 RMSNorm](https://docs.pytorch.org/docs/2.8/generated/torch.nn.RMSNorm.html)
