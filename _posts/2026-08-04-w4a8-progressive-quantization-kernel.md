---
layout: post
title: "W4A8：4-bit Weight 怎样喂给 8-bit Tensor Core"
subtitle: "从两级整数表示、119 保护范围与 byte lane 到 QServe 的 GEMM 和 SmoothAttention"
date: 2026-08-04 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 100
technology_year: 2024
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

把权重压到 4-bit 首先省下的是显存占用与读取字节数，但从显存搬进芯片的 4-bit 半字节（nibble），并不是主流 GPU 矩阵乘指令能直接吃下的操作数。**QServe** 的整数 **W4A8** 路线为此架起了一座专为硬件定制的桥：将紧缩存储的 4-bit 无符号权重（UINT4）在寄存器里高速还原成 8-bit 有符号整数（signed INT8），与 INT8 激活值送入 Tensor Core 做整数矩阵乘、用 INT32 累加，最后在输出阶段乘回缩放系数转为 FP16。

这座桥光在数学上等价还不够。如果在矩阵乘主循环里逐组解包、乘尺度、减零点的指令开销太重，Tensor Core 就会干等操作数，省下来的显存带宽反而被解包算术消耗殆尽。因此，QServe 把两级渐进量化算法、权重重排布局与底层 CUDA 寄存器指令捆绑在一起联合设计。

下文聚焦 QServe 论文在 A100/L40S 等架构上提出的**整数 W4A8** 路线及其固定版本官方源码；至于业内同样叫“W4A8”但采用 FP8 激活的另一套方案，将在第 8 节对照区分。

## 1. 同一层计算中有四种不同的精度

沿用本系列的矩阵维度约定：

$$
Y_{M\times N}=X_{M\times K}W_{K\times N}.
$$

其中 $$M$$ 是本批次参与计算的 token 行数，$$K$$ 是输入通道与归约维，$$N$$ 是输出通道。在 LLM 推理中，Decode 阶段（小 $$M$$）往往受限于反复读取庞大权重，而 Prefill 阶段或高并发（大 $$M$$）下同一份权重被大量 token 复用，算力吞吐变得至关重要。

对比两条前序路线：**W4A16**（如 AWQ）把权重压到 4-bit 省了带宽，但计算前必须反量化为 FP16/BF16；**W8A8**（如 SmoothQuant）用上了翻倍算力的 INT8 Tensor Core，但权重流量仍停留在 8-bit。整数 **W4A8** 的野心在于兼得“4-bit 权重带宽”与“INT8 计算吞吐”，前提是把 `UINT4 → INT8` 的转换代价压到足够低（论文中的 Roofline 分析解释了这一硬件协同动机，实际收益仍随 GPU 架构和矩阵形状而变）。[QServe v3，§3.1–3.2](https://arxiv.org/html/2405.04532v3#S3)

拆解 QServe 固定 GEMM 路径的完整数据流，可以看到四个各司其职的精度层次：

| 层次 | 数值表示 | 核心作用 |
| --- | --- | --- |
| 权重存储 | 打包的 UINT4 | 压缩权重显存容量与片外读取流量 |
| 乘法操作数 | INT8 激活 + 寄存器还原的 INT8 权重 | 直接喂给目标整数 MMA 矩阵乘指令 |
| 点积累加 | INT32 | 容纳长归约整数乘加的部分和 |
| 最终输出 | 结合浮点尺度转换为 FP16 | 交给后续归一化/激活等浮点算子 |

理解后面所有设计的关键，在于盯紧沿归约维 $$K$$ 迭代的 **GEMM 主循环（main loop）**：任何随 $$K$$ 上分组变化的尺度都必须在主循环里处理，而只在输出通道维变化的参数则可以拖到循环结束后的尾声阶段（epilogue）只算一次。

## 2. 两级量化的目标是恢复 INT8 而不是恢复 FP16

普通 W4A16 分组量化会在主循环里直接用 FP16 尺度把 UINT4 还原成 FP16；而 QServe 的主循环要的是 **INT8** 操作数。如果在主循环里先把权重还原成 FP16 再量化成 INT8，既慢又多余。QServe 给出的解法叫做 **QoQ（Quantization-on-Quantization，两级渐进量化）**：先把浮点权重压到 INT8，再把 INT8 压到 UINT4——推理主循环只需反着走第二步的**纯整数运算**，就能直接拿到合法 INT8 权重！

形式化地说，对每个输出通道 $$n$$，第一级用浮点尺度 $$s^{(0)}_n$$ 将权重映射到 INT8 中间目标 $$q^{(0)}_{kn}$$；第二级沿归约维 $$K$$ 分组（记第 $$k$$ 维所在组为 $$g(k)$$），用整数分组尺度 $$s^{(1)}_{g(k),n}$$ 和整数零点 $$z_{g(k),n}$$ 把它进一步压成无符号 4-bit 编码 $$u_{kn}\in\{0,\ldots,15\}$$：

$$
W_{kn}\approx s^{(0)}_n q^{(0)}_{kn},\qquad
q^{(0)}_{kn}\approx s^{(1)}_{g(k),n}\left(u_{kn}-z_{g(k),n}\right).
$$

两级合并后的最终重建权重为：

$$
\widehat{W}_{kn}
=s^{(0)}_n s^{(1)}_{g(k),n}\left(u_{kn}-z_{g(k),n}\right).
$$

请留意两把尺子的不同分工：浮点尺度 $$s^{(0)}_n$$ 按**输出通道**定义，整个 $$K$$ 维保持不变；整数尺度 $$s^{(1)}_{g(k),n}$$ 随**归约维分组**变化。由于第二级是再次有损压缩，最终重建出的整数 $$\widetilde{q}_{kn}$$ 与第一级目标 $$q^{(0)}_{kn}$$ 之间存在二次量化误差。[QServe v3，§4.1](https://arxiv.org/html/2405.04532v3#S4.SS1)

现在把已量化的激活值 $$\widehat{X}_{mk}=s^X_m a_{mk}$$（$$a_{mk}$$ 为 INT8 激活编码，$$s^X_m$$ 为逐 token 行尺度）代入线性层点积：

$$
\widehat{Y}_{mn}
=s^X_m s^{(0)}_n\sum_{k=1}^{K} a_{mk}\widetilde{q}_{kn},\qquad
\widetilde{q}_{kn}=s^{(1)}_{g(k),n}\left(u_{kn}-z_{g(k),n}\right).
$$

主循环瞬间变得极其清爽：只需用纯整数乘减把 4-bit 编码 $$u_{kn}$$ 恢复成合法的有符号 INT8 权重 $$\widetilde{q}_{kn}$$，与 $$a_{mk}$$ 做 INT8×INT8→INT32 乘加；直到整条 $$K$$ 维归约全部结束，才在 epilogue 里一次性乘上两个外层浮点尺度 $$s^X_m s^{(0)}_n$$。

我们手算一组四元素小例来走通全程。取浮点权重 $$[-1.19,-0.40,0.30,1.19]$$，第一级尺度 $$s^{(0)}=0.01$$，得到中间整数目标 $$q^{(0)}=[-119,-40,30,119]$$。为透明说明第二级机制，此处采用一套简化的教学整数编码规则（设组内目标的最小、最大值为 $$l,h$$，$$\operatorname{RNE}$$ 为最近偶数舍入）：

$$
s=\max\!\left(1,\operatorname{RNE}((h-l)/15)\right),\qquad
z=\operatorname{clip}\!\left(\operatorname{RNE}(-l/s),0,15\right),
$$

$$
u_i=\operatorname{clip}\!\left(\operatorname{RNE}(q_i/s)+z,0,15\right),\qquad
\widetilde{q}_i=(u_i-z)s.
$$

代入计算得 $$s=\operatorname{RNE}(238/15)=16$$，$$z=\operatorname{RNE}(119/16)=7$$，四个元素的两级映射如下：

| 阶段 | 四个元素 |
| --- | --- |
| 第一级目标 $$q^{(0)}$$ | $$[-119,-40,30,119]$$ |
| 第二级 UINT4 编码 $$u$$ | $$[0,5,9,14]$$ |
| 主循环恢复的 INT8 $$\widetilde{q}$$ | $$[-112,-32,32,112]$$ |
| 乘回 $$s^{(0)}$$ 后的浮点权重 | $$[-1.12,-0.32,0.32,1.12]$$ |

再配上一组激活编码 $$a=[2,-1,3,4]$$、激活尺度 $$s^X=0.25$$，整数累加和为 $$2(-112)+(-1)(-32)+3(32)+4(112)=352$$，乘以外层尺度后输出 $$352\times0.25\times0.01=0.88$$（对比原始浮点权重与同组重建激活的点积 $$0.92$$，差值正源于第二级 4-bit 量化）。

需要说明，这套几行式子的 RNE 规则用于教学推导与范围证明，而非完整的 QoQ 离线优化器（例如面对纯正窄区间 $$[100,119]$$，按此极简公式会算出 $$s=1,z=0$$，从而把两个值截断到 $$[15,15]$$）。实际生产校准还会结合权重裁剪、通道平滑和网格搜索来优化精度。

## 3. 为什么第一级要给第二级预留范围

上一节有个乍看很奇怪的数字：第一级明明是 INT8（范围 $$[-128,127]$$），为什么例子里只用到 $$[-119,119]$$，相对对称区间 $$[-127,127]$$ 正负每侧各“浪费”了 8 个（相对完整 $$[-128,127]$$ 共 17 个）边界值？

答案是为了防止**第二级重建时冲破 INT8 上下界发生溢出**。看一个反例：假设某组第一级目标落在 $$[-113,120]$$，虽然 $$120$$ 是合法 INT8，但按上面规则算出 $$s=\operatorname{RNE}(233/15)=16$$、$$z=\operatorname{RNE}(113/16)=7$$。对 $$120$$ 编码时，$$\operatorname{RNE}(120/16)=\operatorname{RNE}(7.5)=8$$，加上零点得 $$u=15$$；到了推理主循环，重建值 $$(15-7)\times16=128$$，直接溢出了有符号 INT8 的最大上界 $$127$$！

这里也顺带验证了舍入顺序的微妙之处：在 ties-to-even 规则下，$$\operatorname{RNE}(7.5)+7=15$$，而把零点移进舍入内部会得到 $$\operatorname{RNE}(7.5+7)=\operatorname{RNE}(14.5)=14$$（重建为 $$112$$）。两种写法在半格点处并不等价，必须严格按实际编码顺序证明范围安全性。

QServe 的保护策略是将第一级对称码域收紧到 **$$[-119,119]$$**（Protective Quantization Range）。针对前文的简化规则，只需三步即可给出覆盖 clamp 边界的严格证明：

1. **界定分组步长**：因为 $$q\in[-119,119]$$，组跨度 $$h-l\le238$$，由 $$\operatorname{RNE}(238/15)=16$$ 保证 $$1\le s\le16$$。
2. **界定未截断重建值**：记未做 UINT4 截断时的重建值为 $$r=\operatorname{RNE}(q/s)s$$。最近值舍入保证 $$\lvert r-q\rvert\le s/2\le8$$，因此 $$r$$ 必落在 $$[-119-8,119+8]=[-127,127]$$ 之内。
3. **验证截断不扩界**：实际重建 $$\widetilde{q}=(\operatorname{clip}(\operatorname{RNE}(q/s)+z,0,15)-z)s$$ 等价于把 $$r$$ 投影到区间 $$[-zs,(15-z)s]$$。由于 $$0\le z\le15$$，该区间始终包含 $$0$$，因此截断只会把越界的 $$r$$ 往 $$0$$ 的方向拉回，绝不会将其推向更远的同号极值。于是 $$\widetilde{q}\in[-127,127]$$ 恒成立。[QServe v3，Protective Quantization Range](https://arxiv.org/html/2405.04532v3#S4.SS1)

这个证明确立的是“范围绝不溢出”，并不自动保证所有组都误差极小（如前面提到的窄组 $$[100,119]$$），也不代表任意外部凑出来的 $$(u,s,z)$$ 三元组都安全（例如 $$u=15,s=16,z=0$$ 会算出 $$240$$）。安全保证始终绑定于“上游保护区间 + 配套编码规则”这一整套契约。

下面的纯 Python 标准库代码一方面复算四元素算例，另一方面用精确整数 `divmod` 穷举 $$[-119,119]$$ 内所有可能的端点组合与组内取值（共计 2,303,960 个情形），实测验证全部重建结果均严格落在 $$[-127,127]$$ 之内（实测最大幅值为 $$\pm 121$$）。

<!-- example: w4a8-two-level-reference-and-protected-range -->
```python
from math import isclose, isfinite


def rne_ratio(numerator, denominator):
    if (type(numerator) is not int or type(denominator) is not int
            or denominator <= 0):
        raise ValueError("integer numerator and positive integer denominator required")
    quotient, remainder = divmod(numerator, denominator)
    up = 2 * remainder > denominator or (
        2 * remainder == denominator and quotient % 2 != 0)
    return quotient + int(up)


def clamp(value, lower, upper):
    return min(upper, max(lower, value))


def encode_group(codes):
    if not codes or not all(type(v) is int and -119 <= v <= 119 for v in codes):
        raise ValueError("nonempty protected integer code group required")
    lower, upper = min(codes), max(codes)
    scale = max(1, rne_ratio(upper - lower, 15))
    zero = clamp(rne_ratio(-lower, scale), 0, 15)
    unsigned = [clamp(rne_ratio(v, scale) + zero, 0, 15) for v in codes]
    restored = [(u - zero) * scale for u in unsigned]
    return unsigned, scale, zero, restored


weights = [-1.19, -0.40, 0.30, 1.19]
assert all(isfinite(v) for v in weights)
scale0 = max(abs(v) for v in weights) / 119
codes0 = [clamp(round(v / scale0), -119, 119) for v in weights]
u, scale1, zero, restored = encode_group(codes0)
assert codes0 == [-119, -40, 30, 119]
assert (u, scale1, zero, restored) == ([0, 5, 9, 14], 16, 7, [-112, -32, 32, 112])
activation_codes, activation_scale = [2, -1, 3, 4], 0.25
integer_sum = sum(a * w for a, w in zip(activation_codes, restored))
output = activation_scale * scale0 * integer_sum
assert integer_sum == 352 and isclose(output, 0.88, abs_tol=1e-12)
print("stage0 / u4 / restored:", codes0, u, restored, "output:", output)
assert encode_group([0, 0]) == ([0, 0], 1, 0, [0, 0])
assert encode_group([100, 119])[3] == [15, 15]  # safe does not mean accurate

# The two round orders are intentionally different at this tie.
assert rne_ratio(120, 16) + 7 == 15
assert rne_ratio(120 + 7 * 16, 16) == 14
assert (15 - 7) * 16 == 128

count, observed_min, observed_max = 0, 128, -129
for lower in range(-119, 120):
    for upper in range(lower, 120):
        scale = max(1, rne_ratio(upper - lower, 15))
        zero = clamp(rne_ratio(-lower, scale), 0, 15)
        assert 1 <= scale <= 16
        for target in range(lower, upper + 1):
            unsigned = clamp(rne_ratio(target, scale) + zero, 0, 15)
            value = (unsigned - zero) * scale
            assert -128 <= value <= 127
            count += 1
            observed_min = min(observed_min, value)
            observed_max = max(observed_max, value)
assert count == 2303960
print("enumerated cases / observed range:", count, observed_min, observed_max)
```

## 4. 一个 byte 中间值可以大于 127

搞定数学安全范围后，再看寄存器里如何用极少的 CUDA 指令把 4 个 UINT4 一次还原成 4 个 signed INT8。

GPU 的一个 32-bit 寄存器正好装得下 4 个 8-bit 字节，就像四条并排的车道，称为 **byte lane（字节通道）**。为了跑满吞吐，固定 per-group kernel 并不先做有符号减法 `(u-z)` 再逐个乘 `s`，而是把 4 个 UINT4 分别展开进四条 byte lane，**先整体乘以标量 $$s$$，再逐字节加上预乘好的零点偏移 $$-zs$$**。

这里藏着一个精妙的二进制巧思：在上一节的范围契约下，$$u\le15$$ 且 $$s\le16$$，因此单条车道上的中间乘积 $$u\times s$$ 至多为 $$15\times16=240$$。**240 虽然超过了 signed INT8 的上界 127，但它依然是一个合法的无符号字节（unsigned byte，上限 255）**！正因每条车道的乘积都严格小于 256，一条普通的 32-bit 标量乘法就能同时完成 4 条车道的 $$u\times s$$，绝不会产生跨字节进位去污染旁边车道。

紧接着，kernel 用 CUDA 的 SIMD 逐字节加法指令 `__vadd4` 给每条车道加上预存的偏移字节 $$(-zs)\bmod256$$。`__vadd4` 的语义非常关键：它对 4 个字节**各自独立按模 256 相加、丢弃进位、不做饱和截断**（绝不能换成普通 32-bit 加法，否则低字节溢出的进位会串到高字节里）。因为上节已经证明最终数学值 $$(u-z)s$$ 必落在 $$[-127,127]$$ 内，所以模 256 得到的最终字节按二补码（有符号 INT8）解读时，分毫不差地还原出预期的 MMA 操作数。[固定 per-group kernel](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)、[CUDA 12.8 SIMD 文档](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SIMD.html)

算一个极端字节边界来印证：取 $$u=15,s=16,z=8$$（局部演示 lane 算术），先算出无符号中间值 $$15\times 16=240$$，加上偏移字节 $$(-8\times 16)\bmod256=128$$，按模 256 得 $$(240+128)\bmod256=112$$，恰好等于 $$(15-8)\times 16=112$$。

这种寄存器算术直接决定了真实模型产物（artifact）的字段格式。在固定版官方 Python 类的 per-group 分支中，元数据并非“顺手存一个 4-bit 零点”，而是：

| 字段 | 数学含义 | 实际存储容器 |
| --- | --- | --- |
| `qweight` | 重排并紧缩打包后的 UINT4 编码 | `int8` 张量（每字节装 2 个 nibble） |
| `s1_scales` | 本文的第一级浮点尺度 $$s^{(0)}$$ | 每输出通道一个 FP16 |
| `s2_scales` | 本文的整数分组尺度 $$s^{(1)}$$ | 每组 1 byte |
| `s2_zeros` | 预乘零点偏移 $$(-zs^{(1)})\bmod256$$（非原始 $$z$$） | 每组 1 byte（二补码位模式） |

读源码时尤其要留意命名习惯：代码里的 `s1`/`s2` 从 1 开始编号，正好对应本文数学推导中的 $$s^{(0)}$$/$$s^{(1)}$$。[固定版 w4a8_linear.py](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py)

此外，为了配合 GPU warp 线程读取与 Tensor Core 寄存器排布，权重与元数据都经过了离线重排：源码按 $$32\times32$$ 的逻辑块（tile）将权重矩阵 $$W_{\mathrm{store}}[n,k]$$ 重新交错打包。看一个 $$32\times32$$ tile 开头几个字节的映射就会发现，物理相邻的两个半字节并非逻辑相邻的两个输入通道：

| tile 内 byte 下标 | 低 4 位（low nibble） | 高 4 位（high nibble） |
| --- | --- | --- |
| 0 | $$W_{\mathrm{store}}[0,0]$$ | $$W_{\mathrm{store}}[16,0]$$ |
| 4 | $$W_{\mathrm{store}}[8,0]$$ | $$W_{\mathrm{store}}[24,0]$$ |
| 8 | $$W_{\mathrm{store}}[0,16]$$ | $$W_{\mathrm{store}}[16,16]$$ |

因此，公式全对但解包索引错一位，算出来的矩阵就会彻底面目全非。还要留意代码入口的真实支持范围：虽然 Python 类构造器接收 `group_size` 参数，但该固定 per-group CUDA 分发路径明确绑定 $$G=128$$ 并要求维度按 tile 整除，不能把任意小尺寸组直接送进该 kernel。

最终进入 Tensor Core 的两条固定 GEMM 路径都调用了整数矩阵乘加（MMA）指令：

```text
mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
```

指令后缀本身就是最好的契约说明书：`m16n8k32` 表示单条指令计算 $$16\times32$$ 与 $$32\times8$$ 的分片，`.s32.s8.s8.s32` 明确表示两个操作数均为有符号 INT8（`s8`）、乘加结果累加到有符号 INT32（`s32`）——并不存在什么“UINT4×INT8 原生硬件乘法”，而是靠寄存器把 4-bit 解包成 `s8` 后再送入该指令。[固定 per-group kernel](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)、[固定 per-channel kernel](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_chn/gemm_cuda.cu)

## 5. 哪些修正可以移到 epilogue

除了 per-group 分支，QServe 源码还提供了 **per-channel** 路径：整条输出通道只共享同一对零点 $$z$$ 与权重尺度 $$s_W$$（不再做两级分组）。这时把零点展开，就能发现一个大幅减轻主循环负担的代数学捷径：

$$
\sum_{k=1}^{K}\widehat{x}_k(u_k-z)s_W
=s_W\sum_{k=1}^{K}\widehat{x}_k u_k - z s_W\sum_{k=1}^{K}\widehat{x}_k.
$$

主循环只需将 UINT4 编码 $$u_k$$（范围 $$0\sim 15$$，可直接作为非负 signed INT8 送入 MMA）与激活做整数点积，零点修正项 $$-z s_W\sum_k\widehat{x}_k$$ 仅依赖当前 token 的输入行和，可以整个挪到 epilogue 里减一次！

这里藏着一个非常精细的近似差别：上面严格恒等式要求减去的是**量化重建输入的行和** $$\sum_k\widehat{x}_k$$；而 QServe 的 per-channel 路径为了复用上游 LayerNorm 算子顺手融合算出的行和，改用了**量化前原始浮点输入的行和** $$\sum_k x_k$$ 来替代。两者数值接近但并不恒等（因此论文从式 (12) 到式 (13) 引入了一步额外近似）。[QServe v3，§5.2.2](https://arxiv.org/html/2405.04532v3#S5.SS2.SSS2)

看一组分数算例就能精确量出这步替代的差值：取 $$X=[1/10,1/5]$$、$$\widehat{X}=[1/8,1/4]$$、$$u=[2,3]$$、$$z=1,s_W=1/2$$。用精确的重建输入行和算出 $$5/16$$；改用原始 $$X$$ 行和修正后算出 $$7/20$$，两者相差 $$3/80$$（即 $$z s_W(\sum\widehat{x}_k-\sum x_k)$$）。固定版 `generalLayerNorm_fuse_sum` 正是在 INT8 量化之前累加归一化输出的行和并传入 per-channel GEMM。[固定版 layernorm_kernels.cu](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/layernorm_kernels.cu)

反观 **per-group** 路径，这种外提零点修正的捷径就走不通了：因为 $$s_g$$ 和 $$z_g$$ 都沿归约轴 $$K$$ 逐组变化，无法把整条通道合并成一次全局缩放或单次行和减法（例如 $$x=[1,2]$$、$$u-z=[1,1]$$，两组尺度分别为 $$2,3$$ 时，真实结果是 $$1\times 2+2\times 3=8$$，若错提第一组尺度会算出 $$2(1+2)=6$$）。正因如此，固定版 per-group kernel 选择在主循环内通过 byte lane 逐组恢复 signed INT8，只把外层 $$s^X_m s^{(0)}_n$$ 留在 epilogue；其接口里的 `input_sum` 参数仅用于保持与 per-channel 路径签名统一，实际并不参与分组计算。[固定版 Linear 两个 forward 入口](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py)

下面用标准库依次验证三件事：单个 $$32\times32$$ tile 的精确重排/解包映射、4 条 byte lane 的无进位乘法与 `__vadd4` 模加，以及 per-channel 行和替代与 per-group 尺度不可外提的数值差。

<!-- example: w4a8-tile-bytes-lanes-and-correction -->
```python
from fractions import Fraction


def tile_offset(n, k):
    if type(n) is not int or type(k) is not int or not (0 <= n < 32 and 0 <= k < 32):
        raise ValueError("integer indices within this 32 by 32 tile required")
    n1, n2, n3 = n // 16, (n // 8) % 2, n % 8
    k1, k2, k3 = k // 16, (k // 4) % 4, k % 4
    offset = ((((n3 * 4 + k2) * 2 + k1) * 2 + n2) * 4 + k3)
    return offset, 4 * n1


def pack_tile(values):
    if len(values) != 32 or not all(len(row) == 32 for row in values):
        raise ValueError("a 32 by 32 tile is required")
    packet = bytearray(512)
    for n in range(32):
        for k in range(32):
            code = values[n][k]
            if type(code) is not int or not 0 <= code <= 15:
                raise ValueError("integer UINT4 codes required")
            offset, shift = tile_offset(n, k)
            packet[offset] |= code << shift
    return bytes(packet)


def unpack_tile(packet):
    if not isinstance(packet, (bytes, bytearray)) or len(packet) != 512:
        raise ValueError("exactly 512 tile bytes required")
    restored = [[0] * 32 for _ in range(32)]
    for offset, byte in enumerate(packet):
        rest, k3 = divmod(offset, 4)
        rest, n2 = divmod(rest, 2)
        rest, k1 = divmod(rest, 2)
        n3, k2 = divmod(rest, 4)
        n, k = 8 * n2 + n3, 16 * k1 + 4 * k2 + k3
        restored[n][k], restored[n + 16][k] = byte & 15, byte >> 4
    return restored


tile = [[(5 * (n // 16) + 7 * (n % 16) + 7 * (k // 16) + 3 * (k % 16)) % 16
         for k in range(32)] for n in range(32)]
packet = pack_tile(tile)
assert unpack_tile(packet) == tile
for offset, low_n, high_n, k in [(0, 0, 16, 0), (4, 8, 24, 0), (8, 0, 16, 16)]:
    assert packet[offset] == tile[low_n][k] + (tile[high_n][k] << 4)
print("tile bytes 0 / 4 / 8:", [packet[i] for i in [0, 4, 8]])

# Four byte lanes share a scale, as in the local register operation.
unsigned, scale, zero = [0, 7, 8, 15], 16, 8
word = sum(u << (8 * i) for i, u in enumerate(unsigned))
product_word = word * scale
assert all(((product_word >> (8 * i)) & 255) == u * scale
           for i, u in enumerate(unsigned))  # no cross-byte carry
zero_byte = (-zero * scale) & 255
lane_bytes = [(((product_word >> (8 * i)) & 255) + zero_byte) & 255
              for i in range(4)]
signed = [b if b < 128 else b - 256 for b in lane_bytes]
assert signed == [(u - zero) * scale for u in unsigned] == [-128, -16, 0, 112]
normal_add = (product_word + sum(zero_byte << (8 * i) for i in range(4))) & 0xFFFFFFFF
lane_add = sum(b << (8 * i) for i, b in enumerate(lane_bytes))
assert normal_add != lane_add  # ordinary 32-bit addition is not __vadd4
print("unsigned product / final s8:", [u * scale for u in unsigned], signed)

x = [Fraction(1, 10), Fraction(1, 5)]
xhat = [Fraction(1, 8), Fraction(1, 4)]
u, z, sw = [2, 3], 1, Fraction(1, 2)
main = sw * sum(a * b for a, b in zip(xhat, u))
exact = main - z * sw * sum(xhat)
extra_approximation = main - z * sw * sum(x)
assert exact == Fraction(5, 16)
assert extra_approximation == Fraction(7, 20)
assert extra_approximation - exact == Fraction(3, 80)
assert 1 * 2 + 2 * 3 == 8 and 2 * (1 + 2) == 6
print("channel correction, exact / original-row-sum:", exact, extra_approximation)
```

## 6. SmoothAttention 为什么要尊重 RoPE 的二维配对

QServe 的完整方案写作 `W4A8KV4`：其中 **W4A8** 优化线性层权重与激活，**KV4** 则独立压缩注意力模块里的 4-bit KV Cache 历史状态。把 Key 压到 4-bit 同样会遭遇通道异常值难题；为此 QServe 引入 **SmoothAttention**，借鉴 SmoothQuant 的思路，把 Key 中大幅度通道的缩放难度迁移给注意力点积中未量化的 Query：

$$
Q'=Q\Lambda,\qquad K'=K\Lambda^{-1},\qquad
\Lambda=\operatorname{diag}(\lambda),\quad \lambda_i>0.
$$

因为正对角矩阵 $$\Lambda$$ 可逆，注意力打分在量化前严格保持不变：

$$
Q'(K')^T=QK^T.
$$

这里说“Query 未量化”，指的是注意力 $$QK^T$$ 计算使用的 Query 向量维持较高精度（生成 Query 的线性投影层本身仍按 W4A8 执行，层间 block 边界维持 FP16，KV4 读写则由独立注意力路径处理）。[QServe v3，§4.2 与 §5.1](https://arxiv.org/html/2405.04532v3#S4.SS2)

为了避免推理时额外增加乘除算子，QServe 希望把 $$\Lambda$$ 与 $$\Lambda^{-1}$$ 离线融合进前序 Q/K 线性投影权重中。但 Q/K 投影之后紧接着就是 **RoPE（旋转位置编码，Rotary Position Embedding）**——它把每个注意力头维度内的特征两两配对做二维平面旋转。

几何直觉立刻给出了融合条件：在二维平面上，把一个向量**先旋转再按坐标轴不同比例拉伸**（把圆压成椭圆），与**先拉伸再旋转**的结果截然不同；唯有当配对两维的缩放比例完全相同（即各向同性标量缩放 $$\lambda I_2$$）时，缩放才与任意角度的旋转满足交换律！

- 如果把互逆缩放放在 RoPE **之后**执行，任意正对角矩阵 $$\Lambda$$ 都能在点积中抵消；
- 如果要把缩放提前融合进 RoPE **之前**的 Q/K 投影权重，则每个 RoPE 二维旋转对必须共享同一个 $$\lambda$$。

设单个注意力头（head）的维度为 $$D$$。论文采用的 split-half 布局把维度 $$i$$ 与 $$i+D/2$$ 配成旋转对，因此约束条件为 $$\lambda_i=\lambda_{i+D/2}$$（若模型采用相邻通道配对 `(2i, 2i+1)`，则应改为 $$\lambda_{2i}=\lambda_{2i+1}$$，不可机械照搬）。论文据此取配对两维 Key 幅度的共同统计（常用迁移指数 $$0.5$$）构造缩放；教学参考对全零配对通道也需加正下界防除零。[QServe v3，SmoothAttention](https://arxiv.org/html/2405.04532v3#S4.SS2)

这一约束非常适合与 [QuaRot/SpinQuant]({% post_url 2026-10-15-quarot-spinquant-rotation %}) 对照：一般的正交 Hadamard 变换无法跨过不同 token 位置的 RoPE，因此 QuaRot 只能把 Q/K 旋转放在 RoPE 之后；SmoothAttention 则主动限定为“配对等值的对角缩放”，换取了离线融合进 Q/K 权重的资格。

来看一个最小二维算例验证交换条件：取 Query $$[1,0]$$（位置 0 不旋转）、Key $$[0,1]$$（位置 1 逆时针旋转 $$90^\circ$$ 得 $$[-1,0]$$），原始点积为 $$-1$$。在 RoPE 之后施加非等值缩放 $$\operatorname{diag}(2,3)$$，点积仍是 $$-1$$；若直接把 $$\operatorname{diag}(2,3)$$ 提前到 RoPE 之前，点积就错变成了 $$-2/3$$；只有改用配对等值的 $$\operatorname{diag}(2,2)$$ 提前缩放，点积才精准回到 $$-1$$。下面用标准库复现这一对比。

<!-- example: w4a8-smoothattention-rope-pairing -->
```python
from math import isclose, isfinite, sqrt


def dot(a, b):
    if not a or len(a) != len(b) or not all(isfinite(v) for v in [*a, *b]):
        raise ValueError("finite vectors with equal nonzero dimensions required")
    result = sum(x * y for x, y in zip(a, b))
    if not isfinite(result):
        raise ValueError("dot product is outside this float reference's range")
    return result


def rope90(row):
    if len(row) != 2 or not all(isfinite(v) for v in row):
        raise ValueError("a finite two-element RoPE pair is required")
    return [-row[1], row[0]]


def scale_pair(query, key, scales):
    if not query or len(query) != len(key) or len(query) != len(scales):
        raise ValueError("head dimensions differ")
    if (not all(isfinite(v) for v in [*query, *key])
            or not all(isfinite(s) and s > 0 for s in scales)):
        raise ValueError("finite inputs and positive finite scales required")
    q_new = [q * s for q, s in zip(query, scales)]
    k_new = [k / s for k, s in zip(key, scales)]
    for original, transformed in [(query, q_new), (key, k_new)]:
        if any(not isfinite(v) or (x != 0 and v == 0)
               for x, v in zip(original, transformed)):
            raise ValueError("scaling is outside this float reference's range")
    return q_new, k_new


q, k = [1.0, 0.0], [0.0, 1.0]
original = dot(q, rope90(k))  # query's position transform is identity
post_q, post_k = scale_pair(q, rope90(k), [2.0, 3.0])
pre_q, pre_k = scale_pair(q, k, [2.0, 3.0])
paired_q, paired_k = scale_pair(q, k, [2.0, 2.0])
assert original == -1.0 and dot(post_q, post_k) == original
assert isclose(dot(pre_q, rope90(pre_k)), -2 / 3, abs_tol=1e-12)
assert dot(paired_q, rope90(paired_k)) == original

# A declared teaching floor for an all-zero Key pair, not an exporter promise.
key_pair_maxima, epsilon = [0.0, 0.0], 1e-6
common_scale = sqrt(max(epsilon, *key_pair_maxima))
assert common_scale > 0
_, _ = scale_pair(q, k, [common_scale, common_scale])
print("original / post / invalid pre / paired pre:", original,
      dot(post_q, post_k), dot(pre_q, rope90(pre_k)), dot(paired_q, rope90(paired_k)))
```

点积恒等式保证的是**量化前没有改坏注意力函数**；后续对 Key 和 Value 执行实际 KV4 量化时，依然会引入正常的低比特舍入误差。

## 7. 真实转换器接收的不是任意原始 FP 权重

看懂了前文的两级量化原理，读官方工程代码时容易产生一个误会：以为 `from_linear` 会直接吃进任意原始 FP16/BF16 权重，自动完成全部尺度搜索与保护范围截断。实际上，固定版代码将“参数搜索”与“算子打包”拆成了上下游两段流水线：

- **上游搜索（LMQuant）**：离线负责完整的平滑、裁剪与两级参数搜索，导出伪量化权重 `model.pt` 以及配套的 `scale.pt`；
- **下游打包（`checkpoint_converter.py` → `W4A8OF16LinearDynamicInputScale.from_linear`）**：读取上游已经算好的权重、两级尺度与零点，负责从中恢复整数编码、校验字节范围、转换存储类型并按 $$32\times32$$ tile 重排打包，本身并不重跑教学编码器的 RNE+clamp 搜索。[固定版 checkpoint_converter.py](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/ckpt_converter/checkpoint_converter.py)、[固定版 from_linear](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py)

这个分工也解释了一个细微的源码现象：在 `from_linear` 里，把伪量化权重除回第一级浮点尺度后，得到的是已经含第二级量化误差的最终 INT8 值 $$\widetilde{q}$$（而非原始的第一级目标 $$q^{(0)}$$）。因此代码检查的是完整有符号范围 $$[-128,127]$$，像前文枚举中出现过的合法最终值 `121` 同样可以通过校验；至于上游 $$q^{(0)}\in[-119,119]$$ 保护区间与原始零点 $$z\in[0,15]$$ 的合规性，则由上游搜索契约保证。

## 8. FP8 activation 的 W4A8 不是这一套整数表示

名字同样叫 `W4A8`，只标明了“4-bit 权重 + 8-bit 激活”，并没有约定 8-bit 激活究竟是整数 INT8 还是浮点 FP8。例如 NVIDIA ModelOpt 0.35.0 固定版本中的 `W4A8_AWQ_BETA_CFG` 配置，权重先走 INT4（block size 128）再叠加 FP8 尺度，输入激活则采用 FP8 `(4,3)`（即 E4M3 浮点格式）；[ModelOpt 固定版 config.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/config.py) TensorRT-LLM 1.1.0 文档也列出了 W4A8 AWQ 等对应 recipe。[TensorRT-LLM 1.1.0 Quantization](https://nvidia.github.io/TensorRT-LLM/1.1.0/features/quantization.html)

这套 FP8 W4A8 与本文讨论的“UINT4 → 整数分组尺度 → signed INT8 MMA”属于完全不同的数值体系。工程对接时，务必核对激活数据类型、模型硬件支持矩阵与打包格式，避免仅凭 `W4A8` 简称混用产物。

## 9. 把格式合同与执行收益分开核对

最后算一笔存储与验证的总账。对于上述固定 per-group 产物（暂不计可选偏置与对齐 padding），权重主体加上每组 1 byte 整数尺度、1 byte `s2_zeros` 以及每输出通道 2 bytes 的 FP16 第一级尺度，平均每权重占用为：

$$
\frac{1}{2}+\frac{2}{G}+\frac{2}{K}\quad\text{bytes/weight}.
$$

代入常见的 $$G=128,K=4096$$，平均成本为 $$0.51611328125$$ bytes/weight（约 4.13 bits/weight），略高于单看权重半字节的 $$0.5$$ bytes/weight；端到端显存规划还需另行计入 KV Cache、运行时 workspace 与保持高精度的层。

落地验证可以沿着整条链路分两步验收：

1. **数值与布局对齐**：逐项核验两级编码规则、最终 signed INT8 字节值、$$32\times32$$ tile 与缩放元数据同步重排，最后在 kernel 原生支持的 $$M/N/K$$ 与 $$G=128$$ 形状上，拿真实 CUDA GEMM 输出对照浮点重建参考。
2. **分场景性能实测**：在目标 GPU 上拆分小 $$M$$（Decode 权重带宽主导）与大 $$M$$（Prefill 算力与解包吞吐主导）负载，同时把动态激活量化开销计入单层延迟，并将 Linear W4A8 与 KV4 的容量/延迟收益独立归因。

归根结底，整数 W4A8 的精妙之处远不止“一个字节塞进两个 4-bit 权重”，而在于为这颗字节设计出一套**零溢出、无进位污染、可紧贴 MMA 指令供应**的完整硬件通道。只有当两级保护范围、byte lane 算术、epilogue 修正位置、SmoothAttention 配对约束以及上游转换契约全部咬合，4-bit 存储与 8-bit 算力才能真正汇流成一条高效的推理路径。

## 参考资料

- [QServe: W4A8KV4 Quantization and System Co-design for Efficient LLM Serving，arXiv v3](https://arxiv.org/html/2405.04532v3)：本文方法与系统说明；该修订为 2025-05-01，研究首发于 2024 年。
- [固定版 w4a8_linear.py](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py)、[checkpoint_converter.py](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/scripts/ckpt_converter/checkpoint_converter.py)：字段表示、转换输入与 tile packing。原 QServe 官方仓库名称已重定向为 OmniServe，这里固定同一 commit 而非跟随默认分支。
- [固定版 per-group GEMM](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)、[per-channel GEMM](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_chn/gemm_cuda.cu)、[行和与量化路径](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/layernorm_kernels.cu)：指令、byte lane、epilogue 与 dispatch。
- [CUDA Math API 12.8 SIMD Intrinsics](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__SIMD.html)：`__vadd4` 的逐 byte 加法语义。
- [ModelOpt 0.35.0 固定配置](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/config.py)、[TensorRT-LLM 1.1.0 Quantization](https://nvidia.github.io/TensorRT-LLM/1.1.0/features/quantization.html)：用于区分同名 FP8 W4A8 路线，不作为跨版本兼容性承诺。
