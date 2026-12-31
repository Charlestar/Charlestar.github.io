---
layout: post
title: "NVFP4 与 MXFP4：4-bit 浮点如何依靠微块缩放表达真实张量"
subtitle: "从 E2M1 编码与两级 scale 到缩放误差、分组矩阵乘和真实字节成本"
date: 2026-11-08
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 110
technology_year: 2025
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

说“把权重压到 4 bit”，其实只交代了每个元素占多宽，还没交代这 4 个 bit 究竟怎么解释。常见 4-bit 方案背后是完全不同的数值世界：INT4 把 4 位解释成等距整数，[QLoRA 的 NF4]({% post_url 2026-05-19-qlora-nf4-frozen-base %}) 把 4 位当作正态分位数查找表的索引，而 FP4 则是把符号、指数和尾数微缩进同一个 4 位浮点编码里。它们虽然都能每字节塞进两个元素，但刻度排布、误差特征和硬件计算指令截然不同。

到了 **MXFP4** 与 **NVFP4**，设计还多了一层关键结构——**微块缩放（microscaling）**：单个 4-bit 浮点元素自身的动态范围极窄（最大绝对值只有 6），真实张量动辄横跨几个数量级的数值范围，是由“4-bit 元素编码（payload）”与“一小块元素共享的缩放因子（scale）”协同表达的。因此，读懂这两种格式绝不能只背下 E2M1 码表，还要看清 scale 本身怎样编码、哪些元素共享一个 scale，以及这些共享 scale 怎样嵌进矩阵乘法中。

时间线上，开放计算项目（OCP）早在 2023 年的 Microscaling Formats v1.0 规范中就正式定义了 MXFP4；本文以 NVIDIA 2025 年面向 Blackwell 架构推出的 NVFP4 专题介绍为锚点，将这两种主流 4-bit 微块浮点格式放在一起系统对照。[OCP v1.0 规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)与 [NVIDIA NVFP4 介绍](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) 分别给出了二者的官方格式背景。

## 1. E2M1 的十六种编码究竟表示什么

MXFP4 与 NVFP4 的底层元素都采用 **E2M1** 浮点编码：1 位符号位 $$s$$、2 位指数位 $$e$$ 和 1 位尾数位 $$f$$，指数偏置（bias）为 1。

当指数非零（$$e\in\{1,2,3\}$$）时，属于**正规数（normal）**，带隐含前导 1：

$$
v=(-1)^s2^{e-1}\left(1+\frac f2\right),
\qquad e\in\{1,2,3\}.
$$

当指数全零（$$e=0$$）时，进入**非正规数（subnormal）**区，取消隐含前导 1，专门用来填补 0 到最小正规数 1 之间的空档：

$$
v=(-1)^s\frac f2.
$$

把符号位先固定为 0，剩下 3 位共给出 8 个非负幅值：

| 三位幅值编码 | 指数 $$e$$ | 尾数 $$f$$ | 数值 |
| --- | --- | --- | ---: |
| `000` | `00` | `0` | 0 |
| `001` | `00` | `1` | 0.5 |
| `010` | `01` | `0` | 1 |
| `011` | `01` | `1` | 1.5 |
| `100` | `10` | `0` | 2 |
| `101` | `10` | `1` | 3 |
| `110` | `11` | `0` | 4 |
| `111` | `11` | `1` | 6 |

把最高符号位翻成 1 就得到对应的负数（包含负零 `-0.0`）。因此 E2M1 一共有 16 种位模式，对应 15 个不同实数值：最小正正规数是 1，唯一的正非正规数是 0.5，最大有限幅值是 6。特别注意，为了把极其稀缺的 16 个编码全留给有效数值，E2M1 **没有为 Inf 或 NaN 预留任何特殊位模式**——切勿套用 IEEE FP32/FP16 中“指数全 1 代表 Inf/NaN”的惯性思维，否则会把合法数值 4 和 6 错误删掉。[OCP v1.0 第 5.3.3 节及表 5](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

浮点编码的核心特征是非均匀刻度：靠近 0 时相邻格点间距只有 0.5，到了大数端 4 与 6 之间间距扩大到 2。它并没有凭空消除量化误差，而是把有限的 16 个格点按相对精度更合理地分配到了不同数量级。

### 中点的偶数是编码低位的偶数

执行最近偶数舍入（RNE，ties-to-even）时，有一个极易踩坑的直觉误区：“偶数”指的是**最终保留编码的最低二进制位为 0**，而不是十进制数值本身是偶数！例如 0.75 恰好落在 0.5（编码 `001`，奇数）与 1（编码 `010`，偶数）的正中，舍入结果应当选编码为偶数的 `1`；同样，1.25 落在 `1`（`010`）与 `1.5`（`011`）的正中，也选 `1`。

七个正中点的最近偶数舍入去向依次为：

$$
\begin{aligned}
&0.25,\ 0.75,\ 1.25,\ 1.75,\ 2.5,\ 3.5,\ 5\\
&\quad\longrightarrow
0,\ 1,\ 1,\ 2,\ 2,\ 4,\ 4.
\end{aligned}
$$

下面这段纯标准库参考枚举全部 16 个 E2M1 编码，并校验中点舍入、正负零符号保留与字节打包。它明确约定“有限输入、最近偶数舍入、越界饱和到 $$\pm 6$$、保留零的符号位”，并直接拒绝 NaN 和 Inf（由于 E2M1 本身无 NaN 编码，不同软件转换器对 NaN 输入的处理策略并不统一）。

<!-- example: nvfp4-mxfp4-e2m1-codes-ties-packing -->
```python
import math

MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def decode4(code):
    if type(code) is not int or not 0 <= code < 16:
        raise ValueError("expected a four-bit code")
    return math.copysign(MAG[code & 7], -1.0 if code & 8 else 1.0)

def encode4(value):
    if not math.isfinite(value):
        raise ValueError("finite input required")
    sign = 8 if math.copysign(1.0, value) < 0 else 0
    magnitude = min(abs(value), MAG[-1])
    # The second key selects the even retained code at an exact midpoint.
    code = min(range(8), key=lambda c: (abs(MAG[c] - magnitude), c & 1))
    return sign | code

def pack4(codes):
    if len(codes) % 2:
        raise ValueError("this reference requires an even logical length")
    for code in codes:
        decode4(code)
    return bytes(codes[i] | (codes[i + 1] << 4)
                 for i in range(0, len(codes), 2))

def unpack4(data):
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError("bytes or bytearray required")
    return [code for byte in data for code in (byte & 15, byte >> 4)]

codes = list(range(16))
assert [encode4(decode4(c)) for c in codes] == codes
assert math.copysign(1.0, decode4(8)) == -1.0
midpoints = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
rounded = [decode4(encode4(x)) for x in midpoints]
assert rounded == [0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0]
assert decode4(encode4(100.0)) == 6.0
assert decode4(encode4(-100.0)) == -6.0
assert decode4(encode4(float.fromhex("0x1.fffffffffffffp+1023"))) == 6.0
packed = pack4(codes)
assert unpack4(packed) == codes
for bad in (float("nan"), float("inf"), -float("inf")):
    try:
        encode4(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("non-finite input was accepted")
try:
    pack4([1, 2, 3])
except ValueError:
    pass
else:
    raise AssertionError("odd length was accepted")
print("values:", [decode4(c) for c in codes])
print("midpoints:", rounded)
print("packed:", packed.hex(" "))
```

最后一行打印 `10 32 54 76 98 ba dc fe`：偶数索引元素放低 4 位（low nibble），奇数索引元素放高 4 位（high nibble）。这与下文引用的 ModelOpt 普通 NV 打包顺序一致，实际对接其他推理核函数时仍需按对应后端的字节布局协议确认。

关于正负零，还要把“格式允许表示”和“具体转换器是否保留”分开看。例如 ModelOpt 0.35.0 的普通 NV 转换路径用 `x < 0` 判断符号，因此输入 `-0.0` 会被编码成 `+0.0`（而负的非零小数舍入到 0 时仍可能保留负号）。上面参考代码直接读取 `copysign` 符号位，因此在 `-0.0` 细节上与该路径有意区分。[固定版本的 NV 转换实现](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)

## 2. 共享 scale 把很小的码本扩展到真实张量

单靠 E2M1 本身，绝对值最大只能表示到 6，远不够覆盖神经网络权重和激活。给每一小块元素配上一个共享的正缩放因子 $$s_g$$ 后，块内元素的重构值变为：

$$
\hat x_i=s_g p_i,
$$

其中 $$p_i$$ 是解码后的 E2M1 实数值（如 `0.5, 1.5, 6`），而非 4 位整数码本身；下标 $$g$$ 标识它所在的微块。例如当 $$s_g=0.125$$ 时，该块内的正数刻度就整体平移缩放为：

$$
0,\ 0.0625,\ 0.125,\ 0.1875,\ 0.25,\ 0.375,\ 0.5,\ 0.75.
$$

同一份 E2M1 编码放在不同 scale 的块里代表不同量级的数值。共享 scale 摊薄了元数据开销，但代价是同块内的所有元素必须共用一套步长——若块内同时混着极大值和极小值，小数值仍会被迫牺牲精度。

正是在**微块大小**和 **scale 编码精度**的权衡上，MXFP4 与 NVFP4 走出了两条清晰路线：

| 对比维度 | MXFP4（OCP v1.0） | NVFP4（本文所用定义） |
| --- | --- | --- |
| 元素编码（payload） | E2M1 | E2M1 |
| 每块元素数（block size） | 32 | 16 |
| 局部块 scale 格式 | E8M0（纯 2 的幂） | E4M3FN（带 3 位尾数） |
| 局部 scale 是否限于 2 的整数次幂 | 是 | 否 |
| 张量级 FP32 全局 scale | 规范不要求 | 额外配备 1 个 |
| 完整块均摊成本 | 4.25 bit/元素 | 4.5 bit/元素（另计全局 scale） |

**MXFP4 的 E8M0 scale**：8 位全留给无符号指数（偏置 127，硬件文档亦常称 `UE8M0`），没有符号位也没有尾数位。有限编码 $$c\in\{0,\ldots,254\}$$ 严格对应 2 的整数次幂：

$$
s_g=2^{c-127}.
$$

编码 255 表示 NaN，且没有 0 与 Inf——注意编码 0 代表极小的正数 $$2^{-127}$$，而不是 scale 等于 0（全零块用合法正 scale 配全零 payload 即可准确表达）。E8M0 的优势是动态范围极大、乘缩放只需移位/加指数，缺点是相邻两档 scale 之间跨度高达 2 倍，量化步长较粗。[OCP 第 5.2 节表 1 与第 5.4.1 节表 7](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

**NVFP4 的“两级缩放”**：每 16 个元素配一个 8 位 **E4M3FN** 局部 scale，同时整个张量再配一个 **FP32 全局 scale**。为什么需要两级？E4M3FN 带有 3 位尾数，能表达 `0.625`、`0.875` 等更精细的非 2 幂缩放值，大幅降低块级缩放误差；但它的正有限动态范围远比 E8M0 窄（最大值为 448，最小正非正规数为 $$2^{-9}$$；注意本文采用 E4M3FN，区别于 E4M3FNUZ 变体，详见 [FP8 格式篇]({% post_url 2026-03-01-fp8-formats-scaling-llm-inference %})）。加入张量级 FP32 scale，就是先在全局把不同数量级的张量拉进 E4M3FN 最舒适的工作区间，再由局部 E4M3FN scale 做精细微调。[NVIDIA 对两级缩放的说明](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

需要保持直觉清醒的是：更小的块（16 vs 32）与带尾数的局部 scale 显著提升了拟合局部分布的自由度，但最终误差由“scale 自身舍入”与“块内 E2M1 舍入”共同决定，并非对任意张量都必然严格碾压。

![MXFP4 与 NVFP4 微块粒度、Scale 编码及两级缩放结构对比图](/assets/images/diagrams/mxfp4-vs-nvfp4-microblock-scaling.svg){: width="960" height="540" loading="lazy" decoding="async"}

> **图注**：以同等 32 个 4-bit E2M1 元素对比两种微块浮点结构：左侧 MXFP4 将 32 个元素归为 1 块，共享 1 个纯 2 的幂 E8M0 局部 scale（无张量级全局 scale，主体 4.25 bit/元素）；右侧 NVFP4 细分为 2 个 16 元素微块，各配 1 个带 3 位尾数的 E4M3FN 局部 scale，并在顶部叠加 1 个张量级 FP32 全局 scale $$a$$ 构成两级分层缩放（主体 $$4.5+32/T$$ bit/元素）；底部列出共享的 E2M1 非均匀正幅值刻度及第 4 节缩放误差对照。

## 3. NVFP4 的两个 scale 怎样完成一次量化

以固定版本 ModelOpt 0.35.0 的普通权重路径为例，看清两级 scale 是如何一步步算出来的。记整个张量的最大绝对值为 $$A$$，第 $$g$$ 个 16 元素块的最大绝对值为 $$A_g$$。在各中间量均有限且严格为正的前提下，其基于最大值（max-based）的两级编码流程如下：

$$
a=\frac{A}{6\cdot448},
\qquad
b_g^\star=\frac{A_g}{6a},
\qquad
b_g=Q_{\mathrm{E4M3}}(b_g^\star).
$$

这里的分母 $$6\cdot448=2688$$ 并非凭空冒出的魔法数：E2M1 最大幅值是 6，E4M3FN 最大有限值是 448，把张量最大值 $$A$$ 除以 $$6\cdot448$$ 得到张量级**反量化 scale $$a$$**，恰好能让张量里最大的那个块把理想局部 scale $$b_g^\star$$ 顶到 448 上限，把 E4M3FN 的正数动态范围吃干榨净，其余较小的块再按比例向下落入 E4M3FN 区间内。

随后，必须先将理想局部 scale $$b_g^\star$$ 量化成真实可存储的 E4M3FN 数值 $$b_g$$，再用真实的组合缩放因子 $$a b_g$$ 去量化块内元素：

$$
p_i=Q_{\mathrm{E2M1}}\left(\frac{x_i}{ab_g}\right),
\qquad
\hat x_i=ab_gp_i.
$$

这一顺序非常关键：如果编码元素时误用了未舍入的理想 $$b_g^\star$$，解码时却乘上舍入后的 $$b_g$$，就会引入系统性尺度偏差。[ModelOpt 0.35.0 的 NVFP4QTensor](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)

阅读不同代码库时还要留意一个常见命名反转——**互为倒数的全局 scale**。例如同版本 GEMM 核函数入口里的 `global_scale` 定义为编码乘子（即 $$a$$ 的倒数）：

$$
\gamma=\frac{6\cdot448}{A}=\frac1a.
$$

相应地，矩阵乘法末尾用来还原输出尺度的乘子则是：

$$
\alpha=\frac1{\gamma_X\gamma_W}=a_Xa_W.
$$

因此看到代码里写“乘 `global_scale`”或“除反量化 scale”，先看定义再对照，二者往往只是同一个缩放因子的互逆写法。[固定的 nvfp4_gemm.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/backends/nvfp4_gemm.py)

### 零与极小数需要独立的数值合同

工程实现必须专门处理零与极小数值，避免触发 $$0/0$$：
- 对全零张量，可直接约定 $$a=1$$、所有 $$b_g=1$$、所有 payload 为 0；
- 对非零张量中夹杂的全零块，同样赋予正的局部 scale（如 1）和全零 payload；
- 对非零但数值极小的块，如果理想局部 scale $$b_g^\star$$ 在转成 E4M3FN 时下溢成 0，编码器必须有明确兜底（钳位到最小正 scale 或显式报错拒绝），绝不能继续拿 0 当除数。

下文纯标准库参考采用“全零显式处理、非零 scale 下溢即拒绝”的严格策略，仅接受长度整除 16 的一维完整块，并真实将全局 scale $$a$$ 舍入到 FP32 检查是否有限为正（其余标量算术用 Python 双精度完成）。需要说明，这是独立教学参考的边界约定；ModelOpt 的普通 packed 路径、Triton 伪量化核函数与 TensorRT 后端在零值保护和物理布局上各自存在实现差异。[普通路径](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)、[Triton 路径](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/triton/fp4_kernel.py)

## 4. scale 量化误差会再次改变元素格点

光看公式容易低估局部 scale 舍入的影响。我们构造一个能手算核对的 16 元素块：假设同张量里另有最大值为 2688 的块，于是全局 $$a=2688/(6\cdot448)=1$$；观察当前块（由下面 8 个数重复两次拼成）：

$$
[0,\ 0.3,\ 0.6,\ 0.9,\ 1.2,\ 1.8,\ 2.4,\ 3.6].
$$

它的理想局部 scale 是 $$3.6/6=0.6$$——如果能精确保存 0.6，这 8 个数刚好精准踩在 E2M1 码本的 8 个正刻度上，重建误差几乎为零。可惜 0.6 无法用二进制有限位表示，距离它最近的 E4M3FN 数值是 **0.625**（而最近的 E8M0 2 的幂候选则是 **1**）。一旦 scale 向上舍入，整块的 16 个重构格点就会整体偏移：

| 采用的局部 scale | 前八个元素的重构值 | 块均方误差（MSE） |
| --- | --- | ---: |
| 理想实数 0.6 | 与输入精确一致 | 约 0 |
| E4M3FN 候选 0.625 | `0, 0.3125, 0.625, 0.9375, 1.25, 1.875, 2.5, 3.75` | 0.0053515625 |
| E8M0 候选 1 | `0, 0.5, 0.5, 1, 1, 2, 2, 4` | 0.0575 |

注意这对比的是同一组 16 元素向量在不同 scale 候选下的重建误差（完整 MXFP4 使用的是 32 元素块）。它直观揭示了一个容易被忽视的机制：**scale 本身的量化误差会传导并改写块内每一个元素的可用格点。**

更进一步，**按块最大值直接算出来的合法 E4M3FN scale，也未必是块内最小 MSE 的最优 scale。** 仍取 $$a=1$$，把局部块换成 15 个 `0.4` 配 1 个 `3.6`：

$$
[0.4,\ldots,0.4,\ 3.6].
$$

**默认 max-based 策略**：算得 $$b_g^\star=3.6/6=0.6$$，量化成 E4M3FN 的 `0.625`。此时 15 个 `0.4` 全部被量化为 `0.3125`，`3.6` 重构为 `3.75`，块 MSE 为：

$$
\frac{15(0.3125-0.4)^2+(3.75-3.6)^2}{16}
=\frac{879}{102400}
=0.008583984375.
$$

**换用另一个合法 E4M3FN scale `0.875`**：此时 15 个 `0.4` 改落到 `0.4375`（贴近得多），单个 `3.6` 落到 `3.5`，块 MSE 直接骤降超过 4 倍：

$$
\frac{15(0.4375-0.4)^2+(3.5-3.6)^2}{16}
=\frac{199}{102400}
=0.001943359375.
$$

这很好地划清了**“格式（format）”**与**“编码器（encoder）”**的边界：格式定义了合法码本与 scale 集合，而编码器决定如何在这个合法集合里挑选最合适的 scale（例如快速 max-based 还是更精细的 MSE/激活感知搜索）。下面用纯标准库脚本完整核验上述两级缩放与反例计算。

<!-- example: nvfp4-mxfp4-scales-error-and-encoder -->
```python
import math
import struct

MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def q4(value):
    if not math.isfinite(value):
        raise ValueError("finite normalized payload required")
    magnitude = min(abs(value), MAG[-1])
    c = min(range(8), key=lambda i: (abs(MAG[i] - magnitude), i & 1))
    return c + (8 if math.copysign(1.0, value) < 0 else 0)

def d4(code):
    if type(code) is not int or not 0 <= code < 16:
        raise ValueError("expected a four-bit code")
    return math.copysign(MAG[code & 7], -1.0 if code & 8 else 1.0)

def positive_e4m3(code):
    # Positive finite codes 0..126; 127 is NaN, not a scale candidate.
    if type(code) is not int or not 0 <= code <= 126:
        raise ValueError("positive finite E4M3 code required")
    exponent, fraction = divmod(code, 8)
    return fraction * 2.0**-9 if exponent == 0 else (
        2.0**(exponent - 7) * (1.0 + fraction / 8.0))

E4 = tuple(positive_e4m3(c) for c in range(127))

def scale_code(value):
    if not math.isfinite(value) or value < 0:
        raise ValueError("finite nonnegative scale required")
    # This reference uses nearest-even plus finite saturation.
    value = min(value, E4[-1])
    return min(range(127), key=lambda c: (abs(E4[c] - value), c & 1))

def reconstruct(values, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("positive scale required")
    output = [scale * d4(q4(x / scale)) for x in values]
    if not all(math.isfinite(x) for x in output):
        raise ValueError("reconstruction outside scalar range")
    return output

def mse(left, right):
    if not left or len(left) != len(right):
        raise ValueError("equal nonempty vectors required")
    if not all(math.isfinite(x) for x in [*left, *right]):
        raise ValueError("finite vectors required")
    squared = [(x - y) * (x - y) for x, y in zip(left, right)]
    total = sum(squared)
    if not math.isfinite(total) or any(
            x != y and error == 0 for x, y, error in zip(left, right, squared)):
        raise ValueError("squared error outside scalar range")
    result = total / len(left)
    if total > 0 and result == 0:
        raise ValueError("mean squared error underflow")
    return result

def nv_reference(values):
    if not values or len(values) % 16:
        raise ValueError("nonempty complete 16-element blocks required")
    if not all(math.isfinite(x) for x in values):
        raise ValueError("finite input required")
    amax = max(abs(x) for x in values)
    if amax == 0:
        return 1.0, [scale_code(1.0)] * (len(values) // 16), [
            q4(x) for x in values], list(values)
    try:
        a = struct.unpack("!f", struct.pack("!f", amax / (6 * 448)))[0]
    except OverflowError as exc:
        raise ValueError("global scale outside FP32") from exc
    if not math.isfinite(a) or a <= 0:
        raise ValueError("global scale underflow or overflow")
    scales, codes, output = [], [], []
    for start in range(0, len(values), 16):
        block = values[start:start + 16]
        block_amax = max(abs(x) for x in block)
        c = scale_code(block_amax / (6 * a)) if block_amax else scale_code(1.0)
        b = E4[c]
        if b == 0:
            raise ValueError("nonzero block scale rounded to zero")
        factor = a * b
        block_codes = [q4(x / factor) for x in block]
        rebuilt = [factor * d4(code) for code in block_codes]
        if not all(math.isfinite(x) for x in rebuilt):
            raise ValueError("reconstruction outside scalar range")
        scales.append(c)
        codes.extend(block_codes)
        output.extend(rebuilt)
    return a, scales, codes, output

pattern = [0.0, 0.3, 0.6, 0.9, 1.2, 1.8, 2.4, 3.6] * 2
a, scales, _, output = nv_reference([2688.0] * 16 + pattern)
assert a == 1.0 and E4[scales[1]] == 0.625
for scale, expected in ((0.6, 0.0), (0.625, 0.0053515625), (1.0, 0.0575)):
    error = mse(pattern, reconstruct(pattern, scale))
    assert math.isclose(error, expected, rel_tol=1e-12, abs_tol=1e-28)
    print("scale / MSE:", scale, error)
assert output[16:] == reconstruct(pattern, 0.625)

counterexample = [0.4] * 15 + [3.6]
_, scales, _, output = nv_reference([2688.0] * 16 + counterexample)
default_error = mse(counterexample, output[16:])
alternative_error = mse(counterexample, reconstruct(counterexample, 0.875))
assert E4[scale_code(0.875)] == 0.875
assert math.isclose(default_error, 879 / 102400)
assert math.isclose(alternative_error, 199 / 102400)
assert alternative_error < default_error
assert nv_reference([0.0] * 16)[3] == [0.0] * 16
assert nv_reference([2688.0] * 16 + [0.0] * 16)[3][16:] == [0.0] * 16

bad_cases = ([1.0] * 17, [float("nan")] * 16, [1e-50] * 16,
             [2688.0] * 16 + [1e-10] * 16)
for values in bad_cases:
    try:
        nv_reference(values)
    except ValueError:
        pass
    else:
        raise AssertionError("input outside the reference contract was accepted")
print("max-based / alternative MSE:", default_error, alternative_error)
print("zero, shape and tiny-scale checks: passed")
```

注意测试里刻意借用另一个含 `2688.0` 的块固定出 $$a=1$$，模拟“单个 16 元素块身处大张量之中”的真实场景；如果把孤立小块自己当作整张张量单独重算全局 scale，两级缩放的行为就会完全不同。

## 5. MXFP4 也不是只有一种 scale 选择算法

同样地，MXFP4 里的 E8M0 只规定了合法的 2 的幂 scale 集合，OCP 格式标准刻意将“具体怎么从输入挑出这个 scale”排除在强制范围之外。不同编码器可能做出截然不同的取舍：

**OCP 第 6.3 节推荐转换**：把块内最大绝对值 $$A_g$$ 向下取整到 2 的幂，再除以元素格式中**最大的 2 的幂**（对 E2M1 是 4，而非最大有限值 6）。例如当块最大值 $$A_g=7$$ 时，选出：

$$
s_g=\frac{2^{\lfloor\log_2 7\rfloor}}4
=\frac44=1.
$$

此时最大值 7 除以 1 后超过 E2M1 上限 6，被饱和截断为 6——这种策略偏向保留小数值的精细分辨率，允许极少数峰值发生温和截断（clipping）。[OCP 的范围及转换章节](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

**ModelOpt 0.35.0 普通 MXFP4 packed 路径**：改用向上取整避免溢出的规则（并设置最小指数下限）：

$$
s_g=2^{\lceil\log_2(A_g/6)\rceil}.
$$

面对同样的 $$A_g=7$$，它选出 $$s_g=2$$，把覆盖上限拉宽到 12，彻底避免了截断，但代价是同块内其余元素的量化格点整体变粗一倍。此外，该路径在中点舍入边界上的实现也与本文独立的 RNE 参考略有差异。[固定的 mxfp4_tensor.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/mxfp4_tensor.py)

因此，复现或对比任何 FP4 量化结果，都必须同时报出**格式**与**编码器**：格式划定合法的重建集合，编码器决定落点。即便元素变成了 4-bit 浮点，AWQ 缩放、裁剪搜索和校准集选择依然大有用武之地。

## 6. 分组轴决定 scale 能在矩阵乘里提出多远

微块缩放之所以能在 Blackwell 等新一代硬件上跑出高吞吐，秘诀在于**分组轴与矩阵乘的内积归约维（$$K$$ 维）严格对齐**。

沿用行向量约定 $$Y=XW$$，其中输入 $$X\in\mathbb R^{M\times K}$$（$$M$$ 个 token，$$K$$ 个输入通道）、权重 $$W\in\mathbb R^{K\times N}$$（$$N$$ 个输出通道）。让输入的每一行沿 $$K$$ 维分块，权重的每一列也沿 $$K$$ 维分块，且两者的块边界完全对齐。以 NVFP4 为例，第 $$g$$ 个微块内（$$k\in g$$）的重构值为：

$$
\hat X_{mk}=a_Xb^X_{mg}p^X_{mk},
\qquad
\hat W_{kn}=a_Wb^W_{gn}p^W_{kn},
\quad k\in g.
$$

代入矩阵乘展开单个输出元素 $$\hat Y_{mn}$$，同一微块里的局部 scale 恰好可以提到块内短点积的外面，全局 scale 更是可以直接提到最外层：

$$
\hat Y_{mn}
=a_Xa_W\sum_g
\left(
b^X_{mg}b^W_{gn}
\sum_{k\in g}p^X_{mk}p^W_{kn}
\right).
$$

硬件的软硬协同优势一眼就能看清：Tensor Core 可以在极低位宽下高速算完每个 16 元素（NVFP4）或 32 元素（MXFP4）微块的纯 payload 短点积 $$\sum_{k\in g}p^X_{mk}p^W_{kn}$$，只需每块乘一次局部缩放乘积 $$b^X_{mg}b^W_{gn}$$ 再累加进高精度累加器，最后乘上张量级 $$a_Xa_W$$！

但请注意提取的边界：**局部 scale 只能提到所属微块的短点积外面。** 由于不同微块的缩放乘积 $$b^X_{mg}b^W_{gn}$$ 各不相同，绝不能把某一个块的 scale 错提到整条 $$K$$ 维求和外面（若两边分块大小不一致，则必须按两者的共同细分边界拆开计算）。

举个一眼看穿的算例：设 $$K=32$$ 拆成两个 16 元素微块，两块的纯 payload 点积分别为 `16` 和 `-32`，输入局部 scale 为 `1, 2`，权重局部 scale 为 `0.5, 2`，全局 scale 乘积 $$a_Xa_W=1$$。
- **正确分组加权**：$$1\cdot0.5\cdot16+2\cdot2\cdot(-32)=8-128=-120$$；
- **错误全局提取第一块 scale**：$$0.5\cdot(16-32)=-8$$。

两者的差距早已不是舍入误差，而是彻底算错了公式。MXFP4 的分组点积同理，只是少了最外层的张量级 scale $$a_Xa_W$$。另外，OCP 规范只规定了块内点积与共享 scale 的数学语义，把块内累加精度与加法结合顺序留给硬件实现，因此不同 GPU 核函数与逐元素先反量化再浮点相乘之间可能存在细微浮点尾差。[OCP 第 6.1–6.2 节](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

### 转置不仅改变形状，还可能改变同组元素

因为微块是沿着特定维度切出来的，**先量化再转置**与**先转置再量化**往往会得到完全不同的数值——即一般而言：

$$
Q(W)^T \ne Q(W^T).
$$

举一个真实的 $$32\times 32$$ MXFP4 矩阵反例：令左上角 `W[0][0] = 6.0`，其余全部 1023 个元素都是 `0.3`，按每行 32 元素分组并用 `ceil-power-of-two` 规则选 scale：
- **先按行量化，再转置**：考察最终结果的位置 `[0, 1]`（它来自原矩阵第 1 行第 0 列）。原第 1 行全是 `0.3`，没有异常值，选出极精细的 scale $$2^{-4}=0.0625$$，归一化后 `0.3/0.0625 = 4.8` 就近舍入为 `4`，最终重构为 **0.25**；
- **先转置，再按行量化**：转置后，该元素落进了包含左上角 `6.0` 的新第 0 行，被迫与 `6.0` 共享粗 scale `1.0`，归一化后 `0.3/1.0 = 0.3` 舍入为 `0.5`，最终重构为 **0.5**！

差异源自“谁和 6.0 分在同一块”。因此遇到反向传播或矩阵转置消费低比特张量时，只转置 payload 字节而不重新匹配分组轴和 scale 就会算出错误结果。这也解释了工程里的一个高频 bug：PyTorch 权重按 $$N\times K$$ 存储时，沿最后一维分组正好对应数学权重 $$K\times N$$ 的每列 $$K$$ 分组；但如果代码随手写 `tensor.view(-1, G)` 展平切块，只有在每行宽度 $$K$$ 严格整除 $$G$$ 时才不会发生跨行拼块——光检查“总元素数能整除 $$G$$”远远不够。

下面的 `mx_scale` 用 `math.frexp` 精确定位二进制指数并直接比对阈值 $$6\cdot2^e$$，避免 `math.log2` 在边界附近因浮点舍入误落回整数，并对所需 scale 超出 E8M0 最大有限值 $$2^{127}$$（即 $$A_g > 6\cdot 2^{127}$$）的输入直接报错拒绝（独立 CPU 参考，用于校验分组点积、转置反例与字节预算）。

<!-- example: nvfp4-mxfp4-groups-transpose-and-byte-budget -->
```python
import math

MAG = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

def qdq4(value):
    if not math.isfinite(value):
        raise ValueError("finite payload required")
    magnitude = min(abs(value), MAG[-1])
    code = min(range(8), key=lambda c: (abs(MAG[c] - magnitude), c & 1))
    return math.copysign(MAG[code], value)

def mx_scale(amax):
    if not math.isfinite(amax) or amax < 0:
        raise ValueError("finite nonnegative maximum required")
    if amax == 0:
        return 1.0
    exponent = max(-127, math.frexp(amax)[1] - 3)
    if amax > 6.0 * 2.0**exponent:
        exponent += 1
    if exponent > 127:
        raise ValueError("E8M0 range exceeded")
    return 2.0**exponent

def mx_rows(matrix):
    # Independent RNE reference, not a bit-exact ModelOpt exporter.
    if not matrix or not matrix[0] or len(matrix[0]) % 32:
        raise ValueError("complete row-wise groups of 32 required")
    width = len(matrix[0])
    if any(len(row) != width for row in matrix):
        raise ValueError("rectangular matrix required")
    if not all(math.isfinite(x) for row in matrix for x in row):
        raise ValueError("finite matrix required")
    output = []
    for row in matrix:
        rebuilt = []
        for start in range(0, width, 32):
            block = row[start:start + 32]
            amax = max(abs(x) for x in block)
            scale = mx_scale(amax)
            rebuilt.extend(scale * qdq4(x / scale) for x in block)
        output.append(rebuilt)
    return output

def transpose(matrix):
    if not matrix or not matrix[0] or any(
            len(row) != len(matrix[0]) for row in matrix):
        raise ValueError("nonempty rectangular matrix required")
    return [list(column) for column in zip(*matrix)]

weight = [[0.3] * 32 for _ in range(32)]
weight[0][0] = 6.0
first_quantize = transpose(mx_rows(weight))
first_transpose = mx_rows(transpose(weight))
assert first_quantize[0][1] == 0.25
assert first_transpose[0][1] == 0.5
print("transpose counterexample:", first_quantize[0][1], first_transpose[0][1])

group_size = 16
px, pw = [1.0] * 16 + [2.0] * 16, [1.0] * 16 + [-1.0] * 16
bx, bw = [1.0, 2.0], [0.5, 2.0]
ax, aw = 0.5, 2.0
group_dots = [sum(px[k] * pw[k] for k in range(g * 16, (g + 1) * 16))
              for g in range(2)]
group_result = ax * aw * sum(bx[g] * bw[g] * group_dots[g] for g in range(2))
direct_result = sum((ax * bx[k // group_size] * px[k]) *
                    (aw * bw[k // group_size] * pw[k]) for k in range(32))
wrong_result = ax * aw * bx[0] * bw[0] * sum(group_dots)
assert group_result == direct_result == -120.0
assert wrong_result == -8.0
print("group / direct / wrong dot:", group_result, direct_result, wrong_result)

def storage_bytes(elements, group_size, global_bytes):
    if (type(elements) is not int or elements <= 0 or
            type(group_size) is not int or group_size not in (16, 32) or
            type(global_bytes) is not int or global_bytes < 0 or
            elements % group_size):
        raise ValueError("this budget requires complete blocks")
    return elements // 2 + elements // group_size + global_bytes

mx_bytes = storage_bytes(1024, 32, 0)
nv_bytes = storage_bytes(1024, 16, 4)
assert (mx_bytes, nv_bytes) == (544, 580)
assert storage_bytes(16, 16, 4) == 13
print("1024 elements, MX / NV bytes:", mx_bytes, nv_bytes)
print("isolated 16-element NV tensor, bits/value:", 13 * 8 / 16)
```

## 7. 格式正确不等于字节可以交给任意内核

E2M1 定义了单个 4-bit 怎样解码，微块格式定义了哪些元素共享 scale，但这两者都没有规定这些字节在 GPU 显存里怎么排布。OCP 规范明确将“数值格式”与“物理内存布局”解耦：scale 既可以和 payload 交错紧挨着存，也可以单独拆到另一块连续缓冲区（buffer）里。[OCP 第 5.1 节](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)

即便是同一种 NVFP4 格式，普通参考打包和 TensorRT 引擎所需的 scale 缓冲区排布（swizzle/tile 布局）也常常不同——固定版 ModelOpt 在解码 TensorRT 布局的权重时，就必须额外经过专门的 scale 布局重排函数。因此对接真实推理引擎时，调对 payload 的高低半字节顺序只是第一步，scale 的排布顺序、分组轴、张量维度以及核函数分块（tile）对齐要求必须全部吻合。[NVFP4QTensor 的 TensorRT 分支与解码](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)

处理不整除块大小的尾部维度（padding）同样不能大意：如果导出时沿每行末尾补齐零元素，解码时必须先按补齐后的完整块形状还原，再逐行切片裁回原始逻辑宽度；仅仅把原始形状记在元数据里然后直接 `reshape`，并不会自动剔除夹在行尾的补齐元素。本文参考函数因此显式拒绝不完整块与奇数打包长度，聚焦于清晰呈现核心算术规则。

此外，硬件具备 FP4 Tensor Core 也不等于高层调用自动命中了原生 FP4 指令。以固定版本 ModelOpt 0.35.0 为例，其 NVFP4 GEMM 入口会依次检查后端可用性、GPU 架构、`RealQuantLinear` 模块配置与 `block16` 配方，且该版本入口要求输入第二维为 64 的倍数、权重第一维为 32 的倍数（这是该特定软件入口的准入条件，具体约束随算子库版本而异）。排查是否真正走上硬件加速路径时，必须核对入口条件与实际 kernel trace，而不是只看张量标注的 dtype。[固定 GEMM 入口检查](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/backends/nvfp4_gemm.py)

回看上一篇 [QServe 的 W4A8]({% post_url 2026-09-06-w4a8-progressive-quantization-kernel %})，对比会更加清晰：W4A8 用 4-bit 整数存权重，在寄存器里还原成 INT8 后调用 INT8 Tensor Core；而 MXFP4 / NVFP4 的 E2M1 payload 加硬件微块缩放属于一套全新的低比特浮点算子体系。同样是 4-bit 存储，背后的数值语义和计算指令大相径庭。

## 8. 四位 payload 的实际成本不止四位

最后把字节账单算透明。设一个张量共有 $$T$$ 个元素且全部由完整微块构成，暂不计内存对齐和文件头开销。

**MXFP4 主体成本**：每 32 个元素多出 1 字节 E8M0 scale：

$$
4T+8\frac T{32}
=4.25T\ \mathrm{bits}.
$$

**NVFP4 主体成本**：每 16 个元素多出 1 字节 E4M3FN scale，再加整个张量 1 个 32-bit FP32 全局 scale：

$$
4T+8\frac T{16}+32
=4.5T+32\ \mathrm{bits},
\qquad\text{均摊每元素}\ 4.5+\frac{32}{T}\ \mathrm{bits}.
$$

用前文代码算出的具体数字对比最直观：
- 含 1024 个元素时，MXFP4 主体占 **544 字节**，NVFP4 主体占 **580 字节**；
- 若是一个仅含 16 个元素的孤立 NVFP4 张量，需要 8 字节 payload + 1 字节块 scale + 4 字节全局 scale = **13 字节**，均摊高达 **6.5 bit/元素**。张量越大，4 字节全局 scale 越容易摊薄到几乎忽略不计，但每块 0.5 bit/元素的局部 E4M3FN scale 成本始终存在。

如果矩阵尺寸 $$R\times K$$ 的宽度 $$K$$ 不能整除 $$G$$，采用逐行末尾补齐布局时，需要的实际块数是 $$B=R\lceil K/G\rceil$$（而不是先展平再算的 $$\lceil RK/G\rceil$$）。计入完整块的 payload 与局部 scale，主体字节数为 $$B(G/2+1)$$（NVFP4 再加 4 字节全局 scale）。例如 2 行、每行 17 个元素，按 NVFP4 的 $$G=16$$ 逐行补齐共需 4 块（每行 2 块），主体占 $$4\times(8+1)+4=40$$ 字节。

核算真实部署显存时，还要在主体字节之外留出尾部 padding、scale 重排对齐、文件头、未量化层以及运行时工作区的预算。另外顺带留意一个数值边界：虽然 E8M0 的最大有限 scale 高达 $$2^{127}$$，但它乘上 E2M1 最大幅值 6 会得到 $$6\times2^{127}=1.5\times2^{129}$$，已经超出了标准 FP32 的最大有限表示范围（约 $$3.4\times10^{38}<2^{128}$$）。OCP 规范将该类反量化上溢列为实现定义行为，工程解码时需警惕这一边界。

总结来看，MXFP4 与 NVFP4 的本质不是“用 4-bit 浮点数硬替换 FP16”，而是由**非均匀 E2M1 码本、微块共享缩放与 $$K$$ 维分组矩阵乘**共同拼成的张量表示体系：格式划定可表达的值域，编码器决定逼近原值的策略，物理布局与硬件核函数决定它能否跑出真实加速。本文的标准库程序验证了其中的数值编码、反例与字节账单（不替代官方 Torch/CUDA 后端与 GPU 实测）；若想进一步了解微块浮点格式在 KV Cache 中的应用，可以继续阅读 [NVFP4 KV Cache 专题]({% post_url 2026-09-26-nvfp4-kv-cacheblackwell %})。

## 参考资料

- [OCP Microscaling Formats (MX) Specification v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf)，§5.1、§5.2 表 1、§5.3.3 表 5、§5.4.1 表 7 与 §6.1–6.3。
- [NVIDIA Developer Blog: Introducing NVFP4 for Efficient and Accurate Low-Precision Inference](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)，NVFP4 两级缩放与 Blackwell 格式背景。
- NVIDIA Model-Optimizer 0.35.0 固定版本参考实现：[nvfp4_tensor.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py)、[mxfp4_tensor.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/mxfp4_tensor.py)、[fp4_kernel.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/triton/fp4_kernel.py) 与 [nvfp4_gemm.py](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/backends/nvfp4_gemm.py)。
