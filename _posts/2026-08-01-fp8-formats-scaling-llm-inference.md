---
layout: post
title: "FP8 推理：E4M3、E5M2、Scale 与 Tensor Core 到底怎样配合"
subtitle: "分清权重存储、Activation 量化、GEMM、KV Cache 与通信的五条低精度路径"
date: 2026-08-01 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 30
technology_year: 2022
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

在工程讨论中，“这个模型用了 FP8”其实可能指向五件截然不同的事：权重文件以 FP8 存储、加载时把 BF16 权重在线转成 FP8、线性层矩阵乘（GEMM）同时用 FP8 权重和激活值（activation）、推理阶段的 KV Cache 以 FP8 存放，或者跨卡通信的激活值用 FP8 传输。这五条路径节省的硬件资源、所需的缩放参数（scale）、数值风险和底层算子（kernel）各不相同。

真正落地一条 FP8 执行链，远不只是把数据类型标签从 `bf16` 改成 `float8`，而是走完六个连续环节：

```text
high-precision tensor
  → choose scale from its distribution
  → scale and cast to an FP8 encoding
  → run a supported low-precision operation
  → accumulate / output in a chosen precision
  → preserve or update scale metadata
```

这条链路里任何一环断掉，预期收益都会缩水：若 FP8 矩阵乘悄悄回退成 BF16 计算，或者在热路径上反复来回转换，往往只剩下显存容量收益而没有算力提速；若 scale 粒度过粗，还会带来明显的质量退化。需要注意的是，主动让乘加累加器、最终输出或对数值敏感的算子保持较高精度属于正常的混合精度设计，与意外回退不同。

为确保讨论边界清晰，本文的数值格式定义遵循原始 FP8 论文中的 E4M3（常见类型名为 `E4M3FN`）与 E5M2 标准；涉及具体软件实现与默认配置（recipe）时，均以固定版本 **Transformer Engine v2.3** 为例，不同低精度库的细节约定可能有所差异。

## 8 个 Bit 怎样分配

常见的 FP8 分为两种编码：**E4M3** 与 **E5M2**。命名方式一目了然：`E` 表示指数位（exponent bits）数量，`M` 表示小数/尾数位（mantissa / fraction bits）数量，再加上最前面的 1 个符号位（sign bit），刚好凑齐 8 bit。和 IEEE 754 浮点数一样，正规数（normal）有效位中隐含的前导 `1` 不额外占用这 3 位或 2 位尾数空间。

```text
E4M3: sign 1 + exponent 4 + mantissa 3 = 8 bits
E5M2: sign 1 + exponent 5 + mantissa 2 = 8 bits
```

两者的动态范围与精度取舍如下表所示：

| 格式 | 指数偏置（bias） | 最大有限绝对值 | 最小正规数 | 最小正非正规数（subnormal） | 特殊值 |
| --- | ---: | ---: | --- | --- | --- |
| E4M3FN | 7 | 448 | $$2^{-6}$$ | $$2^{-9}$$ | 正负零、NaN，没有 Inf |
| E5M2 | 15 | 57,344 | $$2^{-14}$$ | $$2^{-16}$$ | 正负零、NaN、正负 Inf |

怎么从位域直接算出表里的数字？记符号位为 $$S\in\{0,1\}$$、指数域整数为 $$e$$、尾数域整数为 $$f$$、尾数位数为 $$m$$、指数偏置为 $$b$$：

- **正规数（$$e>0$$）**：数值为 $$(-1)^S 2^{e-b}(1+f/2^m)$$；
- **非正规数（subnormal，$$e=0$$）**：取消隐含前导 1，改用 $$(-1)^S 2^{1-b}(f/2^m)$$，从而在接近 0 的区间继续细分，只是相对精度随数值变小逐步降低。

代入这套公式，表中关键边界立刻清晰起来：

- **E4M3FN** 放弃了无穷大（Inf），仅保留 $$e=15, f=7$$ 表示 NaN，因此 $$e=15, f=6$$ 仍是合法有限数，最大值为 $$2^{15-7}\times(1+6/8)=256\times 1.75=448$$；最小正非正规数为 $$2^{1-7}\times(1/8)=2^{-9}$$。
- **E5M2** 与标准 IEEE 754 风格更接近，将 $$e=31$$ 整体留给 Inf（$$f=0$$）和 NaN（$$f\ne 0$$），因此最大有限数落在 $$e=30, f=3$$，即 $$2^{30-15}\times(1+3/4)=57{,}344$$；最小正非正规数为 $$2^{1-15}\times(1/4)=2^{-16}$$。[FP8 原论文 §3、表 1](https://arxiv.org/html/2209.05433v2#S3)

实战中还要特别留意类型后缀：`FN` 表示仅有限值加 NaN（无 Inf），而 `E4M3FNUZ` 中的 `UZ` 表示无负零（Unsigned Zero），其指数偏置变为 8，编码解释与 `E4M3FN` 完全不同；E5M2 同样存在 FNUZ 变体。即便 `E` 与 `M` 位数相同，不同后缀的字节含义仍不可混用。[ONNX float8 定义](https://onnx.ai/onnx/technical/float8.html#e4m3fnuz-and-e5m2fnuz)

对比常见的 16-bit 浮点格式：BF16 拥有 8 位指数、7 位尾数；FP16 拥有 5 位指数、10 位尾数。FP8 把总位宽砍半，无论是范围还是有效精度都明显收窄，因此几乎无法脱离外部 scale 直接覆盖任意 Transformer 张量。

在分工上，**E4M3 精度更高，E5M2 范围更宽**。在 Transformer Engine v2.3 中，`DelayedScaling` 与 `Float8CurrentScaling` 默认启用混合模式（hybrid）：前向传播的相关 FP8 张量用 E4M3 保精度，反向梯度用 E5M2 防溢出；而同版本的 `MXFP8BlockScaling` 则默认统一使用 E4M3。[固定版本 recipe 定义](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/common/recipe/__init__.py)

对于纯推理场景，不存在动态范围剧烈波动的反向梯度，E5M2 往往因尾数过少而损失过多精度，因此通常优先考察 E4M3，具体仍需结合张量分布与硬件 recipe 选型。

## FP8 与 INT8 的根本差异

为什么有了 INT8 还要引入 FP8？最根本的差别在**数轴的刻度排布**。

对称 INT8 是一把等距刻度尺，无论数值多大，相邻格点间隔都是固定的 $$s$$：

```text
..., -2s, -s, 0, s, 2s, ...
```

FP8 则更像一把**对数刻度尺**：靠近 0 的区域格点极其致密，绝对值越大，相邻可表示值的间距按指数级拉宽。它能让单个 8-bit 编码跨越多个数量级，避免小值被统一的大步长抹平；代价是仅有 2～3 位尾数，同一数量级内的舍入误差（rounding error）比同范围的 INT8 更粗。

尽管刻度排布不同，两者在工程上通常都需要**外部 scale**：

```text
INT8 code + scale
FP8 code + scale
```

这里有一个常见直觉误区：以为 FP8 自带指数位就不再需要 scale。实际上，外部 scale 负责把当前张量的整体幅值“搬移”到 FP8 的最佳可表示区间内，内部指数位再负责刻画张量内部各个元素之间的数量级差异。关于整数等距格点与舍入规则，可以对照 [量化数值基础]({% post_url 2026-10-15-quantization-numerical-foundations %})。

## Scale 怎样把 Tensor 塞进 E4M3

设原高精度张量为 $$X$$，目标 FP8 格式的最大有限绝对值为 $$F_{\max}$$，选定正缩放因子 $$s>0$$。将张量映射到 FP8 编码的流程可写为：

$$
X_{\mathrm{fp8}}=\operatorname{cast}_{\mathrm{fp8}}
\left(\operatorname{clip}\left(\frac{X}{s},-F_{\max},F_{\max}\right)\right)
$$

反量化重建则直接乘回 $$s$$：

$$
\hat{X}=sX_{\mathrm{fp8}}
$$

以 E4M3FN（$$F_{\max}=448$$）为例，若统计当前张量的绝对最大值（absmax）：

$$
a_{\max}=\max\lvert X\rvert
$$

最直接的 scale 取法是让最大值刚好对齐格式上界：

$$
s=\frac{a_{\max}}{F_{\max}}
$$

这一公式适用于有限输入且 $$a_{\max}>0$$ 的情形。对于全零张量或全零分块，应显式返回全零编码并赋予合法正 scale（例如 $$s=1$$），避免触发除零；若出现 NaN 或 Inf，则按具体 recipe 报错或传播。生产实现通常还会在该公式基础上叠加安全余量（margin）、2 的幂取整、历史统计、截断（clipping）以及分布式 amax 归约。另外请留意方向约定：本文的 $$s$$ 是反量化乘子，部分框架保存的是其倒数 $$1/s$$，接入前务必核对。

本文算例在转换时约定采用“最近偶数舍入（RNE）”并将有限越界值饱和到 $$\pm F_{\max}$$。需要注意的是，饱和行为属于显式转换策略，由具体指令参数决定——即便 E4M3FN 没有 Inf，底层转换也不会自动一律饱和，例如 CUDA Math API 12.8 的 FP8 转换接口就需要调用方显式指定 saturation 选项。[CUDA 12.8 转换接口](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html)

选择 scale 的核心权衡落在两个边界上：**scale 偏小**会导致大值饱和失真；**scale 偏大**则会把小值压进非正规数区间，逐步损失有效位甚至直接下溢归零。反过来说，只要缩放前后的数值始终停留在正规数范围内，单凭“缩放后数值变小了”并不会让相对精度变差——这一点正是下面分析缩放粒度的关键。

## Per-tensor Scaling 的优点与问题

**Per-tensor scaling（逐张量缩放）**让整张张量共用同一个 FP32 scale：

```text
X_fp8[n, h] + one scale
```

它的优势很直观：元数据极少，矩阵乘和通信接口都很简洁。但风险也同样明显：只要张量里出现一个极大异常值（outlier），就会把全局 scale 顶得很高，迫使其他正常小值跌破下溢边界。

不过，FP8 的这种“异常值效应”与 INT8 有本质区别，必须把**正常数区间的精度不变性**和**跨区间的下溢归零**分开理解：

- **正规数区间内，2 的幂缩放不增加精度**：对于 E4M3 正规数，在同一倍频区间 $$[2^j,2^{j+1})$$（$$j$$ 为去除偏置后的真实指数）内，相邻格点间距恒为 $$2^{j-3}$$，相对精度完全由 3 位尾数决定。只要缩放前后都没有触碰上溢或下溢边界，乘以 $$2$$ 的整数次幂只会平移指数位，不会多出任何有效精度。例如按最近偶数舍入，$$1.1$$ 直接转 E4M3 得到 $$1.125$$；先乘 $$256$$ 把 $$281.6$$ 舍入成 $$288$$，再除以 $$256$$，结果依然是 $$1.125$$。把正规数从“约 1”搬到“约几百”的编码区，并不会带来额外有效位数（非 2 的幂缩放虽可能改变舍入落点，但同样没有提升有效位数的保证）。
- **真正致命的是下溢归零**：构造一个明确算例——主体数值约为 $$10^{-4}$$，张量中混入一个 $$400$$ 的 outlier。按最大值取 $$s=400/448\approx 0.893$$ 后，主体被缩放为 $$1.12\times10^{-4}$$。对照 E4M3FN 格式表，其最小正规数是 $$2^{-6}\approx 1.56\times 10^{-2}$$，最小正非正规数是 $$2^{-9}\approx 1.95\times 10^{-3}$$，舍入到零的半步阈值则是 $$2^{-10}\approx 9.77\times 10^{-4}$$。由于 $$1.12\times10^{-4}$$ 远小于该阈值，整个主体会被直接压成 `0`。一旦把这些小值拆出来赋予独立 scale，它们就能重新回到正规数区间内准确表示。这才是细粒度缩放真正发挥威力的机制。[FP8 论文，表 1](https://arxiv.org/html/2209.05433v2#S3)

Per-tensor 适合分布平稳、异常值可控的张量，也是各类硬件与算子库最先完备支持的方案。需要顺带说明：这里的“per-tensor”指的是单个线性层的某一权重或激活张量，模型内不同层的量级差异仍由各自的独立 scale 分别刻画。

## Per-channel 与 Block Scaling

为了打破极值对全局范围的牵制，可以把共享同一把 scale 的范围逐级缩小：

```text
per-tensor:  one scale for X
per-channel: one scale for each row/column
per-block:   one scale for each fixed-size block
```

对每个分块（block）$$g$$，按块内绝对最大值 $$a_g$$ 独立定标：

$$
s_g=\frac{a_g}{F_{\max}}
$$

细粒度缩放能够有效隔离局部异常值（特别是避免上面那种整片下溢归零）；具体到单个张量的最终误差是否降低，仍取决于选定的 scale 和舍入落点。相应地，系统需要承担更多元数据存储、scale 搬运广播，以及块轴向与多卡分片（shard）、底层 kernel 布局之间的严格对齐。

在工程落地时，“block scaling”本身也有多种不同规格。以 Transformer Engine v2.3 内置的三种方案为例：

| Recipe | 共享尺度的范围 | Scale 表示 | 核心差异 |
| --- | --- | --- | --- |
| `Float8CurrentScaling` | 整个张量 | 高精度 scale | 使用本轮实时统计计算范围 |
| `Float8BlockScaling` | 1×128 或 128×128 分块 | FP32 容器，默认约束为 2 的幂（可放宽） | 不同于 MX 的 32 元素微块格式 |
| `MXFP8BlockScaling` | 沿指定轴连续 32 个元素 | E8M0（8 位纯指数，专表 2 的幂） | 分块方向与归约轴、转置表示强绑定 |

可见，普通 block FP8 与 MXFP8 虽然数据主体同为 8-bit 编码，但 scale 格式、分块尺寸和内存布局完全不同，不能直接互换。此外，按行分组与按列分组会对同一矩阵产生不同的量化结果；因此当计算需要同时用到某矩阵及其转置时，该版本会直接从原始高精度张量分别沿两个方向量化，而不会先把低精度结果转置后再做二次量化（否则第一轮已经下溢丢失的信息永远无法恢复）。[TE v2.3 recipe 定义](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/common/recipe/__init__.py)

## Current Scaling

选定空间粒度之后，下一个问题是**时间维度**：scale 是在本轮计算前现算，还是沿用历史统计？这就是 Current Scaling 与 Delayed Scaling 的分野。

Current scaling（即时缩放）在使用张量的当步实时扫描绝对最大值 $$a_{\max}$$ 并计算 scale：

```text
X
  → reduce amax(X)
  → compute scale
  → cast FP8
  → GEMM/communication
```

它的优势是 scale 紧跟当前批次数据，不会因沿用过期范围而截断本轮极值。代价在于 `amax` 归约排在类型转换之前，需要先扫一遍张量拿到统计值；它给关键路径带来多大额外耗时，取决于能否与前序算子（如 LayerNorm 或激活函数）融合成单个 kernel。

在多卡分布式场景下，是否跨卡同步统计也要按需设计：若多个计算进程（rank）需要共享同一把量化尺子，就在约定的通信组内同步归约 `amax`；若每个分片（shard）带着局部 scale 交给下游消费，则可以省去跨卡同步。关键在于把“数据由谁重建、scale 如何传递”写进接口契约。

## Delayed Scaling

Delayed scaling（延迟缩放）把统计与使用错开一步：本轮直接用历史统计推算出的旧 scale 做转换，同时顺手记录本轮的 `amax`，留给下一步更新。

```text
step t:
  quantize with scale derived from history up to t-1
  record amax_t for a later scale update

step t+1:
  use updated scale
```

记当前步为 $$t$$、历史窗口长度为 $$h$$，下一步的 scale 由历史聚合函数 $$f$$（例如窗口最大值、最近值或其他平滑规则）决定：

$$
s_{t+1}=\frac{f(a_t,a_{t-1},\ldots,a_{t-h+1})}{F_{\max}}
$$

这样一来，本轮转换不必先等本轮 `amax` 算完才开工，更容易与主计算流水化（当然，统计与更新步骤依然需要执行，实际能否异步隐藏取决于框架调度）。它的风险主要来自**分布突变**：当数据幅度突然跳升时，沿用旧 scale 会触发严重饱和；反过来，一旦某个异常大值落入窗口最大值记录，即使后续数据恢复平稳，过大的历史 scale 也会持续拖累小值分辨率。

用一组具体数字看分布突变的代价（忽略安全余量等附加规则）：假设历史 `amax` 为 $$1$$，旧反量化 scale 为 $$1/448$$；下一轮输入中突然出现 $$10$$：

| 缩放策略 | 本轮使用的 scale | 10 缩放后的值 | 饱和并重建后的值 |
| --- | --- | ---: | ---: |
| 沿用历史范围（Delayed） | $$1/448$$ | 4480，饱和为 448 | 1 |
| 实时计算范围（Current） | $$10/448$$ | 448 | 10 |

这个例子隔离了范围失配带来的截断风险，适用于理解边界行为——当数据分布稳定时，delayed scaling 同样能够给出准确重建；真正需要警惕的是跨步剧烈跳变以及过期异常值在历史窗口中的滞留效应。

在 Transformer Engine v2.3 中，`DelayedScaling` 支持窗口最大值、最近值或自定义聚合策略；其 `reduce_amax` 默认在指定的 FP8 通信组内同步，也允许关闭以保留各 rank 的局部状态。历史窗口长度、同步组以及 checkpoint 中的历史状态，共同构成了可复现的 recipe。[固定版本 DelayedScaling](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/common/recipe/__init__.py)

需要留意训练与推理的分布差异：在线推理请求的输入分布会随租户、模态和 prompt 风格剧烈切换，训练阶段表现稳定的 delayed recipe 并不能直接照搬到线上激活值。

## Weight Scale 与 Activation Scale 生命周期不同

谈完缩放算法，还要分清**权重与激活的生命周期**。

模型权重在推理期间固定不变。训练后量化（PTQ）产生的权重 scale 可以离线算好，直接随 checkpoint 一起保存发布：

```text
W_fp8 + scale_W
```

激活值则随每个请求和批次实时变化，获取其 scale 通常有三条路线：

1. **静态校准（static calibration scale）**：部署前用代表性样本离线估定，线上零归约开销，但依赖校准集覆盖线上分布；
2. **在线即时计算（current scale）**：每步按当前张量实时算 `amax`，适应流量变化，但引入归约/转换耗时，并需配合 CUDA Graph 状态管理；
3. **历史延迟估计（delayed/history scale）**：运行中持续维护历史统计窗口，避开当步同步等待，但对输入分布跳变更敏感。

因此，“checkpoint 权重已经是 FP8”只说明磁盘与显存中的权重完成了低精度存储，激活值究竟保持 BF16 还是同样量化为 FP8 送入 Tensor Core，完全取决于推理运行时的配置与内核。

## 一次 FP8 GEMM 的完整精度契约

现在把权重与激活一起送进一次线性层矩阵乘（GEMM）：

$$
Y=XW
$$

先看最简单的 per-tensor 标量缩放情形：若 $$X\approx s_x X_8$$、$$W\approx s_w W_8$$，两个标量尺度可直接提到矩阵乘之外：

$$
Y\approx s_x s_w (X_8 W_8)
$$

再推广到更常用的行列粒度。沿用本系列矩阵约定：设输入 $$X\in\mathbb{R}^{M\times K}$$（$$M$$ 为本批 token 行数，$$K$$ 为输入与归约维），权重 $$W\in\mathbb{R}^{K\times N}$$（$$N$$ 为输出通道维）。当激活按行使用 $$s_{x,m}$$、权重按输出通道使用 $$s_{w,n}$$ 时，这两个尺度在沿 $$K$$ 维求和过程中保持不变，仍可在点积完成后的尾声阶段（epilogue）统一乘回：

$$
Y_{mn}\approx s_{x,m} s_{w,n} \sum_{k=1}^{K} (X_8)_{mk} (W_8)_{kn}
$$

但一旦 scale 沿**归约维 $$K$$** 分块变化（例如 block-scaled FP8 或 MXFP8），每一小段部分和拥有不同的缩放系数，就不能把整条点积合并完再乘一个外层 $$s_x s_w$$，而必须由支持分组缩放的专用 kernel 在累加链路中逐块缩放。

因此，完整描述一次 FP8 GEMM，需要逐项明确七份精度契约：

```text
X format and scale granularity
W format and scale granularity
Tensor Core input instruction format
accumulator precision
output dtype
output scale / requantization if next op is FP8
bias/residual/activation fusion precision
```

在 GPU 上，FP8 乘法一般会累加到更高精度（如 FP32），再输出为 BF16/FP16/FP32；如果下一层紧接着仍需 FP8 输入，高性能 kernel 通常会在 epilogue（累加后的后处理阶段）直接完成重缩放与 FP8 转换，避免先完整写回 BF16 再单独起一次 cast kernel。只说一句“FP8 矩阵乘”往往信息不足，具体累加精度与输出格式必须对照所用硬件与算子库文档核实。

## 哪些算子适合 FP8

并非模型里的每个算子都适合改成 FP8。最主要的性能收益集中在大规模矩阵乘：

- Attention 的 Q/K/V/O 线性投影；
- MLP 的 gate/up/down 投影；
- 混合专家模型（MoE）的专家分组矩阵乘（grouped GEMM）；
- 多模态编码器中的大规模线性层。

与之相对，对数值精度敏感、或受限于访存与小尺寸形状的算子，通常保留较高精度（或仅在专门验证过的融合 kernel 内部使用低精度）：

- 归一化层（LayerNorm / RMSNorm）的均值与方差统计；
- Softmax 与跨维归约；
- 残差连接累加；
- 输出层词表分数（logits）与部分采样计算；
- 形状过小或不满足对齐约束的线性层；
- 对异常值极度敏感的特定模块。

在代码层面，Transformer Engine 的 `fp8_autocast` 上下文只控制受支持的 TE 模块，不会把上下文内任意原生 PyTorch 算子自动转成 FP8。生产环境的 PTQ 同样需要按模块制定保留策略。[TE v2.3 FP8 primer](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/docs/examples/fp8_primer.ipynb)

## Weight-only FP8 与 W8A8 FP8

回到开头的五种路径，同样标着“FP8”的推理部署，在线性层计算上常见三种不同组合：

### Weight-only FP8

仅权重以 FP8 存储，激活值保持 BF16。底层 kernel 要么读取 FP8 后现场转回 BF16 计算，要么使用混合输入指令。主要收益是降低权重显存占用和访存带宽，是否获得计算加速取决于目标硬件。

### FP8 W8A8（Static）

权重和激活值均以 FP8 进入矩阵乘，能够更充分地发挥 FP8 Tensor Core 算力峰值，并同时压低两侧操作数的数据搬运。代价是必须为激活维护静态校准 scale，面对分布漂移时数值风险更高。

### Dynamic FP8

权重静态量化为 FP8，激活值在每个请求/批次在线动态计算 scale 并转换。它在适应线上流量与承担在线 `amax`/cast 耗时之间取得折中。

同一个模型仓库的“FP8”标签可能对应上述任一配置。做性能基准前，务必从运行时日志或 profiler 的 kernel trace 确认实际命中的计算路径。

## FP8 KV Cache 是另一套误差传播

KV Cache 存放每一层历史 token 的 Key 和 Value，在后续每个 Decode（自回归生成）步都会被反复读取。把 BF16 的 KV Cache 换成 FP8，核心数值载荷（payload）近似减半（实际总占用与读取流量还需计入 scale 元数据、分页对齐与具体布局开销），但它的误差行为与线性层权重截然不同：

- KV 张量随请求动态生成，无法像权重那样离线统一打包；
- scale 既可以在线计算，也可以由离线校准固定，但写入、存储与注意力读取端必须严格对齐同一粒度与版本；
- 同一个 KV 分页块会在漫长的生成过程中被重复读取成百上千次；
- 局部量化偏差会在长上下文注意力权重中持续累积放大；
- 分页/分块（paged/block）缓存布局直接决定 scale 元数据的存放方式。

推理引擎支持 FP8 GEMM 与支持 FP8 KV Cache 注意力 kernel 是两项独立能力。启用前应单独验证注意力精度、每 token 真实 KV 字节数、在线反量化开销以及长上下文任务表现。另外，普通 E4M3 KV、MXFP8 与 NVFP4 属于不同编码体系，不可混用（详见本博客 [NVFP4 KV Cache 专题]({% post_url 2026-06-02-nvfp4-kv-cacheblackwell %})）。

## FP8 通信也独立于计算

在多卡推理中，MoE 路由分发（dispatch）、张量并行（TP）或上下文并行（CP）的集合通信（collective）同样可以把原本的 BF16 激活压缩为 FP8 传输，网络流量近似减半：

$$
V_{\mathrm{fp8}}\approx\frac{1}{2}V_{\mathrm{bf16}}+V_{\mathrm{scale}}
$$

但通信前后相应增加了一段编解码链路：

```text
amax/scale
  → cast/pack
  → communication
  → scale-aware consumer/dequant
```

当大消息传输受限于跨卡网络带宽时，减半载荷有机会明显缩短通信时间；但在小消息密集的 Decode 阶段，前置量化 kernel 与 scale 同步的固定延迟可能抵消传输节省。工程系统也常把方向拆开处理——例如 MoE dispatch 走低精度压缩传输，而精度要求更高的 combine 聚合阶段保留 BF16，具体收益与误差需按方向独立实测。

## Prefill 与 Decode 的收益不同

LLM 推理包含两个计算特征迥异的阶段，FP8 对它们的加速逻辑完全不同：

### Prefill（首字预填充）

输入序列较长，矩阵乘的行数 $$M$$ 很大，整体偏**计算受限（compute-bound）**。只要矩阵维度满足硬件对齐、算子实现成熟，FP8 Tensor Core 翻倍的理论算力能带来可观收益；端到端提速上限仍受注意力计算和其他非矩阵乘算子制约。

### Decode（逐字生成）

小 batch 生成时，每步只处理少量 token，线性层主要受限于**权重显存带宽（memory-bandwidth-bound）**。FP8 权重读取量比 BF16 少约一半，具备带宽优势；但若矩阵尺寸过小，既难以跑满 Tensor Core，也会让在线动态 `amax`/cast 的固定开销在单步耗时中显得更突出。

可以用屋顶线模型（Roofline）把计算、访存与额外转换开销放到同一张账本里：

$$
T\approx\max
\left(\frac{\mathrm{FLOPs}}{P_{\mathrm{effective}}},
\frac{\mathrm{Bytes}}{\mathrm{BW}_{\mathrm{effective}}}
\right)
+T_{\mathrm{scale/cast}}
$$

其中 $$\mathrm{FLOPs}$$ 和 $$\mathrm{Bytes}$$ 分别是计算量与访存字节数，$$P_{\mathrm{effective}}$$ 与 $$\mathrm{BW}_{\mathrm{effective}}$$ 是硬件的有效算力与有效带宽，$$T_{\mathrm{scale/cast}}$$ 则是统计与类型转换带来的额外耗时。因此，性能评估必须分别测量 **TTFT**（首字延迟，Time To First Token）与 **TPOT**（单 token 生成延迟，Time Per Output Token），用离线大矩阵微基准去推断在线 Decode 表现往往失真。

## Hardware Support 决定是不是“真 FP8”

“这块 GPU 支持 FP8”并不是一句能覆盖所有 recipe 的简单结论。以 Transformer Engine v2.3 的支持判定逻辑为例：

- **常规 FP8 路径**：支持满足条件的 Ada（计算能力 8.9）及更新架构，其中 Ada 分支要求 CUDA $$\ge 12.1$$、cuBLASLt $$\ge 12.1.3$$；
- **通用分块缩放 GEMM**：在该版本中针对 Hopper 架构检查，要求 CUDA $$\ge 12.9$$；
- **MXFP8 路径**：检查条件为计算能力 $$\ge 10.0$$。

需要明确，这些是该固定软件版本的算子分发门槛，而非数学编码本身的解码限制。[TE v2.3 支持检查](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/pytorch/fp8.py) 同版本的默认 recipe 也会随设备分支切换：计算能力 $$\ge 10.0$$ 默认启用 MXFP8，否则回退为 delayed scaling。因此讨论某套方案“默认用什么”或“能否运行”时，务必附上软件版本与硬件计算能力条件。

在不具备原生指令的老架构或未适配的算子路径上，框架即便能读入 FP8 张量，也可能通过软件模拟、先解包转回 BF16/FP16 再计算，或者因缺少对应形状 kernel 而回退，结果只省了存储容量，运行速度反而比 BF16 更慢。确认是否跑在真 FP8 路径上，应查看 profiler 中的 kernel 名称与指令吞吐，而不是仅看 checkpoint 的 dtype 标签。

矩阵维度对齐同样影响路径命中。Transformer Engine v2.3 的 primer 文档要求其 FP8 Linear 的相关维度可被 16 整除（不同库与硬件的对齐要求各不相同）。强行补零填充（padding）虽然能满足对齐，但会引入无效计算开销。

## PTQ、QAT 与原生 FP8 Training

从模型产出的来源看，FP8 模型主要有三条生成路线：

- **PTQ（训练后量化）**：基于已有 BF16/FP16 checkpoint，用校准样本收集统计量并导出 FP8 权重与 scale。实施成本最低，最终质量取决于模型特性和缩放粒度。
- **QAT（量化感知训练）**：在训练或微调阶段插入 FP8 伪量化节点，让权重提前适应低精度扰动。算力成本更高，但往往能挽回敏感模型的精度损失。
- **原生 FP8 Training**：从预训练起就按低精度 recipe 管理前向/反向格式、`amax` 历史与 scale 更新。即便启用 FP8 训练，优化器状态、高精度主权重（master weights）和非矩阵乘算子通常仍保留高精度。此外，原始 FP8 格式论文第 4 节的训练实验采用的是**模拟 FP8**（先舍入到 FP8 格点，再以 FP16/BF16 完成算术运算），用来验证数值可行性，不能直接当作特定 FP8 硬件指令的吞吐基准。[原论文 §4](https://arxiv.org/html/2209.05433v2#S4)

同时，训练过程使用 FP8 并不等于导出产物能无缝喂给任意推理引擎——最终导出的主权重精度、scale 粒度与格式约定必须与推理端对齐。相同的一串 E4M3 字节，只要 scale 粒度或含义不同，解码出来的真实数值就完全两样。

## 枚举字节来核对格式与缩放

8-bit 编码总共只有 256 种位模式，完全可以用几十行纯 Python 枚举验算，无需下载大模型。下面的标准库参考实现了 `E4M3FN` 与 `E5M2` 的位域解码，以及面向有限输入的最近偶数舍入与饱和编码（保留正负零符号，对 NaN/Inf 编码主动抛错——这是本教学参考的显式契约，具体 GPU 指令行为仍以硬件文档为准）。

代码通过遍历所有非负有限格点来寻找最近值，距离相等时按最低尾数位奇偶性（偶数优先）决胜。它重在透明准确地核验前文的格式表、正规数 2 的幂缩放不变性、异常值下溢以及历史范围失配（不追求运行性能，也不模拟硬件累加器）。

<!-- example: fp8-format-and-scaling-reference -->
```python
from math import copysign, isfinite, isnan, isinf, isclose

FORMATS = {"E4M3FN": (4, 3, 7), "E5M2": (5, 2, 15)}


def decode_fp8(code, fmt="E4M3FN"):
    if fmt not in FORMATS or type(code) is not int or not 0 <= code <= 255:
        raise ValueError("supported format and one-byte integer required")
    exponent_bits, fraction_bits, bias = FORMATS[fmt]
    sign = -1.0 if code & 128 else 1.0
    exponent = (code >> fraction_bits) & ((1 << exponent_bits) - 1)
    fraction = code & ((1 << fraction_bits) - 1)
    if fmt == "E4M3FN" and exponent == 15 and fraction == 7:
        return float("nan")
    if fmt == "E5M2" and exponent == 31:
        return copysign(float("inf"), sign) if fraction == 0 else float("nan")
    if exponent == 0:
        value = (fraction / (1 << fraction_bits)) * 2.0 ** (1 - bias)
    else:
        value = (1 + fraction / (1 << fraction_bits)) * 2.0 ** (exponent - bias)
    return copysign(value, sign)


POSITIVE = {fmt: [(code, decode_fp8(code, fmt)) for code in range(128)
                  if isfinite(decode_fp8(code, fmt))]
            for fmt in FORMATS}


def encode_finite(x, fmt="E4M3FN"):
    if fmt not in FORMATS or not isfinite(x):
        raise ValueError("supported format and finite value required")
    table = POSITIVE[fmt]
    magnitude = min(abs(x), table[-1][1])  # finite saturation
    code, _ = min(table, key=lambda pair: (abs(pair[1] - magnitude), pair[0] & 1))
    return code | (128 if copysign(1.0, x) < 0 else 0)


def quantize_scaled(values, fmt="E4M3FN", scale=None):
    values = list(values)
    if fmt not in FORMATS or not values or any(not isfinite(v) for v in values):
        raise ValueError("supported format and nonempty finite values required")
    fmax = POSITIVE[fmt][-1][1]
    if scale is None:
        amax = max(abs(v) for v in values)
        scale = amax / fmax if amax else 1.0
    if not isfinite(scale) or scale <= 0:
        raise ValueError("positive finite representable scale required")
    normalized = [min(fmax, max(-fmax, v / scale)) for v in values]
    codes = [encode_finite(v, fmt) for v in normalized]
    restored = [scale * decode_fp8(code, fmt) for code in codes]
    if any(not isfinite(v) for v in restored):
        raise ValueError("reconstruction overflow")
    return codes, restored, scale


assert decode_fp8(0x7E) == 448.0
assert decode_fp8(0x08) == 2 ** -6
assert decode_fp8(0x01) == 2 ** -9
assert decode_fp8(0x7B, "E5M2") == 57344.0
assert decode_fp8(0x01, "E5M2") == 2 ** -16
assert isnan(decode_fp8(0x7F))
assert isinf(decode_fp8(0x7C, "E5M2"))
assert copysign(1.0, decode_fp8(0x80)) == -1.0

for fmt, expected in [("E4M3FN", 254), ("E5M2", 248)]:
    finite_codes = [c for c in range(256) if isfinite(decode_fp8(c, fmt))]
    assert len(finite_codes) == expected
    assert all(encode_finite(decode_fp8(c, fmt), fmt) == c for c in finite_codes)

assert decode_fp8(encode_finite(1.1)) == 1.125
assert decode_fp8(encode_finite(1.1 * 256)) / 256 == 1.125
_, with_outlier, _ = quantize_scaled([1e-4, 400.0])
assert with_outlier[0] == 0.0
_, small_group, _ = quantize_scaled([1e-4])
assert isclose(small_group[0], 1e-4)
assert quantize_scaled([0.0, 0.0])[1:] == ([0.0, 0.0], 1.0)
assert isclose(quantize_scaled([10.0], scale=1 / 448)[1][0], 1.0)
assert isclose(quantize_scaled([10.0])[1][0], 10.0)
print({"E4M3FN_max": decode_fp8(0x7E),
       "E5M2_max": decode_fp8(0x7B, "E5M2"),
       "small_value_with_outlier": with_outlier[0]})
```

这段代码直观揭示了为什么单写“8-bit”远远不够：同一个字节 `0x38`，按 `E4M3FN` 解码是 `1.0`，按 `E5M2` 解码却变成了 `0.5`，更别提负零和 `FNUZ` 变体的差异。一份可交付的模型产物（artifact）必须完整记录编码变体，以及 scale 的数据类型、作用轴、分块尺寸与内存布局。

## 用三类信号定位 FP8 问题

线上部署 FP8 出现精度退化或速度不达预期时，可以顺着三类信号逐层排查：

1. **数值范围信号**：逐层统计 `amax`、饱和率、非正规数与归零比例以及 scale 分布。若大值频繁饱和，优先排查范围失配或 delayed 历史更新滞后；若主体大面积归零，重点排查异常值引起的下溢与缩放粒度；若数值始终在正规数区间却精度偏低，问题来自 3 位尾数本身的舍入误差，靠单纯乘除 2 的幂无法改善。遇到 NaN/Inf 时，则沿 cast、归约与残差路径结合对应变体的特殊值规则追踪。
2. **布局与状态对齐信号**：拿同一套编码和 scale 做独立浮点重建，再与真实 GPU kernel 的输出比对，确认分块轴向、scale 广播和 epilogue 完全一致；使用 delayed scaling 时还需核对各 rank 的历史状态与同步组。模拟 cast 正确只验证了数值语义，设备上张量与 scale 的实际对齐仍需单独核验。
3. **端到端执行成本信号**：除了单个 GEMM 耗时，还应把 `amax`、cast、偏置/残差融合、输出重转换、跨卡通信以及潜在 fallback 全部计入总耗时。Prefill 与 Decode 分开统计，关注 TTFT、TPOT 以及满足质量和服务等级目标（SLO）的有效吞吐（goodput）；若启动时从 BF16 在线转换权重，冷启动耗时和转换期显存峰值也应一并算账。

最终判断仍要回到真实业务任务：层重建误差、logits 差异与困惑度（perplexity）适合定位问题层，代码、数学、多语言和长上下文评测则检验最终生成质量是否达标。

## 小结

理解 FP8 的核心，在于看清它同时运转着**两层数轴**：单个字节内部的指数与尾数位决定了相对精度与格式范围，张量或分块外部的 scale 则决定了真实数据怎样落到这些格点上。切换编码格式、缩放粒度或历史更新策略，改变的是不同环节的误差与系统开销。

从 `E4M3FN` 与 `E5M2`，到普通 block FP8 与 `MXFP8`，再到 current 与 delayed scaling，每项选择都需要落实到清晰的数值契约；只有进一步对齐乘法输入、累加精度、输出格式与真实硬件 kernel，存储层面的位宽压缩才能真正兑现为运行时加速。

FP8 通过浮点指数位来缓解跨数量级表示难题；同系列下一篇 [GPTQ]({% post_url 2026-10-15-gptq-second-order-reconstruction %}) 将深入二阶误差补偿的权重量化，而后续的 [SmoothQuant]({% post_url 2026-08-02-smoothquant-w8a8-activation-outliers %}) 则面向等距格点的 INT8 W8A8 路线，展示如何通过等价通道缩放把难以量化的激活异常值迁移给更容易处理的权重。浮点低比特与整数缩放两条路线编码结构与执行契约各异，非常适合对照阅读。

## 参考资料

- [FP8 Formats for Deep Learning v2](https://arxiv.org/html/2209.05433v2)，格式、转换策略与模拟实验范围。
- [ONNX Float8 类型定义](https://onnx.ai/onnx/technical/float8.html)，FN/FNUZ、特殊值与 E8M0。
- [Transformer Engine v2.3 recipe 定义](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/common/recipe/__init__.py)。
- [相同版本的支持判定与默认 recipe](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/transformer_engine/pytorch/fp8.py) 和 [FP8 primer](https://github.com/NVIDIA/TransformerEngine/blob/5de3e1481cc1f5d6f7da6ac8938870b791b796db/docs/examples/fp8_primer.ipynb)。
- [CUDA Math API 12.8 FP8 转换](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-math-api/cuda_math_api/group__CUDA__MATH__FP8__MISC.html)。
