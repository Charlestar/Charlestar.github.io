---
layout: post
title: "模型量化的数值基础：Scale、Zero Point 与误差怎样进入计算"
subtitle: "从一条离散数轴推到整数点积，理解量化粒度、累加精度和 Fake Quant 的边界"
date: 2026-10-15
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 10
technology_year: 2017
mathjax: true
tags: [模型量化, 机器学习, 工程实践]
---

把一个权重从 16 bit 压到 4 bit，究竟改变了什么？最直观的答案是显存占用变小，但计算里还多了一层本质变化：原本可以区分的连续实数，压缩后可能落到同一个离散格点上。模型实际读取的不再是原始权重，而是由少量整数编码和一组缩放参数重建出来的近似值。

这也是模型量化与普通类型转换的分界。直接把浮点数强转成整数，往往会丢掉张量原本的数值尺度；量化则建立了一套“整数编码 ↔ 真实数值”的映射约定。在大语言模型里，静态权重、运行时产生的激活值（activation，即网络各层的中间输出）以及推理阶段缓存的历史键值状态（KV Cache）都可以量化，但三者的数据分布、更新频率与使用方式差异很大，即便同为 4 bit，带来的收益和误差机制也各不相同。

本文从最基础的均匀整数仿射量化讲起，再把它完整代入一次线性层的整数点积。弄清这条基础链条后，scale（缩放因子）的乘除方向、zero point（零点）的单位、分组轴向和累加器位宽为什么会影响结果，都会水落石出。至于 FP8 这类浮点量化格式或非均匀码本（codebook），它们拥有不同的格点结构，需要结合各自规则单独分析。

## 一条离散数轴怎样表示实数

理解均匀整数量化最直接的方式，是把它想象成一把**刻度等距的尺子**：整数编码告诉你“在第几个刻度上”，scale 告诉你“相邻两个刻度隔多远”，zero point 则标出“实数 0 对准哪个刻度”。

形式化地说，设输入为有限实数 $$x$$，目标整数编码区间为 $$[q_{\min},q_{\max}]$$。选定正缩放因子（scale）$$s>0$$ 以及落在编码区间内的整数零点（zero point）$$z$$，量化（编码）与反量化（重建）定义为：

$$
q=\operatorname{clip}\left(\operatorname{RNE}(x/s)+z,
q_{\min},q_{\max}\right)
$$

$$
\hat{x}=s(q-z)
$$

其中 $$q$$ 是实际存储的整数编码（code），$$\hat{x}$$ 是重建后的近似值；$$\operatorname{RNE}$$ 表示 **round to nearest, ties to even**（四舍六入五留双，即取最近整数，恰好居中时取偶数），$$\operatorname{clip}$$ 则把越界结果截断到合法编码端点 $$[q_{\min},q_{\max}]$$。这一运算顺序与 [ONNX QuantizeLinear opset 13](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-13) 的整数定义一致。

从重建式可见，$$s$$ 就是相邻两个可表示格点之间的步长。本文统一采用“反量化时乘以 $$s$$”的约定；若某个框架或文件格式保存的是倒数 $$1/s$$，对接时务必先换算方向，不能仅凭字段名都叫 `scale` 就直接复用。

以 $$s=0.25,z=0,q\in[-7,7]$$ 为例，这把尺子共有 15 个均匀刻度，可表示的实数为 $$-1.75,-1.50,\ldots,1.75$$。下表展示了不同输入经由归一化、舍入与截断后的完整落点：

| 原值 $$x$$ | 归一化 $$x/s$$ | 舍入后 $$\operatorname{RNE}(x/s)$$ | 最终编码 $$q$$ | 重建值 $$\hat{x}$$ |
| ---: | ---: | ---: | ---: | ---: |
| -0.625 | -2.5 | -2 | -2 | -0.50 |
| -0.375 | -1.5 | -2 | -2 | -0.50 |
| -0.125 | -0.5 | 0 | 0 | 0 |
| 0 | 0 | 0 | 0 | 0 |
| 0.375 | 1.5 | 2 | 2 | 0.50 |
| 1.60 | 6.4 | 6 | 6 | 1.50 |
| 2.40 | 9.6 | 10 | 7 | 1.75 |

前三个负数直观体现了 ties-to-even 规则：$$-2.5\to-2$$、$$-1.5\to-2$$、$$-0.5\to0$$，居中时一律偏向偶数。最后一行 $$2.40$$ 归一化后是 $$9.6$$，舍入为 $$10$$ 后超出上界 $$7$$，因而触发截断饱和，重建值只能停在端点 $$1.75$$。

这里只用了 $$[-7,7]$$ 共 15 个编码，是一种便于正负对称的 4-bit 方案，主动留空了有符号 INT4 的第 16 个码值 $$-8$$。同样地，常见对称 INT8 权重量化常使用 $$[-127,127]$$，但 INT8 容器本身的完整范围仍是 $$[-128,127]$$。因此在工程记录中，底层存储类型与量化方案实际启用的有效码域需要分开标明。

## Zero Point 的单位是编码而不是浮点数

从重建式 $$\hat{x}=s(q-z)$$ 可以直接看出：当 $$q=z$$ 时，$$\hat{x}=0$$。换句话说，zero point 回答的是**“哪一个整数编码对应实数零”**，其单位是整数编码域，而不是在原浮点值上加一个偏移量。

举个典型例子：采用无符号整数 UINT8（码域 $$[0,255]$$），取 $$s=0.1,z=128$$。此时实数 $$-1,0,0.2,1$$ 分别编码为 $$118,128,130,138$$。整数 `128` 才代表实数 0；如果在做补零填充（padding）时习惯性地写入编码 `0`，反量化出来反而会变成 $$-12.8$$。Jacob 等人设计这类整数零点仿射表示的核心动机之一，正是确保实数 0 能够被某个整数编码精确表示，从而无损支持卷积或序列的零填充操作。[Jacob 等人 §2.1](https://arxiv.org/html/1712.05877v1#S2.SS1)

在部分实现中，重建式也会改写成 $$\hat{x}=sq+b$$。此时 $$b=-sz$$ 是实数域的加性偏置，单位与 $$x$$ 一致，而 $$z$$ 是编码域的整数偏移。两者可以相互换算，但数值通常相差一个 $$s$$ 倍且符号相反。遇到文件格式里只有一个名为 `offset` 的字段时，首要任务是确认它处于编码域还是实数域。

除了单位，舍入与加零点的**先后顺序**同样不能随意调换。以 $$s=1,z=1,x=0.5$$ 为例：

$$
\operatorname{RNE}(0.5)+1=1,
\qquad
\operatorname{RNE}(0.5+1)=2
$$

原因很直观：在 ties-to-even 规则下，把奇数零点移进舍入函数内部，会翻转居中值两侧整数的奇偶性（$$0.5$$ 两侧是偶数 0 和奇数 1，而 $$1.5$$ 两侧是奇数 1 和偶数 2）。即便量化参数完全一致，表达式重排仍可能在半格点边界产生不同的整数编码。

## Scale 同时决定覆盖范围和舍入误差

选定了编码区间后，如何确定步长 $$s$$？最直接的对称做法是按当前张量的绝对最大值（absmax）$$a=\max_i\lvert x_i\rvert$$ 决定。若编码范围为 $$[-127,127]$$ 且 $$a>0$$，则取：

$$
s=\frac{a}{127}
$$

这种取法保证极值不会越界，代价是把整个张量的精细度都绑死在了最大幅度上。若遇到全零张量（$$a=0$$），必须走专门分支，例如约定 $$s=1,z=0$$ 并输出全零编码，避免算出 $$s=0$$ 后触发除零。

如果数据明显偏向一侧（例如经过 ReLU 后的非负激活），对称量化会白白浪费近一半码值。此时采用非对称量化，可以通过平移零点把有限编码更紧凑地贴合到数据实际区间。在工程上的 min-max 参数选择中，通常需要先将实数 0 纳入统计区间，再把零点对齐到合法整数编码；经过这一对齐，最终重建区间的两个端点未必与原始最小值、最大值逐位重合——它的首要目标是精确表示零并贴合数据主体，而非同时锁定三个实数点。

理解量化误差，需要把**区间内舍入**与**区间外截断**分开看。当 $$x$$ 落在可重建端点构成的区间内时，最近格点重建保证误差不超过半个步长：

$$
\lvert \hat{x}-x\rvert \le \frac{s}{2}
$$

这就是**舍入误差（rounding error）**的上界。一旦输入超出可表示区间，半步长保证便不再适用；当偏离足够远、连舍入后的编码都越界时，$$\operatorname{clip}$$ 会强行将其拉回端点，产生**截断误差（clipping error）**，大小可能远超 $$s/2$$。例如在 $$s=1,q\in[-7,7],z=0$$ 下，$$100$$ 会被截成 $$7$$，误差高达 $$93$$。另外值得注意的是：实数略微越过重建端点时，未必已经触发编码截断——比如 $$7.2$$ 虽大于端点 $$7$$，但 $$\operatorname{RNE}(7.2)=7$$ 仍落在合法码域内。这个细微差别在后文讨论梯度 mask 时还会再次出现。

正因为存在“步长变大导致舍入变粗”与“步长变小导致极值截断”的拉锯，覆盖全部极值未必能让整体误差最小。来看一个极简构造：假设数据由 100 个 $$1$$ 和 1 个 $$10$$ 组成，仅允许使用 $$[-1,0,1]$$ 三个对称编码：

- **保留极值（$$s=10$$）**：$$10$$ 被精确表示，但 100 个 $$1$$ 归一化为 $$0.1$$ 后全部舍入为 $$0$$，总平方误差为 $$100\times 1^2=100$$；
- **适度截断（$$s=1$$）**：100 个 $$1$$ 全部无损，唯有 $$10$$ 被截断成 $$1$$，总平方误差为 $$9^2=81$$。

在这组长尾分布上，主动牺牲少数极值换取主体精度更划算；若换一组大值密集的分布，结论又可能反过来。

这也引出了校准（calibration，即用少量代表性样本统计数据分布）阶段的核心权衡：选哪些样本、用最大值还是截断阈值、以什么指标衡量优劣？校准集上较低的均方误差（MSE）能帮助排查明显失真，但线上请求的领域、上下文长度一旦变化，激活分布也会随之漂移，最终仍需回到下游任务指标检验。

## 量化粒度决定谁共享同一把尺子

单个数轴上已经能看到极值对步长的绑架效应；把视角放大到整个线性层矩阵，问题就变成：**多大范围内的元素共用同一把尺子？**

为了与本系列后续文章保持一致，我们固定线性层的矩阵维度约定：输入 $$X\in\mathbb{R}^{M\times K}$$，权重 $$W\in\mathbb{R}^{K\times N}$$，输出 $$Y=XW\in\mathbb{R}^{M\times N}$$。其中：

- $$M$$：本次参与计算的样本行数（在 LLM 中通常是 batch 内所有 token 展平后的总数）；
- $$K$$：输入特征维，也是矩阵乘中求和消去的**归约维（reduction dimension）**；
- $$N$$：输出通道维。

后文凡提到“输入通道”“输出通道”，均沿用这一约定。按参数共享的范围从粗到细，常见权重粒度有三档：

- **per-tensor（逐张量）**：整个权重矩阵只存一套 scale 和 zero point；
- **per-output-channel（逐输出通道）**：为权重矩阵的每一列 $$W_{:,n}$$ 各自维护一套参数；
- **per-group（逐组）**：在每一输出通道内，继续沿归约维 $$K$$ 把连续元素切成若干小组，每组各自选取尺度。

需要留意的是，PyTorch 等框架常以转置形态 $$N\times K$$ 存储线性层权重，因此实际代码中的轴编号（axis）必须结合内存布局核对，不能仅凭“per-channel”这个名称直接猜测。[LiteRT 的 per-axis 定义](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec#per-axis_vs_per-tensor)

来看一个 $$2\times 2$$ 权重矩阵直观感受粒度差异：

$$
W=\begin{bmatrix}0.1&100\\0.2&80\end{bmatrix}
$$

同样使用 $$[-7,7]$$ 对称量化：若用 per-tensor，全局步长被 100 拉大到 $$100/7\approx 14.29$$，第一列两个小值 $$0.1$$ 和 $$0.2$$ 除以步长后全小于 $$0.5$$，重建结果归零；若改为 per-output-channel，第一列获得独立步长 $$0.2/7$$，重建为约 $$[0.114286,0.2]^\top$$，第二列仍用 $$100/7$$。位宽仍是 4 bit，精度的显著改善完全来自**让量级悬殊的通道不再共用一把尺子**。

更细的粒度会直接反映到存储账单上。假设矩阵共有 $$P=KN$$ 个权重，每个权重用 4-bit 编码；每个输出通道沿 $$K$$ 维按每组最多 $$G$$ 个元素切分，每组附带一个 16-bit scale（不存 zero point，暂不计位打包 packing 产生的对齐填充 padding），总比特数为：

$$
B=4P+16N\left\lceil\frac{K}{G}\right\rceil
$$

代入一组具体数字：当 $$K=128,N=1,G=32$$ 时，128 个 4-bit 编码占 512 bit，4 组 scale 占 64 bit，合计 576 bit，摊到每个权重上是 **4.5 bit**。相对纯 FP16 权重（16 bit），实际压缩比是 $$16/4.5\approx3.56$$ 倍，而不是直觉上的 4 倍。如果还要计入尾组对齐 padding、zero point 字段以及保持高精度的敏感层，实际压缩比会进一步变化。

因此，粒度选择本质上是**数值分辨率与系统开销之间的权衡**：更小的分组能更好隔离局部极值，但也会带来更多的元数据搬运，并要求底层计算核函数（kernel）配合相应的内存布局和缩放时机。粒度变细后，速度、显存和任务质量是否同步受益，取决于具体模型与硬件路径。

## 把量化公式代入一次整数点积

前面看的是单个张量的编码和存储；量化真正进入推理计算，是在矩阵乘（点积）中展开的。下面把仿射重建式代入一次标量点积，看看整数硬件究竟在算什么。

先考虑最规整的情形：参与本次点积的全部 $$K$$ 项共享同一个输入尺度 $$s_x$$、权重尺度 $$s_w$$ 及各自零点 $$z_x,z_w$$。把 $$\hat{x}_k=s_x(q_{x,k}-z_x)$$ 和 $$\hat{w}_k=s_w(q_{w,k}-z_w)$$ 代入点积：

$$
\hat{y}
=s_xs_w\sum_{k=1}^{K}(q_{x,k}-z_x)(q_{w,k}-z_w)
$$

由于 $$s_x$$ 和 $$s_w$$ 在整个 $$k=1,\ldots,K$$ 求和中都是常数，它们可以直接提到求和号外面，括号内只剩纯整数累加值 $$A$$：

$$
\begin{aligned}
A={}&\sum_{k=1}^{K} q_{x,k}q_{w,k}
-z_w\sum_{k=1}^{K} q_{x,k}\\
&-z_x\sum_{k=1}^{K} q_{w,k}+Kz_xz_w
\end{aligned}
$$

展开式清楚地标明了四个组成部分：原始整数编码的乘积和 $$\sum q_{x,k}q_{w,k}$$ 只是第一项，若漏掉后三项零点修正，即便两个 scale 都正确，结果依然会大幅偏离。工程上可以借此优化开销：因为权重静态固定，$$\sum q_{w,k}$$ 可以提前离线算好；若激活零点 $$z_x$$ 也经静态校准固定，则 $$-z_x\sum q_{w,k}$$ 与常数 $$Kz_xz_w$$ 两项均可整体离线合并为常数（若采用动态激活量化，$$z_x$$ 在运行时才确定，这两项仍可借助离线预计算的 $$\sum q_{w,k}$$ 与 $$Kz_w$$ 以轻量标量乘加完成）；若权重进一步采用对称量化（$$z_w=0$$），连依赖运行时输入之和的 $$-z_w\sum q_{x,k}$$ 一项也会彻底消失，大幅简化运行时计算。这也是对称权重方案广受欢迎的原因。[LiteRT 的零点展开](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec#symmetric_vs_asymmetric)

我们用一组小数手算核对：取 $$q_x=[3,4],z_x=2,s_x=0.5$$，$$q_w=[5,7],z_w=4,s_w=0.25$$。先走浮点重建路径，输入重建为 $$[0.5,1]$$，权重重建为 $$[0.25,0.75]$$，点积等于 $$0.5\times 0.25+1\times 0.75=0.875$$。再走整数展开路径：

$$
A=(3\times 5+4\times 7)-4\times(3+4)-2\times(5+7)+2\times 2\times 4
=43-28-24+16=7
$$

乘以外部缩放 $$s_xs_w=0.125$$，同样得到 $$0.875$$。两条路径严格一致，说明整数展开能够分毫不差地算出重建值的点积（至于重建值与量化前原始实数之间的偏差，是在更早的量化编码阶段引入的）。

接下来要关注**位宽与溢出**。常说的“INT8 矩阵乘”，指的是乘法操作数为 8 bit，乘积和本身需要放进更宽的累加器（accumulator，常见为有符号 INT32）。若线性层的偏置项（bias）也在整数域直接相加，在输入 scale 固定为 $$s_x$$、权重 scale 按输出通道取 $$s_{w,n}$$ 的场景下，第 $$n$$ 个通道的 bias 需对应 scale $$s_xs_{w,n}$$ 且零点为 0，才能与整数累加值同尺度对齐。[Jacob 等人 §2.4](https://arxiv.org/html/1712.05877v1#S2.SS4)

INT32 虽然比 INT8 宽得多，但仍有明确上限（最大值为 $$2^{31}-1=2{,}147{,}483{,}647$$）。例如两个有符号 INT8 操作数相乘，单次最大乘积为 $$(-128)\times(-128)=16{,}384$$；连续累加超过 $$\lfloor(2^{31}-1)/16{,}384\rfloor=131{,}071$$ 项极端值就会溢出，更不用说叠加零点修正和 bias 后的情况。因此，输入操作数各自合法，仍需结合归约长度 $$K$$ 与累加器位宽核算是否可能溢出。

如果这一层的输出还要以整数形式交给下一层，就需要按输出参数 $$(s_y,z_y)$$ 执行**重量化（requantization）**。它在高层数值上等价于把整数累加结果缩放回输出编码域：

$$
q_y=\operatorname{clip}\left(
\operatorname{RNE}\left(\frac{s_xs_w}{s_y}A\right)+z_y,
q_{y,\min},q_{y,\max}\right)
$$

在纯整数硬件 kernel 中，浮点比值 $$s_xs_w/s_y$$ 通常会用定点数乘法配合右移位及特定舍入规则来近似实现。上式只表达了高层数学关系，具体中间位宽和移位舍入细节需以目标 kernel 规范为准。

最后把前面提过的 **per-group（沿归约维 $$K$$ 分组）** 代入点积，就能一眼看出它对硬件实现的约束。设第 $$k$$ 个输入维属于权重分组 $$g(k)$$，每组有自己的 $$s_{w,g}$$ 与 $$z_{w,g}$$，则点积变为：

$$
\hat{y}=s_x\sum_gs_{w,g}
\sum_{k\in g}(q_{x,k}-z_x)(q_{w,k}-z_{w,g})
$$

关键变化发生了：由于 $$s_{w,g}$$ 在求和轴 $$K$$ 内部随分组变化，它无法再像前面那样直接提到整次点积之外。底层 kernel 必须在归约过程中按组做局部缩放再累加，或者在进入乘加前就地反量化。这也是“公式里多写一个下标 $$g$$”与“硬件上低开销支持分组量化”之间的真正鸿沟。

## 权重误差小不等于输出误差小

前面分析了量化参数怎样进入点积，还有一个常见的直觉误区：只要把权重自身的量化误差压小，线性层的输出就一定准。事实上，权重误差会被输入放大。

先看只量化权重、输入保持不变的情形。定义权重扰动 $$\Delta W=\hat{W}-W$$，则输出误差为：

$$
\Delta Y=\hat{Y}-Y=X\Delta W
$$

可见输出偏差同时受权重误差和输入幅度的共同支配。取一个极简输入 $$X=[1,100]$$，对比两组权重扰动：

$$
\Delta W_A=\begin{bmatrix}0\\0.1\end{bmatrix},
\qquad
\Delta W_B=\begin{bmatrix}0.2\\0\end{bmatrix}
$$

单看权重自身，$$\Delta W_A$$ 的均方误差是 $$(0^2+0.1^2)/2=0.005$$，远小于 $$\Delta W_B$$ 的 $$0.02$$；但代入输出后，$$\Delta W_A$$ 产生的输出误差高达 $$10$$，反而是 $$\Delta W_B$$（输出误差 $$0.2$$）的 50 倍。原因一目了然：$$\Delta W_A$$ 的微小误差恰好落在输入幅度为 100 的重要通道上，被瞬间放大。

因此，单凭权重直方图或权重 MSE 很难准确判断层输出是否保真。现代 LLM 量化普遍引入激活值观测或校准集前向重建误差，正是为了把 $$X$$ 的幅度与方向信息纳入考量——后续文章中的 [AWQ]({% post_url 2026-08-03-awq-activation-aware-weight-quantization %}) 与 [SmoothQuant]({% post_url 2026-08-02-smoothquant-w8a8-activation-outliers %}) 分别从权重保护与难度迁移两个视角利用了这一特性。

如果输入激活和权重**同时量化**，令 $$\hat{X}=X+\Delta X$$、$$\hat{W}=W+\Delta W$$，则完整的输出误差展开为三项：

$$
\hat{X}\hat{W}-XW
=\Delta XW+X\Delta W+\Delta X\Delta W
$$

除了各自受另一侧放大的两个一阶项外，还多出了二次交叉项 $$\Delta X\Delta W$$。分别压低输入误差或权重误差，未必等价于让三项叠加后的输出误差最小；而误差继续穿过非线性激活、残差连接和自回归生成后，最终影响也必须通过端到端任务评测来确认。

## Fake Quant 为什么仍然输出浮点数

前面讨论的都是推理时的前向映射。如果想在训练阶段就让模型提前适应量化误差，就会遇到一个核心组件：**Fake Quant（伪量化）**。

Fake Quant 在前向计算中连续执行“量化再反量化（Q/DQ）”：先按目标规则映射成整数编码，再立即重建回浮点张量，从而让后续普通浮点算子“看见”量化带来的离散扰动。例如，PyTorch 2.8 的 `fake_quantize_per_tensor_affine` 返回的是带着量化误差的浮点张量，用来模拟低精度行为，而不是导出已经紧缩打包的 INT8 权重。[PyTorch 2.8 API](https://docs.pytorch.org/docs/2.8/generated/torch.fake_quantize_per_tensor_affine.html)

把 Q/DQ 放进训练图会立刻撞上一个梯度难题：当量化参数固定时，Q/DQ 关于输入是一条**阶梯函数**——在每个台阶的平坦处，真实导数处处为 0；在台阶跳变的临界点上，函数不连续、不可导。如果反向传播照搬真实导数，几乎所有权重梯度都会归零，参数根本无法更新。

工程上通用的解法是 **STE（Straight-Through Estimator，直通估计器）**：前向照常走离散阶梯函数，反向传播则人为指定一条可用的梯度代理（例如在有效范围内直接令导数为 1，把上游梯度原样放行）。这里需要明确它的性质：STE 是为了打破零梯度僵局而主动选用的近似代理，而非在数学上证明舍入函数的导数等于 1。

具体在哪些位置放行梯度、哪些位置截断梯度，取决于框架的边界规则。以 PyTorch v2.8.0 的 per-tensor affine cachemask CPU 路径为例，它先计算未经过 $$\operatorname{clip}$$ 的原始舍入编码 $$q_{\mathrm{raw}}$$，再据此生成梯度放行掩码（mask）$$m$$，将上游回传梯度 $$dY$$ 传递给输入梯度 $$dX$$：

$$
m=\mathbf{1}\{q_{\min}\le q_{\mathrm{raw}}\le q_{\max}\},
\qquad dX=dY\,m
$$

注意，这条掩码判断的是**舍入后的编码 $$q_{\mathrm{raw}}$$ 是否越界**，而不是直接判断原浮点值 $$x$$ 是否落在重建端点之间。以 $$s=1,z=0,q\in[-7,7]$$ 为例：当 $$x=7.2$$ 时，虽然它已经略微超过重建端点 $$7$$，但舍入编码 $$q_{\mathrm{raw}}=7$$ 仍在合法区间内，因此 $$m=1$$（梯度放行）；到 $$x=7.6$$ 时，$$q_{\mathrm{raw}}=8$$ 越界，$$m$$ 才变成 $$0$$（梯度截断）。

此外，该 CPU 实现在底层实际先用 float 算出倒数 $$1/s$$，再对 $$x\cdot(1/s)$$ 舍入；因此，scale 精度、输入数据类型以及靠近半格点的浮点误差都会影响临界点的具体判定。后文的标准库示例用来演示上述编码掩码逻辑，而非逐位复刻 PyTorch 的所有后端路径。[固定版本 CPU 实现](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/quantized/cpu/kernels/QuantizedOpKernels.cpp#L2672)、[反向传播实现](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/quantized/FakeQuantPerTensorAffine.cpp#L121)

将 Fake Quant 嵌入训练循环，便构成了**量化感知训练（Quantization-Aware Training，QAT）**的经典范式：优化器继续维护和更新高精度主权重（master weights），Fake Quant 负责在前向中注入部署时的离散误差，待训练结束后再导出真正的低比特编码、缩放参数与可执行计算图。与之相对，**训练后量化（Post-Training Quantization，PTQ）**直接基于训练好的权重和少量校准数据确定量化参数，无需重新训练全模型。需要留心的是，引入 STE 只是提供了可训练的梯度通路，能否在极低位宽下稳定收敛并恢复原精度仍取决于具体模型与训练配置。

在术语上，QAT 也需要与 [QLoRA](https://arxiv.org/abs/2305.14314)（详见同系列 [QLoRA 专篇]({% post_url 2026-10-15-qlora-nf4-frozen-base %})）区分：QAT 通过 Fake Quant 更新整套高精度主权重以适配最终的量化部署；QLoRA 则是冻结低比特基座权重，只训练外挂的低秩适配模块（LoRA adapter）。两者的可训练参数、前向误差边界和最终部署产物各不相同。

## 用标准库复算编码和计算

下面三段纯 Python 标准库代码均可独立运行，用来在有限小算例上手工核验前文的数值关系（不涉及权重打包或专用量化硬件调用）。

第一段实现标量仿射 Q/DQ，并同步返回“未截断前的编码是否越界”以及最终重建值。为保持边界清晰，代码限定编码区间须完整落在 INT8 或 UINT8 范围内，全零张量的 scale 则约定由调用方单独指定。

<!-- example: quant-foundations-affine -->
```python
from math import isfinite, isclose


def quantize_scalar(x, scale, zero, qmin, qmax):
    if not isfinite(x) or not isfinite(scale) or scale <= 0:
        raise ValueError("finite x and positive finite scale required")
    if any(type(v) is not int for v in (zero, qmin, qmax)):
        raise ValueError("code bounds and zero point must be integers")
    fits_int8 = -128 <= qmin < qmax <= 127
    fits_uint8 = 0 <= qmin < qmax <= 255
    if not ((fits_int8 or fits_uint8) and qmin <= zero <= qmax):
        raise ValueError("invalid low-bit code range or zero point")
    normalized = x / scale
    if not isfinite(normalized):
        raise ValueError("normalization overflow")
    raw = round(normalized) + zero  # Python round uses ties-to-even.
    code = min(qmax, max(qmin, raw))
    restored = scale * (code - zero)
    if not isfinite(restored):
        raise ValueError("reconstruction overflow")
    return code, restored, not (qmin <= raw <= qmax)


xs = [-0.625, -0.375, -0.125, 0.0, 0.375, 1.60, 2.40]
results = [quantize_scalar(x, 0.25, 0, -7, 7) for x in xs]
assert [row[0] for row in results] == [-2, -2, 0, 0, 2, 6, 7]
assert [row[2] for row in results] == [False] * 6 + [True]

unsigned = [quantize_scalar(x, 0.1, 128, 0, 255)
            for x in [-1.0, 0.0, 0.2, 1.0]]
assert [row[0] for row in unsigned] == [118, 128, 130, 138]
assert isclose(unsigned[2][1], 0.2)
assert round(0.5) + 1 == 1
assert round(0.5 + 1) == 2
print(results)
```

这里用 Python 浮点数保存输入与重建值，所以比较小数时使用容差。Python 的二进制浮点、实际 scale 存储精度和 kernel 可能采用的倒数乘法，都会影响贴近 tie 的数值；显式写出舍入约定只是完整数值契约的一部分。

第二段从同一组 code 出发，核对零点展开、重建后点积，以及改变 weight scale 沿归约维的位置会造成什么差别。

<!-- example: quant-foundations-dot -->
```python
from math import fsum, isclose

qx, qw = [3, 4], [5, 7]
zx, zw = 2, 4
sx, sw = 0.5, 0.25
k = len(qx)

centered = sum((a - zx) * (b - zw) for a, b in zip(qx, qw))
expanded = (sum(a * b for a, b in zip(qx, qw))
            - zw * sum(qx) - zx * sum(qw) + k * zx * zw)
x = [sx * (a - zx) for a in qx]
w = [sw * (b - zw) for b in qw]
assert centered == expanded == 7
assert isclose(sx * sw * centered, fsum(a * b for a, b in zip(x, w)))
assert isclose(sx * sw * centered, 0.875)

# Each position is its own group; scales now vary along reduction K.
group_scales = [0.25, 0.5]
grouped = sx * fsum(s * (a - zx) * (b - zw)
                   for a, b, s in zip(qx, qw, group_scales))
wrong = sx * group_scales[0] * centered
assert isclose(grouped, 1.625)
assert not isclose(grouped, wrong)
print({"centered_sum": centered, "output": 0.875,
       "group_scaled_output": grouped})
```

第三段只模拟前面固定参数的 fake quant 和 rounded-code STE mask。有限差分计算的是前向函数的局部变化；`ste_dx` 则是另外指定的反向规则，两者应当不同。

<!-- example: quant-foundations-ste -->
```python
from math import isfinite


def fake_quant_and_mask(x):
    if not isfinite(x):
        raise ValueError("finite scalar required")
    raw = round(x)  # scale=1, zero=0, code range [-7, 7]
    restored = float(min(7, max(-7, raw)))
    mask = -7 <= raw <= 7
    return restored, mask


def ste_dx(x, dy=1.0):
    return dy * fake_quant_and_mask(x)[1]


x, eps = 0.2, 1e-4
fd = (fake_quant_and_mask(x + eps)[0]
      - fake_quant_and_mask(x - eps)[0]) / (2 * eps)
assert fd == 0.0
assert ste_dx(x) == 1.0
assert fake_quant_and_mask(7.2) == (7.0, True)
assert fake_quant_and_mask(7.6) == (7.0, False)
assert ste_dx(7.2, 3.0) == 3.0
assert ste_dx(7.6, 3.0) == 0.0
print({"finite_difference": fd, "surrogate_gradient": ste_dx(x)})
```

## 一个量化模型需要保存哪些数值约定

回到开头的问题：仅仅知道“这是一份 INT4 模型”，还远不足以正确加载和执行它。一份完整的量化数值契约，至少需要在三个层面把约定写明：

1. **编码与映射层**：有效码域范围（如 $$[-7,7]$$ 还是 $$[0,15]$$）、scale 是反量化乘子还是倒数、zero point 属于编码域还是实数域，以及参数共享粒度与分组切分轴；
2. **计算与舍入层**：舍入规则及其在表达式中的位置、scale 存储精度、整数累加器位宽，以及输出何时触发重量化；
3. **存储与布局层**：低比特编码的紧缩打包（packing）顺序、尾组对齐填充（padding）和张量转置布局。

掌握量化数值基础的关键，不在于死记格式缩写，而是能沿着 $$x\to q\to\hat{x}\to\hat{Y}$$ 这条链条追踪每一步变化：误差从哪里进入、哪些参数可以提到求和之外、哪些零点修正不可省略，以及哪些梯度代理只存在于训练反向。理顺这些底层关系后，再看 [FP8]({% post_url 2026-08-01-fp8-formats-scaling-llm-inference %}) 为什么换用浮点格点、[AWQ]({% post_url 2026-08-03-awq-activation-aware-weight-quantization %}) 为什么要结合激活保护权重，以及 [QServe]({% post_url 2026-08-04-w4a8-progressive-quantization-kernel %}) 为什么要把两级量化与底层 kernel 联合设计，就会清晰得多。

## 参考资料

- [Jacob et al. Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/html/1712.05877v1)，§2.1–2.4、§3。首次预印本发表于 2017 年，后发表于 CVPR 2018。
- [ONNX QuantizeLinear opset 13](https://onnx.ai/onnx/operators/onnx__QuantizeLinear.html#quantizelinear-13) 与 [DequantizeLinear opset 13](https://onnx.ai/onnx/operators/onnx__DequantizeLinear.html#dequantizelinear-13)。
- [LiteRT 8-bit Quantization Specification](https://developers.google.com/edge/litert/conversion/tensorflow/quantization/quantization_spec)。
- [PyTorch 2.8 fake_quantize_per_tensor_affine](https://docs.pytorch.org/docs/2.8/generated/torch.fake_quantize_per_tensor_affine.html) 及文中链接的 v2.8.0 CPU、backward 实现。
