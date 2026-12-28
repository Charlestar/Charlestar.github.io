---
layout: post
title: "GPTQ：量化一个权重之后怎样补偿输出误差"
subtitle: "从输入相关的二次重建目标推到约束更新、Cholesky 与低位权重执行"
date: 2026-03-17
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 40
technology_year: 2022
mathjax: true
tags: [模型量化, 机器学习, LLM推理]
---

把每个权重单独舍入到最近格点，确实能让每个权重自身的误差尽量小。但线性层真正输出的是输入与权重的乘积：同样大小的权重误差，如果落在高频、大能量的输入方向上，就会被放大成显著的输出偏移；落在几乎不被激活的方向上，影响则小得多。

GPTQ（Accurate Post-Training Quantization for Generative Pre-trained Transformers）正是从这个观察出发。它不只问“当前权重离哪个格点最近”，还接着问：“既然这个权重已经必须落到格点上，剩下的未量化权重能否顺势微调一下，把刚引入的层输出误差尽量抵消掉？”整套补偿完全在离线量化阶段完成，模型上线推理时不需要为每个请求动态调整权重。

要吃透 GPTQ，最好把三层概念拆开来看：线性层的连续二次重建目标、逐步把权重钉在格点上的离散决策，以及把二阶计算压进高效矩阵运算的工程算法。理解这三者的边界，就能看清为什么“每一步的连续补偿都最优”，并不意味着“所有权重全部离散化之后一定全局最优”。

## Calibration 让量化看见输入方向

本文采用行向量线性层约定：设输入激活矩阵为 $$X\in\mathbb{R}^{M\times K}$$（$$M$$ 个样本或 token，每个 token 含 $$K$$ 个输入通道），权重矩阵为 $$W\in\mathbb{R}^{K\times N}$$（对应 $$N$$ 个输出通道），线性层输出为 $$Y=XW\in\mathbb{R}^{M\times N}$$。

离线量化时，先准备一小批具代表性的真实文本作为校准集（calibration data），将它们送入当前模型，收集该线性层的输入排成 $$X$$。记量化后的权重为 $$\hat{W}$$，GPTQ 希望最小化层输出重建误差：

$$
\mathcal{L}(\hat{W})=\lVert X\hat{W}-XW\rVert_F^2
$$

这里 $$\lVert \cdot \rVert_F$$ 是 Frobenius 范数（矩阵所有元素平方和的平方根），因此上式就是把全部样本、全部输出通道上的平方误差累加起来。这一目标无需人工任务标签，也无需对整座语言模型做反向传播，但因为它显式依赖校准样本的输入分布，属于有校准数据的后训练量化（PTQ），而非完全不看数据的 data-free 方法。[GPTQ 论文 §3](https://arxiv.org/html/2210.17323v2#S3)

由于输出矩阵的每一列互相独立，我们可以单独拆出一个输出通道对应的权重列 $$w\in\mathbb{R}^{K}$$，令权重量化扰动为 $$\Delta w=\hat{w}-w$$，则该通道的层输出平方误差化为简洁的二次型：

$$
\mathcal{L}(\hat{w})
=\lVert X\Delta w\rVert_2^2
=\Delta w^\top X^\top X\Delta w
=\frac12\Delta w^\top H\Delta w,
\qquad H=2X^\top X
$$

这里的 $$H$$ 是层输出重建目标对权重的精确 Hessian 矩阵（二阶导数矩阵），它刻画了目标函数沿各个权重方向的曲率与耦合程度。需要注意，$$H$$ 针对的是单层重建代理目标，而非整座语言模型的端到端任务损失（loss）；逐层近似、有限校准样本以及后续不可逆的离散舍入，共同决定了单层最优不等同于端到端全局最优。

从几何上看，$$X^\top X$$ 就是输入激活的 Gram 矩阵：如果它恰好是单位矩阵的常数倍，说明各输入方向彼此正交且能量均等，上式就退化为普通的权重平方误差，每个权重各自就近舍入即可。但在真实网络中，对角元素反映不同输入通道的能量大小，非对角元素刻画不同通道之间的相关性——GPTQ 的误差补偿，正是利用这些非对角相关性，把一个通道的量化误差“借道”转移到关联通道上消化掉。

值得注意的是，所有 $$N$$ 个输出通道共享同一份输入 $$X$$，因此整层只需维护一份 $$K\times K$$ 的二阶统计矩阵。工程实现中可以按 batch 流式累加 Gram 矩阵，不必把全部校准激活常驻显存。顺带一提，官方实现的 `add_batch` 还做了一层整体归一化：它在展平 token 之前按输入张量第 0 维（batch 维）累计已处理的样本序列数 `nsamples` 作分母，而不是直接除以展平后的总 token 数 $$M$$（仅当 `batch_size=1` 时该计数才与批次数重合）；因此其内部缓冲区与未归一化的 $$2X^\top X$$ 之间差一个正比例系数。对固定数据而言，在没有引入阻尼（damping）时，给目标函数整体乘以正常数不会改变最优解的位置。[固定版本 add_batch](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L32)

流式累加虽然省下了缓存全部激活的显存，但这份 $$K\times K$$ 矩阵本身仍要占据可观的内存与求逆、分解开销。GPTQ 后续的一系列算法改造，重点就在于复用这份二阶统计、消去重复计算，把离线量化做到百亿参数模型也能承受的速度。

## 两个权重怎样互相补偿

先用一组可手算的数据：

$$
X=\begin{bmatrix}1&1/2\\0&\sqrt{3}/2\end{bmatrix},
\qquad
w=\begin{bmatrix}0.49\\0.49\end{bmatrix}
$$

于是：

$$
H=2X^\top X=\begin{bmatrix}2&1\\1&2\end{bmatrix}
$$

为了把注意力集中在“误差补偿”本身，这里人为固定一个步长为 1 的 16 点重建网格 $$\{-8,-7,\ldots,7\}$$，采用最近偶数舍入（若用无符号 4-bit 编码 $$0\ldots15$$ 表示，对应 scale=1、zero point=8）。采用固定教学网格是为了方便逐项手算，暂不引入按权重极值动态 min-max 拟合网格，也与具体导出文件（artifact）采用有符号还是无符号打包（packing）相互独立。

若采用普通的就近舍入（round-to-nearest，简称 RTN），两个权重都会直接舍入成 0，得到 $$[0,0]^\top$$，此时层输出平方误差（SSE）高达 0.7203。

现在改用逐步补偿的思路：先把第一维 0.49 量化成 0，它产生的变化量固定为 $$\delta_0=-0.49$$；第二维暂时保持连续可调，设它移动的距离为 $$t$$，则层输出平方误差写成 $$t$$ 的函数：

$$
\frac12
\begin{bmatrix}-0.49&t\end{bmatrix}
H
\begin{bmatrix}-0.49\\t\end{bmatrix}
=0.2401-0.49t+t^2
$$

对 $$t$$ 求导并令其为零，得到 $$-0.49+2t=0$$，解出最优补偿量 $$t=0.245$$。直觉很直观：输入 $$X$$ 的两列呈正相关（$$H_{01}=1>0$$），第一维权重往下砍了 0.49，输出随之变小，因此把第二维顺势往上抬 0.245，就能拉回一部分输出。此时第二个权重从 0.49 变成 0.735——它仍是浮点数，算法正是利用这个尚未固定的连续自由度来吸收第一维的误差。

最后再把更新后的 0.735 就近舍入到格点 1，得到最终量化结果 $$[0,1]^\top$$。对比整个过程的误差变化：

| 状态 | 权重向量 | 层输出平方误差（SSE） |
| --- | --- | ---: |
| 原始权重 | $$[0.49,0.49]^\top$$ | 0 |
| 第一维已固定，第二维连续补偿 | $$[0,0.735]^\top$$ | 0.180075 |
| 两维均已量化（GPTQ） | $$[0,1]^\top$$ | 0.2503 |
| 两维直接 RTN | $$[0,0]^\top$$ | 0.7203 |

有意思的是，就权重自身而言，$$[0,1]^\top$$ 的均方误差（MSE）为 0.2501，反而略高于 RTN 的 0.2401；但经过输入 $$X$$ 线性映射后，输出误差却从 0.7203 大幅降到 0.2503。这正是 GPTQ 的核心取舍：它优先保住层输出，必要时宁愿让单个权重偏离原值更远一点。

## 一次约束补偿的公式从哪里来

把上面二维手算推广到一般维度：设当前尚未量化的自由坐标集合为 $$F$$，对应的 Hessian 主子矩阵为 $$H_F=H[F,F]$$。先假设 $$H_F$$ 正定（可逆），记它的逆矩阵以及坐标 $$q\in F$$ 的舍入残差为：

$$
P_F=H_F^{-1},
\qquad r=w_q-Q(w_q)
$$

其中 $$Q(w_q)$$ 是本轮为坐标 $$q$$ 选中的量化格点，$$r$$ 是“当前连续权重减去目标格点”。为了把坐标 $$q$$ 钉在 $$Q(w_q)$$ 上，它的位移必须等于 $$\delta_q=-r$$，其余自由坐标则继续保持连续可调。

这里有一个很关键的简化：因为上一轮已经将剩余自由坐标补偿到了当前约束下的谷底，目标函数沿所有自由方向的一阶梯度恰好为零。于是本轮在自由坐标上叠加新位移 $$\delta_F$$ 时，目标函数不会冒出遗漏的一次项，新增误差恰好就是纯二次型 $$\tfrac12\delta_F^\top H_F\delta_F$$。记 $$e_q$$ 为自由集 $$F$$ 中第 $$q$$ 位为 1、其余为 0 的单位基向量，引入拉格朗日乘子 $$\nu$$，即可写出单步最优补偿问题：

$$
\min_{\delta_F}\ \frac12\delta_F^\top H_F\delta_F,
\qquad e_q^\top\delta_F=-r
$$

令拉格朗日函数 $$\tfrac12\delta_F^\top H_F\delta_F+\nu(e_q^\top\delta_F+r)$$ 对 $$\delta_F$$ 求导为零，得到一阶条件：

$$
H_F\delta_F+\nu e_q=0,
\qquad
\delta_F=-\nu P_Fe_q
$$

代入约束 $$e_q^\top\delta_F=-r$$ 解出 $$\nu$$，便得到完整的约束更新公式：

$$
\nu=\frac{r}{(P_F)_{qq}},
\qquad
\boxed{\delta_F=-\frac{r}{(P_F)_{qq}}(P_F)_{:,q}}
$$

其中 $$(P_F)_{:,q}$$ 表示对称矩阵 $$P_F$$ 的第 $$q$$ 列。注意这一步更新向量里已经包含了坐标 $$q$$ 自身，且该分量恰好等于 $$-r$$；如果代码已经显式把 $$w_q$$ 覆写为 $$Q(w_q)$$，循环更新时只需作用于其余未量化坐标，避免把第 $$q$$ 维重复减一次。将 $$\delta_F$$ 代回二次型，还可以直接算出本步带来的最小新增误差为 $$r^2/[2(P_F)_{qq}]$$——由此可见，量化代价同时取决于残差大小 $$r$$ 和逆矩阵对角项 $$(P_F)_{qq}$$ 所反映的输入敏感性。[论文 §3 式 2](https://arxiv.org/html/2210.17323v2#S3)

回代刚才的二维算例：$$P=H^{-1}=\begin{bmatrix}2/3&-1/3\\-1/3&2/3\end{bmatrix}$$，第一步 $$r=0.49$$，套用公式立得 $$\delta=[-0.49,0.245]^\top$$。正负号完全由 $$P_F$$ 的非对角项决定：两维输入正相关时 $$P_{10}<0$$，一维减、另一维就要增，单凭直觉“减去误差”很容易把补偿方向搞反。

## 为什么 Cholesky Factor 不能当作原始逆矩阵

每固定一个坐标，自由集合 $$F$$ 就少一维，下一步需要的是缩小后子矩阵的逆 $$P_F=(H[F,F])^{-1}$$。这容易引发一个常见误解：子矩阵的逆通常**不等于**把最初完整逆矩阵 $$P=H^{-1}$$ 直接切一块主子块出来。

直觉上，一旦坐标 $$q$$ 被锁死在格点上，后续维度就不能再借助坐标 $$q$$ 来分担误差，因此剩余维度的有效逆矩阵必须把经过 $$q$$ 传导的耦合扣除掉——在线性代数里，这正好对应逆矩阵上的一次 **Schur 补（Schur complement）更新**。如果每量化一维都显式做一次 $$O(K^2)$$ 的秩-1 Schur 更新，不仅开销大，在浮点算术下还容易累积舍入误差。

GPTQ 的巧妙之处在于用一次 Cholesky 分解把所有后续的 Schur 更新一次性算完。具体来说，先对初始完整逆矩阵 $$P=H^{-1}$$ 做上三角 Cholesky 分解，求出上三角矩阵 $$U$$（它等于常见下三角 Cholesky 因子 $$L$$ 的转置），满足：

$$
P=U^\top U
$$

随后只要按照固定顺序逐行读取 $$U$$ 即可。当坐标 $$q$$ 轮到成为当前自由集 $$F$$ 的第一项时，满足：

$$
(P_F)_{qq}=U_{qq}^2,
\qquad
(P_F)_{qj}=U_{qq}U_{qj},\quad j\in F
$$

将这两个关系代入上节的约束更新公式，因子 $$U_{qq}$$ 恰好约掉一次，补偿步化简为：

$$
\delta_j=-\frac{r}{U_{qq}}U_{qj},\qquad j\in F
$$

为什么上三角因子 $$U$$ 的下一行天然装着下一轮自由集的逆信息？把 $$U$$ 和 $$P=U^\top U$$ 按“当前坐标 $$q$$”与“其余自由坐标 $$r$$”分成 $$2\times 2$$ 块，一眼就能看明白：

$$
U=\begin{bmatrix}u&v^\top\\0&C\end{bmatrix},
\qquad
P=\begin{bmatrix}u^2&uv^\top\\uv&vv^\top+C^\top C\end{bmatrix}
$$

消去第一维 $$q$$ 后，剩余 Hessian 子块的精确逆矩阵就是 $$P$$ 对 $$P_{qq}$$ 的 Schur 补：

$$
P_{\mathrm{next}}
=P_{rr}-\frac{P_{rq}P_{qr}}{P_{qq}}
=(vv^\top+C^\top C)-\frac{(uv)(uv^\top)}{u^2}
=C^\top C
$$

右下角子块 $$C$$ 的转置乘自身正好等于下一轮的逆矩阵 $$P_{\mathrm{next}}$$！如此递推下去，每向下移一行读取 $$U$$，就等价于已经完成了前面全部坐标的 Schur 更新。回头核对二维算例就能验证这一点：$$U_{11}^2=1/2$$，恰好等于剩余单维 Hessian $$H_{11}=2$$ 的倒数，而原始完整逆矩阵的同名位置是 $$P_{11}=2/3$$。

顺带提醒一个读码细节：官方源码在完成 Cholesky 分解后，依然复用了变量名 `Hinv` 来存放上三角因子 $$U$$。对照代码时要结合公式识别其真实含义——分子与分母必须同取自 $$U$$ 的当前行，若误把分母取成 $$U_{qq}$$、分子却取成原始逆矩阵 $$P$$ 的一行，步长和方向都会出错。[固定版本 gptq.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L98)

## GPTQ 怎样把逐个补偿变成可扩展算法

早期基于二阶信息的量化算法（如 OBQ）会为每个输出通道单独贪心挑选误差最小的下一个坐标。但一旦不同输出通道的量化顺序各不相同，各自的自由集 $$F$$ 就会分道扬镳，无法共用同一份逆矩阵更新，计算复杂度难以扩展到大模型。GPTQ 做了一个果断的简化：让同一层内所有 $$N$$ 个输出通道共享完全相同的输入坐标量化顺序。只要顺序一致，每一步对应的 $$H_F$$ 和上三角因子行 $$U_{q,:}$$ 就完全相同，整层的 $$N$$ 个输出通道可以并行同步更新。

对照论文和代码时需留意矩阵布局约定：论文及 PyTorch 的 `nn.Linear.weight` 采用 $$N\times K$$ 存储，因此习惯称为“逐列（column-wise）量化”；本文采用 $$K\times N$$ 布局，同一操作对应“逐行固定一个输入坐标上的所有 $$N$$ 个输出权重”。只是矩阵转置后的行列叫法不同，沿着输入通道维 $$K$$ 依次推进的本质完全一致。

光共享顺序还不够，另一个瓶颈在于 GPU 显存带宽。每量化完一个输入坐标，如果立刻把补偿写回后面数千个尚未处理的坐标，就会触发大量细碎的向量外积读写——这类操作算术强度（每字节显存搬运对应的计算量）极低，算力全被带宽卡住。但仔细想想：轮到坐标 $$k$$ 舍入时，它只需要收齐前面所有坐标对它的补偿即可，至于排在很后面的远端坐标，根本不必每走一步就立刻刷新。

于是 GPTQ 引入了 **lazy block updates（延迟分块更新）**：把输入维度切成大小为 `blocksize` 的连续块 $$B$$。在块 $$B$$ 内部逐一完成量化与局部补偿，顺手把每一步的归一化误差存进临时矩阵 $$E$$；等一整块 $$B$$ 全部处理完毕，再用一次高算术强度的大矩阵乘法，把整块累积的补偿一次性刷到后面的所有远端坐标（记为 $$\mathrm{tail}$$）。

在本文 $$K\times N$$ 布局下，块 $$B$$ 内每个输入坐标 $$j$$ 记下一行归一化误差：

$$
E_{j,:}=\frac{W_{j,:}-Q(W_{j,:})}{U_{jj}}
$$

块内对后续坐标 $$k\in B\ (k>j)$$ 及时做小范围更新 $$W_{k,:}\leftarrow W_{k,:}-U_{jk}E_{j,:}$$（当 $$k=j$$ 时等价于直接写入 $$Q(W_{j,:})$$）；待块 $$B$$ 结束后，对块外远端行 $$\mathrm{tail}$$ 执行单次矩阵乘法更新：

$$
W_{\mathrm{tail},:}
\leftarrow W_{\mathrm{tail},:}-U_{B,\mathrm{tail}}^\top E_{B,:}
$$

从维度上看，$$U_{B,\mathrm{tail}}^\top$$ 为 $$\lvert\mathrm{tail}\rvert\times\lvert B\rvert$$，$$E_{B,:}$$ 为 $$\lvert B\rvert\times N$$，相乘正好匹配 $$W_{\mathrm{tail},:}$$。延迟更新并没有凭空减少理论乘加次数，而是把大量零散、低效的带宽受限写回，重组为 GPU 最擅长的高吞吐矩阵乘（GEMM）。正是**共享顺序、Cholesky 因子重写与 lazy block updates** 三者协同，才让二阶误差补偿真正跑得动百亿参数模型；把 GPTQ 简单概括成“对 Hessian 求逆再 round”，恰恰漏掉了它得以成立的工程支柱。[论文 §4、Algorithm 1](https://arxiv.org/html/2210.17323v2#S4)

## Damping 与两个不同的分组参数

前面推导假设了 $$H$$ 正定可逆，但有限的校准样本常常无法撑满整个 $$K$$ 维输入空间。举个极端例子：如果校准输入里某两维总是同增同减（比如只看到 $$[1,1]$$），模型根本分不清输出变化归功于哪一维，此时 $$X^\top X$$ 退化为秩 1 矩阵，无法求逆。解决办法是在对角线上叠加一个正的阻尼项（damping）：

$$
H_\lambda=H+\lambda I,\qquad\lambda>0
$$

在精确算术下，只要 $$\lambda>0$$，原本半正定的 $$H$$ 就会变成严格正定矩阵。从优化视角看，这相当于给原目标加上了一项 L2 权重偏移惩罚：

$$
\mathcal{L}_\lambda(\Delta w)
=\mathcal{L}(\Delta w)+\frac{\lambda}{2}\lVert\Delta w\rVert_2^2
$$

也就是说，damping 是在可逆稳定性与忠于原层输出目标之间做的折中：$$\lambda$$ 越大，求逆越稳、权重补偿幅度越克制，但偏离原始输出重建目标也越多。官方实现按 `percdamp * mean(diag(H))` 设定 $$\lambda$$（默认比例系数 `percdamp` 为 0.01）；由于它与对角线均值成正比，前面提到的数据归一化缩放也会同步按比例缩放该阻尼项。

此外，官方实现还会检查对角线为零的所谓“dead”坐标——将其对角线置 1 并把对应权重清零。这类坐标只代表当前校准集里没有激发过该输入通道，如果校准数据覆盖不足，真实线上请求仍可能激活它，因此不能把它当成模型结构上永久无用的通道。[固定版本 dead、damping 处理](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py#L77)

工程配置中还有两个常常同时设为 128 的超参数，名字很像，职责却完全不同：

| 参数 | 控制什么 | 是否改变权重量化格点的共享范围 |
| --- | --- | --- |
| `blocksize` | 每攒满多少个输入坐标，执行一次对远端的批量矩阵补偿 | 否（仅组织计算调度） |
| `groupsize` | 多少个连续权重共享同一套 scale 与 zero point | 是（直接决定表示精度与元数据开销） |

两者取相同数值纯粹是常见默认配置下的巧合。另外，分组量化参数（scale / zero point）既可以在逐块推进时随更新后的权重动态重估，也可以预先固定为 `static-groups`；如果采用动态重估，前面的误差补偿还会反过来改变后续权重的量化格点，因此分析具体导出工具（exporter）时，需结合其分组策略核对细节，而不能直接把固定网格的推导套作逐位等价结论。

官方代码后续还引入了 `act-order`（按 Hessian 对角线从大到小重排输入坐标，优先处理高能量、高敏感通道）和 `true-sequential`（在 Transformer 块内按子层先后顺序推进校准）等工程增强选项，属于建立在核心算法之上的实用改进。启用 `act-order` 重排坐标后，导出阶段必须把权重行顺序还原，并确保 group 索引、重排映射（`g_idx`）与打包布局三者严丝合缝，而不仅仅是恢复张量形状。[固定版本实现](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py)、[对应 README](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md)

## 用标准库核对二维补偿

下面第一段纯标准库代码专门处理有限的二维对称正定 Hessian，同时用直接逆矩阵公式与上三角 Cholesky 因子演示顺序补偿。作为聚焦核心公式的最小可验证参考，一旦遇到维度不符、非正定，或求逆、分解、补偿过程中出现非有限值与非零中间量下溢为零，程序会直接抛出 `ValueError`（即使最终结果在实数意义下可表示，也不做额外的动态范围缩放补救），不充当面向真实大矩阵或病态输入的通用数值线性代数库。

<!-- example: gptq-two-dimensional-compensation -->
```python
from math import sqrt, isfinite, isclose, fsum


def quantize_int4(value):
    if not isfinite(value):
        raise ValueError("finite value required")
    code = min(15, max(0, round(value) + 8))
    return float(code - 8)  # fixed scale=1, zero=8


def gptq_two(h, weights):
    if len(h) != 2 or any(len(row) != 2 for row in h) or len(weights) != 2:
        raise ValueError("this reference requires dimension two")
    if any(not isfinite(v) for row in h for v in row):
        raise ValueError("finite Hessian required")
    if any(not isfinite(v) for v in weights) or h[0][1] != h[1][0]:
        raise ValueError("finite weights and symmetric Hessian required")
    a, c, b = h[0][0], h[0][1], h[1][1]
    diagonal_product, cross_square = a * b, c * c
    if (not isfinite(diagonal_product) or not isfinite(cross_square)
            or (a != 0 and b != 0 and diagonal_product == 0)
            or (c != 0 and cross_square == 0)):
        raise ValueError("determinant outside supported floating range")
    determinant = diagonal_product - cross_square
    if a <= 0 or b <= 0 or determinant <= 0 or not isfinite(determinant):
        raise ValueError("positive definite Hessian required")
    p = [[b / determinant, -c / determinant],
         [-c / determinant, a / determinant]]
    if (any(not isfinite(v) for row in p for v in row)
            or p[0][0] <= 0 or p[1][1] <= 0
            or (c != 0 and p[0][1] == 0)):
        raise ValueError("inverse outside supported floating range")
    u00 = sqrt(p[0][0])
    u01 = p[0][1] / u00
    if not isfinite(u01) or (p[0][1] != 0 and u01 == 0):
        raise ValueError("factor outside supported floating range")
    factor_square = u01 * u01
    if not isfinite(factor_square) or (u01 != 0 and factor_square == 0):
        raise ValueError("factor outside supported floating range")
    tail = p[1][1] - factor_square
    if tail <= 0 or not isfinite(tail):
        raise ValueError("factor outside supported floating range")
    u = [[u00, u01], [0.0, sqrt(tail)]]
    work, result, trace = list(weights), [], []
    for j in range(2):
        chosen = quantize_int4(work[j])
        residual = work[j] - chosen
        error = residual / u[j][j]
        if not isfinite(error) or (residual != 0 and error == 0):
            raise ValueError("normalized error outside supported floating range")
        for k in range(j, 2):
            change = error * u[j][k]
            if (not isfinite(change)
                    or (error != 0 and u[j][k] != 0 and change == 0)):
                raise ValueError("compensation outside supported floating range")
            work[k] -= change
        work[j] = chosen
        if any(not isfinite(v) for v in work):
            raise ValueError("nonfinite compensation")
        result.append(chosen)
        trace.append(work.copy())
    return result, trace, p, u


x = [[1.0, 0.5], [0.0, sqrt(3) / 2]]
w = [0.49, 0.49]
h = [[2.0, 1.0], [1.0, 2.0]]


def sse(candidate):
    return fsum(fsum(v * (q - old) for v, q, old in zip(row, candidate, w)) ** 2
                for row in x)


q, trace, p, u = gptq_two(h, w)
delta = [-0.49 * p[i][0] / p[0][0] for i in range(2)]
assert isclose(delta[1], 0.245)
assert isclose(trace[0][1], 0.735)
assert isclose(sse(trace[0]), 0.180075)
assert q == [0.0, 1.0]
assert isclose(sse(q), 0.2503)
assert isclose(sse([quantize_int4(v) for v in w]), 0.7203)
assert isclose(u[1][1] ** 2, 0.5)
assert not isclose(u[1][1] ** 2, p[1][1])
print({"trace": trace, "quantized": q, "SSE": sse(q)})
```

这段程序同时核对了原始逆形式与 Cholesky 因子形式：第一步用 $$P$$ 直接算出 0.245 的补偿，顺序循环则逐行读取 $$U$$，两条路径得出完全一致的轨迹。刻意把维度控制在二维，是为了让读者能直接手算核对每一个中间数字，把底层机制看透。

## 局部连续最优为什么不保证最终优于 RTN

既然每一步都在最小化当前输出误差，GPTQ 最终的离散解是不是一定比直接 RTN 更好？答案是否定的。考虑下面这组三维数据：

$$
X=\begin{bmatrix}1&1&1\\0&1&1\\0&0&1\end{bmatrix},
\qquad
w=\begin{bmatrix}-0.4\\-0.4\\0.2\end{bmatrix}
$$

沿用相同的 16 点网格 $$\{-8,\ldots,7\}$$，不启用 damping、`act-order` 或网格重估，按 $$0\to1\to2$$ 顺序推进，精确连续补偿的轨迹如下：

| 固定步骤 | 补偿后的权重 | 当前层 SSE |
| --- | --- | ---: |
| 第一维固定到 0 | $$[0,-0.6,0.2]$$ | 0.08 |
| 第二维固定到 -1 | $$[0,-1,7/15]$$ | 约 0.186667 |
| 第三维固定到 0 | $$[0,-1,0]$$ | 0.84 |

最终结果的 SSE 为 0.84，反而明显高于直接 RTN（得到 $$[0,0,0]$$）的 0.44。而在全部 $$16^3=4096$$ 个格点组合中穷举搜索，唯一全局最优解其实是 $$[-1,0,0]$$，SSE 仅为 0.24。

问题出在贪心决策的不可逆性：第一步把第一维钉在 0 时，算法假设后两维可以一直连续微调，因此看似误差很小（0.08）；但后面被迫舍入时，第三维从 $$7/15$$ 突然跌到 0 引发了较大的跳变，此时算法却再也不能回头去改第一维。换言之，每一步都在“先前决定已锁死、剩余坐标暂且连续”的假设下最优，但最终所有坐标都要落回离散格点，中间过程的低误差并不能充当最终误差的上界。

下面用独立脚本验证这个三维反例。代码显式给出 $$U$$ 并校验 $$HP=I$$ 与 $$P=U^\top U$$，穷举搜索也严格限定在相同的 16 点网格内，确保口径一致。

<!-- example: gptq-discrete-counterexample -->
```python
from itertools import product
from math import sqrt, fsum, isclose

x = [[1.0, 1.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]
w = [-0.4, -0.4, 0.2]
h = [[2.0, 2.0, 2.0], [2.0, 4.0, 4.0], [2.0, 4.0, 6.0]]
p = [[1.0, -0.5, 0.0], [-0.5, 1.0, -0.5], [0.0, -0.5, 0.5]]
u = [[1.0, -0.5, 0.0], [0.0, sqrt(3) / 2, -1 / sqrt(3)],
     [0.0, 0.0, 1 / sqrt(6)]]

for i in range(3):
    for j in range(3):
        assert isclose(fsum(h[i][k] * p[k][j] for k in range(3)),
                       float(i == j), abs_tol=1e-12)
        assert isclose(fsum(u[k][i] * u[k][j] for k in range(3)),
                       p[i][j], abs_tol=1e-12)


def quantize(v):
    return float(min(15, max(0, round(v) + 8)) - 8)


def sse(candidate):
    return fsum(fsum(v * (q - old) for v, q, old in zip(row, candidate, w)) ** 2
                for row in x)


work, trace = w.copy(), []
for j in range(3):
    chosen = quantize(work[j])
    error = (work[j] - chosen) / u[j][j]
    for k in range(j, 3):
        work[k] -= error * u[j][k]
    work[j] = chosen
    trace.append(work.copy())

rtn = [quantize(v) for v in w]
scores = [(sse(candidate), candidate) for candidate in product(range(-8, 8), repeat=3)]
best_loss = min(loss for loss, _ in scores)
best = [candidate for loss, candidate in scores if isclose(loss, best_loss)]
assert len(scores) == 4096
assert work == [0.0, -1.0, 0.0]
assert isclose(trace[1][2], 7 / 15)
assert isclose(sse(work), 0.84)
assert isclose(sse(rtn), 0.44)
assert isclose(best_loss, 0.24) and best == [(-1, 0, 0)]
print({"trace": trace, "sequential_SSE": sse(work),
       "RTN_SSE": sse(rtn), "global_best": best, "best_SSE": best_loss})
```

这个反例清晰划出了 GPTQ 的理论边界：顺序连续补偿本质上是贪心近似，既不保证整层离散全局最优，也不保证对任意输入与任意固定顺序都优于 RTN。它在实际大模型上表现出的精度优势是一种经验收益，落地时仍需在目标模型、校准集与具体任务上实测验证。

## 落在格点上与真正存成低位权重是两步

读懂算法之后，还要把“量化重建值”与“低位压缩存储”区分开。官方 `gptq.py` 完成补偿后，先把量化后的浮点重建值写回原权重张量——此时虽然所有权重都落在了有限格点上，张量的数据类型（dtype）仍可能是 FP16，单凭这一步并不会自动省出显存。

真正实现存储压缩需要第二步：把格点值还原为整数编码（code），按特定位序紧凑打包（packing）进 32-bit 等宽整型容器中，并配套保存 scale、zero point 与分组映射布局。以固定官方版本的 `quant.py` 为例，`quantize` 输出的是浮点重建值 $$s(q-z)$$，直到 `Quant3Linear.pack` 才真正把 3-bit 整数编码压入整型缓冲区，二者分别对应数值补偿与物理打包两个阶段。[固定版本 quant.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py)

到了推理执行阶段，底层核函数（kernel）还需要认识这套打包布局。GPTQ 本身属于仅权重量化（weight-only quantization），激活值仍保持浮点（如 FP16），并不会随之变成 INT4。原论文中的单 token（batch=1）矩阵向量乘路径在读取低位权重时动态解包还原为浮点再做计算——加速主要来自大幅降低高带宽显存（HBM）的权重读取流量，而非将全部乘法替换成原生 INT4 Tensor Core 指令。此外，该固定版本源码里的 `Quant3Linear` 仅实现了单 token 路径，后续生态中的 ExLlama、Marlin 等 GPTQ 后端则有各自的打包格式与批处理核函数。[论文 §5 Practical Speedups、§6](https://arxiv.org/html/2210.17323v2#S5)、[Quant3Linear.forward](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py#L186)

因此，评估一个“GPTQ 模型”至少要分清三层事实：离线采用了哪套补偿与分组规则、导出文件写入了什么物理编码布局，以及推理后端如何解包和执行这些编码。层重建误差下降只说明第一层有效，打包正确性、端到端精度和实际吞吐仍需逐层验证。

## 从层重建走向实际模型

校准集决定了算法能看见哪些输入方向。业务领域、上下文长度、对话模板以及模型中间隐状态的变化，都会影响这份统计对线上真实流量的代表性。而且逐层推进时，前面已量化的层会改变后面各层的实际输入分布；如果整网始终复用原始高精度模型的静态激活来校准，就会忽略层间的误差累积。

为此，GPTQ 论文在逐块量化时，会把校准样本重新送过刚刚量化完的 Transformer block，用更新后的输出作为下一个 block 的校准输入，让后续层的二阶统计能够“看见”并顺手补偿前层引入的误差。不过，这种误差感知依然是逐块局部的，最终上线仍离不开目标任务上的端到端评测。[论文 §5 Setup](https://arxiv.org/html/2210.17323v2#S5)

放在整个量化方法谱系里看，GPTQ 的核心武器十分鲜明：借助输入相关的二阶结构，在逐个加入离散约束时动态重新分配误差。与 [LLM.int8()]({% post_url 2026-02-02-llm-int8-outlier-decomposition %}) 在运行时把异常通道拆进高精度分支不同，GPTQ 把补偿全部离线折叠进了静态权重；与 [AWQ]({% post_url 2026-06-05-awq-activation-aware-weight-quantization %}) 通过通道缩放来保护重要权重不同，它直接求解每个约束下的连续补偿方向。

理清连续重建目标、离散贪心决策与分块打包工程这三条边界之后，GPTQ 就不再是一句笼统的“用 Hessian 做 4-bit”。它是一套围绕层输出重建建立起来的误差补偿框架，而具体到某个模型是否划算，最终要由真实输入、导出产物与目标核函数的实测结果来回答。

## 参考资料

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers v2](https://arxiv.org/html/2210.17323v2)，§3–4、Algorithm 1、§5–6；[2022 年首次公开与版本历史](https://arxiv.org/abs/2210.17323)。
- [官方 gptq.py 固定版本](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/gptq.py)，commit `2d65066eeb06a5c9ff5184d8cebdf33662c67faf`，2023-07-11。
- [同版本 quant.py](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py) 与 [README](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/README.md)。
