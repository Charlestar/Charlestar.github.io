---
layout: post
title: "原生 FP4 预训练：Quartet II、TetraJet-v2 与反向传播里的随机舍入"
subtitle: "从前向 RTN 截断到反向无偏随机舍入、Hadamard 旋转与振荡抑制，拆解万亿 Token 级 NVFP4/MXFP4 训练配方"
date: 2026-11-13
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: model-quantization
series_order: 115
technology_year: 2026
tags: [模型量化, 分布式训练, GPU优化]
---

在上一篇 [NVFP4 与 MXFP4 微块浮点格式]({% post_url 2026-11-08-nvfp4-mxfp4-format %}) 中，我们把 E2M1 的 16 种码点、E8M0 与 E4M3FN 两级缩放以及 $$K$$ 维分组矩阵乘拆得一清二楚。在推理场景里，权重静态校准、激活前向单程通过，4-bit 浮点已相当成熟；可一旦走进**从零开始的万亿 Token 级原生 FP4 预训练**，整个数值世界瞬间翻脸——

- 硬件红利极其诱人：NVIDIA Blackwell 的 Tensor Core 对 MXFP4/NVFP4 提供了原生分组 GEMM 与硬件随机舍入指令，相比 BF16 在 GB200 上可提供 **4×**、在 GB300 上可提供 **6×** 的峰值算力（相比 FP8 再提速 **2×–3×**），操作数显存再砍半（NVIDIA `arXiv:2509.25149v2` Table 1）；
- 可如果直接把三个训练 GEMM 全塞进最近偶数舍入（RTNE / RTN）的 E2M1 里，模型往往跑不到万亿 Token 就会出现 Loss 平台期、剧烈振荡甚至彻底发散。

从 2025 年底到 2026 年中，四篇里程碑工作一层层剥开了原生 FP4 预训练的真实失效机理与解法：
1. **NVIDIA 10T Token 配方（[*Pretraining Large Language Models with NVFP4*，`arXiv:2509.25149v2`](https://arxiv.org/abs/2509.25149)，2025 年 9 月 / 2026 年 3 月）**：首次跑通 **12B 模型、10 万亿 Token** 的 NVFP4 预训练，在 MMLU-Pro 上以 `62.58%` 紧贴 FP8 的 `62.62%`，并量化证明 MXFP4 需多训 **36% Token** 才能追平 NVFP4；
2. **TetraJet-v2（[*Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control*，`arXiv:2510.27527v3`](https://arxiv.org/abs/2510.27527)，清华 × 博世，2025 年 10 月 / 2026 年 5 月）**：攻克**全线性层** FP4 训练中的反向对齐、后期**权重振荡（OsciReset）**与结构化激活异常通道（OutControl），将全 FP4 与 BF16 的差距平均缩小 **51.3%**，并在 RTX 5090 上跑出相比 FP8 **1.67×** 的端到端加速；
3. **Quartet II（[*Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation*，`arXiv:2601.22813v2`](https://arxiv.org/abs/2601.22813)，ISTA / Dan Alistarh 团队，2026 年 1 月 / 2026 年 6 月）**：直击逐元素 FP4 随机舍入（SR）高达 2.6× 的方差税，提出 **MS-EDEN** 把随机性从 4-bit 元素搬到 8-bit E4M3 块缩放因子上，在保持数学无偏的同时将量化误差压低 **2 倍以上**；
4. **收缩偏差与 UFP4（[*Rethinking Shrinkage Bias in LLM FP4 Pretraining*，`arXiv:2606.20381v1`](https://arxiv.org/abs/2606.20381)，蚂蚁 Ling 团队，2026 年 6 月）**：指出非均匀 E2M1 刻度自身的几何不对称会造成逐层累乘的**收缩偏差（Shrinkage Bias）**，且会被 Hadamard 旋转放大，提出均匀 4-bit 网格配方 **UFP4**，在 **124B MoE** 长程预训练上进一步收窄相对 BF16 的损失差距。

本文沿着“**前反向三 GEMM 的数值不对称 → NVIDIA 10T 基线与 2D 缩放权衡 → Quartet II 的 MS-EDEN 与后置范围对齐核函数 → TetraJet-v2 的 OsciReset 与 OutControl → E2M1 收缩偏差与 UFP4 反思 → 可执行 CPU 算例核验**”彻底拆解 2026 年的原生 FP4 预训练技术栈。

## 一、三个 GEMM 的数值失衡：为什么前向用 RTN，反向必须无偏？

一个标准线性层（输入 $$\mathbf{X} \in \mathbb{R}^{N \times D}$$，权重 $$\mathbf{W} \in \mathbb{R}^{C \times D}$$，输出 $$\mathbf{Y} \in \mathbb{R}^{N \times C}$$）在一次训练步里要完成三次大矩阵乘法：

$$
\mathbf{Y} = \mathbf{X}\mathbf{W}^\top \;\;(\text{Fprop}), \qquad
d\mathbf{X} = d\mathbf{Y}\,\mathbf{W} \;\;(\text{Dgrad}), \qquad
d\mathbf{W} = d\mathbf{Y}^\top\mathbf{X} \;\;(\text{Wgrad})
$$

在 [混合精度训练]({% post_url 2026-02-25-mixed-precision-training-loss-scaling %}) 的 FP16/BF16 与 [FP8 时代]({% post_url 2026-03-01-fp8-formats-scaling-llm-inference %})，最近偶数舍入（RTN）基本通吃前反向；可一旦跌进只有 8 个非负幅值 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` 的 E2M1，**前向与反向的数学目标彻底分道扬镳**：

- **前向传播（Fprop）追求最小表示误差（MSE）**：权重和激活决定了当前前向函数 $$f_\theta(x)$$ 的表达精度。如果在前向使用随机舍入（SR），随机噪声会把单次量化 MSE 暴涨约 **2.6×**（Quartet II Table 1：$$\mathcal{N}(0,1)$$ 上 $$23.5 \times 10^{-3}$$ vs $$9.0 \times 10^{-3}$$），直接破坏模型容量；因此所有主流 FP4 配方在前向一律采用确定性 **RTN**。
- **反向传播（Dgrad / Wgrad）死守梯度无偏性（$$\mathbb{E}[Q(g)] = g$$）**：随机梯度下降与 AdamW 可以容忍零均值随机噪声（跨 Batch 与跨步自动抵消），却**绝不容忍系统性方向偏差**。在 E2M1 里，任何归一化幅值落在 $$\lvert g_i \rvert / s_g < 0.25$$ 区间的小梯度，在 RTN 下都会被**确定性清零**！由于梯度块往往被单个大梯度拉高了共享块缩放因子 $$s_g$$，成片小梯度在 RTN 下被持续截断为 0，长程累积后直接把优化方向带偏。

### 1.1 随机舍入（SR）与容易踩坑的 `16/17` 缩放保护因子

对任意落在相邻 E2M1 刻度 $$q_1 \le u < q_2$$ 之间的归一化数值 $$u = x_i / s$$，**随机舍入（Stochastic Rounding, SR）**按距离反比随机落点：

$$
\Pr\!\left[\mathrm{SR}(u) = q_2\right] = \frac{u - q_1}{q_2 - q_1}, \qquad \Pr\!\left[\mathrm{SR}(u) = q_1\right] = \frac{q_2 - u}{q_2 - q_1}
$$

立刻验证期望：$$\mathbb{E}[\mathrm{SR}(u)] = q_1 \cdot \frac{q_2 - u}{q_2 - q_1} + q_2 \cdot \frac{u - q_1}{q_2 - q_1} = u$$。即便 $$u = 0.18 < 0.25$$，SR 也会以 $$36\%$$ 概率舍入到 `0.5`、$$64\%$$ 概率舍入到 `0`，数学期望严格等于 `0.18`，彻底消除小梯度系统性清零偏差！

但这里藏着一个极易被忽略的 **NVFP4 硬件无偏性边界**（Quartet II §3.1）：SR 的无偏性有一个硬前提——**绝不能发生饱和截断（$$\lvert u \rvert \le 6.0$$）**！如果按普通公式算出理想块缩放 $$s_g^\star = \mathrm{amax}_g / (6 s_{\mathrm{global}})$$ 再做 FP8 E4M3 RTN 舍入，E4M3 仅有 3 位尾数（在 $$[1, 2)$$ 区间相邻步长为 $$1/8$$，向下舍入的最大相对缩水比发生在中点 $$1.0625 = 17/16$$ 舍入到 $$1.0$$ 时）。一旦 $$s_g$$ 向下舍入，除以变小后的 $$s_g$$ 会把块内最大值顶到 $$6 \times \frac{17}{16} = 6.375 > 6$$ 触发饱和截断，瞬间毁掉 SR 的无偏性！因此 Quartet II 显式在缩放分母乘入保护因子 **`16/17`**（对应 MXFP4 里 Tseng et al. 的 `3/4`）：

$$
x^{\mathrm{FP32}} = \frac{\max_i \lvert x_i \rvert}{6.0 \cdot \frac{16}{17} \cdot 448.0}, \qquad
x_g^{\mathrm{FP8}} = \mathrm{RTN}_{\mathrm{FP8}}\!\left(\frac{\max_{i \in g} \lvert x_i \rvert}{x^{\mathrm{FP32}} \cdot 6.0 \cdot \frac{16}{17}}\right)
$$

从而在任意 E4M3 舍入方向下都能严格保证 $$\lvert x_i \rvert / (x_g^{\mathrm{FP8}} x^{\mathrm{FP32}}) \le 6.0$$，守住真正的数学无偏性。

## 二、NVIDIA 10T Token 配方：四根支柱与 MXFP4 的 36% 算力代差

NVIDIA 在 **`arXiv:2509.25149v2`** 中用 12B 参数的混合 Mamba-Transformer（Nemotron-Nano-12B-v2 架构，62 块：6 Self-Attention + 28 FFN + 28 Mamba-2）跑完了公开文献迄今最长的 **10 万亿 Token** NVFP4 预训练，并系统拆解出工业级稳态四支柱（§4）：

1. **选择性保留约 15%–16% 敏感线性层为高精度（§4.1）**：全网所有线性层全量化到 FP4 会在末尾若干块引发发散（因为临近输出端需要更宽动态范围与尾数）。12B 实测将首 2 块与末 8 块（共占线性层 16%）保留在 BF16（消融显示仅留末 4 块也可稳定），同时 Embedding、LM Head、RMSNorm、非线性层、Attention Softmax/BMM、FP32 主权重与优化器状态维持高精度；
2. **权重采用 2D `16×16` 块缩放保证前反向一致（§4.3）**：如我们在 [前文 §6]({% post_url 2026-11-08-nvfp4-mxfp4-format %}) 用反例证明的，微块沿归约维切片会导致 $$Q(W)^\top \ne Q(W^\top)$$。若前向按行分块、反向 Dgrad 转置后按列重新量化，反向求导的权重 $$W_{\mathrm{bprop}}$$ 与前向 $$W_{\mathrm{fprop}}$$ 实际是两个不同矩阵，破坏链式法则！NVIDIA 的解法是对权重施加 **2D `16×16` 方形块缩放**（传入 Tensor Core 时按 `1×16` 复制同一 E4M3 scale），确保转置前后量化值严格一致；激活与梯度则保留精细的 `1×16` 缩放；
3. **仅在 Wgrad 输入施加 `d = 16` 随机 Hadamard 变换（RHT，§4.2）**：借鉴 [QuaRot / SpinQuant 旋转平滑异常值]({% post_url 2026-08-10-quarot-spinquant-rotation %})，对 Wgrad 的两个操作数沿内积维右乘正交矩阵 $$\mathbf{S}_{16}\mathbf{H}_{16}$$（全场共享单一随机符号向量）打散异常值；因不想破坏权重 2D 一致性且小规模消融显示 Fprop/Dgrad 无明显收益，故不旋转权重；
4. **仅对梯度启用随机舍入（§4.4）**：激活与权重保持 RTN，梯度使用硬件 SR。

这套配方的 10T Token 实测极具说服力（Table 2）：稳定期 NVFP4 相对 FP8 的验证 Loss 误差全程低于 **1%**，末期学习率衰减阶段略扩至 **1.5%**（若在最后衰减期切回 BF16/MXFP8 还可进一步抹平）；下游任务上 **MMLU-Pro 达 `62.58%`（FP8 `62.62%`）**、General `69.82` vs `68.99`、Math `86.88` vs `86.20`，仅代码评测略落后（`56.67` vs `59.52`）。

更具工程指导意义的是 §5 的 **8B / 1T Token 对照实验（NVFP4 vs MXFP4）**：在同一套四支柱配方下（MXFP4 配套 `d = 32` RHT），相对 BF16 基线，NVFP4 的损失误差约 **1.5%**，而 MXFP4 达 **2.5%**；为了追平 NVFP4 的最终验证 Loss，**MXFP4 必须多训 36% 的 Token（`1.36T` vs `1.0T`）**！细粒度 `1×16` 分块叠加带 3 位尾数的 E4M3 局部缩放，在长程预训练里直接转化成了真金白银的算力节约。

## 三、Quartet II：用 MS-EDEN 把随机性从 4-bit 元素搬到 8-bit 缩放因子

NVIDIA 配方虽然跑通了 10T Token，但留下了两块肉眼可见的精度折损：
1. **2D `16×16` 权重分块太粗**：256 个权重共享 1 个 E4M3 scale，在 $$\mathcal{N}(0, 1)$$ 上前向 MSE 从原生 `1×16` 的 $$9.0 \times 10^{-3}$$ 恶化到 **$$12.4 \times 10^{-3}$$**（劣化 38%）；
2. **逐元素 FP4 SR 的方差爆炸**：为了换取无偏，对每个 4-bit 元素抛硬币让 MSE 从 $$9.0 \times 10^{-3}$$ 飙升到 **$$23.5 \times 10^{-3}$$**（暴涨 **2.6×**）！

IST Austria（Dan Alistarh 团队）继初代 MXFP4 配方 Quartet（`arXiv:2505.14669`）之后，在 **`arXiv:2601.22813v2`（Quartet II）** 中给出了极其优雅的破局方案——**MS-EDEN（MicroScaling EDEN）**。

### 3.1 核心洞察：为什么不把随机舍入挪到 FP8 块缩放因子上？

分布式优化里的经典 EDEN 算法（Vargaftik et al., 2022）证明：只要先对向量做随机正交旋转 $$\mathrm{RHT}(\mathbf{x}, \omega)$$，再用确定性 RTN 量化，最后乘上内积能量校正标量：

$$
S = \frac{\langle \mathbf{x}, \mathbf{x} \rangle}{\langle \mathrm{RHT}(\mathbf{x}, \omega),\, Q(\mathrm{RHT}(\mathbf{x}, \omega)) \rangle}
$$

逆旋转后的估计量在大维度下渐近严格无偏！但标准 EDEN 无法直接塞进 NVFP4：实测 $$S \in [0.94, 1.06]$$，需要高精度存储，而 NVFP4 的块缩放因子是 E4M3 FP8，相邻最小相对步长高达 `×1.0625`，直接 RTN 存不下 $$S$$ 的微小修正。

**MS-EDEN（Quartet II Algorithm 1）的灵光一闪**在于把两件事合二为一：
1. 按块（如 `d = 128`）对输入向量施加随机 Hadamard 旋转 $$\mathbf{x}^{\mathrm{RHT}}$$；
2. 对旋转后的 4-bit 元素使用**确定性截断 RTN**（引入 $$\mathcal{N}(0,1)$$ MSE 最优轻微裁剪系数 $$s = \frac{1}{0.93} \cdot 6 \cdot \frac{16}{17}$$，并把初始 E4M3 scale 上限刻意封顶在 `256.0` 而非 `448.0`，为后续向上校正预留防溢出余量！）；
3. 对每个 16 元素微块计算局部 EDEN 能量校正因子：

   $$
   S_g = \frac{\langle \mathbf{x}_g^{\mathrm{RHT}},\, \mathbf{x}_g^{\mathrm{RHT}} \rangle}{\langle \mathbf{x}_g^{\mathrm{RHT}},\, \mathbf{x}_g^{\mathrm{RTN}} \rangle}
   $$

4. **只在 8-bit E4M3 块缩放因子上执行随机舍入**：$$x_g^{\mathrm{FP8}} \leftarrow \mathrm{SR}_{\mathrm{FP8}}(S_g \cdot x_g^{\mathrm{FP8}}, \omega_{\mathrm{SR}})$$！

这招一举三得：4-bit 元素本体完全免受逐元素 SR 的剧烈方差污染；8-bit FP8 有 3 位尾数，在其上做 SR 引入的方差比 4-bit 低一个数量级；同时 Corollary 3.1 严格保证双重随机性下的无偏性 $$\mathbb{E}_{\omega_{\mathrm{RHT}}, \omega_{\mathrm{SR}}}[\mathrm{RHT}^{-1}(\hat{\mathbf{x}})] = \mathbf{x}$$（且 GEMM 两侧使用同一旋转种子 $$\omega_{\mathrm{RHT}}$$ 时，$$\mathrm{RHT}$$ 与 $$\mathrm{RHT}^\top$$ 在内积中自动抵消，无需显式逆旋转！）。

在 $$\mathcal{N}(0,1)$$ 标准对照中（Quartet II Table 1），各方案单次量化 MSE（$$\times 10^{-3}$$）差距触目惊心：

| NVFP4 量化方案 | 块形状 | MSE ($$\times 10^{-3}$$) | 是否无偏 | 角色定位 |
| --- | --- | ---: | --- | --- |
| RTN | `16×16`（2D 方块） | 12.4 | 否 | NVIDIA 权重前向基线 |
| RTN | `1×16`（原生微块） | 9.0 | 否 | 原生前向基线 |
| **RTN + Four Over Six（`4/6`）** | **`1×16`** | **7.6** | **否** | **Quartet II 前向方案** |
| 逐元素 SR | `1×16` | 23.5 | 是 | 传统无偏反向方案（方差过高） |
| **MS-EDEN** | **`1×16`** | **9.4** | **是** | **Quartet II 反向方案（误差直降 >2×！）** |

### 3.2 前向 `4/6` 的无偏陷阱与后置范围对齐核函数（ER-NVFP4）

借助 MS-EDEN 的超低方差，Quartet II 在前向果断放弃了粗糙的 `16×16` 权重分块，改用原生 `1×16` 并叠加 MIT/NVIDIA 提出的 **Four Over Six（`4/6`，Cook et al., `arXiv:2512.02010`）** 自适应网格选择——对每个 16 元素微块分别试算把块最大值映射到 `4.0` 与 `6.0` 两种局部 scale，取 MSE 更低者（把前向 MSE 压低至 $$7.6 \times 10^{-3}$$）；到反向时再将保存的量化权重/激活反量化、转置并用 MS-EDEN 重新量化。论文 §4.2 还顺手纠正了一个常见误解：**即便 `4/6` 的两个候选分支各自用 SR 做到无偏，依据数据动态挑选更低 MSE 分支的动作本身就会引入选择偏差**，因此 `4/6` 只能用于前向，绝不能塞进反向梯度估计！

工程实现上（Quartet II §7 & Table 2），NVFP4 的张量级全局 `amax` 规约是一道天然全局同步屏障，朴素融合核函数不得不把整个张量读两遍、做两次 Hadamard 旋转。Quartet II 提出 **后置范围对齐（Post Hoc Range Alignment / ER-NVFP4）**：
- **Kernel 1**：只读并旋转张量一次，先用 BF16 承载的宽范围 `E8M3` 伪缩放量化出 FP4 payload，同时在片上归约全局 `amax` 并算出每块校正系数 $$S_g$$；
- **Kernel 2**：不再碰庞大的 4-bit payload，仅加载极小的 `E8M3` 伪缩放缓冲区，结合全局 `amax` 把指数平移进 E4M3 合法范围并叠加 $$\mathrm{SR}_{\mathrm{FP8}}(S_g \cdot s_g)$$。

这直接将每块 `mma.m16n8k16` 调用砍半（`2 → 1`），全局显存搬运量减少约 **20%**（`13.5 → 11.0 bits/elem`），Kernel 2 耗时不足 Kernel 1 的 1/10。实测在 **RTX 5090** 上线性层跑出最高 **4.2×** 相对 BF16 的加速，在 **B200** 上 22B 模型尺寸达 **2.5×**（1B 端到端真实训练吞吐 **> 1.8×**）；在 Llama 消融与搭配 [Muon 优化器]({% post_url 2026-10-29-muon-muonclip-matrix-orthogonalized-optimizer %}) 的 Nanochat（高达 1.9B / 38B Token）预训练中，相比既有 NVFP4 配方将与 BF16 的验证损失差距再砍 **15%–25%**。

## 四、TetraJet-v2：把全线性层 FP4 里的权重振荡与异常通道彻底按住

与 Quartet II 聚焦“低方差无偏估计器”形成绝妙互补，清华朱军/陈键飞团队与博世研究院在 **`arXiv:2510.27527v3`（TetraJet-v2）** 中把目光投向了**不留任何 BF16 逃生层、全部 Transformer 线性层 100% 走 NVFP4** 的极限全量化训练（FQT），在 OLMo-2（70M/52B、150M/107B、370M/212B Token）上揪出了量化误差之外的两大**优化动力学杀手**：

### 4.1 双块缩放与严格链式法则对齐（§2.2–2.3）

TetraJet-v2 首先用 **`1×128` 外块 + `1×16` 内块** 的双块缩放替代了全张量全局 `amax` 扫描，既免去跨整张张量的全局归约，又进一步收窄外块动态范围；权重也改用精细 `1×16`（不妥协成 `16×16`），并在反向 Dgrad/Wgrad 中严格对**前向真实参与运算的量化张量 $$\hat{\mathbf{W}}, \hat{\mathbf{X}}$$** 施加双侧随机舍入：

$$
\mathbf{Y} = \hat{\mathbf{X}}\widehat{\mathbf{W}^\top}, \qquad
d\mathbf{X} = Q_S^{(3)}(d\mathbf{Y})\,Q_S^{(4)}(\hat{\mathbf{W}}), \qquad
d\mathbf{W} = Q_S^{(5)}(d\mathbf{Y}^\top)\,Q_S^{(6)}(\hat{\mathbf{X}})
$$

### 4.2 OsciReset：终结训练后期的权重振荡（§3）

当训练进入后半程学习率衰减至接近 0 时，作者在 OLMo-2 权重分布（Fig. 1）上观察到一个惊人现象：越来越多高精度主权重的缩放值 $$w / s$$ 聚集在 E2M1 相邻格点的**判决中点**附近（例如 `0` 与 `0.5` 之间的阈值 `0.25`）。只要 $$w/s \in (0.25, 0.25 + \varepsilon)$$，量化值就是 `0.5`；极小一步反向梯度把它推过 `0.25`，量化权重瞬间暴跌 `0.5` 跳回 `0`；下一步梯度再推回来——**主权重几乎原地踏步，量化权重却在两个离散格点之间疯狂横跳！**

TetraJet-v2 在滑动窗口 $$t = 1, \dots, T_0$$ 内用主权重累计移动距离与量化权重累计跳变距离之比定义**振荡风险（OsciRisk）**：

$$
\mathrm{dist}_M(w) = \sum_{t=1}^{T_0} \lvert w^{(t)} - w^{(t-1)} \rvert, \qquad
\mathrm{dist}_Q(w) = \sum_{t=1}^{T_0} \lvert Q(w^{(t)}) - Q(w^{(t-1)}) \rvert, \qquad
\mathrm{OsciRisk}(w) = \frac{\mathrm{dist}_Q(w)}{\mathrm{dist}_M(w)}
$$

论文在 Fig. 4 实测发现，此前在视觉 Transformer（ViT）上管用的三套老办法（Q-EMA 滑动平均、Freeze 冻结振荡权重、Dampen 加 $$\lambda \lVert W - Q(W)\rVert^2$$ 正则）搬到 LLM 上**全部导致最终困惑度恶化**——因为冻结直接掐死了参数后续适应能力，正则项则扭曲了语言模型目标函数。

**OsciReset（Algorithm 1）** 的处理方式简单到近乎反直觉：在学习率衰减后期，只要某参数满足 $$\mathrm{OsciRisk}(w_i) \ge \tau_{\mathrm{osci}}$$，就**直接把主权重重置到它当前所处量化格点的正中心**：

$$
w_i \leftarrow w_{\mathrm{FP4}, i} \cdot \mathrm{scale}_i
$$

为什么它有效？
1. **重置瞬间零扰动**：重置前后量化权重 $$Q(w_i)$$ 完全不变，不会破坏模型当前前向输出；
2. **打破死循环且不冻结**：把 $$w_i$$ 拉离 `0.25` 悬崖、推回 `0` 或 `0.5` 稳态中心，立刻停止无效翻转，同时允许它在后续真正持续的梯度推动下自由迁移。

而且无需跟踪全量参数——只需记录距阈值最近的 **Top-5%** 权重即可捕获绝大多数振荡，额外显存开销低至 **`~0.6 B/param`** 且天然随分布式分片摊薄。

### 4.3 OutControl 与全量化损失拆解（§4 & §5.4）

在异常值治理上，TetraJet-v2 发现：**反向传播中对 $$d\mathbf{X}$$ 和 $$d\mathbf{W}$$ 两个 GEMM 同时施加 RHT 均有收益，但在前向直接加 RHT 反而让 E2M1 训得更差！** 于是他们设计了 **OutControl**：
- 反向双 GEMM 施加块状 RHT；
- 前向借用 [LLM.int8() 异常通道分离]({% post_url 2026-02-02-llm-int8-outlier-decomposition %}) 的直觉，在训练极早期（约 1% 进度）统计 50 步激活通道 $$\ell_2$$ 范数，**静态锁定 Top `p = 10%` 持久异常通道保留在 FP8**，其余 90% 通道走 NVFP4，免去了动态筛选的运行时开销。

最终在 OLMo-2 370M / 212B Token 严格全线性层 FP4 预训练上（Table 1–2），C4 验证 PPL 从 NVIDIA 全 FP4 配置的 `26.20` 与 Quartet 的 `26.16` 一路降至 TetraJet-v2-base 的 `25.50` 与 **TetraJet-v2-full 的 `25.11`**（BF16 基线 `23.70`），平均收窄 BF16 差距 **51.3%**，并在 RTX 5090 上相对 TransformerEngine FP8 取得 **1.83× 线性层加速 / 1.67× 端到端加速**。更宝贵的是 Table 3–4 给出的**逐组件损失拆解（370M / 52B）**：
- 按张量拆解：前向激活 `fwd.X` 贡献 `+0.44` PPL，是权重 `fwd.W`（`+0.22`）与整个反向 `bwd.dX+dW`（`+0.21`）的两倍，堪称**头号精度瓶颈**；
- 按模块拆解：MLP 远比 Attention 敏感，尤其是受 SwiGLU 乘法放大异常值冲击的 `mlp.ffn2`（单独切回 BF16 即可挽回 `-0.35` PPL，占全部 `-0.83` 差距的四成以上）。

## 五、E2M1 格式自身的暗伤：收缩偏差（Shrinkage Bias）与 UFP4 的反思

读完 NVIDIA 与 TetraJet-v2，一个悬案浮出水面：**既然随机 Hadamard 旋转（RHT）如此擅长打散异常值，为什么在前向（以及 NVIDIA 的 Dgrad）对 E2M1 张量施加 RHT 反而常常适得其反？**

2026 年 6 月，蚂蚁集团 Ling 团队在 **`arXiv:2606.20381v1`（*Rethinking Shrinkage Bias in LLM FP4 Pretraining*）** 中给出了一个直抵底层数制的几何解释——**收缩偏差（Shrinkage Bias）**！

### 5.1 几何根源：E2M1 非均匀格点的不对称舍入区间

考察任意单调非负码本 $$G_+ = \{q_0, q_1, \dots, q_n\}$$ 中一个内部刻度 $$q_i$$。在最近偶数舍入（RTNE）下，落入 $$q_i$$ 的区间左半宽为 $$\ell_i = (q_i - q_{i-1})/2$$，右半宽为 $$r_i = (q_{i+1} - q_i)/2$$。只要区间内归一化幅值 $$t = \lvert x \rvert / s$$ 的局部密度近似均匀，该区间内的条件期望舍入误差可由极简积分精确算出（UFP4 Eq. 2）：

$$
\mathbb{E}\!\left[\rho_G(t) - t \;\middle|\; t \in \mathcal{B}_i\right]
= \frac{1}{\ell_i + r_i}\int_{-\ell_i}^{r_i}(-u)\,du
= \frac{\ell_i - r_i}{2}
= \frac{2q_i - q_{i-1} - q_{i+1}}{4}
$$

把 E2M1 刻度 `{0, 0.5, 1, 1.5, 2, 3, 4, 6}` 代进去，真相瞬间炸裂：
- 在步长翻倍的跳变点 **`q_i = 2`** 处：左侧相邻是 `1.5`（$$\ell = 0.25$$），右侧相邻是 `3.0`（$$r = 0.5$$），条件期望误差严格为 **`-0.125`**（系统性向零收缩！）；
- 在下一个跳变点 **`q_i = 4`** 处：左侧相邻是 `3.0`（$$\ell = 0.5$$），右侧相邻是 `6.0`（$$r = 1.0$$），收缩偏差直接翻倍至 **`-0.25`**！

这并非会互相抵消的零均值噪声。按正交分解 $$\hat{A} = \alpha_A A + R_A$$（$$\alpha_A < 1$$）代入矩阵乘，主信号会衰减 $$\eta_k \approx \alpha_{A,k}\alpha_{B,k} < 1$$，在非叶子路径（前向 `fwd_y` 与链式回传 `bwd_dx`）历经 $$K$$ 层连乘后，信号幅值发生指数级累乘收缩：

$$
\prod_{k=1}^{K}\eta_k = \prod_{k=1}^{K}(1 - \delta_k) \approx \exp\!\left(-\sum_{k=1}^{K}\delta_k\right)
$$

### 5.2 RHT 悖论与 UFP4 均匀网格配方

最讽刺的反转就在这里：
- **未旋转前**：真实激活（如 `linear_fc2/fwd_x`）存在极端异常值，处于**动态范围受限区**，E2M1 宽动态范围确实领先均匀网格 E1M2（实测 SQNR `21.90 dB` vs `19.94 dB`）；
- **施加 RHT 之后**：异常值能量被均匀打散成类高斯钟形分布，张量从“动态范围受限”切换成了**“局部解像度受限”**！大量原本被压在极小区间的数据质量一口气涌进了 E2M1 最不对称的中段格点（`2` 和 `4`），导致 E2M1 的 SQNR 反而下跌（仅 `20.00 dB`）；而每个内部区间都满足 $$\ell_i = r_i$$、几何收缩偏差严格为 **0** 的**均匀网格 E1M2 / INT4**，借助 RHT 将有效桶利用率从 `0.56` 拉到 `0.97`，SQNR 逆转飙升至 **`23.19 dB`**！

基于此，论文提出 **UFP4** 配方：以均匀 4-bit 网格（E1M2/INT4，`1×16` 分块）为底座，放心地在**全部三个 GEMM（`fwd_y`, `bwd_dx`, `bwd_dw`）上全开 `d = 16` RHT**，仅对上游梯度 $$d\mathbf{Y}$$ 施加随机舍入。在三档长程预训练上，UFP4 全面压低了末尾 1000 步相对 BF16 的损失误差（§5.3）：
- **Dense 1.5B**：`1.2570% → 0.9673%`；
- **MoE 7.9B**：`2.3596% → 1.8469%`；
- **MoE 124B**：`1.7308% → 1.3863%`！

并且融合 RHT + 量化核函数在 SM90/SM100 上相比独立量化仅增加 `1.06×–1.07×` 延迟（远低于未融合的 `1.41×–1.62×`）。不过论文 §5.5 也极其诚实地验证了一个硬件限制：**试图把现有 E2M1 截断在 `max_fpx = 2.0`（只用均匀子集 `{0, 0.5, 1.0, 1.5, 2.0}`）来模拟均匀网格会因损失码点而全面跑输基线**——真正兑现 UFP4 红利，需要下一代加速器把 E1M2/INT4 均匀 4-bit 网格提升为与 E2M1 并列的一等硬件训练原语。

## 六、可执行 CPU 算例：验证 RTN 清零偏差、MS-EDEN 方差压降、Hadamard 峰度坍缩与 OsciReset

下面这段零依赖纯 JavaScript CPU 算例（采用固定种子 Mulberry32 随机数以保证 100% 确定性复现；仅校验数值格式、无偏期望、正交谱变换与振荡动力学，不替代 Blackwell CUDA 核函数实测）完整验证了四篇论文的核心数学机制：
1. **小梯度 RTN 清零偏差 vs 无偏 SR（含 `16/17` 防截断因子）vs Quartet II MS-EDEN**：核验同块大梯度下 RTN 将 15 个 `0.18` 小梯度 100% 清零而 SR 准确还原期望；并在 `N = 2048` 标准正态样本上直接复现 Quartet II Table 1 的 `RTN+4/6 < RTN < MS-EDEN << SR` 误差层级（MS-EDEN 相比逐元素 SR 将 MSE 压低 **2 倍以上**），同时做 600 次随机抽样核验 MS-EDEN 的无偏性；
2. **Hadamard 正交旋转峰度坍缩与 UFP4 收缩偏差积分**：核验 `H_16` 严格保持 $$\ell_2$$ 范数并大幅压扁异常值超额峰度与峰均比；用数值积分精确核验 E2M1 在 `q = 2`（`-0.125`）与 `q = 4`（`-0.25`）处的几何收缩偏差，以及均匀 E1M2 的严格零几何偏差；
3. **TetraJet-v2 权重振荡与 OsciReset**：模拟学习率衰减后期悬停在 `0.25` 边界的权重，核验无抑制时连续 40 步全部翻转（`OsciRisk = 83.33`），以及第 10 步触发 OsciReset 对齐格点中心后“零瞬间跳变、后续零翻转”的稳态阻尼效果。

<!-- example: fp4-pretraining-verification -->
```javascript
// Deterministic Mulberry32 PRNG & Box-Muller Gaussian sampler
function createRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randNormal(rng) {
  const u1 = Math.max(1e-12, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// E2M1, uniform E1M2, and positive finite E4M3FN codebooks
const E2M1_POS = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
const E2M1_ALL = [-6, -4, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 4, 6];
const E1M2_POS = [0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5];

const E4M3_POS = Array.from({ length: 127 }, (_, code) => {
  const exp = Math.floor(code / 8);
  const frac = code % 8;
  return exp === 0 ? frac * 2 ** -9 : 2 ** (exp - 7) * (1 + frac / 8);
});

function rtnGrid(x, grid) {
  let best = grid[0];
  let bestDist = Math.abs(x - best);
  let bestIdx = 0;
  for (let i = 1; i < grid.length; i += 1) {
    const d = Math.abs(x - grid[i]);
    if (d < bestDist - 1e-15 || (Math.abs(d - bestDist) <= 1e-15 && (i & 1) === 0 && (bestIdx & 1) === 1)) {
      best = grid[i];
      bestDist = d;
      bestIdx = i;
    }
  }
  return best;
}

function srGrid(x, grid, rng) {
  if (x <= grid[0]) return grid[0];
  if (x >= grid[grid.length - 1]) return grid[grid.length - 1];
  let lo = 0;
  let hi = grid.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (grid[mid] <= x) lo = mid;
    else hi = mid;
  }
  const q1 = grid[lo];
  const q2 = grid[hi];
  if (q2 === q1) return q1;
  const probUp = (x - q1) / (q2 - q1);
  return rng() < probUp ? q2 : q1;
}

function rtnE2M1(x) {
  const sign = x < 0 ? -1 : 1;
  return sign * rtnGrid(Math.min(Math.abs(x), 6.0), E2M1_POS);
}

// Fast Sylvester Hadamard transform (orthonormal, length = 2^k)
function hadamardTransform(vec, signs) {
  const n = vec.length;
  const out = vec.map((v, i) => v * signs[i]);
  for (let h = 1; h < n; h <<= 1) {
    for (let i = 0; i < n; i += h * 2) {
      for (let j = i; j < i + h; j += 1) {
        const u = out[j];
        const v = out[j + h];
        out[j] = u + v;
        out[j + h] = u - v;
      }
    }
  }
  const invSqrt = 1 / Math.sqrt(n);
  return out.map(v => v * invSqrt);
}

function inverseHadamard(vec, signs) {
  const n = vec.length;
  const out = [...vec];
  for (let h = 1; h < n; h <<= 1) {
    for (let i = 0; i < n; i += h * 2) {
      for (let j = i; j < i + h; j += 1) {
        const u = out[j];
        const v = out[j + h];
        out[j] = u + v;
        out[j + h] = u - v;
      }
    }
  }
  const invSqrt = 1 / Math.sqrt(n);
  return out.map((v, i) => v * invSqrt * signs[i]);
}

function mse(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += (a[i] - b[i]) ** 2;
  return s / a.length;
}

// NVFP4 1x16 RTN (with optional Four-Over-Six adaptive block scaling)
function quantizeNVFP4_RTN(vec, fourOverSix = false) {
  const amax = Math.max(...vec.map(Math.abs));
  const sGlobal = amax / (6 * 448);
  const out = new Array(vec.length);
  for (let g = 0; g < vec.length; g += 16) {
    const blk = vec.slice(g, g + 16);
    const bMax = Math.max(...blk.map(Math.abs));
    const evalMax = targetMax => {
      const sBlk = rtnGrid(bMax / (sGlobal * targetMax), E4M3_POS);
      const eff = Math.max(sGlobal * sBlk, 1e-30);
      const rec = blk.map(v => eff * rtnE2M1(v / eff));
      return { rec, err: mse(blk, rec) };
    };
    const c6 = evalMax(6.0);
    let chosen = c6;
    if (fourOverSix) {
      const c4 = evalMax(4.0);
      if (c4.err < c6.err) chosen = c4;
    }
    for (let i = 0; i < 16; i += 1) out[g + i] = chosen.rec[i];
  }
  return out;
}

// Quartet II §3.1 unbiased element-wise FP4 SR with 16/17 E4M3 downward-rounding guard
function quantizeNVFP4_SR(vec, rng) {
  const guard = 16 / 17;
  const amax = Math.max(...vec.map(Math.abs));
  const sGlobal = amax / (6 * guard * 448);
  const out = new Array(vec.length);
  let maxNormMag = 0;
  for (let g = 0; g < vec.length; g += 16) {
    const blk = vec.slice(g, g + 16);
    const bMax = Math.max(...blk.map(Math.abs));
    const sBlk = rtnGrid(bMax / (sGlobal * 6 * guard), E4M3_POS);
    const eff = Math.max(sGlobal * sBlk, 1e-30);
    for (let i = 0; i < 16; i += 1) {
      const norm = blk[i] / eff;
      if (Math.abs(norm) > maxNormMag) maxNormMag = Math.abs(norm);
      out[g + i] = eff * srGrid(norm, E2M1_ALL, rng);
    }
  }
  return { rec: out, maxNormMag };
}

// Quartet II Algorithm 1: MS-EDEN (chunk=128 RHT, clipping RTN s=(1/0.93)*6*(16/17), FP8 scale SR)
function quantizeNVFP4_MSEDEN(vec, rng, chunkSize = 128) {
  const sOpt = (1 / 0.93) * 6 * (16 / 17);
  const rec = new Array(vec.length);
  for (let c = 0; c < vec.length; c += chunkSize) {
    const chunk = vec.slice(c, c + chunkSize);
    const signs = Array.from({ length: chunkSize }, () => (rng() < 0.5 ? -1 : 1));
    const rht = hadamardTransform(chunk, signs);
    const cMax = Math.max(...rht.map(Math.abs));
    // Cap initial FP8 scale at 256.0 so upward EDEN rescaling never overflows 448.0
    const sGlobal = cMax / (sOpt * 256.0);
    const qRht = new Array(chunkSize);
    for (let g = 0; g < chunkSize; g += 16) {
      const blk = rht.slice(g, g + 16);
      const bMax = Math.max(...blk.map(Math.abs));
      const sBlk0 = rtnGrid(bMax / (sGlobal * sOpt), E4M3_POS);
      const eff0 = Math.max(sGlobal * sBlk0, 1e-30);
      const qVals = blk.map(v => rtnE2M1(v / eff0));
      let num = 0;
      let den = 0;
      for (let i = 0; i < 16; i += 1) {
        num += blk[i] * blk[i];
        den += blk[i] * (eff0 * qVals[i]);
      }
      const corr = den > 1e-30 ? num / den : 1.0;
      const sBlkSR = srGrid(corr * sBlk0, E4M3_POS, rng);
      const effSR = sGlobal * sBlkSR;
      for (let i = 0; i < 16; i += 1) qRht[g + i] = effSR * qVals[i];
    }
    const restored = inverseHadamard(qRht, signs);
    for (let i = 0; i < chunkSize; i += 1) rec[c + i] = restored[i];
  }
  return rec;
}

// 1) Small-gradient RTN zero-underflow bias vs unbiased SR & MS-EDEN MSE reduction
const roundingDemo = (() => {
  const rng = createRng(20261113);
  const smallGradBlock = [6.0, ...new Array(15).fill(0.18)];
  const rtnBlock = quantizeNVFP4_RTN(smallGradBlock, false);
  const rtnSmallMean = rtnBlock.slice(1).reduce((a, b) => a + b, 0) / 15;

  const trials = 4000;
  let srSmallSum = 0;
  let worstNorm = 0;
  for (let t = 0; t < trials; t += 1) {
    const { rec, maxNormMag } = quantizeNVFP4_SR(smallGradBlock, rng);
    if (maxNormMag > worstNorm) worstNorm = maxNormMag;
    srSmallSum += rec.slice(1).reduce((a, b) => a + b, 0) / 15;
  }
  const srSmallMean = srSmallSum / trials;

  // Standard Gaussian N(0, 1) MSE comparison (2048 elements = 16 x 128 chunks)
  const gauss = Array.from({ length: 2048 }, () => randNormal(rng));
  const mseRtn = mse(gauss, quantizeNVFP4_RTN(gauss, false));
  const mseRtn46 = mse(gauss, quantizeNVFP4_RTN(gauss, true));
  const mseSr = mse(gauss, quantizeNVFP4_SR(gauss, rng).rec);
  const mseMsEden = mse(gauss, quantizeNVFP4_MSEDEN(gauss, rng, 128));

  // Verify MS-EDEN expectation unbiasedness across 600 random (omega_RHT, omega_SR) draws
  const grad128 = gauss.slice(0, 128);
  const acc = new Array(128).fill(0);
  const edenTrials = 600;
  for (let t = 0; t < edenTrials; t += 1) {
    const q = quantizeNVFP4_MSEDEN(grad128, rng, 128);
    for (let i = 0; i < 128; i += 1) acc[i] += q[i];
  }
  const meanEden = acc.map(v => v / edenTrials);
  const edenRelBias = Math.sqrt(mse(grad128, meanEden)) / Math.sqrt(mse(grad128, new Array(128).fill(0)));

  return {
    trueSmallGrad: 0.18,
    rtnSmallGradMean: Number(rtnSmallMean.toFixed(4)),
    srSmallGradMean: Number(srSmallMean.toFixed(4)),
    srMaxNormalizedMag: Number(worstNorm.toFixed(4)),
    mseRtn_e3: Number((mseRtn * 1e3).toFixed(2)),
    mseRtn46_e3: Number((mseRtn46 * 1e3).toFixed(2)),
    mseSr_e3: Number((mseSr * 1e3).toFixed(2)),
    mseMsEden_e3: Number((mseMsEden * 1e3).toFixed(2)),
    srOverMsEdenMseRatio: Number((mseSr / mseMsEden).toFixed(2)),
    msEdenRelBias600: Number(edenRelBias.toFixed(4)),
  };
})();

// 2) Hadamard outlier kurtosis collapse & UFP4 geometric Shrinkage Bias (E2M1 vs E1M2)
const hadamardAndShrinkageDemo = (() => {
  const x = [12.0, 0.35, -0.4, 0.25, -0.3, 0.45, -0.2, 0.3, -0.35, 0.2, -0.25, 0.4, -0.15, 0.3, -0.3, 0.25];
  const signs = [1, -1, 1, 1, -1, 1, -1, -1, 1, -1, 1, -1, -1, 1, 1, -1];
  const y = hadamardTransform(x, signs);

  const l2 = v => Math.sqrt(v.reduce((a, b) => a + b * b, 0));
  const excessKurtosis = v => {
    const m = v.reduce((a, b) => a + b, 0) / v.length;
    const m2 = v.reduce((a, b) => a + (b - m) ** 2, 0) / v.length;
    const m4 = v.reduce((a, b) => a + (b - m) ** 4, 0) / v.length;
    return m4 / (m2 * m2) - 3;
  };
  const crestFactor = v => Math.max(...v.map(Math.abs)) / (l2(v) / Math.sqrt(v.length));

  // Numerical integration of conditional RTNE bias E[rho_G(t) - t | t in B_i] (UFP4 Eq. 2)
  function binBias(grid, idx, steps = 2000) {
    const lo = (grid[idx - 1] + grid[idx]) / 2;
    const hi = (grid[idx] + grid[idx + 1]) / 2;
    const q = grid[idx];
    let sum = 0;
    for (let s = 0; s < steps; s += 1) {
      const t = lo + ((s + 0.5) / steps) * (hi - lo);
      sum += q - t;
    }
    return sum / steps;
  }

  return {
    l2Diff: Number(Math.abs(l2(x) - l2(y)).toExponential(2)),
    rawKurtosis: Number(excessKurtosis(x).toFixed(2)),
    rhtKurtosis: Number(excessKurtosis(y).toFixed(2)),
    rawCrestFactor: Number(crestFactor(x).toFixed(2)),
    rhtCrestFactor: Number(crestFactor(y).toFixed(2)),
    e2m1BiasAt2: Number(binBias(E2M1_POS, 4).toFixed(4)),
    e2m1BiasAt4: Number(binBias(E2M1_POS, 6).toFixed(4)),
    e1m2BiasAt2: Number(binBias(E1M2_POS, 4).toFixed(4)),
    e1m2BiasAt3: Number(binBias(E1M2_POS, 6).toFixed(4)),
  };
})();

// 3) TetraJet-v2 OsciReset: weight oscillation around E2M1 boundary 0.25 (scale = 1.0)
const osciResetDemo = (() => {
  const eta = 0.006;
  const totalSteps = 40;
  const detectStep = 10;
  const tauOsci = 10.0;

  let wBase = 0.252;
  let qBasePrev = rtnE2M1(wBase);
  let baseDistM = 0;
  let baseDistQ = 0;
  let baseFlips = 0;
  for (let t = 1; t <= totalSteps; t += 1) {
    const grad = qBasePrev >= 0.5 ? 1.0 : -1.0;
    const wNext = wBase - eta * grad;
    const qNext = rtnE2M1(wNext);
    baseDistM += Math.abs(wNext - wBase);
    baseDistQ += Math.abs(qNext - qBasePrev);
    if (qNext !== qBasePrev) baseFlips += 1;
    wBase = wNext;
    qBasePrev = qNext;
  }

  let wReset = 0.252;
  let qResetPrev = rtnE2M1(wReset);
  let winDistM = 0;
  let winDistQ = 0;
  let detectedRisk = 0;
  let resetTargetBinCenter = 0;
  let resetOutputJump = 0;
  let flipsAfterReset = 0;
  for (let t = 1; t <= totalSteps; t += 1) {
    const grad = qResetPrev >= 0.5 ? 1.0 : -1.0;
    const wNext = wReset - eta * grad;
    const qNext = rtnE2M1(wNext);
    if (t <= detectStep) {
      winDistM += Math.abs(wNext - wReset);
      winDistQ += Math.abs(qNext - qResetPrev);
    } else if (qNext !== qResetPrev) {
      flipsAfterReset += 1;
    }
    wReset = wNext;
    qResetPrev = qNext;
    if (t === detectStep) {
      detectedRisk = winDistQ / winDistM;
      if (detectedRisk >= tauOsci) {
        const qBefore = rtnE2M1(wReset);
        wReset = qBefore; // snap master weight to quantization bin center (scale = 1.0)
        resetTargetBinCenter = qBefore;
        resetOutputJump = Math.abs(rtnE2M1(wReset) - qBefore);
        qResetPrev = rtnE2M1(wReset);
      }
    }
  }

  return {
    baseFlips,
    baseOsciRisk: Number((baseDistQ / baseDistM).toFixed(2)),
    detectedRiskAtStep10: Number(detectedRisk.toFixed(2)),
    resetTargetBinCenter,
    resetOutputJump,
    flipsAfterReset,
  };
})();
```

对照这组纯 CPU 算例的实测结果，四篇论文的核心机理全部量化落地：

1. **RTN 清零偏差 vs 无偏 SR vs MS-EDEN 2.2× 误差压降**：
   - 在含一个 `6.0` 大梯度与 15 个 `0.18` 小梯度的微块中，确定性 RTN 将全部 15 个小梯度彻底碾成 **`0.0000`**（100% 系统性信号丢失）；带 `16/17` 保护因子的逐元素 SR 经 4,000 次抽样均值精确收敛到 **`0.1813`**，且块内最大归一化幅值被严格压在 **`5.6471 ≤ 6.0`**（零截断）；
   - 在 `2,048` 维 $$\mathcal{N}(0,1)$$ 高斯张量上，四套 NVFP4 `1×16` 方案的单次量化 MSE（$$\times 10^{-3}$$）依次为：**`RTN+4/6 = 7.84` < `RTN = 9.33` < `MS-EDEN = 10.04` << `逐元素 SR = 22.15`**——与 Quartet II Table 1 高度吻合，MS-EDEN 以 **`2.20×`** 的误差压降同时拿下了“接近 RTN 的低方差”与“600 抽样相对偏差仅 **`0.0036`** 的严格无偏性”；
2. **Hadamard 峰度坍缩与 UFP4 收缩偏差**：
   - 经 `H_16` 正交随机旋转后，含 `12.0` 异常峰值的激活向量 $$\ell_2$$ 范数误差严格为 **`0`**，超额峰度从 **`10.78`** 骤降至 **`-0.74`**，峰均比（Crest Factor）从 **`3.98`** 压扁到 **`1.15`**；
   - 数值积分精确复现 UFP4 Eq. (2)：E2M1 在 `q = 2` 处的条件几何偏差为 **`-0.125`**、在 `q = 4` 处为 **`-0.25`**，而均匀网格 E1M2 在 `q = 2` 与 `q = 3` 处均为严格的 **`0`**；
3. **OsciReset 零扰动阻尼**：
   - 悬停在 `0.25` 边界的权重在无抑制基线下连续 `40/40` 步全步翻转，`OsciRisk` 飙至 **`83.33`**；第 10 步触发 OsciReset 将主权重对齐到格点中心 **`0.5`** 后，瞬间输出跳变为 **`0`**，随后 30 步翻转次数直降为 **`0`**。

## 七、四大 FP4 预训练配方横向对比与现实工程边界

把四套 2025–2026 主流原生 FP4 预训练配方拉到同一张工程对照表上，各自取舍一目了然：

| 配方 | 底层数制与分块 | 前向策略 | 反向无偏策略 | RHT 作用范围 | 特殊稳态机制 | 当前 Blackwell 硬件直跑度 |
| --- | --- | --- | --- | --- | --- | --- |
| **NVIDIA 10T（`2509.25149`）** | NVFP4（权 `16×16`，激/梯 `1×16`） | RTN（留 ~15% 末层 BF16） | 梯度逐元素 SR | 仅 Wgrad（`d=16`） | 2D 权重一致 + 末期可切高精度 | 原生就绪（Transformer Engine） |
| **TetraJet-v2（`2510.27527`）** | NVFP4 双块（`1×128` + `1×16`） | 全线性层 RTN | 四操作数双侧 SR 对齐 $$\hat{X}, \hat{W}$$ | Dgrad + Wgrad | **OsciReset** + 静态 Top-10% FP8 通道 | 需定制 CUDA 核（RTX 5090 实测 `1.67×` / FP8） |
| **Quartet II（`2601.22813`）** | NVFP4（全 `1×16`） | 全线性层 RTN + **`4/6`** | **MS-EDEN**（FP8 scale SR） | Dgrad + Wgrad（`d=128`） | **ER-NVFP4 后置范围对齐**融合核 | 原生 NVFP4 + 定制 CUDA（B200 22B `2.5×` / BF16） |
| **UFP4（`2606.20381`）** | **均匀 E1M2 / INT4（`1×16`）** | 全 RHT + RTNE | 仅 $$d\mathbf{Y}$$ 用 SR | **三 GEMM 全开**（`d=16`） | 从网格几何根除收缩偏差 | 需新一代原生均匀 4-bit 硬件支持 |

落地选型前，有三条现实边界必须保持清醒：

1. **硬件原语决定当下落地路径**：NVIDIA Blackwell（GB200/GB300/RTX 5090）目前原生高速加速的是 E2M1 底座的 NVFP4 与 MXFP4。因此 2026 年在生产集群落地万亿 Token 预训练，最务实的组合是 **NVIDIA 10T 的混合高精度护栏（留末 10%–15% 敏感层） + Quartet II 的原生 `1×16` 前向 `4/6` / 反向 MS-EDEN（加 ER-NVFP4 融合） + TetraJet-v2 的低开销 OsciReset 末期抑振**；而 UFP4 揭示了面向下一代硬件架构把 E1M2/INT4 纳入一等训练格式的方向。
2. **模型规模决定内核开销能否摊平**：Quartet II §7 在 B200 上的实测非常坦诚——在小模型尺寸（`< 3B`）上，量化与旋转核函数开销会吃光 Tensor Core 的理论 4× 红利，真正的净加速从 `3B` 才显现，到 `22B` 矩阵尺寸才稳稳拉到 `2.5×`；因此融合量化（如 ER-NVFP4 与融合 RHT+Quant）是跑出真加速的硬前提。
3. **末期衰减精度切换依然划算**：无论 NVIDIA 10T 还是 TetraJet-v2 §5.4 都证实，在学习率衰减的最后少量 Token 阶段（例如末 5%–10% 或衰减期）将线性层切换回 BF16/MXFP8，只需付出极小总算力成本就能把剩余 1%–1.5% 的 Loss 缝隙再压掉一大截。

## 八、小结

把原生 FP4 预训练从“能跑通小模型”推向“万亿 Token 稳态追平 FP8”，绝非简单把数据类型改成 E2M1 就能做到，而是四重数学与系统约束的精密耦合：

- **前反向分工**：前向靠原生 `1×16` RTN + `4/6` 守住表示容量，反向靠无偏估计器（含 `16/17` 防截断边界或更优的 **MS-EDEN** FP8 尺度随机舍入）消除小梯度系统清零偏差并把方差压低 2 倍以上；
- **异常值与网格匹配**：随机 Hadamard 旋转虽能瞬间压扁异常值峰度，但在非均匀 E2M1 上会撞上 `q = 2, 4` 的几何**收缩偏差**，因此 E2M1 配方通常只旋转反向（并辅以 OutControl 保留少数持久异常通道），而均匀网格 **UFP4** 才得以解锁三 GEMM 全旋转；
- **后期动力学护栏**：在学习率趋近于零时，**OsciReset** 以零前向扰动将高 `OsciRisk` 权重归位格点中心，终结边界死循环；叠加末层高精度留白与融合 ER-NVFP4 核函数，共同构成了 2026 年原生 4-bit 预训练的工程基线。

## 参考资料

1. NVIDIA (Felix Abecassis, Anjulie Agrusa, Dong Ahn, Jonah Alben, Paulius Micikevicius, Asit Mishra, Mohammad Shoeybi, et al.). *Pretraining Large Language Models with NVFP4* (`arXiv:2509.25149v2`, Sep 2025 / Mar 2026). <https://arxiv.org/abs/2509.25149>
2. Andrei Panferov, Erik Schultheis, Soroush Tabesh, Dan Alistarh. *Quartet II: Accurate LLM Pre-Training in NVFP4 by Improved Unbiased Gradient Estimation* (`arXiv:2601.22813v2`, Jan 2026 / Jun 2026). <https://arxiv.org/abs/2601.22813>；代码仓库：<https://github.com/IST-DASLab/Quartet-II>
3. Yuxiang Chen, Yifan Liu, Xiaoming Xu, Pengle Zhang, Michael Beyer, Martin Rapp, Jun Zhu, Jianfei Chen. *TetraJet-v2: Accurate NVFP4 Training for Large Language Models with Oscillation Suppression and Outlier Control* (`arXiv:2510.27527v3`, Oct 2025 / May 2026). <https://arxiv.org/abs/2510.27527>；代码仓库：<https://github.com/thu-ml/TetraJet-v2-NVFP4Training>
4. Qian Zhao, Kunlong Chen, Changxin Tian, Zhonghui Jiang, Haitao Zhang, Chaofan Yu, Peijie Jiang, Mingliang Gong, Jia Liu, Ziqi Liu, Zhiqiang Zhang, Jun Zhou (Ling Team, Ant Group). *Rethinking Shrinkage Bias in LLM FP4 Pretraining: Geometric Origin, Systemic Impact, and UFP4 Recipe* (`arXiv:2606.20381v1`, Jun 2026). <https://arxiv.org/abs/2606.20381>
5. Jack Cook, Junxian Guo, Guangxuan Xiao, Yujun Lin, Keith Wyss, Mahdi Nazemi, Asit Mishra, Carlo del Mundo, Tijmen Blankevoort, Song Han. *Four Over Six: More Accurate NVFP4 Quantization with Adaptive Block Scaling* (`arXiv:2512.02010`, Dec 2025 / May 2026). <https://arxiv.org/abs/2512.02010>
6. Roberto L. Castro, Andrei Panferov, Soroush Tabesh, Oliver Sieberling, Jiale Chen, Mahdi Nikdan, Saleh Ashkboos, Dan Alistarh. *Quartet: Native FP4 Training Can Be Optimal for Large Language Models* (`arXiv:2505.14669`, May 2025 / Jan 2026). <https://arxiv.org/abs/2505.14669>
