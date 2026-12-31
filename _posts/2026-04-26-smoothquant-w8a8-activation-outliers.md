---
layout: post
title: "SmoothQuant：把 Activation Outlier 迁移到 Weight"
subtitle: "从等价通道缩放到 W8A8 INT8 GEMM、Q/DQ 融合与 Serving 收益"
date: 2026-04-26
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 50
technology_year: 2022
mathjax: true
tags: [模型量化, GPU优化, LLM推理]
---

INT8 矩阵乘在 GPU 上已经相当成熟，但想让大语言模型的线性层同时跑在 **W8A8（8-bit 权重 + 8-bit 激活值）** 上，直接量化往往会导致严重的精度崩塌。罪魁祸首之一，是 Transformer 激活值（activation）中顽固存在的通道级异常值（outlier）：少数几个特征通道的幅值比其他通道高出一两个数量级，而高效 INT8 矩阵乘（GEMM）又希望输入按整行（per-token）甚至整张张量（per-tensor）共享同一把缩放尺子（scale）。

一旦整张激活张量共用一个 INT8 scale，两难困局就出现了：若为了包住异常值而拉宽范围，绝大多数普通值会被压缩到寥寥几个整数格点上，精度尽失；若为了保住普通值而收窄 scale，异常值又会被严重截断。无论怎么选，误差都会一路累积。

**SmoothQuant** 提出了一条非常巧妙的折中路线：它既不删除异常值，也不像 [LLM.int8()]({% post_url 2026-02-02-llm-int8-outlier-decomposition %}) 那样在运行时为异常通道单独开辟浮点计算支路，而是在量化之前做一次**数学严格等价的通道缩放**——把激活值里特别“尖”的通道压平，同时把对应的缩放因子乘进静态权重里。这样一来，量化前的线性计算分毫不差，但量化时原本一边倒的难度被均匀分摊到了两侧。

整套 SmoothQuant W8A8 落地链路包含八个步骤：

```text
calibration data
  → collect activation statistics
  → choose per-input-channel smoothing factors
  → fold factors into weights / preceding operator
  → quantize transformed weights to INT8 offline
  → quantize transformed activations at runtime
  → execute a real INT8 × INT8 GEMM
  → rescale, fuse epilogue, and produce the next tensor
```

只做完前四步，你得到的只是平滑后的 INT8 权重，未必有计算提速；只有运行时真正把激活值也量化为 INT8 并送进 INT8 Tensor Core GEMM，W8A8 的性能闭环才算成立。

## INT8 量化究竟损失在哪里

为方便后文手算，我们先固定本文使用的对称均匀量化规则。设浮点张量为 $$x$$，正缩放因子为 $$s_q>0$$，采用最近偶数舍入（RNE，round to nearest, ties to even）：

$$
q=\operatorname{clip}
\left(
\operatorname{RNE}\left(\frac{x}{s_q}\right),
-127,127
\right)
$$

反量化重建值为：

$$
\hat{x}=s_q q
$$

实际推理引擎有的会用满 $$[-128,127]$$ 全部 256 个编码，有的会加零点做非对称量化；本文采用对称形式便于聚焦核心机制。若遇到全零张量，则约定 $$s_q=1$$、编码全为 0，避免除零（完整编码、舍入与饱和细节可参阅 [量化数值基础]({% post_url 2026-01-10-quantization-numerical-foundations %})）。

均匀量化引入的误差始终来自两股力量的拉锯：

- **舍入误差（Rounding error）**：连续实数被迫贴靠到最近的离散整数格点；
- **截断误差（Clipping error）**：超出可表示范围的极值被强行截在边界 $$\pm 127$$。

步长 $$s_q$$ 越大，覆盖越宽但格点越稀疏；步长越小，主体越精细但极值越容易饱和。权重分布通常相对平稳、范围固定，权衡起来并不困难；但对于带有剧烈通道异常值的激活张量，整张张量共用一把尺子就捉襟见肘了。

举个直观数字：假设某激活张量绝大多数值落在 $$[-2,2]$$，却有少数异常通道冲到 40。为了不截断 40，步长至少要拉到：

$$
s_q\approx\frac{40}{127}\approx0.315
$$

于是原本在 $$[-2,2]$$ 内的海量普通值只能挤在大约 13 个整数格点里，分辨率骤降；反过来，若按 2 定步长，主体精度提高约 20 倍，40 却会被拦腰截断成 2。SmoothQuant 并不改写 INT8 的编码公式，它要改造的正是送进量化器之前的数值分布。

## 等价变换怎样迁移量化难度

直觉很简单：乘法满足“一个因数除以 $$s$$、另一个因数乘以 $$s$$，乘积不变”。SmoothQuant 把这个小学算术搬到了矩阵乘法上。

考虑不含偏置（bias）的线性层 $$Y=XW$$，沿用本系列维度约定：

- 输入激活 $$X\in\mathbb{R}^{M\times K}$$，其中 $$M$$ 是本次参与计算的 token 行数，$$K$$ 是输入通道维（也是矩阵乘的归约维）；
- 静态权重 $$W\in\mathbb{R}^{K\times N}$$，其中 $$N$$ 是输出通道维。

为每一个输入通道 $$j\in\{1,\ldots,K\}$$ 选定一个有限正数 $$s_j$$，拼成 $$K\times K$$ 对角矩阵 $$S=\operatorname{diag}(s_1,\ldots,s_K)$$，在 $$X$$ 与 $$W$$ 之间插入一对互逆矩阵 $$S^{-1}S=I$$：

$$
Y=XW=(XS^{-1})(SW)
$$

记平滑后的新激活与新权重为：

$$
X'=XS^{-1},\qquad W'=SW
$$

那么在实数代数下严格有 $$X'W'=XW$$。拆到第 $$j$$ 个输入通道来看（$$X_j$$ 表示 $$X$$ 的第 $$j$$ 列，即该输入通道在全部 token 上的激活；$$W_j$$ 表示 $$W$$ 的第 $$j$$ 行，即该输入通道连向全部输出通道的权重）：

$$
X'_j=\frac{X_j}{s_j},\qquad W'_j=s_jW_j
$$

如果第 $$j$$ 个激活通道幅值异常高，就给它配一个 $$s_j>1$$：把激活压低 $$s_j$$ 倍，同时把对应权重行放大 $$s_j$$ 倍。相乘时 $$s_j$$ 恰好抵消，浮点输出在数值容差内保持不变，但原本集中在激活侧的“尖刺”被分摊进了权重侧。

理解这条变换需要牢记三条边界：

1. **对齐轴向**：$$S$$ 沿 **输入通道 / GEMM 归约维 $$K$$** 定义，激活的列与权重的行必须配对使用同一组因子；
2. **误差重分配而非清零**：量化前严格等价，量化后两侧误差会重新分配，通常更均衡，但并不保证误差归零；
3. **区分两类尺度**：平滑因子 $$s_j$$ 用来离线重塑张量分布，而量化步长 $$s_q$$ 用来把重塑后的张量映射到 INT8（可静态保存或在线统计），二者含义与作用阶段截然不同。

来看一个能手算的两通道例子：令 $$X=[10,1]$$，$$W=[0.1,1]^\top$$，真实点积为 $$10\times 0.1+1\times 1=2$$。

- **平滑前（直接 per-tensor INT8）**：输入步长 $$s_{q,x}=10/127$$，编码为 $$[127,13]$$；权重步长 $$s_{q,w}=1/127$$，编码为 $$[13,127]$$。重建点积为：

$$
\hat{y}=\frac{10}{127^2}(127\times13+13\times127)
=\frac{260}{127}\approx2.047244
$$

- **平滑后**：取 $$S=\operatorname{diag}(10,1)$$，变换为 $$X'=[1,1]$$、$$W'=[1,1]^\top$$。两侧所有元素恰好对齐到最大编码 127（步长均为 $$1/127$$），重建点积精确恢复为 $$2$$。

这个极简算例直观演示了等价缩放如何把原本失衡的两侧拉平；在真实大模型的高维张量里，它追求的是让两侧整体分布更友好，而非把所有通道都变成零误差。

## Alpha 在 Activation 与 Weight 之间做平衡

既然知道可以对每个输入通道选一个 $$s_j$$，具体该选多大？SmoothQuant 利用离线校准集（calibration data）统计每个输入通道的激活最大幅度 $$a_j=\max\lvert X_j\rvert$$，同时读取权重对应行的最大幅度 $$b_j=\max\lvert W_j\rvert$$，按如下公式计算平滑因子：

$$
s_j=
\frac
{\max(\lvert X_j\rvert)^\alpha}
{\max(\lvert W_j\rvert)^{1-\alpha}}
$$

超参数 $$\alpha\in[0,1]$$ 扮演“迁移旋钮”的角色，控制把多少量化难度从激活转移到权重。在 $$a_j>0,b_j>0$$ 的前提下，将公式变形并代入平滑后的幅度，结构瞬间一目了然：

$$
s_j=\frac{(a_jb_j)^\alpha}{b_j},\qquad
a'_j=\frac{a_j}{s_j}=(a_jb_j)^{1-\alpha},\qquad
b'_j=b_js_j=(a_jb_j)^\alpha
$$

看两个端点与中点就能抓住 $$\alpha$$ 的物理含义：

- **$$\alpha=0$$**：$$s_j=1/b_j$$，权重每个输入通道的最大幅度都被归一到 $$1$$，全部通道间尺度差异（$$a_jb_j$$）交由激活承担（注意这并不会让原始权重保持不变）；
- **$$\alpha=1$$**：$$s_j=a_j$$，激活每个输入通道的最大幅度都被归一到 $$1$$，全部差异转移给权重承担；
- **$$\alpha=0.5$$**：激活与权重在变换后的最大幅度相等，均为几何平均 $$\sqrt{a_jb_j}$$。它均衡了两侧的幅值范围，但是否对应最优的真实量化误差或任务指标，仍需按模型实测。

这里有一个容易读偏的细节：[原论文第 4 节](https://arxiv.org/html/2211.10438v7#S4)把 $$\alpha$$ 称为“迁移强度”，它衡量的是**跨通道量化难度的分配比例**，而不是“$$\alpha$$ 越大，每个通道的 $$s_j$$ 就必然越大”。对 $$s_j$$ 求导可得 $$\partial s_j/\partial\alpha=s_j\ln(a_jb_j)$$：只有当 $$a_jb_j>1$$ 时，$$s_j$$ 才随 $$\alpha$$ 递增；若 $$a_jb_j<1$$，变化方向恰好相反。例如当 $$a_j=64,b_j=0.01$$（此时 $$a_jb_j=0.64<1$$）时，$$\alpha=0,0.5,1$$ 反而对应递减的 $$s_j=100,80,64$$。因此，最合适的 $$\alpha$$ 需要结合具体模型、模块、量化粒度与目标 kernel 确定。

再看两组具体数值：

- 若某通道 $$a_j=64,b_j=1$$（$$a_jb_j=64>1$$），取 $$\alpha=0.5$$，则：

$$
s_j=\frac{64^{0.5}}{1^{0.5}}=8
$$

激活峰值从 64 降到 8，权重峰值从 1 升到 8，乘积不变而两侧范围持平。

- 回看前面的两通道算例 $$X=[10,1],W=[0.1,1]^\top$$，两个通道恰好满足 $$a_jb_j=1$$（此时 $$s_j=1/b_j$$ 与 $$\alpha$$ 无关），取 $$\alpha=0.5$$ 自然算出 $$s=[10,1]$$，把两侧幅值都拉到 1。

上述解析式默认统计值严格为正。在实际工程中，针对全零或极小通道，固定版本官方实现会对权重统计值及最终平滑因子施加 $$10^{-5}$$ 下限截断（clamp）以防除零；这些防护分支在零通道附近会偏离理想正值公式，不能混为一谈。[固定版本 smooth.py](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py)

![SmoothQuant 等价通道缩放迁移激活异常值至权重示意图](/assets/images/diagrams/smoothquant-outlier-migration.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：从左到右对照 SmoothQuant 平滑前后的输入通道幅值分布。通过在激活与权重之间沿归约维 $$K$$ 插入互逆对角阵 $$S^{-1}S=I$$（$$s_j=a_j^\alpha / b_j^{1-\alpha}$$），异常激活通道被压低（如 $$64\div 8=8$$），对应静态权重通道按同倍率放大（$$1\times 8=8$$），使浮点乘积严格等价且两侧分布同时适配 W8A8；下方展示了文中两通道算例在直接 per-tensor INT8 下的误差（$$2.0472$$）如何经平滑精确恢复为 $$2.0000$$。

下面用纯 Python 标准库复算两通道算例与 $$\alpha$$ 端点性质。其中 `smoothing_factor` 遵循官方的 clamp 顺序，但运行在 Python 64 位浮点上（官方代码会将统计与因子转换到 FP16/BF16 等权重 dtype，因此生产落地时还需针对目标 dtype 检查乘除是否溢出或下溢）。`qdq_int8` 在浮点域模拟对称量化再反量化（全零向量按本文约定取 scale 1），用于透明核验数值关系。

<!-- example: smoothquant-two-channel-int8 -->
```python
from math import fsum, isfinite, isclose


def smoothing_factor(a, b, alpha):
    if not all(isfinite(v) for v in (a, b, alpha)):
        raise ValueError("finite statistics and alpha required")
    if a < 0 or b < 0 or not 0 <= alpha <= 1:
        raise ValueError("nonnegative ranges and alpha in [0, 1] required")
    factor = max(a ** alpha / max(b, 1e-5) ** (1 - alpha), 1e-5)
    if not isfinite(factor) or factor <= 0:
        raise ValueError("unrepresentable smoothing factor")
    return factor


def qdq_int8(values):
    values = list(values)
    if not values or any(not isfinite(v) for v in values):
        raise ValueError("nonempty finite vector required")
    amax = max(abs(v) for v in values)
    scale = amax / 127 if amax else 1.0
    if scale <= 0 or not isfinite(scale):
        raise ValueError("unrepresentable quantization scale")
    codes = [min(127, max(-127, round(v / scale))) for v in values]
    restored = [scale * code for code in codes]
    if any(not isfinite(v) for v in restored):
        raise ValueError("nonfinite reconstruction")
    return codes, restored, scale


x, w = [10.0, 1.0], [0.1, 1.0]
s = [smoothing_factor(abs(a), abs(b), 0.5) for a, b in zip(x, w)]
xs = [a / factor for a, factor in zip(x, s)]
ws = [b * factor for b, factor in zip(w, s)]
dot = lambda a, b: fsum(v * t for v, t in zip(a, b))
assert s == [10.0, 1.0]
assert isclose(dot(x, w), 2.0) and isclose(dot(xs, ws), 2.0)
qx, xhat, _ = qdq_int8(x)
qw, what, _ = qdq_int8(w)
before = dot(xhat, what)
after = dot(qdq_int8(xs)[1], qdq_int8(ws)[1])
assert qx == [127, 13] and qw == [13, 127]
assert isclose(before, 2.047244094488189)
assert isclose(after, 2.0)
assert qdq_int8([0.0, 0.0]) == ([0, 0], [0.0, 0.0], 1.0)
for alpha, expected in [(0.0, 100.0), (0.5, 80.0), (1.0, 64.0)]:
    assert isclose(smoothing_factor(64.0, 0.01, alpha), expected)
assert smoothing_factor(0.0, 0.0, 0.5) > 0
print({"factors": s, "original": dot(x, w),
       "INT8_before": before, "INT8_after": after})
```

## 为什么 Weight 更适合接住 Outlier

看到这里，读者自然会问：把难题丢给权重，权重难道不会受损吗？答案是权重确实会分担一部分幅度波动，但 SmoothQuant 利用的是**静态权重与动态激活之间的结构不对称**：

- **激活是动态产生的，且通道缩放落在归约轴上**：激活值随每个请求实时变化。如果为了对付通道异常值而给每个输入通道单独动态统计 scale，不仅在热路径引入额外的归约与读写开销，更麻烦的是这组 scale 沿矩阵乘的归约维 $$K$$ 变化，导致硬件无法做完一次纯整数点积后统一缩放。因此，高效推理路径往往只对激活采用 per-tensor 或 per-token（逐行）粒度。
- **权重是静态固定的，且分布原本更均匀**：权重的平滑、定标与打包全部离线完成，运行时零统计开销；即便两侧都维持简单的 per-tensor 粒度（如上面的两通道算例），把极端不平衡的分布拉平本身就能大幅压低整体误差；若后端支持，权重还可以进一步使用 per-output-channel 或分组 scale。

因此，SmoothQuant 并不是假设“权重天生不怕量化”，也不是靠给权重无限细分粒度免费解题，而是通过离线重分布，让**硬件友好**的粗糙粒度（如 per-tensor / per-token）也能把误差控制在可接受范围内。

在编码时务必分清两条正交的轴：平滑因子 $$s_j$$ 沿**输入通道 $$K$$** 同时改写 $$X$$ 与 $$W$$，负责保证代数等价；而权重的 INT8 量化 scale 则可能沿**输出通道 $$N$$** 或分组切分，负责决定整数格点精度。二者作用于不同维度，绝不能混用。

## Calibration 阶段真正收集什么

SmoothQuant 属于训练后量化（PTQ），无需重新训练模型，但需要一小批代表性的校准数据（calibration data）来统计每个线性层输入激活在各通道上的最大幅度：

```text
# 统计流程示意，不是可执行框架程序
amax = zeros(hidden_size)

for batch in calibration_data:
    x = capture_linear_input(batch)
    amax = maximum(amax, abs(x).amax(over_all_dims_except_hidden))
```

校准集的质量直接决定平滑因子是否靠谱。若只用随机 token 或极短句子校准，很容易漏掉线上才会触发的异常通道。构建校准集至少需要覆盖：

- 真实业务的语言与垂直领域；
- 常见长度与长尾超长 prompt；
- system prompt、工具调用 schema、代码块等结构化模板；
- 长上下文靠后位置上的激活分布；
- MoE 模型中触发频率较低的稀疏专家（experts）；
- 多模态模型中的不同输入模态与投影层（projector）。

由于最大值统计对极端样本非常敏感，部分工程实践也会对比分位数（percentile）或截断统计。这类改动会改变原论文 recipe，应通过下游任务评测确认收益，避免只凭直方图“看上去更平滑”就拍板。此外，校准集只负责选参，最终精度验证必须在完全独立的验证集与业务任务集上进行。

## 离线 Smoothing 怎样消除额外算子

如果照着公式在线执行 $$X'=XS^{-1}$$，每次前向都会在矩阵乘之前多出一次逐元素除法/乘法。虽然它的浮点计算量微乎其微，但在 GPU 上却可能引入额外的 kernel 启动延迟和整张激活张量的显存读写，得不偿失。

优雅的工程解法是**离线参数折叠（folding）**：把 $$S^{-1}$$ 提前融进生成 $$X$$ 的前序算子参数里，同时把 $$S$$ 融进当前线性层的静态权重里，让运行时“天生”就产出已经平滑好的 $$X'$$。

以最常见的 LayerNorm 为例。记均值、方差归一化后的中间向量为 $$z$$，LayerNorm 原输出为 $$X=z\odot\gamma+\beta$$（$$\odot$$ 表示逐元素相乘，$$\oslash$$ 表示逐元素相除）。离线将仿射参数改写为：

$$
\gamma'=\gamma\oslash s,
\qquad
\beta'=\beta\oslash s
$$

那么推理时 LayerNorm 的输出自然变成 $$X'=z\odot(\gamma\oslash s)+(\beta\oslash s)=X\oslash s$$。这里有三个极易踩坑的拓扑细节：

1. **$$\gamma$$ 与 $$\beta$$ 必须同步相除**：若只除缩放项 $$\gamma$$ 却忘了平移项 $$\beta$$，等价性立刻破坏（RMSNorm 不含平移项 $$\beta$$，则按对应公式只改缩放参数，官方实现对此分别处理）；
2. **当前 Linear 的 bias 保持不变**：因为 $$X'W'+b=(XS^{-1})(SW)+b=XW+b$$，当前线性层的偏置 $$b$$ 与前序 LayerNorm 的 $$\beta$$ 属于不同位置，不应跟着乘除 $$s$$；[固定版本 folding 实现](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py#L19)
3. **共享消费者必须共用同一组 $$s$$**：例如同一份 LayerNorm 输出同时喂给注意力的 Q、K、V 三个投影时，必须先综合三个投影权重算出同一套 $$s$$，把归一化参数只改一次，再把三份投影权重全部乘上 $$s$$。

完成折叠后，运行时计算图干净地消除掉了额外乘除节点：

```text
before:
previous op → X → multiply by S^-1 → quantize → INT8 GEMM with S·W

after folding:
modified previous op → X' → quantize → INT8 GEMM with transformed W'
```

参数折叠必须严格遵守计算图语义。如果某个激活张量同时分叉给多个消费层，或直接汇入残差连接（residual path），就不能只改其中一条支路；同理，缩放因子也不能随意穿透 GELU、SiLU 等非齐次非线性函数。工程改写必须逐一核查上游输出的所有下游消费者。

检验折叠是否写对有一个黄金步骤——**先完全关闭 INT8 量化，在高精度浮点下直接核对改写前后的输出差**：

$$
\operatorname{maxabs}(XW-X'W')<\epsilon
$$

如果关闭量化时输出就已经对不上，说明问题出在轴向、转置、bias、漏掉分支等图改写 bug，而非量化精度。

下面的标准库示例固定归一化后的中间向量 $$z$$，验证 Q/K/V 共享 LayerNorm 折叠的严格等价性，并刻意演示“漏除 $$\beta$$”和“漏乘 K 权重”两类常见错误如何破坏输出。

<!-- example: smoothquant-shared-norm-folding -->
```python
from math import fsum, isclose

z = [1.0, -1.0]
gamma, beta = [2.0, 3.0], [0.5, -0.5]
s = [10.0, 1.0]
weights = {"q": [0.1, 1.0], "k": [0.2, -0.5], "v": [-1.0, 0.3]}
biases = {"q": 0.7, "k": -1.0, "v": 0.4}


def affine(g, b):
    return [value * gain + offset for value, gain, offset in zip(z, g, b)]


def linear(x, w, bias):
    return fsum(a * b for a, b in zip(x, w)) + bias


x = affine(gamma, beta)
new_gamma = [g / factor for g, factor in zip(gamma, s)]
new_beta = [b / factor for b, factor in zip(beta, s)]
xs = affine(new_gamma, new_beta)
new_weights = {name: [value * factor for value, factor in zip(w, s)]
               for name, w in weights.items()}
original, folded = {}, {}
for name in weights:
    original[name] = linear(x, weights[name], biases[name])
    folded[name] = linear(xs, new_weights[name], biases[name])
    assert isclose(original[name], folded[name], abs_tol=1e-12)
assert all(isclose(a / factor, b)
           for a, factor, b in zip(x, s, xs))

wrong_beta_x = affine(new_gamma, beta)
wrong_beta_q = linear(wrong_beta_x, new_weights["q"], biases["q"])
wrong_k = linear(xs, weights["k"], biases["k"])
assert not isclose(wrong_beta_q, original["q"])
assert not isclose(wrong_k, original["k"])
print({"original": original, "folded": folded,
       "forgot_norm_beta": wrong_beta_q, "forgot_k_weight": wrong_k})
```

## Smoothing 之后为何仍要在线量化 Activation

离线平滑只是把激活分布“磨平”了，推理时前序算子吐出来的 $$X'$$ 依然是浮点张量，进入 INT8 GEMM 前必须在线完成量化编码。根据激活 scale 的计算时机和粒度，运行时通常有三种选择：

### Static Per-tensor Scale（静态逐张量）

校准阶段为每个激活张量离线定死一个 scale。线上无需再扫 `amax` 归约，延迟最低；但如果线上流量分布发生偏移，容易出现截断饱和或分辨率浪费。

### Dynamic Per-tensor Scale（动态逐张量）

每次前向根据当前整张激活张量实时计算 `amax` 与 scale。它能自适应不同请求的分布波动，但 `amax` 归约和量化转换会带来真实延迟——若未能与前序算子融合，小 batch Decode 阶段容易被这笔固定开销拖慢。

### Dynamic Per-token Scale（动态逐 token 行）

为每个 token 对应的行独立计算一个 scale，能有效缓解同一个 batch 内不同 token 之间幅值差异悬殊的问题。代价是需要维护更多 scale 元数据，并要求硬件与推理引擎支持逐行缩放的 GEMM 接口。

顺带理清分工：**SmoothQuant 平滑的是同一 token 内不同输入通道之间的异常值，per-token 量化隔离的是不同 token 行之间的范围差异**，二者作用于正交的两条轴，可以叠加使用。

SmoothQuant 原论文将上述三种激活量化策略命名为 **O1、O2、O3** 三个配置档位（注意它们是并列可选的配置方案，而不是先后执行的三个阶段）：

| 配置 | Weight 量化粒度 | Activation 量化粒度与时机 |
| --- | --- | --- |
| O1 | per-tensor | per-token dynamic |
| O2 | per-tensor | per-tensor dynamic |
| O3 | per-tensor | per-tensor static |

请留意原表中的两个关键事实：第一，O1～O3 的**权重粒度全都是 per-tensor**，不要把 O1 误读为 per-channel 权重（虽然平滑变换在后续实践中常与 per-channel 权重搭配，但不应改写原表定义）；第二，O3 省去的是在线 `amax` 统计，依然需要把当前浮点激活编码成 INT8 整数。[论文 v7 表 2](https://arxiv.org/html/2211.10438v7#S5.SS1)

## 从 Q/DQ Graph 到真实 INT8 GEMM

在显式量化计算图中，Quantize（Q）与 Dequantize（DQ）节点划定了低精度计算的边界：

```text
BF16 activation
  → Q: activation to INT8
  → INT8 GEMM with INT8 weight
  → scale using s_x and s_w
  → bias / residual / activation epilogue
  → BF16 output or requantized INT8 output
```

当输入 $$X\in\mathbb{R}^{M\times K}$$ 采用 per-token 尺度 $$s_{x,m}$$、权重 $$W\in\mathbb{R}^{K\times N}$$ 采用 per-output-channel 尺度 $$s_{w,n}$$ 时，对称整数矩阵乘可以写成：

$$
Y_{mn}\approx s_{x,m}s_{w,n}\sum_{k=1}^{K}(q_x)_{mk}(q_w)_{kn}
$$

两侧均为标量的 per-tensor 方案是上式的特例。这条高效公式之所以成立，前提是 $$s_{x,m}$$ 和 $$s_{w,n}$$ 在沿归约维 $$K$$ 求和的过程中保持不变，因此可以先用宽位宽整数累加器（通常为 INT32）跑完纯整数点积，再到尾声阶段（epilogue）统一乘回缩放系数并转换输出 dtype（若引入非对称零点或沿 $$K$$ 分组，则需额外处理零点修正项或分组部分和）。[SmoothQuant v7 §3、式 (2)](https://arxiv.org/html/2211.10438v7#S3)

需要分清**语义图与执行性能**：Q/DQ 节点只声明了数值语义，推理编译器必须把 Q/DQ 与矩阵乘、偏置、残差融合起来才能跑出加速。如果底层实际执行退化成了：

```text
INT8 weight → dequantize to BF16 → BF16 GEMM
```

那么只剩权重显存变小，完全没有吃到 INT8 Tensor Core 的算力红利；若再加上未融合的独立激活量化/反量化 kernel，端到端延迟反而可能变慢。核验是否命中真 INT8 路径，应直接检查推理引擎的算子日志或 GPU profiler 中的 kernel 名称。

这里也值得区分官方仓库中的两套代码产物：

- **误差模拟脚本**：固定 commit `c61476d728e42ae0d8a35e7e78494edcac3237b5` 里的 `fake_quant.py` 在浮点张量上执行舍入与反量化，`W8A8Linear.forward` 随后调用浮点 `F.linear`，定位是快速评测量化精度，不包含打包的 INT8 kernel；[固定版本 fake_quant.py](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py)
- **真实高性能后端**：论文 §5.1 明确说明，其 PyTorch/Hugging Face 与 FasterTransformer 两个推理后端均采用 **CUTLASS INT8 GEMM** 实现线性层与批量矩阵乘（BMM）。二者目的不同，切忌因为同在 PyTorch 下就把模拟脚本的耗时当成真实 W8A8 性能。[论文 v7 Implementation](https://arxiv.org/html/2211.10438v7#S5.SS1)

## W8A8 的内存收益应该怎样算

单看稠密线性层的权重显存：

```text
BF16: 2 bytes / parameter
INT8: 1 byte / parameter + scales and metadata
```

权重主体显存几乎减半，但在真实线上推理中，总显存账单由七大块共同组成：

```text
model weights
+ KV Cache
+ runtime activations
+ CUDA Graph pools
+ temporary workspaces
+ allocator fragmentation
+ communication buffers
```

SmoothQuant 针对的是线性层权重与激活，**不会自动量化 KV Cache**。在短上下文、权重占大头的场景里，显存释放非常可观；而在超长上下文、KV Cache 占主导的服务中，权重减半对最大并发数的撬动幅度则会相对有限。至于激活值在层间传递的显存带宽能否减少，取决于计算图是否让低精度结果尽量保留在融合算子内部，而不是每层 GEMM 结束后立刻全量写回 BF16。

## Prefill 与 Decode 的收益为什么不同

从硬件瓶颈视角看，W8A8 在两个推理阶段的收益机制截然不同：

- **Prefill（首字预填充）**：输入 token 行数 $$M$$ 很大，矩阵乘接近**计算受限（compute-bound）**。只要 GPU 的 INT8 Tensor Core 算力充沛、矩阵维度与算子融合匹配，W8A8 更容易兑现显著的计算提速。
- **Decode（逐字生成）**：小 batch 下每步行数 $$M$$ 很小，瓶颈转向**权重显存带宽**。INT8 权重读取量比 BF16 少约一半，理论上有利于压低单步延迟，但在线激活统计、量化编码、kernel 启动和调度等固定开销在小矩阵上的占比也会被放大。

因此，评估 W8A8 线上收益时，应拆开报告以下指标，避免用离线大 batch 吞吐掩盖在线固定开销：

- Prefill 延迟与首字延迟（TTFT）；
- Decode 单步延迟与单 token 生成延迟（TPOT）；
- 不同 batch 与序列长度分桶下的 tokens/s；
- 同一延迟服务等级目标（SLO）下的有效吞吐（goodput）；
- 量化、GEMM 与 epilogue 各自的时间拆解。

## Tensor Parallel 与分片之后还等价吗

进入多卡张量并行（Tensor Parallel，TP）部署后，离线平滑、权重 INT8 量化与多卡分片的**顺序和切分轴**必须与推理端严丝合缝。常见隐患集中在六处：

- 导出端与推理端对权重是否转置（$$K\times N$$ vs $$N\times K$$）的约定不一致；
- 沿输入通道定义的平滑因子在列并行（column-parallel）或行并行（row-parallel）切分时切错轴；
- per-channel 权重 scale 未随权重分片同步切分；
- 对齐填充（padding）隐藏维后，未同步扩展或清零对应元数据；
- 在 AllReduce / ReduceScatter 集合通信前后重复执行反量化或重量化；
- 部分 rank 命中 INT8 kernel，另一些 rank 因形状不对齐悄悄回退浮点。

上线前至少应在三个层面逐一核对数值误差：单卡参考输出、每个分片的局部输出，以及跨卡集合通信汇聚后的完整输出。

## SmoothQuant、FP8 与 AWQ 的边界

三者都是主流低精度推理方案，但切入点与执行契约各不相同：

| 方法 | 典型路径 | Activation | 核心思路 | 主要收益 |
| --- | --- | --- | --- | --- |
| SmoothQuant | W8A8 INT8 | INT8 | 通过等价通道缩放将激活异常值迁移给权重 | 权重减半、激活降带宽与原生 INT8 GEMM |
| FP8 | FP8 weight + FP8 activation | FP8 | 借助浮点指数位与动态/分块 scale 覆盖宽动态范围 | FP8 Tensor Core 算力与低访存带宽 |
| AWQ | W4A16 | BF16/FP16 | 利用激活统计识别并保护关键权重通道 | 更极致的权重显存与 Decode 带宽压缩 |

对比细节清晰地划出了适用边界：SmoothQuant 与 AWQ 都“激活感知”，但前者用激活统计重塑两侧分布并在线量化激活，后者在典型 W4A16 路径中保留高精度激活，只借激活统计指导 4-bit 权重的保护；而 FP8 凭借内置指数位天生更容易跨越数量级，INT8 则是等距格点，更依赖平滑与尺度粒度缓解异常值。最终选哪条路线，仍取决于目标 GPU 架构、算子库成熟度与业务 SLA。

## 分开验证变换误差与量化误差

排查 SmoothQuant 精度问题，有一套事半功倍的四步诊断流水线：

1. **关掉量化，先验图折叠**：仅对比离线平滑/折叠前后的高精度浮点输出。只要 $$\gamma/\beta$$、共享分支或缩放轴有一处对不上，这一步就会立刻暴露——千万不要试图靠调 $$\alpha$$ 去掩盖图改写错误。
2. **开启浮点 Q/DQ，选定 recipe**：确认折叠无误后，再在 Q/DQ 模拟下对比不同 $$\alpha$$、统计策略与激活配置（O1/O2/O3），逐层记录舍入误差、饱和率与归零率，并把长序列、跨领域与结构化 prompt 单独拿出来测，分清瓶颈是“迁移过头伤了权重”还是“激活仍被少数通道主导”。
3. **对齐真实 INT8 kernel**：把同一套参数喂给真实 GPU kernel，**以选定数值契约下的 Q/DQ 参考（而非原始 BF16）为对照基准**，逐项验证编码、scale 广播、累加与 padding，把“量化固有误差”与“kernel 实现 bug”彻底剥离。
4. **回到完整端到端任务**：检验困惑度（perplexity）以及代码、数学、多语言、长上下文和结构化输出等真实业务任务，重点排查长尾请求退化。

## 保存变换状态而不只保存 INT8 权重

一份可复现、可安全部署的 SmoothQuant 产物（artifact），除了 INT8 权重和 scale，还必须明确记录**变换状态**：基座模型与校准集版本、选用的 $$\alpha$$ 与零通道 clamp 规则、激活配置（O1/O2/O3 等），以及**哪些前序归一化/线性层参数已经完成离线折叠**。

“是否已经完成折叠”这一标记至关重要：如果权重和 LayerNorm 已经离线改写过，加载时推理引擎却拿着同一组平滑因子再折一遍，就会把模型改坏；反过来，若只导出平滑后的权重却忘了同步导出改写后的前序参数，等价关系同样失效。除此之外，权重与激活各自的粒度、scale 乘除方向与精度、零点、舍入规则、打包格式和 TP 分片约定也都要随产物一并固化。

## 小结

SmoothQuant 的精髓不在于“把异常值抹掉”，而是巧用线性层的通道缩放恒等式，把原本全压在激活侧的量化难度平滑分摊到权重侧，让有限的 INT8 整数格点物尽其用。超参数 $$\alpha$$ 调控的是两侧幅值范围的平衡点，最优取值需由目标模型与硬件实测敲定。

工程落地必须按顺序打通三道关卡：先在浮点域验证共享分支、$$\gamma/\beta$$ 与归约轴的等价折叠，再选定合适的编码与激活量化粒度，最后确保底层 kernel 真正以融合方式执行 INT8×INT8 矩阵乘。

W8A8 把权重与激活同时压到 8 bit，主打原生 INT8 计算；本系列下一篇 [QLoRA]({% post_url 2026-05-19-qlora-nf4-frozen-base %}) 将转向冻结 4-bit 权重的微调范式，而后续的 [AWQ]({% post_url 2026-06-05-awq-activation-aware-weight-quantization %}) 与 [W4A8]({% post_url 2026-09-06-w4a8-progressive-quantization-kernel %}) 则分别沿着“4-bit 权重 + 16-bit 激活（W4A16）”与“4-bit 权重存储喂给 8-bit 矩阵乘”两条推理路线继续推进。对照阅读这些 4-bit 方案时，不妨始终把“权重存储位宽”与“矩阵乘操作数精度”分开审视。

## 参考资料

- [SmoothQuant v7 正文](https://arxiv.org/html/2211.10438v7)，§3–4、表 2、§5.1 Implementation；[首次公开与版本历史](https://arxiv.org/abs/2211.10438)。
- [官方 smooth.py 固定版本](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/smooth.py)，LayerNorm/RMSNorm 与共享 consumers 的折叠。
- [同版本 fake_quant.py](https://github.com/mit-han-lab/smoothquant/blob/c61476d728e42ae0d8a35e7e78494edcac3237b5/smoothquant/fake_quant.py)，浮点 Q/DQ 误差模拟路径。
