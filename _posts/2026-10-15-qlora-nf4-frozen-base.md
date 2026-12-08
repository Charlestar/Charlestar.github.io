---
layout: post
title: "QLoRA：冻结的 4-bit 权重怎样参与一次微调"
subtitle: "从 NF4 编码和双重量化的存储账单，推到 LoRA 梯度、显存峰值与合并后的模型"
date: 2026-10-15
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-quantization
series_order: 60
technology_year: 2023
mathjax: true
tags: [模型量化, 机器学习, 工程实践]
---

LoRA（Low-Rank Adaptation，低秩适配）只训练极少量附加参数，已经省去了基座权重的梯度与优化器状态，那为什么微调大模型依然很吃显存？因为基座权重虽然被冻结不更新，每次前向和反向计算依然要读取它。如果基座继续以 BF16 保存，这部分庞大的权重显存并不会因为可训练参数变少而消失。

QLoRA 的核心思路是把“存储精度”和“计算精度”拆开：离线把冻结基座压缩成 4-bit 编码存进显存，计算到当前层时临时反量化回高精度（如 BF16），让前向信号与反向梯度照常穿过这个固定的线性算子，最后只更新高精度的 LoRA 参数。换言之，QLoRA 依然是在连续浮点空间里训练少量 LoRA 参数，只是把庞大的冻结基座放进了 4-bit 压缩包里。

这条工程链路串起了四项互补的技术：**NF4** 决定基座权重如何非均匀编码，**双重量化（Double Quantization）** 进一步压缩编码所需的缩放因子（scale），**LoRA** 决定哪些参数可训练，**分页优化器（Paged Optimizer）** 则负责兜底训练过程中的偶发显存尖峰。先拆开看清单个线性层的前向与反向，就能明白每一项技术究竟省了哪笔账。

## 量化基座与可训练支路怎样相加

设线性层的输入激活为 $$X\in\mathbb{R}^{M\times K}$$（$$M$$ 个样本或 token，$$K$$ 个输入通道），基座权重为 $$W\in\mathbb{R}^{K\times N}$$（$$N$$ 个输出通道）。先将 $$W$$ 量化保存，在计算时解码得到固定的重建矩阵 $$\hat{W}$$；同时并联一对低秩可训练矩阵 $$A\in\mathbb{R}^{K\times r}$$、$$B\in\mathbb{R}^{r\times N}$$（秩 $$r\ll\min(K,N)$$），该层的前向输出为：

$$
Y=X\hat{W}+cXAB
$$

其中 $$c$$ 是固定缩放常数（在常见 LoRA 配置中取 $$\alpha/r$$）。第一项来自冻结的量化基座，第二项来自可训练的 adapter（适配器）。“低秩”意味着权重更新量 $$\Delta W=cAB$$ 被分解为两个瘦长小矩阵的乘积，从而大幅减少可训练参数，而输入输出张量本身仍保持完整维度与浮点精度。

这里的存储类型（storage dtype）和计算类型（compute dtype）各司其职：基座权重以 4-bit 索引存放在显存里，做矩阵乘时再按块解码成 BF16 等计算类型参与运算；adapter 参数、激活值、梯度和优化器状态也各自保有合适的高精度类型。因此，QLoRA 原论文采用的是“4-bit 存储 + 高精度反量化计算”，与“全程用原生 4-bit 硬件指令完成矩阵乘与训练”属于两条不同的技术路线。[QLoRA §2–3](https://arxiv.org/html/2305.14314v1#S3)

还需留意一个容易忽略的事实：训练过程中模型实际看到的是已经带入量化误差的固定基座 $$\hat{W}$$，而非原始未量化的 $$W$$。LoRA 学到的偏移量也是围绕 $$\hat{W}$$ 适配的，这一差异会一直延续到训练完成后的权重合并（merge）阶段。

## NF4 保存的是索引而不是均匀整数值

**NF4（4-bit NormalFloat，4-bit 正态浮点）** 的本质是一张含 16 个非均匀刻度的查找表（codebook），每个 4-bit 编码存储的是表项索引。与刻度等距的均匀有符号 INT4 不同，也与把 4 bit 拆成符号、指数、尾数的 E2M1 浮点格式不同，NF4 把有限的 16 个刻度按权重分布的疏密重新分配。

预训练神经网络的权重在各层往往近似呈零中心正态分布——大量权重聚集在 0 附近，极端大值只占少数。NF4 正是受正态分布等概率分位数的启发，把更多刻度密集排布在 0 附近、把稀疏刻度留给两端。同时，为了在码表里精确保留数值 `0`（避免无贡献权重引入零点漂移），NF4 无法把 16 个刻度在正负两侧平分，而是安排了 **7 个负值、1 个精确零（索引 7）、8 个正值**，因此正负两侧的刻度略微不对称。下表列出其中几个代表性表项：

| Code 索引 | 归一化重建值（约） |
| ---: | ---: |
| 0 | -1 |
| 3 | -0.39491749 |
| 7 | 0 |
| 8 | 0.07958030 |
| 9 | 0.16093020 |
| 15 | 1 |

可以看到，零点附近的刻度间距只有约 0.08–0.09，远细于端点附近的 0.28–0.30。当然，正态分布假设是这套码表的设计动机，现实中并非每个权重分块都严格服从正态分布，因此 NF4 属于面向常见权重分布的经验优解，而非对任意分布或指标都保证最小误差的数学定理。[原论文附录 E](https://arxiv.org/html/2305.14314v1#A5)、[bitsandbytes 0.47.0 NF4 表](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/utils.py)

实际编码时，先把权重切分成固定大小的分块（block，如每 64 个权重一块）。对任一非零有限分块，取绝对最大值 $$a=\max_i\lvert w_i\rvert>0$$ 将全块归一化到 $$[-1,1]$$，再为每个元素挑选最近的码表索引：

$$
u_i=w_i/a,
\qquad
j_i=\mathop{\arg\min}_{j\in\{0,\ldots,15\}}
\lvert u_i-C_j\rvert,
\qquad
\hat{w}_i=aC_{j_i}
$$

其中 $$C$$ 是上述 16 项 NF4 码表。这里的 $$a$$ 是纯缩放反量化乘子，与 [整数仿射量化]({% post_url 2026-10-15-quantization-numerical-foundations %}) 中引入的整数 zero point 概念不同——NF4 的零值已经直接由码表索引 7 精确给出。

举个手算例子：对 4 元素分块 $$[0,0.2,-0.4,1]$$，最大绝对值 $$a=1$$，查表匹配最近项得到索引 $$[7,9,3,15]$$，解码重建约为 $$[0,0.16093020,-0.39491749,1]$$。显存里真正省空间的是把四个 4-bit 索引打包成 2 个字节存下来，再加上分块 scale 与必要元数据（metadata）；如果保存的是解码后的浮点重建值，并不会产生压缩效果。

## 从 NF4 索引打包成字节

下面的纯标准库参考实现了单个分块的 NF4 编码与字节打包：采用完整的 16 项码表，元素恰好落入两个刻度中点时取较小索引；遇到全零分块时显式约定取 `scale = 1.0`、索引全为 `7`，以保证除零安全（不同推理后端对全零分块的处理约定可能各有差异）。

字节打包以每半字节（nibble，4 bit）存一个索引：前一个索引放高 4 位，后一个放低 4 位；如果分块元素数为奇数，尾部用索引 `7` 补齐，并单独记录原始逻辑长度。需要注意，实际部署中不同后端的高低 nibble 排列顺序可能不同，跨框架交换压缩权重前必须核对各自的字节布局协议。

<!-- example: qlora-nf4-block-and-packing -->
```python
from math import isfinite, isclose

NF4 = (
    -1.0, -0.6961928009986877, -0.5250730514526367,
    -0.39491748809814453, -0.28444138169288635, -0.18477343022823334,
    -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434,
    0.5626170039176941, 0.7229568362236023, 1.0,
)


def encode_nf4_block(values):
    values = list(values)
    if not values or any(not isfinite(v) for v in values):
        raise ValueError("nonempty finite block required")
    amax = max(abs(v) for v in values)
    scale = amax if amax else 1.0
    codes = [min(range(16), key=lambda j: (abs(v / scale - NF4[j]), j))
             for v in values]
    restored = [scale * NF4[j] for j in codes]
    if any(not isfinite(v) for v in restored):
        raise ValueError("nonfinite reconstruction")
    return codes, restored, scale


def pack_codes(codes):
    codes = list(codes)
    if any(type(j) is not int or not 0 <= j < 16 for j in codes):
        raise ValueError("4-bit integer codes required")
    length = len(codes)
    if length % 2:
        codes.append(7)
    return bytes((codes[i] << 4) | codes[i + 1]
                 for i in range(0, len(codes), 2)), length


def unpack_codes(payload, length):
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("byte payload required")
    if type(length) is not int or length < 0 or len(payload) != (length + 1) // 2:
        raise ValueError("payload and logical length disagree")
    if length % 2 and payload[-1] & 15 != 7:
        raise ValueError("unexpected padding code")
    codes = [j for byte in payload for j in (byte >> 4, byte & 15)]
    return codes[:length]


codes, restored, scale = encode_nf4_block([0.0, 0.2, -0.4, 1.0])
payload, length = pack_codes(codes)
assert codes == [7, 9, 3, 15]
assert payload == bytes([0x79, 0x3F])
assert unpack_codes(payload, length) == codes
assert isclose(restored[1], 0.16093020141124725)
odd = [7, 15, 0]
assert unpack_codes(*pack_codes(odd)) == odd
assert encode_nf4_block([0.0, 0.0])[0] == [7, 7]
assert encode_nf4_block([0.0, 0.0])[2] == 1.0

# The same quantizer need not preserve newly merged floating weights.
merge_codes, merge_restored, _ = encode_nf4_block([0.53, -0.44])
assert merge_codes == [15, 1]
assert not isclose(merge_restored[1], -0.44)
print({"codes": codes, "bytes": payload.hex(), "restored": restored,
       "requantized_merge": merge_restored})
```

上述参考代码在 Python 双精度浮点下完成查表。在实际框架中，bitsandbytes 0.47.0 的 default 路径会先把码表转换到与输入相同的 dtype（如 FP16/BF16）再作比较，不同设备核函数在临界中点处也可能存在细微舍入差异。因此这段代码用于精确验证 NF4 码表和打包逻辑，不要求与所有硬件后端在每个边界值上逐 bit 相同。[固定版本 default 算子](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/default/ops.py)

## Double Quantization 压缩的是 Scale

NF4 按每 64 个权重配一个 FP32 缩放因子（absmax），光这些元数据就给每个权重额外增加了：

$$
\frac{32}{64}=0.5\ \text{bit/weight}
$$

算上 4-bit 索引本身，实际均摊存储是 4.5 bit/weight，而不是恰好 4 bit。面对几百亿参数的模型，这多出来的 0.5 bit/weight 也能占去数 GB 显存。

**双重量化（Double Quantization）** 正是为了压掉这笔元数据账单：它并不是把 4-bit 权重再次压成 2-bit，而是对“重建权重所用的缩放因子”再做一次量化。具体做法是把每个一级 FP32 scale 量化成 8 bit，同时每 256 个一级 scale 共享一个二级 FP32 scale。忽略单个全局均值偏移、尾部填充与格式头后，均摊到每个权重的位宽降为：

$$
4+\frac8{64}+\frac{32}{64\times256}
=4.126953125\ \text{bit/weight}
$$

相比 4.5 bit/weight，每个权重省下约 0.373046875 bit（对 65B 模型大约能省出 3 GB 显存）。

在实现细节上，bitsandbytes 0.47.0 的 `compress_statistics` 路径会先算出所有一级 absmax 的均值作为全局 `offset`，将一级 scale 减去该均值以居中分布，再以 `blocksize = 256` 执行 8-bit 块级量化；解码时先还原二级分块再加回 `offset`。它底层使用的是库默认的带符号 8-bit 动态码表（dynamic codebook），而非硬件 FP8 E4M3 格式——把论文中的“8-bit 浮点”概念表述与具体软件所用的码表和容器分开看，读源码时才不容易混淆。[quantize_4bit 与 quantize_blockwise](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/functional.py)

如果要给一个含 $$P>0$$ 个权重的具体张量算细账，设一级分块数为 $$n_1=\lceil P/64\rceil$$、二级分块数为 $$n_2=\lceil n_1/256\rceil$$。按前面的 nibble 打包并计入 32 bit 全局 `offset`，总 bit 数的一个简化表达式为：

$$
8\left\lceil\frac P2\right\rceil+8n_1+32n_2+32
$$

实际文件与显存占用还要加上格式头、码表、内存对齐以及未量化层（如 LayerNorm、Embedding 等），因此渐近均摊值 4.126953125 bit/weight 适合估算大模型主体，不宜直接套用到极小的独立张量上。

此外，对 scale 再量化在数值上并非零损耗：即便一级 NF4 索引完全没变，只要该块的 scale 产生偏差 $$\delta a$$，块内每个重建权重就会同步偏移 $$C_{j_i}\delta a$$，形成组内相关的误差漂移。[QLoRA §3 Double Quantization](https://arxiv.org/html/2305.14314v1#S3)

## 冻结权重为什么仍然需要输入梯度

理解了存储压缩，再看最容易卡壳的反向传播：既然基座权重 $$\hat{W}$$ 已经冻结了，反向传播时为什么还要把 4-bit 权重重新解码出来？

把前向拆成两步：中间低秩隐状态 $$Z=XA\in\mathbb{R}^{M\times r}$$，总输出 $$Y=X\hat{W}+cZB\in\mathbb{R}^{M\times N}$$。给定下游传回的输出梯度 $$G=\partial\mathcal{L}/\partial Y\in\mathbb{R}^{M\times N}$$，先求出 adapter 支路的中间梯度 $$dZ=cGB^\top$$，由链式法则立得两个可训练矩阵的梯度：

$$
\frac{\partial\mathcal{L}}{\partial A}=cX^\top GB^\top,
\qquad
\frac{\partial\mathcal{L}}{\partial B}=cA^\top X^\top G
$$

而输入 $$X$$ 在前向时同时流经了冻结基座与 adapter 两条支路，因此输入梯度是两条支路梯度之和：

$$
\frac{\partial\mathcal{L}}{\partial X}
=G\hat{W}^\top+cGB^\top A^\top
$$

这正是关键所在：冻结基座权重 $$\hat{W}$$ 省掉的是基座自身的参数梯度 $$\partial\mathcal{L}/\partial\hat{W}$$ 及其庞大的优化器状态（如 Adam 的一阶、二阶动量），但只要当前层前面还有可训练的 LoRA adapter，下游传来的误差信号就必须沿着固定算子 $$\hat{W}^\top$$ 继续反传回去，第一项 $$G\hat{W}^\top$$ 绝不能丢。

写代码时也要区分“冻结权重参数（`requires_grad=False`）”与“给基座前向套 `torch.no_grad()`”：前者只跳过基座权重的参数求导，仍保留输入 $$X$$ 的梯度传导路径；后者则会彻底切断计算图，导致上游层丢掉经由基座传回的梯度。同时，因为基座权重压根不更新，QLoRA 不需要像量化感知训练（QAT，更新全精度主权重并用伪量化模拟舍入）那样对离散的 NF4 索引使用直通估计器（STE）来近似求导。

查看 bitsandbytes 0.47.0 源码也能印证这一点：`MatMul4Bit.backward` 会在上游需要输入梯度时即时将 4-bit 权重反量化回计算精度以计算 $$G\hat{W}^\top$$，同时直接把打包权重自身对应的梯度返回为 `None`。顺带留意源码里的参数命名习惯：该算子把输入张量记作 `A`、把打包权重记作 `B`，与本文中 LoRA 的 $$A,B$$ 矩阵含义不同。[固定版本 MatMul4Bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/autograd/_functions.py)

## 一次完整反向与有限差分

下面用一组可手算的极简数值把前向、反向和冻结验证串起来：取单个输入 token $$x=[1,2]$$，冻结的 NF4 索引为 $$[15,0]$$、scale 为 0.5，解码得固定基座权重 $$\hat{w}=[0.5,-0.5]^\top$$。令 LoRA 秩 $$r=1$$，取 $$A=[0.1,0.2]^\top$$、$$B=[0.3]$$、$$c=1$$，监督目标值为 1。

前向计算中，基座支路输出 $$1\times0.5+2\times(-0.5)=-0.5$$，adapter 支路输出 $$(1\times0.1+2\times0.2)\times0.3=0.15$$，总输出为 $$-0.35$$。采用平方损失 $$\mathcal{L}=\tfrac12(y-1)^2$$，输出梯度为 $$g=-1.35$$，代回上节公式即得：

$$
dA=[-0.405,-0.81]^\top,
\qquad dB=-0.675,
\qquad dx=[-0.7155,0.594]
$$

下面的程序用中央有限差分逐一校验输入 $$x$$ 以及 $$A,B$$ 全部五个标量的解析梯度，接着只对 adapter 做一步梯度下降，并借助 SHA-256 校验和确认基座的压缩字节与 scale 纹丝未动。

<!-- example: qlora-frozen-base-gradients -->
```python
from math import fsum, isclose
from hashlib import sha256
from struct import pack

base_packet, base_scale = bytes([0xF0]), 0.5
endpoint_table = {0: -1.0, 15: 1.0}
indices = [base_packet[0] >> 4, base_packet[0] & 15]
base = tuple(base_scale * endpoint_table[j] for j in indices)
before = sha256(base_packet + pack("<d", base_scale)).digest()
c, target = 1.0, 1.0
x, a, b = [1.0, 2.0], [0.1, 0.2], 0.3


def prediction(x, a, b):
    return fsum(v * w for v, w in zip(x, base)) + c * b * fsum(
        v * t for v, t in zip(x, a))


def loss_flat(parameters):
    output = prediction(parameters[:2], parameters[2:4], parameters[4])
    return 0.5 * (output - target) ** 2


def gradients(x, a, b):
    g = prediction(x, a, b) - target
    dx = [g * (w + c * t * b) for w, t in zip(base, a)]
    da = [c * v * g * b for v in x]
    db = c * fsum(v * t for v, t in zip(x, a)) * g
    return dx, da, db


parameters = x + a + [b]
dx, da, db = gradients(x, a, b)
analytic = dx + da + [db]
eps = 1e-6
for i, expected in enumerate(analytic):
    plus, minus = parameters.copy(), parameters.copy()
    plus[i] += eps
    minus[i] -= eps
    numeric = (loss_flat(plus) - loss_flat(minus)) / (2 * eps)
    assert isclose(numeric, expected, rel_tol=1e-7, abs_tol=1e-9)
assert isclose(prediction(x, a, b), -0.35)
assert all(isclose(v, t) for v, t in zip(da, [-0.405, -0.81]))
assert isclose(db, -0.675)
assert all(isclose(v, t) for v, t in zip(dx, [-0.7155, 0.594]))

_, da_zero, db_zero = gradients(x, a, 0.0)
assert da_zero == [0.0, 0.0] and not isclose(db_zero, 0.0)
learning_rate = 0.05
updated_a = [v - learning_rate * g for v, g in zip(a, da)]
updated_b = b - learning_rate * db
assert loss_flat(x + updated_a + [updated_b]) < loss_flat(parameters)
assert sha256(base_packet + pack("<d", base_scale)).digest() == before
print({"output": prediction(x, a, b), "dX": dx, "dA": da, "dB": db,
       "B_zero_dA": da_zero, "B_zero_dB": db_zero})
```

这里的有限差分用于精确校验单层算子的导数推导（不涉及 BF16 硬件核函数或实际大模型收敛表现）。代码里顺便演示了一个经典的 LoRA 初始化细节：标准做法是把 $$B$$ 初始化为 0、$$A$$ 随机初始化为非零，好让训练起点满足 $$cAB=0$$、完整保留原始基座输出。在这一步里，因为 $$dA=cX^\top GB^\top$$ 含有因子 $$B$$，所以第一步天然有 $$dA=0$$，而 $$dB=cA^\top X^\top G$$ 仍是非零的；等第一步更新完 $$B$$ 之后，第二步起 $$A$$ 就能正常收到非零梯度。调试训练时看到第一步 $$dA$$ 全零属于正常现象，不必误判为梯度断裂。

落地到工程代码时，还有两个配置细节需要显式确认：在 bitsandbytes 0.47.0 中，`Linear4bit` 默认只把 4-bit 权重本身设为不可训练，不会自动替你冻结 `bias`、LayerNorm 或其他基座模块，训练脚本仍需按目标集合统一配置 `requires_grad`；另外，该类的默认 `quant_type` 参数是 `fp4` 而非 `nf4`，启用 NF4 时必须在配置里明确指定。[bitsandbytes 0.47.0 Linear4bit](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/nn/modules.py)

## Paged Optimizer 管理哪一部分内存

即便把冻结基座压进 4-bit 并省掉了基座梯度与优化器状态，一次真实微调的显存峰值依然包含多项开销：LoRA adapter 的参数、梯度与优化器状态，前向保存的激活值（activation），反向中间张量，4-bit 权重临时反量化的工作区（workspace），以及显存分配器碎片。开启梯度检查点（gradient checkpointing，前向时丢弃部分中间激活、反向时按需重算）能显著压低激活显存，但仍会有处理超长序列或突发大 batch 时的瞬时峰值。

**分页优化器（Paged Optimizer）** 正是用来吸收这类瞬时显存尖峰的：它借助 CUDA 统一内存（Unified Memory）机制，在 GPU 显存吃紧时自动把优化器状态按内存页换出到 CPU 主机内存，需要执行参数更新时再按页换回。这项机制主要管理优化器状态而非整张计算图的激活值，且跨 PCIe 总线的页面迁移（page fault）会带来真实延迟——主机内存容量、总线带宽与访问时序都会影响训练吞吐。[QLoRA §3 Paged Optimizers](https://arxiv.org/html/2305.14314v1#S3)

因此，估算微调显存预算时，应把三笔账分开列清：冻结基座的 4-bit 载荷与双重量化元数据、可训练 adapter 的参数与优化器状态，以及随 batch 大小、序列长度和挂载模块数量动态增长的激活与工作区，最后以目标环境实测峰值为准。仅用 4.126953125 bit/weight 乘以参数量，只能粗估第一笔账，无法单凭它判断一块 GPU 是否放得下整次训练。

原论文曾展示过在单张 48 GB GPU 上微调 65B 模型的经典实验，但该结果建立在特定配置之上：论文附录 G 的显存分析限定了 `batch_size = 1`、序列长度 512 且开启 gradient checkpointing，同时其输入梯度估算并未把 Attention 内部开销计入其中。将这个基准外推到更长上下文或更大 batch 时，必须重新核对激活显存。[原论文附录 G](https://arxiv.org/html/2305.14314v1#A7)

## Merge 后还是不是训练时的函数

微调结束后，训练好的模型数学上由冻结的量化基座 $$\hat{W}$$ 与 LoRA 增量 $$cAB$$ 共同定义。上线部署时常见三种交付方式：

$$
\begin{aligned}
\text{保留两支路：}&\quad X\hat{W}+cXAB\\
\text{高精度合并：}&\quad X(\hat{W}+cAB)\\
\text{合并后再量化：}&\quad X\,\operatorname{DQ}(Q(\hat{W}+cAB))
\end{aligned}
$$

在精确算术下，前两种方式定义的是同一个函数（实际执行时仍受计算 dtype、舍入顺序与核函数实现影响）；而第三种方式把合并后的权重重新量化了一遍，相当于引入了新一轮量化误差，其输出分布可能与训练终点产生明显偏离。

用前面反向传播例子里梯度更新前的参数就能直观看到这一点：原基座 $$\hat{w}=[0.5,-0.5]^\top$$，LoRA 增量 $$cAB=[0.03,0.06]^\top$$。高精度合并得到 $$[0.53,-0.44]^\top$$，输入 $$x=[1,2]$$ 时输出仍精确等于 -0.35。但如果把它重新送进 NF4 量化器，新的分块最大值变为 `scale = 0.53`，编码变成索引 $$[15,1]$$，第二个权重从 -0.44 被量化成约 -0.368982，最终输出也跟着跳变到约 -0.207964（第一段参考代码已直接验证了这个跳变）。因此，合并后再量化导出的模型，必须视作新产物重新做精度评测。

另一类常见混淆是把训练好的 adapter 直接合并到**原始未量化的 FP16/BF16 基座 $$W$$** 上，得到 $$W+cAB$$。由于微调阶段 adapter 补偿的是 $$\hat{W}$$（包含基座量化误差），只要 $$\hat{W}\neq W$$，$$W+cAB$$ 就与训练结束时的函数 $$\hat{W}+cAB$$ 并不等价。实际交付时，基座版本（revision）、量化配置、tokenizer 与对话模板必须成套绑定，才能保证线上行为与评测一致。

## 省下显存不等于证明任务质量

NF4 码表设计、双重量化的位宽账单以及反向传播恒等式，说明了 QLoRA 为什么能在低显存下完成稳定训练；但微调后的实际任务表现，仍取决于冻结基座的量化损失、LoRA 秩与挂载模块的选择，以及下游数据的分布特征。

原论文 §8 也非常坦诚地指出了实验结论的适用范围：论文虽然在小规模与多项基准上验证了 QLoRA 的强竞争力，但并未在 33B、65B 规模上直接建立“QLoRA 与 16-bit 全参数微调完全等价”的实证结论。能够把大模型装进单卡完成微调，与在任意规模和任务上达到全参微调同等质量，是两个需要分开验证的问题。[Limitations and Discussion](https://arxiv.org/html/2305.14314v1#S8)

回顾整篇，只需抓住单个线性层就能把 QLoRA 的全貌串起来：4-bit 索引与两级 scale 在显存里静态保存冻结基座；前向与需要上游梯度的反向阶段临时反量化回高精度参与计算；参数更新与优化器状态只落在轻量的 LoRA adapter 上。把存储、求导、显存账单与合并交付这四条线理顺，既能看清显存节省从何而来，也能避开落地微调与导出部署时的常见陷阱。

## 参考资料

- [QLoRA: Efficient Finetuning of Quantized LLMs v1](https://arxiv.org/html/2305.14314v1)，§2–3、§8、附录 E/G；[2023 年首次公开与版本历史](https://arxiv.org/abs/2305.14314)。
- [bitsandbytes 0.47.0 NF4/FP4 码表](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/utils.py) 与 [default 量化路径](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/backends/default/ops.py)。
- [同版本 functional.py](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/functional.py)，double quantization、offset 与二级码表。
- [Linear4bit 模块](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/nn/modules.py) 与 [MatMul4Bit 反向](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/0.47.0/bitsandbytes/autograd/_functions.py)。
