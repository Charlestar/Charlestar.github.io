---
layout: post
title: "FlexAttention：Attention 规则怎样变成可跳过的 GPU 工作"
subtitle: "沿着 score_mod、mask_mod 与 BlockMask，理解规则组合、编译、块稀疏和 Decode 的位置边界"
date: 2026-10-13
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: attention-long-context
series_order: 65
technology_year: 2024
mathjax: true
tags: [注意力机制, GPU优化, 工程实践]
---

在模型代码里给 Attention 加一条规则通常只需两三行：只看过去、不跨文档、限制最近 $$W$$ 个 token，或者给远处的位置施加距离衰减偏置。但要把这些规则高效塞进底层 GPU kernel，却没那么容易——直觉写出的几行张量表达式，在默认执行时往往会物化出一张庞大的 $$N \times N$$ 分数矩阵，或者把本来被屏蔽的位置照算一遍。

**FlexAttention** 把“表达规则”与“高效执行”拆成两层协作：用户用简短的 Python 函数描述每对连接的分数变换与可见性，编译器负责把局部规则融合进高度优化的 Attention kernel 模板，同时借助块级稀疏元数据（`BlockMask`）直接跳过整块不可见的计算。PyTorch 在 [2024 年的发布文章](https://pytorch.org/blog/flexattention/) 中首次介绍了这一接口，随后的 [MLSys 2025 论文](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf) 完整阐述了其编程模型与实现。

本文将从单个连接的数学定义出发，一路走到块稀疏分类、编译器融合、样本打包（packing）以及 Decode 阶段的位置坐标与缓存边界。文中接口行为以 **PyTorch 2.8.0** 为核对基准；标准库脚本用于复算数学与索引逻辑，文中的 CUDA 调用片段仅用于核对 API 契约，未在本文环境执行性能实测。

## 先明确一个连接经过了哪些操作

设单个注意力头的 Query 与 Key 维度为 $$d$$，query 位置为 $$i$$、key 位置为 $$j$$。采用默认缩放时，原始注意力分数为：

$$
s_{ij}=\frac{q_i^Tk_j}{\sqrt d}
$$

随后引入两类规则：局部分数变换函数 $$g$$，以及布尔可见性掩码 $$M_{ij} \in \{\mathrm{True}, \mathrm{False}\}$$。最终送入 softmax 的分数定义为：

$$
\widetilde s_{ij}=
\begin{cases}
g(s_{ij},b,h,i,j),&M_{ij}=\mathrm{True}\\
-\infty,&M_{ij}=\mathrm{False}
\end{cases}
$$

其中 $$b, h$$ 分别标识 batch 与 head 编号。假定可见连接经 $$g$$ 变换后得到有限分数，对至少拥有一个可见 key 的 query，注意力输出为：

$$
o_i=\sum_{j:M_{ij}}\frac{\exp(g(s_{ij},b,h,i,j))}{\sum_{k:M_{ik}}\exp(g(s_{ik},b,h,i,k))}v_j
$$

这个表达式规定的是**计算语义与先后顺序**（先对已缩放的分数做变换，再按可见性排除非法连接，最后归一化并加权汇总 Value），底层实现依然可以分块流式计算，无需把整张分数矩阵存到显存。

对应到 [PyTorch 2.8 API](https://docs.pytorch.org/docs/2.8/nn.attention.flex_attention.html) 中，`score_mod(score, b, h, q_idx, kv_idx)` 对应分数变换 $$g$$，`mask_mod(b, h, q_idx, kv_idx)` 对应可见性 $$M_{ij}$$。上手时有两处语义约定最容易弄反：

- **布尔方向**：`mask_mod` 返回 `True` 表示**允许参与计算**，切忌与某些旧接口中 `True` 表示“需要屏蔽”的习惯混淆。
- **缩放契约**：传入 `score_mod` 的 `score` 已经完成了默认的 $$1/\sqrt{d}$$ 缩放；若在 `score_mod` 里再除以一次 `sqrt(d)`，就会把注意力温度意外改掉。

## score_mod 改变分数，操作次序也改变结果

先构造一个便于演示的组合规则：对分数先做 **soft-capping**（软截断，通过 $$c\tanh(s/c)$$ 把极端 logits 平滑压回 $$(-c, c)$$ 区间以防数值爆炸，常见于 Gemma 2 等模型），再叠加上线性距离偏置：

$$
g(s,b,h,i,j)=c\tanh(s/c)+\alpha_h(p_j-p_i),\qquad c>0
$$

其中 $$p_i, p_j$$ 为逻辑位置，$$\alpha_h$$ 为每个 head 各自的偏置系数。第一项把未加偏置的分数限制在 $$(-c, c)$$ 内；在因果注意力（$$p_j \le p_i$$）中，当 $$\alpha_h > 0$$ 时，第二项 $$\alpha_h(p_j - p_i) \le 0$$ 会对越久远的历史 token 施加越强的负偏置。

如果调换两步顺序，改成先加偏置再做 soft-cap——即 $$c\tanh((s + \alpha_h(p_j - p_i)) / c)$$——得到的就是完全不同的数学规则。非线性变换通常不可交换，组合多种注意力技巧前必须先把复合后的数学式写明确。

硬 mask 与 `score_mod` 的先后顺序更是致命陷阱。首先，把非法连接的分数设为 `0` 并不能屏蔽它，因为 $$\exp(0) = 1$$ 仍会分走可观的概率质量；必须设为 $$-\infty$$ 才能令 $$\exp(-\infty) = 0$$。然而，如果**先置为 $$-\infty$$、再统一执行 soft-cap**：

$$
c\tanh(-\infty/c)=-c
$$

非法位置就会从 $$-\infty$$ 被拉回有限值 $$-c$$，重新复活并分走非零概率！下面用两个连接的极简示例直接验证这个错误：

<!-- flex-example: softcap-order -->
```python
import math


def softmax(values):
    maximum = max(values)
    if maximum == -math.inf:
        raise ValueError("This reference requires at least one visible key")
    weights = [math.exp(value - maximum) for value in values]
    total = sum(weights)
    return [weight / total for weight in weights]


cap = 5.0
scores = [0.0, 0.0]
allow = [True, False]

correct = [cap * math.tanh(s / cap) if ok else -math.inf
           for s, ok in zip(scores, allow)]
masked_first = [s if ok else -math.inf for s, ok in zip(scores, allow)]
incorrect = [cap * math.tanh(s / cap) for s in masked_first]

print(softmax(correct))  # [1.0, 0.0]
print([round(p, 6) for p in softmax(incorrect)])  # [0.993307, 0.006693]
assert softmax(incorrect)[1] > 0
```

把分数变换（`score_mod`）与结构可见性（`mask_mod`）拆成两个独立入口，既从根源上明确了执行顺序（[v2.8.0 前向 kernel](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/kernel/flex_attention.py) 在相关路径中先跑 `score_mod`，再对部分可见块施加元素级 mask），也为编译器和调度器释放了“跳过整块无效计算”的结构信息。

## mask_mod 定义合法连接，BlockMask 定义块级工作

如果在 `score_mod` 里用条件分支把非法位置改写为 `-inf`，数值结果固然正确，但执行器无法提前得知哪些区域整片全空，仍然会白跑大量的 $$QK^T$$ 计算。要真正把结构稀疏转化成省下来的 GPU 算力，FlexAttention 会依据 `mask_mod` 预先构造 **`BlockMask`**。

为什么要多一层块级表示？因为 GPU 上的 Tensor Core 矩阵乘法天然以二维 tile 为执行单位，无法按单个元素跳过一次高效的块矩阵乘。只要一个 tile 里还保留着哪怕一个可见连接，整个 tile 的矩阵乘就必须照常执行，再对其中的非法位置做元素级屏蔽。

把长度为 6 的因果注意力按 2×2 教学 tile 划分，就能直观看出三类块的分布：

```text
                  KV 块
               [0,1] [2,3] [4,5]
Q 块  [0,1]       P     0     0
      [2,3]       F     P     0
      [4,5]       F     F     P

0：整块不可见（Empty）   F：整块可见（Full）   P：部分可见（Partial）
```

三类块在 kernel 内部走不同的执行路径（参见 [论文 §4.2](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf)）：

| 块类型 | $$QK^T$$ 与 $$PV$$ 块计算 | 元素级可见性 mask 检查 | `score_mod` 分数变换 |
| --- | --- | --- | --- |
| 完全屏蔽 `0` | 整块跳过 | 无需处理 | 无需处理 |
| 完全可见 `F` | 正常计算 | 可整体略过 | **仍然执行** |
| 部分可见 `P` | 正常计算 | 保留逐元素 mask | **仍然执行** |

特别注意表格最后一列：“`F` 块可以省掉 mask 检查”**并不意味着可以省掉 `score_mod`**——距离偏置、soft-cap 等分数变换在全可见块上依然改变最终注意力权重。

从计数也能看清“元素稀疏”与“块稀疏”的落差：这个 6×6 例子共有 36 个连接，其中 21 个可见、15 个被屏蔽；落到 2×2 块上，只跳过了 3 个 `0` 块（12 个单元），仍需访问 6 个非空块（24 个单元），并在对角线的 3 个 `P` 块内部屏蔽掉余下的 3 个非法单元。更进一步，即便换成更稀疏的滑动窗口（例如长度 8、块大小 4 时，窗口 $$W=3$$ 比完整因果少掉 15 个可见元素），只要被削减的单元没有凑出整块空白，需要访问的 tile 数量仍可能完全不变。因此，切不可把“屏蔽了多少比例的元素”直接等同于“GPU 耗时下降同样比例”。

下面用标准库复算这个 6×6 示例的块分类与单元统计：

<!-- flex-example: block-counts -->
```python
length, tile = 6, 2
counts = {"F": 0, "P": 0, "0": 0}

for q_start in range(0, length, tile):
    row = []
    for k_start in range(0, length, tile):
        visible = [k <= q
                   for q in range(q_start, q_start + tile)
                   for k in range(k_start, k_start + tile)]
        kind = "F" if all(visible) else ("P" if any(visible) else "0")
        counts[kind] += 1
        row.append(kind)
    print(" ".join(row))

allowed = sum(k <= q for q in range(length) for k in range(length))
visited_cells = (counts["F"] + counts["P"]) * tile * tile
print(counts)              # {'F': 3, 'P': 3, '0': 3}
print(allowed, visited_cells)  # 21 24
```

这里选取 2×2 只是便于手算演示（实际 GPU kernel 的块尺寸通常在 128×128 量级），代码仅用于验证块分类计数逻辑。

## 编译器把局部规则接进 Attention 模板

[FlexAttention 论文 §4.1](https://proceedings.mlsys.org/paper_files/paper/2025/file/61a9278dfef5f871b5e472389f8d6fa1-Paper-Conference.pdf) 的实现核心是“模板 + 代码生成”：借助 `torch.compile` 及其底层编译器后端 TorchInductor，捕获用户规则的计算图，再把生成的局部指令直接内联进经过高度调优的 FlashAttention 风格模板。模板统一扛下分块访存、在线 softmax 与硬件流水调度，用户函数只需描述不同模型之间的规则差异。

因此，`score_mod` 在源码里虽像一个逐元素标量函数，运行时却并非由 Python 循环对每对 token 调用一次，而是被编译为融进单个 GPU kernel 的向量化指令。

这一编译架构也划清了它的适用边界：`score_mod` 与 `mask_mod` 面向的是**仅依赖当前分数与坐标索引、且可被计算图静态捕获的局部运算**，覆盖绝大多数 scaled dot-product Attention 变体；而依赖任意 Python I/O、`.item()` 动态数据控制流，或者必须拿到整行 softmax 概率之后才能执行的后处理，则超出了该接口的表达范围，需要自定义 kernel。

在显存行为上，编译后的高效路径继承了 [FlashAttention 的分块与在线归一化思路]({% post_url 2026-03-17-FlashAttention原理与实现详解 %})，全程无需在显存里保存完整的 $$N \times N$$ 分数与概率矩阵。不过要注意，这是执行期的显存账；`BlockMask` 自身在构造阶段还有另一笔内存与耗时开销，后文会专门展开。

## 一个固定版本的调用示例

下面把前面讨论的因果滑动窗口与分数变换落到 PyTorch 2.8.0 代码里。我们约定窗口宽度 $$W = 32$$ 表示“最多看见最近 32 个位置（包含 query 自身）”，对应的可见条件是严格右开区间：

$$
0 \le p_i - p_j < W
$$

例如 $$W = 3, p_i = 5$$ 时，可见 key 为位置 3、4、5，共 3 个；若误写成 `<= W`，就会把位置 2 也放进来，变成最多包含 $$W + 1$$ 个位置的另一种窗口定义。

以下片段使用 PyTorch 2.8.0 公开入口（该版本中仍标记为 prototype，实际运行需配套 CUDA 与编译环境；本文仅静态核对接口与语义）：

<!-- flex-example: pytorch-api -->
```python
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

W, CAP, ALPHA = 32, 5.0, 0.1


def window_mask(b, h, q_idx, kv_idx):
    distance = q_idx - kv_idx
    return (distance >= 0) & (distance < W)


def score_mod(score, b, h, q_idx, kv_idx):
    return CAP * torch.tanh(score / CAP) + ALPHA * (kv_idx - q_idx)


q, k, v = [torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.float16,
                     requires_grad=True) for _ in range(3)]

# Small explanatory input. The default mask-construction path has its own cost.
block_mask = create_block_mask(
    window_mask, B=None, H=None, Q_LEN=256, KV_LEN=256, device="cuda"
)
compiled_attention = torch.compile(flex_attention)
out = compiled_attention(q, k, v, score_mod=score_mod, block_mask=block_mask)
out.sum().backward()
print(out.shape)  # torch.Size([1, 2, 256, 64])
```

因为上述 `window_mask` 与 batch 和 head 均无关，传入 `B=None, H=None` 允许 `BlockMask` 沿这两维广播复用；一旦不同样本的文档边界或不同 head 的窗口长度各异，就必须显式传入对应的维度大小。同时注意，这组自定义规则改变了模型原本的注意力数学定义——若用于替换已训练模型中的注意力层，须确保规则与训练口径一致（或重新微调）并独立验证任务质量。

## Packing 让物理邻居不再等于上下文邻居

训练中常把多条短样本首尾拼接成一条定长物理序列以提高利用率（称为 **sequence packing**）。例如把两条长度为 3 的独立样本拼在一起：

```text
物理位置    0  1  2  3  4  5
样本编号    0  0  0  1  1  1
段内位置    0  1  2  0  1  2
```

要严格保留每条样本各自的因果滑动窗口语义，可见性必须同时约束**同属一个样本**与**段内相对距离**：

$$
M_{ij}=(\mathrm{segment}_i=\mathrm{segment}_j)
\land(0\le p_i-p_j<W)
$$

这两个条件缺一不可：如果只按物理位置施加因果掩码，样本 1 就会看见样本 0 的全部历史；如果只重置段内位置而漏掉样本编号校验，同样会发生跨样本泄漏——以上图为例，物理位置 3（样本 1 首 token）与物理位置 0（样本 0 首 token）的段内位置都是 0，满足 $$0 \le 0 - 0 < W$$，于是样本 1 仍会错误地注意到样本 0 的首 token！

此外，写对 Attention 掩码只是训练隔离的一半，对应的 labels 与 loss mask 也必须在样本边界处正确截断（完整训练语义详见 [序列打包与变长 Attention]({% post_url 2026-09-13-sequence-packing-variable-length-attention %})）。

这类样本打包规则非常适合用 `mask_mod` 表达：查表取出段编号与段内位置做布尔组合即可。虽然每个 batch 的打包边界都在变化、需要随 batch 更新 `BlockMask`，但如果模型所有层共享同一套掩码结构，只需在每步前向入口构造一次 `BlockMask` 并在全部层间复用，避免逐层重复生成。

## Decode 时，q_idx 等于零不代表位置是零

在 Prefill 阶段，Q 和 K 同时覆盖完整序列，张量下标 `q_idx` 往往恰好等于文本逻辑位置，容易让人产生“两者是一回事”的错觉。但到了自回归 **Decode** 阶段，每步通常只输入 1 个新 token：Q 张量的序列长度为 1，因此 `q_idx` 永远是 0，而它对应的文本逻辑位置早已推进到了 5、500 甚至更远。

举个具体场景：假设当前 query 的全局逻辑位置为 5，预分配的 KV 缓存总容量为 8，目前仅填充了位置 0 到 5（共 6 个有效 token）。在滑动窗口 $$W = 3$$ 下，它理应看见位置 3、4、5。如果沿用 Prefill 写法直接判断 `kv_idx <= q_idx`，由于 `q_idx == 0`，结果会错把可见范围缩成仅剩位置 0；如果忘记检查有效长度 `valid_length`，又可能读入槽位 6、7 里尚未初始化的脏数据。

下面限定为从位置 0 起连续存放的 KV 布局，复算正确的坐标映射：

<!-- flex-example: decode-coordinates -->
```python
q_idx, q_offset = 0, 5
capacity, valid_length, window = 8, 6, 3
q_position = q_idx + q_offset

visible = [k for k in range(capacity)
           if k < valid_length and 0 <= q_position - k < window]
print(visible)  # [3, 4, 5]
assert visible == [3, 4, 5]
```

更复杂的推理缓存（如滚动淘汰旧 token 的环形滑动窗口、或分页 Paged KV Cache）中，KV 张量下标本身也不再等于全局逻辑位置，必须先从物理页/槽位索引映射回逻辑位置，绝不能把物理 page index 直接塞进距离偏置公式（详见 PyTorch 官方文章 [FlexAttention for Inference](https://pytorch.org/blog/flexattention-for-inference/)）。

位置偏移同样会牵动 **`BlockMask` 的时效性**。即便把 `q_offset` 放进闭包捕获的张量里并原地更新，它也只会改变 kernel 读到的数值，**不会自动改写已经构造好的 `0 / F / P` 块级元数据**。一旦沿用陈旧元数据，会同时暴露两类静默错误：

- **陈旧的 `0` 块导致漏算**：随着偏移前进，原先被跳过的块如今变为可见，但旧索引表里根本没有它，kernel 会直接略过这些新可见的 key；
- **陈旧的 `F` 块导致掩码泄漏**：反之，若原先标记为全可见 `F` 的块在偏移变化后退化为部分可见 `P`，旧元数据会继续跳过元素级 mask 检查，放行本该屏蔽的位置。

因此，Decode 步进或索引结构变化时，必须同步重建或按正确的推理映射更新块级元数据。

## 构造缓存与编译缓存，是两种缓存

工程优化中，很容易把 **`torch.compile` 编译缓存** 与 **`BlockMask` 构造缓存** 混为一谈。两者的职责与失效条件完全不同：

| 缓存类型 | 缓存对象 | 典型可复用场景 | 常见失效/更新触发点 |
| --- | --- | --- | --- |
| `torch.compile` 缓存 | 编译后的计算图与 GPU kernel 二进制 | 同一套规则代码、相同张量 shape/dtype 契约与捕获守卫（guards） | 改变规则函数结构、Python 常量、shape/dtype 触发重编译 |
| `BlockMask` 缓存 | 某次具体可见性矩阵对应的 `0/F/P` 块索引 | 固定长度且结构不变的因果/窗口掩码，或同一 batch 内的多层共享；仅改 `score_mod` 数值不改可见性时也可复用 | packing 文档边界变化、序列有效长度或 query offset 改变 |

举个具体例子：两批 token 的序列长度完全相同，但第一批的样本切分点在位置 3，第二批在位置 4。此时依赖段编号张量的 `mask_mod` 可以命中同一份编译好的 kernel（无需重编译），但底层可见连接矩阵已经改变，必须更新 `BlockMask`；如果缓存键只存序列长度，就会把两批不同结构误判为命中。反之，捕获张量的原地更新也并不保证永远免重编译，是否触发重编译仍受编译器 guards 约束。

此外，还要留意 `BlockMask` **构造阶段的峰值显存**。在 [PyTorch v2.8.0 前端源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/attention/flex_attention.py) 中，默认未编译的 `create_block_mask` 会先调用 `create_mask` 生成元素级掩码，再归约成块级结构。换言之，虽然最终的 `BlockMask` 很紧凑，但默认构造路径中仍可能出现瞬时的稠密临时显存峰值。同时，v2.8.0 已将旧参数 `_compile=True` 标记为待废弃，官方推荐显式使用 `torch.compile(create_block_mask)`（或直接基于已知几何结构解析构造元数据）来降低构造耗时与峰值显存，并单独验证其正确性。

## 正确性检查应早于性能比较

### 1. 数值对齐与全屏蔽行契约

写好一套组合规则后，先用小尺寸的显式稠密参考实现（dense reference）算出精确分数、掩码与输出，依次核对 forward 输出与 backward 梯度。对照时必须保证参考实现遵守完全一致的缩放因子、变换次序、逻辑位置与掩码，并按对应浮点精度设置合理容差（融合 kernel 改变浮点累加顺序后不必强求逐 bit 相等）。测试用例至少应覆盖：首 token、滑动窗口左右临界点、打包段首、非方形 Q/K、有效 KV 长度小于预分配容量，以及 `score_mod` 与硬屏蔽组合的顺序边界。

另一处容易遗漏的边界是**全屏蔽行（all-masked row）**。数学上无法对一整行 $$-\infty$$ 做 softmax 归一化；本文中每个有效 query 都至少看见自身且变换后分数有限。即便 PyTorch v2.8.0 在相关前向路径中做了保护处理，也不要默认任意手写参考或后端都会返回相同结果；更要注意，即使 `mask_mod` 返回了 `True`，只要 `score_mod` 把所有允许连接的分数都映射成 `-inf`，实际仍会落入全屏蔽行（`NaN` 或 `+inf` 则需另行排查）。对 padding query 应遵守数据契约并在 loss 中屏蔽。同理，像 `ROWS_GUARANTEED_SAFE` 这类底层选项代表调用方**已从数据上严格证明每行至少有一个有效可见位置**，绝不是可以随手打开的提速开关。

### 2. 三项分离的性能记账

评估 FlexAttention 的端到端收益时，必须拆开测量三段成本：首次编译时间 $$T_{\mathrm{compile}}$$、构造 `BlockMask` 的时间 $$T_{\mathrm{mask}}$$，以及稳态运行 kernel 的时间 $$T_{\mathrm{kernel}}$$。若同一编译产物复用 $$N$$ 次、同一 `BlockMask` 复用 $$K$$ 次，单次调用的摊薄耗时可以记账为：

$$
T_{\mathrm{平均}}
\approx\frac{T_{\mathrm{compile}}}{N}
+\frac{T_{\mathrm{mask}}}{K}
+T_{\mathrm{kernel}}+T_{\mathrm{其他}}
$$

这组分解帮助我们看清真实瓶颈：如果序列很短、或每层掩码结构都不同导致 $$K$$ 很小，构造与调度开销完全可能盖过跳块收益；如果稀疏元素零散分布在每个 tile 里，也可能几乎跳不掉任何整块；而 Prefill 的大矩阵乘形状与单 query Decode 的访存密集形状也应分别压测，不可混为一谈。

回看全篇，FlexAttention 的价值在于在“模型规则”和“底层执行”之间建立起一条清晰透明的桥梁：局部分数变换编译进优化模板，可见性规则提炼为块级稀疏结构，整块不可见的工作成为实打实省掉的计算。只有把规则顺序、逻辑坐标与两类缓存的生命周期全部理顺，才能准确判断一次加速究竟来自省掉中间显存、跳过空白块计算，还是来自成功摊薄的编译与构造成本。
