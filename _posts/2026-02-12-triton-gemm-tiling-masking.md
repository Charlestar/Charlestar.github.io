---
layout: post
title: "Triton GEMM：从一个输出 Tile 到地址、边界与数据复用"
subtitle: "沿一段分块矩阵乘推导 program、stride 和 mask，再解释累加精度与调优为什么必须一起考虑"
date: 2026-02-12
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 15
technology_year: 2019
mathjax: true
tags: [GPU优化, 工程实践]
---

矩阵乘的数学定义只有一个求和符号，但 GPU 上的性能差距往往藏在公式之外：每个输入元素从显存加载了几次？同一块加载进片上的数据能服务多少次乘加？每个计算块占用了多少片上资源？矩阵尺寸不能被块大小整除时，边缘尾块究竟该怎么算？

Triton（这里指面向 GPU 的块级编程语言与编译器，与同名的 Triton Inference Server 推理服务器不同）提供了一层恰到好处的抽象：开发者直接围绕“一小块张量（tile）”描述访存与计算，由编译器自动把块内操作映射到 GPU 线程、片上内存与矩阵乘指令。其思想源自 [2019 年 MAPL 论文](https://research.ibm.com/publications/triton-an-intermediate-language-and-compiler-for-tiled-neural-network-computations)，而工程接口已持续演进。

为了把核心机制讲透，本文固定聚焦一个最纯粹的算子：二维矩阵乘 $$C=AB$$，其中 $$A\in\mathbb R^{M\times K}$$、$$B\in\mathbb R^{K\times N}$$，不含 bias、激活函数、批维度或量化。代码以 Triton v3.1.0 为基准，限定同一 CUDA 设备上的 FP16 输入、FP32 累加与 FP16 输出。全文围绕地址推导、边界掩码与数据复用建模展开，配合 CPU 索引与计数脚本检验正确性，不包含实际 GPU 编译执行或厂商库性能对比。

## 为什么输出维度用来并行，K 维留在累加器里

先把矩阵乘拆开，看单个输出元素 $$C_{mn}$$ 的计算方式：

$$
C_{mn}=\sum_{k=0}^{K-1}A_{mk}B_{kn}
$$

这个公式直接决定了并行拆分策略：

- **沿 $$M, N$$ 维并行**：不同位置 $$(m, n)$$ 的输出彼此独立，写入目标互不冲突，天然适合分发给不同的并行计算任务。
- **沿 $$K$$ 维循环累加**：同一个输出元素需要累加从 $$0$$ 到 $$K-1$$ 的所有乘积项，因此最自然的做法是让负责该输出的计算单元持有一块局部累加器（accumulator），沿 $$K$$ 维分步推进并不断累加部分和。

把这两个思路合在一起，就得到了经典的分块矩阵乘（tiled GEMM）：把输出矩阵 $$C$$ 切成若干 $$B_M\times B_N$$ 的小块，每个 Triton **program** 专门负责算出其中一块。在它的主循环里，沿 $$K$$ 维每次推进步长 $$B_K$$，加载一块 $$A_q\in\mathbb R^{B_M\times B_K}$$ 和一块 $$B_q\in\mathbb R^{B_K\times B_N}$$ 做小矩阵乘，再累加到片上累加器 $$C_{\mathrm{tile}}$$ 中：

```text
          A (M × K)                        B (K × N)
   ┌──────┬──────┬──────┐              ┌─────────┬───┐
   │      │      │      │              │   B_q   │   │  ← 沿 K 维第 q 轮加载 (BK × BN)
   ├──────┼──────┼──────┤              ├─────────┼───┤
   │      │ A_q  │      │              │         │   │
   ├──────┼──────┼──────┤              └─────────┴───┘
   │      │      │      │                     │
   └──────┴──────┴──────┘                     ▼
             │                     C (M × N) 中的一块输出
             └───────────────►     ┌─────────┐
                                   │ C_tile  │  (BM × BN)
                                   │ acc +=  │  ← 单个 program 独占并在片上累加
                                   │ A_q·B_q │
                                   └─────────┘
```

写成递推形式，第 $$q$$ 轮（$$q=0,1,\dots,\lceil K/B_K\rceil-1$$）执行的是：

$$
C_{\mathrm{tile}}\leftarrow 0,
\qquad
C_{\mathrm{tile}}\leftarrow C_{\mathrm{tile}}+A_qB_q
\quad\text{for each }q
$$

初学者容易把 Triton 里的 **program** 误解成单个 CUDA 线程或独占整颗 **SM**（Streaming Multiprocessor，GPU 的基本计算核心单元）。实际上，在常规单 **CTA**（Cooperative Thread Array，即 CUDA 线程块）配置下，一个 program 对应一个由多条线程协作执行的线程块，同一颗 SM 上通常还可以同时驻留多个 program。开发者只需写出块级的 `tl.dot`，至于每条线程具体持有哪几个寄存器、如何排布数据喂给 Tensor Core，则交给 Triton 编译器在底层分层映射（详见原论文 [§3 与 §5.2](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)）。

按块大小 $$(B_M, B_N)$$ 覆盖整个输出矩阵，需要的输出网格（grid）尺寸为：

$$
G_M=\left\lceil\frac M{B_M}\right\rceil,
\qquad
G_N=\left\lceil\frac N{B_N}\right\rceil
$$

先采用最直接的一维扁平编号，对任意 program 编号 $$p\in[0,G_MG_N)$$，按行优先拆回二维块坐标：

$$
p_m=\left\lfloor\frac p{G_N}\right\rfloor,
\qquad
p_n=p\bmod G_N
$$

于是该 program 负责的行索引从 $$p_mB_M$$ 起步，列索引从 $$p_nB_N$$ 起步。由于输出块互不重叠，每个合法输出元素只属于唯一一个 program，最终写回显存时直接覆盖即可，无需代价高昂的原子累加；沿 $$K$$ 维的所有部分和已在各自累加器内部汇总完毕。

核对这套分块算法的正确性，可以抓住一条**循环不变量**：完成前 $$q$$ 轮迭代后，累加器精确保存了前 $$q$$ 轮所覆盖的合法 $$K$$ 索引的乘积之和，既无遗漏也无重复。下一轮读入新的 $$K$$ 区间并将越界元素补零，不变量得以维持；循环结束时便恰好得到完整的内积结果。**输出独占归属**加上这条**归约不变量**，构成了分块矩阵乘的正确性骨架——后续无论调整块调度顺序还是加深软件流水线，都必须守住这两条底线。

## Shape 说明矩阵含义，stride 才决定地址

很多人手写 GPU kernel 时，习惯顺手把二维坐标 $$(m, k)$$ 写成 `m * K + k`。但一旦上游传进来的是一个转置矩阵或切片视图（view），这种“默认按行连续存储”的假设就会立刻出错。

真正决定元素在底层一维内存中位置的，是**步长（stride）**——即某个维度索引加 1 时，指针需要向前跳过多少个元素。设 $$s_{am}, s_{ak}$$ 分别是 $$A$$ 在行、列维度的 stride，$$s_{bk}, s_{bn}$$ 分别是 $$B$$ 在行、列维度的 stride。对带类型指针（typed pointer，偏移按元素计数而非字节计数），任意元素的地址为：

$$
\operatorname{addr}(A_{mk})=A_{\mathrm{ptr}}+m s_{am}+k s_{ak}
$$

$$
\operatorname{addr}(B_{kn})=B_{\mathrm{ptr}}+k s_{bk}+n s_{bn}
$$

如果输出 $$C$$ 是新分配的行连续 $$M\times N$$ 矩阵，其地址就是 $$C_{\mathrm{ptr}}+mN+n$$；倘若未来要支持写入非连续的输出视图，同样必须传入 $$C$$ 的两个 stride。

用一个极小的例子就能看出忽略 stride 的后果。设一块按行顺序存储在内存里的数据 `X = [10, 11, 12, 20, 21, 22]`，然后对它取零拷贝转置 `B = X.T`：

```text
X = [[10, 11, 12],
     [20, 21, 22]]

B = X.T
shape(B)  = (3, 2)
stride(B) = (1, 3)
```

按照真实 stride，`B[1, 0]` 的偏移是 `1 * 1 + 0 * 3 = 1`，读出的值是 `11`。但如果代码只看 `shape(B) == (3, 2)` 就想当然地按连续步长 `(2, 1)` 算地址，偏移会变成 `1 * 2 + 0 * 1 = 2`，读到的是错误的 `12`——整个过程形状检查全部通过，内存也没越界，结果却悄无声息地算错了。

在 Triton 里，计算整块 tile 的指针地址，只需把上面的一维偏移公式用广播（broadcasting）扩展到二维。记长度为 $$B_M$$ 的行索引向量为 `rm`、长度为 $$B_N$$ 的列索引向量为 `rn`、当前轮次长度为 $$B_K$$ 的内积索引向量为 `rk`：

```text
A 地址：rm[:, None] * stride_am + rk[None, :] * stride_ak
        (BM, 1)                   (1, BK)
        └───────────────────────► 广播成 (BM, BK)

B 地址：rk[:, None] * stride_bk + rn[None, :] * stride_bn
        (BK, 1)                   (1, BN)
        └───────────────────────► 广播成 (BK, BN)
```

排错时有个很顺手的习惯：先核对广播后的二维形状，再核对每个索引轴乘的是不是对应的 stride，通常比通读整段 kernel 更快定位问题。需要提醒的是，基于 stride 的寻址保证了普通转置和正步长切片在语义上正确，但不同内存布局的访存效率依然有别——实际性能还取决于相邻线程能否触发**合并访存**（coalesced access，把相邻地址请求合并为更少的显存事务）以及编译器生成的片上布局。

## 三个不能整除的维度，为什么需要不同边界处理

真实场景中的矩阵尺寸很少恰好是块大小的整数倍。我们选定一组三个维度都不能整除的尺寸贯穿后文：

$$
M=130,\quad N=70,\quad K=65,
\qquad
B_M=64,\quad B_N=32,\quad B_K=32
$$

套用网格公式，$$G_M=\lceil 130/64\rceil=3$$、$$G_N=\lceil 70/32\rceil=3$$，一共启动 9 个 program，每个 program 沿 $$K$$ 维循环 $$\lceil 65/32\rceil=3$$ 轮。看最极端的右下角 program（$$p_m=2, p_n=2$$）：它覆盖的行索引是 `128..191`、列索引是 `64..95`，其中落在矩阵内的有效输出只有 2 行、6 列，共 12 个元素；而在第 3 轮 $$K$$ 循环里，索引是 `64..95`，只有 `k = 64` 这一列/行是合法的。

面对这种边缘尾块，**$$M, N$$ 边界与 $$K$$ 边界承担的角色完全不同**：$$M, N$$ 边界决定哪些输出元素真实存在，$$K$$ 边界则决定每一个合法输出的求和公式里应当包含哪些项。采用显式掩码（mask）时，需要同时守住三条规则：

- **读 $$A$$**：同时检查 `rm < M` 与 `rk < K`，越界位置填零（`other=0.0`）。
- **读 $$B$$**：同时检查 `rk < K` 与 `rn < N`，越界位置填零（`other=0.0`）。
- **写 $$C$$**：检查 `rm < M` 与 `rn < N`，只写回合法输出位置。

![Triton 分块 GEMM 输出网格、K 维滑动累加与尾块三轴 Mask 示意图](/assets/images/diagrams/triton-gemm-tiling-masking.svg){: width="960" height="540" loading="lazy" decoding="async"}

> **图注**：以文中 $$M=130, N=70, K=65$$ 与分块 $$B_M=64, B_N=32, B_K=32$$ 为例，展示 $$3\times 3$$ 输出网格中右下角尾块 program（$$p_m=2, p_n=2$$）的执行机制：它沿 $$K$$ 维循环 3 轮加载 $$A_q, B_q$$ 并累加进片上 FP32 累加器 `acc`，读取越界位置通过 `tl.load` 显式 mask 在片上寄存器补零（`other=0.0`），最终 `tl.store` 仅写回左上角 $$2\times 6=12$$ 个合法输出元素。

有两点很容易踩坑：

1. **只保护写回不够，且不能用 `tl.where` 替代加载掩码**。如果不在 `tl.load` 上加 mask，越界读本身就可能触发非法显存访问，或者把脏数据（如 `NaN`）带进合法输出的 $$K$$ 维累加里。也不能把加载写成 `tl.where(mask, tl.load(ptr), 0)` 指望短路求值——Triton v3.1.0 的 [`where` 接口](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/language/core.py)明确会对两个分支都求值，越界访存依然会发生。安全保护必须交给 `tl.load` 自身的 `mask` 参数。
2. **零填充发生在片上寄存器里，而非事先拷贝扩容**。用 `mask` 和 `other=0.0` 填零只是在块内生成逻辑零值，无需在启动 kernel 前把原始输入拷贝进尺寸对齐的大张量里，从而省去了额外的显存分配、拷贝带宽和峰值内存占用，输出张量也保持真实形状 $$(M, N)$$。

为什么 $$K$$ 维越界必须填零、绝对不能用取模绕回？看一个极简内积手算例：

$$
[1,2,3]\cdot[4,5,6]=32
$$

假设按块宽 2 拆分（仅作数学示意，实际硬件 `tl.dot` 对最小块宽有约束），第一块算 `[1, 2] · [4, 5] = 14`，第二块用零填充后是 `[3, 0] · [6, 0] = 18`，合起来正好是 32。如果误把越界索引 `[2, 3]` 对 $$K=3$$ 取模绕回成 `[2, 0]`，第二块就会变成 `[3, 1] · [6, 4] = 22`，凭空多加了一个 $$1\times 4$$，总和错变成 36。

读过 [Triton v3.1.0 官方矩阵乘教程](https://github.com/triton-lang/triton/blob/v3.1.0/python/tutorials/03-matrix-multiplication.py)的读者可能会注意到，官方代码对 $$M, N$$ 维采用了取模技巧：让越界行/列索引绕回合法范围重复读取数据，只要最后写回 $$C$$ 时用 mask 丢弃无效输出，就不会污染其他合法元素。但这个手法**绝不能照搬到 $$K$$ 维**，因为 $$K$$ 维的每一项都会被加进合法输出的累加器里。本文选择对三个维度全部做显式 mask，虽然多了一次边界判断，却把全部正确性条件直接摊在台面上，阅读和排错都更直观。

## 把地址与边界装进一个短 kernel

在编写循环之前，还有两个容易被忽略的地址契约细节：

- **指针推进方式二选一**：本文让 `rk` 从 `0..BK-1` 起步，每轮循环末尾执行 `rk += BK`，并在每轮开头从基址重新拼出指针。另一种常见写法是循环前算好首块指针，每轮只给指针累加 `BK * stride`。两种写法等价，但千万不要既递增 `rk` 又推进同一指针，否则 $$K$$ 偏移会被算两遍。
- **在乘法前提升到 64 位索引**：`tl.arange` 默认生成有符号 32 位整数（`int32`）。哪怕矩阵单个维度不算离谱，“行号 × stride”也可能轻易突破 $$2^{31}-1$$ 的上限。例如 `65536 * 65536` 的真实元素偏移是 $$2^{32}$$，在 `int32` 下会直接回绕成 `0`；一旦溢出已经发生，事后再转成 `int64` 也救不回来，而且行列边界 `mask` 根本察觉不到这个算错的地址。因此必须在做步长乘法之前，就把 program 编号和索引提升为 `tl.int64`（当然，这仍以输入视图合法、64 位偏移可表示且网格在设备限制内为前提）。

下面是完整的教学版 Triton GEMM 实现与封装函数：

```python
import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(
    A, B, C,
    M, N, K,
    SAM, SAK, SBK, SBN,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    grid_n = tl.cdiv(N, BN)
    pid_m = pid // grid_n
    pid_n = pid % grid_n

    rm = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    rn = pid_n * BN + tl.arange(0, BN).to(tl.int64)
    rk = tl.arange(0, BK).to(tl.int64)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    for _ in range(tl.cdiv(K, BK)):
        a_ptrs = A + rm[:, None] * SAM + rk[None, :] * SAK
        b_ptrs = B + rk[:, None] * SBK + rn[None, :] * SBN
        a = tl.load(
            a_ptrs,
            mask=(rm[:, None] < M) & (rk[None, :] < K),
            other=0.0,
        )
        b = tl.load(
            b_ptrs,
            mask=(rk[:, None] < K) & (rn[None, :] < N),
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
        rk += BK

    out = acc.to(tl.float16)
    c_ptrs = C + rm[:, None] * N + rn[None, :]
    tl.store(c_ptrs, out, mask=(rm[:, None] < M) & (rn[None, :] < N))


def gemm(a, b):
    if a.ndim != 2 or b.ndim != 2:
        raise ValueError("expected two matrices")
    if not a.is_cuda or not b.is_cuda or a.device != b.device:
        raise ValueError("inputs must share one CUDA device")
    if a.dtype != torch.float16 or b.dtype != torch.float16:
        raise TypeError("this example only accepts FP16 inputs")
    m, k = a.shape
    kb, n = b.shape
    if k != kb or min(m, n, k) <= 0:
        raise ValueError("incompatible or empty shape")
    if min(a.stride() + b.stride()) <= 0:
        raise ValueError("this example requires positive strides")

    # 调用方保证输入为合法的非重叠 view；输出不与输入共享 storage。
    c = torch.empty((m, n), device=a.device, dtype=torch.float16)
    grid = (triton.cdiv(m, 64) * triton.cdiv(n, 32),)
    with torch.cuda.device(a.device):
        _gemm[grid](
            a, b, c, m, n, k,
            a.stride(0), a.stride(1), b.stride(0), b.stride(1),
            BM=64, BN=32, BK=32, num_warps=4, num_stages=3,
        )
    return c
```

读这段代码时，可以重点留意四个工程设计细节：

1. **为什么只有 `BM, BN, BK` 标成 `tl.constexpr`**：块大小必须在编译期静态确定，编译器才能分配片上块形状并映射到硬件指令；而矩阵尺寸 `M, N, K` 与步长 `SAM..SBN` 作为运行时参数传入，可以避免每次输入 shape 变化都触发昂贵的 JIT 重新编译。因为 `rm, rn, rk` 已经先转为 `tl.int64`，后续与步长及 `N` 相乘时会自动按 64 位整数计算。
2. **`tl.dot(a, b, acc)` 的原地累加语义**：第三个参数把本轮分块乘积直接融合累加进已有的 FP32 `acc` 张量中。根据 [v3.1.0 的 `dot` 语义实现](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/language/semantic.py)，块维度与数据类型必须满足硬件与编译器的合法性要求（例如最小维度下限），不能把手算例里的任意极小尺寸直接填作 tile。
3. **三个明确的精度边界**：加载进来的 `a, b` 是 FP16，块内累加器 `acc` 是 FP32，写回前 `out` 再转回 FP16。FP32 累加能显著减轻长 $$K$$ 维累加中的精度损失，但既不能恢复输入转成 FP16 时已经丢失的低位，也避免不了最终转回 FP16 时的舍入或上溢。如果需要 FP32 输出，必须同步修改外层的输出张量分配和 kernel 末尾的转换语句。
4. **独立输出缓冲区的安全边界**：封装函数每次分配新的输出张量 `c`，避免与输入 `a, b` 共享底层存储（否则先算完的 program 写回 `C` 时，可能覆盖其他 program 还没来得及读取的输入数据）。本示例仅覆盖正步长、非空二维 FP16 矩阵的前向计算，不包含自动求导 backward、零步长广播或其他数据类型；选用 `64/32/32` 也是为了与前文 $$130\times 70\times 65$$ 算例逐行呼应，并非所有硬件下的最快配置。

## Tile 变大带来复用，也带来更重的累加器

正确性立住之后，下一步就是理解性能杠杆：为什么扩大输出块 $$(B_M, B_N)$$ 能提高计算效率，又为什么不能无限扩大？

取一个不含边缘尾部的完整 tile，只考察单个 program 在一轮 $$K$$ 迭代中的**逻辑输入访存量**与**乘加运算量**。假设 $$A, B$$ 每个元素占 $$b$$ 字节，一次乘加（multiply-add）按 2 FLOP 计：

$$
Q_{\mathrm{stage}}=b(B_MB_K+B_KB_N),
\qquad
F_{\mathrm{stage}}=2B_MB_NB_K
$$

两式相除，得到这一轮块内的数据复用强度（每读取 1 字节输入所能驱动的浮点运算数）：

$$
I_{\mathrm{stage}}=\frac{F_{\mathrm{stage}}}{Q_{\mathrm{stage}}}
=\frac{2B_MB_N}{b(B_M+B_N)}
$$

这个简洁的式子藏着两条非常关键的直觉：

- **扩大 $$B_M, B_N$$ 提高片上数据复用**：每加载 1 个 $$A$$ 的元素，就能服务当前块里的 $$B_N$$ 列输出；每加载 1 个 $$B$$ 的元素，就能服务 $$B_M$$ 行输出。以 FP16（$$b=2$$）方形块 $$B_M=B_N=T$$ 为例，上式简化为 $$I_{\mathrm{stage}}=T/2$$——$$64\times 64$$ 块对应 32 FLOP/byte，扩大到 $$128\times 128$$ 则翻倍至 64 FLOP/byte。
- **$$B_K$$ 在比值里约掉了**：把 $$B_K$$ 加倍，本轮加载量和乘加量会按相同比例一起增加，并不会改变同一模型下的块内复用比。调整 $$B_K$$ 之所以仍然影响实测速度，靠的是另一套机制——减少循环次数、改变软件流水线深度以及匹配硬件矩阵指令粒度。

复用红利并不是免费的，大 tile 会立刻在两个方向上付出资源代价：

1. **累加器容量按平方膨胀**：FP32 累加器的逻辑数据量是 $$4B_MB_N$$ 字节。$$64\times 64$$ 块占 16 KiB，到了 $$128\times 128$$ 就飙升到 64 KiB。这些数据由块内所有线程协作分摊，具体每线程占多少寄存器、是否会触发**寄存器溢出**（spill，即寄存器放不下而被迫借用慢速本地显存暂存）取决于编译器的生命周期分析与寄存器分配，但逻辑容量翻 4 倍已经清楚表明了资源压力。
2. **网格并行度与驻留数双双受压**：块越大，切出来的总 program 数越少，中小矩阵甚至可能喂不饱整张 GPU；同时单个 program 占用更多寄存器和片上共享内存，也会压缩单颗 SM 上能并发驻留的块数。相反，块太小虽然并行任务多，却会拉低数据复用、放大调度开销。NVIDIA 的[矩阵乘性能指南](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)把 tile 复用效率、SM 并行度与波次尾部效应（wave quantization，最后一批未能填满所有 SM 的余量块）分开剖析，选参时必须综合权衡，而不能只盯着单个 tile 的 FLOP/byte。

最后划清一条建模边界：$$I_{\mathrm{stage}}$$ 刻画的是单个 program 的逻辑输入载荷复用比，不能直接等同于完整 GEMM 在 **HBM**（高带宽主显存）边界上的算术强度——它未计入输出写回，也没有考虑 L2 缓存命中、跨 program 的重复加载和实际内存事务放大。应用 [Roofline 模型]({% post_url 2026-01-03-roofline-gpu-performance-model %})时，必须先明确流量统计穿过哪一级存储边界，再匹配对应的带宽屋顶。

## Mask 保住了正确性，却不保证没有尾部计算成本

显式 mask 解决了非整除尺寸的正确性，但它并不能免费消除边缘块的算力浪费。回到贯穿全文的 $$130\times 70\times 65$$ 例子，真正有效的矩阵乘计算量是：

$$
F_{\mathrm{useful}}=2\times130\times70\times65=1{,}183{,}000\ \mathrm{FLOP}
$$

然而，按照 $$64\times 32\times 32$$ 划分出的 $$3\times 3$$ 个 program 和 3 轮 $$K$$ 循环，即便边缘位置被 mask 填成了零，规则块上的 `tl.dot` 依然要走完整块乘加。按规则 tile 模型统计的总运算量高达：

$$
F_{\mathrm{tile}}
=2\times(3\times64)\times(3\times32)\times(3\times32)
=3{,}538{,}944\ \mathrm{FLOP}
$$

有效工作占比只有约 **33.4%**。这一比例属于算法层的规则块计数（而非硬件指令计数器读数，也不能简单换算成“耗时一定翻三倍”），但它点破了一个关键现实：mask 可以挡住越界访存和多余写回，却不会让 Tensor Core 自动把一块稠密分块矩阵乘压缩成任意不规则形状的稀疏运算。

工程上的启示很直接：

- **按真实形状分布评估配置**：同一套大 tile 配置在恰好整除的大方阵上复用极佳，放到大量贴近边界的中小矩阵上却可能浪费惨重。性能评测必须覆盖生产环境中真实的 $$(M, N, K)$$ 分布，不能只拿几个整齐方阵定胜负。
- **非对称矩阵不必执着方形块**：面对瘦高或矮胖矩阵时，沿不同维度能切出的并行任务数差异很大，输入的内存连续方向也不同。合理选择矩形 tile，优先复用流量更重的一侧、照顾并行度更充裕的方向，并尽量贴合尾块较严重的维度，往往比套用方形块公式更有效。

## 相邻 program 还可能借用同一份缓存数据

前面的复用分析停留在单个 program 内部；把视野放大到整个 GPU 网格，还能挖出第二层缓存红利。

同一输出行块上的不同 program 都会重复读取相同的 $$A$$ 行块，同一输出列块上的不同 program 都会重复读取相同的 $$B$$ 列块。如果按常规行优先顺序一行一行发射 program，当它扫完很宽的一整行 $$C$$ 再折返下一行时，之前加载过的 $$B$$ 列块往往已经被挤出 **L2 缓存**，只能重新回 HBM 拉取。

Triton 官方教程引入的 **grouped program mapping（分组重排 / L2 swizzling）** 正是针对这一问题：它把相邻编号的 program 聚成一块接近方形的局部输出区域，让同一批活跃在 GPU 上的 program 高度共享相同的 $$A$$ 行块与 $$B$$ 列块，从而大幅提升 L2 缓存命中率、减少 HBM 流量。这种重排只改变编号到输出块坐标的映射，不改变数学公式，每个 program 依然独占自己的累加器。

需要注意的是，编号相近只是一种缓存友好的**性能提示**：GPU 硬件并不保证按编号严格顺序执行，不保证相邻 program 落到同一颗 SM，也不保证缓存数据永不被驱逐。因此绝不能依赖编号顺序构造跨 program 的数据先后依赖；同样，评估缓存收益也必须观察整段 kernel 的实际流量与耗时，而非把各 program 的局部逻辑加载量机械相加。

如果遇到 $$M, N$$ 都很小、而 $$K$$ 特别长的极端矩阵，切出来的输出 program 总数甚至填不满所有 SM，这时常规分块并行度就会见底。应对思路是 **split-K**：把同一输出块的 $$K$$ 维拆给多个 program 并行算部分和，最后再合并。与本文在单个 program 内调大 $$B_K$$ 不同，split-K 真正增加了 $$K$$ 维并行度，但也引入了额外的跨块归约（如 workspace 二次归约或原子累加），并且会改变浮点求和顺序。实际采用前，应先确认瓶颈确实出在输出网格并行度不足，再权衡额外归约的代价是否划算。

## 调优对象不是一个神奇的块大小

在 Triton 里调优 GEMM，面对的是一组相互牵制的配置，而非单一的块尺寸：

- **`BM / BN / BK`**：决定张量分块粒度、数据复用比、累加器逻辑规模与边缘浪费比例。
- **`num_warps`**：决定每个 program 内投入多少个 warp（每 32 条线程为一个 warp）协同工作，直接影响指令级并行度与每线程寄存器配额。
- **`num_stages`**：决定软件流水线的预取深度，用于把下一轮 $$K$$ 的显存加载与当前轮的计算重叠起来，但深度越大，片上共享内存占用越高。

这三类参数互相影响，同一个 tile 搭配不同的 `num_warps` 和 `num_stages`，资源占用和访存重叠效果可能截然不同；同时，所有候选值都必须满足目标架构与 `tl.dot` 的合法性约束。

使用 `@triton.autotune` 时，还需要让缓存键（key）与真实输入契约对齐。官方示例常把 `M, N, K` 设为显式 key，Triton v3.1.0 的 [autotuner 实现](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/runtime/autotuner.py)也会自动纳入张量 `dtype`。但要清楚两件事：一是 JIT 特化与 autotune 缓存键是两套独立机制；二是 `M, N, K` 相同并不意味着内存布局相同——前文的转置例子表明，同样 shape 的输入可能沿不同轴连续。如果只按连续输入调出一套最优参数，直接套到大量转置或切片输入上，结果依然正确，吞吐却可能明显回退。稳妥的做法是按真实布局特征分组验证或选择配置。

另外，首次 JIT 编译和 autotune 本身都要消耗可观时间。Autotune 期间会对每个候选配置重复运行 kernel：本文的覆盖写回模式幂等安全，不会把旧结果累加进 `C`；但若是带原子累加（如 split-K）或其他原地副作用的 kernel，则必须借助 `reset_to_zero` 等机制在每次试跑前重置输出缓冲区。汇报性能时，也应将包含编译/调优的冷启动耗时与预热后的稳态耗时明确分开。

## 在开始比较速度之前，先让错误有机会暴露

优化之前先立好验证网，才能放心地改地址和调参数：

- **设计能暴露地址错误的测试用例**：输入必须同时覆盖整除与非整除的 $$M, N, K$$、转置视图、正步长切片、较小的 $$K$$、正负混合数值以及不同量级。切忌只用全 `1` 矩阵测试——错误 stride 或重复加载往往会凑巧读出同样的 `1`，直接放过严重的寻址 Bug。
- **分层对齐数值参考**：可以先拿已经转换成 FP16 的同一批输入，在更高精度（如 FP64/FP32）下完成矩阵乘建立数学参考，再单独观察输出转回 FP16 带来的舍入误差。这样能把输入量化、中间累加与输出转换三种误差源清晰分开；容差则需结合 $$K$$ 的长度、数值尺度和后端精度设定，避免用过于宽松的阈值掩盖边界 Bug。

本文的配套复算脚本可在仓库根目录运行：

```sh
node scripts/reviews/sep13-triton-gemm-examples.mjs
```

该脚本仅依赖 Node.js 标准库，在 CPU 索引与数值模型上验证了三轴 mask、输出唯一写入、转置与填充 stride、32 位偏移回绕反例、FP32 累加舍入以及本文的全部 FLOP 与容量算例。需要说明的是，它并不执行上述 Python/Triton 代码，也不能替代真实 GPU 上的编译、显存安全检查与 Tensor Core 数值验收。

进入基准测试环节时，务必先固定测量口径：

1. **隔离内存分配与预热**：前文示例的 `gemm()` 每次都会新分配 `c`；若要测纯 kernel 耗时，应预先分配好输出缓冲区，并在完成预热、JIT 编译与 autotune 之后再开始计时。
2. **使用正确的异步计时边界**：GPU kernel 启动对 CPU 是异步的，必须借助 CUDA Events 或显式设备同步界定真实起止时间；输入转换、主机到设备传输、冷缓存与编译耗时是否计入，均应明确标注。
3. **用有效工作量公平对比**：吞吐应按真正有用的 $$2MNK$$ 除以时间计算（同时报告实际延迟 latency），不要用补齐后的 $$F_{\mathrm{tile}}$$ 虚抬吞吐。与 cuBLAS 等厂商库对比时，输入布局、输出 dtype、累加精度及融合 epilogue（尾声操作，如 bias 和激活）必须完全对等；如果自定义 kernel 顺带融合了后处理，就该和厂商库完成同等功能的完整端到端链路相比。

写 Triton GEMM 的价值，往往不在于手写一个裸矩阵乘去硬碰高度优化的厂商库，而在于能够围绕业务特有的形状、内存布局和算子融合需求，搭建一条完全可控的数据通路。把这条通路拆明白，靠的就是三块基石：每个 program 独占哪些输出、每个广播指针指向什么地址、每个边缘尾块贡献哪些项。把它们钉牢以后，tile 尺寸、缓存重排与软件流水线的每一次调优，就都有了清晰可解释的抓手。

## 参考资料

- [Triton: An Intermediate Language and Compiler for Tiled Neural Network Computations（MAPL 2019 论文页）](https://research.ibm.com/publications/triton-an-intermediate-language-and-compiler-for-tiled-neural-network-computations) / [原论文 PDF](https://www.eecs.harvard.edu/~htk/publication/2019-mapl-tillet-kung-cox.pdf)
- [Triton 官方 Programming Guide: Introduction](https://triton-lang.org/main/programming-guide/chapter-1/introduction.html)
- [Triton v3.1.0 官方矩阵乘教程 `03-matrix-multiplication.py`](https://github.com/triton-lang/triton/blob/v3.1.0/python/tutorials/03-matrix-multiplication.py)
- [Triton v3.1.0 `triton/language/core.py`](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/language/core.py)
- [Triton v3.1.0 `triton/language/semantic.py`](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/language/semantic.py)
- [Triton v3.1.0 `triton/runtime/autotuner.py`](https://github.com/triton-lang/triton/blob/v3.1.0/python/triton/runtime/autotuner.py)
- [NVIDIA Deep Learning Performance Guide: Matrix Multiplication Background](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html)
