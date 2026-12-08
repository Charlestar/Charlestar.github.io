---
layout: post
title: "Mamba-2 与 SSD：循环状态怎样变成分块矩阵乘"
subtitle: "从一次状态更新展开因果矩阵，再推导块内计算、边界状态与固定大小推理缓存"
date: 2026-10-21
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: attention-long-context
series_order: 55
technology_year: 2024
mathjax: true
tags: [注意力机制, 机器学习, GPU优化]
---

自回归 Attention 把每个历史 token 的 Key 和 Value 原封不动地留在 KV Cache 里，新 token 到来时再回头逐一查询。状态空间模型（SSM，State Space Model）走的是另一条路线：它不保留逐 token 的历史明细，而是把过去持续压缩进一个固定大小的状态矩阵里。这样做立刻换来了恒定大小的推理缓存和低廉的单步解码，却抛出一个训练难题——如果必须按时间步串行递推，长序列训练该如何吃满 GPU 擅长的稠密矩阵乘（Tensor Core）？

Mamba-2 的核心算法 **SSD（Structured State Space Duality，结构化状态空间对偶）**架起了连接两个世界的桥梁：同一个核心算子既能写成固定状态的逐 token 递推，又能展开成带特定衰减掩码的因果矩阵乘；进一步沿序列分块后，绝大部分计算都可以重新组织成块内批量矩阵乘，只需在块边界之间传递压缩后的状态。

这一方法出自 2024 年 5 月 31 日发布的[原始论文](https://arxiv.org/abs/2405.21060)。下文围绕其核心数学推导展开，源码对照固定在官方 v2.2.2 对应的提交 [`8ffd905c`](https://github.com/state-spaces/mamba/tree/8ffd905c91d207f5c0cc84fc2a2fb748655094f0)。文中的 Python 算例在 CPU 上用精确有理数验证三种形式的代数等价性（不涉及 GPU kernel 基准测试或语言模型训练）。

## 先定义一个 Head 的状态更新

为了直击核心，先剥离 batch、多头与外围投影，只聚焦单个 head。可以先把状态矩阵 $$H_t \in \mathbb{R}^{N \times P}$$ 想象成一本固定尺寸的“压缩笔记本”——里面有 $$N$$ 个记忆槽（对应模型配置里的状态维 `d_state`），每个槽存放一个 $$P$$ 维特征向量（对应单头通道维 `headdim`）。

在第 $$t$$ 个时间步，给定输入向量 $$x_t \in \mathbb{R}^P$$、写入权重 $$b_t \in \mathbb{R}^N$$、读取权重 $$c_t \in \mathbb{R}^N$$ 以及标量衰减因子 $$a_t$$，核心更新只做三件事——**均匀遗忘旧记忆、外积写入当前输入、加权读出当前输出**：

$$
H_t=a_tH_{t-1}+b_tx_t^\top,
\qquad
y_t=H_t^\top c_t\in\mathbb{R}^{P}.
$$

留意这里的两个结构细节：

- **同一 head 共享标量衰减 $$a_t$$**：它对本 head 全部 $$N \times P$$ 个状态分量乘以同一个数（等价于转移矩阵为 $$a_t I$$）。相比一般 SSM 的稠密转移矩阵，或 Mamba-1 选择性 SSM 的一般对角矩阵，SSD 刻意收紧成标量乘单位阵——正是这一关键简化，后面才能把衰减系数从 $$c_t^\top b_s$$ 中干净地提出来，组织成高效矩阵乘。
- **衰减只作用于历史状态**：当前步的新写入项 $$b_t x_t^\top$$ 并不额外乘以 $$a_t$$。

用一个极简数值示例手算两步：取 $$N=P=1$$、初态 $$H_{-1}=0$$，两步系数为 $$a=(0.5, 0.25)$$、$$b=(2, 1)$$、$$c=(1, 3)$$、$$x=(4, 2)$$。

- $$t = 0$$：$$H_0 = 0.5 \times 0 + 2 \times 4 = 8$$，输出 $$y_0 = 8 \times 1 = 8$$；
- $$t = 1$$：$$H_1 = 0.25 \times 8 + 1 \times 2 = 4$$，输出 $$y_1 = 4 \times 3 = 12$$。在 $$y_1$$ 的 12 里面，来自第 0 步输入的残留贡献是 $$3 \times (0.25 \times 2 \times 4) = 6$$，当前第 1 步的新输入贡献了另一个 $$3 \times (1 \times 2) = 6$$。

顺便理清一个概念边界：在实际 Mamba-2 网络中，$$a_t, b_t, c_t$$ 本身都是随当前 token 动态投影生成的（这就是“选择性”的来源）。因此，只有当我们把 $$a_t, b_t, c_t$$ 固定为已知系数时，核心算子才是从 $$x$$ 到 $$y$$ 的线性映射（若初始状态 $$H_{-1}$$ 非零，则是带常数偏置的仿射映射）；整层 Mamba-2 网络依然是强非线性模型。

## 把递推展开成因果矩阵

现在把上面的逐 token 递推完全展开，看看它怎样变成一次矩阵乘法。先设初态 $$H_{-1}=0$$，把 $$H_{t-1}$$ 反复向前代入：第 $$s$$ 步写入的 $$b_s x_s^\top$$，在到达时刻 $$t$$ 之前，会依次经历它**之后**每一步的衰减 $$a_{s+1}, a_{s+2}, \ldots, a_t$$：

$$
H_t=\sum_{s=0}^{t}\left(\prod_{j=s+1}^{t}a_j\right)b_sx_s^\top.
$$

（按惯例空乘积等于 1，因此当前步 $$s=t$$ 的衰减系数恰好为 1。）再代入读取公式 $$y_t = H_t^\top c_t$$：

$$
y_t=\sum_{s=0}^{t}
\underbrace{\left(c_t^\top b_s\right)
\left(\prod_{j=s+1}^{t}a_j\right)}_{M_{t,s}}
x_s.
$$

把长度为 $$T$$ 的整条序列里各时刻的行向量 $$x_t^\top, y_t^\top$$ 堆叠成矩阵 $$X, Y \in \mathbb{R}^{T \times P}$$，整段递推就等价于一次矩阵乘：

$$
Y=MX,
\qquad
M_{t,s}=\begin{cases}
(c_t^\top b_s)\displaystyle\prod_{j=s+1}^{t}a_j,&s\le t,\\
0,&s>t.
\end{cases}
$$

矩阵 $$M \in \mathbb{R}^{T \times T}$$ 严格遵守因果结构（仅下三角 $$s \le t$$ 非零），且乘积下标从 $$s+1$$ 起算，确保第 $$s$$ 步写入不会在同一步被提前衰减。

当初始状态 $$H_{-1}$$ 不为零时，历史初态在时刻 $$t$$ 经过了全部 $$t+1$$ 次衰减，只需额外叠加一项初态读出：

$$
y_t^{\mathrm{initial}}=
\left(\prod_{j=0}^{t}a_j\right)H_{-1}^\top c_t.
$$

这项在接下来的分块算法里至关重要——除了整条序列的第一个块外，后面每一块拿到的都是上一块传来的非零边界状态。如果直接把各块当成零初态单独算完再拼接，就会丢掉所有跨块历史记忆。

## 与 Attention 的联系不经过 Softmax

把每一步的 $$b_t^\top, c_t^\top$$ 也堆叠成 $$B, C \in \mathbb{R}^{T \times N}$$，并定义纯衰减的下三角掩码矩阵 $$L \in \mathbb{R}^{T \times T}$$：

$$
L_{t,s}=\begin{cases}
\displaystyle\prod_{j=s+1}^{t}a_j,&s\le t,\\
0,&s>t.
\end{cases}
\qquad
M=L\odot(CB^\top).
$$

其中 $$\odot$$ 表示逐元素乘积（Hadamard product）。如果把 $$C$$ 对照成 Query、$$B$$ 对照成 Key、$$X$$ 对照成 Value，$$Y = (L \odot CB^\top) X$$ 的形式就像一个带有衰减掩码的注意力算子；当所有 $$a_t = 1$$ 时，它直接退化为因果、未归一化的线性注意力（linear attention）。

不过，两者的边界必须划清：**这里没有 softmax**。混合权重 $$c_t^\top b_s$$ 允许取负值，每行权重之和也不要求归一化为 1，不同历史 token 的贡献在累加时可以相互抵消。因此，[论文第 4–5 节](https://arxiv.org/html/2405.21060v1#S4) 建立的 SSD 对偶，连接的是特定标量衰减 SSM 与**未归一化结构化线性注意力**两种等价计算形式，而非把已训练好的 softmax Transformer 免训练替换成递推模型。最终的记忆与检索能力仍由整网架构、状态维 $$N$$ 和训练共同决定。

## 低秩的是跨时间分割的部分

看到 $$C, B \in \mathbb{R}^{T \times N}$$，很容易产生一个直觉误判：如果状态维 $$N$$ 很小，整个 $$T \times T$$ 矩阵 $$M$$ 也是低秩的吗？答案是否定的。取最极端的 $$N=1$$、所有 $$b_t = c_t = 1$$、$$a_t = 0.5$$，此时 $$M$$ 是对角线全为 1 的下三角矩阵，行列式恒等于 1，无论序列长度 $$T$$ 多大，整个 $$M$$ 都保持满秩 $$T$$。

真正具备低秩结构的，是**任意一个时间切分点 $$k$$ 对应的“过去影响未来”子块**（即下三角矩阵中位于切分点左下角的矩形区域）：

```text
           过去 s <= k   |  未来 s > k
         +---------------+---------------+
过去     |  块内下三角   |       0       |
t <= k   |  （可满秩）   |               |
---------+---------------+---------------+
未来     | 跨时间子块    |  块内下三角   |
t > k    | （秩 <= N）   |  （可满秩）   |
         +---------------+---------------+
```

验证极其直接：对任意过去时刻 $$s \le k$$ 和未来时刻 $$t > k$$，把连乘在切分点 $$k$$ 处劈成两半：

$$
M_{t,s}=
\left[
\left(\prod_{j=k+1}^{t}a_j\right)c_t
\right]^\top
\left[
\left(\prod_{j=s+1}^{k}a_j\right)b_s
\right].
$$

左边括号只依赖未来时刻 $$t$$，右边括号只依赖过去时刻 $$s$$，两者内积的中间维度恰好是 $$N$$，因此这块跨时间子矩阵的秩至多为 $$N$$。如果只看纯衰减掩码 $$L$$（相当于 $$N=1, b_s=c_t=1$$），所有跨分割的左下子块秩都不超过 1——这正是数学上 **1-semiseparable（1-半可分）矩阵** 的核心定义。

这一低秩分解也从代数上解释了固定状态的本质：全部过去 token（$$s \le k$$）对未来输出（$$t > k$$）的影响，都能无损地通过一个 $$N \times P$$ 维的边界状态通道传递，不必携带逐 token 的 $$x_s, b_s$$ 明细。当然，状态大小固定意味着它在把所有历史压缩进 $$N \times P$$ 的通道中，并非保存全部原始历史的无损档案。

## 把一段序列拆成块内作用和初态作用

有了跨时间低秩性质，我们就能把长为 $$T$$ 的序列切分成若干长度为 $$Q$$ 的小块（chunk），避免构造 $$T \times T$$ 大矩阵。任取一个半开区间 chunk $$[l, r)$$，设进入本块之前的边界状态为 $$H_{l-1}$$，定义块内从块首 $$l$$ 到当前位置 $$t$$ 的累计衰减：

$$
d_t=\prod_{j=l}^{t}a_j
$$

（注意在块首 $$t=l$$ 处 $$d_l = a_l$$，说明传入的旧状态在块内第一步就先受一次衰减）。借助展开式，本块内每个时刻 $$t \in [l, r)$$ 的输出可以干净地拆成两项之和：

$$
y_t=
\underbrace{\sum_{s=l}^{t}
(c_t^\top b_s)\left(\prod_{j=s+1}^{t}a_j\right)x_s}_{y_t^{\mathrm{local}}}
\; + \;
\underbrace{d_tH_{l-1}^\top c_t}_{y_t^{\mathrm{carry}}}.
$$

- **块内局部输出 $$y_t^{\mathrm{local}}$$**：假定本块从零初态启动，只涉及块内至多 $$Q$$ 个 token，可以直接用小尺寸下三角矩阵乘高速算出；
- **跨块初态贡献 $$y_t^{\mathrm{carry}}$$**：只依赖传入的边界状态 $$H_{l-1}$$，乘上读取向量 $$c_t$$ 与块首累计衰减 $$d_t$$ 即可。

同理，本块结束时的出口状态 $$H_{r-1}$$ 也可以拆成“旧状态经过整块衰减”与“本块在零初态下独立汇总的新状态 $$S_{[l,r)}$$”之和：

$$
S_{[l,r)}=\sum_{s=l}^{r-1}
\left(\prod_{j=s+1}^{r-1}a_j\right)b_sx_s^\top,
\qquad
\alpha_{[l,r)}=\prod_{j=l}^{r-1}a_j,
$$

$$
H_{r-1}=\alpha_{[l,r)}H_{l-1}+S_{[l,r)}.
$$

这一分解彻底解放了块间并行度：每一块只需先独立算出自己的 $$y^{\mathrm{local}}$$、标量总衰减 $$\alpha$$ 以及零初态末状态 $$S$$；等所有块的边界初态 $$H_{l-1}$$ 算清后，再并行把 $$y^{\mathrm{carry}}$$ 补加回各块输出即可。

## 块边界递推为什么适合 Scan

每个块对边界状态的作用都是一个仿射变换 $$F(H) = \alpha H + S$$。把相邻两块串起来，复合规则为：

$$
(\alpha_2,S_2)\circ(\alpha_1,S_1)
=\left(\alpha_2\alpha_1,\ \alpha_2S_1+S_2\right).
$$

容易验证，这种复合满足**结合律**（因此既可以顺序扫描，也可以用并行 **prefix scan / 前缀扫描** 在对数深度内算完），但不满足交换律（块的先后顺序绝不能调换）。更重要的是，需要跨块传递的序列长度从 $$T$$ 骤降为块数 $$K = \lceil T/Q \rceil$$。

把[作者博客](https://tridao.me/blog/2024/mamba2-part3-algorithm/)总结的完整 SSD 四步算法画成数据流，就能一眼看清它为何契合 GPU 硬件：

```text
序列切分为 K 个长度为 Q 的块：[块 0] | [块 1] | ... | [块 K-1]

  Step 1（块内并行 GEMM）: 各块独立按零初态计算局部输出 y^local    -> O(T Q (N + P))
  Step 2（块内并行 GEMM）: 各块独立汇总零初态末状态 S 与总衰减 α  -> O(T N P)
  Step 3（跨块轻量 Scan）: 仅在 K = ceil(T/Q) 个块边界上传播状态 H -> O(K N P)
  Step 4（块内并行 GEMM）: 各块把真实初态读出 y^carry 叠加到输出   -> O(T N P)
```

只有 Step 3 存在跨块依赖，而占比最大的 Step 1、2、4 全都是规整的批量矩阵乘，可直接交由 Tensor Core 高吞吐执行。

核算一下单 head 的总计算量（$$T \ge 1$$，$$K = \lceil T/Q \rceil$$）：

- 块内矩阵构造与乘输入：$$O(TQ(N+P))$$；
- 状态汇总与初态读出：$$O(TNP)$$；
- 边界顺序扫描：$$O(KNP)$$（在 $$1 \le Q \le T$$ 时简写为 $$O((T/Q)NP)$$；若 $$Q > T$$ 则退化为单个块）。

当 $$Q, N, P$$ 固定时，总工作量严格随序列长度 $$T$$ 呈**线性增长**；典型地取 $$Q = N = P$$ 时，主项为 $$O(TN^2)$$。（这一理论量级仅覆盖 SSD 核心算子，未计入外围投影、卷积、归一化、反向重算及 kernel 调度开销。）

阅读官方代码时还要留意一个常见误区：为了精简演示行数，官方教学脚本 [`ssd_minimal.py`](https://github.com/state-spaces/mamba/blob/8ffd905c91d207f5c0cc84fc2a2fb748655094f0/mamba_ssm/modules/ssd_minimal.py) 在 Step 3 中直接构造了一张 $$K \times K$$ 的块间二维衰减矩阵并用 `einsum`（张量缩并）一次性乘出边界状态。这在长序列下会引入 $$O(K^2)$$ 开销；作者也在文中明确指出，生产级 kernel 会把这一步替换为真正的线性 scan。因此，切勿把理论算法的线性复杂度直接套用到未优化的教学实现上。

## 用三种 CPU 计算核对同一个算子

下面分别用纯 Python 实现**逐 token 递推**、**完整因果矩阵**和**分块状态传递**三种算法，独立核对它们的等价性。实现采用本文约定的 $$N \times P$$ 状态维度方向并显式传入初态（注意官方推理缓存的末尾两维为 `(P, N)`，与此处转置，工程对接时不可直接按内存布局混用）。三种实现仅共用参数校验和向量点积，彼此互不调用。

先实现输入校验与逐 token 递推。为了同时覆盖代数极值与数值边界，校验函数允许 $$a_t \in [0, 1]$$（实际模型经指数映射得到的衰减通常落在开区间 $$(0, 1)$$ 内；特别保留 $$a_t = 0$$ 用于验证算法不会因前缀积除零而崩溃）：

<!-- example: mamba2-ssd-recurrence -->
```python
import math
from numbers import Real


def finite_real(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("expected a finite real number")
    try:
        valid = math.isfinite(value)
    except (OverflowError, ValueError):
        valid = False
    if not valid:
        raise ValueError("expected a finite real number")


def check_core(a, b, c, x, initial):
    if not initial or not initial[0]:
        raise ValueError("state dimensions must be positive")
    n, p, length = len(initial), len(initial[0]), len(a)
    if not (len(b) == len(c) == len(x) == length):
        raise ValueError("sequence lengths differ")
    for matrix, width in [(initial, p), (b, n), (c, n), (x, p)]:
        for row in matrix:
            if len(row) != width:
                raise ValueError("inconsistent shape")
            for value in row:
                finite_real(value)
    for gate in a:
        finite_real(gate)
        if not 0 <= gate <= 1:
            raise ValueError("gate must lie in [0, 1]")
    return length, n, p


def dot(left, right):
    return sum(u * v for u, v in zip(left, right))


def recurrent(a, b, c, x, initial):
    length, n, p = check_core(a, b, c, x, initial)
    state = [row[:] for row in initial]
    outputs = []
    for t in range(length):
        state = [[a[t] * state[i][j] + b[t][i] * x[t][j]
                  for j in range(p)] for i in range(n)]
        outputs.append([sum(c[t][i] * state[i][j] for i in range(n))
                        for j in range(p)])
    return outputs, state
```

第二种方式直接构造完整因果矩阵 $$M$$：针对每一行 $$t$$，从当前时刻倒序回扫递推衰减系数，避免对每对 $$(t, s)$$ 重复连乘，同时从展开式独立算出最终状态：

<!-- example: mamba2-ssd-dense -->
```python
def dense(a, b, c, x, initial):
    length, n, p = check_core(a, b, c, x, initial)
    mixing = []
    for t in range(length):
        row, decay = [0] * length, 1
        for s in range(t, -1, -1):
            row[s] = dot(c[t], b[s]) * decay
            decay *= a[s]
        mixing.append(row)
    outputs, initial_decay = [], 1
    for t in range(length):
        initial_decay *= a[t]
        outputs.append([
            sum(mixing[t][s] * x[s][j] for s in range(length))
            + initial_decay * sum(c[t][i] * initial[i][j] for i in range(n))
            for j in range(p)
        ])
    state = [[0] * p for _ in range(n)]
    decay = 1
    for s in range(length - 1, -1, -1):
        for i in range(n):
            for j in range(p):
                state[i][j] += decay * b[s][i] * x[s][j]
        decay *= a[s]
    state = [[state[i][j] + decay * initial[i][j]
              for j in range(p)] for i in range(n)]
    return outputs, state
```

第三种实现按 chunk 切分，只在块内处理位置对，再通过边界状态串联各块（此处按顺序推进边界以清晰展示依赖，同时原生兼容最后一块不足 $$Q$$ 的尾块情形）：

<!-- example: mamba2-ssd-chunked -->
```python
def chunked(a, b, c, x, initial, chunk_size):
    length, n, p = check_core(a, b, c, x, initial)
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")
    state = [row[:] for row in initial]
    outputs = []
    for left in range(0, length, chunk_size):
        right = min(left + chunk_size, length)
        before = state
        # 1. Outputs within this chunk, assuming zero incoming state.
        local = [[0] * p for _ in range(right - left)]
        for t in range(left, right):
            decay = 1
            for s in range(t, left - 1, -1):
                weight = decay * dot(c[t], b[s])
                for j in range(p):
                    local[t - left][j] += weight * x[s][j]
                decay *= a[s]
        # 2. Zero-initial-state contribution at the chunk's end.
        summary = [[0] * p for _ in range(n)]
        alpha = 1
        for s in range(right - 1, left - 1, -1):
            for i in range(n):
                for j in range(p):
                    summary[i][j] += alpha * b[s][i] * x[s][j]
            alpha *= a[s]
        # 3. Pass the actual boundary state to the next chunk.
        state = [[alpha * before[i][j] + summary[i][j]
                  for j in range(p)] for i in range(n)]
        # 4. Add this chunk's incoming-state contribution to its outputs.
        prefix_decay = 1
        for t in range(left, right):
            prefix_decay *= a[t]
            outputs.append([
                local[t - left][j]
                + prefix_decay * sum(c[t][i] * before[i][j] for i in range(n))
                for j in range(p)
            ])
    return outputs, state
```

把上面三个函数放进同一个 Python 文件，追加下面的测试用例即可运行。使用 Python `Fraction` 精确有理数时，三种算法的输出与最终状态应逐项严格相等；若换成浮点数测试，则需保证中间乘加不溢出，并按浮点 dtype 设定合理容差（重排运算顺序后不必逐 bit 一致）：

<!-- example: mamba2-ssd-example -->
```python
from fractions import Fraction as F

a = [F(1, 2), F(1, 4), F(0), F(1), F(3, 4)]
b = [[F(2), F(-1)], [F(1), F(1)], [F(-1), F(2)],
     [F(2), F(1)], [F(1), F(-2)]]
c = [[F(1), F(0)], [F(2), F(-1)], [F(1), F(1)],
     [F(-1), F(2)], [F(1), F(3)]]
x = [[F(4), F(1)], [F(2), F(-1)], [F(1), F(3)],
     [F(-2), F(1)], [F(0), F(2)]]
initial = [[F(1), F(2)], [F(-1), F(0)]]
reference = recurrent(a, b, c, x, initial)
assert dense(a, b, c, x, initial) == reference
for size in [1, 2, 3, 5, 8]:
    assert chunked(a, b, c, x, initial, size) == reference
```

这个测试集特意打包了非零初态、负的 $$b, c, x$$、零衰减、单位衰减（$$a_t=1$$）以及不能整除的尾块。这里顺带提醒一个经典数值陷阱：如果试图用“前缀累计乘积之比”$$\left(\prod_{j \le t} a_j\right) / \left(\prod_{j \le s} a_j\right)$$ 来计算区间衰减，一旦遇到 $$a_k = 0$$ 就会直接除零，而且在长序列强衰减下，前缀乘积会率先下溢为零并触发 $$0/0$$。上面代码采用局部逆向累乘，彻底绕开了这个问题。

官方 GPU 实现通常转到对数衰减空间（log-space）计算，并在 `segsum` 中专门避免“两个极大前缀和相减”带来的有效位丢失（catastrophic cancellation）。固定版本 [`ssd_minimal.py`](https://github.com/state-spaces/mamba/blob/8ffd905c91d207f5c0cc84fc2a2fb748655094f0/mamba_ssm/modules/ssd_minimal.py) 中同时保留了 `segsum_unstable` 与稳定版 `segsum`，对照阅读就能直观看出数值稳定化设计的用意。

## 把离散核心放回完整 Mamba-2 Block

前面直接从离散系数 $$a, b, c, x$$ 出发，接下来把它们映射回真实 Mamba-2 层的连续参数。对照固定版本 [`mamba2.py`](https://github.com/state-spaces/mamba/blob/8ffd905c91d207f5c0cc84fc2a2fb748655094f0/mamba_ssm/modules/mamba2.py) 的单步 `step` 路径：每个 head 维护可学习的负连续衰减参数 $$A_{\mathrm{cont},h} = -\exp(A_{\log,h}) < 0$$，以及由输入经 `softplus`（$$\ln(1+e^u)$$）生成的正时间步长 $$\Delta_{t,h} > 0$$，离散化更新为：

$$
a_{t,h}=\exp(\Delta_{t,h}A_{\mathrm{cont},h}),
\qquad
H_{t,h}=a_{t,h}H_{t-1,h}
+\Delta_{t,h}B_{t,h}x_{t,h}^\top.
$$

对照前文的核心递推式，可以看到两套常见代码记号的对应关系：

- **本文记号**：把步长吸收进写入向量，即 $$b_t \triangleq \Delta_t B_t$$，衰减系数直接是取过指数的 $$a_t \in (0, 1)$$；
- **官方最小脚本 `ssd_minimal`**：把步长吸收进输入张量，传入 `X = x * dt`、`A = A_cont * dt`（注意此处参数 `A` 是**对数衰减**，尚未取 `exp`），再与原始 `B` 相乘。

两种吸收方式在数学上对写入项 $$\Delta_t B_t x_t^\top$$ 完全等价，工程对接时只需严防重复乘一次 `dt`。

此外，完整的 Mamba-2 block 在核心 SSD 之外还串联了输入投影、局部**因果短卷积（causal convolution）**与 SiLU 激活、$$D \odot x$$ 跳跃连接（skip connection），以及门控（gating）、RMSNorm 与输出投影。在多头配置下，$$B, C$$ 可按组（group）在多个 head 之间共享以节省投影参数——但共享投影仅仅减少了 $$B, C$$ 的份数，每个 head 仍接收各自的输入通道并独立维护一份状态矩阵 $$H$$。

## 固定状态怎样改变推理和恢复

单步解码时，单 head 核心递推的计算量为 $$O(NP)$$，持久 SSM 状态仅含 $$NP$$ 个元素，体积完全不随已生成序列长度 $$T$$ 增长。不过别漏掉层内的因果短卷积缓存：在固定版本源码的 `allocate_inference_cache` 中，推理引擎会为每层分配两块固定尺寸的张量——SSM 状态 `(batch, heads, P, N)` 以及短卷积状态 `(batch, conv_channels, conv_width)`，传入的 `max_seqlen` 并不控制这两块状态的任何维度。

以一个具体配置估算这两类推理状态的体积（设 `batch = 1`、32 层、每层 32 个 head、$$P = 64$$、$$N = 128$$，统一使用 2 字节精度如 FP16/BF16）。其中 **SSM 持久状态**占用：

$$
1\times32\times32\times64\times128\times2
=16\ \mathrm{MiB}.
$$

**短卷积缓存**方面，假设每层采用 1 组共享的 $$B, C$$，卷积通道数为 $$32 \times 64 + 2 \times 128 = 2304$$，卷积宽度为 4，则 32 层合计占用 $$1 \times 32 \times 2304 \times 4 \times 2 = 589824\ \text{字节} = 0.5625\ \mathrm{MiB}$$。两者合计仅 **16.5625 MiB**。（该估算仅计入该配置下的推理持久状态，不含模型权重、临时激活 buffer 与训练期反向状态，也不构成与某个 Transformer 的等质量对比。）

固定状态虽然带来了极具吸引力的恒定显存，却也从根本上改变了推理系统的**状态管理与回滚方式**：

- **无法像 KV Cache 那样“直接截断尾部”回滚**：KV Cache 按 token 独立存放，丢弃最后几个 token 只需把长度指针往回拨；而 SSM 状态与短卷积窗口会把每一步写入融合进固定矩阵，单纯把“当前长度计数”减回去并不能撤销已经写入的历史。
- **前缀复用与推测解码需要显式快照**：若服务支持前缀复用（prefix caching），必须在可复用边界同时保存 **SSM 状态与短卷积状态**；若在推测解码（speculative decoding）中需要回退未接受的草稿 token，也必须恢复对应检查点状态或从最近边界重算。
- **混合架构按层分别记账**：对于 Attention 与 Mamba-2 交替堆叠的混合模型，Attention 层依然保有随序列长度线性增长的 KV Cache，容量规划必须分两类层逐项核算。

## 性能收益来自计算组织，而不只是复杂度符号

回头看，同一个 SSD 核心有三种等价的计算视图：**逐 token 递推**省下了持久状态（适合单步 decode），**完整因果矩阵**暴露了全局并行却付出了 $$O(T^2)$$ 规模，**分块矩阵乘 + 边界 Scan** 则借助跨时间低秩结构，既把复杂度拉回线性，又把绝大部分算力装回了 GPU 最擅长的块级矩阵乘。

真正决定实际硬件上跑多快的，则是围绕这套计算组织的系统调优：chunk size $$Q$$ 过小会放大边界 scan 与 kernel 启动开销，过大则会推高块内二次项工作量与片上中间存储；状态维 $$N$$、头维度 $$P$$、数据类型、batch 大小、序列长度、算子融合程度与对数空间数值实现共同左右最终吞吐。

因此，在验证和压测 Mamba-2 时，建议按层次拆开指标：分别评估核心 SSD kernel、完整 Mamba-2 block、长序列 prefill 与单步 decode。本文的 CPU 精确有理数测试证明的是三种离散公式的数学等价性；把这套算法推向生产时，仍需在固定模型与真实硬件环境下，同步检验目标阶段的端到端延迟、反向梯度一致性与最终任务质量。
