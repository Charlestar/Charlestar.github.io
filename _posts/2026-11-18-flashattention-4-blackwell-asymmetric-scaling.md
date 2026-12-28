---
layout: post
title: "FlashAttention-4：Blackwell 非对称硬件缩放下的算法与流水线协同设计"
subtitle: "当 Tensor Core 翻倍而指数单元与共享内存原地踏步，TMEM、软件 exp2、条件重缩放与 2-CTA 反向如何重新平衡注意力"
date: 2026-11-18
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: attention-long-context
series_order: 75
technology_year: 2026
mathjax: true
tags: [注意力机制, FlashAttention, GPU优化]
---

沿着 [FlashAttention-1]({% post_url 2026-03-10-FlashAttention原理与实现详解 %})、[FlashAttention-2]({% post_url 2026-03-30-flashattention-2-parallelism-work-partitioning %}) 到 [FlashAttention-3]({% post_url 2026-07-02-flashattention-3-hopper-asynchrony-fp8 %}) 的演进脉络，注意力算子优化一直围绕一条清晰主线展开：**消除显存（HBM）瓶颈，再通过细粒度并行与异步流水把 Tensor Core 喂饱**。在 Hopper（H100）上，这套思路把 BF16/FP16 注意力利用率推到了接近 75%。

但到了 NVIDIA Blackwell（B200/GB200），继续沿用 Hopper 的设计直觉却会撞上一堵新墙——**非对称硬件缩放（asymmetric hardware scaling）**：BF16/FP16 Tensor Core 的峰值算力相比 H100 翻了一倍多，可负责计算指数的特殊函数单元（SFU）和共享内存（SMEM）的读取带宽却几乎原地踏步。矩阵乘越快，夹在矩阵乘之间的 softmax、重缩放和片上数据搬运就越显得笨重。

2026 年 3 月 5 日，Tri Dao 团队联合 Colfax、NVIDIA、Meta 等研究者发布了 [FlashAttention-4](https://arxiv.org/abs/2603.05451v1)（`arXiv:2603.05451v1`），系统回应了这一硬件拐点。（注意：本系列后续的 [FP4 Attention]({% post_url 2026-12-01-fp4-attention-precision-dataflow %}) 讨论的是 2026 年 9 月 Robert Hu 基于 FA4 架构独立探索 MXFP4 概率路径的预印本，而本文聚焦官方 FlashAttention-4 的 BF16/FP16 核心架构与算法协同设计。）

本文按“**先算硬件周期账 → 前向如何拆解指数瓶颈 → 反向如何化解共享内存拥堵 → 确定性调度与 CuTe-DSL 落地**”的顺序，把 FlashAttention-4 的每一项取舍讲透。

## 一、Blackwell 的非对称硬件缩放：先看清账本再写 Kernel

在 Hopper H100 上，单颗 GPU 的 BF16 Tensor Core 峰值算力约 1 PFLOP/s；到了 Blackwell B200/GB200，这一数字跃升至约 **2.25 PFLOP/s**。若按 B200 的 148 个 SM（流式多处理器）与约 1.85 GHz 频率折算，每个 SM 每时钟周期的 BF16 矩阵乘吞吐翻倍到了 **8192 次操作**（H100 为 4096 次）。

然而，在相同的功耗与硅片面积约束下，并非所有功能单元都同步翻倍。论文 [§2](https://arxiv.org/html/2603.05451v1) 给出了 B200/GB200 单 SM 的关键资源对比：

| 硬件单元（每 SM 每时钟周期） | Hopper H100 | Blackwell B200 / GB200 | 对注意力算子的直接影响 |
| --- | --- | --- | --- |
| BF16/FP16 Tensor Core（MMA） | 4096 ops | **8192 ops**（2×） | $$QK^T$$ 与 $$PV$$ 矩阵乘周期减半 |
| 指数单元（SFU / `MUFU.EX2`） | 16 ops | **16 ops**（1×） | 前向 softmax 的指数计算与矩阵乘持平甚至反超 |
| 共享内存（SMEM）读带宽 | 128 B | **128 B**（1×） | 反向 5 次 MMA 与梯度回写极易卡死在片上带宽 |

> 论文同时指出，后续的 Blackwell Ultra（B300/GB300）会将指数单元吞吐翻倍至 32 ops/clock/SM；但在大规模部署的 B200/GB200 上，16 ops/clock/SM 的指数吞吐是前向必须正面解决的硬约束。

除了算力与带宽失衡，Blackwell 还引入了两项重塑算子编排的架构特性（由于 Hopper 的 `wgmma` 指令不向前兼容 Blackwell，FlashAttention-3 无法直接在 B200 上运行，内核必须基于新指令集重写）：

1. **Tensor Memory（TMEM）**：每个 SM 新增 **256 KB** 专用片上暂存区（按 32 列、每粒度 16 KB 动态分配），直接连向 Tensor Core。在 Hopper 上，MMA 的累加结果要写回线程私有寄存器（RMEM），很容易引发寄存器压力与溢出；而在 Blackwell 上，完全异步的 MMA 指令（`128×128` 或 `128×256` 分块，规模是 Hopper `64×N` 的两倍）可以直接把累加器异步写入 TMEM，既解放了寄存器，又允许 MMA 与其他指令深度重叠。
2. **2-CTA MMA 模式**：Blackwell 的线程块集群（Thread Block Cluster）支持相邻两个 CTA（Cooperative Thread Array）合体执行一次大矩阵乘（例如 $$M = 256, N = K = 128$$）。两个 CTA 各持有操作数 $$A$$ 的一半与累加器的一半，并且在各自 SMEM 中**只需暂存操作数 $$B$$ 的一半**，再通过硬件集群互联协同完成计算。这一机制在反向传播中发挥了决定性作用。

## 二、前向 Roofline：为什么指数单元成了与 Tensor Core 并肩的瓶颈

为了让问题落到可计算的尺度上，论文 [§3.1.1](https://arxiv.org/html/2603.05451v1) 建立了一个简化的单 SM 周期模型（假设使用 BF16，每元素 2 字节，分块尺寸 $$M, N$$ 与头维度 $$d$$ 均为 128 的倍数）。

前向传播处理一个 $$M \times N$$ 的注意力分块时，核心开销来自三处：

1. **两次矩阵乘（$$QK^T$$ 与 $$PV$$）**：每次矩阵乘包含 $$2MNd$$ 次浮点乘加操作，两次合计 $$4MNd$$ 次，按每周期 8192 次操作折算：

$$
T_{\mathrm{MMA}} = \frac{4MNd}{8192}
$$

2. **共享内存操作数读取**：$$QK^T$$ 是 SMEM × SMEM（SS 模式），每块需要从 SMEM 读取 $$Q$$ 和 $$K$$；而 $$PV$$ 中概率矩阵 $$P$$ 可以直接放在 TMEM 里（TS 模式，TMEM × SMEM），因此 $$PV$$ 只需从 SMEM 读取 $$V$$。在标准 $$128 \times 128$$ 单元下，读取总量是 $$3/4$$ 倍的双操作数流量，按每周期 128 字节（64 个 BF16 元素）折算：

$$
T_{\mathrm{smem}} = \frac{3MNd}{8192}
$$

3. **指数计算**：对 $$M \times N$$ 个注意力分数逐元素求 $$2^x$$（实现中把自然指数 $$\mathrm{e}^{s}$$ 改写为 $$2^{s \log_2 \mathrm{e}}$$），按 `MUFU.EX2` 每周期 16 次操作折算：

$$
T_{\mathrm{exp}} = \frac{MN}{16}
$$

把常见的头维度 $$d = 128$$ 代入上面三个公式，结果立刻令人警醒（前两行对应论文 Table 1；第三行 $$d = 64$$ 非 Table 1 原行，也超出上述“$$d$$ 为 128 倍数”的前提，是本文按 $$PV$$ 矩阵乘取 $$N_{\mathrm{mma}} = 64$$ 扩展推导的对照结果——若直接套用论文 Eq.(2) 中含 $$\lceil d/128 \rceil$$ 的上取整公式，$$T_{\mathrm{smem}}$$ 会得到 512 而非 384 周期）：

| 分块形状 $$(M, N, d)$$ | $$T_{\mathrm{MMA}}$$（周期） | $$T_{\mathrm{smem}}$$（周期） | $$T_{\mathrm{exp}}$$（周期） | 关键观察 |
| --- | --- | --- | --- | --- |
| $$(128, 128, 128)$$ | 1024 | 768 | **1024** | 仅纯指数计算就与两次矩阵乘总耗时完全打平 |
| $$(256, 128, 128)$$ | 2048 | 1536 | **2048** | 放大分块无法改变 $$T_{\mathrm{exp}} / T_{\mathrm{MMA}} = 128 / d$$ 的比值 |
| $$(128, 128, 64)$$（扩展对照） | 512 | 384 | **1024** | $$d = 64$$（按 $$N_{\mathrm{mma}} = 64$$ 推导）时，指数单元耗时直接达到矩阵乘的两倍 |

注意这还只是**纯 `exp2` 指令**的理想下界——还没算上求行最大值、行求和、把 $$P$$ 转换成 BF16、以及 Online Softmax 对累加器 $$O$$ 做重缩放的向量指令。也就是说，哪怕把矩阵乘流水线调度得严丝合缝，只要 softmax 路径原地不动，整条前向流水线就会被 SFU 和辅助算术牢牢拖住。

## 三、前向三大协同优化：流水线重构、软件模拟 exp2 与条件重缩放

面对“矩阵乘不再慢、softmax 路径太挤”的局面，FlashAttention-4 在前向同时动了三把刀。

### 1. 基于 TMEM 的多角色异步流水与 Correction Warpgroup

为了让异步 MMA、TMA 访存和 softmax 计算最大程度重叠，FA4 在一个 CTA 内把线程精细拆分为几个专用 Warpgroup（每组 128 线程）：

- **两个 Softmax Warpgroup（乒乓交替）**：Blackwell 的大 tile 让 128 个线程刚好每人负责完整的一行（例如 $$128$$ 个 query 行）。因为整行数据都在同一条线程自己的寄存器里，**求行最大值与行求和彻底不再需要跨 Warp 的 shuffle 归约**。两个 Softmax Warpgroup 交替处理相邻的 $$Q$$ 分块，隐藏等待延迟。
- **独立的 Correction Warpgroup**：在传统实现里，每次更新行最大值后对输出累加器 $$O$$ 做重缩放，会直接堵在 Softmax Warpgroup 的关键路径上，拖慢下一块 $$P$$ 的产出。FA4 把 $$O$$ 的重缩放拆给专门的 Correction Warpgroup 在后台异步执行，让 Softmax Warpgroup 专心生产 $$P$$ 喂给 Tensor Core。
- **MMA / TMA Warpgroup**：由于 Blackwell 的 MMA 和 TMA 都是单线程发起的异步指令，只需极少线程就能驱动满负荷的数据加载与矩阵乘。

片上 TMEM（256 KB）则像一张精心规划的棋盘，同时托管两份 $$O$$ 累加器、两份交错复用的 $$S/P$$ 缓冲区以及重缩放统计量。为了避免 Softmax Warpgroup 一次性把整块 $$P$$ 留在寄存器里造成 register spill，FA4 还把 $$P$$ 写回 TMEM 的过程分成 **3/4 与 1/4 两段**：先把 3/4 写进 TMEM 腾出寄存器，算完最后 1/4 再一并释放信号让 $$PV$$ 开工。

### 2. 用空闲 FMA 单元“兼职”算指数：Cody–Waite 三次多项式模拟

SFU 每周期只能出 16 个 `exp2`，可同一颗 SM 上还有大量通用 FP32 FMA（融合乘加）单元在矩阵乘执行期间处于闲置状态。FA4 的思路非常务实：**与其干等 SFU，不如用 FMA 软件模拟一部分 `exp2`，让 SFU 和 FMA 两条管道并行消化指数任务**。

软件模拟 `exp2(x)` 采用经典的 **Cody–Waite 范围归约**。任意实数 $$x$$ 都可以拆成整数部分 $$n = \lfloor x \rfloor$$ 与小数部分 $$f = x - n \in [0, 1)$$：

$$
2^x = 2^n \cdot 2^f
$$

这个拆分之所以极其适合 GPU FMA 流水，是因为：

1. **下溢保护**：先把 $$x$$ 钳位到 $$x \ge -127$$（在 softmax 里，极大负差值对应的权重本就趋近于 0）。
2. **无分支取整**：借助 IEEE-754 单精度浮点的尾数对齐特性，通过加上并减去魔数常量 $$2^{23} + 2^{22}$$（结合向下取整或舍入修正），仅用极少标量指令即可得到整数 $$n$$ 和小数 $$f \in [0, 1)$$。
3. **三次 Horner 多项式逼近 $$2^f$$**：在 $$f \in [0, 1)$$ 这么窄的区间内，用 Sollya 工具求得的 minimax 三次多项式就能达到极高逼近精度：

$$
2^f \approx p_0 + f\bigl(p_1 + f(p_2 + f p_3)\bigr)
$$

其中 [Colfax 官方技术博客](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/)（对应论文 [§3.1.3](https://arxiv.org/html/2603.05451v1) 的 Sollya 拟合）给出的 4 位近似系数为 $$p_0 = 1.0$$、$$p_1 \approx 0.6951$$、$$p_2 \approx 0.2276$$、$$p_3 \approx 0.0771$$，只需 **3 条 FMA 指令**即可算完。
4. **拼回整数次幂**：因为 $$2^f \in [1, 2)$$，它的 IEEE-754 指数域恰好是偏置值 127；只需把整数 $$n$$ 左移 23 位直接加到浮点数的二进制整数表示上，就完成了乘以 $$2^n$$ 的缩放。

这里有一个很关键的工程权衡：**FA4 并没有把 100% 的指数都改成软件模拟，而是只分流大约 10%–25% 的元素到 FMA，其余继续走硬件 `MUFU.EX2`**。原因很直接——全量软件模拟会大幅增加指令发射与寄存器占用，反而诱发寄存器溢出；按比例混合才能让 SFU 与 FMA 恰好同时满载而不挤爆寄存器。

读者最关心的问题必然是：**三次多项式的误差会不会影响模型精度？** 论文 Table 2 在 $$[0, 1)$$ 上抽样 400 万个点与 FP64 真值对比后给出了清晰结论：在 FP32 下，三次多项式的最大相对误差为 $$8.77 \times 10^{-5}$$（硬件 `MUFU.EX2` 为 $$1.41 \times 10^{-7}$$）；但前向计算中 $$P$$ 紧接着要转为 **BF16** 送入 $$PV$$ 矩阵乘，而 BF16 只有 7 位尾数（单个 ULP 约 $$7.8 \times 10^{-3}$$），舍入到 BF16 后，多项式近似与硬件指令的最大相对误差分别变为 $$3.90 \times 10^{-3}$$ 与 $$3.89 \times 10^{-3}$$，平均相对误差同为 $$1.41 \times 10^{-3}$$，99% 的输入与硬件指令相差不超过 1 个 BF16 ULP。换句话说，多项式的微小误差完全被 BF16 自身的表示步长淹没了。

### 3. 条件 Softmax 重缩放（Conditional Rescaling）

解决了 `exp2` 之后，前向里另一大块非矩阵开销来自 Online Softmax 的**频繁重缩放**。回忆一下，标准 Online Softmax 处理第 $$j$$ 个 KV 分块时，一旦新块最大值 $$m_j$$ 比旧最大值 $$m_{j-1}$$ 大了一点点（哪怕只大 $$0.01$$），就必须把整个 $$d$$ 维输出累加器 $$O_{j-1}$$ 逐元素乘以缩放因子 $$2^{m_{j-1} - m_j}$$。

FA4 提出了一个极其干净的数学放松：引入一个正阈值 $$\tau$$（论文典型取值为 $$\tau = \log_2(256) = 8.0$$，对应幅度变化 256 倍）。维护一个“当前实际生效的基准最大值” $$m_{\mathrm{ref}}$$：

- 若新块最大值满足 $$m_j - m_{\mathrm{ref}} \le \tau$$，**不更新 $$m_{\mathrm{ref}}$$，直接跳过对 $$O$$ 和 $$\ell$$ 的重缩放**，用旧基准 $$m_{\mathrm{ref}}$$ 计算当前块权重 $$p = 2^{s - m_{\mathrm{ref}}}$$ 并直接累加；
- 只有当 $$m_j - m_{\mathrm{ref}} > \tau$$ 时，才真正把基准推进到 $$m_j$$，并对历史 $$O$$ 和 $$\ell$$ 执行一次乘缩放 $$2^{m_{\mathrm{ref}} - m_j}$$。

为什么跳过重缩放不会算错最终答案？因为在整个循环结束时，每个元素都经历了同一套分母归一化：

$$
O_{\mathrm{final}} = \frac{\sum_j 2^{s_j - m_{\mathrm{ref}}^{\mathrm{final}}} V_j}{\sum_j 2^{s_j - m_{\mathrm{ref}}^{\mathrm{final}}}}
$$

只要分子 $$O$$ 与分母 $$\ell$$ 始终对齐在同一个全局基准 $$m_{\mathrm{ref}}$$ 上，未归一化权重短暂略大于 1（例如处于 $$[1, 256]$$）在精确算术下完全等价，最终相除时公共因子会被精确约掉。

当然，这项技巧也有两条必须守住的边界：

1. **Warp 级一致性**：GPU 以 32 线程（Warp）同步执行指令，如果 Warp 内某一行触发了重缩放而另一行没有，就会导致分支发散；因此 FA4 采用 Warp 级归约判定——只要 Warp 内任意一行差值超过 $$\tau$$，就全 Warp 一起重缩放。
2. **动态范围上限（区分 BF16 与 FP16）**：$$\tau$$ 只是把 $$p$$ 的上界从 $$1$$ 放宽到 $$2^{\tau}$$（$$\tau=8$$ 时最大约 256）。对拥有 8 位指数的 **BF16 / FP32**（上限约 $$3.4 \times 10^{38}$$），$$\tau=8$$ 仍有极大余量，但绝对不能把 $$\tau$$ 设得过大（例如超过 120），否则中间未归一化权重会在归一化之前就溢出为 `Inf`；而若运行在 5 位指数的 **FP16** 路径下（最大有限值仅 $$65504 < 2^{16}$$），将未归一化权重 $$P$$ 转为 FP16 送入 $$PV$$ 矩阵乘时，一旦 $$\tau \ge 16$$ 就会直接上溢，因此 FP16 下的安全上界要紧得多。

下面这段可在本地 CPU 上直接运行的 JavaScript 代码，同时验证了这两项核心数值机制：一方面用 IEEE-754 位操作复现 Cody–Waite 三次 Horner `exp2` 并测量 FP32 与 BF16 舍入误差；另一方面把条件重缩放（$$\tau = 8.0$$）与标准 Online Softmax 及全量精确 Softmax 逐项比对，并演示跳过次数与阈值安全边界。

<!-- example: fa4-forward-numerics -->
```javascript
const f32Buf = new ArrayBuffer(4);
const f32View = new Float32Array(f32Buf);
const i32View = new Int32Array(f32Buf);
const u32View = new Uint32Array(f32Buf);

// 将 FP32 按最近偶数舍入为 BF16（保留高 16 位）
function roundToBf16(x) {
  f32View[0] = Math.fround(x);
  let bits = u32View[0];
  const lsb = (bits >>> 16) & 1;
  bits = (bits + 0x7fff + lsb) >>> 0;
  u32View[0] = bits & 0xffff0000;
  return f32View[0];
}

// FlashAttention-4 §3.1.3：Cody-Waite 范围归约 + Sollya 三次 Horner 多项式模拟 2^x
function polyExp2F32(x) {
  const clamped = Math.max(-127.0, Math.min(127.0, Math.fround(x)));
  const n = Math.floor(clamped);
  const f = Math.fround(clamped - n); // f in [0, 1)
  // p0=1.0, p1=0.6951, p2=0.2276, p3=0.0771（Colfax 博客给出的 4 位近似系数；FP32 最大相对误差约 1.0e-4，BF16 舍入后同为 3.90e-3）
  let poly = Math.fround(0.0771);
  poly = Math.fround(poly * f + 0.2276);
  poly = Math.fround(poly * f + 0.6951);
  poly = Math.fround(poly * f + 1.0);
  // 2^f 位于 [1, 2)，直接在 IEEE-754 指数域加上整数 n 完成乘以 2^n
  f32View[0] = poly;
  i32View[0] = i32View[0] + (n << 23);
  return f32View[0];
}

// 对比标准 Online Softmax 与条件重缩放（底数为 2，tau = 8.0）
function runSoftmaxComparison(scoreBlocks, valueBlocks, tau = 8.0) {
  let stdMax = -Infinity, stdSum = 0, stdOut = 0, stdRescales = 0;
  let condRef = -Infinity, condSum = 0, condOut = 0, condRescales = 0;

  for (let b = 0; b < scoreBlocks.length; b += 1) {
    const scores = scoreBlocks[b];
    const values = valueBlocks[b];
    const blockMax = Math.max(...scores);

    // 1. 标准 Online Softmax：只要最大值增大就重缩放
    const nextStdMax = Math.max(stdMax, blockMax);
    if (stdMax !== -Infinity && nextStdMax > stdMax) {
      const scale = Math.pow(2, stdMax - nextStdMax);
      stdSum *= scale;
      stdOut *= scale;
      stdRescales += 1;
    }
    stdMax = nextStdMax;
    for (let i = 0; i < scores.length; i += 1) {
      const w = Math.pow(2, scores[i] - stdMax);
      stdSum += w;
      stdOut += w * values[i];
    }

    // 2. 条件重缩放：仅当增量超过阈值 tau 时才推进基准并重缩放
    if (condRef === -Infinity) {
      condRef = blockMax;
    } else if (blockMax - condRef > tau) {
      const scale = Math.pow(2, condRef - blockMax);
      condSum *= scale;
      condOut *= scale;
      condRef = blockMax;
      condRescales += 1;
    }
    for (let i = 0; i < scores.length; i += 1) {
      const w = Math.pow(2, scores[i] - condRef);
      condSum += w;
      condOut += w * values[i];
    }
  }

  return {
    stdValue: stdOut / stdSum,
    condValue: condOut / condSum,
    stdRescales,
    condRescales,
  };
}

const demoBlocks = [
  [0.2, 1.0],
  [2.5, 3.1],   // 相对基准 1.0 增幅 2.1 <= 8.0，跳过重缩放
  [5.4, 6.2],   // 相对基准 1.0 增幅 5.2 <= 8.0，继续跳过
  [11.5, 10.8], // 相对基准 1.0 增幅 10.5 > 8.0，触发一次重缩放
];
const demoValues = [
  [1.0, 2.0],
  [3.0, 4.0],
  [5.0, 6.0],
  [7.0, 8.0],
];
const softmaxDemo = runSoftmaxComparison(demoBlocks, demoValues, 8.0);
```

在这组 4 个分块逐步爬升的示例里，标准 Online Softmax 每次进入新块都要对历史累加器做重缩放（共 3 次），而阈值 $$\tau = 8.0$$ 的条件重缩放只在第 4 块跨越阈值时执行了 **1 次**，却在最终归一化输出上与标准路径保持数值等价。同时需注意，示例函数 `polyExp2F32` 采用的是 Colfax 官方博客给出的 4 位近似系数，在 $$[0, 1)$$ 上的 FP32 最大相对误差约 $$1.0 \times 10^{-4}$$（略高于论文 Table 2 完整 FP32 系数的 $$8.77 \times 10^{-5}$$），但舍入到 BF16 后最大相对误差仍同为 $$3.90 \times 10^{-3}$$（不超过 1 个 BF16 ULP）。

## 四、反向传播：为什么瓶颈从指数切换成了共享内存，2-CTA 如何破局

如果说前向的敌人是 `MUFU.EX2`，那么反向传播的敌人就彻底换了人。

FlashAttention 反向为了省去存储 $$O(N^2)$$ 中间矩阵的显存开销，会在片上重算注意力分数 $$S$$ 与概率 $$P$$，因此每个内层分块需要执行 **5 次矩阵乘**（重算 $$S$$、算 $$dP = dO V^T$$、算 $$dV = P^T dO$$、算 $$dK = dS^T Q$$、算 $$dQ = dS K$$）。同样按 `128×128×128` 估算：

$$
T_{\mathrm{MMA}}^{\mathrm{bwd}} = \frac{10MNd}{8192} = 2560 \text{ 周期}
$$

此时，指数计算不再主导总耗时，真正爆表的是**共享内存（SMEM）流量**。论文 [§3.2](https://arxiv.org/html/2603.05451v1) 拆解了反向 SMEM 拥堵的两个根源：

1. **操作数反复进出 SMEM**：5 次矩阵乘一共消费 10 个矩阵操作数。FA4 先做了一步巧思优化——反向重算时直接以**转置布局**计算 $$S^T$$ 与 $$P^T$$，这样算出的 $$P^T$$ 与随后的 $$dS^T$$ 恰好符合 $$dV$$ 与 $$dK$$ 矩阵乘的 A 操作数布局，可以直接留在 TMEM 里消费，免去 2 个操作数的 SMEM 读取。可即便如此，剩下 8 个操作数在 1-CTA 模式下仍要吃掉 **2048 周期**的 SMEM 带宽。
2. **中间梯度写回与 FP32 `dQ` 累加**：算出的 $$dS$$ 要写回 SMEM 供 $$dQ$$ 使用（**256 周期**）；更贵的是 $$dQ$$ 累加器是 FP32（每元素 4 字节，是 BF16 的两倍），从 TMEM 经 SMEM 中转写出再读出执行全局归约要吃掉 **1024 周期**！

把这几笔加在一起，1-CTA 模式下 SMEM 总耗时高达 $$2048 + 256 + 1024 = 3328$$ 周期，比 5 次矩阵乘总耗时（2560 周期）**高出 30%**——Tensor Core 有近四分之一的时间都在等共享内存搬运。

### 2-CTA MMA + DSMEM：一举打穿 SMEM 瓶颈并砍半原子加

Blackwell 的 **2-CTA MMA** 与集群内 **Distributed Shared Memory（DSMEM）** 正好对症下药。FA4 把相邻两个 CTA 绑成一对，合力处理 $$M = 256, N = K = 128$$ 的工作块：

1. **前四次矩阵乘操作数 B 流量减半**：对于 $$S, dP, dV, dK$$ 四次矩阵乘，每个 CTA 各自只在本地 SMEM 暂存一半的操作数 B，直接把 8 个操作数的总 SMEM 周期从 **2048 降到 1536**。
2. **用 DSMEM 交换一半的 `dS`，重构 `dQ` 矩阵乘形状**：在 1-CTA 模式下，每个 CTA 算完本地的 $$dQ$$ 后都要通过全局内存 `atomicAdd` 累加到同一个 $$Q$$ 块上；而在 2-CTA 模式下，两个 CTA 通过高速片上互联 DSMEM 交换彼此一半的 $$dS$$（消耗 **384 周期**），随后每个 CTA 相对 2-CTA 联合块的 $$M = 256$$ 行只需负责其中**一半行数**（$$M/2 = 128$$），但把缩减维度翻倍为 $$2N = 256$$（一次合并两份 KV 分块的归约贡献）！
3. **收益一石二鸟**：
   - 按同等计算量折算，每个 CTA 写出的 FP32 `dQ` 大小直接减半，SMEM 中的 `dQ` 流量从 **1024 周期降到 512 周期**；
   - 两个 CTA 对同一块 `dQ` 的全局内存 `atomicAdd` 次数**直接砍半**，大幅减轻了长序列反向中最伤性能的原子竞争。

把 1-CTA 与 2-CTA 的 SMEM 周期总账放在一起看（对应论文 Table 3，归一化到同等计算量）：

| 反向 SMEM 开销项（周期 / 每 `128³` 等效块） | 1-CTA 模式 | 2-CTA 模式 | 变化原因 |
| --- | --- | --- | --- |
| 矩阵乘操作数读取 | 2048 | **1536** | 2-CTA 模式下每 CTA 仅暂存一半操作数 B |
| `dS` 写入 SMEM | 256 | 256 | 保持不变 |
| 跨 CTA 的 DSMEM 交换 `dS` | 0 | 384 | 新增一次片上集群交换，换取 `dQ` 缩减维翻倍 |
| FP32 `dQ` 写/读 SMEM | 1024 | **512** | 每 CTA 仅负责一半 `dQ` 输出并同步将全局原子加减半 |
| **SMEM 总周期** | **3328** | **2688** | 相对 2560 周期的 MMA，溢出处从 **+30%** 压到 **+5%** |

为了把新增的 384 周期 DSMEM 通信也藏进流水线，FA4 还特意重排了内层循环顺序：**先发起当前块的 $$dP$$ 矩阵乘，再执行上一块的 $$dQ$$ 矩阵乘**，让当前块逐元素计算 $$dS$$ 的时间与上一块 `dQ` MMA 完全重叠，同时复用原本给 $$S$$ 用的 TMEM 区域。

下面这段可执行脚本复算了前向 Table 1 与反向 Table 3 的周期模型，可以直接验证不同头维度与 1-CTA / 2-CTA 模式下的瓶颈切换点。

<!-- example: fa4-roofline-model -->
```javascript
// FlashAttention-4 §3.1.1 (Table 1) 与 §3.2 (Table 3) 的单 SM 简化周期模型
function forwardCycles(M, N, d, expThroughput = 16) {
  const mma = (4 * M * N * d) / 8192;
  const smem = (3 * M * N * d) / 8192;
  const exp = (M * N) / expThroughput;
  const bottleneck = Math.max(mma, smem, exp);
  return {
    mma,
    smem,
    exp,
    bottleneck,
    expToMmaRatio: exp / mma,
  };
}

function backwardSmCycles(mode) {
  const mma = 2560; // 5 次 MMA：(10 * 128^3) / 8192
  if (mode === '1-cta') {
    const breakdown = { operands: 2048, dSWrite: 256, dsmem: 0, dQTraffic: 1024 };
    const smemTotal = breakdown.operands + breakdown.dSWrite + breakdown.dsmem + breakdown.dQTraffic;
    return { mode, mma, ...breakdown, smemTotal, smemOverMmaRatio: smemTotal / mma, dqAtomicFactor: 1.0 };
  }
  if (mode === '2-cta') {
    const breakdown = { operands: 1536, dSWrite: 256, dsmem: 384, dQTraffic: 512 };
    const smemTotal = breakdown.operands + breakdown.dSWrite + breakdown.dsmem + breakdown.dQTraffic;
    return { mode, mma, ...breakdown, smemTotal, smemOverMmaRatio: smemTotal / mma, dqAtomicFactor: 0.5 };
  }
  throw new Error(`Unsupported mode: ${mode}`);
}

const fwdB200D128 = forwardCycles(128, 128, 128, 16);
const fwdB300D128 = forwardCycles(128, 128, 128, 32);
const bwd1Cta = backwardSmCycles('1-cta');
const bwd2Cta = backwardSmCycles('2-cta');
```

从 `fwdB200D128` 与 `fwdB300D128` 的对照也能直观看出论文提到的硬件趋势：在 B200 上 `expToMmaRatio = 1.0`，而在指数单元翻倍的 B300 上这一比值降回 `0.5`，硬件本身会分走一部分软件模拟 `exp2` 的压力；而反向 2-CTA 把 `smemOverMmaRatio` 从 `1.30` 压到 `1.05` 并砍半全局原子加，则是贯穿整代 Blackwell 架构的硬核红利。

## 五、确定性反向、负载调度与 CuTe-DSL 工程落地

除了微架构层面的算子平衡，FlashAttention-4 还在真实训练场景的两个老大难问题上给出了系统方案：

### 1. 因果掩码负载不均与确定性反向的“反直觉”调度

在因果注意力（causal attention）和变长序列打包场景中，不同 query 块对应的有效 KV 长度差异极大（下三角矩阵顶部极短、底部极长）。如果按自然顺序把任务扔给 148 个 SM，最后几波往往只剩少数长块在跑，大部分 SM 空转等收尾。

- **常规前向与非确定性反向（LPT 调度）**：FA4 采用经典的 **LPT（Longest-Processing-Time-First，最长任务优先）** 启发式调度，先把最长的块优先派发出去，最后用短块填平尾波空隙，降低长尾拖延（论文 §3.3）。
- **确定性反向（信号量串行 + SPT 调度）**：在强化学习后训练（RLHF/GRPO）或数值排障场景中，全局 `atomicAdd` 带来的浮点归约顺序随机性会导致训练不可复现。FA4 的确定性模式用信号量强制按固定顺序串行执行 `dQ` 归约（论文 §3.2.4）。但这里出现了一个很有意思的反直觉现象：**如果开启确定性信号量还继续用 LPT 先派发长块，拿到短块的 SM 早早算完后，反而会被前面还没算完的长块堵死在第一个 `dQ` 写信号量上！** 因此，确定性因果反向改用 **SPT（Shortest-Processing-Time-First，最短任务优先）**，确保拿到靠前序号的短块第一时间释放信号量，把确定性模式的额外开销压到很低。

### 2. 用 Python 里的 CuTe-DSL 替代 C++ 模板元编程

FlashAttention-2/3 长期以来用高度复杂的 C++ / CUTLASS 模板元编程实现：每增加一种头维度、掩码类型或精度组合，编译时间动辄数十分钟，研究者想试一个新变体门槛极高。

FlashAttention-4 把整套前向与反向内核完全用嵌入在 Python 中的 **CuTe-DSL**（CUTLASS 的 Python 核函数领域专用语言）重写。论文报告其在不牺牲底层表达能力（依然精确控制 TMEM 分配、异步 MMA 与 2-CTA 集群布局）的前提下，**将编译时间相比传统 C++ 模板缩短了 20–30 倍**。这一工程决策本身也释放了一个清晰信号：高性能 GPU 算子正在从“靠 C++ 模板硬扛”转向“Python 前端描述布局 + 底层编译器生成机器码”。

## 六、实测表现与适用边界

根据论文 [§5](https://arxiv.org/html/2603.05451v1#S5) 在 NVIDIA B200（BF16）上的基准评测报告：

- **绝对算力**：FlashAttention-4 在大序列长度上最高达到 **1613 TFLOP/s**（约占 B200 BF16 理论峰值 2.25 PFLOP/s 的 **71%**）。
- **横向对比**：相比高度优化的厂商库 **cuDNN 9.13** 最高提速 **1.3×**，相比使用 B200 专用指令的 **Triton** 实现最高提速 **2.7×**，同时也大幅领先无法使用 Blackwell 异步原语的 FlashAttention-2。

在把这些结论带入自己的选型或内核设计前，务必牢记以下边界：

1. **论文数据归因与本地算例范围**：上述 1613 TFLOP/s、1.3×/2.7× 提速与 20–30× 编译加速均来自原作者在 B200 上的公开报告。本文的两个可执行脚本运行在 CPU 上，仅用于验证 Cody–Waite 多项式误差、条件重缩放等价性与 Table 1/3 的理论周期公式，不能替代真实 B200 GPU 的寄存器占用、流水线气泡或精度端到端实测。
2. **精度范围区分**：官方 FlashAttention-4 v1 论文的核心评测与算法细节聚焦 **BF16/FP16**；若要进一步启用 Blackwell 的块缩放低精度（如 MXFP8 或 MXFP4），瓶颈会进一步转移到在线量化、scale 布局与反向数值稳定性，具体可接着阅读本系列下一篇 [FP4 Attention]({% post_url 2026-12-01-fp4-attention-precision-dataflow %})。
3. **非对称瓶颈是动态演进的**：随着 B300/GB300 把指数单元翻倍至 32 ops/clock/SM，前向中 FMA 模拟 `exp2` 的边际收益会缩小，但“**每换一代 GPU 都要重新核对 MMA、SFU、SMEM 与片上互联的比例，而不是盲目套用上一代内核结构**”这条方法论，才是 FlashAttention-4 留给 AI Infra 工程师最持久的启发。

## 参考资料

1. Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao. *FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling*. [arXiv:2603.05451v1](https://arxiv.org/abs/2603.05451v1)（2026-03-05，HTML 全文：[arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)）。
2. Dao-AILab. *FlashAttention CuTe-DSL 实现仓库*：[github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)。
3. Colfax Research. *FlashAttention-4 Technical Blog*：[research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/](https://research.colfax-intl.com/flashattention-4-algorithm-and-kernel-pipelining-co-design-for-asymmetric-hardware-scaling/)（2026-03-05）。
