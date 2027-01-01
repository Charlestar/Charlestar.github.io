---
layout: post
title: "Diffusion LLM（dLLM）推理与 Serving 引擎：双向注意力为什么击穿传统 KV Cache"
subtitle: "从 Block Diffusion、DualCache/Affix Cache 到 Sangam 复用 AR 引擎栈与 dLLM-KVQ 误差分析"
date: 2026-12-31
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: serving-scheduling
series_order: 110
technology_year: 2026
tags: [LLM推理, KV Cache, 推理调度]
---

在过去三年里，整套现代 LLM 推理基础设施——从 [KV Cache 基础不变性]({% post_url 2026-01-16-kv-cache-autoregressive-inference-foundations %})、[PagedAttention]({% post_url 2026-02-15-PagedAttention与vLLM内存管理 %})、[RadixAttention 前缀复用]({% post_url 2026-03-24-SGLang与RadixAttention详解 %})，到 [Chunked Prefill]({% post_url 2026-02-05-chunked-prefill-long-prompt-scheduling %})、[Prefill/Decode 分离式推理]({% post_url 2026-01-20-distserve-goodput-prefill-decode-disaggregation %}) 以及 [KIVI KV 量化]({% post_url 2026-07-05-kivi-kv-cache-axes %})——几乎全部建立在同一条底层公理之上：**自回归（Autoregressive, AR）模型的因果注意力掩码保证“过去 Token 的 Key/Value 状态永远不会被未来生成的 Token 改变”**。

然而，随着 2025–2026 年 **Diffusion LLM（dLLM，扩散语言模型）** 走向 7B–100B 规模——开源代表包括从零训练的 [LLaDA](https://arxiv.org/abs/2502.09992)（8B）、由 AR 续训转化的 [Dream](https://arxiv.org/abs/2508.15487)（7B）、块因果架构的 [LLaDA 2.0](https://arxiv.org/abs/2512.15745)（扩展至 100B），商业系统包括 Mercury、Gemini Diffusion 与 DiffusionGemma——这条公理被正面击穿了。dLLM 通过对 `[MASK]` 画布进行多步迭代去噪并**并行揭晓多个 Token**，理论上摆脱了 AR 每步只吐 1 个 Token 的串行瓶颈，也天然支持中缀/后缀填空（Infilling）；但在工程落地时，**全局双向注意力让传统 KV Cache、Prefix Caching、Chunked Prefill 乃至低比特 KV 量化全部同时失效**。

本文围绕 2025–2026 年的五项里程碑系统工作——开启块级近似缓存与置信度并行解码的 [Fast-dLLM](https://arxiv.org/abs/2505.22618)（DualCache）、打通跨请求任意位置复用的 [Affix Cache（ACache）](https://arxiv.org/abs/2608.26140)、消除 HBM 访存墙并实现免外部模型自验证的 [Flash-dLLM](https://arxiv.org/abs/2609.26796)、面向在线 Serving 改造 AR 调度与 PD 分离栈的 [Sangam](https://arxiv.org/abs/2607.04206)，以及揭示复合误差下 KV 量化机理的 [dLLM-KVQ](https://arxiv.org/abs/2610.39853)——系统拆解 dLLM 推理引擎从算子、缓存、调度到量化的全栈重构。

## 一、为什么双向注意力从根上击穿传统 KV Cache：因果不变性 vs 去噪漂移

把 AR 与 Masked Diffusion LLM（MDM）的前向计算写到同一套记号下，差异一目了然。

### 1. AR 因果掩码的精确不变性

在自回归解码中，给定提示词 $$p$$ 与已生成序列 $$x_{1:t}$$，第 $$\ell$$ 层第 $$i$$ 个位置的隐藏状态 $$h_i^{(\ell)}$$ 只依赖 $$1 \le j \le i$$ 的历史 Token。当第 $$t+1$$ 步追加新 Token $$x_{t+1}$$ 时，所有历史位置 $$i \le t$$ 的键值满足**精确不变性（Exact Invariance）**：

$$
K_i^{(\ell,\, t+1)} = K_i^{(\ell,\, t)}, \qquad V_i^{(\ell,\, t+1)} = V_i^{(\ell,\, t)}, \quad \forall\, i \le t
$$

因此，AR 推理的生命周期天然是“**一次 Prefill + 若干次单 Token 轻量 Decode**”：每次 Decode 只需对 1 个新查询向量执行线性投影并与缓存做注意力计算，且多个请求只要共享前缀 $$p$$，即可在显存中零误差复用同一份 KV 物理页。

### 2. 全局双向 dLLM 的去噪漂移与全序列重算陷阱

主流 Masked Diffusion LLM（如 LLaDA-8B、Dream-7B）复用标准 Transformer 架构，但**彻底移除了因果掩码**。给定提示词 $$p$$ 与最大生成画布长度 $$L$$，推理从全掩码响应 $$z^{(T)} = [p;\; \texttt{[MASK]}^L]$$ 出发，沿去噪步 $$t = T \to 0$$ 迭代运行：

$$
\hat{y}_i^{(t)} \sim p_\theta\bigl(\cdot \mid z^{(t)}\bigr),\quad i \in \mathcal{M}_t;\qquad
z_i^{(t-1)} = \begin{cases}
\hat{y}_i^{(t)}, & i \in \mathcal{C}_t \\
\texttt{[MASK]}, & i \in \mathcal{M}_t \setminus \mathcal{C}_t \\
z_i^{(t)}, & i \notin \mathcal{M}_t
\end{cases}
$$

其中 $$\mathcal{M}_t$$ 为当前剩余掩码位置，$$\mathcal{C}_t \subseteq \mathcal{M}_t$$ 为本步提交揭晓的子集。问题在于：**第 1 层是双向全局注意力，只要本步把某个位置 $$j \in \mathcal{C}_t$$ 从 `[MASK]` 改写为具体词元，第 1 层之后全序列每一个位置 $$i$$（包括开头的提示词 $$p$$ 和尾部尚未解码的 `[MASK]`）的隐藏状态都会发生变化！** 到第 2 层及更深层，整条序列的 Key 和 Value 全面漂移：

$$
E_t^{\ell,\mathrm{reuse}} = C_t^{\ell,\mathrm{reuse}} - C_t^{\ell,\mathrm{full}} \neq \mathbf{0}
$$

如果为了追求精确结果不做缓存，那么**每一步去噪都等价于一次长度为 $$N = \lvert p\rvert + L$$ 的完整 AR Prefill**！走完 $$S$$ 步去噪的总注意力计算量高达 $$O(S \cdot N^2)$$，每步都是重度计算密集型操作——这正是原始 LLaDA-8B 在 A100 上生成 512 Token 吞吐跌到仅 **2.6–3.2 tokens/s** 的根本原因。

### 3. 两条模型架构分叉：全局双向 vs 块因果（Block-Causal）

为了兼顾并行解码与 KV 复用，2025–2026 年的 dLLM 生态明确分化为两类注意力拓扑：

| 架构范式 | 代表模型 | 跨块注意力 | 块内注意力 | 已完成前缀 KV 精确性 | 块边界全上下文重算 | AR 式 Chunked Prefill |
| --- | --- | --- | --- | --- | --- | --- |
| **全局双向 dLLM** | LLaDA / LLaDA-1.5 / Dream-7B | 全序列双向 | 双向 | **近似**（有漂移 $$E^{\mathrm{reuse}} \neq 0$$） | **必须**（定期或块边界刷新） | **不可用**（上下文相互依赖） |
| **块因果 dLLM（Block Diffusion）** | Block Diffusion / LLaDA 2.0 / DiffusionGemma | 块间严格因果 | 块内双向 | **精确不变**（已完成块永久稳定） | **免除**（仅块内迭代去噪） | **可用**（前缀可按块切分） |

需要特别提醒的是（这也是 Sangam 专门用 LLaDA 2.0 做对照的原因）：**块因果架构消除了“块边界全序列重算”和“不能 Chunked Prefill”，但并没有消除块级并行解码带来的“重型 Decode（Big Decodes）”与“静态 PD 分离失衡”**——下文第三节会看到这一区分对 Serving 引擎选型的关键意义。

## 二、从单请求到跨请求与 IO 感知：DualCache、Affix Cache 与 Flash-dLLM 的三级跃迁

对于已经部署或训练完成的全局双向 dLLM，2025–2026 年的推理加速研究沿着**单请求块级复用 → 跨请求任意缀复用 → 算子级 HBM IO 融合与免模型自验证**三级阶梯逐层突破。

### 1. Fast-dLLM：DualCache 复杂度折中与置信度并行解码定理

[Fast-dLLM](https://arxiv.org/abs/2505.22618)（Wu 等，2025 年 5 月/7 月）通过可视化 LLaDA 与 Dream 相邻去噪步的 KV 余弦相似度，发现了一个关键经验规律：**在半自回归的块级解码窗口内，前缀（Prompt 与已完成块）以及尚未开始解码的纯 `[MASK]` 后缀的 KV 激活在相邻步骤间高度稳定**。

由此，Fast-dLLM 将长度 $$L$$ 的响应划分为 $$K = L / B$$ 个大小为 $$B$$（默认 $$B=32$$）的块。每个块开始于边界步 $$\tau_b$$ 时执行一次全序列前向刷新 KV；在该块内部的 $$S_b$$ 步去噪中：

- **Prefix Cache**：冻结前缀 KV，仅重算“当前活跃块 + 后缀”；
- **DualCache**：同时冻结前缀与纯 `[MASK]` 后缀 KV，**每步仅对当前活跃块的 $$B$$ 个 Token 做 QKV 投影与查询**，与长度为 $$N = \lvert p\rvert + L$$ 的缓存做注意力计算！

设总去噪步数为 $$S = K \cdot S_b$$，三种计算模式的注意力复杂度立刻拉开一个量级（以总序列长度 $$N$$ 与单步活跃块 $$B$$ 计）：

- **无缓存全重算**：$$O(S \cdot N^2)$$；
- **全局双向 DualCache（含 $$K$$ 次块边界刷新）**：$$O(K \cdot N^2 + S \cdot B \cdot N)$$；
- **块因果 Block Diffusion（如 LLaDA 2.0，仅初始 Prompt 算一次）**：$$O(\lvert p\rvert^2 + S \cdot B \cdot N)$$。

仅仅复用 KV 还不够——如果每步仍然只揭晓 1 个 Token，dLLM 还是跑不过 AR。但一口气并行揭晓多个 Token 会撞上“**条件独立性诅咒（Curse of Parallel Decoding）**”：模型并行采样自边缘分布乘积 $$q(\mathbf{X}\mid E) = \prod_{j=1}^n p_j(X_{i_j}\mid E)$$，而真实联合分布 $$p(\mathbf{X}\mid E)$$ 含有词间强依赖（例如补全两词扑克牌型时，边缘采样可能把 `high card` 与 `full house` 拼成非法的 `high house`）。

Fast-dLLM **Theorem 1** 给出了并行贪心解码与真实联合贪心解码**严格等价**的紧致充分条件：若存在目标词串 $$\mathbf{x}^* = (x_{i_1},\dots,x_{i_n})$$ 使每个位置的边缘置信度均满足 $$p_j(X_{i_j}=x_{i_j}\mid E) > 1 - \epsilon$$，且满足：

$$
(n + 1)\,\epsilon \le 1 \quad \Longleftrightarrow \quad \epsilon \le \frac{1}{n + 1}
$$

则必然有 $$\arg\max_{\mathbf{z}} p(\mathbf{z}\mid E) = \arg\max_{\mathbf{z}} q(\mathbf{z}\mid E) = \mathbf{x}^*$$（该界是紧致的：一旦 $$\epsilon > \frac{1}{n+1}$$ 即可构造反例使联合与边缘最优解分道扬镳），且总变差距离受控于 $$D_{\mathrm{TV}}(p, q) < \frac{3n-1}{2}\epsilon$$。基于此定理，Fast-dLLM 提出了固定置信度阈值（默认 $$\tau = 0.9$$，若无达标则保底揭晓最高置信度 Token）与自适应因子策略（找最大 $$n$$ 满足 $$(n+1)(1 - c^{(n)}) < f$$），在 LLaDA 8-shot 生成 1,024 Token 上将 DualCache + 并行解码推至 **27.6×** 端到端加速（单卡 A100，GSM8K 准确率 76.0% vs 基线 77.3%）。

### 2. Affix Cache（ACache）：把跨请求复用从 Prefix 拓展到任意前缀/中缀/后缀

Fast-dLLM 和 dKV-Cache 都只解决**单请求内（Intra-Request）**跨步复用：当批量请求共享系统提示词、few-shot 模板或代码填空后缀时，每个请求仍得从头重算共享片段，并在显存里各存一份冗余拷贝。而在双向 dLLM 中，直接套用 AR 的 Prefix Caching 会因为上下文耦合而出现严重掉点——[ACache（Affix Cache）](https://arxiv.org/abs/2608.26140)（Liang 等，KAUST/CUHK，`arXiv:2608.26140v3`，2026 年 12 月 20 日）实测显示，直接跨请求复用共享片段在 MBPP 上会导致 **8.12（前缀）–20.43（后缀）个百分点**的精度崩塌，在 BABILong 中缀场景甚至暴跌 **35.04 个百分点**！

ACache 的洞见在于：**共享文本段（Affix，无论位于 Prefix、Infix 还是 Suffix）对当前请求掩码生成区的影响高度集中在极少数 Token 上，且这批 Token 在整个去噪过程中位置高度稳定**。其算法与引擎协同包含三招：

1. **一次性 Anchor Token 筛选**：请求到达时，用预计算好的共享 Affix KV 跑一次轻量非 Affix 区域前向，聚合所有层、所有头中掩码区对共享片段 $$\mathcal{F}$$ 中各 Token $$j$$ 的注意力权重：
   $$
   s_j = \sum_{n=1}^{N}\sum_{h=1}^{H}\sum_{i \in \mathcal{M}_T} a_{i,j}^{(n,h)}, \qquad \mathcal{A} = \mathrm{TopK}\bigl(\{s_j\}_{j \in \mathcal{F}},\, \lceil \rho L_{\mathrm{affix}}\rceil\bigr)
   $$
   此后在每个刷新点，**仅重算这 $$\rho \approx 20\%$$ 的 Anchor Token** 与请求私有 Token，其余 80% 共享片段始终直读公共缓存。实测跨 64 组配置（LLaDA/Dream × Fast-dLLM/dKV-Cache × 前/中/后缀），仅重算 **20%** Anchor 就能挽回约 **92%** 因直接复用损失的精度（2-shot 下平均 66.09% 几乎追平全重算的 66.28%）。
2. **只读槽位映射表（Read-Slot Map）零拷贝拼接**：与 AR 的 CacheBlend/ProphetKV 为每个请求拷贝一份混合缓存不同，ACache 在基于 Nano-vLLM 改造的引擎中把全局 Paged KV 分为共享保留块与请求私有块——所有并发请求只存**唯一一份**共享 Affix 物理缓存，通过自定义 Triton Attention Kernel 按每个请求的 Read-Slot Map 在读取路径动态拼接私有 Anchor KV 与公共 Affix KV。
3. **查询侧逆向 RoPE 旋转（Query-Side Inverse Rotation）**：共享 Affix 统一按“起始偏移 0”做完位置旋转落盘；当不同请求把同一段文本放在不同偏移位置（前缀、中缀或后缀）时，不复制也不重旋缓存里的 Key，而是利用 RoPE 的加性复合性质在 Kernel 读取公共槽位前对 Query 做逆向偏移旋转！

端到端实测（A100-40GB，$$\rho = 0.2$$）：相比纯单请求 Fast-dLLM，ACache 将重算延迟压低最高 **56.8%**（LLaDA GSM8K 4-shot Batch 16：213.9 ms → 92.3 ms），端到端吞吐最高提升 **1.68×**（Dream MBPP 4-shot Batch 16：246 → 412 tokens/s），峰值 KV 显存降低最高 **45.8%**（12.00 GB → 6.50 GB）。

### 3. Flash-dLLM：击碎 HBM 读写墙与双视图自验证并行解码

即便有了缓存复用，传统 PyTorch 实现在每层都要依次启动 4 个独立 CUDA Kernel（QKV 投影、RoPE、写入 KV Cache、Attention），前三个低算术强度算子反复读写 HBM，总访存量达 $$4 \times O(Qd_{\mathrm{model}}) + O(Nd)$$，反而把缓存路径拖成了 **Memory-Bound**。[Flash-dLLM](https://arxiv.org/abs/2609.26796)（Nguyen-Tri 等，MBZUAI，`arXiv:2609.26796v1`，2026 年 9 月 22 日）从底层 Kernel 与并行验证两端同时下刀：

- **Flash-Cache（IO 感知融合 + 调度式 FlashAttention + 选择性追踪）**：用 Triton 2.0 融合算子在片上 SRAM 内一次性完成 QKV 投影、RoPE 并直写预分配的扁平 KV Cache（单层提速 **1.37×**）；用 Block Table 对齐批内异构长度的“局部缓存步”与“全量更新步”，彻底去掉 Padding；同时利用中间层 Top-32 已解码 Token 占据约 50% 注意力权重的稀疏性，将每步 Query 严格限定在“追踪预算 $$\beta_t = 80$$ + 滑动掩码窗 $$\beta_m = 64$$”的定长集合内。
- **Flash-Verify（零外部模型的双视图自验证）**：固定置信度阈值 $$\epsilon = 0.9$$ 会丢弃大量其实已经猜对、只是置信度略低的候选词。Flash-Verify 把低于 $$\epsilon$$ 的候选位置拷贝两份放进同一次验证前向——一份填入草稿预测 $$\hat{x}^i$$（Draft View），一份保持 `[MASK]`（Mask View），共享位置编码但通过融合 Kernel 内的因果隔离掩码禁止两视图互看；当且仅当两视图预测一致且 Mask 视图置信度 $$\tilde{c}^i \ge \gamma$$（默认 0.8）时按序接受，直至首个失配。额外计算仅与 $$2\beta_m$$ 成正比，却把每步平均解码词数从约 5.6 提到 7.2 以上。

在 A100-80GB 上测得：LLaDA-1.5（生成 512 Token）开启 Flash-Cache + Flash-Verify 后，GSM8K 吞吐达 **210.6 tokens/s**（准确率 83.02%，较无缓存提速 **81.0×**，超越最强基线 Elastic-Cache **5.1×**），HumanEval 达 **185.6 tokens/s**（超越 Elastic-Cache **11.0×**），MBPP 更是达到 **148.2×** 加速；扁平预分配布局还把 Batch 16 显存从 Fast-dLLM 的 50 GB 砍到 **26 GB（-48%）**，顺利扩展至 Batch 32（Fast-dLLM 在 Batch 24 即 OOM）。

下面这段可在 CPU 上直接运行的 JavaScript 算例，通过一个精确的 2 层微型 Transformer 前向引擎，直观验证（1）AR 因果掩码下的精确零漂移与 dLLM 双向去噪时的非零 KV 漂移，（2）全重算、DualCache 与块因果 Block Diffusion 的算力复杂度差异，以及（3）Fast-dLLM Theorem 1 的紧致阈值界与并行解码加速比。

<!-- example: dllm-kv-drift-and-complexity -->
```javascript
// 1. 双层微型 Transformer 引擎：对比 AR 因果精确 KV 不变性 vs dLLM 双向去噪漂移
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

function matVec(mat, vec) {
  return mat.map(row => dot(row, vec));
}

function softmax(scores) {
  const m = Math.max(...scores);
  const exps = scores.map(v => Math.exp(v - m));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / sum);
}

function l2Diff(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += (a[i] - b[i]) ** 2;
  return Math.sqrt(s);
}

// 确定性 4 维嵌入与 2 层权重矩阵（无随机性，可精确复现）
const EMB = {
  P0: [0.8, -0.3, 0.5, 0.2],
  P1: [-0.4, 0.9, 0.1, -0.6],
  MASK: [0.05, 0.05, -0.05, 0.05],
  T0: [0.7, 0.6, -0.4, 0.3],
  T1: [-0.6, 0.2, 0.8, 0.5],
};

const LAYERS = [
  {
    Wq: [[0.6, 0.2, -0.1, 0.3], [-0.2, 0.7, 0.4, -0.1], [0.3, -0.3, 0.8, 0.2], [0.1, 0.4, -0.2, 0.6]],
    Wk: [[0.5, -0.2, 0.3, 0.1], [0.2, 0.6, -0.1, 0.4], [-0.3, 0.2, 0.7, -0.2], [0.4, 0.1, 0.2, 0.5]],
    Wv: [[0.4, 0.3, -0.2, 0.2], [-0.1, 0.5, 0.3, -0.2], [0.2, -0.4, 0.6, 0.1], [0.3, 0.2, 0.1, 0.4]],
  },
  {
    Wq: [[0.7, -0.1, 0.2, 0.3], [0.1, 0.6, -0.3, 0.2], [-0.2, 0.3, 0.7, 0.1], [0.3, 0.2, -0.1, 0.6]],
    Wk: [[0.6, 0.1, -0.2, 0.4], [-0.3, 0.7, 0.2, -0.1], [0.2, -0.2, 0.6, 0.3], [0.1, 0.4, 0.3, 0.5]],
    Wv: [[0.5, -0.2, 0.3, 0.1], [0.2, 0.5, -0.2, 0.3], [-0.1, 0.3, 0.5, -0.2], [0.2, 0.1, 0.4, 0.5]],
  },
];

function runTwoLayerAttention(tokenNames, causal) {
  let H = tokenNames.map(t => [...EMB[t]]);
  const layerKVs = [];
  const scale = 1 / Math.sqrt(4);

  for (const layer of LAYERS) {
    const Q = H.map(h => matVec(layer.Wq, h));
    const K = H.map(h => matVec(layer.Wk, h));
    const V = H.map(h => matVec(layer.Wv, h));
    layerKVs.push({ K, V });

    const nextH = [];
    for (let i = 0; i < H.length; i += 1) {
      const scores = [];
      for (let j = 0; j < H.length; j += 1) {
        scores.push(causal && j > i ? -1e9 : dot(Q[i], K[j]) * scale);
      }
      const probs = softmax(scores);
      const out = [0, 0, 0, 0];
      for (let j = 0; j < H.length; j += 1) {
        for (let d = 0; d < 4; d += 1) out[d] += probs[j] * V[j][d];
      }
      // 残差连接：放大第 1 层上下文变化对第 2 层 K/V 的传播效应
      nextH.push(out.map((v, d) => H[i][d] + v));
    }
    H = nextH;
  }
  return layerKVs;
}

// AR：追加新 Token T0 后，前缀 [P0, P1] 在第 1、2 层的 K 向量漂移严格为 0
const arStep0 = runTwoLayerAttention(['P0', 'P1'], true);
const arStep1 = runTwoLayerAttention(['P0', 'P1', 'T0'], true);
const arPrefixLayer2Drift = Number(
  (l2Diff(arStep0[1].K[0], arStep1[1].K[0]) + l2Diff(arStep0[1].K[1], arStep1[1].K[1])).toFixed(8),
);

// dLLM（全局双向）：块内 [MASK, MASK] 逐步揭晓为 [T0, MASK] -> [T0, T1]，测量前缀与后缀第 2 层 K 漂移
const dllmStep0 = runTwoLayerAttention(['P0', 'P1', 'MASK', 'MASK', 'MASK'], false);
const dllmStep1 = runTwoLayerAttention(['P0', 'P1', 'T0', 'MASK', 'MASK'], false);
const dllmStep2 = runTwoLayerAttention(['P0', 'P1', 'T0', 'T1', 'MASK'], false);
const dllmPrefixDriftStep1 = Number(
  (l2Diff(dllmStep0[1].K[0], dllmStep1[1].K[0]) + l2Diff(dllmStep0[1].K[1], dllmStep1[1].K[1])).toFixed(4),
);
const dllmPrefixDriftStep2 = Number(
  (l2Diff(dllmStep0[1].K[0], dllmStep2[1].K[0]) + l2Diff(dllmStep0[1].K[1], dllmStep2[1].K[1])).toFixed(4),
);
const dllmSuffixDriftStep2 = Number(l2Diff(dllmStep0[1].K[4], dllmStep2[1].K[4]).toFixed(4));

// 2. Block Diffusion / DualCache 注意力与投影复杂度对比（Prompt=1024, Gen=1024, B=32, 每块 8 步）
function compareComplexity({ promptLen = 1024, genLen = 1024, blockSize = 32, stepsPerBlock = 8 }) {
  const N = promptLen + genLen; // 全上下文长度 2048
  const K = genLen / blockSize; // 32 个块
  const S = K * stepsPerBlock;  // 256 总去噪步

  const fullAttnPairs = S * N * N; // O(S * N^2)
  const dualCacheAttnPairs = K * N * N + (S - K) * blockSize * N; // K 次边界刷新 + (S-K) 次块内查询 O(S*B*N)
  // 块因果 Block Diffusion：初始 Prompt 算一次，之后每块仅对前缀+当前块做注意力
  let blockCausalAttnPairs = promptLen * promptLen;
  for (let b = 1; b <= K; b += 1) {
    const visibleLen = promptLen + b * blockSize;
    blockCausalAttnPairs += stepsPerBlock * blockSize * visibleLen;
  }

  return {
    fullRecomputeRatio: 1.0,
    dualCacheSpeedup: Number((fullAttnPairs / dualCacheAttnPairs).toFixed(2)),
    blockCausalSpeedup: Number((fullAttnPairs / blockCausalAttnPairs).toFixed(2)),
    dualCacheQueryTokenSavingsPct: Number(((1 - (K * N + (S - K) * blockSize) / (S * N)) * 100).toFixed(1)),
  };
}

// 3. Fast-dLLM 置信度并行揭晓加速比 + Theorem 1 紧致性验证
function simulateConfidenceParallelUnmasking(blockSize = 32, threshold = 0.9, factorF = 1.0) {
  // 模拟一个 32-token 块：随着已揭晓比例增加，剩余位置中出现一批高置信度词元
  const runMode = (mode) => {
    let revealed = 0;
    let steps = 0;
    while (revealed < blockSize) {
      const rem = blockSize - revealed;
      // 生成剩余位置的排序边缘置信度（随上下文完备度逐步抬升）
      const progress = revealed / blockSize;
      const confs = [];
      for (let i = 0; i < rem; i += 1) {
        const decay = Math.exp(-0.22 * i);
        const base = 0.72 + 0.25 * progress;
        confs.push(Math.min(0.995, Number((base + (0.99 - base) * decay).toFixed(4))));
      }
      confs.sort((a, b) => b - a);

      let take = 1;
      if (mode === 'threshold') {
        take = Math.max(1, confs.filter(c => c >= threshold).length);
      } else if (mode === 'factor') {
        // Fast-dLLM Factor 策略：找最大 n 使 (n+1)*(1 - c^(n)) < f
        for (let n = 1; n <= rem; n += 1) {
          if ((n + 1) * (1 - confs[n - 1]) < factorF) take = n;
        }
      }
      revealed += take;
      steps += 1;
    }
    return { steps, avgTokensPerStep: Number((blockSize / steps).toFixed(2)) };
  };

  const singleToken = runMode('single');
  const thresholdMode = runMode('threshold');
  const factorMode = runMode('factor');

  // Theorem 1 紧致性反例校验（n = 2）：eps = 0.35 > 1/(2+1) = 1/3 时构造合法联合分布使 argmax p != argmax q
  // 令 X1, X2 in {0, 1}：P(0,0)=0.30, P(0,1)=0.35, P(1,0)=0.35, P(1,1)=0
  // 边缘概率 P(X1=0) = 0.65 = 1 - 0.35, P(X2=0) = 0.65 = 1 - 0.35，故 argmax q = (0,0)，但 argmax p = (0,1)/(1,0)!
  const p00 = 0.30, p01 = 0.35, p10 = 0.35, p11 = 0.0;
  const m1_0 = p00 + p01; // 0.65
  const m2_0 = p00 + p10; // 0.65
  const q00 = m1_0 * m2_0; // 0.4225（边缘乘积最大值在 (0,0)）
  const q01 = m1_0 * (1 - m2_0); // 0.2275
  const theorem1TightCounterexample = (q00 > q01) && (p01 > p00);

  return {
    singleToken,
    thresholdMode,
    factorMode,
    thresholdSpeedup: Number((singleToken.steps / thresholdMode.steps).toFixed(2)),
    factorSpeedup: Number((singleToken.steps / factorMode.steps).toFixed(2)),
    theorem1TightCounterexample,
  };
}

const complexityComparison = compareComplexity({});
const parallelUnmasking = simulateConfidenceParallelUnmasking();
```

算例给出了极为清晰的定量对照：

- **精确零漂移 vs 双向漂移**：追加 1 个新 Token 后，AR 因果模型第 2 层前缀 Key 的 L2 漂移严格为 **`0`**；而全局双向 dLLM 揭晓第 1 个 `[MASK]` 后，前缀第 2 层 Key 立即漂移 **`0.2554`**，揭晓第 2 个后进一步增至 **`0.2588`**，连尾部未动的 `[MASK]` 后缀 Key 也同步漂移了 **`0.1216`**！
- **复杂度跃迁**：在 `Prompt = 1024, Gen = 1024, B = 32, 每块 8 步` 的典型设置下，DualCache 省掉了 **86.1%** 的查询 Token 投影，将总注意力计算量压至全重算的 **7.21× 加速**；而彻底免除块边界全刷新的块因果 Block Diffusion 更是把注意力算力加速推高到 **78.02×**。
- **置信度并行揭晓与 Theorem 1**：单 Token 逐步揭晓 32-token 块需要 `32` 步，采用 $$\tau = 0.9$$ 阈值并行揭晓压到 **`8` 步**（平均 `4.00` tokens/步，**`4.00×`** 步数加速），Factor 策略进一步压到 **`6` 步**（`5.33` tokens/步，**`5.33×`** 加速）；同时在 $$n=2, \epsilon = 0.35 > 1/3$$ 处精确构造出联合分布 $$(0.30, 0.35, 0.35, 0)$$，验证了边缘最优 `(0,0)` 与联合最优 `(0,1)/(1,0)` 发生分裂，印证了 $$(n+1)\epsilon \le 1$$ 的紧致性。

## 三、复用 AR Serving 引擎栈为何水土不服：Sangam 的三大系统重构

有了 DualCache，单请求延迟下来了，dLLM 的执行状态机也从“每步都是 Prefill”变成了“**Prefill ↔ 若干步 Decode ↔ Re-Prefill（块边界刷新）**”的循环结构——看起来似乎可以直接搬进 vLLM/SGLang/Sarathi-Serve/DistServe 这套成熟的 AR Serving 引擎栈了？

UT Austin 与微软团队在 [Sangam](https://arxiv.org/abs/2607.04206)（`arXiv:2607.04206v2`，2026 年 12 月 3 日，16K 行 Python，复用 PagedAttention + FlashInfer + CUDA Graphs）中指出：**直接照搬 AR Serving 栈会撞上三重深层失配！**

### 1. AR Serving 假设的三重失配

1. **重型解码（Big Decodes）**：AR 引擎靠大 Batch Size 摊薄 MLP 权重的显存带宽加载，因为每个 Decode 请求只贡献 **1 个 Query Token**。但在块级 dLLM（无论全局双向的 LLaDA/Dream，还是块因果的 LLaDA 2.0）中，每个在途 Decode 请求每步都向 MLP 注入**一整块 32 个 Token**！Sangam §3.1 在 SGLang 上对比 LLaDA-8B vs Llama-3-8B 和 Dream-7B vs Qwen2.5-7B 发现：dLLM 仅在很小的并发批量下就把 GPU 算力打满，迭代耗时随 Batch Size 陡峭攀升——**靠拉大并发批量换吞吐的 AR 老路在 dLLM 上收益骤减**。
2. **周期性不可切分的 Prefill（Recurring Indivisible Prefills）**：采用置信度阈值采样器后，每个块需要几步去噪取决于输入难易（数据相关），同批不同请求会在不同迭代各自撞到块边界，因此**必须按迭代粒度做连续批处理（Continuous Batching）**。更棘手的是，AR 请求只在到达时产生一次 Prefill，而全局双向 dLLM 中**每个在途请求在每个块结束时都会重新注入一次全上下文 Re-Prefill**，且双向注意力使得 Sarathi-Serve 的 **Chunked Prefill 完全不可用**！先前工作 `dLLM-Serve` 沿用“尽量填满 `max_num_batched_tokens`”的 Prefill 优先策略，结果每次新到或块边界 Re-Prefill 都把同批所有在途 Decode 拖入长停顿；且由于单条最长请求的整段 `[prompt; L]` 不可拆分，简单调小 `max_num_batched_tokens` 根本无法限流。
3. **静态 PD 分离的极端脆弱性**：在单机 `8×H100` 上用 ShareGPT 轨迹（6.5 QPS）跑 LLaDA-8B，Sangam §3.3 扫描了三种静态分离配比：
   - **`4P4D`**：Prefill 算力不足，排队中位数飙到 **~24 秒**，端到端中位延迟高达 **28 秒**；
   - **`6P2D`**：Decode 池显存告急，排队转移到 Decode 侧（中位 **~8 秒**），端到端中位延迟仍有 **23 秒**；
   - 只有恰好踩中平衡点的 **`5P3D`** 才把端到端中位延迟压到 **5 秒以内**——而线上流量长短配比一变，静态切分立刻失效。即便引入类似 [NVIDIA Dynamo]({% post_url 2026-09-23-nvidia-dynamo-distributed-inference-runtime %}) 的条件分离（Prefill 池满载时把溢出请求打到 Decode Worker 本地算），在 dLLM 里也会灾难性地把**不可切分的重型 Prefill 砸到已经高度饱和的重型 Decode 批次头上**！

### 2. Sangam 的三大核心机制

针对这三重失配，Sangam 在“全局路由层 + Worker 迭代调度层”做了三项精准改造：

1. **赤字 Token 预算调度（Deficit Token-Budget Scheduling）——以“时间延迟累积”替代“空间 Chunking”**：
   借鉴网络队列的 Deficit Round-Robin，每个迭代拥有固定预算 $$\tau$$：
   - 先无条件安放所有在途 Decode（永不抢占），剩余可用预算为 $$\mathrm{budget} = \tau - \mathrm{Tokens}(\mathrm{decodes}) + \mathrm{deficit}$$；
   - 按**原始请求到达时间**排序等待队列（因此老请求的块边界 Re-Prefill 天然优先于新请求！），仅当队首整段 Prefill 满足 $$\mathrm{Tokens}(p) \le \mathrm{budget}$$（且有 KV 显存）时才完整准入，遇到首个放不下的立刻停止扫描；
   - **防突发囤积重置**：若本步清空了等待队列，立刻令 $$\mathrm{deficit} \leftarrow 0$$，防止轻载期积攒巨额信用在未来一次性放进一大波 Prefill 打穿 Decode 延迟；否则结转 $$\mathrm{deficit} \leftarrow \max(\mathrm{budget}, 0)$$；
   - **活性保底（Idle Admission Override）**：若当前微批为空（无在途 Decode 且本步尚未放进任何 Prefill），即便队首单个超长 Prefill 超过 $$\tau$$ 也强制放行，确保**严格无饥饿（Starvation-Free）**。

   虽然单次准入整段 Prefill 仍会拉长该步耗时，但在任意连续 $$W$$ 个未触发空闲保底的迭代窗口内，Sangam 严格保证了**摊销无停顿上界（Amortized Stall-Free Batching）**：

   $$
   \sum_{t=1}^{W} P_t \le S_0 + \sum_{t=1}^{W} \max(\tau - D_t,\; 0)
   $$

   其中 $$P_t, D_t$$ 分别为第 $$t$$ 步准入的 Prefill 与 Decode Token 数，$$S_0$$ 为窗口期初结转的赤字信用。

2. **块边界零 KV 迁移切换（Inter-Block Worker Switching）**：
   这是全局双向近似缓存送给系统工程师的一份意外礼物——在 AR Serving 中，把在途请求迁到另一台 GPU 必须通过 NVLink/RDMA 传输整份活跃 KV Cache；但在 Fast-dLLM / dKV-Cache 这类块边界刷新机制下，**旧块的 KV 状态在块完成时本来就要作废重算**！因此 Sangam 在每个块边界仅转发极小的 **Token IDs**，将下一块动态路由到未完成 Prefill 负载 $$o_w = \sum_{r \in Q_w}(\lvert p_r\rvert + L_r)$$ 最小的 Worker，**零 KV 传输开销**就将各 Worker 负载离散度从 **21% 压降至 7.5%**！（注意：该零迁移技巧不直接适用于保留精确前缀 KV 的块因果模型 LLaDA 2.0。）

3. **赤字保护的条件分离（Deficit-Protected Conditional Disaggregation / Hybrid Serving）**：
   部署 $$N_P$$ 个专用 Prefill Worker 与 $$N_C$$ 个以 Decode 为主的混布 Worker。常规路径走 Prefill 池并经 NCCL 传 KV 给空闲显存最多的 Decode 节点；仅当**所有** Prefill 节点积压均触及阈值 $$o_w \ge \theta$$ 且目标 Decode 节点仍有剩余 KV 容量且自身 $$o_w \le \theta$$ 时，才将队首块溢出到该 Decode 节点本地执行，**并强制受紧赤字预算 $$\tau$$ 节流**——用 $$\theta$$ 控制“往哪儿溢”，用 $$\tau$$ 控制“以多慢的节奏溢”。

### 3. Sangam 在 8×H100 上的实证结论

| 负载与模型（8×H100，NVLink，BF16，块长 32） | 对比基线 | Sangam 策略与实测结果 | 架构启示 |
| --- | --- | --- | --- |
| **ShareGPT（Decode 偏重）** LLaDA-8B / Dream-7B | Prefill 优先 `dLLM-Serve`；朴素条件分离 | Colocated + Deficit 降 **p99 延迟 19%**（较 dLLM-Serve）及 **32%–44%**（较高负载条件分离）；均值比 Hybrid 低 9%–20% | Decode 偏重时全池混布摊开重型 Decode + 赤字限流最优 |
| **高负载溢出保护** LLaDA-8B / Dream-7B | 贪心溢出（Eager Overflow）条件分离 | Hybrid + Deficit 保护溢出，高负载下 **p99 延迟骤降 27%–35%** | 溢出不可切分 Prefill 到饱和 Decode 节点必须带赤字刹车 |
| **arXiv 摘要（Prefill 偏重，中位 Prompt 2,827）** Dream-7B | Colocated 混布 | Hybrid 较 Colocated 降均值延迟 **8%–20%**；Prefill 排队主导时宜用更激进准入 | 选型取决于“Decode 干扰”与“Prefill 排队”谁是主导矛盾 |
| **块因果 LLaDA2.0-mini**（7 QPS ShareGPT，2048 预算） | AR 式 Chunked Prefill 停顿免费批处理 | Deficit 降 p99 **13%** vs Chunked Prefill 降 **15%**（各分位均值相差 **4% 以内**） | 无需复杂 Chunking 改造即可获得相近的尾延迟防护 |

## 四、复合误差下的 KV 量化：为什么 KIVI/KVQuant 搬进 dLLM 会翻车，以及 dLLM-KVQ 的破局

当批量并发和上下文长度继续爬升，KV Cache 显存占用势必把大家引向低比特量化（4-bit / 2-bit）。但上海交大、东方理工与港理工团队在 [dLLM-KVQ](https://arxiv.org/abs/2610.39853)（Tai 等，`arXiv:2610.39853v1`，2026 年 10 月 29 日）中给出了一个发人深省的发现：**直接把 AR 领域的明星量化器 KIVI 和 KVQuant 适配到 Fast-dLLM 的 Prefix/Dual Cache 上，在 2-bit 下会触发剧烈的任务级崩塌**——例如 LLaDA 在 2-bit MBPP 上，KVQuant 的通过率从 Cache-only 的 `26.60%`（Prefix）/ `25.80%`（Dual）直接跌穿至 **`17.60%` / `17.00%`**！

### 1. 复合误差分解：量化误差不再是唯一的误差

为什么面向 AR 的最小重构误差量化器会失灵？根本原因在于**误差来源发生了质变**。在 AR 解码中，未量化前缀缓存就是精确真值，部署误差仅来自量化本身 $$Q_\beta(C_t) - C_t$$。但在带缓存复用的 dLLM 中，量化器作用在**已经偏离全重算真值的近似缓存 $$C_{t,m}^{\ell,\mathrm{reuse}}$$** 之上，最终交付给注意力层的总误差分裂为两项复合误差：

$$
\widehat{C}_{t,m}^{\ell} - C_t^{\ell,\mathrm{full}}
= \underbrace{\left(C_{t,m}^{\ell,\mathrm{reuse}} - C_t^{\ell,\mathrm{full}}\right)}_{\text{cache-reuse error（缓存复用漂移）}}
+ \underbrace{\left(Q_\beta\bigl(C_{t,m}^{\ell,\mathrm{reuse}}\bigr) - C_{t,m}^{\ell,\mathrm{reuse}}\right)}_{\text{quantization error（低比特量化误差）}}
$$

由三角不等式可得范数上界 $$\lVert \widehat{C}_{t,m}^{\ell} - C_t^{\ell,\mathrm{full}}\rVert_2 \le \lVert E^{\mathrm{reuse}}\rVert_2 + \lVert E^{\mathrm{quant}}\rVert_2$$，但更重要的是**非线性的 Softmax 注意力重定向效应**：**Key 向量进入 $$QK^\top / \sqrt{d_h}$$ 决定注意力权重分配，而 Value 向量只是权重落定后的加权求和**。当一个 Key 已经带有缓存复用漂移，又遭遇 2-bit 组量化（尤其是同组里混入高幅值离群 Token 撑大了整组 Min-Max 量化网格）时，微小数值偏移就足以把 Softmax 权重从关键已解码词元错误地拨到无关位置，直接改变并行揭晓的 Top-1 决策！

### 2. TRACE 轨迹重建校准与 K 侧行为驱动混合精度策略

面对这一结构性难题，dLLM-KVQ 做了两步极克制且可零开销上线的离线—在线解耦设计：

1. **TRACE（最小费用最大流重构去噪轨迹）**：AR 量化只需拿完整文本跑一次前向即可校准，但 dLLM 的缓存行为强依赖于“中间步究竟哪些词已被揭晓、哪些还是 `[MASK]`”。给定校准集的 `(prompt, answer)` 对，TRACE 把“将每个答案词 $$y_i$$ 分配到其所属块内的合法揭晓步 $$t \in \mathcal{W}_i$$，且每步恰好揭晓预算 $$k_t$$ 个词”建模为线性指派问题，以负对数似然 $$-\log p_\theta(y_i \mid p, x_t^{(r)})$$ 为边权，通过 **Min-Cost Max-Flow** 迭代收敛出高一致性的掩码去噪轨迹，且离线只需保存揭晓步索引，无需存储庞大的多步 Logits 或 KV 张量。
2. **只把高精度预算花在刀刃上（K 侧逐层策略 + 排除离群值的组量化网格）**：
   - V Cache 保持保守的常规低比特 QDQ（Quantize-Dequantize）路径；
   - 对 K Cache（沿 Token 维分组），每层离线在 TRACE 轨迹上基于**行为指标**（去均值 Logit 分数 L2 距离、注意力 KL 散度、Top-1 键一致率、Top-K 键召回率）加有效比特惩罚 $$\lambda B(a,r)$$，离散选择该层的打分规则（块首注意力 $$I_i^{\mathrm{attn}}$$、基础量化误差 $$I_i^{\mathrm{qe}}$$ 或归一化乘积）与每组保留高精度 Token 预算 $$p \in \{0, 1, 2, 4\}$$；
   - **在线零额外重算**：推理时仅利用块首前向已算出的信息挑出组内 Top-$$p$$ 个关键 Key 保留高精度，**并且将其排除在同组其余低比特 Token 的 Min-Max 范围估计之外**，一举消除离群 Key 对整组量化步长的拉扯！

实测数据（H200-140GB，LLaDA-Instruct 与 Dream-Base-7B，GSM8K / HumanEval / MATH / MBPP 四任务均值，生成 256 / 块长 32 / 阈值 0.9）：

| 模型与缓存模式 | Bit 宽 | Unquantized Cache | KIVI（适配版） | KVQuant（适配版） | **dLLM-KVQ** |
| --- | --- | --- | --- | --- | --- |
| **LLaDA Prefix Cache** | 4-bit / 2-bit | 45.08 | 44.50 / 43.62 | 44.21 / 41.45 | **45.34 / 44.38** |
| **LLaDA Dual Cache** | 4-bit / 2-bit | 43.09 | 42.94 / 42.84 | 43.02 / 40.60 | **43.30 / 43.25** |
| **Dream Prefix Cache** | 4-bit / 2-bit | 51.82 | 50.62 / 48.98 | 50.27 / 48.75 | **51.62 / 49.86** |
| **Dream Dual Cache** | 4-bit / 2-bit | 49.65 | 49.29 / 48.10 | 49.49 / 46.33 | **50.09 / 48.83** |

在全部 8 个组合（2 模型 × 2 缓存模式 × 2 位宽）里，dLLM-KVQ 四任务均值全线第一；且在 LLaDA 4-bit 校准轨迹上，有效 K 比特宽度仅 **4.77 bit（Prefix）** 与 **4.60 bit（Dual）**（低于 4.9 bit 上限），就在 **96.4% / 94.9%** 的记录上降低了去均值分数 L2 距离、在 **88.9% / 90.0%** 的记录上压低了注意力 KL 散度。

下面这段可执行 JavaScript 算例同时验证了本节和上一节的两大核心机制：前半部分完整实现 Sangam Algorithm 1 赤字 Token 预算调度器，严格验证摊销无停顿不等式、队列清空重置防囤积与超长 Prefill 活性保底；后半部分构造带缓存复用漂移与高注意力离群 Key 的场景，验证复合误差三角上界以及 dLLM-KVQ “保护 Top-$$p$$ Key 并将其剔除出 Min-Max 网格”对注意力 KL 散度的显著压缩效果。

<!-- example: sangam-deficit-and-kvq-compound-error -->
```javascript
// 1. Sangam Algorithm 1 赤字 Token 预算调度器 vs 贪心 Prefill 优先调度（dLLM-Serve）
function runSangamDeficitScheduler({
  tau = 512,
  decodeLoadPerIter = [256, 256, 256, 256, 128, 128, 0, 0], // 每步在途块解码 Token 数 D_t
  prefillArrivals = [
    { id: 'r1', arriveIter: 0, tokens: 640 }, // 超过单步残余预算 256，需要累积赤字
    { id: 'r2', arriveIter: 1, tokens: 512 },
    { id: 'r3', arriveIter: 6, tokens: 900 }, // 空闲态超长 Prefill (> tau)，检验活性保底
  ],
}) {
  const queue = [];
  let deficit = 0;
  let admittedTotal = 0;
  let maxResidualSumNoOverride = 0;
  let admittedNoOverride = 0;
  let stalledDecodeIters = 0;
  let resetCount = 0;
  let idleOverrideCount = 0;
  const trace = [];

  for (let t = 0; t < decodeLoadPerIter.length; t += 1) {
    for (const req of prefillArrivals) {
      if (req.arriveIter === t) queue.push(req);
    }
    const D_t = decodeLoadPerIter[t];
    let budget = tau - D_t + deficit;
    let P_t = 0;
    let usedIdleOverride = false;
    let microbatchTokens = D_t;

    while (queue.length > 0) {
      const head = queue[0];
      const isIdle = microbatchTokens === 0;
      const exceededBudget = head.tokens > budget;
      if (!exceededBudget || isIdle) {
        queue.shift();
        P_t += head.tokens;
        microbatchTokens += head.tokens;
        budget -= head.tokens;
        if (isIdle && exceededBudget) usedIdleOverride = true;
      } else {
        break; // 双向 Prefill 不可切分，停止扫描并积攒赤字
      }
    }

    if (queue.length === 0) {
      if (deficit > 0 || budget > 0) resetCount += 1;
      deficit = 0; // 清空后必须归零，防止轻载囤积信用引发突发卡顿
    } else {
      deficit = Math.max(budget, 0);
    }

    admittedTotal += P_t;
    if (D_t > 0 && P_t > 0) stalledDecodeIters += 1;
    if (usedIdleOverride) {
      idleOverrideCount += 1;
    } else {
      admittedNoOverride += P_t;
      maxResidualSumNoOverride += Math.max(tau - D_t, 0);
    }
    trace.push({ t, D_t, P_t, deficit, usedIdleOverride });
  }

  return {
    admittedTotal,
    remainingQueue: queue.length,
    stalledDecodeIters,
    resetCount,
    idleOverrideCount,
    amortizedBoundHolds: admittedNoOverride <= maxResidualSumNoOverride,
    admittedNoOverride,
    maxResidualSumNoOverride,
    trace,
  };
}

// 2. dLLM-KVQ 复合误差分解（Cache-Reuse + Quantization）与 K 侧 Top-p 离群剔除保护
function quantizeGroupMinMax(vectors, bits, protectedSet) {
  const levels = (1 << bits) - 1;
  const dim = vectors[0].length;
  const out = vectors.map(v => [...v]);

  // 仅基于未受保护的低比特 Token 估计每维 Min-Max，防止高精度离群 Key 撑大整组量化步长
  for (let d = 0; d < dim; d += 1) {
    let minV = Infinity;
    let maxV = -Infinity;
    for (let i = 0; i < vectors.length; i += 1) {
      if (protectedSet.has(i)) continue;
      if (vectors[i][d] < minV) minV = vectors[i][d];
      if (vectors[i][d] > maxV) maxV = vectors[i][d];
    }
    const span = maxV - minV;
    const step = span > 1e-12 ? span / levels : 1;
    for (let i = 0; i < vectors.length; i += 1) {
      if (protectedSet.has(i)) continue;
      const q = Math.round((vectors[i][d] - minV) / step);
      out[i][d] = minV + q * step;
    }
  }
  return out;
}

function evaluateCompoundError({ bits = 2 }) {
  // 16 个 Key（每组 16 Token，含 2 个高注意力离群 Anchor Key，其余为普通上下文 Key）
  const qVec = [1.4, -0.9, 1.1, 0.8];
  const K_full = [];
  const K_reuse = [];
  for (let i = 0; i < 16; i += 1) {
    let base;
    if (i === 1) {
      base = [4.4, -3.1, 3.6, 2.5];
    } else if (i === 7) {
      base = [3.9, -2.6, 3.3, 2.1];
    } else {
      base = [
        0.7 * Math.sin(i * 1.1 + 0.4),
        0.7 * Math.cos(i * 0.9 - 0.3),
        0.7 * Math.sin(i * 0.6 + 1.2),
        0.7 * Math.cos(i * 1.3 + 0.2),
      ];
    }
    // 双向去噪引发的非零 cache-reuse drift（全序列略有偏移）
    const drift = [0.09 * Math.cos(i), -0.08 * Math.sin(i), 0.07 * Math.sin(i + 1), -0.06 * Math.cos(i + 2)];
    K_full.push(base);
    K_reuse.push(base.map((v, d) => v + drift[d]));
  }

  const matL2 = (A, B) => {
    let s = 0;
    for (let i = 0; i < A.length; i += 1) {
      for (let d = 0; d < A[i].length; d += 1) s += (A[i][d] - B[i][d]) ** 2;
    }
    return Math.sqrt(s);
  };
  const attnProbs = (K) => {
    const invSqrtD = 1 / Math.sqrt(4);
    const logits = K.map(k => (k[0] * qVec[0] + k[1] * qVec[1] + k[2] * qVec[2] + k[3] * qVec[3]) * invSqrtD);
    const m = Math.max(...logits);
    const exps = logits.map(v => Math.exp(v - m));
    const sum = exps.reduce((a, b) => a + b, 0);
    return { logits, probs: exps.map(e => e / sum) };
  };
  const klDiv = (p, q) => p.reduce((acc, pi, idx) => acc + pi * Math.log((pi + 1e-12) / (q[idx] + 1e-12)), 0);
  const centeredL2 = (a, b) => {
    const ma = a.reduce((x, y) => x + y, 0) / a.length;
    const mb = b.reduce((x, y) => x + y, 0) / b.length;
    return Math.sqrt(a.reduce((acc, v, i) => acc + ((v - ma) - (b[i] - mb)) ** 2, 0));
  };

  const fullAttn = attnProbs(K_full);
  const reuseAttn = attnProbs(K_reuse);

  // 按块首注意力得分挑选 Top-2 Key 保留高精度（完全只用块首可见信息）
  const top2Indices = reuseAttn.probs
    .map((p, idx) => ({ p, idx }))
    .sort((a, b) => b.p - a.p)
    .slice(0, 2)
    .map(x => x.idx);

  const K_naive = quantizeGroupMinMax(K_reuse, bits, new Set());
  const K_kvq = quantizeGroupMinMax(K_reuse, bits, new Set(top2Indices));

  const naiveAttn = attnProbs(K_naive);
  const kvqAttn = attnProbs(K_kvq);

  const reuseNorm = matL2(K_reuse, K_full);
  const naiveQuantNorm = matL2(K_naive, K_reuse);
  const naiveTotalNorm = matL2(K_naive, K_full);
  const kvqQuantNorm = matL2(K_kvq, K_reuse);
  const kvqTotalNorm = matL2(K_kvq, K_full);

  return {
    protectedIndices: top2Indices.sort((a, b) => a - b),
    reuseNorm: Number(reuseNorm.toFixed(4)),
    naiveTotalNorm: Number(naiveTotalNorm.toFixed(4)),
    naiveTriangleBound: Number((reuseNorm + naiveQuantNorm).toFixed(4)),
    kvqTotalNorm: Number(kvqTotalNorm.toFixed(4)),
    kvqTriangleBound: Number((reuseNorm + kvqQuantNorm).toFixed(4)),
    naiveAttnKL: Number(klDiv(fullAttn.probs, naiveAttn.probs).toFixed(4)),
    kvqAttnKL: Number(klDiv(fullAttn.probs, kvqAttn.probs).toFixed(4)),
    naiveCenteredScoreL2: Number(centeredL2(fullAttn.logits, naiveAttn.logits).toFixed(4)),
    kvqCenteredScoreL2: Number(centeredL2(fullAttn.logits, kvqAttn.logits).toFixed(4)),
    effectiveKBits: Number(((2 * 16 + 14 * bits) / 16).toFixed(2)),
  };
}

const sangamResult = runSangamDeficitScheduler({});
const kvq2BitResult = evaluateCompoundError({ bits: 2 });
```

运行结果直接印证了两套核心结论：

- **Sangam 赤字调度**：在 8 步混合负载下，所有 3 条请求（含 1 条 900-token 超长 Prefill）全部无饥饿完成（`remainingQueue = 0`，累计准入 `2,052` tokens），期间触发 `1` 次空闲活性保底和 `3` 次队列清空重置；在非保底窗口内，累计准入 Prefill `1,152` tokens 严格落在摊销残余预算上界 `2,304` tokens 之内（且仅在 `2` 个迭代对 Decode 产生一次性放行影响，而不是每步都被打断）。
- **dLLM-KVQ 2-bit 复合误差压缩**：当缓存复用漂移 $$\lVert E^{\mathrm{reuse}}\rVert_2 = 0.4282$$ 叠加朴素 2-bit 组量化时，2 个高幅值离群 Key 把同组其余 14 个普通 Key 的量化步长拉宽，总误差飙升到 **`3.0294`**（严格满足三角上界 **`3.3466`**），注意力 KL 散度恶化到 **`0.0923`**、去均值分数 L2 达 **`2.2087`**；而 dLLM-KVQ 仅利用块首注意力挑出 Top-2 关键 Key（索引 `[1, 7]`）保留 FP16 并排除出 Min-Max 估计后，有效位宽仅增至 **`3.75 bit`**，总误差立刻骤降至 **`0.9516`**（三角上界 `1.3724`），去均值分数 L2 从 `2.2087` 砍到 **`0.4906`**（下降 **77.8%**），注意力 KL 散度更是从 `0.0923` 压低至 **`0.0001`**！

## 五、dLLM Serving 全栈选型与架构演进总结

把 2025–2026 年的五项工作拼成一张完整的 dLLM Serving 技术栈，各层之间的边界与协同关系一目了然：

| 技术栈层级 | 全局双向 dLLM（LLaDA / Dream） | 块因果 dLLM（LLaDA 2.0 / DiffusionGemma） | 代表工作与核心收益 |
| --- | --- | --- | --- |
| **单请求跨步缓存** | 块级近似缓存（Prefix / DualCache），块边界全刷新 | 块间精确因果 KV 永久保留，仅块内双向去噪 | **Fast-dLLM**（最高 27.6×）；Block Diffusion |
| **跨请求共享复用** | 任意 Affix（前/中/后缀）单拷贝 + Anchor 选择性重算 + 逆向 RoPE | 前缀直接精确复用（同 AR RadixAttention）；中/后缀仍需选择性重算 | **ACache**（重算 -56.8%，吞吐 1.68×，KV 显存 -45.8%） |
| **算子与并行解码** | SRAM 融合 QKV+RoPE+Cache 写 + Block Table 调度 + 双视图自验证 | 同享 SRAM 融合与块内并行验证，更易接入现成 PagedAttention 内核 | **Flash-dLLM**（GSM8K 5.1× / HumanEval 11.0× 超 Elastic-Cache） |
| **在线调度与集群** | 赤字 Token 预算（替代 Chunking）+ 块边界零 KV 迁移 + 赤字保护溢出 | 支持 AR Chunked Prefill（与赤字调度 p99 相差 ≤4%）；零迁移失效 | **Sangam**（p99 降 19%–35%，负载离散度 21%→7.5%） |
| **低比特 KV 量化** | 复合误差（复用漂移+量化）→ TRACE 轨迹校准 + 逐层 K 侧 Top-p 保护 | 已完成前缀块无复用漂移，可回归传统 AR 量化；活跃块内仍需关注漂移 | **dLLM-KVQ**（全 8 组 4/2-bit 设置均值第一，K 有效位宽 4.60–4.77 bit） |

站在 2026 年底回看，dLLM 推理引擎已经走完了从“完全无法用 KV Cache”到“深度复用并改造现代 AR Serving 栈”的完整闭环。展望后续选型，最核心的架构判断只有一条：**能用块因果架构（如 LLaDA 2.0）解决的场景，尽量把跨块因果不变性留在模型结构里，省掉块边界全上下文重算与复合复用漂移；而对于必须依赖全序列双向注意力的全局编辑、代码填空与现有 LLaDA/Dream 模型，把 ACache 跨请求锚点复用、Flash-dLLM IO 融合自验证、Sangam 赤字预算调度与 dLLM-KVQ 行为感知 K 侧量化组合落地，就是当前最稳健的生产级路线。**

> **证据边界说明**：本文引用的 27.6× 加速与 Theorem 1 结论归因于 Fast-dLLM（`arXiv:2505.22618v3`）；92% 精度恢复、56.8% 重算降幅、1.68× 吞吐与 45.8% KV 显存降幅归因于 ACache（`arXiv:2608.26140v3`）；5.1×/11.0× 相对 Elastic-Cache 加速、210.6 tokens/s 与 -48% 显存归因于 Flash-dLLM（`arXiv:2609.26796v1`）；19%/27%–35% p99 降幅、21%→7.5% 负载均衡与 LLaDA2.0-mini 4% 差距归因于 Sangam（`arXiv:2607.04206v2`）；全部 8 组 4/2-bit 均值与 96.4%/88.9% 轨迹胜率归因于 dLLM-KVQ（`arXiv:2610.39853v1`）（arXiv 预印本公开不等于同行评审定稿或本地集群复现）。文内两段 JavaScript 算例运行在本地 CPU 上，用于验证因果零漂移 vs 双向漂移、复杂度对比、Theorem 1 紧致反例、Sangam 赤字调度摊销界及复合误差压缩机制，不替代真实 H100/H200/A100 推理吞吐实测。

## 参考资料

1. Shen Nie, Fengqi Zhu, Zebin You, et al. *Large Language Diffusion Models* (LLaDA). [arXiv:2502.09992](https://arxiv.org/abs/2502.09992)（2025-02-14 v1 / NeurIPS 2025）；Tiwei Bie, et al. *LLaDA2.0: Scaling Up Diffusion Language Models to 100B*. [arXiv:2512.15745](https://arxiv.org/abs/2512.15745)（2025-12）。
2. Jiacheng Ye, Zhihui Xie, Lin Zheng, et al. *Dream 7B: Diffusion Large Language Models*. [arXiv:2508.15487](https://arxiv.org/abs/2508.15487)（2025-08）；Marianne Arriola, et al. *Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models*. ICLR 2025。
3. Chengyue Wu, Hao Zhang, Shuchen Xue, et al. *Fast-dLLM: Training-free Acceleration of Diffusion LLM by Enabling KV Cache and Parallel Decoding*. [arXiv:2505.22618v3](https://arxiv.org/abs/2505.22618)（2025-05-28 v1 / 2025-07-03 v3；开源仓库：[github.com/NVlabs/Fast-dLLM](https://github.com/NVlabs/Fast-dLLM)）。
4. Nitin Kedia, Saurabh Agarwal, Myungjin Lee, Aditya Akella. *Sangam: Efficiently Serving Diffusion LLMs with the AR Stack*. [arXiv:2607.04206v2](https://arxiv.org/abs/2607.04206)（2026-07-05 v1 / 2026-12-03 v2；开源仓库：[github.com/UT-InfraAI/sangam](https://github.com/UT-InfraAI/sangam)）。
5. Kaihua Liang, An Zhong, Xin Tan, Zafar Ayyub Qazi, Hong Xu, Jian Weng, Marco Canini. *Affix Cache for Diffusion Large Language Models* (ACache). [arXiv:2608.26140v3](https://arxiv.org/abs/2608.26140)（2026-06-26 v1 / 2026-12-20 v3；开源仓库：[github.com/sands-lab/ACache](https://github.com/sands-lab/ACache)）。
6. Quan Nguyen-Tri, Mukul Ranjan, Zhiqiang Shen. *Flash-dLLM: IO-Aware KV Caching and Parallel Decoding for Fast, Memory-Efficient Diffusion LLMs*. [arXiv:2609.26796v1](https://arxiv.org/abs/2609.26796)（2026-09-22；开源仓库：[github.com/VILA-Lab/Flash-dLLM](https://github.com/VILA-Lab/Flash-dLLM)）。
7. Yan Tai, Yunan Ding, Guangzhao Li, Siqi Luo, Chaoyang Zhang, Guangtao Zhai, Guodong Guo, Xiaohong Liu. *KV Cache Quantization for Diffusion Language Models* (dLLM-KVQ). [arXiv:2610.39853v1](https://arxiv.org/abs/2610.39853)（2026-10-29）。
