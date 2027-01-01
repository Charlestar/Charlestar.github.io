---
layout: post
title: "原生稀疏注意力：NSA 与 MoBA 怎样把长上下文稀疏性写进预训练"
subtitle: "从压缩、选择、滑窗三分支到 GQA 硬件块对齐，解析稀疏注意力为何必须端到端可训练"
date: 2026-08-12
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: attention-long-context
series_order: 68
technology_year: 2025
tags: [注意力机制, LLM推理, GPU优化]
---

在前面的 [FlashAttention]({% post_url 2026-03-10-FlashAttention原理与实现详解 %})、[GQA 分组查询注意力]({% post_url 2026-03-20-GQA分组查询注意力详解 %})、[SnapKV]({% post_url 2026-05-13-snapkv-observation-window-kv-selection %}) 与 [FlexAttention]({% post_url 2026-08-04-flexattention-score-mod-block-mask %}) 中，我们一路拆解了精确注意力的片上 IO 优化、KV 头共享、推理期 KV 驱逐以及块稀疏掩码编译。可一旦上下文拉到 64K、128K 甚至 1M Token，无论底层精确注意力算子把 Tensor Core 榨得多干，标准 Softmax Attention 的 $$O(L^2)$$ 训练/预填充算力与 $$O(L)$$ 解码显存读取终究是一道绕不开的物理墙——DeepSeek 在 NSA 论文中指出，在 64K 上下文解码阶段，Softmax Attention 理论上会吃掉整机 **70%–80%** 的延迟。

过去两年，社区提出了大量推理期稀疏注意力方案（如 H2O、StreamingLLM、InfLLM、Quest、MInference 等），账面稀疏率动辄 80%–95%。但把它们真正搬进大模型生产管线，工程师很快撞上两道硬墙：第一，**理论稀疏率不等于真实墙钟加速**——很多方法只加速 Decode 或只加速 Prefill，或者在 GQA 架构下因为每个 Query Head 各自挑不同的 KV 块，导致 HBM 实际访存并集急剧膨胀；第二，**推理期硬剪枝违背了预训练优化轨迹**——预训练满载的稠密模型早已形成精密的检索头（Retrieval Heads），推理时突然只留 Top-20% 位置往往只能覆盖约 70% 的原始注意力总权重（MagicPIG 的实证观察），且长上下文预训练、后训练和强化学习本身也急需稀疏加速。

2025 年 2 月，DeepSeek 与月之暗面（Kimi）几乎在同一周交出了两份走向截然不同、却直指同一本质的答卷——把稀疏注意力**原生写进训练过程**：

- **DeepSeek NSA（Native Sparse Attention）**（[`arXiv:2502.11089v2`](https://arxiv.org/abs/2502.11089)，2025 年 2 月）：从头预训练原生稀疏架构，用**粗粒度压缩 + 细粒度块选择 + 局部滑窗**三分支并行门控，并把 **GQA 组内共享块选择**直接写进算法与 Triton Kernel，同时打通训练前向、反向与解码访存的硬件对齐加速；
- **Kimi MoBA（Mixture of Block Attention）**（[`arXiv:2502.13189v1`](https://arxiv.org/abs/2502.13189)，2025 年 2 月；开源实现 [MoonshotAI/MoBA](https://github.com/MoonshotAI/MoBA)）：秉持“少结构预设（less structure）”原则，将 MoE（Mixture of Experts）的 Top-k 路由直接嫁接到上下文 KV 块上，**零新增可训练参数**，既能原生训练，也能在 Full Attention 与稀疏注意力之间按阶段、按层级无缝切换，支撑 1M 乃至 10M 上下文扩展。

本文从“为什么后处理稀疏会失真且难提速”出发，沿着 **NSA 的三分支公式、跨粒度重叠映射与 GQA 组中心 Kernel → MoBA 的块路由机制、MoE 风格重排与无参切换 → 两条路线的复杂度边界、反例与实测对比 → 本地 CPU 算例验证** 完整拆解原生稀疏注意力的算法–硬件协同设计。

## 一、为什么“推理期外挂稀疏”撑不起长上下文全生命周期

在看 NSA 和 MoBA 的设计前，必须先拆穿两层常见的直觉误区（NSA 论文 [§2](https://arxiv.org/abs/2502.11089) 对此做了非常犀利的总结）。

### 1. 算术强度与阶段割裂：只省一半等于没省

GPU 上的自注意力在两个阶段受制于完全不同的物理瓶颈：

- **训练与 Prefill 阶段**：大量 Query 并行复用同一批 KV，算术强度高于 GPU 屋顶线拐点，属于 **Compute-bound**，核心目标是削减有效 Tensor Core FLOPs 且保持连续块访存；
- **自回归 Decode 阶段**：每步只为单条请求的 1 个新 Query 搬运全部历史 KV Cache，算术强度极低，属于 **Memory-bandwidth-bound**，核心目标是削减实际从 HBM 读入 SRAM 的 KV 字节数。

许多早期推理稀疏方法只解决了其中一个阶段：例如 H2O 等 KV 驱逐方法在解码期压缩缓存，但 Prefill 阶段仍需完整计算注意力图或构造统计索引；MInference 等方法只针对 Prefill 做动态稀疏，而解码阶段退化回全量 KV 读取。对于长文档摘要（Prefill 主导）或长思维链推理（Decode 主导），阶段割裂都会让端到端收益大打折扣。

### 2. GQA 下的“独立选块陷阱”：算力稀疏了，显存流量却没降

现代主流 LLM 几乎全部采用 GQA（Grouped-Query Attention）或 MQA 来压缩解码 KV Cache：一个 KV 组内由 $$H$$ 个 Query Head 共享同一份 Key/Value。如果稀疏算法像 Quest 那样让**每个 Query Head 独立挑选自己喜欢的 Top-$$n$$ 个 KV 块**，在传统 MHA 里确实能把访存降到 $$n / M$$（$$M$$ 为总块数）；可放到 GQA 里，同一组内全部 $$H$$ 个头共享同一份 KV，硬件为了算完这一组，实际必须从 HBM 加载的是**组内所有头选中块集合的并集**：

$$
\mathcal{U}_t = \bigcup_{h=1}^{H} \mathcal{I}_t^{(h)}, \qquad \lvert \mathcal{U}_t \rvert \le \min\bigl(M,\; H \cdot n\bigr)
$$

假设上下文 64K 按块大小 64 切成 $$M = 1024$$ 块，GQA 每组有 $$H = 16$$ 个 Query Head，每个头各自选 $$n = 16$$ 块。若各头选块彼此近似独立均匀分布，期望并集大小立刻暴涨到：

$$
\mathbb{E}\bigl[\lvert \mathcal{U}_t \rvert\bigr] = M \left(1 - \left(1 - \frac{n}{M}\right)^{H}\right) = 1024 \times \left(1 - \left(1 - \frac{16}{1024}\right)^{16}\right) \approx 228.1\ \text{块}
$$

单头账面算力降了 `64×`，可同一 GQA 组的实际 HBM KV 读取量却膨胀了 **`14.3×`**！在 Memory-bound 的解码阶段，真正决定延迟的是 HBM 搬运量而非单个头少算的那点点积——这就是“算力稀疏了，推理却没怎么变快”的底层物理根源。

### 3. 为什么稀疏性必须进入训练图

从训练角度看，把推理期稀疏硬塞进反向传播同样处处碰壁：

1. **不可微离散组件阻断梯度**：ClusterKV 的 k-means 聚类、MagicPIG 的 SimHash 选点都在计算图中引入不可微断层，模型无法端到端学习更好的块表征；
2. **Token 级零散访存摧毁 FlashAttention**：像 HashAttention 那样按离散单 Token 索引加载 KV，破坏了连续块内存合并访问（Coalesced Load）与 Tensor Core 矩阵分块，反向传播只能退化到极低硬件利用率；
3. **预训练与推理分布错位**：稠密预训练出来的权重没有学会“把重要语义压缩进块级摘要、并在少量块内完成精确推理”，事后剪枝天然面临精度悬崖。

只有把**连续块对齐 + 组内共享 + 可微分表征**直接做成模型原生算子，从预训练第一天就让参数与稀疏模式协同演化，才可能同时拿到“不掉点甚至涨点”和“训练推理全链路提速”。

## 二、DeepSeek NSA：三分支分层稀疏与 GQA 组中心 Kernel

NSA 的核心框架极其清晰：对当前查询 $$\mathbf{q}_t$$，不再直接对全部历史 $$\mathbf{k}_{:t}, \mathbf{v}_{:t}$$ 做一次稠密注意力，而是构造三组紧凑、功能解耦的重映射键值集合 $$\mathcal{C} = \{\mathrm{cmp}, \mathrm{slc}, \mathrm{win}\}$$，分别执行独立注意力后再经由可学习门控加权求和（[§3.2 Eq. 5](https://arxiv.org/abs/2502.11089)）：

$$
\mathbf{o}_t^* = \sum_{c \in \{\mathrm{cmp},\,\mathrm{slc},\,\mathrm{win}\}} g_t^c \cdot \mathrm{Attn}\bigl(\mathbf{q}_t,\, \tilde{K}_t^c,\, \tilde{V}_t^c\bigr)
$$

其中门控标量 $$g_t^c \in [0, 1]$$ 由当前输入特征经轻量 MLP 与 Sigmoid 生成。值得注意的是，NSA 为三个分支保留了**独立的 Key/Value 映射**（而非强制复用同一组 K/V 投影），专门用于隔绝局部模式与远距模式之间的梯度串扰与捷径学习（Shortcut Learning）。

### 1. 分支一：Token Compression（粗粒度全局扫描）

压缩分支把连续的历史键/值按块长 $$l$$、滑动步长 $$d$$ 切分为重叠时间块（论文默认 $$l = 32, d = 16$$，即 $$d < l$$ 以缓解块边界处的信息割裂），再用带块内位置编码的可学习 MLP $$\varphi$$ 把整块压缩成单个代表向量（[§3.3.1 Eq. 7](https://arxiv.org/abs/2502.11089)）：

$$
\tilde{K}_t^{\mathrm{cmp}} = \left\{\, \varphi\bigl(\mathbf{k}_{id+1 : id+l}\bigr) \;\middle|\; 0 \le i \le \left\lfloor \frac{t - l}{d} \right\rfloor \,\right\}
$$

$$\tilde{V}_t^{\mathrm{cmp}}$$ 同理。当 $$t = 65536, l = 32, d = 16$$ 时，整个 64K 上下文被压缩为 $$\lfloor (65536 - 32)/16 \rfloor + 1 = 4095$$ 个粗粒度 Token（约 $$t/d$$），不仅以低代价保留了全序列的宏观语义视野，更关键的是——**压缩分支在端到端反向传播中天然接收梯度**，迫使 $$\varphi$$ 学会把块内最关键的检索线索编码进压缩键里。

### 2. 分支二：Token Selection（复用压缩分数的硬件对齐块选择）

仅靠块级压缩会损失逐词精确细节（如代码标识符、精确数字、针捞海中的关键字符串），因此需要第二个分支按块召回原始细粒度 KV。这里 NSA 做了三步极妙的“零浪费”设计（[§3.3.2](https://arxiv.org/abs/2502.11089)）：

**第一步：直接复用压缩注意力分数推导选择块重要性**。压缩分支已经算出了注意力权重向量

$$
\mathbf{p}_t^{\mathrm{cmp}} = \mathrm{Softmax}\bigl(\mathbf{q}_t^\top \tilde{K}_t^{\mathrm{cmp}} / \sqrt{d_k}\bigr)
$$

（注：论文 Eq. 8 为书写简洁省略了标准缩放因子 $$1/\sqrt{d_k}$$）。设细粒度选择块大小为 $$l'$$（默认 $$l' = 64$$），满足 $$l \le l'$$、$$d \mid l$$ 且 $$d \mid l'$$。若 $$l' = l = d$$，则选择块分数直接等于压缩分数；在一般重叠配置（如 $$l = 32, d = 16, l' = 64$$）下，第 $$j$$ 个选择块覆盖区间 $$[j l' + 1,\; (j+1)l']$$，它包含 $$l'/d$$ 个长度为 $$d$$ 的子段，而每个子段恰好被 $$l/d$$ 个相邻压缩块覆盖。把覆盖该选择块的所有子段的压缩分数累加起来，按 0-indexed 记法精确写出就是：

$$
\mathbf{p}_t^{\mathrm{slc}}[j] = \sum_{m=0}^{l'/d - 1} \sum_{n=0}^{l/d - 1} \mathbf{p}_t^{\mathrm{cmp}}\!\left[\frac{l'}{d}\,j + m - n\right]
$$

（越界下标记为 0；论文 v1/v2 Eq. 9 的符号写法在下标方向上有微小记号约定差异，但物理本质完全一致——按压缩块与选择块的空间重叠步数加权聚合，例如 $$l = 32, d = 16, l' = 64$$ 时，内部选择块 $$j \ge 1$$ 恰好以权重 `[1, 2, 2, 2, 1]` 汇聚与其重叠的 5 个压缩块分数）。如此一来，既省去了单独跑一遍独立打分网络或 KL 辅助损失的开销，又通过压缩分支的端到端梯度间接训练出了高质量的块检索表征。

**第二步：GQA 组内求和强制一致选块（Eq. 10）**。为彻底消灭前文揭示的 GQA 并集访存爆炸，NSA 对同一 GQA 组内全部 $$H$$ 个 Query Head 的选择块分数直接求和：

$$
{\mathbf{p}_t^{\mathrm{slc}}}' = \sum_{h=1}^{H} \mathbf{p}_t^{\mathrm{slc},(h)}, \qquad \mathcal{I}_t = \left\{\, i \;\middle|\; \mathrm{rank}\bigl({\mathbf{p}_t^{\mathrm{slc}}}'[i]\bigr) \le n \,\right\}
$$

然后沿序列拼接 Top-$$n$$ 块内的全部原始细粒度 Token（默认 $$n = 16, l' = 64$$，含固定激活的 1 个起始块和 2 个局部块，共 $$n l' = 1024$$ 个 Token）。组内所有 $$H$$ 个 Query Head 看到**完全相同的 KV 块索引集合 $$\mathcal{I}_t$$**，并集大小严格锁死为 $$n$$！

### 3. 分支三：Sliding Window（剥离局部捷径）

在注意力训练中，局部依赖（邻近词搭配、语法局部性）收敛远快于长程依赖。如果把局部窗口和远距选择混在同一个 Softmax 分支里，模型很容易偷懒只学局部模式，导致压缩与选择分支梯度饥饿。NSA 因此将最近 $$w = 512$$ 个 Token 独立成第三条滑窗分支 $$\tilde{K}_t^{\mathrm{win}} = \mathbf{k}_{t-w:t}$$，让三条路径各自专职全局摘要、远距精查与局部上下文，再由门控 $$g_t^c$$ 动态合成。

### 4. 硬件对齐的 Triton Kernel：为什么不能照搬 FlashAttention 的 Query 分块

压缩分支与滑窗分支本身规则稠密，直接复用 [FlashAttention-2]({% post_url 2026-03-30-flashattention-2-parallelism-work-partitioning %}) 即可。真正的工程胜负手在于**选择分支的稀疏 Kernel**（[§3.4](https://arxiv.org/abs/2502.11089)）：

```text
标准 FlashAttention-2 分块视角（稀疏选择下失效）：
  SRAM 载入同一头的连续 B_q 个时间步 Query [t, t+1, ..., t+B_q-1]
  → 不同时间步 t 的选块集合 I_t 彼此错位 → HBM 需加载并集 ∪ I_t，带宽浪费！

NSA Group-Centric 分块视角（硬件与 GQA 严丝合缝）：
  Triton Grid 外循环：(序列位置 t, GQA 组 g)
  SRAM 载入单个位置 t 上整组 H 个 Query Heads：Q ∈ R^[H, d_k]（如 H=16 贴合 Tensor Core M 维）
  Inner Loop 按组共享索引 I_t 顺序搬入连续 KV 块：K ∈ R^[B_k, d_k], V ∈ R^[B_k, d_v] (B_k | l')
  → 每个 KV 块从 HBM 读一次，立即被组内全部 H=16 个头在 Tensor Core 上复用！
```

这个设计之所以优雅，是因为它一箭三雕地吃透了 GPU 硬件特性：

1. **以 GQA 组头数 $$H$$ 替代时间块 $$B_q$$ 填满 Tensor Core**：在 NSA 的 27B 架构中，64 个注意力头分为 4 个 GQA 组，每组恰好 $$H = 16$$ 个头——正好对齐 Tensor Core 矩阵乘指令的最小 M 维 tile，哪怕一次只处理 1 个时间步 $$t$$，也能打出高算术强度；
2. **连续块合并访存**：每个选择块长度 $$l' = 64$$ 是内核分块 $$B_k$$ 的整数倍（$$B_k \mid l'$$），HBM 每次读取的都是大块连续内存；
3. **跨 SM 负载均衡**：由于所有时间步选中的块数上界均为 $$n = 16$$，把 `(位置 t, 组 g)` 放到 Triton Grid 外循环后，每个 Thread Block 的内循环长度高度一致，避免稀疏计算常见的长尾 SM 空转。

算一笔解码期的访存硬账（NSA [§5.2 Table 4](https://arxiv.org/abs/2502.11089)）：在配置 $$l = 32, d = 16, l' = 64, n = 16, w = 512$$ 下，单步解码需要加载的等效 KV Token 数上界约为 $$s/d + n l' + w$$（精确压缩数为 $$\lfloor (s-l)/d \rfloor + 1$$）：

| 缓存长度 $$s$$ | Full Attention 读取 Token 数 | NSA 等效读取 Token 数（表 4 上界） | 解码期理论访存加速比 |
| --- | ---: | ---: | ---: |
| `8,192` | `8,192` | `512 + 1024 + 512 = 2,048` | **`4.0×`** |
| `16,384` | `16,384` | `1024 + 1024 + 512 = 2,560` | **`6.4×`** |
| `32,768` | `32,768` | `2048 + 1024 + 512 = 3,584` | **`9.1×`** |
| `65,536` | `65,536` | `4096 + 1024 + 512 = 5,632` | **`11.6×`** |

需要特别分清边界：表 4 中的 `11.6×` 是针对**解码期 Memory-bound 注意力层的理论 KV 访存缩减倍率**（而非包含 MoE 权重读取、通信与采样的整机端到端加速比）；而在 8×A100 上实测的 Triton Kernel 训练速度（与 Triton FlashAttention-2 公平对比，[§5.1](https://arxiv.org/abs/2502.11089)），64K 上下文下 NSA 拿到了实打实的 **`9.0×` 前向加速** 与 **`6.0×` 反向加速**。

## 三、Kimi MoBA：把 MoE 路由搬进注意力，零新增参数无缝切换

如果说 DeepSeek NSA 像一台“为稀疏从头重新设计的定制引擎”，那 Kimi MoBA 的设计哲学则恰好相反——它追求极致的**最小结构侵入（Less Structure）**，目标是在**不增删任何一个模型参数**的前提下，让已有 Transformer 能在 Full Attention 与块稀疏注意力之间无缝切换（[§1–§2](https://arxiv.org/abs/2502.13189)）。

### 1. 块切分、均值池化路由与两条因果铁律

把长度为 $$N$$ 的上下文均匀切成 $$n = N / B$$ 个连续块 $$I_i = [(i-1)B + 1,\; iB]$$。对任意查询向量 $$\mathbf{q}$$，MoBA 把每个历史 KV 块视为一个“专家”，通过查询与该块 Key 均值池化向量的内积计算亲和度分数，并套用 MoE 式 Top-$$k$$ 门控（[§2.2 Eq. 5–6](https://arxiv.org/abs/2502.13189)）：

$$
s_i = \bigl\langle \mathbf{q},\; \mathrm{mean\_pool}\bigl(\mathbf{K}[I_i]\bigr) \bigr\rangle, \qquad
g_i = \begin{cases} 1, & s_i \in \mathrm{Topk}(\{s_j\}_{j \in [n]},\, k) \\ 0, & \text{otherwise} \end{cases}
$$

为了严格守住自回归模型的因果律，MoBA 立下两条不可违背的路由规则：

1. **禁止路由到未来块**：凡是结束位置大于当前查询位置 $$\mathrm{pos}(\mathbf{q}) < i \cdot B$$ 的块（包括尚未结束的当前块及所有未来块），强制置 $$s_i = -\infty, g_i = 0$$，不参与历史 Top-$$k$$ 竞争；
2. **强制命中当前块并施加因果掩码**：为什么不能用均值池化给当前块打分？因为对整块做 `mean_pool` 会把当前块里排在 $$\mathbf{q}$$ 后面的未来 Token 混进平均值造成信息泄漏！因此 MoBA 规定每个 Token **无条件**路由到自己所在的当前块（类比 DeepSeekMoE 中的**共享专家 Shared Expert**），块内使用标准下三角因果掩码；其余 $$k - 1$$ 个名额再从严格已完结的历史块中按 Top-$$(k-1)$$ 选出（注意论文记法里 `top-k = 3` 包含当前块在内，即最多 2 个历史块 + 1 个当前块，因此在 8K 序列、$$B = 512, k = 3$$ 下最大稀疏率为 $$1 - \frac{512 \times 3}{8192} = 81.25\%$$，在 32K 下达到 $$95.31\%$$）。

更妙的是，滑动窗口注意力（SWA）和 Attention Sink 都可以看作 MoBA 的特例：前者等价于门控永远只选最近若干块，后者等价于永远固定选首块加最近块；而 MoBA 允许每个查询动态挑块，表达能力严格包络静态稀疏模式。

### 2. MoE 风格的重排执行与 Online Softmax 融合

MoBA 怎样在训练与 Prefill 阶段把块稀疏高效映射到 GPU？论文 [§2.3 Algorithm 1](https://arxiv.org/abs/2502.13189) 给出了一个把 MoE 调度与 FlashAttention-varlen 拼在一起的五步流水：

1. **门控路由**：计算 $$\bar{\mathbf{K}} = \mathrm{mean\_pool}(\mathbf{K}, B) \in \mathbb{R}^{n \times h \times d}$$ 与块分数矩阵 $$\mathbf{S} = \mathbf{Q}\bar{\mathbf{K}}^\top \in \mathbb{R}^{N \times h \times n}$$，叠加因果掩码取 Top-$$k$$，得到稀疏的 Query → KV 块映射矩阵 $$\mathbf{G}$$；
2. **路径拆分**：把“当前块自注意力”与“历史块稀疏注意力”拆成两路独立算子——前者按固定块内做 `flash_attention_varlen(..., causal=True)`；
3. **按目标 KV 块重排 Query（MoE Token Permutation）**：把所有路由到同一个历史 KV 块 $$I_i$$ 的 Query 聚拢到连续内存段里，批量送入 `flash_attention_varlen(..., causal=False)`——于是每个历史 KV 块只需加载一次，就能被成百上千个命中它的 Query 在 Tensor Core 上成批消费；
4. **还原顺序并用 Online Softmax 精确合并**：把历史块输出散射回原序列顺序，利用 FlashAttention 返回的局部输出与 log-sum-exp 统计量做标准 Online Softmax 合并，得到与一次性拼接计算严格等价的精确结果。

### 3. 零参红利：阶段混合与层级混合训练

因为 MoBA 不引入任何额外投影矩阵，Full Attention 和 MoBA 共享 **100% 相同的权重张量**。Kimi 团队在论文 [§3.2](https://arxiv.org/abs/2502.13189) 挖掘出了两项极具工程价值的混合策略：

- **阶段混合（Stage-wise Hybrid）**：预训练前 90% Token 用 MoBA 省算力，最后 10% Token 切回 Full Attention。实验（1.5B, 32K, $$B = 2048, k = 3$$）表明切换瞬间**几乎没有 Loss Spike**，且最终长尾位置 LM Loss 与全程 100% Full Attention 几乎重合；
- **层级混合（Layer-wise Hybrid for SFT）**：纯 MoBA 在监督微调（SFT）中容易掉点，作者分析根源在于 SFT 的 **Prompt Loss Masking**——Prompt 部分不计入损失，梯度只从少量 Response Token 反向回传，稀疏路由会阻断梯度流回全上下文。把模型**最后 3 层**（Llama-3.1-8B 共 32 层中留最后 3 层 Full Attention，其余 29 层用 MoBA）切回全注意力后，SFT 损失显著下降。

### 4. 复杂度边界与均值池化的致命反例

但把 MoBA 放到显微镜下做数学审视，有两处边界必须心里有数：

1. **路由矩阵仍隐含 $$O(N^2 d / B)$$ 复杂度**：虽然稀疏注意力部分把每步 Token 计算降为 $$O(N \cdot k B \cdot d)$$，但计算 $$\mathbf{S} = \mathbf{Q}\bar{\mathbf{K}}^\top$$ 需要把全部 $$N$$ 个查询与 $$n = N / B$$ 个块均值做内积，算力为 $$O(N^2 d / B)$$。当块大小 $$B$$ 固定、序列长度 $$N$$ 持续增长时，两项算力的交叉拐点发生在：

   $$
   \frac{N^2}{B} = N \cdot k B \iff N^* = k B^2
   $$

   例如 $$B = 512, k = 3$$ 时拐点在 $$N^* = 786{,}432$$（约 786K），超过此长度后路由打分反而比稀疏注意力本身更贵；在 Llama-8B-1M-MoBA 的配置（$$B = 4096, k = 12$$）下拐点推远到 ~201M；而论文 10M 长度扩展测试则是固定总块数 $$n = 64$$、让 $$B = N/64$$ 随 $$N$$ 线性放大，保持恒定 `95.31%` 稀疏率，此时总复杂度仍是 $$O(N^2 d)$$ 但常数项大幅缩小，在 10M 上下文实测出 **`16×`** 注意力加速。
2. **无参 `mean_pool` 的向量抵消盲区**：如果一个大小为 $$B$$ 的历史块里藏着 1 个与查询高度匹配的“关键针” Key（例如精确点积 `+10`），而块内其余 $$B - 1$$ 个背景 Key 在查询方向上的投影之和恰好略呈负值或与关键针相互抵消，整块均值 $$\bar{\mathbf{k}}_i$$ 与 $$\mathbf{q}$$ 的内积就会被拉回 0 甚至负数——路由器直接漏选该块！这也解释了为什么 MoBA [§3.1 消融实验](https://arxiv.org/abs/2502.13189) 发现：在固定 75% 稀疏率下，**细粒度切块**（把 32K 从 `8 块选 2` 细化到 `64 块选 16` 或 `128 块选 32`）能让验证集 LM Loss 稳定下降 **`1e-2`**——块越细，单条关键 Key 被背景均值稀释抵消的概率越低。

## 四、NSA vs MoBA：两种原生稀疏哲学的深度横评

把两篇同期重磅论文摆在同一张架构表上对比，二者在“原生训练”与“工程取舍”上的分野一目了然：

| 对比维度 | DeepSeek NSA (`arXiv:2502.11089v2`) | Kimi MoBA (`arXiv:2502.13189v1`) |
| --- | --- | --- |
| **设计哲学** | 三分支分层原生重构（压缩 + 选择 + 滑窗） | “少结构” MoE 块路由，零新增可训练参数 |
| **新增参数与兼容性** | 新增压缩 MLP $$\varphi$$、独立分支 K/V 与门控 $$g_t^c$$；需原生预训练 | **0 新增参数**；可直接从稠密预训练权重继续训练并按层/阶段自由切换 |
| **块重要性打分机制** | 复用压缩分支 Softmax 权重 $$\mathbf{p}_t^{\mathrm{cmp}}$$ 并按空间重叠映射（梯度通过压缩分支端到端回传） | 无参 `mean_pool(K)` 与 $$\mathbf{q}$$ 点积（路由离散不可微，依赖 Q/K 隐式适配） |
| **局部上下文处理** | 独立滑窗分支（$$w = 512$$）+ 独立 K/V，防局部捷径学习 | 强制命中当前块（$$B = 512\text{–}4096$$）+ 块内因果掩码（类 Shared Expert） |
| **GQA 硬件对齐策略** | **显式组内求和选块（Eq. 10）** + Group-Centric Triton Kernel，保证组内零并集膨胀 | 按 Head 独立路由 + MoE 风格 Query 重排调用 `flash_attention_varlen` |
| **解码（Decode）加速** | **核心强项**：64K 理论访存降为 `5,632 / 65,536`（**`11.6×`**） | 评测（Llama-8B-1M-MoBA §3.3）采用 **Prefill 用 MoBA、生成阶段切回 Full Attention**，主攻超长训练与 Prefill |
| **论文实测关键成绩** | 27B MoE（3B 激活）270B tok 预训练：通用 9 项均分 `0.456` vs `0.443`；LongBench `0.469` vs `0.437`；AIME 24（16k）`0.146` vs `0.092`；64K Triton 训练前向 `9.0×` / 反向 `6.0×` | Llama-3.1-8B 扩至 1M（后 3 层 Full）：RULER@128K `0.7818` vs `0.7849`；LongBench@32K `0.4828` vs `0.4821`；1M Prefill 注意力提速 **`6.5×`**，10M 恒定稀疏提速 **`16×`** |

一张表就能看出两家团队面对的不同约束：

- 如果你要从头预训练新一代长思维链模型，且线上既有超长 Prefill 又有数万 Token 深度思考 Decode（Memory-bound 是命门），**NSA 的“组共享块选择 + 三分支解耦”是直击解码显存墙的完整答案**；
- 如果你手里已经有一座训好的稠密基座（如 Llama-3.1 或自家基础模型），希望低成本把它继续预训练推向 1M 上下文并大幅砍掉长文本训练与 Prefill 成本，同时保留 SFT 末层切回全注意力的安全退路，**MoBA 的零参无缝切换极具工程亲和力**。

## 五、可执行 CPU 算例：量化验证 NSA 三分支、GQA 并集爆炸与 MoBA 边界反例

下面这段可在本地 CPU 上直接运行的 JavaScript 算例，依次数值验证本文最核心的四条数学与系统结论（仅做算法公式与小规模数值校验，不替代真实 A100/H100 GPU Kernel 基准测试）：

1. **NSA 三分支访存与重叠映射校验**：复现 NSA 表 4 在 `8K / 16K / 32K / 64K` 下的解码等效 Token 读取量与理论加速比，同时对比精确压缩计数 $$\lfloor (s-l)/d \rfloor + 1$$、计算因果 Prefill 相对全注意力的有效 Token 对计算缩减比，并验证 $$l = 32, d = 16, l' = 64$$ 时压缩分数到选择块分数的精确空间重叠核 `[1, 2, 2, 2, 1]`；
2. **GQA 组内共享 vs 独立选块访存膨胀**：量化验证 $$M = 1024, H = 16, n = 16$$ 时，独立选块的解析期望并集（`228.08` 块，**`14.26×`** 访存膨胀）与具体确定性选块案例，直观揭示算术强度坍缩；
3. **MoBA 复杂度拐点验证**：校验固定块大小下的稀疏率公式（`81.25%` @ 8K、`95.3125%` @ 32K；`62.5%` @ 128K、`95.3125%` @ 1M）及路由成本 $$N/B$$ 反超稀疏注意力 $$kB$$ 的精确拐点 $$N^* = k B^2$$；
4. **MoBA `mean_pool` 向量抵消反例与细粒度切块修复**：构造真实 Key 矩阵，证明整块 `mean_pool` 会在精确 Softmax 权重 `>99%` 集中于块 A 的情况下误选块 B 漏掉关键针，而将块长从 $$B = 8$$ 细分为 $$B = 2$$ 后立刻以 `100%` 召回救回关键针。

<!-- example: nsa-moba-core -->
```javascript
// 1) NSA three-branch decode KV traffic (Table 4), causal prefill pair reduction, & Eq. (9) overlap map
function analyzeNsaBudget({ seqLen, l = 32, d = 16, lPrime = 64, n = 16, w = 512 }) {
  const exactCmp = seqLen >= l ? Math.floor((seqLen - l) / d) + 1 : 0;
  const table4Cmp = Math.floor(seqLen / d);
  const slcTokens = Math.min(seqLen, n * lPrime);
  const winTokens = Math.min(seqLen, w);
  const table4Total = table4Cmp + slcTokens + winTokens;
  const exactTotal = exactCmp + slcTokens + winTokens;

  // Causal prefill effective QK pairs across t = 1..seqLen (sum over positions)
  const fullCausalPairs = (seqLen * (seqLen + 1)) / 2;
  let nsaCausalPairs = 0;
  for (let t = 1; t <= seqLen; t += 1) {
    const cmpT = t >= l ? Math.floor((t - l) / d) + 1 : 0;
    const slcT = Math.min(t, n * lPrime);
    const winT = Math.min(t, w);
    nsaCausalPairs += cmpT + slcT + winT;
  }

  return {
    seqLen,
    table4Total,
    exactTotal,
    decodeSpeedupTable4: Number((seqLen / table4Total).toFixed(2)),
    prefillPairReduction: Number((fullCausalPairs / nsaCausalPairs).toFixed(2)),
  };
}

function mapCmpToSlcScores(pCmp, { l = 32, d = 16, lPrime = 64, numSlcBlocks }) {
  const stridePerSlc = lPrime / d;
  const overlapWidth = l / d;
  const pSlc = new Array(numSlcBlocks).fill(0);
  for (let j = 0; j < numSlcBlocks; j += 1) {
    let acc = 0;
    for (let m = 0; m < stridePerSlc; m += 1) {
      for (let nIdx = 0; nIdx < overlapWidth; nIdx += 1) {
        const cmpIdx = stridePerSlc * j + m - nIdx;
        if (cmpIdx >= 0 && cmpIdx < pCmp.length) {
          acc += pCmp[cmpIdx];
        }
      }
    }
    pSlc[j] = acc;
  }
  return pSlc;
}

const nsaTable4Sweep = [8192, 16384, 32768, 65536].map(seqLen => analyzeNsaBudget({ seqLen }));

// Verify exact overlap kernel weights for selection block j = 1 ([65..128]) when l=32, d=16, l'=64
const nsaOverlapKernelJ1 = (() => {
  const weights = [];
  for (let cmpIdx = 0; cmpIdx < 10; cmpIdx += 1) {
    const unit = new Array(10).fill(0);
    unit[cmpIdx] = 1;
    weights.push(mapCmpToSlcScores(unit, { l: 32, d: 16, lPrime: 64, numSlcBlocks: 3 })[1]);
  }
  return weights; // Expected: [0, 0, 0, 1, 2, 2, 2, 1, 0, 0]
})();

// 2) GQA Group-Shared (NSA Eq. 10) vs Independent Per-Head Selection (Quest-style) KV Traffic
function compareGqaSelection({ totalBlocks = 1024, headsPerGroup = 16, topN = 16 }) {
  // Analytical expected union under independent uniform top-N draws per head:
  // E[|U|] = M * (1 - (1 - n / M)^H)
  const expectedIndependentUnion = totalBlocks * (1 - Math.pow(1 - topN / totalBlocks, headsPerGroup));

  // Deterministic concrete workload: all 16 heads share 4 sink/local blocks [0..3],
  // while each head's remaining 12 retrieved blocks shift by 6 blocks per head (50% adjacent overlap).
  const unionSet = new Set();
  for (let h = 0; h < headsPerGroup; h += 1) {
    for (let s = 0; s < 4; s += 1) unionSet.add(s);
    const start = 4 + h * 6;
    for (let r = 0; r < topN - 4; r += 1) unionSet.add((start + r) % totalBlocks);
  }
  const concreteUnionBlocks = unionSet.size;

  return {
    nsaSharedBlocks: topN,
    expectedIndependentUnion: Number(expectedIndependentUnion.toFixed(2)),
    expectedTrafficInflation: Number((expectedIndependentUnion / topN).toFixed(2)),
    concreteUnionBlocks,
    concreteTrafficInflation: Number((concreteUnionBlocks / topN).toFixed(2)),
    arithmeticIntensityRetention: Number((topN / concreteUnionBlocks).toFixed(4)),
  };
}

const gqaComparison = compareGqaSelection({ totalBlocks: 1024, headsPerGroup: 16, topN: 16 });

// 3) MoBA sparsity, causal work, and routing-vs-attention crossover N* = k * B^2
function analyzeMobaComplexity({ seqLen, blockSize, topK }) {
  const numBlocks = seqLen / blockSize;
  const maxSparsity = 1 - (blockSize * topK) / seqLen;
  const routingPairsPerQuery = numBlocks; // Q * mean_pool(K)^T has n = N / B scores per query
  const sparsePairsPerQuery = Math.min(seqLen, topK * blockSize);
  const crossoverSeqLen = topK * blockSize * blockSize;

  // Exact causal MoBA attention pairs (current block causal + up to topK-1 past full blocks)
  // plus routing dot-products (only against strictly past completed blocks: block index b has b past blocks)
  let exactAttentionPairs = 0;
  let exactRoutingPairs = 0;
  for (let b = 0; b < numBlocks; b += 1) {
    const pastBlocks = Math.min(b, topK - 1);
    exactAttentionPairs += (blockSize * (blockSize + 1)) / 2 + blockSize * (pastBlocks * blockSize);
    exactRoutingPairs += blockSize * b;
  }
  const fullCausalPairs = (seqLen * (seqLen + 1)) / 2;

  return {
    seqLen,
    blockSize,
    topK,
    maxSparsityPct: Number((maxSparsity * 100).toFixed(2)),
    routingShareOfWorkPct: Number(
      ((routingPairsPerQuery / (routingPairsPerQuery + sparsePairsPerQuery)) * 100).toFixed(2),
    ),
    crossoverSeqLen,
    totalSpeedupVsFull: Number((fullCausalPairs / (exactAttentionPairs + exactRoutingPairs)).toFixed(2)),
  };
}

const mobaConfigs = [
  analyzeMobaComplexity({ seqLen: 8192, blockSize: 512, topK: 3 }),
  analyzeMobaComplexity({ seqLen: 32768, blockSize: 512, topK: 3 }),
  analyzeMobaComplexity({ seqLen: 131072, blockSize: 4096, topK: 12 }),
  analyzeMobaComplexity({ seqLen: 1048576, blockSize: 4096, topK: 12 }),
];

// 4) MoBA mean-pool cancellation counterexample & fine-grained segmentation rescue
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i += 1) s += a[i] * b[i];
  return s;
}

function meanPool(vecs) {
  const dim = vecs[0].length;
  const out = new Array(dim).fill(0);
  for (const v of vecs) {
    for (let i = 0; i < dim; i += 1) out[i] += v[i] / vecs.length;
  }
  return out;
}

const mobaCounterexample = (() => {
  const q = [2.0, 0.0, 0.0, 0.0]; // scale = 1 / sqrt(4) = 0.5
  const scale = 1 / Math.sqrt(q.length);

  // Block A (size B = 8): 1 exact needle key [8,0,0,0] (dot = 16, scaled logit = 8.0)
  // buried among 7 mildly anti-aligned distractor keys [-1.2, ...] so mean_pool cancels out!
  const blockA = [
    [8.0, 0.0, 0.0, 0.0],
    [-1.2, 0.4, 0.0, 0.0],
    [-1.2, -0.4, 0.0, 0.0],
    [-1.2, 0.0, 0.4, 0.0],
    [-1.2, 0.0, -0.4, 0.0],
    [-1.2, 0.0, 0.0, 0.4],
    [-1.2, 0.0, 0.0, -0.4],
    [-1.2, 0.1, -0.1, 0.0],
  ];
  // Block B (size B = 8): 8 uniformly weak background keys [0.5, ...] (dot = 1.0, scaled logit = 0.5)
  const blockB = Array.from({ length: 8 }, (_, i) => [0.5, (i % 2 ? 0.2 : -0.2), 0.0, 0.0]);

  const allKeys = [...blockA, ...blockB];
  const logits = allKeys.map(k => dot(q, k) * scale);
  const maxL = Math.max(...logits);
  const exps = logits.map(z => Math.exp(z - maxL));
  const sumExp = exps.reduce((a, b) => a + b, 0);
  const exactNeedleWeight = exps[0] / sumExp;

  // Coarse MoBA (B = 8, top-1): compares mean_pool(blockA) vs mean_pool(blockB)
  const coarseScoreA = dot(q, meanPool(blockA));
  const coarseScoreB = dot(q, meanPool(blockB));
  const coarsePickedBlock = coarseScoreA >= coarseScoreB ? 'A' : 'B';

  // Fine-grained MoBA (B = 2, top-1): splits the 16 keys into 8 sub-blocks of size 2
  const fineScores = [];
  for (let b = 0; b < 8; b += 1) {
    fineScores.push(dot(q, meanPool(allKeys.slice(b * 2, b * 2 + 2))));
  }
  const bestFineBlock = fineScores.reduce((best, val, idx) => (val > fineScores[best] ? idx : best), 0);

  return {
    exactNeedleWeight: Number(exactNeedleWeight.toFixed(6)),
    coarseScoreA: Number(coarseScoreA.toFixed(3)),
    coarseScoreB: Number(coarseScoreB.toFixed(3)),
    coarsePickedBlock,
    fineBestBlockIndex: bestFineBlock,
    fineNeedleScore: Number(fineScores[0].toFixed(3)),
    fineRescuedNeedle: bestFineBlock === 0,
  };
})();
```

把这四组本地 CPU 算例（纯粹验证代数关系与机制边界，不代表真实 GPU 吞吐实测）展开核对，每一个数字都直接印证了前文的架构推导：

1. **NSA 三分支预算与重叠映射**：在 `l = 32, d = 16, l' = 64, n = 16, w = 512` 下，表 4 上界给出 `8K → 2,048 (4.00×)`、`16K → 2,560 (6.40×)`、`32K → 3,584 (9.14×)`、`64K → 5,632 (11.64×)`（与论文表 4 报告的 `4× / 6.4× / 9.1× / 11.6×` 精确吻合，且精确计数 `exactTotal` 仅比表 4 上界少 1 个压缩 Token）；从因果 Prefill 有效计算对数看，64K 下相对全注意力缩减达 **`9.17×`**（与论文 Triton 前向实测 `9.0×` 高度同量级）。同时，压缩索引到第 1 个内部选择块 $$j = 1$$（覆盖 Token `65..128`）的映射核精确输出 **`[0, 0, 0, 1, 2, 2, 2, 1, 0, 0]`**，与物理块重叠步数严丝合缝。
2. **GQA 组内共享的生死线**：在 `1024` 个选择块、每组 `16` 个 Query Head、每头选 `16` 块的配置下，独立选块的随机期望并集高达 **`228.08` 块**（**`14.26×`** 访存膨胀）；即便在更保守的确定性半重叠场景（所有头共享 4 个局部/起始块、其余 12 块相邻头有 50% 重叠）里，组并集仍涨到 **`106` 块**（**`6.63×`** 访存膨胀），直接把算术强度压低到组共享方案的 **`15.09%`**。NSA 的组内求和约束（Eq. 10）正是用极轻的算法限制换回了整整一个数量级的 HBM 带宽。
3. **MoBA 复杂度拐点**：在 `B = 512, top-k = 3` 下，8K 和 32K 的最大稀疏率分别为 **`81.25%`** 与 **`95.31%`**，精确因果总计算（含路由项）在 32K 相对全注意力缩减 **`12.72×`**，但路由项 $$N/B$$ 会在 **`N* = 786,432`** 处反超稀疏注意力项；换用 Llama-8B-1M-MoBA 的大块配置 `B = 4096, top-k = 12` 后，128K 稀疏率 `62.50%`、1M 稀疏率 `95.31%`，1M 长度下路由打分仅占每查询计算对数的 **`0.52%`**，理论总计算缩减达 **`11.35×`**（对应论文 1M 实测 `6.5×` 墙钟提速，差值主要来自重排、在线 Softmax 合并与访存开销）。
4. **`mean_pool` 抵消反例与细粒度修复**：在构造的 16-Key 算例中，块 A 首位的关键针占据了精确 Softmax 注意力总权重的 **`99.49%`**，但由于块内其余 7 个背景 Key 均值略偏负，整块均值点积被抵消成 **`-0.100`**，反而输给了背景块 B 的 **`+1.000`**——粗粒度 `B = 8` 的 MoBA 路由器干脆选了块 B、把关键针彻底丢弃！而只要把块长细分为 `B = 2`，包含关键针的首个子块均值点积立刻回升到 **`+6.800`**，以绝对第一名被精准召回。这用 20 行代码直观揭示了为什么 MoBA 必须配合细粒度切块、且在超长精查任务中对块大小极为敏感。

## 六、工程落地边界与选型清单

原生稀疏注意力把长上下文的算力与带宽砍掉了一个数量级，但落进真实训练和推理系统前，仍需看清四道工程边界：

1. **短序列开销与盈亏平衡点**：当序列长度小于 ~4K–8K 时，NSA 的三分支并行计算与门控聚合、MoBA 的路由打分与 Query 重排都会带来不可忽略的固定开销；真正拉开绝对差距的是 **16K–1M 长上下文**。
2. **训练基础设施改造成本**：NSA 要求自研/接入 GQA 组中心稀疏前反向 Triton Kernel（社区已有如 `fla-org/native-sparse-attention` 等参考实现），且必须端到端预训练才能发挥最大威力；MoBA 则高度复用现有 `flash_attention_varlen`，对已有稠密基座的继续预训练与长上下文扩展（Continual Pretraining）改造成本低得多。
3. **SFT 与 RL 阶段的梯度稀疏性**：如 MoBA 论文实证，SFT 中 Prompt Token 被 Loss Mask 遮蔽后，纯稀疏层容易出现梯度传播不足，保留顶层若干 Full Attention 层（如最后 3 层）几乎是必选稳压器；NSA 在 DeepSeek-R1 蒸馏长思维链 SFT（AIME 24）上之所以表现优异，得益于压缩分支全程保持对全上下文的可微全局视野。
4. **KV Cache 容量本身并未归零**：这一点极易混淆——无论 NSA 还是 MoBA，虽然每步解码/预填充只**读取**极少量 KV 块（大幅削减 HBM 带宽与 FLOPs），但因为不同查询步会动态挑选不同的历史块，**原始细粒度 KV Cache 仍需完整存放在显存或分层缓存池里以备随时召回**！要想进一步把长上下文的 KV **显存容量**也压下来，就需要把原生稀疏与 MLA 低秩压缩、量化，或者转向混合线性注意力（Hybrid Linear Attention）结合起来。

## 七、小结

回顾 `attention-long-context` 系列一路走来的脉络：

- [FlashAttention]({% post_url 2026-03-10-FlashAttention原理与实现详解 %}) 与 [FlashAttention-2]({% post_url 2026-03-30-flashattention-2-parallelism-work-partitioning %}) 把精确注意力的片上 IO 做到了极致，但没有改写 $$O(L^2)$$ 算力与 $$O(L)$$ 解码读取的渐近律；
- [SnapKV]({% post_url 2026-05-13-snapkv-observation-window-kv-selection %}) 等推理期剪枝证明了注意力的内在稀疏性，却受限于“不进预训练、难对齐 GQA 硬件”的天花板；
- **NSA 与 MoBA** 共同标志着长上下文注意力进入**原生稀疏时代**：NSA 用“压缩 + 选择 + 滑窗”三分支加 GQA 组中心 Kernel 走出了训练、预填充、解码全生命周期硬件对齐的新架构路线；MoBA 用“零新增参数的 MoE 块路由 + 无缝切换”走出了低成本演进既有稠密基座的务实路线。

两条路都指向同一条底层的系统铁律：**在现代 GPU 上，任何不贴合连续块访存、Tensor Core 分块维度与 GQA 共享拓扑的稀疏算法，都只是纸面 FLOPs 幻觉；只有把硬件约束写进预训练算子本身，稀疏性才能真正兑现为更强的长程推理能力与数量级的真实提速。**

## 参考资料

1. Jingyang Yuan, Huazuo Gao, Damai Dai, et al. (DeepSeek-AI). *Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention* (`arXiv:2502.11089v2`, Feb 2025). <https://arxiv.org/abs/2502.11089>
2. Enzhe Lu, Zhejun Jiang, Jingyuan Liu, et al. (Moonshot AI / Kimi). *MoBA: Mixture of Block Attention for Long-Context LLMs* (`arXiv:2502.13189v1`, Feb 2025). <https://arxiv.org/abs/2502.13189>
3. Moonshot AI MoBA 官方开源实现：<https://github.com/MoonshotAI/MoBA>
4. Flash Linear Attention 社区 NSA Triton 实现参考：<https://github.com/fla-org/native-sparse-attention>
