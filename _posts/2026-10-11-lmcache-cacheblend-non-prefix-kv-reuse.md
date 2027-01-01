---
layout: post
title: "LMCache 与 CacheBlend：打破前缀限制的跨引擎 KV Cache 复用"
subtitle: "从多级持久化 KV 存储层到非前缀选择性重算，破解 RAG 与多文档拼装的 TTFT 瓶颈"
date: 2026-10-11
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: kv-cache-memory
series_order: 55
technology_year: 2025
tags: [KV Cache, LLM推理, 分布式推理]
---

在 KV Cache 管理演进的前半程，推理系统主要解决的是“单机显存内的空间浪费与前缀共享”：[PagedAttention]({% post_url 2026-02-15-PagedAttention与vLLM内存管理 %}) 用分页消除了显存碎片，[RadixAttention]({% post_url 2026-03-24-SGLang与RadixAttention详解 %}) 用前缀树实现了单引擎内的无损前缀复用，而 [Mooncake]({% post_url 2026-06-25-mooncake-kv-cache-centric-disaggregated-serving %}) 与 [NIXL]({% post_url 2026-07-28-nixl-kv-connector-disaggregated-transfer %}) 开始把 KV Cache 推向跨节点池化与分离式传输。

但在企业级 RAG（检索增强生成）、长文档问答与多轮对话的真实线上流量中，上述方案依然撞上了两堵硬墙：

1. **前缀墙（Prefix Constraint）**：vLLM 自动前缀缓存（APC）与 SGLang RadixAttention 都要求**从第 0 个 token 起完全一致**才能命中。而在 RAG 中，每次用户提问都会从向量库召回多段文档 `[Doc B, Doc A, Doc C]` 并拼装成 Prompt——即便每段文档此前都被计算过无数次，只要排序变化或前方插入了不同模板，从第 1 块起前缀树就会分叉，命中率骤降，被迫退化回昂贵的全量 Prefill。
2. **容量与引擎隔离墙（Capacity & Engine Silo）**：生产环境的活跃 KV 工作集早已远超单卡 HBM 容量，必须下沉到 CPU DRAM、本地 NVMe SSD 乃至远端共享存储并跨实例共享。但直接把 PagedAttention 切碎的 `16–64 KB` 小页搬出 GPU 会导致 PCIe 与 RDMA 带宽严重塌缩，同时 vLLM、SGLang 等引擎迭代极快，紧耦合的补丁极易失效。

来自芝加哥大学与 Tensormesh 团队的两项紧密衔接的工作共同击穿了这两堵墙：**CacheBlend**（EuroSys ’25 最佳论文，`arXiv:2405.16444v3`）通过**非前缀选择性重算（Selective KV Recomputation）**与层间计算/I/O 流水线，在重算约 15% 高偏差 token 的代价下恢复跨块注意力，打破前缀约束；**LMCache**（`arXiv:2510.09665v2`，2026 年 7 月技术报告）则把这套理念工程化为**跨引擎、多级持久化的开源 KV 缓存数据层**，通过块级批量搬运、标准化 KV Connector 与全局 Controller API，让 CacheBlend 与前缀缓存真正落地到 vLLM、SGLang、NVIDIA Dynamo 与 llm-d 生产栈中。

本文沿着“**前缀缓存失效与直接拼接失真的数学根因 → CacheBlend 选择性重算与流水线掩蔽 → LMCache 块聚合、零拷贝与解耦接口 → 可复现 CPU 算例 → 实测收益与工程边界**”的脉络，完整拆解这套非前缀、跨引擎 KV 复用架构。

## 一、为什么前缀缓存与直接拼接都在 RAG 中失效

在剖析解法之前，必须先从 Transformer 因果注意力的物理机制出发，分清“前缀复用”与“非前缀复用”之间的本质鸿沟。

### 1. 前缀缓存的无损边界与 RAG 失配

给定由 $$M$$ 个文本块拼接而成的输入序列 $$X = [C_1, C_2, \dots, C_M, Q]$$，在标准因果自注意力（Causal Self-Attention）中，位置 $$j$$ 的键值向量 $$K_i[j], V_i[j]$$ 仅依赖前置 token $$0, \dots, j$$。因此只要两段请求共享完全相同的前缀 $$C_1$$，复用 $$C_1$$ 的 KV Cache 在数学上与全量 Prefill **零误差等价**。

但在多文档 RAG（尤其是 LangChain / LlamaIndex 默认的 `stuff` 拼装模式）中，回答一个多跳问题往往需要同时拼入多段独立检索出的文档块。CacheBlend 论文（§3.2）在 MuSiQue 与 2WikiMQA 上的统计表明，单块上下文的 F1 明显不足，引入多段文档块才能显著提升回答质量。一旦新查询检索出 `[Doc B, Doc A, Doc C]` 而历史缓存的是 `[Doc A, Doc B, Doc C]`，传统前缀缓存至多只能复用公共系统提示词（甚至完全未命中），后续文档块全部需要重新执行代价随序列长度超线性增长的 Prefill。

更棘手的是，LMCache 论文（§9 生产实践）指出，即便在非 RAG 的长对话场景中，工业界广泛使用的**滑动窗口上下文截断（Context Truncation）**也会因为裁掉头部旧 token 而破坏整个序列的前缀哈希对齐，使线上前缀缓存命中率直接腰斩。

### 2. 直接拼接非前缀 KV 的双重失真

为了绕开前缀约束，早期的 **Prompt Cache**（MLSys 2024，`arXiv:2311.04934`）提出了全量 KV 复用（Full KV Reuse / Modular Caching）：提前单独计算各文本块的 KV Cache，推理时调整位置编码后直接拼接。然而把单独预计算（起始位置为 $$0$$）的块 $$C_m$$ 拼接到新偏移位置 $$\Delta p_m$$ 后，会引入两类截然不同的误差：

1. **相对位置编码相位偏移（可精确无损恢复）**：对于现代主流的旋转位置编码 [RoPE]({% post_url 2026-01-06-rope-relative-position-context-extension %})，位置 $$p$$ 的键向量为 $$k_p = R_{\Theta, p}\,W_K h$$，其中 $$R_{\Theta, p}$$ 是由各二维子空间旋转块 $$\begin{pmatrix}\cos(p\theta_t) & -\sin(p\theta_t)\\ \sin(p\theta_t) & \cos(p\theta_t)\end{pmatrix}$$ 构成的块对角正交矩阵，满足群同态性质 $$R_{\Theta, \Delta p}\,R_{\Theta, p_{\text{old}}} = R_{\Theta, p_{\text{old}} + \Delta p}$$。因此 CacheBlend（§4.3 脚注 3 与附录 A）指出，只需对预计算的键向量 $$k_{\text{pre}}$$ 做一次 $$O(d)$$ 复杂度的相对旋转（Value 向量不含 RoPE，无需旋转）：

$$
k_{\text{rot}} = R_{\Theta, \Delta p}\,k_{\text{pre}}
$$

即可在单层输入相同的前提下**严格精确地恢复**新位置的 RoPE 相位，而无需像早期 Prompt Cache 那样靠 dummy prefix 预先为多个偏移重复烘焙多份 KV。

2. **跨块交叉注意力缺失（不可仅靠旋转修复）**：即便 RoPE 位置已精确对齐，块 $$C_m$$ 单独预计算时根本不知道前面拼了 $$C_1, \dots, C_{m-1}$$。在 **第 0 层（0-indexed 首层）**，输入仅为词嵌入，RoPE 校准后的 $$K_0, V_0$$ 与全量 Prefill 严格一致；但第 0 层输出隐藏状态 $$h_1[j]\ (j \in C_m)$$ 因为缺少了对前置块 $$C_1, \dots, C_{m-1}$$ 的注意力聚合（Cross-Chunk Attention），在进入 **第 1 层及后续深层** 时，误差通过 $$W_K, W_V$$ 投影与残差流逐层放大。

CacheBlend 论文（§3.3 图 3–4）举了一个直观的例子：把梅西与 C 罗各自的世界杯进球统计作为两段独立文本块拼在“梅西比 C 罗多进几个球”之前。单独预计算并直接拼接 KV 后，由于第二块从未在隐状态中建立与第一块的跨块注意力，末尾查询 token 面对的前向注意力矩阵出现严重畸变，模型最终开始胡言乱语。用论文 §4.1 的形式化定义，这种失真可分解为逐 token 的 **KV 偏差** 与逐层的 **前向注意力偏差**：

$$
\Delta_{\text{kv}}\!\left(KV_i,\, KV_i^{\text{full}}\right)[j] = \bigl\lVert KV_i[j] - KV_i^{\text{full}}[j]\bigr\rVert_1, \qquad
\Delta_{\text{attn}}\!\left(A_i,\, A_i^{\text{full}}\right) = \bigl\lVert A_i - A_i^{\text{full}}\bigr\rVert_2
$$

其中 $$KV_i^{\text{full}}, A_i^{\text{full}}$$ 是全量 Prefill 的真值，$$KV_i^{\text{pre}}, A_i^{\text{pre}}$$ 是直接拼接复用的缓存值。非前缀复用的真正目标，是在尽可能小的额外计算代价下把 $$KV_i^{\text{pre}}$$ 更新为 $$KV_i^{\text{new}}$$，使各层 $$\Delta_{\text{attn}}(A_i^{\text{new}}, A_i^{\text{full}})$$ 逼近于零。

## 二、CacheBlend 核心机制：选择性重算与计算/I/O 流水线

CacheBlend（EuroSys ’25）的关键突破，在于把“全量重算太慢”与“全量复用失真”之间的离散二选一，变成了连续可调的 **选择性 KV 重算（Selective KV Recomputation）**。

![Prefix Caching 失效、CacheBlend 选择性重算与 LMCache 多级存储协同架构](/assets/images/diagrams/cacheblend-non-prefix-kv-reuse.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：上部展示传统 Prefix Caching 在 RAG 文档块重排（`Doc A/B/C` → `Doc B/A/C`）时从首个分叉块起全部 Miss，被迫退化为全量 Prefill；下部展示 LMCache 多级持久化 KV 存储按块哈希异步预取非前缀块，经 `K_rot = R(Δp)·K_pre` 对齐 RoPE 后，CacheBlend 通过首层探针偏差检出与跨层渐进筛滤选出 Top `r%`（默认约 15%）高偏差 HKVD token 在后续层执行选择性重算，并用计算流与加载流双流重叠隐藏存储 I/O 延迟。

### 1. 注意力稀疏性与跨层秩相关：如何低成本锁定 HKVD Token

如果在每一层 $$i$$ 都只对比例为 $$r\%$$ 的选中 token 集合 $$\mathcal{S}_i$$ 执行线性投影 $$Q_i, K_i, V_i$$ 与 FFN，同时把其余 $$(1 - r)\%$$ 未选中 token 经过 RoPE 校正的预计算 KV 拼入键/值矩阵中，让选中 token 的查询仍能对**全序列所有前置 token** 计算注意力，那么该层的计算开销近似按 $$r\%$$ 线性缩减：

$$
T_{\text{recompute}}(r\%, \text{LLM}, L) \approx r\% \times T_{\text{prefill}}(\text{LLM}, L)
$$

剩下的核心问题有两个：**到底需要重算多少 token？在不执行全量 Prefill 的前提下，怎么知道哪些 token 偏差最大？**

CacheBlend 论文（§4.3）给出了两条实证洞察：

- **洞察一（跨块注意力的高度稀疏性）**：在 MuSiQue 等多文档任务上，每一层仅有约 **10%–15%** 的 token 具有显著的跨块 KV 偏差（论文称为 **High-KV-Deviation, HKVD** token）。优先重算这些 Top-$$r\%$$ 的 HKVD token，能让前向注意力偏差 $$\Delta_{\text{attn}}$$ 断崖式下降；经验上取最小质量保底比例 $$r^* = 15\%$$ 即可将 F1/Rouge-L 与全量 Prefill 的差距控制在 `0.01–0.03` 以内。
- **洞察二（相邻层 HKVD 的强秩相关性）**：由于 Transformer 残差流在相邻层之间演化平滑，第 $$i$$ 层 KV 偏差最大的 token 集合与第 $$i+1$$ 层具有很高的 Spearman 秩相关性（注意：即便两层的完整注意力矩阵分布不同，受跨块影响最深的高偏差 token 集合高度重合）。

基于这两条洞察，CacheBlend 设计了**渐进筛滤（Gradual Filtering）**策略：
1. 在浅层先执行一次探针重算（第 0 层更新隐藏状态并触发紧随其后的首层 KV 偏差比对），对照加载的预计算 $$KV^{\text{pre}}$$ 计算所有 token 的 $$\Delta_{\text{kv}}[j]$$，挑出比例略高于目标值 $$r$$ 的 $$r_1\%$$ 候选 HKVD token 送入下一层；
2. 在后续层中，只重算上一层筛出的候选集合，并用新算出的 KV 与该层预加载的 $$KV^{\text{pre}}$$ 比对偏差，进一步收窄至 $$r_2\% < r_1\%$$，逐层递减直到稳定在目标平均比例 $$r\%$$；
3. 每一层完成偏差比对后，该层临时多占一份的 $$KV_i^{\text{pre}}$$ 立即释放，因此额外显存开销仅为**单层 KV 大小**，几乎可以忽略。

### 2. 层间计算/I/O 流水线与 Loading Controller

CacheBlend 另一个极巧妙的系统洞见在于（论文 §5）：**第 $$i+1$$ 层需要哪些 token 参与重算，只取决于第 $$i$$ 层算出的 HKVD 索引，但第 $$i+1$$ 层预计算 KV 的加载（`fetch_kv`）完全不依赖第 $$i$$ 层的计算结果**！

因此，CacheBlend 用双线程 / 双 CUDA Stream 将“第 $$i$$ 层的选择性重算（`prefill_layer`）”与“第 $$i+1$$ 层预计算 KV 的读取（`fetch_kv`）”完全并行化，仅在每层进入计算前调用一次 `synchronize()`。记单层 KV 数据量为 $$B_{\text{layer}} = 2\,n_{\text{kv}}\,d_h\,b\,L$$，存储介质有效读取带宽为 $$\text{BW}_{\text{tier}}$$，则单层加载时间 $$T_{\text{load}}^{(l)} = B_{\text{layer}} / \text{BW}_{\text{tier}}$$，稳态下每层的步进耗时为：

$$
T_{\text{step}}^{(l)} = \max\!\Bigl(T_{\text{recompute}}^{(l)}(r),\; T_{\text{load}}^{(l)}(\text{tier})\Bigr)
$$

这一简洁公式直接衍生出 **Loading Controller（§5.1）** 的两种工程优化模式：

- **固定存储介质，免费拔高重算比例换精度**：论文 §5 以 4K 上下文与实测 `4.8 GB/s` 的 NVMe SSD 为例——对于 Llama-7B，重算 15% token 仅需 `3 ms/层`，但从 SSD 读取单层 KV 需要 `16 ms/层`。此时加载完全盖住了计算，控制器可以把重算比例提高到满足 $$T_{\text{recompute}}(r) = T_{\text{load}}$$（最终取 $$\max(r, r^*)$$，其中 $$r^* = 15\%$$），在不增加任何 1 毫秒 TTFT 的前提下白赚更高的生成质量；而对 Llama-70B，重算 15% 需 `7 ms/层`，加载仅 `4 ms/层`，此时计算主导，控制器锁定在 $$r^* = 15\%$$。
- **固定质量底线 $$r^* = 15\%$$，挑选最便宜的存储层级**：在所有满足 $$T_{\text{load}}(\text{tier}) \le T_{\text{recompute}}(r^*)$$ 的候选存储介质（GPU HBM、CPU DRAM、本地 SSD、远端存储）中，选择单位容量存储成本最低的一层，既省下昂贵显存与内存成本，又对 TTFT 做到“零惩罚”。

## 三、LMCache 架构：跨引擎、多级持久化的 KV 缓存数据层

CacheBlend 解决了“算法层如何打破前缀限制”，但要把 KV Cache 真正变成跨请求、跨引擎（vLLM / SGLang）、跨节点、跨存储介质复用的生产级基础设施，还会遭遇一连串底层 I/O 与软件工程难题。这正是 **LMCache**（`arXiv:2510.09665v2`，2025 年 12 月定稿，2026 年 7 月发布同源技术报告）要解决的核心问题——它同样出自芝加哥大学与 Tensormesh 团队，并将 CacheBlend 作为其原生 `blend` 优化模块集成于同一代码库中。

### 1. 为什么分页 KV 直接卸载会击穿带宽：从 64 KB 碎页到 256-Token 块聚合

LMCache 论文（§2.2）基于企业用户的真实追踪数据指出两个不可逆趋势：用户持久化存储的 KV 总量增速远超单机 GPU 显存容量，且超出显存的 token 复访率持续攀升（超过 19% 的用户平均每个存储 token 被复用 1.5 次以上）。

然而，当工程师尝试把 vLLM 或 SGLang 中的 KV Cache 卸载到 CPU DRAM、SSD 或跨机 RDMA 池时，立刻撞上 **分页显存小 I/O 塌缩（§3.1.1）**：

- 现代引擎默认以 16 token × 单层为分页粒度，在 Llama、Qwen 等常见模型上单页仅有 **`20 KB–63 KB`**（例如 Llama-3.1-8B-Instruct 在 vLLM 中为 `62.5 KB`），且各页在 HBM 中物理非连续。
- 论文 Table 1 引用了 400 Gbps 网卡实测数据：**单次传输 `64 KB` 时有效吞吐仅有 `4 GB/s`，`256 KB` 仅 `13 GB/s`，`1 MB` 仅 `30 GB/s`，必须聚合到 `16 MB` 以上才能跑满 `49 GB/s` 线速**；PCIe 5.0 同样需要至少 `1–2 MB` 的传输块才能触及 75%–80% 理论带宽。vLLM 原生按 16-token 单层逐页传输的 CPU Offload 方案，瓶颈正源于此。

为此，LMCache 在数据面设计了三项核心优化（§5）：

1. **可配置大块聚合 + 流式缓冲（Batched Operations，§5.1）**：默认把多个分页跨层打包成 **256 token** 的连续大块（Chunk，大小可随介质 I/O 速度配置）。卸载时先用定制 CUDA Kernel 把分散的 HBM 分页聚拢到连续的 GPU Streaming Buffer，再由 DMA 引擎整块搬出；加载时逆向整块 DMA 写入缓冲再分散回分页显存。对解码阶段新生成的 token，采用 **Delayed Decode KV Cache Storing**，攒满一整块再批量落盘，避免逐 token 碎写。同时支持跨介质全双工并发读写（例如 GPU→CPU 与 CPU→SSD 同步进行）。
2. **双流层间流水线与排队期异步预取（Compute–I/O Overlapping，§5.2）**：推理计算与 KV 传输分配独立 CUDA Stream，仅需占用**单层 KV 大小**的固定 GPU 缓冲，在算第 $$i$$ 层时预取第 $$i+1$$ 层；同时利用高负载下请求的排队间隙，把命中缓存提前从慢速远端盘/本地 SSD 异步预热至本地 CPU 内存甚至 GPU 显存。
3. **零拷贝引用计数与三指针动态卸载（Minimum Data Copy，§5.3）**：
   - 当同一份 CPU 内存块同时需要落盘本地 SSD 与上传远端对象存储时，LMCache 不再拷贝多份副本，而是为共享缓冲维护**引用计数（Reference Counter）**，所有并发读写完成后计数归零才释放内存。
   - 针对引擎空闲页池（Free Pages），LMCache 不盲目全量镜像到 CPU，而是用 **`start`、`current`、`end` 三个指针**构成滑动窗口执行**动态卸载（Dynamic Offloading）**：`[start, current)` 表示已安全卸载至 CPU 的页，`[current, end)` 表示排队待卸载的页；当新请求申请空闲页时 `end` 前移，若申请速度暂时快于卸载速度且越过 `current`，则仅短暂等待 `current` 追上——由此在“GPU/CPU 副本重复率”与“分配停顿风险”之间取得可控平衡。

### 2. 标准化 KV Connector 与全局 Controller API：解耦快速演进的引擎

LMCache 论文（§3.1.2 & §6）指出了一个非常现实的工程痛点：2025 年平均每周发布 15–20 个开源大模型，为了适配 MLA、Sliding Window Attention 等新架构或新硬件内核，vLLM 和 SGLang 内部 KV 内存布局频繁变动。如果缓存层深度侵入引擎代码，维护成本将迅速失控。

为此，LMCache 与 vLLM 社区协同沉淀了一套**前后端解耦的标准化 KV Connector 接口（§6 Table 2）**，严格贴合 vLLM 的调度器（Scheduler）与执行器（Model Runner）分离架构，且对第三方 out-of-tree 连接器友好：

| 所属阶段 | 核心 Connector 接口 | 语义与协同作用 |
| :--- | :--- | :--- |
| **Scheduler 侧** | `get_num_new_matched_tokens(query)` | 查询后端命中 token 数；**可返回 `None` 策略性把请求暂放回等待队列**，用其他请求的计算掩盖当前请求的异步预取 I/O |
| **Scheduler 侧** | `update_state_after_alloc(...)` | 按外部命中块数量更新引擎分页表，标记哪些逻辑块需从外部加载而非重算 |
| **Scheduler 侧** | `build_connector_meta(...)` | 生成包含物理分页地址的传输元数据传给执行器 |
| **Model Runner 侧** | `start_load_kv` / `wait_load_kv` | 在首层前启动加载，并在每层计算前同步当前层、异步触发下一层拉取 |
| **Model Runner 侧** | `start_store_kv` / `wait_store_kv` | 在每层或整轮迭代后异步把新增 KV 卸载至下级存储并同步回收缓冲 |

这一标准化接口上线半年内即被 vLLM Production Stack、[NVIDIA Dynamo]({% post_url 2026-09-23-nvidia-dynamo-distributed-inference-runtime %})、[llm-d]({% post_url 2026-09-29-llm-d-kubernetes-native-distributed-llm-inference %})、AIBrix 与 KServe 等分布式推理栈广泛采纳，既能跑单机/共享存储卸载，也能通过 NIXL/RDMA/NVLink 承载 Prefill–Decode 分离传输。

而在集群编排层面，LMCache 引入了双层 **Controller 架构（§7 Table 3）**——中心化的 Controller Manager 聚合各节点 Worker 上报的元数据，对外暴露一等公民缓存控制面：

- **内部协议**：各实例通过 `batched_admit` / `batched_evict` 批量汇报块准入与淘汰，本地未命中时调用 `batched_p2p_lookup` 发现持有热块的兄弟节点发起 P2P 拉取；
- **外部控制 API**：上层路由器调用 `lookup(tokens)` 获取 `(instance_id, device, hit_tokens)` 执行 KV 感知路由；运维与 Agent 应用可直接调用 `move`（缩容前热缓存迁移）、`pin/unpin`（将高频金融/法律文档强制钉死在高速层防淘汰）、`clear` 与 `compress/decompress`（按需压缩跨节点迁移）。

当 LMCache 与 CacheBlend 结合时，二者的职责边界极其清晰：**LMCache 负责以独立文档块哈希（而非仅全局前缀哈希）在多级存储与跨节点间高速持久化、索引并逐层预取 KV；CacheBlend 的 Fusor 模块则在 Model Runner 侧接管这些非前缀拼装块，完成 RoPE 位置校正、Layer-1 偏差探针与 Top-15% HKVD 选择性重算。**

## 四、可复现 CPU 算例：跨块注意力偏差、HKVD 选择性重算与分层搬运盈亏线

为了把上述机制落到可精确检验的数学与物理账本上，下面这段可在本地 CPU 上直接运行的 JavaScript 脚本同时验证两部分核心逻辑：

1. **双层因果注意力玩具模型（`simulateCacheBlend2Layer`）**：构造两段各 8 个 token 的文档块 $$C_1, C_2$$（总长 $$N = 16, d = 8$$），验证第 0 层 RoPE 相对旋转恢复与全量 Prefill 误差达到机器精度（$$< 10^{-12}$$），展示第 1 层因缺失跨块注意力产生的显著偏差，并对比 **Top-$$k$$ HKVD 选择性重算** 与 **低偏差基线** 在不同重算比例下的前向注意力偏差 $$\Delta_{\text{attn}}$$ 与末尾查询输出误差；
2. **多级存储层间流水线盈亏模型（`analyzeTieredCacheBlend`）**：以 80 层 GQA 70B 级模型（$$n_{\text{kv}} = 8, d_h = 128$$，BF16，16K 上下文，单层 KV `64 MiB`、总计 `5.00 GiB`）为例，计算不同存储介质（HBM / CPU DRAM / 400G RDMA 大块 vs 64 KB 碎页 / `4.8 GB/s` NVMe SSD）的层间隐藏阈值带宽、流水线 TTFT 加速比以及 Loading Controller 的免费重算比例上限。

<!-- example: lmcache-cacheblend-sim -->
```javascript
// 1. 旋转位置编码 RoPE（按二维子空间旋转）与双层因果自注意力玩具模型
function applyRoPE(vec, pos, base = 10000) {
  const out = new Array(vec.length);
  for (let i = 0; i < vec.length; i += 2) {
    const theta = pos / Math.pow(base, i / vec.length);
    const c = Math.cos(theta);
    const s = Math.sin(theta);
    out[i] = vec[i] * c - vec[i + 1] * s;
    out[i + 1] = vec[i] * s + vec[i + 1] * c;
  }
  return out;
}

function matVec(W, x) {
  return W.map(row => row.reduce((acc, w, j) => acc + w * x[j], 0));
}

function dot(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += a[i] * b[i];
  return sum;
}

function softmax(scores) {
  const maxVal = Math.max(...scores);
  const exps = scores.map(v => Math.exp(v - maxVal));
  const denom = exps.reduce((a, b) => a + b, 0);
  return exps.map(e => e / denom);
}

function vecL1Diff(a, b) {
  let sum = 0;
  for (let i = 0; i < a.length; i += 1) sum += Math.abs(a[i] - b[i]);
  return sum;
}

function matL2Diff(A, B) {
  let sumSq = 0;
  for (let i = 0; i < A.length; i += 1) {
    for (let j = 0; j < A[i].length; j += 1) {
      const diff = A[i][j] - B[i][j];
      sumSq += diff * diff;
    }
  }
  return Math.sqrt(sumSq);
}

function runCausalLayer(X, W, posOffset = 0) {
  const d = X[0].length;
  const scale = 1 / Math.sqrt(d);
  const Q = X.map((x, t) => applyRoPE(matVec(W.Wq, x), posOffset + t));
  const K = X.map((x, t) => applyRoPE(matVec(W.Wk, x), posOffset + t));
  const V = X.map(x => matVec(W.Wv, x));
  const attn = [];
  const Hout = [];
  for (let i = 0; i < X.length; i += 1) {
    const scores = [];
    for (let j = 0; j <= i; j += 1) scores.push(dot(Q[i], K[j]) * scale);
    const probs = softmax(scores);
    attn.push(probs.concat(new Array(X.length - probs.length).fill(0)));
    const ctx = new Array(d).fill(0);
    for (let j = 0; j <= i; j += 1) {
      for (let m = 0; m < d; m += 1) ctx[m] += probs[j] * V[j][m];
    }
    const proj = matVec(W.Wo, ctx);
    Hout.push(X[i].map((v, m) => v + proj[m]));
  }
  return { Q, K, V, attn, Hout };
}

function simulateCacheBlend2Layer() {
  const d = 8;
  const makeMat = seed => Array.from({ length: d }, (_, r) =>
    Array.from({ length: d }, (_, c) => {
      const v = Math.sin((seed + 1) * 13.7 + r * 3.1 + c * 5.9);
      return Number((v * 0.45 + (r === c ? 0.65 : 0)).toFixed(4));
    }),
  );
  const L0 = { Wq: makeMat(1), Wk: makeMat(2), Wv: makeMat(3), Wo: makeMat(4) };
  const L1 = { Wq: makeMat(5), Wk: makeMat(6), Wv: makeMat(7), Wo: makeMat(8) };

  // 构造两段文档块 C1 (8 tokens) 与 C2 (8 tokens)，其中 C2[0]/C2[4] 与 C1 存在强跨块依赖
  const X1 = Array.from({ length: 8 }, (_, t) =>
    Array.from({ length: d }, (_, j) => Math.cos((t + 1) * 1.3 + j * 0.7) * 0.7),
  );
  X1[2] = [2.4, -1.8, 2.1, -1.5, 1.9, -1.4, 2.2, -1.7];
  X1[5] = [-1.9, 2.3, -1.6, 2.0, -2.1, 1.8, -1.5, 2.2];

  const X2 = Array.from({ length: 8 }, (_, t) =>
    Array.from({ length: d }, (_, j) => Math.sin((t + 11) * 0.9 + j * 1.1) * 0.5),
  );
  X2[0] = [2.3, -1.7, 2.0, -1.4, 1.8, -1.3, 2.1, -1.6];
  X2[4] = [-1.8, 2.2, -1.5, 1.9, -2.0, 1.7, -1.4, 2.1];
  X2[7] = [0.6, 0.5, 0.7, 0.4, 0.5, 0.6, 0.4, 0.5];

  const Xfull = [...X1, ...X2];
  const N = Xfull.length;
  const deltaP = X1.length;

  // 全量 Prefill 真值 vs 独立预计算 C1 / C2
  const full0 = runCausalLayer(Xfull, L0, 0);
  const full1 = runCausalLayer(full0.Hout, L1, 0);
  const preC1_0 = runCausalLayer(X1, L0, 0);
  const preC1_1 = runCausalLayer(preC1_0.Hout, L1, 0);
  const preC2_0 = runCausalLayer(X2, L0, 0);
  const preC2_1 = runCausalLayer(preC2_0.Hout, L1, 0);

  // 验证第 0 层 RoPE 相对位置旋转恢复（无需重算即可精确对齐位置）
  const maxLayer0RoPEErr = Math.max(
    ...preC2_0.K.map((k, t) => vecL1Diff(applyRoPE(k, deltaP), full0.K[deltaP + t])),
  );

  // 第 1 层直接拼接（仅做 RoPE 校准，缺少第 0 层跨块注意力聚合）
  const K1Pre = [...preC1_1.K, ...preC2_1.K.map(k => applyRoPE(k, deltaP))];
  const V1Pre = [...preC1_1.V, ...preC2_1.V];

  // 计算 C2 内每个 token 在第 1 层的 KV 偏差 Δ_kv 并按降序排列
  const ranked = X2.map((_, localIdx) => {
    const g = deltaP + localIdx;
    const kvDev = vecL1Diff(full1.K[g], K1Pre[g]) + vecL1Diff(full1.V[g], V1Pre[g]);
    return { tokenIdx: g, localIdx, kvDev: Number(kvDev.toFixed(4)) };
  }).sort((a, b) => b.kvDev - a.kvDev);

  function evaluateSubset(recomputeIndices) {
    const sel = new Set(recomputeIndices);
    const Kuse = K1Pre.map((k, idx) => (sel.has(idx) ? full1.K[idx] : k));
    const Vuse = V1Pre.map((v, idx) => (sel.has(idx) ? full1.V[idx] : v));
    const scale = 1 / Math.sqrt(d);
    const A_cand = [];
    const A_full = [];
    for (let i = deltaP; i < N; i += 1) {
      const q = sel.has(i) ? full1.Q[i] : applyRoPE(matVec(L1.Wq, preC2_0.Hout[i - deltaP]), i);
      const sc = [];
      for (let j = 0; j <= i; j += 1) sc.push(dot(q, Kuse[j]) * scale);
      const probs = softmax(sc);
      A_cand.push(probs.concat(new Array(N - probs.length).fill(0)));
      A_full.push(full1.attn[i]);
    }
    const attnDev = matL2Diff(A_cand, A_full);
    const lastRow = A_cand[A_cand.length - 1];
    const ctxCand = new Array(d).fill(0);
    const ctxFull = new Array(d).fill(0);
    for (let j = 0; j < N; j += 1) {
      for (let m = 0; m < d; m += 1) {
        ctxCand[m] += lastRow[j] * Vuse[j][m];
        ctxFull[m] += full1.attn[N - 1][j] * full1.V[j][m];
      }
    }
    const finalOutErr = Math.sqrt(ctxCand.reduce((s, v, m) => s + (v - ctxFull[m]) ** 2, 0));
    return {
      attnDev: Number(attnDev.toFixed(4)),
      finalOutErr: Number(finalOutErr.toFixed(4)),
    };
  }

  const curve = [0, 1, 2, 4, 8].map(k => ({
    k,
    ratioOfC2: Number((k / X2.length).toFixed(3)),
    hkvd: evaluateSubset(ranked.slice(0, k).map(x => x.tokenIdx)),
    lowDevBaseline: evaluateSubset(ranked.slice(ranked.length - k).map(x => x.tokenIdx)),
  }));

  return { maxLayer0RoPEErr, topHkvd: ranked.slice(0, 3), curve };
}

// 2. LMCache 块聚合 + CacheBlend 多级存储流水线 TTFT 与盈亏带宽模型
function analyzeTieredCacheBlend({
  numLayers = 80,
  numKvHeads = 8,
  headDim = 128,
  bytesPerElem = 2,
  contextLen = 16384,
  fullPrefillMsPerLayer = 24.0,
  recomputeRatio = 0.15,
  tiers = [
    { name: 'GPU HBM (resident)', bwGBps: 2000 },
    { name: 'CPU Pinned DRAM (LMCache 256-tok chunk)', bwGBps: 50 },
    { name: 'Remote 400G RDMA (LMCache 16MB chunk)', bwGBps: 49 },
    { name: 'Local NVMe SSD (4.8 GB/s)', bwGBps: 4.8 },
    { name: 'Remote 400G (fragmented 64KB page)', bwGBps: 4.0 },
  ],
} = {}) {
  const bytesPerTokLayer = 2 * numKvHeads * headDim * bytesPerElem;
  const layerBytes = bytesPerTokLayer * contextLen;
  const fullPrefillMs = numLayers * fullPrefillMsPerLayer;
  const recomputeMsPerLayer = recomputeRatio * fullPrefillMsPerLayer;
  // 按十进制 GB/s (1e9 B/s) 计算隐藏 I/O 所需的最低有效带宽与盈亏平衡带宽
  const bwToHideRecomputeGBps = (layerBytes / 1e9) / (recomputeMsPerLayer / 1000);
  const bwBreakEvenFullGBps = (layerBytes / 1e9) / (fullPrefillMsPerLayer / 1000);

  const tierResults = tiers.map(t => {
    const loadMsPerLayer = (layerBytes / (t.bwGBps * 1e9)) * 1000;
    // 流水线：加载 L0 + (L0 探针 || 加载 L1) + (L-2) 层 (选择性重算 || 加载下层) + 末层选择性重算
    const pipelinedTtftMs =
      loadMsPerLayer +
      Math.max(fullPrefillMsPerLayer, loadMsPerLayer) +
      (numLayers - 2) * Math.max(recomputeMsPerLayer, loadMsPerLayer) +
      recomputeMsPerLayer;
    const freeControllerRatio = Math.min(1, Math.max(recomputeRatio, loadMsPerLayer / fullPrefillMsPerLayer));
    return {
      name: t.name,
      bwGBps: t.bwGBps,
      loadMsPerLayer: Number(loadMsPerLayer.toFixed(2)),
      pipelinedTtftMs: Number(pipelinedTtftMs.toFixed(1)),
      speedupVsFull: Number((fullPrefillMs / pipelinedTtftMs).toFixed(2)),
      ioHidden: loadMsPerLayer <= recomputeMsPerLayer,
      controllerRatio: Number(freeControllerRatio.toFixed(3)),
    };
  });

  return {
    layerMiB: Number((layerBytes / (1024 * 1024)).toFixed(1)),
    totalGiB: Number(((layerBytes * numLayers) / (1024 ** 3)).toFixed(2)),
    vllmPageKiB: Number(((bytesPerTokLayer * 16) / 1024).toFixed(1)),
    lmcacheChunkMiB: Number(((bytesPerTokLayer * 256 * numLayers) / (1024 * 1024)).toFixed(1)),
    fullPrefillMs: Number(fullPrefillMs.toFixed(1)),
    recomputeMsPerLayer: Number(recomputeMsPerLayer.toFixed(2)),
    bwToHideRecomputeGBps: Number(bwToHideRecomputeGBps.toFixed(2)),
    bwBreakEvenFullGBps: Number(bwBreakEvenFullGBps.toFixed(2)),
    tierResults,
  };
}

const blendSim = simulateCacheBlend2Layer();
const tierAnalysis = analyzeTieredCacheBlend();
```

从这两组算例的运行结果中，可以直观读出 CacheBlend 与 LMCache 协同工作的底层物理账本：

1. **RoPE 校准精确，而 HKVD 筛滤效率远胜盲选**：在 `blendSim` 中，第 0 层 RoPE 相对旋转误差仅为 $$6.11 \times 10^{-16}$$（浮点机器精度）；但第 1 层若直接拼接复用（$$k = 0$$），前向注意力偏差 $$\Delta_{\text{attn}}$$ 达到 `0.2339`，末尾查询输出向量误差为 `0.1498`。一旦按 HKVD 排名仅重算 $$C_2$$ 中最关键的 **2 个 token（占 $$C_2$$ 的 25%、占全序列的 12.5%）**，末尾输出误差就从 `0.1498` 暴跌至 **`0.0052`**（降幅 **96.5%**）；而同样重算 2 个 token，若盲选低偏差 token，末尾输出误差反而停留在 `0.1510` 几乎毫无改善。
2. **大块聚合决定 I/O 能否被选择性重算完全藏住**：在 `tierAnalysis`（80 层 70B 级 GQA 模型、16K 上下文、总 KV `5.00 GiB`、全量 Prefill `1,920.0 ms`）中，15% 选择性重算单层仅需 `3.60 ms`，要让加载完全隐藏在重算之下，有效带宽必须达到 **`18.64 GB/s`**（相对全量重算的盈亏平衡线为 `2.80 GB/s`）：
   - 经 LMCache 将 `64 KiB` 碎页聚合成大块后，本地 **CPU Pinned DRAM（`50 GB/s`）** 与 **400G RDMA（`49 GB/s`）** 单层加载仅 `1.34–1.37 ms`，完全藏在 `3.60 ms` 重算之下，流水线 TTFT 压低至 **`309.7–309.8 ms`**（**`6.20×` 加速**），几乎与显存常驻（`308.4 ms`，`6.23×`）无异；
   - 本地 **NVMe SSD（`4.8 GB/s`）** 虽超出 `3.60 ms` 隐藏线，但仍带来 **`1.70×` 加速（`1,132.1 ms`）**，且 Loading Controller 可在零额外延迟下把重算比例自动上调至 **`58.3%`** 换取更高质量；
   - 反之，若不做块聚合、直接经 400G 网卡传 `64 KiB` 碎页，有效带宽塌缩到 `4.0 GB/s`，单层加载飙升至 `16.78 ms`，加速比从 `6.20×` 暴跌至 **`1.42×`**——这正是 LMCache 必须把分页聚拢成大块搬运的根本原因。

## 五、实测收益、生产教训与工程边界

### 1. 原论文实测结论（归因声明）

以下端到端性能数据分别来自 CacheBlend 与 LMCache 论文作者在各自实验平台上的实测报告：

- **CacheBlend（EuroSys ’25，`arXiv:2405.16444v3` §7）**：在 RunPod 节点（2× NVIDIA A40 GPU、128 GB RAM、实测 `4.8 GB/s` 1 TB NVMe SSD）上，基于 vLLM 评测了 Mistral-7B 以及 8-bit 量化的 Yi-34B、Llama-70B，覆盖 2WikiMQA、MuSiQue（多跳问答，F1 评测）与 SAMSum、MultiNews（摘要，Rouge-L 评测）四个基准。相比全量 Prefill 与传统前缀缓存，CacheBlend 将 **TTFT 降低 `2.2–3.3×`**，在相同 TTFT 约束下将**吞吐提升 `2.8–5×`**（相对前缀缓存最高 **`3.3×`**），且生成质量与全量 Prefill 的差距不超过 **`0.01–0.03`**；相比忽略跨块注意力的直接全量 KV 复用，CacheBlend 在相近 TTFT 下于问答任务取得 `0.1–0.2` 的绝对 F1 提升，在摘要任务取得 `0.03–0.25` 的绝对 Rouge-L 提升（整体涵盖 `0.15–0.35` 增益区间）。
- **LMCache（`arXiv:2510.09665v2` §8）**：在 8× H100 服务器（配 500 GB CPU 内存卸载预算）上，对比基础 vLLM（v0.10.2）、原生 vLLM CPU Offload（v0.11.0）及两家闭源商业推理 API，覆盖 Llama-3.1-8B/70B、Qwen2.5-Coder-32B、Qwen2.5-72B 及 Qwen3-Coder-480B-A35B-FP8 等模型：
  - 单机 CPU 卸载下，TTFT 降低 **`1.9–8.1×`**，吞吐提升 **`2.3–14×`**（跨本地卸载、集中式远端存储与 NVLink PD 分离场景综合吞吐最高提升 **`15×`**、延迟至少降低 **`2×`**）；
  - 在真实企业流量回放（Company F trace，§8.3）中，高 QPS 下 TTFT 至少降低 **`4.4–6.6×`**，ITL 降低 **`34%–58%`**；
  - 集中式远端存储后端（§8.4）相比基础 vLLM 仍带来 **`1.3–3×`** 收益；在 SGLang 集成评测（§8.8）中，LMCache 单机 CPU 卸载性能持平 SGLang 原生方案，同时额外补齐了跨节点与多级存储能力。

### 2. LMCache 生产落地教训与工程适用边界

LMCache 论文 §9 总结的线上经验与两套系统的固有边界，对落地团队同样具有决定性指导价值：

1. **高带宽远端存储已经快于重算，但上下文截断会悄悄杀掉缓存命中**：随着高速对象存储与 RDMA 存储池的普及，从远端拉取长上下文 KV 已比全量 Prefill 更快；然而很多业务在超长对话时采用的“头部滑动截断”会让前缀哈希从第 0 个 token 起整体错位，导致命中率腰斩——要么改为块级非前缀复用（CacheBlend），要么采用分块对齐的截断策略。
2. **CacheBlend 的 $$O(r N^2)$$ 复杂度与动态选点开销**：即便只重算 $$r \approx 15\%$$ 的 token，每个选中 token 仍需对全序列 $$N$$ 个键做注意力，时间复杂度仍为 $$O(r N^2)$$，且运行时在浅层动态计算偏差并排序本身会占用一定比例的 TTFT。因此在后续位置无关缓存（PIC）演进中，[EPIC](https://arxiv.org/abs/2410.15332) 等工作进一步探索了仅静态重算每个文档块开头固定 $$k$$ 个 token（$$O(kN)$$）的思路，以极小精度折换更低超长序列开销。
3. **分块语义边界与架构兼容性**：块级哈希复用要求各推理实例共享一致的分词器、分隔符、分块规则与哈希种子，否则同一篇文档的空白字符微调都会造成缓存未命中；此外，CacheBlend 的 RoPE 旋转校准直接适配基于 RoPE 的 MHA/GQA 模型，而对于非 RoPE 位置编码、线性注意力循环状态或 [MLA]({% post_url 2026-05-16-multi-head-latent-attention-kv-compression %}) 压缩潜变量缓存，需要定制对应的存储布局与重算路径。
4. **验证范围声明**：上文引用的 `2.2–3.3×` TTFT 加速、`15×` 吞吐提升与 `64 KB → 4 GB/s` 网卡吞吐曲线均归因于 CacheBlend 与 LMCache 原论文作者在 GPU 集群上的实测；本文第四节的 JavaScript 算例在本地 CPU 上严格验证了 RoPE 相对位置旋转恢复、双层跨块注意力偏差、HKVD 选择性重算误差收敛及多级存储流水线盈亏边界，不包含真实 GPU/RDMA/NVMe 硬件压测。

## 参考资料

1. Jiayi Yao, Hanchen Li, Yuhan Liu, Siddhant Ray, Yihua Cheng, Qizheng Zhang, Kuntai Du, Shan Lu, Junchen Jiang. *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*. Proceedings of the Twentieth European Conference on Computer Systems (EuroSys ’25), [arXiv:2405.16444v3](https://arxiv.org/abs/2405.16444)（2025-04-03）。
2. Yuhan Liu, Jiayi Yao, Yihua Cheng, Yuwei An, Xiaokun Chen, Shaoting Feng, Yuyang Huang, Samuel Shen, Rui Zhang, Kuntai Du, Junchen Jiang. *LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*. [arXiv:2510.09665v2](https://arxiv.org/abs/2510.09665)（2025-12-05；技术报告版本见 [lmcache.ai/wp-content/uploads/2026/07/tech_report.pdf](https://lmcache.ai/wp-content/uploads/2026/07/tech_report.pdf)，2026-07）。
3. In Gim, Guojun Chen, Seung-seob Lee, Nikhil Sarda, Anurag Khandelwal, Lin Zhong. *Prompt Cache: Modular Attention Reuse for Low-Latency Inference*. MLSys 2024, [arXiv:2311.04934v2](https://arxiv.org/abs/2311.04934)（2024-04-25）。
4. Junhao Hu, Wenrui Huang, Weidong Wang, Haoyi Wang, Tiancheng Hu, Qin Zhang, Hao Feng, Xusheng Chen, Yizhou Shan, Tao Xie. *EPIC: Efficient Position-Independent Context Caching for Serving Large Language Models*. [arXiv:2410.15332v2](https://arxiv.org/abs/2410.15332)（2025-02-16）。
