---
layout: post
title: "Multi-LoRA Serving：一份 Base Model 怎样服务不同 Adapter"
subtitle: "从低秩增量、异构批处理到 Adapter Cache，理解多租户推理的计算与隔离边界"
date: 2026-08-21 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: model-serving-agents
series_order: 30
technology_year: 2023
mathjax: true
tags: [LLM推理, 推理调度, GPU优化]
---

LoRA（Low-Rank Adaptation，低秩适配）让同一个 Base Model 可以低成本适配代码、客服、检索、行业问答等不同任务。训练侧只需保存一组小型低秩矩阵，但到了 Serving 侧，问题不再只是“怎样加载 LoRA”：同一个 Continuous Batching（连续批处理）批次里可能同时出现多个 Adapter，请求到达顺序不稳定，GPU 显存放不下全部 Adapter，Prefix/KV Cache 还必须区分不同 Adapter 产生的状态。

最浪费的部署方式是为每个 Adapter 启动一份完整 Base Model。若 Base Model 有数十 GB，而每个 Adapter 只有数十到数百 MB，复制 Base Model 会让显存和集群碎片远大于真正的定制参数。

Multi-LoRA Serving 的目标是：

```text
one shared base model
  + many independently versioned LoRA adapters
  + per-request adapter selection
  + heterogeneous batching on the same GPU
```

要做到这一点，Runtime 必须同时解决低秩计算、Adapter 驻留、请求调度、缓存身份和多租户隔离。

## LoRA 在一层 Linear 上增加了什么

设一层 Base Linear 权重矩阵为：

$$
W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}
$$

其中 $$d_{\text{in}}$$ 和 $$d_{\text{out}}$$ 分别是输入和输出隐藏维度。对包含 $$n$$ 行 token 激活值的输入矩阵：

$$
X \in \mathbb{R}^{n \times d_{\text{in}}}
$$

普通线性层（Linear）的前向计算为：

$$
Y = X W^T \in \mathbb{R}^{n \times d_{\text{out}}}
$$

LoRA 冻结完整权重 $$W$$，改为学习一对低秩矩阵：

$$
A \in \mathbb{R}^{r \times d_{\text{in}}},
\qquad
B \in \mathbb{R}^{d_{\text{out}} \times r}
$$

其中秩（rank）$$r \ll \min(d_{\text{in}}, d_{\text{out}})$$。引入缩放系数 $$s = \alpha / r$$ 后，线性层输出拆成基础分支与低秩增量分支之和：

$$
Y
=
X W^T
+
s (X A^T) B^T
$$

这两步低秩乘法的等价增量矩阵是：

$$
\Delta W = s B A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}
$$

在线推理时通常**不会**在显存中显式拼出完整矩阵 $$\Delta W$$，而是按括号顺序连续做两次细长矩阵乘：先做降维（Shrink）$$H = X A^T \in \mathbb{R}^{n \times r}$$，再做升维（Expand）$$\Delta Y = s H B^T \in \mathbb{R}^{n \times d_{\text{out}}}$$。单层 LoRA 的参数量与完整权重分别为：

$$
P_{\text{LoRA}} = r(d_{\text{in}} + d_{\text{out}}),
\qquad
P_W = d_{\text{in}} d_{\text{out}}
$$

以典型的 $$d_{\text{in}} = d_{\text{out}} = 4096$$、$$r = 16$$ 为例：完整权重 $$W$$ 有 $$16{,}777{,}216$$ 个参数（BF16 占 $$32\text{ MiB}$$），而 LoRA 只有 $$131{,}072$$ 个参数（BF16 仅占 $$256\text{ KiB}$$，恰好为 $$W$$ 的 $$1/128 \approx 0.78\%$$）。从计算量看，按顺序执行两次低秩乘法的总 FLOPs 为 $$2 n r (d_{\text{in}} + d_{\text{out}})$$，同样只占 Base GEMM（$$2 n d_{\text{in}} d_{\text{out}}$$）的 $$0.78\%$$；反之若在运行时先显式算出 $$\Delta W = s B A$$，仅构造 $$\Delta W$$ 就需要 $$2 d_{\text{out}} d_{\text{in}} r$$ FLOPs 并读写整个大矩阵，在 $$n$$ 较小时反而比 Base GEMM 贵出数倍。极高的参数效率正是多租户共享 Base Model 的基础。

## 为什么单 Adapter 可以 Merge，多 Adapter Serving 却不适合

如果一个部署实例永远只服务 Adapter $$a$$，可以预先计算：

$$
W'_a=W+s_aB_aA_a
$$

之后推理仍执行普通 Linear。这消除了每 Token 的 LoRA 额外算子，适合固定模型导出。

Multi-LoRA 请求却可能是：

```text
request 0 → adapter sql-v7
request 1 → adapter support-zh-v3
request 2 → base model only
request 3 → adapter code-review-v5
```

同一个 batch 中不存在唯一的 $$W'$$。若每切换一组请求就把 Adapter merge/unmerge 到 Base weight：

- 需要反复读写大矩阵；
- 很难并发处理不同 Adapter；
- merge 期间必须保护 Base weight 不被其他请求使用；
- 量化 Base weight（如 INT4/FP8）与 FP16/BF16 LoRA 直接融合会破坏量化缩放因子并被迫重新量化，引入额外数值误差；
- CUDA Graph 和 weight pointer 稳定性被破坏。

因此 Online Multi-LoRA 通常保持 Base weight 不变，在运行时按请求附加低秩分支。

## 一个混合 Batch 的数学形式

设 batch 按 Adapter 分成若干 token segments。属于 Adapter $$a$$ 的输入为 $$X_a$$：

$$
Y_a
=
X_aW^T
+
s_a(X_aA_a^T)B_a^T
$$

Base GEMM 可以把所有 tokens 合并：

$$
Y_{base}=XW^T
$$

因为所有请求共享 $$W$$。LoRA 分支则要知道每行 token 属于哪个 Adapter：

```text
rows [0, 1, 2, 3]      → adapter A
rows [4, 5]            → base only
rows [6, 7, 8, 9, 10]  → adapter B
row  [11]               → adapter C
```

最直接的方法是逐 Adapter 循环调用小 GEMM，但 Adapter 数量增加后会产生大量小 kernel launches，Tensor Core tile 利用率也很差。Punica、S-LoRA 一类系统的关键贡献之一，就是用专用的 **SGMV（Segmented Gather Matrix-Vector Multiplication，分段聚集矩阵向量乘）** 与 **BGMV（Batched Gather Matrix-Vector Multiplication，批处理聚集矩阵向量乘）** 等融合内核，把同一批次内多个不同 Adapter 的低秩计算合并进极少数 GPU kernel 中执行。

数学语义并没有改变：每个 token 仍只乘以自己所属 Adapter 的 $$A_a, B_a$$。优化的是如何把许多不同权重指针、不同 segment 长度和可能不同 rank 的低秩乘加，高效地组织成少量高利用率 GPU kernel。

## Heterogeneous Batching 为什么比普通 Batching 难

普通 Continuous Batching 主要面对不同 sequence lengths：每个 Decode step 为活跃序列各取一个 token，Base Model weights 完全相同。Multi-LoRA 又增加了 Adapter identity 这一维。

Runtime 需要维护：

```text
token row
  → request id
  → sequence state
  → adapter id + immutable revision
  → adapter slot / device pointer
  → local LoRA rank and target modules
```

如果先按 Adapter 分批，Kernel 形状更整齐，却会破坏 Continuous Batching 的低等待时间：冷门 Adapter 可能要等很久才凑够 batch。若完全按到达顺序混批，Adapter segments 很碎，低秩 kernel 与 metadata dispatch 开销上升。

调度器真正要权衡的是：

- request latency 与 Adapter locality；
- Base GEMM batch size 与 LoRA kernel fragmentation；
- Adapter load/eviction cost；
- Prefill tokens 和 Decode tokens 的计算差异；
- 不同租户的优先级与公平性。

不能只按“相同 Adapter 请求数”评估调度效果。

## Prefill 与 Decode 的 LoRA 形状与算子选择

Prefill 时，一个请求可贡献数百到数万 input tokens，同一 Adapter 片段 $$X_a$$ 的行数 $$n_a$$ 较大，两次低秩乘法更接近标准的窄矩阵乘；Decode 时，每个活跃请求通常只贡献 1 个新 token，若一批请求分散在各不相同的 Adapter 上，单 Adapter 的 $$n_a$$ 可能只有 1 或 2，彻底退化为大量小 GEMV（矩阵向量乘）。

这种形状差异直接决定了算术强度（Arithmetic Intensity，每搬运 1 字节显存所能执行的浮点运算数）与内核形态：

- 仍以 $$d_{\text{in}} = 4096, r = 16$$、BF16（每元素 2 bytes）的 Shrink 阶段 $$H_a = X_a A_a^T$$ 为例：
  - 当 $$n_a = 1$$（单条 Decode 请求）时，计算量为 $$2 \times 1 \times 4096 \times 16 = 131{,}072$$ FLOPs，而仅读写 $$X_a, A_a, H_a$$ 就需搬运 $$139{,}296\text{ bytes}$$（约 $$136\text{ KiB}$$），算术强度只有约 $$0.94\text{ FLOP/byte}$$，完全受限于显存带宽（memory-bound）；
  - 当同 Adapter 聚合到 $$n_a = 16$$ 行时，权重 $$A_a$$ 只需从显存读取一次即可复用于 16 个 token，总计算量增至 $$2{,}097{,}152$$ FLOPs，搬运量仅为 $$262{,}656\text{ bytes}$$（约 $$256.5\text{ KiB}$$），算术强度跃升至约 $$7.98\text{ FLOP/byte}$$（提升约 8.5 倍）。

因此，工程上常区分两类典型内核路径：

| 阶段 / 负载形态 | 每 Adapter 片段行数 $$n_a$$ | 典型内核与特点 | 主要瓶颈 |
| --- | ---: | --- | --- |
| Prefill 或高局部性 Decode | 多（$$n_a > 1$$） | **SGMV / MBGMM**：先按 Adapter 分组为连续片段，读一次 $$A_a, B_a$$ 复用于整段 token | 片段长度不均衡、排序/重排开销、与 Base GEMM 配合 |
| 分散多租户 Decode | 通常为 1 | **BGMV / MBGMV**：每行 token 直接通过索引表抓取对应权重指针，省去 token 重排 | 权重无法跨行复用、纯带宽受限、指针间接寻址开销 |

把 Prefill benchmark 的收益直接外推到 Decode，或只测固定 batch size 的单一 Adapter Decode，都容易误判线上真实性能。

## Segmented Kernel 需要哪些 Metadata 与两阶段形状

以 SGMV 为例，系统先按 Adapter slot 对 token 行做逻辑分组，再向内核传入元数据：

```text
segment_offsets: [0, 4, 6, 11, 12]
adapter_slots:   [slot_A, base, slot_B, slot_C]
token_indices:   permutation or row mapping
ranks:           [16, 0, 32, 8]
scales:          [s_A, 0, s_B, s_C]
```

对于属于 Adapter $$a$$、包含 $$n_a$$ 行 token 的片段 $$X_a \in \mathbb{R}^{n_a \times d_{\text{in}}}$$，内核分两阶段读取对应的 $$A_a, B_a$$ 指针完成计算：

1. **Shrink（降维阶段）**：

$$
H_a = X_a A_a^T \in \mathbb{R}^{n_a \times r_a}
\qquad
\text{形状：}(n_a \times d_{\text{in}}) \cdot (d_{\text{in}} \times r_a) \to (n_a \times r_a)
$$

2. **Expand + Add（升维并累加回 Base 输出）**：

$$
\Delta Y_a = s_a H_a B_a^T \in \mathbb{R}^{n_a \times d_{\text{out}}}
\qquad
\text{形状：}(n_a \times r_a) \cdot (r_a \times d_{\text{out}}) \to (n_a \times d_{\text{out}})
$$

值得注意的是，两阶段的并行切分方式截然不同：Shrink 阶段的内维 $$d_{\text{in}}$$ 很大而输出维 $$r_a$$ 极小，常需沿 $$d_{\text{in}}$$ 做 split-K 切分才能填满 GPU 计算单元；Expand 阶段则是内维 $$r_a$$ 极小而输出维 $$d_{\text{out}}$$ 很大，天然适合沿 $$d_{\text{out}}$$ 切分输出 tile。最后再将 $$\Delta Y_a$$ 按 `token_indices` 累加回原 token 行对应的 Base 输出中。无论底层采用 Punica 的 SGMV/BGMV、S-LoRA 面向分页内存的 MBGMM/MBGMV，还是 fused gather/scatter 内核，都必须保证 token→Adapter 映射在重排前后严格一致。

映射一旦错位后果极其隐蔽：tensor 形状、数据类型和 kernel 执行全部合法，不会抛出任何错误，但输出却静默混入了另一租户的 Adapter 增量。

## 不同 LoRA Rank 会怎样影响 Kernel

线上不同 Adapter 可能采用 $$r = 8, 16, 32, 64$$ 等不同秩。最简单的实现是按系统允许的最大 rank 分配统一槽位 buffer，并将较小 rank 补零（padding）到 $$r_{\max}$$。这让显存布局静态化，便于编写固定 shape 的 kernel 与捕获 CUDA Graph，但在固定 target modules、层数与数据类型的前提下，预分配显存随槽位数和最大秩线性膨胀：

$$
M_{\text{allocated}}
\propto
N_{\text{slots}} \times r_{\max}
$$

即使线上绝大多数 Adapter 只有 $$r = 8$$，把全局 `max_lora_rank` 设成 256 仍会让显存预算按 256 计费。vLLM 的 LoRA 配置显式要求指定可接受的最大 rank，原因正在于它会直接决定槽位显存与内核分派规划，而不只是参数校验。

为了减少 padding 浪费，进阶做法包括：按 rank 桶（rank buckets，如把 8/16 归一组、32/64 归一组）选择或编译对应内核；或者像 S-LoRA 那样采用 **Unified Paging（统一分页显存管理）**，把不同 rank 的 Adapter 权重拆成固定大小的页块与 KV Cache 共享显存池，由 MBGMM/MBGMV 直接读取非连续页。这类方案降低了显存碎片，却增加了内核变体数、元数据结构复杂度或 CUDA Graph 捕获成本，应根据真实业务中的 rank 分布权衡，而不是盲目追求“支持任意 rank”。

## Adapter 不是一块连续 Weight

一个 Adapter 通常覆盖多个 Transformer layers 和 target modules，例如：

```text
q_proj, k_proj, v_proj, o_proj
gate_proj, up_proj, down_proj
lm_head or embedding (optional)
```

每个 target 都有自己的 $$A,B$$。Runtime 需要把 Adapter checkpoint 规范化成与 Base Model execution layout 一致的 slots：融合 QKV 的模型可能要重排独立 `q_proj/k_proj/v_proj`；gated MLP 可能把 gate/up stack 在同一 weight；MoE 还要区分 shared、per-expert 或 stacked adapter layout。

加载成功不等于 layout 正确。错误的 QKV 顺序或 MoE stacked dimension 可能不会立即报错，却会产生稳定的错误输出。

Adapter manifest 至少应包含：

- Base Model id 与不可变 revision/hash；
- architecture 和 target module mapping；
- rank、alpha/scaling、dtype；
- tensor names、global shapes 与 layout version；
- tokenizer/vocabulary compatibility；
- Adapter 自身的 immutable revision 与 checksum。

## Adapter Cache 为什么需要分层

所有 Adapter 都放在 GPU 上最简单，但显存有限。S-LoRA 的设计说明了常见方向：大量 Adapter 保存在 host memory，当前请求需要的部分再进入 GPU；GPU 侧使用统一或分页式的内存管理降低不同 rank/size 带来的碎片。

可以把驻留分为：

```text
remote/object storage
  → local disk cache
  → host memory adapter cache
  → pinned staging
  → GPU adapter slots
```

请求延迟取决于命中层级：

$$
T_{\text{request}}
=
T_{\text{queue}}
+ T_{\text{resolve}}
+ T_{\text{load}}
+ T_{\text{prefill}}
+ T_{\text{decode}}
$$

若只报告已驻留 Adapter 的 TTFT（Time to First Token，首字延迟），会完全掩盖版本解析 $$T_{\text{resolve}}$$ 与冷加载 $$T_{\text{load}}$$ 的开销。容量规划应分别给出 GPU 命中、主机内存命中以及磁盘/远端未命中的延迟分布。

## Eviction 不能只看 LRU

简单 LRU 会逐出最久未使用 Adapter，但 Serving 还要考虑：

- Adapter 是否仍被 active requests 引用；
- 是否有排队请求即将使用；
- 加载成本和大小；
- 租户优先级与保底驻留；
- 热度预测和突发流量；
- 同 Adapter 的不同 revisions 是否可共存；
- GPU slot 是否被 CUDA Graph 或 kernel metadata 引用。

一个 Adapter slot 至少需要 reference count 或 generation/version。不能在 request 仍 Decode 时复用 slot 给另一个 Adapter，否则下一 Token 会静默切换模型。

安全替换流程类似：

```text
mark old slot draining
  → stop assigning new requests
  → wait for active references to reach zero
  → invalidate old content-cache mappings; check graph compatibility
  → load and verify new immutable revision
  → atomically publish new slot mapping
```

## 调度器要不要等待相同 Adapter

假设 Adapter A 每毫秒都有请求，Adapter B 每秒只有一个请求。若只追求 Adapter locality，B 会长期等待；若每次都立即把 B 插入 batch，低秩 kernel segments 会变碎。

可以给等待设置上限：

- 在短窗口内聚合同 Adapter 请求；
- 超过 deadline 后允许异构混批；
- 为高优租户预留 token budget，而不是永久 GPU slot；
- Prefill 和 Decode 分别设置 batching 策略；
- 把 Adapter load 纳入 admission control，避免接收后才发现没有可用 slot。

衡量调度器时需要同时看：

- 每个 Adapter / 租户的 TTFT 与 TPOT（Time Per Output Token，单 Token 生成耗时）；
- deadline miss 和 starvation；
- Base batch occupancy；
- 每步 Adapter segment 数；
- Adapter GPU/host cache hit ratio；
- load/eviction bytes 与 stalls。

Aggregate throughput 可能很好，却把长尾 Adapter 饿死。

## Prefix Cache 与 KV Cache 必须包含 Adapter 身份

即使两个请求拥有完全相同的 prompt tokens，只要 Adapter 不同，它们经过 Linear/Attention 后的隐藏状态通常也不同。由 Adapter A 产生的 KV Cache 不能直接给 Adapter B 使用。

Prefix cache key 至少应包含：

```text
base_model_revision
adapter_id + immutable_revision
token_ids / parent_block_hash
position and attention configuration
multimodal input identity if present
```

只使用可变名称 `customer-support/latest` 不安全：当 alias 指向新 revision 时，旧 KV blocks 仍可能命中。请求进入系统时应把 alias 解析成 immutable Adapter revision，并让整个请求生命周期保持不变。

如果 Adapter 只作用于非常靠后的模块，理论上某些更早层的中间结果可能复用，但这需要 layer-aware cache contract；普通 KV Cache 包含各 Attention layer 的状态，默认应把 Adapter revision 纳入身份。

### 区分 KV 内容缓存与 CUDA Graph 执行图缓存

与保存张量计算结果的 KV Cache 不同，CUDA Graph 缓存的是**内核执行拓扑与缓冲区地址**，两者不应套用同一套等价关系。只要 Adapter 权重装入固定地址的 GPU slots，rank/shape 与内核路径兼容，且每轮 replay 前正确更新 `token → slot` 映射表与静态输入缓冲区，多个不同 Adapter 可以复用同一张图。以 [vLLM v0.25.0 的 `BatchExecutionDescriptor`](https://docs.vllm.ai/en/v0.25.0/api/vllm/v1/worker/gpu/cudagraph_utils/#vllm.v1.worker.gpu.cudagraph_utils.BatchExecutionDescriptor) 为例，图选择键包含 graph mode、token/request 数量、uniform token count 和 active LoRA 数量，而没有把具体 Adapter ID 作为字段；[PyTorch CUDA Graph 文档](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-graphs)也明确说明，保持固定地址的静态输入缓冲区可以在每次 replay 前写入新的内容。

因此，热替换 Adapter revision 时需要更新其内容缓存身份与 slot generation，并等待旧的在途执行排空；是否需要重新捕获 CUDA Graph，则取决于图的缓冲区地址、shape、rank 范围与执行路径是否仍然兼容。只有当特定实现把具体 Adapter 分支或专用权重指针静态固化进计算图时，才需要按 Adapter 区分或重建图。

## Tensor Parallel 下 LoRA 怎样切

在张量并行（Tensor Parallel，TP）下，LoRA 必须严格跟随 Base Linear 的逻辑切分方式。以带缩放的增量权重：

$$
\Delta W = s B A \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}
$$

为例（设共有 $$p$$ 个 TP rank，第 $$k$$ 张卡持有分片 $$W^{(k)}$$）：

- **Column-parallel（按输出维 $$d_{\text{out}}$$ 切分）**：输入 $$X$$ 在各 rank 上复制，Base 权重切分为 $$W^{(k)} \in \mathbb{R}^{(d_{\text{out}}/p) \times d_{\text{in}}}$$。此时最直接的做法是各 rank 复制完整的 $$A \in \mathbb{R}^{r \times d_{\text{in}}}$$，仅把 $$B$$ 沿输出维切分为 $$B^{(k)} \in \mathbb{R}^{(d_{\text{out}}/p) \times r}$$——各卡本地完成 $$H = X A^T$$ 与 $$\Delta Y^{(k)} = s H (B^{(k)})^T$$ 后直接加到 $$X (W^{(k)})^T$$，**无需引入任何额外集合通信**（也可按特定内核契约沿 $$d_{\text{in}}$$ 切分 $$A$$ 并对极小的 $$n \times r$$ 中间结果做一次归约）；
- **Row-parallel（按输入维 $$d_{\text{in}}$$ 切分）**：输入 $$X^{(k)} \in \mathbb{R}^{n \times (d_{\text{in}}/p)}$$ 与 Base 权重 $$W^{(k)} \in \mathbb{R}^{d_{\text{out}} \times (d_{\text{in}}/p)}$$ 沿输入维切分。此时 $$A$$ 的输入列同样切分为 $$A^{(k)} \in \mathbb{R}^{r \times (d_{\text{in}}/p)}$$，$$B$$ 在各 rank 复制。各卡可在本地算出局部增量 $$s (X^{(k)} (A^{(k)})^T) B^T$$ 并先与 Base 局部输出相加，再借助原本就必须执行的 **一次共享 AllReduce** 合并全量结果（或者先对小矩阵 $$H^{(k)} = X^{(k)} (A^{(k)})^T$$ 归约，待 Base AllReduce 完成后再一次性加上 $$s H B^T$$，切忌把归约后的完整 $$\Delta Y$$ 又重复送进 Base AllReduce 导致增量放大 $$p$$ 倍）；
- fused QKV、GQA、vocab parallel 和 MoE experts 各有特定的 shard 轴；
- 若 Adapter checkpoint 以未分片的 PEFT 格式保存，加载器需在装载阶段按目标 TP 布局完成切分与重排。

核心原则不是死记固定模板，而是确保每个 rank $$k$$ 上 $$A, B$$ 产生的局部贡献与本卡的 Base 分片 $$W^{(k)}$$ 对应同一段逻辑增量 $$\Delta W^{(k)}$$，并在正确的边界完成必要的集合通信（collective）。

TP=1 验证通过并不代表 TP=4 的 Adapter 布局正确，必须把分布式聚合后的 global output 与单卡 reference 逐项对比。

## Quantized Base Model 与 LoRA 的 Dtype 边界

Base weight 可以是 INT4/INT8/FP8，LoRA 常为 FP16/BF16。计算可能是：

```text
quantized base GEMM → accumulation/output dtype
BF16/FP16 LoRA GEMMs
→ scaled add
```

要明确：

- Base GEMM accumulation dtype；
- LoRA input 是否复用量化前 activation；
- $$A,B$$ 的 dtype 和 scale；
- 两条路径在哪里相加；
- Tensor Parallel reduction 在相加前还是相加后；
- CUDA Graph 是否捕获稳定的 Adapter pointers。

直接把 LoRA merge 进量化 weight 会触发重新量化，误差与 scale 也会变化；Online low-rank branch 更灵活，但要承担额外 kernel 和 memory reads。

## 动态加载是一个安全边界

允许 API 动态指定任意 Adapter path，会把文件系统和模型加载权限暴露给请求方。生产环境应区分控制面与数据面：

```text
control plane:
  authenticate → fetch allow-listed artifact → verify manifest/checksum
  → scan/convert → register immutable revision

data plane:
  request references registered adapter id/revision only
```

不要让普通生成请求携带服务器本地路径或任意远程 URL。Adapter artifact 应采用安全张量格式（例如 `safetensors`，避免 Python `pickle` 反序列化带来的任意代码执行风险），严格限制 tensor shape/size、target modules、rank 和总显存预算；加载失败时要保证旧 revision 依然可用，不能留下半写入的脏 slot。

多租户系统还要防止某租户通过大量冷 Adapter 请求反复冲刷 GPU cache，影响其他租户。Admission control 应限制每租户的注册数量、冷加载带宽、并发和驻留预算。

## 正确性测试怎样做

应先建立逐 Adapter reference：

1. Base Model 单独输出；
2. 将 Adapter merge 到 FP reference weight 后输出；
3. Online LoRA branch 输出；
4. 混合 Adapter batch 中每个请求的输出；
5. Prefill 与逐 Token Decode；
6. TP=1 与目标 TP layout；
7. Adapter eviction/reload 前后；
8. Prefix/KV Cache hit 与 miss；
9. dynamic revision 切换时的 in-flight request。

比较不能只看最终自然语言是否相似。至少对 selected layer outputs、logits、next-token ids 和多步 Decode 做数值或确定性验证。

构造混批时要覆盖：

- base-only 与多个 Adapters 同时存在；
- 相同名称不同 revisions；
- 不同 ranks 和 target modules；
- Adapter segment 长度为 1；
- Prefill 长短差异极大；
- GPU cache miss 与并发 eviction；
- 请求取消后 reference count 回收。

## 性能 Benchmark 应怎样设计

至少分开报告：

### Kernel 层

- $$n$$、$$d_{\text{in}}$$、$$d_{\text{out}}$$、rank $$r$$；
- Adapter segment 数与长度分布；
- Prefill/Decode；
- Base GEMM 与 LoRA Shrink/Expand 两阶段耗时；
- gather/scatter、metadata 与 launch 开销；
- dtype、quantization、TP size。

### Engine 层

- tokens/s、TTFT、TPOT、P99；
- 活跃 Adapter 数与请求热度分布（例如 Zipf 长尾分布 vs 均匀分布）；
- GPU/host cache hit ratio；
- 冷加载、eviction 与 H2D（Host-to-Device，主机到显存）传输字节数；
- 每 Decode step 的 Adapter segment 数；
- CUDA Graph hit ratio；
- 每租户 fairness 与 deadline miss。

### 容量层

- Base Model 与 KV Cache 占用；
- 每个 Adapter 的实际与预分配字节数；
- `max_lora_rank` padding 浪费；
- GPU slots、host cache 和 remote storage 容量；
- workload 热度变化后的缓存抖动（thrashing，即刚加载又被立刻换出）临界点。

只用 4 个常驻 Adapter、均匀请求做测试，会掩盖真实多租户 workload 的长尾和冷加载问题。

## 一条可执行的落地路径

1. **固定 Base revision 与 Adapter schema**：明确 target modules、rank、scale 和 layout；
2. **实现单 Adapter Online Branch**：与 merge 后 reference 比较 logits；
3. **加入 Base-only + 双 Adapter 混批**：验证 token→Adapter 映射；
4. **分别优化 Prefill 与 Decode**：不要假设同一 kernel 最优；
5. **建立 immutable Adapter registry**：请求只引用已验证 revision；
6. **加入 Host/GPU Cache**：先做 reference count，再做 eviction policy；
7. **让 Prefix/KV Cache Key 包含 Adapter revision**；
8. **适配 TP 与量化路径**：逐 tensor 检查 logical shard；
9. **为调度器加入 Adapter locality 与 deadline**：防止长尾 starvation；
10. **做故障与安全测试**：坏 artifact、超大 rank、取消、热更新和 cache thrash；
11. **用真实热度分布验收**：同时报告吞吐、P99、命中率与租户公平性。

## 常见误区

### “LoRA 很小，所以 Serving 开销可以忽略”

参数量小不代表运行时免费。Decode 中许多 rank 很小、segment 很短的 GEMM 容易被 launch、gather/scatter 和 metadata 开销主导。

### “相同 Prompt 可以跨 Adapter 复用 KV Cache”

Adapter 改变层输出，KV 状态通常也改变。缓存身份必须包含 Base 与 Adapter 的不可变 revisions。

### “把请求按 Adapter 分组就能获得最佳性能”

过度等待相同 Adapter 会牺牲长尾延迟与公平性。调度器要在 locality 和 deadline 之间折中。

### “Adapter 加载成功就说明 Layout 正确”

QKV、gated MLP、MoE 和 TP layout 错误可能完全不报 shape error，却产生错误 logits。

### “动态加载接口只是运维便利功能”

它同时是 artifact、文件系统、显存和多租户资源的控制面，必须鉴权、验证、限额并使用 immutable revision。

## 小结

Multi-LoRA Serving 把一份共享 Base Model 变成许多逻辑模型，但系统必须在每个 Token 上保持 Adapter 身份：

1. Base GEMM 可跨所有请求共享，LoRA 的两次低秩计算按 Adapter segments 执行；
2. Prefill 是较大的 segmented GEMM，Decode 更像大量小 GEMV，两者优化重点不同；
3. Grouped/segmented kernel 减少逐 Adapter launch，但要求严格的 token→Adapter mapping；
4. 不同 ranks、target modules、fused weights、TP 和量化会改变 Adapter layout；
5. Host/GPU 分层 cache 解决容量，reference count 与 immutable revision 保证热更新安全；
6. 调度器要在 Adapter locality、Continuous Batching、deadline 和公平性之间取舍；
7. Prefix/KV 等内容缓存应区分 Adapter revision；CUDA Graph 按执行拓扑、shape、地址与 LoRA 模式的兼容条件复用，运行时映射必须正确更新；
8. 动态加载属于控制面安全边界，不能让普通请求直接加载任意路径；
9. 验收必须覆盖混批、冷加载、eviction、TP 与多步 Decode，而不只是单 Adapter demo。

延伸阅读：本系列的[结构化生成]({% post_url 2026-08-26-structured-generation-grammar-constrained-decoding %})进一步讨论 JSON Schema、Regex 与 Context-Free Grammar 怎样被编译成逐 Token 状态机，为什么“保证合法格式”不等于“保证内容正确”，以及 Grammar Mask 如何进入 GPU Sampling 的关键路径。

## 参考资料

- [Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)
- [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
- [vLLM: LoRA Adapters](https://docs.vllm.ai/en/latest/features/lora/)
- [vLLM: Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
