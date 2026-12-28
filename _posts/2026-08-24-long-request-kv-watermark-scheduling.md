---
layout: post
title: "长请求治理：Chunked Prefill 之后，KV Cache 怎样避免被长输出占满"
subtitle: "从输入公平调度、动态 KV 准入到高水位保护，理解长尾请求的完整生命周期"
date: 2026-08-24 09:00:00 +0800
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: serving-scheduling
series_order: 30
technology_year: 2023
mathjax: true
tags: [LLM推理, 推理调度, KV Cache]
---

在线 LLM 服务里，长请求往往只占很小比例，却能决定整个集群的尾延迟。一条超长输入会让 GPU 长时间执行 Prefill，后到的短请求迟迟看不到首 Token；一条超长输出则会在 Decode Pool 里停留几千轮，每轮继续增长 KV Cache，最终让新请求连显存准入都做不到。

这两类问题看起来都叫“长请求”，资源形态却不一样：

```text
长输入：短时间内集中消耗 Prefill Compute，并一次建立大量 KV
长输出：长时间占用 Decode Slot，每轮追加 KV，持续消耗带宽与容量
```

Chunked Prefill 能把长输入拆成多个有界片段，让短请求穿插执行；它不会缩短总输入，也不会限制输出随后增长到多长。只完成 Chunked Prefill，系统仍可能在 Decode 阶段被少量长序列拖入 KV 高水位。

因此完整的长请求治理需要三条控制线同时工作：

1. **执行公平**：长输入在 Chunk 边界让出 GPU，但不能永久饥饿；
2. **内存准入**：新请求进入前，要考虑 Active Sequence 的未来 KV 增长；
3. **高水位保护**：当预测失效或输出异常变长时，系统有逐级、可解释的降压动作。

本文沿着一条请求从等待、Prefill、Decode 到结束的生命周期，说明 Token Budget、Time Budget 与 KV Budget 怎样配合，以及哪些“保护动作”会改变请求语义、必须由接口契约明确授权。

## 1. 平均长度为什么掩盖不了长尾

假设 95% 请求输入 1K Token、输出 200 Token，剩余 5% 请求输入或输出 32K。平均值看起来可能还能接受，但资源驻留不是简单平均：

- 长 Prefill 的单轮 Kernel 时间远大于短 Decode；
- 长输出持有 KV 的时间是普通请求的数十倍；
- KV 未释放前，后续请求无法使用这些 Block；
- 一次长 Kernel 会同时推高一批 Decode 请求的 TPOT；
- 多个长请求在同一实例相遇，会产生局部热点。

排队系统的尾部由服务时间分布和资源相关性决定。仅用平均 ISL/OSL（Input/Output Sequence Length，输入/输出序列长度）配容量，会漏掉“长输入与长输出是否出现在同一请求”“是否集中到同一租户”“是否在同一时间 Burst”等关键结构。

工作负载至少要保存联合分布：

$$
P(\mathrm{ISL}, \mathrm{OSL}, \mathrm{arrival}, \mathrm{tenant}, \mathrm{priority}, \mathrm{prefix\_hit})
$$

而不是分别采样两个边缘平均值。

## 2. 长输入与长输出分别伤害什么指标

TTFT 应按首 token 真正对客户端可见之前的关键路径计量。把各项定义为不重叠、且确实位于这段路径内的时间，可粗略写成：

$$
\mathrm{TTFT} = T_{\text{queue}} + T_{\text{prefill}} + T_{\text{post\_prefill}\to\text{first\_token}}
$$

普通自回归模型在 Prefill 的最后位置就得到首 token 的 logits，不必再做一次完整 Decode 前向。最后一项包括尚未计入的采样与发送；在 Prefill/Decode 分离（P/D 分离）架构中，只有当系统确实把 P→D 移交（handoff）、D 侧排队或额外计算放在首 token 发出前时，才计入这些开销。若 P 节点已直接返回首 token，随后的 KV 传输影响的是后续 ITL，不能重复计入 TTFT。

长输入主要增加 Prefill 计算与排队。如果同一 GPU 上还有 Active Decode，一个完整长 Prefill 还会让这些请求等待更久才得到下一 Token。

TPOT/ITL 则依赖每轮 Decode 的排队与执行：

$$
\mathrm{TPOT}_i =
\frac{T_{\text{last\_token},i} - T_{\text{first\_token},i}}
{N_{\text{output},i} - 1}
$$

这一定义只适用于 $$N_{\text{output},i} \ge 2$$，衡量的是该请求的平均相邻 token 间隔，不代表每个单步间隔都满足 SLO。只输出 1 个 token 的请求没有可观测的生成间隔，应记录 TPOT 为 `N/A`，不能除以零或用 0 参与平均。

长输出本身未必让单轮变慢，但它长期留在 Active Batch 中，KV Length 持续增加；达到较大并发时，每轮 Attention 读取的总 KV 更多，其他请求也会受到影响。

因此“短请求优先”不能只看输入长度，也不能只在 Prefill Queue 排序。系统要同时管理首 Token Deadline、逐 Token 进度和内存驻留时间。

## 3. 一条请求应有显式状态机

长请求治理很容易在多个队列中失去一致状态，因此先把生命周期的状态转移画清楚：

```text
WAITING_ADMISSION
  ├─(reject)──────────────────────► REJECTED
  └─(admit)──► PREFILL_READY ◄──► PREFILL_RUNNING ──► PREFILL_PAUSED
                                         │                  │
                                         │ (prefill done)   └──(resume)──► PREFILL_READY
                                         ▼
                                    DECODE_READY ◄──► DECODING ──► FINISHED
                                         ▲               │
                                         │(restore KV)   ▼ (KV pressure)
                                         └─────── DECODE_PREEMPTED ──(recompute)──► PREFILL_READY

* 任一活动状态遇到客户端取消、超时或故障，均可转入 CANCELLED / ABORTED
```

`PREFILL_RUNNING` 可以直接完成并进入 `DECODE_READY`，也可因配额让出经 `PREFILL_PAUSED → PREFILL_READY` 恢复；`DECODING` 正常情况下直接进入 `FINISHED`，只有触发显存抢占时才转入 `DECODE_PREEMPTED`，随后按保留 KV（恢复回 `DECODE_READY`）或释放重算（回到 `PREFILL_READY`）继续执行。

每个状态至少绑定：

- 已完成的 Token 进度；
- 当前 KV Block 与逻辑位置；
- 还需要的 Prompt Token；
- 已生成和允许生成的最大 Token；
- Deadline/Priority/租户配额；
- 抢占次数与累计服务时间；
- 是否可以重算、Swap 或迁移；
- 客户端是否仍连接。

调度器不能只维护“这是 Prefill 还是 Decode”。Prefix Cache 命中、Chunked Prefill、推测 Token 和恢复请求都可能让进度一次移动不同数量。

## 4. Chunked Prefill 改变的是执行粒度

若 Prompt 长度为 16K，Chunk Size 为 2K，完整 Prefill 不再一次执行，而是：

```text
round 1: prompt[0:2K]
round 2: prompt[2K:4K]
...
round 8: prompt[14K:16K]
```

每块必须读取之前块生成的 KV，并使用全局 Position。它不是八条独立 Prompt，也没有减少总 Attention 工作。

收益来自每轮占用变得有界：Scheduler 可以在 Chunk 之间插入短 Prefill 与 Decode Token，避免一个 16K Kernel 连续阻塞所有请求。

但“支持切块”只是执行能力，真正的公平性取决于谁获得下一块。如果长请求每轮都立刻获得下一个 Chunk，它仍然会连续占用 Prefill 预算；如果永远优先新到短请求，长请求又可能无法完成。

## 5. 固定 Chunk Size 不能直接代表公平

相同 Token 数的 Chunk，执行时间可能差很多：

- 当前 KV Length 不同；
- Attention Backend 与模型结构不同；
- Batch 中 Decode 数量不同；
- Prefix Cache 命中改变 Query Length；
- MoE Expert 路由和通信负载不同；
- MultiModal Span 可能不能任意切分。

因此仅设置 `chunk_size=2048`，只能约束 Token Work，不能保证每轮 GPU 时间相同。

更完整的调度会同时使用：

```text
token budget：本轮最多推进多少 Token
time budget：本轮预计允许占用多少时间
memory budget：本轮最多新增多少 KV Block
```

三者分别约束吞吐形状、延迟干扰和容量安全。

## 6. 基于配额的让出与恢复

一种可解释策略是给长 Prefill 发放有限执行配额：

1. 请求获得一个或若干 Chunk；
2. 配额耗尽后，在 Chunk 边界保存进度并回到 Ready Queue；
3. 短请求先使用释放的时间/Token 预算；
4. 长请求按累计等待或让出次数提高恢复优先级。

可以定义一个简单 Aging Score：

$$
\mathrm{priority}_i
= \mathrm{base}_i
+ \alpha \cdot \mathrm{wait}_i
+ \beta \cdot \mathrm{yields}_i
$$

其中 `base` 由业务优先级决定，`wait` 防止长时间排队，`yields` 补偿已经多次主动让出的请求。

公式不是唯一方案。关键不变量是：短请求能穿过长工作，长请求也有可证明的最终进展；不能只优化 P50，却让某些请求无限等待。

## 7. Prefill 暂停后必须保留什么

在 Chunk 边界暂停长 Prefill 时，已经完成的前缀 KV 是继续执行的断点。恢复必须保持：

```text
computed_tokens
logical positions
KV block table / ownership
prefix cache references
attention mask state
model / adapter / tokenizer identity
```

如果暂停时释放 KV，恢复就要重算已完成前缀；如果保留 KV，它会在等待期间占用容量。Scheduler 实际是在 Compute Waste 与 Memory Residency 之间选择。

长 Prefill 数量少时，保留断点通常合理；系统接近 KV 高水位时，可能把低优先级暂停请求的 KV Offload 到 CPU，或释放后允许重算。无论哪种方式，都要在状态中记录，不能让 Scheduler 以为 Block 仍在 GPU。

## 8. Prefix Cache 命中会改变长输入的真实工作

两条 32K Prompt 的成本可能完全不同：

```text
request A: 30K prefix hit + 2K uncached
request B: 0 prefix hit + 32K uncached
```

调度优先级和 Chunk 数量应基于 `uncached_tokens`，而不是原始 ISL。感知前缀缓存位置的路由器（Cache-Aware Router）还要把命中收益与实例负载一起权衡：为了多命中 2K Token，把请求送到已经严重拥塞的 Worker，反而可能恶化 TTFT。

Prefix Cache 命中减少 Prefill Compute，却不会消除最终 Active Context 的 KV 容量。如果命中的 Block 位于远端或主机内存、需要重新加载（onboard）回 GPU HBM，Admission 仍要为它们分配可读显存。

## 9. Prefill 结束不是内存压力结束

以保存完整上下文的标准自回归 Attention 为例，Prefill 为 $$N_{\text{in}}$$ 个输入位置建立 KV，并产生第一个输出 token。这个刚采样的 token 还没有作为模型输入处理，因此没有它自己的 KV。若在每次前向与采样完成后观察，令 $$N_{\text{generated}}(t)$$ 包含首 token、且不采用推测解码，则已物化的有效 KV 位置数为：

$$
N_{\text{KV}}(t) = N_{\text{in}} + \max\bigl(N_{\text{generated}}(t) - 1,\, 0\bigr)
$$

下一次 Decode 把刚采样的 token 作为输入，补齐它的 KV，再采样一个新 token。对一条输出上限为 $$O_{\max}$$ 的请求，普通路径在生成结束前最多还会物化 $$\max(O_{\max}-1, 0)$$ 个输出位置；32K 的上限依然意味着接近 32K 的后续增长。推测验证临时槽位、下一步预分配、物理 Block 向上取整及共享前缀另行计数，不能把这里的有效 KV 游标直接当成 allocator 的已占用字节。多个请求同时增长时，当前空闲 Block 并不能代表未来安全。[Transformers 的缓存生成循环](https://huggingface.co/docs/transformers/main/cache_explanation)也明确先前向、再采样并将结果作为下一轮输入。

这正是长输出与长输入治理的分界：Chunked Prefill 可以控制“输入 KV 多快建立”，却不能阻止 Decode 在几千轮内把 Pool 推向满载。

## 10. 为什么不能为 `max_tokens` 全额预留

一种保守方案是在请求进入时按 `input_tokens + max_tokens` 再向物理 Block 边界取整，预留整个请求的 KV 增长空间。它比普通路径实际最多需要的 $$N_{\text{in}} + O_{\max} - 1$$ 略多 1 个槽位，但要确保系统整体不 OOM，仍需额外计入 kernel workspace、推测槽位、其他请求与 allocator 开销。更重要的是，这种全额预留会严重压低并发：大量请求会提前生成 EOS，预留显存长期闲置。

完全不考虑未来增长则走向另一端：当前 Batch 可以装下，但几十轮后所有请求一起增长，Scheduler 只能频繁抢占。

更实用的是动态准入：

```text
current committed KV
+ bounded near-term growth reserve
+ safety watermark
<= physical KV capacity
```

Near-term Reserve 可以按未来若干 Scheduler Iteration、长度分位数、Priority 与可抢占性估算。它不能提供绝对不抢占保证，但能避免在明显不可持续的状态下继续接纳新请求。

## 11. 把 KV Pool 划成多个压力区间

可以用三个水位表达逐级压力，约定 $$0 < \text{low} < \text{high} < \text{emergency} < 1$$，$$u$$（`usage`）是同一 KV pool 的占用比例。调度器先检查 allocator 能否为当前动作分配所需 blocks；若不能，优先进入 Exhausted 分支。仍能分配时，再按以下互斥区间分类：

```text
normal       : 0 <= usage < low
pressure     : low <= usage < high
critical     : high <= usage < emergency
emergency    : emergency <= usage <= 1, allocation still feasible
exhausted    : required blocks cannot be allocated (checked first)
```

水位不是为了制造更多配置，而是让动作按风险递增：

| 区间 | 推荐动作 |
| --- | --- |
| Normal | 正常准入与批处理 |
| Pressure | 降低新 Prefill/Sequence 准入，偏向完成 Active Request |
| Critical | 停止低优先级准入，路由分流，选择性抢占/Offload |
| Emergency | 停止新增准入，使用预留空间推进可完成请求；不足以安全增长时，强制执行受支持的抢占/Offload 或按契约终止 |
| Exhausted | 失败关闭（Fail closed）；不得无 Block 继续写 KV |

例如水位为 0.6、0.8、0.9 时，$$u = 0.95$$ 且仍能满足本轮分配属于 Emergency，不会落入无动作的空档。混合 KV groups、预留和异步释放可能使 allocator 在总占用低于 100% 时就无法满足某次申请，因此 Exhausted 以实际分配能力为准；阈值还必须为 Kernel Workspace、异步释放延迟和 Block 对齐留出余量，不能把理论 100% 容量当作安全终点。

要真正防止 OOM 抖动，水位线还必须配合两条边界机制：

- **迟滞回差（Hysteresis）防准入震荡**：不要用同一个阈值同时决定“进入高压”和“恢复放行”。如果 ≥ 80% 进入 `Critical`，而在刚跌到 79.9% 时就立刻重新放开准入，几条排队请求一拥而入又会把水位瞬间顶回 80% 以上，造成反复进出高压区的抖动。工程上应将退出阈值设低于进入阈值（例如 ≥ 80% 进入 `Critical`，待回落至 ≤ 75% 才恢复常规准入）。
- **打破 KV 死锁与活锁**：如果在 `Emergency` 下所有运行中的 Decode 请求下一轮都需要新 Block，而可用 Block 已归零，此时若拒绝抢占任何请求，整批序列都会互相卡住形成 **KV 死锁**；反过来，若抢占释放空间后又立刻接纳新请求或马上拉回同一受害请求，则会陷入反复驱逐/重算的**活锁（thrashing）**。因此 `Emergency` 必须严格封死新准入，先靠预留空间把接近完成的请求送出系统，仍不足时果断按 Victim Score 抢占或卸载最低价值请求，并限制单请求的重复抢占次数。

## 12. 高水位时先做什么，后做什么

一条相对温和的降压顺序是：

```text
1. 停止把新请求路由到该实例
2. 暂停本地新 Prefill Admission
3. 让接近完成的 Active Decode 优先释放 KV
4. 降低低优先级并发或迁移可迁移请求
5. Offload / Recompute 可恢复状态
6. 仅按明确契约终止异常或可重试请求
```

顺序背后的原则是先停止增加压力，再帮助已有工作完成，最后才采取会增加计算、传输或改变客户端结果的动作。

如果一到高水位就随机杀请求，系统虽然不 OOM，却把容量问题变成不可预测的业务失败。

## 13. Engine 和 Global Router 必须形成闭环

本地 Engine 最早知道 KV Block、Active Sequence 和每轮时间；Global Router 决定新流量继续去哪台实例。两者需要共享至少：

```text
ready / draining state
waiting prefill work
active decode sequences
KV used / free / reserved blocks
preemption rate
predicted TTFT / TPOT
prefix cache locations
watermark state
```

如果 Engine 已进入 Critical，Router 仍根据旧指标持续发请求，本地 Admission 再聪明也只能堆积或拒绝。Cache Event、Load Event 和实例租约（Endpoint Lease）都要带版本号与过期时间，避免控制面把失联 Worker 误判成低负载节点。

## 14. Decode 抢占有三种不同成本

KV 不足时，可以对某条 Active Request 采取不同策略。

### 14.1 Recompute

释放 KV，稍后从已提交 Token 前缀重新 Prefill。它节省传输，但浪费 GPU Compute；上下文越长，重算越贵。

### 14.2 Swap/Offload

把 KV 卸载（Offload）到 CPU/SSD，恢复时再重新载入（Onboard）。它保留计算结果，却消耗 PCIe/网络与 Host Memory，可能干扰前台请求。

### 14.3 Migrate

把请求状态转移到另一个 Decode Worker。除了 KV，还要迁移 Token、Position、Sampling RNG、Grammar/Stop 状态和 Adapter 身份；目标端必须有兼容模型与容量。

选择可以基于成本：

$$
C_{\text{recompute}}
\quad\text{vs}\quad
C_{\text{offload}} + C_{\text{onboard}}
\quad\text{vs}\quad
C_{\text{migrate}}
$$

并加入 Deadline 与目标端排队。不存在对所有长度和互联都最优的固定模式。

## 15. 抢占对象不能只选“最大 KV”

释放最大请求能最快回收空间，却可能杀伤一个即将完成、已经等待很久的高价值请求。

Victim Score 可以综合：

- 可释放 KV Bytes；
- 已完成比例与预计剩余 Token；
- 重算/传输成本；
- 业务 Priority 与 Deadline；
- 累计抢占次数；
- 客户端是否允许重试；
- 目标 Worker 的 Prefix/Adapter Locality。

系统还应限制同一请求的抢占次数。反复释放、恢复、再释放会产生反复颠簸（Thrashing），既完不成请求，又持续空耗算力与带宽。

## 16. “异常长输出”必须由接口契约定义

输出很长不代表模型异常。代码生成、长报告和推理任务本来就可能需要大量 Token。服务端不能因为系统压力大，就在未声明的情况下截断结果。

可安全执行的硬限制包括：

- 客户端传入的 `max_tokens`；
- 模型或服务公开的最大上下文；
- 明确的租户 Token/成本配额；
- 客户端取消或 Deadline 到期；
- 已声明的安全与内容策略。

“检测到循环输出”也要谨慎。重复字符串可能是有效数据。若提供重复检测，应作为显式产品选项，返回独立 `finish_reason`，并允许任务类型配置，而不是隐藏在 Scheduler 中。

## 17. 结束原因要区分容量保护与模型完成

至少需要区分：

```text
stop          正常 EOS 或 Stop Sequence
length        达到请求/服务长度上限
cancelled     客户端主动取消
deadline      SLO/业务 Deadline 到期
preempted     状态被保存或将重算，尚未最终失败
overload      准入前因容量不足拒绝
aborted       运行中按明确策略终止
error         运行时故障
```

把高水位终止伪装成 `stop`，会让调用方以为回答完整。可恢复抢占也不应该先向客户端发送最终错误，再后台继续。

## 18. FairBatching 解决的公平与内存公平不同

FairBatching 通过 TTFT/TPOT 进度与 Slack 决定批次形成，主要约束时间上的服务公平。KV 高水位还带来内存公平：一条长序列可能在很多轮内占用远多于其他请求的 Block。

两者要联合：

```text
time entitlement：请求多久应获得一次执行
memory entitlement：请求可以长期占用多少可抢占状态
```

只做时间公平，可能让所有请求都按时推进，直到 KV 一起增长并撞墙；只做内存上限，又可能频繁抢占长但重要的请求。

租户级策略可以给交互、批处理、Agent 和离线作业不同权重，同时保留 Aging，避免低优先级永远无法完成。

## 19. SLO 优先级不能等同于静态队列优先级

静态 High/Low Priority 简单，却不反映请求离 Deadline 还有多远。一个低等级请求可能已经等了很久，而一个高等级请求刚刚到达且余量充足。

先计算剩余预算 $$b_i = \mathrm{deadline}_i - \mathrm{now}$$，并把时间统一到同一单调时钟的秒为单位。只对 $$b_i > 0$$ 且预测剩余服务时间 $$s_i \ge 0$$（即估算的 `predicted_remaining_service`）的可服务请求定义无量纲紧迫度：

$$
\mathrm{urgency}_i
= \frac{s_i}{b_i}, \qquad b_i > 0
$$

值越大，越可能错过目标；当比值超过 1 时，按当前预测，即使立即执行也来不及在剩余预算内完成。预测要考虑当前 KV Length、所在 Worker、Batch Shape 与可能的抢占成本。

对 $$b_i \le 0$$ 必须先走过期分支，不能继续做除法：有硬取消或降级契约的请求按契约处理；已经违反软 SLO 但仍需完成的请求进入单独的过期队列。过期队列使用明确的容量份额、租户权重与 Aging，兼顾继续完成和防饥饿，避免负紧迫度把它们永久排到队尾，也避免无限大的分数占满所有资源。已经完成的请求则直接回收，不再参与排序。

硬业务优先级仍可作为权重或保留容量，而不是完全被模型预测取代。若预测失效，Scheduler 应回退到可解释的 Priority + Aging 策略。

## 20. P/D 分离后长请求跨越两个准入器

P/D 架构中，Prefill Admission 成功不代表 Decode 一定有容量。若 P 持续接收长输入并快速产出大型 KV，而 D Pool 已接近高水位，会出现：

```text
P finished
→ KV waiting for handoff
→ D cannot admit
→ P/host buffer retained
→ transfer queue and memory grow
```

因此 P Admission 需要看到 D 的预测容量，或者系统要为已接受的 Prefill 预留 Decode Handoff Credit。

Credit 可以按 KV Bytes、目标 D Class 和有效期发放。没有 Credit 时，P 应延迟或拒绝低优先级请求，而不是算完再发现无处可去。

## 21. Cache-Aware 路由也要看长输出驻留

Router 常把请求送到 Prefix 命中最多的 Worker。但一个拥有长 Prefix 的 Worker 可能同时承载许多长输出，KV 已接近 Critical。

更完整的成本函数是：

$$
\mathrm{Cost}_j =
C_{\text{uncached\_prefill},j}
+ C_{\text{queue},j}
+ C_{\text{transfer},j}
+ C_{\text{future\_KV},j}
+ C_{\text{SLO\_risk},j}
$$

命中价值只是其中一项。Router 还应对持续偏向同一 Worker 设置 Load Penalty 和 Max Wait，防止 Cache Locality 制造热点。

## 22. 多租户环境要防止 KV 容量被单方占满

只限制 QPS 无法控制长请求：一个租户每秒只发一个请求，也可能每条生成数万 Token。

更有意义的配额包括：

- 并发 Active Sequence；
- 输入/输出 Token Rate；
- KV Token-seconds 或 Block-seconds；
- 可驻留/可 Offload KV Bytes；
- 每分钟抢占与重算预算；
- Priority Class 的保留容量。

`KV Token-seconds` 同时反映大小和时间：占 32K KV 一秒，与占 1K KV 三十二秒具有相同的一阶容量面积。它比单次 Token 数更接近长期资源成本。

配额拒绝应发生在 Admission，并返回明确可重试信息；不要等到显存满后随机牺牲其他租户的 Active Request。

## 23. 取消必须尽快传播到 KV Allocator

客户端关闭连接后，如果 Router、Engine 与 Worker 之间的取消信号延迟，模型仍可能继续生成，KV 也继续增长。

取消路径需要：

```text
client disconnect
→ request cancellation epoch
→ stop future scheduling
→ cancel/ignore in-flight result safely
→ release KV / prefix refs / offload buffers
→ publish capacity event
```

GPU Kernel 通常不能任意中断，但本轮结束后必须阻止下一轮。异步 Pipeline 还要防止迟到的 Kernel Completion 把已释放 Block 再次写成有效状态。

取消回收延迟本身应该成为指标，特别是在长输出和工具调用场景中。

## 24. 可观测性要把“正在增长”展示出来

只看当前 `kv_cache_usage_pct`，无法判断水位是在下降还是几十轮后必然撞满。需要同时记录：

```text
active_sequences by priority/tenant
current_kv_tokens / blocks
reserved_growth_blocks
kv_growth_tokens_per_second
low/high/emergency watermark state
waiting_prefill_tokens
prefill_yield_count / wait age
preemption by recompute/offload/migrate
recomputed_tokens / transferred_bytes
admission_reject reason
cancel_to_blocks_freed_ms
TTFT / TPOT / E2E by ISL-OSL bucket
```

Trace 应能回答一条请求为什么暂停、何时恢复、Block 在 GPU/CPU/远端哪个层级，以及最终结束原因。

## 25. 长请求基准不能只使用一条 1M Prompt

单请求最大上下文测试只证明“能算”，不能证明“能稳定承载”。验证矩阵至少包含：

1. **短输入短输出基线**；
2. **长输入短输出**，观察 TTFT 与 Chunk 公平；
3. **短输入长输出**，观察 KV 增长与 TPOT；
4. **长输入长输出**，验证端到端最坏资源；
5. **少量长请求混入大量短请求**；
6. **长请求 Burst 集中到单租户**；
7. **Prefix 高命中但目标 Worker 高水位**；
8. **P/D Handoff 时 D 无 Credit**；
9. **Swap/Recompute/Migrate 交叉**；
10. **取消、Deadline 和 Worker Failure**。

每组都要比较平均值和分位数，并检查低优先级请求最终是否完成。吞吐上升但 P99 或饥饿恶化，不能称为治理成功。

## 26. 正确性测试要覆盖暂停、恢复与释放

长请求路径有大量状态转换，适合做不变量检查：

- `computed_tokens` 单调增加，除非显式进入重算状态；
- 每个逻辑 KV Block 只有合法 Owner/Refcount；
- Offload 成功前不能释放唯一 GPU 副本；
- Migrate Commit 后旧 Worker 不得继续生成；
- Position、RoPE、Sampling RNG 与 Grammar 状态在恢复后连续；
- Cancel/Finish 后 Block 最终回到基线；
- 报告 `stop` 的结果确实正常闭合；
- 达到 Exhausted 时 Fail Closed，不覆盖仍在使用的 Block。

还要做长时间混沌测试：持续混合 Add、Yield、Resume、Preempt、Cancel、Migrate 和 Finish，观察是否存在缓慢 KV 泄漏。

## 27. 一条可落地的调度顺序

可以把每轮决策写成分层过程：

```text
1. 收集已完成/取消请求并释放 KV
2. 更新 Active Request 的进度、增长预测与 Deadline
3. 评估本地水位和全局 Router 状态
4. Critical/Emergency 时先降压并停止新增准入；已有请求只在安全预留与分配检查通过时继续增长
5. 选择紧迫 Decode，保证逐 Token 进度
6. 为可完成或高价值 Prefill 分配 Chunk/Time/KV Budget
7. 用剩余容量填充非紧迫 Decode/Prefill
8. 对暂停请求执行 Aging，并记录恢复资格
9. 提交 Block Allocation 与执行计划
10. Kernel 完成后原子更新进度与 Ownership
```

顺序可以按引擎实现调整，但“回收在分配之前”“高水位先止压”“Allocation 与执行原子对齐”是重要的不变量。

## 28. 与现有技术文章的关系

这篇文章并不替代已有组件：

```text
Continuous Batching → 请求怎样逐轮加入/离开 Batch
Chunked Prefill     → 长输入怎样切成可调度片段
FairBatching        → TTFT/TPOT 时间余量怎样形成 Batch
PagedAttention      → KV Block 怎样按需分配
Mooncake/NIXL       → 分布式 KV 传输与分层缓存（跨内存层和 Worker 移动）
本文                → 长输入与长输出如何形成统一保护闭环
```

真正的生产系统需要这些层共享同一份 Sequence State、KV Identity 和 SLO 语义。各自优化一个局部指标，却不交换状态，最终仍会在边界处失效。

## 29. 结语

长请求治理不是简单地限制最大 Token，也不是把长 Prompt 切块之后就结束。长输入的核心矛盾是一次重计算对其他请求的阻塞，长输出的核心矛盾则是状态在时间和容量上的持续驻留。

Chunked Prefill、Quota 与 Aging 让长输入在 Chunk 边界公平让出；动态 Growth Reserve、P/D Credit 和分级水位让系统在 KV 真正耗尽前停止加压；Recompute、Offload 与 Migrate 提供不同成本的恢复手段；明确的 Finish Reason 又保证容量保护不会伪装成正常答案。

当 Token Budget、Time Budget 和 KV Budget 同时进入调度器，并且 Router 能及时看到 Engine 的水位和增长趋势时，少量长请求才不会把局部压力放大成全局排队。系统也不需要在“让长请求霸占资源”和“粗暴杀掉长请求”之间二选一，而是可以用可测量、可恢复、可审计的方式管理它们的完整生命周期。

## 参考资料

- [快手万擎大模型推理成本和性能优化实践](https://zhuanlan.zhihu.com/p/2067652898524345525)
- [SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills](https://arxiv.org/abs/2308.16369)
- [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal)
- [FairBatching: Fairness-Aware Batch Formation for LLM Inference](https://arxiv.org/html/2510.14392)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [vLLM Optimization and Tuning](https://docs.vllm.ai/en/latest/configuration/optimization/)
- [TensorRT-LLM KV Cache System](https://nvidia.github.io/TensorRT-LLM/features/kvcache.html)
