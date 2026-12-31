---
layout: post
title: "PagedAttention 与 vLLM KV Cache 管理"
subtitle: "一条请求的分块、映射、共享与回收"
date: 2026-02-15
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: kv-cache-memory
series_order: 20
technology_year: 2023
mathjax: true
tags: [KV Cache, vLLM, LLM推理]
---

LLM 服务很难提前知道一次请求最终会占用多少 KV Cache。用户可能只生成一句话，也可能持续输出几千个 token；不同请求又在不同时间到达和结束。如果为每个请求一次性预留最大长度，显存会被大量空槽占据；如果按实际长度反复寻找连续空间，则会遭遇碎片、搬移和扩容难题。

PagedAttention 的出发点不是修改注意力数学公式，而是借鉴操作系统的**虚拟内存分页机制**来重新组织 KV Cache：每条序列在逻辑上仍然连续，物理上却可以分散存放在固定大小的显存块（block）中。Attention kernel 通过每个请求的 block table（类似操作系统的页表）将逻辑块映射到不连续的物理块，既消除了大块连续空间的要求，又支持按需增长。

分页只是地基。vLLM 的实际吞吐还依赖调度器、continuous batching（连续批处理）、专用 kernel 和缓存复用。本文沿着一条请求的完整生命周期，讲清楚这些模块如何协同工作。

## KV Cache 从哪里来

自回归生成通常分成两个阶段：

1. **Prefill**：一次处理 prompt 的多个 token，计算它们的隐藏状态与 K/V；
2. **Decode**：每轮处理一个或少量新 token，新 Query 读取全部历史 K/V。

如果没有 KV Cache，生成第 $$t$$ 个 token 时就要重新为前 $$t-1$$ 个 token 计算 K/V。缓存避免了这部分重复工作，但需要在每层保留历史状态。

设层数为 $$L$$、序列长度为 $$S$$、KV head 数为 $$H_{kv}$$、单头维度（head dimension）为 $$d_h$$，每个元素占 $$b$$ 字节，单条序列的 KV Cache 主体容量约为：

$$
M_{KV}=2LSH_{kv}d_hb
$$

其中系数 $$2$$ 对应 Key 与 Value 两份张量。以一个 32 层、$$H_{kv}=8$$、$$d_h=128$$、BF16（$$b=2$$ 字节）的模型为例，单个 token 就要占 $$2\times32\times8\times128\times2 = 128\text{ KiB}$$，一条 8192 token 的长序列仅缓存本身就消耗 $$1\text{ GiB}$$。缓存随序列长度线性增长，服务端又必须同时容纳大量并发请求，因此真正制约吞吐的往往不是单条序列能否放下，而是在目标延迟下显存池里能并发装下多少 token。

## 连续分配为什么浪费显存

假设模型最大上下文为 8192 token，请求 A 实际使用 300 token，请求 B 使用 5000 token。

第一种常见做法是为每个请求一次性预留 8192 个连续位置：

```text
Request A: [used 300][             reserved 7892             ]
Request B: [used 5000][       reserved 3192       ]
```

这样做地址计算最简单，但会产生严重的**过度预留（内部碎片）**——大量尚未使用、甚至直到请求结束都不会用到的显存被提前锁死。

第二种做法是按当前实际长度分配连续区间，序列变长时再扩容。但随着并发请求交替到达与结束，这种方案会遇到类似动态数组和堆内存的困境：相邻空间往往已被其他请求占据，扩容只能整段搬移已有缓存或寻找更大的连续空洞。久而久之，总空闲显存虽然还够，却拼不出一条足够长的连续区间，这就是**外部碎片**。

LLM 请求有三个特征，让这个问题格外突出：

- 长度事先未知；
- 每个 decode step 都可能增长；
- 请求结束时间不同，分配和释放非常频繁。

## 从 token 序列到固定大小 block

PagedAttention 把逻辑序列切成固定 token 数的块。假设每个 block 容纳 4 个 token，请求包含 10 个 token：

```text
logical block 0: token 0  1  2  3
logical block 1: token 4  5  6  7
logical block 2: token 8  9  _  _
```

这三个逻辑块可以映射到任意空闲物理块：

```text
logical blocks:  [0] [1] [2]
block table:      7  19   3

physical pool:  ...[3]...[7].........[19]...
```

当第 11、12 个 token（下标 10、11）作为模型输入进入前向计算时，它们的 K/V 会直接填入物理块 3 剩下的两个空槽；直到处理第 13 个输入 token（下标 12）之前，引擎才需要申请一块新的物理块。需要注意，这里统计的是**已经过模型前向计算并写入 K/V 的位置**——刚采样出来、尚未送入下一轮 forward 的最新输出 token 还没有生成对应的 K/V；实际引擎也常会提前为下一轮或推测解码（speculative decoding）预留新块。采用分页后，请求既不必在到达时预知最终长度，也不要求新块与旧块在物理显存中相邻。

由于最后一个逻辑块通常不会刚好填满，分页并非绝对零浪费。若每个 block 容纳 $$B_s$$ 个 token，单条序列尾部最多浪费 $$B_s-1$$ 个 token 槽位；与按最大上下文整段预留相比，内部碎片被严格收敛在一个 block 以内。

## Block 中实际保存什么

“每块 4 个 token”只是便于理解的逻辑切片。在物理显存中，一个 KV block（或一组跨层对齐的 block）实际保存的是所有相关层（或某个 KV Cache group 对应层）的 K 与 V，包含全部本地 KV heads 与 head dimension 的元素；不同引擎版本与注意力类型采用的张量维度排列顺序也不尽相同。

设逻辑位置 `position` 从 0 开始编号，一次寻址过程可以概括为：

```text
(request, logical token position)
              │
              ├─► logical_block  = position // block_size
              ├─► offset         = position %  block_size
              ├─► physical_block = block_table[logical_block]
              └─► KV address     = layout(layer, K_or_V,
                                          physical_block, offset,
                                          kv_head, head_dim)
```

PagedAttention kernel 在计算注意力时，不能像连续张量那样顺着一块显存一路线性读取，而是要先查 `block_table` 再跳转到对应物理块收集 K/V。这种**间接寻址**会带来额外的地址查找和元数据准备开销，换来的则是更高的显存有效利用率与动态扩缩能力；高效 kernel 的核心目标，正是把这层间接寻址开销压到足够低，不让它抵消内存管理的收益。

## 一条请求的完整生命周期

### 1. 到达与 token 化

请求先被 tokenizer 转成 token IDs。调度器知道 prompt token 数、最大输出长度、优先级等信息，但不知道请求会在何时遇到停止词，也不知道模型实际生成多长。

### 2. 查询已计算前缀

若启用了 automatic prefix caching（自动前缀缓存），KV Cache manager 会沿着 token 前缀逐段计算链式 block hash，查找显存池中是否已经存在相同前缀的物理块（具体的完整块与细粒度匹配规则见下文）。命中后可直接复用已有 K/V，跳过对应部分的 prefill 计算；但要注意，缓存中只存了各层的 K 和 V，并不包含用于采样下一个 token 的末位 logits。因此即便整条 prompt 100% 命中，引擎通常仍需重新处理最后一个输入 token 来算出 logits（除非额外缓存了隐藏状态或 logits）。

### 3. 预留写入槽位

调度器根据当前算力与显存情况确定本轮允许处理的 token 数；cache manager 计算需要新增多少物理块，从空闲块队列（free block queue）中分配并更新 block table，同时生成 slot mapping（将本轮待写入的新 token 映射到目标物理槽位）及 attention metadata。

### 4. 模型执行

Worker 对本轮调度的 token 执行模型前向计算：先将新生成的 K/V 按 slot mapping 写入已分配槽位，再由 PagedAttention kernel 按每条请求的 block table 读取全部历史 K/V 完成注意力计算。

### 5. 更新状态

前向计算完成后，引擎更新已计算 token 数、采样结果和 block 状态。在经典的完整块前缀缓存方案中，当一个物理块被新写入的 token 完全填满后，就会注册进前缀缓存索引供后续请求复用，尚未填满的尾块则继续归当前请求独占；在包含混合注意力层的模型中，还需遵循各 KV Cache group 对应的状态保存与对齐规则。

### 6. 继续、抢占或结束

若请求尚未生成停止词且未达最大长度，下一轮会沿用现有 blocks，槽位写满时再申请新块；若显存池紧张，调度器可能暂缓接纳新请求，或抢占部分在途请求回收其物理块。请求完成或被取消后，其持有块的引用计数减 1，不再被任何请求引用的块即可归还空闲队列（或保留在前缀缓存池中等待未来命中与按需淘汰）。

整条请求的简化数据流如下：

```text
                  request arrives
                         │
                         ▼
              lookup computed prefix
                         │
                         ▼
         ┌───► reserve blocks / slots
         │               │
         │               ▼
         │     schedule model forward
         │               │
         │               ▼
         │    write new K/V into slots
         │               │
         │   ┌───────────┴───────────┐
         │   ▼                       ▼
         │ request continues   request finishes
         │ (append / allocate) (decrease ref count;
         └───┘  next step       free or keep cached)
```

## 分页与 continuous batching 的协同

Continuous batching 允许每个调度 step 移除已完成请求，再加入等待队列中的新请求。若缓存必须连续分配，batch 频繁变化会带来昂贵的重排；分页后，请求只需携带自己的 block table，物理块可以独立分配和回收。

调度器和缓存管理器因此必须共同决定本轮工作：

- 调度器有 token budget，决定多少 prefill/decode token 可以执行；
- cache manager 有 block budget，判断这些 token 是否有写入空间；
- worker 需要两者生成的 metadata，才能读写正确地址。

只有 PagedAttention kernel，没有与之配套的动态调度，并不能自动得到 vLLM 的整体吞吐；反过来，调度器若忽略缓存容量，也可能过量接纳请求并触发频繁抢占。

## Automatic Prefix Caching 如何复用 block

很多服务请求共享长 system prompt、工具定义或同一文档。相同前缀的 K/V 与后续采样参数无关，可以被复用，从而省掉重复 prefill。

vLLM 的哈希式前缀缓存把第 $$i$$ 个 block 的身份定义为一个链式哈希（以固定的初始种子 $$H_0$$ 为起点）：

$$
H_i=\operatorname{hash}(H_{i-1},\ \text{tokens}_i,\ \text{extra})
$$

把父块哈希 $$H_{i-1}$$ 编入当前块哈希，就能保证此前整条前缀链完全一致；$$\text{tokens}_i$$ 是当前块内的 token 序列，$$\text{extra}$$ 则纳入其他同样会影响 K/V 数值的上下文信息，如 LoRA adapter 标识、多模态输入哈希或缓存隔离盐值（cache salt）。

经典同构 attention 的实现通常只在完整物理 block 边界命中。设 block size 为 4：

```text
Request A: [A B C D] [E F G H] [I J _ _]
Request B: [A B C D] [E F G X] [...]
```

两者只能共享第一块。第二块最后一个 token 不同，从这里开始后续 K/V 都处在不同上下文中；在这种完整块方案里，A 的不完整尾块也不作为完整前缀共享。

这里需要区分**匹配粒度**与**物理存储粒度**。对于普通的单一 attention KV Cache group，默认哈希匹配粒度与其调度物理 block size 相同；而在较新版本 vLLM 的混合 KV Cache 架构中，引入了 `prefix_match_unit` 参数：只要各组物理 block size 都能被它整除，就可以在物理块内部按更细的 token 边界计算哈希进行匹配，但底层仍复用原有物理块布局，而非在每个细边界额外保存独立状态副本。

共享块带有引用计数（reference count）。只要仍有在途请求引用，物理块就不能被释放或覆写；引用归零后，它不必立即销毁，可以先留在前缀缓存索引中等待未来请求命中，待空闲块不足时再按淘汰策略回收。

### 共享不应突破租户边界

跨请求前缀命中会产生可观测的延迟差异：命中缓存的请求 prefill 显著更快。多租户服务若缺乏隔离，攻击者可能利用这种时间侧信道（timing side channel）推测其他租户是否曾提交过某段前缀。官方设计提供了 `cache salt`（缓存盐值），把首块哈希与特定信任域绑定——即便 token 内容一模一样，不同租户也会落入不同的哈希空间。缓存的正确性不只要求“token 相同”，更要求模型状态与安全边界都一致。

## Copy-on-Write 与分支解码

在 beam search（束搜索）或并行采样中，同一条 prompt 派生出的多个候选分支起初共享完全相同的前缀。如果为每个分支都完整拷贝一份历史 KV，显存很快会被重复数据填满。PagedAttention 的做法是让各分支的逻辑 block table 指向同一组物理块，并用引用计数保护它们。

当分支需要在尚未填满的共享尾块中各自写入不同 token 时，系统才触发 **Copy-on-Write（写时复制）**：为新分支分配一块独立物理块并拷入已有前缀内容，随后各自写入自己的新 token；此前已经填满且只读的历史块则继续零拷贝共享：

```text
Before diverge (physical block 3 refcount = 2):
  Branch 1: logical [0, 1, 2] ──► physical [7, 19, 3]  ("... I J _ _")
  Branch 2: logical [0, 1, 2] ──► physical [7, 19, 3]

After Branch 1 writes X and Branch 2 writes K (Copy-on-Write on physical block 3):
  Branch 1: logical [0, 1, 2] ──► physical [7, 19, 3]  ("... I J X _")
  Branch 2: logical [0, 1, 2] ──► physical [7, 19, 25] ("... I J K _")
```

具体触发细节会随引擎版本与解码路径演进，但核心不变量始终不变：任何分支的写入都不能污染其他序列看到的历史 K/V。

![PagedAttention 逻辑 KV 块、Block Table 映射、GPU HBM 物理块池与写时复制机制](/assets/images/diagrams/pagedattention-block-table.svg){: width="960" height="540" loading="lazy" decoding="async"}

> **图注**：左、中、右三列对应 PagedAttention 的虚拟分页映射链路（$$B_s=4$$）。请求 A 与请求 B 共享相同 System Prompt 前缀，其逻辑块 `L0, L1` 通过各自 Block Table 共同指向只读物理块 `#7, #19`（`ref=2`，零拷贝共享）；当两分支在原共享尾块 `#3` 分别写入 `X` 与 `K` 时，仅对尾块触发 Copy-on-Write 为请求 B 分配新物理块 `#25` 并拷入已有前缀 `I, J`，既隔离写入又消除外部碎片。

## Block size 是一组折中

block 越大：

- block table 更短，地址映射与元数据开销更小；
- kernel 连续访存更规整，硬件吞吐更容易打满；
- 但每条请求最后一个块的内部浪费更大；
- 在匹配粒度等于物理 block size 的配置下，前缀必须对齐到更粗的边界才能命中（混合模型还需单独核对 `prefix_match_unit` 与可恢复状态边界）。

block 越小：

- 尾部浪费与前缀匹配粒度更小；
- 但 block 总数、哈希计算、引用计数、调度 metadata 和间接寻址的开销都会上升。

因此 block size 不是越小越好的旋钮，它同时受具体 attention kernel、数据类型（dtype，如 BF16/FP8）、head dimension 与硬件访存对齐的约束。使用公开 serving 接口时，优先沿用引擎针对目标后端调优过的默认配置，通常比盲目调小 block size 或依赖内部实现细节更稳妥。

## 缓存不足时会发生什么

当空闲块耗尽，系统无法再为所有活跃请求分配新槽位，调度器通常在几类应对手段之间权衡：

- **排队等待**：暂停接纳新请求，等待在途请求完成并释放 blocks；
- **抢占（preemption）与重算**：暂停某个正在生成的请求并回收其 blocks，恢复时把已生成的序列拼回 prompt 重新执行 prefill；
- **卸载与换出（offload / swap）**：将暂时不用的 KV 块移至主机 CPU 内存或外部存储层，恢复时再迁回显存；
- **分布式传输**：在 Prefill/Decode 分离架构下将 KV 块跨节点流转到有容量的解码实例。

本质上，这些策略是在显存容量、GPU 算力与互联带宽之间做交换。重算会额外消耗 GPU FLOPs（浮点运算量），但在 PCIe 或网络带宽偏慢时，重算反而可能比把整块 KV 换出再换回更快；offload 省下了重复计算，却可能拉高尾延迟。值得注意的是，线上监控如果只盯着 GPU 利用率，很容易被表象误导——高利用率既可能意味着系统正在高效 decode，也可能是在因频繁 preemption 反复重算 prompt。

## 如何验证内存管理是否真的有效

验证 KV 内存管理的效果，可以针对三类典型流量分别设计压测，而不是只看一个笼统的吞吐数字：

### 长短请求混合

混合短 prompt/短输出与长 prompt/长输出，逐步提高并发，记录：

- GPU KV Cache usage；
- waiting/running request 数；
- preemption 或 recomputation 次数；
- TTFT（首 token 延迟）与 TPOT（每输出 token 延迟）；
- 原始吞吐与满足延迟 SLO 的有效吞吐（goodput）。

这组实验主要观察动态分配和调度。

### 共享前缀与随机前缀

一组请求复用相同长 system prompt，另一组使用相同长度但随机 token 的 prompt。两组分开测，才能把“分页提高可用容量”与“prefix caching 省掉 prefill”区分开。

### 压力与取消

在接近缓存上限时插入超长请求，并随机取消部分请求。检查 block 是否及时回收、队列是否恢复，以及持续运行后是否出现容量泄漏或异常碎片。

论文中的 2—4 倍吞吐来自当时特定模型、硬件、请求分布和对比系统，不能作为任意现代版本的保证。今天的 vLLM 还包含新的调度器、编译、不同 attention backend、混合 KV 类型与分布式缓存连接器；任何性能结论都应附带版本、配置和 workload。

## 小结

PagedAttention 的核心价值，是把“序列连续”与“显存连续”解耦。固定大小 block 限制了尾部浪费，block table 让请求动态增长，引用计数和哈希又让相同前缀能够安全复用。

但分页不是独立魔法。请求能否高效运行，取决于调度器是否按 token 和 block 两种预算接纳工作，kernel 是否高效完成间接寻址，以及缓存不足时采用怎样的抢占、重算或传输策略。沿着“分配 slot—写入 K/V—更新 block table—下一轮读取—结束回收”这条路径，就能定位大多数 KV Cache 管理问题。

## 参考资料

- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [vLLM 官方文档](https://docs.vllm.ai/)
- [vLLM Automatic Prefix Caching 设计](https://docs.vllm.ai/en/latest/design/prefix_caching/)
- [vLLM CacheConfig：prefix_match_unit](https://docs.vllm.ai/en/latest/api/vllm/config/cache/)
- [vLLM 官方仓库](https://github.com/vllm-project/vllm)
