---
layout: post
title: "SGLang 与 RadixAttention：跨请求复用 KV Cache"
subtitle: "从最长前缀匹配到缓存感知调度"
date: 2026-03-24
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: kv-cache-memory
series_order: 30
technology_year: 2023
mathjax: true
tags: [KV Cache, SGLang, LLM推理]
---

许多 LLM 应用会反复计算相同的 prompt 前缀：客服请求都带着同一套服务规则，RAG（检索增强生成）用户围绕同一篇文档连续提问，Agent（智能体）的每次模型调用也都附带相同的工具定义。只要模型权重、Adapter（如 LoRA 适配器）、位置编码、多模态输入以及其他影响前向计算的配置保持一致，且满足缓存格式与租户隔离要求，相同的 token 前缀就具备复用 K/V 的条件。

SGLang 的 RadixAttention 把这一复用模式提升为运行时的核心数据结构：用 **radix tree（基数树 / 压缩前缀树）** 统一组织不同请求的 token 序列，新请求进来时直接检索最长已计算前缀，只对未命中的后缀（suffix）执行 prefill；调度器也能够利用这棵树掌握缓存位置，进而做缓存感知调度。

它的价值不只是“多了一层缓存”。普通 KV Cache 解决的是单条请求在 decode 阶段复用自己的历史，而 RadixAttention 解决的是 **不同请求、不同程序分支之间跨请求复用相同前缀**。

## 重复计算发生在哪里

考虑两次对同一产品手册的提问：

```text
Request A = [system rules][product manual][question A]
Request B = [system rules][product manual][question B]
```

模型处理 A 时，会为整个输入执行 prefill，并为每层生成 K/V。若 A 结束后这些状态全部释放，B 又要重新计算 `[system rules][product manual]`。

假设共同前缀有 16000 个 token，两个问题各 100 个 token。没有前缀复用时，两次 prefill 总计需要处理：

$$
(16000+100)\times2=32200\ \text{tokens}
$$

若第二次命中完整的 16000 个前缀 token，两次总共只需新计算：

$$
16000+100+100=16200\ \text{tokens}
$$

当然，这并不意味着端到端延迟必然减半：第二次请求新算的 100 个 Query 仍要读取全部 16000 个历史位置的 K/V，增量 prefill 的耗时高于孤立运行一条 100-token prompt；此外第一次请求仍需完整 prefill，后续 decode 阶段也不会消失。但对于长输入、短输出且前缀高度重复的服务，省下的 prefill 算力会显著压低 TTFT（首 Token 延迟）并释放大量 GPU 吞吐。

## 为什么使用 radix tree

前缀缓存的核心查询非常明确：给定一串新到达的 token，显存里已经算好的最长前缀有多长？普通 Trie（字典树）每个节点只存 1 个 token，面对数万 token 的长提示词会产生海量无分叉节点；Radix tree（压缩前缀树）则把没有分叉的连续路径合并到同一条边上，既大幅压缩节点数量，又天然支持共享前缀拆分、路径级引用计数与按树结构调度。

假设已有两个请求：

```text
[SYS, DOC_A, Q1]
[SYS, DOC_A, Q2]
```

树可以表示为：

```text
root
 └─ [SYS, DOC_A]
       ├─ [Q1]
       └─ [Q2]
```

再插入 `[SYS, DOC_B, Q3]` 时，共享部分只到 `SYS`，原边需要拆分：

```text
root
 └─ [SYS]
       ├─ [DOC_A]
       │    ├─ [Q1]
       │    └─ [Q2]
       └─ [DOC_B, Q3]
```

真实边内容是 token IDs 或其块级表示，不是图中的自然语言片段。节点/边关联已计算 KV Cache 的位置、引用状态和淘汰信息。

## 一次 longest-prefix match

新请求到达后，runtime 从根开始比较 token：

1. 若当前边全部匹配，沿子节点继续；
2. 若只匹配边的一部分，最长前缀停在分歧处；
3. 已匹配部分直接引用缓存中的 KV；
4. 未匹配 suffix 进入 prefill；
5. 新计算的路径插入树，供后续请求复用。

以上是逻辑上的匹配过程；实际可复用的长度还受底层 allocator 页大小（page size）、注意力后端对齐及可恢复状态边界约束。此外需要注意一个边界情形：当整条 prompt 100% 命中时，缓存中只保存了各层的 K 和 V，并不包含用于采样第一个输出 token 的末位 logits；因此引擎通常至少会保留最后一个输入位置重新做一次前向计算，除非系统额外缓存了隐藏状态或 logits。

用字母代表 token，假设已有缓存：

```text
[A B C D E F]
```

新请求是：

```text
[A B C D X Y]
```

最长公共前缀是 `[A B C D]`。运行时不能复用 `E F`，也不能因为 `Y` 在别处出现过就单独复用；自回归 Transformer 的 K/V 依赖此前上下文和位置，通常只有从开头连续一致的前缀才具有相同状态。

## “文字相同”不等于“token 相同”

RadixAttention 比较的是 token IDs。下面这些细节都可能改变 tokenization：

- 多一个空格或换行；
- Unicode 规范化形式不同（如 NFC/NFD 或全角/半角差异）；
- chat template 或 special token 不同；
- tokenizer revision 不同；
- 工具定义的顺序或 JSON 序列化不同。

肉眼看起来接近的两段文本，不一定能命中：

```text
"Hello world"
"Hello  world"
```

反过来，即使字符串来源不同，只要在相同模型上下文下产生完全相同的前缀 token IDs，就具备复用条件。

调试命中问题时，应直接比较 token IDs：

```python
# 若 prompt 已由 chat template 插入特殊 token，请与线上一致地设置 add_special_tokens=False
ids_a = tokenizer(prompt_a, add_special_tokens=True).input_ids
ids_b = tokenizer(prompt_b, add_special_tokens=True).input_ids

prefix = 0
for a, b in zip(ids_a, ids_b):
    if a != b:
        break
    prefix += 1

print("shared prefix tokens:", prefix)
```

## Prompt 布局会决定缓存价值

考虑两种模板：

```text
Template A:
[request_id][current_time][stable system rules][tool schemas][user message]

Template B:
[stable system rules][tool schemas][current_time][request_id][user message]
```

在 A 中，请求 ID 和时间一开始就不同，最长公共前缀几乎为零；后面再长的固定内容也无法复用。B 把稳定内容放在前面，动态字段放在靠后位置，缓存命中会高得多。

因此，前缀缓存优化常从 prompt 工程开始：

- 固定 system prompt 的空格与换行；
- 对工具 schema 使用确定性排序和序列化；
- 将用户、时间和 trace ID 等动态内容后移；
- 不在固定模板中插入无意义随机数；
- 保证同一模型副本使用同一 tokenizer/chat template revision。

这不是为了迎合某个特定引擎，而是让应用中本来相同的语义结构也表现为相同 token 前缀。

## 缓存节点的生命周期

KV Cache 有限，radix tree 不能无限增长。一个路径通常会经历以下状态：

### 命中与路径锁定

请求命中某段前缀后，运行时会为**当前命中节点及其到根节点整条路径上的全部祖先节点**增加引用计数（锁住路径）。只要仍有运行中的请求持有引用，这条路径上的任何节点都不能被覆盖或淘汰。

### 插入

未命中 suffix 完成 prefill 后，新 KV 被接到已有路径。若新旧路径只在一条边的中段分歧，原边会拆分成共享前缀父边与两个子分支边。

### 释放引用

请求结束时，只递减整条路径上的引用计数，而不会立刻清空物理 KV。让引用归零（`refcount == 0`）的节点暂时留在树中，后续请求才可能再次命中。

### 自底向上的叶子淘汰

当显存不足、必须腾出空间给新请求时，Radix tree 有一条关键的结构不变量：**不能在子节点还存活的情况下先淘汰父节点**。因为子节点的 KV 含义严格依赖其完整祖先前缀；如果先删掉 `[SYS]` 而保留 `[DOC_A]`，剩余分支既无法从根匹配，其历史状态也已残缺。

因此，淘汰必须**从引用计数为 0 的叶子节点自底向上进行**（经典策略按 LRU，即最近最少使用排序）：

1. 只有当前没有子节点且 `refcount == 0` 的叶子节点才可作为淘汰候选；
2. 回收某个叶子节点及其物理 KV 后，若其父节点不再有其他子节点且 `refcount == 0`，该父节点就变成新的叶子节点，随后才进入可淘汰集合；
3. 正在被运行请求锁定的路径（以及它们的祖先）全程受到保护。

当然，实际版本还可能结合节点热度、前缀长度或层级缓存（如卸载到 CPU 内存）对淘汰顺序做扩展，具体细节以对应 SGLang 版本实现为准。这也揭示了前缀缓存的基本权衡：留存更多未引用路径可以提高未来命中率，但会挤压当前可接纳的新请求容量；过早淘汰又会导致昂贵的 prefill 反复重算。

![SGLang RadixAttention 压缩前缀树、GPU KV Pages 映射与自底向上叶子 LRU 淘汰机制](/assets/images/diagrams/radixattention-prefix-tree-lru.svg){: width="960" height="550" loading="lazy" decoding="async"}

> **图注**：左侧为压缩前缀树（Radix Tree），右侧上方为对应的 GPU HBM Paged KV Pages，下方总结自底向上的淘汰不变量。并发请求 B 经最长前缀匹配复用 `[System Prompt]` 与 `[Few-Shot / 文档 A]` 的已算 KV（`#0–#5`）并锁住整条祖先路径（`ref=2`），仅对未命中后缀 `Q2` 增量 prefill；显存紧张时只能从 `ref=0` 的叶子节点按 LRU 回收（如先释放 `Q4` 对应的 `#11`），严禁在子节点存活时提前删除父节点 `[文档 B]`。

## RadixAttention 与 PagedAttention 的关系

两者经常同时出现，却解决不同问题。

**Paged KV Cache / PagedAttention** 关注物理存储：把每条序列的 KV 分成固定块，用映射避免为最大长度预留连续空间。

**RadixAttention** 关注逻辑复用：根据 token 前缀找到不同请求可以共享的已计算 KV，并组织其生命周期。

可以把二者放在两层理解：

```text
radix tree:
  哪些 token 前缀表示同一份计算结果？
                         │
                         ▼
paged KV allocator:
  这份结果实际位于哪些物理 blocks？
```

因此，它们可以组合；也不能因为一个引擎支持分页，就推断它一定采用 radix tree 做前缀匹配。

## Cache-aware 调度为什么重要

假设 GPU A 缓存了文档 X，GPU B 队列更短。新的文档 X 请求该发到哪里？

- 发往 A，可以跳过长 prefill，但可能多排队；
- 发往 B，立刻开始，却要重新计算前缀。

单实例内部同样存在这一权衡：SGLang 论文提出了**最长共享前缀优先（Longest-Shared-Prefix-First）**一类的缓存感知调度思路，优先成批执行共享同一前缀树的请求以提高缓存命中和局部性；但如果一味偏袒高命中请求，无缓存命中的冷请求就会遭遇饥饿，因此需要搭配等待上限或公平性策略加以平衡。

在多副本或生产路由中，可以把调度器的决策直觉抽象为一个按统一时间单位（例如毫秒）衡量的概念成本模型：

$$
\text{estimated completion cost}
=\text{queue cost}
+\text{uncached prefill cost}
+\text{decode cost}
+\text{cache-pressure penalty}
$$

其中最后一项表示因目标实例缓存水位过高而引发的预期额外淘汰或抢占延迟（需与前几项换算到同一时间量纲，且避免与 `queue cost` 重复计算已在排队中包含的等待）。这并非 SGLang 论文的固定源码公式，而是帮助部署侧权衡“排队换命中”与“重算换立即可执行”的分析框架；真实线上系统还会叠加请求优先级与 SLO（服务等级目标），避免把缓存命中率当成唯一优化指标。

多副本部署时，普通 round-robin 或最短队列路由看不到各实例的 KV 状态，会破坏跨请求复用。prompt-aware router 需要知道前缀亲和性，同时处理实例故障、扩缩容和热点文档倾斜。

## Structured generation 是另一条优化路径

SGLang 论文同时讨论了面向结构化输出（structured output）的**压缩有限状态机（compressed FSM）**。它与 RadixAttention 经常在 Agent workload 中同时开启，但优化的是完全不同的阶段：

- RadixAttention 在 prefill 阶段复用已经计算过的历史 K/V；
- grammar/regex/JSON schema 约束每步采样时允许输出的合法 token 集合；
- compressed FSM 则把模板中连续、唯一确定的固定字符（如 JSON 的固定键名与标点）合并为单步前向跳转，减少逐 token 解码步数与语法掩码开销。

例如工具定义作为固定前缀可被缓存，工具调用结果又通过 JSON grammar 保证语法。前者主要降低 prefill，后者影响 sampling/decode 的合法 token 选择与解码步数。评测时应分别开关，避免把所有收益都归因于“RadixAttention”。

## 哪些场景收益有限

### 前缀重复率低

完全随机或高度个性化的 prompt 很少命中，树维护和哈希只有额外开销。通常这部分开销可控，但不应预期显著加速。

### 输出远长于输入

命中只省 prefill。若请求输入 100 token、输出 4000 token，端到端时间主要花在 decode，前缀缓存对总时长的影响有限。

### 动态内容位于开头

时间戳、用户 ID 或每次变化的检索结果如果出现在固定模板之前，会截断后续全部共享机会。

### 模型状态不同

LoRA adapter、模型权重、位置、某些多模态输入或影响 K/V 的配置不同，缓存不能混用。只比较 token 而忽略计算上下文，会产生错误结果甚至租户间数据风险。

## 设计一组能解释结果的实验

SGLang 官方 benchmark 提供共享前缀合成数据。更接近业务的实验可以分三组：

1. **随机组**：输入长度相同，但 token 随机，作为零复用基线；
2. **共享组**：若干请求共享固定长前缀，问题部分不同；
3. **模板扰动组**：语义相同，但在前部加入时间戳、调整 schema 顺序或空白符。

对每组扫描请求率，并记录：

- 命中的 prefix token 数与总输入 token 数之比；
- 实际执行的 prefill tokens；
- TTFT P50/P95/P99；
- 吞吐、队列时间和 KV Cache usage；
- eviction 与 preemption；
- 每个副本的命中分布。

只报告“cache hit request ratio”可能误导：命中 1 个 token 和命中 16k token 都算一次命中。更有解释力的是被复用 token 的数量、节省的 prefill 工作以及最终 SLO goodput。

实验还应比较关闭 radix cache 的基线：

```bash
# 参数名称以当前 SGLang 文档为准
python -m sglang.launch_server \
  --model-path <model> \
  --disable-radix-cache
```

固定模型、精度、并发与 prompt 后，开启/关闭缓存的差值才能说明 RadixAttention 自身带来的收益。

## 小结

RadixAttention 把 LLM 应用中的公共前缀变成可以被 runtime 观察和管理的结构。radix tree 负责最长前缀匹配与路径压缩，KV allocator 保存实际状态，调度器则决定何时利用 locality、何时照顾公平性。

它最适合长输入、短到中等输出、重复前缀明显的 workload。要获得这类收益，应用必须先产生稳定的 token 前缀，多副本路由也必须保留缓存亲和性。理解了“token 匹配—KV 引用—suffix prefill—路径插入—引用释放—淘汰”这条链路，命中率和 TTFT 的变化就不再是黑盒。

## 参考资料

- [SGLang: Efficient Execution of Structured Language Model Programs](https://arxiv.org/abs/2312.07104)
- [SGLang 官方仓库](https://github.com/sgl-project/sglang)
- [SGLang 官方文档](https://docs.sglang.ai/)
- [SGLang Bench Serving Guide](https://docs.sglang.ai/developer_guide/bench_serving.html)
