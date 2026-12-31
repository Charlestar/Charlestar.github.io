---
layout: post
title: "Expert Parallel：MoE Token 为什么要两次穿过 GPU 网络"
subtitle: "从 EP 分组、All-to-All 通信量到 Prefill/Decode 的并行选择"
date: 2026-01-26
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: moe-communication
series_order: 10
technology_year: 2020
mathjax: true
tags: [MoE, 专家并行, 分布式推理]
---

MoE 模型把大量 FFN 参数分散到许多 experts 中，每个 token 只激活其中少数几个。稀疏激活降低了单 token 计算量，却没有让其余专家权重从显存里消失。当一张 GPU 放不下所有 experts 时，最直接的做法是让每个分布式进程（rank，通常对应一张 GPU）只保存一部分 experts，这就是 Expert Parallel（EP，专家并行）。

EP 解决了权重容量问题，也改变了 token 的执行路径：Attention 结束时，token 仍在原来的 source rank；router 选中的 expert 却可能在另一张卡上。该 token 的隐藏状态（hidden state）必须先被 dispatch（派发）到 expert owner，完成专家计算后再 combine（归并）回 source rank，才能继续做残差连接（residual connection）并进入下一层。

因此，一个 MoE layer 远不止“一次稀疏通用矩阵乘（GEMM）”，而是完整的七段流水：

```text
route
  → count
  → permute
  → dispatch
  → local expert GEMM
  → combine
  → unpermute
```

理解 EP 的关键，就是把这两次跨设备交换的形状、代价与正确性条件说清楚。

## EP 与 TP、DP 切分的对象不同

假设一层有 $$E$$ 个 experts，expert parallel size 为 $$P_e$$。在 $$E$$ 能被 $$P_e$$ 整除的均匀放置下，每个 EP rank 保存：

$$
E_{local} = \frac{E}{P_e}
$$

个完整 experts（若不能整除或引入了热点副本，则需要显式指定每张卡的物理槽位）。

这与 Tensor Parallel（TP）不同。TP 把一个矩阵的行或列分到多张 GPU，同一个 token 经过该层时，多张 GPU 协作完成一次矩阵乘；EP 则让不同 expert 的权重归不同 rank 所有，token 根据 router 结果移动到对应 owner。

```text
Tensor Parallel
  one expert W = [W shard 0 | W shard 1 | ...]
  every token participates in the TP collective

Expert Parallel
  rank 0 owns expert 0,1
  rank 1 owns expert 2,3
  rank 2 owns expert 4,5
  rank 3 owns expert 6,7
  each assignment moves to its expert owner

Data Parallel
  each replica owns the same model/expert set
  different requests or token batches stay in different replicas
```

EP 主要按 expert 维度节省权重显存，TP 同时切分 dense/attention 和单个 expert 的内部矩阵，DP 则增加独立副本与 serving 吞吐。大型部署常把三者组合起来，而不是三选一。

## 一个 Top-2 路由例子

设 8 个 experts 分布在 4 个 EP ranks，每个 rank 先持有两个输入 token：

```text
rank 0: t0, t1       owns expert 0,1
rank 1: t2, t3       owns expert 2,3
rank 2: t4, t5       owns expert 4,5
rank 3: t6, t7       owns expert 6,7
```

router 为每个 token 选择两个 experts：

```text
t0 → e1, e6
t1 → e4, e7
t2 → e1, e5
t3 → e2, e4
t4 → e0, e7
t5 → e3, e6
t6 → e2, e5
t7 → e0, e3
```

原来只有 8 个 token，但 Top-2 产生 16 个 **expert assignments**。Expert GEMM 的工作单位不是原 token 数，而是 assignment 数：

$$
N_a = N_t \times k
$$

其中 $$N_t$$ 是进入 MoE layer 的 token 数，$$k$$ 是 Top-$$k$$。

rank 0 上的 `t0` 有一份留给本地 expert 1，另一份发到 rank 3 的 expert 6；`t1` 则分别发往 rank 2 和 rank 3。其他 ranks 做相同处理。dispatch 后，数据按 owner 重组：

```text
rank 0 receives: e0:[t4,t7]  e1:[t0,t2]
rank 1 receives: e2:[t3,t6]  e3:[t5,t7]
rank 2 receives: e4:[t1,t3]  e5:[t2,t6]
rank 3 receives: e6:[t0,t5]  e7:[t1,t4]
```

每个 rank 对本地 experts 运行 grouped GEMM。计算结果随后沿相反方向回到原 token 所在 rank，再用 router 权重合并两份输出。

![Expert Parallel（EP）数据流：4 个 Rank、8 个 Experts 与 Top-2 路由的两次 All-to-All 跨卡交换](/assets/images/diagrams/moe-expert-parallel-dispatch-combine.svg){: width="960" height="545" loading="lazy" decoding="async"}

> **图注**：沿左向右对应 MoE 层的完整数据路径：各 Rank 先经 Router 选出 Top-2 专家并完成 count/permute，通过 **All-to-All #1（Dispatch）** 将 assignment 派发到目标 owner 执行本地 Grouped GEMM，再通过 **All-to-All #2（Combine）** 依据共享 handle 沿原 token index 回传并加权求和。图中以高亮追踪 `t0`（本地命中 `e1`，跨卡发往 Rank 3 的 `e6` 后再回传 Rank 0）为例，直观展示单个 token 为什么必须两次穿过 GPU 互联网络。

## Dispatch 前为什么必须 count 和 permute

router 的输出通常是形如 `[num_tokens, top_k]` 的 expert id 和权重。网络传输希望发往同一 destination 的数据连续，因此要先把散乱 assignment 变成分段布局。

### 统计目的 rank

若 experts 从 0 开始按顺序均匀分配到 0 至 $$P_e-1$$ 号 rank，expert $$e$$ 的 owner 可以写成：

$$
\operatorname{owner}(e)
=\left\lfloor\frac{e}{E_{local}}\right\rfloor
$$

每个 source rank 先统计发往各个目标卡的数量 `send_count[destination]`，同时需要得知其他 rank 将向自己发送多少数据。由于动态路由导致每轮计数都可能变化，系统无法预先假定固定发送大小。

### Prefix sum 计算偏移

对各目标 rank 的发送计数做排他前缀和（exclusive prefix sum，即逐项累加前面所有目标的数量），就能得到每个目的地在连续发送缓冲区里的起始偏移量（offset）。例如某张源卡待发 8 个 assignments，按 4 个目的 rank 统计后得到：

```text
send_count  = [3, 1, 2, 2]
send_offset = [0, 3, 4, 6]   # 各目标区间分别为 [0,3), [3,4), [4,6), [6,8)
```

### 按目的地写入连续 buffer

随后，每个 assignment 把 hidden state、expert id、router weight，以及恢复原位置所需的索引写入各自对应的连续区间：

```text
dispatch payload
├── hidden state
├── local expert id
├── source token index
├── top-k slot / routing weight
└── request or validity metadata
```

工程实现会尽量把直方图计数（histogram）、prefix sum 和重排（permutation）融合进少量 GPU kernel，避免把同一批张量反复读写高带宽显存（HBM）。但无论底层怎样融合，逻辑上都必须建立严格的双射：每个有效 assignment 恰好发送一次，并能在 combine 后准确回到原来的 token 与 slot。

## All-to-All-v 才接近真实通信形状

规则的 All-to-All 假定每个 source 发给每个 destination 相同数量的数据。MoE 的路由完全由输入决定，更贴近 **All-to-All-v**（variable-size All-to-All，变长全对全通信）：任意一对 rank 之间的收发量都可以各不相同。

可以把一轮通信的路由分布写成 $$P_e \times P_e$$ 的 count matrix：

$$
C_{ij} = \text{rank }i\text{ 发往 rank }j\text{ 的 assignment 数}
$$

理想均匀路由下，按 assignment 展开的 $$C_{ij}$$ 均值约为 $$N_a/P_e^2$$；而实际线上经常出现某一列显著偏大，说明该 destination rank 持有了热点 experts。它不仅要接收更多数据，还要执行更大的 expert GEMM，从而拉慢所有等待它的 source ranks。

这里需要把“逻辑工作量”和“实际传输行数”分开看：$$C_{ij}$$ 统计的是逻辑 expert assignments；当同一个 token 选中的多个 experts 恰好位于同一 destination rank 时，DeepEP 或 Flex 一类路由感知 dispatcher 可以只发一份 hidden state，到达目的端后再展开给这些本地 experts。

通信开始前往往还需要一轮 count exchange 或对等同步，让接收端提前确定 buffer 布局。专用 dispatcher 会尽量把元数据交换、payload 传输、GPU 侧同步与 permutation 融合在一条流水线里，以压缩动态变长带来的额外往返。

## 按 Assignment 展开估算通信量与去重修正

设隐藏维度（hidden size）为 $$H$$，传输精度每元素占 $$b$$ bytes，每 token 激活 Top-$$k$$ 个专家。如果按每个 assignment 独立展开 hidden state，一次 dispatch 的逻辑隐藏状态字节数为：

$$
V_{dispatch} \approx N_t \times k \times H \times b
$$

如果 combine 阶段也以相同字节宽度 $$b$$ 逐 assignment 返回 expert output，两次往返的逻辑隐藏状态总字节数约为：

$$
V_{roundtrip}
\approx 2N_tkHb
$$

并非所有 assignment 都要跨卡传输。若路由与放置近似均匀，留在本地 rank 的比例约为 $$1/P_e$$，于是按 assignment 展开估算的跨 rank 逻辑数据量约为：

$$
V_{network}
\approx 2N_tkHb\left(1-\frac{1}{P_e}\right)
$$

上式刻画的是按 assignment 展开的容量基线，而非物理链路的精确字节数：同目的地去重会降低实际发送量，而元数据、内存对齐与跨节点分层转发则会增加链路流量。若 dispatcher 对同一 token 命中同一远端 rank 的多个专家做去重，令 $$D_t$$ 表示 token $$t$$ 命中的不同远端 destination rank 集合，那么 dispatch 实际跨网传输的 hidden-state 主体字节更接近：

$$
V_{dispatch,network}
\approx H b\sum_t \lvert D_t \rvert
$$

而不是固定的 $$N_tkHb$$。同理，反方向若先在目的 rank 对同一 token 的本地专家输出做局部加权归约，combine 也能享受到同样的去重缩减。在隐藏状态主体之外，真实链路流量还包含：

- expert id、offset 和 router weight；
- padding 或内存对齐（alignment）开销；
- count 与完成通知（notification）元数据；
- 传输协议 header 与重传；
- 节点内转发和跨节点 RDMA 的不同路径开销；
- 低精度传输时的量化 scale 与反量化代价。

### 一个数值例子

设一轮有 $$N_t = 2{,}048$$ 个 token，Top-2（$$k=2$$），hidden size $$H = 7{,}168$$，dispatch 使用 FP8（1 byte/元素），combine 使用 BF16（2 bytes/元素）。按 $$1\text{ MB}=10^6\text{ B}$$、$$1\text{ MiB}=2^{20}\text{ B}$$ 换算：

$$
V_{dispatch}
=2048\times2\times7168\times1\text{ B}
=29{,}360{,}128\text{ B}
\approx 29.36\text{ MB}\;(28\text{ MiB})
$$

$$
V_{combine}
=2048\times2\times7168\times2\text{ B}
=58{,}720{,}256\text{ B}
\approx 58.72\text{ MB}\;(56\text{ MiB})
$$

在逐 assignment 展开的口径下，单层一次往返的逻辑隐藏状态流量约为 88.08 MB（恰好 84 MiB）；实际物理链路字节还取决于本地命中比例、同 destination 去重、元数据与转发路径。当模型包含数十个 MoE layers 时，互联传输很快就会进入关键路径。FP8 dispatch 可以把发包主体压低一半，但仍需把量化精度、scale 布局与端到端耗时放在一起验证。

## Combine 不是简单把结果发回来

expert output 返回 source rank 后，还要恢复 token 原顺序并按 router 权重合并：

$$
y_t = \sum_{j=1}^{k} p_{t,j}\,E_{e_{t,j}}(x_t)
$$

其中 $$e_{t,j}$$ 是 token $$t$$ 选中的第 $$j$$ 个专家编号，$$p_{t,j}$$ 是对应的路由权重，$$E_{e_{t,j}}(x_t)$$ 为该专家计算出的输出向量。

combine handle 通常需要保存：

- assignment 在 dispatch buffer 中的位置；
- source rank 与 source token index；
- Top-$$k$$ slot；
- 每个 expert 的 token count；
- router weight，或能重新取得它的索引；
- padding/无效 token mask。

DeepEP 的接口就让 dispatch 返回可供 combine 使用的 handle，并暴露每个本地 expert 收到的 token 数，供后续 grouped GEMM 构造形状。这不是 API 细节上的偶然，而是 dispatch 和 combine 天生共享路由元数据。

若两个 expert output 到达顺序不同，不能按“收到顺序”相加；必须按稳定 token index 归位。一个 offset 错误可能不会造成 shape mismatch，却会把 `t3` 的输出加到 `t4` 上，是 EP 最危险的静默正确性问题之一。

## 为什么不用 AllGather 收集所有 token

另一种 dispatcher 思路是调用 **AllGather（全收集）**，把每个 rank 的输入 token 广播汇总给全部参与卡，再由各卡在本地筛出属于自己的 assignments。它省去了变长点对点重排，但代价是把大量无关 token 也发给了所有 ranks。

简化比较：

| 方案 | 数据移动 | 优点 | 代价 |
| --- | --- | --- | --- |
| AllGather | 每个 rank 得到全部输入 token | shape 规则、实现直接 | EP 越大，冗余数据越多 |
| All-to-All | 只把 assignment 发给 owner | 避免大部分无关 token | 动态 count、permute 与同步复杂 |
| Flex/专用 dispatcher | 按路由发送并融合多级传输 | 可针对跨节点和低延迟优化 | 与硬件、runtime 和版本绑定更深 |

当 EP 很小、Top-$$k$$ 很大，或 token batch 极小时，AllGather 凭借规则的通信形状与低同步开销反而可能占优；当 experts 众多、跨节点通信昂贵时，按路由发送的 All-to-All 或专用 dispatcher 通常更合理。Megatron Core 文档也同时保留 AllGather、All-to-All 和 Flex dispatcher，并按 EP 规模与跨节点场景区分适用范围。

因此，选型应以目标 workload 下的实测端到端 layer time 为准，而不必先入为主地把 MoE 通信和某一种 collective 绑定。

## EP size 不是越大越好

增大 $$P_e$$ 会降低每张 GPU 保存的 expert 权重：

$$
M_{expert,local}
\approx \frac{M_{expert,total}}{P_e}
$$

但同时会发生：

1. 本地命中比例下降，更多 assignment 需要跨设备传输；
2. 若总请求流量不变，单个逻辑专家的 GEMM 规模并未扩大，但每张卡持有的专家数与本地计算量被摊薄，通信在整层耗时中的占比上升（若同时引入冗余副本，单个物理专家的矩阵还会进一步变小）；
3. 通信 peer 数增加，count 交换与同步开销上升；
4. EP group 更可能跨越单机节点边界，落入较慢的跨节点网络；
5. 一旦出现慢节点，受它拖累等待的参与者更多。

选择 EP size 时，先满足权重显存，再在可行集合中比较网络与计算效率。Megatron Core 的通用建议也是把模型并行维度保持在避免 OOM 所需的较小范围，把剩余 GPU 用于数据并行；这不是绝对规则，但揭示了 model parallel communication 的现实成本。

## Expert Tensor Parallel 处理单个 expert 仍然过大

如果一个完整 expert 仍放不进单卡，可以在 expert 内继续使用 Expert Tensor Parallel（ETP）：

```text
EP chooses which expert group owns a token
ETP shards that expert's matrices inside the group
```

于是一次 token 路径同时包含：

- EP dispatch/combine；
- expert 内部 TP collective；
- Attention/共享层自己的 TP collective。

对于细粒度 MoE（fine-grained MoE，即专家数量多、单个专家隐藏维度较窄的架构），单 expert 的矩阵本身已经较窄，继续按 ETP 切分会让每张卡的 GEMM 更小、集合通信占比更高。若显存允许，ETP=1 往往更容易跑出高效的 grouped GEMM；只有单个专家大到单卡难以容纳或需要压低单次延迟时，才值得承担 ETP 的额外通信。

组合 TP 与 EP 时，还要明确 token 在 TP ranks 上是否重复保存。如果每个 TP rank 都持有完整副本、未经序列并行（sequence parallel，将 token 序列沿 TP 维度切分）去重就直接参与 EP dispatch，同一个 assignment 就会被重复派发多次。Megatron Core 因此明确要求 TP+EP 配置配合 sequence parallel 使用；不同 runtime 的张量布局细节各异，但“先界定每个 token 在各并行维度上的唯一归属”是通用原则。

## Attention 与 MoE 不必使用同一组并行维度

Attention 适合的切分与 experts 适合的切分不一定相同：

- Attention 需要考虑 head 数、KV heads 与长上下文；
- MoE 需要考虑 expert 数、Top-$$k$$、grouped GEMM 和 All-to-All；
- 高 TP 可能有利于放下 Attention 权重，却把 expert GEMM 切得过小；
- 高 EP 能分散 experts，却不直接降低 KV Cache。

因此，现代框架常采用 **parallel folding（并行折叠）** 思路，让同一批 GPU 在 Attention 层和 MoE 层分别编组为不同的逻辑并行拓扑（其中 CP 为上下文并行 Context Parallel，EDP 为专家数据并行 Expert Data Parallel，PP 为流水线并行 Pipeline Parallel）：

```text
Attention domain: TP × CP × DP
MoE domain:       ETP × EP × EDP
Shared dimension: PP / global world
```

两类层的边界需要完成布局转换，但换来的收益是不必强迫所有算子迁就同一套切分维度。部署前应清晰画出每个 rank 在各类通信组中的归属，而不仅仅是指定一个 `world_size=64`。

## 节点内与节点间应分层处理

同一物理节点内的 NVLink/NVSwitch（高速卡间互联）与跨节点的 RDMA（远程直接内存访问）网络，在延迟、带宽与拥塞特性上差异悬殊。当一个 EP group 横跨 4 个节点时，平坦的全对全发送会让每张 GPU 直接与大量远端 peers 交换碎片化的小消息。

分层 dispatcher 则把节点内和节点间拆开处理：

```text
source GPU
  → node-local gather/forward
  → inter-node RDMA
  → destination node local scatter
```

它将单台机器视为高速纵向扩展域（scale-up domain），域内走 NVLink、域间经由网卡（NIC）走 RDMA，并尽量把完成通知与数据搬运融在一起。DeepEP 正是围绕这一物理层次设计，提供面向节点内/跨节点、高吞吐/低延迟以及低精度传输的专用 dispatch/combine kernel。

拓扑感知同样体现在 expert placement（专家放置）上。如果模型采用了分组受限路由（group-limited routing，即先将专家分组，规定每个 token 只从少数几个组里挑选专家），部署时就可以把专家组与物理节点对齐，从而限制单 token 的跨节点扇出度（fan-out，需要同时发往的远端节点数）。不过这种限制属于模型本身的定义，serving runtime 只能顺应它优化放置，而不能自行删减合法候选专家。

## Prefill 与 Decode 是两种 EP workload

### Prefill

一次 forward 包含较多输入 token，dispatch payload 较大，expert GEMM 的行数（$$m$$ 维）也更饱满：

- 更接近带宽受限的大消息通信；
- count 交换与 kernel launch 的固定成本容易摊薄；
- grouped GEMM 能形成较大工作块；
- 可通过分块（chunking）控制单轮通信缓冲区的显存峰值。

Prefill dispatcher 通常追求 throughput，允许更大的通信 buffer 和更深的流水线。

### Decode

每条活跃序列每步只生成 1 个新 token。连续批处理（continuous batching）会把多条请求拼成一批，但在线延迟 SLO 限制了凑批等待时间：

- payload 较小且调用频繁；
- kernel launch、通知和同步占比上升；
- 每个 expert 可能只收到少数 token；
- 任一热点 rank 的等待都会直接抬高每 token 生成延迟（TPOT）。

Decode dispatcher 更关注 latency，常采用低延迟专用 kernel、固定预注册 buffer 或减少 CPU 参与的通信协议。DeepEP 也将高吞吐与低延迟 dispatch/combine 划为不同路径。

因此，同一组 EP size 在 Prefill 基准上表现出色，并不意味着适合 Decode。采用 P/D 解耦（Prefill/Decode 分离部署）时，只要 KV 布局与传输协议兼容，Prefill 池与 Decode 池完全可以采用不同的并行度：前者偏向吞吐，后者偏向低通信延迟。

## 负载倾斜同时放大计算和通信尾延迟

设本轮非空 batch 共有 $$N_a>0$$ 个 assignments，expert $$e$$ 收到 $$n_e$$ 个，平均值为 $$\bar n=N_a/E$$。专家级不均衡比（expert imbalance）定义为：

$$
I_e = \frac{\max_e n_e}{\bar n}
$$

但 EP 同步真正等待的是每个 rank，而单张 rank 通常持有多个 experts。记 rank $$r$$ 持有的专家集合为 $$\mathcal E_r$$，该 rank 的总负载为：

$$
L_r = \sum_{e\in\mathcal E_r} n_e
$$

因此还必须监控 rank 级不均衡比：

$$
I_r = \frac{\max_r L_r}{N_a/P_e}
$$

expert 级指标看似平稳，并不保证 rank 级均衡：只要两个次热点 experts 恰好落在同一张 GPU 上，该卡就会成为拖累全组的慢节点（straggler）。反过来，为热点专家创建冗余副本并在副本间分流，可以有效压低 $$I_r$$，但会带来额外权重显存与副本管理成本。

推理 runtime 必须严格遵守 checkpoint 的 router 打分与 Top-$$k$$ 选择，不能为了均衡擅自把 token 改派给其他逻辑专家。实际可用的系统手段包括等价副本分流、拓扑感知放置、请求混批以及利用模型既有的路由约束。

## 通信与计算怎样重叠

dispatch 全部结束前，某个专家不必干等全局所有 token 到齐；只要它所需的那段输入就绪，就可以启动 GEMM。据此可以切分数据块构造流水线：

```text
dispatch chunk 0 ──► GEMM chunk 0 ──► combine chunk 0
      dispatch chunk 1 ──► GEMM chunk 1 ──► combine chunk 1
            dispatch chunk 2 ──► ...
```

实际能隐藏多少通信耗时，取决于几个硬件与依赖约束：

- count/offset 是否必须在 payload 传输前全局确定；
- expert GEMM 能否分批消费部分到达的数据；
- 通信 kernel 占用多少流多处理器（SM），是否挤压 GEMM 算力；
- NIC、NVLink、HBM 与 GEMM 是否争用同一底层资源；
- chunk 切得过小时，通知和 kernel launch 开销是否反客为主；
- combine 能否在其他 experts 尚未算完时独立回传。

仅仅在代码里开启“两条 CUDA streams”并不等于实现了有效重叠。需要在 GPU profiler timeline 上核对真实并发区间，并对比整层耗时与三段独立耗时之和：

$$
T_{layer}
\quad\text{vs}\quad
T_{dispatch}+T_{gemm}+T_{combine}
$$

若三段单独耗时之和明显大于 layer wall time，才说明有有效 overlap；还要确认 overlap 没有拖慢 GEMM 本身。

## 显存账不只有 expert 权重

EP 节省本地 expert weights，但需要额外 buffer：

```text
local expert weights
+ router logits / top-k metadata
+ send and receive payload buffers
+ permuted token buffer
+ grouped GEMM output/workspace
+ combine buffer
+ counts, offsets and handles
+ transport registration / staging memory
```

动态分配这些 buffer 会引入 allocator 抖动，也难以被 CUDA Graph 捕获。工程实现常按最大 token 数或分桶 shape 预分配，再用 valid count 控制实际工作。

buffer 上界不能只用 `max_num_sequences`。Prefill 一条请求可能贡献许多 token，Top-$$k$$ 又把 assignment 放大 $$k$$ 倍，还要考虑最坏路由倾斜。若为每个 expert 按全局最坏值分配，内存会极度浪费；若只按平均值分配，热点会溢出。需要在容量因子、动态 buffer、chunking 与拒绝策略之间取舍。

## 正确性检查比性能调优更早

EP 的常见错误不是直接 crash，而是 token 被静默串位。上线性能优化前，应建立以下不变量：

### Assignment 守恒

在不允许 dropping、且每个 token 恰好选择 $$k$$ 个有效专家的模型中，逻辑分配总数必须守恒：

$$
\sum_r N_{send,r}
=\sum_r N_{recv,r}
=N_tk
$$

其中 $$N_{send,r}$$、$$N_{recv,r}$$ 统计的是各 rank 发出与接收的**逻辑 expert assignments**（包含留在本卡执行的部分），而非物理网络包数或去重后的 hidden-state 行数；若存在 padding、`-1` 无效 slot 或可变 Top-$$k$$，则改为统计实际有效路由项的总和。同一 token 命中同一远端 rank 时的 hidden-state 去重优化，在目的端展开后同样满足这一逻辑守恒。

### Expert 所有权一致

接收端每个 assignment 的 expert id 必须属于本 rank，并与 checkpoint placement 一致。

### Combine 归位一致

每个 source token 的最终输出恰好聚合了 $$k$$ 份逻辑专家贡献；逆置换（inverse permutation）与 Top-$$k$$ slot 必须一一对应，不可重复累加或遗漏。如果目的 rank 先对同源 token 做了局部加权归约再回传，物理返回行数可以少于 $$k$$，但合并后的逻辑贡献仍保持完整等价。

### 单卡参考对齐

在小模型和固定输入上，把分布式输出与单卡/不切分实现逐层比较。测试应覆盖：

- token 全发本地；
- token 全发同一个远端 rank；
- 极端 expert 倾斜；
- 空 expert；
- token 数不是 alignment 倍数；
- Top-1、Top-2 和模型实际 Top-$$k$$；
- padding、capacity 与无效 token；
- 多节点和 rank 重排。

通信低精度还要单独设置数值误差阈值，不能把所有差异归因于 FP8。

## 评测 EP 应记录什么

只有端到端 tokens/s 很难定位问题。至少记录四组数据：

### Workload

```text
prefill/decode
num_tokens and num_sequences
hidden size, expert FFN size
num_experts, top-k
model and adapter revision
```

### Parallel topology

```text
DP / TP / PP / CP / EP / ETP sizes
experts per rank
rank-to-GPU-to-node mapping
NVLink/NVSwitch and NIC topology
```

### 路由形状

```text
assignments per expert
assignments per destination rank
local vs remote ratio
max-to-mean expert and rank imbalance
empty / padded / dropped assignments
```

### 时间与资源

```text
count + permute latency
dispatch latency and bytes
grouped GEMM latency and m-distribution
combine + inverse permute latency
actual overlap interval
SM, HBM, NVLink and NIC utilization
```

测试矩阵应分开扫 token batch、EP size、Top-$$k$$、节点数与通信 dtype。报告峰值带宽时，要说明是 logical bandwidth 还是物理 NIC bytes；包含本地 traffic 的逻辑值不能直接与网卡线速比较。

## 选择并行配置的一条推导路径

假设要部署一个 64 experts、Top-2 的模型，可以按以下顺序推导：

1. 计算 Attention、共享权重、全部 experts、KV Cache 和 workspace 的显存；
2. 找到能放下本地 expert shard 的最小 EP size；
3. 检查单 expert 是否仍需 ETP，若能放下则先比较 ETP=1；
4. 为 Attention 独立选择 TP/CP，不强迫 MoE 沿用相同切分；
5. 把 EP group 映射到 NVLink domain，记录何时必须跨节点；
6. 用实际路由 trace 计算 $$C_{ij}$$、$$I_e$$ 和 $$I_r$$；
7. 分别测 Prefill 和 Decode 的 dispatch/GEMM/combine；
8. 若通信主导，再比较 AllGather、All-to-All 与专用 dispatcher；
9. 若 straggler 主导，先处理 expert placement/replica 与请求混批；
10. 最后评估低精度通信、overlap 和更大的 EP。

这个顺序先确定容量可行性，再定位通信还是计算问题，避免一开始同时改变 EP、量化、dispatcher 和 expert placement，最后无法解释收益来自哪里。

## 小结

Expert Parallel 通过“每个 rank 只保存部分 experts”解决 MoE 权重容量，但代价是 token assignment 在每个 MoE layer 进行 dispatch 和 combine 两次交换。

这条数据路径可以归纳为五个判断：

1. Expert 计算的工作单位是 `token × Top-k` 的 assignment；通信 payload 还取决于本地命中和同 destination 去重；
2. 路由动态决定 All-to-All-v 的 count matrix，最热 destination 往往决定尾延迟；
3. EP size 增大能省权重显存，却提高远端比例、peer 数与小 GEMM 风险；
4. Prefill 需要吞吐路径，Decode 需要低延迟路径，不能用同一组大 batch 数据下结论；
5. dispatch handle、路由元数据与 inverse permutation 的正确性先于任何带宽优化。

理解了 payload 怎样形成、哪些元数据必须保存、瓶颈来自跨节点还是 rank 倾斜之后，可以继续沿着同系列的 [MoE 推理优化全景]({% post_url 2026-03-04-MoE推理优化全景指南 %}) 梳理系统级权衡，通过 [EPLB]({% post_url 2026-04-29-moe-expert-load-balancing-eplb %}) 化解物理负载倾斜，再深入 [DeepEP]({% post_url 2026-10-03-deepep-moe-dispatch-combine %}) 一类专用 dispatcher——理解它为什么要同时重写 permutation、通知、RDMA 与 combine，而不是简单封装一次 collective。

## 参考资料

- [Megatron Core: Parallelism Strategies Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
- [Megatron Core: Mixture of Experts](https://docs.nvidia.com/megatron-core/developer-guide/nightly/user-guide/features/moe.html)
- [Megatron Core: MoE API Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/api-guide/moe.html)
- [DeepEP: Expert Parallel Communication Library](https://github.com/deepseek-ai/DeepEP)
- [vLLM: Expert Parallel Deployment](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/)
- [GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding](https://arxiv.org/abs/2006.16668)
