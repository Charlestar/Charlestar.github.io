---
layout: post
title: "DualPath：借道空闲 Decode 存储网卡，打破多轮 Agent 推理的 KV 加载瓶颈"
subtitle: "当缓存命中率超过 98% 让推理从算力受限变成 Prefill 存储网卡受限，双路径 RDMA 回传、无瓶颈 P/D 比定理与 CNIC 流量隔离如何把吞吐翻倍"
date: 2026-12-15
last_modified_at: 2026-12-28
author: iStar
catalog: true
series: distributed-inference
series_order: 80
technology_year: 2026
mathjax: true
tags: [分布式推理, 分离式推理, KV Cache]
---

在单轮问答时代，我们评估推理集群的习惯视角是“Prefill 拼算力、Decode 拼显存带宽”。这一假设推动了 [DistServe]({% post_url 2026-01-20-distserve-goodput-prefill-decode-disaggregation %})、[Mooncake]({% post_url 2026-06-25-mooncake-kv-cache-centric-disaggregated-serving %}) 与 [NIXL]({% post_url 2026-07-28-nixl-kv-connector-disaggregated-transfer %}) 等 Prefill/Decode（P/D）分离式架构的普及。

然而，当线上主力负载转向动辄连续运行上百轮的编程助手与自主任务 Agent（以及强化学习后训练中的多步 Agent Rollout，参见 [WAR]({% post_url 2026-11-11-workload-aware-agentic-rl-rollouts %})）时，推理集群的头号瓶颈悄悄换了位置：**GPU 算力明明大量闲置，整个集群的吞吐却被死死卡在 Prefill 节点的存储网卡（Storage NIC）上——与此同时，隔壁 Decode 节点上的存储网卡却几乎处于空转状态**。

2026 年 2 月，北京大学、清华大学与 DeepSeek 团队联合发表了 [DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548)（`arXiv:2602.21548v2`）。它的破局点既直接又反直觉：**既然 Prefill 节点的存储网卡已经饱和，为什么不让空闲的 Decode 节点先从分布式存储把命中的历史 KV Cache 读进来，再借道带宽充沛且间隙空闲的东–西向 RDMA 计算网络“倒传”给 Prefill 节点？**

本文沿着“**多轮 Agent 的 I/O 账本 → 双路径加载与无瓶颈 P/D 比数学上界 → 为什么本地内存拷贝也要绕道计算网卡（CNIC）做 QoS 隔离 → 双层自适应调度与实测边界**”的脉络，完整拆解这套面向 Agent 时代的分离式数据面设计。

## 一、98.7% 命中率下的反常瓶颈：算力越快，存储网卡越堵

为什么多轮 Agent 会把分离式推理逼进存储 I/O 墙？论文 [§2.2–§3](https://arxiv.org/html/2602.21548v2) 用生产环境采集的真实 Agent 轨迹算了一笔极清晰的物理账。

与人类对话“聊三五轮就结束”不同，一个编码或工具调用 Agent 往往要与编译器、终端或浏览器连续交互上百轮。在论文采集的 64K 最大长度生产轨迹集（Table 2）中，单次任务平均交互高达 **157 轮**，平均累积上下文达到 **32.7K token**，而每一轮新追加的工具返回或观测（append）平均只有 **429 token**，单轮生成平均仅 **176 token**。这意味着：

1. **极高的缓存命中率与远端 SSD 依赖**：每一轮有 **98.7%** 的上下文都能命中历史 KV Cache，真正需要 Prefill 重新计算的只有末尾新追加的几百个 token。但由于多轮会话并发极高、总工作集庞大（而在 RL Rollout 场景下，宿主机 DRAM 又被卸载的优化器状态与奖励模型占满），纯 DRAM 缓存池根本装不下，海量历史 KV Cache 必须落盘到低成本的外部全闪分布式文件系统（如 3FS）中。
2. **惊人的“缓存加载 / 计算比（Cache-Compute Ratio）”**：每轮为了算这 429 个新 token 的注意力，GPU 必须先把前序几万个命中 token 的全部 KV Cache 从远端存储读回来。论文 Table 1 统计了在 `16K–64K` 上下文下每执行 1 PFLOP 计算需要从存储加载的 KV 数据量：
   - 采用 GQA（FP16 KV）的 **Qwen2.5-32B** 高达 **117–267 GB/PFLOP**；
   - **GPT-OSS-120B** 与 **Qwen3-235B-A22B**（FP8 KV）分别为 **47–95** 与 **39–60 GB/PFLOP**；
   - 即便是已经用 [MLA]({% post_url 2026-05-16-multi-head-latent-attention-kv-compression %}) 极度压缩了 KV 体积的 **DeepSeek-V3.2 660B**，因为引入了 [DeepSeek 稀疏注意力（DSA）]({% post_url 2026-08-30-deepseek-v3-2-sparse-attention %}) 进一步削减了计算量，其缓存计算比反而从 DeepSeek-V3 的 `4.8–5.8 GB/PFLOP` 抬升到了 **13–36 GB/PFLOP**（32.7K 均值处约 **22 GB/PFLOP**）！
3. **硬件演进与单边读取的双重错配**：从 NVIDIA Ampere 到 Blackwell，单卡算力狂飙，但网卡带宽与显存容量的增速远跟不上，导致 **I/O 与算力之比暴跌了 14.4×**。更糟的是，在标准 AI 数据中心拓扑（如每台 8 卡机器配 **8 张 400 Gbps 计算网卡 CNIC** 走东西向计算网，但整机只配 **1 张 400 Gbps 存储网卡 SNIC** 走南北向存储网，两网物理隔离）下，传统分离式架构规定“**永远由 Prefill 引擎直接从存储读命中 KV**”——结果 Prefill 节点的单张 SNIC 长期 100% 跑满，8 张 GPU 干等磁盘数据；而占据集群大头的 Decode 节点（如 `2P4D` 配比下占三分之二节点），其 SNIC 除偶尔异步落盘新增块外几乎完全闲置！

## 二、Dual-Path 双路径加载与“无瓶颈 P/D 比”解析定理

看清了“南–北向存储网在 Prefill 侧单边拥塞，而 Decode 侧存储网卡与东–西向计算网间隙大量富余”，DualPath 的核心架构呼之欲出。

### 1. 两条互补的逐层流式加载路径

为了突破显存容量对 Prefill 批量大小的限制，DualPath 结合了**逐层 Prefill（Layerwise Prefill）**与两块轻量宿主机内存缓冲（`PE Buffer` 与 `DE Buffer`），并将存储块格式解耦为落盘用的全层块（`Full Block`）与流式传输用的单层块（`Layer Block`）。对于任意一条请求，全局调度器可以动态选择两条路径之一加载历史命中 KV（论文 §4.1 图 4）：

```text
路径 A：传统 PE 直读路径（PE Read Path）
[外部存储 3FS] ──(PE SNIC)──▶ [PE DRAM Buffer] ──(逐层 H2D)──▶ [PE HBM 算新增 token]
                                                                       │
[DE HBM 解码] ◀──(整批 H2D)── [DE DRAM Buffer] ◀──(CNIC RDMA 传命中+新增)┘

路径 B：DualPath 新增 DE 借道路径（DE Read Path）
[外部存储 3FS] ──(DE SNIC)──▶ [DE DRAM Buffer] ──(CNIC RDMA 逐层拉取命中层)──▶ [PE HBM 算新增 token]
                                     ▲                                                │
[DE HBM 解码] ◀──(合并后 H2D)────────┴───────────(CNIC RDMA 仅回传少量新增 miss KV)────┘
```

仔细对比路径 B 的精妙之处：

- 历史命中 KV（占总长度 98% 以上）直接由空闲的 **Decode 节点存储网卡（DE SNIC）** 读入 `DE DRAM Buffer`；
- Prefill 引擎在前向逐层计算时，通过高带宽计算网（CNIC RDMA）从 `DE Buffer` 流水线拉取当前层所需的 `Layer Block` 与计算重叠；
- 该层算完后，Prefill **只需要把那不到 2% 的新增未命中 token 的 KV** 写回 `DE Buffer` 与命中部分原地拼合，省掉了路径 A 里把整段历史 KV 再从 PE 搬去 DE 的重复跨机流量！
- 等整段 Prompt 准备就绪，Decode 引擎才分配 HBM 做一次整批 H2D 拷贝并立刻释放 DRAM Buffer，既压低了 Decode 侧宝贵的 HBM 占用时长，又把集群所有节点的 SNIC 带宽池化成了一个整体。

![DualPath 双路径 KV Cache 加载与空闲 Decode 存储网卡借道架构对比](/assets/images/diagrams/dualpath-kv-storage-nic-bypass.svg){: width="960" height="556" loading="lazy" decoding="async"}

> **图注**：上部为传统单路径架构，98.7% 历史命中 KV 全部挤过 Prefill 侧单张 SNIC 导致 100% 拥塞，而 Decode 节点存储网卡长期空转；下部为 DualPath 双路径架构，全局调度器按 `read_q` 动态分流至路径 A（PE 直读）与路径 B（启用空闲 DE SNIC 读入 `DE DRAM Buffer`，经高带宽东西向 CNIC RDMA 逐层流式拉取至 PE HBM，且 PE 仅需回传不到 2% 的新增 miss KV 原地拼合），在 `1/7 ≤ P/D ≤ 7/2` 无瓶颈窗口内把集群全部 `P + D` 张存储网卡的读带宽聚合成一体。

### 2. 借道会不会反过来挤爆计算网卡和内存带宽？

一个严谨的系统工程师立刻会追问：**把原本不走计算网和 DE 内存的历史 KV 绕一圈，会不会把 CNIC（PCIe 侧）或者宿主机半双工 DRAM 带宽先撑爆？**

论文 [§4.2](https://arxiv.org/html/2602.21548v2) 给出了漂亮的闭式推导。设集群有 $$P$$ 台 Prefill 节点、$$D$$ 台 Decode 节点；每台节点配 $$g$$ 张 GPU，且每张 GPU 对应 1 个推理引擎（共 $$Pg$$ 个 PE、$$Dg$$ 个 DE，组成 $$PDg^2$$ 个 `(PE, DE)` 对），每张 GPU 配 1 张带宽为 $$B$$ 的计算网卡（因此单机计算网总带宽为 $$gB$$）；每台节点的存储网卡总带宽记为 $$sB$$（通常整机 1 张同速存储网卡即 $$s = 1 \le g$$），单机宿主机 DRAM 半双工总带宽记为 $$M$$。

假设调度器把所有 $$P + D$$ 台机器的存储读带宽全部打满且均匀分摊：

- 在 PE 直读路径上，单对 `(PE, DE)` 分担的流量为 $$T_p = \frac{Bs}{Dg^2}$$；在 DE 借道路径上，单对 `(PE, DE)` 分担的流量为 $$T_c = \frac{Bs}{Pg^2}$$。
- **PE 侧 CNIC（PCIe 方向含本地回环）**：读流量总和为 $$2 T_p D g = \frac{2Bs}{g} \le B$$（当 $$2s \le g$$ 时恒不超限）；写流量总和为 $$(T_p + T_c) D g = \frac{Bs}{g}\left(1 + \frac{D}{P}\right) \le B$$，解得下界：

$$
\frac{P}{D} \ge \frac{s}{g - s}
$$

- **DE 侧 CNIC（PCIe 方向）**：读流量约束 $$\frac{s}{g}\left(\frac{P}{D} + 2\right)B \le B$$ 给出 $$\frac{P}{D} \le \frac{g - 2s}{s}$$；写流量约束 $$(2T_p + T_c)Pg \le B$$ 给出上界（在常见的 $$g > 3s$$ 拓扑下它比读约束更紧；当 $$2s \le g < 3s$$ 时则由读约束主导，因此下方公式 9 同时保留两项）：

$$
\frac{P}{D} \le \frac{g - s}{2s}
$$

- **宿主机半双工 DRAM 带宽（读 + 写之和）**：PE 侧 DRAM 压力恒为 $$2sB \le M$$；DE 侧 DRAM 读写总压力为 $$\left(3 + 2\frac{P}{D}\right)Bs \le M$$，解得内存带宽上界：

$$
\frac{P}{D} \le \frac{M / (Bs) - 3}{2}
$$

把四道物理边界合起来，就得到了 **DualPath 无瓶颈 P/D 节点配比充要区间（公式 9）**：

$$
\frac{s}{g - s} \le \frac{P}{D} \le \min\!\left\{\frac{g - 2s}{s},\; \frac{g - s}{2s},\; \frac{M / (Bs) - 3}{2}\right\}
$$

把主流 8 卡 Hopper 节点参数代入：$$g = 8$$、$$s = 1$$（单机 8 张 400 Gbps CNIC + 1 张 400 Gbps SNIC，即 $$Bs \approx 50\text{ GB/s}$$）、双路服务器内存带宽 $$M \approx 500\text{ GB/s}$$——左边下界为 **$$1/7$$**，右边三项分别为 $$6$$、$$7/2$$、$$7/2$$，取最小后得到无瓶颈区间：

$$
\frac{1}{7} \le \frac{P}{D} \le \frac{7}{2}
$$

从 `1P7D`、`1P2D`、`2P4D`、`1P1D` 一直到 `7P2D`，几乎所有生产常见的 P/D 配比都稳稳落在这个无瓶颈窗口内，理论上可以把全集群 `(P + D)` 张存储网卡 100% 吃满，而绝不会在 CNIC 或 DRAM 上制造新瓶颈！

## 三、CNIC-Centric 流量管理：为什么连本机 H2D 拷贝都要“绕道”计算网卡

理论总带宽够用，不代表直接发包就不会出事。在 MoE 大模型推理中，计算网和 PCIe 总线上时刻穿插着极其延迟敏感的集合通信（如 [DeepEP]({% post_url 2026-10-03-deepep-moe-dispatch-combine %}) 的专家并行 All-to-All、张量并行的 ReduceScatter/AllGather），这些通信往往以**亚毫秒级突发（sub-millisecond bursts）**出现。

如果按常规做法，用 `cudaMemcpyAsync`（CUDA Copy Engine）或 GPUDirect Storage（GDS）在宿主机内存/存储与 GPU HBM 之间直接搬运大体量 KV Cache，会立刻撞上两个底层硬件死穴（论文 [§5](https://arxiv.org/html/2602.21548v2)）：

1. **PCIe 总线没有硬件 QoS 优先级**：现有 GPU 不支持对不同来源的 PCIe 事务做服务质量（QoS）仲裁，一旦 Copy Engine 正在 PCIe 上大口吞吐 KV 块，亚毫秒级的 All-to-All 集合通信就会在 PCIe 链路上被迎面堵住，直接拉爆 TPOT（每输出 token 延迟），而且软件限速器根本来不及在亚毫秒间隙里切分流量。
2. **小块下发开销偏高**：逐层流式 Prefill 会把 KV 切成大量细粒度 `Layer Block`。实测单次调用 `cudaMemcpyAsync` 的驱动提交开销高达 **5–7 μs**，大量小块连续提交时 CPU 调度损耗显著。

DualPath 给出了一个非常硬核的生产级解法——**以计算网卡为中心的数据面（CNIC-Centric Traffic Manager）**：**废除 Copy Engine 和 GDS 直通，强制所有进出 GPU HBM 的 KV 流量（甚至包括同一台机器内从本地 DRAM 到本地 GPU 的 H2D / D2H 拷贝！）全部通过该 GPU 配对的 CNIC 以 GPUDirect RDMA Write 完成**。

为什么这看似“绕了一步”的设计反而又稳又快？

- **用计算网硬件虚拟通道（Virtual Lanes）接管 PCIe 仲裁**：在 InfiniBand 网络（RoCE 下对应 TC/DSCP 硬件队列）上，所有推理集合通信绑定到**高优先级 VL**，而所有 KV 跨机传输与本机 CNIC 辅助 H2D/D2H 拷贝统一绑定到**低优先级 VL**。交换机与网卡的硬件 VL 仲裁器配置加权轮询（WRR），为高优先级 VL 预留约 **99%** 带宽权重，仅留 **1%** 保底防饿死给低优先级 VL。如此一来，CNIC 自身就成了每张 GPU PCIe 入口的**硬件级微秒 QoS 调度器**：集合通信突发到来时瞬间抢占全部带宽零延迟通过，集合通信歇息的空隙里 KV 传输自动填满剩余带宽！
- **用户态 MMIO 提交快 5 倍以上**：向网卡提交一条用户态 RDMA Write 工作请求只需几次寄存器 MMIO 写入，耗时仅约 **1 μs**（比 `cudaMemcpyAsync` 的 `5–7 μs` 低得多），还能配合门铃批处理（Doorbell Batching）进一步摊薄开销。

## 四、双层自适应调度：同时配平磁盘队列、网卡流量与注意力气泡

打通了无干扰的双路径通道，调度器（论文 [§6](https://arxiv.org/html/2602.21548v2)）还需要在线回答两个问题：**请求来了分给哪对 `(PE, DE)`、走哪边读盘？同一个 PE 内部怎么组批才不会在多卡间产生等待气泡？**

### 1. 引擎间调度（Inter-Engine）：三桶分级防饿死 + 短队列选路

- **PE 选择（Algorithm 1）**：每个引擎上报未完成请求数 `seq`、未完成总 token 数 `tok` 以及所在节点的磁盘读队列长度 `read_q`。调度器用磁盘短队列阈值 $$\alpha$$ 和引擎 token 过载上限 $$\beta$$ 把所有 PE 划进三个桶：
  - $$C_1$$（过载桶，`tok > beta`）：暂停派单；
  - $$C_2$$（磁盘空闲且未过载，`read_q <= alpha` 且 `tok <= beta`）：**最高优先级**，优先挑其中 `tok` 最小的 PE 派单，防止该节点的存储网卡断流闲置；
  - $$C_3$$（磁盘繁忙但未过载，`read_q > alpha` 且 `tok <= beta`）：仅当 $$C_2$$ 为空时才从中挑 `tok` 最小的 PE。
- **DE 两阶段选择与双路径决策**：第一阶段跨组按最小总 `tok` 选出 DE 组以均衡网卡与计算压力；第二阶段在组内先按剩余 HBM 过滤可容纳集合，算出高负载水位线 $$Z = 1.05 \times \text{平均预期 token}$$，优先从满足 $$\text{tok}_e + \text{len}(r) \le Z$$ 的低负载组中挑并发序列数 `seq` 最少的 DE 均衡请求数，仅当无满足者时才回退至高负载组选最小 `tok` 以降低抢占风险。选定 `(PE, DE)` 后，**直接对比两边节点的磁盘 `read_q`，谁的读盘队列更短就从哪条路径加载 KV**！

### 2. 引擎内调度（Intra-Engine）：按计算配额二分切分 Chunked Prefill

在 MLA + DP Attention + EP MoE 架构下，每张 Prefill GPU 各自独立跑不同请求的 Attention，却必须在进入 MoE FFN 的 All-to-All 之前同步汇合——如果 0 号卡分到的请求需要重算很多 token，1 号卡全是高命中短追加，1 号卡就会在栅栏前白白空等出大量 GPU 气泡。

DualPath 为每个前向批次设定了一个统一的**注意力计算时间配额（Compute Quota）**：按 FIFO 往批次里塞请求 `(cached, bsz)` 时，实时拟合预测该层的注意力耗时；一旦整条塞入超出配额，立即对新追加长度 `bsz` 做**二分查找（Binary Search）**，切出能恰好填平剩余配额的子块 $$bsz'$$ 执行 [Chunked Prefill]({% post_url 2026-02-05-chunked-prefill-long-prompt-scheduling %})，从而把同一组内所有 GPU 的 Attention 执行耗时对齐在同一条水平线上。

下面这段可在本地 CPU 上直接运行的 JavaScript 代码，同时实现了 **§4.2 无瓶颈 P/D 比区间计算器（含双路径理论吞吐增益）**、**§6.1 引擎间三桶调度与双路径选路** 以及 **§6.2 基于计算配额的二分 Chunked Prefill 对齐算法**。

<!-- example: dualpath-bandwidth-and-scheduler -->
```javascript
// 1. DualPath §4.2 公式 (1)-(9)：计算无瓶颈 P/D 节点配比区间与理论存储聚合加速比
function analyzeDualPathCluster({ P, D, g = 8, B = 50, s = 1, M = 500 }) {
  // B, M 单位均为 GB/s（400 Gbps ≈ 50 GB/s）
  if (s >= g || 2 * s > g) {
    throw new Error('Requires 2*s <= g so PE local CNIC read is bottleneck-free');
  }
  const minRatio = s / (g - s);
  const maxByDeRead = (g - 2 * s) / s;
  const maxByDeWrite = (g - s) / (2 * s);
  const maxByDeDram = (M / (B * s) - 3) / 2;
  const maxRatio = Math.min(maxByDeRead, maxByDeWrite, maxByDeDram);

  const ratio = P / D;
  const bottleneckFree = ratio >= minRatio - 1e-9 && ratio <= maxRatio + 1e-9;

  // 传统单路径只能用 P 台机器的存储网卡 (P*s*B)；无瓶颈双路径可聚合全部 (P+D) 台存储网卡
  const singlePathStorageGBps = P * s * B;
  const dualPathStorageGBps = bottleneckFree ? (P + D) * s * B : null;
  const idealIoSpeedup = bottleneckFree ? Number(((P + D) / P).toFixed(2)) : null;

  return {
    minRatio: Number(minRatio.toFixed(4)),
    maxRatio: Number(maxRatio.toFixed(4)),
    ratio: Number(ratio.toFixed(4)),
    bottleneckFree,
    singlePathStorageGBps,
    dualPathStorageGBps,
    idealIoSpeedup,
  };
}

// 2. DualPath §6.1 Algorithm 1：三桶 PE 选择 + 基于节点磁盘队列长度的双路径决策
function scheduleDualPathRequest(requestTokens, pEngines, dEngines, alpha, beta) {
  const c2 = pEngines.filter(e => e.readQ <= alpha && e.tok <= beta);
  const c3 = pEngines.filter(e => e.readQ > alpha && e.tok <= beta);
  const pool = c2.length > 0 ? c2 : c3;
  if (pool.length === 0) return null; // 全部过载 (C1)，终止本次拉取

  // 优先选 C2（短读盘队列节点）中未完成 token 最少的 PE
  const chosenPe = pool.reduce((best, e) => (e.tok < best.tok ? e : best), pool[0]);
  // 简化演示：此处按 §6.1 Phase 1 选最小 tok 的 DE（省略组内按 tok_e + len(r) <= Z 优先最小 seq 的 Phase 2）
  const chosenDe = dEngines.reduce((best, e) => (e.tok < best.tok ? e : best), dEngines[0]);

  // 比较选定 PE 与 DE 所在节点的磁盘读队列，择短者发起存储读取
  const readPath = chosenDe.readQ < chosenPe.readQ ? 'DE_READ_PATH' : 'PE_READ_PATH';
  return {
    peId: chosenPe.id,
    deId: chosenDe.id,
    bucketUsed: c2.length > 0 ? 'C2' : 'C3',
    readPath,
    updatedPeTok: chosenPe.tok + requestTokens,
  };
}

// 3. DualPath §6.2：引擎内基于注意力计算配额的二分 Chunked Prefill 切分
function packBatchWithQuota(requests, quotaCost, costFn) {
  let usedCost = 0;
  const packed = [];
  for (const req of requests) {
    const fullCost = costFn(req.cached, req.bsz);
    if (usedCost + fullCost <= quotaCost) {
      packed.push({ id: req.id, cached: req.cached, scheduledBsz: req.bsz, chunked: false });
      usedCost += fullCost;
    } else {
      // 二分查找能塞进剩余计算配额的最大追加块长度 bsz'
      let lo = 0, hi = req.bsz;
      while (lo < hi) {
        const mid = Math.ceil((lo + hi) / 2);
        if (usedCost + costFn(req.cached, mid) <= quotaCost) lo = mid;
        else hi = mid - 1;
      }
      if (lo > 0) {
        packed.push({ id: req.id, cached: req.cached, scheduledBsz: lo, chunked: true });
        usedCost += costFn(req.cached, lo);
      }
      break; // 配额已满
    }
  }
  return { packed, usedCost: Number(usedCost.toFixed(3)), quotaUtilization: Number((usedCost / quotaCost).toFixed(3)) };
}

// 示例验证：论文默认 DS 660B 的 2P4D 拓扑（g=8, s=1, B=50 GB/s, M=500 GB/s）
const ds660bTopology = analyzeDualPathCluster({ P: 2, D: 4, g: 8, B: 50, s: 1, M: 500 });
const scheduleDemo = scheduleDualPathRequest(
  32000,
  [
    { id: 'pe0', readQ: 180000, tok: 40000 }, // 节点读盘队列长 -> C3
    { id: 'pe1', readQ: 30000,  tok: 55000 }, // 节点读盘队列短 -> C2（尽管 tok 略高也优先选以防 SNIC 断流）
    { id: 'pe2', readQ: 10000,  tok: 260000 }, // 超出 beta -> C1 过载排除
  ],
  [
    { id: 'de0', readQ: 5000, tok: 30000 },
    { id: 'de1', readQ: 40000, tok: 60000 },
  ],
  64000,
  200000,
);
```

从 `ds660bTopology` 的计算结果能一眼看到物理上限的跃迁：在 `2P4D`（`P/D = 0.5`，稳居无瓶颈区间 `[0.1429, 3.5]` 内）配置下，传统架构只能动用 2 台 Prefill 机器共 `100 GB/s` 的存储带宽，而 DualPath 把 4 台 Decode 机器闲置的 `200 GB/s` 一并并网，聚合带宽直达 `300 GB/s`（理论 I/O 上限放大 **3×**），这正是它在实测中能逼近“零 I/O 理想上界（Oracle）”的底气所在。

## 五、实测收益与适用边界

论文 [§7](https://arxiv.org/html/2602.21548v2) 在物理隔离双网的 Hopper GPU 集群（每节点 8 张 Hopper GPU + 8 张 400 Gbps IB 计算网卡 + 1 张直连无内存缓存 3FS 的 400 Gbps 存储网卡，融合 FlashMLA、DeepGEMM 与 DeepEP 算子栈）上评测了三款模型——**DeepSeek-V3.2 660B**（默认 `2P4D`）、内部同架构缩比模型 **DS 27B**（`1P1D`）以及稠密 GQA 模型 **Qwen2.5-32B**（`1P2D`）：

- **离线批量推理（对应 RL Agent Rollout 阶段）**：在 DS 660B 上，DualPath 相比同栈单路径基线（Basic）将端到端作业完成时间（JCT）吞吐最高提升了 **1.87×**，且在大批量长轨迹下**性能几乎贴合完全跳过磁盘与跨节点 KV 拷贝的零 I/O 理想上界（Oracle）**；在 `1P1D` 的 DS 27B 上也取得了最高 **1.78×** 的提升（受限于 `1P1D` 仅有 2 张存储网卡、单 PE 至多聚合 `2×` 存储带宽——弱于 `2P4D` 的 6 张总网卡与 `3×` 聚合倍率，叠加 27B 计算更快，距 Oracle 仍有 `1.09–1.85×` 差距，恰好印证了存储总带宽的决定性作用）。
- **在线多轮 Agent 服务（SLO：`TTFT ≤ 4 s`、`TPOT ≤ 50 ms`）**：在不违背首字与逐字延迟 SLO 的前提下，DualPath 将在线服务可持续吞吐平均提升了 **1.96×**，大幅压缩了 TTFT 分解中“排队等待读取 KV Cache”的大头耗时，同时得益于 CNIC 虚拟通道 99% 高优仲裁，TPOT 几乎零退化。

在将 DualPath 的设计经验迁移到自有集群前，同样需要看清四条工程边界：

1. **硬件网络前提**：无瓶颈定理与零干扰特性建立在“**东西向计算网聚合带宽远高于南北向单机存储网（$$g \gg s$$），且网络支持硬件级队列仲裁（IB Virtual Lanes 或 RoCE TC/DSCP）**”的现代 AI 机房拓扑之上；若计算网与存储网共用同一张低速网卡且无硬件 QoS，借道回传会直接挤占推理通信。
2. **工作负载特征**：DualPath 针对的是**高缓存命中率（`> 95%`）、长历史上下文、短单轮追加且工作集超出 DRAM 容量需落盘外部存储**的 Agent 与多轮对话负载；对于低命中率的单轮冷启动长文摘要（重计算、轻存储读取），瓶颈仍在 Prefill 算力本身。
3. **P/D 配比超出无瓶颈窗口时的退化**：当集群配比极端偏向 Prefill（例如 $$P/D > 3.5$$）或极端偏向 Decode（$$P/D < 1/7$$）时，DE 侧 CNIC/DRAM 或 PE 侧写通道会先于存储网卡饱和，调度器需要自然回退限制借道比例。
4. **验证范围声明**：上述 1.87× 离线加速、1.96× 在线吞吐提升与 `1 μs` vs `5–7 μs` 提交延迟均归因于论文作者在 Hopper + 400G IB + 3FS 集群上的报告；文内 JavaScript 脚本仅在 CPU 上验证公式 (9) 的无瓶颈区间、三桶选路与二分计算配额装箱逻辑，不包含真实 RDMA 网卡与分布式存储压测。

## 参考资料

1. Yongtong Wu, Shaoyuan Chen, Yinmin Zhong, Rilin Huang, Yixuan Tan, Wentao Zhang, Liyue Zhang, Shangyan Zhou, Yuxuan Liu, Shunfeng Zhou, Mingxing Zhang, Xin Jin, Panpan Huang. *DualPath: Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference*. [arXiv:2602.21548v2](https://arxiv.org/abs/2602.21548v2)（2026-02-26，HTML 全文：[arxiv.org/html/2602.21548v2](https://arxiv.org/html/2602.21548v2)）。
