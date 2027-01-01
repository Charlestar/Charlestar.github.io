---
layout: post
title: "Ultra Ethernet（UEC）vs InfiniBand 与 RoCEv2：万卡集群网络如何摆脱无损以太网困境"
subtitle: "从 PFC 死锁风暴、ECMP 哈希冲突到 UET 逐包喷洒、乱序直写与 NSCC/RCCC 拥塞控制"
date: 2026-09-11
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: distributed-training
series_order: 112
technology_year: 2025
tags: [分布式训练, GPU优化, 工程实践]
---

在前面的 [GPUDirect RDMA 数据路径]({% post_url 2026-05-26-gpudirect-rdma-data-path %}) 与 [ZeRO / FSDP 显存切分]({% post_url 2026-06-02-data-parallel-zero-fsdp-memory-sharding %}) 文章中，我们讨论了单机内和跨节点的参数同步如何绕开 CPU 内存拷贝、直接把 GPU HBM 里的张量打入网卡。然而，当集群规模从数百张卡膨胀到数万乃至数十万张 GPU 时，瓶颈很快从单跳带宽转移到了**跨机柜后端网络（Scale-Out Backend Fabric）的传输层协议本身**。

过去二十余年里，高性能 AI 与 HPC 集群的网络选型几乎被困在一个“二选一”困境中：

- **InfiniBand（IB）**：凭借链路级信用流控与端到端深度垂直整合，长期代表低尾延迟与高有效吞吐的黄金标杆；但其协议栈诞生于二十五年前晶体管极其昂贵的年代，且供应链高度集中于单一厂商，采购成本、运维工具链与通用数据中心以太网体系割裂。
- **RoCEv2（RDMA over Converged Ethernet v2）**：试图把 InfiniBand 的传输层原封不动装进 IP/UDP 报文里跑在以太网上，换取多厂商交换机生态；但代价是把 IB 的“**无损（Lossless）+ 严格保序（Strict In-Order）**”硬假设强行嫁接到了原本有损（Lossy）的以太网上，不得不依赖 **PFC（Priority Flow Control）+ DCQCN（ECN/CNP）** 维持脆弱的伪无损环境。

正如 Ultra Ethernet 规范核心作者 Torsten Hoefler 等人在 [Ultra Ethernet's Design Principles and Architectural Innovations](https://arxiv.org/abs/2508.08906)（`arXiv:2508.08906v1`，2025 年 8 月）中指出的一个底层硬件事实：过去 25 年间，晶体管单位计算成本下降了超过 **100,000 倍**，而网络链路可用带宽仅从 SDR 到 XDR 增长了约 **100 倍**——这意味着今天的网络架构师**每搬运 1 比特数据所拥有的端侧计算预算比二十五年前高出超过 1,000 倍**。继续用 2000 年代的“极简网卡 + 全网无损硬保序”思路去硬扛万卡大模型训练，本质上是在拿整个数据中心的交换机稳定性去替落后的传输层还债。

由 Linux 基金会旗下 Ultra Ethernet Consortium（UEC，2023 年 7 月由 AMD、Arista、Broadcom、Cisco、Eviden、HPE、Intel、Meta、Microsoft 联合发起，至 2024 年底已扩展至 100+ 成员企业与 1,500+ 参与者）发布的 **Ultra Ethernet Specification v1.0**（2025 年 6 月 11 日，562 页）及随后迭代至 **v1.0.3**（2026 年 7 月 16 日），正是为了彻底改写这一假设：**拥抱有损以太网、把复杂度放回算力充裕的端侧网卡，用 UET（Ultra Ethernet Transport）实现逐包喷洒、乱序直写 HBM、选择性重传与端侧遥测拥塞控制**。

本文围绕“**RoCEv2 无损以太网的三重困局 → Ultra Ethernet 分层与 UET 四子层架构 → 逐包喷洒、乱序直写与 NSCC/RCCC 拥塞控制机理 → CPU 量化算例验证 → 集群网络选型边界**”五个层次展开剖析。

## 一、万卡 AI 集群的三重困境：为什么 RoCEv2 的“无损以太网”走到头了

大模型训练和推理的后端流量与传统 Web 数据中心有着截然不同的画像：**流的数量较少，但单流带宽极大（Elephant Flows）、高度同步突发性强，且受限于集合通信的木桶效应**——一次 AllReduce、ReduceScatter 或 MoE All-to-All 中，只要有一对节点被网络尾延迟拖慢，成千上万张昂贵的 GPU 就必须在同步栅栏前空转。把传统 IB 传输层直接套在以太网上的 RoCEv2，在万卡规模下暴露出三道结构性硬伤。

### 1. ECMP 流级哈希与生日悖论：带宽腰斩与流量极化

在典型的多级 Clos / Fat-Tree 拓扑中，任意一对 Leaf 交换机之间存在 $$K$$ 条等代价 Spine 路径。标准以太网交换机使用 **ECMP（Equal-Cost Multi-Pathing）**，对数据包的五元组（源/目的 IP、源/目的端口、协议号）做确定性哈希 $$p = H(\text{5-tuple}) \bmod K$$，把**同一条流的所有数据包死死钉在同一条路径上**（以避免乱序）。

当并发的 $$M$$ 条大象流彼此独立、均匀哈希到 $$K$$ 条等代价路径时，至少发生一次路径冲突的概率遵循经典的**生日悖论（Birthday Paradox）**：

$$
P_{\mathrm{collision}}(M, K) = 1 - \prod_{i=0}^{M-1}\left(1 - \frac{i}{K}\right)
$$

Hoefler 等人在 `arXiv:2508.08906` §2.1 中给出了一个直观的 64 端点 3 级 Clos 示例（8 端口交换机组成 4 个 16 节点组）：同组节点间仅有 $$K = 4$$ 条等代价路径，随机挑选两条流发生哈希碰撞的概率高达 **25%**；跨组节点间有 $$K = 16$$ 条路径，两条流的碰撞率仍达 **6.25%**。而在真实万卡 AllReduce 或 All-to-All 步调中，当 $$M = K = 16$$ 条等带宽流同时穿过 16 条 Spine 链路时，全部无冲突的概率低至 $$16! / 16^{16} \approx 1.13 \times 10^{-6}$$——几乎 100% 会出现多流碰撞！

一旦两条满速流撞在同一条 Spine 上，它们的可用带宽瞬间腰斩至 **50%**；如果三条流撞在一起，最慢那条流的完成时间拉长至 **3 倍**。更糟糕的是，因为流级哈希是静态固定的，这种不均衡会持续整个消息甚至整个训练步骤，形成**流量极化（Traffic Polarization）**；而相邻的空闲 Spine 链路却只能干看着，无法替拥塞链路分担哪怕一个数据包。

### 2. 无损前提下的 PFC 缓冲税、队头阻塞与死锁风暴

为什么 RoCEv2 不敢把单条流的包打散到多条路径上？答案就在它继承自 InfiniBand 的**严格保序与 Go-Back-N 重传机制**。在经典 RoCEv2 中，网卡接收端按 Packet Sequence Number（PSN）严格递增检查；**一旦数据包因走不同路径而乱序到达，接收端就无法区分“乱序”与“丢包”，直接发送 NACK 并触发 Go-Back-N，把失序位置之后的整个在途窗口全部推倒重传**。

同样因为丢包代价极高，RoCEv2 必须把以太网改造成“无损网络”：通过 IEEE 802.1Qbb **PFC（基于优先级的流控）**，当下游交换机入口队列水位超过 XOFF 阈值时，向上游发送 `PAUSE` 帧喊停，迫使上游把流量憋在缓存里。为了在 `PAUSE` 帧传回上游、上游流水线刹住车之前不至于把在途数据丢掉，每个端口必须静态预留一块 **Headroom 缓冲**：

$$
B_{\mathrm{headroom}} \ge R \cdot \left(\mathrm{RTT}_{\mathrm{link}} + T_{\mathrm{pause}} + T_{\mathrm{pipeline}}\right) + \mathrm{MTU}
$$

其中 $$R$$ 为链路速率，$$\mathrm{RTT}_{\mathrm{link}} = \frac{2 d}{v_{\mathrm{fiber}}}$$ 为光纤往返传播延迟（单模光纤中 $$v_{\mathrm{fiber}} \approx 2 \times 10^8\,\mathrm{m/s}$$，150 m 链路的往返仅传播延迟就达 $$1.5\,\mu\mathrm{s}$$），$$T_{\mathrm{pause}}$$ 为 PAUSE 帧串行化与响应时间，$$T_{\mathrm{pipeline}}$$ 为交换机内部解析与流水线排空延迟。当端口速率从 100G 迈向 400G 和 800G 时，即便链路距离和芯片反应时间不变，单端口 Headroom 需求也随 $$R$$ 线性暴涨，迅速吞噬昂贵的交换机片上共享 SRAM，反而挤压了正常吸收突发微拥塞的共享缓冲空间。

更危险的是运营侧的连锁反应：

- **拥塞扩散与受害流冻结（Head-of-Line Blocking）**：PFC 是按**整个流量优先级（Traffic Class）**而非按单条流暂停的。当某一个 MoE 专家节点发生多对一 Incast 拥塞时，PFC 反压逐跳向上蔓延到 Spine 乃至其他 Leaf，把共享同一优先级的无辜健康流（Victim Flows）一并冻死。
- **PFC 死锁风暴（PFC Deadlock）**：一旦路由短暂震荡形成环路，或网卡故障持续狂发 PAUSE 帧，整个计算网平面会在毫秒级陷入循环等待，训练作业直接触发 NCCL Watchdog 超时崩溃。
- **协议级消息依赖死锁（Message-Dependent Deadlock）**：正如 `arXiv:2508.08906` §3.1.4 指出的，在无损网络中若 Request（如 RDMA Read 请求）与 Response（如 Read 响应或 ACK）共用同一队列资源，目标端缓冲耗尽后既无法接收新请求、也无法吐出响应腾空间，就会产生协议层死锁；传统 IB/RoCE 不得不在每个连接上为 RDMA Read 预留固定槽位，导致 Read 性能与扩展性双双受限。

### 3. 静态队列对（QP）的状态爆炸墙

InfiniBand Verbs 与 RoCEv2 是强**面向连接（Connection-Oriented）**的：任意一对通信进程在通信前都必须建立一对队列对（Queue Pair，QP），维护独立的发送/接收队列上下文、PSN 状态、授权秘钥和重传状态。若一个集群有 $$N$$ 个节点、每节点运行 $$P$$ 个进程并存在全互联通信需求，单节点需要维护的 QP 数量以 $$O(P^2 (N - 1))$$ 规模膨胀。每条连接上下文往往占用约 1 KB 级网卡片上缓存，当集群走向数万乃至十万级 GPU、需要大量动态专家通信（MoE All-to-All）或多租户通信时，网卡片上 SRAM 缓存（QP Cache）频繁换入换出主存，引发严重的 **PCIe 缓存抖动与性能断崖**。

## 二、Ultra Ethernet 分层架构与 UET 传输层革新

面对上述三重困局，UEC 确立了四条核心设计哲学（`arXiv:2508.08906` §1）：**百万端点级无连接扩展（Massive Scalability）**、**全路径高性能（High-Performance）**、**极简交换机兼容（Compatibility with Existing Ethernet）**与**互操作边界内的厂商差异化（Vendor Differentiation）**。

其中最具工程颠覆性的一条是**对现有数据中心交换机的极低门槛**：UE 1.0 运行在标准 IEEE 802.3 以太网物理层（100G/lane 与 1.0.3 新增的 200G/lane 信令）与标准 IPv4/IPv6 网络层之上，**强制要求交换机具备的只有两项早已普及十余年的能力——标准 ECMP 与出口 ECN 标记**；而 Packet Trimming（数据包裁剪）、二层 LLR（链路级重传）与 CBFC（信用流控）全部设计为**可选增强特性**。这意味着数据中心无需推倒重来，即可在兼容以太网运维体系的同时换装全新的传输大脑。

![RoCEv2 无损以太网与 Ultra Ethernet（UET）逐包喷洒架构对比](/assets/images/diagrams/uec-packet-spraying-vs-rocev2.svg){: width="960" height="520" loading="lazy" decoding="async"}

> **图注**：上部展示传统 RoCEv2 在流级 ECMP 哈希下多流碰撞于同一条 Spine 路径、其他路径空转，队列满载触发 PFC PAUSE 逐跳反压造成队头阻塞与死锁风险，且接收端严格保序遇到乱序即触发 Go-Back-N 重传；下部展示 Ultra Ethernet（UET）通过逐包改写 UDP 源端口熵值（EV）将单流分散喷洒到全部等代价路径，目标端 FEP 依据包头寻址信息直接乱序写入 GPU HBM（零重排缓冲）并用 64 位 SACK 位图仅补传真正丢失的报文，同时经高优 `TC-High` 控制通道回传 ECN、RTT、裁剪包头与接收端信用，由端侧 NSCC/RCCC 闭环治理拥塞。

Ultra Ethernet 的核心革新集中在第四层传输协议 **UET（Ultra Ethernet Transport）**——IANA 为其分配了专属 UDP 目的端口 **`4793`**（论文作者颇具幽默感地称之为 `(++RoCEv2)++`，因为 RoCEv2 是 `4791`；UET 也支持免 UDP 的纯 IP 模式，用 4 字节熵值头替代 8 字节 UDP 头）。UET 向上通过开源的 **libfabric（OFI）** 对接 NCCL/RCCL/MPI 等集合通信库，内部清晰拆分为四个正交子层：

### 1. 语义子层（SES，Semantics Sublayer）：把寻址、授权与错误模型彻底“去连接化”

受 HPC 经典协议 Portals 4 启发，SES 将消息与 RMA 语义从“连接”中剥离出来：

- **三级无连接寻址（`FA + JobID + PIDonFEP + RI`）**：IP 地址（Fabric Address，FA）定位物理网卡端点（Fabric Endpoint，FEP）；包头携带 **24 位 `JobID`**（同时充当作业级隔离与访问授权凭据）、**12 位 `PIDonFEP`**（目标进程地址空间）和 **12 位 `RI`（Resource Index）**（定位目标接收队列或 RMA 内存缓冲上下文）。在分布式并行训练的**相对寻址（Relative Addressing）**模式下，源端只需存 $$N$$ 条节点表项而非 $$N \times P$$ 条全展开连接表，从根本上消灭了传统 RDMA 的静态 QP 与共享接收队列（SRQ）复杂度，也把连接级故障坍缩为更易隔离的**单事务（Per-Transaction）错误处理**。
- **硬件精确匹配与 `Deferrable Send`（可延迟发送）**：针对 AI 集合通信中高频出现的大消息“意外到达（Unexpected Message，即发送方先发包、接收方尚未 Post Receive）”，传统 IB 依赖难以调优的 RNR（Receiver-Not-Ready）超时重试。UET 为 AI Profile 设计了专门的 **Deferrable Send**：若大消息首包到达时未匹配到接收缓冲，目标端立即回复带本地已缓字节数和目标重启令牌（`trt`）的响应，让源端暂停发送并记住源端重启令牌（`irt`）；待接收端 Post 缓冲后显式发回恢复信号。它消除了 RNR 盲等超时，且不需要像传统 HPC Rendezvous 那样强依赖 RMA Read，还能动态适应窗口变化，避免经典的 Eager-to-Rendezvous 带宽凹陷。
- **RMA Write 乱序直写与单包分片 RMA Read**：每个 RMA Write 包都在 SES 头内完整携带 `JobID + PIDonFEP + RI + 64-bit Match/Memory Key + 目标地址与偏移`，目标网卡收到任何乱序分片都能直接 DMA 落入 GPU HBM 的精确位置；而 RMA Read 被拆为一系列 $$\le \mathrm{MTU}$$ 的单包读请求，无需目标端维护繁重的每消息状态。

### 2. 分组交付子层（PDS，Packet Delivery Subsystem）：0-RTT 动态建链与四种交付模式

PDS 负责在无连接语义之下按需构建极轻量的**临时分组交付上下文（Ephemeral Packet Delivery Context，PDC）**：

- **0-RTT 动态 PDC 建立**：无需 TCP 三次握手或 IB CM 建链开销！源端发送第一批数据包时直接本地创建 PDC（携带 `SYN` 标志与随机起始 PSN）并**立即以线速发送数据**；目标端收到首包（哪怕乱序到达）即刻分配对端 `PDCID` 并随 ACK 带回，随后双方切入已建立状态；空闲时经 `QUIESCE → ACK WAIT → CLOSE` 优雅回收，彻底打破静态连接数天花板。
- **四种按需选择的交付模式**：
  - **RUD（Reliable Unordered Delivery）**：AI 集群的默认主力模式，允许逐包喷洒与乱序交付，配合 64 位 SACK 位图实现精准选择性重传；上层 CCL 只需把消息序号写入匹配键，即可在包级乱序之上无损还原消息级有序性。
  - **ROD（Reliable Ordered Delivery）**：仅在需要严格包级保序的传统场景（如 HPC 通配符匹配 MPI Eager 段、或资源极简的网内计算交换机）下启用，按 Flowlet 走单路径并采用类似 RoCE 的 Go-Back-N。
  - **UUD（Unreliable Unordered Delivery）**：无连接不可靠数据报，用于管理面或纯软件协议栈。
  - **RUDI（Reliable Unordered Delivery for Idempotent Operations）**：面向幂等读写（HPC Profile 专属），目标端甚至无需保留重传去重状态，扩展性极致但不适用于原子加等非幂等操作。
- **“3C”丢包分类与快速丢包检测**：论文 §3.2.4 将网络丢包归纳为拥塞丢包（Congestion）、误码丢包（Corruption）与配置丢包（Configuration）。在多路径乱序环境下，单纯靠“收到更大 PSN”不能立刻判定小 PSN 丢包，而死等超时重传（RTO）又太慢。为此 PDS 提供了三种可选快检机制：**交换机数据包裁剪（Packet Trimming）**（队列满时不丢整包，而是裁掉载荷、把剩余包头放进高优队列直达目标端，仅需 **0.5–1 RTT** 即可触发精确 NACK 重传）、基于 **`OOO_COUNT`** 的乱序跨度估算，以及基于 **EV 路径追踪**的精确丢包判定。

### 3. 拥塞管理子层（CMS）与传输安全子层（TSS）及三档 Profile

**TSS** 在线速下加密 PDS 与 SES 载荷并认证 IP 地址，协同 PDS 防止跨租户报文伪造与重放攻击（新增 12–16B 安全头 + 16B ICV 完整性校验值，可替代 4B PDS CRC）。而面向多云与不同定位芯片，UE 1.0–1.0.3 定义了三档可自动协商（按 `HPC > AI Full > AI Base` 取公共最大能力）的合规 Profile：

| UEC 1.0.x Profile | 目标负载与接口 | 消息匹配能力 | 大消息意外到达协议 | 硬件实现复杂度与定位 |
| --- | --- | --- | --- | --- |
| **AI Base** | 极简 AI 集群（`*CCL` / libfabric 软件辅助） | 传输层无硬件匹配 | Receiver-Initiated（软件驱动 + RMA Write） | 最低门槛，仅需单包 Send + RMA Write 即可快速硬件落地 |
| **AI Full** | 大规模 AI 训练与存储（`*CCL` 硬件卸载） | 精确匹配（Exact Match，无序，可用哈希/CAM 实现） | **Deferrable Send**（强制支持 RMA Read 以兼顾存储场景） | AI 集群主力标准，兼顾高吞吐卸载与简洁硅片面积 |
| **HPC** | 传统超算 MPI / OpenSHMEM（AI Base 超集） | 有序通配符匹配（In-order Wildcard Match） | Rendezvous（叠加 Deferrable Send 可同时兼容 AI Full） | 功能最全，支持 RUDI 幂等模式与复杂 MPI 语义 |

> **规范演进注记（至 2026 年 7 月）**：继 2025 年 6 月 11 日发布 **v1.0** 初始规范后，UEC 陆续通过 **v1.0.1**（2025-09-05，修正 RCCC 源端算法）、**v1.0.2**（2026-01-21/28，修正 CMS 拥塞控制算法并确保 PDC 建立时至少具备一个 MTU 信用）与 **v1.0.3**（2026-07-16，纳入 **200 Gb/s per lane** 物理信令支持、新增 Negotiation CP 类型，并澄清 LLR 与 CBFC 控制有序集互不饿死规则）持续打磨互操作细节。

## 三、核心机理拆解：逐包喷洒、乱序直写与 NSCC / RCCC 双轨控拥

把“无损 + 保序”两道枷锁拆掉之后，Ultra Ethernet 真正让万卡网络起飞的引擎，是**多路径负载均衡**与**双轨拥塞控制（CMS）**的深度咬合。

### 1. 熵值逐包喷洒（Packet Spraying）与 REPS 自适应避障

标准 ECMP 交换机本来就会把 UDP 源端口纳入五元组哈希。UET 巧妙地将 UDP 源端口（或纯 IP 模式下的 4B 熵值头）重定义为 **Entropy Value（EV）**。在 RUD 模式下，源端 FEP 对同一个连接（甚至同一条大象流）的每一个数据包动态更换 EV，使交换机硬件无需任何修改，自动把单条 400G/800G 流的报文均匀“喷洒”到所有 $$K$$ 条 Spine 链路上：

- **瞬时碰撞可吸收**：即便某两个包碰巧哈希到同一路径，碰撞也只持续单个数据包的时间（4 KiB 报文在 800G 链路上仅耗时 **40 ns**），交换机浅缓冲即可轻松吸收，从统计期望上彻底消灭流量极化。
- **零接收端重排缓冲（Zero Reorder Buffer）**：因为每个 RUD 数据包都携带了目标内存偏移，网卡直接把乱序到达的数据写入最终 GPU HBM 槽位，只在全部 PSN 收齐（由累积 ACK + 64-bit SACK 位图确认）后向上层汇报完成事件。这省去了高速网卡上极其昂贵且受限于片上容量的硬件重排队列。
- **从盲喷到智能选路（REPS）**：如果拓扑中存在链路降级、不对称故障或混合着走单路径的 ROD 流，纯随机喷洒（Oblivious Packet Spraying）仍可能把包往坏路里送。UE 1.0 明确引用了 **REPS（Recycled Entropy Packet Spraying）** 作为参考负载均衡算法：源端维护一个小巧的熵值循环缓冲，当某个 ACK 返回且**未携带 ECN 标记**时，说明它走过的 EV 路径通畅，立即把该 EV 回收复用；若 ACK 带有 ECN 标记，则丢弃该 EV 并切入新熵值探索，用极小硬件状态实现亚微秒级绕障。

### 2. NSCC（基于 SMaRTT）：ECN × RTT 四象限状态机与 QuickAdapt

Ultra Ethernet 的基础发送端拥塞控制 **NSCC（Network Signal-based Congestion Control）**，其设计蓝本与实证研究由 Bonato、Kabbani、Pan、Raiciu、Handley、Hoefler 等人发表在 [SMaRTT: Sender-based Marked Rapidly-adapting Trimmed & Timed Transport](https://arxiv.org/abs/2404.01630)（`arXiv:2404.01630v4`，2026 年 2 月）。

为什么 NSCC 不像 DCTCP/DCQCN 那样只看 ECN，也不像 Swift 那样只看 RTT？因为两个信号恰好互补：
- **出口 ECN 标记**反映数据包离开交换机那一刻的**实时队列水位**，响应极快且不受多跳无关抖动污染；但它是单比特概率信号，在极小拥塞窗口（如大扇入 Incast 下 `cwnd` 仅剩 5 个包）时极易碎裂抖动。
- **硬件时间戳 RTT**（源端 NIC 测得 `ACK到达时间 - 请求发出时间 - 接收端本地处理时间 SERVICE_TIME`，无需跨节点时钟同步）具备连续多比特精度，稳态极平滑；但队列排空时 RTT 存在滞后（队尾包离开前延迟仍偏高）。

因此，SMaRTT / NSCC 定义了目标延迟 $$\mathrm{trtt} = 1.5 \times \mathrm{brtt}$$（空闲基准往返时延），将每一个到达的普通 ACK 划入 **ECN × RTT 四象限核心状态机**（`arXiv:2404.01630v4` Algorithm 1 & §III-I）：

| 象限条件 | 物理含义诊断 | NSCC / SMaRTT 核心动作与窗口更新公式 |
| --- | --- | --- |
| **ECN = 1 且 $$\mathrm{rtt} > \mathrm{trtt}$$** | 真实且持续的网内/末跳拥塞 | **乘性降窗（MD，每 $$\mathrm{brtt}$$ 至多一次）**：$$\mathrm{cwnd} \leftarrow \mathrm{cwnd} \cdot \max\!\left(0.5,\; 1 - 0.8 \cdot \frac{\mathrm{avg\_rtt} - \mathrm{trtt}}{\mathrm{avg\_rtt}}\right)$$ |
| **ECN = 1 且 $$\mathrm{rtt} \le \mathrm{trtt}$$** | 队列刚开始抬头，很可能是局部路径碰撞 | **先切路不降窗（Load Balance No-Op）**：保持 `cwnd` 不变，先通知 REPS 更换 EV 路径避开热点，避免误伤全局吞吐 |
| **ECN = 0 且 $$\mathrm{rtt} > \mathrm{trtt}$$** | 信号分歧：历史排队高，但刚出队时已排空 | **公平微增（Fair Increase，FI）**：$$\mathrm{cwnd} \leftarrow \mathrm{cwnd} + \frac{p.\mathrm{size}}{\mathrm{cwnd}} \cdot \mathrm{mtu} \cdot f_i$$（小窗流增速更快，保障跨 RTT 公平性） |
| **ECN = 0 且 $$\mathrm{rtt} \le \mathrm{trtt}$$** | 全路径畅通无拥塞 | **比例增窗（Proportional Increase，PI）+ FI**：$$\mathrm{cwnd} \leftarrow \mathrm{cwnd} + \min\!\left(p.\mathrm{size},\; \frac{\mathrm{trtt} - \mathrm{rtt}}{\mathrm{rtt}} \cdot \frac{p.\mathrm{size}}{\mathrm{cwnd}} \cdot \mathrm{mtu} \cdot p_i\right)$$，其中 $$p_i = \frac{\mathrm{brtt}}{\mathrm{trtt} - \mathrm{brtt}}$$ |

在此四象限之外，NSCC 还引入了两记应对极端突发的杀手锏：

1. **QuickAdapt（单 RTT 速降）**：面对 16:1 甚至更高比例的 MoE All-to-All 瞬时 Incast，传统乘性降窗需要多个 RTT 逐步减半，期间会引发雪崩丢包。QuickAdapt 持续统计最近一个 $$\mathrm{trtt}$$ 窗口内实际成功确认的字节数 `acked`；一旦收到高优 **Trimmed Header（裁剪包头）** 警报，立即在当前测量周期结束时将窗口一步到位锚定为 $$\mathrm{cwnd} = \max(\mathrm{acked}, \mathrm{mtu})$$（例如 16:1 Incast 下 1 个 $$\mathrm{trtt}$$ 即骤降至 $$1/16$$），同时设 `bytes_to_ignore = unacked` 屏蔽已在途旧包的迟到拥塞信号，防止过度降窗！更关键的是，借助 Packet Trimming，源端在 **0.5–1 个基准 RTT** 内即获知丢包，而关闭裁剪依赖超时重传（RTO）时，最坏需等待约 **7 个基准 RTT**（论文 §III-D 实测约 84 μs，对应 6 BDP 排队 + 1 BDP 在途）。
2. **FastIncrease（快速回弹）**：当不等长 Incast 中部分流先结束、网络瞬间腾出带宽时，只要连续 $$\mathrm{cwnd}$$ 字节均满足 $$\mathrm{rtt} \approx \mathrm{brtt}$$ 且无 ECN 标记，每收到一个 ACK 立即激进加窗 $$k \cdot \mathrm{mtu}$$（默认 $$k = 2$$），把空闲带宽在数微秒内吃满。

极致的硬件友好性同样值得注意：`arXiv:2404.01630v4` §III-H 报告，SMaRTT 每条流仅需 **19 字节状态**（全局 28 字节），单包主循环仅需 59–94 条指令，完全满足 800 Gbps 网卡每 **40 纳秒**处理一个 4 KiB 报文的速度约束；在 8:1 收敛比 Fat-Tree 的 1,024 节点置换流仿真中，其完成时间较 Swift、RoCE 与 MPRDMA 提升最高达 **50%**。

### 3. RCCC（接收端信用控拥）、双流量类与可选二层扩展 LLR / CBFC

NSCC 擅长治理网络核心的收敛比拥塞与路径碰撞，但面对“几十个发送端同时向单个接收端 400G 端口灌包”的**最后一跳 Fan-in Incast**，所有流量终究要汇入同一根下行链路，切 EV 路径已经无路可切。此时 UET 允许单独启用或与 NSCC 并联启用 **RCCC（Receiver Credit-based Congestion Control）**：

- 目标端维护活跃发送端表（Active Sender Table），按自身物理链路接收速率与本地缓冲余量，以微秒级时间片公平切分带宽，通过高优流量类（`TC-High`）的 `ACK_CC` 报文向各源端主动下发字节信用（`CREDIT`）；源端受信用额严格限速，从而把最后一跳交换机队列从源头压平（启用 RCCC 时通常关闭最后一跳出口 ECN，避免触发无意义的源端切路）。
- **双流量类隔离（Two Traffic Classes）**：UE 将大块数据放在普通数据类，把 `ACK`、`ACK_CC` 与裁剪包头放在高优控制类 `TC-High`，不仅确保拥塞遥测和信用“走应急车道”零排队回传，在可选无损部署场景下还能像经典虚拟通道那样从拓扑上切断请求–响应循环依赖死锁。
- **可选链路层增强（LLR + CBFC）**：物理层光纤在 200G/lane PAM4 高速信令下误码率抬头，单靠 FEC 偶有漏网之鱼；UE 定义了可选的 **LLR（Link Level Retry，链路级重传）**，在单跳链路内部几百纳秒内直接重传误码帧，防止物理误码污染端到端拥塞判断；同时定义了面向特定无损需求的 **CBFC（Credit-Based Flow Control）**，通过 LLDP 与对端自动协商，不影响纯标准以太网互操作。

## 四、CPU 可复现算例：量化 ECMP 碰撞尾延迟、PFC Headroom 与 NSCC 响应

下面这段可在本地 CPU 直接运行的 JavaScript 验证脚本，围绕四个关键物理与协议指标做了闭环量化：

1. **ECMP 流级哈希碰撞 vs UET 逐包喷洒**：计算生日悖论冲突概率，并对比在 $$K = 8 / 16$$ 条 Spine 路径上并发 $$M = K$$ 条大象流时，流级 ECMP 的最坏链路过载倍数（决定集合通信尾延迟）与逐包喷洒的负载均衡度；
2. **PFC Headroom 缓冲税随速率膨胀**：对比 100G / 400G / 800G 链路在 150 m 光纤下所需预留的每端口最小 Headroom 字节数，以及单包丢失下 RoCEv2 Go-Back-N（整窗重传）与 UET 64-bit SACK + Packet Trimming（仅重传 1 包且 1 RTT 检出）的额外流量与延迟差异；
3. **NSCC（SMaRTT）四象限状态机与 QuickAdapt 行为**：验证 ECN × RTT 四个分支的精确输出，以及 16:1 Incast 触发 Packet Trimming 后 QuickAdapt 在 1 个 $$\mathrm{trtt}$$ 内精确收窗并进入 `bytes_to_ignore` 防过调保护。

<!-- example: uec-networking-quant -->
```javascript
// 1. ECMP 生日悖论冲突概率 & 确定性多流哈希负载 vs 逐包喷洒对比
function ecmpCollisionProbability(numFlows, numPaths) {
  if (numFlows > numPaths) return 1.0;
  let noCollision = 1.0;
  for (let i = 0; i < numFlows; i += 1) {
    noCollision *= (numPaths - i) / numPaths;
  }
  return 1 - noCollision;
}

// 确定性伪随机生成器 (Mulberry32) 用于可复现的多试验期望评估
function createRng(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function compareEcmpVsSpraying({ numFlows, numPaths, packetsPerFlow = 256, trials = 200, seed = 42 }) {
  const rng = createRng(seed);
  let ecmpMaxLoadSum = 0;
  let sprayMaxLoadSum = 0;

  for (let trial = 0; trial < trials; trial += 1) {
    const ecmpLoads = new Array(numPaths).fill(0);
    const sprayLoads = new Array(numPaths).fill(0);

    for (let f = 0; f < numFlows; f += 1) {
      // ECMP: 整条流所有报文锁死在单一路径
      const pinnedPath = Math.floor(rng() * numPaths);
      ecmpLoads[pinnedPath] += packetsPerFlow;

      // UET 逐包喷洒: 每个报文独立改写 EV，分散到多条路径
      for (let p = 0; p < packetsPerFlow; p += 1) {
        const sprayedPath = Math.floor(rng() * numPaths);
        sprayLoads[sprayedPath] += 1;
      }
    }

    const idealLoad = (numFlows * packetsPerFlow) / numPaths;
    ecmpMaxLoadSum += Math.max(...ecmpLoads) / idealLoad;
    sprayMaxLoadSum += Math.max(...sprayLoads) / idealLoad;
  }

  return {
    collisionProbExact: Number(ecmpCollisionProbability(numFlows, numPaths).toFixed(6)),
    ecmpAvgTailSlowdown: Number((ecmpMaxLoadSum / trials).toFixed(3)),
    sprayAvgTailSlowdown: Number((sprayMaxLoadSum / trials).toFixed(3)),
  };
}

// 2. PFC Headroom 缓冲需求 (字节) 与单包丢失恢复代价对比
function computePfcHeadroomBytes({
  linkGbps,
  cableMeters = 150,
  fiberSpeedMps = 2e8,
  pauseReactionUs = 0.6,
  switchPipelineUs = 1.0,
  mtuBytes = 4096,
}) {
  const linkRttUs = ((2 * cableMeters) / fiberSpeedMps) * 1e6;
  const totalDelayUs = linkRttUs + pauseReactionUs + switchPipelineUs;
  const bytesPerUs = (linkGbps * 1e9) / 8 / 1e6;
  const inFlightBytes = bytesPerUs * totalDelayUs;
  return {
    linkRttUs: Number(linkRttUs.toFixed(3)),
    totalDelayUs: Number(totalDelayUs.toFixed(3)),
    headroomBytes: Math.ceil(inFlightBytes + mtuBytes),
    headroomKiB: Number(((inFlightBytes + mtuBytes) / 1024).toFixed(2)),
  };
}

function compareLossRecovery({ linkGbps = 400, baseRttUs = 12, mtuBytes = 4096, lostPacketOffset = 0 }) {
  const bdpBytes = ((linkGbps * 1e9) / 8) * (baseRttUs * 1e-6);
  const windowPackets = Math.max(1, Math.ceil(bdpBytes / mtuBytes));
  // RoCEv2 Go-Back-N: 从丢包位置起整个在途窗口全部重传
  const gbnRetransmitPackets = windowPackets - lostPacketOffset;
  // UET SACK: 仅精确重传丢失的 1 个包
  const uetSackRetransmitPackets = 1;
  return {
    bdpKiB: Number((bdpBytes / 1024).toFixed(2)),
    windowPackets,
    gbnRetransmitPackets,
    uetSackRetransmitPackets,
    retransmitAmplification: Number((gbnRetransmitPackets / uetSackRetransmitPackets).toFixed(1)),
    trimDetectRttUs: baseRttUs,          // Packet Trimming 约 0.5-1 base RTT
    rtoTimeoutRttUs: baseRttUs * 7,      // 无裁剪 RTO 约 7 base RTT (SMaRTT §III-D)
  };
}

// 3. NSCC (SMaRTT) 四象限核心状态机 + QuickAdapt 单 RTT 速降验证
function stepNsccStateMachine(state, evt) {
  const s = { ...state };
  s.ackedInWindow += evt.sizeBytes;
  s.bytesIgnored += evt.sizeBytes;

  if (evt.type === 'TRIM') {
    s.cwnd = Math.max(s.mtu, s.cwnd - evt.sizeBytes);
    s.triggerQa = true;
    s.lastAction = 'TRIM_RETRANSMIT_AND_ARM_QA';
    if (evt.nowUs >= s.qaWindowEndUs && s.bytesIgnored >= s.bytesToIgnore) {
      s.cwnd = Math.max(s.mtu, s.ackedInWindow);
      s.bytesToIgnore = s.unackedBytes;
      s.bytesIgnored = 0;
      s.triggerQa = false;
      s.qaWindowEndUs = evt.nowUs + s.trttUs;
      s.ackedInWindow = 0;
      s.lastAction = 'QUICK_ADAPT_SNAP';
    }
    return s;
  }

  // ACK 事件处理
  if (s.bytesIgnored < s.bytesToIgnore) {
    s.lastAction = 'QA_IGNORE_INFLIGHT';
    return s;
  }

  if (evt.nowUs >= s.qaWindowEndUs) {
    if (s.triggerQa) {
      s.cwnd = Math.max(s.mtu, s.ackedInWindow);
      s.bytesToIgnore = s.unackedBytes;
      s.bytesIgnored = 0;
      s.triggerQa = false;
      s.qaWindowEndUs = evt.nowUs + s.trttUs;
      s.ackedInWindow = 0;
      s.lastAction = 'QUICK_ADAPT_SNAP';
      return s;
    }
    s.qaWindowEndUs = evt.nowUs + s.trttUs;
    s.ackedInWindow = 0;
  }

  const pi = s.brttUs / (s.trttUs - s.brttUs);
  if (evt.ecn && evt.rttUs > s.trttUs) {
    const factor = Math.max(0.5, 1 - 0.8 * ((evt.rttUs - s.trttUs) / evt.rttUs));
    s.cwnd = Math.max(s.mtu, s.cwnd * factor);
    s.lastAction = 'MULTIPLICATIVE_DECREASE';
  } else if (evt.ecn && evt.rttUs <= s.trttUs) {
    // ECN=1 但低延迟: 不降窗，仅驱动 REPS 更换 EV 路径
    s.evPathRotations += 1;
    s.lastAction = 'LOAD_BALANCE_PATH_CHANGE';
  } else if (!evt.ecn && evt.rttUs > s.trttUs) {
    s.cwnd = Math.min(s.bdpBytes, s.cwnd + (evt.sizeBytes / s.cwnd) * s.mtu * s.fi);
    s.lastAction = 'FAIR_INCREASE';
  } else {
    const piDelta = Math.min(evt.sizeBytes, ((s.trttUs - evt.rttUs) / evt.rttUs) * (evt.sizeBytes / s.cwnd) * s.mtu * pi);
    const fiDelta = (evt.sizeBytes / s.cwnd) * s.mtu * s.fi;
    s.cwnd = Math.min(s.bdpBytes, s.cwnd + piDelta + fiDelta);
    s.lastAction = 'PROPORTIONAL_INCREASE';
  }
  return s;
}

const closSmallPair = ecmpCollisionProbability(2, 4);      // 论文 §2.1 同组 4 路径: 0.25
const closCrossPair = ecmpCollisionProbability(2, 16);     // 论文 §2.1 跨组 16 路径: 0.0625
const balance16 = compareEcmpVsSpraying({ numFlows: 16, numPaths: 16, packetsPerFlow: 256, trials: 200 });

const headroom100g = computePfcHeadroomBytes({ linkGbps: 100 });
const headroom400g = computePfcHeadroomBytes({ linkGbps: 400 });
const headroom800g = computePfcHeadroomBytes({ linkGbps: 800 });
const loss400g = compareLossRecovery({ linkGbps: 400, baseRttUs: 12, mtuBytes: 4096 });

const initNscc = {
  cwnd: 600 * 1024, bdpBytes: 600 * 1024, mtu: 4096,
  brttUs: 12, trttUs: 18, fi: 1.0,
  ackedInWindow: 0, unackedBytes: 600 * 1024,
  bytesToIgnore: 0, bytesIgnored: 0,
  triggerQa: false, qaWindowEndUs: 18, evPathRotations: 0, lastAction: 'INIT',
};
// 象限 2: ECN=1, RTT <= trtt -> 不降窗，仅切路径
const afterLb = stepNsccStateMachine(initNscc, { type: 'ACK', ecn: true, rttUs: 14, sizeBytes: 4096, nowUs: 5 });
// 象限 1: ECN=1, RTT > trtt -> 乘性降窗
const afterMd = stepNsccStateMachine(initNscc, { type: 'ACK', ecn: true, rttUs: 30, sizeBytes: 4096, nowUs: 5 });
// 16:1 Incast 触发裁剪 -> QuickAdapt 一步速降至实际 acked 吞吐 (约 1/16) 并忽略在途旧包
const incastBeforeQa = { ...initNscc, ackedInWindow: 36 * 1024, unackedBytes: 564 * 1024 };
const afterQa = stepNsccStateMachine(incastBeforeQa, { type: 'TRIM', ecn: true, rttUs: 32, sizeBytes: 4096, nowUs: 20 });
const afterQaIgnoredAck = stepNsccStateMachine(afterQa, { type: 'ACK', ecn: true, rttUs: 35, sizeBytes: 4096, nowUs: 22 });
```

这组算例把论文里的核心机制转化成了直观的工程标尺：

- **ECMP 碰撞的尾延迟税**：16 条满速流跑在 16 条 Spine 路径上时，流级 ECMP 几乎必然碰撞（精确冲突率 $$> 99.9998\%$$），最拥塞链路的平均负载高达理想均摊的 **`3.01×`**（`ecmpAvgTailSlowdown`），直接拖垮整次集合通信；而 UET 逐包喷洒把最忙链路负载压回 **`1.112×`**（`sprayAvgTailSlowdown`），释放约 2.7 倍有效尾带宽。
- **800G 时代的 PFC Headroom 税与丢包放大**：在 150 m 光纤、合计 $$3.1\,\mu\mathrm{s}$$ 反压延迟下，单端口最小 Headroom 从 100G 的 **`41.84 KiB`** 暴增至 400G 的 **`155.37 KiB`**、800G 的 **`306.73 KiB`**；而 400G、$$12\,\mu\mathrm{s}$$ 基准 RTT（1 BDP = 600 KB = `585.94 KiB`，约 147 个 4 KiB 报文）下，首包丢失时 Go-Back-N 的重传量是 UET SACK 选择性重传的 **`147×`**，无裁剪 RTO 耗时更是裁剪速报的 **`7×`**。
- **NSCC 的“先避障、再降窗、遇急骤降并防过调”**：`afterLb` 在低延迟 ECN 上精准保持 `cwnd` 不变且 `evPathRotations` 加一；`afterQa` 在 16:1 Incast 触发裁剪后 1 个 $$\mathrm{trtt}$$ 即把窗口从 600 KiB 精准压到实测可用容量 `40 KiB`，紧随其后的迟到拥塞 ACK（`afterQaIgnoredAck`）被 `QA_IGNORE_INFLIGHT` 拦截，杜绝了连续二次误杀。

## 五、InfiniBand、RoCEv2、Spectrum-X / MRC 与 Ultra Ethernet 选型对比与边界

到 2026 年下半年，大规模 AI Scale-Out 后端网络已经不再是“InfiniBand 还是经典 RoCEv2”的二元选择，而是形成了四条清晰的技术路线：

| 对比维度 | InfiniBand（NDR / XDR） | 经典 RoCEv2（PFC + DCQCN） | 厂商一体化 / RoCE 演进（如 NVIDIA Spectrum-X、OCP MRC） | Ultra Ethernet（UEC 1.0 / 1.0.3） |
| --- | --- | --- | --- | --- |
| **底层介质与生态** | 私有 IB 链路与交换机（单一主导厂商） | 标准以太网（多厂商交换机/光模块） | 标准以太网（Spectrum-X 需配套网卡+交换机；MRC 为 2026-05 OCP 开源 RoCE 写扩展） | 标准 IEEE 802.3 以太网（100G/200G lane，面向多厂商开放互操作） |
| **无损依赖与流控** | 链路级信用流控（硬件原生无损，但大扇入仍有反压扩散） | 强依赖二层 PFC + ECN/CNP（易发 HoL 与死锁风暴） | 端网协同消减 PFC 依赖（Adaptive Routing + 选择性重传） | **原生有损设计**，无需 PFC（可选 LLR / CBFC 仅作特定增益） |
| **多路径与保序** | 硬件自适应路由（AR）+ 端侧保序 | 静态流级 ECMP，严格保序（Go-Back-N） | 逐包喷洒 + 端侧乱序直写（MRC 聚焦 AI 训练写语义） | **UET RUD 逐包喷洒 + 乱序直写 HBM + 64-bit SACK** |
| **连接扩展性** | 静态 QP（大规模依赖 DC/SRQ 缓解） | 静态 QP $$O(P^2 N)$$ 缓存压力大 | 沿用/扩展 RoCE 连接模型 | **无连接寻址（JobID+PIDonFEP+RI）+ 0-RTT 动态 PDC** |
| **拥塞控制核心** | 信用流控 + 端侧 CC | DCQCN（ECN + CNP，调参极其敏感） | 厂商专用遥测 / 接收速率提示 | 标准化 **NSCC（ECN+RTT+Trimming）+ 可选 RCCC 信用** |
| **2026 年落地现实** | 最成熟，超低延迟，但成本高且有锁定 | 运维包袱重，万卡级调优门槛极高 | 已在数万卡集群规模验证（如 MRC 50k–75k 卡报告） | 首批合规 400G/800G 网卡已出货，跨厂商大规模混搭仍在推进验证 |

落到实际集群规划决策，有三条务实的工程边界需要牢记：

1. **“开放标准”不等于今天就能随意混插**：尽管 UEC 1.0.3 已经把报文格式、四子层接口与三档 Profile 写死在开放规范里，但要同时跑满 Packet Spraying + Packet Trimming + NSCC/RCCC，端侧智能网卡与交换机的特性协同仍需要经过完整的互操作认证。在 2026 年下半年采购落地时，仍应要求供应商提供针对目标 Profile（`AI Base` 或 `AI Full`）及交换机裁剪功能的实测联合验收报告。
2. **存量以太网集群的渐进升级价值**：UE 1.0 刻意把交换机强制门槛压低到“ECMP + 出口 ECN”，这让已经铺设大量商用以太网交换机的数据中心可以先通过更换 UET 网卡获得逐包喷洒、乱序直写与 NSCC（无裁剪退化模式）的绝大部分收益，再随下一代交换机换代逐步开启硬件 Packet Trimming 与 200G/lane 链路级 LLR。
3. **Scale-Out 与 Scale-Up 的边界清晰**：UE 1.0–1.0.3 的核心战场是跨机柜、10–150 m 光纤、大消息为主的 **Scale-Out 后端网络**；机内/机柜级超低延迟显存语义互连（Scale-Up）依然由 NVLink 及新兴开放 Scale-Up 规范主导，不应将 UEC 1.0 误解为直接替代机内高带宽 GPU 直连。

> **证据与适用边界说明**：本文引用的 UEC 架构规范、三档 Profile、UET 报文头字节开销、64 节点 Clos 冲突率（25% / 6.25%）及 1.0–1.0.3 版本演进均来自 UEC 官方规范与 Hoefler 等人 `arXiv:2508.08906v1`；NSCC 的四象限公式、QuickAdapt/FastIncrease 伪代码、19B/流状态开销、7-RTT RTO 对比与最高 50% FCT 改善归因于 SMaRTT 论文 `arXiv:2404.01630v4` 的仿真与 DPDK 评测。本文内嵌的 JavaScript 脚本仅在 CPU 上验证生日悖论冲突概率、随机流/包均衡统计、PFC Headroom 物理下界与 NSCC 状态机转移逻辑，不代表特定商用网卡或交换机的真实端到端吞吐实测。

## 参考资料

1. Ultra Ethernet Consortium. *Ultra Ethernet™ Specification v1.0*（2025-06-11，562 页）及 *v1.0.1 / v1.0.2 / v1.0.3 Release Notes*（2026-07-16）：[ultraethernet.org/specification-history](https://ultraethernet.org/specification-history/)。
2. Torsten Hoefler, Karen Schramm, Eric Spada, Keith Underwood, Cedell Alexander, Bob Alverson, Paul Bottorff, Adrian Caulfield, Mark Handley, Cathy Huang, Costin Raiciu, Abdul Kabbani, Eugene Opsasnick, Rong Pan, Adee Ran, Rip Sohan. *Ultra Ethernet's Design Principles and Architectural Innovations*. [arXiv:2508.08906v1](https://arxiv.org/abs/2508.08906)（2025-08-12）。
3. Tommaso Bonato, Abdul Kabbani, Ahmad Ghalayini, Anup Agarwal, Daniele De Sensi, Rong Pan, Costin Raiciu, Mark Handley, Mihai Brodschi, Timo Schneider, Nils Blach, Daniel Santos Ferreira Alves, Torsten Hoefler. *SMaRTT: Sender-based Marked Rapidly-adapting Trimmed & Timed Transport*. [arXiv:2404.01630v4](https://arxiv.org/abs/2404.01630)（2026-02-11）。
4. Open Compute Project（OCP）. *Multi-Path RDMA over Converged Ethernet (MRC) 1.0 Specification*（2026-05）。
