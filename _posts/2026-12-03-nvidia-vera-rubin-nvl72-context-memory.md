---
layout: post
title: "NVIDIA Vera Rubin NVL72 与 Inference Context Memory：上下文缓存进入硬件原生层"
subtitle: "从 HBM4、NVLink 6 到 BlueField-4 上下文存储池，解析机柜级推理架构如何重构 KV 数据面"
date: 2026-12-03
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: distributed-inference
series_order: 75
technology_year: 2026
tags: [分布式推理, KV Cache, GPU优化]
---

在软件层，分布式推理过去两年的主旋律是把 KV Cache 从单卡显存的“临时副产品”升级为跨机共享的一等数据资源：从 [Mooncake]({% post_url 2026-06-25-mooncake-kv-cache-centric-disaggregated-serving %}) 与 [NIXL]({% post_url 2026-07-28-nixl-kv-connector-disaggregated-transfer %}) 的以 KV 为中心的分离式传输，到 [NVIDIA Dynamo]({% post_url 2026-09-23-nvidia-dynamo-distributed-inference-runtime %}) 的全局块编排，再到 [LMCache 与 CacheBlend]({% post_url 2026-10-11-lmcache-cacheblend-non-prefix-kv-reuse %}) 的跨引擎持久化与非前缀复用。

然而，软件层无论怎样精巧调度，依然受限于传统数据中心的硬件边界：**一方面，从 Blackwell（GB300 NVL72）演进到 Rubin，单卡推理算力狂飙而 HBM 容量维持在 288 GB/GPU 左右，导致多轮 Agent 与百万 token 上下文的 KV 工作集迅速撑破显存；另一方面，传统存储层级在“纳秒级稀缺 HBM”与“毫秒级高冗余企业共享存储”之间存在巨大断层**——把短暂、可重算的 KV Cache 塞进为持久化交易记录设计的 x86 共享存储，不仅延迟拖垮解码，更浪费了大量本应用于产出 token 的机房电力。

2026 年 1 月（CES）至 11 月（GTC、架构深度披露、OCP 峰会与五维内存协同设计报告），NVIDIA 陆续揭晓了 **Vera Rubin NVL72** 机柜级推理平台与专为 KV Cache 打造的硬件原生存储层——**NVIDIA Inference Context Memory Storage Platform（正式产品形态为基于 BlueField-4 STX 的 NVIDIA CMX）**。如果说软件栈把 KV Cache 变成了逻辑上的“AI 原生内存”，Vera Rubin 则首次在芯片、机柜背板、DPU 与 Pod 级以太网存储机柜上，把上下文缓存直接写进了硬件体系结构。

本文沿着“**Vera Rubin NVL72 机柜级芯片协同与带宽层级 → HBM4 与 Vera CPU 相干内存池如何重塑 G1/G2 → BlueField-4 STX 与 CMX 如何填补 G3.5 上下文断层 → 可复现 CPU 容量与延迟账本 → 实测边界与部署约束**”的脉络，完整拆解这套硬件原生 KV 数据面。

## 一、Vera Rubin NVL72 机柜级协同：六/七芯合一的带宽层级

在传统的服务器视角里，GPU 算力、CPU 宿主机、东西向网卡与外部存储是割裂采购的部件；而 Vera Rubin 平台（2026 年 1 月 CES 首发六款新芯片，3 月 GTC 扩展至七款芯片与五类机柜组成的 Vera Rubin POD）以**极致协同设计（Extreme Co-Design）**把整座机柜乃至整个 Pod 当作单一加速器来规划电力、散热与数据面。

### 1. 机柜物理拓扑与核心硬件规格

一台标准 **NVIDIA Vera Rubin NVL72** 基于第三代开源 **NVIDIA MGX** 单宽 19 英寸液冷机柜（2026 年 10 月 OCP 峰会进一步向社区开放 MGX 1.2 规范，支持盲插液冷、5,000 A 液冷母排与 45°C 温水进液冷却，计算托盘全面无缆、无软管、无风扇，单托盘装配时间从约 2 小时压缩至 5 分钟）。整柜内部由 **18 个计算托盘（Compute Tray）** 与 **9 个 NVLink 6 交换托盘（Switch Tray）** 通过背部四组预集成铜缆背板（包含约 5,000 根铜缆）全互联：

- **单计算托盘**：集成 2 块主机主板（HPM），每块主板搭载 1 颗 **Vera Rubin Superchip**（1 颗 Vera CPU + 2 颗 Rubin GPU，经 NVLink-C2C 相干直连），整托盘共 4 颗 Rubin GPU、2 颗 Vera CPU、4 个双芯片 **ConnectX-9** 模组（共 8 颗 800 Gb/s ConnectX-9 SuperNIC ASIC）、1 张 **BlueField-4** DPU（B4240V，800 Gb/s 双 400G 端口）以及 4 块 E1.S 数据盘与 1 块引导盘。
- **单 NVLink 6 交换托盘**：集成 4 颗 **NVLink 6 Switch** 芯片（全柜共 36 颗交换芯片），支持热插拔与单托盘维护不停机重路由，并提供每托盘 `14.4 TFLOPS`（全柜 `130 TFLOPS`）的 FP8 **SHARP 网内集合规约算力**。

下表汇总了 NVIDIA 官方发布文档（2026 年 1 月、3 月、7 月架构博客及 2026 年秋量产规格表与 11 月技术报告）中 Vera Rubin NVL72 的关键硬件参数，并**明确标注了早期架构峰值目标与量产系统规格表的口径差异**：

| 硬件子系统 | 单芯片 / 单 Superchip 规格 | NVL72 整柜规格（72 GPU + 36 CPU） | 在推理 KV 数据面中的角色 |
| :--- | :--- | :--- | :--- |
| **Rubin GPU 计算引擎** | 336B 晶体管（双裸片 NV-HBI）、224 SM、896 Tensor Core；NVFP4 推理 **50 PFLOPS**（稀疏）、训练 **35 PFLOPS**（稠密）；FP8/FP6 **17.5 PFLOPS** | NVFP4 推理 **3,600 PFLOPS**；训练 **2,520 PFLOPS**；FP16/BF16 **288 PFLOPS** | 极高 Prefill/Decode 算力密度，使低速外部存储更易慢于重算 |
| **G1：HBM4 显存** | **288 GB**（12-Hi 堆叠，位宽翻倍）；带宽 **19.2 TB/s**（量产规格 / 11 月博客）或最高 **22 TB/s**（1/7 月架构文档） | **20.7 TB** HBM4；聚合带宽 **1,400 TB/s**（量产规格，按 `72×19.2=1,382.4` 标称）或 **1,584 TB/s**（架构峰值） | 纳秒级访问，承载活跃解码会话 KV 与低精度权重 |
| **Scale-Up：NVLink 6** | 双向 **3.0 TB/s**（量产规格）或 **3.6 TB/s**（1/7 月架构文档）；支持设备发起 **Counted Writes** 轻量同步 | **216 TB/s**（量产规格）或 **260 TB/s**（架构峰值）；72 卡全对全扁平域 | 支撑 [Wide-EP]({% post_url 2026-10-13-wide-expert-parallel-moe-serving %}) 摊薄单卡权重占用，把 HBM4 腾给 KV Cache |
| **G2：Vera CPU + LPDDR5X** | 88 颗定制 **Olympus** 核心（176 线程空间多线程 SMT）；最高 **1.5 TB LPDDR5X**（SOCAMM，带宽 **1.2 TB/s**） | 3,168 核心 / 6,336 线程；最高 **54 TB LPDDR5X**（与 HBM4 合计约 **75 TB** 快速相干内存） | 工具调用停顿期暂存温 KV；加速 Agent 沙箱与编排缩短等待窗口 |
| **CPU–GPU：NVLink-C2C** | 双向 **1.8 TB/s** / Superchip（单 GPU 均摊 900 GB/s 双向、450 GB/s 单向，约为 x16 PCIe Gen6 `256 GB/s` 的 **7×**） | 聚合 **65 TB/s**（`36 × 1.8 = 64.8 TB/s`） | 实现 HBM4 与 LPDDR5X 统一寻址，毫秒级回迁 G2 温 KV |
| **Scale-Out：ConnectX-9** | 每 GPU 配 2 颗 800 Gb/s SuperNIC = **1.6 Tb/s** 单向（`200 GB/s` 单向 / `400 GB/s` 双向），接 **102.4 Tb/s Spectrum-6** 光电共封交换机 | 72 卡东西向聚合双向 **28.8 TB/s**（另加 18 颗 BlueField-4 北南向 3.6 TB/s，全柜网络总双向带宽 **32.4 TB/s**） | 跨机柜 P/D 分离传输与 Pod 级 CMX 上下文池高速 RDMA 访问 |
| **Scale-In：BlueField-4 DPU** | 计算托盘内嵌 1 颗（64 核 Grace CPU + 128 GB LPDDR5X @ 250 GB/s + 800 Gb/s 网络 + 20M 4K IOPS NVMe 解耦 + ASTRA 信任域） | 18 颗 DPU / 柜，聚合南北向双向 **3.6 TB/s** | 卸载网络、存储协议、加解密与多租户 VPC 隔离，零占宿主机算力 |

> **工程口径说明**：细心的读者会发现，NVIDIA 2026 年 1 月与 7 月的架构发布博客对单卡 HBM4 与 NVLink 6 给出了“最高 22 TB/s”与“3.6 TB/s（整柜 260 TB/s）”的峰值规格，而 2026 年秋季更新的 Vera Rubin NVL72 官方量产产品表及 11 月技术博客中则以 **19.2 TB/s（整柜 1,400 TB/s）** 与 **3.0 TB/s（整柜 216 TB/s）** 作为交付基线。同时，整柜网络双向带宽 `32.4 TB/s` 恰好可由单卡 `1.6 Tb/s` 东西向 ConnectX-9（双向 `400 GB/s`）叠加每 4 卡托盘共享的 `800 Gb/s` BlueField-4（均摊单卡双向 `50 GB/s`）精确核算得出：$$72 \times (0.40 + 0.05) = 32.4\text{ TB/s}$$。下文算例会同时保留量产基线与架构峰值两种口径。

### 2. Rubin 微架构对长上下文与 MoE 推理的原生加速

除了带宽扩容，2026 年 7 月公开的 *Inside NVIDIA Rubin GPU Architecture* 还揭示了四项直接针对长上下文与 MoE 推理关键路径的微架构革新：

1. **第三代 Transformer Engine 与 [NVFP4]({% post_url 2026-11-08-nvfp4-mxfp4-format %}) 全链路压榨**：Rubin Tensor Core 单周期在规约维度 $$K$$ 上的处理吞吐较 Blackwell 翻倍（相同 GEMM 的 $$K$$ 循环次数减半），新增 3-bit 查表（LUT）权重内联解压缩；结合 **NVFP4**（4-bit E2M1 + 每 16 元素共享 1 字节 FP8 E4M3 微块缩放 + 全局 FP32 缩放，等效 `4.5 bit/元素`），权重显存较 FP16 缩小约 **3.5×**（较 FP8 约 **1.8×**），应用在 [NVFP4 KV Cache]({% post_url 2026-09-26-nvfp4-kv-cacheblackwell %}) 上可将单会话缓存体积砍掉近一半，相当于把 HBM4、LPDDR5X 与外部上下文池的**有效容量同步放大近 2×**。
2. **注意力长上下文硬件加速**：支持从 Tensor Memory 读取稠密 $$QK^\top$$ 中间分数并压缩为 **2:4 结构化稀疏**格式，使后续 Softmax 与 $$PV$$ 矩阵乘直接走稀疏 MMA；同时将特殊函数单元（SFU）的指数指令 `EX2` 吞吐提升至 Blackwell 的 **2×（FP32，32 Ops/Clk/SM）** 与 **4×（FP16/BF16，64 Ops/Clk/SM）**，避免 Softmax 拖慢高速 Tensor Core。
3. **MoE 内联 TMA 描述符更新（Inline TMA Descriptor Update）**：面对动辄上百专家的 MoE 模型，Blackwell 需为每个专家在内存中维护独立 TMA 描述符，而 Rubin 允许共享统一布局描述符并在指令执行期直接覆写基址指针与步长，大幅压低大专家并行（Wide-EP）下的元数据开销。
4. **Tile 级生产–消费重叠与 NVLink Counted Writes**：把 Blackwell 的粗粒度块触发推进到细粒度 Tile 级数据驱动触发，并用设备端计数写（Counted Writes）替代传统显式内存屏障与软件应答，显著降低 72 卡域内细粒度 All-to-All 与 KV 同步的尾延迟。

## 二、HBM4 与 Vera CPU 相干内存池：为何“算力涨 30× 而 HBM 容量原地踏步”

2026 年 11 月，NVIDIA 在 *Five Ways NVIDIA Co-Design Maximizes the Value of Every Byte in the AI Factory* 中抛出了一个直击行业痛点的数据：从 GB300 NVL72 到 Vera Rubin NVL72，单卡 HBM 容量依然停留在 **288 GB**，但通过五项软硬协同杠杆，Vera Rubin 在 SemiAnalysis AgentX 编码 Agent 基准（160 tok/s/user 交互速度下）实现了高达 **30× 的每兆瓦吞吐提升**。

为什么在 HBM 容量不变的前提下必须把 KV Cache 推向硬件分级？原因来自 Agentic AI 负载的独特节律：**一个编码或深研究 Agent 并非连续跑完所有 token，而是在“GPU 生成推理步骤”与“CPU 执行工具调用/沙箱测试/代码编译”之间反复交替。**

- 如果在工具调用等待的数秒到数十秒内，把该会话动辄数十 GB 的 KV Cache 死死留在 HBM4 里，宝贵的 G1 显存就会被“不产出任何 token 的休眠上下文”占满，直接压低在线并发度；
- 如果为了腾空间直接把休眠会话从 HBM4 淘汰丢弃，等工具返回时 GPU 就得重新执行一次昂贵的长上下文全量 Prefill——慢速 CPU 工具链因此让系统付出**双重显存税（先空占、后重算）**。

Vera Rubin 用 **G1（HBM4）+ G2（Vera CPU LPDDR5X）相干双层池** 精准拆解了这一僵局：

1. **压缩工具等待窗口**：Vera CPU 的 88 颗定制 Olympus 核心提供较传统 x86 最高 **1.8× 单线程性能**与 **40% 更低的满载尾延迟**，单核内存带宽高达 `14 GB/s`，空间多线程（Spatial Multithreading）通过物理分区而非时间片争抢消除多租户抖动，直接缩短工具调用滞留时间；
2. **用 1.8 TB/s NVLink-C2C 打造毫秒级 G2 停机坪**：每颗 Vera CPU 挂载最高 **1.5 TB LPDDR5X**（容量超过单颗 Rubin GPU HBM4 的 5×，整柜 54 TB），通过第二代 **NVLink-C2C（1.8 TB/s 双向，约为 x16 PCIe Gen6 的 7×）** 与 Rubin GPU 构成统一相干地址空间。Agent 一进入工具调用，Dynamo 的 KV Block Manager 立即把休眠 KV 卸载到 Vera LPDDR5X，让 HBM4 专注服务活跃解码；工具返回瞬间，几十 GB 的上下文经 NVLink-C2C 在数十毫秒内即可回迁至 HBM4 续跑，完全规避重复 Prefill。

## 三、Inference Context Memory（NVIDIA CMX）：把 G3.5 上下文池做进硬件原生层

G1（20.7 TB HBM4）保活跃解码，G2（54 TB Vera LPDDR5X）保单轮工具停顿——一台 NVL72 机柜的快速相干内存池总计约 **75 TB**。但在动辄数万并发多轮会话、多 Agent 共享工作记忆与百万 token 长程任务的 AI 工厂中，跨会话、跨分钟、跨机柜复用的历史 KV Cache 规模轻松突破**数百 TB 乃至 PB 级**。

### 1. 传统 G1–G4 存储层级的“结构性断层”

NVIDIA 在 2026 年 1 月 CES 与 3 月 GTC 发布的 CMX 架构白皮书中，首次将推理上下文存储正式划分为 **G1–G4** 四层，并指出了致命的中间断层：

- **G1（GPU HBM4）**：纳秒级访问、极高能效，但容量最稀缺昂贵（单柜 20.7 TB），只够装热解码态；
- **G2（Host LPDDR5X）**：微秒级相干访问（单柜 54 TB），适合单节点/单机柜内的短周期暂存；
- **G3（节点本地 NVMe SSD）**：绑定在单台计算托盘内部，容量无法跨节点弹性共享，一旦多轮请求被路由到其他节点或发生扩缩容即成孤岛；
- **G4（传统企业共享文件/对象存储）**：容量足够大，但它是为不可丢失的企业持久化记录设计的——运行在耗电的 x86 存储控制器上，背负沉重的 POSIX 元数据、多副本纠删与后台一致性校验，访问延迟落入毫秒级，且每瓦特能效极低。

而 **KV Cache 是一种完全不同的 AI 原生数据类（AI-Native Data Class）**：它具有鲜明的二元性——**对推理延迟和吞吐极度关键，但本质上是派生、短暂且可重算的（Ephemeral & Recomputable）**。拿面向永久账本的 G4 存储去伺候短暂可重算的 KV Cache，等于在每兆瓦机房电费里白烧大量存储与元数据税。

### 2. G3.5 硬件原生层：BlueField-4 STX + Spectrum-X + DOCA Memos + Dynamo

为此，NVIDIA 在 Vera Rubin POD 中引入了独立机柜形态的 **BlueField-4 STX 存储机柜**（采用带 Spectrum-X 以太网铜缆背板的 MGX ETL 机柜），在其上构建 **NVIDIA CMX（Inference Context Memory Storage Platform）**，正式定义出位于 G3 与 G4 之间的 **G3.5 Pod 级共享上下文内存层**：

```text
[G1: Rubin HBM4]   288 GB/GPU · 19.2–22 TB/s · 活跃解码热 KV
       ▲  NVLink-C2C (1.8 TB/s / Superchip, 相干统一寻址)
       ▼
[G2: Vera LPDDR5X] 1.5 TB/CPU · 54 TB/柜 · 工具调用停顿温 KV 暂存
       ▲  Spectrum-X Ethernet RDMA (ConnectX-9 1.6 Tb/s/GPU, 无损低抖动 RoCE)
       ▼  ── Dynamo KVCR + NIXL 异步预加载（Prestaging） + Grove 拓扑感知调度 ──
[G3.5: NVIDIA CMX] BlueField-4 STX 机柜 · Pod 级 PB 级共享闪存上下文池
                   Vera BlueField-4 STX 处理器 (Vera CPU + ConnectX-9, 1.6 Tb/s)
                   DOCA Memos KV 原生协议 + NVMe-oF / NVMe KV + 线速加密与 CRC
       ▲  仅冷归档 / 长期历史与日志
       ▼
[G4: 共享对象/文件存储] 持久化企业数据与非关键路径冷资产
```

这套 G3.5 硬件原生数据面的协同细节，体现在四个精确咬合的层次上（来源：2026 年 3 月 CMX 博客、7 月 BlueField 博客与 11 月内存协同博客）：

1. **存储处理硬件化（Vera BlueField-4 STX Storage Processor）**：注意区分计算托盘里的 **BlueField-4 DPU**（64 核 Grace CPU + 800 Gb/s，主责 Scale-In 隔离与安全）与 CMX 存储机柜里的 **Vera BlueField-4 STX 存储处理器**——后者融合了 **NVIDIA Vera CPU** 与 **ConnectX-9 SuperNIC**，单芯片提供高达 **1.6 Tb/s** 的 Spectrum-X 以太网带宽，硬件原生终结 **NVMe-oF**、对象/RDMA 协议与 **NVMe KV 扩展**，并由片上引擎线速完成加解密与 CRC 校验，彻底剥离 x86 宿主机拷贝与重型文件系统元数据税。
2. **可预测低抖动网络（Spectrum-X Ethernet + Spectrum-6）**：通过自适应路由、拥塞控制与无损 RoCE 把 Rubin 计算节点与 BlueField-4 STX 目标节点连进同一张 AI 专用以太网，保证 Pod 内跨机柜拉取共享 KV 时的确定性低尾延迟（配合 102.4 Tb/s Spectrum-6 光电共封交换机，链路光损从约 `22 dB` 压至 `4 dB`，网络能效提升约 5×）。
3. **KV 原生存储接口（NVIDIA DOCA Memos）**：将上下文缓存抽象为一等资源，直接暴露面向 KV 块的无状态放置、共享与 I/O 控制接口，使 DDN、VAST Data、WEKA、Pure Storage、Dell、HPE、IBM、Cloudian、Supermicro 等生态存储厂商能在同一开放架构下接入 G3.5 层。
4. **推理编排与预取闭环（Dynamo + NIXL + Grove）**：顶层由 **NVIDIA Grove** 执行 KV 局部性感知的跨机柜拓扑调度；**NVIDIA Dynamo** 结合 KV 感知路由、分离式 P/D 与 **KV Cache Runner（KVCR）**，通过 **NIXL** 异步传输库在解码到来前把命中上下文从 CMX（G3.5）提前**预加载（Prestaging）**到 G2 或 G1，把外部闪存读取延迟从关键路径上彻底摘除。

## 四、可复现 CPU 算例：机柜带宽账本、三级容量测算与 TTFT 恢复盈亏线

下面这段可在本地 CPU 上直接运行的 JavaScript 脚本，基于 NVIDIA 官方披露的 Vera Rubin NVL72 规格，定量验证三笔核心架构账：

1. **整柜规格守恒与带宽层级比（`auditVeraRubinRackSpecs`）**：从单芯参数推导整柜容量与聚合带宽，对比量产规格（`19.2 TB/s` HBM4 / `3.0 TB/s` NVLink 6）与架构峰值（`22.0 TB/s` / `3.6 TB/s`），核对 `32.4 TB/s` 全柜双向网络带宽及 Scale-Up vs Scale-Out 带宽落差；
2. **多精度 KV 体积与 G1 / G2 / G3.5 容量分层（`planKvTiering`）**：以 128 层 GQA（$$n_{\text{kv}} = 8, d_h = 128$$）、`128K` 上下文的万亿级 MoE 推理负载为例，对比 BF16 / FP8 / NVFP4 三种精度下 512 活跃会话、2,048 工具等待会话与 20,000 跨轮温会话对 G1 HBM4（可用 `18.0 TB`）、G2 Vera LPDDR5X（可用 `45.0 TB`）与 G3.5 CMX 的容量占用；
3. **跨层恢复延迟 vs 单卡重算与 TTFT 预算（`evaluateKvRestoreVsTtft`）**：单条长度为 $$L$$ 的会话在精度字节数 $$b$$ 下的缓存恢复耗时与全量因果 Prefill 重算耗时可分别写为：

$$
T_{\text{restore}} = \frac{2\,N_{\text{layers}}\,n_{\text{kv}}\,d_h\,b\,L}{\text{BW}_{\text{eff}}} + T_{\text{ctrl}}, \qquad
T_{\text{prefill}} = \frac{2\,A\,L + 2\,N_{\text{layers}}\,d_{\text{model}}\,L^2}{\text{FLOPS}_{\text{peak}} \cdot \text{MFU}}
$$

其中 $$A$$ 为 MoE 单 token 激活参数量，只有当 $$T_{\text{restore}} < T_{\text{prefill}}$$ 时从外部恢复缓存才优于重算，而同步满足交互预算还要求 $$T_{\text{restore}} \le T_{\text{TTFT}}$$。下文脚本将针对单条 `128K` NVFP4 会话（`19.33 GB`），定量对比 G2（NVLink-C2C）、G3.5 CMX（突发 RDMA vs 共享目标未预取）与 G4 传统共享存储在这两条物理边界上的表现。

<!-- example: vera-rubin-memory-hierarchy -->
```javascript
// 1. Vera Rubin NVL72 整柜硬件规格守恒与 Scale-Up / Scale-Out 带宽层级核算
function auditVeraRubinRackSpecs(specMode = 'production') {
  const gpusPerRack = 72;
  const cpusPerRack = 36;
  const hbm4PerGpuGB = 288;
  const lpddr5xPerCpuTB = 1.5;

  // 量产规格表 & 2026-11 博客：HBM4 19.2 TB/s，NVLink 6 双向 3.0 TB/s
  // 2026-01 / 07 架构峰值文档：HBM4 22.0 TB/s，NVLink 6 双向 3.6 TB/s
  const hbm4BwPerGpuTBps = specMode === 'peak' ? 22.0 : 19.2;
  const nvlink6BidirPerGpuTBps = specMode === 'peak' ? 3.6 : 3.0;
  const nvlinkC2cBidirPerSuperchipTBps = 1.8; // 1 Vera CPU + 2 Rubin GPUs 共享
  const cx9UniPerGpuTbps = 1.6; // 每 GPU 配 2 颗 800 Gb/s ConnectX-9
  const bf4UniPerTrayTbps = 0.8; // 每 4-GPU 托盘配 1 颗 800 Gb/s BlueField-4 DPU

  const rackHbm4TB = (gpusPerRack * hbm4PerGpuGB) / 1000;
  const rackLpddr5xTB = cpusPerRack * lpddr5xPerCpuTB;
  const rackFastMemoryTB = rackHbm4TB + rackLpddr5xTB;
  const rackHbm4BwTBps = gpusPerRack * hbm4BwPerGpuTBps;
  const rackNvlink6BwTBps = gpusPerRack * nvlink6BidirPerGpuTBps;
  const rackNvlinkC2cBwTBps = cpusPerRack * nvlinkC2cBidirPerSuperchipTBps;

  // 双向网络带宽 (GB/s) = 单向 Tb/s * 1000 / 8 * 2
  const cx9BidirPerGpuGBps = ((cx9UniPerGpuTbps * 1000) / 8) * 2;
  const bf4BidirPerGpuShareGBps = (((bf4UniPerTrayTbps / 4) * 1000) / 8) * 2;
  const totalNetBidirPerGpuTBps = (cx9BidirPerGpuGBps + bf4BidirPerGpuShareGBps) / 1000;
  const rackNetBidirTBps = gpusPerRack * totalNetBidirPerGpuTBps;

  return {
    specMode,
    rackHbm4TB: Number(rackHbm4TB.toFixed(3)),
    rackLpddr5xTB: Number(rackLpddr5xTB.toFixed(1)),
    rackFastMemoryTB: Number(rackFastMemoryTB.toFixed(3)),
    rackHbm4BwTBps: Number(rackHbm4BwTBps.toFixed(1)),
    rackNvlink6BwTBps: Number(rackNvlink6BwTBps.toFixed(1)),
    rackNvlinkC2cBwTBps: Number(rackNvlinkC2cBwTBps.toFixed(1)),
    cx9BidirPerGpuGBps,
    bf4BidirPerGpuShareGBps,
    totalNetBidirPerGpuTBps: Number(totalNetBidirPerGpuTBps.toFixed(2)),
    rackNetBidirTBps: Number(rackNetBidirTBps.toFixed(1)),
    ratios: {
      hbm4ToNvlink6: Number((hbm4BwPerGpuTBps / nvlink6BidirPerGpuTBps).toFixed(2)),
      nvlink6ToScaleOutCx9: Number(((nvlink6BidirPerGpuTBps * 1000) / cx9BidirPerGpuGBps).toFixed(2)),
      nvlinkC2cToPcieGen6: Number((1800 / 256).toFixed(2)),
    },
  };
}

// 2. KV Cache 体积与 G1 HBM4 / G2 Vera LPDDR5X / G3.5 CMX 容量分层核算
function planKvTiering({
  numLayers = 128,
  numKvHeads = 8,
  headDim = 128,
  contextLen = 131072, // 128K tokens
  activeSessions = 512,
  toolWaitSessions = 2048,
  warmPodSessions = 20000,
  usableG1Hbm4TB = 18.0, // 20.736 TB 扣除 Wide-EP 权重与运行时激活后可用 KV 容量
  usableG2Lpddr5xTB = 45.0, // 54.0 TB 扣除 OS 与主机缓冲后可用 KV 容量
} = {}) {
  const elemsPerTok = 2 * numLayers * numKvHeads * headDim;
  // NVFP4: 4-bit E2M1 + 每 16 元素共享 1 字节 FP8 E4M3 缩放因子 = 4.5 bit = 0.5625 B/elem
  const formats = [
    { name: 'BF16', bytesPerElem: 2.0 },
    { name: 'FP8', bytesPerElem: 1.0 },
    { name: 'NVFP4', bytesPerElem: 0.5625 },
  ].map(f => {
    const bytesPerTok = elemsPerTok * f.bytesPerElem;
    const sessionGB = (bytesPerTok * contextLen) / 1e9;
    const activeTB = (sessionGB * activeSessions) / 1000;
    const toolWaitTB = (sessionGB * toolWaitSessions) / 1000;
    const warmPodTB = (sessionGB * warmPodSessions) / 1000;
    return {
      format: f.name,
      kibPerTok: Number((bytesPerTok / 1024).toFixed(1)),
      sessionGB: Number(sessionGB.toFixed(2)),
      activeTB: Number(activeTB.toFixed(2)),
      toolWaitTB: Number(toolWaitTB.toFixed(2)),
      warmPodTB: Number(warmPodTB.toFixed(1)),
      activeFitsG1: activeTB <= usableG1Hbm4TB,
      toolWaitFitsG2: toolWaitTB <= usableG2Lpddr5xTB,
      needsG35Cmx: activeTB + toolWaitTB + warmPodTB > usableG1Hbm4TB + usableG2Lpddr5xTB,
    };
  });
  return { contextLen, formats };
}

// 3. 单条 128K NVFP4 会话跨层恢复延迟 vs 单卡 Rubin 全量 Prefill 与 TTFT SLO
function evaluateKvRestoreVsTtft({
  numLayers = 128,
  numKvHeads = 8,
  headDim = 128,
  bytesPerElem = 0.5625, // NVFP4
  contextLen = 131072,
  activeParamsB = 50, // 万亿参数 MoE 单 token 激活约 50B 参数
  hiddenDim = 8192,
  rubinDenseNvfp4Pflops = 35,
  prefillMfu = 0.45,
  ttftBudgetMs = 200,
  tiers = [
    { name: 'G2 Vera LPDDR5X (NVLink-C2C 360 GB/s eff)', effBwGBps: 360, ctrlLatencyMs: 0.05 },
    { name: 'G3.5 CMX Spectrum-X RDMA (burst 140 GB/s)', effBwGBps: 140, ctrlLatencyMs: 0.2 },
    { name: 'G3.5 CMX shared target (40 GB/s, no prestage)', effBwGBps: 40, ctrlLatencyMs: 0.5 },
    { name: 'G4 Traditional Shared Storage (4 GB/s, 12 ms meta)', effBwGBps: 4, ctrlLatencyMs: 12.0 },
  ],
} = {}) {
  const sessionGB = (2 * numLayers * numKvHeads * headDim * bytesPerElem * contextLen) / 1e9;
  // 全量因果 Prefill FLOPs = 线性层 2*A*L + 因果注意力 2*n_layers*d_model*L^2
  const linearFlops = 2 * activeParamsB * 1e9 * contextLen;
  const attnFlops = 2 * numLayers * hiddenDim * contextLen * contextLen;
  const achievedFlopsPerSec = rubinDenseNvfp4Pflops * 1e15 * prefillMfu;
  const fullPrefillMs = ((linearFlops + attnFlops) / achievedFlopsPerSec) * 1000;

  const bwBeatPrefillGBps = sessionGB / (fullPrefillMs / 1000);
  const bwMeetTtftGBps = sessionGB / (ttftBudgetMs / 1000);

  const tierLatency = tiers.map(t => {
    const restoreMs = (sessionGB / t.effBwGBps) * 1000 + t.ctrlLatencyMs;
    return {
      name: t.name,
      effBwGBps: t.effBwGBps,
      restoreMs: Number(restoreMs.toFixed(1)),
      speedupVsPrefill: Number((fullPrefillMs / restoreMs).toFixed(2)),
      meetsTtftSync: restoreMs <= ttftBudgetMs,
      beatsPrefill: restoreMs < fullPrefillMs,
    };
  });

  return {
    sessionGB: Number(sessionGB.toFixed(2)),
    fullPrefillMs: Number(fullPrefillMs.toFixed(1)),
    bwBeatPrefillGBps: Number(bwBeatPrefillGBps.toFixed(2)),
    bwMeetTtftGBps: Number(bwMeetTtftGBps.toFixed(1)),
    tierLatency,
  };
}

const rackProd = auditVeraRubinRackSpecs('production');
const rackPeak = auditVeraRubinRackSpecs('peak');
const kvTierPlan = planKvTiering();
const restoreEval = evaluateKvRestoreVsTtft();
```

把上面三段账本连起来看，Vera Rubin NVL72 + CMX 的设计动机一目了然：

1. **带宽阶梯决定数据放置边界**：在 `rackProd`（量产规格）中，单卡 HBM4 带宽（`19.2 TB/s`）是 NVLink 6 Scale-Up（`3.0 TB/s`）的 **`6.40×`**，而 NVLink 6 又是东西向 ConnectX-9 Scale-Out（双向 `400 GB/s`）的 **`7.50×`**（在 `rackPeak` 架构峰值口径下分别为 `6.11×` 与 `9.00×`）；与此同时，Superchip 级 NVLink-C2C（`1.8 TB/s`）达到 x16 PCIe Gen6（`256 GB/s`）的 **`7.03×`**。正是这条陡峭的物理带宽阶梯，决定了“活跃解码死守 G1、工具停顿停泊 G2、跨轮共享下沉 G3.5”的三级分工。
2. **NVFP4 + Wide-EP + 三级存储的乘数效应**：在 `kvTierPlan` 中，128 层 GQA 模型单条 `128K` 会话在 BF16 下高达 **`68.72 GB`**（512 活跃会话需 `35.18 TB`，连整柜 G1 HBM4 都塞不下）；切到 FP8 降至 `34.36 GB`，512 活跃会话（`17.59 TB`）勉强放进 G1，但 2,048 条工具等待会话（`70.37 TB`）仍会撑爆 54 TB 的 G2 Vera 内存；只有启用 **NVFP4（`144 KiB/token`，单会话 `19.33 GB`）**，才能同时把 512 活跃会话（`9.90 TB`）稳放进 G1、把 2,048 工具等待会话（`39.58 TB`）全数收入 G2——但即便如此，20,000 条跨轮温会话仍高达 **`386.5 TB`**（多柜 Pod 达 PB 级），只能交由 G3.5 CMX 承接。
3. **传统 G4 存储已经慢于 Rubin 重算，而 CMX 必须配合预取**：在 `restoreEval` 中，单颗 Rubin GPU（按 35 PFLOPS 稠密 NVFP4、45% MFU 估算）重算一条 `128K` 上下文需要 **`3,119.7 ms`**，恢复带宽至少需超过 **`6.20 GB/s`** 才比从头重算划算，且需达到 **`96.6 GB/s`** 才能同步卡进 `200 ms` TTFT SLO：
   - 经 **G2 Vera LPDDR5X（NVLink-C2C `360 GB/s` 有效单向带宽）** 回迁仅需 **`53.7 ms`**（较全量重算快 **`58.06×`**），远低于 `200 ms` 红线；
   - 经 **G3.5 CMX 突发 RDMA（`140 GB/s`）** 同步加载需 **`138.3 ms`**（**`22.57×`**），同样满足 `200 ms` 预算；
   - 但当多租户并发共享 CMX 目标、单卡分摊带宽降至 `40 GB/s` 时，同步读取需 **`483.7 ms`**，虽然仍比全量重算快 `6.45×`，却已击穿 `200 ms` 交互预算——这从数学上解释了为何 CMX 必须绑定 **Dynamo KVCR + NIXL 异步预加载（Prestaging）**，提前在工具返回或队列等待期把块搬进 G2/G1；
   - 至于 **G4 传统共享存储（`4 GB/s` 有效吞吐 + `12 ms` 元数据开销）**，加载耗时长达 **`4,843.8 ms`**（仅为重算速度的 **`0.64×`**），不仅帮不上忙，反而比直接丢弃缓存让 Rubin GPU 原地重算更慢！

## 五、官方披露收益、机房供电约束与工程边界

### 1. NVIDIA 官方披露性能基准（归因声明）

以下端到端平台与存储收益均归因于 NVIDIA 2026 年 1 月至 11 月官方发布与技术博客中的实测或厂商预测基准（请区分不同基线模型与对比对象）：

- **Vera Rubin NVL72 推理经济性（vs GB200 NVL72）**：在 Kimi-K2-Thinking（32K 输入 / 8K 输出）深度推理负载下，NVIDIA 报告 Vera Rubin NVL72 每百万 token 成本降至 **1/10**、每兆瓦吞吐提升高达 **10×**；MoE 大模型训练所需 GPU 数量降至 **1/4**（基于 10T MoE 在 100T token 上 1 个月固定工期测算）。
- **五维内存协同设计（vs GB300 NVL72）**：在 2026 年 11 月报告的 SemiAnalysis AgentX 编码 Agent 回放基准（160 tok/s/user 交互速度下），叠加 NVFP4、Wide-EP、Dynamo/NIXL、Vera G2 卸载与 CMX G3.5 五项杠杆后，Vera Rubin NVL72 实现了最高 **30× 的每兆瓦吞吐提升**（同样 288 GB/GPU 显存容量）。
- **CMX（G3.5）对比传统存储**：通过 BlueField-4 STX 卸载、Spectrum-X RDMA、DOCA Memos 与预加载机制，NVIDIA 报告 CMX 相比传统共享存储带来最高 **5× 的每秒 token 吞吐（TPS）** 与 **5× 的能效提升**。
- **电力平滑与温水液冷（Chip-to-Grid）**：Vera Rubin NVL72 将机柜级电容储能扩至前代 **6×（400 J/GPU）**，闭环 **Intelligent Power Smoothing** 可将 50 ms 峰值功率削平约 **20%**（峰值电流压降最高 **25%**）；结合 **45°C 温水液冷**（免去大量压缩机冷机功耗，同电力预算可多部署约 **10%** 机柜）与 **NVIDIA DSX MaxLPS** 动态功率编排，同一数据中心兆瓦额度内最多可多配置 **30%–40%** 的 GPU 算力。

### 2. 落地 Vera Rubin 与 CMX 前必须看清的四条工程边界

1. **厂商基准与交付基线校准**：前述 `10×` 成本降幅、`30×` AgentX 每兆瓦吞吐与 `5×` CMX 增益均为特定模型（如 Kimi-K2-Thinking、DeepSeek R1）与全栈优化软件（TensorRT-LLM + Dynamo + NIXL + NVFP4）下的厂商报告值；并且 2026 年秋季产品规格表已将 HBM4 与 NVLink 6 交付口径定格在 `19.2 TB/s` 与 `3.0 TB/s`（而非早期峰值 `22 TB/s` / `3.6 TB/s`），容量规划应以实际交付 SKU 与自身模型的有效带宽实测为准。
2. **机房物理与供电门槛**：Vera Rubin NVL72 与 BlueField-4 STX 属于高密度全液冷机柜（整柜重约 4,000 磅，OCP MGX 1.2 架构面向最高 250 kW 级机柜供电并演进至 800 VDC 配电），必须具备 45°C 液冷 CDU 回路与 Spectrum-X 200G-per-lane 级网络设施，无法直接塞进传统风冷机房。
3. **CMX 的“易失性契约”与业务边界**：CMX 之所以能拿到 5× 能效，前提是把 KV Cache 视作**可丢弃、可重算的临时态**（取消重型跨节点强持久复制与 POSIX 语义）。一旦业务试图把不可重建的对话原文、审计日志或用户状态塞进 G3.5 层，就会违背其容错假设；持久资产仍须留在 G4。
4. **验证范围声明**：上文硬件参数严格核对自 NVIDIA 2026 年 1–11 月官方文档与技术博客；本文第四节 JavaScript 算例仅在本地 CPU 上验证整柜规格守恒、多精度 KV 容量分层以及各层级理论带宽恢复耗时与 Prefill/TTFT 盈亏边界，不包含真实 Rubin 硅片、Spectrum-X 交换机或 BlueField-4 STX 硬件实测。

## 参考资料

1. Kyle Aubrey (NVIDIA Technical Blog). *Inside the NVIDIA Vera Rubin Platform: Six New Chips, One AI Supercomputer*. [developer.nvidia.com](https://developer.nvidia.com/blog/inside-the-nvidia-rubin-platform-six-new-chips-one-ai-supercomputer/)（2026-01-05，2026-03-16 更新）。
2. NVIDIA Newsroom. *NVIDIA BlueField-4 Powers New Class of AI-Native Storage Infrastructure for the Next Frontier of AI*. [nvidianews.nvidia.com](https://nvidianews.nvidia.com/news/nvidia-bluefield-4-powers-new-class-of-ai-native-storage-infrastructure-for-the-next-frontier-of-ai)（2026-01-05）。
3. Moshe Anschel, Einav Zilberstein, Oren Duer, Kirill Shoikhet, Ronil Prasad (NVIDIA Technical Blog). *Introducing NVIDIA BlueField-4-Powered CMX Context Memory Storage Platform for the Next Frontier of AI*. [developer.nvidia.com](https://developer.nvidia.com/blog/introducing-nvidia-bluefield-4-powered-inference-context-memory-storage-platform-for-the-next-frontier-of-ai/)（2026-03-16）。
4. Rohil Bhargava, Taylor Allison, Harry Petty (NVIDIA Technical Blog). *NVIDIA Vera Rubin POD: Seven Chips, Five Rack-Scale Systems, One AI Supercomputer*. [developer.nvidia.com](https://developer.nvidia.com/blog/nvidia-vera-rubin-pod-seven-chips-five-rack-scale-systems-one-ai-supercomputer/)（2026-03-16）。
5. NVIDIA Technical Blog. *Scaling Agentic AI Factories Through Extreme Co-Design with NVIDIA BlueField*. [developer.nvidia.com](https://developer.nvidia.com/blog/scaling-agentic-ai-factories-through-extreme-co-design-with-nvidia-bluefield/)（2026-07-16）。
6. Eduardo Alvarez, Vishal Mehta, Farshad Ghodsian (NVIDIA Technical Blog). *Inside NVIDIA Rubin GPU Architecture: Powering the Era of Agentic AI*. [developer.nvidia.com](https://developer.nvidia.com/blog/inside-nvidia-rubin-gpu-architecture-powering-the-era-of-agentic-ai/)（2026-07-21）。
7. NVIDIA Blog. *OCP Global Summit: Amid Ecosystem Adoption, NVIDIA Opens Vera Rubin Architecture to Help Scale AI Factories Worldwide*. [blogs.nvidia.com](https://blogs.nvidia.com/blog/ocp-global-summit-vera-rubin-scale-ai-factories/)（2026-10-12）。
8. Eduardo Alvarez, Jamie Li, Ronil Prasad (NVIDIA Technical Blog). *Five Ways NVIDIA Co-Design Maximizes the Value of Every Byte in the AI Factory*. [developer.nvidia.com](https://developer.nvidia.com/blog/five-ways-nvidia-co-design-maximizes-the-value-of-every-byte-in-the-ai-factory/)（2026-11-05）。
9. NVIDIA Product Specifications. *NVIDIA Vera Rubin NVL72*. [nvidia.com/en-us/data-center/vera-rubin-nvl72](https://www.nvidia.com/en-us/data-center/vera-rubin-nvl72/)。
