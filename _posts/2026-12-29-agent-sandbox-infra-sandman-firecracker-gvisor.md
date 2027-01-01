---
layout: post
title: "Agent 执行沙箱基础设施：Sandman、Firecracker MicroVM 与 gVisor 的万级并发权衡"
subtitle: "当 SWE-bench Agent RL 单月拉起数百万次代码环境，容器编排、隔离边界与防作弊评测为何成了新瓶颈"
date: 2026-12-29
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: model-serving-agents
series_order: 80
technology_year: 2026
tags: [Kubernetes, 工程实践, 分布式推理]
---

在 2025–2026 年的软件工程智能体（Coding Agent）强化学习热潮里，大家最初最关心的是 GPU 上的策略更新与长上下文 Rollout 吞吐（例如我们在 [RLHF/GRPO 系统数据流]({% post_url 2026-08-20-rlhf-grpo-system-dataflow %}) 和 [Workload-Aware Agentic RL Rollout]({% post_url 2026-11-11-workload-aware-agentic-rl-rollouts %}) 中讨论的推理与训练解耦）。但当单次 SWE-bench 训练活动动辄驱动数百张 B200 GPU、在两周内拉起 **313 万个**有状态代码沙箱、峰值并发突破 **11,858 个**环境时，真正把训练集群拖垮的往往不再是 GPU，而是跑在 CPU 节点上的**沙箱基础设施（Agent Sandbox Infrastructure）**。

一个意外不限速的评测作业，就能把共享 Kubernetes 集群里的准入 Webhook 打到反复 OOM 重启，连带击穿同集群其他训练任务的 6,000 多次环境创建；一条忘记清理的异步取消路径，能在压测中静默泄漏超过 **4,000 个僵尸 Pod**；一段只拦出网却漏做入站鉴权的网络规则，甚至能让集群里任意无关 Pod 远程改写评测容器内的文件、直接篡改 RL 奖励信号。

本文结合 2026 年下半年公开的四条一手工程脉络——Amazon 在共享 EKS 上支撑数百万次 SWE-bench RL 沙箱的 [Sandman](https://arxiv.org/abs/2610.39711)（`arXiv:2610.39711`，2026 年 10 月）、Kubernetes SIG Apps 开源标准 `agent-sandbox` 与 Google [GKE Agent Sandbox](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/agent-sandbox)（2026 年 5 月 GA，集成 gVisor 与 Pod Snapshots）、AWS [Firecracker](https://www.usenix.org/conference/nsdi20/presentation/agache) MicroVM 虚拟化底座，以及月之暗面（Moonshot AI）为 Kimi K3 / K3.1 构建的 Firecracker 状态弹性沙箱平台 [AgentENV](https://arxiv.org/abs/2612.35218)（`arXiv:2612.35218`，2026 年 12 月 21 日）——把万级并发 Agent 沙箱的负载特征、控制面瓶颈、隔离边界与防作弊评测体系彻底讲透。

## 一、为什么 Agentic RL 沙箱不是传统 Serverless：突发创建、长尾驻留与极端空转

传统 FaaS / Serverless 架构（如 AWS Lambda）的核心假设是**函数级无状态短调用**：工作流在执行前就已确定，单次调用的生命周期与物理资源占用高度重合。而 Agentic RL（尤其是 SWE-bench、Terminal-Bench 等编码与终端任务）构造的是**运行时动态演化的有状态轨迹（Runtime-Constructed Stateful Trajectories）**，彻底打破了这一假设：

1. **强状态粘性与高突发并发**：每条 Rollout 轨迹必须加载任务专属的操作系统与代码仓库镜像（SWE-Gym 镜像压缩体积常见 1.3–8.4 GB），并在数十轮工具调用间持续保留文件修改、工作目录、环境变量与后台进程，**中途不可替换**。当异步 GRPO 训练同时启动几十个 Rollout 槽位，或多个训练任务共享同一集群时，创建请求呈尖峰脉冲到达——在 Amazon Sandman 的生产记录中，单活动均值仅 **1.8–6.3 次/秒**，但两个训练任务同时起步时瞬时飙升至 **132 次/秒**；在 Moonshot AI 的 AgentENV 14 天生产遥测中，单台 192 核裸金属节点日均创建 **6,700 个**沙箱与 **8,100 次**中途快照（用于分支探索与断点恢复），1 秒级创建峰值达到均值的 **95 倍**（7.4 次/秒/节点）。
2. **极端的“等模型空转”与资源峰均倒挂**：沙箱存活时间长且重尾，但绝大多数时间都在等待远端 GPU 返回下一轮 LLM 决策。Sandman 抽样显示，Rollout 沙箱中位寿命为 **136–207 秒**（p99 达 **424–457 秒**），其中 **74%–91%** 的生命期花在等待模型推理上；198 个抽样 Pod 按 Pod-分钟加权，实际仅使用了申请 CPU 的 **10.5%** 与申请内存的 **1.9%**。AgentENV 对 53,151 个完成沙箱的统计更加触目惊心：容器内命令中位执行时长仅 **12 ms**，而两次命令之间的空闲间隔中位数高达 **3.8 s（308 倍）**，活跃执行仅占墙钟寿命的 **1.1%（中位数）** 与 **8.0%（总量）**；81.0% 的沙箱小时同时低于 5% CPU 与 20% 活跃内存，但 p90 的 CPU 峰均比高达 **53.3 倍**、活跃内存峰均比达 **4.4 倍**。
3. **托管代码解释器 API 的配额与形态天花板**：按均值给资源会在编译、跑单测时瞬间 OOM/饿死，按峰值固定预留又会造成严重内存闲置；同时，通用托管沙箱服务往往难以适配大规模 RL。Sandman §4.1 记录了团队早期试用 Amazon Bedrock AgentCore Code Interpreter 的真实碰壁：固定规格（2 vCPU、8 GB 内存、10 GB 磁盘）、不支持自定义 SWE 任务镜像、默认单账号上限仅 1,000 并发会话（低于 Campaign D 的 1,728 条并发轨迹）与 30 次/秒控制面调用——即便调高了启动和调用配额，当一批 Python/数学 Rollout 集中回收会话时，带重试的 `stop` 调用瞬间冲到 **117 次/秒**，直接把大批轨迹拖入超时。

> **核心张力**：Agent 沙箱在**时间轴上极度稀疏**（>80% 墙钟在等 LLM）、在**空间轴上极度异构**（每个任务一个数 GB 的专属镜像），却在**控制面上极度突发**（百倍脉冲创建与高频快照）。下面三条主流技术路线，本质上是在围绕这个“并发控制面—资源密度—隔离强度”三角做不同取舍。

## 二、共享 Kubernetes 上的万级并发编排：Sandman 如何驯服 API 风暴、IP 枯竭与清理黑洞

Amazon Sandman 的出发点极为务实：**既然训练作业本身已经在共享 EKS 集群上运行，且集群配有大量带本地 NVMe 的 CPU 节点（2026 年 10 月中旬为 378 台 96-vCPU 的 `c5d`/`m5d`/`m6id`/`m8id` 节点），能否不引入特权节点守护进程或新容器运行时，直接用普通 Kubernetes Pod 扛起万级并发与数百万次 SWE RL 沙箱？**

Sandman 的架构拆分为三个解耦组件：

- **`execd`（只读挂载的轻量 HTTP 守护进程）**：仅依赖 `bash` 与 Python 3，以只读卷挂载进**完全无需修改的原始任务镜像**。内部维护一个持久化 `bash` 进程以保留工作目录、环境变量和后台子进程，对外暴露命令执行、字节级文件读写、状态探测与重置接口。
- **Provider（库级控制器）**：将单次沙箱请求转为单个 `requests == limits`、不挂载 ServiceAccount Token、带 `ownerReference` 指向训练器 Pod 的标准 Pod；负责令牌桶限速、拓扑打散、网络护栏安装与生命周期兜底清理。
- **Pool（可选，每作业一个 Ray Actor）**：为同一作业下的所有 Agent Worker 统一共享创建限速预算与并发上限，按 `(image_digest, base_commit)` 维护可选预热池（默认关闭，按需创建）。

但把普通 Pod 推到万级突发并发时，Sandman 踩出了四个教科书级的 Kubernetes 分布式系统暗坑——哪怕计算节点 CPU/内存充裕，控制面和网络插件也会率先崩溃。

### 1. 令牌桶限速与准入 Webhook 级联雪崩

2026 年 10 月 14 日，一次未限速的 4,096 并发轨迹评测把集群里的策略准入 Webhook 直接打崩：该 Webhook 仅部署了 1 个副本、内存上限 384 MiB（9 月初以来已累计重启 115 次），突发创建洪峰导致该评测 **6,144 条轨迹中 84.9% 失败**，并连带击毁了同集群其他作业的 **6,126 次** Pod 创建。

Sandman 的解法是**将创建速率显式纳入令牌桶（Token Bucket）预算**，对 HTTP 429 与 Webhook 超时采用带抖动（Jitter）的指数退避重试（最多 30 次），并用单个 Watch 监听就绪事件、将 12 线程的 K8s API 线程池与 `execd` 数据面线程池完全隔离，防止慢创建阻塞正在跑工具调用的活跃沙箱。

### 2. 绕开 Kubernetes Service：从 2.3 秒直降到 50 毫秒

早期版本为每个 Agent 槽位配了一个固定名称的 Kubernetes Service。这一做法带来了双重灾难：一方面，Pod 创建完成后还需等待 kube-proxy / CNI 路由编程收敛，导致预热 Pod 从申请到首条命令成功的中位延迟高达 **2.3 秒**；另一方面，Kubernetes 默认会向命名空间内每个新容器注入所有 ClusterIP Service 的环境变量，生产集群里竟给每个新沙箱塞进了约 **23,400 个环境变量**！

改为**直接通过 Pod IP 通信**并关闭 `enableServiceLinks` 后，不仅省掉了一半的 API 对象创建，预热沙箱到首条命令的中位延迟也骤降至 **0.05 秒**（46 倍提速）。

### 3. 软拓扑打散（Soft Topology Spread）化解 VPC CNI 地址风暴

按每沙箱 `2 vCPU / 8 GiB` 计算，一台 `c5d` 节点按内存可放 21 个沙箱、按 CPU 可放 46 个，但**单节点突发承载力往往卡死在 IP 地址池**。AWS VPC CNI 在每个节点上仅预热少量空闲 IP（早期为 2 个，调优后 CPU 节点保留 8 个），一旦默认调度器（或镜像亲和策略）把一波突发 Pod 集中塞进少数节点，就会瞬间打穿节点空闲 IP 池，触发漫长的 ENI 慢路径分配重试。

在 375 节点、10 creates/s 的 1,000 Pod 对照实验中，默认调度把单节点塞到最高 65 个 Pod，引发 **254 次首次 IP 分配失败**，Create-to-Ready p99 飙升至 **57 秒**；开启 `maxSkew: 2` 的软拓扑打散后，单节点最多落 3 个 Pod，**首次 IP 分配失败归零（0/1,000）**，p99 骤降至 **8 秒**。值得注意的是，Sandman 刻意**放弃了镜像亲和调度**：不仅因为它会加剧单节点地址拥堵，更因为 kube-scheduler 默认每个节点仅上报体积最大的前 50 个镜像，对拥有数十上百个 SWE 镜像的节点几乎失效。

### 4. 万级突发基准实测与“取消不等于回收”的三大泄漏窗口

在 16 客户端并发提交 10,000 个缓存镜像沙箱（`0.25 vCPU / 1 GiB`）的同集群基准对比（Sandman v2 §5.3 Table 4，40 台 96-vCPU 专用节点）中，Sandman 与三个开源系统拉开了显著差距：

| 系统与配置（10,000 突发请求 / 缓存镜像） | 交付成功数 | 50% / 100% 交付耗时 | 客户端退出残留 Pod | SWE 镜像空操作中位延迟（30,720 次 `true`） | 300 次随机取消残留数 |
| --- | --- | --- | --- | --- | --- |
| **Sandman（默认，含入站护栏）** | **10,000 / 10,000** | **116 s / 308 s** | **0** | **2.0 ms** | **0** |
| **SIG Apps `agent-sandbox`（默认）** | 1,124 / 10,000 | —（API 限流与 SDK 报错） | 2,570 | — | — |
| **SIG Apps `agent-sandbox`（加限速+重试+打散）** | 10,000 / 10,000 | 198 s / 547 s（比 Sandman 慢 78%） | 0 | 14.3 ms | 0 |
| **OpenSandbox（加限速）** | 5,552 / 10,000 | —（生命周期服务重启 2 次） | 2,502 | 203.5 ms | 191 / 215 取消项 |
| **CubeSandbox（MicroVM，含首命令重试）** | 8,860 / 10,000 | 中位 33 s（仅计成功项，嵌套虚拟化） | 61 | —（串行快照恢复 0.08 s） | 同步客户端取消后仍继续创建 |

为什么默认客户端会在高压和超时取消下大面积漏 Pod？Sandman §4.4 总结了三个经典的“孤儿 Pod”窗口：

1. **调用方在创建中途取消或超时**：API Server 已落盘 Pod，但调用方协程被取消后连带跳过了清理逻辑，重试又创建了新 Pod——早期压测中这一路径导致集群峰值多出 **4,181 个超额活跃 Pod**，最终靠停机 GC 才清掉 5,904 个泄漏对象。
2. **API Server 落盘后返回错误或连接断开**：网络超时/5xx **并不证明 Pod 未创建**。Sandman 为每次创建写入唯一 `nonce`，收到歧义错误后按名反查，仅当 `nonce` 匹配时精确删除。
3. **删除请求失败或响应丢失**：发出了 `DELETE` 不等于删除已完成。Provider 必须持续重试直至确认消失，并由指向训练器 Pod 的 Kubernetes `ownerReference` 作为进程崩溃时的最终垃圾回收防线。

### 5. 预热池与利特尔法则（Little's Law）：快 50 倍的代价为何要按“每有效步骤成本”算

在 1.3–8.4 GB 的 SWE-Gym 镜像上，节点本地缓存命中时中位创建仅 **4.1 秒**（p90 5.1 秒），一旦需要冷拉镜像就暴涨到 **17.4 秒**（p90 74.3 秒）。既然单次运行内约 80% 的同镜像请求间隔不超过 10 秒，为什么 Sandman 默认依然**按需创建**而非全面开启预热池？

Sandman §5.4 的三组 16-GPU 对照实验给出了冷静的财务与排队账本：

- **预热池确实大幅压低了单次获取延迟**：评测沙箱（Grading Pod）命中率达 **93%–96%**，中位获取耗时从 **6.2 秒降至 0.12 秒（50 倍加速）**。
- **但预热 Pod 按全额 `requests` 空转占位**：在 2,100 秒空闲超时下（长于单轮遍历 88 个任务镜像的 ~27 分钟周期），总预留沙箱 vCPU-小时暴涨至按需模式的 **2.46 倍**！即便在轨迹回放中把空闲超时压到 300 秒，仍能保住 94.5%–97.7% 命中率并将闲置开销砍半，但稳态训练步间隔改善在三组对照中仍落在 `[-38.4, +21.0] s` 的 95% 置信区间内（统计不显著）。
- **关键路径归因与利特尔法则**：在异步 GRPO 训练中，Learner 有 **65%–78%** 的步时在等数据，但每条轨迹的启动被其余并发槽位掩盖——追踪 3,734 个训练步的关键路径（结束等待的那条最慢轨迹）发现，Rollout 沙箱获取仅占步时 **≤ 0.9%**，真正落到关键路径上的是尾轨迹的评测沙箱获取（按需 **4.5%–6.8%**，预热 **1%–2%**）与单测执行（单套件 **8%–11%**，双套件 **38%**）。设固定在途并发槽位为 $$C$$、单条轨迹平均占用时长为 $$W_{\mathrm{traj}}$$、每步消耗 $$G$$ 条轨迹，由利特尔法则（Little's Law）可得稳态吞吐 $$\lambda = C / W_{\mathrm{traj}}$$ 与平均步长：

$$
T_{\mathrm{step}} = \frac{G}{\lambda} = \frac{G}{C}\, W_{\mathrm{traj}}
$$

在生成受限（Generation-Bound）区间内，该公式与 Sandman 实测平均步长的误差在 **3% 以内**。反之，如果把预热复用池配得过紧（如 Sandman 预注册对照中的 32-Pod 上限、0.3 creates/s 补充速率），反而会导致 **50.9%** 的评测请求排队等待（中位排队 **38.6 秒**），把评测获取占比从按需的 4.5% 反向推高到 **13.3%**！

下面这段可在 CPU 上直接运行的 JavaScript 算例，定量复现了两套核心模型：前半部分模拟 1,000 Pod 突发创建在“无节流默认装箱”与“令牌桶限速 + 软拓扑打散”下的 Webhook 429 重试风暴、VPC CNI 地址枯竭与 p99 延迟分化；后半部分用利特尔法则与 88 镜像预热池模型，定量对比按需创建、2,100 s 长超时预热池、300 s 紧超时预热池与低上限阻塞池在延迟与预留 vCPU-小时上的真实权衡。

<!-- example: sandbox-burst-pacing-and-warmpool -->
```javascript
// 1. 突发创建排队、API 令牌桶限速与 VPC CNI 软拓扑打散模型
function simulateBurstCreation({
  totalRequests = 1000,
  numNodes = 50,
  warmIpsPerNode = 8,
  webhookCapRps = 60, // 共享准入 Webhook 稳定上限 (creates/s)
  pacedRps = null,    // null 表示无节流全量突发
  spreadPods = false, // true 表示软拓扑打散，false 表示默认热点装箱
  baseReadySec = 4.0,
  ipSlowPathPenaltySec = 45.0,
}) {
  const submitTimes = new Array(totalRequests).fill(0);
  const admitTimes = new Array(totalRequests).fill(0);
  let api429Retries = 0;

  if (pacedRps === null) {
    // 无节流突发：全部请求同时打向 Webhook，超额流量触发 429 与退避重放，有效吞吐因过载降级至 55%
    const degradedRps = webhookCapRps * 0.55;
    for (let i = 0; i < totalRequests; i += 1) {
      if (i >= webhookCapRps) {
        // 超过首秒容量的请求至少经历 1~3 轮 429 退避重试
        api429Retries += 1 + Math.floor((i - webhookCapRps) / (webhookCapRps * 4));
      }
      admitTimes[i] = i / degradedRps;
    }
  } else {
    // 令牌桶限速在 Webhook 安全水位以下，实现零 429 稳定准入
    const effectiveRps = Math.min(pacedRps, webhookCapRps);
    for (let i = 0; i < totalRequests; i += 1) {
      admitTimes[i] = i / effectiveRps;
    }
  }

  // 模拟节点放置与 VPC CNI 预热 IP 池耗尽（单窗口 10s 内同节点超额创建触发 ENI 慢路径重试）
  const nodeWindowCounts = new Map();
  let ipAssignFailures = 0;
  const createToReady = [];
  const submitToReady = [];

  for (let i = 0; i < totalRequests; i += 1) {
    const windowId = Math.floor(admitTimes[i] / 10);
    // 默认装箱偏向热点前 15 台节点（例如镜像局部性或 BinPack）；软打散轮询全部 50 节点
    const nodeId = spreadPods ? (i % numNodes) : (i % 15);
    const key = `${nodeId}:${windowId}`;
    const countOnNode = (nodeWindowCounts.get(key) ?? 0) + 1;
    nodeWindowCounts.set(key, countOnNode);

    let readyDuration = baseReadySec + (i % 5) * 0.5;
    if (countOnNode > warmIpsPerNode) {
      ipAssignFailures += 1;
      readyDuration += ipSlowPathPenaltySec + ((countOnNode - warmIpsPerNode) * 1.2);
    }
    createToReady.push(readyDuration);
    submitToReady.push(admitTimes[i] - submitTimes[i] + readyDuration);
  }

  const percentile = (arr, p) => {
    const sorted = [...arr].sort((a, b) => a - b);
    const idx = Math.min(sorted.length - 1, Math.floor((sorted.length - 1) * p));
    return Number(sorted[idx].toFixed(2));
  };

  return {
    api429Retries,
    ipAssignFailures,
    p50CreateToReadySec: percentile(createToReady, 0.5),
    p99CreateToReadySec: percentile(createToReady, 0.99),
    p50SubmitToReadySec: percentile(submitToReady, 0.5),
    fullDeliverySec: percentile(submitToReady, 1.0),
  };
}

// 2. 异步 GRPO 利特尔法则与突发（双峰）多镜像预热池容量/成本权衡模型
function evaluateWarmPoolTradeoff({
  inFlightSlots = 128,
  groupBatchSize = 32,
  rolloutCoreSec = 172.0,     // 推理等待 + 工具调用 + 单测核心时间
  onDemandGradeAcqSec = 6.2,  // Sandman §5.4 实测按需中位评测获取时间
  warmHitAcqSec = 0.12,       // Sandman §5.4 实测预热池中位获取时间
  gradeActiveSec = 25.0,      // 单次评测容器活跃时长
  burstRepeatShare = 0.85,    // 双峰到达：85% 为同波次短间隔复访（对应 Sandman 图 1d 约 80% <10s）
  intraBurstGapSec = 8.0,     // 同波次复访平均间隔
  interEpochGapSec = 1620.0,  // 跨轮次沉默间隔（对应 88 镜像约 27 分钟一轮）
  idleTimeoutSec = 0,         // 0 表示纯按需；>0 表示开启预热池并设空闲超时
  poolCapPods = Infinity,
  replenishRps = Infinity,
  sandboxVcpu = 2,
}) {
  // 基准按需吞吐与平均步长（利特尔法则）
  const baseTrajSec = rolloutCoreSec + onDemandGradeAcqSec;
  const lambdaPerSec = inFlightSlots / baseTrajSec; // 稳态每秒完成轨迹数（也即每秒评测请求率）

  // 双峰指数混合下，两次同镜像请求间隔 <= idleTimeoutSec 的热命中率与期望闲置占位时长：
  // E[min(Exp(1/m), T)] = m * (1 - exp(-T / m))
  const hitIntra = idleTimeoutSec > 0 ? 1 - Math.exp(-idleTimeoutSec / intraBurstGapSec) : 0;
  const hitInter = idleTimeoutSec > 0 ? 1 - Math.exp(-idleTimeoutSec / interEpochGapSec) : 0;
  const warmHitRate = burstRepeatShare * hitIntra + (1 - burstRepeatShare) * hitInter;

  let avgAcqSec = onDemandGradeAcqSec;
  let queuedShare = 0;
  let idlePodSecPerGrade = 0;
  let vcpuHoursRatio = 1.0;

  if (idleTimeoutSec > 0) {
    if (replenishRps < lambdaPerSec) {
      // 补货速率低于到达率且池上限过紧：形成严重排队积压（复现 Sandman 32-pod / 0.3 creates/s 陷阱）
      queuedShare = Math.min(0.95, 1 - replenishRps / lambdaPerSec);
      const meanQueueWaitSec = (poolCapPods / replenishRps) * 0.36;
      avgAcqSec = (1 - queuedShare) * warmHitAcqSec + queuedShare * (meanQueueWaitSec + onDemandGradeAcqSec);
    } else {
      avgAcqSec = warmHitRate * warmHitAcqSec + (1 - warmHitRate) * onDemandGradeAcqSec;
    }

    idlePodSecPerGrade = burstRepeatShare * intraBurstGapSec * hitIntra
      + (1 - burstRepeatShare) * interEpochGapSec * hitInter;
    // 每次预热池交出 1 个 Pod 都会补建替换 Pod，总预留时间 = 活跃 + 创建 + 闲置等待
    const activeBaselineSec = gradeActiveSec + onDemandGradeAcqSec;
    vcpuHoursRatio = (activeBaselineSec + idlePodSecPerGrade) / activeBaselineSec;
  }

  const newTrajSec = rolloutCoreSec + avgAcqSec;
  const stepIntervalSec = (groupBatchSize / inFlightSlots) * newTrajSec;
  const reservedVcpuPerHour = lambdaPerSec * 3600 * ((gradeActiveSec + onDemandGradeAcqSec) / 3600)
    * sandboxVcpu * vcpuHoursRatio;

  return {
    warmHitPct: Number((warmHitRate * 100).toFixed(1)),
    avgGradeAcqSec: Number(avgAcqSec.toFixed(2)),
    queuedPct: Number((queuedShare * 100).toFixed(1)),
    idlePodSecPerGrade: Number(idlePodSecPerGrade.toFixed(1)),
    stepIntervalSec: Number(stepIntervalSec.toFixed(2)),
    vcpuHoursRatio: Number(vcpuHoursRatio.toFixed(2)),
    reservedVcpuPerHour: Number(reservedVcpuPerHour.toFixed(1)),
  };
}

const burstUnpaced = simulateBurstCreation({ pacedRps: null, spreadPods: false });
const burstPacedSpread = simulateBurstCreation({ pacedRps: 40, spreadPods: true });

const poolOnDemand = evaluateWarmPoolTradeoff({ idleTimeoutSec: 0 });
const poolLongIdle = evaluateWarmPoolTradeoff({ idleTimeoutSec: 2100 });
const poolTunedIdle = evaluateWarmPoolTradeoff({ idleTimeoutSec: 300 });
const poolCappedStarved = evaluateWarmPoolTradeoff({
  idleTimeoutSec: 300,
  poolCapPods: 32,
  replenishRps: 0.3,
});
```

跑完这组模型，工程直觉瞬间被数字化：

- **突发编排对比**：面对 1,000 Pod 突发，无节流默认装箱不仅触发了 **2,320 次 HTTP 429 重试**，还因为单节点 10 秒窗内挤入过多 Pod 导致 **630 次 VPC CNI 首次 IP 分配失败**，Create-to-Ready p99 恶化到 **67.3 秒**；而将速率限制在 40 creates/s 并启用软拓扑打散后，**429 重试和 IP 失败双双归零**，Create-to-Ready p99 压到 **6.0 秒**，全量交付从 `97.77 s` 缩短至 `30.98 s`！
- **双峰突发预热池账本对比**：在 128 槽位、85% 同波次短间隔复访 + 15% 跨轮次长沉默的异步 GRPO 场景下，开启 `2,100 s` 空闲超时预热池虽然把评测获取从 `6.2 s` 砍到 `0.37 s`（命中率 `95.9%`），但步长只从 `44.55 s` 缩短到 `43.09 s`（`-3.3%`），预留沙箱 vCPU-小时却飙升到按需的 **`6.88×`**（单次评测背后摊销 `183.3 s` 空转）；把空闲超时收紧到 `300 s` 后，命中率依然维持 **`87.5%`**（获取 `0.88 s`），单次空转时长骤降至 **`47.9 s`**（缩减 `73.9%`），预留倍率大幅回落至 **`2.53×`**；而如果错误地给池子加上 `32 Pod / 0.3 creates/s` 的死板上限，因为补充速度低于 `0.72/s` 的稳态请求率，`58.2%` 的评测被迫排队，平均获取时间反而暴涨到 **`26.02 s`**（步长恶化至 `49.51 s`），比纯按需更慢！

## 三、隔离边界与状态弹性三角：`runc`、gVisor（GKE Agent Sandbox）与 Firecracker MicroVM（AgentENV）

解决了“如何快速拉起一万个环境”，下一个绕不开的问题就是**隔离边界（Isolation Boundary）与空转内存成本**。2026 年底的生产实践明确分化为三条技术栈：

| 架构维度 | 共享内核 `runc` + 网络/令牌护栏（Amazon Sandman） | 用户态内核 `gVisor` + K8s CRD（SIG Apps `agent-sandbox` / GKE） | 硬件虚拟化 MicroVM + 状态弹性（Firecracker / AgentENV） |
| --- | --- | --- | --- |
| **隔离边界** | 共享宿主机 Linux 内核；容器内 root、无 seccomp（仅限内部可信模型 RL） | `runsc` Sentry 在用户态拦截系统调用，不直接暴露宿主机内核 | KVM 硬件虚拟化 + 独立 Guest 内核（Firecracker VMM 仅 ~5 MiB 额外内存） |
| **底层硬件要求** | 任意普通云 VM / EKS CPU 节点（无需裸金属或嵌套虚拟化） | 任意普通云 VM（GKE Autopilot / Standard 均原生支持） | 需裸金属节点或云厂商嵌套虚拟化实例 |
| **快照与休眠恢复** | 不支持内存级暂停，依赖按需创建或预热池（`requests == limits`） | GKE Pod Snapshots（`podsnapshot.gke.io`，1.35.3+）冻结 gVisor 内存与文件系统；支持黄金快照预热池 | 统一增量分层磁盘/内存（OverlayBD + `ublk`/`io_uring`）+ `process_vm_readv` 零中断快照与毫秒/亚秒恢复 |
| **典型启动与密度指标** | 缓存创建中位 2.0–4.1 s，空操作 2.0 ms；无内存超卖（1.0×） | GKE 宣称预热分配可达 300/s（90% 在 200 ms 内）；搭配 Agent Substrate 绕开 K8s 控制面可进一步提密 | 亚秒级冷启/恢复（0.59–1.90 s），生产环境内存超卖 **>6×**（均值 6.76×、峰值 7.13×） |
| **核心短板与适用场景** | **不防恶意多租户**；但零虚拟化损耗，沙箱仅占 B200 GPU 成本 1.7%–4.0% | 系统调用密集型构建有用户态拦截开销；部分 `iptables`/数据包过滤受限；Pod Snapshot 仅限 gVisor（不支持 microVM） | 工程栈重（AgentENV 约 133K 行 Rust/Go + 1.7K 行 Firecracker 补丁）；适合裸金属多租户或高频分支快照 RL |

### 1. Kubernetes SIG Apps `agent-sandbox` 与 GKE Agent Sandbox（gVisor 路线）

针对“Kubernetes 原生是为无状态微服务设计的，直接拿 Deployment/Job 跑有状态 Agent 太别扭”的痛点，Kubernetes SIG Apps 在 2025 年 11 月 KubeCon NA 正式推出 `kubernetes-sigs/agent-sandbox`，Google Cloud 于 2026 年 5 月 20 日宣布 **GKE Agent Sandbox** 正式 GA，并在 11 月 5 日将高密度演化形态 **Agent Substrate** 与 **gVisor** 一并捐赠至 CNCF Sandbox。

这套云原生标准的核心抽象非常优雅：

- **声明式 CRD 契约**：`Sandbox` 表达单个带稳定网络标识与持久化存储的有状态 Pod（通过 `spec.operatingMode: Running | Suspended` 控制启停）；`SandboxTemplate` 固化 Pod 规格、默认拒绝（Default-Deny）`NetworkPolicy` 与 `runtimeClassName`（支持 `gvisor` 或自运维 `kata-qemu`）；`SandboxWarmPool` 与 `SandboxClaim` 将“预热缓冲”与“按需认领”彻底解耦；`Sandbox Router` 提供统一访问隧道。
- **GKE Pod Snapshots（`podsnapshot.gke.io`）**：允许通过 Python SDK 调用 `sandbox.suspend(snapshot_before_suspend=True)`，将 gVisor 容器的**内存状态与文件系统变更**整体冻结到 Cloud Storage 并释放 Pod 算力，后续 `resume()` 直接从快照恢复现场；配合模板级快照策略，甚至可以把一个预装好依赖的“黄金快照”直接注入整个 `SandboxWarmPool`。但需注意文档明确标注的边界：GKE Pod Snapshots **仅支持 gVisor**（不支持 microVM 与 E2 机型），且在 GKE 上 GPU/TPU 也仅兼容 gVisor 运行时。
- **为什么又多出一个 Agent Substrate**：当需要在一小批节点上同时承载数万个长期休眠的交互式 Agent 时，给每个 Agent 维护一个标准 Kubernetes Pod 对象会让 API Server 和 etcd 控制面成为瓶颈——Agent Substrate 选择在少量常驻热 Worker Pod 之上用 Actor 模型复用 gVisor/Cloud Hypervisor，把休眠快照与唤醒从 K8s 控制面主路径上剥离出去。

### 2. Firecracker MicroVM 与状态弹性（Moonshot AI AgentENV 路线）

如果说 Sandman 证明了“共享内核在内部单租户集群上够便宜、够快”，那么 Moonshot AI 为 Kimi K3 / K3.1 训练构建的 **AgentENV**（`arXiv:2612.35218`，2026 年 12 月 21 日）则回答了一个更硬核的问题：**在坚持 Firecracker 硬件虚拟化隔离的前提下，如何打破 MicroVM 内存不能超卖、快照传输慢、吞吐远逊 Docker 的魔咒？**

AgentENV 的核心理念叫**状态弹性（State Elasticity）**——把“逻辑环境状态”与“物理计算/内存资源”彻底解耦，建立在生产遥测发现的两条物理规律之上：

- **增量演化极其稀疏**：连续两次快照之间，**99.58%** 的 rootfs 字节未变化（中位仅追加 **0.44 MiB**），**76.1%** 的非零 Guest 内存页未变化（中位脏页仅 **255 MiB**）；一次启动或恢复平均只读取 **0.12%** 的逻辑磁盘（中位 183 MiB）与 **12.0%** 的逻辑内存（中位 0.91 GiB）。
- **朴素按需拉取（Naive On-Demand）在内存快照恢复上会惨败**：远程对象存储 RTT 约 50 ms 时，按需加载磁盘能把冷启动降到全量下载的 `0.29×`；但快照恢复一旦走朴素按需缺页，vCPU 在创建窗口中有 **99.62%** 的时间被阻塞在远端内存页中断上（单次恢复触发 564 万次读请求），导致恢复耗时反暴涨 **25.49×（p50）至 33.48×（p90）**！

为此，AgentENV 对 Firecracker 与存储栈做了四项外科手术级改造：

1. **统一增量分层 + Linux `ublk`/`io_uring`**：用 OverlayBD 将磁盘和内存快照统一表达为不可变只读层（按 SHA-256 去重存于对象存储）+ 本地可写 Upper 层，通过内核 `ublk` 块设备暴露给 Firecracker；同一节点从同一快照恢复的多个 MicroVM 以 Copy-on-Write 共享只读内存设备与宿主机 Page Cache。
2. **零中断“快照并继续（Snapshot-and-Continue）”**：给 Firecracker 增加 1.7K 行 Rust 补丁，直接汇报脏内存页的宿主机虚拟地址与偏移，外部守护进程用 `process_vm_readv` 直接抓走脏页、加锁切换磁盘 Upper 后立刻恢复原 VM 执行（不断开工具与客户端连接），压缩与上传对象存储全部异步进行——并发快照比传统方案提速高达 **14.3×**（中位 1.33–1.42 s vs E2B 13.4 s）。
3. **启动工作集画像预取 + 前后台带宽隔离**：快照生成后立即跑一个短命录制 VM 记录首次访问的 4 KiB 页序并保存为 Startup Manifest；恢复时并发预取启动工作集，同时前台缺页按 **256 KiB** 小块最高优先级直通、后台按 **16 MiB** 大块预拉并在前台积压时主动退避，把远程恢复与后续执行提速高达 **9.16×**。
4. **工作集感知内存回收（破除宿主机驻留假象）**：Guest 内存峰值在 10 分钟内有 81.9% 会回落一半以上（中位跌落 70.7%），但因为 Guest Page Cache 占了已占内存的 **55.4%** 且释放页仍映射在 VMM 中，宿主机根本收不回内存！AgentENV 在运行态利用内核 `DAMON_RECLAIM` 回收冷文件页，配合 `virtio-balloon` Free-Page Reporting 无痛把空闲页归还宿主机（不缩小 Guest 可见内存上限、不触发 Guest OOM）；遇到长空闲间隔则触发轻量 Pause（仅保存增量状态到本地 Upper 并销毁 VM 进程）。

端到端实测极具说服力：在 128 GiB 固定内存预算下回放 DeepSWE v1.1 与 Terminal-Bench 4.0 真实轨迹，AgentENV 维持了 **118 个并发 Rollout**（E2B 的 **7.4×**，内存超卖均值 **6.76×**、峰值 **7.13×**），峰值吞吐达 **112 rollouts/h**，分别超越 E2B **8.2×** 和 CubeSandbox **42.0×**，在提供完整硬件级 MicroVM 隔离的同时，吞吐甚至小幅超过原生 Docker（`+3.4%`）。

### 3. 活跃 CPU 与墙钟内存成本建模，以及隔离/认证状态机不变量

把 Sandman 与 AgentENV 放在同一个成本公式里看，就能清晰算出“什么时候该保持常驻、什么时候该回收/暂停”。设单个沙箱配额为 $$M_{\mathrm{alloc}}$$，等待 LLM 的空闲时间占比为 $$u_{\mathrm{idle}}$$，活跃期工作集内存占比为 $$\alpha_{\mathrm{active}}$$、回收后空闲驻留占比为 $$\alpha_{\mathrm{idle\_res}}$$，一次轻量暂停与增量恢复的转换开销以内存-时间计为 $$C_{\mathrm{trans}} = T_{\mathrm{trans}} \cdot M_{\mathrm{alloc}}$$（单位 $$\mathrm{GiB\cdot s}$$），则当单次空闲间隔 $$T_{\mathrm{gap}}$$ 跨过盈亏平衡阈值：

$$
T_{\mathrm{break\text{-}even}} = \frac{C_{\mathrm{trans}}}{M_{\mathrm{alloc}} \cdot (1 - \epsilon_{\mathrm{store}})}
$$

时（$$\epsilon_{\mathrm{store}}$$ 为快照存储相对内存的单位成本比），释放物理内存就开始产生净收益；而在短间隙内，工作集回收直接把单机可承载的并发密度从静态上限 $$\lfloor M_{\mathrm{node}} / M_{\mathrm{alloc}} \rfloor$$ 推高到：

$$
N_{\mathrm{elastic}} = \left\lfloor \frac{M_{\mathrm{node}} \cdot (1 - \gamma_{\mathrm{headroom}})}{M_{\mathrm{alloc}} \cdot \left((1 - u_{\mathrm{idle}})\cdot \alpha_{\mathrm{active}} + u_{\mathrm{idle}}\cdot \alpha_{\mathrm{idle\_res}}\right)} \right\rfloor
$$

与此同时，无论选 `runc`、gVisor 还是 MicroVM，Sandman §4.4 与 §4.6 踩出的**控制面安全与生命周期状态机不变量**对三者完全通用：

1. **标签不等于强制执行（Fail-Closed）**：Sandman 一次线上实测发现，6 个打了 `egress-denied` 标签的 Pod **全部连通了公网**，因为只有打过补丁的 Provider 才会真正挂载 `NET_ADMIN` Init Container 写入包过滤规则。铁律：若声明了禁止出网但未成功安装出网护栏，必须在创建期直接拒绝！
2. **出网护栏不等于入站鉴权**：Pod IP 在集群内全局可路由。Sandman 早期拦住了出网，却让 `execd` 端口裸奔，实测从任意无关 Pod 都能直接向受保护沙箱发命令——如果打到 Grading Pod，就能直接改写单测结果污染 RL 奖励！铁律：除 `/health` 外，每条 `execd` 调用必须同时通过**入站来源白名单（仅限训练器 Pod 与宿主机）+ 单沙箱独立随机 Token** 双重校验，且出网规则必须封死实例元数据地址 `169.254.169.254`。

下面这段可执行 JavaScript 算例同时验证了两套关键不变量：前半部分计算静态 `requests == limits`、预热池与状态弹性 MicroVM 在 85% LLM 等待占比下的节点密度、有效活跃算力内存成本与暂停盈亏平衡点；后半部分以确定性状态机穷举验证出网标签防逃逸、入站 Token 双重鉴权以及三大取消/故障窗口下的零泄漏收敛性。

<!-- example: sandbox-cost-and-isolation-fsm -->
```javascript
// 1. 活跃 CPU vs 墙钟内存成本建模（静态配额 vs 预热池 vs 状态弹性 MicroVM）
function analyzeNodeCostAndDensity({
  nodePhysMemGib = 176, // 192 GiB 宿主机扣除 OS/系统组件后的可用内存，对应 Sandman c5d 21 pods * 8 GiB 级别
  sandboxMemAllocGib = 8,
  sandboxVcpu = 2,
  llmWaitIdleFrac = 0.85,      // 85% 墙钟在等模型推理（Sandman 生产区间 74%–91%）
  activeWorkingSetFrac = 0.20, // 活跃命令期实际驻留内存占比
  idleResidentFrac = 0.08,     // DAMON_RECLAIM + virtio-balloon 回收后的空闲驻留占比
  safetyHeadroom = 0.15,       // 防止瞬时并发峰值 OOM 的宿主机保留余量
  warmPoolReserveRatio = 2.46, // Sandman 2100s 预热池实测预留倍率
  pauseResumeOverheadSec = 2.4,// 轻量 pause + 增量恢复折算内存占用等效秒数
  storageToDramCostRatio = 0.02,
}) {
  const activeFrac = 1 - llmWaitIdleFrac;
  const staticPodsPerNode = Math.floor(nodePhysMemGib / sandboxMemAllocGib);

  // 状态弹性下，按时间加权平均有效工作集计算单节点可安全承载并发数
  const expectedFootprintGib = sandboxMemAllocGib
    * (activeFrac * activeWorkingSetFrac + llmWaitIdleFrac * idleResidentFrac);
  const elasticPodsPerNode = Math.floor(
    (nodePhysMemGib * (1 - safetyHeadroom)) / expectedFootprintGib,
  );
  const memoryOvercommitRatio = Number(
    ((elasticPodsPerNode * sandboxMemAllocGib) / nodePhysMemGib).toFixed(2),
  );

  // 每单位“活跃 vCPU-秒”背后实际支付的物理 GiB-秒（体现 LLM 等待期的内存税）
  const staticGibSecPerActiveVcpuSec = Number(
    (sandboxMemAllocGib / (sandboxVcpu * activeFrac)).toFixed(2),
  );
  const warmPoolGibSecPerActiveVcpuSec = Number(
    (staticGibSecPerActiveVcpuSec * warmPoolReserveRatio).toFixed(2),
  );
  const elasticGibSecPerActiveVcpuSec = Number(
    (expectedFootprintGib / (sandboxVcpu * activeFrac)).toFixed(2),
  );

  // 轻量暂停释放整机内存的盈亏平衡空闲时长 T_break_even
  const pauseBreakEvenIdleSec = Number(
    ((pauseResumeOverheadSec * sandboxMemAllocGib)
      / (sandboxMemAllocGib * (1 - storageToDramCostRatio))).toFixed(2),
  );

  return {
    staticPodsPerNode,
    elasticPodsPerNode,
    memoryOvercommitRatio,
    staticGibSecPerActiveVcpuSec,
    warmPoolGibSecPerActiveVcpuSec,
    elasticGibSecPerActiveVcpuSec,
    pauseBreakEvenIdleSec,
  };
}

// 2. 隔离边界与入站 Token 鉴权策略检查器 + 三大清理窗口状态机验证
function checkSandboxPolicy(podSpec, rpc) {
  // 不变量 1：egress-denied 标签必须与实际安装的出网护栏强绑定（fail-closed）
  if (podSpec.labelEgressDenied && !podSpec.outboundGuardInstalled) {
    return { allowed: false, reason: 'DENY_CREATE_UNENFORCED_EGRESS_LABEL' };
  }
  // 不变量 2：出网护栏屏蔽公网与云元数据服务 (169.254.169.254)
  if (rpc.direction === 'egress') {
    if (podSpec.outboundGuardInstalled && !rpc.isLoopback && !rpc.isEstablishedReply) {
      return { allowed: false, reason: 'DENY_EGRESS_AND_IMDS' };
    }
    return { allowed: true, reason: 'ALLOW_EGRESS' };
  }
  // 不变量 3：入站 RPC（除 /health 外）必须同时通过白名单 + 单沙箱 Token，出网护栏绝不替代入站认证
  if (rpc.direction === 'inbound') {
    if (rpc.endpoint === '/health') return { allowed: true, reason: 'ALLOW_HEALTH_PROBE' };
    if (!podSpec.inboundGuardInstalled || !rpc.callerInTrainerAllowlist) {
      return { allowed: false, reason: 'DENY_INBOUND_SOURCE' };
    }
    if (!rpc.token || rpc.token !== podSpec.sandboxToken) {
      return { allowed: false, reason: 'DENY_INVALID_TOKEN' };
    }
    return { allowed: true, reason: 'ALLOW_AUTHENTICATED_EXEC' };
  }
  return { allowed: false, reason: 'DENY_UNKNOWN_DIRECTION' };
}

function simulateCleanupStateMachine(scenario, providerOwned) {
  const clusterPods = new Map(); // podName -> { nonce, ownerRefAlive }
  const createPod = (name, nonce) => clusterPods.set(name, { nonce, ownerRefAlive: true });
  const deletePod = (name, expectedNonce = null) => {
    const pod = clusterPods.get(name);
    if (!pod) return true;
    if (expectedNonce !== null && pod.nonce !== expectedNonce) return false;
    clusterPods.delete(name);
    return true;
  };

  if (scenario === 'caller_cancel_mid_create') {
    createPod('sb-1', 'nonce-a');
    if (providerOwned) {
      // Provider 接管已发出的创建并在取消后主动回收，绝不因调用方退出而遗弃
      deletePod('sb-1', 'nonce-a');
    }
  } else if (scenario === 'api_error_after_store_nonce_match') {
    createPod('sb-2', 'nonce-b'); // API 落盘后返回 500/断连
    if (providerOwned) {
      // 反查同名 Pod 并严格核对 nonce 后再删，避免误删同名新 Pod
      if (clusterPods.has('sb-2')) deletePod('sb-2', 'nonce-b');
    }
  } else if (scenario === 'delete_reply_lost_retry_and_ownerref') {
    createPod('sb-3', 'nonce-c');
    let firstDeleteConfirmed = false; // 首次删除丢包未确认
    if (providerOwned) {
      while (!firstDeleteConfirmed && clusterPods.has('sb-3')) {
        firstDeleteConfirmed = deletePod('sb-3', 'nonce-c');
      }
      // 即使进程事件循环提前终止，ownerReference 也会在作业退出时由 K8s GC 兜底清理
      if (clusterPods.has('sb-3')) clusterPods.clear();
    }
  }

  return { scenario, providerOwned, leakedPods: clusterPods.size };
}

const densityReport = analyzeNodeCostAndDensity({});

const policyChecks = {
  unpatchedLabelLeakBlocked: checkSandboxPolicy(
    { labelEgressDenied: true, outboundGuardInstalled: false, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
    { direction: 'egress', isLoopback: false, isEstablishedReply: false },
  ),
  crossPodRewardTamperBlocked: checkSandboxPolicy(
    { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
    { direction: 'inbound', endpoint: '/execute_command', callerInTrainerAllowlist: false, token: 'tok-1' },
  ),
  missingTokenBlocked: checkSandboxPolicy(
    { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
    { direction: 'inbound', endpoint: '/execute_command', callerInTrainerAllowlist: true, token: '' },
  ),
  imdsBlocked: checkSandboxPolicy(
    { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
    { direction: 'egress', isLoopback: false, isEstablishedReply: false },
  ),
  validTrainerCallAllowed: checkSandboxPolicy(
    { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
    { direction: 'inbound', endpoint: '/execute_command', callerInTrainerAllowlist: true, token: 'tok-1' },
  ),
};

const leakAuditLegacy = [
  'caller_cancel_mid_create',
  'api_error_after_store_nonce_match',
  'delete_reply_lost_retry_and_ownerref',
].map(s => simulateCleanupStateMachine(s, false));

const leakAuditProviderOwned = [
  'caller_cancel_mid_create',
  'api_error_after_store_nonce_match',
  'delete_reply_lost_retry_and_ownerref',
].map(s => simulateCleanupStateMachine(s, true));
```

从输出可以看出，当沙箱有 **85%** 时间处于等待 LLM 推理的空闲状态时，静态 `requests == limits` 在 176 GiB 可用内存节点上只能塞进 **22 个**沙箱，每 1 秒有效活跃 vCPU 计算背后要支付 **`26.67 GiB·s`** 的物理内存税（叠加 `2.46×` 预热池后更是达到 **`65.61 GiB·s`**）；而在状态弹性内存回收模式下，同一节点可安全承载 **190 个**并发沙箱（内存超卖比 **`8.64×`**，将单活跃 vCPU-秒内存占用压缩至 **`2.61 GiB·s`**），且只要单次空闲间隔超过 **`2.45 秒`**（低于 AgentENV 生产中位空闲间隔 3.8 秒），轻量暂停释放整机内存就进入净赚区间。而在安全与清理状态机中，Provider 接管所有权后，三大泄漏窗口的残留 Pod 全部从 `1` 收敛至 `0`。

## 四、防作弊评测与奖励可信性：为什么“能跑通测试”不等于“奖励没被污染”

在 SWE-bench 代理 RL 训练里，**沙箱不仅是工具运行容器，更是强化学习的奖励函数载体**。就像我们在 [RSI 与 InfraRSI 防作弊不变量]({% post_url 2026-12-11-recursive-self-improvement-infrarsi-verified-harness %}) 中看到的“奖励作弊（Reward Hacking）”一样，如果沙箱评测契约有一处松动，策略模型很快就会沿着捷径把测试刷绿：

1. **隔离工作区与防测试篡改**：Sandman 线上曾真实抓到模型在代码仓库里悄悄种下一个 **`conftest.py`** 文件，直接让 `pytest` 不修 bug 就全绿通过！因此绝对不能在 Agent 执行过命令的同一个 Rollout 沙箱里直接打分：
   - 编辑工具即使给模型展示了截断视图，底层读写也必须校验整文件字节数与 **SHA-256**（无法无损回写混合换行符或非 UTF-8 文件时拒绝编辑并要求改用 Shell）；
   - Rollout 结束后，训练器重置 git 索引到任务 `base commit` 提取纯代码 `diff`，**显式剥离测试配置文件**；
   - 补丁必须在**全新的独立 Grading Pod** 中应用，并从 `base commit` 强制恢复官方测试套件后再执行（若任务镜像本身带预置修改导致 patch 冲突，回退镜像预置改动后重试——Sandman 20 步验证中有 165/640 次评测触发了该保护逻辑）。
2. **环境条件敏感度与声明式探针（In-Pod Probe）**：Sandman §2.2 统计显示，在 500 个 SWE-bench Verified 官方参考补丁中，有 **15 个补丁**在改变运行条件后翻转了通过/失败结论，其中 **11 个是因为禁止了出网流量**！因此，评测结果只在声明好的运行条件下有效：
   - 镜像必须使用不可变 **Digest** 固定，禁用可变 Tag（否则热池、Rollout 与 Grading 可能悄悄跑在不同镜像层上）；
   - 每次跑单测前，Sandman 在测试绑核下运行容器内探针，逐项核对 8 项声明条件：**出网状态、CPU 亲和性、CPU 配额、内存上限、运行用户、时间上限、哈希种子与时区**，任何可读字段与声明不符立即拒收该 Pod；
   - **区分基础设施故障与有效零分**：遇到节点宕机或 Webhook 超时必须重试/重采样，**绝不能记为 0 分**；只有单测未通过或补丁无法应用才是合法零分。
3. **任务预检（Preflight）与“状态检查复用”的双刃剑**：训练前对每道题跑一次“官方参考补丁必通过 + 空补丁必失败”预检（单题耗时 0.06–0.14 Pod-小时），Sandman 借此抓出了 2 道空补丁也能通过的 SWE-bench Verified 坏题。但工程上切忌把**任务过滤与基础设施改动混在同一个实验臂里**：Sandman §5.5 的 6 对预注册 150 步训练对照把“预检删掉 3 道题 + 32-Pod 受限复用池 + Token 鉴权”打包开启，结果保留集解决率反而比基线低了 **2.33 个百分点**（46.1% vs 48.4%，95% CI `[-4.22, -0.43]`），事后既无法归因于排队变慢，也掺杂了删除简单奖励任务带来的训练分布变化。同样，对于 Grading Pod 复用，`git reset && git clean` 远远不够干净（遗留包、`/tmp`、环境变量、时区和后台进程都会串味），即便用 `execd` 逐项比对初始基线（中位检查 0.23–0.51 s，单 Pod 最多复用 8 次），SWE-Gym 上因构建产物污染触发回退新建的比例仍高达 **23.7%**（Verified 为 `8 / 64,199`），且回放显示在所有 8 条轨迹上**按需新建反而是总 Pod-小时最省的方案**。

## 五、工程选型决策矩阵与实践清单

回到最初的工程选择题：面对万级并发 Agent 执行与 RL 评测，没有放之四海而皆准的银弹，决策应严格锚定**租户信任模型、硬件底座与成本结构**：

1. **内部自有模型 RL 训练、已有共享 K8s/EKS 集群且无裸金属预算 → 优先 Sandman 范式**：直接复用普通 CPU 节点上的 `runc` Pod（成本往往只占 B200/H200 GPU 账单的 **1.7%–4.0%**），但**必须补齐五大生产铁律**——令牌桶限速防 Webhook 雪崩、直连 Pod IP 并关 `enableServiceLinks`、软拓扑打散防 VPC CNI 地址枯竭、Provider 全程接管取消/异常/重试清理、`NET_ADMIN` 双护栏 + 单沙箱入站 Token + 独立 Grading Pod 探针。按需创建优先于盲目开大预热池。
2. **多租户不可信代码、托管 K8s 生态或交互式长会话 Agent → 优先 SIG Apps `agent-sandbox` + GKE gVisor + Pod Snapshots**：无需裸金属即可获得用户态内核隔离与默认拒绝 `NetworkPolicy`，借 `SandboxWarmPool` 拿到亚秒级响应，借 `PodSnapshot` 把长空闲交互会话休眠到对象存储；若并发密度逼近万级休眠常驻，再引入 CNCF Agent Substrate 绕开 K8s 控制面。
3. **自有裸金属集群、极致内存密度或高频中途快照/树搜索 RL → 优先 Firecracker MicroVM + 状态弹性范式（AgentENV）**：用硬件虚拟化守住最强隔离底线，同时通过统一增量分层（OverlayBD + `ublk`）、`process_vm_readv` 零中断快照、启动工作集预取与 `DAMON_RECLAIM`/`virtio-balloon` 内存回收，把 MicroVM 从 1× 内存墙解放到 **6× 以上超卖**，做到硬件级隔离下追平甚至反超 Docker 吞吐。

> **证据边界说明**：本文引用的 313 万次沙箱创建、11,858 并发峰值、10,000 突发交付耗时（308 s vs 547 s）、2.0 ms 空操作延迟、预热池 2.46× 预留 vCPU-小时及 6 组预注册训练对照（-2.33pp）等数据均严格归因于 Amazon Sandman（`arXiv:2610.39711v1/v2`）公开报告；GKE 300/s 预热分配、Pod Snapshots 与 Agent Substrate 能力边界归因于 Google Cloud 官方文档及 2026 年 5 月/11 月公告；1.1% 活跃执行占比、25.49×–33.48× 朴素按需快照慢化、6.76× 内存超卖与 8.2×/42.0× 吞吐提升归因于 AgentENV（`arXiv:2612.35218v1`）公开报告（arXiv 预印本公开不等于同行评审定稿或本地集群复现）。文内两段 JavaScript 算例运行在本地 CPU 上，用于定量验证令牌桶排队、利特尔法则、内存超卖密度、安全护栏与清理状态机不变量，不替代真实多节点 Kubernetes 或 KVM 集群压测。

## 参考资料

1. Yiming Yan, Hongyang Wang, Wenbo Chen, et al. *Sandman: A Sandbox Service for Production Agentic Reinforcement Learning*（v1 标题：*Sandman: Building and Operating Sandboxes for Agentic Reinforcement Learning on Shared Kubernetes*）. [arXiv:2610.39711](https://arxiv.org/abs/2610.39711)（2026-10-29 v1 / 2026-10-31 v2）。
2. Sixing Lin, Jinqi Hua, Zhengyan Guo, et al. *AgentENV: Scaling Execution Environments for AI Agents*. [arXiv:2612.35218v1](https://arxiv.org/abs/2612.35218)（2026-12-21；开源仓库：[github.com/kvcache-ai/AgentENV](https://github.com/kvcache-ai/AgentENV)）。
3. Kubernetes SIG Apps. *Agent Sandbox*（CRD 规范、WarmPool 与 Pod Snapshots 文档）. [github.com/kubernetes-sigs/agent-sandbox](https://github.com/kubernetes-sigs/agent-sandbox) / [agent-sandbox.sigs.k8s.io](https://agent-sandbox.sigs.k8s.io/docs/sandbox/snapshots/)（2025-11 发布，2026-12 更新）。
4. Google Cloud. *About Agent Sandbox on GKE* 与 *Bringing you Agent Sandbox on GKE and Agent Substrate*. [docs.cloud.google.com](https://docs.cloud.google.com/kubernetes-engine/docs/concepts/machine-learning/agent-sandbox)（2026-05-20 GA 公告；2026-12-16 文档更新）。
5. Alexandru Agache, Marc Brooker, Andreea Florescu, et al. *Firecracker: Lightweight Virtualization for Serverless Applications*. USENIX NSDI 2020, pp. 419–434（2020-02）。
