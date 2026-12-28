# 2026-12 AI Infra 研究与工程选题扫描（12-08 至 12-27 批次）

范围：面向博客原有 109 篇内容（涵盖注意力机制、KV Cache、推理调度、推测解码、MoE、分布式推理、GPU 运行时、量化与训练系统），聚焦 2025–2026 年最具代表性的架构拐点、顶会系统论文（SOSP ’26 等）与真实生产事故复盘。这里是定向缺口扫描，不追求文献计量穷举；日期均以已核验的 arXiv 提交记录、会议录用页面或官方工程博客发布时间为准，入选撰写的 10 篇均另记完整一手阅读、独立复核与可执行 CPU 验证套件。

| 方向与一手材料 | 首次公开 / 版本日期 | 相对原有 109 篇博客的缺口 | 状态与归属系列 |
| --- | --- | --- | --- |
| [FlashAttention-4：Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling](https://arxiv.org/abs/2603.05451v1)（Zadouri, Hoehnerbach, Shah, Liu, Thakkar, Dao） | 2026-03-05 v1 | 已覆盖 FA1–3 及 9 月 Robert Hu 的 FP4 FA4 预印本，补齐官方 FlashAttention-4 在 Blackwell B200/GB200 上的非对称硬件缩放分析、TMEM 流水、FMA 软件模拟指数、条件重缩放与 2-CTA 反向通信重构 | **2026-12-08 已写**（`attention-long-context`） |
| [LLM-42：Enabling Determinism in LLM Inference with Verified Speculation](https://arxiv.org/abs/2601.17768v2)（Gond, Kamath, Ramjee, Panwar；SOSP 2026） | 2026-01-30 v2（SOSP ’26） | 补齐动态批处理下的推理确定性——避免全批次退化到 batch-invariant kernel，用“快路径解码 + 固定形状分组验证 + 覆盖式 KV 同步”将确定性做成按请求开启 | **2026-12-08 已写**（`serving-scheduling`） |
| [SGLang Security Update：Improving Request Isolation](https://www.lmsys.org/blog/2026-10-26-cf-security/)（SGLang 团队 × Cloudflare Workers AI） | 2026-10-26 | 补齐分离式推理生产级跨请求隔离与内存生命周期：异步 RDMA KV 传输下的分布式 Use-After-Free、延迟释放隔离协议、代际标记 `ABORT_ACK` 与 GPU Adler-32 校验 | **2026-12-08 已写**（`kv-cache-memory`） |
| [InfraRSI：Harnessing Recursive Self-Improvement for Training Infrastructure](https://arxiv.org/abs/2611.11558v1)（结合 [2609.11873](https://arxiv.org/abs/2609.11873)、[2610.09239](https://arxiv.org/abs/2610.09239v1)、[2610.22466](https://arxiv.org/abs/2610.22466v1)） | 2026-09-10 至 2026-11-08 | 补齐 Agent Infra 与训练系统间的 RSI（递归自我改进）专题：从跨轮持久性判据、小样本重复择优的胜者诅咒与收益混杂，到五层 16 项不变量、右删失 Tobit 显存账本与跨硬件 Roofline 经验协议 | **2026-12-11 已写**（`model-serving-agents`） |
| [DualPath：Breaking the Storage Bandwidth Bottleneck in Agentic LLM Inference](https://arxiv.org/abs/2602.21548v2)（PKU / Tsinghua / DeepSeek） | 2026-02-25 v1 / 2026-02-26 v2 | 多轮高命中 Agent 推理中，外部存储加载 KV 打满 Prefill 存储网卡而 Decode 存储网卡空转；借道 Decode 存储网卡经 RDMA 计算网回传、无瓶颈 P/D 比定理与 CNIC 虚拟通道 QoS 隔离 | **2026-12-13 已写**（`distributed-inference`） |
| [StreamEP：Straggler-Tolerant MoE Decoding without Communication Barriers](https://doi.org/10.1145/3830418.3843869)（USC / SNU / Google DeepMind / UT Austin；SOSP 2026） | 2026-09（SOSP ’26） | 为 `moe-communication` 补齐首篇 2026 论文：面向非 Hopper 通用多机集群拆掉 EP 集合通信栅栏，以 `2×L` 微队列、防活锁碎片整理调度器与原生 NCCL 两阶段变长通信消除慢链路连坐 | **2026-12-13 已写**（`moe-communication`） |
| [VeXact：Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2605.14220v2)（ByteDance & UVA） | 2026-05-14 v1 / 2026-09-29 v2 | 衔接 `LLM-42` 与 `RLHF/GRPO`：用零失配采样基线隔离证明算子数值偏差（TIM）可独立触发 MoE RL 崩溃，剖析 Recomputation 与 Bypass 双双失效机理及 `TIS + r_corr 序列拒绝` 组合 | **2026-12-13 已写**（`distributed-training`） |
| [Speculative Speculative Decoding（SSD / Saguaro）](https://arxiv.org/abs/2603.03251)（Kumar, Dao, May；Stanford / Princeton / Together AI） | 2026-05-04 v3 | 补齐 `speculative-decoding` 异步流水轴：彻底拆除 Draft–Verify 串行依赖，用截断几何扇出缓存（Theorem 12）、无损 Saguaro 残差塑形采样（Theorem 15）与临界批大小快回退（Theorem 17）将草稿延迟藏进验证窗口 | **2026-12-27 已写**（`speculative-decoding`） |
| [LMTracer：Fine-Grained and Real-Time Performance Profiling for Production LLM Systems](https://doi.org/10.1145/3830418.3843871)（Rank Computing & Tsinghua；SOSP 2026） | 2026-09（SOSP ’26） | 补齐 `gpu-runtime-precision` 线上常驻微秒级观测：以 `0.7–0.9 μs` 图内嵌硬件时钟探针、栈感知编译边界合并与门铃双影子缓冲实现零融合破坏、零 Graph Break 与 `0.9%` 平均生产开销 | **2026-12-27 已写**（`gpu-runtime-precision`） |
| [Muon is Scalable for LLM Training（Moonlight）](https://arxiv.org/abs/2502.16982v1) 与 [Kimi K2（MuonClip / QK-Clip）](https://arxiv.org/abs/2507.20534)（Moonshot AI / UCLA） | 2025-02-24 / 2025-07-28（v2 2026-02-03） | 补齐 AdamW 之后的矩阵谱正交化优化器范式：5 步 BF16 Newton–Schulz、`0.2 * sqrt(max(A, B))` RMS 对齐、ZeRO-1 `0.5×` 显存 / `≤1.25×` 通信改写与万亿参数零尖峰的瞬态自愈 QK-Clip | **2026-12-27 已写**（`distributed-training`） |
| [Anchor：Mitigating Shallow Disruptions with Decoupled Memory](https://github.com/thustorage/Anchor)（THU / SJTU；[SOSP 2026 录用列表](https://sigops.org/s/conferences/sosp/2026/accepted.html)） | 2026（SOSP ’26） | 用常驻守护进程与 GPU 原生 IPC 解耦显存所有权，在进程级浅故障后免重加载直接重映射权重与张量 | 后续候选 |

## 十篇新增文章的系统拼图

本批次 10 篇文章横跨博客 **9 个不同的技术系列**，从底层微架构、优化器数学与图级可观测性一路贯通到分布式通信、推理确定性与外层自演进闭环：

1. **单卡微架构与算子层（FlashAttention-4，`attention-long-context`）**：围绕 Blackwell 非对称硬件缩放重排 TMEM 流水、软件模拟 `exp2`、条件重缩放与 2-CTA 反向通信。
2. **线上常驻细粒度观测层（LMTracer，`gpu-runtime-precision`）**：把极简硬件时钟探针直接埋进 CUDA/HIP Graph，借栈感知边界合并与门铃双影子缓冲以 `0.9%` 开销守护千卡集群。
3. **异步推测解码层（SSD / Saguaro，`speculative-decoding`）**：打破 Draft–Verify 串行墙，以几何扇出缓存、Saguaro 无损残差塑形与临界批量回退实现零草稿开销。
4. **单机/多卡推理确定性层（LLM-42，`serving-scheduling`）**：用动态批快路径 + 固定形状分组验证化解批不变算子的全局吞吐税。
5. **跨节点分离式 KV 安全层（SGLang × Cloudflare，`kv-cache-memory`）**：封堵异步单边 RDMA 下的分布式 Use-After-Free 与延迟释放边界。
6. **多轮 Agent 存储数据面层（DualPath，`distributed-inference`）**：池化全集群存储网卡并用 CNIC 硬件虚拟通道隔离计算通信与 KV 流量。
7. **通用集群流式专家并行层（StreamEP，`moe-communication`）**：拆掉 MoE 解码集合通信栅栏，把跨机慢链路空等转化为自调节微队列组批。
8. **万亿参数矩阵优化器层（Muon & MuonClip，`distributed-training`）**：以 5 步 BF16 Newton–Schulz 矩阵正交化、RMS 对齐、ZeRO-1 显存减半与瞬态自愈 QK-Clip 打破 AdamW 垄断。
9. **RL 训推数值对齐层（VeXact，`distributed-training`）**：追踪推理与训练算子的微小浮点偏差如何在 MoE 强化学习中被放大为全局崩盘。
10. **智能体与基础设施自演进层（RSI & InfraRSI，`model-serving-agents`）**：用五层确定性不变量、右删失显存账本与跨硬件经验协议构建防作弊的双层自演进闭环。

## 证据与复现边界说明

十篇选题的一手依据分别来自 arXiv 预印本、SOSP 2026 录用论文作者版与 SGLang 官方安全公告。所有吞吐、延迟、MFU、训练奖励、Scaling Law 与故障复现数据均严格归因于原作者报告及对应实验配置；博客附带的 10 套可执行 JavaScript 算例仅在 CPU 上验证数学恒等式、矩阵谱特性、统计选择偏差、精度误差模型、带宽不等式、状态机不变量与边界反例，不能替代真实的 B200/H100/H200/A100/L40S GPU Kernel、多卡集群或 RDMA 网卡实测。
