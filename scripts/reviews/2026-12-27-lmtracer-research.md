# LMTracer（SOSP 2026）：研究与写作交接

- 日期：2026-12-27；正文：`_posts/2026-12-25-lmtracer-graph-embedded-gpu-profiling.md`。
- 用途：核对 SOSP 2026 论文 LMTracer 关于传统 GPU 剖析器在现代融合/静态图 LLM 系统上的高开销瓶颈、图内嵌硬件时钟探针（Graph-Embedded Probing）、栈感知编译插桩与探针合并（§5.1）、门铃辅助双影子缓冲与零反压机制（§5.2）、依赖图瓶颈定位（§5.3）以及 8 个月千卡级生产实测数据。
- 一手材料：Wei Liu, Yongchao He, Bohan Zhao, Hongyi Wang, Zhenhua Li, Junping Zhao（Rank Computing & Tsinghua University），*LMTracer: Fine-Grained and Real-Time Performance Profiling for Production LLM Systems*，SOSP ’26，pp. 550–564，[DOI: 10.1145/3830418.3843871](https://doi.org/10.1145/3830418.3843871)，[公开版 PDF](https://weiliu.pro/files/sosp26_lmtracer.pdf)，[项目主页](https://llm-profiling.github.io)。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| 既有报告显示仅 CUDA Graph 等静态图执行机制就能带来高达 `3×` 加速（§2 引述 [55]）；现有工具生产开销极高：CUPTI/Nsight Systems 劣化 Training-70B `5.2% / 7.2%`、Serving `9.1% / 10.2%`（单点 `≥ 13 μs`）；Runtime Events `> 12%` 且打断融合与静态图；PyTorch Profiler 劣化 Training-70B `74.8%`、Serving 吞吐暴跌 `83.4%` | §1–§2、评测对比表 | `3×` 为论文 §2 引述既有报告 [55]；传统剖析器劣化数值严格归因于论文实验环境中的训练与在线服务配置。 |
| 图内嵌探针（Graph-Embedded Probing）：插入读取 `globaltimer`（NVIDIA）/ `s_memtime`（AMD）的独立极简 Probe Kernel，零改写用户 Kernel/寄存器/SMEM，单点开销降至 `0.7–0.9 μs`，天然兼容含非线性拓扑的 CUDA/HIP Graph | §4 | 不直接采微架构硬件计数器（如 Bank Conflict / SM 占用率），需与 Nsight Compute 互补。 |
| 栈感知编译（§5.1，Listing 1，Figure 6）：声明式 YAML 零业务改码，Inductor 编译期回溯融合算子内部静态调用栈，仅在融合算子边界插桩并合并相邻边界探针为单一复合哈希（Figure 6 中 `Fused Kernel C` 活跃区域为 `∅`，在 `B→C` 边界合并 `Exit(norm)` 与 `Exit(forward)`），默认绝不破坏算子融合（`< 2%` 融合内深查提供可选离线拆分） | §5.1 | 依赖可接入的符号追踪/编译路径；闭源黑盒算子仅记录外边界。 |
| 门铃辅助双影子缓冲（§5.2，Figure 7）：GPU 双缓冲 + `__threadfence_system()` + 映射内存门铃 + 独立辅助 Stream 异步 D2H + CPU 侧预校准时钟对齐 + 零反压覆写保命；`1 MB` 缓冲区可容纳 671B 模型 `> 200` 个迭代步，8 个月生产非活跃区占用 `< 5%`、零双满事件；Python 站点钩子实现 Executor-Binder 透明绑定 vLLM/SGLang/Megatron | §5.2 | 超长周期跨机运行需考虑晶振时钟漂移重校准。 |
| 依赖引导瓶颈定位与 8 个月 O(1k) GPUs（7B–671B）生产成果：平均开销仅 **0.9%**（比 Nsight Systems / PyTorch Profiler 低 **11.6×**）；主动发现 **15 个**潜伏性能问题，修复后 **训练吞吐 +24.5%**、**推理延迟 -21.2%** | 摘要、§1、§5.3、生产评估 | 收益归因于作者 8 个月生产集群治理实录。 |

原创 CPU 算例：`scripts/reviews/lmtracer-examples.mjs` 直接提取正文 `lmtracer-probe-and-shadow-buffer` 运行，核验单层 3 个融合算子边界探针从 8 个直接砍半（50%）合并为 4 个且区域时长精确零损还原、可重入区域（双 `norm`）正确累计、`0.8 μs` vs `13 μs` 开销比（`> 15×`）、双影子缓冲正常零丢零阻塞回收、宿主机卡死下零 GPU 停顿覆写策略、`__threadfence_system()` 顺序违例检测以及按二进制 `1 MiB`（`1024 × 1024 B`）`/ 16 B = 65,536` 条（`256` 迭代步）容量账本。未运行物理 GPU Kernel 或 Inductor 编译。
