---
layout: post
title: "Anchor（SOSP ’26）：用显存所有权解耦实现 GPU 浅故障的秒级免重载恢复"
subtitle: "把张量所有权从脆弱训练进程剥离到常驻守护进程，故障重启后经 GPU 原生 IPC 直接重映射"
date: 2026-12-23
last_modified_at: 2026-12-31
author: iStar
catalog: true
mathjax: true
series: distributed-training
series_order: 150
technology_year: 2026
tags: [分布式训练, GPU优化, 工程实践]
---

在前面的 [分布式训练异步 Checkpoint 与弹性重分片]({% post_url 2026-09-03-distributed-checkpoint-resharding-async-save %}) 与 [LLM 推理故障恢复]({% post_url 2026-10-09-llm-inference-failure-recovery %}) 文章中，我们已经看到随着集群规模迈向数千乃至上万张 GPU，硬件和软件中断已经从“罕见事故”变成了日常常态。如果单张 GPU 的平均无故障时间（MTBF）为数月量级，那么由 $$N$$ 张卡紧耦合组成的同步训练集群，其整网 MTBF 会按 $$1/N$$ 急剧坍缩至数小时甚至数十分钟。

然而，审视真实生产集群里的故障分布，会发现一个极其荒诞的浪费现象：大量中断其实只是**浅故障（Shallow Disruptions）**——例如某个工作进程的 Python 框架异常、数据加载器卡死、临时 OOM、容器被抢占重启、或邻近节点波动触发的 NCCL Watchdog 超时。在这些事故发生时，**绝大多数 GPU 芯片和 HBM 显存里的数十 GB 模型权重、ZeRO 优化器状态和 KV Cache 明明毫发无损！**

可为什么进程一重启，系统还是必须苦苦等待几十秒甚至几分钟，把完全相同的数据从远端存储、本地 SSD 或主机 DRAM 经由 PCIe 重新灌回 HBM？罪魁祸首并不是硬件，而是操作系统与 GPU 驱动层的一条铁律：**显存所有权与工作进程上下文强绑定（Process-Coupled GPU Memory Ownership）**。只要脆弱的 ML 工作进程一崩溃退出，OS 和 CUDA/ROCm 驱动就会立刻销毁它的 GPU 上下文，把本可幸存的数十 GB 显存强行清空回收；而现有的“故障无关（Failure-Agnostic）”容错方案（无论同步落盘、CheckFreq 还是主机内存快照）只能被迫走一遍沉重的全量重载流程。

清华大学与上海交通大学团队发表于 ACM SOSP ’26 的 **Anchor**（*Anchor: Mitigating GPU Shallow Disruptions with Decoupled Memory*，Haoyi Ma, Shiwei Gao, Youmin Chen, Junrong Huang, Youyou Lu, Jiwu Shu；开源代码与复现套件：[thustorage/Anchor](https://github.com/thustorage/Anchor)）直击这一根源：通过将 **GPU 显存所有权从易故障的工作进程剥离到极简常驻守护进程**，借助 GPU 原生 IPC 显存句柄映射、**基于访问路径的张量身份解析（Access-Path-Based Identity Resolution）**以及**应用感知的轻量级一致性协议**，实现常态计算路径几乎零额外开销、浅故障重启后毫秒级免重载直连 HBM——在评测中将推理与训练的平均恢复时间分别削减 **`60.7%`** 与 **`26.6%`**，其中 **Qwen3-235B 推理恢复从 `143.78 s` 压缩至 `27.85 s`**。

本文结合论文核心设计与开源实现（`IPC/ipc_tools/` 及实测评测数据），按“**浅故障与深故障边界 → 守护进程 + GPU 原生 IPC 显存解耦 → 访问路径 BFS 身份解析与 ZeRO-3 子组 Undo 日志 → SOSP ’26 实测拆解 → CPU 量化算例与工程边界**”逐层剖透。

## 一、浅故障 vs 深故障：为什么传统恢复把完好无损的显存白白倒掉了？

要理解 Anchor 的系统定位，必须先把 GPU 集群的异常清晰划分为两个层次：

| 故障层级 | 典型触发原因 | GPU 硬件与 HBM 状态 | 传统故障无关恢复的行为 | Anchor 两层容错体系的分工 |
| --- | --- | --- | --- | --- |
| **浅故障（Shallow Disruptions）** | 框架 Bug、Python 异常、瞬时 OOM、数据加载/通信超时（NCCL Watchdog）、容器/Worker 进程被杀或弹性重启、邻节点故障波及健康节点 | **GPU 设备健康，HBM 物理字节完好留存** | Worker 退出即销毁 CUDA 上下文，白白丢弃完好显存，重启后从磁盘/DRAM 全量重载 | **Anchor 接管**：守护进程保住显存，新 Worker 经原生 IPC 毫秒级重映射，推理直接复用权重/KV，训练仅回滚单个撕裂子组 |
| **深故障（Deep Disruptions）** | GPU 不可纠正 ECC/Xid 致命错、HBM 物理损坏、驱动崩溃、宿主机 Kernel Panic、整机掉电或守护进程自身崩溃 | **GPU 上下文或物理 HBM 已不可信/丢失** | 驱逐故障节点，全集群从远端持久化 Checkpoint 重载 | **低频异步持久化 Checkpoint 兜底**：回退到远端存储或健康副本重分片恢复（参见 [异步 Checkpoint]({% post_url 2026-09-03-distributed-checkpoint-resharding-async-save %})） |

把这笔账写进集群有效算力（Effective Goodput）模型里，立刻就能看清传统方案的双重失血。假设单卡故障率为 $$\lambda_1 = 1 / \mathrm{MTBF}_{\mathrm{gpu}}$$，$$N$$ 卡同步训练作业的集群级平均无故障时间缩尺为：

$$
\mathrm{MTBF}_{\mathrm{cluster}}(N) = \frac{\mathrm{MTBF}_{\mathrm{gpu}}}{N}
$$

若采用周期为 $$\tau$$ 的传统全量 Checkpoint 方案，每次写 Checkpoint 阻塞训练耗时 $$T_{\mathrm{block}}$$，每次故障后重起引擎耗时 $$T_{\mathrm{init}}$$、从存储/内存重载状态耗时 $$T_{\mathrm{load}}$$，且平均白费 $$\frac{\tau}{2}$$ 的重算进度（Young–Daly 近似），则集群有效算力占比为：

$$
G_{\mathrm{trad}} \approx \frac{\mathrm{MTBF}_{\mathrm{cluster}}}{\mathrm{MTBF}_{\mathrm{cluster}} + \frac{\mathrm{MTBF}_{\mathrm{cluster}}}{\tau} T_{\mathrm{block}} + T_{\mathrm{init}} + T_{\mathrm{load}} + \frac{\tau}{2}}
$$

注意到 Anchor 对浅故障（设占总中断比例为 $$p_{\mathrm{shallow}}$$）同时砍掉了公式分母里的**三项开销**：
1. **重载时间 $$T_{\mathrm{load}} \to \approx 0$$**：无需跨 PCIe/SSD 搬运模型与优化器字节，IPC 重映射仅耗时几毫秒；
2. **阻塞式保存开销 $$T_{\mathrm{block}} \to \approx 0$$**：不再为了防浅故障而高频触发阻塞式 Checkpoint（DeepSpeed 实测 `train_block_seconds` 从 `26–62 s` 降至 `0.035–0.099 s`）；
3. **进度回退损失 $$\frac{\tau}{2} \to \approx 0$$**：借助子组级增量 Undo 日志，浅故障最多回滚当前正在更新的单个优化器子组，几乎不丢前面几十步的训练进度，从而允许远端深故障持久化 Checkpoint 放宽间隔 $$\tau_{\mathrm{deep}}$$，进一步降低常态 I/O 税。

## 二、Anchor 核心架构：常驻守护进程 + GPU 原生 IPC 显存解耦

Anchor 的架构哲学异常克制：**把“持有物理显存”的极简职责，与“运行复杂深度学习框架”的高危职责彻底隔离到两个独立 OS 进程中**。

### 1. Per-GPU 独立常驻守护进程（Daemon Memory Owner）

查看 [thustorage/Anchor](https://github.com/thustorage/Anchor) 的 `IPC/ipc_tools/` 核心实现（`tool.py`、`ds_tool.py`、`vllm_tool.py`、`ipc_socket.py`），每张物理 GPU 上运行一个极轻量的独立守护进程（`DSMPIPCServer` 对应训练、`VLLMMPIPCServer` 对应推理）：

- **进程会话隔离**：首次连接失败时，拦截器以 `subprocess.Popen(..., start_new_session=True)` 启动守护进程，使其脱离训练/推理 Worker 的进程组与信号传播域；
- **按物理卡绑定本地通道**：根据 `CUDA_VISIBLE_DEVICES` 解析真实物理 GPU ID，每张卡独占一条本地 UNIX Domain Socket（如 `/tmp/uipc_socket_v3_dsmp.gpu<id>`），避免多卡/张量并行（TP）环境下的命名冲突与锁争用；
- **极小受攻击面**：守护进程内部不加载模型计算图、不执行 CUDA 算子、不碰分布式 NCCL 通信，仅维护三样核心状态——物理张量字典 `tensor_named_store`、vLLM 显存池句柄 `vllm_kv_memory`，以及训练侧轻量级 ZeRO-3 日志表。因此当 Worker 因 OOM、SIGKILL 或框架异常瞬间死亡时，守护进程纹丝不动，它名下的 GPU 上下文与所有物理 HBM 块安然存活。

### 2. GPU 原生 IPC 句柄映射与常态路径零开销

当 Worker 需要访问守护进程名下的物理显存时，Anchor 并不做任何数据拷贝，也不走用户态代理转发，而是直接调用 **GPU 原生跨进程内存共享机制**：

- **跨厂商原生句柄导出**：在 NVIDIA 平台调用 `libcudart.so` 的 **`cudaIpcGetMemHandle`**（64 字节句柄），在 AMD ROCm 平台无缝切换为 `libamdhip64.so` 的 **`hipIpcGetMemHandle`**，再通过 UNIX Domain Socket 传给 Worker（Python 路径复用 `multiprocessing.reduction.ForkingPickler` 的 CUDA 张量 IPC 序列化，C++ 底层快速路径采用带魔数 `CPP_MAGIC = 0xAB` 的二进制帧直通修改后的 PyTorch 分配器）；
- **规避缓存分配器子块冲突的关键细节**：熟悉 [PyTorch CUDA 显存分配器]({% post_url 2026-06-22-pytorch-cuda-memory-allocator-snapshot %}) 的读者知道，`cudaIpcGetMemHandle` 只能导出由驱动直接分配的独立基址内存块，若多个受管张量混在 `CUDACachingAllocator` 的同一个大 Block 里切片分配，不仅会导致跨进程句柄别名冲突，还会在回收时引发越界风险。源码中一个极老道的设计是：守护进程在收到 `BEGIN_ALLOC` 时临时调用 `torch.cuda.memory.caching_allocator_enable(False)` 关闭缓存池切分，确保每个受管持久张量获得干净独立的 IPC 物理块，待 `LAZY_BEGIN` 物化完成再重新打开缓存池！
- **正常计算路径零额外开销**：一旦 Worker 在启动/恢复阶段通过 `cudaIpcOpenMemHandle` 把物理页映射进自身 GPU 虚拟地址空间，后续成千上万步的 GEMM、FlashAttention、AllReduce 与解码内核**直接访问本地 HBM 物理地址**，守护进程完全不在热路径上。

## 三、两大核心难题攻克：访问路径身份解析与轻量级应用感知一致性

单靠“守护进程 + `cudaIpcGetMemHandle`”还远不足以跑起真实的 DeepSpeed 和 vLLM。作者团队在系统中攻克了两个极其棘手的现实问题。

### 1. 访问路径身份解析（Access-Path-Based Identity Resolution）

设想一个刚崩溃重启的训练或推理 Worker：守护进程的 `tensor_named_store` 里静静躺着上千个权重、动量与 KV 块物理张量，**新启动的 Worker 怎么准确知道“我现在 `torch.empty(...)` 创建的逻辑张量，对应守护进程里哪一个物理块”？**

- 如果靠“**分配序号（Allocation Order）**”匹配：一旦重启后初始化分支、多线程加载顺序或随机中间临时张量略有差异，序号就会全盘错位，把第 1 层的权重错映成第 2 层的偏置；
- 如果靠“**人工硬编码每个张量名**”：面对 DeepSpeed ZeRO-3 内部动态扁平化的参数桶和 vLLM 各类模型架构，侵入式修改成本高到不可维护。

Anchor 发明了一套优雅的**两阶段延迟物化 + 调用栈 BFS 访问路径自动解析**机制（详见 `tool.py` 中的 `TensorFactoryInterceptor`）：

1. **阶段一：拦截工厂算子 + 零步长占位张量（Zero-Stride Placeholder）**
   在受管作用域 `with tool.scope(group_name):` 内，拦截器基于 PyTorch `TorchDispatchMode` 截获所有张量工厂操作（`empty`、`zeros`、`ones`、`rand`、`randn`、`empty_like`、`lift_fresh` 等）。它此时**并不立刻向守护进程申请真实 HBM**，而是只分配一个 1 元素的微型存储 `torch.empty(1, ...)`，再通过 **`as_strided(target_size, [0] * ndim)`** 伪装出与目标形状完全一致、却只占几个字节的**零步长逻辑占位张量**，并按底层 `storage._cdata` 记录原始创建参数（`op_name, args, kwargs`）。框架初始化代码像往常一样把这些占位张量挂到模型属性、列表和字典上——既不占显存，也不会因提前申请而命名失败。
2. **阶段二：作用域退出时 BFS 自动命名与 `set_()` 就地重映射**
   当退出 `scope` 时，所有持久张量都已经被框架安放到了稳定的 Python 对象图位置上（而初始化期间产生的短命临时张量则已失去引用被自然过滤掉！）。Anchor 从调用栈帧的 `frame.f_globals` 与 `frame.f_locals` 根集合出发，执行**广度优先搜索（BFS）**，沿字典键（`['k']`）、列表索引（`[i]`）、对象 `__dict__`（`.attr`）与 `__slots__`（`.slot`）遍历对象图，为每个命中的占位张量生成**确定性的访问路径身份**（例如 `group:model.layers[0].mlp.gate_proj.weight`）。
   随后，Worker 按 `group:access_path` 向守护进程发送 `ALLOC` 请求：
   - **首次运行（Creator 角色）**：守护进程发现该路径不存在，分配真实物理张量并登记进 `tensor_named_store`，返回 IPC 句柄；
   - **浅故障重启（Connector 角色）**：守护进程查到 `name in self.tensor_named_store` 直接命中复用，立刻返回**已驻留 HBM 的原张量 IPC 句柄**！Worker 在 `torch.no_grad()` 下调用 **`obj.set_(ipc_tensor)`** 将占位张量的底层存储就地替换为真实 HBM，彻底跳过磁盘读取与 H2D 拷贝。

### 2. 应用感知的轻量级一致性协议（Application-Aware Consistency）

光把显存找回来还不够——**如果进程是在修改显存的半路上突然崩掉的，直接复用就会读到半新半旧的“撕裂状态（Torn State）”**。Anchor 没有采用一刀切的笨重全量双缓冲，而是针对推理与训练的语义差异定制了极轻的一致性协议：

- **LLM 推理（vLLM）**：模型权重在加载完成后严格**只读（Immutable）**，天然具备崩溃一致性，重启后零校验直接复用；KV Cache 显存池由守护进程经 `KV_MEMORY` 命令持有一份常驻句柄（`vllm_kv_memory`），Worker 重启握手（`INIT`）即可瞬间取回，只需重建易失的调度器请求表并清理受中断的在途请求槽位，免去漫长的权重反序列化与 H2D 预热。
- **LLM 训练（DeepSpeed ZeRO-3）**：训练中最危险的写入窗口在于 `optimizer.step()` 原地更新 FP32 主权重与 Adam 一阶/二阶矩（参见 [ZeRO 显存切分]({% post_url 2026-06-02-data-parallel-zero-fsdp-memory-sharding %})）。由于 ZeRO-3 天然将所有参数切分为多个**子组（Subgroups）**依次更新，Anchor 在 `DSIPCServer`（`ds_tool.py`）中构建了**子组粒度的微日志 Undo 状态机**：
  1. `ZERO3_BEGIN_STEP`：开启优化步事务，在守护进程日志中置 `inflight = True`，记下 `total_subgroups` 与当前 `loss_scale`；
  2. `ZERO3_BEGIN_SUBGROUP(sub_group_id, tensor_names, step)`：在原地更新第 $$k$$ 个子组之前，守护进程在 GPU 显存内**仅 `.clone()` 这一个活动子组涉及的张量**（存入 `active_backup_tensors`）及对应 `step` 计数，并做一次 `cudaSynchronize` 落稳；
  3. Worker 在 HBM 原地完成第 $$k$$ 个子组的 Adam 更新后，发送 `ZERO3_COMMIT_SUBGROUP`：守护进程登记该子组最新 `step`，**立即释放 `active_backup_tensors` 回收显存**，并将 `next_sub_group` 推进至 $$k + 1$$；
  4. 全部子组更新完毕后调用 `ZERO3_FINISH_STEP` 关闭事务（`inflight = False`）。

如果 Worker 在更新第 $$k$$ 个子组的中途崩溃了会发生什么？重启后 Worker 通过 IPC 秒级重映射全部参数与优化器显存，随后查询 `ZERO3_GET_JOURNAL`：发现 `inflight == True` 且 `active_sub_group == k`，立即触发 **`ZERO3_ROLLBACK_ACTIVE_SUBGROUP`**——守护进程把 `active_backup_tensors` 原样 `copy_()` 覆盖回第 $$k$$ 个子组并恢复其 `step`，而前面已经提交的 $$0 \dots k-1$$ 个子组纹丝不动，紧接着从 `next_sub_group = k` 干净续跑！**整套协议只需要额外付出“单个活动子组”的瞬时显存拷贝，就换来了原子级崩溃一致性。**

## 四、SOSP ’26 实测数据拆解：训练、推理与常态开销全景

根据论文摘要报告与 [thustorage/Anchor](https://github.com/thustorage/Anchor) 开源复现套件提供的 NVIDIA A800-SXM4-80GB（CUDA 12.9）实测汇总数据，我们可以把恢复加速的真实收益与剩余瓶颈看得一清二楚。

在论文端到端评测中，Anchor 将**推理与训练的平均故障恢复时间分别降低了 `60.7%` 和 `26.6%`**；在超大参数模型 **Qwen3-235B 推理**场景下，恢复时间从 **`143.78 s` 骤降至 `27.85 s`**（提速 **`5.16×`**）。下面进一步拆解开源套件 `ds_fault_summary.csv` 与 `vllm_e2e_summary.csv` 中的细粒度耗时分解：

### 1. DeepSpeed 训练恢复拆解与阻塞保存对比（A800-SXM4-80GB）

| 模型与配置 | 容错方案 | 总恢复时间（s） | 引擎初始化 `engine_init`（s） | 状态重载 `load_seconds`（s） | 常规保存阻塞 `train_block`（s） |
| --- | --- | --- | --- | --- | --- |
| **Llama-3.2-1B**（1 GPU） | `ds_native` / `checkfreq` | `19.67` / `21.17` | `11.43` / `10.75` | `8.20` / `8.80` | `26.27` / `10.34` |
| **Llama-3.2-1B**（1 GPU） | `memory`（主机 DRAM） | `14.54` | `10.47` | `2.48` | `3.59` |
| **Llama-3.2-1B**（1 GPU） | **Anchor（`ipc`）** | **`14.18`** | `12.09` | **`0.0049`**（1672× 快于原生） | **`0.035`** |
| **Qwen3-1.7B**（1 GPU） | `ds_native` / `memory` | `24.43` / `17.01` | `12.90` / `12.05` | `11.49` / `3.37` | `36.77` / `5.67` |
| **Qwen3-1.7B**（1 GPU） | **Anchor（`ipc`）** | **`16.65`** | `14.59` | **`0.0066`**（1740× 快于原生） | **`0.050`** |
| **Llama-3.2-3B**（1 GPU） | `ds_native` / `memory` | `36.68` / `24.19` | `15.57` / `16.24` | `21.06` / `6.35` | `62.46` / `9.30` |
| **Llama-3.2-3B**（1 GPU） | **Anchor（`ipc`）** | **`19.23`** | `17.20` | **`0.0116`**（1816× 快于原生） | **`0.099`** |
| **Llama-3.2-3B**（2 GPU） | `ds_native` / `memory` | `30.75` / `21.23` | `15.05` / `14.17` | `13.34` / `3.08` | `28.82` / `5.08` |
| **Llama-3.2-3B**（2 GPU） | **Anchor（`ipc`）** | **`17.46`** | `15.32` | **`0.0066`**（2021× 快于原生） | **`0.049`** |

这张表揭示了两个极其深刻的系统事实：
- **状态加载与阻塞保存已彻底归零**：Anchor 将 `load_seconds` 从 `8.20–21.06 s` 碾压至 **`4.9–11.6 ms`**，同时将常规检查点对训练的阻塞时间 `train_block_seconds` 从 `26.27–62.46 s` 压缩至 **`35–99 ms`**——这也是为何在 `ds_e2e_summary.csv` 故障注入端到端吞吐测试中，Anchor 在 `Llama-3.2-3B` 单卡上取得 `1.104 steps/s`（对比 `ds_native` `0.675 steps/s`，端到端有效吞吐提升 **`63.5%`**）。
- **新的剩余瓶颈浮出水面**：当 Anchor 把 21 秒的权重重载打成 11 毫秒后，剩下 14–17 秒几乎全是 **`engine_init_seconds`**（Python 进程冷启、PyTorch/DeepSpeed 模块导入、CUDA 上下文与 NCCL 通信域重建）——这解释了为什么中小模型单卡训练总恢复降幅看起来不如 235B 大模型推理那样夸张，也精准指明了下一阶段加速恢复的方向。

### 2. vLLM 推理恢复与常态开销（10,000 请求故障注入基准）

| 模型与配置 | 方案对比 | 单次故障恢复就绪耗时（s） | 恢复耗时降幅 | 端到端平均请求延迟（ms/req） | 常态无故障吞吐变化 & 显存增量 |
| --- | --- | --- | --- | --- | --- |
| **Qwen3-8B**（1 GPU） | `replay` → `kv_memory` → **Anchor** | `43.51` → `32.34` → **`14.24`** | **`-67.3%`** | `98.22` → `94.93` → **`85.37`** | 吞吐 `-1.95%`（`8194 → 8034 tps`），HBM `+0.42 GiB` |
| **Qwen3-14B**（1 GPU） | `replay` → `kv_memory` → **Anchor** | `58.37` → `39.70` → **`14.73`** | **`-74.8%`** | `141.33` → `141.59` → **`125.12`** | 吞吐 `-0.51%`（`5120 → 5094 tps`），HBM `+0.41 GiB` |
| **Qwen3-14B**（TP=2） | `replay` → `kv_memory` → **Anchor** | `55.70` → `44.49` → **`21.49`** | **`-61.4%`** | `98.97` → `97.90` → **`87.00`** | — |
| **Qwen3-32B**（1 GPU） | `replay` → `kv_memory` → **Anchor** | `74.22` → `64.01` → **`17.02`** | **`-77.1%`** | `504.06` → `510.09` → **`400.65`** | 吞吐 `-2.59%`（TP2 仅 `-0.45%`），HBM `+0.36 GiB` |

在常态无故障开销方面，`ds_overhead_summary.csv` 显示 DeepSpeed 单步时间开销控制在 **`+1.76%–3.42%`**（多卡 3B 仅 `+1.76%` 且显存增量仅 **`+0.10 GiB`**）；vLLM 吞吐开销大多在 **`0.45%–2.59%`** 以内、显存增量不足 **`0.42 GiB`**（约 0.5%）。同时，开源套件中的 `AMD_IPC` 目录完整验证了基于 `hipIpcGetMemHandle` 的 **AMD ROCm 平台跨厂商可移植性**。

## 五、CPU 可复现算例：集群 MTBF 缩尺、Goodput 收益与 ZeRO-3 子组 Undo 安全不变式

下面这段可在本地 CPU 上直接运行的 JavaScript 算例，定量复现并验证了 Anchor 的三项核心系统属性：

1. **集群 MTBF 缩尺与两层容错 Goodput 对比**：将单卡 MTBF 扩展到 $$N \in \{64, 512, 2048, 8192\}$$ 卡集群，定量对比“传统全量 Checkpoint 重载”与“Anchor 吸收 80% 浅故障 + 低频持久化兜底 20% 深故障”在千卡/万卡下的有效算力（Goodput）差距；
2. **ZeRO-3 子组 Undo 日志状态机崩溃安全验证**：完整仿真 `ZERO3_BEGIN_STEP → BEGIN_SUBGROUP → 原地张量更新 → COMMIT_SUBGROUP → FINISH_STEP`，在更新第 2 个子组的半途中注入进程崩溃（造成部分张量已写、部分未写的撕裂状态），验证 `ROLLBACK_ACTIVE_SUBGROUP` 能否在保留 0/1 号已提交子组的前提下、比特级精确复原 2 号撕裂子组并续跑完成，最终与无故障参考执行**完全一致**；
3. **访问路径身份解析抗分配乱序不变式**：验证即便故障重启后初始化路径插入了额外的短命临时张量打乱了分配序号，BFS 访问路径依然能 100% 精准找回并复用原有的守护进程物理句柄。

<!-- example: anchor-fault-recovery-sim -->
```javascript
// 1. 集群 MTBF 缩尺与 Goodput 模型: 传统全量重载 vs Anchor 两层容错
function evaluateClusterGoodput({
  numGpus,
  singleGpuMtbfHours = 4000,       // 单卡平均无故障 4000 小时 (~5.5 个月)
  shallowFraction = 0.80,          // 假设 80% 为浅故障 (HBM 完好), 20% 为深故障
  tradCkptIntervalSec = 1800,      // 传统每 30 分钟保存一次 Checkpoint
  tradCkptBlockSec = 35,           // 传统保存阻塞耗时
  tradEngineInitSec = 18,          // 进程与分布式运行时重启耗时
  tradStateLoadSec = 120,          // 千卡大参数从存储全量重载权重+优化器耗时
  anchorIpcRemapSec = 0.02,        // Anchor IPC 重映射耗时 (毫秒级)
  anchorUndoSec = 0.15,            // Anchor 单子组 Undo 回滚耗时
  anchorDeepCkptIntervalSec = 7200,// 有 Anchor 吸收浅故障后，深故障远端持久化可放宽至 2 小时
  anchorDeepCkptBlockSec = 10,     // 低频异步深故障 Checkpoint 的少量同步屏障开销
  anchorNormalOverhead = 0.02,     // Anchor 常态 2% 步时开销
}) {
  const clusterMtbfSec = (singleGpuMtbfHours * 3600) / numGpus;

  // 传统故障无关系统: 所有中断都要付出 init + full_load + 平均半个 ckpt 周期的进度丢失
  const tradCkptTaxPerMtbf = (clusterMtbfSec / tradCkptIntervalSec) * tradCkptBlockSec;
  const tradRecoveryPerFault = tradEngineInitSec + tradStateLoadSec + tradCkptIntervalSec / 2;
  const tradGoodput = clusterMtbfSec / (clusterMtbfSec + tradCkptTaxPerMtbf + tradRecoveryPerFault);

  // Anchor 两层容错: 浅故障免重载、几乎零进度丢失; 深故障回退到低频远端 Checkpoint
  const shallowRecovery = tradEngineInitSec + anchorIpcRemapSec + anchorUndoSec;
  const deepRecovery = tradEngineInitSec + tradStateLoadSec + anchorDeepCkptIntervalSec / 2;
  const anchorAvgRecovery = shallowFraction * shallowRecovery + (1 - shallowFraction) * deepRecovery;
  const anchorCkptTaxPerMtbf = (clusterMtbfSec / anchorDeepCkptIntervalSec) * anchorDeepCkptBlockSec;
  const anchorRawGoodput = clusterMtbfSec / (clusterMtbfSec + anchorCkptTaxPerMtbf + anchorAvgRecovery);
  const anchorEffectiveGoodput = anchorRawGoodput * (1 - anchorNormalOverhead);

  return {
    numGpus,
    clusterMtbfMin: Number((clusterMtbfSec / 60).toFixed(1)),
    tradGoodputPct: Number((tradGoodput * 100).toFixed(2)),
    anchorGoodputPct: Number((anchorEffectiveGoodput * 100).toFixed(2)),
    goodputGainPctPts: Number(((anchorEffectiveGoodput - tradGoodput) * 100).toFixed(2)),
  };
}

// 2. Anchor 守护进程模型: 含命名张量池 + ZeRO-3 子组 Undo 日志状态机 (对应 ds_tool.py)
class AnchorDaemonSim {
  constructor() {
    this.tensorNamedStore = new Map(); // "group:access_path" -> Float64Array (模拟驻留 HBM)
    this.stepStore = new Map();        // subGroupId -> committed step count
    this.journal = {
      inflight: false,
      activeSubGroup: null,
      nextSubGroup: 0,
      totalSubgroups: 0,
      activeBackupTensors: new Map(),
      activeBackupStep: null,
    };
    this.reuseHits = 0;
  }

  allocOrReuse(fullName, initialValues) {
    if (this.tensorNamedStore.has(fullName)) {
      this.reuseHits += 1;
      return { reused: true, buffer: this.tensorNamedStore.get(fullName) };
    }
    const buf = Float64Array.from(initialValues);
    this.tensorNamedStore.set(fullName, buf);
    return { reused: false, buffer: buf };
  }

  zero3BeginStep(totalSubgroups) {
    this.journal.inflight = true;
    this.journal.totalSubgroups = totalSubgroups;
  }

  zero3BeginSubgroup(subGroupId, fullNames) {
    this.journal.activeSubGroup = subGroupId;
    this.journal.nextSubGroup = subGroupId;
    this.journal.activeBackupTensors = new Map();
    for (const name of fullNames) {
      this.journal.activeBackupTensors.set(name, Float64Array.from(this.tensorNamedStore.get(name)));
    }
    this.journal.activeBackupStep = this.stepStore.get(subGroupId) ?? 0;
  }

  zero3CommitSubgroup(subGroupId, newStep) {
    this.stepStore.set(subGroupId, newStep);
    this.journal.activeSubGroup = null;
    this.journal.activeBackupTensors.clear();
    this.journal.activeBackupStep = null;
    this.journal.nextSubGroup = subGroupId + 1;
  }

  zero3RollbackActiveSubgroup() {
    const sg = this.journal.activeSubGroup;
    if (sg !== null) {
      for (const [name, backup] of this.journal.activeBackupTensors.entries()) {
        this.tensorNamedStore.get(name).set(backup);
      }
      this.stepStore.set(sg, this.journal.activeBackupStep);
      this.journal.nextSubGroup = sg;
      this.journal.activeSubGroup = null;
      this.journal.activeBackupTensors.clear();
      this.journal.activeBackupStep = null;
    }
    return { ...this.journal };
  }

  zero3FinishStep() {
    this.journal.inflight = false;
    this.journal.activeSubGroup = null;
    this.journal.nextSubGroup = 0;
    this.journal.activeBackupTensors.clear();
  }
}

// 3. BFS 访问路径解析 (模拟 tool.py 中脱离分配序号的确定性命名)
function resolveAccessPathsBfs(rootScope, placeholderSet) {
  const queue = Object.entries(rootScope).map(([k, v]) => [v, k]);
  const visited = new Set();
  const resolved = new Map(); // placeholder -> access_path
  while (queue.length > 0) {
    const [obj, path] = queue.shift();
    if (!obj || typeof obj !== 'object' || visited.has(obj)) continue;
    visited.add(obj);
    if (placeholderSet.has(obj)) {
      resolved.set(obj, path);
      continue;
    }
    if (Array.isArray(obj)) {
      obj.forEach((v, idx) => queue.push([v, `${path}[${idx}]`]));
    } else {
      for (const [k, v] of Object.entries(obj)) {
        queue.push([v, `${path}.${k}`]);
      }
    }
  }
  return resolved;
}

// 运行 1: 4 档集群规模的 MTBF 与 Goodput 演进
const goodputScaling = [64, 512, 2048, 8192].map(numGpus => evaluateClusterGoodput({ numGpus }));

// 运行 2: 注入第 2 子组中途撕裂崩溃 -> 验证 Anchor 恢复后与无故障参考比特级一致
function runOptimizerStepWithCrash({ injectCrashAtSubgroup = null }) {
  const daemon = new AnchorDaemonSim();
  const subgroups = [
    ['zero3:sg[0].weight', 'zero3:sg[0].exp_avg'],
    ['zero3:sg[1].weight', 'zero3:sg[1].exp_avg'],
    ['zero3:sg[2].weight', 'zero3:sg[2].exp_avg'],
    ['zero3:sg[3].weight', 'zero3:sg[3].exp_avg'],
  ];
  const grads = [0.25, -0.5, 0.75, -0.125];

  // 首次初始化分配到守护进程 HBM
  subgroups.forEach((names, idx) => {
    daemon.allocOrReuse(names[0], [1.0 + idx, 2.0 + idx]);
    daemon.allocOrReuse(names[1], [0.1 * idx, 0.2 * idx]);
  });

  const applySubgroupUpdate = (sgId, tearMidway = false) => {
    const [wName, mName] = subgroups[sgId];
    const w = daemon.tensorNamedStore.get(wName);
    const m = daemon.tensorNamedStore.get(mName);
    const g = grads[sgId];
    // 先原地改写权重 w
    for (let i = 0; i < w.length; i += 1) w[i] -= 0.1 * g;
    if (tearMidway) throw new Error(`SHALLOW_CRASH_MID_SUBGROUP_${sgId}`);
    // 再原地改写动量 m
    for (let i = 0; i < m.length; i += 1) m[i] = 0.9 * m[i] + 0.1 * g;
  };

  daemon.zero3BeginStep(subgroups.length);
  try {
    for (let sg = 0; sg < subgroups.length; sg += 1) {
      daemon.zero3BeginSubgroup(sg, subgroups[sg]);
      applySubgroupUpdate(sg, sg === injectCrashAtSubgroup);
      daemon.zero3CommitSubgroup(sg, 1);
    }
    daemon.zero3FinishStep();
  } catch (err) {
    // 模拟 Worker 重启: 通过 IPC 全部复用现有显存，查日志回滚撕裂子组并续跑
    subgroups.forEach(names => {
      daemon.allocOrReuse(names[0], [0, 0]);
      daemon.allocOrReuse(names[1], [0, 0]);
    });
    const j = daemon.zero3RollbackActiveSubgroup();
    for (let sg = j.nextSubGroup; sg < j.totalSubgroups; sg += 1) {
      daemon.zero3BeginSubgroup(sg, subgroups[sg]);
      applySubgroupUpdate(sg, false);
      daemon.zero3CommitSubgroup(sg, 1);
    }
    daemon.zero3FinishStep();
  }

  return {
    reuseHits: daemon.reuseHits,
    inflightAfter: daemon.journal.inflight,
    finalWeights: subgroups.map(([wName]) => Array.from(daemon.tensorNamedStore.get(wName))),
    finalMoments: subgroups.map(([, mName]) => Array.from(daemon.tensorNamedStore.get(mName))),
    steps: subgroups.map((_, sg) => daemon.stepStore.get(sg)),
  };
}

const cleanRun = runOptimizerStepWithCrash({ injectCrashAtSubgroup: null });
const crashedAndRecoveredRun = runOptimizerStepWithCrash({ injectCrashAtSubgroup: 2 });

// 运行 3: 验证 BFS 访问路径在重启分配顺序被打乱 (插入无关临时张量) 时仍保持 100% 确定性映射
const pW0 = { tag: 'placeholder_w0' };
const pW1 = { tag: 'placeholder_w1' };
const pTemp = { tag: 'ephemeral_scratch' }; // 仅作为局部临时对象，未挂入模型图
const firstRunPaths = resolveAccessPathsBfs(
  { model: { layers: [{ proj: pW0 }, { proj: pW1 }] } },
  new Set([pW0, pW1, pTemp]),
);
// 重启时故意调换构造顺序并分配多个临时张量
const rW1 = { tag: 'restarted_w1' };
const rW0 = { tag: 'restarted_w0' };
const restartedPaths = resolveAccessPathsBfs(
  { model: { layers: [{ proj: rW0 }, { proj: rW1 }] } },
  new Set([rW1, rW0]),
);
```

算例输出直接量化了 Anchor 在超大规模集群中的架构价值：

- **万卡集群的 Goodput 分水岭**：在 64 卡小规模集群（整网 MTBF 约 62.5 小时）下，故障罕见，Anchor 的 2% 常态步时开销使其有效算力（`97.53%`）略低于传统方案（`97.65%`）；但随着规模扩大到 512、2,048 直至 **8,192 卡**（单卡 MTBF 4,000 小时 → 整网 MTBF 骤降至 **`29.3 分钟`**），传统故障无关 Checkpoint 的有效算力被高频全量重载和重算损耗拉低至 **`62.11%`**，而 Anchor 吸收 80% 浅故障的两层容错依然保住 **`68.29%`** 的有效算力（净增 **`+6.18` 个百分点**，相当于凭空多出约 **506 张 GPU 的持续有效算力**）。
- **子组 Undo 日志的比特级精确一致**：在 `crashedAndRecoveredRun` 中，第 2 号子组在权重刚原地写完、动量尚未更新的撕裂瞬间发生崩溃；重启后全部 8 个张量（`reuseHits = 8`）直接命中守护进程 IPC 句柄零加载复用，`zero3RollbackActiveSubgroup` 精准回滚第 2 号撕裂子组而不触碰已提交的 0/1 号子组，续跑结束后全部权重、动量与 step 计数与无故障参考 `cleanRun` **比特级完全一致**。
- **访问路径解耦分配顺序**：无论重启后张量构造顺序如何颠倒、或中途创建多少未挂载的短命临时张量，BFS 始终为第 0/1 层投影权重解析出完全相同的稳定标识 `model.layers[0].proj` 与 `model.layers[1].proj`。

## 六、工程落地边界与两层容错设计启示

把 Anchor 的思想引入生产级大模型训练与推理平台时，有四条边界必须清晰划定：

1. **它不是持久化 Checkpoint 的替代品，而是最外层的“高速减震器”**：一旦发生深故障（GPU ECC/Xid 致命错误、驱动挂起、宿主机重启或守护进程自身 OOM/崩溃），驻留 HBM 的字节同样会丢失。生产部署必须与低频异步远端持久化 Checkpoint 联用，由 Anchor 吃掉高频浅故障、由远端存储兜底低频深故障。
2. **打破状态重载墙之后，冷启动瓶颈立刻转向 `engine_init`**：如第四节 DeepSpeed 与 vLLM 拆解数据所示，当 `load_seconds` 被压成 `5–12 ms` 后，恢复总时长中剩下的 `12–17 s`（训练）与 `5–13 s`（推理）几乎全部来自 Python 导入、CUDA 上下文创建、CUDA Graph 捕获与 NCCL 通信域重建。要进一步把恢复压进真正的亚秒级，需要将 Anchor 的“显存所有权解耦”与热备进程池（Pre-warmed Worker）或运行时上下文驻留技术结合。
3. **IPC 隔离与 HBM 生命周期防泄漏**：为确保 `cudaIpcGetMemHandle` 安全导出，受管分配作用域内临时关闭了 PyTorch 缓存分配器，因此在作用域内部应避免频繁创建海量碎片小张量；同时，因为物理显存归属于独立常驻守护进程，作业正常结束或被调度器永久驱逐时，必须由外层编排器可靠触发守护进程退出（源码中的 `EXIT` RPC 或 `af` 清理钩子），防止孤儿守护进程长期锁死整卡 HBM。
4. **多租户安全与跨卡拓扑约束**：GPU 原生 IPC 句柄仅限同机、同物理 GPU 上拥有对应权限的进程重映射，因此在多租户容器集群中需通过 UNIX Domain Socket 文件权限与命名空间严格隔离不同租户的守护进程，防止跨租户显存越权映射。

> **证据与适用边界说明**：文中引用的 `60.7%`（推理）与 `26.6%`（训练）平均恢复降幅、Qwen3-235B 推理 `143.78 s → 27.85 s` 来自 SOSP ’26 论文摘要；DeepSpeed（Llama-3.2-1B/3B、Qwen3-1.7B）与 vLLM（Qwen3-8B/14B/32B）各分项耗时、吞吐与显存开销均直接取自作者公开复现仓库 `github.com/thustorage/Anchor` 中 A800-SXM4-80GB 实测汇总表（`ds_fault_summary.csv`、`ds_e2e_summary.csv`、`ds_overhead_summary.csv`、`vllm_e2e_summary.csv`、`vllm_overhead_summary.csv`）。本文内嵌 JavaScript 脚本仅在 CPU 上验证 MTBF/Goodput 解析模型、子组 Undo 状态机安全不变式与 BFS 路径解析逻辑，不涉及真实 GPU CUDA/HIP IPC 驱动调用。

## 参考资料

1. Haoyi Ma, Shiwei Gao, Youmin Chen, Junrong Huang, Youyou Lu, Jiwu Shu. *Anchor: Mitigating GPU Shallow Disruptions with Decoupled Memory*. Proceedings of the 32nd ACM Symposium on Operating Systems Principles (SOSP ’26), 2026（DOI: [10.1145/3830418.3843892](https://doi.org/10.1145/3830418.3843892)）。
2. Tsinghua Storage Research Group. *Anchor SOSP 2026 Artifact Repository*（DeepSpeed / vLLM / PyTorch / AMD ROCm 源码与评测数据集）：[github.com/thustorage/Anchor](https://github.com/thustorage/Anchor)。
3. Jayashree Mohan, Amar Phanishayee, Vijay Chidambaram. *CheckFreq: Frequent, Fine-Grained DNN Checkpointing*. USENIX FAST 2021。
4. NVIDIA Corporation. *CUDA Runtime API: Interprocess Communication (`cudaIpcGetMemHandle` / `cudaIpcOpenMemHandle`)*：[docs.nvidia.com/cuda/cuda-runtime-api](https://docs.nvidia.com/cuda/cuda-runtime-api/)。
