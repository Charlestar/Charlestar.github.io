# DualPath 新文独立复核

- 日期：2026-12-13。对象：`_posts/2026-12-13-dualpath-agentic-kv-cache-storage-bandwidth.md`。
- 一手核对：完整核对 [arXiv:2602.21548v2](https://arxiv.org/html/2602.21548v2) 的 §1–§3 瓶颈分析（Table 1–2）、§4 双路径数据流与公式 (1)–(9) 无瓶颈推导、§5 CNIC-Centric 流量隔离与 `1 μs` vs `5–7 μs` 提交开销、§6 双层自适应调度（Algorithm 1 与二分计算配额）以及 §7 三模型离线/在线评测。

## 内容核对要点

1. 物理直觉与数学推导严密：准确解释了为什么 DeepSeek-V3.2 引入稀疏注意力后缓存计算比（13–36 GB/PFLOP）反而高于稠密注意力的 DeepSeek-V3（4.8–5.8 GB/PFLOP），并逐式核对了公式 (9) 在 $$g=8, s=1, Bs=50, M=500$$ 下由 DE CNIC 写与 DE DRAM 共同收紧上界至 $$7/2$$、由 PE CNIC 写收紧下界至 $$1/7$$。
2. 硬件机制阐述透彻：讲清了放弃 GDS / `cudaMemcpyAsync` 而连本机 H2D 都绕道配对 CNIC 的根本原因（GPU 缺乏 PCIe 硬件 QoS，需借用计算网 VL 99%:1% 硬件仲裁保护亚毫秒级集合通信突发）。
3. 工程适用边界明确：交代了物理双网与硬件队列 QoS 前提、高命中落盘负载适用条件，以及 `1.87×` / `1.96×` 归因于作者同栈 Basic 对照。

## 已执行 CPU 检查

- `node scripts/reviews/dualpath-examples.mjs` 通过：
  - 闭式无瓶颈区间与 6 条底层链路带宽不等式在 `1P7D`、`2P4D`、`1P2D`、`1P1D`、`7P2D`（全部通过）及越界点 `1P8D`、`4P1D`（全部拦截）上 100% 吻合；
  - 三桶调度器在 `C2` 优先、`C3` 回退、`C1` 全过载熔断及短队列选路上行为正确；
  - 引擎内二分查找 Chunked Prefill 切分点与线性穷举真值完全一致，配额利用率 `> 99%`。

## 未实测范围

未在本地运行 3FS 分布式文件系统、InfiniBand 虚拟通道硬件仲裁或 8×Hopper 多节点推理压测。
