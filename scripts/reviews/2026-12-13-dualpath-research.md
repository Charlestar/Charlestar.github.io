# DualPath：研究与写作交接

- 日期：2026-12-13；正文：`_posts/2026-12-15-dualpath-agentic-kv-cache-storage-bandwidth.md`。
- 用途：核对北京大学、清华大学与 DeepSeek 联合发表的 DualPath 论文在多轮 Agent 推理下的 I/O 瓶颈量化、双路径 KV 加载数据流、无瓶颈 P/D 节点配比闭式推导、以计算网卡为中心的硬件虚拟通道 QoS 隔离、双层自适应调度以及三款模型实测边界。
- 一手材料：Yongtong Wu, Shaoyuan Chen, Yinmin Zhong 等，[arXiv:2602.21548v2](https://arxiv.org/abs/2602.21548v2)（2026-02-26，HTML 全文：[arxiv.org/html/2602.21548v2](https://arxiv.org/html/2602.21548v2)）。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| 生产多轮 Agent 轨迹统计（64K 集平均 157 轮、平均上下文 32,721 token、单轮追加 429 token、生成 176 token，命中率 98.7%）与缓存计算比（Table 1：DS V3.2 660B 13–36 GB/PFLOP、均值约 22，高于 DS V3 的 4.8–5.8；Qwen2.5-32B FP16 达 117–267）；Ampere→Blackwell I/O 算力比降 14.4× | §2.2、§3、Table 1、Table 2 | 归因于作者采集的生产编码/RL Agent 轨迹与标准 FP8/FP16 KV 体积核算。 |
| 双路径加载（PE Read Path + DE Read Path，`PE/DE DRAM Buffer`，存储交互用 `Full Block`、逐层流式用 `Layer Block`） | §4.1、Figure 4 | DE Read Path 下 Prefill 仅需将少量未命中新增 KV 回传 `DE Buffer` 合并，Decode 启动前整批 H2D 后释放 DRAM。 |
| 无瓶颈 P/D 比闭式定理：$$\frac{s}{g-s} \le \frac{P}{D} \le \min\left\{\frac{g-2s}{s}, \frac{g-s}{2s}, \frac{M/(Bs)-3}{2}\right\}$$；每卡 1 引擎（共 $$Pg$$ 个 PE、$$Dg$$ 个 DE、$$PDg^2$$ 对），在常见 $$g > 3s$$ 拓扑下写约束 $$(g-s)/(2s)$$ 比读约束 $$(g-2s)/s$$ 更紧；在 $$(g=8, s=1, Bs\approx 50\text{ GB/s}, M\approx 500\text{ GB/s})$$ 下得 $$1/7 \le P/D \le 7/2$$ | §4.2 公式 (1)–(9) | 假设每卡 1 引擎、GPU–CNIC 同 PCIe Switch、负载均衡且存储读打满。 |
| CNIC-Centric 流量管理器：所有进出 GPU HBM 的 KV 流量（含本机 H2D/D2H）均经配对 CNIC RDMA Write；IB 虚拟通道（高优 99% WRR 保集合通信，低优 1% 防饿死 + 空闲抢占；RoCE 对应 TC/DSCP）；RDMA 用户态 MMIO 提交 `~1 μs` vs `cudaMemcpyAsync` `5–7 μs` | §5.1–§5.2 | 依赖独立高速计算网与网卡/交换机硬件队列 QoS 支持。 |
| 双层调度：引擎间 PE 三桶分级（$$\alpha, \beta$$，优先短读盘队列 $$C_2$$ 防 SNIC 断流）、DE 两阶段（跨组最小总 `tok`，组内按 $$\text{tok}_e + \text{len}(r) \le Z$$ 低载优先最小 `seq`、高载回退最小 `tok`，其中 $$Z = 1.05\times$$ 平均预期 token）与短 `read_q` 选路；引擎内按计算配额对 `bsz` 二分查找执行 Chunked Prefill 消除 DP Attention 同步气泡 | §6.1（Algorithm 1）、§6.2 | 当前单条请求整单走一侧读取，单请求双侧切分留作未来工作；正文 JS 算例 DE 选择简化为 Phase 1 最小 `tok`。 |
| 实测（每机 8×Hopper + 8×400G IB CNIC + 1×400G 无 DRAM 缓存 3FS SNIC）：离线 JCT 在 DS 660B（`2P4D`，6 张 SNIC / 单 PE `3×`）最高 `1.87×` 并贴近零 I/O Oracle，DS 27B（`1P1D`，仅 2 张 SNIC / 单 PE 至多 `2×`）最高 `1.78×`；在线服务（`TTFT <= 4 s, TPOT <= 50 ms`）平均吞吐提升 `1.96×` | §7.1–§7.4 | 作者在自研 FlashMLA/DeepGEMM/DeepEP 栈上相对同栈单路径 Basic 的公平对照报告。 |

原创 CPU 算例：`scripts/reviews/dualpath-examples.mjs` 直接提取正文 `dualpath-bandwidth-and-scheduler` 运行，将闭式公式 (9) 与 6 条物理链路流量方程（PE/DE CNIC 读写 + PE/DE 半双工 DRAM）在 7 组边界内外的 `P/D` 配比上逐一交叉核验，验证 `2P4D` 下 `100 -> 300 GB/s` 存储带宽池化、三桶调度优先级与回退、以及二分查找 Chunked Prefill 与线性穷举真值一致。未运行 3FS 或 InfiniBand 硬件集群。
