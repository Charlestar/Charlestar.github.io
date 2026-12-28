# LLM-42：研究与写作交接

- 日期：2026-12-08；正文：`_posts/2026-12-08-llm-42-deterministic-inference-verified-speculation.md`。
- 用途：核对 SOSP 2026 论文 LLM-42 对动态批处理下推理非确定性的归因、批不变算子代价实测、四条核心观察（O1–O4）、Decode–Verify–Rollback（DVR）+ 分组验证机制、全链路位置不变封堵及实验边界。
- 一手材料：Raja Gond, Aditya K Kamath, Ramachandran Ramjee, Ashish Panwar，[arXiv:2601.17768v2](https://arxiv.org/abs/2601.17768v2)（2026-01-30，SOSP 2026 录用；HTML 全文：[arxiv.org/html/2601.17768v2](https://arxiv.org/html/2601.17768v2)）；代码仓库 [microsoft/llm-42](https://github.com/microsoft/llm-42)。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| 批不变算子单算子减速（FFN down-proj 527→194 TFLOP/s，-63%；RMSNorm Python 7×、Triton 最高 50% 慢于 SGLang CUDA） | §2.3 | 论文在 Llama-3.1-8B / H100 上对比 SGLang 原生 CUDA / cuBLAS 与 Triton 批不变实现。 |
| 批不变路线的“全局税”（10 非确定请求 845 tok/s，+1 非确定 931 tok/s，+1 确定性暴跌 56% 至 ~415 tok/s） | §2.3、§5 | 体现连坐同批次非确定请求的机制性开销。 |
| O1–O4 观察与算子位置不变性分类（cuBLAS GEMM、FA3 `num_splits=1`、RMSNorm、Multimem/Tree AllReduce 位置不变；Ring AllReduce 既不批不变也不位置不变） | §3、Table 2 | 位置不变性前提是锁定总验证批次形状（含 dummy padding）。 |
| DVR 提交保证（固定窗口 $W = 1$ 锚点 + $W-1$ 候选，全匹配推进 $W$ 个、每轮至少提交 `matched + 1 >= 1` 个确定 token）与**全匹配时仍必须覆盖 KV Cache** | §4.1–§4.2、Fig. 8 | 不覆盖快路径 KV 会保留隐性浮点漂移，导致后续长距离分叉。 |
| 单请求验证窗口剪刀差（小窗口 0.75 ms/tok vs 512 token 0.05 ms/tok 降 15×；窗口 32→256 回滚重算从 6.81% 升至 46.41%）与分组验证（`8×32`/`8×64`） | §4.3 | 分组验证在并发不足时需补 dummy 请求维持固定形状。 |
| 全链路封堵：FA3 `num_splits=1`、CUDA 13.0+ Multimem/NVLS（或固定通道 Tree AllReduce）、复用 SGLang 引入的带种子 Gumbel-Max `multinomial_with_seed` | §4.4 | 保证在同一模型权重、硬件架构与算子版本下比特级一致，不承诺跨卡型号等价。 |
| 核心评测（4×H100 PCIe 节点、SGLang `0.5.3rc0`、仅单模型 `Llama-3.1-8B-Instruct`）：1/11 混合吞吐 911 vs 415 vs 931 tok/s；10% 确定性离线快 33%–48%；100% 确定性回滚率 ShareGPT 0.32%、ArXiv 10.97%（3351 次 / 4096 请求）；在线 18 QPS SGLang-Det P50 10.6 s / P99 71.1 s vs Non-Det 2.84 s / 17.4 s | §5 | 全部归因于原作者实验报告；论文指出受限于 PCIe 平台无 NVLink/NVLS，多卡并行评测留作未来工作；正文保留流式缓冲与高失配边界说明。 |

原创 CPU 算例：`scripts/reviews/llm-42-examples.mjs` 直接提取正文 `llm42-fp32-divergence` 与 `llm42-dvr-simulator` 代码运行，验证真实 FP32 `Math.fround` 下 split-K 与顺序累加触发 `token_B` / `token_A` 翻转、固定窗口（1 锚点 + `W-1` 候选、全匹配推进 `W`）下覆盖 KV 的跨批次一致轨迹与关闭覆盖时回滚截断后仍累积触发的漂移分叉反例、窗口 256 vs 32 的回滚浪费对比（235 vs 11），以及全失配对抗输入下的严格前向推进保证。未运行 SGLang 或 H100 GPU 节点。
