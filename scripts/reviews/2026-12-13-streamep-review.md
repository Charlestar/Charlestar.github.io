# StreamEP 新文独立复核

- 日期：2026-12-13。对象：`_posts/2026-12-18-streamep-barrier-free-moe-decoding.md`。
- 一手核对：完整核对 SOSP 2026 论文 [StreamEP 作者版 PDF](https://seojinpark.net/downloads/sosp26-streamep.pdf)（DOI: `10.1145/3830418.3843869`）摘要、§1–§2（Table 1–2 与公式 1）、§3 无栅栏流式组批直觉、§4.1–§4.6 StreamInfer 四大组件（含 Algorithm 1 逐行伪代码）以及 `16×L40S` / `16×A100` 评测结论。

## 内容核对要点

1. 系列衔接自然：作为 `moe-communication` 系列首篇 2026 文章，与前序 DeepEP、Wide EP、EPLB 形成清晰的硬件分层互补——前序讲超算级 SM90+/NVLink 专网，本篇讲广谱 A100/L40S + 200G 共享网络如何仅靠原生 NCCL 破局。
2. 核心算法无失真还原：完整保留 Algorithm 1 中的 `Next(l, t)` 交替链（`attn -> expert -> next attn`）、指数衰减 $$\delta^k$$ 以及最关键的近期排空记忆项 $$\sum_{i=1}^B D_i[l', t']$$，准确解释了为何缺少该项会导致刚排空的波峰下游被误判为冷区。
3. 工程边界客观：明确标注 StreamEP 针对高吞吐解码（批量生成、RL 采样、高并发服务），不夸大其在 `batch_size = 1` 极低并发或顶配 NVL72 专网上的普适替代性。

## 已执行 CPU 检查

- `node scripts/reviews/streamep-examples.mjs` 通过：
  - 验证 §2.2 公式 (1) 在 4 组计算/通信比下的理论 TBO 上界、75% 通信占比时的 `1.33×` 封顶，以及“偶发慢边被吸收”理想上界模型（`meanCommMs = 3.5625 ms`、`32 tok/ms` / `4.0×`，正文明确区分于多机实测 `1.7×`）；
  - 验证每步新增 2 个入口 Token 时三策略的 10 步轨迹：`FLFS` 发生严格活锁（始终困在第 0 阶，深层完成 `0` Token，平均批 `2.4`），`MTFS` 先推走 stage 4 的 28 个 Token 导致 stage 3 遗留碎片（仅完成 `28` Token，平均批 `22`，收尾分裂为两段 18 Token 残波），而 `DEFRAG` 在第 0 步借 `Q[4]` 前瞻将深层双分片波峰（`18 + 28 = 46` Token）合流送达终点（平均批 `24.6`），再于第 7–9 步借近期排空记忆 $$D_i$$ 把新入场请求顺势聚拢进 stage 2 的 22 Token 推进波峰；
  - 独立单步对照验证：当下游刚排空 36 个 Token 时，启用 $$D_i$$ 历史的 `DEFRAG` 正确选中追赶波峰的第 3 阶，而 `MTFS` 与关闭 $$D_i$$ 的版本均错误跳回第 0 阶制造碎片。

## 未实测范围

未在本地运行 StreamInfer 源码、多节点 NCCL P2P 流或 `16×L40S` / `16×A100` 物理集群。
