# Muon 与 MuonClip 新文独立复核

- 日期：2026-12-27。对象：`_posts/2026-12-27-muon-muonclip-matrix-orthogonalized-optimizer.md`。
- 一手核对：核对 `arXiv:2502.16982v1`（Moonlight，2025-02-24）§2.1–§2.3（Lemma 1、Eq. 4、Algorithm 1）与 §3.2–§3.5（Table 2–7、平方归一化 SVD 熵与 SFT 失配消融），以及 `arXiv:2507.20534v2`（Kimi K2，2025-07 / 2026-02）§2.1 / Algorithm 1 / Fig. 2 关于中等规模 MoE（9B 激活 / 53B 总参）vanilla Muon Logit 破 1,000 与 1.04T Kimi K2 全程从头启用 MuonClip / QK-Clip（$$\tau = 100$$、MLA 非对称缩放、12.7% 触发率、~30% 后自然休眠、零 Loss Spike 与 0.5B/3B 消融）的一手论述。

## 内容核对要点

1. 历史归属严谨：`series_order: 115`、`technology_year: 2025`，严格位于 `distributed-training` 系列 `order=110 (2024)` Zero-Bubble PP 与 `order=120 (2026)` WAR 之间，同时清楚交代了 2024 原版、2025 Moonlight / Kimi K2 v1 与 2026 v2 的完整演进时间线。
2. 核心概念界限清晰：严格区分“Muon 本体（5 步 BF16 Newton–Schulz）”“Moonlight 缩放补丁（解耦权重衰减 + `0.2 * sqrt(max(A, B))` RMS 对齐）”与“Kimi K2 稳态护栏（逐头 QK-Clip）”，明确区分中等规模 9B/53B vanilla Muon 试验与 1.04T Kimi K2 从头启用 MuonClip，不将 QK-Clip 混淆为 Newton–Schulz 内部改动。
3. 工程陷阱诚实呈现：明确写入 Moonlight §3.5 的“AdamW 预训练 + Muon SFT 失配”实验数据与必须保留混合优化器的边界，避免误导读者盲目全量替换 AdamW。

## 已执行 CPU 检查

- `node scripts/reviews/muon-muonclip-examples.mjs` 通过：
  - 验证 `[50, 12, 3, 1]` 病态动量经 5 步五次 Newton–Schulz 后条件数大幅坍缩、奇异值收束且 Moonlight §3.4 平方归一化 SVD 熵由 `0.1707` 跃升至 `0.9760`（理论极值 `1.0`），并验证宽/高矩阵转置对称误差 `< 1e-12`；
  - 验证 `[4, 4]` 与 `[4, 8]` 未缩放更新 RMS 比值精确匹配 Lemma 1 预测的 $$\sqrt{2}$$，乘上 `0.2 * sqrt(max(A, B))` 后完全对齐于 `0.1575`；
  - 验证 ZeRO-1 优化器状态 `0.5×` 与通信上界 `1.25×` 账本，以及 QK-Clip（$$\tau = 100$$）精确压回越界头（`250 -> 100`, `1024 -> 100`）且对 `S_max = 64` 安全头零扰动。

## 未实测范围

未在本地运行 BF16 Tensor Core GEMM、Moonlight 开源训练脚本、Megatron-LM 多机分布式通信或万亿参数 Kimi K2 集群训练。
