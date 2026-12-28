# VeXact 与强化学习 TIM 诊断新文独立复核

- 日期：2026-12-13。对象：`_posts/2026-12-13-vexact-rl-training-inference-mismatch.md`。
- 一手核对：完整核对 [arXiv:2605.14220v2](https://arxiv.org/html/2605.14220v2) 的 §1–§2（公式 1、Table 1、Figure 1）、§3 VeXact 构造与 `Qwen3-30B-A3B MoE` REINFORCE 崩溃对照（Figure 2）、§4.1 Recomputation 与 Bypass 失效机理（公式 2–5、Figure 3–5、`17.3%` 错向更新验证）、§4.2 事后修正消融（公式 6–7、Figure 6）及 §6 异步 RL 局限讨论。

## 内容核对要点

1. 跨篇呼应紧密：把本博客在推理侧讲过的 `LLM-42`（动态批处理浮点非确定性）与训练侧讲过的 `RLHF/GRPO`、`TensorHub` 无缝衔接起来，回答了“推理算子差那 1 ULP 到了 RL 训练里到底有什么后果”。
2. 机理剖析到位：清晰区分了为什么 Recomputation 会让常规 `ppo_kl`（$$K_1/K_3$$）监控失明并诱发正负优势偏斜，以及为什么 Bypass 明明换对了分母却因分子梯度跑在训练器数值地形上导致 `17.3%` 的 Token 更新方向反号。
3. 工程边界克制：如实标注论文评测集中在数学推理数据集（DAPO / Sanity-Test-R1D-1.5B / GSM8K / AIME 2024），并提醒读者把数值失配（TIM）与异步 RL 的策略版本落后（Staleness）拆开治理。

## 已执行 CPU 检查

- `node scripts/reviews/vexact-tim-examples.mjs` 通过：
  - 验证首轮权重未动但存在 $$\delta_t = -0.95$$ 尖刺时，`k3RecompMean === 0`（监控失明）而 `k3CorrSum > 0.3` 且零中心损失贡献偏移非零；
  - 验证 VeXact 对齐态（$$\delta_t = 0$$）下 Recomputation、Bypass 与 `TIS+SRS` 损失精确相等；
  - 验证正向单点尖刺场景（$$\delta_t = +0.95$$，$$r_{\mathrm{corr}} \approx 2.59 > \tau_{\mathrm{tok}} = 1.5$$）触发 Token 级 TIS 截断（`truncatedTokens === 1`）并显著压低损失尖峰，同时核验未饱和区间内 `TIS` 精确还原采样分母目标（误差 `< 1e-5`）以及高累积失配轨迹被序列门控准确拒绝。

## 未实测范围

未在本地运行 VeRL / VeXact、FSDP 或 vLLM 的多卡 MoE 强化学习训练。
