# VeXact 与强化学习 TIM 诊断：研究与写作交接

- 日期：2026-12-13；正文：`_posts/2026-12-21-vexact-rl-training-inference-mismatch.md`。
- 用途：核对字节跳动与弗吉尼亚大学联合发表的 VeXact 论文对大模型强化学习训练–推理失配（TIM）的形式化定义、零失配基线构造、MoE 单步 REINFORCE 独立崩溃因果证明、PPO/GRPO 下 Recomputation 与 Bypass 两种常规模式的双双失效机理，以及 `TIS + r_corr 序列拒绝` 事后补偿消融结论。
- 一手材料：Tianle Zhong, Neiwen Ling, Yifan Pi, Zijun Wei, Tianshu Yu, Geoffrey Fox, Peng Wu, Xiao Yu，[arXiv:2605.14220v2](https://arxiv.org/abs/2605.14220v2)（2026-05-14 v1 / 2026-09-29 v2，HTML 全文：[arxiv.org/html/2605.14220v2](https://arxiv.org/html/2605.14220v2)）；开源代码 [verl-project/vexact](https://github.com/verl-project/vexact)。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| TIM 定义 $$\delta_t = \log \pi_{\mathrm{old}}^{\mathrm{train}} - \log \pi_{\mathrm{old}}^{\mathrm{rollout}}$$；Table 1 `Qwen3-8B` BF16 在 AIME-2024 贪婪句子 `"that"` 处 $$\delta_t = -0.133$$ 且训练侧 Top-1 翻转为 `":\n\n"`（`-0.577`）；批次均值小但极值 $$\lvert \delta_t \rvert \approx 1.0$$ | §2 公式 (1)、Table 1、Figure 1 | 明确强调是在**完全相同模型权重快照**下的数值差异，先于具体 RL 目标（REINFORCE/PPO/GRPO）存在。 |
| VeXact 零失配采样引擎：统一 HF 模型与 FSDP 注册算子、批不变 RMSNorm / GEMM / Fused MoE、禁用 Attention KV splitting，并配合 Chunked Prefill、CUDA Graph、PP 与乐观 KV 分配保吞吐 | §3.1 | 定位为轻量可改写的零失配参考实现（代码体量接近 nano-vLLM）。 |
| 单步同策略 REINFORCE 因果隔离（`Qwen3-30B-A3B MoE` / DAPO / AIME 2024）：vLLM 采样在第 280 步后退化，训练/验证奖励从 `0.574 / 0.293` 跌至 `0.255 / 0.067`；VeXact 稳定升至 `0.753 / 0.534` | §3.2、Figure 2 | 排除 PPO 多步漂移与裁剪混杂，单独归因于 TIM。 |
| GRPO（`Qwen3-1.7B`）下 Recomputation 失效：前 700 步奖励从 `0.87` 跌至 `0.40` 期间 $$K_1/K_3$$ 保持平坦失明（后于 ~1665 步归零），零中心损失贡献 $$C(r) = -(r-1)A_t$$ 呈现按正负优势分离的系统性偏斜 | §4.1 公式 (2)–(5)、Figure 3–5 | $$K_1$$ 为有符号估计在批次内还会正负相消。 |
| GRPO 下 Bypass 失效：分子与反向梯度 $$\nabla_\theta \log \pi_\theta^{\mathrm{train}}$$ 仍落在训练侧数值地形，GSM8K 前 10 步验证中有 `17.3%` 的 Token 概率更新方向与优势符号相反（VeXact 为 `0%`） | §4.1 “Why bypass also fails” | 说明仅传回采样端分母不能消除分子端数值地形错位。 |
| 算法事后补偿消融：修正比 $$r_{\mathrm{corr}} = \pi_{\mathrm{old}}^{\mathrm{train}} / \pi_{\mathrm{old}}^{\mathrm{rollout}}$$ 驱动的序列拒绝优于 $$r_{\mathrm{ppo}}$$；联合 Token 级截断重要性采样（TIS）与 $$r_{\mathrm{corr}}$$ 序列拒绝最贴近 VeXact | §4.2 公式 (6)–(7)、Figure 6 | 事后补偿会丢弃已生成样本，且需与异步 RL 中的策略陈旧度（Staleness）区分治理；实验主要在数学推理集上完成。 |

原创 CPU 算例：`scripts/reviews/vexact-tim-examples.mjs` 直接提取正文 `vexact-tim-diagnostics` 运行，验证权重同步初态下 Recomputation `K3 === 0` 的监控盲区、VeXact 零失配下三种损失严格相等、正文正向单点尖刺场景（$$\delta_t = +0.95$$）下 Token 级 TIS 截断对未截断重要度权重的压平、未裁剪区域内 `TIS` 对真实采样分母目标的精确代数还原，以及累积失配轨迹拒绝。未运行 VeRL、FSDP 或 vLLM 多卡训练。
