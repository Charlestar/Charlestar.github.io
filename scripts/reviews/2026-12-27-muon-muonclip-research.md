# Muon 与 MuonClip（Moonlight + Kimi K2）：研究与写作交接

- 日期：2026-12-27；正文：`_posts/2026-12-27-muon-muonclip-matrix-orthogonalized-optimizer.md`。
- 用途：核对 Moonlight（`arXiv:2502.16982v1`）与 Kimi K2（`arXiv:2507.20534v2`）关于矩阵谱范数正交化优化器 Muon、5 步 BF16 五次 Newton–Schulz 迭代、解耦权重衰减与一致 RMS 对齐（Lemma 1 & Eq. 4）、ZeRO-1 Distributed Muon 显存/通信账本（Algorithm 1）、Scaling Law 与 Moonlight MoE 实测、SFT 优化器失配现象，以及 Kimi K2 万亿参数零尖峰的 MuonClip（QK-Clip）机制。
- 一手材料：
  1. Jingyuan Liu, Jianlin Su, Xingcheng Yao, ..., Xinyu Zhou, Zhilin Yang（Moonshot AI & UCLA），*Muon is Scalable for LLM Training*，`arXiv:2502.16982v1`（2025-02-24），[论文地址](https://arxiv.org/abs/2502.16982)，[开源仓库](https://github.com/MoonshotAI/Moonlight)。
  2. Kimi Team，*Kimi K2: Open Agentic Intelligence*，`arXiv:2507.20534v2`（2025-07-28 v1 / 2026-02-03 v2），[论文地址](https://arxiv.org/abs/2507.20534)。
  3. Keller Jordan 等，*Muon: An optimizer for hidden layers in neural networks*（2024），[技术博客](https://kellerjordan.github.io/posts/muon/)。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| 谱范数最速下降与 5 步 BF16 五次 Newton–Schulz（`a=3.4445, b=-4.7750, c=2.0315`，$$\mu=0.95$$，奇异值快速落入 $$\approx [0.7, 1.3]$$，10 步无额外 Loss 收益）；Moonlight §3.4 平方归一化 SVD 熵（除以 $$\log n$$，取值 $$[0, 1]$$）在 `> 90%` 权重矩阵上高于 AdamW（MoE 路由器最显著） | Moonlight §2.1–§2.2、§3.4 | 仅用于 2D 隐藏层线性矩阵；Embedding、LM Head、RMSNorm、1D 偏置仍用 AdamW。 |
| 两大缩放补丁：解耦权重衰减（防过训练 `800M / 100B` 区间范数越过 BF16 高精度区）+ Lemma 1 / Eq. (4) 一致更新 RMS 修正 `0.2 * sqrt(max(A, B))`（消除形状依赖并匹配 AdamW 的 `0.2–0.4` RMS 以直接复用超参） | Moonlight §2.2 Lemma 1、Eq. (4) | 依赖满秩假设下的理论 RMS 估计。 |
| ZeRO-1 Distributed Muon（Algorithm 1）：仅维护 1 份动量状态（优化器矩缓冲显存降 50%；若计入 4B FP32 master weights 的 `12P` 口径则 `12P -> 8P` 降 33.3%），增加一次 BF16 DP Gather 重构完整 2D 矩阵，按论文 FP32 AllGather 口径总通信比严格在 `(1, 1.25]`（BF16 AllGather `6B` 基线下为 `≤ 1.33×`；TP 时叠加一次局部 BF16 TP Gather），Newton–Schulz 约占步时 1–3% | Moonlight §2.3 Algorithm 1 | 小模型或极低带宽跨机互联下通信占比相对提高。 |
| Scaling Law 与 Moonlight MoE 实测：`399M–1.5B` 稠密计算最优前沿 `2.506 C^{-0.052}` vs AdamW `2.608 C^{-0.054}`（约 `52%` FLOPs 即 ~2× 计算效率）；Moonlight（2.24B 激活 / 15.29B 非嵌入总参，含嵌入 3B/16B，5.7T Tokens）在 `1.2T` 严格对照 `Moonlight-A` 于 Table 4 的 11 项基准中 10 项领先（HumanEval `37.2` vs `29.3`，MATH `19.8` vs `16.1`，C-Eval `59.9` vs `57.2`，仅 BBH `43.2` vs `45.3` 略低）；5.7T 达 MMLU `70.0` / HumanEval `48.1` / MATH `45.3` | Moonlight §3.2–§3.3、Table 2–5 | 诚实标注 §3.5（Table 6–7）SFT 优化器失配现象：AdamW 预训练基座（Qwen2.5-7B）换 Muon 做 SFT 略逊于 AdamW SFT（GSM8K `85.8` vs `89.8`）。 |
| Kimi K2（1.04T 总参 / 32B 激活 MoE，384 专家 Top-8，61 层 MLA，15.5T Tokens）与 MuonClip（QK-Clip）：先在中等规模 MoE（9B 激活 / 53B 总参，Fig. 2 Left）vanilla Muon 中观测到最大注意力 Logit 破 1,000，故 1.04T Kimi K2 全程从头启用 MuonClip（$$\tau = 100$$，Fig. 2 Right）；后置逐头按 $$\gamma_h = \min(1, \tau / S_{\max}^h)$$ 缩放越界头权重，MLA 下对 $$W_{qc}^h, W_{kc}^h$$ 乘 $$\sqrt{\gamma_h}$$、对头专属 RoPE Query $$W_{qr}^h$$ 乘完整 $$\gamma_h$$、仅共享低秩主干与共享 $$k^R$$ 不动；全程零 Loss Spike，前 70k 步仅 12.7% 头触发，约 30% 进度后全部自然低于 100 彻底休眠；0.5B/3B MoE 消融证实即使 $$\tau = 30$$ 亦无 Loss 退化 | Kimi K2 `arXiv:2507.20534v2` §2.1、Algorithm 1、Fig. 2 | 明确界定 QK-Clip 是叠加在 Muon 之上的注意力稳态护栏，而非 Newton–Schulz 本体修改；区分 9B/53B 试验与 1.04T 正式训练。 |

原创 CPU 算例：`scripts/reviews/muon-muonclip-examples.mjs` 直接提取正文 `muon-ns-and-muonclip` 运行，通过纯 JS 独立 Jacobi 对称特征分解核验 `[50, 12, 3, 1]` 病态动量经 5 步五次 Newton–Schulz 后的奇异值收束与 Moonlight §3.4 平方归一化 SVD 熵跃升（`0.1707 -> 0.9760`）、长宽矩阵转置对称性、`[4, 4]` 与 `[4, 8]` 的 Lemma 1 未缩放 $$\sqrt{2}$$ 偏差与 `0.2 * sqrt(max(A, B))` 对齐、ZeRO-1 `0.5×` 显存 / `1.25×` 通信上界账本，以及 QK-Clip（$$\tau = 100$$）精确压回越界头且零扰动安全头。未运行真实 BF16 Tensor Core 或大规模集群训练。
