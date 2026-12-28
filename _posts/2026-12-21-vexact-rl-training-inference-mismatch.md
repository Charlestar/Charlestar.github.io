---
layout: post
title: "VeXact 与强化学习 TIM 诊断：当采样引擎与训练引擎算出不同概率，MoE RL 为什么会崩溃"
subtitle: "用零失配基线剥离训练–推理数值偏差，拆解 Recomputation 与 Bypass 的双双失效机理，以及 TIS + 修正比拒绝采样如何对齐梯度"
date: 2026-12-21
last_modified_at: 2026-12-28
author: iStar
catalog: true
series: distributed-training
series_order: 140
technology_year: 2026
mathjax: true
tags: [分布式训练, MoE, LLM推理]
---

在前面的 [RLHF/GRPO 系统数据流]({% post_url 2026-08-20-rlhf-grpo-system-dataflow %}) 与 [TensorHub 权重分发]({% post_url 2026-11-25-tensorhub-rl-weight-transfer %}) 文章中，我们看到现代大模型强化学习（RL）普遍采用“**训推分离**”架构：一边用 `vLLM` 或 `SGLang` 高吞吐采样轨迹（Rollout），另一边把采样好的序列交给 `FSDP` 或 `Megatron-LM` 计算策略梯度并更新权重。

在算法公式里，只要刚同步完同一份模型参数 $$\theta_{\mathrm{old}}$$，采样引擎与训练引擎面对同一条输入序列理应算出完全相同的 Token 概率。然而在真实工程中，两边挂着两套截然不同的算子栈与并行切分（例如推理侧用 [FlashInfer]({% post_url 2026-08-17-flashinfer-deep-dive %})、split-KV 解码与动态连续批处理，训练侧用固定形状反向兼容算子），有限精度浮点非结合律（参见 [LLM-42 确定性推理]({% post_url 2026-12-08-llm-42-deterministic-inference-verified-speculation %})）会让两边对**同一份权重、同一条句子里的同一个 Token 算出不同的对数概率**——这一现象被称为**训练–推理失配（Training–Inference Mismatch，简称 TIM）**。

过去一年里，每当线上 MoE 强化学习跑到几百步突然出现奖励断崖式崩盘，团队往往分不清到底是学习率太大、奖励函数被钻了空子、异步策略陈旧（Staleness），还是底层数值失配在作祟。字节跳动与弗吉尼亚大学团队在 2026 年发表的 [Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference](https://arxiv.org/abs/2605.14220)（`arXiv:2605.14220v2`，开源项目 [verl-project/vexact](https://github.com/verl-project/vexact)）造出了一把干净的“手术刀”——**与 FSDP 比特级对齐的零失配采样引擎 VeXact**，首次在严格控制变量的条件下证明：**哪怕完全没有异步延迟和超参失误，单凭底层算子的微小数值失配，就足以独立把一个 30B MoE 模型的强化学习彻底搞崩**。

本文按“**TIM 的数值长相 → VeXact 如何证明 TIM 独立致崩 → 为什么现有的重算（Recomputation）和直传（Bypass）两种模式都会翻车 → 线上事后补偿补丁的正确组合**”逐层讲透。

## 一、同一份权重下的两套概率：均值看似无害，极值足以翻盘

先把问题写成最干净的数学定义（论文 [§2 公式 (1)](https://arxiv.org/html/2605.14220v2)）。给定提示词 $$x$$ 与采样引擎生成的回答序列 $$y = (a_1, \dots, a_T)$$，记前缀状态为 $$s_t = (x, y_{<t})$$。在**完全相同的模型权重快照**下，训练引擎重算出的对数概率与采样引擎生成时的对数概率之差定义为：

$$
\delta_t = \log \pi_{\mathrm{old}}^{\mathrm{train}}(a_t \mid s_t) - \log \pi_{\mathrm{old}}^{\mathrm{rollout}}(a_t \mid s_t)
$$

在理想的精确同策略（On-policy）实现里，$$\delta_t$$ 应当恒等于 `0`；正如我们在 [LLM-42 确定性推理]({% post_url 2026-12-08-llm-42-deterministic-inference-verified-speculation %}) 中剖析过的那样，只要两边使用的算子实现、分块尺寸或归约树顺序不同，$$\delta_t$$ 就会偏离零。

这种偏离有多大？论文 Table 1 追踪了同一份 `Qwen3-8B`（BF16）权重在一道 AIME-2024 数学题上贪婪采样出的一句普通英文 `"The problem states that there exist real numbers"`：

- 绝大多数位置上，两边的对数概率相差极小（`0.000`、`0.001`、`-0.008`）；
- 但偏偏在连词 `"that"` 这个位置，采样侧算出 $$\log \pi_{\mathrm{rollout}} = -0.694$$，训练侧却算出 $$\log \pi_{\mathrm{train}} = -0.827$$（$$\delta_t = -0.133$$）——更要命的是，此时训练侧词表里的 Top-1 候选其实已经翻转成了标点加换行符 `":\n\n"`（$$\log \pi = -0.577$$）！也就是说，如果按训练侧自己的数值路径走，这句话压根不会往后接 `"that"`。

进一步统计整个 `Qwen3-1.7B` GRPO 训练过程中每个批次的 $$\lvert \delta_t \rvert$$（论文图 1）会看到一个极易麻痹工程师的现象：**批次平均 $$\lvert \delta_t \rvert$$ 全程都非常小，但几乎每个批次里都会冒出几个极端离群 Token，其 $$\lvert \delta_t \rvert$$ 最高逼近 `1.0`**——折算成概率比值 $$\exp(\delta_t)$$，意味着两边对同一个已采样动作的概率评估相差接近 **2.72 倍**！对于需要不断把微小优势放大几百步的强化学习而言，这些尖刺就是埋在梯度里的定时炸弹。

## 二、VeXact 零失配基线：隔离证明 TIM 足以独立搞崩 MoE 训练

为什么以前很难实锤“就是 TIM 导致了崩盘”？因为在常规 PPO/GRPO 训练里，一个批次要分成多个 mini-step 反复更新，这里面同时混杂着策略走远带来的离策略漂移（Off-policy Drift）、比率裁剪（Clipping）和各种稳定化技巧。

为了把 TIM 单独拎出来审问，作者在 VeRL 框架之上构建了轻量级零失配采样引擎 **VeXact**（论文 [§3.1](https://arxiv.org/html/2605.14220v2)），从根源上消灭了两类数值差异：

1. **统一模型与算子实现**：采样侧与 FSDP 训练侧共享完全相同的 HuggingFace 模型结构，并在 FSDP 初始化时注册同一套算子；
2. **全链路批不变确定性内核**：实现批不变的 RMSNorm、批量矩阵乘以及**批不变融合 MoE 算子（Batch-Invariant Fused MoE）**，并在注意力层显式关闭 split-KV 切分，锁死归约顺序；同时通过集成 [Chunked Prefill]({% post_url 2026-02-05-chunked-prefill-long-prompt-scheduling %})、[CUDA Graph]({% post_url 2026-01-30-cuda-graph-llm-serving-static-replay %})、[流水线并行]({% post_url 2026-04-23-pipeline-parallel-microbatch-1f1b %}) 与带抢占回退的乐观 KV 分配，保住可实用的 RL 训练吞吐。

接着，论文在最干净的单步同策略 **REINFORCE** 设置下（每个采样批次只做一次梯度更新，完全没有 PPO 多步漂移和裁剪干扰），将常规非精确采样引擎（vLLM）与 VeXact 做了背靠背对照（论文 §3.2 图 2）：

| 实验模型与数据集 | 采样引擎 | 训练奖励演化轨迹 | AIME 2024 验证集准确率 | 诊断结论 |
| --- | --- | --- | --- | --- |
| **Qwen3-30B-A3B MoE**（DAPO 训练） | vLLM（存在 TIM） | 前 280 步升至 `0.574`，随后**崩盘跌至 `0.255`** | 从峰值 `0.293` **暴跌至 `0.067`** | MoE 动态门控对数值扰动极度敏感，TIM 单独触发全局崩溃 |
| **Qwen3-30B-A3B MoE**（DAPO 训练） | **VeXact（$$\delta_t = 0$$）** | 全程平稳上升至 **`0.753`** | 持续爬升至 **`0.534`**（约 8× 于崩溃组） | 消除 TIM 后，完全相同的超参与随机种子全程稳定收敛 |

这组对照把悬案彻底钉死了：两组实验唯一的区别就是“$$\delta_t$$ 是否为零”。特别是对包含稀疏专家门控的 MoE 模型而言，采样与训练之间一丁点浮点偏移就可能在临界位置触发不同的专家路由倾向，进而引发梯度范数剧烈震荡并迅速演变为不可逆的策略崩塌。

## 三、深度拆解：为什么 PPO/GRPO 里的“重算”和“直传”都会翻车？

既然在 PPO 和 GRPO 中需要用到旧策略概率 $$\pi_{\mathrm{old}}$$ 做重要性采样分母：

$$
\mathcal{L}_{\mathrm{ppo}}(r_{\mathrm{ppo}}, A_t) = -\min\bigl(r_{\mathrm{ppo}} A_t,\; \operatorname{clip}(r_{\mathrm{ppo}}, 1 - \epsilon, 1 + \epsilon) A_t\bigr)
$$

工程框架里通常有两种现成写法来获取分母 $$\pi_{\mathrm{old}}$$：

1. **训练侧重算（Recomputation）**：不信采样端传来的概率，训练端在更新前先用自己的算子重跑一遍前向算出 $$\pi_{\mathrm{old}}^{\mathrm{train}}$$，令比率 $$r_{\mathrm{ppo}}^{\mathrm{train}} = \frac{\pi_\theta^{\mathrm{train}}}{\pi_{\mathrm{old}}^{\mathrm{train}}}$$；
2. **采样侧直传（Bypass）**：直接把采样端生成时顺手记下的 $$\pi_{\mathrm{old}}^{\mathrm{rollout}}$$ 传给训练端当分母，令比率 $$r_{\mathrm{ppo}}^{\mathrm{rollout}} = \frac{\pi_\theta^{\mathrm{train}}}{\pi_{\mathrm{old}}^{\mathrm{rollout}}}$$。

很多工程师直觉上觉得：“*重算保证了分子分母同源，直传忠实记录了真实采样分布，总有一个是对的吧？*” 论文 [§4.1](https://arxiv.org/html/2605.14220v2) 在 `Qwen3-1.7B` GRPO 上的实验却浇了一盆冷水：**VeXact 全程把训练奖励稳在 `0.93` 左右，而 vLLM 的 Recomputation 和 Bypass 双双翻车**——重算模式先跌到 `0.40`，短暂回光返照后在第 1665 步彻底归零崩溃；直传模式也一路滑落到 `0.40` 左右半死不活。

两者的死因完全不同，且极具启发性：

### 1. Recomputation 的死因：KL 报警器彻底失明 + 优势符号偏斜

在重算模式下，分母用的是 $$\pi_{\mathrm{old}}^{\mathrm{train}}$$，而不是真正吐出这条样本的行为分布 $$\pi_{\mathrm{old}}^{\mathrm{rollout}}$$。这会引发两个严重后果：

- **常规 KL 监控指标在崩盘前期完全失明**：训练中常用的比率 KL 估计器（如 $$K_1(r) = -\log r$$ 与无偏非负的 $$K_3(r) = (r - 1) - \log r$$）代入的是 $$r_{\mathrm{ppo}}^{\mathrm{train}}$$。因为在第一个 mini-step 刚开始时分子分母都是训练器自己算的（$$r_{\mathrm{ppo}}^{\mathrm{train}} = 1$$），**哪怕训练和采样早已严重错位、前 700 步奖励已经跌去一半，面板上的 $$K_1$$ 和 $$K_3$$ 曲线依然平得像死水一样（图 4a），根本不会提前报警！**
- **零中心损失贡献按正负优势发生系统性偏斜**：考察未裁剪 Token 的零中心损失项（公式 5）：

$$
C(r_{\mathrm{ppo}}) = -(r_{\mathrm{ppo}} - 1) A_t
$$

在没有 TIM 的 VeXact 下，用训练分母和采样分母算出的 $$C(r)$$ 完全重合；但在存在 TIM 的重算模式下，分母偷换成了 $$\pi_{\mathrm{old}}^{\mathrm{train}}$$，实验（图 5c）观察到正优势样本与负优势样本的损失贡献发生了明显的**不对称分离**（负优势 Token 出现了系统性正向偏移）。换句话说，优化器每一步都在被一股带有符号偏见的假重要性权重往沟里带。

### 2. Bypass 的死因：分母对了，但梯度优化在“错误的数值地形”上

那为什么把真实采样概率放进分母的 **Bypass 模式**也退化了？看一眼它的比率就恍然大悟了：

$$
r_{\mathrm{ppo}}^{\mathrm{rollout}} = \frac{\pi_\theta^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\mathrm{old}}^{\mathrm{rollout}}(a_t \mid s_t)}
$$

虽然分母忠实反映了采样器，但**分子 $$\pi_\theta^{\mathrm{train}}$$ 以及反向传播求导的 $$\nabla_\theta \log \pi_\theta^{\mathrm{train}}$$ 依然运行在训练引擎的数值地形上**！

首先，哪怕权重一动没动（$$\theta = \theta_{\mathrm{old}}$$），初始比率就已经不是 1，而是 $$\exp(\delta_t)$$——数值毛刺直接变成了虚假的初始策略偏移；更致命的是，优化器沿着训练引擎的数值梯度去调整权重，专门迎合甚至放大了训练侧前向路径里的数值怪癖，等把新权重 $$\theta$$ 同步回采样引擎时，这些更新根本无法转化为采样侧预期的概率变化！论文做了一个极其直观的验证：在 GSM8K 前 10 步更新前后复测历史轨迹在采样侧的概率变化，发现 **Bypass 模式下竟有 17.3% 的 Token 概率更新方向与其优势函数正负号完全相反**（本该提高概率的好动作反而被压低了），而在 VeXact 下这一错向比例严格为 **0%**。

## 四、线上事后补偿之道：修正比 `r_corr` 序列拒绝 + Token 级截断重要性采样

如果团队受限于超大规模集群吞吐压力，暂时无法把采样端全部替换成批不变确定性算子、必须继续使用高速非精确推理引擎，能不能用算法层面的事后补丁把训练救回来？

论文 [§4.2](https://arxiv.org/html/2605.14220v2) 以 VeXact 为黄金标尺，系统消融了事后修正机制。首先定义衡量同一旧权重下训推系统级错位的**修正比（Correction Ratio）**：

$$
r_{\mathrm{corr}, t} = \frac{\pi_{\mathrm{old}}^{\mathrm{train}}(a_t \mid s_t)}{\pi_{\mathrm{old}}^{\mathrm{rollout}}(a_t \mid s_t)} = \exp(\delta_t)
$$

注意一条非常关键的代数关系：重算比率乘上修正比，恰好就还原出了相对于真实采样分布的比率：

$$
r_{\mathrm{ppo}, t}^{\mathrm{train}} \cdot r_{\mathrm{corr}, t} = \frac{\pi_\theta^{\mathrm{train}}}{\pi_{\mathrm{old}}^{\mathrm{train}}} \cdot \frac{\pi_{\mathrm{old}}^{\mathrm{train}}}{\pi_{\mathrm{old}}^{\mathrm{rollout}}} = r_{\mathrm{ppo}, t}^{\mathrm{rollout}}
$$

消融实验（图 6）得出了三条可以直接写进 RL 框架配置指南的实战结论：

1. **序列级拒绝采样（Sequence Rejection）必须锚定 $$r_{\mathrm{corr}}$$ 而非 $$r_{\mathrm{ppo}}$$**：如果要剔除整条失配过大的脏轨迹（$$\sum_{t=1}^T K_3(q_t) > \tau_{\mathrm{seq}}$$），门控信号 $$q_t$$ 选用 $$r_{\mathrm{corr}, t}$$ 显著优于选用 $$r_{\mathrm{ppo}, t}^{\mathrm{rollout}}$$。因为 $$r_{\mathrm{corr}}$$ 纯粹度量“训练与采样在起跑线上的硬件数值错位”，而 $$r_{\mathrm{ppo}}$$ 把正常的策略学习步幅也混了进去，容易误杀高价值的正常更新样本。
2. **Token 级截断重要性采样（TIS）+ 基于 $$r_{\mathrm{corr}}$$ 的序列拒绝双层联防最逼近 VeXact**：

   $$
   \mathcal{L}_{\mathrm{TIS+SRS}} = \mathbf{1}\!\left[\sum_{t=1}^{T} K_3(r_{\mathrm{corr}, t}) \le \tau_{\mathrm{seq}}\right] \sum_{t=1}^{T} \min(r_{\mathrm{corr}, t},\, \tau_{\mathrm{tok}})\,\mathcal{L}_{\mathrm{ppo}}\!\left(r_{\mathrm{ppo}, t}^{\mathrm{train}}, A_t\right)
   $$

   这一组合之所以奏效，是因为 TIM 同时在两个尺度上作案：局部单个 Token 的 $$\lvert \delta_t \rvert \approx 1.0$$ 尖刺靠外层 $$\min(r_{\mathrm{corr}, t}, \tau_{\mathrm{tok}})$$ 既完成了从训练分母向真实采样分母的换元、又削平了极端权重爆炸；而整条轨迹多步温和漂移的累积污染，则由外层基于 $$r_{\mathrm{corr}}$$ 的序列指示函数一票否决（选用 $$K_1$$ 或 $$K_3$$ 聚合差异不大，非负凸函数 $$K_3$$ 更稳健）。
3. **事后补丁不是银弹，且不能与异步策略陈旧度混为一谈**：事后拒绝只能丢掉已经花算力采出来的样本（损失一部分有效探索信号），且截断阈值 $$\tau_{\mathrm{tok}}, \tau_{\mathrm{seq}}$$ 若没有 VeXact 这样的零失配参考极难盲调；此外在异步 RL 流水线中，“策略版本落后（Staleness）”与“算子数值失配（TIM）”是两类机理完全不同的离策略源——能治陈旧度的 PPO 裁剪治不了 TIM，必须分开诊断。

下面这段可在本地 CPU 上直接运行的 JavaScript 诊断算例，完整复现了：(1) 权重刚同步完（$$\theta = \theta_{\mathrm{old}}$$）时，为什么 Recomputation 的 $$K_3$$ 监控恒为 0 彻底漏报 TIM，而 Bypass 在第 0 步就产生非零虚假比率偏移；(2) 双层 `TIS + r_corr 序列拒绝` 如何在正向单点毛刺（$$\delta_t = +0.95$$，$$r_{\mathrm{corr}} \approx 2.59 > \tau_{\mathrm{tok}} = 1.5$$）上触发 Token 级截断、在整条高漂移轨迹上触发序列拒绝，并在零失配轨迹上与 VeXact 严格一致。

<!-- example: vexact-tim-diagnostics -->
```javascript
// PPO 比率 KL 估计器 (Schulman 2020) 与裁剪代理损失
const k3Estimator = r => (r - 1) - Math.log(r); // 恒 >= 0，仅当 r === 1 时为 0

function ppoClippedLoss(ratio, advantage, eps = 0.2) {
  const unclipped = ratio * advantage;
  const clipped = Math.max(1 - eps, Math.min(1 + eps, ratio)) * advantage;
  return -Math.min(unclipped, clipped);
}

function zeroCenteredContribution(ratio, advantage) {
  return -(ratio - 1) * advantage;
}

// 诊断给定轨迹在当前策略与旧权重下的 Recomputation、Bypass 及 TIS+SRS 行为
function diagnoseTrajectory({
  rolloutOldLogProbs,
  trainerOldLogProbs,
  trainerCurrLogProbs,
  advantages,
  tauTok = 1.5,
  tauSeq = 0.25,
  eps = 0.2,
}) {
  const T = rolloutOldLogProbs.length;
  let k3RecompSum = 0;
  let k3BypassSum = 0;
  let k3CorrSum = 0;
  let recompLoss = 0;
  let bypassLoss = 0;
  let tisInnerLoss = 0;
  let uncappedIsLoss = 0;
  let truncatedTokens = 0;
  let skewDiffSum = 0;

  for (let t = 0; t < T; t += 1) {
    const delta = trainerOldLogProbs[t] - rolloutOldLogProbs[t];
    const rCorr = Math.exp(delta); // pi_old^train / pi_old^rollout
    const rTrain = Math.exp(trainerCurrLogProbs[t] - trainerOldLogProbs[t]);
    const rRollout = Math.exp(trainerCurrLogProbs[t] - rolloutOldLogProbs[t]);
    const adv = advantages[t];

    k3RecompSum += k3Estimator(rTrain);
    k3BypassSum += k3Estimator(rRollout);
    k3CorrSum += k3Estimator(rCorr);

    const tokenPpoLoss = ppoClippedLoss(rTrain, adv, eps);
    recompLoss += tokenPpoLoss;
    bypassLoss += ppoClippedLoss(rRollout, adv, eps);
    uncappedIsLoss += rCorr * tokenPpoLoss;
    if (rCorr > tauTok) truncatedTokens += 1;
    tisInnerLoss += Math.min(rCorr, tauTok) * tokenPpoLoss;

    // 比较训练分母与采样分母下的零中心损失贡献偏移
    skewDiffSum += zeroCenteredContribution(rTrain, adv) - zeroCenteredContribution(rRollout, adv);
  }

  const sequenceAccepted = k3CorrSum <= tauSeq;
  return {
    k3RecompMean: Number((k3RecompSum / T).toFixed(5)),
    k3BypassMean: Number((k3BypassSum / T).toFixed(5)),
    k3CorrSum: Number(k3CorrSum.toFixed(5)),
    sequenceAccepted,
    truncatedTokens,
    recompLoss: Number(recompLoss.toFixed(5)),
    bypassLoss: Number(bypassLoss.toFixed(5)),
    uncappedIsLoss: Number(uncappedIsLoss.toFixed(5)),
    tisSrsLoss: sequenceAccepted ? Number(tisInnerLoss.toFixed(5)) : 0,
    skewDiffSum: Number(skewDiffSum.toFixed(5)),
  };
}

// 场景 A：刚同步完权重（第 1 个 mini-step，curr === trainerOld），但第 3 个 token 存在 delta = -0.95 的 TIM 尖刺
const rolloutOld = [-0.28, -0.06, -0.31, -0.69];
const trainerOldSpike = [-0.28, -0.06, -0.31, -1.64]; // delta = [0, 0, 0, -0.95]
const advs = [1.2, 0.8, -0.9, -1.5];

// 第 0 步快照：Recomputation 的 K3 监控完全为 0（失明），而 Bypass K3 与零中心损失偏移已显著非零
const step0Blindness = diagnoseTrajectory({
  rolloutOldLogProbs: rolloutOld,
  trainerOldLogProbs: trainerOldSpike,
  trainerCurrLogProbs: trainerOldSpike,
  advantages: advs,
});

// 场景 B：VeXact 零失配轨迹（rolloutOld === trainerOld）下，三种模式严格等价且 100% 通过序列门控
const vexactAligned = diagnoseTrajectory({
  rolloutOldLogProbs: rolloutOld,
  trainerOldLogProbs: rolloutOld,
  trainerCurrLogProbs: [-0.26, -0.05, -0.33, -0.65],
  advantages: advs,
});

// 场景 C：整条轨迹普遍存在系统级数值漂移 -> 累积 K3(r_corr) 超出 tauSeq 被 TIS+SRS 整条拒绝归零
const severeDriftRejected = diagnoseTrajectory({
  rolloutOldLogProbs: [-0.30, -0.40, -0.50, -0.60],
  trainerOldLogProbs: [-0.85, -0.95, -1.10, -1.25],
  trainerCurrLogProbs: [-0.80, -0.92, -1.05, -1.20],
  advantages: advs,
  tauSeq: 0.25,
});

// 场景 D：正向单点尖刺（第 3 个 token delta = +0.95 => r_corr ≈ 2.59 > tauTok = 1.5），
// 在序列门控允许保留轨迹（tauSeq = 1.0）时，触发 Token 级 TIS 截断以压平极端权重
const positiveSpikeClipped = diagnoseTrajectory({
  rolloutOldLogProbs: [-0.28, -0.06, -0.31, -1.64],
  trainerOldLogProbs: [-0.28, -0.06, -0.31, -0.69], // delta = [0, 0, 0, +0.95]
  trainerCurrLogProbs: [-0.26, -0.05, -0.33, -0.65],
  advantages: advs,
  tauTok: 1.5,
  tauSeq: 1.0,
});
```

从 `step0Blindness` 可以一眼看穿为什么线上只盯 `ppo_kl` 抓不住 TIM 崩盘前兆：权重还没更新时，`k3RecompMean` 精准等于 **`0`**（训练器自己跟自己比当然零散度），可实际上采样侧与训练侧已经产生了显著的 `k3CorrSum` 与 `skewDiffSum`；在 `positiveSpikeClipped` 中，单个正向尖刺（$$\delta_t = +0.95$$、$$r_{\mathrm{corr}} \approx 2.59$$）被 Token 级截断 $$\min(r_{\mathrm{corr}}, 1.5)$$ 精准削平，避免未截断重要性权重放大损失尖峰；而在 `vexactAligned` 零失配参考下，所有修正项自然退化为 `1`，重算、直传与 `TIS+SRS` 损失分毫不差地收敛到同一个真值。

## 五、给 RL 后训练基础设施团队的落地建议与边界

把 VeXact 的诊断结论放进实际生产流水线，可以按以下三步建立防线：

1. **常态化监控 `delta_t` 与 `K3(r_corr)`，别再只盯 `K3(r_ppo)`**：哪怕不改一行算子，也应当在每个训练批次里同时保留采样侧传来的 `rollout_log_probs` 与训练侧首轮算出的 `trainer_old_log_probs`，实时监控批次均值/最大值 $$\lvert \delta_t \rvert$$ 以及 $$K_3(r_{\mathrm{corr}})$$——这是区分“算法超参问题”与“底层算子失配”最便宜的听诊器。
2. **小规模准备一档零失配诊断模式（类 VeXact）**：在引入新 MoE 模型架构、切换 FP8/FP16 低精度路径或升级推理引擎版本时，用批不变算子 + 统一前向跑一轮短程零失配对照，标定正常收敛曲线与过滤阈值。
3. **高速非精确采样模式下优先启用 `TIS + r_corr 序列拒绝`**：当线上大规模 Rollout 必须优先保吞吐（或像 [LLM-42]({% post_url 2026-12-08-llm-42-deterministic-inference-verified-speculation %}) / 新一代树归约批不变内核那样尚未全栈统一训练与推理算子）时，用基于 $$r_{\mathrm{corr}}$$ 的双粒度修正替代裸跑 Recomputation 或 Bypass。

> **证据与适用边界说明**：论文实验主要在数学推理数据集（DAPO、Sanity-Test-R1D-1.5B、GSM8K，以 AIME 2024 为验证集）及 `Qwen3-1.7B` / `Qwen3-30B-A3B MoE` + FSDP 设置下完成；文中引用的 `0.534` vs `0.067` 验证集奖励对比、`17.3%` 错向更新占比及 GRPO 曲线均归因于原作者报告，更广泛的代码生成与多轮工具调用 RL 任务仍有待进一步扩展评测。本文内嵌 JavaScript 脚本仅在 CPU 上验证公式 (1)–(7) 的代数性质、KL 监控盲区与双层门控过滤行为，不涉及真实 FSDP/vLLM GPU 训练。

## 参考资料

1. Tianle Zhong, Neiwen Ling, Yifan Pi, Zijun Wei, Tianshu Yu, Geoffrey Fox, Peng Wu, Xiao Yu. *Diagnosing Training-Inference Mismatch in LLM Reinforcement Learning via a Zero-Mismatch Reference*. [arXiv:2605.14220v2](https://arxiv.org/abs/2605.14220v2)（2026-05-14 v1 / 2026-09-29 v2，HTML 全文：[arxiv.org/html/2605.14220v2](https://arxiv.org/html/2605.14220v2)）。
2. VeRL Project. *VeXact: Zero-Mismatch Dense/MoE Rollout Engine for VeRL*：[github.com/verl-project/vexact](https://github.com/verl-project/vexact)。
