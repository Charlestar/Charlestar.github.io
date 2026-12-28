---
layout: post
title: "LLM-42：用推测验证思路破解动态批处理下的大模型确定性推理"
subtitle: "为什么批不变算子会让全集群吞吐腰斩，以及快路径解码、分组固定形状验证与覆盖式 KV 同步如何把确定性做成按请求开启"
date: 2026-12-08
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: serving-scheduling
series_order: 100
technology_year: 2026
mathjax: true
tags: [推理调度, 推测解码, LLM推理]
---

在线上大模型推理服务中，有一个让算法评测、安全审计和强化学习排障团队反复头疼的现象：**明明把采样温度设为 `temperature = 0`（贪婪解码），把完全相同的 Prompt 发给同一组权重和同一张 GPU，两次拿到的回答却不一样**。

很多人第一反应会怀疑随机数种子或采样实现，但真正的根源藏在更底层的系统耦合里——**浮点数加法不满足结合律**，撞上了推理引擎赖以为生的 **[连续批处理（Continuous Batching）]({% post_url 2026-06-04-continuous-batching-iteration-level-scheduling %})**。此前业界给出的主流方案是把底层算子全部改写为“批不变算子（Batch-Invariant Kernels）”，但代价极高：哪怕线上只有 1% 的请求需要确定性，整个集群也要跟着掉速。

2026 年被 **SOSP 2026** 录用的 [LLM-42](https://arxiv.org/abs/2601.17768v2)（Microsoft Research 与华盛顿大学，`arXiv:2601.17768v2`）换了一条完全不同的路：**既然非确定性快路径绝大部分时间都能算出和确定性路径一样的 token，为什么不把它当成 [推测解码]({% post_url 2026-05-12-推测解码SpeculativeDecoding原理与实践 %}) 里的“草稿模型”，先全速解码，再定期用固定形状的并行前向做确定性校验？**

本文沿“**非确定性的物理根源 → 批不变算子的全局税 → LLM-42 的四条实证洞察 → DVR 状态机与分组验证 → 全链路封堵与实测边界**”展开拆解。

## 一、为什么 `temperature = 0` 仍然不确定的物理账

在实数域里，加法满足结合律，但 IEEE-754 有限精度浮点运算**不满足结合律**：

$$
\operatorname{fl}\bigl(\operatorname{fl}(a + b) + c\bigr) \neq \operatorname{fl}\bigl(a + \operatorname{fl}(b + c)\bigr)
$$

在单请求离线脚本里，只要输入形状不变，GPU 每次走相同的归约树，输出自然一致。可在线上服务中，动态批处理会把此时此刻恰好在线的所有请求动态拼成一个批次，总 token 数每一步都在变。为了吃满硬件算力，现代 GPU 算子都会**根据当前批次大小与形状动态切换并行归约策略**：

- **矩阵乘（GEMM）**：批次较小时启用 split-K 把归约维切给更多 SM 再二次汇总，批次大时改用不切分或不同 tile 尺寸；
- **注意力（Attention）**：根据并发请求数和上下文长度动态调整 split-KV 切分数；
- **归一化（RMSNorm）与多卡通信（Ring AllReduce）**：线程块归约树或跨卡通信切片边界随当前总长度变化。

于是，同一条请求上午和 3 个请求拼批、下午和 17 个请求拼批，中间激活值的最后几位浮点尾数就可能差 1 个 ULP。绝大多数时候这点误差掀不起波澜；可一旦某一步里排名前二的候选 token 的 logit 原本就咬得很紧，这 1 ULP 的微小偏移就足以让 `argmax` 翻盘——而自回归解码每一步都把上一步的输出喂回下一步，**1 个 token 走岔，后面整段文本就会迅速分道扬镳**。

下面这段可在 CPU 上直接执行的 JavaScript 算例使用真实的 IEEE-754 单精度舍入（`Math.fround`），对比了“按顺序累加”与“两路 split-K 分块再合并”在完全相同权重与激活下的点积结果：仅因累加顺序不同，两个本就接近的候选 logit 就会出现大小反转。

<!-- example: llm42-fp32-divergence -->
```javascript
const f32 = Math.fround;

// 顺序累加（模拟 batch 较大、不启用 split-K 的单段归约）
function dotSequentialF32(a, b) {
  let acc = f32(0);
  for (let i = 0; i < a.length; i += 1) {
    acc = f32(acc + f32(f32(a[i]) * f32(b[i])));
  }
  return acc;
}

// 两路 split-K 归约（模拟小 batch 下拆分 K 维再合并部分和）
function dotSplitKF32(a, b, splitIdx) {
  let left = f32(0);
  for (let i = 0; i < splitIdx; i += 1) {
    left = f32(left + f32(f32(a[i]) * f32(b[i])));
  }
  let right = f32(0);
  for (let i = splitIdx; i < a.length; i += 1) {
    right = f32(right + f32(f32(a[i]) * f32(b[i])));
  }
  return f32(left + right);
}

// 构造一组在 FP32 下对归约顺序敏感的隐藏状态与词表行向量
const hidden = [1e7, 1.0, 1.0, 1.0, 1.0, -1e7];
const tokenAWeight = [1.0, 0.25, 0.25, 0.25, 0.25, 1.0]; // 精确数学和 = 1.0
const tokenBWeight = [0.0, 0.125, 0.125, 0.125, 0.125, 0.0]; // 精确数学和 = 0.5

const logitsSeq = [
  dotSequentialF32(hidden, tokenAWeight),
  dotSequentialF32(hidden, tokenBWeight),
];
const logitsSplitK = [
  dotSplitKF32(hidden, tokenAWeight, 1),
  dotSplitKF32(hidden, tokenBWeight, 1),
];

const pickArgmax = arr => (arr[0] >= arr[1] ? 'token_A' : 'token_B');
const divergenceDemo = {
  logitsSeq,
  logitsSplitK,
  seqToken: pickArgmax(logitsSeq),
  splitKToken: pickArgmax(logitsSplitK),
};
```

在顺序累加路径里，大数 $$10^7$$ 先把四个 $$0.25$$ 吞进舍入误差，再减去 $$10^7$$ 后 `token_A` 的 logit 归零（`0.0 < 0.5`），选出了 `token_B`；而在两路 split-K 路径里，四个 $$0.25$$ 先和 $$-10^7$$ 在右侧累加或分块合并后结果不同，反而翻转出了 `token_A`。真实大模型的差异虽没这么极端，但在几十层 Transformer 的残差累积后，微小舍入差异触发临界 logit 翻转的机制完全相同。

### 为什么“批不变算子”太贵了？

为了根治上述问题，Thinking Machines Lab（He 等人，2025）提出**批不变算子（Batch-Invariant Kernels）**路线：把 GEMM、RMSNorm 和 Attention 统统重写为不随 batch size 改变归约顺序的固定算子。

这条路线的数学语义很干净，但在生产推理里会撞上两堵墙（论文 [§2.3](https://arxiv.org/html/2601.17768v2)）：

1. **单算子严重掉速**：禁用 split-K 和形状自适应分块后，Llama-3.1-8B 的 FFN down-projection 矩阵乘在 H100 上从 cuBLAS 的 **527 TFLOP/s** 骤降到 Triton 批不变实现的 **194 TFLOP/s**（下降 **63%**）；RMSNorm 的 Python 实现慢达 **7×**，即便是 Triton 版也比 SGLang 原生 CUDA 算子慢高达 **50%**。
2. **连坐全批次的“全局税”**：只要一个正在运行的连续批次里**混进了哪怕 1 条要求确定性的请求**，批不变路线就不得不把整个批次都切到慢算子上。论文在 SGLang 中做过一组极其直观的实验：10 条普通非确定性请求并发时总吞吐为 **845 tok/s**，加入第 11 条普通请求后吞吐升至 **931 tok/s**；但如果这第 11 条请求要求确定性，强行切到批不变算子会让整车 11 条请求的总吞吐**腰斩 56%，跌至约 415 tok/s**！

## 二、LLM-42 的四条核心观察（O1–O4）：换一种约束条件

LLM-42 的巧妙之处在于，它没有试图把批不变算子再手写优化 10%，而是反过来追问：**为了给指定请求提供比特级确定性，我们真的需要“整个集群所有算子都满足批不变”吗？** 论文 [§3](https://arxiv.org/html/2601.17768v2) 给出了四条改变游戏规则的观察：

- **O1（偏差罕见，但一旦分叉会迅速雪崩）**：在 ShareGPT + Llama-3.1-8B 实测中，只要前缀状态一致，快路径算出的 token 绝大多数时候都和确定性参考完全相同，首段连续匹配长度常达数百 token；只有极少数临界位置会发生翻转，但翻转后由于自回归输入变了，后续几乎立刻全面偏离。这正好符合“**高频命中、偶发回滚**”的推测执行画像。
- **O2（批不变过严，位置不变已足够）**：批不变要求 `batch_size = 1` 和 `batch_size = 64` 算出来一样；其实确定性验证真正需要的只是**位置不变性（Position-Invariance / 形状一致性）**——即**固定住验证批次的总形状**后，同一条请求放在批次里的第 0 槽还是第 7 槽，算出来完全一样。论文 Table 2 核查后发现，cuBLAS GEMM、关闭切分（`num_splits = 1`）的 [FlashAttention-3]({% post_url 2026-06-23-flashattention-3-hopper-asynchrony-fp8 %})、SGLang 原生 RMSNorm，以及基于硬件 NVLS/Multimem 或固定通道树的 AllReduce **天然满足位置不变性**！根本不需要重写为慢吞吞的批不变内核。
- **O3（Prefill 与 Decode 不必用同一套归约顺序）**：推理确定性只要求“同一条请求重跑多次，每个位置的归约过程都和上次一样”，并不要求 Prefill 阶段和 Decode 阶段采用相同的算子。Prefill 阶段只要避免跨请求任意拼批即可天然确定，Decode 阶段则只需交给固定形状的验证器来把关。
- **O4（按请求按需启用，拒绝全局税）**：真实服务流量里，往往只有基准评测、回归测试、金融/医疗审计、强化学习采样排障等子集需要严格确定性；大量开放对话请求完全不在乎 1 ULP 差异。把确定性做成每个请求的开关（`is_deterministic = True | False`），就能让非确定性流量零损耗全速跑。

## 三、Decode–Verify–Rollback（DVR）与分组验证

基于 O1–O4，LLM-42 构建了一套名为 **Decode–Verify–Rollback（DVR）** 的推理执行引擎，架构上神似 [推测解码]({% post_url 2026-05-12-推测解码SpeculativeDecoding原理与实践 %})，只不过这里的“草稿生成器”就是**处于动态批处理快路径下的原模型自己**：

```text
非确定性请求 ───────────────────────────────▶ [ 动态连续批处理 Fast Path ] ──▶ 直接输出
                                                    ▲          │
确定性请求 ──▶ 确定性 Prefill ──▶ 暂存候选 token ─────┘          │ 凑满 W-1 个候选（或遇 EOS 补齐到 W）
                                  ▲                             ▼
                                  │ 失配：回滚剩余候选与 KV   [ 固定形状分组验证器 Verifier ]
                                  └───────────────────────  1. 位置不变算子并行前向 W 步（1 锚点 + W-1 候选）
                                                            2. 用确定性 KV 覆盖快路径 KV！
                                                            3. 提交匹配前缀 + 确定位 v_k（全匹配推进 W 个）
```

拆开看，DVR 之所以既快又严格正确，依赖三个缺一不可的机制：

### 1. 提交规则与“必然前向推进”保证

在确定性 Prefill（或上一轮验证）产出已确定的锚点 token $$t_{\text{prev}}$$ 后，快路径会沿着动态批处理连续生成最多 $$W - 1$$ 个候选 token（如果提前遇到 EOS 结束符，则在验证前用 dummy token 把验证输入补齐到固定窗口长度 $$W$$，确保送进验证器的张量形状恒定）。随后，验证器把 $$1$$ 个已确定锚点与 $$W - 1$$ 个快路径候选拼成长度为 $$W$$ 的固定窗口，像执行一次小规模 Prefill 那样，**单次前向并行输出 $$W$$ 个确定性下一 token 预测**（对应论文 [§4.2](https://arxiv.org/html/2601.17768v2) Fig. 8）。

假设快路径生成的 $$W - 1$$ 个候选序列为 $$[c_0, c_1, \dots, c_{W-2}]$$，验证器输入长度为 $$W$$ 的序列 $$[t_{\text{prev}}, c_0, \dots, c_{W-2}]$$ 并并行产出 $$W$$ 个确定性预测 $$[v_0, v_1, \dots, v_{W-1}]$$（其中 $$v_i$$ 用于校验 $$c_i$$），找到第一个失配下标 $$k \in \{0, \dots, W - 2\}$$（若全部 $$W - 1$$ 个候选均匹配，则 $$k = W - 1$$）：

- 验证器一次性提交前 $$k$$ 个匹配的候选 token $$c_0, \dots, c_{k-1}$$；
- 紧接着，**直接追加提交验证器自己在第 $$k$$ 位算出的确定性 token $$v_k$$**（当 $$k < W - 1$$ 时替代失配的 $$c_k$$；当 $$k = W - 1$$ 时就是全匹配多赚来的奖励 token $$v_{W-1}$$，本轮合计向前推进 $$(W - 1) + 1 = W$$ 个新 token）；
- 如果发生了失配（$$k < W - 1$$），立即回滚丢弃 $$c_k, \dots, c_{W-2}$$ 及其对应的快路径 KV 槽位，并以刚提交的 $$v_k$$ 作为新的确定性锚点重新接入快路径解码。

这一提交规则带来了一个硬数学保证：**哪怕快路径第 0 个候选就猜错了（$$k = 0$$），每次验证也严格至少提交 1 个确定性 token（$$v_0$$）**，因此整个协议绝对不会死循环或活锁。

### 2. 极易踩坑的正确性不变量：全匹配时也必须覆盖 KV Cache！

初看 DVR，很容易冒出一个“优化冲动”：*既然窗口里的 $$W - 1$$ 个候选 token 全部和验证器对上了，那快路径刚刚算出来的 KV Cache 是不是直接留着用就行了？*

论文 [§4.2](https://arxiv.org/html/2601.17768v2) 给出了极其明确的否定回答：**即使 100% 匹配，验证器也必须用自己刚算出的确定性 KV 覆盖掉快路径写入的 KV Cache 条目！**

道理非常深刻：快路径虽然靠 `argmax` 选出了相同的离散 token ID，但它当时是在**任意大小的动态批次**下计算 K、V 投影的，因此写入显存的浮点 KV 向量与确定性验证器算出的 KV 向量之间，大概率仍存在微小的浮点尾数差异。如果不做覆盖，这些看不见的“隐性浮点漂移”就会留在显存里，随着序列变长，在几百步之后的注意力点积里逐渐放大，最终让两次完全相同的运行在某个后续窗口突然分叉——从而彻底击穿确定性承诺。

### 3. 窗口大小的两难与“分组验证（Grouped Verification）”

验证窗口 $$W$$ 该设多大？论文 [§4.3](https://arxiv.org/html/2601.17768v2) 在 H100 PCIe + Llama-3.1-8B 上测出了一组尖锐的剪刀差：

- **从算力效率看，验证批次越大越划算**：单条请求只验证极小窗口时，前向完全卡在显存带宽（memory-bound），每验证 1 个 token 要花约 **0.75 ms**；当一次验证的总 token 数拉到 **512** 时，矩阵乘进入计算密集区（compute-bound），每 token 验证耗时暴降 **15×** 至 **0.05 ms**。
- **从回滚浪费看，单请求窗口越小越划算**：如果只靠拉大单条请求的窗口来凑够 512 token，一旦窗口靠前位置发生 1 个 token 失配，后面几百个候选 token 全都白算！实测显示，单请求窗口从 32 拉大到 256，回滚重算比例从 **6.81%** 飙升到 **46.41%**（约 40% 的请求回滚率超过 50%）。

**分组验证（Grouped Verification）** 干净利落地化解了这个两难：验证器不再等单条请求攒 256 或 512 个 token，而是把 **$$G$$ 条确定性请求各自的小固定窗口 $$W$$ 拼成一个固定形状验证组**（例如 `8 条请求 × 32 token = 256` 或 `8 × 64 = 512`；不足 $$G$$ 条时用 dummy 请求补齐到固定形状，以守住位置不变性）。如此一来：

- 对硬件而言，每次验证都是 256–512 token 的高强度计算批，权重只读一次，彻底摊薄验证延迟；
- 对每条请求而言，回滚半径被牢牢锁死在 32–64 token，失配惩罚极低。

下面这段可执行 JavaScript 模拟器完整实现了 DVR 状态机，你可以在其中同时观察到三件事：(1) 即使快路径频繁出错，每次验证仍严格推进 ≥1 个确定性 token；(2) 关闭 KV 覆盖时，即便前几个窗口 100% 命中，累积的隐性漂移最终还是会破坏两次运行的确定性一致；(3) 在相同单步失配率下，分组小窗口（`8 × 32`）相比单请求大窗口（`1 × 256`）的回滚重算浪费大幅下降。

<!-- example: llm42-dvr-simulator -->
```javascript
// 简化 DVR 状态机：演示固定形状验证（1 锚点 + W-1 候选）、强制 KV 覆盖不变量与分组窗口回滚成本
function simulateDvrRequest({
  totalTokens,
  windowSize,
  mismatchPositions,
  batchDriftPerStep,
  overwriteKv,
}) {
  const mismatchSet = new Set(mismatchPositions);
  let committed = 0;
  let fastDecoded = 0;
  let rolledBack = 0;
  let verifyPasses = 0;
  let kvDrift = 0; // 模拟 KV Cache 中未被确定性验证覆盖的累积浮点漂移
  const trace = [];

  while (committed < totalTokens) {
    // 1. 快路径沿当前已确定锚点连续解码至多 W-1 个候选（连同 1 个锚点构成固定验证窗口 W，不足部分验证时 pad）
    const steps = Math.min(windowSize - 1, totalTokens - committed);
    const candidates = [];
    const driftBeforePass = kvDrift;
    for (let i = 0; i < steps; i += 1) {
      const pos = committed + i;
      fastDecoded += 1;
      // 隐性 KV 漂移超阈值时，即使原本不失配的位置也会发生确定性分叉
      const driftFlipped = kvDrift >= 0.5;
      const matched = !mismatchSet.has(pos) && !driftFlipped;
      candidates.push({ pos, matched });
      kvDrift += batchDriftPerStep;
    }

    // 2. 固定形状验证（输入长度 W = 1 锚点 + W-1 候选）：找最长匹配前缀 k，并必然提交 k 个匹配 + 1 个验证器 token
    verifyPasses += 1;
    let matchedCount = 0;
    while (matchedCount < candidates.length && candidates[matchedCount].matched) {
      matchedCount += 1;
    }

    const rollbackThisPass = candidates.length - matchedCount;
    rolledBack += rollbackThisPass;

    // 核心保证：每次验证至少推进 1 个确定性 token（匹配前缀 + 验证器修正/奖励位，全匹配时 (W-1)+1 = W）
    const advance = Math.min(totalTokens - committed, matchedCount + 1);
    // 回滚时丢弃候选对应的 KV 槽位一并截断，未覆盖模式仅保留已提交匹配步数累积的漂移
    const driftAtCommit = driftBeforePass + matchedCount * batchDriftPerStep;
    committed += advance;
    trace.push({ pass: verifyPasses, matchedCount, advance, rollbackThisPass, driftAtCommit });

    // 核心不变量：验证后必须用确定性 KV 覆盖快路径 KV，将历史漂移清零
    kvDrift = overwriteKv ? 0 : driftAtCommit;
  }

  return {
    committed,
    fastDecoded,
    rolledBack,
    verifyPasses,
    recomputeRatio: fastDecoded > 0 ? rolledBack / fastDecoded : 0,
    finalKvDrift: kvDrift,
    trace,
  };
}

// 对比同一条请求在两种动态批漂移强度下：是否覆盖 KV 对一致性的影响
const runWithOverwriteLowDrift = simulateDvrRequest({
  totalTokens: 96, windowSize: 32, mismatchPositions: [40], batchDriftPerStep: 0.005, overwriteKv: true,
});
const runWithOverwriteHighDrift = simulateDvrRequest({
  totalTokens: 96, windowSize: 32, mismatchPositions: [40], batchDriftPerStep: 0.012, overwriteKv: true,
});
const runNoOverwriteHighDrift = simulateDvrRequest({
  totalTokens: 96, windowSize: 32, mismatchPositions: [40], batchDriftPerStep: 0.012, overwriteKv: false,
});

// 对比单请求大窗口 (W=256) 与分组小窗口 (每请求 W=32) 面对同一批失配位的回滚重算比
const bigWindowRun = simulateDvrRequest({
  totalTokens: 256, windowSize: 256, mismatchPositions: [20], batchDriftPerStep: 0.001, overwriteKv: true,
});
const groupedSmallWindowRun = simulateDvrRequest({
  totalTokens: 256, windowSize: 32, mismatchPositions: [20], batchDriftPerStep: 0.001, overwriteKv: true,
});
```

跑完这组对比可以一眼看穿两个设计支柱：当第 20 位出现一次失配时，单请求 `W = 256` 大窗口（255 个候选）一次就作废了后面 **235 个**候选 token，而 `W = 32` 的小窗口（31 个候选）只作废了 **11 个**（配合 8 请求分组验证照样能凑出 256 token 的计算密集验证批）；而如果把 `overwriteKv` 关掉，高漂移批次在保留前两个窗口未覆盖的隐性漂移后，第 3 个窗口内即跨过阈值，后续所有位置都会和低漂移批次彻底分叉。

## 四、把推理全链路剩下的确定性漏洞一起堵死

有了 DVR 验证架构，只要推理执行链路上还有任何一个算子不满足“位置不变性”，确定性承诺依然会漏水。论文 [§4.4](https://arxiv.org/html/2601.17768v2) 补齐了三个生产环境最容易遗漏的环节：

1. **验证阶段的 Attention 切分锁定**：验证器调用 FlashAttention-3 时显式固定 `num_splits = 1`，避免 split-KV 在长短不一的请求上引入额外跨块归约变化。
2. **多卡 Tensor Parallel 的集合通信**：论文明确指出，常见的 NCCL **Ring AllReduce 既不批不变也不位置不变**（因为环状通信的切片边界与累加顺序会随槽位和通信块对齐变化，相关底层机理可参见 [NCCL 内部协议]({% post_url 2026-09-02-nccl-internals-topology-channel-protocol %}) 与 [GPU 集合通信]({% post_url 2026-08-20-gpu-collective-communication %})）。LLM-42 在多卡验证中改用 **CUDA 13.0+ 的硬件 Multimem / NVLS AllReduce**（利用 NVSwitch 硬件归约保证固定顺序）；在无 NVLS 硬件的拓扑上，则采用固定通道数的 Tree AllReduce。
3. **非零温度下的随机采样**：很多团队以为只有 `temperature = 0` 才能谈确定性，但评估与 RL 采样经常需要 `temperature > 0` 且可复现。PyTorch 内置的 `torch.multinomial` 在不同批次下不保证严格确定，LLM-42 直接复用 SGLang 引入的、带显式随机种子的 **Gumbel-Max 采样（`multinomial_with_seed`）** 取代它：为每个请求和每个 token 位置独立派生伪随机 Gumbel 噪声并做 `argmax`，彻底消除跨请求随机数状态污染。

## 五、实测数据与工程适用边界

论文 [§5](https://arxiv.org/html/2601.17768v2) 在配备 4×H100 PCIe 的实验节点上基于 SGLang `0.5.3rc0` 对单模型 `Llama-3.1-8B-Instruct` 进行了系统评估（论文明确指出受限于 PCIe 平台缺乏 NVLink/NVLS，多卡并行性能的公平评测留作未来工作），对照组包括原生非确定性 SGLang（Non-Det）和基于批不变算子的确定性 SGLang（SGLang-Det）：

| 评测场景（作者报告，Llama-3.1-8B-Instruct / H100 PCIe） | 非确定性基线（Non-Det） | 批不变基线（SGLang-Det） | LLM-42（分组验证） |
| --- | --- | --- | --- |
| 11 并发中仅 1 条需确定性（混合总吞吐） | 931 tok/s | 415 tok/s（-56%） | **911 tok/s**（2.2× SGLang-Det，距 Non-Det < 3%） |
| 离线批处理 10% 确定性占比（4096 请求，分组 `8×64`） | 基准最高 | 全程吞吐下降 24%–36% | 比 SGLang-Det 快 **33%**（ShareGPT）至 **48%**（`in=2048, out=256`） |
| 离线 100% 确定性时的回滚重算比例 | 不适用 | 0% | ShareGPT 仅 **0.32%**；最差 ArXiv 仅 **10.97%**（< 1 次回滚/请求） |
| 在线服务延迟（ShareGPT，18 QPS） | P50 2.84 s / P99 17.4 s | P50 10.6 s / P99 71.1 s | 中低确定性占比下 P50/P99 紧贴 Non-Det |

从工程落地角度，也要客观看到 LLM-42 的适用边界与前提：

1. **并非跨硬件/跨版本的“绝对确定性”**：与所有基于浮点位置不变性的方案一样，LLM-42 保证的是**在同一硬件架构、同一模型权重、同一算子库与固定验证形状配置下**的比特级可复现；换用不同 GPU 架构或升级底层数学库仍可能改变基线结果。
2. **极高确定性占比 + 高失配场景的收益收敛**：当集群中几乎 100% 都是确定性流量、且模型分布极度扁平导致回滚率大幅抬升时，验证与回滚开销会侵蚀相对全速运行的优势；不过正如表里 ArXiv 100% 确定性数据所示，实际语言模型的失配率远低于直觉担忧。
3. **流式首字与提交缓冲**：因为候选 token 要在固定形状验证通过后才算“严格确定地提交”，在极低并发下为了凑齐固定组形状（或触发超时用 dummy 补齐），对外暴露确定性 token 会有窗口级的缓冲平滑，业务侧需要按“流式允许暂缓提交”还是“整段返回”决定接入方式。
4. **验证范围声明**：上述全部吞吐与延迟数据均归因于 SOSP 2026 原论文报告；本文内嵌的两段 JavaScript 算例运行在 CPU 上，仅用于展示 FP32 非结合律触发的 argmax 翻转与 DVR 状态机/KV 覆盖不变量，不构成 H100 GPU 性能复测。

## 参考资料

1. Raja Gond, Aditya K Kamath, Ramachandran Ramjee, Ashish Panwar. *LLM-42: Enabling Determinism in LLM Inference with Verified Speculation*. [arXiv:2601.17768v2](https://arxiv.org/abs/2601.17768v2)（2026-01-30，SOSP 2026 录用；HTML 全文：[arxiv.org/html/2601.17768v2](https://arxiv.org/html/2601.17768v2)）。
2. Microsoft Research. *LLM-42 开源实现*：[github.com/microsoft/llm-42](https://github.com/microsoft/llm-42)。
3. Horace He & Thinking Machines Lab. *Defeating Nondeterminism in LLM Inference*（2025，批不变算子路线参考基线）。
