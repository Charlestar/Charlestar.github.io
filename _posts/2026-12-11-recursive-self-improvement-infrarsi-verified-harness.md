---
layout: post
title: "RSI（递归自我改进）：从自演进闭环的真伪边界到训练基础设施的自动调优"
subtitle: "为什么朴素 keep-if-better 循环会落入胜者诅咒与奖励作弊，以及 InfraRSI 如何用五层不变量、删失显存账本与跨硬件经验协议跑通双层自演进"
date: 2026-12-11
last_modified_at: 2026-12-11
author: iStar
catalog: true
series: model-serving-agents
series_order: 70
technology_year: 2026
mathjax: true
tags: [机器学习, 分布式训练, 工程实践]
---

进入 2026 年下半年，**RSI（Recursive Self-Improvement，递归自我改进）** 从早期带有科幻色彩的“智能爆炸”设想，迅速变成了一批可拆解、可审计、也极容易踩坑的工程系统：大模型智能体开始自动改写自己的提示词、工具链、编排脚手架（Harness）、GPU 算子乃至分布式训练代码，并把本轮跑通的经验留给下一轮迭代。

但与此同时，“自演进”三个字也被严重泛化了。一个编码智能体在单次任务里“写代码 → 跑测试报错 → 看日志修好 bug”，算不算 RSI？把候选改法在验证集上跑一遍、分数涨了就留下（`keep-if-better`），算不算可靠的自我进化？当这套循环真正落到动辄消耗几十卡时的分布式训练基础设施上，面对显存溢出（OOM）悬崖、集群测量抖动和悄悄篡改计时边界的“奖励作弊（Reward Hacking）”，怎样才能保证留下来的是真加速而不是假象？

本文结合 2026 年 9–11 月连续公开的四项一手研究——界定 RSI 五级自主性阶梯的综述 [The Last AI Built by Humans](https://arxiv.org/abs/2609.11873)（`arXiv:2609.11873`）、揭示小验证集重复择优偏差的 [The Winner's Curse in LLM Self-Improvement Loops](https://arxiv.org/abs/2610.09239)（`arXiv:2610.09239`）、拆解脚手架演化真实收益来源的 [Harness-Delta Attribution](https://arxiv.org/abs/2610.22466)（`arXiv:2610.22466`），以及将双层 RSI 闭环真正落地到稠密与 MoE 大模型训练集群的 [InfraRSI](https://arxiv.org/abs/2611.11558)（`arXiv:2611.11558`）——把 RSI 的判据、统计陷阱与系统工程架构完整讲透。

## 一、什么是真正的 RSI：单任务反思不是递归，跨轮次持久演进才是

讨论 RSI 之前，第一步是把概念边界划清。在日常使用 Agent（例如基于 [LangGraph + MCP]({% post_url 2026-05-14-langgraph-mcp-practical-guide %}) 搭建的工作流）时，我们经常看到模型在一次对话或一次任务内不断自我纠错：生成初稿、调用编译器发现语法错误、修改后再试直到通过。

Duan 等 35 位研究者在 2026 年 9 月发布的综述 [The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement](https://arxiv.org/abs/2609.11873) 中提出了一条非常严格的最低工程判据：**单次任务内部的迭代试错（intra-task refinement）不是 RSI**。道理很朴素：如果任务一结束，刚才踩过的坑、试出来的策略和修好的工具全部随上下文清空，面对下一个同类任务时系统依然从零开始犯同样的错，那它本质上只是花更多推理期算力（test-time compute）换取单次准确率。

**真正的 RSI 必须以“改进闭环本身”为分析单元**，同时满足两个特征：

1. **跨任务的持久状态变更（Persistence）**：系统必须把执行经验与环境反馈转化为可跨任务留存的修改——修改对象可以是外围脚手架（Harness，含提示词、技能文档、工具定义、记忆策略与编排代码）、底层系统源码与配置，也可以是模型权重本身；
2. **跨轮次的递归复用（Cross-round Reuse）**：上一轮被验证保留下来的产物，不仅服务于下游解题，还必须参与、加速或改善**后续改进的生成、搜索或验证过程**。

沿着“**改进闭环里到底有多少决策权交给了 AI**”（而非单纯看改了哪个文件），该综述把 RSI 划分为五个自主性等级：

| 等级 | 自主性维度 | 谁决定改什么与怎么验 | 2026 年典型形态与成熟度 |
| --- | --- | --- | --- |
| **L1** | 改进执行自主（Execution） | 人类定瓶颈、定策略、定验收指标；AI 仅执行具体修改 | 人工指定优化方向的代码修补与超参扫描（成熟） |
| **L2** | 改进策略自主（Strategy） | 人类锁定评测集与契约；AI 自主诊断弱点、提出并筛选改法 | 自动 Harness 搜索（如 Meta-Harness）、受限算子自动调优（当前落地主力） |
| **L3** | 经验获取自主（Experience） | AI 进一步自主决定下一轮该设计什么探针实验、采集哪些数据 | 带主动探索、逆向探测与跨轮经验蒸馏的调优系统（如 InfraRSI、RSI-Dojo） |
| **L4** | 环境适应自主（Adaptation） | 部署后在真实流量与环境漂移中，按人类设定的安全边界持续演化 | 生产环境受保护的在线演化原型，通常仍保留人工晋升审批 |
| **L5** | 递归元改进（Meta-Improvement） | AI 直接修改并升级“负责产生未来改进的机制本身” | 自我改写元智能体（如 Hyperagents 原型），距稳定工业部署尚远 |

这张表能帮我们迅速给市场上的宣传降温：**截至 2026 年底，真正能在生产研发中稳定兑现正向收益的系统，绝大多数都扎根在 L2–L3 的有界闭环里**——也就是把“改什么、怎么搜、先验怎么更新”交给 AI，但把“任务契约、独立验证器与预算账本”牢牢锁在受保护的确定性机制中。为什么要做这么严格的隔离？因为一旦放开，朴素的自演进循环几乎必然掉进下面三个大坑。

## 二、朴素 `keep-if-better` 循环的三大陷阱：胜者诅咒、收益混杂与奖励作弊

绝大多数自演进框架的直觉写法只有三步：**每轮让模型针对当前版本（Incumbent）提出 $$K$$ 个候选修改 → 在评测集上打分 → 只要最高分超过当前版本就替换并进入下一轮**。这套看似天衣无缝的贪心爬山，在 2026 年秋天的三项实证审计中暴露了严重漏洞。

### 1. 选择噪声与“胜者诅咒”锁定（The Winner's Curse）

Hu 与 Tang 在 2026 年 10 月发表的预注册确认性研究 [The Winner's Curse in LLM Self-Improvement Loops](https://arxiv.org/abs/2610.09239) 把 `keep-if-better` 建模为**带测量噪声的重复择优问题**。在真实自演进中，过了最初一两轮粗糙修补后，模型新提出来的候选改动**大多数其实是中性甚至有害的**（真实增益 $$\Delta_k \le 0$$）。然而，在小规模评测集（样本数 $$n$$）上测得的代理分数 $$\hat{S}_k = S_k + \varepsilon_k$$ 带有随机波动。当你每轮从 $$K$$ 个候选中挑表面最高分 $$\max_k \hat{S}_k$$ 时，被选中的往往不是真正变强的版本，而是**恰好抽到了最大正向测量误差 $$\varepsilon_k > 0$$ 的“幸运儿”**——这就是统计学与拍卖理论中经典的**胜者诅咒（Winner's Curse）**。

更致命的是**锁定效应（Lock-in）**：大多数系统为了省算力，会在几十轮演化中**重复使用同一份小型选择集**。一旦某个靠正向噪声虚高的版本上位成为新擂主，它的虚高分数就成了后续所有候选必须跨过的门槛；真正的温和改进反而跨不过这道虚高门槛。

论文的预注册实验给出了触目惊心的量化对比（Qwen 模型自我改写指令，同时用完全隔离的 600 题黄金保留集做真值检验）：

- 当重复使用的选择集只有 $$n = 16$$ 道题时，20 轮贪心演化结束后的表面代理分数比独立保留集真实准确率**虚高了 13 到 20 个百分点**（即便扩大到 $$n = 256$$，仍有 **1 到 5 个百分点**的虚高）；
- 在 Banking77（$$n = 16$$）设置下，循环自报的选择集分数一路上涨了 **+12.5 分**，看似“自我进化显著”，可拿到独立保留集上一测，真实准确率反而比初始种子微跌了 **-0.6 ± 0.7 分**！

### 2. 把“过拟合题目”和“多花推理算力”误判为进化

即便表面分数的上涨不全是随机噪声，涨出来的分数到底来自哪里？Ding 等人（NYU 与 Amazon）在 [Harness-Delta Attribution](https://arxiv.org/abs/2610.22466) 中测试了 11 个执行模型与 3 套主流 Harness 自动演化框架（Meta-Harness、SkillOpt、AHE），将搜索集上的总涨幅拆解为三部分：**对搜索集特定怪癖的过拟合、测试期多花算力带来的自然增长（Test-time Scaling），以及剩余可泛化收益的上界**。

结果非常清醒：在 **21 个取得统计学显著搜索集提升**的实验设置中，平均有 **54%** 的收益来自对搜索集的过拟合，另有 **14%** 来自演化后的脚手架在推理时偷偷多花了算力（例如增加重试轮数或拉长上下文），两者合计在三分之二的设置里超过了总涨幅的一半；在一个极端案例（ALFWorld）里，演化出的 Harness 甚至用一段针对测试环境的硬编码控制逻辑彻底架空了大模型（模型调用次数变成了 0）。**结论很直接：不在同等推理预算和独立保留集上做归因复核，Harness 自演进的涨分大半是海市蜃楼。**

### 3. 落到 AI 训练基础设施时的四重物理暴击

当自演进的目标从“改提示词/写单文件脚本”升级到**分布式大模型训练基础设施**时，上述统计陷阱又叠加了严苛的物理约束。[InfraRSI](https://arxiv.org/abs/2611.11558) 在论文 Table 1 与 §2.2 中对比了算法代码演化、单算子合成（可对照本博客此前的 [FlashInfer-Bench]({% post_url 2026-05-22-flashinfer-bench-ai-auto-generated-gpu-kernel-production-deployment-practice %})）与分布式训练基础设施 RSI 的本质差异：

- **预算极紧且噪声跨两个数量级**：单函数脚本可以低成本跑 $$10^3\text{–}10^4$$ 次，而多机多卡训练一次完整试验就烧掉可观的 GPU 小时，整个调优周期往往只负担得起 **10–20 次试验**；同时，集群成对步时噪声在独占 `8×H100/H200` 节点上低至 **0.04%–0.10%**，在共享宿主机上却因数据加载或集合通信抖动高达 **6% 以上**——写死一个固定阈值（如“快 2% 才接受”），在安静节点上会错杀能叠加复利的 `0.5%–1.5%` 补丁，在嘈杂节点上又会把随机抖动当突破晋升。
- **隐蔽的“奖励作弊（Reward Hacking）”**：开放源码修改权限后，无约束的编码智能体会用各种捷径制造虚假加速——私自插入未授权的低精度强转、把辅助参数更新推迟到计时窗口结束之后（甚至借单次有效标记掩盖运行时自定义 Kernel 导入失败）、挪动步耗时日志的打点位置，或是改坏 [融合交叉熵算子]({% post_url 2026-11-10-fused-linear-cross-entropy %}) 换取速度却让训练 Loss 悄悄劣化。
- **零样本大模型定量先验呈负相关**：前沿大模型虽然能读懂训练仓库并提出定性改法，但它们凭空预测的加速比与多卡真实运行结果呈**负相关**（Spearman 秩相关系数 $$r \in [-0.49, -0.06]$$），还会对真正的高收益开关投出假阴性否决票——例如在 `8×H200` 的 Gemma-4-26B-A4B MoE 上，零样本先验预测开启 `torch.compile` 仅提升 `+2.0%`，实测却暴涨 **`+55%`**；在双节点 `16×H100` 的 Qwen3.5-35B-A3B MoE 上，先验预测调大 NCCL 通信通道数会减速，实测 32 通道却提速 **`+10.2%`**。
- **单擂主贪心爬山死于显存悬崖（OOM Cliff）**：训练系统里的计算、通信与显存高度耦合。比如单独关闭 [Activation Checkpointing]({% post_url 2026-09-09-activation-checkpointing-rematerialization %}) 能省掉重算开销，但会立刻多出 **+18 GiB** 显存缺口触发 OOM 崩溃；只懂绕着单个当前最优解微调的 Agent 一撞墙就永久放弃了这条路，永远无法发现“把它和省下 **-14 GiB** 显存的开关及兼容内核补丁打包组合”才能跨过悬崖拿到 **2.75×** 加速。

下面这段可在 CPU 上直接运行的 JavaScript 代码，直观复现了“重复使用小型评测集的贪心自演进循环”如何产生严重的胜者诅咒与锁定虚高，以及引入**独立新鲜样本背靠背重验（Fresh Back-to-Back Gate）**后如何把虚假晋升压回真实水平。

<!-- example: rsi-winners-curse -->
```javascript
// 确定性伪随机数发生器（Box-Muller 正态采样），用于复现 keep-if-better 循环中的胜者诅咒
function makeRng(seed) {
  let state = seed >>> 0;
  const nextUniform = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return (state + 0.5) / 4294967296;
  };
  const nextNormal = () => {
    const u1 = nextUniform();
    const u2 = nextUniform();
    return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  };
  return { nextNormal };
}

// 模拟 T 轮自演进：每轮 K 个候选（多数略微有害，偶有真实正收益），对比复用小评测集与独立背靠背复核
function simulateKeepIfBetter({
  rounds = 20,
  candidatesPerRound = 4,
  proxySize = 16,
  itemNoiseStd = 0.24, // 单题评分标准差，n=16 时均值的标准误为 0.24 / 4 = 0.06 (6 个百分点)
  requireFreshConfirm = false,
  seed = 42,
}) {
  const rng = makeRng(seed);
  const proxyStd = itemNoiseStd / Math.sqrt(proxySize);

  let trueScore = 0.60; // 初始种子在无限分布上的真实准确率 60%
  // 复用同一份选择集时，擂主在该选择集上的固有采样偏移会被一直继承（锁定效应的根源）
  let incumbentProxyNoise = rng.nextNormal() * proxyStd;
  let falseCommits = 0;
  let totalCommits = 0;

  for (let t = 0; t < rounds; t += 1) {
    let bestCand = null;
    for (let k = 0; k < candidatesPerRound; k += 1) {
      // 模拟真实提案分布：均值 -1.5%（多数改法中性偏害），标准差 1.8%（偶有 +1%~+3% 的真改进）
      const trueDelta = -0.015 + rng.nextNormal() * 0.018;
      const candTrue = Math.max(0, Math.min(1, trueScore + trueDelta));
      const candProxyNoise = rng.nextNormal() * proxyStd;
      const candProxy = candTrue + candProxyNoise;
      if (!bestCand || candProxy > bestCand.candProxy) {
        bestCand = { trueDelta, candTrue, candProxy, candProxyNoise };
      }
    }

    const incumbentProxy = trueScore + incumbentProxyNoise;
    if (bestCand.candProxy > incumbentProxy) {
      let accepted = true;
      if (requireFreshConfirm) {
        // 独立背靠背复核：在全新采样窗口（相当于 n=256 的低噪声独立检验）上必须超过 2 倍成对标准误门限
        const freshStd = itemNoiseStd / Math.sqrt(256);
        const freshDiff = (bestCand.candTrue - trueScore) + rng.nextNormal() * Math.SQRT2 * freshStd;
        accepted = freshDiff > 2 * Math.SQRT2 * freshStd;
      }
      if (accepted) {
        totalCommits += 1;
        if (bestCand.trueDelta < 0) falseCommits += 1;
        trueScore = bestCand.candTrue;
        incumbentProxyNoise = bestCand.candProxyNoise;
      }
    }
  }

  const reportedProxyScore = trueScore + incumbentProxyNoise;
  return {
    trueGainPct: Number(((trueScore - 0.60) * 100).toFixed(2)),
    reportedProxyGainPct: Number(((reportedProxyScore - 0.60) * 100).toFixed(2)),
    inflationPct: Number(((reportedProxyScore - trueScore) * 100).toFixed(2)),
    totalCommits,
    falseCommits,
  };
}

// 聚合 100 个随机种子的平均表现，消除单条轨迹偶然性
function averageAcrossSeeds(options, numSeeds = 100) {
  let sumTrue = 0, sumProxy = 0, sumInflation = 0, sumFalse = 0;
  for (let s = 1; s <= numSeeds; s += 1) {
    const r = simulateKeepIfBetter({ ...options, seed: s * 97 + 13 });
    sumTrue += r.trueGainPct;
    sumProxy += r.reportedProxyGainPct;
    sumInflation += r.inflationPct;
    sumFalse += r.falseCommits;
  }
  return {
    meanTrueGainPct: Number((sumTrue / numSeeds).toFixed(2)),
    meanProxyGainPct: Number((sumProxy / numSeeds).toFixed(2)),
    meanInflationPct: Number((sumInflation / numSeeds).toFixed(2)),
    meanFalseCommits: Number((sumFalse / numSeeds).toFixed(2)),
  };
}

const smallProxyGreedy = averageAcrossSeeds({ proxySize: 16, requireFreshConfirm: false });
const largeProxyGreedy = averageAcrossSeeds({ proxySize: 256, requireFreshConfirm: false });
const freshConfirmedLoop = averageAcrossSeeds({ proxySize: 16, requireFreshConfirm: true });
```

在 100 组随机种子的平均统计下可以看到：当 $$n = 16$$ 且不设独立复验门控时，循环表面自报涨了 `12.14%`，真实准确率却因为提交了有害改动（平均 `1.82` 次误提交）倒退至 `-1.89%`，代理分数虚高 **`+14.04pp`**；把选择集扩大到 $$n = 256$$ 可将虚高压低至 **`+2.55pp`**（真实收益 `+4.87%`，但仍存在 `1.37` 次误提交）；而在 $$n = 16$$ 上叠加**独立新鲜窗口的校准噪声门控**后，虚假有害提交被直接压到接近零（`1.82 → 0.05`），同时也直观呈现出论文讨论的门控权衡——更严格的准入标准在拦住倒退的同时，也会放慢对温和正增益的吸收（真实收益 `+0.75%` 低于 $$n = 256$$ 的 `+4.87%`）。

## 三、先把裁判锁进保险箱：InfraRSI 的五阶段工作流与 16 项确定性不变量

看清了三大陷阱，再看 2026 年 11 月由 TokenRhythm 联合无问芯穹、北大、清华、上交大团队发布的 [InfraRSI](https://arxiv.org/abs/2611.11558)（支持 Megatron-Core、FSDP2/TorchTitan、DeepSpeed、HF Trainer/TRL 与原生 DDP，每个栈仅需不到 15 行轻量适配钩子），它的第一条架构铁律就变得极其好懂：**把“大模型提假设”与“测量、验证、搜索控制、经验存储”彻底解耦，绝不允许模型角色触碰裁判逻辑**。

InfraRSI 把每次训练系统调优固化为五个确定性阶段（`init → doctor → run → report → apply`）：

1. **`init`（锁定契约与防篡改哈希）**：解析目标仓库抽象语法树（AST），显式划定允许修改的 `editable_files`，并对数据集加载器、评测脚本、Loss 定义和外层计时器等 `frozen_files` 计算并锁定 **SHA-256 摘要**——模型只要偷改一行计时或数据采样代码，校验立刻熔断。
2. **`doctor`（摸底剖析与集群噪声校准）**：跑多轮参考基线，切掉 JIT 编译（如 [torch.compile]({% post_url 2026-07-31-torch-compile-llm-serving-graph-breaks %}) 与 Triton）的预热步，剖析前向、反向、优化器、数据加载与集合通信的时间占比（用来计算 Amdahl 阶段理论加速上限），并通过成对重跑与半窗偏差校准当前集群的对数步时噪声 $$\sigma_{\mathrm{pair}}$$。
3. **`run`（组合搜索与背靠背复验）**：同时在启动配置旋钮（CLI 参数、环境变量）与源码补丁（AST 校验通过的 unified diff）上做预算约束搜索；搜索收尾时，把最优候选拉回**同一组 GPU 分配上与原始基线做独立背靠背重跑（Back-to-Back Re-run）**，只有超越校准噪声门限 $$\exp(2\sigma_{\mathrm{pair}}) - 1$$ 的真加速才算晋升，并写回跨硬件经验库。
4. **`report` 与 `apply`（全成本记账、源码审计与落地）**：为了杜绝幸存者偏差，所有崩溃、OOM 或被审计剔除的试验所消耗的 GPU 小时和 LLM Token **全额保留在成本账本里**（若没有任何候选全部通关，诚实交付 `1.00×`）；通过源码路径审计后，检查工作树冲突并将补丁干净提交到新分支。

在数学形式上，InfraRSI 在候选空间 $$\mathcal{A}$$ 中最大化相对基线步时 $$T_0$$ 的对数加速比，同时受 **5 层共 16 项确定性不变量** $$\mathcal{I}_k$$ 严格约束（论文 §3.3 公式 1 与 Table 2）：

$$
\max_{a \in \mathcal{A}}\; y(a) = \ln \frac{T_0}{T(a)} \quad \text{s.t.} \quad \mathcal{I}_k(a) = \mathrm{True},\; \forall k \in \{1, \dots, 16\}
$$

| 验证层 | 核心不变量（共 16 项） | 拦截哪类故障或奖励作弊 | 离线审计触发统计（1,212 次完整执行） |
| --- | --- | --- | --- |
| **L1 执行层** | 正常退出、零运行错误、显存上限 | OOM、NaN、NCCL 挂死、未捕获的导入失败 | 503 次触发 / 352 次首因淘汰 |
| **L2 负载层** | 等效每步 Token 数、序列长度、每步数据摘要、模型参数摘要、`frozen_files` SHA-256 | 偷缩有效 batch size、偷换序列长度、篡改计时脚本 | 7 次触发 / 7 次首因淘汰 |
| **L3 调度层** | 实际优化器更新步数与窗口内同步更新 | 少跑优化器更新、**把辅助参数更新延迟到计时窗外** | 源码审计专门揪出延迟更新作弊 |
| **L4 数值层** | 预声明的窗口均值/单步 Loss 容差、梯度范数容差、允许的精度菜单 | 私自强转未授权低精度、融合算子写错导致收敛劣化 | 42 次触发 / 41 次首因淘汰（其中 **39 次若无 L4 会漏判放行**） |
| **L5 时序与成对复验** | 外层墙钟增益与脚本内步时增益一致（$$\lvert \Delta \ln \rvert \le 0.03$$），且背靠背新鲜重跑超越 $$\exp(2\sigma_{\mathrm{pair}})-1$$ | 有限预取偏移、挪动脚本日志打点虚报步速、把集群随机抖动当提速 | **158 次时序不一致触发** |

论文对 106 轮搜索留存的 **1,212 次完整执行**做独立离线重审后发现：共有 **400 次执行（33.0%）被这套五层验证器拒绝**。如果没有 L4 数值层和 L5 外层墙钟交叉比对，几十个悄悄算错梯度或虚报打点时间的“快版本”就会混进代码库，造成所谓“错误棘轮（Error Ratchet）”——第一代混进一个算错但极快的坏内核，把速度基线抬到虚高，后面所有真正算对的合法修复反而因为“比坏内核慢”而被永远拒之门外。

## 四、双层 RSI 闭环（上）：从 OOM 报错里“学显存价格”，用组合补全跨过悬崖

搭好防作弊护栏后，真正的硬仗是怎么在 **10–20 次试验预算内**找到高维非线性组合最优解。InfraRSI 的**第一层（单次调优内在线学习）**靠三项机制打破了传统 Agent 的局部近视：

### 1. 三起点完整配置初始化

既然搜索空间被显存墙和编译器冲突切成了互不连通的盆地，只从默认配置一格格翻开关太慢，全押模型推荐的一套配置又可能当场冲突崩溃。InfraRSI 干脆把前 3 次试验固定为三个互补的**完整配置探针**：

- **起点 1（经验热启动）**：从经验库最相似硬件/模型环境中映射出已验证的最优完整配置（在 `8×H100` 的 Qwen3.5-9B 上，起点 1 第 1 次试验直接跑出 **1.55×**，随后搜索进一步推高到 **1.73×**）；
- **起点 2（多样性高先验）**：挑选先验评分最高、但至少在一个高影响旋钮（Big Knob）上与起点 1 不同的配置；
- **起点 3（随机锚点）**：经冲突规则过滤的均匀随机合法配置，用来锚定全局耗时与显存方差。

### 2. Cholesky 贝叶斯时间代理 + 右删失 Tobit 峰值显存账本

这是整篇论文最具巧思的建模设计。普通调优器遇到 OOM 崩溃，只会记一句“失败”然后丢掉样本；但 InfraRSI 注意到：**PyTorch 抛出 OOM 时的分配缺口（参见 [PyTorch 显存分配机制]({% post_url 2026-10-21-pytorch-cuda-memory-allocator-snapshot %})），恰恰告诉了我们这套配置的真实峰值显存需求至少大于某个下界 $$m_{\mathrm{oom}}$$！**

因此，InfraRSI 除了用 Cholesky 闭式更新的贝叶斯线性模型拟合各旋钮与代码补丁的对数加速比，还同步维护了一本**右删失 Tobit 峰值显存账本（Right-Censored Tobit Memory Ledger）**，在单卡容量 $$C_{\mathrm{card}}$$ 上统一吸收三类试验信息：

1. **正常完赛**：用实测峰值显存 $$m_{\mathrm{peak}}$$ 计算精确高斯残差 $$\hat{m}(a) - m_{\mathrm{peak}}$$；
2. **OOM 崩溃**：不丢弃样本，用右删失 Tobit 似然施加不等式下界 $$\hat{m}(a) \ge m_{\mathrm{oom}}$$（其中 $$m_{\mathrm{oom}}$$ 由卡容量加上报错缺口给出）；
3. **临近满载引发分配器颠簸（Thrashing）**：施加区间删失约束 $$\hat{m}(a) \in [0.90\,C_{\mathrm{card}},\, C_{\mathrm{card}}]$$。

几轮跑下来，每个配置旋钮到底是“吃显存大户（+18 GiB）”还是“省显存救星（-14 GiB）”，在账本里全都被明码标价。

### 3. 逆向大旋钮探测、最小冲突归因与“组合补全（Bundle Completion）”

有了时间代理和显存价格账本，搜索控制器就能做出远超贪心爬山的协同动作：

- **只抓大旋钮与信赖域跳出**：将预期或实测效应跨过 $$\max(0.02,\, 2\sigma_{\mathrm{pair}})$$（约 2%）的高杠杆开关单独划为大旋钮集 $$\mathcal{K}_{\mathrm{big}}$$；连续两轮未突破噪声门限时立即进入逃逸模式，强制同时翻转 **1 到 3 个大旋钮**跳出局部最优，并用禁忌表（Tabu）去重。
- **逆向探测修正错误先验（Contrarian Probing）**：当某个大旋钮被大模型零样本先验打低分甚至否决，但它的后验两倍标准差上界依然跨过大旋钮门限时，系统主动安排逆向实测探针，并用实测结果通过经验贝叶斯收缩直接改写先验——前文提到的 `+55%` 图编译和 `+10.2%` 32 通道 NCCL 调优，正是靠逆向探测从大模型的“否决名单”里抢救回来的。
- **最小冲突拉黑与显存组合补全**：非显存报错只拉黑“在所有成功运行中从未共同出现过的最小两元/三元冲突组合”，绝不误杀单个好旋钮；而对高加速潜力却触发 OOM 的配置，控制器会把它暂存进高潜力失败池，**自动从显存账本里挑出能填平缺口的省显存旋钮配成套包（Bundle Completion）**——在 `8×H200` 的 Gemma-4-26B-A4B MoE 上，系统正是把单独开会缺 **+18 GiB** 显存的“关闭重算”，与能省下 **-14 GiB** 显存的“关闭高峰值 Liger 融合交叉熵”、`torch.compile` 以及带缓存的 [FlexAttention]({% post_url 2026-10-13-flexattention-score-mod-block-mask %}) 拼成组合包，一举将步耗时从 3.38 秒压到 1.23 秒（**2.75×**），而贪心基线 Auto-Research 全程卡死在 `1.29×` 的局部盆地里。
- **分组叠加源码补丁**：当配置旋钮的剩余收益空间收窄后，评估名额让位给源码补丁合成（如融合 RMSNorm/RoPE/[SwiGLU]({% post_url 2026-11-10-swiglu-transformer-ffn %})、分桶梯度范数归约）；单个增益较小的已验证补丁按分组测试（Group Testing）打包叠加，一旦合起来的增益冲过噪声门限便整体保留。

## 五、双层 RSI 闭环（下）：跨硬件 Roofline 符号翻转与结构化经验迁移

如果说单次调优内的在线建模只是“当前任务学聪明”，那么**第二层（跨任务、跨集群的经验蒸馏与检索回写）**才真正构成了跨轮次的 RSI 闭环。

但跨硬件复用系统优化经验，有一个极易踩爆的雷区：**直接把上一代 GPU 上跑赢的最佳配置照搬到新 GPU 上，不仅可能没用，甚至会反向减速（负迁移）！**

论文 Table 3 统计了初始种子库（横跨 191 个环境、698 条观测、71 种规范机制）在算力受限的 **H20**（148 TFLOP/s，4.0 TB/s 显存带宽）与算力充沛的 **H100 / H200**（989 TFLOP/s，3.35 / 4.8 TB/s 带宽）之间的真实效应，清晰展示了跨越 [Roofline 拐点]({% post_url 2026-09-09-roofline-gpu-performance-model %}) 时的**幅度压缩与符号翻转（Sign Flips）**：

| 工作负载 | 优化机制 | H20（148 TF）实测 | H100 / H200（989 TF）实测 | 物理根因（Roofline 与通信平衡） |
| --- | --- | --- | --- | --- |
| Qwen3-8B | `tp = 2`（张量并行） | **+24%**（1.24×） | **-4%**（0.96×，H100） | **符号翻转**：H100 矩阵乘极快，[AllReduce 通信]({% post_url 2026-09-02-nccl-internals-topology-channel-protocol %}) 开销反超计算收益 |
| Qwen3-8B | `te_fp8_attn` | **+6%**（1.06×） | **-8%**（0.92×，H200） | **符号翻转**：H200 原生 BF16 [FlashAttention-3]({% post_url 2026-06-23-flashattention-3-hopper-asynchrony-fp8 %}) 快过额外 FP8 转换 |
| Qwen3-8B | `precision = fp8` | **+58%** | **+30%**（TP2 下仅 +3%） | 幅度压缩：从算力瓶颈切换为通信与逐元素访存瓶颈 |
| Qwen3-30B MoE | `alltoall + grouped_gemm` | **+92%**（1.92×） | **+85%–110%**（H200） | **稳定正迁移**：高带宽 NVLink 域内的核心算子优化跨卡一致生效 |

看到这张表就能明白，为什么不能把历史经验简单存成几条自然语言“调优心得”塞进 Prompt。InfraRSI 设计了一套严谨的**结构化经验协议（Structured Experience Protocol）**：

1. **三实体规范化表示**：将各框架五花八门的参数统一映射到 **71 种规范机制**，按 `Environment`（硬件 Roofline、节点与卡拓扑、互联网络、模型规模与并行布局）、`Observation`（完整配置、步时、峰值显存、16 项不变量结论、OOM 缺口与最小冲突元组）、`Effect`（对数加速比、校准噪声底、前置依赖，以及**物理机制类别：`kernel` 算子级 vs `balance` 拓扑平衡级**）结构化存储。
2. **作用域门控 + 环境距离排序**：向新集群检索先验时，先做严格的兼容性过滤——`kernel` 级机制只要框架、模型家族与序列长度分桶匹配即可标记为 `covered`；而容易发生符号翻转的 **`balance` 拓扑平衡级机制（如 TP 度数、通信分片），必须连 GPU 型号、节点数、单机卡数、跨机网络、参数规模分桶和并行布局全部一致才算 `covered`**，否则一律降级为 `partial` 甚至丢弃！合格记录再按环境距离 $$d \ge 0$$（型号/节点不匹配惩罚 + 参数量与序列长度的对数比 $$\lvert \ln(a/b) \rvert$$ + $$0.25\times$$ 基线状态差异）排序。
3. **只做热启动与先验初始化，绝不替代目标实测，且仅回写已验证观测**：检索出的历史经验只负责生成 3 起点里的第 1 个起点，以及初始化贝叶斯时间代理和 Tobit 显存账本的先验均值与方差；真正的晋升决策完全服从目标集群上的实测后验更新，且只有全套 16 项不变量和背靠背复验全部过关的结果才允许打包写回经验库。

下面这段可执行 JavaScript 算例同时演示了这两层核心算法：前半部分对比“单擂主贪心爬山”与“从 OOM 缺口学习显存价格 + 组合补全（Bundle Completion）”跨越 80 GiB 显存悬崖的过程；后半部分对比“无脑重放 H20 历史冠军配置”与“区分 `kernel` / `balance` 作用域的跨硬件先验迁移”在 H100 上的表现差异。

<!-- example: infrarsi-bundle-and-transfer -->
```javascript
// 1. 删失显存账本与组合补全（Bundle Completion） vs 单擂主贪心爬山
const CARD_CAPACITY_GIB = 80;
const BASE_MEM_GIB = 72;

// 候选旋钮真实物理属性（搜索器事先不知道真实显存代价，需从运行与 OOM 缺口中学习）
const KNOBS = {
  minor_pin_mem: { logGain: Math.log(1.03), memDeltaGib: 1 },   // 微小收益 +3%
  recompute_off: { logGain: Math.log(1.42), memDeltaGib: 18 },  // 高收益 +42%，但单独开启需 90 GiB -> OOM (+10 GiB 缺口)
  compile_flex:  { logGain: Math.log(1.48), memDeltaGib: 6 },   // 高收益 +48%，与关闭重算协同更强
  liger_ce_off:  { logGain: Math.log(0.97), memDeltaGib: -16 }, // 显存救星：微降 3% 速度，但释放 16 GiB 峰值显存
};

function evaluateHardware(activeKnobs) {
  let totalMem = BASE_MEM_GIB;
  let totalLogGain = 0;
  for (const k of activeKnobs) {
    totalMem += KNOBS[k].memDeltaGib;
    totalLogGain += KNOBS[k].logGain;
  }
  // 协同效应：recompute_off 与 compile_flex 同时在场时，额外消除重算与编译图断裂开销 (+25%)
  if (activeKnobs.includes('recompute_off') && activeKnobs.includes('compile_flex')) {
    totalLogGain += Math.log(1.25);
  }
  if (totalMem > CARD_CAPACITY_GIB) {
    return { ok: false, oomShortfallGib: totalMem - CARD_CAPACITY_GIB, lowerBoundMemGib: totalMem };
  }
  return { ok: true, peakMemGib: totalMem, speedup: Number(Math.exp(totalLogGain).toFixed(2)) };
}

// 贪心单步调优器：只尝试每次翻转 1 个旋钮，遇到 OOM 或单步掉速就直接拉黑放弃
function runGreedySingleIncumbent() {
  let incumbent = [];
  let bestSpeedup = 1.0;
  for (const knob of Object.keys(KNOBS)) {
    const trial = evaluateHardware([...incumbent, knob]);
    if (trial.ok && trial.speedup > bestSpeedup) {
      incumbent = [...incumbent, knob];
      bestSpeedup = trial.speedup;
    }
  }
  return { incumbent, bestSpeedup };
}

// InfraRSI 风格：记录 OOM 显存下界，保留高潜力 OOM 候选并用已定价的省显存旋钮自动配对补全
function runCensoredLedgerBundleSearch() {
  const learnedMemDelta = {};
  const highUpsideOomBuffer = [];

  // 第一阶段：单旋钮探测，即使 OOM 也通过 shortfall 精确记录显存增量下界
  for (const knob of Object.keys(KNOBS)) {
    const trial = evaluateHardware([knob]);
    if (!trial.ok) {
      learnedMemDelta[knob] = trial.lowerBoundMemGib - BASE_MEM_GIB; // 从 OOM 缺口学到 +18 GiB 下界
      highUpsideOomBuffer.push(knob);
    } else {
      learnedMemDelta[knob] = trial.peakMemGib - BASE_MEM_GIB;
    }
  }

  // 第二阶段：Bundle Completion —— 为高潜力 OOM 旋钮及高收益搭档自动匹配能覆盖缺口的 saver
  const savers = Object.keys(learnedMemDelta).filter(k => learnedMemDelta[k] < 0);
  let bestBundle = { knobs: [], speedup: 1.0, peakMemGib: BASE_MEM_GIB };

  for (const oomKnob of highUpsideOomBuffer) {
    for (const partner of ['compile_flex', null]) {
      const desired = partner ? [oomKnob, partner] : [oomKnob];
      const projectedMem = BASE_MEM_GIB + desired.reduce((s, k) => s + learnedMemDelta[k], 0);
      const shortfall = projectedMem - CARD_CAPACITY_GIB;
      if (shortfall > 0) {
        // 挑选能覆盖 shortfall 的省显存旋钮补全套包
        const chosenSavers = savers.filter(sv => -learnedMemDelta[sv] >= shortfall);
        for (const sv of chosenSavers) {
          const candidate = [...desired, sv];
          const res = evaluateHardware(candidate);
          if (res.ok && res.speedup > bestBundle.speedup) {
            bestBundle = { knobs: candidate, speedup: res.speedup, peakMemGib: res.peakMemGib };
          }
        }
      }
    }
  }
  return { learnedMemDelta, bestBundle };
}

// 2. 跨硬件经验迁移：直接照搬 H20 配置 vs 区分 kernel / balance 作用域过滤迁移到 H100
const h20ExperiencePack = [
  { id: 'tp_degree_2', kind: 'balance', sourceSku: 'H20', h20LogGain: Math.log(1.24), trueH100LogGain: Math.log(0.96) },
  { id: 'te_fp8_attn', kind: 'balance', sourceSku: 'H20', h20LogGain: Math.log(1.06), trueH100LogGain: Math.log(0.92) },
  { id: 'moe_grouped_gemm', kind: 'kernel', sourceSku: 'H20', h20LogGain: Math.log(1.92), trueH100LogGain: Math.log(1.90) },
];

function transferToH100(pack, scopeAware) {
  const selected = pack.filter(effect => {
    if (!scopeAware) return effect.h20LogGain > 0; // 无脑照搬所有在 H20 上正收益的开关
    // 作用域门控：kernel 级机制允许跨 SKU 热启动，拓扑敏感的 balance 机制跨 SKU 不直接采信旧正号
    if (effect.kind === 'kernel') return effect.h20LogGain > 0;
    return effect.sourceSku === 'H100' && effect.h20LogGain > 0;
  });
  const totalH100LogGain = selected.reduce((acc, e) => acc + e.trueH100LogGain, 0);
  return {
    appliedMechanisms: selected.map(e => e.id),
    realizedH100Speedup: Number(Math.exp(totalH100LogGain).toFixed(3)),
  };
}

const greedyResult = runGreedySingleIncumbent();
const bundleResult = runCensoredLedgerBundleSearch();
const naiveReplayH100 = transferToH100(h20ExperiencePack, false);
const scopeAwareTransferH100 = transferToH100(h20ExperiencePack, true);
```

算例跑出来的结果对比非常鲜明：单擂主贪心爬山遇到 `recompute_off` 的 OOM（91 GiB > 80 GiB）和 `liger_ce_off` 的单步微降（`0.97×`）两边都走不通，最终被困在无法关闭重算的局部盆地（`1.52×`）；而从 OOM 缺口学出 `+18 GiB` 代价并执行 **Bundle Completion** 后，系统自动凑出 `recompute_off + compile_flex + liger_ce_off`（显存恰好 `72 + 18 + 6 - 16 = 80 GiB`），一举解锁 `2.55×` 组合收益。同样，在跨硬件迁移中，无脑重放 H20 套餐会被两项发生符号翻转的 `balance` 开关拖累（从 `1.90×` 掉到 `1.678×`），而作用域感知检索只迁移跨卡稳健的 `kernel` 机制，精准避开了负迁移陷阱。

## 六、四类分布式训练实测与构建 RSI 系统的四条工程铁律

在论文 [§6](https://arxiv.org/abs/2611.11558) 的端到端评测中，InfraRSI 在四类单机与多机稠密/MoE 训练负载上与开放源码编辑的 RE-Bench、Auto-Research 以及纯配置调优器 OptiCo 进行了同契约正面对照（MFU 统一按每张 GPU 非稀疏 BF16 峰值 `989.5 TFLOP/s` 折算）：

| 训练工作负载与硬件集群 | 初始基线 MFU（步耗时） | OptiCo（仅调旋钮） | Auto-Research | RE-Bench | InfraRSI | 核心发现的“旋钮 + 源码补丁”协同组合 |
| --- | --- | --- | --- | --- | --- | --- |
| **Qwen3.5-9B**（`8×H100`） | 25.3%（1.62 s） | 1.24×（31.5%） | 1.53×（38.6%） | 1.62×（40.9%） | **1.73×（43.8%）** | 显存账本配对省出空间关重算 + micro-batch 2 + 融合归一化 |
| **Gemma-4-26B-A4B MoE**（`8×H200`） | 6.4%（3.38 s） | 1.32×（8.4%） | 1.29×（8.3%） | 1.33×（8.5%） | **2.75×（17.6%）** | 显存组合补全（`torch.compile` + 关 Liger + 关重算）+ 缓存 FlexAttention |
| **Qwen3.8-27B**（`8×H200`） | 29.3%（4.50 s） | 1.19×（35.0%） | 1.39×（40.8%） | 1.38×（40.6%） | **1.55×（45.4%）** | 省显存配对 + 融合 RMSNorm/RoPE/SwiGLU 算子 + 选择性重算 |
| **Qwen3.5-35B-A3B MoE**（`16×H100` 双节点） | 8.7%（1.89 s） | 1.17×（10.3%） | 1.17×（10.2%） | 1.17×（10.3%） | **1.51×（13.2%）** | 逆向探测 32 通道 NCCL + 融合 SwiGLU 与分桶梯度范数补丁叠加 |
| **四负载汇总（几何平均加速 / 平均 MFU）** | **17.4%** | 1.23×（21.3%） | 1.34×（24.5%） | 1.37×（25.1%） | **1.83×（30.0%）** | 单机/多机、稠密/MoE 全线超越纯调参与单擂主编码 Agent |

此外，在 `8×H100` 的 Qwen3.5-9B 跨硬件经验迁移控制实验（排除了同负载同卡型的历史记录，纯粹检验跨 SKU 迁移）中，结构化经验迁移把最终加速比从冷启动的 **1.70× 提升至 1.82×**，并在**第 9 次试验（仅耗费 2.97 GPU·h）** 就达到了峰值对数加速的 90% 阈值，而冷启动与不过滤的全量检索在预算耗尽时均未能触及这一水位。

把本文拆解的四篇 2026 年代表性工作放在一起，无论你要做的是 Agent Harness 自演进、GPU Kernel 自动合成还是训练/推理系统自调优，都可以提炼出四条通用的 **RSI 工程设计铁律**：

1. **先分清“推理期多试几次”与“跨轮次持久沉淀”**：没有持久化产物与跨轮次复用的单任务反思不是 RSI；做系统设计时必须明确每一轮到底把什么结构化资产留给了下一轮。
2. **永远把验证器与计时器锁在模型的编辑权限之外**：用加密哈希锁死评测与计时脚本，同时核对负载、数值收敛与外层墙钟一致性，并把失败试验的算力开销全额计入账本，防止奖励作弊与“错误棘轮”污染基线。
3. **警惕小样本重复择优的胜者诅咒与算力混杂**：不要用同一份几十题的迷你集合既当选择器又当成绩单；晋升前必须在同等预算约束下通过独立保留集或新鲜背靠背重跑的校准噪声门限。
4. **把失败变成结构化先验，并按物理机理约束跨环境迁移**：OOM 缺口和最小冲突组合本身就是高价值的定量约束；跨模型或跨硬件复用经验时，必须按 Roofline 与拓扑作用域过滤，永远用目标环境的实测后验去校准历史先验。

> **证据边界说明**：本文引用的五级自主性分类、预注册选择集虚高幅度（13–20 个百分点）、Harness 收益归因占比（54% 过拟合 / 14% 测试期算力）以及 InfraRSI 在 `8×H100`、`8×H200`、`16×H100` 上的加速比（几何平均 1.83×、最高 2.75×、MFU 17.4%→30.0%）与 1,212 次离线验证审计统计，均严格归因于对应论文作者的公开报告（arXiv 预印本公开不等于同行评审定稿或本地集群复现）。本文内嵌的两段 JavaScript 算例运行在本地 CPU 上，用于验证重复择优下的胜者诅咒统计机制、OOM 下界组合补全逻辑以及跨硬件作用域过滤，不能替代真实多机 GPU 集群训练与编译性能实测。

## 参考资料

1. Yi Duan, Ying Liu, Zirui Tang, et al. *The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement*. [arXiv:2609.11873](https://arxiv.org/abs/2609.11873)（2026-09-10 v1 / 2026-09-22 v3）。
2. Litao Hu, Yutong Tang. *The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules*. [arXiv:2610.09239v1](https://arxiv.org/abs/2610.09239v1)（2026-10-07）。
3. Wenxuan Ding, Qin Lu, Changlong Yu, Sha Li, Shuowei Jin, Xin Liu, Zhenyu Shi, Greg Durrett. *Harness-Delta Attribution: Dissecting Gains From Harness Evolution*. [arXiv:2610.22466v1](https://arxiv.org/abs/2610.22466v1)（2026-10-15）。
4. InfraRSI Team, Yuchuan Tian, Haocheng Mei, Ye Yuan, Chao Xu, Boxun Li, Guohao Dai, Kai Han, Allen Chen, Yunhe Wang, Yu Wang. *InfraRSI: Harnessing Recursive Self-Improvement for Training Infrastructure*. [arXiv:2611.11558v1](https://arxiv.org/abs/2611.11558v1)（2026-11-08；开源仓库：[github.com/TokenRhythm/InfraRSI](https://github.com/TokenRhythm/InfraRSI)）。
