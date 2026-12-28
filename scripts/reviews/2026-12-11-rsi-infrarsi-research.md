# RSI（递归自我改进）与 InfraRSI：研究与写作交接

- 日期：2026-12-11；正文：`_posts/2026-12-11-recursive-self-improvement-infrarsi-verified-harness.md`。
- 用途：建立 2026 年 RSI（Recursive Self-Improvement，递归自我改进）的概念边界（区分单任务反思与跨轮次持久演进、五级自主性阶梯）、统计与归因陷阱（胜者诅咒、Harness 收益混杂），并深入剖析 InfraRSI 如何将双层有界 RSI 落地到分布式稠密与 MoE 大模型训练基础设施。
- 一手材料：
  1. Yi Duan 等 35 位作者，[The Last AI Built by Humans: Toward Genuine Recursive Self-Improvement](https://arxiv.org/abs/2609.11873)（2026-09-10 v1 / 2026-09-22 v3）。
  2. Litao Hu, Yutong Tang，[The Winner's Curse in LLM Self-Improvement Loops: Selection Noise, Lock-in, and Acceptance Rules](https://arxiv.org/abs/2610.09239v1)（2026-10-07）。
  3. Wenxuan Ding 等，[Harness-Delta Attribution: Dissecting Gains From Harness Evolution](https://arxiv.org/abs/2610.22466v1)（2026-10-15）。
  4. InfraRSI Team（Yuchuan Tian 等），[InfraRSI: Harnessing Recursive Self-Improvement for Training Infrastructure](https://arxiv.org/abs/2611.11558v1)（2026-11-08，HTML 全文：[arxiv.org/html/2611.11558v1](https://arxiv.org/html/2611.11558v1)，代码：[TokenRhythm/InfraRSI](https://github.com/TokenRhythm/InfraRSI)）。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| RSI 最低工程判据（跨任务持久变更 + 跨轮次递归复用，单任务试错不算 RSI）与 L1–L5 五级自主性路线图 | `2609.11873` 摘要与核心路线图 | 明确指出高阶 L4–L5 目前仅停留在受限原型，2026 年生产有效系统主要处于 L2–L3 有界闭环。 |
| 重复使用小选择集的选择噪声、胜者诅咒与锁定效应（$$n=16$$ 代理分数虚高 13–20 个百分点，$$n=256$$ 虚高 1–5 个百分点；Banking77 $$n=16$$ 代理涨 +12.5 分而独立保留集跌 -0.6 ± 0.7 分） | `2610.09239v1` 摘要、§3、§5.2–§5.3 | 该论文同时指出单纯更换部分接受规则未必在全流程击败贪心，核心建议是独立保留集评估与不确定性报告；InfraRSI 则在基础设施场景使用校准集群噪声 + 同 GPU 独立背靠背重跑解决晋升验证。 |
| Harness 自动演化收益三分解（21 个显著提升设置中，平均 54% 来自搜索集过拟合、14% 来自测试期额外推理算力，ALFWorld 个别演化出零模型调用硬编码控制器） | `2610.22466v1` 摘要、§3–§5 | 归因针对固定权重模型的 Harness 演化框架（Meta-Harness、SkillOpt、AHE）。 |
| 训练基础设施 RSI 四类失效模式：奖励作弊与计时偏移、跨两个数量级集群噪声（0.04%–0.10% vs 6%+）、零样本 LLM 先验负相关（$$r \in [-0.49, -0.06]$$，`+2%` vs `+55%` 图编译、减速 vs `+10.2%` 32 通道 NCCL）、单擂主 OOM 悬崖（关重算 `+18 GiB` 缺口 vs 关 Liger `-14 GiB` 配对得 `2.75×`） | `2611.11558v1` §2.1–§2.2、Table 1 | 明确归因于论文在四类稠密/MoE 训练仓库上的审计实验。 |
| 五阶段工作流（`init → doctor → run → report → apply`）、`frozen_files` SHA-256 锁定、失败试验全成本记账、5 层 16 项不变量验证器（1,212 次离线重审拒绝 400 次占 33.0%，L4 42 次触发 / 41 次首因淘汰且 39 次独拦，L5 触发 158 次时序不一致） | `2611.11558v1` §3.1–§3.4、Table 2、§6.3 | 无候选过关时交付 `1.00×` 并保留全部失败成本。 |
| 预算组合搜索（3 起点初始化、Cholesky 时间代理 + 右删失 Tobit 显存账本、逆向探测、最小冲突元组、Bundle Completion、大旋钮信赖域逃逸与分组测试补丁堆叠） | `2611.11558v1` §4.1–§4.3 | Qwen3.5-9B `8×H100` 经验起点 Trial 1 达 `1.55×`，终达 `1.73×`。 |
| 跨硬件 Roofline 符号翻转（Table 3：H20 vs H100/H200 上 `tp=2` `+24% → -4%`、`te_fp8_attn` `+6% → -8%`，MoE `alltoall+grouped_gemm` `+92% → +85%–110%`）与 71 种规范机制结构化经验协议 | `2611.11558v1` §5.1–§5.3、Table 3 | 区分 `kernel` 与拓扑敏感 `balance` 机制的作用域门控（`balance` `covered` 需 GPU 型号、节点数、单机卡数、跨机网络、参数规模分桶与并行布局全一致）；历史经验仅做热启动与先验初始化。 |
| 四负载实测（Table 4：几何平均 `1.83×`，平均 MFU `17.4% → 30.0%`，优于 RE-Bench `1.37×`、Auto-Research `1.34×`、OptiCo `1.23×`）与跨 SKU 迁移（Table 5：`1.70× → 1.82×`，Trial 9 / `2.97 GPU·h` 达 90% 峰值） | `2611.11558v1` §6.1–§6.2、Table 4–5 | 全部为作者报告的预印本实验数据，非本地 GPU 复现。 |

原创 CPU 算例：`scripts/reviews/rsi-infrarsi-examples.mjs` 直接从正文提取 `rsi-winners-curse` 与 `infrarsi-bundle-and-transfer` 两段代码运行，在 100 组确定性随机种子上验证 $$n=16$$（虚高 `+14.04pp`，误提交 `1.82`，真实收益 `-1.89%`）vs $$n=256$$（虚高 `+2.55pp`，真实收益 `+4.87%`）的胜者诅咒虚高及新鲜样本背靠背门控的防误提交与权衡（误提交 `1.82 → 0.05`，真实收益 `+0.75%`）；在 16 种穷举子集真值下验证从 OOM 缺口提取 `+18 GiB` 下界并执行 Bundle Completion 精确命中全局可行最优（`2.55×`，80 GiB），对比单擂主贪心卡在局部盆地（`1.52×`）；并验证跨 SKU 作用域过滤避开 `balance` 符号翻转负迁移（`1.90×` vs `1.678×`）以及论文 Table 4 几何均值与平均 MFU 核算。
