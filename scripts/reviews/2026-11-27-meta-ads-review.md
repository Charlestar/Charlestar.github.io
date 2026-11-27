# Meta 机会容量案例独立审核

- 日期：2026-11-27。完整审读正文、两段教学算例、配套专项及全部引用；未修改旧文章。
- 独立通读 [10 月工程文](https://engineering.fb.com/2026/10/12/ml-applications/turning-opportunistic-ai-inference-capacity-into-better-ads-recommendations/)正文，以及 [11 月 Intelligent Delivery](https://engineering.fb.com/2026/11/11/ml-applications/intelligent-delivery-serve-better-ads/)正文。前者明确描述正在运营的系统；发布日期不等于上线日期。本文是广告推荐服务案例，不是 LLM token 吞吐测试。
- 核对 RMA/SBM 的资源组合、基线隔离、反馈与本地减载、增量价值探索及未来工作。正文没有把仍在开发的跨机制自动分配写成已落地能力。
- 核对约 10% 的时间跨度与整体平台归因；没有把它变成两个机制的独立上线收益、点击率增幅，或混入另一项离线 benchmark。

## 修订与复算

1. 将开头资源撤回后的表述改为系统的设计目标，避免把公开方案说明扩大为任意故障下服务必不受损的保证。
2. 给预算式补充 r、s 为非负整数。否则连续松弛可取 r=3、s=2.5，得到 14，与代码离散最优值 13 不是同一问题。
3. 三个代码输出分别为 `(13, 3, 2)`、`(8, 0, 4)`、`(0, 0, 0)`；增量概率例分别为 0.2、0.8 个百分点，绝对概率与增量排序相反。数字均为明确标注的教学假设。

实际运行 `node scripts/reviews/meta-ads-opportunistic-examples.mjs` 通过：执行从正文提取的 Python，651 个整数预算对照独立递推 oracle，并核对概率增量反例。`git diff --check` 通过（未暂存新文件并不由该命令完整覆盖）。

在以上范围内可交主审验证与发布。没有访问 Meta 内部服务、复现 PID/在线实验或实测其 SLO；CPU 预算检查不证明生产稳定性或业务收益。站点构建和页面检查由主审另行记录。
