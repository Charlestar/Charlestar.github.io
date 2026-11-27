# Meta 广告推理的机会容量：调研记录

- 站内已有召回、排序和 LLM 请求调度文章；本篇问题是广告推荐中可撤销的额外工作怎样获得有条件的算力，而不是介绍另一种 LLM batching。
- [2026-10-12 工程团队原文](https://engineering.fb.com/2026/10/12/ml-applications/turning-opportunistic-ai-inference-capacity-into-better-ads-recommendations/)：核对两种 elasticity levers、物理/逻辑隔离、两种反馈、服务端/客户端减载，以及末尾未来方向。首段和运营说明构成采用证据；发布日期不是投产日期。
- [2026-11-11 Intelligent Delivery](https://engineering.fb.com/2026/11/11/ml-applications/intelligent-delivery-serve-better-ads/)：核对第一段的时间范围、多产品场景及归因。不能把长期约 10% 的 ranking performance 分摊给 RMA、SBM；该文另一离线预测指标也不是在线收益。
- 写作顺序：排序漏斗中候选遗漏与预测误差 → 可以借用的 CPU/加速器组合 → 绝对价值与边际收益 → 回收容量时分钟与毫秒两层控制。文中预算与分组概率是原创教学例，不是 Meta 配置。专项只验证这些计算。
