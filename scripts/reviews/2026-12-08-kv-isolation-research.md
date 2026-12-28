# 分离式推理 KV 跨请求隔离：研究与写作交接

- 日期：2026-12-08；正文：`_posts/2026-12-08-disaggregated-kv-cache-isolation-deferred-release.md`。
- 用途：核对 SGLang 联合 Cloudflare 披露的分离式 P/D KV Cache 跨请求隔离事故时间线、分布式 Use-After-Free 机理、延迟释放（Deferred KV Release）与社区审计硬化 PR、可选 GPU Adler-32 校验取舍以及 2×H100/2×H200 性能基准边界。
- 一手材料：SGLang Team，[SGLang security update: improving request isolation](https://www.lmsys.org/blog/2026-10-26-cf-security/)（2026-10-26）。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| Cloudflare Workers AI 生产事故（2026-08-27 至 2026-09-09，`@cf/zai-org/glm-5.3`，配置上下文 1,048,576 token vs Prefill 池容量 681,280 token） | 公告开篇背景与根因分析 | 单节点路径正常报错拒绝，事故仅出现在分离式 P/D 路径未于入口退役被拒请求的情形。 |
| 异步 RDMA 分布式 Use-After-Free 机理与 2×H200 Mooncake 复现（受害请求正常数到 80 后输出中止请求文本） | 公告核心竞态分析与复现段 | 指出无论 Push（RDMA WRITE）还是 Pull（RDMA READ），已提交 WR 均不可单条取消，长上下文（如 `#32758` 中 800K token 单次 30 GB）显著扩大竞态窗口。 |
| 入口准入退役（`#36988` 1-token 占位前向后退役；`#38935` 前移至 Prefill 初始化准入队列与 Decode 预分配队列入口）与 Router 配对取消（`sgl-router` `#39461`/`#41612`、`sgl-model-gateway` `#19524`/`#29017`，避免 300 s 槽位挂死；Decode→Prefill 单向引擎 `ABORT` `#27372`） | 公告第一层防御与控制面讨论 | 明确控制面配对取消与单向 `ABORT` 必要但不充分，仍需数据面延迟释放隔离在途写。 |
| Decode 侧延迟释放（`#35049`、NIXL `#35360`、v0.5.21 默认开启 `#41023`）与安全不等式 $$T_{\mathrm{hold}} > t_{\mathrm{abort\_propagation}} + t_{\mathrm{remaining\_chunks}} + t_{\mathrm{in\_flight\_call}}$$ | 公告延迟释放设计节 | 默认超时 30 s（建议 60–120 s），快路径全 rank `ABORT_ACK` 毫秒级释放，失败绝不插入 RadixAttention 前缀树；后续硬化随 `v0.5.22` 与 `v0.5.23` 合入。 |
| 社区审计硬化（`#38961`）：保活 ack 目标防 `clear()` 竞态 `#40645`、先注册追踪器再发 `ABORT` 与 MLA 非对称扇出 `#41402`、全失败路径入隔离 `#41404`、代际标记与 MORI 支持 `#37077`（`v0.5.22`）、发送失败扣留 ack 走超时 `#43719`（`v0.5.22`）/`#45973`（`v0.5.23`）、限制传输批次 `#32758`、HiCache 竞态 `#24226`/`#30899`、Decode HiCache 恢复（restore）TP 多 rank 共识 `#43562`、监控指标 `sglang:decode_deferred_kv_release_total{outcome}` `#41128`（`v0.5.22`） | 公告硬化补丁与可观测性节 | 健康集群应以 `outcome="drained"` 为主，避免把发送报错乐观当成已排空。 |
| GPU 端 Adler-32 校验（`#39500`，`--disaggregation-enable-kv-checksum`）及为何否决长度校验 | 公告纵深防御节 | 预期长度与 Success 来自同一 Prefill 记账路径，抓不住静默覆写；Adler-32 需额外全量读 KV 页与同步，故默认关闭。 |
| 延迟释放性能开销（2×H100 1P1D Mooncake，3 组对照各 7 轮共 21 次运行，吞吐变化均在 ±2% 内且 95% CI 跨零；2×H200 16 轮均值 -0.38%，CI -2.12% 至 +1.36%） | 公告性能评估节 | 全部归因于公告实测（2×H100 仅报告吞吐，未报告延迟指标），不外推至未测高异常中止风暴场景。 |

原创 CPU 算例：`scripts/reviews/kv-isolation-examples.mjs` 直接提取正文 `kv-isolation-quarantine` 与 `kv-adler32-integrity` 运行，验证无隔离立即释放触发 8 页静默污染、延迟释放多 rank 齐备校验、复用 roomId 时拦截陈旧 `generation` 回包、发送失败扣留 ack 强制走满超时兜底，以及 RFC 1950 标准向量 `adler32("Wikipedia") == 0x11e60398` 与静默篡改检出。未运行真实 RDMA 网卡或 SGLang 集群。
