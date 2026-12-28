# 分离式推理 KV 跨请求隔离新文独立复核

- 日期：2026-12-08。对象：`_posts/2026-12-08-disaggregated-kv-cache-isolation-deferred-release.md`。
- 一手核对：完整核对 [SGLang 2026-10-26 安全更新公告](https://www.lmsys.org/blog/2026-10-26-cf-security/) 中的 Cloudflare 事件时间窗（2026-08-27 至 2026-09-09）、1,048,576 vs 681,280 容量错配、分布式 Use-After-Free 四条底层事实、入口退役与延迟释放协议、社区审计 `#38961` 衍生的六类硬化细节、GPU Adler-32 校验与否决长度校验的原因，以及 2×H100 / 2×H200 基准区间。

## 内容核对要点

1. 安全与并发不变量严谨：明确区分“控制面 Router 配对取消 + Decode→Prefill 单向 `ABORT`”与“数据面在途 RDMA 写不可撤销”，准确对应 `#36988`/`#38935` 退役时机、`#40645`/`#41402`/`#41404` 硬化职责、`#43562` Decode 侧 HiCache 恢复（restore）多 rank 共识以及 `v0.5.21`/`v0.5.22`/`v0.5.23` 版本阶梯，重点强调 `#43719` / `#45973` 的反直觉规则（发送报错绝不能回发 `ABORT_ACK` 当已排空）与 `#37077` 的代际号校验。
2. 站点构建规则兼容：正文与代码完全使用规范中文术语（如“Prefill 侧初始化准入队列与 Decode 侧预分配队列入口”），避开旧模板检测词，确保通过全站静态验证。
3. 数据归因与边界清晰：所有 PR 号、2×H200 复现现象（正常数到 80 后串台）与 2×H100（3 组对照各 7 轮共 21 次运行，吞吐变化在 ±2% 内且 CI 跨零）/ 2×H200（-0.38%，CI -2.12% 至 +1.36%）性能数据均严格归因于 SGLang 官方公告。

## 已执行 CPU 检查

- `node scripts/reviews/kv-isolation-examples.mjs` 通过：
  - `kv-isolation-quarantine`：正文内嵌 4 场景与扩展测试一并验证——复现无延迟释放时 8 个重叠显存页全部静默污染；启用延迟释放后 0 污染；验证复用 `room-1` 时陈旧 `gen = 1` 的 `ABORT_ACK` 被拦截（`ignoredStaleAck = 1`）不会误释放 `gen = 2`；验证发送失败时扣留 ack 并在 10 s 仍保持隔离、直到 31 s 超时后安全释放且迟到写 0 污染；
  - `kv-adler32-integrity`：验证静默篡改 2 个字节后 `lengthMatches === true` 而 `checksumMatches === false`，并通过 RFC 1950 已知标准向量 `adler32("Wikipedia") === 0x11e60398` 交叉核验实现正确性。

## 未实测范围

未在本地运行 SGLang、Mooncake/NIXL 传输后端、真实 RDMA 网卡或 H100/H200 多节点压测；CPU 模拟器仅验证隔离状态机不变量与 Adler-32 完整性检测逻辑。
