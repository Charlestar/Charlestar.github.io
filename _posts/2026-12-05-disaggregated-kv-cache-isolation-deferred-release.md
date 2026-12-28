---
layout: post
title: "分离式推理的跨请求隔离：异步 RDMA KV 传输为何会引发分布式 Use-After-Free"
subtitle: "复盘 SGLang × Cloudflare 生产安全事件，拆解不可取消的在途 RDMA 写、延迟释放隔离协议、代际 ABORT_ACK 与 GPU 端 Adler-32 校验"
date: 2026-12-05
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: kv-cache-memory
series_order: 70
technology_year: 2026
mathjax: true
tags: [KV Cache, 分离式推理, SGLang]
---

从 [DistServe]({% post_url 2026-01-20-distserve-goodput-prefill-decode-disaggregation %}) 到 [Mooncake]({% post_url 2026-06-25-mooncake-kv-cache-centric-disaggregated-serving %}) 与 [NIXL]({% post_url 2026-07-28-nixl-kv-connector-disaggregated-transfer %})，Prefill/Decode 分离式推理已经成了长上下文大模型在线服务的主流架构：Prefill 节点算完首段 KV Cache，直接通过单边异步 RDMA 写进 Decode 节点预留好的 GPU 显存页里，几乎绕过接收端 CPU，延迟极低。

但性能跑得越快，内存生命周期的安全边界就越容易被忽略：**当一个请求在 KV 传输中途被取消或拒绝，Decode 节点到底什么时候才能安全地把这块显存还给分配器？**

2026 年 10 月 26 日，SGLang 团队联合 Cloudflare 披露了一起真实生产隔离事故的完整技术复盘（[SGLang Security Update: Improving Request Isolation](https://www.lmsys.org/blog/2026-10-26-cf-security/)）。2026 年 8 月 27 日至 9 月 9 日期间，Cloudflare Workers AI 上以分离式 P/D 模式部署的 `@cf/zai-org/glm-5.3` 出现跨请求状态串台：模型配置的上下文长度上限是 **1,048,576 token**，而 Prefill 侧 KV Cache 显存池实际只能容纳 **681,280 token**。单节点部署遇到超池请求会直接报错返回，但分离式路径下，被拒绝的请求却没能在入口彻底退役，依然滑进了 P/D 交接链路，导致 Decode 侧读到了未正确填充或残留着其他请求的显存页。

更有价值的是，团队没有止步于修补这一个入口 bug，而是顺藤摸瓜挖出了一整类**潜伏在所有异步 RDMA 分离式推理引擎里的共性缺陷——分布式 Use-After-Free（释放后重用）**。本文把这套故障机理、延迟释放隔离协议的六个硬化细节以及 GPU 端校验的取舍一次讲清楚。

## 一、分布式 Use-After-Free：在途 RDMA 写如何让两个租户静默串台

在单机单进程程序里，我们习惯认为“对象不再被本地变量引用，就可以立刻 `free()`”。但在分离式 P/D 推理集群中，这个假设是致命的。看一个四步竞态场景：

```text
时间线   Prefill 节点（远端写者）                    Decode 节点（显存所有者）
  t0     为请求 A 提交异步 RDMA WRITE ──▶           预分配 KV 槽位 [1..32] 给请求 A
  t1     请求 A 中途中止（断连 / 拒绝 / 超时）       Decode 收到中止信号，立即释放 [1..32]
  t2     （网卡队列 QP 中 A 的写请求仍在传输）       新请求 B 到来，分配到重叠槽位 [14..44]
  t3     A 的迟到 RDMA WRITE 落盘 ──────▶           静默覆写 [14..32]：B 的显存被 A 污染！
```

整个过程**不会触发段错误，不会抛异常，也不会留下一行报错日志**。单边 RDMA WRITE 由远端网卡经 PCIe 直接写入本地 GPU 显存，Decode 侧的 CPU 和推理调度器对此一无所知。公告中，团队在 2×H200 的 Mooncake RDMA 环境下直接复现了这一竞态：一个要求连续数数的受害请求，正常数到 80 后，因为其 KV 槽位被迟到的在途写静默覆写，模型输出毫无征兆地跳转成了另一个已中止请求的 Prompt 片段。

为什么不能简单地“取消掉那次传输”就算了？公告总结了四条绕不开的底层系统事实：

1. **分布式显存安全的第二前提**：一块 KV 显存能安全复用的充要条件，不只是“本地算子不再读写它”，更是**“整个集群里没有任何远端网卡队列（QP）仍握着指向这块显存的悬空指针”**。
2. **已提交的 RDMA 工作请求（WR）不可按条撤销——无论 Push 还是 Pull**：RDMA 协议没有取消单个已入队 WR 的动词；Python 线程也无法强行打断阻塞在 C++ 扩展里的 `batch_transfer_sync`；即使粗暴断开整条 QP 连接，已经发出在途的数据包仍可能把目标槽位的前半段字节写花。而且，就算把架构从 Prefill 推（RDMA WRITE）改成 Decode 拉（RDMA READ），同样的在途读写释放竞争依然对称地存在于两端。
3. **Router 配对取消与单向 `ABORT` 必要但不充分**：在路由层对 P/D 请求做配对取消（`sgl-router` PR `#39461`、`#41612`，`sgl-model-gateway` PR `#19524`、`#29017`：客户端断开时中止 Decode，Prefill 失败时主动丢弃 Decode，避免了槽位白白挂死 300 秒），再由 Decode 侧向所有对应 Prefill rank 发送引擎内单向 `ABORT` 通知（PR `#27372`），只能阻止**还没提交的新分块**继续发送，挡不住**已经塞进 C++ 调用或网卡硬件队列的在途传输**。
4. **长上下文同时把三个风险因子拉到最大**：当上下文从 4K 迈向 128K–1M token，一次 KV 迁移的数据量动辄数十 GB（公告提到 PR `#32758` 中一个 800K token 请求的单次 Mooncake 调用就搬运了 **30 GB**），传输时长从毫秒变成秒级乃至分钟级——在途窗口越宽、长尾抖动越重、用户中途取消请求的概率也越高。

## 二、第一道防线：准入即退役，堵死半截交接

回到 Cloudflare 事故最初的触发入口：如果一个请求虽然没超过模型声明的最大位置编码长度，却已经超过了当前 Prefill 节点实际可分配的 KV 池上限，或者触发了其他准入校验失败，最初的应急修复（PR `#36988`）是在 Prefill 执行完 1-token 占位前向后的结果处理阶段退役该中止请求；随后的 PR `#38935` 将拦截彻底前移至 **Prefill 侧初始化准入队列与 Decode 侧预分配队列入口**，在 P/D 建立任何交接状态与元数据映射之前就**立刻原地退役并返回错误**。

核心原则很朴素：**绝不让已注定失败的请求继续走完 P/D 握手、注册远端显存地址，或者在 Prefill 侧勉强塞一个 1-token 占位前向再把烂摊子交接给 Decode**。与此同时，配合 Router 配对取消（`sgl-router` `#39461`/`#41612`、`sgl-model-gateway` `#19524`/`#29017`）与 Decode 向各 Prefill rank 的单向 `ABORT` 通知（`#27372`），保证客户端中途断连或 Prefill 失败时 P/D 两端在控制面第一时间对齐状态。

## 三、核心防线：Decode 侧延迟释放（Deferred KV Release）与六个硬化细节

入口拦截只防“根本不该开始的传输”；对于已经合法开工、跑到一半才中止的请求，唯一物理上站得住脚的解法是**隔离等待（Quarantine Hold）**——在 SGLang 中称为**延迟 Decode 侧 KV 释放（Deferred Decode-Side KV Cache Release）**（PR `#35049`、NIXL 后端 `#35360`，并于 **v0.5.21 通过 PR `#41023` 默认开启**；后续代际号/MORI 支持、发送失败扣留 ack 与监控指标等硬化补丁分别随 **v0.5.22** 与 **v0.5.23** 逐步合入）。

它的核心思想非常直观：当一个传输中的请求失败或中止时，Decode 侧**绝不立刻把它的显存槽位归还给空闲池，也绝不把未完成的残缺页挂进 [RadixAttention]({% post_url 2026-03-24-SGLang与RadixAttention详解 %}) 前缀树**，而是把这些槽位扣押在隔离区里，直到满足核心安全不等式：

$$
T_{\mathrm{hold}} > t_{\mathrm{abort\_propagation}} + t_{\mathrm{remaining\_chunks}} + t_{\mathrm{in\_flight\_call}}
$$

等式右侧三项分别是：中止控制信号传到 Prefill 的耗时、Prefill 本地队列里尚未排空的剩余分块耗时，以及已经陷入 C++/网卡底层的在途传输调用彻底结束的耗时。

### 快慢双路径释放与隔离容量估算

为了兼顾安全性和显存周转率，延迟释放设计了**快慢双路径**：

- **快路径（排空确认，毫秒级）**：Prefill 侧每个参与传输的 rank 按 room 排空该请求已提交的在途块后，主动向 Decode 回发 `ABORT_ACK`；Decode 集齐**所有相关 rank 的 `ABORT_ACK`** 后，即可证明远端再无在途写，立刻把槽位归还分配器。
- **兜底路径（有界超时，秒级）**：万一 Prefill 节点崩溃、网络失联或某次底层调用异常无法给出安全确认，Decode 就按隔离上限 $$T_{\mathrm{hold}}$$（默认 `30 s`，长上下文或高抖动网络建议 `60–120 s`）等到超时后再释放。

在最坏的“所有中止都走超时兜底”假设下，由排队论 Little’s Law 可直接估算隔离区瞬时多占的 KV 容量：

$$
C_{\mathrm{quarantine}} \approx \lambda_{\mathrm{abort}} \cdot T_{\mathrm{hold}} \cdot P_{\mathrm{req}}
$$

其中 $$\lambda_{\mathrm{abort}}$$ 为每秒异常中止请求数，$$P_{\mathrm{req}}$$ 为单条中止请求平均预分配的 KV 页数。正常集群里绝大多数中止都会走毫秒级 `ABORT_ACK` 快路径，实际额外显存占用几乎可以忽略；只有出现大规模对端失联时，这个公式才决定需要预留多少隔离水位。

### 社区审计揪出的六个分布式硬化细节

把“发 `ABORT` → 等 `ABORT_ACK` → 释放”写进 PPT 只需要三行，但真正扛住生产环境并发地狱的，是社区安全审计（`#38961`）之后一连串硬核补丁封堵的六个边界漏洞：

1. **保活 ack 目标、先布防再发 `ABORT`，并支持非对称并行扇出（`#40645`、`#41402`）**：`#40645` 修复了 `clear()` 竞态，确保在途写排空前不会过早清空 ack 接收目标；`#41402` 则保证 Decode 先在本地注册 ack 追踪器再发送 `ABORT`（避免网络够快时 `ABORT_ACK` 先一步到达而被当作未知包丢弃、槽位白白挂满 30 秒），并支持在 MLA 等 `prefill TP < decode TP` 场景下由单个 Prefill rank 把同一条 `ABORT_ACK` 扇出（fan-out）给所有对应的 Decode rank。
2. **每一种失败路径都必须进隔离（`#41404`）**：早期实现只对 Decode 主动发起的 abort 挂起隔离，忽略了传输层报错、握手超时等其他失败分支——只要漏掉任何一条异常路径直接 `free()`，悬空 RDMA 写就能从那条缝钻进来。
3. **给 `ABORT` / `ABORT_ACK` 挂代际号并覆盖 MORI 后端（Generation Tag，`#37077`，随 `v0.5.22` 合入）**：房间号（room ID）在高并发下会被迅速复用。如果上一代 `gen = 1` 迟到的 `ABORT_ACK` 恰好飘进已经分配给 `gen = 2` 的同一个 room ID，就会把新一代仍在传输中的槽位提前放行！为每次分配递增单调 `generation` 并严格校验 `(room_id, generation)`，彻底消除陈旧回包误杀。
4. **发送报错绝不能当作“已排空”回发 ack（`#43719` Mooncake 于 `v0.5.22` 合入、`#45973` NIXL/MORI 于 `v0.5.23` 合入）**：这是最反直觉却最致命的一条！当底层 `batch_transfer_sync` 返回错误或超时，程序员常顺手在 `except` 分支里给对端回一个 `ABORT_ACK` 表示“我这边退出了”。但**API 报超时/错误并不等于网卡硬件已经停止重传在途数据包**！正确做法恰恰相反：**只要排空未干净确认，就必须扣留 ack，强迫 Decode 端老老实实走完整个超时隔离窗口 $$T_{\mathrm{hold}}$$**。
5. **限制单次同步传输批次上限（`#32758`）**：新增 `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES` 控制单次调用的索引数上限，把 800K token、30 GB 的巨型传输切成有界小块，压低 $$t_{\mathrm{in\_flight\_call}}$$ 的上界，不让一次卡死的传输长时间钉死大片显存。
6. **修补同族竞争并挂上监控指标（`#24226`、`#30899`、`#43562`、`#41128`，其中 `#41128` 随 `v0.5.22` 合入）**：同步封闭了 HiCache 层类似的异步换出/释放竞态，以及 Decode 侧 **HiCache 恢复（restore）的 TP 多 rank 共识分歧**（`#43562`，将各 rank 恢复结果并入已规约的 KV 轮询中，防止多 rank 队列失配与调度器失同步），并新增 Prometheus 指标 `sglang:decode_deferred_kv_release_total{outcome}`——运维团队只要盯住 `outcome="drained"` 与 `outcome="timeout"` 的比例就能立刻判断隔离健康度：健康集群应当几乎全是 `drained`，一旦 `timeout` 陡增，就意味着远端排空链路或网络出现了真实异常。

下面这段可在 CPU 上直接运行的 JavaScript 模拟器完整还原了上述状态机：先展示“无延迟释放”时 A 与 B 的显存页重叠污染，再逐项验证延迟释放、多 rank 齐备校验、陈旧 `generation` 回包拦截，以及“发送失败扣留 ack 转超时兜底”四条硬不变量。

<!-- example: kv-isolation-quarantine -->
```javascript
// 模拟分离式 P/D Decode 侧 KV 槽位生命周期与延迟释放隔离协议
class DecodeKvPool {
  constructor(totalPages, { deferredRelease = true, holdTimeoutMs = 30000 } = {}) {
    this.deferredRelease = deferredRelease;
    this.holdTimeoutMs = holdTimeoutMs;
    this.freePages = Array.from({ length: totalPages }, (_, i) => i);
    this.ownerOfPage = new Map(); // page -> requestId（用于检测跨请求静默覆写）
    // 简化模型按 roomId 建键，假设同一 roomId 在当前隔离条目释放后才复用（单活跃代际）
    this.quarantine = new Map();  // roomId -> { reqId, gen, pages, expectedRanks, ackedRanks, releaseAt }
    this.nextGen = 1;
    this.outcomes = { drained: 0, timeout: 0, ignoredStaleAck: 0 };
    this.silentCorruptions = 0;
  }

  allocate(reqId, roomId, count) {
    const pages = this.freePages.splice(0, count);
    if (pages.length < count) throw new Error('OOM: insufficient free pages');
    for (const p of pages) this.ownerOfPage.set(p, reqId);
    const gen = this.nextGen++;
    return { reqId, roomId, gen, pages };
  }

  // 请求在传输中途异常中止
  abortTransfer(alloc, expectedPrefillRanks, nowMs) {
    if (!this.deferredRelease) {
      // 危险旧路径：立即释放回空闲池，不等待远端在途 RDMA 排空
      this._returnPages(alloc.pages);
      return;
    }
    // 先在本地建隔离与 ack 追踪，再向远端发送带 generation 的 ABORT
    this.quarantine.set(alloc.roomId, {
      reqId: alloc.reqId,
      gen: alloc.gen,
      pages: alloc.pages,
      expectedRanks: expectedPrefillRanks,
      ackedRanks: new Set(),
      releaseAt: nowMs + this.holdTimeoutMs,
    });
  }

  // 处理 Prefill 发回的代际 ABORT_ACK；发送失败时 Prefill 扣留 ack（sendFailed = true）
  onAbortAck(roomId, gen, rankId, sendFailed = false) {
    if (sendFailed) return false; // 关键规则 (#43719/#45973)：失败不可当已排空，走超时兜底
    const entry = this.quarantine.get(roomId);
    if (!entry || entry.gen !== gen) {
      this.outcomes.ignoredStaleAck += 1; // 拦截上一代复用 roomId 的陈旧 ack (#37077)
      return false;
    }
    entry.ackedRanks.add(rankId);
    if (entry.ackedRanks.size >= entry.expectedRanks) {
      this._returnPages(entry.pages);
      this.quarantine.delete(roomId);
      this.outcomes.drained += 1;
      return true;
    }
    return false;
  }

  // 时间推进：释放已满足安全隔离超时的条目
  tick(nowMs) {
    for (const [roomId, entry] of this.quarantine.entries()) {
      if (nowMs >= entry.releaseAt) {
        this._returnPages(entry.pages);
        this.quarantine.delete(roomId);
        this.outcomes.timeout += 1;
      }
    }
  }

  // 模拟远端网卡的在途单边 RDMA WRITE 落盘
  remoteRdmaWriteLands(senderReqId, targetPages) {
    for (const p of targetPages) {
      const currentOwner = this.ownerOfPage.get(p);
      if (currentOwner !== undefined && currentOwner !== senderReqId) {
        this.silentCorruptions += 1; // 静默覆写了其他租户的 KV 显存页！
      }
    }
  }

  _returnPages(pages) {
    for (const p of pages) this.ownerOfPage.delete(p);
    // 放回空闲队列头部，模拟高周转下最容易立刻复用的分配器行为
    this.freePages.unshift(...pages);
  }
}

// 场景 1：无延迟释放 -> 请求 A 中止后立即释放，请求 B 分到重叠页，A 的在途写静默污染 B
const unsafePool = new DecodeKvPool(16, { deferredRelease: false });
const reqA1 = unsafePool.allocate('reqA', 'room-7', 8);
unsafePool.abortTransfer(reqA1, 2, 100);
const reqB1 = unsafePool.allocate('reqB', 'room-8', 8);
unsafePool.remoteRdmaWriteLands('reqA', reqA1.pages); // 迟到写落盘

// 场景 2：开启延迟释放 -> 槽位被隔离，请求 B 分到完全不相交的页，迟到写零污染
const safePool = new DecodeKvPool(16, { deferredRelease: true, holdTimeoutMs: 30000 });
const reqA2 = safePool.allocate('reqA', 'room-7', 8);
safePool.abortTransfer(reqA2, 2, 100);
const reqB2 = safePool.allocate('reqB', 'room-8', 8);
safePool.remoteRdmaWriteLands('reqA', reqA2.pages); // 落盘在隔离页上，不伤及 reqB
safePool.onAbortAck('room-7', reqA2.gen, 0);
safePool.onAbortAck('room-7', reqA2.gen, 1); // 两 rank 均排空确认，快路径释放

// 场景 3：复用 roomId 时，拦截上一代迟到的陈旧 generation ABORT_ACK (#37077)
const stalePool = new DecodeKvPool(16, { deferredRelease: true, holdTimeoutMs: 30000 });
const gen1 = stalePool.allocate('req1', 'room-1', 4);
stalePool.abortTransfer(gen1, 1, 0);
stalePool.tick(30000); // gen1 超时释放后，room-1 被新一代复用
const gen2 = stalePool.allocate('req2', 'room-1', 4);
stalePool.abortTransfer(gen2, 1, 31000);
const releasedByStale = stalePool.onAbortAck('room-1', gen1.gen, 0); // false：陈旧 ack 被拦截
const releasedByFresh = stalePool.onAbortAck('room-1', gen2.gen, 0); // true：匹配当前代际才释放

// 场景 4：发送失败时扣留 ack，强制走满超时隔离窗口 (#43719/#45973)
const failPool = new DecodeKvPool(16, { deferredRelease: true, holdTimeoutMs: 30000 });
const failReq = failPool.allocate('reqFail', 'room-9', 6);
failPool.abortTransfer(failReq, 1, 1000);
const earlyRelease = failPool.onAbortAck('room-9', failReq.gen, 0, true); // sendFailed=true -> 扣留
failPool.tick(31000); // 等满 30 s 超时兜底后才安全归还
```

## 四、纵深防御：可选 GPU 端 Adler-32 校验，以及为什么“只核对长度”没有用

延迟释放堵住了已知的竞态释放路径，但如果面对硬件静默位翻转、第三方传输库缺陷或未知协议错位，系统能不能在 Decode 开始生成之前再做一道内容级兜底？

SGLang 为此新增了可选的 **GPU 端 KV 校验和**（PR `#39500`，启动参数 `--disaggregation-enable-kv-checksum`）：

1. Prefill 节点在发出 KV 前，直接在 GPU 上对本次涉及的 KV 与模型状态页计算 **Adler-32 校验和**，并附带在最后一个传输块中；
2. Decode 节点在把该请求正式放进运行批次之前，在 GPU 上对刚收到的 KV 页独立重算 Adler-32 并比对；如果请求中途遭遇显存紧张被抢占回退（retraction），校验和元数据也会随请求一并保留，防止恢复后误判。

这里有一个特别值得写进系统设计教材的工程辩论：**为什么 SGLang 团队明确否决了看起来几乎零开销的“传输长度校验（length check）”？**

原因一针见血：**Prefill 上报的“预期字节长度”和触发传输完成的 `Success` 状态，本来就出自同一套元数据记账路径！** 哪怕物理显存里的字节在传输途中已经被另一个请求的在途 RDMA WRITE 覆盖成了完全不同的浮点数，发送端记录的“发了多少字节”和接收端记录的“收了多少字节”依然会丝毫不差地相等。长度校验只能抓“少发了一整块”，对**静默内容篡改（silent overwrite）**完全失明；唯有真正扫过实际载荷字节的校验和才能抓出真凶。

当然，纵深防御并非免费：GPU 端重算 Adler-32 需要额外把整批 KV 页从 HBM 读一遍并引入一次同步校验，在超长上下文下会带来可观的显存带宽开销，因此该选项**默认关闭**，供对多租户强隔离有硬性合规要求的线上环境按需打开。

下面这段标准 Adler-32 算例直观验证了这一结论：当迟到的在途写静默篡改了请求 B 的 2 个字节时，长度检查毫无警觉，而 Adler-32 立即检出差异。

<!-- example: kv-adler32-integrity -->
```javascript
// 标准 RFC 1950 Adler-32 校验和（演示为何长度检查抓不住静默覆写）
function adler32(bytes) {
  const MOD_ADLER = 65521;
  let a = 1;
  let b = 0;
  for (let i = 0; i < bytes.length; i += 1) {
    a = (a + bytes[i]) % MOD_ADLER;
    b = (b + a) % MOD_ADLER;
  }
  return ((b << 16) | a) >>> 0;
}

const cleanKvPayload = new Uint8Array([12, 34, 56, 78, 90, 11, 22, 33, 44, 55, 66, 77]);
const expectedLen = cleanKvPayload.length;
const expectedChecksum = adler32(cleanKvPayload);

// 模拟请求 A 的迟到 RDMA WRITE 静默覆写了 B 槽位里的第 4、5 个字节
const corruptedKvPayload = new Uint8Array(cleanKvPayload);
corruptedKvPayload[4] = 0xfe;
corruptedKvPayload[5] = 0xed;

const integrityDemo = {
  lengthMatches: corruptedKvPayload.length === expectedLen, // true：长度校验彻底漏报！
  checksumMatches: adler32(corruptedKvPayload) === expectedChecksum, // false：Adler-32 精准捕获
  expectedChecksum,
  actualChecksum: adler32(corruptedKvPayload),
};
```

## 五、性能账与生产落地建议

安全机制能不能默认全量开启，最终要看性能账单。SGLang 公告公布了默认开启延迟释放（v0.5.21）前后的多轮对照基准：

- **2×H100（1P1D Mooncake，1024 请求，并发 256，3 组对照各 7 轮、共 21 次运行）**：补丁前后及开关对比的吞吐（throughput）变化均落在 **±2%** 以内，且 95% 置信区间全部跨越 0，未观察到统计学显著退化；
- **2×H200（16 轮扫描）**：平均吞吐变化为 **-0.38%**（95% 置信区间 `-2.12%` 至 `+1.36%`，同样无显著回归）。

这背后并不神秘：正常完成的请求根本不进入隔离区；异常中止的请求在健康网络下通过 `ABORT_ACK` 几毫秒就能解除隔离，几乎不挤占显存池。

如果你正在维护基于 Mooncake、NIXL 或自研 RDMA 通道的分离式推理集群，这起复盘留下三条可以直接落地检查的工程清单：

1. **配置一致性前置校验**：启动期就强制核对“服务对外宣称的最大上下文长度”与“Prefill/Decode 实际 KV 池单请求可承载上限”，杜绝介于两者之间的请求滑入 P/D 交接链路；
2. **把“远端已排空”写进分配器释放协议**：确认所有异常分支（断连、拒绝、超时、传输错误）统一走延迟释放，确保带代际号的 `ABORT_ACK` 追踪器在发送 `ABORT` 前就已就位，并绝不把发送报错误判为排空成功；
3. **盯紧 `timeout` 释放比率并按合规决定是否开校验和**：在线上把 `sglang:decode_deferred_kv_release_total{outcome="timeout"}` 接入告警（健康态应由 `drained` 绝对主导）；对多租户强隔离场景，结合显存带宽余量评估开启 `--disaggregation-enable-kv-checksum`。

> **边界与证据说明**：本文涉及的 2026-08-27 至 2026-09-09 Cloudflare 事故参数、PR 修复编号、2×H200 污染复现与 2×H100/2×H200 性能置信区间均归因于 SGLang 2026-10-26 官方安全公告；文内两段 CPU JavaScript 算例仅用于复现槽位竞态、验证隔离状态机不变量与 Adler-32 篡改检出，不能替代真实 RDMA 网卡、Mooncake/NIXL 传输库与多节点压测。

## 参考资料

1. SGLang Team. *SGLang security update: improving request isolation*. [lmsys.org/blog/2026-10-26-cf-security/](https://www.lmsys.org/blog/2026-10-26-cf-security/)（2026-10-26）。
2. SGLang 核心修复与特性追踪（见公告所列 PR）：入口准入退役 `#36988` / `#38935`、Router 配对取消（`sgl-router` `#39461` / `#41612`、`sgl-model-gateway` `#19524` / `#29017`）与 Decode→Prefill 单向 `ABORT` `#27372`、延迟释放与默认开启 `#35049` / `#35360` / `#41023`（`v0.5.21`）、代际 `ABORT_ACK` 与硬化补丁 `#40645` / `#41402` / `#41404` / `#37077` / `#43719` / `#41128`（含 `v0.5.22`）/ `#45973`（`v0.5.23`）/ `#43562` / `#32758`、GPU Adler-32 校验 `#39500`。
