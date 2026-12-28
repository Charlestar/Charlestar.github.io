---
layout: post
title: "PyTorch 显存分配：从 Tensor 生命周期到 OOM 快照"
subtitle: "区分已分配、等待复用和缓存中的显存，再沿分配事件定位真正需要改变的生命周期与布局"
date: 2026-10-21
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 50
technology_year: 2023
mathjax: true
tags: [GPU优化, 工程实践]
---

在 PyTorch 中删除一个 CUDA tensor 后，`nvidia-smi` 里的显存占用纹丝不动，这是不是显存泄漏？程序报 **OOM**（Out of Memory，显存不足）时日志里还挂着一大块 **reserved memory**（分配器向 CUDA 预留的总显存），调一句 `empty_cache()` 就能救回来吗？只盯着一个“显存占用”数字，这两个问题都答不对。

真正要看懂 GPU 显存去了哪里，必须先把三个观察层彻底拆开：

- **Python 对象层**：变量名、tensor/view 引用和 autograd 计算图，决定底层存储“还有没有所有者”。
- **PyTorch 缓存分配器层**：向 CUDA 批发大块显存区间（**segment**），再零售切分成子块（**block**）分配给 tensor，决定显存处于已分配、等待跨 stream 释放，还是空闲可复用状态。
- **CUDA 设备层**：由 `nvidia-smi` 和驱动统计的设备物理/全局占用，同时涵盖 NCCL、第三方扩展以及其他进程。

下文基于 PyTorch 2.8（v2.8.0）默认的 **native CUDA caching allocator** 展开推导（文末会单独交代其他分配器后端的差异；系列年份锚定 [PyTorch 2.1 推出 Memory Snapshot 工具的公开介绍](https://pytorch.org/blog/understanding-gpu-memory-1/)）。文中 CPU 账本是用于拆解状态模型的构造算例，采集封装供 CUDA 环境直接使用，不涉及实机 OOM 复现。

## 删除对象和归还显存之间隔着什么

执行 `del x` 删除的只是 Python 里的一个变量名绑定。只要 `x` 背后的存储仍被其他 tensor、**view**（共享底层存储、仅改变 shape/stride 解释的视图）、Python 容器或 autograd 反向传播图所引用，这块显存就依然存活。最常见的“隐形泄漏”，正是把每步的 GPU 输出 append 进日志列表，或者不断累加未 `detach` 的 loss tensor，把整串历史计算图一路拽在显存里。

即便最后一个所有者彻底消失，缓存分配器通常也不会立刻调用 `cudaFree` 把显存退给驱动——缓存的本意就是留下来给后续分配复用，省掉频繁向 CUDA 申请/归还的系统开销与隐式同步。从“删除对象”到“归还驱动”，一块显存要依次走过以下状态：

```text
仍有存储所有者
    │  最后一个所有者释放
    ▼
free_requested
    ├── 同 stream 顺序即可保证复用安全 ───────────────┐
    └── 存在已记录的其他 stream 使用 → 等待对应事件 ──┤
                                                      ▼
                                               free_completed
                                                      │
                                                空闲缓存 block
                                                      │  整段均空闲且触发回收
                                                      ▼
                                                segment_free
```

这里有一个极易误解的关键语义：**`free_completed` 只表示“分配器可以安全地把这块地址再分配出去”，并不意味着 GPU 硬件上使用它的旧 kernel 已经在物理时间上执行完毕。**

原因在于 CUDA stream 的串行保证：在**同一条 stream** 里，后续新提交的 kernel 天然排在旧 kernel 之后，所以 CPU 侧完全可以提前把这块地址记录为可复用并分给新 tensor，不会让新写入抢跑覆盖旧读取。只有发生**跨 stream** 使用时，才需要通过 `record_stream` 登记事件或显式同步来挡住过早复用（详见 [`record_stream` 官方说明](https://docs.pytorch.org/docs/2.8/generated/torch.Tensor.record_stream.html)）。

同样要划清职责边界：`record_stream` 保护的是“张量释放后不被分配器过早复用”，并不会给仍活着的 tensor 自动加读写锁。如果代码主动对同一个活跃 buffer 发起新的 `copy_()`，依然必须显式建立与前序计算的 Event 依赖（这与 [数据管线中的三种 buffer 生命周期]({% post_url 2026-10-21-training-data-pipeline-dataloader %})遵循同一原则）。

## 先建立同一时刻的显存账本

在 native allocator 的快照里，每个 **segment** 是分配器向 CUDA 一次性申请的较大显存区间，内部按需切分为若干连续相邻的 **block**。在同一设备、同一时刻的快照中，所有 block 恰好落入三种互斥状态：

- $$A$$（`active_allocated`）：已分配给调用方、正在使用的 block 字节数；
- $$P$$（`active_awaiting_free`）：调用方已请求释放，但分配器正在等待其他 stream 事件结束的挂起 block 字节数；
- $$I$$（`inactive`）：已回归缓存池、可按规则复用的空闲 block 字节数；
- $$R$$：这些 segment 占用的总预留（reserved）字节数。

于是立刻得到两条基本恒等式：

$$
R=A+P+I,\qquad X=A+P
$$

其中 $$X$$ 表示当前处于活跃期（尚未归还缓存）的 block 总量。从 $$R - A = P + I$$ 一眼就能看出，日常常看的 `reserved - allocated` 绝不是单一的“内存碎片量”——它同时混着等待跨 stream 结束的挂起块 $$P$$、整段完全空闲的缓存，以及夹在活跃块之间的空闲空洞。

同时要注意，$$A$$ 也不等于把所有存活 tensor 的 `numel() * element_size()` 简单相加：多个 view 可能共享同一底层存储；反过来，保留一个极小的切片 view，也可能把一整块庞大的原始存储钉在显存里。另外，分配器为了对齐和复用，实际划出的 block 尺寸往往大于原始请求的字节数。

查阅 `torch.cuda.memory_stats()` 时，建议对照 [v2.8.0 `memory.py`](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/memory.py) 的口径：

- `allocated_bytes`、`active_bytes`、`reserved_bytes` 与 `inactive_split_bytes` 分别对应上述不同集合，切勿混用；
- 指标后缀中，`.current` 是当前快照瞬时值，`.peak` 是历史峰值，而 `.allocated` / `.freed` 是单调递增的历史累计字节数。

还有一个容易忽略的源码细节：原生统计中的 `requested_bytes.all.current` 并不只包含 `active_allocated`。在 [v2.8.0 `CUDACachingAllocator.cpp`](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/cuda/CUDACachingAllocator.cpp) 的释放路径中，`allocated_bytes` 在收到 `free()` 时立刻扣减，而 `requested_bytes` 直到 `free_block()` 确认可以安全复用时才扣减，因此挂起中的 `active_awaiting_free` 块仍会计入后者。下文为了把两类语义分清楚，特意将仅统计活跃已分配请求的字段命名为 `requested_live`。

## 24 MiB 中为什么只有 8 MiB 整段空闲

下面构造一个由两个普通固定大小 segment 组成的静态例子（暂不计 CUDA Graph 私有池、`expandable_segments`、分配取整与 stream/pool 匹配规则），直观看看各个账本数字如何对应：

```text
Segment 0（16 MiB）
┌────────────────┬────────────┬──────────────────┬────────────┐
│ allocated 6    │ inactive 4 │ awaiting_free 2  │ inactive 4 │
└────────────────┴────────────┴──────────────────┴────────────┘
  (原始请求 5.5 MiB)

Segment 1（8 MiB）
┌─────────────────────────────────────────────────────────────┐
│                         inactive 8                          │
└─────────────────────────────────────────────────────────────┘
```

按 MiB 盘点账本：总预留 $$R=24$$、已分配 $$A=6$$、挂起等待 $$P=2$$、空闲缓存 $$I=16$$。虽然 `reserved - allocated` 高达 18 MiB，但**整段完全空闲、能立刻退还给 CUDA 的只有 Segment 1 的 8 MiB**。Segment 0 里的两块 4 MiB 空洞因为还和活跃块共处同一段，无法整体释放给驱动——不过它们依然有价值，后续符合池与 stream 条件的常规小请求可以直接复用它们。

下面用纯 Python 实现一个**简化账本模型**来核验上述恒等式（block 按址连续排列且求和等于 segment 大小，空闲块的 `requested` 清零；它不解析真实 pickle 快照，也不模拟完整 `empty_cache()`）：

<!-- example: allocator-snapshot-ledger -->
```python
MIB = 1024 * 1024
STATES = {"active_allocated", "active_awaiting_free", "inactive"}


def byte_count(value, name, positive=False):
    if type(value) is not int or value < (1 if positive else 0):
        raise ValueError(f"invalid {name}")
    return value


def summarize_segments(segments):
    totals = {state: 0 for state in STATES}
    reserved = requested_live = whole_inactive = largest_inactive = 0
    intervals = []
    for segment in segments:
        address = byte_count(segment["address"], "address")
        total = byte_count(segment["total_size"], "total_size", positive=True)
        blocks = segment["blocks"]
        if not blocks:
            raise ValueError("segment must contain blocks")
        used = 0
        all_inactive = True
        for size, state, requested in blocks:
            byte_count(size, "block size", positive=True)
            byte_count(requested, "requested")
            if state not in STATES or requested > size:
                raise ValueError("invalid block state or requested size")
            if state == "inactive" and requested != 0:
                raise ValueError("this toy format clears inactive requested size")
            totals[state] += size
            used += size
            all_inactive = all_inactive and state == "inactive"
            if state == "active_allocated":
                requested_live += requested
            if state == "inactive":
                largest_inactive = max(largest_inactive, size)
        if used != total:
            raise ValueError("block sizes must sum to segment size")
        intervals.append((address, address + total))
        reserved += total
        if all_inactive:
            whole_inactive += total
    intervals.sort()
    if any(left_end > right_start
           for (_, left_end), (right_start, _) in zip(intervals, intervals[1:])):
        raise ValueError("segments overlap")
    return {
        "reserved": reserved,
        "allocated": totals["active_allocated"],
        "pending": totals["active_awaiting_free"],
        "inactive": totals["inactive"],
        "requested_live": requested_live,
        "whole_inactive": whole_inactive,
        "largest_inactive": largest_inactive,
    }


example = [
    {"address": 0, "total_size": 16 * MIB, "blocks": [
        (6 * MIB, "active_allocated", 11 * MIB // 2),
        (4 * MIB, "inactive", 0),
        (2 * MIB, "active_awaiting_free", 2 * MIB),
        (4 * MIB, "inactive", 0),
    ]},
    {"address": 32 * MIB, "total_size": 8 * MIB,
     "blocks": [(8 * MIB, "inactive", 0)]},
]
ledger = summarize_segments(example)
assert [ledger[key] // MIB for key in ["reserved", "allocated", "pending", "inactive"]] == [24, 6, 2, 16]
assert ledger["whole_inactive"] == 8 * MIB
assert ledger["allocated"] - ledger["requested_live"] == MIB // 2
```

需要注意，上述静态分类仅反映调用 `empty_cache()` 之前的瞬时状态。在 native 默认全局池中，调用 `empty_cache()` 时分配器可能会先同步等待挂起的跨 stream 事件，把已经可以安全释放的 pending block 放回缓存并与邻居合并，再尝试归还整段完全空闲的 segment。因此，它能够顺带清理依赖已就绪的挂起块，但既不能越过未完成的 stream 依赖强行回收，也无法释放仍被程序持有的活跃存储。

## 空闲总量充足也不代表已有合适的 Block

再看另一种典型的碎片布局：

```text
Segment 0： allocated 6 | inactive 4 | allocated 2 | inactive 4   (16 MiB)
Segment 1： allocated 4 | inactive 4                              ( 8 MiB)
```

此时账面上总共有 12 MiB 的空闲缓存，但**最大的连续空闲 block 只有 4 MiB**，且没有任何整段完全空闲。如果此时进来一个 6 MiB 的新 tensor 请求，就无法直接塞进现有任意一块——单个 tensor 的连续虚拟地址存储无法跨越互不相邻的空洞拼凑而成。

即便如此，这张快照依然**不能单独断言必然 OOM**：分配器会先尝试向 CUDA 申请新的 segment；若驱动剩余容量不足导致申请失败，还会自动触发一次内部回收重试（释放符合条件的未切分整段缓存后再重试）。反过来说，真实复用还受 **small/large pool**（小块池/大块池）、所属 stream 和私有池规则约束——即使池里躺着一块足够大的空闲 block，也未必匹配当前请求所在的 stream 或内存池。

概括一下 native allocator 的核心动作：优先从匹配池中找合适的空闲 block，必要时将其 **split（切分）** 为“本次使用块 + 剩余空闲块”；释放时再尝试与地址相邻的空闲块 **coalesce（合并）** 回大块；找不到合适缓存才向 CUDA 批发新 segment，申请失败则清理可归还整段缓存并重试。还要澄清一点：这里讨论的始终是分配器管理的**设备虚拟地址区间布局**，而非“在 HBM 物理颗粒上找连续空洞”——CUDA 指针的虚拟地址连续性并不要求底层物理显存页同样连续。

因此，判断问题是否真的出在碎片，必须把五个要素凑齐：失败请求多大、当时有哪些可复用 block、它们分属哪个 pool/stream、驱动还剩多少可用容量，以及分配器重试回收阶段发生了什么。只盯一个 `reserved / allocated` 比值远远不够。

## 在 OOM 之前开启有界的事件历史

等到 OOM 抛出后只打印一行总显存数字，早已丢失了“谁先申请、谁迟迟没释放、哪个短时峰值压垮了最后一根稻草”的关键现场。PyTorch 的 Memory Snapshot 不仅能导出当前 segment/block 的静态切片，开启 history 后还会记录完整的分配/释放事件流与 Python 调用栈。

下面的包装函数使用了 v2.8.0 的内部下划线接口。把待排查的训练或推理窗口封成无参函数 `workload` 后，调用 `capture_window(workload, "case-a")` 即可。使用时需确保输出目录可写、每次诊断使用独立前缀防覆盖，并且不要嵌套调用或与进程内已有的 history 采集冲突；升级 PyTorch 版本时需重新核对私有 API 签名：

<!-- example: allocator-snapshot-capture -->
```python
import sys
from pathlib import Path
import torch


def capture_window(workload, prefix):
    if not torch.cuda.is_available():
        raise RuntimeError("a CUDA-enabled PyTorch environment is required")
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    print({"torch": torch.__version__, "cuda": torch.version.cuda,
           "allocator": torch.cuda.memory.get_allocator_backend()})
    torch.cuda.memory._record_memory_history(
        enabled="all", context="all", stacks="python", max_entries=100000
    )
    try:
        result = workload()
    except torch.cuda.OutOfMemoryError:
        try:
            torch.cuda.memory._dump_snapshot(str(prefix) + "-oom.pickle")
        except Exception as dump_error:
            print(f"snapshot failed: {dump_error}", file=sys.stderr)
        raise
    else:
        torch.cuda.memory._dump_snapshot(str(prefix) + "-ok.pickle")
        return result
    finally:
        had_error = sys.exc_info()[0] is not None
        try:
            torch.cuda.memory._record_memory_history(enabled=None)
        except Exception as stop_error:
            if not had_error:
                raise
            print(f"history stop failed: {stop_error}", file=sys.stderr)
```

使用事件历史时有两个操作细节容易踩坑：

- **环形缓冲区的容量预算**：`max_entries=100000` 限制的是有界环形队列中的事件条数（并非固定文件大小），队列满后新事件会覆盖最旧事件，而调用栈深度会显著放大主机内存占用与 `.pickle` 体积。预算应恰好覆盖故障前的关键窗口，避免在长期任务中无限开启。
- **第一时间原样保存现场**：捕获 OOM 后应立刻导出快照，**切勿先调 `empty_cache()`、`gc.collect()` 或全设备同步**，否则原本的碎片布局与 `awaiting_free` 等待现场会被瞬间破坏。同样，正常路径导出时 snapshot 反映的是导出那一刻 CPU 端分配器看到的状态，并不隐含 GPU 全部算完；若要跨轮对比稳定边界，需另行设定同步后的测量窗口。

## 两种视图分别回答什么问题

把 `.pickle` 拖进 [PyTorch Memory Visualizer](https://pytorch.org/memory_viz)（用法见 [官方快照文档](https://docs.pytorch.org/docs/2.8/torch_cuda_memory.html)），确认设备编号和时间窗口后，核心看两张视图：

- **Active Memory Timeline（活跃显存时间线）**：以时间轴色块展示每次分配的存活跨度与对应 Python 调用栈，专治“谁没释放”。跨越多轮迭代的长条既可能是正常持久状态（例如**第一次 optimizer step 后才延迟初始化出来的 Adam 动量/方差状态**，别光凭“第 2 轮比第 1 轮显存高”就误判泄漏，要看后续多轮稳态是否持续抬升），也可能是被容器或计算图意外钉住的张量。
- **Allocator State History（分配器状态历史）**：沿着 `alloc`、`free_requested`、`free_completed`、`segment_alloc`、`segment_free` 与 `oom` 事件回放底层地址布局。点选 `oom` 事件，即可把“失败请求有多大”和“当时各 segment/block 长什么样”并排对照。注意事件属性里的 `device_free` 是 CUDA 驱动报告的剩余物理容量，而不是 PyTorch 自己的空闲缓存大小。

读图时务必记住：**指针地址会被反复复用**。同一个虚拟地址稍后出现另一条分配记录，并不代表最初的 tensor 一直没死；必须结合“地址 + 分配代次（allocation generation）”区分不同对象，再顺着调用栈在两张视图间交叉核对它的创建、请求释放与可复用时刻。

先把时间形态归类，再下诊断结论：

- **每轮基线单调抬升** → 优先排查长寿命对象引用或未切断的 autograd 计算图；
- **基线平稳，仅某一步骤瞬时尖峰拉爆** → 优先排查巨型临时激活、workspace 或新旧 buffer 生命周期重叠；
- **长期堆积大量 `awaiting_free`** → 优先排查跨 stream 依赖与释放滞后。

三种现象经常并发出现，切忌一股脑全甩锅给“显存碎片”。

## 修复应对应快照中的证据

根据快照锁定根因后，按证据对症下药：

1. **证据指向“活跃存储过高” → 缩短所有权或压缩计算需求**。清理保存 GPU tensor 的列表、闭包、循环引用和多余 autograd 引用；日志监控只需要标量时，及时转出数值而非留住整张张量。切记 `detach()` 只负责切断梯度图，不会把数据搬到 CPU，也不会让张量本身消失。对于确实必需的训练激活，可评估 [activation checkpointing]({% post_url 2026-09-09-activation-checkpointing-rematerialization %})（以重计算换显存）或缩小 micro-batch，同时复核训练吞吐与收敛行为。
2. **证据指向“生命周期重叠或挂起过长” → 梳理跨 stream 边界**。补齐必要的 Event 同步或 `record_stream` 是正确性底线；同时避免为了把显存曲线压平而在每个算子后强加全设备同步，牺牲掉正常的异步并发。应在真实数据依赖结束之处及时释放引用，再实测并发性能。
3. **证据指向“变长请求导致大量难复用的 split 碎片” → 稳定尺寸或调整分配策略**。优先从上游减少同一窗口内的尺寸碎片（例如序列长度分桶、复用固定规格临时 workspace）。对 native allocator，若确有大量 `inactive_split_bytes` 且上游难以规整，再按需评估 `PYTORCH_CUDA_ALLOC_CONF` 中的 `max_split_size_mb`（限制大块被切碎）或实验性选项 `expandable_segments`（借助 CUDA 虚拟内存 API 动态扩缩 segment 映射；其释放与统计口径与前文固定 segment 模型不同，不保证消除所有 OOM）。

另外，[PyTorch CUDA 内存管理文档](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)还支持切换至 `backend:cudaMallocAsync`（要求 CUDA 11.4+）。该后端由 CUDA 驱动异步内存池管理，部分 native 统计项与 split 调优参数并不适用；切换后端后必须重新核对统计含义、正确性与实测性能，不可直接套用 native 快照的经验结论。

## 为什么设备总量仍可能对不上

有时把快照里的 `reserved` 加起来，依然明显小于 `nvidia-smi` 显示的显存占用，这通常来自 PyTorch 缓存分配器视野之外的分配：

- **非 PyTorch 分配路径**：NCCL 通信缓冲区、直接调 `cudaMalloc` 的自定义 C++/CUDA 扩展、CUDA context 驱动底噪，以及同卡上的其他进程，都不会进入 PyTorch 快照。
- **统计口径错位**：`torch.cuda.device_memory_used(device)` 返回的是整张 GPU 设备层面的已用显存，包含同机其他进程与驱动开销。直接拿它减去当前进程的 `memory_reserved()`，并不能得出“NCCL 精确占了多少显存”，因为采样时刻、进程范围和覆盖对象均不对等。需要定位非 PyTorch 显存时，应在独占卡环境下结合按进程统计与对应库的配置逐项排查。
- **CUDA Graph 私有池**：为了保证图重放时设备指针地址固定，CUDA Graph 会维护隔离的私有显存池。即便某轮普通代码不再引用相关 tensor，其底层地址也不会立刻回归全局池——这部分生命周期需结合 [CUDA Graph 的执行与内存约束]({% post_url 2026-07-29-cuda-graph-llm-serving-static-replay %})整体评估。

## 验收一项显存修复

优化落地后，务必在固定模型、输入长度分布、dtype、batch、并发度与分配器后端的条件下，跨多轮稳态验收：

1. 先核对数值输出与参数更新语义没有被破坏；
2. 再对比 `allocated`、`active`、`reserved` 的稳态基线与峰值，检查分配器重试次数与 OOM 是否消失；
3. 最后对比无快照采集时的真实 step 耗时——如果只是把 `reserved` 压低，代价却是每轮频繁向 CUDA 重新申请显存或引入额外同步拖慢训练，这未必是一笔划算的交易。

这也回到开篇关于 `empty_cache()` 的疑问：它只负责把整段未使用的空闲缓存退还给 CUDA（供其他进程或非 PyTorch 库使用，或在特定场景辅助后续分配），既删不掉活跃对象，也不是修复引用泄漏的手段。更何况 native 分配器在申请失败时本来就会自动执行缓存回收与重试，每轮训练手动插一句 `empty_cache()` 往往只增开销、不治病根（详见 [`empty_cache` 文档](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.memory.empty_cache.html)）。

每次面对显存疑难，把三个问题逐一答实：**哪些对象必须活着？哪些 block 已能安全复用？哪些整段 segment 可以归还？** 把 Python 生命周期、CUDA stream 顺序与分配器地址布局一一对齐后，OOM 就不再是一句模糊的容量告警，而是一起证据确凿、可复现、可闭环验证的工程事件。

## 参考资料

- [PyTorch Blog: Understanding GPU Memory 1 — Visualizing All Allocations over Time](https://pytorch.org/blog/understanding-gpu-memory-1/)
- [PyTorch 2.8 文档：Understanding CUDA Memory Usage](https://docs.pytorch.org/docs/2.8/torch_cuda_memory.html)
- [PyTorch Memory Visualizer](https://pytorch.org/memory_viz)
- [PyTorch 2.8 CUDA Semantics：Memory Management（`PYTORCH_CUDA_ALLOC_CONF`）](https://docs.pytorch.org/docs/2.8/notes/cuda.html#optimizing-memory-usage-with-pytorch-cuda-alloc-conf)
- [PyTorch 2.8 API：`torch.Tensor.record_stream`](https://docs.pytorch.org/docs/2.8/generated/torch.Tensor.record_stream.html)
- [PyTorch 2.8 API：`torch.cuda.memory.empty_cache`](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.memory.empty_cache.html)
- [PyTorch v2.8.0 源码：`c10/cuda/CUDACachingAllocator.cpp`](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/cuda/CUDACachingAllocator.cpp)
- [PyTorch v2.8.0 源码：`torch/cuda/memory.py`](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/memory.py)
