---
layout: post
title: "GPU 性能剖析：从 Nsight Systems 时间线到 Nsight Compute 计数器"
subtitle: "沿一次工作负载的提交、等待和执行找到关键路径，再把内核指标转化为可验证的优化判断"
date: 2026-10-20
last_modified_at: 2026-12-08
author: iStar
catalog: true
series: gpu-runtime-precision
series_order: 17
technology_year: 2019
mathjax: true
tags: [GPU优化, 工程实践]
---

一个矩阵乘在性能报告里占了最多时间，就一定该最先优化它吗？未必。它可能正和跨卡通信重叠执行，就算把它算得再快，程序依然要等另一条 **stream**（CUDA 流，GPU 上按序执行算子的命令队列）把通信跑完；也可能真正拖慢请求的，其实是两个矩阵乘之间 CPU 没能及时提交任务造成的空白间隙。

系统性的 GPU 性能剖析，需要依次回答两个层面的问题：**程序为什么直到这个时刻才结束？** 以及 **某个具体 kernel 为什么跑了这么久？** 对应的两款工具各司其职：

- **Nsight Systems（`nsys`）看全局时间线**：把 CPU 线程、CUDA API 调用、显存拷贝和 GPU 算子铺在同一条时间轴上，帮你锁定真正拉长端到端耗时的瓶颈环节。
- **Nsight Compute（`ncu`）钻单个 kernel 内部**：围绕选定的具体算子实例采集硬件性能计数器，剖析算力、带宽、资源驻留与指令发射为什么受限。

找到原因并实施修改后，最后还要撤掉所有分析工具回到正常环境重跑，确认业务关心的真实耗时确实下降。

本文沿这条“全局定位 → 局部归因 → 回归验证”的路径展开（资源上限的理论推导可参考前文 [Roofline 模型]({% post_url 2026-09-09-roofline-gpu-performance-model %})；系列年份锚定 [Nsight Compute 2019.1 新增 NVTX 上下文过滤](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#updates-in-2019-1)）。下文 CLI 命令以 2026-10-20 查阅的 NVIDIA 官方文档为准，实际使用时建议先核对本机版本支持的选项。

## 先说清楚哪一个完成时间值得优化

动用剖析工具之前，必须先锁定测量对象——一次完整用户请求、一个推理 step、单个 GPU 算子，还是高并发稳态下的每秒吞吐，它们对应的计时边界完全不同：

- **端到端请求延迟**：从应用收到输入计时，到输出就绪为止，通常涵盖排队、CPU 预处理、主机到设备传输与 GPU 计算。
- **纯设备算子延迟**：假设输入已驻留在显存，只衡量算子本身从启动到完成的时间，刻意排除了排队和拷贝。
- **服务吞吐**：还与请求到达分布及并发度强相关，不能拿单路串行 microbenchmark 的加速比直接外推线上容量。

建立可复现基线时，至少记录代码版本、输入 shape、dtype、GPU 型号、驱动与 CUDA/库版本以及清晰的计时边界。编译、autotune、显存分配与初始化是否纳入统计也需单独写明——冷启动和预热后的稳态样本各有诊断价值，切忌混在一起只报一个平均数。

此外，**CUDA kernel 启动对 CPU 是异步的**。CPU 上调用一个算子函数立刻返回，只表示“任务已提交到队列”，绝不代表 GPU 已经算完。测量主机视角下的完成延迟，必须在区间末尾显式同步等待相关工作结束；若使用 CUDA Events 测量纯设备耗时，则需保证被测工作完整落在起止 Events 之间，跨 stream 任务还须通过 Event 依赖正确汇合（详见 [CUDA 官方计时指南](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#timing)）。

需要避免的常见误区是“在每个小算子后都插一句全设备同步”：这虽然让逐算子计时显得直观，却会强行打断原本可以并发重叠的流水线，等于把被测程序改成了另一个程序。调试正确性、测量单步延迟与设计生产异步流水线，应使用各自恰当的同步边界。

## NVTX 给主机行为命名，不替 GPU 计时

打开原始时间线时，满屏都是长得差不多的 CUDA API 和底层 kernel 名字，光靠肉眼很难分清哪一段是 **prefill**（提示词并行处理）、哪一段是 **decode**（逐 token 生成），又有哪些只是测试预热。**NVTX**（NVIDIA Tools Extension）允许我们在业务代码里手动打上语义标签（如 `decode_step`、`projection`、`residual_norm`），把高层逻辑直接映射进时间线。

理解 NVTX 的关键在于分清主机与设备时间：一个 `push/pop` range 标记的是 **CPU 线程进入与离开这段代码的区间**。CPU 在 range 里异步提交了一个 kernel 就立刻退出 range，GPU 往往要等 range 结束了才真正排到并开始执行这个 kernel。因此，NVTX range 的宽度既不等于该 kernel 的 GPU 执行时长，也不隐含任何同步操作。

正如 [Nsight Systems 标注指南](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#marking-and-labeling-regions)所述，工具会把 range 内发起的 GPU 工作投影关联出来——这种关联回答的是“这个 GPU kernel 是由哪段业务代码提交的”，而非把主机耗时与设备耗时混为一谈。

实践中，range 命名应采用稳定、可聚合的阶段名称，避免在每次迭代里拼接长字符串生成唯一名字；标注粒度以能从请求/step 逐级下钻到目标算子为宜，过密反而拖慢采集并淹没视线。同时务必保证 `push` 与 `pop` 严格配对，推荐用上下文管理器或 `try/finally` 防范异常提前退出导致的错位。

## 一个可以保存执行的采集工作负载

下面用一个精简的 PyTorch 脚本演示如何把预热、正常基线计时与剖析采集干净地分开：一次 `step` 包含一个矩阵乘和一个逐元素 `tanh` 激活，输出 buffer 预先分配好，避免把显存分配噪声混进稳态。

该脚本用于展示 NVTX 标注与采集窗口的规范边界（并非端到端模型 benchmark，输入常驻 GPU，不含请求队列与跨卡通信），接口参照 PyTorch 2.8 的 [NVTX range](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.nvtx.range.html) 与 [profiler start/stop 实现](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/profiler.py)。保存为 `workload.py` 后可在配备 CUDA 版 PyTorch 与 Nsight 工具链的机器上运行；本文配套脚本仅对其做语法检查，不生成实测报告。

<!-- example: gpu-profiling-workload -->
```python
import argparse
from contextlib import contextmanager
import json
import statistics
import time

import torch


@contextmanager
def region(name, enabled):
    if enabled:
        torch.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch.cuda.nvtx.range_pop()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA-enabled PyTorch environment is required")

    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    x = torch.randn((256, 1024), device="cuda", dtype=torch.float32)
    weight = torch.randn((1024, 1024), device="cuda", dtype=torch.float32)
    product = torch.empty((256, 1024), device="cuda", dtype=torch.float32)
    output = torch.empty_like(product)

    def step(mark=False):
        with region("target", mark):
            torch.mm(x, weight, out=product)
        with region("activation", mark):
            torch.tanh(product, out=output)

    # Check the operator composition and output-buffer reuse before timing.
    reference = torch.tanh(x @ weight)
    step()
    torch.testing.assert_close(output, reference, rtol=1e-5, atol=1e-5)
    for _ in range(20):
        step()  # Deliberately no range named "target" during warmup.
    torch.cuda.synchronize()

    metadata = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "x_shape": list(x.shape),
        "weight_shape": list(weight.shape),
        "dtype": str(x.dtype),
    }
    if args.capture:
        torch.cuda.profiler.start()
        try:
            with region("measured_step", True):
                step(mark=True)
                torch.cuda.synchronize()
        finally:
            torch.cuda.profiler.stop()
        print(json.dumps({**metadata, "mode": "capture"}))
    else:
        samples_ms = []
        for _ in range(30):
            started = time.perf_counter()
            step()
            torch.cuda.synchronize()
            samples_ms.append((time.perf_counter() - started) * 1000)
        print(json.dumps({
            **metadata,
            "mode": "host_observed_step_completion",
            "samples": len(samples_ms),
            "median_ms": statistics.median(samples_ms),
            "min_ms": min(samples_ms),
            "max_ms": max(samples_ms),
        }))


if __name__ == "__main__":
    main()
```

先直接运行 `python workload.py`，获取无 profiler 介入时的串行完成时间分布。脚本特意在每个 step 末尾做同步，以测量单步主机完成延迟（若想测多步排队的最大吞吐，则需另设异步流水线基准）。前面的 `assert_close` 用来确认算子组合与输出 buffer 复用无误；若后续替换为融合算子，还须补充独立的数值参考与边界用例。

正式采样前，先检查工具版本与当前环境对性能计数器的权限支持：

```bash
nsys --version
ncu --version
nsys status --environment
```

硬件计数器采集依赖匹配的驱动、工具版本和权限配置。若遇到权限不足，应遵循管理员批准的方案处理，不要把权限受限导致的空报告误判为“没有瓶颈”。

## 先用 Systems 看工作为什么没有接上

通过 `--capture-range=cudaProfilerApi`，只采集脚本中 `profiler.start()` 与 `stop()` 包裹的目标窗口，防止把模型加载、CUDA 初始化和 20 轮预热全部灌进时间线：

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop -o trace python workload.py --capture
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum,nvtx_sum trace.nsys-rep
```

脚本在 `start()` 前等待预热同步完成，在 `stop()` 前等待目标 step 执行完毕，保证了采集窗口干净闭合。命令中先关闭 CPU sampling 与上下文切换跟踪（`--sample=none --cpuctxsw=none`），是为了以最小开销拿到首轮时间线；一旦证据指向主机侧阻塞，再按需开启对应数据源（详见 [Nsight Systems Focused Profiling 文档](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#focused-profiling)）。

`nsys stats` 输出的汇总表适合快速扫描高频 API 和高累计耗时算子，但要真正看清“谁在等谁”，必须打开 `.nsys-rep` 图形时间线。单个 kernel 的完整生命周期由三段不同时刻构成：

```text
CPU thread     [ CUDA launch API ] ---- continues running ---->
GPU stream            ... waiting ... [ kernel execution ]
                      ^ submitted     ^ begins            ^ ends
```

看图时务必分清三个量：**主机 API 耗时**、**提交到启动的排队间隙**、**设备实际执行时长**。一次极短的 `cudaLaunchKernel` 调用背后，GPU 队列里可能积压着很长一串任务；反过来，某次看起来很长的 CUDA API 调用，也可能是正在同步等待前序 GPU 任务，未必说明 CPU 自身计算慢。借助工具内置的关联箭头核对“哪条 API 发起了哪个 kernel”，远比靠视觉位置猜测因果可靠。

沿着目标区间梳理时间线时，可以按顺序自检：输入何时就绪 → CPU 何时提交 → 任务落在哪条 stream → 前驱任务何时结束 → 后续是否被显存拷贝或跨 stream 同步卡住。流内顺序、Events、显式同步与数据依赖共同决定了执行顺序；不同 stream 具备并发潜力，但仍可能因为硬件资源竞争而无法完全重叠。

遇到 GPU 时间线出现空白间隙时，不要一看到空白就脱口而出“Python 开销太大”。空白可能来自 CPU 来不及提交、显存拷贝、跨流等待、同机其他进程抢占、运行时懒初始化，甚至只是某些活动未纳入本次 trace。顺着前后依赖链核实证据，再决定要不要打开 CPU 采样和线程调度追踪，才是稳妥的诊断顺序。

## 累计时长、忙碌区间和关键路径各自在算什么

为什么汇总表里的“耗时第一名”未必是当前最该优化的算子？用一个极简并发模型就能把三个常被混淆的时间指标彻底拆开。

假设一次任务先花 2 ms 准备输入，随后同时启动两条互不依赖、且能完全重叠的并行分支——计算分支耗时 6 ms、通信分支耗时 9 ms，最后等待两条分支都结束后花 1 ms 收尾（这里的数字和理想重叠用于推导方法，并非真实 GPU 预测）：

```text
prepare 2 ms --+--> compute 6 ms -------+--> finalize 1 ms
               |                        |
               +--> communication 9 ms -+
```

整个任务的端到端完成时间（**wall time**，墙钟时间）取决于较慢的那条分支：

$$
T=2+\max(6,9)+1=12\ \mathrm{ms}
$$

对比这一场景里的三个常见数字：

- **分支累计时长**：$$6 + 9 = 15\ \mathrm{ms}$$，反映两个活动加总的工作量。并行重叠时，累计时长超过墙钟时间（12 ms）再正常不过，绝不意味着“GPU 利用率超过 100%”。
- **活跃区间并集**：两条分支分别占据 $$[2, 8]$$ 和 $$[2, 11]$$，并集长度是 $$9\ \mathrm{ms}$$，表示“至少有一条分支在忙”的覆盖时长。
- **关键路径耗时**：$$12\ \mathrm{ms}$$，决定用户最终等多久。

现在分别模拟两种“2 倍加速”：

- 如果把 **compute** 提速 2 倍降到 3 ms，总耗时仍是 $$2 + \max(3, 9) + 1 = 12\ \mathrm{ms}$$，端到端纹丝不动。
- 如果把 **communication** 提速 2 倍降到 4.5 ms，总耗时立刻缩减：

$$
T'=2+\max(6,4.5)+1=9\ \mathrm{ms},
\qquad
S=\frac{12}{9}=\frac43
$$

这并不是说计算不重要，而是当前的关键等待链穿过了通信；一旦通信缩到 4.5 ms，6 ms 的计算就接棒成了新的关键路径。优化会动态迁移关键路径，因此每轮改动后都要重新定位，不能拿着第一次分析的排序一路优化到底。另外，真实 GPU 上并发的计算与通信还可能争抢 SM 或显存带宽，并发时的实际耗时可能高于单测值，必须回到真实时间线核验。

下面用纯 Python 标准库复算上述依赖图的最早完成时间与活跃区间并集（该模型仅基于给定持续时间与依赖边做图计算，不模拟硬件调度与资源争抢）：

<!-- example: gpu-profiling-critical-path -->
```python
import math


def nonnegative_time(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("time must be a finite nonnegative number")
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError("time exceeds floating-point range") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError("time must be a finite nonnegative number")
    return value


def earliest_finish(tasks):
    # name -> (duration, predecessor_names)
    state, finishes = {}, {}

    def visit(name):
        if name not in tasks:
            raise ValueError("unknown predecessor")
        if state.get(name) == 1:
            raise ValueError("dependency cycle")
        if state.get(name) == 2:
            return finishes[name]
        state[name] = 1
        duration, predecessors = tasks[name]
        duration = nonnegative_time(duration)
        start = max((visit(p) for p in predecessors), default=0.0)
        finishes[name] = nonnegative_time(start + duration)
        state[name] = 2
        return finishes[name]

    for name in tasks:
        visit(name)
    return finishes


def interval_union(intervals):
    checked = []
    for start, end in intervals:
        start, end = nonnegative_time(start), nonnegative_time(end)
        if end < start:
            raise ValueError("interval ends before it starts")
        checked.append((start, end))
    total, right = 0.0, 0.0
    for start, end in sorted(checked):
        total += max(0.0, end - max(start, right))
        right = max(right, end)
    return total


tasks = {
    "prepare": (2, ()),
    "compute": (6, ("prepare",)),
    "communication": (9, ("prepare",)),
    "finalize": (1, ("compute", "communication")),
}
assert earliest_finish(tasks)["finalize"] == 12
assert sum(end - start for start, end in [(2, 8), (2, 11)]) == 15
assert interval_union([(2, 8), (2, 11)]) == 9

faster_compute = {**tasks, "compute": (3, ("prepare",))}
faster_communication = {**tasks, "communication": (4.5, ("prepare",))}
assert earliest_finish(faster_compute)["finalize"] == 12
assert earliest_finish(faster_communication)["finalize"] == 9
print("wall=12 ms, summed branches=15 ms, union=9 ms")
```

在真实性能报告中，找“关键路径”就是从终点倒推真正决定完成时刻的那条等待链。算子耗时热榜能快速筛出候选，但只有结合时间线和依赖关系，才能确认它们是否真的挡在了关键路径上。

## 选中具体实例以后，再打开 Compute

当时间线把问题缩小到关键路径上的某个具体 kernel 时，就轮到 Nsight Compute 出场。注意要**锁定具体实例，而不是笼统按名字取平均**：同名 kernel 可能服务于不同 batch、序列长度或执行阶段，grid 尺寸、缓存冷热和并发上下文稍有不同，瓶颈就可能完全两样。

从 Systems 交接到 Compute 时，最好记录该实例所处的阶段、输入 shape、dtype、stream、调用次序以及 grid/block 配置。遇到带动态 shape 的长驻服务，可以抽出一组代表性输入做成独立最小复现脚本，前提是先确认复现脚本完整保留了线上原有的瓶颈特征。

先查询本机驱动与 GPU 支持的指标集合（set）、诊断分区（section）和具体计数器名称，再只采集目标区间内的首个 kernel：

```bash
ncu --list-sets
ncu --list-sections
ncu --query-metrics
ncu --nvtx --nvtx-include "target/" --set basic --launch-count 1 -o kernel python workload.py --capture
```

命令中的过滤参数有两个易错细节：

- **`target/` 末尾的斜杠不可省**：根据 [Nsight Compute CLI 的 NVTX 过滤规则](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)，末尾带 `/` 明确匹配 `push/pop` range，不带 `/` 则是 `start/end` range 语法。
- **核对 `--launch-count 1` 真正抓到了谁**：即便代码里 `target` 只包住一行 `torch.mm`，底层数学库仍可能依次发射多个 kernel（例如前缀转置或尾声归约）。`--launch-count 1` 只抓匹配到的第一个 kernel，采集完成后必须核对报告中的 kernel 名称和 launch 配置，确认它正是时间线上定位的那个目标，必要时再叠加 kernel 名称过滤或调整跳过次数。

另外，Nsight Systems 与 Nsight Compute 应分开独立运行，切勿互相嵌套采集。前文脚本特意在预热循环里不打 `target` 标签，避免了把预热阶段误采进来；若改用 `--launch-skip` 等计数过滤，也应先确认计数基准是全局启动序号还是匹配过滤条件之后的序号。

## 指标应该回答一个已经提出的问题

`--set basic` 是低开销的初筛起点。先看它给出的高层瓶颈信号，再针对性地补采相关 section，比一上来对整个程序跑 `--set full` 既省时间又更容易聚焦原因。

不同瓶颈猜想需要用不同 section 验证（具体名称和可用计数器以本机 `--list-sections`、`--query-metrics` 为准，详见 [Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)）：

| 想要排查的问题 | 重点查看的 section | 解读时务必守住的区分 |
| --- | --- | --- |
| 哪类硬件单元最接近参考吞吐上限 | `SpeedOfLight` | SM 汇总算力百分比不等于某类 Tensor Core 指令的专属利用率 |
| 网格并行度是否充足、哪些资源限制了驻留 | `LaunchStats`、`Occupancy` | 理论 occupancy、实测 occupancy 与当前可发射 warp 并非同一概念 |
| 数据流经哪一级存储、访存事务是否高效 | `MemoryWorkloadAnalysis` | L1、L2 与主显存流量分属不同存储边界，不能混成一个 HBM 带宽数 |
| 调度器为何没能每拍持续发射指令 | `SchedulerStats`、`WarpStateStats` | 先确认发射率偏低，再结合源码与数据依赖解读具体的停顿（stall）分类 |

读懂这几类指标，最关键的是避开三个常见误判：

1. **访存吞吐低 ≠ 已经跑满带宽上限**：算术强度低只说明访存是潜在屋顶，不代表实际带宽已被吃满。如果 kernel 启动的 thread blocks 太少、并发请求数不足，实测带宽同样会很低，此时减少每元素的算术指令于事无补。反之，如果实测内存事务数远超有效数据量，则应排查访存合并（coalescing）、跨步布局或重复读取，而不只是盯着一个带宽百分比。
2. **Occupancy（占用率）不是越高越好**：occupancy 衡量一个 SM 上实际驻留的活跃 **warp**（由 32 条线程组成的最小调度单元）占硬件上限的比例。适当增大分块或把更多中间结果留在寄存器里，可能会压低可驻留的 warp 数，但只要大幅减少了全局显存访问，端到端反而更快；反过来，为了硬凑高 occupancy 把寄存器配额压得太低而引发溢出（spill），耗时往往更糟。归根结底要比较完成同一任务的实际代价，用 occupancy 解释变化而非把它当作终极目标。
3. **Warp stall（停顿）必须结合发射率看上下文**：某个 stall 原因（例如等待显存返回）占比很高，并不自动构成优化理由——只要 SM 上还有其他 **eligible warps**（就绪线程束，随时可发射下一条指令）把每个周期的发射槽位填满，这部分等待就已经被硬件多线程成功隐藏了。只有先确认 `SchedulerStats` 中调度器确实出现空拍、发不出足够指令，再去追查排名靠前的 stall 对应的源码行与依赖链，优化才会立竿见影。

## 计数器采集会改变被测程序

使用 Nsight Compute 时，必须牢记一个物理现实：GPU 硬件计数器数量有限，单次执行往往装不下所有请求的指标。为此，`ncu` 会采用 **replay（重放）** 机制——先快照保存显存状态，再把目标 kernel 反复执行多遍以分批收集不同计数器。因此，`ncu` 命令行跑了几十秒，并不意味着目标 kernel 在正常运行里耗时几十秒。

采集带来的扰动主要体现在三个方面：

- **Kernel replay 与 Range replay 的作用域不同**：默认的 kernel replay 围绕单个 kernel 采集数据；range replay 则面向一整段 CUDA 调用区间，在硬件和配置支持时能保留区间内的多 kernel 并发，其指标也归属到整个范围。二者观察对象不同，不能把 range 级汇总指标直接归到某一个单 kernel 头上，也无需一概认为 `ncu` 永远把所有任务串行化。
- **缓存控制会改写冷热前提**：默认 replay 会在各 pass 之间刷新缓存（详见 [官方 Replay 与 Cache Control 文档](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html#cache-control)），这让目标更贴近隔离的冷缓存状态；而在真实流水线里，前一个 kernel 可能早已把数据预热进了 L2。即便手动关闭清缓存选项，也仍需留意前驱执行与跨 pass 一致性，同时固定并记录锁频、温度与同机干扰情况。
- **切忌跨口径拼凑指标**：最容易出错的做法，是拿 `ncu` 冷缓存报告里测得的字节数，除以另一份暖缓存正常运行的耗时，拼出一个现实中并不存在的“实测带宽”。计数器读数、耗时与 Roofline 屋顶必须来自可比的运行条件；若有意设置不同条件，应分别用来回答不同问题。

此外，分布式通信 kernel（如 NCCL 集合通信）属于 **mandatory concurrent kernels**（必须多卡或多进程同时在线推进才能完成的算子）。强行用单进程隔离重放去采这类 kernel，轻则改变通信时序，重则直接卡死。采集多卡作业前，务必先查阅对应版本文档中关于多进程与强制并发 kernel 的支持限制，不要直接套用前文的单卡矩阵乘命令。

## 一次优化怎样形成证据闭环

把前面所有步骤串联起来，一次扎实的 GPU 优化应该是一条可验证的假设—证据闭环：

- **场景 A（提交间隙型瓶颈）**：如果 Systems 时间线显示关键路径上存在一连串极短的逐元素 kernel，且彼此间夹着明显空白，就可以提出假设——通过算子融合或 CUDA Graph 减少发射次数与中间张量物化。改动后验证三件事：kernel 数和间隙是否消失、必要显存读写是否减少、无 profiler 下的端到端耗时是否下降。
- **场景 B（算子内部受限型瓶颈）**：如果时间线紧密连续、瓶颈集中在单个长耗时 kernel，就转向 Compute 找原因——若 `MemoryWorkloadAnalysis` 显示存在大量冗余中间读写，再去设计融合消除物化；若 `LaunchStats` 暴露出并行块数太少、喂不饱 SM，则应优先调分块粒度与网格并行度。两种情况口头上都可以叫“GPU 没跑满”，实际解法却截然不同。

迭代时遵循三条纪律：每轮只改一个可解释的机制；先通过数值正确性与内存语义验收，再在匹配条件下复查局部计数器变化，最后**关闭所有 profiler** 重跑端到端基线。测试矩阵不仅要覆盖典型大 batch，还要补上尾部 shape、低并发和真实的生产输入分布，防止某个大 batch 优化悄悄拖慢更常见的小 batch 请求。

最后，别忘了在优化完成后重新拉一段 Nsight Systems 时间线。局部 kernel 提速后，原本的等待链可能已经转移到另一条分支，并发重叠关系也可能重新洗牌。如果某个算子快了很多而完整请求几乎没变，先沿新时间线检查它是否已退居非关键路径、或省下的时间是否被下游新出现的等待吃掉，往往比怀疑工具测错了更有收获。

走完这一整套流程，性能报告就不再是零散的“某算子很慢”或“某百分比偏低”，而是一条环环相扣、随时可复核的因果链：优化目标是什么、等待卡在关键路径何处、哪种硬件机制拖慢了局部执行、改动后局部证据如何响应，以及最终在真实运行中换来了多少端到端收益。

仓库中的 [CPU 复算脚本](https://github.com/Charlestar/Charlestar.github.io/blob/master/scripts/reviews/gpu-profiling-examples.mjs)会自动提取本文的依赖图代码，验证区间并集、分支提速、依赖环与非法时间拦截，并对 GPU 工作负载示例做 Python 语法检查（不涉及真实 CUDA 执行或硬件性能实测）。

## 参考资料

- [NVIDIA Nsight Systems User Guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html)
- [NVIDIA Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)
- [NVIDIA Nsight Compute CLI NVTX Filtering](https://docs.nvidia.com/nsight-compute/NsightComputeCli/index.html#nvtx-filtering)
- [CUDA C++ Best Practices Guide 12.8 Timing](https://docs.nvidia.com/cuda/archive/12.8.0/cuda-c-best-practices-guide/index.html#timing)
- [PyTorch 2.8 NVTX API](https://docs.pytorch.org/docs/2.8/generated/torch.cuda.nvtx.range.html)
- [PyTorch v2.8.0 CUDA profiler API 源码](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/cuda/profiler.py)
- [Nsight Compute 2019.1 Release Notes](https://docs.nvidia.com/nsight-compute/ReleaseNotes/index.html#updates-in-2019-1)
