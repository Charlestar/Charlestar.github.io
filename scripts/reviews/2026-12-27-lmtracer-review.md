# LMTracer（SOSP 2026）新文独立复核

- 日期：2026-12-27。对象：`_posts/2026-12-25-lmtracer-graph-embedded-gpu-profiling.md`。
- 一手核对：核对 SOSP 2026 论文 `https://weiliu.pro/files/sosp26_lmtracer.pdf`（DOI: `10.1145/3830418.3843871`）摘要、§1–§2、§4 图内嵌探针、§5.1 栈感知编译与探针合并（Figure 6）、§5.2 门铃辅助双影子缓冲（Figure 7）、§5.3 依赖图瓶颈定位及 8 个月生产集群评测结论。

## 内容核对要点

1. 架构对比精准：清晰拆解“驱动回调层（CUPTI/Events）”“改写用户 Kernel 源码”与“图内嵌独立极简 Probe Kernel”三者的本质差异，准确说明为何只有第三条路能同时满足零 Graph Break、零融合破坏与零寄存器挤压。
2. 并发内存序交代严谨：明确点出 `__threadfence_system()` 在按响映射内存门铃前的 Release–Acquire 作用，避免把门铃机制写得过于轻率。
3. 数据归因克制准确：CUDA Graph `3×` 加速明确标注为论文 §2 引述既有报告；Figure 6 `Fused Kernel C` 活跃区域与 `B→C` 合并与原论文 §5.1 严格对齐；生产数字（`0.9%`、`11.6×`、`15` 个暗病、`+24.5%` 训练吞吐、`-21.2%` 推理延迟、`1 MB / > 200 步 / < 5% / 0 次双满`）均准确标注来自论文 8 个月生产实测；正文玩具 64 层算例的 `2.88% vs 46.85%` 明确标注为 CPU 算术模型对比。
4. 系列互补性强：与本系列既有的 CUDA Graph、torch.compile、算子融合、Nsight Systems/Compute 形成完整闭环。

## 已执行 CPU 检查

- `node scripts/reviews/lmtracer-examples.mjs` 通过：
  - 验证单层 3 个融合算子（`attn / norm / mlp`）的边界探针从 8 个直接砍半（50%）合并为 4 个复合哈希，并零误差还原全部 4 个区域耗时（含独立测试的同层重入双 `norm` 用例）；
  - 验证 64 层 256 探针迭代中 `0.8 μs` vs `13 μs` 理论开销占比为 `2.88%` vs `46.85%`（`> 15×` 差距）；
  - 验证双影子缓冲健康轮询零丢零停顿、宿主机卡顿下零 GPU 停顿覆写保命、`__threadfence_system()` 顺序违例捕获以及按二进制 `1 MiB`（`1024 × 1024 B`，`65,536` 条）可存 `256` 迭代步容量账本。

## 未实测范围

未在本地运行真实 CUDA/HIP 硬件、PTX `globaltimer` / AMD `s_memtime` 指令、PyTorch Inductor 编译器钩子或千卡集群线上追踪。
