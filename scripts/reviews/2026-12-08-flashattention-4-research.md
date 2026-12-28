# FlashAttention-4：研究与写作交接

- 日期：2026-12-08；正文：`_posts/2026-11-18-flashattention-4-blackwell-asymmetric-scaling.md`。
- 用途：核对官方 FlashAttention-4 在 Blackwell B200/GB200 上的硬件参数、前向/反向周期模型、软件模拟指数、条件重缩放、2-CTA 反向通信与实测边界；与本系列另一篇 Robert Hu 的 FP4 FA4 预印本（`_posts/2026-12-01-fp4-attention-precision-dataflow.md`）明确区分身份。
- 一手材料：Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, Tri Dao，[arXiv:2603.05451v1](https://arxiv.org/abs/2603.05451v1)（2026-03-05，HTML 全文：[arxiv.org/html/2603.05451v1](https://arxiv.org/html/2603.05451v1)）；实现仓库 [Dao-AILab/flash-attention/flash_attn/cute](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)；Colfax 团队同步技术博客。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| B200/GB200 非对称硬件缩放（MMA 8192 ops/clk/SM、SFU 16 ops/clk/SM、SMEM 128 B/clk/SM） | §2 | 论文同时注明 B300/GB300 将指数单元翻倍至 32 ops/clk/SM，本文明确指出该代际变化会缩小 FMA 模拟 `exp2` 的边际收益。 |
| TMEM（256 KB/SM，32 列/16 KB 粒度）与完全异步大 tile MMA、Hopper `wgmma` 不向前兼容 | §2、§4 脚注 1 | FA3 不能直接在 B200 运行，基准对比的是 FA2、Triton、Gluon 与 cuDNN 9.13。 |
| 前向简化 Roofline（Table 1：`128³` 下 MMA=1024、SMEM=768、Exp=1024 周期） | §3.1.1、Table 1 | 简化模型假设 $$M, N, d$$ 为 128 倍数且不计寄存器/L2/标量指令；正文 `(128,128,64)` 行为按 $$N_{\mathrm{mma}}=64$$ 扩展对照（非 Table 1 原行，直接套 Eq.(2) 上取整得 512 周期）。 |
| Ping-pong Softmax Warpgroup、独立 Correction Warpgroup、`P` 按 3/4 + 1/4 分段写 TMEM | §3.1.2 | 依赖 Blackwell 大 tile 让 128 线程每线程负责一整行，免去跨 Warp shuffle。 |
| Cody–Waite + Sollya 三次 Horner `exp2`（Colfax 官方博客给出 4 位近似系数 $$p_0=1.0, p_1\approx 0.6951, p_2\approx 0.2276, p_3\approx 0.0771$$）应用于 10%–25% 元素 | §3.1.3、Table 2、Colfax 官方博客 | Table 2（完整 FP32 系数）对比 400 万个 $$[0,1)$$ 随机点与 FP64：FP32 最大相对误差 $$8.77\times 10^{-5}$$ vs 硬件 $$1.41\times 10^{-7}$$，BF16 舍入后为 $$3.90\times 10^{-3}$$ vs $$3.89\times 10^{-3}$$（99% 输入在 1 BF16 ULP 内）；4 位截断近似系数在 FP32 下最大相对误差约 $$1.0\times 10^{-4}$$（实测 `9.94e-5`），BF16 舍入后仍为 $$3.90\times 10^{-3}$$。 |
| 条件 Softmax 重缩放（典型 $$\tau = \log_2 256 = 8.0$$，Warp 级一致决策） | §3.1.4 | 精确算术下最终归一化输出严格等价，但须区分精度上界：BF16/FP32 需远低于 128（如不超过 120），FP16（最大有限值 $$65504 < 2^{16}$$）在 $$\tau \ge 16$$ 时转换 $$P$$ 即会溢出。 |
| 反向 1-CTA vs 2-CTA + DSMEM（Table 3：3328→2688 周期，相对 2560 周期 MMA 从 +30% 降至 +5%，全局 `dQ` 原子加减半） | §3.2、Table 3 | 依赖转置重算 $$S^T, P^T$$ 驻留 TMEM 以及先发当前 `dP` 再发前一块 `dQ` 隐藏 384 周期 DSMEM 延迟；每个 CTA 负责 2-CTA 联合块 $$M=256$$ 中的一半行数（$$M/2=128$$）而缩减维翻倍为 $$2N=256$$。 |
| 确定性反向（信号量串行 `dQ` + 因果 SPT 调度）与常规 LPT 调度 | §3.2.4、§3.3 | SPT 避免因果场景短块被长块阻塞在首个 `dQ` 信号量；常规变长/因果仍用 LPT 削尾。 |
| CuTe-DSL 20–30× 编译提速；B200 BF16 最高 1613 TFLOP/s（71% 峰值），最高 1.3× cuDNN 9.13、2.7× Triton | 摘要、§4（CuTe-DSL）、§5（Empirical Evaluation） | 作者在 B200 BF16 配置下的报告数字；不扩展到未测精度（MXFP8/MXFP4）或其他 GPU。 |

原创 CPU 算例：`scripts/reviews/flashattention-4-examples.mjs` 直接从正文提取 `fa4-forward-numerics` 与 `fa4-roofline-model` 两段 JavaScript 代码并运行，验证三次 Horner `exp2` 在 $$[0,1)$$ 与 $$[-20,0]$$ 的误差界、BF16 ULP 偏差、25 组随机分块条件重缩放与精确 Softmax 等价性、超大阈值溢出反例，以及 Table 1 / Table 3 周期模型。未运行 B200 GPU Kernel 或 CuTe-DSL 编译。
