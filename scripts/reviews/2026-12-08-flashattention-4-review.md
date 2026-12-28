# FlashAttention-4 新文独立复核

- 日期：2026-12-08。对象：`_posts/2026-12-08-flashattention-4-blackwell-asymmetric-scaling.md`。
- 一手核对：完整核对 [arXiv:2603.05451v1](https://arxiv.org/html/2603.05451v1) 的摘要、§2 硬件吞吐与 TMEM/2-CTA 机制、§3.1 前向 Roofline（Table 1）与流水/软件指数（Table 2）/条件重缩放、§3.2 反向 1-CTA vs 2-CTA（Table 3）与确定性反向、§3.3 LPT/SPT 调度、§4 CuTe-DSL 及 §5 B200 BF16 基准口径，并对照 Colfax 官方博客核对 4 位近似多项式系数。

## 内容核对要点

1. 身份区隔清晰：明确说明本文剖析的是 Tri Dao 等人 2026 年 3 月官方发布的 FlashAttention-4（BF16/FP16），并与系列中 2026 年 9 月 Robert Hu 的 FP4 FA4 预印本建立前后衔接而不混淆。
2. 硬件与公式严格一致：B200 单 SM 的 8192/16/128 吞吐、Table 1 的 `1024/768/1024` 与 `2048/1536/2048` 周期（并明示 `(128,128,64)` 为按 $$N_{\mathrm{mma}}=64$$ 扩展对照）、Table 3 的 `3328`（2048+256+1024）对比 `2688`（1536+256+384+512）均与原文吻合，且明确指出 B300 指数单元翻倍至 32 的代际边界。
3. 工程边界完整：强调 FMA 模拟 `exp2` 仅作用于 10%–25% 元素以避免寄存器溢出；条件重缩放采用 Warp 级一致决策且区分 BF16/FP32 与 FP16（$$\tau \ge 16$$ 上溢）动态范围上限；论文给出的 1613 TFLOP/s、1.3× cuDNN 9.13、2.7× Triton 与 20–30× 编译加速均明确标注为作者报告。

## 已执行 CPU 检查

- `node scripts/reviews/flashattention-4-examples.mjs` 通过：
  - 正文 `fa4-forward-numerics` 代码经提取运行：使用 Colfax 官方博客给出的 4 位近似系数复现 Cody–Waite 三次 Horner `exp2`，在 `[0, 1)` 上 4096 个采样点与 `[-20, 0]` 上 2001 个采样点 FP32 最大相对误差约 `9.94e-5`（略高于论文 Table 2 完整 FP32 系数的 `8.77e-5`，均低于 `3e-4`），舍入到 BF16 后最大相对误差同为 `3.90e-3` 且 100% 采样点与精确值偏差不超过 1 个 BF16 ULP；
  - 条件重缩放（$$\tau = 8.0$$）在正文 4 块示例与 25 组随机多块轨迹上与全量精确 Softmax 误差低于 `1e-11`，同时验证了阈值过大（`tau = 2000`）时中间权重溢出的反例；
  - 正文 `fa4-roofline-model` 复算 Table 1（B200/B300、$$d=128/64$$）与 Table 3（1-CTA 3328 vs 2-CTA 2688、原子加减半）全部通过。

## 未实测范围

未在本地运行 Blackwell GPU、CuTe-DSL 编译器、CUDA/SASS 指令发射或端到端模型训练，CPU 脚本仅验证公式、误差模型与简化周期账，不构成硬件性能实测。
