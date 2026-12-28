# Speculative Speculative Decoding（SSD / Saguaro）：研究与写作交接

- 日期：2026-12-27；正文：`_posts/2026-12-27-speculative-speculative-decoding-saguaro.md`。
- 用途：核对 SSD / Saguaro 论文关于异步推测解码（打破 Draft–Verify 串行依赖）、加速比公式与三明治界（Theorem 7、Corollary 8–9）、几何扇出缓存分配（Theorem 12）、Saguaro 残差塑形采样（Definition 14、Theorem 15）、大批量全命中衰减与临界批大小回退（Corollary 16、Theorem 17）以及 Saguaro 端到端 GPU 实测边界。
- 一手材料：Tanishq Kumar, Tri Dao, Avner May，*Speculative Speculative Decoding*，`arXiv:2603.03251v3`（2026-05-04），[论文地址](https://arxiv.org/abs/2603.03251)，[开源代码](https://github.com/tanishqkumar/ssd)。

| 论点 | 一手定位 | 边界 |
| --- | --- | --- |
| 普通推测解码存在 Draft–Verify 串行依赖；SSD 将草稿放到独立硬件（如 `1×H100` 旁挂 `4×H100 TP=4` 目标）与验证并行预推推测缓存 $$\mathcal{S}^T$$，命中即零草稿开销、零额外目标验证算力且 100% 无损 | 摘要、§1、§3.1 | 需草稿端预推尽量落入目标验证时间窗（$$T_p \le 1$$）且增加旁挂草稿资源。 |
| 期望加速比 Theorem 7、同模型严格占优 Corollary 8 与 $$T_p < 1, T_b = 0$$ 时的加速比三明治界 Corollary 9 | §3.2 Theorem 7、Corollary 8–9 | 稳态期望分析，未计入跨进程同步与分支缓存管理的微小系统开销。 |
| 位置 $$k < K$$ 剔除已发送草稿 Token 后取 Top-$$F_k$$（Bonus Token 预测准确率最高达 90%）；在幂律未命中率 $$1/F^r$$ 下，Theorem 12 给出带末项跃升 $$(1 - a_p)^{-1/(1+r)}$$ 的截断几何扇出闭式解 | §4.1 Theorem 12 | 幂律模型为实证拟合，实际工程需对连续解做正整数预算投影。 |
| 接受率与缓存命中率存在内在拉锯；Saguaro Sampling（Definition 14）对 Top-$$F$$ 缓存集合未归一化概率乘以 $$C \in [0, 1]$$，分布无损性承自标准推测解码定理（§2.1 & §3.1，取 $$C = 0$$ 需满足 $$F < V$$），Theorem 15 严格证明 $$C \to 0$$ 时缓存命中率单调递增 | §2.1、§3.1、§4.2 Definition 14、Theorem 15 | 需按场景调节 $$C$$ 平衡单步接受率小幅折损与命中率增益。 |
| 批大小 $$b$$ 下的全命中概率坍缩为 $$p_{\mathrm{hit}}^b$$（Corollary 16）；Theorem 17 给出临界批大小 $$b^*$$，超过后切换近零延迟快回退以保大批量 20% 相对增益 | §4.3 Corollary 16、Theorem 17 | 假设各请求缓存命中近似独立且推理批次锁步执行。 |
| Saguaro 实测（Llama-3.1-70B `4×H100 TP=4` + Llama-3.2-1B `1×H100` 与 Appendix F Qwen-3，跨 Alpaca / GSM8K / UltraFeedback / HumanEval）：平均比最强 SD 基线快 30%、比自回归最高快 5×，计入额外草稿卡仍外推延迟–吞吐帕累托前沿 | §1、§5、Appendix F | 面向中低延迟敏感场景；超大并发纯算力受限区增益自然收窄。 |

原创 CPU 算例：`scripts/reviews/ssd-saguaro-examples.mjs` 直接提取正文 `ssd-saguaro-core` 运行，通过独立拉格朗日 KKT 驻点方程验证 Theorem 12 连续解与整数预算解（证明几何扇出严格优于均匀分配），逐点核验 Saguaro Sampling 在 $$C \in \{1.0, 0.7, 0.5, 0.35, 0.15\}$$ 下的精确无损边际分布（最大误差 `< 1e-12`）与严格单调递增的残差命中率，并验证 Corollary 8 占优性与 Theorem 17 临界批大小 $$b^* = 2$$ 拐点（固定 $$p_{\mathrm{hit}} = 0.88$$ 简化模型下 $$b = 20$$ 达 `1.448×` SD）。未运行 H100 GPU 或 Saguaro 真实框架。
