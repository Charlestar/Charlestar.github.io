# Speculative Speculative Decoding（SSD / Saguaro）新文独立复核

- 日期：2026-12-27。对象：`_posts/2026-12-27-speculative-speculative-decoding-saguaro.md`。
- 一手核对：核对 `arXiv:2603.03251v3`（2026-05-04）摘要、§1、§3.1–§3.2（Theorem 7、Corollary 8–9）、§4.1–§4.3（Theorem 12、Definition 14、Theorem 15、Corollary 16、Theorem 17）、§5 评测配置与 Appendix F。

## 内容核对要点

1. 数学推导严格准确：Theorem 12 末尾项 $$F_K = F_0 \cdot a_p^{K/(1+r)} (1 - a_p)^{-1/(1+r)}$$ 与前缀项的符号和指数完全一致，且在算例中通过 KKT 条件 $$P(k) F_k^{-(r+1)} = \text{const}$$ 独立反验无误。
2. 反直觉直觉讲透：清晰解释了为何“草稿高估头部词会把残差挤到缓存外”，并拆清了分布无损性承自标准推测解码定理（§2.1 & §3.1，取 $$C = 0$$ 需 $$F < V$$）而 Theorem 15 严格证明 $$C \to 0$$ 时缓存命中率单调递增；同时修正了同系列 DSpark 的描述为“动态控制/截断验证窗口（验证长度）”。
3. 批量边界完整：明确区分了分子里的单请求命中率 $$p_{\mathrm{hit}}$$ 与分母里的整批全命中率 $$p_{\mathrm{hit}}^b$$，明示算例 3 的临界批大小 $$b^* = 2$$ 及固定 $$p_{\mathrm{hit}}$$ 简化假设，使“为何大批量要改用廉价快回退”一目了然。
4. 证据归因清晰：论文的 `30%` / `5×` / `20%` 数据严格归因于 `4×H100 + 1×H100` Saguaro 实验，与正文 CPU 数值模型界限分明。

## 已执行 CPU 检查

- `node scripts/reviews/ssd-saguaro-examples.mjs` 通过：
  - 验证 Theorem 12 连续解满足全部 6 个位置的 KKT 驻点恒等式（偏差 `< 1e-12`），整数分配 `[8, 7, 6, 4, 4, 7]` 严格守恒总预算 36 且命中率高于均匀分配；
  - 验证 Saguaro Sampling 在 5 个 $$C$$ 值下边际输出与目标分布最大误差 `< 1e-12`，且拒绝后残差命中率严格单调递增；
  - 验证 Corollary 8 同模型严格占优与 Theorem 17 临界批大小 $$b^* = 2$$ 拐点切换，在 $$b = 20$$ 时仍保持对 SD 基线 `1.448×`（`> 1.2×`）的加速优势。

## 未实测范围

未在本地运行 `tanishqkumar/ssd` 源码、多卡 H100 推理集群或 Llama-3.1-70B / Qwen-3 端到端延迟压测。
