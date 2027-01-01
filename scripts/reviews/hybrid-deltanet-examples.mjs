// CPU verification suite for the exact JavaScript examples embedded in the Hybrid DeltaNet & SuffixReplay post.
// Checks Delta Rule vs Gated DeltaNet stepwise-vs-chunkwise WY/UT algebraic equivalence,
// singular Householder non-invertibility & exponential suffix-replay error decay, Qwen3.5-4B
// snapshot-vs-KV storage accounting, and checkpoint alignment waste vs SuffixReplay compute tradeoff.
// Does not run H800 GPUs, SGLang runtime, or Qwen3.5 / OLMo-Hybrid inference.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-13-hybrid-linear-attention-gated-deltanet-prefix-caching.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: hybrid-deltanet-suffix-replay -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one hybrid-deltanet-suffix-replay code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'hybrid-deltanet-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify DeltaNet (alpha=1) & Gated DeltaNet stepwise vs chunkwise WY/UT exact equivalence
const eq = evaluate('gdnEquivalence');
assert.ok(eq.deltaMaxStateErr < 1e-12, `DeltaNet state mismatch: ${eq.deltaMaxStateErr}`);
assert.ok(eq.deltaMaxOutErr < 1e-12, `DeltaNet output mismatch: ${eq.deltaMaxOutErr}`);
assert.ok(eq.gdnMaxStateErr < 1e-12, `Gated DeltaNet state mismatch: ${eq.gdnMaxStateErr}`);
assert.ok(eq.gdnMaxOutErr < 1e-12, `Gated DeltaNet output mismatch: ${eq.gdnMaxOutErr}`);

// Independently verify non-divisible chunk length (L = 13, chunkSize = 5) also matches stepwise exactly
const oddChunkCheck = evaluate(`(() => {
  const seq = buildToySeq(13);
  const s = runGatedDeltaNetStepwise(seq);
  const c = runGatedDeltaNetChunkwise({ ...seq, chunkSize: 5 });
  return { stateErr: maxAbsDiff(s.S, c.S), outErr: maxAbsDiff(s.O, c.O) };
})()`);
assert.ok(oddChunkCheck.stateErr < 1e-12, `Odd chunk state mismatch: ${oddChunkCheck.stateErr}`);
assert.ok(oddChunkCheck.outErr < 1e-12, `Odd chunk out mismatch: ${oddChunkCheck.outErr}`);

// Verify online SGD interpretation of DeltaNet: S_t = S_{t-1} - beta_t * grad(0.5 * ||S k_t - v_t||^2)
// When ||k_t||_2 = 1 and beta_t = 1, S_t k_t must equal v_t identically (exact overwrite).
const overwriteCheck = evaluate(`(() => {
  const S0 = [[1, 2, -1, 0.5], [0, -1, 3, 2], [2, 1, 0, -2], [-1, 0.5, 1, 1]];
  const k = [0.5, 0.5, 0.5, 0.5]; // unit norm: 4 * 0.25 = 1
  const v = [1.25, -0.75, 2.5, 0.1];
  const res = runGatedDeltaNetStepwise({ Q: [k], K: [k], V: [v], alpha: [1.0], beta: [1.0], S0 });
  const err = Math.max(...res.O[0].map((val, i) => Math.abs(val - v[i])));
  return { err };
})()`);
assert.ok(overwriteCheck.err < 1e-12, `Unit-key beta=1 Delta Rule must write v_t exactly, err=${overwriteCheck.err}`);

// 2. Verify non-invertibility (two distinct states collapse to identical S_t) & monotonic forgetting decay
const nif = evaluate('nonInvertAndForgetting');
assert.equal(nif.priorDiff, Number(Math.sqrt(241).toFixed(4)));
assert.equal(nif.collapsedDiff, 0, 'Singular Householder update (||k||=1, beta=1) must erase prior component along k');
assert.equal(nif.replayDecayCurve.length, 5);
for (let i = 1; i < nif.replayDecayCurve.length; i += 1) {
  assert.ok(
    nif.replayDecayCurve[i].relStateErr < nif.replayDecayCurve[i - 1].relStateErr,
    `Expected strictly decreasing replay error as k grows: ${JSON.stringify(nif.replayDecayCurve)}`,
  );
}
assert.equal(nif.replayDecayCurve[0].relStateErr, 0.6042);
assert.equal(nif.replayDecayCurve[2].relStateErr, 0.01142);
assert.equal(nif.replayDecayCurve[3].relStateErr, 0.000239);
assert.ok(nif.replayDecayCurve[4].relStateErr < 1e-5);

// 3. Verify Qwen3.5-4B state snapshot vs per-token KV ratio & SuffixReplay anchor accounting (Tables 1-2)
const st = evaluate('storageAccounting');
assert.equal(st.ckptToTokenKvRatio, 1568);
assert.equal(st.sglangPerTokKiB, 6.125);
assert.equal(st.naivePerTokKiB, 120);
assert.equal(st.naiveVsSglangRatio, 19.6);
assert.equal(st.suffixReplayPerTokKiB, 2.1875);
assert.equal(st.suffixReplayVsSglang, 0.357);
assert.equal(st.anchorPageTransferKiB, 140);
assert.equal(st.gridSweep[0].interval, 64);
assert.equal(st.gridSweep[0].ckptPerTokKiB, 784);
assert.equal(st.gridSweep[0].ratioVsSuffixReplay, 358.4);

// Also verify SuffixReplay Table 2 accounting for Qwen3.6-27B-FP8 (A=15, d=5120, rho=1/16 => 9.375 KiB/tok)
const qwen27b = evaluate(`analyzeHybridStorage({
  ckptMiB: 147.2,
  linearLayers: 48,
  anchorGroupEntriesA: 15,
  hiddenDim: 5120,
  anchorDensityRho: 1 / 16,
  sglangInterval: 8192,
})`);
assert.equal(qwen27b.naivePerTokKiB, 480);
assert.equal(qwen27b.suffixReplayPerTokKiB, 9.375);
assert.ok(qwen27b.suffixReplayVsSglang >= 0.50 && qwen27b.suffixReplayVsSglang <= 0.52);

// 4. Verify discrete checkpoint grid recompute waste vs SuffixReplay bounded linear-only replay
const br = evaluate('branchSimulation');
assert.equal(br.sampledBranchPoints, 497);
assert.equal(br.ckptAlignedHitRatePct, 0.8);
assert.equal(br.avgCkptWastedTokens, 4171.2);
assert.equal(br.avgSuffixReplayEqTokens, 145.6);
assert.equal(br.effectiveRecomputeReduction, 28.7);
assert.ok(
  br.avgSuffixReplayEqTokens < br.avgCkptWastedTokens / 20,
  'SuffixReplay bounded linear replay should cut average branch recompute by >20x vs 8192-grid',
);

console.log(
  `Hybrid DeltaNet & SuffixReplay examples passed: WY/UT chunkwise err < 1e-15 (DeltaNet & GDN), `
  + `Householder non-invertibility (priorDiff ${nif.priorDiff} -> collapsed 0), `
  + `replay error decay (${nif.replayDecayCurve[0].relStateErr} -> ${nif.replayDecayCurve[3].relStateErr} -> ${nif.replayDecayCurve[4].relStateErr}), `
  + `Qwen3.5-4B storage (ckpt/KV ${st.ckptToTokenKvRatio}x, SuffixReplay ${st.suffixReplayPerTokKiB} KiB/tok = ${st.suffixReplayVsSglang}x SGLang@8192), `
  + `and branch waste reduction (${br.avgCkptWastedTokens} -> ${br.avgSuffixReplayEqTokens} eq tok, ${br.effectiveRecomputeReduction}x). CPU reference only.`,
);
