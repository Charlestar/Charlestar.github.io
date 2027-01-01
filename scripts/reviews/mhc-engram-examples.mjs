// CPU verification suite for the exact JavaScript examples embedded in the DeepSeek mHC & Engram post.
// Checks 30-layer unconstrained HC composite gain explosion vs mHC 20-step Sinkhorn-Knopp Birkhoff
// doubly-stochastic manifold norm preservation, compositional closure, mean conservation, finite-step
// backward drift (t=2 vs t=20), Eq. (20) optimal recomputation block size & fused I/O ratio, plus
// Engram tokenizer canonicalization, K=8 prime multi-head mul-XOR collision mitigation, RMSNorm
// context-aware gating, and host-DRAM PCIe Gen4 prefetch overlap budgets.
// Does not run TileLang kernels, DualPipe distributed runs, or real PCIe/HBM profiling.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-10-21-deepseek-mhc-engram-conditional-memory.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: mhc-engram-verification -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one mhc-engram-verification code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'mhc-engram-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify mHC vs unconstrained HC 30-layer stability, Birkhoff compositional closure, and system budgets.
const mhc = evaluate('mhcStabilityDemo');

assert.equal(mhc.hcSingleMaxGain, 1.3599, 'unexpected single-layer unconstrained HC max gain');
assert.ok(
  mhc.hcCompositeRowGain > 2500 && mhc.hcCompositeColGain > 2500 && mhc.hcCompositeSpecNorm > 2500,
  `unconstrained HC must explode across 30 layers, got row=${mhc.hcCompositeRowGain}, col=${mhc.hcCompositeColGain}, spec=${mhc.hcCompositeSpecNorm}`,
);
assert.equal(mhc.hcCompositeRowGain, 2739.9);
assert.equal(mhc.hcCompositeColGain, 2809.41);
assert.equal(mhc.hcCompositeSpecNorm, 2605.03);
assert.equal(mhc.hcOutputMean, 2611.89);

assert.ok(
  mhc.mhcSingleMaxSpecNorm <= 1.001 && mhc.mhcCompositeSpecNorm <= 1.001,
  `mHC spectral norm must remain <= 1 (within finite-iter tolerance), got single=${mhc.mhcSingleMaxSpecNorm}, comp=${mhc.mhcCompositeSpecNorm}`,
);
assert.equal(mhc.mhcCompositeRowGain, 1, 'mHC composite forward row-sum gain must equal 1');
assert.ok(
  Math.abs(mhc.mhcCompositeColGain - 1) < 0.002,
  `mHC 20-step composite backward col gain must stay tightly near 1, got ${mhc.mhcCompositeColGain}`,
);
assert.equal(mhc.mhcCompositeColGain, 1.001337);
assert.equal(mhc.mhcCompositeSpecNorm, 1.000001);
assert.ok(
  Math.abs(mhc.mhcOutputMean - 1.0) < 1e-3,
  `mHC must conserve stream mean 1.0 across 30 layers, got ${mhc.mhcOutputMean}`,
);
assert.equal(mhc.mhcOutputMean, 1.000312);

// Verify finite-iteration Sinkhorn drift: t=2 shows noticeably larger composite backward col gain than t=20
assert.ok(
  mhc.mhcShort2IterColGain > 1.3 && mhc.mhcShort2IterColGain > mhc.mhcCompositeColGain,
  `expected 2-iter Sinkhorn backward drift > 1.3, got ${mhc.mhcShort2IterColGain}`,
);
assert.equal(mhc.mhcShort2IterColGain, 1.3896);

// Independent check that product of two exact doubly-stochastic matrices stays doubly stochastic (closure)
const closureCheck = evaluate(`(() => {
  const A = sinkhornKnopp([[3, -1, 0.5, -2], [-1, 2.5, 1, 0], [0, -0.5, 2, 1.5], [1, 0.2, -1, 3]], 60);
  const B = sinkhornKnopp([[1, 2, -1, 0], [0.5, -1, 3, -0.5], [-2, 1, 0, 2.5], [2, -0.5, 1, 1]], 60);
  const AB = matMul(A, B);
  const minEntry = Math.min(...AB.flat());
  return {
    minEntry,
    rowErr: Math.max(...AB.map(r => Math.abs(r.reduce((a, b) => a + b, 0) - 1))),
    colErr: Math.abs(amaxColGain(AB) - 1),
    specNorm: spectralNorm(AB),
  };
})()`);
assert.ok(closureCheck.minEntry >= 0, 'Birkhoff closure must preserve non-negativity');
assert.ok(closureCheck.rowErr < 1e-12 && closureCheck.colErr < 1e-12, `closure doubly-stochastic check failed: ${JSON.stringify(closureCheck)}`);
assert.ok(closureCheck.specNorm <= 1 + 1e-9, `doubly stochastic spectral norm exceeded 1: ${closureCheck.specNorm}`);

// Verify mHC Eq. (20) optimal recomputation chunk size & fused F_post,res read reduction
assert.equal(mhc.optimalLrApprox, 6.32);
assert.equal(mhc.optimalLrInt, 6);
assert.equal(mhc.optimalMemElementsPerC, 76);
assert.equal(mhc.unfusedPostResReadOverFused, 2.6);

// 2. Verify Engram tokenizer compression, multi-head mul-XOR hashing, context gating, and PCIe prefetch budgets.
const eng = evaluate('engramDemo');

assert.equal(eng.allCollapsed, true, 'NFKC + trim + lowercase must collapse equivalent surface variants');
assert.deepEqual(eng.targetBigram, [42, 137]);
assert.deepEqual(eng.collidingBigram, [42, 1248]);
assert.equal(eng.head0Collides, true, 'expected explicit Head-0 collision pair');
assert.equal(
  eng.distinctHeadsOnCollision,
  7,
  `expected all 7 remaining heads to separate the Head-0 colliding pair, got ${eng.distinctHeadsOnCollision}`,
);

// Verify deterministic addressing invariance (calling twice yields identical indices across all 8 heads)
const detCheck = evaluate(`(() => {
  const a = [42, 137, 901];
  const h1 = multiHeadLookup(a);
  const h2 = multiHeadLookup(a);
  const allInRange = h1.every((idx, k) => Number.isInteger(idx) && idx >= 0 && idx < engramPrimes[k]);
  return { same: JSON.stringify(h1) === JSON.stringify(h2), allInRange };
})()`);
assert.equal(detCheck.same, true, 'Engram mul-XOR hash must be strictly deterministic');
assert.equal(detCheck.allInRange, true, 'Engram hash indices must fall in [0, M_{n,k})');

// Verify context-aware RMSNorm gating separates aligned vs conflicting context cleanly
assert.equal(eng.gateAligned, 0.9431);
assert.equal(eng.gateConflict, 0.0574);
assert.ok(eng.gateAligned > 0.9 && eng.gateConflict < 0.1);

// Verify PCIe Gen4 x16 host-DRAM prefetch overlap budgets
assert.deepEqual(eng.decodeL2Prefetch, {
  batchTokens: 64,
  transferKB: 160,
  transferMs: 0.0068,
  computeWindowMs: 0.35,
  overlapRatio: 0.0195,
  hidden: true,
});
assert.deepEqual(eng.prefillL2Prefetch, {
  batchTokens: 4096,
  transferKB: 10240,
  transferMs: 0.4369,
  computeWindowMs: 1.2,
  overlapRatio: 0.3641,
  hidden: true,
});
assert.deepEqual(eng.prefillL15Prefetch, {
  batchTokens: 4096,
  transferKB: 10240,
  transferMs: 0.4369,
  computeWindowMs: 15.6,
  overlapRatio: 0.028,
  hidden: true,
});

console.log(
  `DeepSeek mHC & Engram examples passed: 30-layer HC gain ${mhc.hcCompositeRowGain}/${mhc.hcCompositeColGain} vs mHC `
  + `${mhc.mhcCompositeRowGain}/${mhc.mhcCompositeColGain} (spec=${mhc.mhcCompositeSpecNorm}, mean=${mhc.mhcOutputMean}), `
  + `Lr*=${mhc.optimalLrInt}, Engram 8-head collision separation (${eng.distinctHeadsOnCollision}/7), `
  + `gate (${eng.gateAligned} vs ${eng.gateConflict}), and PCIe prefetch budgets verified. CPU reference only.`,
);
