// CPU verification suite for the exact JavaScript examples embedded in the Diffusion LLM Serving post.
// Verifies AR causal KV invariance (exact 0 drift) vs dLLM bidirectional denoising drift across steps,
// Block Diffusion / DualCache O(S*B*N) complexity speedup vs full O(S*N^2) recomputation,
// Fast-dLLM confidence-threshold & factor parallel unmasking speedup + Theorem 1 tight bound counterexample,
// Sangam Algorithm 1 deficit token-budget amortized stall-free bound & starvation freedom,
// and dLLM-KVQ cache-reuse + quantization compound error triangle bound & outlier-excluded K protection.
// Does not run GPU Triton/FlashInfer kernels or full 7B/8B LLaDA/Dream models.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-31-diffusion-llm-serving-kv-cache-sangam.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify AR causal KV invariance vs dLLM bidirectional drift, Block Diffusion complexity, and parallel unmasking.
const driftCtx = createContext({});
new Script(extractExample('dllm-kv-drift-and-complexity'), {
  filename: 'dllm-kv-drift-and-complexity.js',
}).runInContext(driftCtx);
const evalDrift = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(driftCtx));

const arPrefixLayer2Drift = evalDrift('arPrefixLayer2Drift');
const dllmPrefixDriftStep1 = evalDrift('dllmPrefixDriftStep1');
const dllmPrefixDriftStep2 = evalDrift('dllmPrefixDriftStep2');
const dllmSuffixDriftStep2 = evalDrift('dllmSuffixDriftStep2');
const complexityComparison = evalDrift('complexityComparison');
const parallelUnmasking = evalDrift('parallelUnmasking');

// AR causal attention preserves exact zero prefix KV drift across generation steps.
assert.equal(arPrefixLayer2Drift, 0);

// Bidirectional dLLM exhibits strictly positive prefix & suffix KV drift as masked tokens are revealed,
// and drift grows as more block tokens transition from [MASK] to concrete tokens.
assert.ok(dllmPrefixDriftStep1 > 0.01, `expected positive step-1 prefix drift, got ${dllmPrefixDriftStep1}`);
assert.ok(
  dllmPrefixDriftStep2 > dllmPrefixDriftStep1,
  `expected step-2 drift (${dllmPrefixDriftStep2}) > step-1 drift (${dllmPrefixDriftStep1})`,
);
assert.ok(dllmSuffixDriftStep2 > 0.01, `expected positive suffix drift, got ${dllmSuffixDriftStep2}`);

// Block-wise DualCache and Block-Causal dLLM drastically cut attention FLOPs & query projections vs full recompute.
assert.ok(complexityComparison.dualCacheSpeedup > 6.5);
assert.ok(complexityComparison.blockCausalSpeedup > complexityComparison.dualCacheSpeedup * 2.5);
assert.ok(complexityComparison.dualCacheQueryTokenSavingsPct > 80);

// Confidence-threshold and factor-based parallel unmasking cut steps substantially vs 1-token-per-step decoding.
assert.equal(parallelUnmasking.singleToken.steps, 32);
assert.ok(parallelUnmasking.thresholdSpeedup >= 3.0);
assert.ok(parallelUnmasking.factorSpeedup >= parallelUnmasking.thresholdSpeedup);
assert.equal(parallelUnmasking.theorem1TightCounterexample, true);

// Independent check of Fast-dLLM Theorem 1 sufficient condition & TV distance bound:
// For n=4 parallel tokens with eps=0.10: (n+1)*eps = 0.50 <= 1 -> greedy parallel = greedy joint,
// and D_TV(p, q) < ((3*n - 1) / 2) * eps = 0.55.
const nPar = 4;
const epsSafe = 0.1;
assert.ok((nPar + 1) * epsSafe <= 1.0);
const tvBound = ((3 * nPar - 1) / 2) * epsSafe;
assert.ok(Math.abs(tvBound - 0.55) < 1e-12);

// 2. Verify Sangam deficit token-budget scheduler & dLLM-KVQ compound reuse + quantization error bound.
const sangamCtx = createContext({});
new Script(extractExample('sangam-deficit-and-kvq-compound-error'), {
  filename: 'sangam-deficit-and-kvq-compound-error.js',
}).runInContext(sangamCtx);
const evalSangam = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(sangamCtx));

const sangamResult = evalSangam('sangamResult');
const kvq2BitResult = evalSangam('kvq2BitResult');

// Sangam Algorithm 1 invariants:
// (i) all requests complete (starvation freedom including oversized 900 > tau=512 via idle override),
// (ii) amortized stall-free bound holds over all non-override iterations,
// (iii) deficit resets to 0 whenever waiting prefill queue empties (preventing burst hoarding).
assert.equal(sangamResult.remainingQueue, 0);
assert.equal(sangamResult.admittedTotal, 640 + 512 + 900);
assert.equal(sangamResult.amortizedBoundHolds, true);
assert.equal(sangamResult.idleOverrideCount, 1);
assert.ok(sangamResult.resetCount >= 1);

// Verify greedy dLLM-Serve contrast: under eager admission on the exact same trace,
// r1 (iter 0) and r2 (iter 1) BOTH stall active decodes immediately on arrival;
// verify Sangam defers r1 until deficit accumulates, keeping burst admission bounded.
assert.equal(sangamResult.trace[0].P_t, 0, 'iter 0 budget=256 < 640: Sangam must defer r1 rather than stall immediately');
assert.ok(sangamResult.trace[0].deficit === 256, 'iter 0 must carry forward residual 256 as deficit');

// dLLM-KVQ compound error invariants:
// (i) Triangle inequality ||K_hat - K_full||_2 <= ||E_reuse||_2 + ||E_quant||_2 holds for both naive & KVQ,
// (ii) dLLM-KVQ identifies the exact 2 high-attention outlier keys [1, 7] from block-initial attention alone,
// (iii) Excluding protected keys from group min-max shrinks total error, centered score L2, and attention KL sharply.
assert.ok(kvq2BitResult.reuseNorm > 0);
assert.ok(kvq2BitResult.naiveTotalNorm <= kvq2BitResult.naiveTriangleBound + 1e-9);
assert.ok(kvq2BitResult.kvqTotalNorm <= kvq2BitResult.kvqTriangleBound + 1e-9);
assert.deepEqual(kvq2BitResult.protectedIndices, [1, 7]);
assert.ok(
  kvq2BitResult.kvqTotalNorm < kvq2BitResult.naiveTotalNorm * 0.5,
  `expected KVQ total error (${kvq2BitResult.kvqTotalNorm}) << naive (${kvq2BitResult.naiveTotalNorm})`,
);
assert.ok(
  kvq2BitResult.kvqCenteredScoreL2 < kvq2BitResult.naiveCenteredScoreL2 * 0.5,
  `expected KVQ centered score L2 (${kvq2BitResult.kvqCenteredScoreL2}) << naive (${kvq2BitResult.naiveCenteredScoreL2})`,
);
assert.ok(
  kvq2BitResult.kvqAttnKL < kvq2BitResult.naiveAttnKL * 0.1,
  `expected KVQ attention KL (${kvq2BitResult.kvqAttnKL}) << naive (${kvq2BitResult.naiveAttnKL})`,
);

// Exact match against all numbers cited in the article prose:
assert.equal(dllmPrefixDriftStep1, 0.2554);
assert.equal(dllmPrefixDriftStep2, 0.2588);
assert.equal(dllmSuffixDriftStep2, 0.1216);
assert.deepEqual(complexityComparison, {
  fullRecomputeRatio: 1,
  dualCacheSpeedup: 7.21,
  blockCausalSpeedup: 78.02,
  dualCacheQueryTokenSavingsPct: 86.1,
});
assert.deepEqual(parallelUnmasking, {
  singleToken: { steps: 32, avgTokensPerStep: 1 },
  thresholdMode: { steps: 8, avgTokensPerStep: 4 },
  factorMode: { steps: 6, avgTokensPerStep: 5.33 },
  thresholdSpeedup: 4,
  factorSpeedup: 5.33,
  theorem1TightCounterexample: true,
});
assert.equal(sangamResult.stalledDecodeIters, 2);
assert.equal(sangamResult.resetCount, 3);
assert.equal(sangamResult.admittedNoOverride, 1152);
assert.equal(sangamResult.maxResidualSumNoOverride, 2304);
assert.deepEqual(kvq2BitResult, {
  protectedIndices: [1, 7],
  reuseNorm: 0.4282,
  naiveTotalNorm: 3.0294,
  naiveTriangleBound: 3.3466,
  kvqTotalNorm: 0.9516,
  kvqTriangleBound: 1.3724,
  naiveAttnKL: 0.0923,
  kvqAttnKL: 0.0001,
  naiveCenteredScoreL2: 2.2087,
  kvqCenteredScoreL2: 0.4906,
  effectiveKBits: 3.75,
});

// Also check 4-bit setting via the same embedded function to confirm monotone precision improvement:
const kvq4BitResult = evalSangam('evaluateCompoundError({ bits: 4 })');
assert.ok(kvq4BitResult.kvqTotalNorm < kvq2BitResult.kvqTotalNorm);
assert.ok(kvq4BitResult.kvqAttnKL <= kvq2BitResult.kvqAttnKL);

// 3. Independent arithmetic checks on cited paper tables:
// ACache Table 4: LLaDA GSM8K 4-shot batch 16 peak KV memory 12.00 GB -> 6.50 GB (-45.83% ~= -45.8%).
const acacheMemSavePct = ((12.0 - 6.5) / 12.0) * 100;
assert.ok(Math.abs(acacheMemSavePct - 45.83) < 0.05);
// ACache Table 2: LLaDA GSM8K 4-shot batch 16 recompute latency 213.9 ms -> 92.3 ms (-56.85% ~= -56.8%).
const acacheLatSavePct = ((213.9 - 92.3) / 213.9) * 100;
assert.ok(Math.abs(acacheLatSavePct - 56.85) < 0.1);
// dLLM-KVQ Table 1: LLaDA 4-bit Prefix dLLM-KVQ 4-task arithmetic mean (77.94 + 43.90 + 32.92 + 26.60) / 4 = 45.34.
assert.equal(((77.94 + 43.90 + 32.92 + 26.60) / 4).toFixed(2), '45.34');
// dLLM-KVQ Table 2: Dream 2-bit Dual dLLM-KVQ 4-task mean (71.72 + 39.02 + 32.56 + 52.00) / 4 = 48.825 -> 48.83.
assert.equal(((71.72 + 39.02 + 32.56 + 52.00) / 4).toFixed(2), '48.83');

console.log(
  `Diffusion LLM Serving examples passed: AR causal drift (${arPrefixLayer2Drift}) vs dLLM bidirectional drift (${dllmPrefixDriftStep1} -> ${dllmPrefixDriftStep2}), `
  + `complexity speedup (DualCache ${complexityComparison.dualCacheSpeedup}x, Block-Causal ${complexityComparison.blockCausalSpeedup}x), `
  + `parallel unmasking (threshold ${parallelUnmasking.thresholdSpeedup}x, factor ${parallelUnmasking.factorSpeedup}x, Theorem 1 tight), `
  + `Sangam deficit scheduler (admitted ${sangamResult.admittedNoOverride} <= ${sangamResult.maxResidualSumNoOverride}), `
  + `and dLLM-KVQ 2-bit compound error (KL ${kvq2BitResult.naiveAttnKL} -> ${kvq2BitResult.kvqAttnKL}) verified. CPU reference only.`,
);
