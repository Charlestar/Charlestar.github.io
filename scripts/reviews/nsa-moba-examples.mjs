// CPU verification suite for the exact JavaScript examples embedded in the NSA & MoBA post.
// Checks NSA three-branch decode KV traffic (Table 4), causal prefill pair reduction, Eq. (9)
// spatial overlap mapping, GQA group-shared vs independent per-head selection traffic inflation,
// MoBA block-routing complexity & crossover N* = k * B^2, and mean-pool cancellation counterexample.
// Does not run A100/H100 GPU kernels, Triton FlashAttention-2, or 27B/8B LLM training.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-08-12-native-sparse-attention-nsa-moba.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: nsa-moba-core -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one nsa-moba-core code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'nsa-moba-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify NSA Table 4 decode KV traffic & causal prefill pair reduction
const nsaSweep = evaluate('nsaTable4Sweep');
const expectedTable4 = [
  { seqLen: 8192, table4Total: 2048, exactTotal: 2047, decodeSpeedupTable4: 4.0 },
  { seqLen: 16384, table4Total: 2560, exactTotal: 2559, decodeSpeedupTable4: 6.4 },
  { seqLen: 32768, table4Total: 3584, exactTotal: 3583, decodeSpeedupTable4: 9.14 },
  { seqLen: 65536, table4Total: 5632, exactTotal: 5631, decodeSpeedupTable4: 11.64 },
];
assert.equal(nsaSweep.length, expectedTable4.length);
for (let i = 0; i < expectedTable4.length; i += 1) {
  const actual = nsaSweep[i];
  const exp = expectedTable4[i];
  assert.equal(actual.seqLen, exp.seqLen);
  assert.equal(actual.table4Total, exp.table4Total);
  assert.equal(actual.exactTotal, exp.exactTotal);
  assert.equal(actual.decodeSpeedupTable4, exp.decodeSpeedupTable4);
  if (i > 0) {
    assert.ok(
      actual.decodeSpeedupTable4 > nsaSweep[i - 1].decodeSpeedupTable4,
      'decode speedup must strictly increase with sequence length',
    );
    assert.ok(
      actual.prefillPairReduction > nsaSweep[i - 1].prefillPairReduction,
      'causal prefill pair reduction must strictly increase with sequence length',
    );
  }
}

// Independently verify Eq. (9) spatial overlap mapping against physical token intersection count / d
const kernelJ1 = evaluate('nsaOverlapKernelJ1');
const expectedPhysicalOverlap = [];
for (let i = 0; i < 10; i += 1) {
  // Compression block i covers [16i + 1, 16i + 32]; selection block j = 1 covers [65, 128]
  const cStart = i * 16 + 1;
  const cEnd = i * 16 + 32;
  const overlapTokens = Math.max(0, Math.min(cEnd, 128) - Math.max(cStart, 65) + 1);
  expectedPhysicalOverlap.push(overlapTokens / 16);
}
assert.deepEqual(
  kernelJ1,
  expectedPhysicalOverlap,
  'NSA Eq. (9) mapping kernel must match physical token overlap divided by stride d',
);
assert.deepEqual(kernelJ1, [0, 0, 0, 1, 2, 2, 2, 1, 0, 0]);

// Also verify boundary block j = 0 ([1..64]) has overlap [2, 2, 2, 1, 0, ...]
const kernelJ0 = evaluate(`(() => {
  const out = [];
  for (let i = 0; i < 6; i += 1) {
    const unit = new Array(6).fill(0);
    unit[i] = 1;
    out.push(mapCmpToSlcScores(unit, { l: 32, d: 16, lPrime: 64, numSlcBlocks: 2 })[0]);
  }
  return out;
})()`);
assert.deepEqual(kernelJ0, [2, 2, 2, 1, 0, 0]);

// 2. Verify GQA group-shared vs independent per-head selection traffic inflation
const gqa = evaluate('gqaComparison');
assert.equal(gqa.nsaSharedBlocks, 16);
const expectedAnalyticalUnion = 1024 * (1 - Math.pow(1 - 16 / 1024, 16));
assert.ok(
  Math.abs(gqa.expectedIndependentUnion - Number(expectedAnalyticalUnion.toFixed(2))) < 1e-9,
  `expected analytical union ${expectedAnalyticalUnion.toFixed(2)}, got ${gqa.expectedIndependentUnion}`,
);
assert.equal(gqa.expectedIndependentUnion, 228.08);
assert.equal(gqa.expectedTrafficInflation, 14.26);
assert.equal(gqa.concreteUnionBlocks, 106, 'concrete 50%-overlap workload should yield 4 + 15*6 + 12 = 106 blocks');
assert.equal(gqa.concreteTrafficInflation, 6.63);
assert.ok(
  Math.abs(gqa.arithmeticIntensityRetention - 16 / 106) < 1e-4,
  'arithmetic intensity retention must equal n / |union|',
);

// 3. Verify MoBA complexity, sparsity, and routing-vs-attention crossover N* = k * B^2
const moba = evaluate('mobaConfigs');
assert.equal(moba[0].maxSparsityPct, 81.25);
assert.equal(moba[1].maxSparsityPct, 95.31);
assert.equal(moba[1].totalSpeedupVsFull, 12.72);
assert.equal(moba[2].maxSparsityPct, 62.5);
assert.equal(moba[3].maxSparsityPct, 95.31);
assert.equal(moba[3].routingShareOfWorkPct, 0.52);
assert.equal(moba[3].totalSpeedupVsFull, 11.35);
assert.equal(moba[0].crossoverSeqLen, 3 * 512 * 512);
assert.equal(moba[2].crossoverSeqLen, 12 * 4096 * 4096);

// Check exact crossover property: at N = k * B^2, routing pairs per query (N/B) == sparse attention pairs (k*B)
const atCrossover = evaluate('analyzeMobaComplexity({ seqLen: 786432, blockSize: 512, topK: 3 })');
assert.equal(
  atCrossover.routingShareOfWorkPct,
  50,
  'at N* = k * B^2, routing cost must equal 50% of per-query work',
);

// 4. Verify MoBA mean-pool cancellation counterexample & fine-grained segmentation rescue
const ce = evaluate('mobaCounterexample');
assert.equal(ce.exactNeedleWeight, 0.994894);
assert.equal(ce.coarseScoreA, -0.1);
assert.equal(ce.coarseScoreB, 1);
assert.equal(ce.coarsePickedBlock, 'B', 'coarse B=8 top-1 MoBA must miss block A containing needle');
assert.equal(ce.fineRescuedNeedle, true, 'fine-grained B=2 segmentation must rescue the needle block');
assert.equal(ce.fineBestBlockIndex, 0);
assert.equal(ce.fineNeedleScore, 6.8);

console.log(
  `NSA & MoBA examples passed: Table 4 decode speedups (${nsaSweep.map(x => `${x.decodeSpeedupTable4}x`).join(', ')}), `
  + `prefill 64K pair reduction (${nsaSweep[3].prefillPairReduction}x), Eq.(9) overlap [1,2,2,2,1], `
  + `GQA independent union inflation (${gqa.expectedTrafficInflation}x analytical / ${gqa.concreteTrafficInflation}x concrete), `
  + `MoBA crossover N*=${moba[0].crossoverSeqLen} & mean-pool cancellation rescued by fine B=2. CPU reference only.`,
);
