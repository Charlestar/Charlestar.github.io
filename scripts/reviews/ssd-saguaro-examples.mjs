// CPU verification suite for the exact JavaScript examples embedded in the SSD / Saguaro post.
// Checks Theorem 12 geometric vs uniform fan-out hit rates under power-law miss rate 1 / F^r,
// Definition 14 & Theorem 15 Saguaro Sampling (exact lossless marginal distribution + monotonic
// residual cache-hit rate as C -> 0), and Corollary 16 / Theorem 17 batch speedup crossover b*.
// Does not run H100 GPUs, Saguaro runtime, or Llama-3.1-70B / Llama-3.2-1B inference.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-28-speculative-speculative-decoding-saguaro.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: ssd-saguaro-core -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one ssd-saguaro-core code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'ssd-saguaro-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify Theorem 12 Geometric Fan-Out properties & superiority over uniform allocation.
const fanOut = evaluate('fanOutDemo');
assert.equal(
  fanOut.geomInteger.reduce((a, b) => a + b, 0),
  36,
  'integer fan-out must conserve exact budget B = 36',
);
// Decreasing prefix for k = 0..K-1, then jump at k = K due to (1 - a_p)^(-1/(1+r)) factor.
for (let k = 0; k < 4; k += 1) {
  assert.ok(
    fanOut.geomInteger[k] >= fanOut.geomInteger[k + 1],
    `expected non-increasing prefix at k=${k}: ${fanOut.geomInteger}`,
  );
}
assert.ok(
  fanOut.geomInteger[5] > fanOut.geomInteger[4],
  `expected terminal k=K fan-out jump above k=K-1: ${fanOut.geomInteger}`,
);
assert.ok(
  fanOut.geomHitRate > fanOut.uniformHitRate,
  `expected geometric fan-out (${fanOut.geomHitRate}) > uniform (${fanOut.uniformHitRate})`,
);

// Independent Lagrangian KKT check on continuous optimal allocation:
// P(k) * F_k^{-(r+1)} must be constant across all k = 0..K.
const contCheck = evaluate(
  'allocateGeometricFanOut({ K: 5, budget: 36, acceptRate: 0.72, powerR: 0.65 }).continuous',
);
const kktValues = contCheck.map((Fk, k) => {
  const pk = k < 5 ? Math.pow(0.72, k) * (1 - 0.72) : Math.pow(0.72, 5);
  return pk * Math.pow(Fk, -(1 + 0.65));
});
for (const val of kktValues) {
  assert.ok(
    Math.abs(val - kktValues[0]) < 1e-12,
    `KKT stationarity violated: ${kktValues.join(', ')}`,
  );
}

// 2. Verify Definition 14 & Theorem 15 Saguaro Sampling:
//    (a) exact lossless target marginal for every C in [0.01, 1.0],
//    (b) strictly increasing residual cache hit rate as C decreases.
const sweep = evaluate('saguaroSweep');
assert.equal(sweep.length, 5);
for (const pt of sweep) {
  assert.ok(
    pt.maxDistributionError < 1e-12,
    `Saguaro Sampling must preserve exact target marginal; C=${pt.C} had err=${pt.maxDistributionError}`,
  );
}
for (let i = 1; i < sweep.length; i += 1) {
  assert.ok(
    sweep[i].residualHitRate > sweep[i - 1].residualHitRate,
    `Expected strictly higher residual hit rate as C drops: ${JSON.stringify(sweep)}`,
  );
}
assert.ok(
  sweep[sweep.length - 1].residualHitRate > 0.9,
  `Expected residual hit rate near 1 as C -> 0, got ${sweep[sweep.length - 1].residualHitRate}`,
);

// 3. Verify Corollary 8 (dominance over SD) & Theorem 17 (critical batch size b* crossover).
const cor8Check = evaluate(`(() => {
  const sd = 3.8 / (1 + 0.45);
  const ssd = ssdBatchSpeedup({ batchSize: 1, pHit: 0.25, eHit: 3.8, eMiss: 3.8, tPrimary: 0.45, tBackup: 0.45 });
  return { sd, ssd };
})()`);
assert.ok(cor8Check.ssd > cor8Check.sd, 'Corollary 8: primary=backup=SD must beat SD whenever pHit > 0');

const batch = evaluate('batchCrossover');
assert.ok(
  batch.criticalBatchSize !== null && batch.criticalBatchSize > 1 && batch.criticalBatchSize < 20,
  `Expected interior critical batch size b* in (1, 20), got ${batch.criticalBatchSize}`,
);
// Before b*, slow backup wins; at and after b*, fast backup wins and still beats SD baseline.
const beforeStar = batch.curve[batch.criticalBatchSize - 2];
const atStar = batch.curve[batch.criticalBatchSize - 1];
const largeB = batch.curve[batch.curve.length - 1];
assert.ok(beforeStar.slowSpeedup >= beforeStar.fastSpeedup, 'before b*, slow backup should dominate');
assert.ok(atStar.fastSpeedup > atStar.slowSpeedup, 'at b*, fast backup must overtake slow backup');
assert.ok(
  largeB.fastSpeedup > batch.sdBaseline * 1.2,
  `at b=20 fast backup (${largeB.fastSpeedup}) should stay > 1.2x SD baseline (${batch.sdBaseline})`,
);

console.log(
  `SSD / Saguaro examples passed: Theorem 12 KKT geometric fan-out (${fanOut.geomInteger.join(',')} hit ${fanOut.geomHitRate} > uniform ${fanOut.uniformHitRate}), `
  + `Saguaro Sampling lossless (err < 1e-12) with monotonic residual hit (${sweep[0].residualHitRate} -> ${sweep[4].residualHitRate}), `
  + `and critical batch crossover b*=${batch.criticalBatchSize} (${largeB.gainOverSdAtBest}x SD at b=20) verified. CPU reference only.`,
);
