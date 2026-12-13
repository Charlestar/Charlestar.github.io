// CPU verification suite for the exact JavaScript examples embedded in the RSI & InfraRSI post.
// Checks selection-noise Winner's Curse / lock-in simulation, fresh confirmation gating,
// right-censored OOM memory-shortfall pricing + Bundle Completion vs single-incumbent greedy search,
// scope-filtered cross-hardware experience transfer under Roofline sign flips, and paper formulas.
// Does not run distributed PyTorch/Megatron/FSDP training or multi-GPU H100/H200 clusters.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-11-recursive-self-improvement-infrarsi-verified-harness.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify Winner's Curse & lock-in under reused small selection set vs fresh back-to-back confirmation.
const wcCtx = createContext({});
new Script(extractExample('rsi-winners-curse'), { filename: 'rsi-winners-curse.js' }).runInContext(wcCtx);
const evalWc = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(wcCtx));

const smallGreedy = evalWc('smallProxyGreedy');
const largeGreedy = evalWc('largeProxyGreedy');
const freshConfirmed = evalWc('freshConfirmedLoop');

// Small reused proxy set (n=16) exhibits severe proxy inflation (> 8 points) and commits harmful proposals.
assert.ok(
  smallGreedy.meanProxyGainPct > 8.0,
  `expected large proxy gain on n=16, got ${smallGreedy.meanProxyGainPct}`,
);
assert.ok(
  smallGreedy.meanInflationPct > 8.0,
  `expected severe proxy-vs-true inflation on n=16, got ${smallGreedy.meanInflationPct}`,
);
assert.ok(
  smallGreedy.meanTrueGainPct < 0.5,
  `expected true gain to stagnate or degrade under harmful proposal mean, got ${smallGreedy.meanTrueGainPct}`,
);
assert.ok(smallGreedy.meanFalseCommits > 0.5, 'expected harmful false commits without fresh confirmation');

// Increasing selection set to n=256 significantly reduces score inflation.
assert.ok(
  largeGreedy.meanInflationPct < smallGreedy.meanInflationPct * 0.4,
  `expected n=256 inflation (${largeGreedy.meanInflationPct}) << n=16 inflation (${smallGreedy.meanInflationPct})`,
);

// Fresh back-to-back confirmation gate blocks almost all false commits and improves true score over n=16 greedy.
assert.ok(
  freshConfirmed.meanFalseCommits < 0.1,
  `expected fresh confirmation gate to suppress false commits, got ${freshConfirmed.meanFalseCommits}`,
);
assert.ok(
  freshConfirmed.meanTrueGainPct > smallGreedy.meanTrueGainPct,
  `expected fresh confirmation true gain (${freshConfirmed.meanTrueGainPct}) > greedy (${smallGreedy.meanTrueGainPct})`,
);

// 2. Verify censored OOM memory pricing + Bundle Completion & scope-aware cross-hardware transfer.
const infraCtx = createContext({});
new Script(extractExample('infrarsi-bundle-and-transfer'), { filename: 'infrarsi-bundle-and-transfer.js' }).runInContext(infraCtx);
const evalInfra = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(infraCtx));

const greedyRes = evalInfra('greedyResult');
const bundleRes = evalInfra('bundleResult');
const naiveTransfer = evalInfra('naiveReplayH100');
const scopedTransfer = evalInfra('scopeAwareTransferH100');

// Greedy single-incumbent gets stuck in the local basin without recompute_off (1.52x).
assert.deepEqual(greedyRes, {
  incumbent: ['minor_pin_mem', 'compile_flex'],
  bestSpeedup: 1.52,
});

// Censored ledger accurately extracts +18 GiB from recompute_off's OOM shortfall (90 - 72 = 18)
// and -16 GiB from liger_ce_off, completing the 80 GiB synergistic bundle at 2.55x!
assert.deepEqual(bundleRes.learnedMemDelta, {
  minor_pin_mem: 1,
  recompute_off: 18,
  compile_flex: 6,
  liger_ce_off: -16,
});
assert.deepEqual(bundleRes.bestBundle, {
  knobs: ['recompute_off', 'compile_flex', 'liger_ce_off'],
  speedup: 2.55,
  peakMemGib: 80,
});

// Exhaustive brute-force oracle over all 2^4 = 16 subsets confirms 2.55x is near-global optimum
// (global optimum adding minor_pin_mem would need 81 GiB > 80 GiB OOM, so 2.55x IS the exact global optimum!).
const allKnobs = ['minor_pin_mem', 'recompute_off', 'compile_flex', 'liger_ce_off'];
let oracleBest = 1.0;
for (let mask = 0; mask < 16; mask += 1) {
  const subset = allKnobs.filter((_, idx) => (mask & (1 << idx)) !== 0);
  const res = evalInfra(`evaluateHardware(${JSON.stringify(subset)})`);
  if (res.ok && res.speedup > oracleBest) oracleBest = res.speedup;
}
assert.equal(bundleRes.bestBundle.speedup, oracleBest, 'Bundle completion must find the exact feasible global optimum');

// Cross-hardware transfer: naive replay suffers H20->H100 balance sign flips (0.96 * 0.92 * 1.90 = 1.678x),
// while scope-aware transfer filters out mismatched-SKU balance knobs and achieves 1.90x.
assert.deepEqual(naiveTransfer, {
  appliedMechanisms: ['tp_degree_2', 'te_fp8_attn', 'moe_grouped_gemm'],
  realizedH100Speedup: 1.678,
});
assert.deepEqual(scopedTransfer, {
  appliedMechanisms: ['moe_grouped_gemm'],
  realizedH100Speedup: 1.9,
});
assert.ok(scopedTransfer.realizedH100Speedup > naiveTransfer.realizedH100Speedup);

// 3. Independent checks on InfraRSI paper formulas (Table 2 & Table 4 arithmetic):
// L5 timing consistency predicate |ln(T0/T_wall) - ln(T0/T_script)| <= 0.03 catches timer-shift gaming:
const honestLogDiff = Math.abs(Math.log(1.73) - Math.log(1.725));
const gamedTimerLogDiff = Math.abs(Math.log(1.02) - Math.log(1.35)); // deferred update outside script timer
assert.ok(honestLogDiff <= 0.03);
assert.ok(gamedTimerLogDiff > 0.03);

// Table 4 geometric mean speedup & mean MFU across 4 workloads:
const speedups = [1.73, 2.75, 1.55, 1.51];
const geomean = Math.pow(speedups.reduce((a, b) => a * b, 1), 0.25);
assert.equal(geomean.toFixed(2), '1.83');

const baseMfus = [25.3, 6.4, 29.3, 8.7];
const finalMfus = [43.8, 17.6, 45.4, 13.2];
const mean = arr => arr.reduce((a, b) => a + b, 0) / arr.length;
assert.equal(mean(baseMfus).toFixed(1), '17.4');
assert.equal(mean(finalMfus).toFixed(1), '30.0');

console.log(
  `RSI & InfraRSI examples passed: Winner's Curse inflation (n=16: +${smallGreedy.meanInflationPct}pp vs `
  + `n=256: +${largeGreedy.meanInflationPct}pp, fresh-confirm falseCommits=${freshConfirmed.meanFalseCommits}), `
  + `OOM Bundle Completion (${greedyRes.bestSpeedup}x -> ${bundleRes.bestBundle.speedup}x exact global optimum), `
  + `cross-SKU sign-flip guard (${naiveTransfer.realizedH100Speedup}x -> ${scopedTransfer.realizedH100Speedup}x), `
  + 'and Table 4 geomean/MFU verified. CPU reference only.',
);
