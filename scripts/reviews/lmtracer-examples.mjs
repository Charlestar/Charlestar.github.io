// CPU verification suite for the exact JavaScript examples embedded in the LMTracer post.
// Checks stack-aware boundary probe placement & adjacent probe merging (§5.1, Figure 6),
// exact region duration reconstruction from merged composite hashes, 0.8 us vs 13 us overhead
// scaling, and doorbell-assisted double shadow buffering (§5.2) including system-fence ordering,
// backpressure-free overwrite under host stall, and 1 MB ring capacity (> 200 iterations).
// Does not execute CUDA/HIP kernels, globaltimer/s_memtime PTX, or PyTorch Inductor graphs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-27-lmtracer-graph-embedded-gpu-profiling.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: lmtracer-probe-and-shadow-buffer -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one lmtracer-probe-and-shadow-buffer code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'lmtracer-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify stack-aware boundary probe merging & lossless duration reconstruction.
const probeDemo = evaluate('probePlanDemo');
assert.equal(probeDemo.unmergedCountPerLayer, 8, 'expected 8 raw Enter/Exit events for 3 fused kernels');
assert.equal(probeDemo.mergedCountPerLayer, 4, 'probe merging must collapse 8 boundary events into 4 probe kernels');
assert.deepEqual(probeDemo.mergedHashes, [
  'H(+attn|+forward)',
  'H(-attn|+norm)',
  'H(-norm|+mlp)',
  'H(-forward|-mlp)',
]);
assert.deepEqual(probeDemo.reconstructed, {
  attn: 42,
  norm: 11,
  mlp: 58,
  forward: 111,
});
assert.equal(probeDemo.probesPerIter, 256);
assert.equal(probeDemo.lmtracerOverheadPct, 2.88);
assert.equal(probeDemo.cuptiOverheadPct, 46.85);
assert.ok(
  probeDemo.cuptiOverheadPct / probeDemo.lmtracerOverheadPct > 15,
  '0.8 us probe must be > 15x cheaper than 13 us CUPTI instrumentation',
);

// Independent check on nested/non-contiguous region re-entry (e.g., two separate norm regions in one layer).
const reentryCheck = evaluate(`(() => {
  const kernels = [
    { name: 'K1', regions: ['layer', 'norm'] },
    { name: 'K2', regions: ['layer', 'attn'] },
    { name: 'K3', regions: ['layer', 'norm'] },
  ];
  const plan = planBoundaryProbes(kernels);
  const durations = replayRegionDurations(plan.merged, [0, 10, 50, 62]);
  return { mergedCount: plan.merged.length, unmergedCount: plan.unmerged.length, durations };
})()`);
assert.equal(reentryCheck.unmergedCount, 8);
assert.equal(reentryCheck.mergedCount, 4);
assert.deepEqual(reentryCheck.durations, { norm: 22, attn: 40, layer: 62 });

// 2. Verify doorbell-assisted double shadow buffer state machine & 1 MB capacity math.
const bufDemo = evaluate('shadowBufferDemo');
assert.deepEqual(bufDemo, {
  healthyCollected: 12,
  healthyDrops: 0,
  healthyStalls: 0,
  stalledDrops: 4,
  stalledCollectedAfterRecovery: 8,
  stalledGpuStalls: 0,
  capacityRecords: 65536,
  iterationsBufferedIn1MB: 256,
});
assert.ok(bufDemo.iterationsBufferedIn1MB > 200, '1 MB shadow buffer must hold > 200 iterations');

// Independent check that CPU poller catches missing __threadfence_system() ordering violation.
const orderingViolationCaught = evaluate(`(() => {
  const sys = new ShadowBufferSystem(2);
  sys.buffers[0].records.push({ traceHash: 'H0', gpuClockUs: 10 });
  sys.buffers[0].doorbellRung = true; // bug: doorbell rung without fenced = true
  try {
    sys.cpuPollOnce(0);
    return false;
  } catch (err) {
    return err.message.includes('threadfence');
  }
})()`);
assert.equal(orderingViolationCaught, true, 'must detect missing system threadfence before doorbell');

console.log(
  `LMTracer examples passed: boundary probe merging (8 -> 4 probes/layer, 0 loss reconstruction), `
  + `0.8 us vs 13 us overhead (${probeDemo.lmtracerOverheadPct}% vs ${probeDemo.cuptiOverheadPct}%), `
  + `and double shadow buffer (0 stalls, ${bufDemo.iterationsBufferedIn1MB} iters/1MB, fence check) verified. CPU reference only.`,
);
