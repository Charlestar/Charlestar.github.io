// CPU verification suite for the exact JavaScript examples embedded in the MPK Megakernel post.
// Checks SM static worker/scheduler CTA partitioning & 32 KB paged SMEM (Table 1), non-persistent
// tail-wave SM waste, tGraph predecessor/successor event fusion & Algorithm 1 BFS linearization
// (contiguous event task ranges), deadlock-free hybrid JIT/AOT event-driven execution with
// fine-grained compute-communication overlap, HBM intermediate activation savings, and the
// latency vs batch-size Roofline/bubble/scheduler-tax tradeoff crossover.
// Does not execute CUDA persistent kernels, TMA async copies, or NVSHMEM device transfers.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-11-03-mirage-persistent-kernel-mpk-megakernel.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: mpk-megakernel-runtime-sim -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one mpk-megakernel-runtime-sim code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'mpk-megakernel-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify Table 1 SM partitioning, 32 KB paged SMEM, and non-persistent tail-wave waste.
const part = evaluate('partitionDemo');
assert.deepEqual(part.gpus, [
  { gpu: 'A100', totalSms: 108, workerSms: 104, schedulerWarps: 16, pagesPerSm: 5, schedulerTaxPct: 3.7 },
  { gpu: 'H100', totalSms: 132, workerSms: 128, schedulerWarps: 16, pagesPerSm: 7, schedulerTaxPct: 3.03 },
  { gpu: 'B200', totalSms: 148, workerSms: 144, schedulerWarps: 16, pagesPerSm: 7, schedulerTaxPct: 2.7 },
]);
assert.deepEqual(part.b200DownProjTail, {
  waves: 4,
  activeLastWave: 68,
  idleSmsLastWave: 80,
});

// 2. Verify tGraph event fusion, Algorithm 1 BFS contiguous linearization, and deadlock-free overlap.
const tg = evaluate('tgraphDemo');
assert.equal(tg.rawEventCount, 7, 'raw fine-grained graph should start with 7 events');
assert.equal(tg.fusedEventCount, 6, 'predecessor-set fusion must merge e_norm0 and e_norm1 into 1 event');
assert.deepEqual(tg.fineSim, {
  completed: 10,
  deadlockFree: true,
  depsValid: true,
  orderedCount: 10,
  makespanUs: 54.7,
  ar0StartUs: 12.1,
  mmLastFinishUs: 36.6,
});
assert.deepEqual(tg.coarseSim, {
  completed: 10,
  deadlockFree: true,
  depsValid: true,
  orderedCount: 10,
  makespanUs: 66.7,
  ar0StartUs: 38.1,
  mmLastFinishUs: 36.6,
});
assert.equal(tg.overlappedCommStartedBeforeAllMmDone, true);
assert.equal(tg.overlapSpeedup, 1.219);

// Independent check: verify successor-set fusion & contiguous ranges under Algorithm 1.
const succFusionCheck = evaluate(`(() => {
  const tasks = [
    { id: 'A0', kind: 'compute', launch: 'AOT', durUs: 5 },
    { id: 'A1', kind: 'compute', launch: 'AOT', durUs: 7 },
    { id: 'O0', kind: 'compute', launch: 'AOT', durUs: 6 },
    { id: 'O1', kind: 'compute', launch: 'AOT', durUs: 6 },
  ];
  const rawEvents = [
    { id: 'e0', inTasks: [], outTasks: ['A0', 'A1'] },
    { id: 'e1', inTasks: ['A0'], outTasks: ['O0', 'O1'] },
    { id: 'e2', inTasks: ['A1'], outTasks: ['O0', 'O1'] },
  ];
  const fused = fuseEvents(rawEvents);
  const lin = linearizeTGraph(tasks, fused);
  let allContiguous = true;
  for (const ev of fused) {
    const r = lin.eventRanges[ev.id];
    const sliceIds = lin.orderedTasks.slice(r.first, r.last).map(t => t.id).sort();
    if (JSON.stringify(sliceIds) !== JSON.stringify([...ev.outTasks].sort())) {
      allContiguous = false;
    }
  }
  return { fusedCount: fused.length, allContiguous, triggerNeeded: lin.eventRanges[fused[1].id].triggerNeeded };
})()`);
assert.deepEqual(succFusionCheck, {
  fusedCount: 2,
  allContiguous: true,
  triggerNeeded: 2,
});

// 3. Verify HBM intermediate activation traffic savings across batch sizes.
const hbm = evaluate('hbmTrafficDemo');
assert.deepEqual(hbm, [
  { batchSize: 1, unfusedKB: 273, fusedKB: 32, savedPct: 88.3 },
  { batchSize: 16, unfusedKB: 4368, fusedKB: 512, savedPct: 88.3 },
  { batchSize: 128, unfusedKB: 34944, fusedKB: 4096, savedPct: 88.3 },
]);

// 4. Verify latency vs batch-size tradeoff boundary (small-batch speedup -> compute-bound crossover < 1.0).
const tradeoff = evaluate('batchTradeoffDemo');
const byBatch = new Map(tradeoff.map(r => [r.batchSize, r]));
assert.equal(byBatch.get(1).regime, 'memory-bound');
assert.equal(byBatch.get(1).cudaGraphMs, 6.807);
assert.equal(byBatch.get(1).mpkMs, 5.767);
assert.equal(byBatch.get(1).mpkSpeedup, 1.18);
assert.equal(byBatch.get(256).regime, 'compute-bound');
assert.equal(byBatch.get(256).mpkSpeedup, 1.142);
assert.equal(byBatch.get(512).mpkSpeedup, 1.057);
assert.equal(byBatch.get(1024).mpkSpeedup, 1.013);
assert.equal(byBatch.get(2048).mpkSpeedup, 0.992);
assert.ok(
  byBatch.get(2048).mpkSpeedup < 1.0 && byBatch.get(1024).mpkSpeedup > 1.0,
  'crossover where 4-SM scheduler tax outweighs eliminated launch bubbles must lie between B=1024 and B=2048',
);

console.log(
  `MPK Megakernel examples passed: SM partitioning (A100/H100/B200), tGraph fusion+linearization `
  + `(AR0 @ ${tg.fineSim.ar0StartUs}us vs MM done @ ${tg.fineSim.mmLastFinishUs}us, `
  + `${tg.coarseSim.makespanUs}us -> ${tg.fineSim.makespanUs}us = ${tg.overlapSpeedup}x), `
  + `HBM savings (${hbm[0].savedPct}%), and batch-size crossover (B=1 ${byBatch.get(1).mpkSpeedup}x -> `
  + `B=1024 ${byBatch.get(1024).mpkSpeedup}x -> B=2048 ${byBatch.get(2048).mpkSpeedup}x) verified. CPU reference only.`,
);
