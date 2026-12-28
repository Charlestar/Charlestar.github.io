// CPU verification suite for the exact JavaScript examples embedded in the StreamEP post.
// Checks TBO steady-state bound (§2.2 Eq. 1), barrier straggler penalty vs streaming overlap,
// FLFS livelock under continuous new arrivals, MTFS orphan fragmentation, and Algorithm 1
// Defragmenting Scheduler with decayed lookahead + B-step drained history.
// Does not run multi-node NCCL, L40S/A100 GPUs, or StreamInfer CUDA kernels.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-18-streamep-barrier-free-moe-decoding.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: streamep-barrier-and-scheduler -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one streamep-barrier-and-scheduler code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'streamep-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify TBO bound Eq. (1): when M_max = 12 ms and C = 4 ms (75% comm share),
// Barrier EP = 128 / 16 = 8 tok/ms; Ideal TBO <= 128 / 12 = 10.67 tok/ms (1 + C/M = 1.33x);
// Idealized StreamEP jitter-absorbed upper-bound model reaches 128 / max(4, 3.5625) = 32 tok/ms (4.0x).
const cmp = evaluate('paradigmComparison');
assert.deepEqual(cmp, {
  barrierThroughput: 8,
  idealTboThroughput: 10.67,
  streamThroughput: 32,
  idealTboGainOverBarrier: 1.33,
  streamGainOverBarrier: 4,
  meanCommMs: 3.5625,
  maxCommMs: 12,
});

// Verify TBO formula identity across communication-bound and compute-bound regimes.
for (const [C, M] of [[4, 12], [5, 5], [10, 2], [2, 18]]) {
  const res = evaluate(`compareEpParadigms({ microBatchTokens: 100, computeMs: ${C}, peerTransferMs: [${M}, ${M}] })`);
  const expectedTboGain = (C + M) / Math.max(C, M);
  assert.ok(Math.abs(res.idealTboGainOverBarrier - Number(expectedTboGain.toFixed(2))) <= 0.01);
}

// 2. Verify FLFS livelock, MTFS orphan fragmentation, and Algorithm 1 Defragmenting Scheduler consolidation.
const flfs = evaluate('flfsSim');
const mtfs = evaluate('mtfsSim');
const defrag = evaluate('defragSim');

// Under continuous stage-0 arrivals, FLFS perpetually serves shallow stages and completes 0 deep tokens!
assert.equal(flfs.completedTokens, 0, 'FLFS must exhibit livelock when new tokens arrive every step at stage 0');
assert.equal(flfs.meanBatchSize, 2.4);

// MTFS greedily pushes stage 4 (28) first and leaves stage 3 (18) orphaned behind, completing only 28 tokens.
assert.deepEqual(mtfs, {
  policy: 'MTFS',
  completedTokens: 28,
  meanBatchSize: 22,
  remainingQueues: [6, 0, 0, 0, 18, 18, 0, 0],
});

// Algorithm 1 Defragmenting Scheduler uses Q[4] lookahead at step 0 to coalesce stage-3 (18) + stage-4 (28) = 46 tokens
// to completion, then uses drained history D_i at steps 7-9 to pull new stage-0 arrivals into stage 2 (16 + 6 = 22).
assert.deepEqual(defrag, {
  policy: 'DEFRAG',
  completedTokens: 46,
  meanBatchSize: 24.6,
  remainingQueues: [2, 0, 22, 0, 0, 0, 0, 0],
});

// 3. Verify the crucial role of recently drained history D_i in Algorithm 1:
// Suppose stage 4 was JUST drained (36 tokens 1 step ago, so queues[4] == 0 right now, D_1[4] == 36),
// while stage 3 has 15 tokens chasing that wave and stage 0 has 18 unrelated new tokens (with empty stages 1..2).
// MTFS picks stage 0 (18 > 15), leaving stage 3 orphaned behind the moving wave!
// DEFRAG sees D_1[4] == 36 at k=1 lookahead (15 + 36 * 0.7 = 40.2 > 18), keeping stage 3 attached to the main wave!
const historyEffect = evaluate(`(() => {
  const queues = [18, 0, 0, 15, 0, 0, 0, 0];
  const emptyHistory = [new Array(8).fill(0)];
  const activeWaveHistory = [[0, 0, 0, 0, 36, 0, 0, 0]]; // stage 4 just drained 36 tokens!
  return {
    mtfsChoice: pickQueueToExecute('MTFS', queues, activeWaveHistory),
    defragWithoutHistory: pickQueueToExecute('DEFRAG', queues, emptyHistory),
    defragWithHistory: pickQueueToExecute('DEFRAG', queues, activeWaveHistory),
  };
})()`);

assert.equal(historyEffect.mtfsChoice, 0, 'MTFS jumps to stage 0 and orphans stage 3');
assert.equal(historyEffect.defragWithoutHistory, 0, 'Without drained history D_i, stage 4 looks cold');
assert.equal(historyEffect.defragWithHistory, 3, 'With drained history D_i, DEFRAG consolidates stage 3 into the active wave');

console.log(
  `StreamEP examples passed: TBO Eq. (1) ceiling (1.33x at 75% comm share), FLFS livelock (0 completed) vs `
  + `MTFS fragmentation (${mtfs.completedTokens} completed) vs DEFRAG wave completion (${defrag.completedTokens} tokens), `
  + 'and drained-history consolidation verified. CPU reference only.',
);
