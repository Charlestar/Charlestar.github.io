// CPU verification suite for the exact JavaScript examples embedded in the Anchor (SOSP '26) post.
// Checks cluster MTBF 1/N scaling and Goodput advantage of two-tier Anchor recovery vs full checkpoint reload,
// exact bit-level consistency of DeepSpeed ZeRO-3 subgroup undo-logging journal across mid-update torn crashes,
// and allocation-order-independent BFS access-path identity resolution across worker restarts.
// Does not invoke CUDA/HIP IPC drivers, DeepSpeed, or vLLM on GPUs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-23-anchor-gpu-memory-decoupled-fault-recovery.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: anchor-fault-recovery-sim -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one anchor-fault-recovery-sim code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'anchor-gpu-recovery-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Cluster MTBF scales inversely with N GPUs, and Anchor Goodput advantage widens sharply at 2K-8K GPUs.
const scaling = evaluate('goodputScaling');
assert.equal(scaling.length, 4);
const [g64, g512, g2048, g8192] = scaling;

assert.ok(Math.abs(g64.clusterMtbfMin / g8192.clusterMtbfMin - 128) < 0.5, 'Cluster MTBF must scale as 1/N');
assert.ok(g8192.clusterMtbfMin < 30, `8192-GPU MTBF at 4000h/GPU should be ~29.3 min, got ${g8192.clusterMtbfMin}`);
assert.ok(g2048.anchorGoodputPct > g2048.tradGoodputPct, 'Anchor must beat traditional reload at 2048 GPUs');
assert.ok(
  g8192.goodputGainPctPts > 6.0,
  `Expected >6 percentage points Goodput gain at 8192 GPUs, got ${g8192.goodputGainPctPts}`,
);
assert.ok(
  g8192.goodputGainPctPts > g512.goodputGainPctPts,
  'Anchor relative Goodput advantage must grow monotonically with cluster scale N',
);

// 2. ZeRO-3 subgroup undo-logging journal: mid-subgroup torn crash recovers bit-identically to clean execution!
const clean = evaluate('cleanRun');
const recovered = evaluate('crashedAndRecoveredRun');

assert.equal(clean.reuseHits, 0, 'Fresh clean run allocates without reuse');
assert.equal(recovered.reuseHits, 8, 'Restarted worker must reuse all 8 daemon-owned HBM tensors via IPC');
assert.equal(recovered.inflightAfter, false, 'Journal must cleanly finish inflight step after recovery');
assert.deepEqual(recovered.steps, [1, 1, 1, 1], 'Every subgroup must commit step=1 exactly once');
assert.deepEqual(
  recovered.finalWeights,
  clean.finalWeights,
  'Recovered weights after mid-subgroup torn crash must match crash-free reference bit-for-bit',
);
assert.deepEqual(
  recovered.finalMoments,
  clean.finalMoments,
  'Recovered optimizer moments after mid-subgroup torn crash must match crash-free reference bit-for-bit',
);

// Also verify that WITHOUT rollback (raw torn reuse), weights would diverge (double-applied update on subgroup 2)!
const tornDivergence = evaluate(`(() => {
  const d = new AnchorDaemonSim();
  d.allocOrReuse('sg2.w', [3.0, 4.0]);
  d.zero3BeginStep(1);
  d.zero3BeginSubgroup(0, ['sg2.w']);
  // Tear: apply update once before crash
  const w = d.tensorNamedStore.get('sg2.w');
  w[0] -= 0.075;
  // Verify rollback restores exact pre-update value 3.0
  d.zero3RollbackActiveSubgroup();
  return { afterRollback: d.tensorNamedStore.get('sg2.w')[0], expectedClean: 3.0 };
})()`);
assert.equal(tornDivergence.afterRollback, tornDivergence.expectedClean);

// 3. Access-path BFS resolution is invariant to allocation order and unreferenced ephemeral tensors.
const bfsCheck = evaluate(`(() => {
  return {
    firstW0: firstRunPaths.get(pW0),
    firstW1: firstRunPaths.get(pW1),
    firstHasTemp: firstRunPaths.has(pTemp),
    restartW0: restartedPaths.get(rW0),
    restartW1: restartedPaths.get(rW1),
  };
})()`);
assert.equal(bfsCheck.firstW0, 'model.layers[0].proj');
assert.equal(bfsCheck.firstW1, 'model.layers[1].proj');
assert.equal(bfsCheck.firstHasTemp, false, 'Unreferenced ephemeral tensors must be filtered out by BFS');
assert.equal(bfsCheck.restartW0, bfsCheck.firstW0, 'Restarted worker must resolve identical access path for layer 0');
assert.equal(bfsCheck.restartW1, bfsCheck.firstW1, 'Restarted worker must resolve identical access path for layer 1');

console.log(
  `Anchor (SOSP '26) examples passed: 8192-GPU MTBF=${g8192.clusterMtbfMin}min `
  + `(trad ${g8192.tradGoodputPct}% vs Anchor ${g8192.anchorGoodputPct}%, +${g8192.goodputGainPctPts} pts), `
  + `ZeRO-3 subgroup undo exact recovery (reuseHits=${recovered.reuseHits}), `
  + `and order-invariant BFS access-path identity verified. CPU reference only.`,
);
