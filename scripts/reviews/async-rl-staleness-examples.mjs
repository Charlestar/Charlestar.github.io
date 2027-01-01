// CPU verification suite for the exact JavaScript examples embedded in the Async RL Post-Training post.
// Checks heavy-tailed synchronous rollout bubble utilization vs decoupled streaming async throughput,
// AReaL staleness admission bound floor((N_r - 1)/B) <= i + eta & Little's Law minimum eta sizing,
// StaleFlow virtual staleness buffer Reserve/Occupy/Consume invariant (vTraj + eta >= vBuf),
// and Naive PPO gradient freeze vs Decoupled PPO active trust-region gradient under stale behavior policy.
// Does not run veRL, AReaL, slime, SGLang, vLLM, or multi-GPU RL training.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-10-01-asynchronous-rl-post-training-areal-verl-slime.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: async-rl-staleness-sim -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one async-rl-staleness-sim code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'async-rl-staleness-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Heavy-tailed rollout bubble vs decoupled async streaming speedup
const sim = evaluate('throughputSim');
assert.ok(sim.lengthRatioMeanOverMax < 0.25, `Expected severe heavy-tail mean/max ratio, got ${sim.lengthRatioMeanOverMax}`);
assert.ok(sim.syncRolloutUtil < 0.20, `Expected low sync rollout GPU utilization under tail skew, got ${sim.syncRolloutUtil}`);
assert.ok(sim.asyncSpeedup > 3.0, `Expected large theoretical async speedup under 16x tail skew, got ${sim.asyncSpeedup}`);
assert.ok(sim.asyncStepSec < sim.syncStepSec, 'Decoupled async step time must be strictly shorter than sync');

// 2. Little's Law minimum staleness & AReaL admission inequality boundary
const minEta = evaluate('minEtaNeeded');
assert.equal(minEta, 4, 'avgTrajectorySec=45s / trainStepSec=10s -> ceil(4.5)-1 = 4');
assert.equal(evaluate('admitLastAllowed'), true, 'N_r=1280 must be admitted for i=5, B=128, eta=4');
assert.equal(evaluate('admitFirstBlocked'), false, 'N_r=1281 must be rejected for i=5, B=128, eta=4');

// Verify eta=0 collapses strictly to synchronous batch barrier (at most B trajectories per step i=0)
assert.equal(evaluate('arealCanAdmit(128, 128, 0, 0)'), true);
assert.equal(evaluate('arealCanAdmit(129, 128, 0, 0)'), false);

// 3. StaleFlow virtual staleness buffer: compliant mixed-version consumption succeeds,
// while over-stale reservation exceeding (eta+1)*batchSize is rejected.
const sfOk = evaluate('staleFlowRes');
assert.equal(sfOk.ok, true);
assert.equal(sfOk.consumedVersion, 1);

const sfReject = evaluate(`simulateStaleFlowBuffer({
  batchSize: 2,
  eta: 1,
  events: [
    { op: 'RESERVE', id: 'a1', vTraj: 0 },
    { op: 'RESERVE', id: 'a2', vTraj: 0 },
    { op: 'RESERVE', id: 'a3', vTraj: 0 }, // vBuf=1 only holds 2 entries for vTraj=0, eta=1 -> must reject!
  ],
})`);
assert.equal(sfReject.ok, false, 'StaleFlow buffer must reject reservation that would violate vTraj + eta >= vBuf');

// 4. Decoupled PPO vs Naive PPO gradient stability under stale behavior policy
const stale = evaluate('stalePositiveAdv');
assert.ok(stale.rBehav > 1.64 && stale.rBehav < 1.65, `Expected exp(0.5) ≈ 1.6487, got ${stale.rBehav}`);
assert.equal(stale.rProx, 1, 'At update start (theta == prox), trust-region ratio u^prox must be identically 1');
assert.equal(stale.naiveGrad, 0, 'Naive PPO must freeze positive-advantage gradient when pi_prox/pi_behav > 1+eps');
assert.ok(
  Math.abs(stale.decoupledGrad - Math.exp(0.5)) < 1e-3,
  `Decoupled PPO must preserve importance-weighted gradient exp(0.5)≈1.6487, got ${stale.decoupledGrad}`,
);

// 5. Zero-staleness equivalence: when pi_prox === pi_behav, Decoupled PPO equals Naive PPO exactly
const sync = evaluate('syncBaseline');
assert.equal(sync.isWeight, 1);
assert.equal(sync.naiveObj, sync.decoupledObj);
assert.equal(sync.naiveGrad, sync.decoupledGrad);

// Also verify IS cap limits extreme drift variance when pi_prox / pi_behav is huge
const capped = evaluate(`evalGradients({
  logPiTheta: -0.2,
  logPiProx: -0.2,
  logPiBehav: -2.2, // exp(2.0) ≈ 7.389
  advantage: 1.0,
  eps: 0.2,
  isCap: 2.0,
})`);
assert.equal(capped.isWeight, 2.0);
assert.equal(capped.decoupledGrad, 2.0);

console.log(
  `Async RL Staleness examples passed: syncRolloutUtil=${sim.syncRolloutUtil} `
  + `(sync ${sim.syncStepSec}s vs async ${sim.asyncStepSec}s, ${sim.asyncSpeedup}x), `
  + `minEta=${minEta}, AReaL/StaleFlow admission bounds, and Decoupled PPO grad `
  + `(${stale.decoupledGrad} vs naive ${stale.naiveGrad}) verified. CPU reference only.`,
);
