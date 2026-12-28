// CPU verification suite for the exact JavaScript examples embedded in the VeXact RL TIM post.
// Checks Recomputation KL blindness at weight-sync (K3 == 0 despite |delta| = 0.95),
// zero-centered loss contribution skew C(r), r_Train * r_corr == r_Rollout identity,
// VeXact zero-mismatch exact equivalence across all three modes, and TIS + r_corr sequence rejection.
// Does not run VeRL, FSDP, vLLM, or multi-GPU RL training.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-13-vexact-rl-training-inference-mismatch.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: vexact-tim-diagnostics -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one vexact-tim-diagnostics code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'vexact-tim-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Scenario A: Right after weight sync (theta == theta_old), Recomputation K3 is 0 (blind!),
// while Bypass K3, r_corr K3, and zero-centered contribution skew are strictly non-zero.
const step0 = evaluate('step0Blindness');
assert.equal(step0.k3RecompMean, 0, 'Recomputation K3 must be identically 0 right after weight sync');
assert.ok(step0.k3BypassMean > 0.08, `Expected non-zero Bypass K3 under |delta|=0.95, got ${step0.k3BypassMean}`);
assert.ok(step0.k3CorrSum > 0.3, `Expected substantial r_corr K3 sum, got ${step0.k3CorrSum}`);
assert.notEqual(step0.skewDiffSum, 0, 'Zero-centered loss contribution must skew between train and rollout denominators');

// 2. Scenario B: Under VeXact zero-mismatch (delta_t === 0 everywhere),
// Recomputation, Bypass, and TIS+SRS losses coincide identically, with 0 skew and 0 r_corr K3.
const vexact = evaluate('vexactAligned');
assert.equal(vexact.k3CorrSum, 0);
assert.equal(vexact.sequenceAccepted, true);
assert.equal(vexact.skewDiffSum, 0);
assert.equal(vexact.recompLoss, vexact.bypassLoss);
assert.equal(vexact.recompLoss, vexact.tisSrsLoss);

// 3. Scenario C: Trajectory with large cumulative TIM drift is cleanly rejected (tisSrsLoss === 0).
const rejected = evaluate('severeDriftRejected');
assert.equal(rejected.sequenceAccepted, false);
assert.equal(rejected.tisSrsLoss, 0);
assert.ok(rejected.k3CorrSum > 0.25);

// 4. Scenario D: Positive TIM spike (delta = +0.95 => r_corr ≈ 2.59 > tauTok = 1.5) inside an accepted sequence
// triggers Token-level TIS truncation (truncatedTokens === 1) and damps loss relative to uncapped IS weighting.
const posSpike = evaluate('positiveSpikeClipped');
assert.equal(posSpike.sequenceAccepted, true);
assert.equal(posSpike.truncatedTokens, 1);
assert.ok(
  Math.abs(posSpike.tisSrsLoss) < Math.abs(posSpike.uncappedIsLoss),
  `TIS tauTok truncation must damp positive spike loss: tisSrsLoss=${posSpike.tisSrsLoss}, uncapped=${posSpike.uncappedIsLoss}`,
);

// 5. Verify algebraic identity Eq. (3) & §4.2:
// When unclipped and r_corr <= tauTok, TIS on unclipped surrogate r_ppo^train * r_corr === r_ppo^rollout!
const identityCheck = evaluate(`(() => {
  // Small delta and small policy update so neither PPO clip (eps=0.5) nor tauTok (2.0) saturates:
  const rOld = [-0.40, -0.50, -0.35];
  const tOld = [-0.36, -0.55, -0.32]; // small non-zero TIM
  const tCur = [-0.34, -0.52, -0.33]; // small policy step within clip window
  const a = [1.0, -0.8, 0.5];
  const res = diagnoseTrajectory({
    rolloutOldLogProbs: rOld,
    trainerOldLogProbs: tOld,
    trainerCurrLogProbs: tCur,
    advantages: a,
    tauTok: 2.0,
    tauSeq: 1.0,
    eps: 0.5,
  });
  return res;
})()`);
assert.equal(identityCheck.sequenceAccepted, true);
assert.equal(identityCheck.truncatedTokens, 0);
assert.ok(
  Math.abs(identityCheck.tisSrsLoss - identityCheck.bypassLoss) < 1e-5,
  `Unclipped TIS must algebraically recover rollout-denominator PPO objective: ${identityCheck.tisSrsLoss} vs ${identityCheck.bypassLoss}`,
);

// Also verify outlier token truncation caps extreme positive TIM spike (delta = +1.0 => exp(1) = 2.718 > tauTok = 1.5).
const spikeTruncation = evaluate(`diagnoseTrajectory({
  rolloutOldLogProbs: [-1.50],
  trainerOldLogProbs: [-0.50], // delta = +1.0 => r_corr = e ≈ 2.71828
  trainerCurrLogProbs: [-0.48],
  advantages: [1.0],
  tauTok: 1.5,
  tauSeq: 5.0,
  eps: 0.2,
})`);
const uncappedLoss = spikeTruncation.recompLoss * Math.E;
assert.equal(spikeTruncation.truncatedTokens, 1);
assert.ok(
  Math.abs(spikeTruncation.tisSrsLoss) < Math.abs(uncappedLoss),
  'TIS tauTok truncation must cap extreme positive r_corr weight spikes',
);

console.log(
  `VeXact RL TIM examples passed: Recomputation K3 blindness (0 vs ${step0.k3CorrSum}), `
  + `VeXact 3-mode exact alignment (${vexact.recompLoss}), positive-spike TIS truncation `
  + `(${posSpike.uncappedIsLoss} -> ${posSpike.tisSrsLoss}), unclipped TIS algebraic recovery, `
  + 'and sequence rejection verified. CPU reference only.',
);
