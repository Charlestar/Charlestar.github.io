// CPU verification suite for the exact JavaScript examples embedded in the Native FP4 Pretraining post.
// Checks E2M1 small-gradient RTN zero-underflow bias vs unbiased SR (with Quartet II 16/17 E4M3 guard),
// Gaussian N(0,1) MSE ordering across RTN+4/6 < RTN < MS-EDEN << SR (>2x MSE reduction vs SR) and MS-EDEN
// unbiasedness, Sylvester Hadamard H_16 L2 norm preservation & outlier kurtosis/crest collapse, UFP4 Eq. (2)
// geometric Shrinkage Bias (-0.125 at q=2, -0.25 at q=4 for E2M1 vs 0 for uniform E1M2), and TetraJet-v2
// OsciReset zero-jump damping of boundary weight oscillation.
// Does not run Blackwell FP4 Tensor Core GEMMs or multi-trillion-token LLM training.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-11-13-fp4-native-pretraining-quartet-tetrajet.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: fp4-pretraining-verification -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one fp4-pretraining-verification code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'fp4-pretraining-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify small-gradient RTN zero-bias vs unbiased SR & MS-EDEN MSE reduction.
const rd = evaluate('roundingDemo');

assert.equal(rd.trueSmallGrad, 0.18);
assert.equal(rd.rtnSmallGradMean, 0, 'deterministic E2M1 RTN must underflow all 0.18 small gradients to 0');
assert.ok(
  Math.abs(rd.srSmallGradMean - 0.18) < 0.005,
  `unbiased SR mean over 4000 trials must track 0.18 closely, got ${rd.srSmallGradMean}`,
);
assert.equal(rd.srSmallGradMean, 0.1813);
assert.ok(
  rd.srMaxNormalizedMag <= 6.0,
  `16/17 E4M3 guard must prevent any SR clipping above 6.0, got ${rd.srMaxNormalizedMag}`,
);
assert.equal(rd.srMaxNormalizedMag, 5.6471);

// Verify exact Gaussian N(0,1) MSE hierarchy: RTN+4/6 < RTN < MS-EDEN << SR (>2x better than SR)
assert.equal(rd.mseRtn46_e3, 7.84);
assert.equal(rd.mseRtn_e3, 9.33);
assert.equal(rd.mseMsEden_e3, 10.04);
assert.equal(rd.mseSr_e3, 22.15);
assert.equal(rd.srOverMsEdenMseRatio, 2.2);
assert.ok(
  rd.mseRtn46_e3 < rd.mseRtn_e3 && rd.mseRtn_e3 < rd.mseMsEden_e3 && rd.mseMsEden_e3 * 2 < rd.mseSr_e3,
  `unexpected MSE ordering: ${JSON.stringify(rd)}`,
);
assert.equal(rd.msEdenRelBias600, 0.0036);
assert.ok(rd.msEdenRelBias600 < 0.01, `MS-EDEN relative bias too high: ${rd.msEdenRelBias600}`);

// Independent worst-case check of Quartet II's 16/17 E4M3 rounding guard (E4M3 midpoint 1.0625 -> 1.0)
const guardCheck = evaluate(`(() => {
  const rng = createRng(99);
  // Block 0 sets sGlobal = 1.0 (amax = 6 * 16/17 * 448); Block 1 has bMax chosen right below midpoint 1.0625 * 6 * 16/17
  const g16 = 6 * (16 / 17);
  const b0 = [g16 * 448, ...new Array(15).fill(0)];
  const b1 = [1.0624 * g16, ...new Array(15).fill(0.1)];
  const { maxNormMag } = quantizeNVFP4_SR([...b0, ...b1], rng);
  return { maxNormMag };
})()`);
assert.ok(
  guardCheck.maxNormMag <= 6.0 + 1e-12 && guardCheck.maxNormMag > 5.99,
  `worst-case E4M3 downward scale rounding with 16/17 guard must stay <= 6.0, got ${guardCheck.maxNormMag}`,
);

// 2. Verify Hadamard orthogonality, kurtosis/crest collapse, and UFP4 geometric Shrinkage Bias.
const hs = evaluate('hadamardAndShrinkageDemo');

assert.equal(hs.l2Diff, 0, 'orthonormal Hadamard transform must preserve Euclidean norm exactly');
assert.equal(hs.rawKurtosis, 10.78);
assert.equal(hs.rhtKurtosis, -0.74);
assert.ok(hs.rawKurtosis > 10 && hs.rhtKurtosis < 0, 'Hadamard rotation must collapse outlier excess kurtosis');
assert.equal(hs.rawCrestFactor, 3.98);
assert.equal(hs.rhtCrestFactor, 1.15);
assert.ok(hs.rhtCrestFactor < hs.rawCrestFactor / 3);

// Independent check that H^T H = I (exact round-trip inverseHadamard(hadamardTransform(v)))
const orthCheck = evaluate(`(() => {
  const v = [12.0, -3.5, 0.7, 2.2, -1.1, 0.4, 5.5, -0.9, 1.8, -2.6, 0.3, 4.1, -0.5, 2.9, -1.7, 0.8];
  const s = [1, -1, 1, -1, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1, 1, -1];
  const rt = inverseHadamard(hadamardTransform(v, s), s);
  return Math.max(...v.map((x, i) => Math.abs(x - rt[i])));
})()`);
assert.ok(orthCheck < 1e-12, `Hadamard round-trip orthogonality error too large: ${orthCheck}`);

// Verify UFP4 Eq. (2) Shrinkage Bias on E2M1 vs uniform E1M2
assert.equal(hs.e2m1BiasAt2, -0.125, 'E2M1 bin q=2 must have exact -0.125 geometric shrinkage bias');
assert.equal(hs.e2m1BiasAt4, -0.25, 'E2M1 bin q=4 must have exact -0.25 geometric shrinkage bias');
assert.equal(hs.e1m2BiasAt2, 0, 'uniform E1M2 bin q=2 must have 0 geometric shrinkage bias');
assert.equal(hs.e1m2BiasAt3, 0, 'uniform E1M2 bin q=3 must have 0 geometric shrinkage bias');

// 3. Verify TetraJet-v2 OsciReset weight oscillation detection & zero-jump damping.
const osc = evaluate('osciResetDemo');

assert.deepEqual(osc, {
  baseFlips: 40,
  baseOsciRisk: 83.33,
  detectedRiskAtStep10: 83.33,
  resetTargetBinCenter: 0.5,
  resetOutputJump: 0,
  flipsAfterReset: 0,
});

console.log(
  `Native FP4 Pretraining examples passed: small-grad RTN=${rd.rtnSmallGradMean} vs SR=${rd.srSmallGradMean} `
  + `(guard max=${rd.srMaxNormalizedMag}), Gaussian MSE (x1e-3) RTN+4/6=${rd.mseRtn46_e3} < RTN=${rd.mseRtn_e3} `
  + `< MS-EDEN=${rd.mseMsEden_e3} << SR=${rd.mseSr_e3} (${rd.srOverMsEdenMseRatio}x), Hadamard kurtosis `
  + `${hs.rawKurtosis}->${hs.rhtKurtosis}, E2M1 shrinkage (${hs.e2m1BiasAt2}/${hs.e2m1BiasAt4} vs E1M2 0), `
  + `and OsciReset flips ${osc.baseFlips}->${osc.flipsAfterReset} verified. CPU reference only.`,
);
