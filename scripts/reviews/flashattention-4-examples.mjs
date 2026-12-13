// CPU mathematical checks for the exact JavaScript examples embedded in the FlashAttention-4 post.
// These checks verify formulas, polynomial error bounds, and algebraic equivalence only;
// they do not run Blackwell CUDA/CuTe-DSL kernels or reproduce B200 GPU benchmarks.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-08-flashattention-4-blackwell-asymmetric-scaling.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify forward numerics: Cody-Waite degree-3 Horner exp2 + BF16 rounding + conditional rescaling.
const numCtx = createContext({});
new Script(extractExample('fa4-forward-numerics'), { filename: 'fa4-forward-numerics.js' }).runInContext(numCtx);
const evalNum = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(numCtx));

// Check BF16 rounding helper on exact powers and midpoint tie-to-even.
assert.equal(evalNum('roundToBf16(1.0)'), 1.0);
assert.equal(evalNum('roundToBf16(1.0 + Math.pow(2, -8))'), 1.0); // tie-to-even rounds down to 1.0
assert.equal(evalNum('roundToBf16(1.0 + 3 * Math.pow(2, -8))'), 1.0 + Math.pow(2, -6)); // tie-to-even rounds up

// Measure Cody-Waite degree-3 Horner accuracy on [0, 1) and negative softmax range [-20, 0].
const expStats = evalNum(`(() => {
  let maxRelF32 = 0;
  let maxRelBf16 = 0;
  let maxBf16UlpDiff = 0;
  let within1Ulp = 0;
  const N = 4096;
  const buf = new ArrayBuffer(4);
  const f32 = new Float32Array(buf);
  const u32 = new Uint32Array(buf);
  const bf16Idx = x => { f32[0] = roundToBf16(x); return u32[0] >>> 16; };

  for (let i = 0; i < N; i += 1) {
    const f = i / N; // [0, 1)
    const exact = Math.pow(2, f);
    const approx = polyExp2F32(f);
    const relF32 = Math.abs(approx - exact) / exact;
    if (relF32 > maxRelF32) maxRelF32 = relF32;

    const bfExact = roundToBf16(exact);
    const bfApprox = roundToBf16(approx);
    const relBf16 = Math.abs(bfApprox - exact) / exact;
    if (relBf16 > maxRelBf16) maxRelBf16 = relBf16;

    const ulpDiff = Math.abs(bf16Idx(approx) - bf16Idx(exact));
    if (ulpDiff > maxBf16UlpDiff) maxBf16UlpDiff = ulpDiff;
    if (ulpDiff <= 1) within1Ulp += 1;
  }

  let maxRelNeg = 0;
  for (let i = 0; i <= 2000; i += 1) {
    const x = -20.0 + (i / 2000) * 20.0;
    const exact = Math.pow(2, x);
    const approx = polyExp2F32(x);
    const rel = Math.abs(approx - exact) / exact;
    if (rel > maxRelNeg) maxRelNeg = rel;
  }
  return { maxRelF32, maxRelBf16, maxBf16UlpDiff, within1UlpRatio: within1Ulp / N, maxRelNeg };
})()`);

// Rounded 4-decimal paper coefficients (1.0, 0.6951, 0.2276, 0.0771) stay well below 3e-4 in FP32
// and stay within 1 BF16 ULP across all 4096 sampled points on [0, 1).
assert.ok(expStats.maxRelF32 < 3e-4, `FP32 rel err too large: ${expStats.maxRelF32}`);
assert.ok(expStats.maxRelNeg < 3e-4, `Negative range FP32 rel err too large: ${expStats.maxRelNeg}`);
assert.ok(expStats.maxRelBf16 < 4.5e-3, `BF16 rel err too large: ${expStats.maxRelBf16}`);
assert.equal(expStats.maxBf16UlpDiff, 1, 'Expected <= 1 BF16 ULP deviation from exact 2^f');
assert.equal(expStats.within1UlpRatio, 1, 'Expected 100% of sampled grid within 1 BF16 ULP');

// Verify conditional rescaling demo block and against an independent full-row oracle.
const demo = evalNum('softmaxDemo');
assert.equal(demo.stdRescales, 3);
assert.equal(demo.condRescales, 1);
const flatScores = [0.2, 1.0, 2.5, 3.1, 5.4, 6.2, 11.5, 10.8];
const flatValues = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
const mAll = Math.max(...flatScores);
const exactWeights = flatScores.map(s => Math.pow(2, s - mAll));
const exactOut = exactWeights.reduce((acc, w, i) => acc + w * flatValues[i], 0) / exactWeights.reduce((a, b) => a + b, 0);
assert.ok(Math.abs(demo.stdValue - exactOut) < 1e-12);
assert.ok(Math.abs(demo.condValue - exactOut) < 1e-12);

// Randomized multi-block equivalence + overflow boundary check when tau is absurdly large.
for (let seed = 1; seed <= 25; seed += 1) {
  let state = seed * 2654435761;
  const nextRand = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 0x100000000;
  };
  const blocks = [];
  const vals = [];
  for (let b = 0; b < 6; b += 1) {
    const base = b * 2.5;
    blocks.push([base + nextRand() * 3, base + nextRand() * 3, base + nextRand() * 3]);
    vals.push([nextRand() * 10 - 5, nextRand() * 10 - 5, nextRand() * 10 - 5]);
  }
  const res = evalNum(`runSoftmaxComparison(${JSON.stringify(blocks)}, ${JSON.stringify(vals)}, 8.0)`);
  assert.ok(Math.abs(res.stdValue - res.condValue) < 1e-11, `seed ${seed} mismatch`);
  assert.ok(res.condRescales <= res.stdRescales);
}

// Counterexample: if tau is set past IEEE-754 dynamic range (e.g. 2000), skipping rescale overflows to NaN.
const overflowRes = evalNum('runSoftmaxComparison([[0], [1100]], [[1], [2]], 2000)');
assert.equal(overflowRes.condValue, null, 'NaN serializes to null in JSON when overflowing without rescaling');
assert.ok(Number.isFinite(overflowRes.stdValue));

// 2. Verify forward & backward roofline cycle models (Table 1 & Table 3).
const roofCtx = createContext({});
new Script(extractExample('fa4-roofline-model'), { filename: 'fa4-roofline-model.js' }).runInContext(roofCtx);
const evalRoof = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(roofCtx));

assert.deepEqual(evalRoof('fwdB200D128'), { mma: 1024, smem: 768, exp: 1024, bottleneck: 1024, expToMmaRatio: 1 });
assert.deepEqual(evalRoof('forwardCycles(256, 128, 128, 16)'), { mma: 2048, smem: 1536, exp: 2048, bottleneck: 2048, expToMmaRatio: 1 });
assert.deepEqual(evalRoof('forwardCycles(128, 128, 64, 16)'), { mma: 512, smem: 384, exp: 1024, bottleneck: 1024, expToMmaRatio: 2 });
assert.deepEqual(evalRoof('fwdB300D128'), { mma: 1024, smem: 768, exp: 512, bottleneck: 1024, expToMmaRatio: 0.5 });

const b1 = evalRoof('bwd1Cta');
const b2 = evalRoof('bwd2Cta');
assert.equal(b1.smemTotal, 3328);
assert.equal(b2.smemTotal, 2688);
assert.ok(Math.abs(b1.smemOverMmaRatio - 1.3) < 1e-12);
assert.ok(Math.abs(b2.smemOverMmaRatio - 1.05) < 1e-12);
assert.equal(b1.dqAtomicFactor, 1.0);
assert.equal(b2.dqAtomicFactor, 0.5);

console.log(
  `FlashAttention-4 examples passed: polyExp2 maxRelF32=${expStats.maxRelF32.toExponential(2)}, `
  + `maxRelBf16=${expStats.maxRelBf16.toExponential(2)}, conditional rescaling verified on 25 traces + overflow boundary, `
  + 'Table 1 & Table 3 cycle models verified. CPU reference only, not a B200 GPU benchmark.',
);
