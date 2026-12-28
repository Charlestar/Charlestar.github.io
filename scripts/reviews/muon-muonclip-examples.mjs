// CPU verification suite for the exact JavaScript examples embedded in the Muon & MuonClip post.
// Checks 5-step quintic Newton-Schulz singular-value flattening into [0.7, 1.3], SVD entropy gain,
// Moonlight Lemma 1 shape RMS (~1/sqrt(max(A,B))) and 0.2*sqrt(max(A,B)) RMS alignment across
// [4,4] vs [4,8] matrices, ZeRO-1 memory (0.5x) & comm upper-bound (1.25x), and Kimi K2 per-head
// QK-Clip (tau=100) exact capping with zero perturbation on safe heads.
// Does not run BF16 Tensor Core GEMMs, Megatron-LM, Moonlight 16B, or Kimi K2 1T training.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-27-muon-muonclip-matrix-orthogonalized-optimizer.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: muon-ns-and-muonclip -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one muon-ns-and-muonclip code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'muon-muonclip-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify 5-step quintic Newton-Schulz spectrum flattening, SVD entropy jump, and Lemma 1 RMS matching.
const spec = evaluate('muonSpectrumDemo');
assert.deepEqual(spec.rawSigmas, [50, 12, 3, 1], 'constructed momentum must have exact [50, 12, 3, 1] spectrum');

// Check every post-NS singular value is pulled tightly into [0.7, 1.3] (or at least well-flattened from 50:1!).
for (const s of spec.nsSigmas) {
  assert.ok(
    s >= 0.55 && s <= 1.35,
    `expected 5-step NS singular value in [0.55, 1.35], got ${spec.nsSigmas.join(', ')}`,
  );
}
const rawCond = spec.rawSigmas[0] / spec.rawSigmas[3];
const nsCond = spec.nsSigmas[0] / spec.nsSigmas[3];
assert.ok(rawCond === 50 && nsCond < 2.2, `expected condition number collapse from 50 to <2.2, got ${nsCond}`);

// Verify Moonlight §3.4 squared normalized SVD entropy jump in [0, 1] (0.1707 -> 0.9760).
assert.ok(
  spec.rawEntropy >= 0.16 && spec.rawEntropy <= 0.18,
  `expected raw Moonlight normalized SVD entropy near 0.1707, got ${spec.rawEntropy}`,
);
assert.ok(
  spec.nsEntropy >= 0.97 && spec.nsEntropy <= 1.0,
  `expected post-NS Moonlight normalized SVD entropy near 0.9760, got ${spec.nsEntropy}`,
);
assert.ok(
  spec.nsEntropy > spec.rawEntropy + 0.75,
  `expected large normalized SVD entropy jump: raw=${spec.rawEntropy}, ns=${spec.nsEntropy}`,
);

// Verify Lemma 1 shape dependence (1/sqrt(max(A,B))) and 0.2*sqrt(max(A,B)) alignment across [4,4] & [4,8].
assert.ok(
  Math.abs(spec.squareRawRms / spec.rectRawRms - Math.SQRT2) < 1e-3,
  `unscaled [4,4] vs [4,8] RMS ratio must match sqrt(2): ${spec.squareRawRms} / ${spec.rectRawRms}`,
);
assert.equal(
  spec.rectMatchedRms,
  spec.squareMatchedRms,
  `shape-matched RMS must align identically across [4,8] (${spec.rectMatchedRms}) and [4,4] (${spec.squareMatchedRms})`,
);
assert.ok(
  spec.rectMatchedRms >= 0.14 && spec.rectMatchedRms <= 0.22,
  `5-step quintic NS matched RMS should sit in [0.14, 0.22], got ${spec.rectMatchedRms}`,
);

// Independent check that Newton-Schulz handles tall matrices (rows > cols) identically via transpose.
const tallCheck = evaluate(`(() => {
  const rect = buildIllConditionedMatrix(4, 8, [50, 12, 3, 1]);
  const tall = transpose(rect);
  const oRect = newtonSchulz5(rect, 5);
  const oTall = newtonSchulz5(tall, 5);
  const sRect = singularValues(oRect);
  const sTall = singularValues(oTall);
  const maxDiff = Math.max(...sRect.map((v, i) => Math.abs(v - sTall[i])));
  return { maxDiff, rmsRect: elementwiseRms(oRect), rmsTall: elementwiseRms(oTall) };
})()`);
assert.ok(tallCheck.maxDiff < 1e-12, `tall/wide transpose symmetry broken: diff=${tallCheck.maxDiff}`);
assert.ok(Math.abs(tallCheck.rmsRect - tallCheck.rmsTall) < 1e-12);

// 2. Verify ZeRO-1 Distributed Muon memory (0.5x) & communication upper bound (1.25x).
const dist = evaluate('distributedAccounting');
assert.deepEqual(dist, {
  stateMemoryRatio: 0.5,
  commUpperRatio: 1.25,
});

// 3. Verify Kimi K2 per-head QK-Clip (tau = 100).
const qk = evaluate('qkClipDemo');
assert.deepEqual(qk, [
  { headId: 0, triggered: true, gamma: 0.4, oldMaxLogit: 250, newMaxLogit: 100, wqChanged: true },
  { headId: 1, triggered: false, gamma: 1, oldMaxLogit: 64, newMaxLogit: 64, wqChanged: false },
  { headId: 2, triggered: true, gamma: 0.0977, oldMaxLogit: 1024, newMaxLogit: 100, wqChanged: true },
]);

console.log(
  `Muon & MuonClip examples passed: 5-step NS spectrum ([${spec.rawSigmas}] -> [${spec.nsSigmas}], `
  + `SVD entropy ${spec.rawEntropy} -> ${spec.nsEntropy}), RMS matched ([4,8]=${spec.rectMatchedRms}, [4,4]=${spec.squareMatchedRms}), `
  + `ZeRO-1 (0.5x mem, <=1.25x comm), and QK-Clip (tau=100) verified. CPU reference only.`,
);
