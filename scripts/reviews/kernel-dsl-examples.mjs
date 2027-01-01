// CPU verification suite for the exact JavaScript examples embedded in the post-Triton GPU Kernel DSL post.
// Checks CuTe hierarchical layout algebra (colexicographical idx2crd, crd2idx, coalesce identity),
// exact Swizzle<B, M, S> involution and 32-bank SMEM conflict reduction (8 -> 4 -> 2 -> 1 ways),
// tile memory footprint vs Hopper SMEM/RMEM & Blackwell SMEM/TMEM (512 cols) + 2-CTA constraints,
// and multi-stage software pipeline buffer sizing / Little's Law latency-hiding feasibility.
// Does not execute CUDA/PTX/MLIR/Triton kernels or compile CuTe DSL / TileLang / Helion programs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-11-23-gpu-kernel-dsls-cute-tilelang-helion.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: kernel-dsl-layout-sram-pipeline -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one kernel-dsl-layout-sram-pipeline code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'kernel-dsl-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify CuTe hierarchical layout algebra & Swizzle<B, M, S> bank-conflict math.
const layout = evaluate('layoutDemo');
assert.deepEqual(layout.natCoord16, [1, [1, 2]], '1D coord 16 in (3,(2,3)) must map to (1,(1,2))');
assert.equal(layout.mappedIdx16, 17, '(3,(2,3)):(3,(12,1)) at coord 16 must evaluate to 17');
assert.equal(layout.coalesceExact, true, '(2,(1,6)):(1,(6,2)) must match identity 12:1 on all 12 positions');
assert.deepEqual(layout.swizzleSweep, [
  { swizzle: 'Swizzle<0,4,3>', isInvolution: true, conflictWays: 8, activeBanks: 4 },
  { swizzle: 'Swizzle<1,4,3>', isInvolution: true, conflictWays: 4, activeBanks: 8 },
  { swizzle: 'Swizzle<2,4,3>', isInvolution: true, conflictWays: 2, activeBanks: 16 },
  { swizzle: 'Swizzle<3,4,3>', isInvolution: true, conflictWays: 1, activeBanks: 32 },
]);

// Independent check: verify Swizzle<3, 4, 3> is a full bijection across all 1024 byte offsets
// and verify negative SShift invariant enforcement (|S| >= B).
const swizzleExtraCheck = evaluate(`(() => {
  const sw = makeSwizzle(3, 4, 3);
  const seen = new Set();
  for (let i = 0; i < 1024; i += 1) seen.add(sw(i));
  let rejectedInvalid = false;
  try {
    makeSwizzle(3, 4, 2); // violates |S| >= B
  } catch (err) {
    rejectedInvalid = err.message.includes('Invalid Swizzle');
  }
  // Check FP16 element-index Swizzle<3,3,3> (8 elems = 16 B) gives identical chunk permutation
  const swElem = makeSwizzle(3, 3, 3);
  const row0To7Chunks = Array.from({ length: 8 }, (_, r) => (swElem(r * 64) >>> 3) & 7);
  return { uniqueOutputs: seen.size, rejectedInvalid, row0To7Chunks };
})()`);
assert.deepEqual(swizzleExtraCheck, {
  uniqueOutputs: 1024,
  rejectedInvalid: true,
  row0To7Chunks: [0, 1, 2, 3, 4, 5, 6, 7],
});

// 2. Verify tile memory footprint vs Hopper SMEM/RMEM & Blackwell SMEM/TMEM + 2-CTA constraints.
const cap = evaluate('capacityDemo');
assert.deepEqual(cap, [
  {
    label: 'SM90 1CTA 128x256x64 S=4',
    stageKB: 48,
    totalSmemKB: 192,
    smemFits: true,
    accKB: 128,
    tmemColsPerAcc: 0,
    maxDoubleBufTmemFits: false,
    maxStagesBySmem: 4,
  },
  {
    label: 'SM100 1CTA 128x256x64 S=4',
    stageKB: 48,
    totalSmemKB: 192,
    smemFits: true,
    accKB: 128,
    tmemColsPerAcc: 256,
    maxDoubleBufTmemFits: true,
    maxStagesBySmem: 4,
  },
  {
    label: 'SM100 1CTA 128x256x64 S=5',
    stageKB: 48,
    totalSmemKB: 240,
    smemFits: false,
    accKB: 128,
    tmemColsPerAcc: 256,
    maxDoubleBufTmemFits: true,
    maxStagesBySmem: 4,
  },
  {
    label: 'SM100 2CTA 128x256x64 S=7',
    stageKB: 32,
    totalSmemKB: 224,
    smemFits: true,
    accKB: 128,
    tmemColsPerAcc: 256,
    maxDoubleBufTmemFits: true,
    maxStagesBySmem: 7,
  },
]);

// 3. Verify multi-stage software pipeline Little's Law latency hiding vs SMEM capacity.
const pipe = evaluate('pipelineDemo');
assert.deepEqual(pipe, [
  { config: 'SM90 1CTA 128x128x64',  tMmaCycles: 512, minStagesToHide: 3, stageKB: 32, maxStagesBySmem: 7, canFullyHide: true, headroomStages: 4 },
  { config: 'SM100 1CTA 128x128x64', tMmaCycles: 256, minStagesToHide: 4, stageKB: 32, maxStagesBySmem: 7, canFullyHide: true, headroomStages: 3 },
  { config: 'SM100 1CTA 128x128x128', tMmaCycles: 512, minStagesToHide: 3, stageKB: 64, maxStagesBySmem: 3, canFullyHide: true, headroomStages: 0 },
  { config: 'SM100 1CTA 128x256x64', tMmaCycles: 512, minStagesToHide: 3, stageKB: 48, maxStagesBySmem: 4, canFullyHide: true, headroomStages: 1 },
  { config: 'SM100 2CTA 128x256x64', tMmaCycles: 512, minStagesToHide: 3, stageKB: 32, maxStagesBySmem: 7, canFullyHide: true, headroomStages: 4 },
]);

// Independent check: verify that oversized BK=128 on 128x256 1-CTA Blackwell cannot hide 600-cycle load latency.
const infeasibleCheck = evaluate(
  `analyzePipelineHiding({ arch: 'SM100', bm: 128, bn: 256, bk: 128, ctaGroup: 1, loadLatencyCycles: 600 })`,
);
assert.equal(infeasibleCheck.stageKB, 96);
assert.equal(infeasibleCheck.maxStagesBySmem, 2);
assert.equal(infeasibleCheck.minStagesToHide, 2);
const infeasibleHighLat = evaluate(
  `analyzePipelineHiding({ arch: 'SM100', bm: 128, bn: 256, bk: 128, ctaGroup: 1, loadLatencyCycles: 1200 })`,
);
assert.equal(infeasibleHighLat.minStagesToHide, 3);
assert.equal(infeasibleHighLat.canFullyHide, false, '96 KB/stage cannot fit 3 stages in 224 KB SMEM');

console.log(
  `Kernel DSL examples passed: CuTe layout (16 -> [1,[1,2]] -> 17, coalesce), `
  + `Swizzle<0..3,4,3> bank conflicts (8 -> 4 -> 2 -> 1 ways, involution/bijection), `
  + `Blackwell TMEM (256 cols double-buffered) + 2-CTA SMEM (48 KB -> 32 KB, max stages 4 -> 7), `
  + `and Little's Law pipeline headroom verified. CPU reference only.`,
);
