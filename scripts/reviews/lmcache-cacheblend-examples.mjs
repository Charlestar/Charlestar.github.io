// CPU verification suite for the exact JavaScript examples embedded in the LMCache & CacheBlend post.
// Verifies Layer-0 exact RoPE relative-position recovery, Layer-1 cross-chunk attention deviation,
// Top-K HKVD selective recomputation convergence vs low-deviation baseline, and tiered HBM/DRAM/SSD/RDMA
// pipelined TTFT & break-even transfer bandwidth calculations.
// Does not run live GPU kernels, NVMe SSD I/O, or RDMA clusters.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-10-11-lmcache-cacheblend-non-prefix-kv-reuse.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: lmcache-cacheblend-sim -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one lmcache-cacheblend-sim code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'lmcache-cacheblend-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify RoPE relative-position recovery & non-prefix cross-chunk attention deviation
const sim = evaluate('blendSim');
assert.ok(
  sim.maxLayer0RoPEErr < 1e-12,
  `Layer-0 RoPE recovery should match full prefill to machine precision, got ${sim.maxLayer0RoPEErr}`,
);

// Verify RoPE group homomorphism property directly: R(p1 + p2) * v == R(p2) * (R(p1) * v)
const ropeHomoErr = evaluate(`(() => {
  const v = [1.2, -0.7, 0.5, 2.1, -1.3, 0.8, 0.4, -0.9];
  const a = applyRoPE(v, 5 + 13);
  const b = applyRoPE(applyRoPE(v, 5), 13);
  return vecL1Diff(a, b);
})()`);
assert.ok(ropeHomoErr < 1e-12, `RoPE composition error too large: ${ropeHomoErr}`);

const byK = Object.fromEntries(sim.curve.map(row => [row.k, row]));
// Naive full reuse (k=0) has significant non-zero cross-chunk attention & output deviation
assert.equal(byK[0].hkvd.attnDev, 0.2339);
assert.equal(byK[0].hkvd.finalOutErr, 0.1498);

// Selective HKVD at k=2 (25% of C2 / 12.5% of full prompt) slashes final output error by >96%
assert.equal(byK[2].hkvd.attnDev, 0.1428);
assert.equal(byK[2].hkvd.finalOutErr, 0.0052);
assert.equal(byK[2].lowDevBaseline.finalOutErr, 0.151);

const errDropPct = ((byK[0].hkvd.finalOutErr - byK[2].hkvd.finalOutErr) / byK[0].hkvd.finalOutErr) * 100;
assert.equal(errDropPct.toFixed(1), '96.5');

// Monotonic error reduction as k increases for HKVD, and HKVD strictly outperforms low-dev baseline at k=1,2,4
for (let i = 1; i < sim.curve.length; i += 1) {
  assert.ok(
    sim.curve[i].hkvd.attnDev <= sim.curve[i - 1].hkvd.attnDev + 1e-9,
    `HKVD attnDev should be non-increasing at k=${sim.curve[i].k}`,
  );
  assert.ok(
    sim.curve[i].hkvd.finalOutErr <= sim.curve[i - 1].hkvd.finalOutErr + 1e-9,
    `HKVD finalOutErr should be non-increasing at k=${sim.curve[i].k}`,
  );
}
for (const k of [1, 2, 4]) {
  assert.ok(
    byK[k].hkvd.attnDev < byK[k].lowDevBaseline.attnDev,
    `HKVD must beat low-deviation baseline on attnDev at k=${k}`,
  );
  assert.ok(
    byK[k].hkvd.finalOutErr < byK[k].lowDevBaseline.finalOutErr,
    `HKVD must beat low-deviation baseline on finalOutErr at k=${k}`,
  );
}
// Full recomputation (k=8) restores exact ground truth
assert.equal(byK[8].hkvd.attnDev, 0);
assert.equal(byK[8].hkvd.finalOutErr, 0);

// 2. Verify tiered HBM/DRAM/SSD/RDMA pipelined latency & break-even bandwidth model
const tier = evaluate('tierAnalysis');
assert.equal(tier.layerMiB, 64);
assert.equal(tier.totalGiB, 5);
assert.equal(tier.vllmPageKiB, 64);
assert.equal(tier.lmcacheChunkMiB, 80);
assert.equal(tier.fullPrefillMs, 1920);
assert.equal(tier.recomputeMsPerLayer, 3.6);
assert.equal(tier.bwToHideRecomputeGBps, 18.64);
assert.equal(tier.bwBreakEvenFullGBps, 2.8);

const byTier = Object.fromEntries(tier.tierResults.map(r => [r.name, r]));
assert.deepEqual(byTier['GPU HBM (resident)'], {
  name: 'GPU HBM (resident)',
  bwGBps: 2000,
  loadMsPerLayer: 0.03,
  pipelinedTtftMs: 308.4,
  speedupVsFull: 6.23,
  ioHidden: true,
  controllerRatio: 0.15,
});
assert.deepEqual(byTier['CPU Pinned DRAM (LMCache 256-tok chunk)'], {
  name: 'CPU Pinned DRAM (LMCache 256-tok chunk)',
  bwGBps: 50,
  loadMsPerLayer: 1.34,
  pipelinedTtftMs: 309.7,
  speedupVsFull: 6.2,
  ioHidden: true,
  controllerRatio: 0.15,
});
assert.deepEqual(byTier['Remote 400G RDMA (LMCache 16MB chunk)'], {
  name: 'Remote 400G RDMA (LMCache 16MB chunk)',
  bwGBps: 49,
  loadMsPerLayer: 1.37,
  pipelinedTtftMs: 309.8,
  speedupVsFull: 6.2,
  ioHidden: true,
  controllerRatio: 0.15,
});
assert.deepEqual(byTier['Local NVMe SSD (4.8 GB/s)'], {
  name: 'Local NVMe SSD (4.8 GB/s)',
  bwGBps: 4.8,
  loadMsPerLayer: 13.98,
  pipelinedTtftMs: 1132.1,
  speedupVsFull: 1.7,
  ioHidden: false,
  controllerRatio: 0.583,
});
assert.deepEqual(byTier['Remote 400G (fragmented 64KB page)'], {
  name: 'Remote 400G (fragmented 64KB page)',
  bwGBps: 4,
  loadMsPerLayer: 16.78,
  pipelinedTtftMs: 1353,
  speedupVsFull: 1.42,
  ioHidden: false,
  controllerRatio: 0.699,
});

// Verify slow-storage edge case where T_load > T_prefill_layer (speedup < 1 -> better to recompute!)
const slowTier = evaluate(`analyzeTieredCacheBlend({
  tiers: [{ name: 'Slow Network (1.0 GB/s)', bwGBps: 1.0 }]
}).tierResults[0]`);
assert.ok(slowTier.speedupVsFull < 1.0, 'Bandwidth below 2.80 GB/s break-even must be slower than full prefill');
assert.equal(slowTier.controllerRatio, 1);

console.log(
  `LMCache & CacheBlend examples passed: Layer-0 RoPE recovery err=${sim.maxLayer0RoPEErr.toExponential(2)}, ` +
    `Top-2 HKVD drops final-token output error ${byK[0].hkvd.finalOutErr}->${byK[2].hkvd.finalOutErr} (-${errDropPct.toFixed(1)}%), ` +
    `hide-IO threshold=${tier.bwToHideRecomputeGBps} GB/s (chunked 400G RDMA ${byTier['Remote 400G RDMA (LMCache 16MB chunk)'].speedupVsFull}x ` +
    `vs fragmented 64KB ${byTier['Remote 400G (fragmented 64KB page)'].speedupVsFull}x). CPU reference only.`,
);
