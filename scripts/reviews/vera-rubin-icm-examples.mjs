// CPU verification suite for the exact JavaScript examples embedded in the NVIDIA Vera Rubin NVL72 & CMX post.
// Verifies rack-scale spec conservation (HBM4, LPDDR5X, NVLink 6, NVLink-C2C, ConnectX-9, BlueField-4),
// multi-precision KV Cache footprint vs G1/G2/G3.5 tier capacity accounting, and cross-tier restore latency
// vs single-GPU Rubin full prefill and TTFT SLO budget.
// Does not run live Rubin GPUs, NVLink 6 switches, Spectrum-X fabrics, or BlueField-4 STX racks.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-03-nvidia-vera-rubin-nvl72-context-memory.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: vera-rubin-memory-hierarchy -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one vera-rubin-memory-hierarchy code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'vera-rubin-icm-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify production & peak rack-scale specification conservation and bandwidth ratios
const prod = evaluate('rackProd');
assert.deepEqual(prod, {
  specMode: 'production',
  rackHbm4TB: 20.736,
  rackLpddr5xTB: 54,
  rackFastMemoryTB: 74.736,
  rackHbm4BwTBps: 1382.4,
  rackNvlink6BwTBps: 216,
  rackNvlinkC2cBwTBps: 64.8,
  cx9BidirPerGpuGBps: 400,
  bf4BidirPerGpuShareGBps: 50,
  totalNetBidirPerGpuTBps: 0.45,
  rackNetBidirTBps: 32.4,
  ratios: {
    hbm4ToNvlink6: 6.4,
    nvlink6ToScaleOutCx9: 7.5,
    nvlinkC2cToPcieGen6: 7.03,
  },
});

const peak = evaluate('rackPeak');
assert.deepEqual(peak, {
  specMode: 'peak',
  rackHbm4TB: 20.736,
  rackLpddr5xTB: 54,
  rackFastMemoryTB: 74.736,
  rackHbm4BwTBps: 1584,
  rackNvlink6BwTBps: 259.2,
  rackNvlinkC2cBwTBps: 64.8,
  cx9BidirPerGpuGBps: 400,
  bf4BidirPerGpuShareGBps: 50,
  totalNetBidirPerGpuTBps: 0.45,
  rackNetBidirTBps: 32.4,
  ratios: {
    hbm4ToNvlink6: 6.11,
    nvlink6ToScaleOutCx9: 9,
    nvlinkC2cToPcieGen6: 7.03,
  },
});

// Independently verify bidirectional networking conservation:
// 18 trays * (8 CX9 * 800 Gb/s + 1 BF4 * 800 Gb/s) * 2 (bi-dir) / 8 (bits/byte) = 32,400 GB/s = 32.4 TB/s
const trayUniTbps = 8 * 0.8 + 1 * 0.8; // 7.2 Tb/s per tray (matches NVIDIA Aug 2026 BlueField-4 blog!)
assert.equal(Number(trayUniTbps.toFixed(1)), 7.2);
const rackBidirTBps = (18 * trayUniTbps * 2) / 8;
assert.equal(Number(rackBidirTBps.toFixed(1)), 32.4);

// 2. Verify KV Cache footprint across BF16 / FP8 / NVFP4 and G1 / G2 / G3.5 tier capacity placement
const plan = evaluate('kvTierPlan');
const byFmt = Object.fromEntries(plan.formats.map(f => [f.format, f]));

assert.deepEqual(byFmt.BF16, {
  format: 'BF16',
  kibPerTok: 512,
  sessionGB: 68.72,
  activeTB: 35.18,
  toolWaitTB: 140.74,
  warmPodTB: 1374.4,
  activeFitsG1: false,
  toolWaitFitsG2: false,
  needsG35Cmx: true,
});
assert.deepEqual(byFmt.FP8, {
  format: 'FP8',
  kibPerTok: 256,
  sessionGB: 34.36,
  activeTB: 17.59,
  toolWaitTB: 70.37,
  warmPodTB: 687.2,
  activeFitsG1: true,
  toolWaitFitsG2: false,
  needsG35Cmx: true,
});
assert.deepEqual(byFmt.NVFP4, {
  format: 'NVFP4',
  kibPerTok: 144,
  sessionGB: 19.33,
  activeTB: 9.9,
  toolWaitTB: 39.58,
  warmPodTB: 386.5,
  activeFitsG1: true,
  toolWaitFitsG2: true,
  needsG35Cmx: true,
});

// Verify exact NVFP4 compression ratio vs BF16 (2 / 0.5625 = 3.5556x) and FP8 (1 / 0.5625 = 1.7778x)
assert.equal(Number((byFmt.BF16.kibPerTok / byFmt.NVFP4.kibPerTok).toFixed(2)), 3.56);
assert.equal(Number((byFmt.FP8.kibPerTok / byFmt.NVFP4.kibPerTok).toFixed(2)), 1.78);

// 3. Verify transfer latency vs single-GPU Rubin full prefill and 200 ms TTFT budget
const restore = evaluate('restoreEval');
assert.equal(restore.sessionGB, 19.33);
assert.equal(restore.fullPrefillMs, 3119.7);
assert.equal(restore.bwBeatPrefillGBps, 6.2);
assert.equal(restore.bwMeetTtftGBps, 96.6);

const byTier = Object.fromEntries(restore.tierLatency.map(t => [t.name, t]));
assert.deepEqual(byTier['G2 Vera LPDDR5X (NVLink-C2C 360 GB/s eff)'], {
  name: 'G2 Vera LPDDR5X (NVLink-C2C 360 GB/s eff)',
  effBwGBps: 360,
  restoreMs: 53.7,
  speedupVsPrefill: 58.06,
  meetsTtftSync: true,
  beatsPrefill: true,
});
assert.deepEqual(byTier['G3.5 CMX Spectrum-X RDMA (burst 140 GB/s)'], {
  name: 'G3.5 CMX Spectrum-X RDMA (burst 140 GB/s)',
  effBwGBps: 140,
  restoreMs: 138.3,
  speedupVsPrefill: 22.57,
  meetsTtftSync: true,
  beatsPrefill: true,
});
assert.deepEqual(byTier['G3.5 CMX shared target (40 GB/s, no prestage)'], {
  name: 'G3.5 CMX shared target (40 GB/s, no prestage)',
  effBwGBps: 40,
  restoreMs: 483.7,
  speedupVsPrefill: 6.45,
  meetsTtftSync: false,
  beatsPrefill: true,
});
assert.deepEqual(byTier['G4 Traditional Shared Storage (4 GB/s, 12 ms meta)'], {
  name: 'G4 Traditional Shared Storage (4 GB/s, 12 ms meta)',
  effBwGBps: 4,
  restoreMs: 4843.8,
  speedupVsPrefill: 0.64,
  meetsTtftSync: false,
  beatsPrefill: false,
});

// Verify strict monotonic ordering of restore latency across tiers (G2 < G3.5 burst < G3.5 shared < G4)
for (let i = 1; i < restore.tierLatency.length; i += 1) {
  assert.ok(
    restore.tierLatency[i].restoreMs > restore.tierLatency[i - 1].restoreMs,
    'tier restore latency should strictly increase down the memory hierarchy',
  );
}

// Verify sensitivity: doubling KV size to FP8 (1.0 B/elem) shifts CMX burst (140 GB/s) past 200 ms sync budget
const fp8Restore = evaluate(`evaluateKvRestoreVsTtft({ bytesPerElem: 1.0 })`);
const fp8CmxBurst = fp8Restore.tierLatency.find(t => t.name.includes('burst 140'));
assert.equal(fp8Restore.sessionGB, 34.36);
assert.equal(fp8CmxBurst.meetsTtftSync, false, 'FP8 34.36 GB exceeds 200 ms sync budget at 140 GB/s, reinforcing NVFP4 + prestaging synergy');

console.log(
  `Vera Rubin NVL72 & CMX examples passed: rack conservation (20.736 TB HBM4, 54 TB LPDDR5X, 32.4 TB/s net), ` +
    `128K NVFP4 KV=${byFmt.NVFP4.sessionGB} GB (G1 active ${byFmt.NVFP4.activeTB} TB, G2 tool-wait ${byFmt.NVFP4.toolWaitTB} TB, ` +
    `G3.5 warm ${byFmt.NVFP4.warmPodTB} TB), restore G2=${byTier['G2 Vera LPDDR5X (NVLink-C2C 360 GB/s eff)'].restoreMs} ms / ` +
    `CMX burst=${byTier['G3.5 CMX Spectrum-X RDMA (burst 140 GB/s)'].restoreMs} ms vs full prefill=${restore.fullPrefillMs} ms ` +
    `and G4=${byTier['G4 Traditional Shared Storage (4 GB/s, 12 ms meta)'].restoreMs} ms. CPU reference only.`,
);
