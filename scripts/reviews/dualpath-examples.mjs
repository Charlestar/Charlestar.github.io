// CPU verification suite for the exact JavaScript examples embedded in the DualPath post.
// Checks closed-form bottleneck-free P/D ratio theorem (Eq. 1-9), three-bucket inter-PE scheduling,
// dual-path read selection, and binary-search intra-PE compute-quota chunked prefill packing.
// Does not run 3FS, InfiniBand VL QoS hardware, or multi-node Hopper GPUs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-15-dualpath-agentic-kv-cache-storage-bandwidth.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: dualpath-bandwidth-and-scheduler -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one dualpath-bandwidth-and-scheduler code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'dualpath-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Verify exact paper example (g=8, s=1, B=50 GB/s, M=500 GB/s) => [1/7, 7/2] = [0.1429, 3.5].
const ds660b = evaluate('ds660bTopology');
assert.deepEqual(ds660b, {
  minRatio: 0.1429,
  maxRatio: 3.5,
  ratio: 0.5,
  bottleneckFree: true,
  singlePathStorageGBps: 100,
  dualPathStorageGBps: 300,
  idealIoSpeedup: 3,
});

// Independently verify every link inequality (Eq. 1, 2, 4, 6, 8) across P/D ratios inside & outside [1/7, 7/2].
for (const [P, D, expectOk] of [
  [1, 7, true],   // exact lower boundary 1/7
  [2, 4, true],   // DS 660B default 2P4D
  [1, 2, true],   // Qwen 32B default 1P2D
  [1, 1, true],   // DS 27B default 1P1D
  [7, 2, true],   // exact upper boundary 7/2
  [1, 8, false],  // 1/8 < 1/7 -> PE CNIC write exceeds B
  [4, 1, false],  // 4 > 7/2 -> DE CNIC write & DE DRAM exceed B and M
]) {
  const res = evaluate(`analyzeDualPathCluster({ P: ${P}, D: ${D}, g: 8, B: 50, s: 1, M: 500 })`);
  assert.equal(res.bottleneckFree, expectOk, `P=${P}, D=${D} mismatch`);

  // Direct physical link traffic oracle from §4.2:
  const g = 8, B = 50, s = 1, M = 500;
  const Tp = (B * s) / (D * g * g);
  const Tc = (B * s) / (P * g * g);
  const peRead = 2 * Tp * D * g;
  const peWrite = (Tp + Tc) * D * g;
  const deRead = (Tp + 2 * Tc) * P * g;
  const deWrite = (2 * Tp + Tc) * P * g;
  const peDram = 2 * s * B;
  const deDram = (3 + 2 * (P / D)) * B * s;
  const oracleOk =
    peRead <= B + 1e-9 &&
    peWrite <= B + 1e-9 &&
    deRead <= B + 1e-9 &&
    deWrite <= B + 1e-9 &&
    peDram <= M + 1e-9 &&
    deDram <= M + 1e-9;
  assert.equal(res.bottleneckFree, oracleOk, `Link oracle disagreed with closed-form bound at P=${P}, D=${D}`);
}

// 2. Verify Inter-Engine PE 3-bucket classification & shorter-queue read path selection.
const sched = evaluate('scheduleDemo');
assert.deepEqual(sched, {
  peId: 'pe1',
  deId: 'de0',
  bucketUsed: 'C2',
  readPath: 'DE_READ_PATH', // de0 readQ (5000) < pe1 readQ (30000)
  updatedPeTok: 87000,
});

// Fallback to C3 when no engine has short readQ, and null when all engines exceed beta (C1).
const c3Fallback = evaluate(`scheduleDualPathRequest(
  10000,
  [{ id: 'pe0', readQ: 90000, tok: 50000 }, { id: 'pe1', readQ: 80000, tok: 30000 }],
  [{ id: 'de0', readQ: 95000, tok: 20000 }],
  64000, 200000
)`);
assert.equal(c3Fallback.peId, 'pe1');
assert.equal(c3Fallback.bucketUsed, 'C3');
assert.equal(c3Fallback.readPath, 'PE_READ_PATH'); // pe1 readQ (80000) < de0 readQ (95000)

const allOverloaded = evaluate(`scheduleDualPathRequest(
  10000,
  [{ id: 'pe0', readQ: 1000, tok: 250000 }],
  [{ id: 'de0', readQ: 1000, tok: 20000 }],
  64000, 200000
)`);
assert.equal(allOverloaded, null);

// 3. Verify Intra-Engine binary-search compute-quota packing against linear brute-force search.
const quotaTest = evaluate(`(() => {
  // Attention cost proportional to bsz * (cached + bsz / 2)
  const costFn = (cached, bsz) => (bsz * (cached + bsz / 2)) / 1e6;
  const reqs = [
    { id: 'r1', cached: 30000, bsz: 400 }, // cost = 400 * 30200 / 1e6 = 12.08
    { id: 'r2', cached: 40000, bsz: 500 }, // full cost = 500 * 40250 / 1e6 = 20.125 (exceeds remaining 7.92)
    { id: 'r3', cached: 10000, bsz: 300 },
  ];
  const packedRes = packBatchWithQuota(reqs, 20.0, costFn);
  // Brute-force oracle for r2 chunk size
  let expectedChunk = 0;
  for (let b = 1; b <= 500; b += 1) {
    if (12.08 + costFn(40000, b) <= 20.0) expectedChunk = b;
  }
  return { packedRes, expectedChunk };
})()`);

assert.equal(quotaTest.packedRes.packed.length, 2);
assert.equal(quotaTest.packedRes.packed[0].chunked, false);
assert.equal(quotaTest.packedRes.packed[1].chunked, true);
assert.equal(quotaTest.packedRes.packed[1].scheduledBsz, quotaTest.expectedChunk);
assert.ok(quotaTest.packedRes.usedCost <= 20.0);
assert.ok(quotaTest.packedRes.quotaUtilization > 0.99);

// Verify trace hit-rate arithmetic cited in §1 (32721 context, 429 append -> ~98.7% hit rate).
const hitRate = (32721 - 429) / 32721;
assert.equal((hitRate * 100).toFixed(1), '98.7');

console.log(
  `DualPath examples passed: bottleneck-free P/D theorem verified against 6-link physical oracle ([1/7, 7/2]), `
  + `2P4D 3x storage pooling (100->300 GB/s), 3-bucket scheduler, and binary-search chunked quota `
  + `(bsz'=${quotaTest.expectedChunk}, util=${quotaTest.packedRes.quotaUtilization}) confirmed. CPU reference only.`,
);
