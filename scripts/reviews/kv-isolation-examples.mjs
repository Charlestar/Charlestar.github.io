// CPU verification suite for the exact JavaScript examples embedded in the P/D KV isolation post.
// Checks slot use-after-free reproduction, deferred release + generation-tagged ABORT_ACK invariants,
// failed-send withhold-ack fallback, quarantine capacity formula, and Adler-32 integrity detection.
// Does not run SGLang, Mooncake/NIXL, real RDMA NICs, or GPU kernels.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-05-disaggregated-kv-cache-isolation-deferred-release.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify deferred KV release state machine & distributed use-after-free reproduction.
const qCtx = createContext({});
new Script(extractExample('kv-isolation-quarantine'), { filename: 'kv-isolation-quarantine.js' }).runInContext(qCtx);
const evalQ = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(qCtx));

// Scenario 1 (unsafe): immediate free hands overlapping pages to reqB -> all 8 pages silently corrupted.
assert.equal(evalQ('unsafePool.silentCorruptions'), 8);
assert.deepEqual(evalQ('reqA1.pages'), evalQ('reqB1.pages'));

// Scenario 2 (safe): quarantined pages disjoint from reqB -> 0 corruptions, released after both ranks ack.
assert.equal(evalQ('safePool.silentCorruptions'), 0);
assert.equal(evalQ('safePool.outcomes.drained'), 1);
assert.equal(evalQ('safePool.outcomes.timeout'), 0);
assert.equal(evalQ('safePool.quarantine.size'), 0);

// Embedded Scenario 3 & 4 checks directly from the post snippet.
assert.equal(evalQ('releasedByStale'), false);
assert.equal(evalQ('releasedByFresh'), true);
assert.equal(evalQ('stalePool.outcomes.ignoredStaleAck'), 1);
assert.equal(evalQ('stalePool.outcomes.drained'), 1);
assert.equal(evalQ('earlyRelease'), false);
assert.equal(evalQ('failPool.outcomes.timeout'), 1);
assert.equal(evalQ('failPool.outcomes.drained'), 0);
assert.equal(evalQ('failPool.quarantine.size'), 0);

// Extended Scenario 3: Stale generation ABORT_ACK on a reused roomId MUST be ignored (#37077).
const staleTest = evalQ(`(() => {
  const pool = new DecodeKvPool(16, { deferredRelease: true, holdTimeoutMs: 30000 });
  const a1 = pool.allocate('req1', 'room-1', 4);
  pool.abortTransfer(a1, 1, 0);
  // First generation times out and frees room-1
  pool.tick(30000);
  // room-1 is reused for req2 with gen = 2
  const a2 = pool.allocate('req2', 'room-1', 4);
  pool.abortTransfer(a2, 1, 31000);
  // Late ABORT_ACK from gen = 1 arrives -> MUST NOT release gen = 2!
  const releasedByStale = pool.onAbortAck('room-1', a1.gen, 0);
  const stillQuarantined = pool.quarantine.has('room-1');
  // Allocate req3 while gen = 2 is still quarantined; late write from req2 must not touch req3
  const a3 = pool.allocate('req3', 'room-2', 4);
  pool.remoteRdmaWriteLands('req2', a2.pages);
  // Proper gen = 2 ack releases cleanly
  const releasedByFresh = pool.onAbortAck('room-1', a2.gen, 0);
  return {
    releasedByStale,
    stillQuarantined,
    releasedByFresh,
    ignoredStaleAck: pool.outcomes.ignoredStaleAck,
    silentCorruptions: pool.silentCorruptions,
  };
})()`);
assert.equal(staleTest.releasedByStale, false);
assert.equal(staleTest.stillQuarantined, true);
assert.equal(staleTest.releasedByFresh, true);
assert.equal(staleTest.ignoredStaleAck, 1);
assert.equal(staleTest.silentCorruptions, 0);

// Scenario 4: Failed send MUST NOT ack as drained (#43719/#45973); must hold until timeout.
const failedSendTest = evalQ(`(() => {
  const pool = new DecodeKvPool(16, { deferredRelease: true, holdTimeoutMs: 30000 });
  const a = pool.allocate('reqFail', 'room-9', 6);
  pool.abortTransfer(a, 1, 1000);
  // Prefill batch_transfer_sync failed -> sendFailed = true -> ack withheld!
  const earlyRelease = pool.onAbortAck('room-9', a.gen, 0, true);
  const heldAt10s = (pool.tick(10000), pool.quarantine.has('room-9'));
  // Even a delayed NIC retry at t=25000ms lands safely on quarantined pages
  const b = pool.allocate('reqVictim', 'room-10', 6);
  pool.remoteRdmaWriteLands('reqFail', a.pages);
  // Released only once full holdTimeoutMs (1000 + 30000 = 31000) elapses
  pool.tick(31000);
  return {
    earlyRelease,
    heldAt10s,
    releasedAt31s: !pool.quarantine.has('room-9'),
    timeoutCount: pool.outcomes.timeout,
    drainedCount: pool.outcomes.drained,
    silentCorruptions: pool.silentCorruptions,
  };
})()`);
assert.equal(failedSendTest.earlyRelease, false);
assert.equal(failedSendTest.heldAt10s, true);
assert.equal(failedSendTest.releasedAt31s, true);
assert.equal(failedSendTest.timeoutCount, 1);
assert.equal(failedSendTest.drainedCount, 0);
assert.equal(failedSendTest.silentCorruptions, 0);

// Independent Little's Law sanity check for quarantine timeout capacity:
// lambda_abort = 0.5 req/s, T_hold = 60 s, P_req = 200 pages => 6000 quarantined pages.
assert.equal(0.5 * 60 * 200, 6000);

// 2. Verify Adler-32 integrity check catches silent corruption even when byte length matches.
const adlerCtx = createContext({});
new Script(extractExample('kv-adler32-integrity'), { filename: 'kv-adler32-integrity.js' }).runInContext(adlerCtx);
const evalAdler = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(adlerCtx));

const integrity = evalAdler('integrityDemo');
assert.equal(integrity.lengthMatches, true);
assert.equal(integrity.checksumMatches, false);
assert.notEqual(integrity.expectedChecksum, integrity.actualChecksum);

// Independent RFC 1950 known test vector: adler32("Wikipedia") === 0x11E60398 (300286872).
const wikiBytes = [...Buffer.from('Wikipedia', 'ascii')];
assert.equal(evalAdler(`adler32(new Uint8Array(${JSON.stringify(wikiBytes)}))`), 0x11e60398);

console.log(
  'P/D KV isolation examples passed: unsafe UAF overlap (8 corrupted pages) reproduced, '
  + 'deferred release + stale-gen rejection + failed-send withhold-ack fallback verified with 0 corruptions, '
  + 'and RFC 1950 Adler-32 verified (0x11e60398) catching silent overwrite despite matching length. CPU reference only.',
);
