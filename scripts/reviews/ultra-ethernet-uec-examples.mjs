// CPU verification suite for the exact JavaScript examples embedded in the Ultra Ethernet (UEC) post.
// Checks ECMP birthday-paradox flow collision probabilities & tail-load penalty vs UET per-packet spraying,
// PFC headroom scaling across 100G/400G/800G, Go-Back-N vs UET SACK retransmission amplification & trimming latency,
// and NSCC (SMaRTT) 4-quadrant state machine + QuickAdapt single-trtt snap with in-flight ignore protection.
// Does not run hardware NICs, switches, or uet-htsim packet simulations.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-09-11-ultra-ethernet-uec-ai-cluster-networking.md', import.meta.url),
  'utf8',
);

const matches = [
  ...post.matchAll(/<!-- example: uec-networking-quant -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g),
];
assert.equal(matches.length, 1, 'expected exactly one uec-networking-quant code block');

const ctx = createContext({});
new Script(matches[0][1], { filename: 'ultra-ethernet-uec-article.js' }).runInContext(ctx);
const evaluate = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(ctx));

// 1. Exact Hoefler et al. (arXiv:2508.08906 §2.1) Clos 2-flow collision probabilities: 25% (K=4) and 6.25% (K=16).
const closSmall = evaluate('closSmallPair');
const closCross = evaluate('closCrossPair');
assert.ok(Math.abs(closSmall - 0.25) < 1e-12, `Expected 0.25 for (M=2, K=4), got ${closSmall}`);
assert.ok(Math.abs(closCross - 0.0625) < 1e-12, `Expected 0.0625 for (M=2, K=16), got ${closCross}`);

// 2. 16 flows over 16 equal-cost paths: ECMP nearly always collides (>99.999%) and suffers >2.5x tail load,
// while per-packet spraying keeps worst-path load within ~1.12x of ideal.
const bal16 = evaluate('balance16');
assert.ok(bal16.collisionProbExact > 0.99999, `Expected >0.99999 collision prob for M=K=16, got ${bal16.collisionProbExact}`);
assert.ok(bal16.ecmpAvgTailSlowdown > 2.5, `Expected ECMP tail slowdown > 2.5x, got ${bal16.ecmpAvgTailSlowdown}`);
assert.ok(bal16.sprayAvgTailSlowdown < 1.15, `Expected packet spraying tail slowdown < 1.15x, got ${bal16.sprayAvgTailSlowdown}`);
assert.ok(
  bal16.ecmpAvgTailSlowdown / bal16.sprayAvgTailSlowdown > 2.2,
  'Per-packet spraying must cut tail-load imbalance by >2.2x vs flow-pinned ECMP',
);

// 3. PFC headroom grows linearly with link speed (100G -> 400G -> 800G) plus fixed MTU.
const h100 = evaluate('headroom100g');
const h400 = evaluate('headroom400g');
const h800 = evaluate('headroom800g');
assert.equal(h100.linkRttUs, 1.5, '150m fiber RTT at 2e8 m/s must be 1.5 us');
assert.ok(h100.headroomKiB > 40 && h100.headroomKiB < 45, `Unexpected 100G headroom: ${h100.headroomKiB} KiB`);
assert.ok(h400.headroomKiB > 150 && h400.headroomKiB < 160, `Unexpected 400G headroom: ${h400.headroomKiB} KiB`);
assert.ok(h800.headroomKiB > 300 && h800.headroomKiB < 315, `Unexpected 800G headroom: ${h800.headroomKiB} KiB`);
assert.ok(h800.headroomBytes > 7 * h100.headroomBytes, '800G headroom must exceed 7x of 100G headroom');

// 4. Loss recovery: Go-Back-N retransmits entire 1-BDP window vs 1 packet for UET SACK;
// packet trimming detects loss 7x sooner than 7-RTT RTO timeout.
const loss = evaluate('loss400g');
assert.equal(loss.bdpKiB, 585.94, '400G * 12us = 600,000 B = 585.94 KiB');
assert.equal(loss.windowPackets, 147);
assert.equal(loss.uetSackRetransmitPackets, 1);
assert.equal(loss.retransmitAmplification, 147);
assert.equal(loss.rtoTimeoutRttUs / loss.trimDetectRttUs, 7);

// 5. NSCC (SMaRTT) 4-quadrant state machine + QuickAdapt single-trtt snap + ignore-in-flight protection.
const initNscc = evaluate('initNscc');
const afterLb = evaluate('afterLb');
const afterMd = evaluate('afterMd');
const afterQa = evaluate('afterQa');
const afterQaIgnored = evaluate('afterQaIgnoredAck');

assert.equal(afterLb.lastAction, 'LOAD_BALANCE_PATH_CHANGE');
assert.equal(afterLb.cwnd, initNscc.cwnd, 'ECN=1 with low RTT must keep cwnd untouched and rotate EV path');
assert.equal(afterLb.evPathRotations, 1);

assert.equal(afterMd.lastAction, 'MULTIPLICATIVE_DECREASE');
assert.ok(
  Math.abs(afterMd.cwnd - initNscc.cwnd * 0.68) < 1e-6,
  `Expected MD factor 1 - 0.8*(30-18)/30 = 0.68, got ${afterMd.cwnd / initNscc.cwnd}`,
);

assert.equal(afterQa.lastAction, 'QUICK_ADAPT_SNAP');
assert.equal(afterQa.cwnd, 40 * 1024, 'QuickAdapt must snap cwnd to acked bytes in last trtt (36KiB + 4KiB)');
assert.equal(afterQa.bytesToIgnore, 564 * 1024);

assert.equal(afterQaIgnored.lastAction, 'QA_IGNORE_INFLIGHT');
assert.equal(afterQaIgnored.cwnd, afterQa.cwnd, 'Post-QuickAdapt in-flight ACKs must be ignored to prevent over-reaction');

// Also verify Fair Increase (ECN=0, RTT > trtt) and Proportional Increase (ECN=0, RTT <= trtt) quadrants.
const fiAndPi = evaluate(`(() => {
  const lowCwnd = { ...initNscc, cwnd: 100 * 1024 };
  const fi = stepNsccStateMachine(lowCwnd, { type: 'ACK', ecn: false, rttUs: 24, sizeBytes: 4096, nowUs: 5 });
  const pi = stepNsccStateMachine(lowCwnd, { type: 'ACK', ecn: false, rttUs: 12, sizeBytes: 4096, nowUs: 5 });
  return { fi, pi };
})()`);
assert.equal(fiAndPi.fi.lastAction, 'FAIR_INCREASE');
assert.equal(fiAndPi.pi.lastAction, 'PROPORTIONAL_INCREASE');
assert.ok(fiAndPi.fi.cwnd > 100 * 1024, 'Fair Increase must gently grow cwnd');
assert.ok(fiAndPi.pi.cwnd > fiAndPi.fi.cwnd, 'Proportional Increase at low RTT must grow faster than Fair Increase');

console.log(
  `Ultra Ethernet (UEC) examples passed: Clos collision (${closSmall}/${closCross}), `
  + `16-path tail slowdown (ECMP ${bal16.ecmpAvgTailSlowdown}x vs Spray ${bal16.sprayAvgTailSlowdown}x), `
  + `PFC headroom (${h100.headroomKiB} -> ${h800.headroomKiB} KiB), `
  + `GBN vs SACK (${loss.retransmitAmplification}x), and NSCC 4-quadrant + QuickAdapt verified. CPU reference only.`,
);
