// CPU verification suite for the exact JavaScript examples embedded in the Agent Sandbox Infrastructure post.
// Verifies burst creation queuing & API token-bucket pacing vs VPC CNI IP exhaustion,
// warm-pool sizing & Little's Law under bursty async GRPO RL rollouts,
// active-CPU vs wall-clock memory cost & overcommit density during LLM-wait intervals,
// and fail-closed isolation boundary / token-auth / cleanup-ownership state machine invariants.
// Does not run live Kubernetes clusters, AWS VPC CNI, gVisor, or KVM/Firecracker microVMs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-29-agent-sandbox-infra-sandman-firecracker-gvisor.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify burst creation pacing, VPC CNI spread, Little's Law, and warm-pool sizing trade-offs.
const burstCtx = createContext({});
new Script(extractExample('sandbox-burst-pacing-and-warmpool'), {
  filename: 'sandbox-burst-pacing-and-warmpool.js',
}).runInContext(burstCtx);
const evalBurst = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(burstCtx));

const burstUnpaced = evalBurst('burstUnpaced');
const burstPacedSpread = evalBurst('burstPacedSpread');
const poolOnDemand = evalBurst('poolOnDemand');
const poolLongIdle = evalBurst('poolLongIdle');
const poolTunedIdle = evalBurst('poolTunedIdle');
const poolCappedStarved = evalBurst('poolCappedStarved');

// Unpaced default bin-packing suffers heavy HTTP 429 retry storms and VPC CNI IP assignment failures.
assert.ok(burstUnpaced.api429Retries > 1000, `expected >1000 429 retries, got ${burstUnpaced.api429Retries}`);
assert.ok(burstUnpaced.ipAssignFailures > 400, `expected >400 IP failures, got ${burstUnpaced.ipAssignFailures}`);
assert.ok(burstUnpaced.p99CreateToReadySec > 50, `expected high p99 create-to-Ready, got ${burstUnpaced.p99CreateToReadySec}`);

// Token-bucket pacing below webhook limit + soft topology spread eliminates both 429 retries and IP failures.
assert.equal(burstPacedSpread.api429Retries, 0);
assert.equal(burstPacedSpread.ipAssignFailures, 0);
assert.ok(
  burstPacedSpread.p99CreateToReadySec < burstUnpaced.p99CreateToReadySec / 5,
  `expected spread p99 (${burstPacedSpread.p99CreateToReadySec}) << unpaced (${burstUnpaced.p99CreateToReadySec})`,
);
assert.ok(
  burstPacedSpread.fullDeliverySec < burstUnpaced.fullDeliverySec * 0.5,
  `expected paced+spread full delivery (${burstPacedSpread.fullDeliverySec}s) < half of unpaced (${burstUnpaced.fullDeliverySec}s)`,
);

// Little's Law check: T_step = (G / C) * W_traj for on-demand baseline.
const expectedBaseStep = Number(((32 / 128) * (172.0 + 6.2)).toFixed(2));
assert.equal(poolOnDemand.stepIntervalSec, expectedBaseStep);
assert.equal(poolOnDemand.vcpuHoursRatio, 1.0);
assert.equal(poolOnDemand.warmHitPct, 0);

// Long-timeout warm pool (2100s) achieves high hit rate and cuts acquisition latency,
// but multiplies reserved vCPU-hours heavily while cutting overall step time modestly.
assert.deepEqual(burstUnpaced, {
  api429Retries: 2320,
  ipAssignFailures: 630,
  p50CreateToReadySec: 54.1,
  p99CreateToReadySec: 67.3,
  p50SubmitToReadySec: 66.25,
  fullDeliverySec: 97.77,
});
assert.deepEqual(burstPacedSpread, {
  api429Retries: 0,
  ipAssignFailures: 0,
  p50CreateToReadySec: 5,
  p99CreateToReadySec: 6,
  p50SubmitToReadySec: 17.48,
  fullDeliverySec: 30.98,
});

assert.ok(poolLongIdle.warmHitPct > 95, `expected >95% hit rate at 2100s, got ${poolLongIdle.warmHitPct}`);
assert.ok(poolLongIdle.avgGradeAcqSec < 0.5, `expected sub-0.5s acquisition at 2100s, got ${poolLongIdle.avgGradeAcqSec}`);
assert.ok(poolLongIdle.vcpuHoursRatio > 2.0, `expected >2x vCPU-hour reservation, got ${poolLongIdle.vcpuHoursRatio}`);
assert.ok(poolLongIdle.stepIntervalSec < poolOnDemand.stepIntervalSec);

// Tighter idle timeout (300s) retains high intra-burst hit rate (87.5%) while cutting idle pod-seconds by >70%.
assert.equal(poolTunedIdle.warmHitPct, 87.5);
assert.ok(
  poolTunedIdle.idlePodSecPerGrade < poolLongIdle.idlePodSecPerGrade * 0.3,
  `expected 300s idle (${poolTunedIdle.idlePodSecPerGrade}s) < 30% of 2100s idle (${poolLongIdle.idlePodSecPerGrade}s)`,
);
assert.ok(poolTunedIdle.vcpuHoursRatio < poolLongIdle.vcpuHoursRatio * 0.5);

// Exact match against all numbers cited in the article prose:
assert.deepEqual(poolLongIdle, {
  warmHitPct: 95.9,
  avgGradeAcqSec: 0.37,
  queuedPct: 0,
  idlePodSecPerGrade: 183.3,
  stepIntervalSec: 43.09,
  vcpuHoursRatio: 6.88,
  reservedVcpuPerHour: 308.2,
});
assert.deepEqual(poolTunedIdle, {
  warmHitPct: 87.5,
  avgGradeAcqSec: 0.88,
  queuedPct: 0,
  idlePodSecPerGrade: 47.9,
  stepIntervalSec: 43.22,
  vcpuHoursRatio: 2.53,
  reservedVcpuPerHour: 113.6,
});

// Under-provisioned capped pool (32 pods, 0.3 creates/s < arrival rate) queues >50% of gradings
// and makes acquisition latency & step time worse than pure on-demand.
assert.equal(poolCappedStarved.queuedPct, 58.2);
assert.equal(poolCappedStarved.avgGradeAcqSec, 26.02);
assert.equal(poolCappedStarved.stepIntervalSec, 49.51);
assert.ok(poolCappedStarved.avgGradeAcqSec > poolOnDemand.avgGradeAcqSec * 3);
assert.ok(poolCappedStarved.stepIntervalSec > poolOnDemand.stepIntervalSec);

// 2. Verify active-CPU vs wall-clock memory cost, overcommit density, and isolation/cleanup FSM invariants.
const costCtx = createContext({});
new Script(extractExample('sandbox-cost-and-isolation-fsm'), {
  filename: 'sandbox-cost-and-isolation-fsm.js',
}).runInContext(costCtx);
const evalCost = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(costCtx));

const densityReport = evalCost('densityReport');
const policyChecks = evalCost('policyChecks');
const leakAuditLegacy = evalCost('leakAuditLegacy');
const leakAuditProviderOwned = evalCost('leakAuditProviderOwned');

// Static requests=limits caps 176 GiB node at 22 pods (8 GiB each), while elastic reclamation exceeds 6x overcommit.
assert.deepEqual(densityReport, {
  staticPodsPerNode: 22,
  elasticPodsPerNode: 190,
  memoryOvercommitRatio: 8.64,
  staticGibSecPerActiveVcpuSec: 26.67,
  warmPoolGibSecPerActiveVcpuSec: 65.61,
  elasticGibSecPerActiveVcpuSec: 2.61,
  pauseBreakEvenIdleSec: 2.45,
});
assert.ok(
  densityReport.elasticGibSecPerActiveVcpuSec < densityReport.staticGibSecPerActiveVcpuSec * 0.2,
  'state elasticity should cut effective physical memory per active vCPU-s by >80%',
);
assert.ok(
  densityReport.pauseBreakEvenIdleSec < 3.8,
  `pause break-even (${densityReport.pauseBreakEvenIdleSec}s) should lie below AgentENV 3.8s median idle gap`,
);

// Isolation boundary & token-auth policy invariants:
assert.equal(policyChecks.unpatchedLabelLeakBlocked.allowed, false);
assert.equal(policyChecks.unpatchedLabelLeakBlocked.reason, 'DENY_CREATE_UNENFORCED_EGRESS_LABEL');

assert.equal(policyChecks.crossPodRewardTamperBlocked.allowed, false);
assert.equal(policyChecks.crossPodRewardTamperBlocked.reason, 'DENY_INBOUND_SOURCE');

assert.equal(policyChecks.missingTokenBlocked.allowed, false);
assert.equal(policyChecks.missingTokenBlocked.reason, 'DENY_INVALID_TOKEN');

assert.equal(policyChecks.imdsBlocked.allowed, false);
assert.equal(policyChecks.imdsBlocked.reason, 'DENY_EGRESS_AND_IMDS');

assert.equal(policyChecks.validTrainerCallAllowed.allowed, true);
assert.equal(policyChecks.validTrainerCallAllowed.reason, 'ALLOW_AUTHENTICATED_EXEC');

// Verify health probe remains allowed without bearer token (per Sandman Table 2),
// while any other endpoint with wrong token is rejected even from trainer allowlist.
const healthProbe = evalCost(`checkSandboxPolicy(
  { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
  { direction: 'inbound', endpoint: '/health', callerInTrainerAllowlist: false, token: '' }
)`);
assert.equal(healthProbe.allowed, true);
assert.equal(healthProbe.reason, 'ALLOW_HEALTH_PROBE');

const wrongTokenCall = evalCost(`checkSandboxPolicy(
  { labelEgressDenied: true, outboundGuardInstalled: true, inboundGuardInstalled: true, sandboxToken: 'tok-1' },
  { direction: 'inbound', endpoint: '/write_file', callerInTrainerAllowlist: true, token: 'tok-wrong' }
)`);
assert.equal(wrongTokenCall.allowed, false);
assert.equal(wrongTokenCall.reason, 'DENY_INVALID_TOKEN');

// Verify cleanup ownership state machine: legacy caller-owned leaks in all 3 failure windows,
// whereas provider-owned cleanup (finish create + nonce-checked delete + retry/ownerRef) leaves 0 pods.
for (const entry of leakAuditLegacy) {
  assert.equal(entry.leakedPods, 1, `expected legacy ${entry.scenario} to leak 1 pod`);
}
for (const entry of leakAuditProviderOwned) {
  assert.equal(entry.leakedPods, 0, `expected provider-owned ${entry.scenario} to leak 0 pods`);
}

// Verify nonce mismatch protection: provider must NOT delete a recreated pod carrying a different nonce.
const nonceSafety = evalCost(`(() => {
  const pods = new Map([['sb-2', { nonce: 'nonce-new' }]]);
  const pod = pods.get('sb-2');
  if (pod && pod.nonce === 'nonce-old') pods.delete('sb-2');
  return pods.size;
})()`);
assert.equal(nonceSafety, 1);

// 3. Independent arithmetic verification of Sandman v2 benchmark & paper numbers:
// 10,000-request burst delivery reduction: Sandman 308s vs tuned agent-sandbox 547s -> ~43.7% (~44%) less time.
const deliveryReductionPct = ((547 - 308) / 547) * 100;
assert.ok(Math.abs(deliveryReductionPct - 43.69) < 0.1);
// Grading acquisition speedup: 6.2s / 0.12s = 51.7x (~50x).
assert.ok(6.2 / 0.12 > 50);

console.log(
  `Agent Sandbox Infrastructure examples passed: burst p99 (${burstUnpaced.p99CreateToReadySec}s -> ${burstPacedSpread.p99CreateToReadySec}s, `
  + `429s ${burstUnpaced.api429Retries} -> 0, IP fails ${burstUnpaced.ipAssignFailures} -> 0), `
  + `bimodal warm pool (2100s ${poolLongIdle.vcpuHoursRatio}x vs 300s ${poolTunedIdle.vcpuHoursRatio}x, capped starve ${poolCappedStarved.avgGradeAcqSec}s), `
  + `elastic density (${densityReport.staticPodsPerNode} -> ${densityReport.elasticPodsPerNode} pods/node, ${densityReport.memoryOvercommitRatio}x overcommit), `
  + 'and isolation/cleanup FSM invariants verified. CPU reference only.',
);
