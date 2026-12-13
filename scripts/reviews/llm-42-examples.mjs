// CPU verification suite for the exact JavaScript examples embedded in the LLM-42 post.
// Checks IEEE-754 FP32 non-associativity argmax flip and DVR state-machine invariants only;
// does not run SGLang, CUDA kernels, NVLS AllReduce, or H100 benchmarks.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

const post = readFileSync(
  new URL('../../_posts/2026-12-08-llm-42-deterministic-inference-verified-speculation.md', import.meta.url),
  'utf8',
);

function extractExample(id) {
  const re = new RegExp(`<!-- example: ${id} -->\\s*\`\`\`javascript\\r?\\n([\\s\\S]*?)\\r?\\n\`\`\``, 'g');
  const matches = [...post.matchAll(re)];
  assert.equal(matches.length, 1, `expected exactly one code block for example: ${id}`);
  return matches[0][1];
}

// 1. Verify IEEE-754 FP32 non-associativity flips argmax between sequential and split-K reduction.
const fpCtx = createContext({});
new Script(extractExample('llm42-fp32-divergence'), { filename: 'llm42-fp32-divergence.js' }).runInContext(fpCtx);
const evalFp = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(fpCtx));

const div = evalFp('divergenceDemo');
assert.deepEqual(div.logitsSeq, [0, 0.5]);
assert.deepEqual(div.logitsSplitK, [1, 0.5]);
assert.equal(div.seqToken, 'token_B');
assert.equal(div.splitKToken, 'token_A');

// Independent exact-arithmetic check: true dot products in real numbers are 1.0 and 0.5.
const exactDot = (a, b) => a.reduce((acc, x, i) => acc + x * b[i], 0);
assert.equal(exactDot([1e7, 1, 1, 1, 1, -1e7], [1, 0.25, 0.25, 0.25, 0.25, 1]), 1.0);
assert.equal(exactDot([1e7, 1, 1, 1, 1, -1e7], [0, 0.125, 0.125, 0.125, 0.125, 0]), 0.5);

// 2. Verify DVR state machine: guaranteed forward progress, mandatory KV overwrite, and grouped window efficiency.
const dvrCtx = createContext({});
new Script(extractExample('llm42-dvr-simulator'), { filename: 'llm42-dvr-simulator.js' }).runInContext(dvrCtx);
const evalDvr = expr => JSON.parse(new Script(`JSON.stringify(${expr})`).runInContext(dvrCtx));

const owLow = evalDvr('runWithOverwriteLowDrift');
const owHigh = evalDvr('runWithOverwriteHighDrift');
const noOwHigh = evalDvr('runNoOverwriteHighDrift');

// With mandatory KV overwrite, low-drift and high-drift dynamic batches produce identical commit traces.
assert.equal(owLow.committed, 96);
assert.equal(owHigh.committed, 96);
assert.equal(owLow.verifyPasses, owHigh.verifyPasses);
assert.equal(owLow.rolledBack, owHigh.rolledBack);
assert.deepEqual(
  owLow.trace.map(t => ({ matchedCount: t.matchedCount, advance: t.advance, rollbackThisPass: t.rollbackThisPass })),
  owHigh.trace.map(t => ({ matchedCount: t.matchedCount, advance: t.advance, rollbackThisPass: t.rollbackThisPass })),
);
assert.equal(owLow.finalKvDrift, 0);
assert.equal(owHigh.finalKvDrift, 0);

// Without KV overwrite, hidden drift accumulates across matched windows and causes later divergence!
assert.equal(noOwHigh.committed, 96);
assert.ok(noOwHigh.rolledBack > owHigh.rolledBack, 'Disabling KV overwrite must trigger extra drift rollbacks');
assert.ok(noOwHigh.verifyPasses > owHigh.verifyPasses, 'Disabling KV overwrite must increase verify passes');
assert.ok(noOwHigh.finalKvDrift >= 0.5);

// Verify grouped small window (W=32) vs single-request large window (W=256) on the exact same mismatch at pos=20.
const bigW = evalDvr('bigWindowRun');
const smallW = evalDvr('groupedSmallWindowRun');
assert.equal(bigW.committed, 256);
assert.equal(smallW.committed, 256);
assert.equal(bigW.rolledBack, 236); // 256 - 20 discarded in one pass
assert.equal(smallW.rolledBack, 12); // 32 - 20 discarded in one pass
assert.ok(bigW.recomputeRatio > 0.45 && smallW.recomputeRatio < 0.06);

// Adversarial worst-case check: every single token mismatches on fast path -> still guaranteed >= 1 committed token/pass!
const allMismatch = Array.from({ length: 20 }, (_, i) => i);
const adversarial = evalDvr(`simulateDvrRequest({
  totalTokens: 20, windowSize: 8, mismatchPositions: ${JSON.stringify(allMismatch)},
  batchDriftPerStep: 0.01, overwriteKv: true,
})`);
assert.equal(adversarial.committed, 20);
assert.equal(adversarial.verifyPasses, 20);
for (const step of adversarial.trace) {
  assert.equal(step.matchedCount, 0);
  assert.equal(step.advance, 1);
}

console.log(
  `LLM-42 examples passed: FP32 split-K argmax flip confirmed (${div.seqToken} vs ${div.splitKToken}), `
  + `DVR KV-overwrite invariance & divergence counterexample verified, big-window (${bigW.rolledBack}) vs `
  + `small-window (${smallW.rolledBack}) rollbacks and adversarial >=1 token/pass progress verified. CPU reference only.`,
);
