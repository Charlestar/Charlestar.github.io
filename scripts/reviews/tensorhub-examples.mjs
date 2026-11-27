import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { Script, createContext } from 'node:vm';

// Exercise the code the reader actually gets, not a second implementation.
const post = readFileSync(new URL('../../_posts/2026-11-27-tensorhub-rl-weight-transfer.md', import.meta.url), 'utf8');
const blocks = [...post.matchAll(/<!-- example: tensorhub-stall -->\s*```javascript\r?\n([\s\S]*?)\r?\n```/g)];
assert.equal(blocks.length, 1, 'one executable manuscript example required');
const context = createContext({});
new Script(blocks[0][1], { filename: 'tensorhub-article.js' }).runInContext(context);
function evaluate(expression) {
  return JSON.parse(new Script(`JSON.stringify(${expression})`).runInContext(context));
}

assert.deepEqual(evaluate('barrier'), { gpuSeconds: 24, longestWait: 3 });
assert.deepEqual(evaluate('pull'), { gpuSeconds: 6, longestWait: 4 });
assert.equal(evaluate('barrier.gpuSeconds / pull.gpuSeconds'), 4);
assert.equal(evaluate('pull.longestWait > barrier.longestWait'), true);

// An independent oracle measures area under the number-of-waiting-GPUs
// curve, at integer second boundaries, for every 4-card trace below.
for (let n = 0; n < 256; n++) {
  const waits = Array.from({ length: 4 }, (_, i) => (n >> (2 * i)) & 3);
  const occupied = [0, 1, 2].map(t => waits.filter(w => w > t).length);
  const expected = {
    gpuSeconds: occupied.reduce((a, b) => a + b, 0),
    longestWait: occupied.filter(count => count > 0).length,
  };
  for (const split of [0, 1, 2, 3, 4]) {
    const result = evaluate(`stallAccount(${JSON.stringify(waits.slice(0, split))}, ${JSON.stringify(waits.slice(split))})`);
    assert.deepEqual(result, expected);
  }
}
assert.deepEqual(evaluate('stallAccount([], [])'), { gpuSeconds: 0, longestWait: 0 });
assert.deepEqual(evaluate('stallAccount([0.25, 0], [0.5])'), { gpuSeconds: 0.75, longestWait: 0.5 });
console.log('TensorHub manuscript example passed: GPU-seconds vs longest wait, checked on 256 traces. No distributed system or paper benchmark run.');
