import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';

const post = readFileSync(new URL('../../_posts/2026-11-27-meta-ads-opportunistic-inference.md', import.meta.url), 'utf8');
const snippet = post.match(/<!-- example:\s*opportunistic-budget -->\s*```python\r?\n([\s\S]*?)\r?\n```/);
assert.ok(snippet, 'missing executable budget example in article');
const checks = String.raw`
assert best_plan(6, 8) == (13, 3, 2)
assert best_plan(0, 8) == (8, 0, 4)
assert best_plan(6, 0) == (0, 0, 0)

# Independent recurrence: leave capacity idle or add one legal action.
from functools import cache
@cache
def optimum(c, a):
    offers = [0]
    if c >= 2 and a >= 1:
        offers.append(3 + optimum(c - 2, a - 1))
    if a >= 2:
        offers.append(2 + optimum(c, a - 2))
    return max(offers)

for c in range(21):
    for a in range(31):
        value, r, s = best_plan(c, a)
        assert 2*r <= c and r + 2*s <= a and min(r, s) >= 0
        assert value == 3*r + 2*s == optimum(c, a)

# In basis points, baseline order and incremental-value order are opposite.
assert 2000 > 500 and 2020 - 2000 == 20 < 80 == 580 - 500
`;
const r = spawnSync(process.platform === 'win32' ? 'python' : 'python3', ['-B', '-c', snippet[1] + '\n' + checks], { encoding: 'utf8' });
if (r.error) throw r.error;
assert.equal(r.status, 0, r.stderr);
assert.deepEqual(r.stdout.trim().split(/\r?\n/), ['(13, 3, 2)', '(8, 0, 4)', '(0, 0, 0)']);
console.log('Meta ads: printed plans and 651 budget pairs agree with a recurrence; synthetic uplift counterexample passed.');
