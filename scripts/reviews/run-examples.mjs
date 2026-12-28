import { readdirSync } from 'node:fs';
import { availableParallelism } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const directory = dirname(fileURLToPath(import.meta.url));
const root = resolve(directory, '../..');
const files = readdirSync(directory)
  .filter(name => name.endsWith('-examples.mjs') && name !== 'run-examples.mjs')
  .sort();

if (files.length === 0) throw new Error('No review examples found');

const concurrency = Math.min(8, Math.max(2, availableParallelism?.() ?? 4), files.length);
const results = new Array(files.length);
let nextIndex = 0;
let failed = false;

function runOne(name) {
  return new Promise((resolvePromise, rejectPromise) => {
    const child = spawn(process.execPath, [join(directory, name)], {
      cwd: root,
      stdio: ['ignore', 'pipe', 'pipe']
    });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', chunk => { stdout += chunk; });
    child.stderr.on('data', chunk => { stderr += chunk; });
    child.on('error', rejectPromise);
    child.on('close', code => {
      resolvePromise({ name, code: code ?? 1, stdout, stderr });
    });
  });
}

async function worker() {
  while (true) {
    const idx = nextIndex;
    if (idx >= files.length) return;
    nextIndex += 1;
    const res = await runOne(files[idx]);
    results[idx] = res;
    if (res.code !== 0) failed = true;
  }
}

await Promise.all(Array.from({ length: concurrency }, () => worker()));

for (const res of results) {
  if (!res) continue;
  if (res.code !== 0) {
    console.error(`\nFAILED ${res.name} (exit ${res.code})`);
    if (res.stdout) process.stdout.write(res.stdout);
    if (res.stderr) process.stderr.write(res.stderr);
  }
}

if (failed) {
  process.exit(1);
}

console.log(`All ${files.length} JavaScript review suites passed (concurrency=${concurrency}). Run full-agent-examples.py separately.`);
