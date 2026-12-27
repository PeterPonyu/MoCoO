#!/usr/bin/env node
/** Checks of the static export: required pages and local paths. Usage: node scripts/verify-export.mjs */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const out = join(process.cwd(), 'out');
const required = ['index.html', 'results/index.html', 'methods/index.html', 'evidence/index.html', 'claims/index.html', '.nojekyll'];
const problems = required.filter((path) => !existsSync(join(out, path))).map((path) => `missing ${path}`);

function scan(folder) {
  for (const entry of readdirSync(folder, { withFileTypes: true })) {
    const path = join(folder, entry.name);
    if (entry.isDirectory()) scan(path);
    else if (/\.(html|txt)$/.test(entry.name) && /\/home\/[a-z]|\/Users\/[a-z]/.test(readFileSync(path, 'utf8'))) problems.push(`local path in ${path}`);
  }
}

if (existsSync(out)) scan(out);
if (problems.length) {
  console.error(problems.join('\n'));
  process.exit(1);
}
console.log(`verify-export: ok (${required.length} required paths)`);
