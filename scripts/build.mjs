/**
 * Build step: copy the dashboard (`ui/`) into `dist/`.
 *
 * There is no bundler in this project on purpose - the dashboard is plain
 * ES5-compatible JavaScript served as-is, and the Python backend is the only
 * thing that needs to run. A build step that rewrites or minifies the assets
 * would be a second place for the Content-Security-Policy to drift out of
 * sync with the code, so this copies bytes and nothing else.
 *
 * Fails loudly if `ui/` is missing, because an empty `dist/` would publish a
 * blank page while reporting success.
 */

import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const SRC = path.join(ROOT, 'ui');
const OUT = path.join(ROOT, 'dist');

/** Files the dashboard cannot work without. */
const REQUIRED = ['index.html', 'app.js', 'i18n.js', 'voice.js', 'styles.css'];

function fail(message) {
  console.error(`[build] ${message}`);
  process.exit(1);
}

if (!fs.existsSync(SRC) || !fs.statSync(SRC).isDirectory()) {
  fail(`dashboard source directory not found: ${SRC}`);
}

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(OUT, { recursive: true });

let copied = 0;
for (const entry of fs.readdirSync(SRC, { withFileTypes: true })) {
  if (!entry.isFile()) continue;
  if (entry.name.startsWith('.')) continue;
  fs.copyFileSync(path.join(SRC, entry.name), path.join(OUT, entry.name));
  copied += 1;
}

const missing = REQUIRED.filter((name) => !fs.existsSync(path.join(OUT, name)));
if (missing.length > 0) {
  fail(`built dashboard is incomplete, missing: ${missing.join(', ')}`);
}

console.log(`[build] copied ${copied} file(s) from ui/ to dist/`);
