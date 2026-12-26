/**
 * JARVIS web edge (Node).
 *
 * The Cloud hosting shape is a Node process on PORT 8080 that serves `dist/`
 * and exposes `/api/*`, while this project's actual logic is Python/FastAPI.
 * This file is the bridge: it spawns the Python backend on loopback and proxies
 * both directions to it, so the browser sees one origin.
 *
 *   browser --https--> this edge (PORT) --http/ws--> 127.0.0.1:8760 (FastAPI)
 *
 * Design decisions worth stating, because each one is a security boundary:
 *
 * 1. **The edge is the public trust boundary.** The backend binds loopback and
 *    keeps `WS_REQUIRE_LOOPBACK=true`, so the only peer it ever sees is this
 *    proxy. That is what makes it safe to hand it a normalised handshake.
 *
 * 2. **Access token.** Every `/api/*` and `/ws/*` request must present the
 *    shared access token (query `?token=` or `Authorization: Bearer`), compared
 *    in constant time. The static dashboard is served without it: it is inert
 *    until the client has a token, and the client reads the token from its own
 *    page URL. The token is never written to the request log.
 *
 * 3. **Origin.** A browser always sends `Origin` on a WebSocket handshake, so
 *    the edge refuses a cross-origin one (CWE-1385). It compares *hostnames*
 *    only, and normalises scheme/port for the hop to the backend.
 */

import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import net from 'node:net';
import path from 'node:path';
import { spawn } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '..');
const DIST = path.join(ROOT, 'dist');

const LOOPBACK = '127.0.0.1';

const PORT = Number.parseInt(process.env.PORT ?? '8080', 10) || 8080;

/**
 * Bind address for the edge.
 *
 * `HOST` is an overloaded name: some platforms set it to the container's own
 * hostname, which is not a bind address and makes `listen()` fail outright -
 * the whole site disappears rather than just the backend. Only a real address,
 * or an explicit `JARVIS_EDGE_HOST`, is honoured; anything else falls back to
 * 0.0.0.0 and says so.
 */
const BIND_HOST = (function resolveBindHost() {
  const explicit = String(process.env.JARVIS_EDGE_HOST ?? '').trim();
  if (explicit) return explicit;

  const candidate = String(process.env.HOST ?? '').trim();
  if (!candidate) return '0.0.0.0';
  const bare = candidate.replace(/^\[|\]$/g, '');
  if (net.isIP(bare) !== 0) return candidate;

  logError(`ignoring HOST=${candidate}: not an IP address, binding 0.0.0.0 instead`);
  return '0.0.0.0';
})();

const BACKEND_HOST = process.env.JARVIS_BACKEND_HOST || LOOPBACK;
const BACKEND_PORT = Number.parseInt(process.env.JARVIS_BACKEND_PORT ?? '8760', 10) || 8760;

/** One request body may not exceed this. The backend caps messages far lower. */
const MAX_BODY_BYTES = 1024 * 1024;
/** A provider call is allowed to take a while; a hung socket is not. */
const UPSTREAM_TIMEOUT_MS = 120_000;
/** How long the edge waits for the backend to answer /api/health. */
const READY_TIMEOUT_MS = 45_000;
/** Bounded restarts of the backend, mirroring the project's retry philosophy. */
const MAX_BACKEND_RESTARTS = 3;

/**
 * A positive readiness answer is reused for this long so a burst of requests
 * does not become a probe storm against loopback. A negative answer is never
 * cached: that is the one that must be able to change.
 */
const READY_CACHE_MS = 1200;

/** Liveness probe budget. The platform's publish check must not hang on it. */
const HEALTH_READY_WAIT_MS = 5_000;

/**
 * Budget for an ordinary `/api/*` request when the backend is not answering
 * yet: a cold container should answer the first chat instead of failing it.
 */
const PROXY_READY_WAIT_MS = 12_000;

/** Time for `python -c "import fastapi, uvicorn"` to answer. */
const INTERPRETER_PROBE_TIMEOUT_MS = 20_000;

/** Bound on a private dependency install. Long, but it is a last resort. */
const DEPS_INSTALL_TIMEOUT_MS = 180_000;

/** How many trailing Python stderr lines are kept for diagnostics. */
const STDERR_TAIL_LINES = 12;

/** Same policy the backend serves, so the static path cannot weaken it. */
const CONTENT_SECURITY_POLICY = [
  "default-src 'none'",
  "script-src 'self'",
  "style-src 'self'",
  "img-src 'self' data:",
  "connect-src 'self'",
  "base-uri 'none'",
  "form-action 'none'",
  "frame-ancestors 'none'",
  "object-src 'none'",
].join('; ');

const SECURITY_HEADERS = {
  'Content-Security-Policy': CONTENT_SECURITY_POLICY,
  'X-Content-Type-Options': 'nosniff',
  'Referrer-Policy': 'no-referrer',
  'X-Frame-Options': 'DENY',
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Permissions-Policy': 'microphone=(self), camera=(), geolocation=()',
};

const MIME = new Map([
  ['.html', 'text/html; charset=utf-8'],
  ['.js', 'text/javascript; charset=utf-8'],
  ['.mjs', 'text/javascript; charset=utf-8'],
  ['.css', 'text/css; charset=utf-8'],
  ['.json', 'application/json; charset=utf-8'],
  ['.svg', 'image/svg+xml'],
  ['.png', 'image/png'],
  ['.ico', 'image/x-icon'],
  ['.webmanifest', 'application/manifest+json'],
  ['.map', 'application/json; charset=utf-8'],
  ['.txt', 'text/plain; charset=utf-8'],
]);

const HOP_BY_HOP = new Set([
  'connection',
  'keep-alive',
  'proxy-authenticate',
  'proxy-authorization',
  'te',
  'trailer',
  'transfer-encoding',
  'upgrade',
]);

function log(message) {
  console.log(`[jarvis-edge] ${message}`);
}

function logError(message) {
  console.error(`[jarvis-edge] ${message}`);
}

// --------------------------------------------------------------------------- //
// Access token
// --------------------------------------------------------------------------- //
function readDotEnv() {
  const values = {};
  try {
    const raw = fs.readFileSync(path.join(ROOT, '.env'), 'utf8');
    for (const line of raw.split(/\r?\n/)) {
      const trimmed = line.trim();
      if (!trimmed || trimmed.startsWith('#')) continue;
      const index = trimmed.indexOf('=');
      if (index === -1) continue;
      values[trimmed.slice(0, index).trim()] = trimmed.slice(index + 1).trim();
    }
  } catch {
    // No .env is a normal deployment: the platform may inject the token.
  }
  return values;
}

const dotenv = readDotEnv();

/**
 * Well-known fallback token.
 *
 * A preview container or a phone browser has no way to read a randomly
 * generated token, so when nothing is configured the edge uses this fixed,
 * memorable value. It is PUBLIC and GUESSABLE: that is only defensible while
 * the backend runs with LLM_PROVIDER=none, executes nothing and stores no
 * secrets. Configure JARVIS_ACCESS_TOKEN - or set
 * JARVIS_REQUIRE_EXPLICIT_TOKEN=true - before this assistant keeps anything
 * real.
 */
const DEFAULT_ACCESS_TOKEN = 'jarvis1234';

/** True when the operator has refused the well-known default. */
function explicitTokenRequired() {
  const raw = process.env.JARVIS_REQUIRE_EXPLICIT_TOKEN ?? dotenv.JARVIS_REQUIRE_EXPLICIT_TOKEN ?? '';
  return ['1', 'true', 'yes', 'on'].includes(String(raw).trim().toLowerCase());
}

function resolveAccessToken() {
  const configured = [
    process.env.JARVIS_ACCESS_TOKEN,
    process.env.WS_AUTH_TOKEN,
    dotenv.JARVIS_ACCESS_TOKEN,
    dotenv.WS_AUTH_TOKEN,
  ].find((value) => typeof value === 'string' && value.trim().length > 0);
  if (configured) return configured.trim();

  // Opt-in hardening: refuse the well-known default and generate a random token
  // instead, persisted so a restart does not lock the operator out.
  if (explicitTokenRequired()) {
    const tokenPath = path.join(ROOT, '.jarvis-access-token');
    try {
      const existing = fs.readFileSync(tokenPath, 'utf8').trim();
      if (existing) return existing;
    } catch {
      // fall through to generation
    }
    const generated = crypto.randomBytes(24).toString('base64url');
    try {
      fs.writeFileSync(tokenPath, generated, { mode: 0o600 });
    } catch (error) {
      logError(`could not persist the generated access token: ${error.code ?? 'write failed'}`);
    }
    return generated;
  }

  return DEFAULT_ACCESS_TOKEN;
}

const ACCESS_TOKEN = resolveAccessToken();

function digest(value) {
  return crypto.createHash('sha256').update(String(value), 'utf8').digest();
}

/** Constant-time comparison. Hashing first keeps the compared lengths equal. */
function tokenMatches(presented) {
  if (typeof presented !== 'string' || presented.length === 0) return false;
  return crypto.timingSafeEqual(digest(presented), digest(ACCESS_TOKEN));
}

/** `Authorization: Bearer` wins so a native client keeps the secret out of logs. */
function presentedToken(req, url) {
  const header = req.headers.authorization;
  if (typeof header === 'string' && header.toLowerCase().startsWith('bearer ')) {
    return header.slice(7).trim();
  }
  const queryValue = url.searchParams.get('token');
  return typeof queryValue === 'string' ? queryValue : null;
}

function allowedOrigins() {
  const raw = process.env.ALLOWED_ORIGINS || dotenv.ALLOWED_ORIGINS || '';
  return raw
    .split(',')
    .map((entry) => entry.trim().toLowerCase().replace(/\/+$/, ''))
    .filter(Boolean);
}

// --------------------------------------------------------------------------- //
// Origin check at the edge
// --------------------------------------------------------------------------- //
const CONTROL_OR_SPACE = /[\u0000-\u001f\u007f\s]/;

/**
 * Refuse a cross-origin WebSocket handshake.
 *
 * Hostnames are compared, not ports: on the public edge a different port on the
 * same hostname is the same registrant, and requiring an exact scheme/port
 * match would mean every handshake behind the platform's TLS terminator fails
 * unless `X-Forwarded-Proto` happened to be set. The scheme-aware comparison
 * still runs in the backend, on the normalised pair this edge sends it.
 *
 * An absent `Origin` is allowed: native clients send none, and absence is not
 * a credential.
 */
function originAllowed(req) {
  const origin = req.headers.origin;
  if (!origin) return { ok: true, reason: 'no_origin' };
  if (typeof origin !== 'string' || CONTROL_OR_SPACE.test(origin)) {
    return { ok: false, reason: 'origin_malformed' };
  }

  let parsed;
  try {
    parsed = new URL(origin);
  } catch {
    return { ok: false, reason: 'origin_malformed' };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return { ok: false, reason: 'origin_malformed' };
  }

  const normalised = `${parsed.protocol}//${parsed.host}`.toLowerCase();
  if (allowedOrigins().includes(normalised.replace(/\/+$/, ''))) {
    return { ok: true, reason: 'allowlisted' };
  }

  const hostHeader = req.headers.host;
  if (typeof hostHeader !== 'string' || !hostHeader || CONTROL_OR_SPACE.test(hostHeader)) {
    return { ok: false, reason: 'host_malformed' };
  }

  let hostName;
  try {
    hostName = new URL(`http://${hostHeader}`).hostname.toLowerCase();
  } catch {
    return { ok: false, reason: 'host_malformed' };
  }

  if (parsed.hostname.toLowerCase() !== hostName) {
    return { ok: false, reason: 'origin_rejected' };
  }
  return { ok: true, reason: 'same_origin' };
}

function clientIp(req) {
  const forwarded = req.headers['x-forwarded-for'];
  if (typeof forwarded === 'string' && forwarded.trim()) {
    return forwarded.split(',')[0].trim();
  }
  return req.socket?.remoteAddress ?? '';
}

/** The scheme the browser used, as reported by the platform's terminator. */
function clientScheme(req) {
  const forwarded = req.headers['x-forwarded-proto'];
  if (typeof forwarded === 'string' && forwarded.trim()) {
    return forwarded.split(',')[0].trim().toLowerCase() === 'https' ? 'https' : 'http';
  }
  if (req.socket?.encrypted) return 'https';
  return 'http';
}

// --------------------------------------------------------------------------- //
// Python backend child process
// --------------------------------------------------------------------------- //
let backend = null;
let restarts = 0;
let shuttingDown = false;
let backendError = '';
let backendSpawnedAt = 0;
let backendStarting = false;

/** Interpreter that was actually verified and spawned, for diagnostics. */
let backendInterpreter = '';

/** Trailing Python stderr lines. Written to the server log, never to a client. */
const backendStderrTail = [];

/**
 * Readiness is live state, not a promise resolved once at boot.
 *
 * The previous shape (`backendReady = waitForBackend()`) latched `false` for
 * the whole process lifetime: a container that took longer than the boot
 * budget, or a backend that crashed and was restarted, left `/api/health`
 * answering 503 forever even after the backend was listening.
 */
let probeInFlight = null;
let lastProbe = { at: 0, ready: false };

/* --------------------------------------------------------------------------- //
 * AI brain provider
 * --------------------------------------------------------------------------- //
 * The edge hands the Python backend one provider to use. Gemini is reached
 * through Google's OpenAI-compatible endpoint, so the backend needs no extra
 * client - only a base URL, a model and a key; ``backend/config.py`` resolves
 * the Gemini defaults when LLM_PROVIDER=gemini and LLM_BASE_URL is left alone.
 *
 * A provider is selected only when a key exists to go with it. This used to
 * force gemini with a placeholder key, which booted with a provider advertised
 * in `/api/health` and then failed every single chat answer upstream
 * (`llm_upstream_error`, HTTP 502) - from the dashboard that is
 * indistinguishable from a broken backend. With no key the honest setting is
 * `none`: health reports `llm_configured: false` and a chat request is refused
 * with `llm_not_configured`, which names exactly what is missing.
 */
function firstNonEmpty(...values) {
  return values.find((value) => typeof value === 'string' && value.trim().length > 0);
}

/** Private site-packages the edge may bootstrap into, reused across restarts. */
function depsDir() {
  return path.join(ROOT, '.pydeps');
}

/** ROOT and the private dependency directory, ahead of anything inherited. */
function pythonPath() {
  return [depsDir(), ROOT].join(path.delimiter);
}

function backendEnv() {
  const env = {
    ...process.env,
    JARVIS_HOST: BACKEND_HOST,
    JARVIS_PORT: String(BACKEND_PORT),
    WS_REQUIRE_LOOPBACK: 'true',
    WS_AUTH_TOKEN: ACCESS_TOKEN,
    PYTHONUNBUFFERED: '1',
  };
  // Never let an inherited 0.0.0.0 bind leak into the child.
  env.JARVIS_HOST = BACKEND_HOST;
  // Keep `backend.main` importable whatever the child's working directory is,
  // and put a bootstrapped dependency directory ahead of the inherited path.
  env.PYTHONPATH = process.env.PYTHONPATH
    ? `${pythonPath()}${path.delimiter}${process.env.PYTHONPATH}`
    : pythonPath();
  if (!env.DB_PATH) {
    env.DB_PATH = process.env.SITE_DB_PATH || path.join(ROOT, 'jarvis_memory.sqlite3');
  }

  // Process environment outranks the .env file in pydantic-settings, so setting
  // LLM_PROVIDER here also overrides a shipped `.env` value.
  const provider = String(
    firstNonEmpty(process.env.LLM_PROVIDER, dotenv.LLM_PROVIDER) ?? '',
  )
    .trim()
    .toLowerCase();
  const key = firstNonEmpty(
    process.env.GEMINI_API_KEY,
    process.env.LLM_API_KEY,
    dotenv.LLM_API_KEY,
  );

  if (provider === 'none') {
    env.LLM_PROVIDER = 'none';
    delete env.LLM_API_KEY;
  } else if (key) {
    env.LLM_PROVIDER = provider || 'gemini';
    env.LLM_API_KEY = key;
    log(`AI provider: ${env.LLM_PROVIDER} with a configured key`);
  } else if (provider === 'ollama') {
    env.LLM_PROVIDER = 'ollama';
  } else {
    env.LLM_PROVIDER = 'none';
    delete env.LLM_API_KEY;
    log(
      'AI provider: none - no LLM key is configured, so chat requests are refused with ' +
        'llm_not_configured. Set GEMINI_API_KEY (or LLM_PROVIDER + LLM_API_KEY) to answer chat.',
    );
  }
  return env;
}

/**
 * Run a command to completion without blocking the event loop.
 *
 * Used for the interpreter probe and the dependency install. `spawn` with an
 * argv array: no shell is involved, so nothing here can be turned into command
 * injection by an environment value (CWE-78). Output is bounded to the last
 * 4 KiB of each stream, and the child is killed if it exceeds its budget.
 */
function runToCompletion(command, args, options = {}) {
  return new Promise((resolve) => {
    const timeoutMs = Number.isFinite(options.timeout) ? options.timeout : 60_000;
    let child;
    try {
      child = spawn(command, args, {
        cwd: options.cwd ?? ROOT,
        env: options.env ?? process.env,
        stdio: ['ignore', 'pipe', 'pipe'],
      });
    } catch (error) {
      resolve({ ok: false, code: null, stdout: '', stderr: String(error?.code ?? 'spawn failed') });
      return;
    }

    let stdout = '';
    let stderr = '';
    let settled = false;

    const finish = (payload) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      resolve(payload);
    };

    const timer = setTimeout(() => {
      child.kill('SIGKILL');
      finish({
        ok: false,
        code: null,
        stdout,
        stderr: `${stderr}\ntimed out after ${timeoutMs}ms`.trim(),
      });
    }, timeoutMs);

    child.stdout?.on('data', (chunk) => {
      stdout = (stdout + chunk).slice(-4096);
    });
    child.stderr?.on('data', (chunk) => {
      stderr = (stderr + chunk).slice(-4096);
    });
    child.on('error', (error) => {
      finish({ ok: false, code: null, stdout, stderr: String(error?.code ?? 'spawn failed') });
    });
    child.on('exit', (code, signal) => {
      finish({ ok: code === 0, code, stdout, stderr, signal });
    });
  });
}

function lastLine(text) {
  return (
    String(text ?? '')
      .split(/\r?\n/)
      .map((line) => line.trim())
      .filter(Boolean)
      .pop() ?? ''
  );
}

/**
 * Prefix each backend line and keep the last few error lines for diagnostics.
 *
 * Prefixing per chunk (the previous approach) glued a multi-line Python
 * traceback onto a single log line - exactly when a readable stderr matters.
 */
function attachLineLogger(stream, prefix, isError) {
  if (!stream) return;
  let buffered = '';

  const emit = (line) => {
    const text = line.replace(/\s+$/, '');
    if (!text) return;
    if (isError) {
      backendStderrTail.push(text);
      if (backendStderrTail.length > STDERR_TAIL_LINES) backendStderrTail.shift();
      process.stderr.write(`${prefix} ${text}\n`);
      return;
    }
    process.stdout.write(`${prefix} ${text}\n`);
  };

  stream.setEncoding?.('utf8');
  stream.on('data', (chunk) => {
    buffered += chunk;
    const lines = buffered.split(/\r?\n/);
    buffered = lines.pop() ?? '';
    // A single unterminated line must not grow without bound.
    if (buffered.length > 4096) {
      emit(buffered.slice(0, 4096));
      buffered = '';
    }
    for (const line of lines) emit(line);
  });
  stream.on('end', () => {
    if (buffered) emit(buffered);
  });
}

/**
 * Candidate interpreters, best first: an explicit override, the project's own
 * virtualenvs (what a developer machine has), then the system pythons. The
 * published container is not the development one, so guessing a single binary
 * name is what makes a deploy fragile.
 */
function pythonCandidates() {
  const seen = new Set();
  const list = [];
  const push = (value) => {
    const candidate = typeof value === 'string' ? value.trim() : '';
    if (!candidate || seen.has(candidate)) return;
    seen.add(candidate);
    list.push(candidate);
  };
  push(process.env.PYTHON_BIN);
  push(path.join(ROOT, '.venv', 'bin', 'python3'));
  push(path.join(ROOT, '.venv', 'bin', 'python'));
  push(path.join(ROOT, 'venv', 'bin', 'python3'));
  push('/usr/local/bin/python3');
  push('/usr/bin/python3');
  push('python3');
  push('python');
  return list;
}

/** Can this interpreter import everything `backend/main.py` needs? */
async function probeInterpreter(python, env) {
  const result = await runToCompletion(
    python,
    ['-c', 'import fastapi, uvicorn, pydantic_settings, httpx; print(uvicorn.__version__)'],
    { env, timeout: INTERPRETER_PROBE_TIMEOUT_MS },
  );
  if (result.ok) return { ok: true, version: lastLine(result.stdout) || 'unknown' };
  return {
    ok: false,
    detail: lastLine(result.stderr) || `exit code ${result.code ?? 'null'}`,
  };
}

async function resolveInterpreter() {
  for (const candidate of pythonCandidates()) {
    // An absolute path that is not there is not worth a spawn attempt.
    if (path.isAbsolute(candidate) && !fs.existsSync(candidate)) continue;
    const probe = await probeInterpreter(candidate, backendEnv());
    if (probe.ok) {
      if (candidate !== backendInterpreter) {
        log(`python interpreter: ${candidate} (uvicorn ${probe.version})`);
      }
      return candidate;
    }
    logError(`python candidate ${candidate} cannot run the backend: ${probe.detail}`);
  }
  return null;
}

/**
 * Install the requirements into a private directory when the image has none.
 *
 * A published container may be a slim Node image: python3 present, FastAPI
 * absent. Without this the edge spawns a backend that dies on import and the
 * dashboard can only report the backend as unreachable. Versions come from the
 * pinned `requirements.txt`, no shell is involved, and the attempt is bounded:
 * if pip or the network is missing the failure is logged and the edge keeps
 * reporting the backend as unavailable rather than pretending.
 */
async function bootstrapDependencies(python, env) {
  const optOut = String(process.env.JARVIS_AUTO_INSTALL_PY_DEPS ?? '').trim().toLowerCase();
  if (['0', 'false', 'no', 'off'].includes(optOut)) {
    logError('JARVIS_AUTO_INSTALL_PY_DEPS is off: not installing the backend dependencies');
    return false;
  }

  const requirements = path.join(ROOT, 'requirements.txt');
  if (!fs.existsSync(requirements)) {
    logError(`no requirements.txt at ${requirements}: cannot install the backend dependencies`);
    return false;
  }

  log(`installing Python requirements into ${depsDir()}: readiness is delayed until this ends`);
  const result = await runToCompletion(
    python,
    [
      '-m',
      'pip',
      'install',
      '--disable-pip-version-check',
      '--no-input',
      '--no-color',
      '--target',
      depsDir(),
      '-r',
      requirements,
    ],
    {
      env: { ...env, PIP_NO_INPUT: '1', PIP_DISABLE_PIP_VERSION_CHECK: '1' },
      timeout: DEPS_INSTALL_TIMEOUT_MS,
    },
  );

  if (result.ok) {
    log('Python requirements installed into the private package directory');
    return true;
  }
  logError(
    `dependency install failed: ${lastLine(result.stderr) || `exit code ${result.code ?? 'null'}`}`,
  );
  return false;
}

function scheduleBackendRestart() {
  if (shuttingDown) return;
  if (restarts >= MAX_BACKEND_RESTARTS) {
    logError(
      `backend restart budget exhausted (${MAX_BACKEND_RESTARTS} attempts); ` +
        '/api/health reports the backend as unavailable',
    );
    return;
  }
  restarts += 1;
  const delay = 1000 * 2 ** (restarts - 1);
  log(`restarting backend in ${delay}ms (attempt ${restarts}/${MAX_BACKEND_RESTARTS})`);
  setTimeout(() => {
    startBackend();
  }, delay);
}

async function startBackend() {
  if (shuttingDown || backendStarting) return;
  backendStarting = true;

  try {
    let python = await resolveInterpreter();

    if (!python) {
      const seed = pythonCandidates().find(
        (candidate) => !path.isAbsolute(candidate) || fs.existsSync(candidate),
      );
      if (seed) {
        logError('no interpreter could import the backend dependencies; trying a private install');
        if (await bootstrapDependencies(seed, backendEnv())) {
          python = await resolveInterpreter();
        }
      }
    }

    if (!python) {
      backendError =
        'the Python backend cannot start: no interpreter could import fastapi/uvicorn ' +
        '(install requirements.txt, or point PYTHON_BIN at a suitable python3)';
      logError(backendError);
      scheduleBackendRestart();
      return;
    }

    backendInterpreter = python;
    spawnBackend(python);
  } finally {
    backendStarting = false;
  }
}

function spawnBackend(python) {
  const child = spawn(
    python,
    [
      '-m',
      'uvicorn',
      'backend.main:app',
      '--host',
      BACKEND_HOST,
      '--port',
      String(BACKEND_PORT),
      '--app-dir',
      ROOT,
      '--log-level',
      'info',
      '--no-access-log',
    ],
    { cwd: ROOT, env: backendEnv(), stdio: ['ignore', 'pipe', 'pipe'] },
  );

  backend = child;
  backendSpawnedAt = Date.now();
  backendStderrTail.length = 0;

  attachLineLogger(child.stdout, '[jarvis-backend]', false);
  // uvicorn writes its startup lines to stderr too, so the label names the
  // stream rather than implying a failure.
  attachLineLogger(child.stderr, '[jarvis-backend:stderr]', true);

  child.on('error', (error) => {
    backendError = `could not start the Python backend with ${python} (${error.code ?? 'spawn failed'})`;
    logError(backendError);
    if (error.code === 'ENOENT') {
      logError(`no executable at ${python}: check PYTHON_BIN and PATH`);
    }
  });

  child.on('exit', (code, signal) => {
    if (shuttingDown) return;
    const uptime = Date.now() - backendSpawnedAt;
    backendError = `backend exited (code=${code ?? 'null'}, signal=${signal ?? 'none'}) after ${uptime}ms`;
    logError(backendError);

    const tail = backendStderrTail.slice(-3).join(' | ');
    if (tail) logError(`python stderr: ${tail}`);
    if (/no module named/i.test(tail)) {
      logError(
        'the interpreter is missing a backend dependency: install requirements.txt ' +
          'or point PYTHON_BIN at an interpreter that has it',
      );
    }

    // A child that ran for a while and then died is a new incident rather than
    // part of a crash loop, so it gets the full restart budget again.
    if (uptime > 60_000) restarts = 0;
    scheduleBackendRestart();
  });

  log(`backend spawned: ${python} ${BACKEND_HOST}:${BACKEND_PORT} (pid ${child.pid ?? '?'})`);
}

function probeBackend() {
  return new Promise((resolve) => {
    const req = http.get(
      {
        host: BACKEND_HOST,
        port: BACKEND_PORT,
        path: '/api/health',
        timeout: 2000,
        headers: { host: `${BACKEND_HOST}:${BACKEND_PORT}` },
      },
      (res) => {
        res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on('error', () => resolve(false));
    req.on('timeout', () => {
      req.destroy();
      resolve(false);
    });
  });
}

/** One probe at a time: concurrent callers share the in-flight result. */
function probeNow() {
  if (probeInFlight) return probeInFlight;
  probeInFlight = probeBackend().then(
    (ok) => {
      lastProbe = { at: Date.now(), ready: ok };
      probeInFlight = null;
      return ok;
    },
    () => {
      lastProbe = { at: Date.now(), ready: false };
      probeInFlight = null;
      return false;
    },
  );
  return probeInFlight;
}

/**
 * Is the backend listening on its port right now?
 *
 * `maxWaitMs > 0` polls until the deadline, so a cold container answers the
 * first request instead of failing it with a bare connection error. A positive
 * answer is reused for READY_CACHE_MS; a negative one never is, because that is
 * the one that has to be able to change.
 */
async function backendReadyNow(maxWaitMs = 0) {
  const deadline = Date.now() + Math.max(0, maxWaitMs);
  for (;;) {
    if (lastProbe.ready && Date.now() - lastProbe.at < READY_CACHE_MS) return true;
    if (await probeNow()) return true;
    if (Date.now() >= deadline) return false;
    await new Promise((resolve) => setTimeout(resolve, 350));
  }
}

// --------------------------------------------------------------------------- //
// HTTP helpers
// --------------------------------------------------------------------------- //
function sendJson(res, status, payload) {
  const body = JSON.stringify(payload);
  res.writeHead(status, {
    ...SECURITY_HEADERS,
    'Content-Type': 'application/json; charset=utf-8',
    'Content-Length': Buffer.byteLength(body),
    'Cache-Control': 'no-store',
  });
  res.end(body);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    let size = 0;
    let settled = false;
    const finish = (fn, value) => {
      if (settled) return;
      settled = true;
      fn(value);
    };
    req.on('data', (chunk) => {
      size += chunk.length;
      if (size > MAX_BODY_BYTES) {
        finish(reject, Object.assign(new Error('body too large'), { code: 'too_large' }));
        req.destroy();
        return;
      }
      chunks.push(chunk);
    });
    req.on('end', () => finish(resolve, Buffer.concat(chunks)));
    req.on('error', (error) => finish(reject, error));
  });
}

/** Path + query for the backend, with the access token removed. */
function upstreamPath(url) {
  const search = new URLSearchParams(url.searchParams);
  search.delete('token');
  const query = search.toString();
  return query ? `${url.pathname}?${query}` : url.pathname;
}

function forwardHeaders(req) {
  const headers = {};
  for (const [name, value] of Object.entries(req.headers)) {
    const lower = name.toLowerCase();
    if (lower === 'host' || lower === 'authorization' || HOP_BY_HOP.has(lower)) continue;
    if (value !== undefined) headers[lower] = value;
  }
  const hostHeader = typeof req.headers.host === 'string' ? req.headers.host : `${BACKEND_HOST}:${BACKEND_PORT}`;

  headers.host = hostHeader;
  // The backend compares Origin against Host using the scheme of the request it
  // receives. This hop is cleartext, so present a consistent cleartext pair;
  // the real cross-origin decision was made above, on the browser's values.
  headers.origin = `http://${hostHeader}`;
  headers.authorization = `Bearer ${ACCESS_TOKEN}`;
  headers['x-forwarded-proto'] = clientScheme(req);
  headers['x-forwarded-host'] = hostHeader;
  headers['x-forwarded-for'] = clientIp(req);
  return headers;
}

function proxyHttp(req, res, url) {
  const gateway = (status, payload) => {
    if (!res.headersSent) sendJson(res, status, payload);
    else res.destroy();
  };

  readBody(req)
    .then((body) => {
      const headers = forwardHeaders(req);
      headers['content-length'] = String(body.length);

      const upstream = http.request(
        {
          host: BACKEND_HOST,
          port: BACKEND_PORT,
          method: req.method,
          path: upstreamPath(url),
          headers,
          timeout: UPSTREAM_TIMEOUT_MS,
        },
        (upstreamRes) => {
          const responseHeaders = {};
          for (const [name, value] of Object.entries(upstreamRes.headers)) {
            if (value === undefined) continue;
            if (HOP_BY_HOP.has(name.toLowerCase())) continue;
            responseHeaders[name] = value;
          }
          res.writeHead(upstreamRes.statusCode ?? 502, responseHeaders);
          upstreamRes.pipe(res);
          upstreamRes.on('error', () => res.destroy());
        },
      );

      upstream.on('timeout', () => upstream.destroy(Object.assign(new Error('timeout'), { code: 'timeout' })));
      upstream.on('error', (error) => {
        logError(`upstream request failed: ${error.code ?? error.message}`);
        gateway(502, {
          ok: false,
          text: '',
          error_code: error.code === 'timeout' ? 'upstream_timeout' : 'upstream_unavailable',
          error_message: 'The JARVIS backend did not answer.',
          retryable: true,
        });
      });

      upstream.end(body);
    })
    .catch((error) => {
      if (error.code === 'too_large') {
        gateway(413, {
          ok: false,
          text: '',
          error_code: 'request_too_large',
          error_message: 'The request body is larger than the edge accepts.',
          retryable: false,
        });
        return;
      }
      logError(`request body could not be read: ${error.code ?? error.message}`);
      gateway(400, {
        ok: false,
        text: '',
        error_code: 'request_invalid',
        error_message: 'The request body could not be read.',
        retryable: false,
      });
    });
}

// --------------------------------------------------------------------------- //
// Static dashboard
// --------------------------------------------------------------------------- //
function serveStatic(req, res, url) {
  if (req.method !== 'GET' && req.method !== 'HEAD') {
    res.writeHead(405, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Method Not Allowed');
    return;
  }

  let relative;
  try {
    relative = decodeURIComponent(url.pathname);
  } catch {
    res.writeHead(400, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }
  if (relative.includes('\u0000')) {
    res.writeHead(400, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Bad Request');
    return;
  }
  if (relative === '/' || relative === '') relative = '/index.html';

  const resolved = path.resolve(path.join(DIST, relative));
  if (resolved !== DIST && !resolved.startsWith(DIST + path.sep)) {
    res.writeHead(404, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }

  let stat;
  try {
    stat = fs.statSync(resolved);
  } catch {
    res.writeHead(404, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }
  // No directory listing: a directory is simply not a file.
  if (!stat.isFile()) {
    res.writeHead(404, { ...SECURITY_HEADERS, 'Content-Type': 'text/plain; charset=utf-8' });
    res.end('Not Found');
    return;
  }

  const type = MIME.get(path.extname(resolved).toLowerCase()) ?? 'application/octet-stream';
  res.writeHead(200, {
    ...SECURITY_HEADERS,
    'Content-Type': type,
    'Content-Length': stat.size,
    'Cache-Control': 'no-cache',
  });
  if (req.method === 'HEAD') {
    res.end();
    return;
  }
  const stream = fs.createReadStream(resolved);
  stream.on('error', () => res.destroy());
  stream.pipe(res);
}

// --------------------------------------------------------------------------- //
// WebSocket upgrade
// --------------------------------------------------------------------------- //
function rejectSocket(socket, status, statusText, payload) {
  const body = JSON.stringify(payload ?? {});
  const head =
    `HTTP/1.1 ${status} ${statusText}\r\n` +
    'Content-Type: application/json; charset=utf-8\r\n' +
    `Content-Length: ${Buffer.byteLength(body)}\r\n` +
    'Connection: close\r\n' +
    `Content-Security-Policy: ${CONTENT_SECURITY_POLICY}\r\n` +
    'X-Content-Type-Options: nosniff\r\n' +
    'Cache-Control: no-store\r\n' +
    '\r\n' +
    body;
  try {
    socket.write(head);
    socket.end();
  } catch {
    // The peer is already gone; nothing to report.
  }
  setTimeout(() => socket.destroy(), 1000).unref?.();
}

function proxyUpgrade(req, socket, head) {
  let url;
  try {
    url = new URL(req.url ?? '/', 'http://edge.invalid');
  } catch {
    rejectSocket(socket, 400, 'Bad Request', { error_code: 'request_invalid' });
    return;
  }

  if (!url.pathname.startsWith('/ws/')) {
    rejectSocket(socket, 404, 'Not Found', { error_code: 'not_found' });
    return;
  }

  if (!tokenMatches(presentedToken(req, url))) {
    log(`websocket rejected before upgrade: access_token_invalid (${clientIp(req)})`);
    rejectSocket(socket, 401, 'Unauthorized', { error_code: 'access_token_invalid' });
    return;
  }

  const origin = originAllowed(req);
  if (!origin.ok) {
    log(`websocket rejected before upgrade: ${origin.reason} (${clientIp(req)})`);
    rejectSocket(socket, 403, 'Forbidden', { error_code: origin.reason });
    return;
  }

  const headers = forwardHeaders(req);
  headers.connection = 'Upgrade';
  headers.upgrade = req.headers.upgrade ?? 'websocket';
  if (typeof req.headers['sec-websocket-key'] === 'string') {
    headers['sec-websocket-key'] = req.headers['sec-websocket-key'];
  }
  if (typeof req.headers['sec-websocket-version'] === 'string') {
    headers['sec-websocket-version'] = req.headers['sec-websocket-version'];
  }
  if (typeof req.headers['sec-websocket-protocol'] === 'string') {
    headers['sec-websocket-protocol'] = req.headers['sec-websocket-protocol'];
  }

  const upstream = http.request({
    host: BACKEND_HOST,
    port: BACKEND_PORT,
    method: 'GET',
    path: upstreamPath(url),
    headers,
    timeout: 15_000,
  });

  upstream.on('upgrade', (upstreamRes, upstreamSocket, upstreamHead) => {
    upstream.setTimeout(0);
    let handshake = 'HTTP/1.1 101 Switching Protocols\r\n';
    for (let i = 0; i < upstreamRes.rawHeaders.length; i += 2) {
      handshake += `${upstreamRes.rawHeaders[i]}: ${upstreamRes.rawHeaders[i + 1]}\r\n`;
    }
    handshake += '\r\n';
    if (!socket.destroyed) socket.write(handshake);
    if (upstreamHead?.length) socket.write(upstreamHead);
    if (head?.length) upstreamSocket.write(head);

    socket.pipe(upstreamSocket);
    upstreamSocket.pipe(socket);

    const closeBoth = () => {
      if (!socket.destroyed) socket.destroy();
      if (!upstreamSocket.destroyed) upstreamSocket.destroy();
    };
    socket.on('error', closeBoth);
    socket.on('close', closeBoth);
    upstreamSocket.on('error', closeBoth);
    upstreamSocket.on('close', closeBoth);
  });

  // The backend refuses a handshake with HTTP 403 before upgrading; relay it.
  upstream.on('response', (upstreamRes) => {
    const chunks = [];
    upstreamRes.on('data', (chunk) => {
      if (chunks.length < 8) chunks.push(chunk);
    });
    upstreamRes.on('end', () => {
      log(`backend refused the upgrade with ${upstreamRes.statusCode}`);
      rejectSocket(socket, upstreamRes.statusCode ?? 403, upstreamRes.statusMessage || 'Forbidden', {
        error_code: 'backend_rejected',
      });
    });
  });

  upstream.on('timeout', () => upstream.destroy(Object.assign(new Error('timeout'), { code: 'timeout' })));
  upstream.on('error', (error) => {
    logError(`upgrade to the backend failed: ${error.code ?? error.message}`);
    rejectSocket(socket, 502, 'Bad Gateway', { error_code: 'upstream_unavailable' });
  });

  upstream.end();
}

// --------------------------------------------------------------------------- //
// Server
// --------------------------------------------------------------------------- //
const server = http.createServer((req, res) => {
  let url;
  try {
    url = new URL(req.url ?? '/', 'http://edge.invalid');
  } catch {
    sendJson(res, 400, { ok: false, error_code: 'request_invalid' });
    return;
  }

  if (url.pathname.startsWith('/api/')) {
    // Liveness is the one route the platform probes before the backend is up.
    if (url.pathname === '/api/health' && req.method === 'GET') {
      backendReadyNow(HEALTH_READY_WAIT_MS).then((ready) => {
        if (!ready) {
          // Deliberately coarse: this route is unauthenticated, so it must not
          // report a filesystem path, an exit code or interpreter details. The
          // specifics are already in the server log (CWE-209).
          sendJson(res, 503, {
            status: 'unavailable',
            proxy: 'ok',
            backend: false,
            reason: 'backend_not_ready',
            detail: 'the Python backend is not answering yet',
            retryable: true,
          });
          return;
        }
        proxyHttp(req, res, url);
      });
      return;
    }

    if (!tokenMatches(presentedToken(req, url))) {
      sendJson(res, 401, {
        ok: false,
        text: '',
        error_code: 'access_token_invalid',
        error_message: 'A valid access token is required for this endpoint.',
        retryable: false,
      });
      return;
    }

    /* Wait for the backend port before proxying. Without this a cold container
       answered the first chat with a bare 502 and the dashboard showed a
       network error, even though the backend was seconds from ready. */
    backendReadyNow(PROXY_READY_WAIT_MS).then((ready) => {
      if (!ready) {
        logError(`refusing ${req.method} ${url.pathname}: backend not ready on ${BACKEND_HOST}:${BACKEND_PORT}`);
        sendJson(res, 503, {
          ok: false,
          text: '',
          error_code: 'backend_unavailable',
          error_message: 'The JARVIS backend is not listening yet.',
          retryable: true,
        });
        return;
      }
      proxyHttp(req, res, url);
    });
    return;
  }

  serveStatic(req, res, url);
});

server.on('upgrade', (req, socket, head) => {
  socket.on('error', () => socket.destroy());
  try {
    proxyUpgrade(req, socket, head);
  } catch (error) {
    logError(`upgrade handler failed: ${error.message}`);
    rejectSocket(socket, 500, 'Internal Server Error', { error_code: 'internal_error' });
  }
});

server.on('clientError', (error, socket) => {
  if (!socket.destroyed) {
    socket.end('HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n');
  }
});

// The edge must not take the site down because one handler threw.
process.on('uncaughtException', (error) => {
  logError(`uncaught exception: ${error.stack ?? error.message}`);
});
process.on('unhandledRejection', (reason) => {
  logError(`unhandled rejection: ${String(reason)}`);
});

function shutdown(signal) {
  shuttingDown = true;
  log(`received ${signal}, stopping`);
  if (backend && !backend.killed) backend.kill('SIGTERM');
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 5000).unref?.();
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));

if (!fs.existsSync(path.join(DIST, 'index.html'))) {
  logError('dist/index.html is missing: run `npm run build` before `npm start`');
}

server.on('error', (error) => {
  if (error.code === 'EADDRINUSE') {
    logError(`port ${PORT} is already in use: another edge is running in this container`);
  } else {
    logError(`the edge could not listen on ${BIND_HOST}:${PORT}: ${error.code ?? error.message}`);
  }
  process.exit(1);
});

server.listen(PORT, BIND_HOST, () => {
  log(`listening on http://${BIND_HOST}:${PORT}`);
  log(`proxying /api and /ws to ${BACKEND_HOST}:${BACKEND_PORT}`);
  log(`dashboard: GET /?token=<access token>`);
  if (resolveAccessTokenFromEnv()) {
    log('access token: configured via environment or .env');
  } else if (explicitTokenRequired()) {
    // Generated, so the operator has no other way to learn it.
    log(`access token (generated): ${ACCESS_TOKEN}`);
  } else {
    log(`access token (public default): ${ACCESS_TOKEN}`);
    logError(
      'using the public default token: anyone who knows it can reach /api and /ws. ' +
        'Set JARVIS_ACCESS_TOKEN, or JARVIS_REQUIRE_EXPLICIT_TOKEN=true, before storing anything real.',
    );
  }
  backendReadyNow(READY_TIMEOUT_MS).then((ready) => {
    if (ready) {
      log(
        `backend is ready on ${BACKEND_HOST}:${BACKEND_PORT} ` +
          `(interpreter: ${backendInterpreter || 'unknown'})`,
      );
      return;
    }
    logError(
      `backend did not become ready within ${READY_TIMEOUT_MS}ms: ` +
        (backendError || `no answer from ${BACKEND_HOST}:${BACKEND_PORT}`),
    );
    if (backendStderrTail.length) {
      logError(`python stderr: ${backendStderrTail.slice(-3).join(' | ')}`);
    }
  });
});

/**
 * Resolve the interpreter and spawn only after the socket is bound.
 *
 * An edge that is listening and answers 503 while it warms up is visible in the
 * logs and to the platform's health probe; an edge that never bound because a
 * blocking interpreter probe ran first is simply gone.
 */
setImmediate(() => {
  startBackend();
});

function resolveAccessTokenFromEnv() {
  return [process.env.JARVIS_ACCESS_TOKEN, process.env.WS_AUTH_TOKEN, dotenv.JARVIS_ACCESS_TOKEN, dotenv.WS_AUTH_TOKEN]
    .some((value) => typeof value === 'string' && value.trim().length > 0);
}
