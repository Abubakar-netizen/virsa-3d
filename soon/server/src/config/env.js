import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SERVER_ROOT = path.resolve(__dirname, '../..');
const serverRoot = SERVER_ROOT;

const isProd = process.env.NODE_ENV === 'production';
const isVercel = Boolean(process.env.VERCEL);
const baseDataDir = isVercel
  ? '/tmp/virsa3d'
  : process.env.DATA_DIR
    ? path.resolve(process.env.DATA_DIR)
    : path.resolve(SERVER_ROOT, 'data');

function resolveAuthSecret() {
  const configured = process.env.AUTH_SECRET?.trim();
  if (configured && configured.length >= 32) {
    return configured;
  }
  if (isProd && !isVercel) {
    throw new Error('FATAL: AUTH_SECRET must be set (>= 32 chars) in production.');
  }
  const secretPath = path.join(baseDataDir, '.auth_secret');
  try {
    if (fs.existsSync(secretPath)) {
      const saved = fs.readFileSync(secretPath, 'utf8').trim();
      if (saved.length >= 32) {
        return saved;
      }
    }
    fs.mkdirSync(baseDataDir, { recursive: true });
    // On Vercel serverless fallback, derive a stable deployment secret so sessions survive warm lambda recycling
    const generated = isVercel
      ? crypto
          .createHmac('sha256', process.env.VERCEL_PROJECT_ID || 'virsa3d-vercel')
          .update(process.env.VERCEL_URL || 'virsa3d-preserving-heritage')
          .digest('hex')
      : crypto.randomBytes(32).toString('hex');
    fs.writeFileSync(secretPath, generated, { encoding: 'utf8', mode: 0o600 });
    return generated;
  } catch {
    return crypto.randomBytes(32).toString('hex');
  }
}

const port = Number.parseInt(process.env.PORT || '4000', 10);

const projectRoot = path.resolve(serverRoot, '../..');

export const env = Object.freeze({
  nodeEnv: process.env.NODE_ENV || 'development',
  isProd,
  isVercel,
  port,
  serverRoot,
  projectRoot,
  dataDir: baseDataDir,
  uploadsDir: path.join(baseDataDir, 'uploads'),
  generatedDir: path.join(baseDataDir, 'generated'),
  venvPython: process.env.VIRSA_PYTHON_PATH || path.join(projectRoot, 'venv', 'Scripts', 'python.exe'),
  clientOrigin:
    process.env.CLIENT_ORIGIN ||
    `http://localhost:5173,http://localhost:${port},http://127.0.0.1:${port}`,
  authSecret: resolveAuthSecret(),
  dbPath: isVercel
    ? path.join(baseDataDir, 'virsa3d.sqlite')
    : process.env.DB_PATH
      ? path.resolve(serverRoot, process.env.DB_PATH)
      : path.join(baseDataDir, 'virsa3d.sqlite'),
  adminSeedEmail: process.env.ADMIN_SEED_EMAIL || 'admin@virsa3d.pk',
  adminSeedPassword: process.env.ADMIN_SEED_PASSWORD || 'Virsa3D!SaltRange2026',
});
