import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const SERVER_ROOT = path.resolve(__dirname, '../..');
const serverRoot = SERVER_ROOT;

const isProd = process.env.NODE_ENV === 'production';

function resolveAuthSecret() {
  const configured = process.env.AUTH_SECRET?.trim();
  if (configured && configured.length >= 32) {
    return configured;
  }
  if (isProd) {
    throw new Error('FATAL: AUTH_SECRET must be set (>= 32 chars) in production.');
  }
  // Persist local development secret so 3-day user sessions survive server restarts
  const dataDir = process.env.DATA_DIR
    ? path.resolve(process.env.DATA_DIR)
    : path.resolve(SERVER_ROOT, 'data');
  const secretPath = path.join(dataDir, '.auth_secret');
  try {
    if (fs.existsSync(secretPath)) {
      const saved = fs.readFileSync(secretPath, 'utf8').trim();
      if (saved.length >= 32) {
        return saved;
      }
    }
    fs.mkdirSync(dataDir, { recursive: true });
    const generated = crypto.randomBytes(32).toString('hex');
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
  port,
  serverRoot,
  projectRoot,
  dataDir: path.resolve(serverRoot, 'data'),
  uploadsDir: path.resolve(serverRoot, 'data/uploads'),
  generatedDir: path.resolve(serverRoot, 'data/generated'),
  venvPython: process.env.VIRSA_PYTHON_PATH || path.join(projectRoot, 'venv', 'Scripts', 'python.exe'),
  clientOrigin:
    process.env.CLIENT_ORIGIN ||
    `http://localhost:5173,http://localhost:${port},http://127.0.0.1:${port}`,
  authSecret: resolveAuthSecret(),
  dbPath: process.env.DB_PATH
    ? path.resolve(serverRoot, process.env.DB_PATH)
    : path.resolve(serverRoot, 'data/virsa3d.sqlite'),
  adminSeedEmail: process.env.ADMIN_SEED_EMAIL || 'admin@virsa3d.pk',
  adminSeedPassword: process.env.ADMIN_SEED_PASSWORD || 'Virsa3D!SaltRange2026',
});
