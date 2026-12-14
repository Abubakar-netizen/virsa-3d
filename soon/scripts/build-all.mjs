import { execSync } from 'node:child_process';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const soonRoot = path.resolve(__dirname, '..');
const npmCmd = process.platform === 'win32' ? 'npm.cmd' : 'npm';

execSync(`${npmCmd} --prefix client run build`, { cwd: soonRoot, stdio: 'inherit' });
execSync('node scripts/sync-viewer.mjs', { cwd: soonRoot, stdio: 'inherit' });
