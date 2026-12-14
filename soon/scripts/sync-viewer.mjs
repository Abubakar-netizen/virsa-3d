import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const soonRoot = path.resolve(__dirname, '..');
const docsDir = path.resolve(soonRoot, '..', 'docs');
const targetDir = path.resolve(soonRoot, 'client', 'dist', 'virsa-viewer');

const SKIP_FILES = new Set([
  'amb_temple_textured_model.glb', // 97 MB uncompressed master (served locally or fallback to amb_temple_web.glb)
  'amb_temple_web.obj',
]);

function copyRecursive(src, dst) {
  fs.mkdirSync(dst, { recursive: true });
  for (const entry of fs.readdirSync(src, { withFileTypes: true })) {
    if (SKIP_FILES.has(entry.name)) continue;
    const srcPath = path.join(src, entry.name);
    const dstPath = path.join(dst, entry.name);
    if (entry.isDirectory()) {
      copyRecursive(srcPath, dstPath);
    } else if (entry.isFile()) {
      fs.copyFileSync(srcPath, dstPath);
    }
  }
}

if (fs.existsSync(docsDir)) {
  fs.rmSync(targetDir, { recursive: true, force: true });
  copyRecursive(docsDir, targetDir);
  const cropsDir = path.join(targetDir, 'api', 'damage', 'crops');
  const cropCount = fs.existsSync(cropsDir) ? fs.readdirSync(cropsDir).length : 0;
  console.log(`[sync-viewer] Copied docs/ -> client/dist/virsa-viewer (${cropCount} damage crop images included).`);
} else {
  console.warn('[sync-viewer] docs/ directory not found at', docsDir);
}
