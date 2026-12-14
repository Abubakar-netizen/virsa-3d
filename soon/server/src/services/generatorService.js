import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { spawn } from 'node:child_process';
import AdmZip from 'adm-zip';
import { env } from '../config/env.js';
import { generatorRepository } from '../repositories/generatorRepository.js';

const IMAGE_EXTENSIONS = new Set(['.jpg', '.jpeg', '.png', '.webp', '.bmp']);

function safeExtractFiles(uploadedFiles, datasetDir) {
  fs.mkdirSync(datasetDir, { recursive: true });
  let savedCount = 0;

  for (const file of uploadedFiles) {
    const ext = path.extname(file.originalname || '').toLowerCase();
    if (ext === '.zip') {
      const zip = new AdmZip(file.path);
      for (const entry of zip.getEntries()) {
        if (entry.isDirectory) continue;
        const base = path.basename(entry.entryName);
        if (!base || base.startsWith('.')) continue;
        const entryExt = path.extname(base).toLowerCase();
        if (!IMAGE_EXTENSIONS.has(entryExt)) continue;
        const outName = `img_${String(savedCount).padStart(4, '0')}${entryExt}`;
        const dest = path.resolve(datasetDir, outName);
        if (!dest.startsWith(path.resolve(datasetDir) + path.sep)) continue;
        fs.writeFileSync(dest, entry.getData());
        savedCount += 1;
        if (savedCount >= 250) break;
      }
      fs.rmSync(file.path, { force: true });
    } else if (IMAGE_EXTENSIONS.has(ext)) {
      const outName = `img_${String(savedCount).padStart(4, '0')}${ext}`;
      const dest = path.resolve(datasetDir, outName);
      if (dest.startsWith(path.resolve(datasetDir) + path.sep)) {
        fs.renameSync(file.path, dest);
        savedCount += 1;
      }
    } else {
      fs.rmSync(file.path, { force: true });
    }
    if (savedCount >= 250) break;
  }

  return savedCount;
}

function launchPythonPipeline(jobId, slug, datasetDir, outputDir, title, maxImages = 80) {
  const scriptPath = path.join(env.projectRoot, 'scripts', 'run_generic_pipeline.py');
  const child = spawn(
    env.venvPython,
    [
      scriptPath,
      '--dataset-dir',
      datasetDir,
      '--output-dir',
      outputDir,
      '--title',
      title,
      '--max-images',
      String(maxImages),
    ],
    {
      cwd: env.projectRoot,
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    }
  );

  let stdoutBuffer = '';
  let stderrTail = '';
  let finalized = false;

  child.stdout.on('data', (chunk) => {
    stdoutBuffer += chunk.toString('utf8');
    const lines = stdoutBuffer.split(/\r?\n/);
    stdoutBuffer = lines.pop() ?? '';

    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed.startsWith('{')) continue;
      try {
        const evt = JSON.parse(trimmed);
        if (evt.type === 'progress') {
          generatorRepository.updateProgress(jobId, {
            stage: evt.stage || 'processing',
            progressPct: Number(evt.progress_pct ?? 10),
            report: { lastMessage: evt.message || '' },
          });
        } else if (evt.type === 'complete') {
          finalized = true;
          generatorRepository.markCompleted(jobId, {
            modelGlbUrl: `/generated-models/${slug}/model.glb`,
            damageOverlayUrl: `/generated-models/${slug}/damage_overlay.glb`,
            pointcloudPlyUrl: `/generated-models/${slug}/pointcloud.ply`,
            report: evt.report || {},
          });
        } else if (evt.type === 'error') {
          finalized = true;
          generatorRepository.markFailed(jobId, evt.message || 'Pipeline failed');
        }
      } catch {
        // Ignore non-JSON COLMAP/Ultralytics stdout lines
      }
    }
  });

  child.stderr.on('data', (chunk) => {
    stderrTail = (stderrTail + chunk.toString('utf8')).slice(-1500);
  });

  child.on('error', (err) => {
    if (!finalized) {
      finalized = true;
      generatorRepository.markFailed(jobId, `Failed to start pipeline process: ${err.message}`);
    }
  });

  child.on('close', (code) => {
    if (!finalized) {
      if (code === 0 && fs.existsSync(path.join(outputDir, 'model.glb'))) {
        let report = {};
        const reportPath = path.join(outputDir, 'report.json');
        if (fs.existsSync(reportPath)) {
          try {
            report = JSON.parse(fs.readFileSync(reportPath, 'utf8'));
          } catch {
            report = {};
          }
        }
        generatorRepository.markCompleted(jobId, {
          modelGlbUrl: `/generated-models/${slug}/model.glb`,
          damageOverlayUrl: `/generated-models/${slug}/damage_overlay.glb`,
          pointcloudPlyUrl: `/generated-models/${slug}/pointcloud.ply`,
          report,
        });
      } else {
        generatorRepository.markFailed(
          jobId,
          stderrTail.trim() || `Pipeline exited with status ${code}`
        );
      }
    }
  });
}

export const generatorService = {
  listJobs(userId) {
    return generatorRepository.listByUser(userId);
  },

  getJob(jobId, userId) {
    const job = generatorRepository.findByIdForUser(jobId, userId);
    if (!job) {
      const err = new Error('3D generation job not found.');
      err.statusCode = 404;
      throw err;
    }
    const raw = generatorRepository.findRawById(jobId);
    let inspection = null;
    if (raw && raw.output_dir) {
      const inspectionPath = path.join(raw.output_dir, 'inspection.json');
      if (fs.existsSync(inspectionPath)) {
        try {
          inspection = JSON.parse(fs.readFileSync(inspectionPath, 'utf8'));
        } catch {
          inspection = null;
        }
      }
    }
    return { ...job, inspection };
  },

  startJob({ userId, title, description, maxImages = 80, files }) {
    if (env.isVercel || !fs.existsSync(env.venvPython)) {
      const err = new Error(
        '3D Reconstruction Worker is unavailable in serverless mode. Run locally or connect a GPU/Python worker via VIRSA_GENERATOR_WORKER_URL.'
      );
      err.statusCode = 503;
      throw err;
    }
    if (!files || files.length === 0) {
      const err = new Error('Please upload at least 4 dataset images or a .zip archive.');
      err.statusCode = 400;
      throw err;
    }

    const slug = `u${userId}-${Date.now()}-${crypto.randomBytes(3).toString('hex')}`;
    const datasetDir = path.join(env.uploadsDir, slug);
    const outputDir = path.join(env.generatedDir, slug);
    fs.mkdirSync(outputDir, { recursive: true });

    let imageCount = 0;
    try {
      imageCount = safeExtractFiles(files, datasetDir);
    } catch (err) {
      fs.rmSync(datasetDir, { recursive: true, force: true });
      fs.rmSync(outputDir, { recursive: true, force: true });
      const badZip = new Error(`Could not process uploaded dataset: ${err.message}`);
      badZip.statusCode = 400;
      throw badZip;
    }

    if (imageCount < 4) {
      fs.rmSync(datasetDir, { recursive: true, force: true });
      fs.rmSync(outputDir, { recursive: true, force: true });
      const err = new Error(
        `At least 4 valid images (.jpg, .png, .webp) are required for 3D reconstruction (found ${imageCount}).`
      );
      err.statusCode = 400;
      throw err;
    }

    const job = generatorRepository.create({
      userId,
      title,
      description,
      imageCount,
      datasetDir,
      outputDir,
    });

    launchPythonPipeline(job.id, slug, datasetDir, outputDir, title, maxImages);
    return job;
  },

  deleteJob(jobId, userId) {
    const deleted = generatorRepository.deleteByIdForUser(jobId, userId);
    if (!deleted) {
      const err = new Error('3D generation job not found.');
      err.statusCode = 404;
      throw err;
    }
    if (deleted.dataset_dir) fs.rmSync(deleted.dataset_dir, { recursive: true, force: true });
    if (deleted.output_dir) fs.rmSync(deleted.output_dir, { recursive: true, force: true });
    return { ok: true };
  },
};
