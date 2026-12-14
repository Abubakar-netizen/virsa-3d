import fs from 'node:fs';
import path from 'node:path';
import { Router } from 'express';
import multer from 'multer';
import { z } from 'zod';
import { env } from '../config/env.js';
import { writeRateLimiter } from '../config/security.js';
import { requireAuth } from '../middleware/authMiddleware.js';
import { generatorService } from '../services/generatorService.js';

const router = Router();

const stagingDir = path.join(env.uploadsDir, '_staging');
fs.mkdirSync(stagingDir, { recursive: true });

const upload = multer({
  dest: stagingDir,
  limits: {
    fileSize: 2 * 1024 * 1024 * 1024, // Up to 2 GB per file / ZIP dataset
    files: 300,
  },
});

const jobMetaSchema = z.object({
  title: z.string().trim().min(2, 'Project title must be at least 2 characters').max(90),
  description: z.string().trim().max(400).optional().default(''),
  maxImages: z.coerce.number().int().min(4).max(150).optional().default(80),
});

router.get('/jobs', requireAuth, (req, res) => {
  res.json({ jobs: generatorService.listJobs(req.user.id) });
});

router.get('/jobs/:id', requireAuth, (req, res) => {
  const id = Number.parseInt(req.params.id, 10);
  if (!Number.isFinite(id) || id <= 0) {
    return res.status(400).json({ error: 'Invalid job ID.' });
  }
  const job = generatorService.getJob(id, req.user.id);
  res.json({ job });
});

router.post(
  '/jobs',
  requireAuth,
  writeRateLimiter,
  (req, res, next) => {
    req.setTimeout(0);
    res.setTimeout(0);
    next();
  },
  upload.array('files', 300),
  (req, res, next) => {
    try {
      const parsed = jobMetaSchema.safeParse({
        title: req.body?.title || 'Untitled Heritage Scan',
        description: req.body?.description || '',
        maxImages: req.body?.maxImages,
      });
      if (!parsed.success) {
        return res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid metadata.' });
      }
      const job = generatorService.startJob({
        userId: req.user.id,
        title: parsed.data.title,
        description: parsed.data.description,
        maxImages: parsed.data.maxImages,
        files: req.files || [],
      });
      res.status(201).json({ job });
    } catch (err) {
      next(err);
    }
  }
);

router.delete('/jobs/:id', requireAuth, writeRateLimiter, (req, res) => {
  const id = Number.parseInt(req.params.id, 10);
  if (!Number.isFinite(id) || id <= 0) {
    return res.status(400).json({ error: 'Invalid job ID.' });
  }
  res.json(generatorService.deleteJob(id, req.user.id));
});

export default router;
