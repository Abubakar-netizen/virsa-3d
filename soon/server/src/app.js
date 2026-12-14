import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import express from 'express';
import cookieParser from 'cookie-parser';
import {
  apiRateLimiter,
  buildCorsMiddleware,
  buildHelmetMiddleware,
} from './config/security.js';
import authRoutes from './routes/authRoutes.js';
import sitesRoutes from './routes/sitesRoutes.js';
import pipelineRoutes from './routes/pipelineRoutes.js';
import monetizationRoutes from './routes/monetizationRoutes.js';
import adminRoutes from './routes/adminRoutes.js';
import generatorRoutes from './routes/generatorRoutes.js';
import lilliRoutes from './routes/lilliRoutes.js';
import { env } from './config/env.js';
import { errorHandler, notFoundHandler } from './middleware/errorHandler.js';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const clientDistDir = path.resolve(__dirname, '../../client/dist');

export function createApp() {
  const app = express();

  app.disable('x-powered-by');
  app.set('trust proxy', 1);

  app.use(buildHelmetMiddleware());
  app.use(buildCorsMiddleware());
  app.use(express.json({ limit: '100kb' }));
  app.use(cookieParser());
  app.use('/api', apiRateLimiter);

  app.get('/api/health', (_req, res) => {
    res.json({
      status: 'ok',
      service: 'Virsa 3D — Preserving Heritage API',
      timestamp: new Date().toISOString(),
    });
  });

  app.use('/api/auth', authRoutes);
  app.use('/api/sites', sitesRoutes);
  app.use('/api/pipeline', pipelineRoutes);
  app.use('/api/monetization', monetizationRoutes);
  app.use('/api/admin', adminRoutes);
  app.use('/api/generator', generatorRoutes);
  app.use('/api/lilli', lilliRoutes);

  // Serve local advanced Virsa 3D 4-tab viewer (dist/virsa-viewer or docs/) and generated 3D artifacts
  const rootProjectDir = path.resolve(clientDistDir, '..', '..', '..');
  const distViewerDir = path.join(clientDistDir, 'virsa-viewer');
  const docsViewerDir = path.join(rootProjectDir, 'docs');
  const activeViewerDir = fs.existsSync(distViewerDir) ? distViewerDir : docsViewerDir;
  const generatedModelsDir = env.generatedDir;
  fs.mkdirSync(generatedModelsDir, { recursive: true });
  if (fs.existsSync(activeViewerDir)) {
    app.use('/virsa-viewer', express.static(activeViewerDir));
  }
  app.use('/generated-models', express.static(generatedModelsDir));

  // Serve built frontend in production or when dist exists
  if (fs.existsSync(clientDistDir)) {
    app.use(express.static(clientDistDir));
    app.get(/^(?!\/(?:api|virsa-viewer|generated-models)).*/, (_req, res) => {
      res.sendFile(path.join(clientDistDir, 'index.html'));
    });
  }

  app.use('/api', notFoundHandler);
  app.use(errorHandler);

  return app;
}
