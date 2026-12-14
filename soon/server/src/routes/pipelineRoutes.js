import { Router } from 'express';
import { sitesRepository } from '../repositories/sitesRepository.js';

const router = Router();

router.get('/', (_req, res) => {
  const stages = sitesRepository.getPipelineStages();
  res.json({ stages });
});

export default router;
