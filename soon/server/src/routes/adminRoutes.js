import { Router } from 'express';
import { requireRole } from '../middleware/authMiddleware.js';
import { usersRepository } from '../repositories/usersRepository.js';
import { monetizationRepository } from '../repositories/monetizationRepository.js';

const router = Router();

router.get('/overview', requireRole('admin'), (_req, res) => {
  const stats = usersRepository.getAdminStats();
  const ads = monetizationRepository.getActiveAds();
  res.json({ stats, ads });
});

export default router;
