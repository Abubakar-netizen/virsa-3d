import { Router } from 'express';
import { z } from 'zod';
import { monetizationRepository } from '../repositories/monetizationRepository.js';
import { usersRepository } from '../repositories/usersRepository.js';
import { requireAuth } from '../middleware/authMiddleware.js';
import { validateBody } from '../middleware/validate.js';
import { writeRateLimiter } from '../config/security.js';

const router = Router();

const subscribeSchema = z
  .object({
    tier: z.enum(['free', 'scholar_pro', 'school_campus']),
  })
  .strict();

const schoolInquirySchema = z
  .object({
    institutionName: z.string().trim().min(3).max(140),
    contactName: z.string().trim().min(2).max(80),
    email: z.string().trim().email().max(120),
    studentCount: z.number().int().min(1).max(10000),
    planInterest: z.enum(['School & University Campus', 'Virtual Field Trip Workshop', 'Research Partnership']),
    notes: z.string().trim().max(500).optional(),
  })
  .strict();

const adTrackSchema = z
  .object({
    slotKey: z.string().trim().min(2).max(50).regex(/^[a-z0-9_]+$/),
    eventType: z.enum(['impression', 'click']),
  })
  .strict();

router.get('/plans', (_req, res) => {
  res.json({ plans: monetizationRepository.getPlans() });
});

router.post('/subscribe', requireAuth, writeRateLimiter, validateBody(subscribeSchema), (req, res) => {
  const updatedUser = usersRepository.updateSubscription(req.user.id, req.validatedBody.tier);
  res.json({
    user: updatedUser,
    message: `Subscription updated to ${req.validatedBody.tier.replace('_', ' ')}`,
  });
});

router.post('/school-inquiry', writeRateLimiter, validateBody(schoolInquirySchema), (req, res) => {
  const inquiry = monetizationRepository.createSchoolInquiry(req.validatedBody);
  res.status(201).json({
    inquiry,
    message: 'Your institution inquiry has been recorded. Virsa 3D Education Team will contact you shortly.',
  });
});

router.get('/ads', (_req, res) => {
  res.json({ ads: monetizationRepository.getActiveAds() });
});

router.post('/ads/track', writeRateLimiter, validateBody(adTrackSchema), (req, res) => {
  monetizationRepository.trackAdEvent(req.validatedBody.slotKey, req.validatedBody.eventType);
  res.json({ ok: true });
});

export default router;
