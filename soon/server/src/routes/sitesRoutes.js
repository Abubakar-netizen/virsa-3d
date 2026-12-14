import { Router } from 'express';
import { z } from 'zod';
import { sitesRepository } from '../repositories/sitesRepository.js';
import { requireRole } from '../middleware/authMiddleware.js';
import { safeHttpsUrl, safeImagePathOrHttpsUrl, validateBody } from '../middleware/validate.js';
import { writeRateLimiter } from '../config/security.js';

const router = Router();

const slugRegex = /^[a-z0-9]+(?:-[a-z0-9]+)*$/;

const createSiteSchema = z
  .object({
    slug: z.string().trim().min(3).max(80).regex(slugRegex, 'Slug must be lowercase letters, numbers, and hyphens'),
    name: z.string().trim().min(3).max(140),
    tagline: z.string().trim().min(5).max(200),
    region: z.string().trim().min(3).max(140),
    era: z.string().trim().min(3).max(100),
    status: z.enum(['live', 'in_progress', 'coming_soon']),
    featured: z.boolean().optional(),
    summary: z.string().trim().min(10).max(800),
    historicalNarrative: z.string().trim().min(10).max(3000),
    coordinates: z.string().trim().min(4).max(100),
    elevationM: z.number().min(-500).max(9000).nullable().optional(),
    modelEmbedUrl: safeHttpsUrl.nullable().optional(),
    modelFastGlbUrl: safeHttpsUrl.nullable().optional(),
    modelDownloadUrl: safeHttpsUrl.nullable().optional(),
    heroImage: safeImagePathOrHttpsUrl.optional(),
    telemetry: z.record(z.string(), z.string()).optional(),
    tourismGuide: z
      .object({
        bestSeason: z.string().max(120).optional(),
        nearestHub: z.string().max(120).optional(),
        accessDifficulty: z.string().max(120).optional(),
        nearbySpots: z.array(z.string().max(80)).max(6).optional(),
        localTips: z.array(z.string().max(240)).max(6).optional(),
      })
      .optional(),
  })
  .strict();

const addPhotoSchema = z
  .object({
    imageUrl: safeImagePathOrHttpsUrl,
    caption: z.string().trim().min(3).max(240),
    photographer: z.string().trim().min(2).max(80).optional(),
  })
  .strict();

const addReviewSchema = z
  .object({
    authorName: z.string().trim().min(2).max(60),
    visitorType: z.enum(['Tourist', 'Student', 'Educator', 'Researcher']),
    rating: z.number().int().min(1).max(5),
    comment: z.string().trim().min(8).max(600),
  })
  .strict();

router.get('/', (req, res) => {
  const status = typeof req.query.status === 'string' && ['live', 'in_progress', 'coming_soon'].includes(req.query.status)
    ? req.query.status
    : undefined;
  const sites = sitesRepository.findAll(status);
  res.json({ sites });
});

router.get('/:slug', (req, res) => {
  if (!slugRegex.test(req.params.slug)) {
    return res.status(400).json({ error: 'Invalid site identifier' });
  }
  const site = sitesRepository.findBySlug(req.params.slug);
  if (!site) {
    return res.status(404).json({ error: 'Heritage site not found' });
  }
  sitesRepository.incrementViews(req.params.slug);
  res.json({ site });
});

router.post('/:slug/vote', writeRateLimiter, (req, res) => {
  if (!slugRegex.test(req.params.slug)) {
    return res.status(400).json({ error: 'Invalid site identifier' });
  }
  const updated = sitesRepository.incrementVote(req.params.slug);
  if (!updated) {
    return res.status(404).json({ error: 'Heritage site not found' });
  }
  res.json(updated);
});

router.post('/:slug/reviews', writeRateLimiter, validateBody(addReviewSchema), (req, res) => {
  if (!slugRegex.test(req.params.slug)) {
    return res.status(400).json({ error: 'Invalid site identifier' });
  }
  const site = sitesRepository.findBySlug(req.params.slug);
  if (!site) {
    return res.status(404).json({ error: 'Heritage site not found' });
  }
  const review = sitesRepository.addReview(site.id, req.validatedBody);
  res.status(201).json({ review });
});

router.post('/', requireRole('admin'), validateBody(createSiteSchema), (req, res, next) => {
  try {
    const existing = sitesRepository.findBySlug(req.validatedBody.slug);
    if (existing) {
      return res.status(409).json({ error: 'A heritage site with this slug already exists.' });
    }
    const site = sitesRepository.createSite(req.validatedBody);
    res.status(201).json({ site });
  } catch (err) {
    next(err);
  }
});

router.post('/:slug/photos', requireRole('admin'), validateBody(addPhotoSchema), (req, res) => {
  if (!slugRegex.test(req.params.slug)) {
    return res.status(400).json({ error: 'Invalid site identifier' });
  }
  const site = sitesRepository.findBySlug(req.params.slug);
  if (!site) {
    return res.status(404).json({ error: 'Heritage site not found' });
  }
  const photo = sitesRepository.addPhoto(site.id, req.validatedBody);
  res.status(201).json({ photo });
});

export default router;
