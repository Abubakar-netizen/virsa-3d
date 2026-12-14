import { Router } from 'express';
import { z } from 'zod';
import { writeRateLimiter } from '../config/security.js';
import { requireAuth } from '../middleware/authMiddleware.js';
import { lilliService } from '../services/lilliService.js';

const router = Router();

const chatSchema = z
  .object({
    message: z.string().trim().min(1, 'Please enter a message for Lilli.').max(1000),
  })
  .strict();

router.get('/history', requireAuth, (req, res) => {
  res.json({ messages: lilliService.getHistory(req.user.id) });
});

router.post('/chat', requireAuth, writeRateLimiter, async (req, res, next) => {
  try {
    const parsed = chatSchema.safeParse(req.body);
    if (!parsed.success) {
      return res.status(400).json({ error: parsed.error.issues[0]?.message || 'Invalid message.' });
    }
    const result = await lilliService.chat({
      user: req.user,
      message: parsed.data.message,
    });
    res.json(result);
  } catch (err) {
    next(err);
  }
});

router.delete('/history', requireAuth, writeRateLimiter, (req, res) => {
  res.json(lilliService.clearHistory(req.user.id));
});

export default router;
