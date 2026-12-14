import { Router } from 'express';
import { z } from 'zod';
import { env } from '../config/env.js';
import { authRateLimiter } from '../config/security.js';
import { AUTH_COOKIE_NAME, authService } from '../services/authService.js';
import { attachOptionalUser } from '../middleware/authMiddleware.js';
import { validateBody } from '../middleware/validate.js';

const router = Router();

const registerSchema = z
  .object({
    name: z.string().trim().min(2).max(80),
    email: z.string().trim().email().max(120),
    password: z
      .string()
      .min(8, 'Password must be at least 8 characters')
      .max(128),
  })
  .strict();

const loginSchema = z
  .object({
    email: z.string().trim().email().max(120),
    password: z.string().min(1).max(128),
  })
  .strict();

function setSessionCookie(res, token) {
  res.cookie(AUTH_COOKIE_NAME, token, {
    httpOnly: true,
    sameSite: 'lax',
    secure: env.isProd,
    maxAge: 3 * 24 * 60 * 60 * 1000,
    path: '/',
  });
}

router.post('/register', authRateLimiter, validateBody(registerSchema), (req, res, next) => {
  try {
    const { user, token } = authService.register(req.validatedBody);
    setSessionCookie(res, token);
    res.status(201).json({ user });
  } catch (err) {
    next(err);
  }
});

router.post('/login', authRateLimiter, validateBody(loginSchema), (req, res, next) => {
  try {
    const { user, token } = authService.login(req.validatedBody);
    setSessionCookie(res, token);
    res.json({ user });
  } catch (err) {
    next(err);
  }
});

router.post('/logout', (_req, res) => {
  res.clearCookie(AUTH_COOKIE_NAME, { path: '/' });
  res.json({ ok: true });
});

router.get('/me', attachOptionalUser, (req, res) => {
  res.json({ user: req.user });
});

export default router;
