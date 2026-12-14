import helmet from 'helmet';
import cors from 'cors';
import rateLimit from 'express-rate-limit';
import { env } from './env.js';

/**
 * Configures strict HTTP security headers (CSP, HSTS, X-Frame-Options, etc.).
 * Allows embedding verified GitHub Pages 3D digital twins inside our viewport frame.
 */
export function buildHelmetMiddleware() {
  return helmet({
    contentSecurityPolicy: {
      directives: {
        defaultSrc: ["'self'"],
        scriptSrc: ["'self'"],
        scriptSrcAttr: ["'unsafe-inline'"],
        styleSrc: ["'self'", "'unsafe-inline'", 'https://fonts.googleapis.com'],
        fontSrc: ["'self'", 'https://fonts.gstatic.com', 'data:'],
        imgSrc: ["'self'", 'data:', 'blob:', 'https://abubakar-netizen.github.io'],
        connectSrc: ["'self'", 'blob:', 'data:', 'https://abubakar-netizen.github.io'],
        workerSrc: ["'self'", 'blob:'],
        frameSrc: ["'self'", 'https://abubakar-netizen.github.io'],
        objectSrc: ["'none'"],
        baseUri: ["'self'"],
        formAction: ["'self'"],
        frameAncestors: ["'self'"],
        upgradeInsecureRequests: env.isProd ? [] : null,
      },
    },
    crossOriginEmbedderPolicy: false,
    hsts: env.isProd ? undefined : false,
    referrerPolicy: { policy: 'strict-origin-when-cross-origin' },
  });
}

export function buildCorsMiddleware() {
  const allowedOrigins = new Set(
    env.clientOrigin
      .split(',')
      .map((o) => o.trim())
      .filter(Boolean)
  );

  return (req, res, next) => {
    const requestHostOrigin = req.headers.host ? `${req.protocol}://${req.headers.host}` : null;
    return cors({
      origin(origin, callback) {
        // Allow requests without Origin, explicit allowlisted origins, or same-host origins (e.g. Vite crossorigin module assets)
        if (!origin || allowedOrigins.has(origin) || (requestHostOrigin && origin === requestHostOrigin)) {
          return callback(null, true);
        }
        return callback(new Error('CORS policy: Origin not allowed'));
      },
      credentials: true,
      methods: ['GET', 'POST', 'PATCH', 'DELETE'],
      allowedHeaders: ['Content-Type', 'X-Requested-With'],
    })(req, res, next);
  };
}

export const apiRateLimiter = rateLimit({
  windowMs: 60 * 1000,
  max: 120,
  standardHeaders: 'draft-7',
  legacyHeaders: false,
  message: { error: 'Too many requests. Please slow down and try again shortly.' },
});

export const authRateLimiter = rateLimit({
  windowMs: 15 * 60 * 1000,
  max: 15,
  standardHeaders: 'draft-7',
  legacyHeaders: false,
  message: { error: 'Too many authentication attempts. Please wait 15 minutes.' },
});

export const writeRateLimiter = rateLimit({
  windowMs: 10 * 60 * 1000,
  max: 25,
  standardHeaders: 'draft-7',
  legacyHeaders: false,
  message: { error: 'Submission rate limit reached. Please wait a few minutes.' },
});
