import { env } from '../config/env.js';

export function notFoundHandler(req, res) {
  res.status(404).json({ error: `Route not found: ${req.method} ${req.path}` });
}

export function errorHandler(err, _req, res, _next) {
  const status = err.statusCode || (err.message?.startsWith('CORS') ? 403 : 500);
  if (status >= 500) {
    console.error('[Virsa3D Server Error]', err);
  }
  res.status(status).json({
    error: status >= 500 && env.isProd ? 'Internal server error' : err.message || 'Request failed',
  });
}
