import { AUTH_COOKIE_NAME, verifySessionToken } from '../services/authService.js';
import { usersRepository } from '../repositories/usersRepository.js';

export function attachOptionalUser(req, _res, next) {
  const token = req.cookies?.[AUTH_COOKIE_NAME];
  if (!token) {
    req.user = null;
    return next();
  }
  const claims = verifySessionToken(token);
  if (!claims) {
    req.user = null;
    return next();
  }
  req.user = usersRepository.findPublicById(claims.sub) || null;
  next();
}

export function requireAuth(req, res, next) {
  attachOptionalUser(req, res, () => {
    if (!req.user) {
      return res.status(401).json({ error: 'Authentication required. Please sign in.' });
    }
    next();
  });
}

export function requireRole(...allowedRoles) {
  return (req, res, next) => {
    requireAuth(req, res, () => {
      if (!allowedRoles.includes(req.user.role)) {
        return res.status(403).json({ error: 'Forbidden: insufficient permissions.' });
      }
      next();
    });
  };
}
