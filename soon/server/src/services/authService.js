import crypto from 'node:crypto';
import { env } from '../config/env.js';
import { verifyPassword } from '../db/database.js';
import { usersRepository } from '../repositories/usersRepository.js';

export const AUTH_COOKIE_NAME = 'virsa3d_session';
export const TOKEN_TTL_SECONDS = 60 * 60 * 24 * 3; // 3 days (72 hours)

function base64UrlEncode(input) {
  return Buffer.from(input).toString('base64url');
}

function base64UrlDecode(input) {
  return Buffer.from(input, 'base64url').toString('utf8');
}

function signPayload(encodedPayload) {
  return crypto
    .createHmac('sha256', env.authSecret)
    .update(encodedPayload)
    .digest('base64url');
}

export function issueSessionToken(user) {
  const header = base64UrlEncode(JSON.stringify({ alg: 'HS256', typ: 'JWT' }));
  const exp = Math.floor(Date.now() / 1000) + TOKEN_TTL_SECONDS;
  const payload = base64UrlEncode(
    JSON.stringify({
      sub: user.id,
      role: user.role,
      exp,
    })
  );
  const signature = signPayload(`${header}.${payload}`);
  return `${header}.${payload}.${signature}`;
}

export function verifySessionToken(token) {
  if (!token || typeof token !== 'string') return null;
  const parts = token.split('.');
  if (parts.length !== 3) return null;
  const [header, payload, signature] = parts;
  const expected = signPayload(`${header}.${payload}`);
  const sigBuf = Buffer.from(signature);
  const expBuf = Buffer.from(expected);
  if (sigBuf.length !== expBuf.length || !crypto.timingSafeEqual(sigBuf, expBuf)) {
    return null;
  }
  try {
    const parsed = JSON.parse(base64UrlDecode(payload));
    if (!parsed.sub || !parsed.exp || parsed.exp < Math.floor(Date.now() / 1000)) {
      return null;
    }
    return parsed;
  } catch {
    return null;
  }
}

export const authService = {
  register({ name, email, password }) {
    const existing = usersRepository.findByEmail(email);
    if (existing) {
      const err = new Error('An account with this email already exists.');
      err.statusCode = 409;
      throw err;
    }
    const created = usersRepository.create({ name, email, password, role: 'visitor' });
    const user = usersRepository.recordLoginSession(created.id, TOKEN_TTL_SECONDS);
    const token = issueSessionToken(user);
    return { user, token };
  },

  login({ email, password }) {
    const record = usersRepository.findByEmail(email);
    if (!record || !verifyPassword(password, record.password_hash)) {
      const err = new Error('Invalid email or password.');
      err.statusCode = 401;
      throw err;
    }
    const user = usersRepository.recordLoginSession(record.id, TOKEN_TTL_SECONDS);
    const token = issueSessionToken(user);
    return { user, token };
  },
};
