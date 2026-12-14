import { getDb, hashPassword } from '../db/database.js';

function sanitizeUser(row) {
  if (!row) return null;
  return {
    id: row.id,
    name: row.name,
    email: row.email,
    role: row.role,
    subscriptionTier: row.subscription_tier,
    subscriptionStatus: row.subscription_status,
    lastLoginAt: row.last_login_at || null,
    loginCount: row.login_count ?? 0,
    sessionExpiresAt: row.session_expires_at || null,
    createdAt: row.created_at,
  };
}

export const usersRepository = {
  findByEmail(email) {
    const db = getDb();
    return db.prepare('SELECT * FROM users WHERE email = ?').get(email.toLowerCase());
  },

  findPublicById(id) {
    const db = getDb();
    const row = db
      .prepare(
        `SELECT id, name, email, role, subscription_tier, subscription_status,
                last_login_at, login_count, session_expires_at, created_at
         FROM users WHERE id = ?`
      )
      .get(id);
    return sanitizeUser(row);
  },

  recordLoginSession(userId, ttlSeconds = 60 * 60 * 24 * 3) {
    const db = getDb();
    const expiresAt = new Date(Date.now() + ttlSeconds * 1000).toISOString();
    db.prepare(
      `UPDATE users
       SET last_login_at = datetime('now'),
           login_count = COALESCE(login_count, 0) + 1,
           session_expires_at = ?
       WHERE id = ?`
    ).run(expiresAt, userId);
    return this.findPublicById(userId);
  },

  create({ name, email, password, role = 'visitor' }) {
    const db = getDb();
    const passwordHash = hashPassword(password);
    const info = db
      .prepare(
        `INSERT INTO users (name, email, password_hash, role, subscription_tier, subscription_status)
         VALUES (?, ?, ?, ?, 'free', 'inactive')`
      )
      .run(name, email.toLowerCase(), passwordHash, role);
    return this.findPublicById(Number(info.lastInsertRowid));
  },

  updateSubscription(userId, tier) {
    const db = getDb();
    const nextRole = tier === 'school_campus' ? 'educator' : tier === 'scholar_pro' ? 'pro_member' : 'visitor';
    const status = tier === 'free' ? 'inactive' : 'active';
    db.prepare(
      `UPDATE users
       SET subscription_tier = ?,
           subscription_status = ?,
           role = CASE WHEN role = 'admin' THEN 'admin' ELSE ? END
       WHERE id = ?`
    ).run(tier, status, nextRole, userId);
    return this.findPublicById(userId);
  },

  getAdminStats() {
    const db = getDb();
    const totalUsers = db.prepare('SELECT COUNT(*) AS c FROM users').get().c;
    const paidMembers = db.prepare("SELECT COUNT(*) AS c FROM users WHERE subscription_status = 'active'").get().c;
    const totalSites = db.prepare('SELECT COUNT(*) AS c FROM heritage_sites').get().c;
    const totalViews = db.prepare('SELECT COALESCE(SUM(view_count), 0) AS c FROM heritage_sites').get().c;
    const totalVotes = db.prepare('SELECT COALESCE(SUM(vote_count), 0) AS c FROM heritage_sites').get().c;
    const totalReviews = db.prepare('SELECT COUNT(*) AS c FROM site_reviews').get().c;
    const inquiries = db
      .prepare('SELECT id, institution_name AS institutionName, contact_name AS contactName, email, student_count AS studentCount, plan_interest AS planInterest, status, created_at AS createdAt FROM school_inquiries ORDER BY id DESC LIMIT 20')
      .all();
    return {
      totalUsers,
      paidMembers,
      totalSites,
      totalViews,
      totalVotes,
      totalReviews,
      inquiries,
    };
  },
};
