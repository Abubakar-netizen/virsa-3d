import { getDb } from '../db/database.js';

function mapMessage(row) {
  let actions = [];
  try {
    actions = JSON.parse(row.actions_json || '[]');
  } catch {
    actions = [];
  }
  return {
    id: row.id,
    role: row.role,
    content: row.content,
    tone: row.tone,
    actions,
    createdAt: row.created_at,
  };
}

export const lilliRepository = {
  listByUser(userId, limit = 50) {
    const db = getDb();
    const rows = db
      .prepare(
        `SELECT id, role, content, tone, actions_json, created_at
         FROM lilli_messages
         WHERE user_id = ?
         ORDER BY id DESC
         LIMIT ?`
      )
      .all(userId, limit)
      .reverse();
    return rows.map(mapMessage);
  },

  countFirmReplies(userId) {
    const db = getDb();
    const row = db
      .prepare(
        `SELECT COUNT(*) AS c
         FROM lilli_messages
         WHERE user_id = ? AND role = 'lilli' AND tone = 'firm'`
      )
      .get(userId);
    return Number(row?.c || 0);
  },

  appendExchange(userId, { userText, lilliText, tone, actions = [] }) {
    const db = getDb();
    const insert = db.prepare(
      `INSERT INTO lilli_messages (user_id, role, content, tone, actions_json)
       VALUES (?, ?, ?, ?, ?)`
    );
    insert.run(userId, 'user', userText, 'neutral', '[]');
    const info = insert.run(userId, 'lilli', lilliText, tone, JSON.stringify(actions));
    const row = db
      .prepare('SELECT id, role, content, tone, actions_json, created_at FROM lilli_messages WHERE id = ?')
      .get(Number(info.lastInsertRowid));
    return mapMessage(row);
  },

  clearByUser(userId) {
    const db = getDb();
    db.prepare('DELETE FROM lilli_messages WHERE user_id = ?').run(userId);
  },
};
