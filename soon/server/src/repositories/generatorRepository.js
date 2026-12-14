import { getDb } from '../db/database.js';

function mapJob(row) {
  if (!row) return null;
  let report = {};
  try {
    report = JSON.parse(row.report_json || '{}');
  } catch {
    report = {};
  }
  return {
    id: row.id,
    userId: row.user_id,
    title: row.title,
    description: row.description,
    status: row.status,
    currentStage: row.current_stage,
    progressPct: row.progress_pct,
    imageCount: row.image_count,
    modelGlbUrl: row.model_glb_url,
    damageOverlayUrl: row.damage_overlay_url,
    pointcloudPlyUrl: row.pointcloud_ply_url,
    report,
    errorMessage: row.error_message,
    createdAt: row.created_at,
    completedAt: row.completed_at,
  };
}

export const generatorRepository = {
  listByUser(userId) {
    const db = getDb();
    const rows = db
      .prepare('SELECT * FROM generation_jobs WHERE user_id = ? ORDER BY id DESC LIMIT 30')
      .all(userId);
    return rows.map(mapJob);
  },

  findByIdForUser(id, userId) {
    const db = getDb();
    const row = db
      .prepare('SELECT * FROM generation_jobs WHERE id = ? AND user_id = ?')
      .get(id, userId);
    return mapJob(row);
  },

  findRawById(id) {
    const db = getDb();
    return db.prepare('SELECT * FROM generation_jobs WHERE id = ?').get(id);
  },

  create({ userId, title, description, imageCount, datasetDir, outputDir }) {
    const db = getDb();
    const info = db
      .prepare(
        `INSERT INTO generation_jobs (
           user_id, title, description, status, current_stage, progress_pct,
           image_count, dataset_dir, output_dir
         ) VALUES (?, ?, ?, 'running', 'queued', 2, ?, ?, ?)`
      )
      .run(userId, title, description || '', imageCount, datasetDir, outputDir);
    return this.findByIdForUser(Number(info.lastInsertRowid), userId);
  },

  updateProgress(id, { stage, progressPct, report }) {
    const db = getDb();
    if (report) {
      db.prepare(
        `UPDATE generation_jobs
         SET current_stage = ?, progress_pct = ?, report_json = ?
         WHERE id = ?`
      ).run(stage, progressPct, JSON.stringify(report), id);
    } else {
      db.prepare(
        `UPDATE generation_jobs
         SET current_stage = ?, progress_pct = ?
         WHERE id = ?`
      ).run(stage, progressPct, id);
    }
  },

  markCompleted(id, { modelGlbUrl, damageOverlayUrl, pointcloudPlyUrl, report }) {
    const db = getDb();
    db.prepare(
      `UPDATE generation_jobs
       SET status = 'completed',
           current_stage = 'completed',
           progress_pct = 100,
           model_glb_url = ?,
           damage_overlay_url = ?,
           pointcloud_ply_url = ?,
           report_json = ?,
           completed_at = datetime('now')
       WHERE id = ?`
    ).run(modelGlbUrl, damageOverlayUrl, pointcloudPlyUrl, JSON.stringify(report || {}), id);
  },

  markFailed(id, errorMessage) {
    const db = getDb();
    db.prepare(
      `UPDATE generation_jobs
       SET status = 'failed',
           current_stage = 'failed',
           error_message = ?,
           completed_at = datetime('now')
       WHERE id = ?`
    ).run(String(errorMessage || 'Pipeline execution failed').slice(0, 800), id);
  },

  deleteByIdForUser(id, userId) {
    const db = getDb();
    const row = this.findRawById(id);
    if (!row || row.user_id !== userId) {
      return null;
    }
    db.prepare('DELETE FROM generation_jobs WHERE id = ? AND user_id = ?').run(id, userId);
    return row;
  },
};
