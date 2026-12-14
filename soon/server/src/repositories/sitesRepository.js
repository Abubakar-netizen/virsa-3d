import { getDb } from '../db/database.js';

function parseJsonSafe(raw, fallback) {
  try {
    return raw ? JSON.parse(raw) : fallback;
  } catch {
    return fallback;
  }
}

function mapSiteRow(row) {
  if (!row) return null;
  return {
    id: row.id,
    slug: row.slug,
    name: row.name,
    tagline: row.tagline,
    region: row.region,
    era: row.era,
    status: row.status,
    featured: Boolean(row.featured),
    summary: row.summary,
    historicalNarrative: row.historical_narrative,
    coordinates: row.coordinates,
    elevationM: row.elevation_m,
    modelEmbedUrl: row.model_embed_url,
    modelFastGlbUrl: row.model_fast_glb_url,
    modelDownloadUrl: row.model_download_url,
    heroImage: row.hero_image,
    telemetry: parseJsonSafe(row.telemetry_json, {}),
    benchmarks: parseJsonSafe(row.benchmarks_json, {}),
    tourismGuide: parseJsonSafe(row.tourism_guide_json, {}),
    educationPack: parseJsonSafe(row.education_pack_json, {}),
    voteCount: row.vote_count,
    viewCount: row.view_count,
    createdAt: row.created_at,
  };
}

export const sitesRepository = {
  findAll(statusFilter) {
    const db = getDb();
    const rows = statusFilter
      ? db
          .prepare('SELECT * FROM heritage_sites WHERE status = ? ORDER BY featured DESC, id ASC')
          .all(statusFilter)
      : db.prepare('SELECT * FROM heritage_sites ORDER BY featured DESC, id ASC').all();
    return rows.map(mapSiteRow);
  },

  findBySlug(slug) {
    const db = getDb();
    const row = db.prepare('SELECT * FROM heritage_sites WHERE slug = ?').get(slug);
    if (!row) return null;
    const site = mapSiteRow(row);
    site.photos = db
      .prepare('SELECT id, image_url AS imageUrl, caption, photographer, sort_order AS sortOrder FROM site_photos WHERE site_id = ? ORDER BY sort_order ASC, id ASC')
      .all(row.id);
    site.reviews = db
      .prepare('SELECT id, author_name AS authorName, visitor_type AS visitorType, rating, comment, created_at AS createdAt FROM site_reviews WHERE site_id = ? ORDER BY id DESC LIMIT 25')
      .all(row.id);
    return site;
  },

  incrementViews(slug) {
    const db = getDb();
    db.prepare('UPDATE heritage_sites SET view_count = view_count + 1 WHERE slug = ?').run(slug);
  },

  incrementVote(slug) {
    const db = getDb();
    const res = db.prepare('UPDATE heritage_sites SET vote_count = vote_count + 1 WHERE slug = ?').run(slug);
    if (res.changes === 0) return null;
    return db.prepare('SELECT slug, vote_count AS voteCount FROM heritage_sites WHERE slug = ?').get(slug);
  },

  createSite(payload) {
    const db = getDb();
    const stmt = db.prepare(`
      INSERT INTO heritage_sites (
        slug, name, tagline, region, era, status, featured, summary, historical_narrative,
        coordinates, elevation_m, model_embed_url, model_fast_glb_url, model_download_url, hero_image,
        telemetry_json, benchmarks_json, tourism_guide_json, education_pack_json
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);
    const info = stmt.run(
      payload.slug,
      payload.name,
      payload.tagline,
      payload.region,
      payload.era,
      payload.status,
      payload.featured ? 1 : 0,
      payload.summary,
      payload.historicalNarrative,
      payload.coordinates,
      payload.elevationM ?? null,
      payload.modelEmbedUrl ?? null,
      payload.modelFastGlbUrl ?? null,
      payload.modelDownloadUrl ?? null,
      payload.heroImage || '/images/hero-soon-valley.jpg',
      JSON.stringify(payload.telemetry || {}),
      JSON.stringify(payload.benchmarks || {}),
      JSON.stringify(payload.tourismGuide || {}),
      JSON.stringify(payload.educationPack || {})
    );
    return this.findBySlug(payload.slug) || { id: Number(info.lastInsertRowid), ...payload };
  },

  addPhoto(siteId, { imageUrl, caption, photographer }) {
    const db = getDb();
    const info = db
      .prepare('INSERT INTO site_photos (site_id, image_url, caption, photographer) VALUES (?, ?, ?, ?)')
      .run(siteId, imageUrl, caption, photographer || 'Virsa3D Team');
    return { id: Number(info.lastInsertRowid), imageUrl, caption, photographer: photographer || 'Virsa3D Team' };
  },

  addReview(siteId, { authorName, visitorType, rating, comment }) {
    const db = getDb();
    const info = db
      .prepare('INSERT INTO site_reviews (site_id, author_name, visitor_type, rating, comment) VALUES (?, ?, ?, ?, ?)')
      .run(siteId, authorName, visitorType, rating, comment);
    return db
      .prepare('SELECT id, author_name AS authorName, visitor_type AS visitorType, rating, comment, created_at AS createdAt FROM site_reviews WHERE id = ?')
      .get(Number(info.lastInsertRowid));
  },

  getPipelineStages() {
    const db = getDb();
    return db
      .prepare('SELECT * FROM pipeline_stages ORDER BY stage_number ASC')
      .all()
      .map((r) => ({
        id: r.id,
        stageNumber: r.stage_number,
        title: r.title,
        subtitle: r.subtitle,
        toolset: r.toolset,
        keyMetric: r.key_metric,
        description: r.description,
        technicalDetails: parseJsonSafe(r.technical_details_json, []),
        visualImage: r.visual_image,
      }));
  },
};
