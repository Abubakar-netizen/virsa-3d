import { getDb } from '../db/database.js';

export const monetizationRepository = {
  getPlans() {
    return [
      {
        id: 'free',
        name: 'Heritage Explorer',
        pricePkr: 0,
        priceUsd: 0,
        interval: 'forever',
        badge: 'Ad-Supported',
        features: [
          'Interactive Web 3D Digital Twin (Amb Shahi Temple)',
          'Soon Valley GPS Route & Tourist Field Guide',
          '5-Stage Photogrammetry Pipeline Explorer',
          'Community Reviews & Upcoming Site Voting',
        ],
      },
      {
        id: 'scholar_pro',
        name: 'Scholar & Researcher Pro',
        pricePkr: 499,
        priceUsd: 2.99,
        interval: 'month',
        badge: 'Most Popular',
        features: [
          '100% Ad-Free Immersive 3D Viewport Experience',
          'Full 2.92M Face GLB & 300k Web Twin Download Access',
          'Meta SAM 2.1 & ASPRS LAS 1.4 Benchmark Reports',
          'Early Beta Access to Tulaja Fort & Uchali Lake 3D Twins',
        ],
      },
      {
        id: 'school_campus',
        name: 'School & University Campus',
        pricePkr: 4999,
        priceUsd: 18,
        interval: 'month',
        badge: 'Education & Schools',
        features: [
          '50 Student & Faculty Seats with Guided Lab Worksheets',
          'Soon Valley Archaeology & GIS Curriculum Pack (PDF)',
          'Classroom Projector Mode & Custom Teacher Annotations',
          'Priority Support for Virtual Field Trips & FYP Workshops',
        ],
      },
    ];
  },

  createSchoolInquiry(data) {
    const db = getDb();
    const info = db
      .prepare(
        `INSERT INTO school_inquiries (institution_name, contact_name, email, student_count, plan_interest, notes)
         VALUES (?, ?, ?, ?, ?, ?)`
      )
      .run(data.institutionName, data.contactName, data.email, data.studentCount, data.planInterest, data.notes || '');
    return { id: Number(info.lastInsertRowid), ...data, status: 'new' };
  },

  getActiveAds() {
    const db = getDb();
    return db
      .prepare(
        `SELECT id, slot_key AS slotKey, sponsor_name AS sponsorName, headline, cta_label AS ctaLabel,
                target_url AS targetUrl, badge_text AS badgeText, impressions, clicks
         FROM ad_placements WHERE active = 1 ORDER BY id ASC`
      )
      .all();
  },

  trackAdEvent(slotKey, eventType) {
    const db = getDb();
    const col = eventType === 'click' ? 'clicks' : 'impressions';
    db.prepare(`UPDATE ad_placements SET ${col} = ${col} + 1 WHERE slot_key = ?`).run(slotKey);
  },
};
