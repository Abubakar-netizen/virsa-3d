import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import crypto from 'node:crypto';
import { env } from '../config/env.js';

let dbInstance = null;

export function hashPassword(password) {
  const salt = crypto.randomBytes(16).toString('hex');
  const derived = crypto.scryptSync(password, salt, 64).toString('hex');
  return `${salt}:${derived}`;
}

export function verifyPassword(password, storedHash) {
  const parts = String(storedHash || '').split(':');
  if (parts.length !== 2) return false;
  const [salt, keyHex] = parts;
  const keyBuf = Buffer.from(keyHex, 'hex');
  const derivedBuf = crypto.scryptSync(password, salt, 64);
  if (keyBuf.length !== derivedBuf.length) return false;
  return crypto.timingSafeEqual(keyBuf, derivedBuf);
}

export function getDb(customPath) {
  if (dbInstance) return dbInstance;
  const targetPath = customPath || env.dbPath;
  if (targetPath !== ':memory:') {
    fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  }
  const db = new DatabaseSync(targetPath);
  db.exec('PRAGMA foreign_keys = ON;');
  if (targetPath !== ':memory:') {
    db.exec('PRAGMA journal_mode = WAL;');
  }
  initSchema(db);
  seedDatabase(db);
  dbInstance = db;
  return dbInstance;
}

export function resetDbForTests() {
  if (dbInstance) {
    dbInstance.close();
    dbInstance = null;
  }
}

function initSchema(db) {
  db.exec(`
    CREATE TABLE IF NOT EXISTS users (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      name TEXT NOT NULL,
      email TEXT NOT NULL UNIQUE,
      password_hash TEXT NOT NULL,
      role TEXT NOT NULL DEFAULT 'visitor' CHECK (role IN ('visitor', 'educator', 'pro_member', 'admin')),
      subscription_tier TEXT NOT NULL DEFAULT 'free' CHECK (subscription_tier IN ('free', 'scholar_pro', 'school_campus')),
      subscription_status TEXT NOT NULL DEFAULT 'inactive' CHECK (subscription_status IN ('inactive', 'active', 'cancelled')),
      created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS heritage_sites (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      slug TEXT NOT NULL UNIQUE,
      name TEXT NOT NULL,
      tagline TEXT NOT NULL,
      region TEXT NOT NULL,
      era TEXT NOT NULL,
      status TEXT NOT NULL DEFAULT 'coming_soon' CHECK (status IN ('live', 'in_progress', 'coming_soon')),
      featured INTEGER NOT NULL DEFAULT 0,
      summary TEXT NOT NULL,
      historical_narrative TEXT NOT NULL,
      coordinates TEXT NOT NULL,
      elevation_m REAL,
      model_embed_url TEXT,
      model_fast_glb_url TEXT,
      model_download_url TEXT,
      hero_image TEXT NOT NULL,
      telemetry_json TEXT NOT NULL DEFAULT '{}',
      benchmarks_json TEXT NOT NULL DEFAULT '{}',
      tourism_guide_json TEXT NOT NULL DEFAULT '{}',
      education_pack_json TEXT NOT NULL DEFAULT '{}',
      vote_count INTEGER NOT NULL DEFAULT 0,
      view_count INTEGER NOT NULL DEFAULT 0,
      created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS site_photos (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      site_id INTEGER NOT NULL,
      image_url TEXT NOT NULL,
      caption TEXT NOT NULL,
      photographer TEXT NOT NULL DEFAULT 'Virsa3D Survey Team',
      sort_order INTEGER NOT NULL DEFAULT 0,
      FOREIGN KEY (site_id) REFERENCES heritage_sites(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS pipeline_stages (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      stage_number INTEGER NOT NULL UNIQUE,
      title TEXT NOT NULL,
      subtitle TEXT NOT NULL,
      toolset TEXT NOT NULL,
      key_metric TEXT NOT NULL,
      description TEXT NOT NULL,
      technical_details_json TEXT NOT NULL DEFAULT '[]',
      visual_image TEXT NOT NULL
    );

    CREATE TABLE IF NOT EXISTS site_reviews (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      site_id INTEGER NOT NULL,
      author_name TEXT NOT NULL,
      visitor_type TEXT NOT NULL CHECK (visitor_type IN ('Tourist', 'Student', 'Educator', 'Researcher')),
      rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
      comment TEXT NOT NULL,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      FOREIGN KEY (site_id) REFERENCES heritage_sites(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS school_inquiries (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      institution_name TEXT NOT NULL,
      contact_name TEXT NOT NULL,
      email TEXT NOT NULL,
      student_count INTEGER NOT NULL CHECK (student_count BETWEEN 1 AND 10000),
      plan_interest TEXT NOT NULL,
      notes TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'contacted', 'approved')),
      created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS ad_placements (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      slot_key TEXT NOT NULL UNIQUE,
      sponsor_name TEXT NOT NULL,
      headline TEXT NOT NULL,
      cta_label TEXT NOT NULL,
      target_url TEXT NOT NULL,
      badge_text TEXT NOT NULL,
      impressions INTEGER NOT NULL DEFAULT 0,
      clicks INTEGER NOT NULL DEFAULT 0,
      active INTEGER NOT NULL DEFAULT 1
    );

    CREATE TABLE IF NOT EXISTS generation_jobs (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id INTEGER NOT NULL,
      title TEXT NOT NULL,
      description TEXT NOT NULL DEFAULT '',
      status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed')),
      current_stage TEXT NOT NULL DEFAULT 'queued',
      progress_pct INTEGER NOT NULL DEFAULT 0,
      image_count INTEGER NOT NULL DEFAULT 0,
      dataset_dir TEXT NOT NULL,
      output_dir TEXT NOT NULL,
      model_glb_url TEXT,
      damage_overlay_url TEXT,
      pointcloud_ply_url TEXT,
      report_json TEXT NOT NULL DEFAULT '{}',
      error_message TEXT,
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      completed_at TEXT,
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );

    CREATE TABLE IF NOT EXISTS lilli_messages (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      user_id INTEGER NOT NULL,
      role TEXT NOT NULL CHECK (role IN ('user', 'lilli')),
      content TEXT NOT NULL,
      tone TEXT NOT NULL DEFAULT 'helpful',
      actions_json TEXT NOT NULL DEFAULT '[]',
      created_at TEXT NOT NULL DEFAULT (datetime('now')),
      FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
    );
  `);
  // Safe idempotent migration for existing databases
  const cols = db.prepare('PRAGMA table_info(heritage_sites)').all().map((c) => c.name);
  if (!cols.includes('model_fast_glb_url')) {
    db.exec('ALTER TABLE heritage_sites ADD COLUMN model_fast_glb_url TEXT;');
  }
  const userCols = db.prepare('PRAGMA table_info(users)').all().map((c) => c.name);
  if (!userCols.includes('last_login_at')) {
    db.exec('ALTER TABLE users ADD COLUMN last_login_at TEXT;');
  }
  if (!userCols.includes('login_count')) {
    db.exec('ALTER TABLE users ADD COLUMN login_count INTEGER NOT NULL DEFAULT 0;');
  }
  if (!userCols.includes('session_expires_at')) {
    db.exec('ALTER TABLE users ADD COLUMN session_expires_at TEXT;');
  }
  db.prepare(
    `UPDATE heritage_sites
     SET model_fast_glb_url = 'https://abubakar-netizen.github.io/virsa-3d/static/amb_temple_web.glb'
     WHERE slug = 'amb-hindu-shahi-temple' AND model_fast_glb_url IS NULL`
  ).run();
}

function seedDatabase(db) {
  const userCount = db.prepare('SELECT COUNT(*) AS c FROM users').get().c;
  if (userCount === 0) {
    const insertUser = db.prepare(
      `INSERT INTO users (name, email, password_hash, role, subscription_tier, subscription_status)
       VALUES (?, ?, ?, ?, ?, ?)`
    );
    insertUser.run(
      'Virsa3D Admin',
      env.adminSeedEmail.toLowerCase(),
      hashPassword(env.adminSeedPassword),
      'admin',
      'school_campus',
      'active'
    );
    insertUser.run(
      'Ayesha Khan (Educator Demo)',
      'educator@soonvalley.edu.pk',
      hashPassword('Educator!2026'),
      'educator',
      'school_campus',
      'active'
    );
  }

  const siteCount = db.prepare('SELECT COUNT(*) AS c FROM heritage_sites').get().c;
  if (siteCount === 0) {
    const insertSite = db.prepare(`
      INSERT INTO heritage_sites (
        slug, name, tagline, region, era, status, featured, summary, historical_narrative,
        coordinates, elevation_m, model_embed_url, model_fast_glb_url, model_download_url, hero_image,
        telemetry_json, benchmarks_json, tourism_guide_json, education_pack_json, vote_count, view_count
      ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    `);

    const ambResult = insertSite.run(
      'amb-hindu-shahi-temple',
      'Amb Hindu Shahi Temple Complex',
      '9th-Century Salt Range Monument · 4K UAV Photogrammetric Digital Twin',
      'Soon Valley / Sakesar Ridge, Khushab District, Punjab',
      '7th – 9th Century CE (Hindu Shahi Dynasty)',
      'live',
      1,
      'Perched at 822.5 meters above sea level in the Salt Range above Amb Sharif, this Kashmiri-Gandharan sandstone Shikhara complex is Pakistan’s flagship SV-H3D digital twin with 2.92M faces and 99.98% facade coverage.',
      'Constructed from finely dressed mortarless kanja sandstone ashlar blocks during the Hindu Shahi dynasty (7th–9th century CE), the Amb Temple Complex exhibits signature Kashmiri-Gandharan architecture: a towering 13.5m curvilinear Shikhara with fluted pilasters, trifoliate sanctum porticoes, and an elevated circumambulatory plinth (pradakshina). Threatened by weathering, seismic shifts, and remote terrain erosion, the Virsa3D Team at FAST-NUCES (supervised by Mr. Umar Iqbal) captured 146 cross-view UAV frames to preserve every millimeter digitally.',
      '32.5084334° N, 71.9363274° E',
      822.5,
      'https://abubakar-netizen.github.io/virsa-3d/',
      'https://abubakar-netizen.github.io/virsa-3d/static/amb_temple_web.glb',
      'https://abubakar-netizen.github.io/virsa-3d/static/amb_temple_textured_model.glb',
      '/images/hero-soon-valley.jpg',
      JSON.stringify({
        facesMaster: '2,917,998',
        facesWebTwin: '300,000',
        textureAtlas: '4096 × 4096 px',
        alignedCameras: '146 / 146 (100%)',
        gsd: '2.10 mm/pixel',
        rmsError: '0.455 px',
        datum: 'WGS 84 / UTM Zone 43N',
        classifiedPoints: '9.76 Million',
        towerHeight: '13.5 m',
      }),
      JSON.stringify({
        facadeCoverage: '99.98%',
        voxelPrecision3D: '99.65%',
        structure2DIoU: '88.42%',
        m3c2MeanDev: '5.18 cm',
        residualVoids: '0.02%',
        ablation: [
          { config: 'Config A (Nadir-Only)', cameras: 42, coverage: '78.45%', voids: '21.55%' },
          { config: 'Config B (Nadir + Oblique)', cameras: 114, coverage: '99.72%', voids: '0.28%' },
          { config: 'Config C (SV-H3D Full)', cameras: 146, coverage: '99.98%', voids: '0.02%' },
        ],
        sam2d: [
          { cls: 'Structure (Class 6)', precision: '95.12%', recall: '92.60%', f1: '93.85%', iou: '88.42%' },
          { cls: 'Ground / Plinth (Class 2)', precision: '94.30%', recall: '90.88%', f1: '92.56%', iou: '86.15%' },
          { cls: 'Arid Vegetation (Class 5)', precision: '91.55%', recall: '87.89%', f1: '89.68%', iou: '81.30%' },
          { cls: 'Macro Mean', precision: '93.66%', recall: '90.46%', f1: '92.05%', iou: '85.29%' },
        ],
      }),
      JSON.stringify({
        bestSeason: 'October – March (Mild 12°C–24°C Salt Range weather)',
        nearestHub: 'Naushera (Soon Valley) · 38 km via Amb Sharif Road',
        accessDifficulty: 'Moderate (4x4 recommended for final ridge climb + 20 min hike)',
        nearbySpots: ['Uchali Lake Ramsar Wetland', 'Kanhatti Botanical Gardens', 'Sakesar Hill Station'],
        localTips: [
          'Hire a local Soon Valley community guide at Amb Sharif village.',
          'Carry drinking water and sturdy hiking boots for limestone ridges.',
          'Respect archaeological masonry — never climb on the fragile 9th-century plinth.',
        ],
      }),
      JSON.stringify({
        gradeLevels: 'Grade 8–12 History, BS Architecture, Civil & Geomatics Engineering',
        learningOutcomes: [
          'Compare Kashmiri-Gandharan Shikhara masonry vs. Salt Range limestone geology.',
          'Inspect 3-tier UAV photogrammetry geometry and M3C2 error margins.',
          'Analyze Meta SAM 2.1 semantic separation of heritage stone vs. arid vegetation.',
        ],
        quizPrompt: 'Why did Config C (146 cross-view cameras) drop vertical wall voids from 21.55% to 0.02%?',
        worksheetMinutes: 45,
      }),
      184,
      1420
    );

    const ambId = Number(ambResult.lastInsertRowid);
    const insertPhoto = db.prepare(
      'INSERT INTO site_photos (site_id, image_url, caption, photographer, sort_order) VALUES (?, ?, ?, ?, ?)'
    );
    insertPhoto.run(
      ambId,
      '/images/hero-soon-valley.jpg',
      'Golden-hour silhouette of the 13.5m Amb Shikhara overlooking the Salt Range escarpment.',
      'Virsa3D Field Expedition',
      1
    );
    insertPhoto.run(
      ambId,
      '/images/amb-temple-detail.jpg',
      'Trifoliate sanctum portico & mortarless kanja sandstone ashlar masonry courses.',
      'Virsa3D Architectural Survey',
      2
    );
    insertPhoto.run(
      ambId,
      '/images/amb-aerial-survey.svg',
      'Cross-view UAV photogrammetry altitude sweep capturing roof, plinth, and surrounding vegetation.',
      'SV-H3D Drone Flight Tier 3',
      3
    );
    insertPhoto.run(
      ambId,
      '/images/pipeline-stages.svg',
      'Multi-modal semantic decomposition: RGB mesh, point cloud, and SAM 2.1 structure masks.',
      'FAST-NUCES Virsa3D Lab',
      4
    );

    // Upcoming Soon Valley / Salt Range sites ("In future more is coming")
    insertSite.run(
      'tulaja-fort-soon-valley',
      'Tulaja Fort — Cliff Citadel of Soon Valley',
      'Ancient Limestone Escarpment Fortress · Phase 2 UAV Digital Twin',
      'Near Uchali & Kufri, Soon Valley, Khushab',
      'Pre-Islamic / Medieval Salt Range Era',
      'in_progress',
      0,
      'Built atop a sheer 150-meter vertical cliff in Soon Valley, Tulaja Fort offers dramatic ruins, ancient stone cisterns, and panoramic valley defense walls.',
      'Historically attributed to early Salt Range rulers, Tulaja Fort sits on an isolated tabletop plateau accessible only through a narrow rock-cut trail. Phase 2 Virsa3D mapping will use RTK-UAV oblique orbits to capture its sheer cliff faces.',
      '32.5672° N, 72.0128° E',
      940.0,
      null,
      null,
      null,
      '/images/site-tulaja-fort.svg',
      JSON.stringify({ status: 'Phase 2 Drone Flight Permit & RTK Planning', plannedCameras: '220+ Oblique & Cliff Sweeps' }),
      JSON.stringify({}),
      JSON.stringify({
        bestSeason: 'November – February',
        nearestHub: 'Uchali Village (Soon Valley)',
        accessDifficulty: 'Challenging Cliff Trek (Local guide mandatory)',
        nearbySpots: ['Uchali Lake', 'Khabeki Lake', 'Sakesar'],
        localTips: ['Start ascent at sunrise before noon winds pick up on the cliff edge.'],
      }),
      JSON.stringify({
        gradeLevels: 'Archaeology, Defensive Architecture & GIS Mapping',
        learningOutcomes: ['Study medieval hill-fort water harvesting cisterns in arid limestone plateaus.'],
      }),
      127,
      380
    );

    insertSite.run(
      'uchali-lake-eco-heritage',
      'Uchali Lake & Sakesar Geo-Heritage Trail',
      'Ramsar Salt-Lake Ecosystem & Paleolithic Trail · Phase 3 Digital Twin',
      'Uchali Basin, Soon Valley, Khushab',
      'Geological & Cultural Landscape',
      'coming_soon',
      0,
      'Soon Valley’s largest saline lake framed by the Sakesar mountains, migratory flamingo habitats, and ancient rock-shelter pathways.',
      'Uchali Lake forms the ecological heart of Soon Valley. Virsa3D plans to combine aerial orthomosaics, seasonal water-level change monitoring, and interactive eco-tourism trails for schools and travelers.',
      '32.5567° N, 72.0226° E',
      764.0,
      null,
      null,
      null,
      '/images/site-uchali-lake.jpg',
      JSON.stringify({ status: 'Phase 3 Orthomosaic & Eco-Tourism Storymap', plannedResolution: '1.5 cm/px Corridor Twin' }),
      JSON.stringify({}),
      JSON.stringify({
        bestSeason: 'December – February (Migratory Bird Season)',
        nearestHub: 'Naushera (25 mins drive)',
        accessDifficulty: 'Easy Paved Road Access (Family & School Friendly)',
        nearbySpots: ['Khabeki Lake', 'Jhalar Lake', 'Amb Sharif'],
        localTips: ['Bring binoculars for migratory white-headed ducks and flamingos at dawn.'],
      }),
      JSON.stringify({
        gradeLevels: 'Environmental Science, Geography & Eco-Tourism',
        learningOutcomes: ['Analyze closed-basin wetland conservation and salt-range biodiversity.'],
      }),
      98,
      295
    );
  }

  const stageCount = db.prepare('SELECT COUNT(*) AS c FROM pipeline_stages').get().c;
  if (stageCount === 0) {
    const insertStage = db.prepare(`
      INSERT INTO pipeline_stages (stage_number, title, subtitle, toolset, key_metric, description, technical_details_json, visual_image)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    `);
    insertStage.run(
      1,
      'Stage 01 — 3-Tier Cross-View UAV Acquisition',
      'Eliminating vertical facade voids on sheer stone monuments',
      'UAV Flight Grid · Nadir + 45° Oblique + Vertical Close-Range',
      '146 / 146 Aligned Cameras · 2.10 mm/px GSD',
      'Standard nadir-only drone flights miss 21.55% of carved vertical temple walls. We designed a 3-tier cross-view flight architecture combining overhead grid passes, 45-degree orbital rings, and low-altitude facade sweeps around the 13.5m Shikhara.',
      JSON.stringify([
        'Config A (Nadir-Only, 42 cams): 78.45% coverage, 21.55% voids',
        'Config B (Nadir + Oblique, 114 cams): 99.72% coverage',
        'Config C (SV-H3D Full, 146 cams): 99.98% coverage, 0.02% voids',
      ]),
      '/images/amb-aerial-survey.jpg'
    );
    insertStage.run(
      2,
      'Stage 02 — Structure-from-Motion (SfM) & Dense MVS',
      'Sub-millimeter camera pose estimation & 9.76M spatial point cloud',
      'SfM Bundle Adjustment · Multi-View Stereo · WGS 84 UTM 43N',
      '0.455 px RMS Error · 9.76M Point Cloud',
      'Every high-resolution drone photograph was matched using invariant feature descriptors and refined via bundle adjustment. Dense Multi-View Stereo reconstructed 9.76 million georeferenced 3D points anchored to WGS 84 / UTM Zone 43N.',
      JSON.stringify([
        '100% camera alignment (146 out of 146 frames calibrated)',
        '0.455 pixel RMS reprojection accuracy across carved reliefs',
        'M3C2 surface comparison confirms 5.18 cm mean geometric fidelity',
      ]),
      '/images/pipeline-stages.jpg'
    );
    insertStage.run(
      3,
      'Stage 03 — 3D Gaussian Splatting & 4K Mesh Texturing',
      'Dual-representation digital twin: Master 2.92M mesh + 3DGS field',
      '3DGS Field · Poisson Surface Mesh · 4K UV Texture Atlas',
      '2,917,998 Faces · 4096 × 4096 px Atlas',
      'From the dense geometric manifold, we generated both a continuous 3D Gaussian Splatting radiance field and a watertight 2.92-million-face GLB master mesh wrapped in a crisp 4096×4096 photo-projected stone texture atlas, plus a 300k-face 60 FPS Web Twin LOD.',
      JSON.stringify([
        'Master GLB: 2,917,998 faces (92.9 MB) for archival conservation',
        'Web Twin LOD: 300,000 faces streaming smoothly at 60 FPS',
        'Supports Sandstone Clay, Wireframe, and Salt Range Daylight profiles',
      ]),
      '/images/amb-temple-detail.jpg'
    );
    insertStage.run(
      4,
      'Stage 04 — Meta SAM 2.1 Semantic & ASPRS Decomposition',
      'AI-powered isolation of temple masonry vs. ground vs. vegetation',
      'Meta SAM 2.1 · 2D-to-3D Back-Projection · ASPRS LAS 1.4',
      '99.65% 3D Voxel Precision · 88.42% 2D IoU',
      'Using Meta SAM 2.1 on held-out views and projecting semantic masks onto the 0.5m 3D voxel grid, we automatically separated historic Structure (ASPRS Class 6) from Plinth/Ground (Class 2) and encroaching Arid Vegetation (Class 5) for structural conservation.',
      JSON.stringify([
        'Structure (Class 6): 99.65% 3D Precision, 95.12% 2D Precision',
        'Ground / Plinth (Class 2): 99.75% 3D Precision',
        'Arid Vegetation (Class 5): 96.28% 3D F1-Score for root-threat tracking',
      ]),
      '/images/pipeline-stages.jpg'
    );
    insertStage.run(
      5,
      'Stage 05 — Zero-CDN WebGL Twin & Heritage Portal',
      'Transforming academic research into tourism, education & revenue',
      'Three.js Local Bundle · Secure Express/SQLite API · Virsa 3D Portal',
      '60 FPS Browser Experience · Global Access',
      'We packaged the Three.js loaders locally for reliability and wrapped the 3D twin inside this Virsa 3D full-stack platform—uniting school curriculum kits, Soon Valley tourist guides, sponsor ad slots, and monthly memberships.',
      JSON.stringify([
        'Hosted 3D engine on GitHub Pages + Full-stack SSD portal backend',
        '6 architectural camera presets (Front Portico, Shikhara Apex, Aerial Drone)',
        'Built-in scaling path to plug in Tulaja Fort, Uchali Lake & Katas Raj',
      ]),
      '/images/hero-soon-valley.jpg'
    );
  }

  const reviewCount = db.prepare('SELECT COUNT(*) AS c FROM site_reviews').get().c;
  if (reviewCount === 0) {
    const amb = db.prepare('SELECT id FROM heritage_sites WHERE slug = ?').get('amb-hindu-shahi-temple');
    if (amb) {
      const insertRev = db.prepare(
        'INSERT INTO site_reviews (site_id, author_name, visitor_type, rating, comment) VALUES (?, ?, ?, ?, ?)'
      );
      insertRev.run(
        amb.id,
        'Dr. Kamran Siddiqui',
        'Educator',
        5,
        'Used the Amb Temple 3D Digital Twin in my Architecture History lecture. Students could inspect the Shikhara pilasters and ASPRS structural layers without leaving Lahore.'
      );
      insertRev.run(
        amb.id,
        'Zainab Tariq',
        'Tourist',
        5,
        'Visited Soon Valley last winter after seeing Virsa3D on Instagram. The GPS coordinates and heritage notes helped us plan our Uchali Lake + Amb Sharif trip seamlessly!'
      );
    }
  }

  const adCount = db.prepare('SELECT COUNT(*) AS c FROM ad_placements').get().c;
  if (adCount === 0) {
    const insertAd = db.prepare(`
      INSERT INTO ad_placements (slot_key, sponsor_name, headline, cta_label, target_url, badge_text, impressions, clicks, active)
      VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)
    `);
    insertAd.run(
      'hero_banner',
      'Soon Valley Eco-Resorts & Jeep Guides',
      'Planning a physical heritage tour to Amb Sharif, Uchali Lake & Sakesar? Book verified local 4x4 ridge guides & eco-lodges.',
      'Explore Tour Packages',
      '/education-tourism',
      'Sponsored Tourism Partner',
      412,
      38
    );
    insertAd.run(
      'sidebar_edu',
      'Virsa 3D School Campus Edition',
      'Bring Soon Valley archaeology into your STEM & History classrooms with 50 student seats + 3D lab worksheets.',
      'Request School Demo',
      '/membership',
      'Institutional Plan',
      289,
      27
    );
  }
}
