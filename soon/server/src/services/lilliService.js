import { getDb } from '../db/database.js';
import { generatorRepository } from '../repositories/generatorRepository.js';
import { lilliRepository } from '../repositories/lilliRepository.js';

const RUDE_PATTERNS = [
  /\b(fuck|fucking|shit|bitch|asshole|bastard|idiot|stupid|dumb|moron|useless|trash|garbage|crap|loser|hell|damn|suck|sucks)\b/i,
  /\b(shut\s*up|stfu|gtfo|get\s*lost|screw\s*you|hate\s*you)\b/i,
  /\b(chup|bakwas|pagal|gadha|ullu|kutta|kamina|jahil|nikal|bhos|chutiya|harami|tatti|bekar|gandi)\b/i,
  /\b(you\s+are\s+(?:bad|awful|terrible|broken|rubbish))\b/i,
];

const CORPUS = [
  {
    id: 'lilli_identity',
    tags: ['who are you', 'your name', 'lilli', 'hello', 'hi', 'hey', 'assalam', 'salam', 'help', 'what can you do', 'start', 'guide'],
    answer: (ctx) =>
      `Hey ${ctx.firstName} — I'm **Lilli**, your Virsa 3D AI specialist & knowledge assistant!\n\n` +
      `I'm connected directly to your workspace (**${ctx.jobs.length} generated 3D scan(s)** saved in your studio) and trained across Virsa 3D's full heritage & 3D engineering stack:\n` +
      `• **Explore Virsa 3D Model:** Inspect the **Amb Hindu Shahi Temple** twin with crimson YOLOE AI damage detection & calibrated 3D length measurement.\n` +
      `• **Generate Custom 3D Models:** Upload 4–250 photos or a \`.zip\` (up to 2 GB) for full SfM, dense epipolar triangulation, Screened Poisson meshing, and AI damage overlays.\n` +
      `• **Ask Anything:** Ask me about your own generated scans, Amb Temple history, photogrammetry math, YOLOE/SAM2/3DGS AI, conservation, or general study/science questions!`,
    actions: [
      { label: 'Explore Virsa 3D Model', to: '/virsa-model' },
      { label: 'Upload Dataset -> Generate 3D', to: '/generate' },
    ],
  },
  {
    id: 'user_scans_live',
    tags: ['my model', 'my models', 'my scan', 'my scans', 'my job', 'latest scan', 'status', 'progress', 'how many models', 'generated model'],
    answer: (ctx) => {
      if (ctx.jobs.length === 0) {
        return (
          `You haven't generated any custom 3D models yet, ${ctx.firstName}. ` +
          `Head to **3D Generator Studio** and upload 4–250 overlapping photos or a \`.zip\` archive (up to 2 GB) to create your first model!`
        );
      }
      const latest = ctx.jobs[0];
      const completed = ctx.jobs.filter((j) => j.status === 'completed');
      const dims = latest.report?.dimensions
        ? `${latest.report.dimensions.width_m} × ${latest.report.dimensions.height_m} × ${latest.report.dimensions.depth_m} m`
        : 'pending';
      return (
        `**Your Live 3D Generator Workspace (${ctx.jobs.length} total, ${completed.length} completed):**\n` +
        `• **Latest Project (#${latest.id}):** *${latest.title}* — Status: **${latest.status.toUpperCase()}** (${latest.progressPct}%)\n` +
        `• **Geometry:** ${latest.report?.mesh_vertices || 0} vertices / ${latest.report?.mesh_faces || 0} faces (${latest.imageCount} photos)\n` +
        `• **Dimensions & Health:** ${dims} • Structural Health Index: **${latest.report?.health_score ?? 'N/A'}/100**\n` +
        `• Open **3D Generator** to inspect all saved models, toggle red AI damage highlights, measure distances, or download \`.glb\`/\`.ply\`.`
      );
    },
    actions: [{ label: 'Open My 3D Generator Studio', to: '/generate' }],
  },
  {
    id: 'generator_guide',
    tags: ['upload', 'dataset', 'generate', 'create 3d', 'make 3d', 'zip', 'photo', 'images', 'custom model', 'large dataset', 'folder'],
    answer: () =>
      `**How to Generate a High-Accuracy 3D Model on Virsa 3D:**\n` +
      `1. Open **3D Generator** (\`/generate\`).\n` +
      `2. Enter a project **Title** and select a fidelity preset (24, 60, or 120 views).\n` +
      `3. Select **4–250 photos**, pick a whole **Image Folder**, or upload a **large \`.zip\` archive (up to 2 GB)** covering all sides (front, back, left, right, top) with 60–80% overlap.\n` +
      `4. Our pipeline runs:\n` +
      `   • **Stage 1:** EXIF calibration + \`pycolmap\` SfM + **Epipolar Dense Optical-Flow Triangulation**\n` +
      `   • **Stage 2:** \`YOLOE-11s-seg\` multi-view foreground consensus masking\n` +
      `   • **Stage 3:** k-NN outlier pruning & camera-sightline oriented normals\n` +
      `   • **Stage 4:** **Screened Poisson Surface Reconstruction** + QEM simplification + multi-view photographic color projection (\`.glb\` & \`.ply\`)\n` +
      `   • **Stage 5:** Z-projected YOLOE AI damage overlay + calibrated dimensions`,
    actions: [{ label: 'Open 3D Generator Studio', to: '/generate' }],
  },
  {
    id: 'damage_detection',
    tags: ['damage', 'red', 'yolo', 'crack', 'spalling', 'efflorescence', 'severity', 'defect', 'yoloe', 'biological', 'void', 'conservation'],
    answer: () =>
      `**AI Structural Damage Detection (YOLOE-11s-seg + Spectral Stone Masonry Analysis):**\n` +
      `• In **Virsa 3D Model**, select the **AI Damage Detection** tab (or press the red shortcut button above the viewer).\n` +
      `• Structural defects highlight in bright **crimson red** across the 3D mesh.\n` +
      `• **Taxonomy Covered:**\n` +
      `  1. *Structural Void / Superstructure Failure* (Critical)\n` +
      `  2. *Masonry Shear Crack / Fissure* (Critical)\n` +
      `  3. *Material Spalling & Ashlar Delamination* (Moderate)\n` +
      `  4. *Moisture Intrusion & Salt Efflorescence* (Moderate)\n` +
      `  5. *Biological Crust / Lichen Growth* (Minor)\n` +
      `• Click any red region on the 3D temple to inspect severity, confidence, architectural portion, probable cause, and recommended ICOMOS lime-mortar conservation treatment.`,
    actions: [{ label: 'Inspect Amb Temple Damage AI', to: '/virsa-model' }],
  },
  {
    id: 'measurement',
    tags: ['measure', 'length', 'height', 'width', 'dimension', 'meter', 'scale', 'ruler', 'calibration', 'point', 'distance', 'raycast'],
    answer: () =>
      `**3D Building Length Measurement & Metrology:**\n` +
      `• Open **3D Measurement** inside **Virsa 3D Model** (or enable **3D Measure Tool** inside the Generator viewer).\n` +
      `• Click any **two 3D points** on the surface mesh; a Three.js raycaster calculates true Euclidean distance in **meters**, vertical height delta (\`ΔZ\`), horizontal span, and slope.\n` +
      `• **Amb Temple Reference Dimensions:** ~15.0 m total stepped Shikhara height, ~10.4 m × 10.4 m basal plinth footprint.`,
    actions: [{ label: 'Open 3D Measurement Viewer', to: '/virsa-model' }],
  },
  {
    id: 'photogrammetry_theory',
    tags: ['sfm', 'structure from motion', 'sift', 'colmap', 'poisson', 'epipolar', 'fundamental matrix', 'bundle adjustment', '3dgs', 'gaussian splatting', 'nerf', 'sam2', 'm3c2', 'psnr', 'ssim', 'iou', 'how does 3d work'],
    answer: () =>
      `**How Modern 3D Reconstruction & Virsa 3D Algorithms Work:**\n` +
      `• **SIFT & Feature Matching:** Extracts scale/rotation-invariant 128-D descriptors per image and matches correspondences with Lowe's ratio test + RANSAC geometric verification.\n` +
      `• **Bundle Adjustment (SfM):** Jointly optimizes 3D point coordinates and camera poses \`(K, R, t)\` by minimizing reprojection error.\n` +
      `• **Epipolar Dense MVS:** Uses calibrated camera Fundamental matrices \`F = K₂⁻ᵀ [t]ₓ R K₁⁻¹\` to triangulate dense surface flow correspondences with sub-2.5px reprojection accuracy.\n` +
      `• **Screened Poisson Reconstruction:** Solves a 3D Poisson PDE from oriented surface normals to produce smooth watertight meshes.\n` +
      `• **3D Gaussian Splatting (3DGS):** Models anisotropic 3D Gaussians \`(μ, Σ, α, SH)\` trained with \`0.8·L₁ + 0.2·(1-SSIM)\` photometric loss for photorealistic real-time rendering.\n` +
      `• **Research Accuracy (Amb Temple SV-H3D):** \`99.98%\` coverage across 146 cameras, \`99.65%\` structure voxel precision, \`5.18 cm\` M3C2 mean deviation.`,
    actions: [{ label: 'Explore 5-Stage Pipeline', to: '/pipeline' }],
  },
  {
    id: 'amb_heritage',
    tags: ['amb', 'temple', 'soon valley', 'salt range', 'hindu shahi', 'sakesar', 'history', 'heritage', 'pakistan', 'tulaja', 'uchali', 'kanjur', 'khushab'],
    answer: (ctx) => {
      const siteNames = ctx.sites.map((s) => `${s.name} (${s.region})`).join('; ');
      return (
        `**Amb Hindu Shahi Temple & Soon Valley Heritage Atlas:**\n` +
        `• **Amb Sharif Temple (7th–10th Century CE):** Built during the Hindu Shahi period beneath Mount Sakesar using porous local *kanjur* limestone & lime mortar in a towering stepped Nagara *shikhara* with trifoliate entrance niches.\n` +
        `• **Active Atlas Sites:** ${siteNames || 'Amb Hindu Shahi Temple, Tulaja Fort, Uchali Lake'}.\n` +
        `• **Project Context:** Developed under **Virsa 3D — Preserving Heritage** (SV-H3D FYP at FAST-NUCES, supervised by Mr. Umar Iqbal).`
      );
    },
    actions: [
      { label: 'Explore Amb 3D Twin', to: '/virsa-model' },
      { label: 'Browse Heritage Atlas', to: '/sites' },
    ],
  },
  {
    id: 'account_auth',
    tags: ['login', 'account', 'password', 'session', '3 day', 'three day', 'expire', 'sign in', 'register', 'database', 'sqlite'],
    answer: (ctx) =>
      `**Your Virsa 3D Account & 3-Day Session:**\n` +
      `• **Signed in as:** ${ctx.user.name} (\`${ctx.user.email}\`, Role: \`${ctx.user.role}\`)\n` +
      `• **Login Count:** ${ctx.user.loginCount || 1} • **Active Session Expiry:** ${ctx.user.sessionExpiresAt || '3-Day Window'}\n` +
      `• Credentials and generated 3D jobs persist permanently in SQLite. Once your 3-day cookie expires, simply sign back in with your email & password and all your 3D scans remain intact.`,
    actions: [{ label: 'Account Hub', to: '/' }],
  },
  {
    id: 'general_ai_ml',
    tags: ['what is ai', 'artificial intelligence', 'machine learning', 'deep learning', 'neural network', 'transformer', 'chatgpt', 'llm', 'cnn', 'yolo', 'computer vision', 'pytorch', 'python'],
    answer: () =>
      `**AI, Deep Learning & Computer Vision Primer:**\n` +
      `• **Transformers & LLMs (like ChatGPT/Gemini):** Use self-attention \`softmax(QKᵀ/√dₖ)V\` across token embeddings to model long-range context and perform reasoning.\n` +
      `• **YOLO / YOLOE:** Single-stage real-time object detectors & instance segmenters predicting bounding boxes, class embeddings (including open-vocabulary CLIP text embeddings in YOLOE), and pixel masks in one forward pass.\n` +
      `• **LoRA Fine-Tuning:** Updates low-rank weight matrices \`W + ΔW = W + B·A\` on GPUs with a fraction of full-parameter VRAM — Virsa 3D includes \`scripts/train_lilli_gpu.py\` and \`scripts/hpc_train_lilli.slurm\` for GPU cluster LoRA training!`,
    actions: [{ label: 'Account Hub', to: '/' }],
  },
  {
    id: 'lilli_llm_setup',
    tags: ['api key', 'train lilli', 'gpu', 'cluster', 'openai', 'gemini', 'groq', 'offline', 'smarter', 'chatgpt'],
    answer: () =>
      `**Lilli Hybrid AI Mode & GPU Training:**\n` +
      `• Right now I'm running with **Live SQLite Workspace Awareness + Multi-Domain Heritage/AI Retrieval** (no external cloud key needed).\n` +
      `• To unlock full open-ended ChatGPT/Gemini generation, set \`GEMINI_API_KEY\`, \`OPENAI_API_KEY\`, \`GROQ_API_KEY\`, or a GPU-hosted \`LILLI_LLM_URL\` inside \`soon/server/.env\` and restart the server.\n` +
      `• To fine-tune Lilli's LoRA adapter on your HPC GPU cluster (\`59.103.246.24:52222\`), use \`scripts/train_lilli_gpu.py\` + \`scripts/hpc_train_lilli.slurm\`.`,
    actions: [{ label: 'Account Hub', to: '/' }],
  },
  {
    id: 'general_science_web',
    tags: ['three.js', 'webgl', 'glb', 'gltf', 'react', 'node', 'express', 'javascript', 'how to code', 'physics', 'gravity', 'earth', 'pakistan', 'capital', 'islamabad', 'weather', 'time'],
    answer: () =>
      `**Quick Engineering & General Reference:**\n` +
      `• **\`.glb\` / glTF 2.0:** Binary JSON + mesh buffer format for 3D WebGL/Three.js scenes supporting vertex colors, PBR materials, normals, and textures.\n` +
      `• **Three.js Raycasting:** Projects 2D screen pointer coordinates \`[-1, 1]\` through the camera frustum to intersect exact 3D triangles — powering both Virsa 3D's click-to-inspect damage cards and 3D measurement ruler.\n` +
      `• Need help with a specific formula, math calculation (e.g. \`calculate 15.2 * 10.4\`), heritage fact, or Virsa 3D workflow? Ask directly!`,
    actions: [{ label: 'Open Virsa 3D Viewer', to: '/virsa-model' }],
  },
];

function detectMisbehavior(message) {
  return RUDE_PATTERNS.some((re) => re.test(message));
}

function buildFirmBoundaryReply(user, count) {
  const name = user?.name ? user.name.split(' ')[0] : 'friend';
  if (count >= 2) {
    return {
      tone: 'firm',
      content:
        `Whoa—**shut up with that disrespect**, ${name}. You don't talk to me like that in my own 3D heritage lab! ` +
        `Drop the attitude right now. When you're ready to speak properly, pick a real destination below — **Virsa 3D Model** or **3D Generator** — otherwise stay quiet.`,
      actions: [
        { label: 'Go to Account Hub', to: '/' },
        { label: 'Explore Virsa 3D Model', to: '/virsa-model' },
        { label: 'Open 3D Generator', to: '/generate' },
      ],
    };
  }
  return {
    tone: 'firm',
    content:
      `Hey ${name}, **shut up with the attitude** and check your tone! I'm Lilli — I guide researchers through Amb Temple's 3D reconstruction, AI damage detection, and custom 3D model generation, not a punching bag.\n\n` +
      `Here's your direction back on track: drop the rudeness, pick what you want to do below, and ask respectfully.`,
    actions: [
      { label: 'Explore Virsa 3D Model', to: '/virsa-model' },
      { label: 'Generate Custom 3D Model', to: '/generate' },
      { label: 'View 5-Stage Pipeline', to: '/pipeline' },
    ],
  };
}

function trySafeArithmetic(message) {
  const m = message.match(/(?:calculate|compute|what\s+is|eval|solve)?\s*([-+*/().\d\s]{3,40})\??$/i);
  if (!m) return null;
  const expr = m[1].trim();
  if (!/^\d[\d\s+\-*/().]*\d$/.test(expr) || !/[+\-*/]/.test(expr)) return null;
  try {
    const val = Function(`"use strict"; return (${expr});`)();
    if (typeof val === 'number' && Number.isFinite(val)) {
      return `**Result:** \`${expr}\` = **${Number(val.toFixed(6))}**`;
    }
  } catch {
    return null;
  }
  return null;
}

function buildLiveContext(user) {
  const db = getDb();
  const jobs = generatorRepository.listByUser(user.id);
  const sites = db.prepare('SELECT name, slug, region, status FROM heritage_sites ORDER BY id ASC').all();
  const firstName = user?.name ? user.name.split(' ')[0] : 'Explorer';
  return { user, firstName, jobs, sites };
}

function scoreLocalTopics(message, ctx) {
  const lower = message.toLowerCase();
  const words = lower.split(/[^a-z0-9.]+/).filter((w) => w.length >= 2);
  let best = null;
  let bestScore = 0;

  for (const topic of CORPUS) {
    let score = 0;
    for (const tag of topic.tags) {
      if (lower.includes(tag)) {
        score += tag.includes(' ') ? 3.2 : 2.0;
      } else {
        for (const w of words) {
          if (tag.includes(w) && w.length >= 4) score += 0.6;
        }
      }
    }
    if (score > bestScore) {
      bestScore = score;
      best = topic;
    }
  }

  if (best && bestScore >= 1.5) {
    return { content: best.answer(ctx), actions: best.actions || [] };
  }

  const mathAns = trySafeArithmetic(message);
  if (mathAns) {
    return {
      content: `${mathAns}\n\nLet me know if you need any 3D heritage reconstruction, damage inspection, or engineering guidance next!`,
      actions: [{ label: 'Open 3D Generator', to: '/generate' }],
    };
  }

  return null;
}

async function queryExternalLLMIfConfigured({ user, message, ctx, history }) {
  const systemPrompt =
    `You are Lilli, the intelligent AI assistant for Virsa 3D — Preserving Heritage. ` +
    `You help user ${user.name} (${user.email}, role: ${user.role}) with both Virsa 3D platform guidance AND general knowledge like ChatGPT. ` +
    `Live workspace facts: user has ${ctx.jobs.length} generated 3D scans` +
    (ctx.jobs[0]
      ? ` (latest: "${ctx.jobs[0].title}", status=${ctx.jobs[0].status}, faces=${ctx.jobs[0].report?.mesh_faces || 0}, health=${ctx.jobs[0].report?.health_score || 'n/a'})`
      : '') +
    `. Platform has 4-tab Amb Temple viewer (/virsa-model), Generic 5-Stage 3D Generator (/generate, pycolmap SfM + Epipolar MVS + YOLOE + Screened Poisson), Atlas (/sites), and Pipeline (/pipeline). Keep responses helpful, accurate, and concise.`;

  const geminiKey = process.env.GEMINI_API_KEY?.trim();
  if (geminiKey) {
    const model = process.env.LILLI_GEMINI_MODEL || 'gemini-2.0-flash';
    const url = `https://generativelanguage.googleapis.com/v1beta/models/${model}:generateContent?key=${encodeURIComponent(geminiKey)}`;
    const contents = [
      ...history.slice(-6).map((m) => ({
        role: m.role === 'user' ? 'user' : 'model',
        parts: [{ text: m.content }],
      })),
      { role: 'user', parts: [{ text: message }] },
    ];
    const resp = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemPrompt }] },
        contents,
      }),
    });
    if (resp.ok) {
      const json = await resp.json();
      const text = json?.candidates?.[0]?.content?.parts?.[0]?.text;
      if (text) return text.trim();
    }
  }

  const openAiKey = process.env.OPENAI_API_KEY?.trim() || process.env.GROQ_API_KEY?.trim();
  const customUrl = process.env.LILLI_LLM_URL?.trim();
  if (openAiKey || customUrl) {
    const endpoint =
      customUrl ||
      (process.env.GROQ_API_KEY
        ? 'https://api.groq.com/openai/v1/chat/completions'
        : 'https://api.openai.com/v1/chat/completions');
    const model =
      process.env.LILLI_LLM_MODEL ||
      (process.env.GROQ_API_KEY ? 'llama-3.3-70b-versatile' : 'gpt-4o-mini');
    const headers = { 'Content-Type': 'application/json' };
    if (openAiKey) headers.Authorization = `Bearer ${openAiKey}`;
    const resp = await fetch(endpoint, {
      method: 'POST',
      headers,
      body: JSON.stringify({
        model,
        messages: [
          { role: 'system', content: systemPrompt },
          ...history.slice(-6).map((m) => ({
            role: m.role === 'user' ? 'user' : 'assistant',
            content: m.content,
          })),
          { role: 'user', content: message },
        ],
      }),
    });
    if (resp.ok) {
      const json = await resp.json();
      const text = json?.choices?.[0]?.message?.content;
      if (text) return text.trim();
    }
  }

  return null;
}

async function queryWikipediaSummary(message) {
  const cleaned = message
    .replace(/^(?:what\s+is|who\s+is|who\s+are|where\s+is|tell\s+me\s+about|explain|define|can\s+you\s+explain|info\s+on)\s+/i, '')
    .replace(/[?!.]+$/g, '')
    .trim();
  if (cleaned.length < 3 || cleaned.split(/\s+/).length > 8) {
    return null;
  }
  try {
    const searchUrl = `https://en.wikipedia.org/w/api.php?action=opensearch&limit=1&namespace=0&format=json&search=${encodeURIComponent(cleaned)}`;
    const sRes = await fetch(searchUrl, {
      headers: { 'User-Agent': 'Virsa3D-Lilli/1.0' },
      signal: AbortSignal.timeout(3500),
    });
    if (!sRes.ok) return null;
    const sJson = await sRes.json();
    const title = sJson?.[1]?.[0];
    if (!title) return null;

    const sumUrl = `https://en.wikipedia.org/api/rest_v1/page/summary/${encodeURIComponent(title)}`;
    const sumRes = await fetch(sumUrl, {
      headers: { 'User-Agent': 'Virsa3D-Lilli/1.0' },
      signal: AbortSignal.timeout(3500),
    });
    if (!sumRes.ok) return null;
    const sumJson = await sumRes.json();
    if (!sumJson?.extract) return null;
    return {
      content: `**${sumJson.title}:** ${sumJson.extract}`,
      actions: [
        { label: 'Explore Virsa 3D Model', to: '/virsa-model' },
        { label: 'Open 3D Generator', to: '/generate' },
      ],
    };
  } catch {
    return null;
  }
}

export const lilliService = {
  getHistory(userId) {
    return lilliRepository.listByUser(userId);
  },

  clearHistory(userId) {
    lilliRepository.clearByUser(userId);
    return { ok: true };
  },

  async chat({ user, message }) {
    const clean = message.trim();

    if (detectMisbehavior(clean)) {
      const priorWarnings = lilliRepository.countFirmReplies(user.id);
      const reply = buildFirmBoundaryReply(user, priorWarnings);
      const saved = lilliRepository.appendExchange(user.id, {
        userText: clean,
        lilliText: reply.content,
        tone: reply.tone,
        actions: reply.actions,
      });
      return { reply: saved };
    }

    const ctx = buildLiveContext(user);
    const history = lilliRepository.listByUser(user.id, 10);

    // 1. Use live external/cluster LLM API if configured in environment
    try {
      const llmText = await queryExternalLLMIfConfigured({ user, message: clean, ctx, history });
      if (llmText) {
        const saved = lilliRepository.appendExchange(user.id, {
          userText: clean,
          lilliText: llmText,
          tone: 'helpful',
          actions: [
            { label: 'Virsa 3D Model', to: '/virsa-model' },
            { label: '3D Generator', to: '/generate' },
          ],
        });
        return { reply: saved };
      }
    } catch {
      // Fall back cleanly to trained local knowledge engine
    }

    // 2. Trained local Virsa 3D + Live Workspace + General Knowledge Engine
    const localHit = scoreLocalTopics(clean, ctx);
    let finalReply = localHit;

    // 3. Zero-key live Wikipedia knowledge lookup for broad general questions
    if (!finalReply) {
      finalReply = await queryWikipediaSummary(clean);
    }

    if (!finalReply) {
      finalReply = {
        content:
          `I heard you, ${ctx.firstName}! Right now I handle **Virsa 3D**, **your live 3D scans (${ctx.jobs.length} saved)**, **Amb Temple**, **photogrammetry & AI/ML**, **damage inspection**, **3D metrology**, **quick calculations**, and **encyclopedia lookups**.\n\n` +
          `For full conversational reasoning like Gemini/ChatGPT, set \`GEMINI_API_KEY\` in \`soon/server/.env\` (or Vercel Env Vars).`,
        actions: [
          { label: 'Explore Virsa 3D Model', to: '/virsa-model' },
          { label: 'Open 3D Generator', to: '/generate' },
          { label: 'Account Hub', to: '/' },
        ],
      };
    }

    const saved = lilliRepository.appendExchange(user.id, {
      userText: clean,
      lilliText: finalReply.content,
      tone: 'helpful',
      actions: finalReply.actions,
    });
    return { reply: saved };
  },
};
