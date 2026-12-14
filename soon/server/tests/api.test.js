import { describe, it, before, after } from 'node:test';
import assert from 'node:assert/strict';
import http from 'node:http';
import { getDb, resetDbForTests } from '../src/db/database.js';
import { createApp } from '../src/app.js';
import { env } from '../src/config/env.js';

let server;
let baseUrl;

async function request(path, options = {}) {
  const res = await fetch(`${baseUrl}${path}`, {
    ...options,
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
  });
  const text = await res.text();
  let json = null;
  try {
    json = JSON.parse(text);
  } catch {
    json = { raw: text };
  }
  return { status: res.status, headers: res.headers, json };
}

describe('Virsa 3D API & Security Suite', () => {
  before(async () => {
    resetDbForTests();
    getDb(':memory:');
    const app = createApp();
    server = http.createServer(app);
    await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    baseUrl = `http://127.0.0.1:${addr.port}`;
  });

  after(async () => {
    await new Promise((resolve) => server.close(resolve));
    resetDbForTests();
  });

  it('returns health status and security headers', async () => {
    const res = await request('/api/health');
    assert.equal(res.status, 200);
    assert.equal(res.json.status, 'ok');
    assert.ok(res.headers.get('content-security-policy'));
    assert.equal(res.headers.get('x-powered-by'), null);
  });

  it('serves Amb Temple live site + upcoming Soon Valley sites + 5 pipeline stages', async () => {
    const sitesRes = await request('/api/sites');
    assert.equal(sitesRes.status, 200);
    assert.ok(sitesRes.json.sites.length >= 3);
    const amb = sitesRes.json.sites.find((s) => s.slug === 'amb-hindu-shahi-temple');
    assert.ok(amb);
    assert.equal(amb.modelEmbedUrl, 'https://abubakar-netizen.github.io/virsa-3d/');

    const pipeRes = await request('/api/pipeline');
    assert.equal(pipeRes.status, 200);
    assert.equal(pipeRes.json.stages.length, 5);
  });

  it('blocks unauthenticated admin site creation and enforces RBAC', async () => {
    const unauth = await request('/api/sites', {
      method: 'POST',
      body: JSON.stringify({
        slug: 'test-site',
        name: 'Test Site',
        tagline: 'Test Tagline',
        region: 'Soon Valley',
        era: 'Medieval',
        status: 'coming_soon',
        summary: 'Summary text long enough',
        historicalNarrative: 'Narrative text long enough',
        coordinates: '32.5 N, 72.0 E',
      }),
    });
    assert.equal(unauth.status, 401);

    // Register normal visitor
    const reg = await request('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({
        name: 'Visitor User',
        email: 'visitor@test.pk',
        password: 'StrongPassword!123',
      }),
    });
    assert.equal(reg.status, 201);
    const visitorCookie = reg.headers.get('set-cookie').split(';')[0];

    const forbidden = await request('/api/sites', {
      method: 'POST',
      headers: { Cookie: visitorCookie },
      body: JSON.stringify({
        slug: 'test-site',
        name: 'Test Site',
        tagline: 'Test Tagline',
        region: 'Soon Valley',
        era: 'Medieval',
        status: 'coming_soon',
        summary: 'Summary text long enough',
        historicalNarrative: 'Narrative text long enough',
        coordinates: '32.5 N, 72.0 E',
      }),
    });
    assert.equal(forbidden.status, 403);
  });

  it('rejects unsafe javascript: URLs and mass-assignment fields via Zod strict validation', async () => {
    const login = await request('/api/auth/login', {
      method: 'POST',
      body: JSON.stringify({
        email: env.adminSeedEmail,
        password: env.adminSeedPassword,
      }),
    });
    assert.equal(login.status, 200);
    const adminCookie = login.headers.get('set-cookie').split(';')[0];

    const badUrl = await request('/api/sites', {
      method: 'POST',
      headers: { Cookie: adminCookie },
      body: JSON.stringify({
        slug: 'xss-attempt',
        name: 'XSS Site',
        tagline: 'Test Tagline',
        region: 'Soon Valley',
        era: 'Medieval',
        status: 'live',
        summary: 'Summary text long enough',
        historicalNarrative: 'Narrative text long enough',
        coordinates: '32.5 N, 72.0 E',
        modelEmbedUrl: 'javascript:alert(1)',
      }),
    });
    assert.equal(badUrl.status, 400);

    const validCreate = await request('/api/sites', {
      method: 'POST',
      headers: { Cookie: adminCookie },
      body: JSON.stringify({
        slug: 'sodhi-jaywali-springs',
        name: 'Sodhi Jaywali Monastery & Springs',
        tagline: 'Soon Valley Heritage Waterworks · Phase 4 Planned',
        region: 'Sodhi Jaywali, Soon Valley',
        era: 'Ancient / Colonial Rest House',
        status: 'coming_soon',
        summary: 'Natural canyon springs and ancient stone stepped terraces in eastern Soon Valley.',
        historicalNarrative: 'A lush canyon oasis in Soon Valley combining historic stone water channels with heritage forest trails.',
        coordinates: '32.5781° N, 72.1892° E',
      }),
    });
    assert.equal(validCreate.status, 201);
  });

  it('handles SQL injection attempts safely in slug lookup', async () => {
    const sqli = await request("/api/sites/' OR 1=1 --");
    assert.equal(sqli.status, 400);
  });

  it('records school inquiry and subscription updates', async () => {
    const inq = await request('/api/monetization/school-inquiry', {
      method: 'POST',
      body: JSON.stringify({
        institutionName: 'Beaconhouse Soon Valley Campus',
        contactName: 'Principal Tariq',
        email: 'principal@school.edu.pk',
        studentCount: 120,
        planInterest: 'School & University Campus',
      }),
    });
    assert.equal(inq.status, 201);
  });

  it('allows same-host Origin (Vite crossorigin assets) and blocks untrusted Origin', async () => {
    const url = new URL(baseUrl);
    const sameHostRes = await request('/api/health', {
      headers: { Origin: `${url.protocol}//${url.host}` },
    });
    assert.equal(sameHostRes.status, 200);

    const evilRes = await request('/api/health', {
      headers: { Origin: 'https://evil-attacker.example' },
    });
    assert.equal(evilRes.status, 403);
  });

  it('tracks 3-day persistent login sessions and exposes Lilli AI guide + boundary enforcement', async () => {
    // Unauthenticated requests to Lilli and Generator must be blocked
    const unauthLilli = await request('/api/lilli/history');
    assert.equal(unauthLilli.status, 401);
    const unauthGen = await request('/api/generator/jobs');
    assert.equal(unauthGen.status, 401);

    // Register & verify 3-day session metadata
    const reg = await request('/api/auth/register', {
      method: 'POST',
      body: JSON.stringify({
        name: 'FYP Researcher',
        email: 'fyp-test@virsa3d.pk',
        password: 'StrongPassword2026!',
      }),
    });
    assert.equal(reg.status, 201);
    assert.ok(reg.json.user.sessionExpiresAt);
    const cookie = reg.headers.get('set-cookie');
    assert.match(cookie, /Max-Age=259200/i); // 3 days = 259200s

    // Polite guide query to Lilli
    const guideRes = await request('/api/lilli/chat', {
      method: 'POST',
      headers: { Cookie: cookie },
      body: JSON.stringify({ message: 'How do I upload a dataset to generate a 3D model?' }),
    });
    assert.equal(guideRes.status, 200);
    assert.equal(guideRes.json.reply.tone, 'helpful');
    assert.ok(guideRes.json.reply.actions.some((a) => a.to === '/generate'));

    // Misbehavior triggers Lilli firm boundary response
    const rudeRes = await request('/api/lilli/chat', {
      method: 'POST',
      headers: { Cookie: cookie },
      body: JSON.stringify({ message: 'You are stupid and useless, shut up' }),
    });
    assert.equal(rudeRes.status, 200);
    assert.equal(rudeRes.json.reply.tone, 'firm');
    assert.match(rudeRes.json.reply.content.toLowerCase(), /shut up/);

    // Generator jobs list + invalid empty upload rejection
    const jobsRes = await request('/api/generator/jobs', { headers: { Cookie: cookie } });
    assert.equal(jobsRes.status, 200);
    assert.deepEqual(jobsRes.json.jobs, []);

    const emptyUpload = await fetch(`${baseUrl}/api/generator/jobs`, {
      method: 'POST',
      headers: { Cookie: cookie },
      body: new FormData(),
    });
    assert.equal(emptyUpload.status, 400);

    // Verify local advanced 4-tab viewer is served
    const viewerRes = await fetch(`${baseUrl}/virsa-viewer/`);
    assert.equal(viewerRes.status, 200);
  });
});
