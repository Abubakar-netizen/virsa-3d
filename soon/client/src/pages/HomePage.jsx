import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Box,
  Compass,
  GraduationCap,
  Layers,
  MapPin,
  ShieldCheck,
  Sparkles,
  ThumbsUp,
} from 'lucide-react';
import { apiRequest } from '../api/client.js';
import ThreeDTwinViewport from '../components/ThreeDTwinViewport.jsx';
import AdBanner from '../components/AdBanner.jsx';

export default function HomePage() {
  const [sites, setSites] = useState([]);
  const [stages, setStages] = useState([]);
  const [ambSite, setAmbSite] = useState(null);

  useEffect(() => {
    apiRequest('/sites')
      .then((res) => {
        setSites(res.sites || []);
        const live = (res.sites || []).find((s) => s.slug === 'amb-hindu-shahi-temple') || res.sites?.[0];
        setAmbSite(live || null);
      })
      .catch(() => {});

    apiRequest('/pipeline')
      .then((res) => setStages(res.stages || []))
      .catch(() => {});
  }, []);

  async function handleVote(slug) {
    try {
      const updated = await apiRequest(`/sites/${slug}/vote`, { method: 'POST' });
      setSites((prev) => prev.map((s) => (s.slug === slug ? { ...s, voteCount: updated.voteCount } : s)));
    } catch {
      // ignore rate limit quietly
    }
  }

  return (
    <div>
      {/* Hero Section */}
      <section className="hero-section">
        <div
          className="hero-backdrop"
          style={{ backgroundImage: "url('/images/hero-soon-valley.jpg')" }}
          aria-hidden="true"
        />
        <div className="hero-scrim" aria-hidden="true" />

        <div className="container hero-content">
          <div>
            <span className="eyebrow">
              <Sparkles size={13} />
              Soon Valley · Salt Range Archaeology · FYP-1 SV-H3D
            </span>
            <h1 className="hero-title">
              VIRSA 3D — <span>Preserving Heritage</span> in Millimeter Precision
            </h1>
            <p className="hero-lead">
              Explore Soon Valley’s endangered stone monuments in interactive 4K WebGL. Built for tourists, schools, universities, and researchers—transforming UAV photogrammetry &amp; AI into living cultural preservation.
            </p>

            <div className="hero-cta-row">
              <a href="#live-3d-twin" className="btn btn-primary">
                <Box size={18} />
                <span>Launch Live 3D Model</span>
              </a>
              <Link to="/pipeline" className="btn btn-secondary">
                <Layers size={18} />
                <span>How We Built This Model</span>
              </Link>
              <Link to="/membership" className="btn btn-cyan">
                <span>Scholar Pro &amp; School Plans</span>
                <ArrowRight size={16} />
              </Link>
            </div>

            <div className="hero-telemetry-grid">
              <div className="telemetry-pill">
                <strong>2.92M</strong>
                <span>Master Mesh Faces</span>
              </div>
              <div className="telemetry-pill">
                <strong>99.98%</strong>
                <span>Facade Coverage</span>
              </div>
              <div className="telemetry-pill">
                <strong>99.65%</strong>
                <span>3D Voxel Precision</span>
              </div>
              <div className="telemetry-pill">
                <strong>2.10 mm</strong>
                <span>Pixel GSD Accuracy</span>
              </div>
            </div>
          </div>

          <div className="glass-card hero-highlight-card">
            <span className="status-badge status-live" style={{ marginBottom: 14 }}>
              Flagship Digital Twin · Live
            </span>
            <h2 className="display-font" style={{ margin: '0 0 8px', fontSize: '1.45rem' }}>
              Amb Hindu Shahi Temple
            </h2>
            <p className="mono" style={{ fontSize: '0.78rem', color: 'var(--sandstone-light)', margin: '0 0 14px' }}>
              32.5084334° N, 71.9363274° E · 822.5 m ASL
            </p>
            <img
              src="/images/amb-temple-detail.jpg"
              alt="Carved sandstone facade of Amb Hindu Shahi Temple"
              style={{
                width: '100%',
                height: 195,
                objectFit: 'cover',
                borderRadius: 12,
                border: '1px solid var(--border-subtle)',
                marginBottom: 16,
              }}
            />
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0 0 18px' }}>
              7th–9th century Kashmiri-Gandharan sandstone Shikhara captured across 146 cross-view drone poses and segmented with Meta SAM 2.1.
            </p>
            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
              <Link to="/sites/amb-hindu-shahi-temple" className="btn btn-primary btn-sm" style={{ flex: 1 }}>
                Full Data &amp; Gallery
              </Link>
              <Link to="/education-tourism" className="btn btn-secondary btn-sm" style={{ flex: 1 }}>
                Plan Soon Valley Visit
              </Link>
            </div>
          </div>
        </div>
      </section>

      {/* Sponsor / Monetization Ad Slot */}
      <div className="container" style={{ marginTop: 32 }}>
        <AdBanner slotKey="hero_banner" />
      </div>

      {/* Live 3D Digital Twin Section */}
      <section id="live-3d-twin" className="section-pad">
        <div className="container">
          <div className="section-header">
            <span className="eyebrow">Interactive Spatial Viewport</span>
            <h2 className="section-title">Inspect the Amb Temple 3D Digital Twin Live</h2>
            <p className="section-subtitle">
              Orbit around the 13.5m Shikhara, toggle 4K Texture / Sandstone Clay / Wireframe modes, or switch to the Research Results tab for 3D Gaussian Splatting &amp; ASPRS LAS layers.
            </p>
          </div>

          <ThreeDTwinViewport site={ambSite} />
        </div>
      </section>

      {/* Soon Valley Heritage Atlas (Live + Upcoming Sites) */}
      <section className="section-pad" style={{ paddingTop: 20 }}>
        <div className="container">
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 18, marginBottom: 36 }}>
            <div>
              <span className="eyebrow">Multi-Site Expansion Roadmap</span>
              <h2 className="section-title" style={{ marginBottom: 6 }}>Soon Valley &amp; Salt Range Heritage Atlas</h2>
              <p className="section-subtitle">
                Amb Temple is live today—and more Soon Valley archaeological sites are actively joining the Virsa 3D digital archive.
              </p>
            </div>
            <Link to="/sites" className="btn btn-secondary">
              <span>View Full Site Directory</span>
              <ArrowRight size={16} />
            </Link>
          </div>

          <div className="grid-3">
            {sites.map((site) => (
              <article key={site.id} className="glass-card" style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
                <div style={{ position: 'relative', height: 210 }}>
                  <img
                    src={site.heroImage}
                    alt={site.name}
                    style={{ width: '100%', height: '100%', objectFit: 'cover' }}
                  />
                  <div style={{ position: 'absolute', top: 14, left: 14 }}>
                    <span className={`status-badge status-${site.status}`}>
                      {site.status === 'live' ? 'Live 3D Model' : site.status === 'in_progress' ? 'Phase 2 In Progress' : 'Coming Soon'}
                    </span>
                  </div>
                </div>

                <div style={{ padding: 22, display: 'flex', flexDirection: 'column', flex: 1 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--sandstone)', fontSize: '0.78rem', marginBottom: 6 }}>
                    <MapPin size={13} />
                    <span>{site.region}</span>
                  </div>
                  <h3 className="display-font" style={{ margin: '0 0 8px', fontSize: '1.2rem' }}>
                    {site.name}
                  </h3>
                  <p style={{ color: 'var(--text-secondary)', fontSize: '0.89rem', margin: '0 0 18px', flex: 1 }}>
                    {site.summary}
                  </p>

                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                    <Link to={`/sites/${site.slug}`} className="btn btn-primary btn-sm">
                      {site.status === 'live' ? 'Launch 3D & Data' : 'Explore Roadmap'}
                    </Link>
                    <button
                      type="button"
                      className="btn btn-secondary btn-sm"
                      onClick={() => handleVote(site.slug)}
                      title="Vote to prioritize this heritage site"
                    >
                      <ThumbsUp size={13} />
                      <span>{site.voteCount}</span>
                    </button>
                  </div>
                </div>
              </article>
            ))}
          </div>
        </div>
      </section>

      {/* How We Built This 3D Model Preview */}
      <section className="section-pad" style={{ background: 'rgba(13, 19, 30, 0.45)', borderTop: '1px solid var(--border-subtle)', borderBottom: '1px solid var(--border-subtle)' }}>
        <div className="container">
          <div className="section-header">
            <span className="eyebrow">SV-H3D Scientific Workflow</span>
            <h2 className="section-title">How We Built This 3D Model: 5-Stage Pipeline</h2>
            <p className="section-subtitle">
              From cross-view drone flights at 822.5 m altitude to Meta SAM 2.1 semantic decomposition and WebGL deployment—every stage engineered for heritage precision.
            </p>
          </div>

          <div className="glass-card" style={{ overflow: 'hidden', marginBottom: 30 }}>
            <img
              src="/images/pipeline-stages.svg"
              alt="Virsa 3D 5-Stage Photogrammetry and AI Pipeline"
              style={{ width: '100%', display: 'block', maxHeight: 420, objectFit: 'cover' }}
            />
          </div>

          <div className="grid-3">
            {stages.slice(0, 3).map((st) => (
              <div key={st.id} className="glass-card" style={{ padding: 22 }}>
                <span className="mono" style={{ color: 'var(--cyan)', fontSize: '0.78rem', fontWeight: 700 }}>
                  {st.keyMetric}
                </span>
                <h3 className="display-font" style={{ margin: '8px 0 8px', fontSize: '1.1rem' }}>
                  {st.title}
                </h3>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', margin: 0 }}>
                  {st.description}
                </p>
              </div>
            ))}
          </div>

          <div style={{ marginTop: 26, textAlign: 'center' }}>
            <Link to="/pipeline" className="btn btn-primary">
              <span>Inspect All 5 Model Stages &amp; Benchmarks</span>
              <ArrowRight size={16} />
            </Link>
          </div>
        </div>
      </section>

      {/* Value Pillars: Tourism, Education, Monetization */}
      <section className="section-pad">
        <div className="container">
          <div className="section-header">
            <span className="eyebrow">Built for Value &amp; Sustainability</span>
            <h2 className="section-title">Tourism, Schools &amp; Sustainable Revenue in One Platform</h2>
          </div>

          <div className="grid-3">
            <div className="glass-card" style={{ padding: 26 }}>
              <Compass size={26} color="#f2ce8a" style={{ marginBottom: 14 }} />
              <h3 className="display-font" style={{ margin: '0 0 10px' }}>Tourism &amp; Local Guides</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
                Convert Facebook &amp; Instagram viewers into real Soon Valley visitors with verified GPS coordinates, seasonal travel advisories, and local eco-tourism partner banners.
              </p>
            </div>

            <div className="glass-card" style={{ padding: 26 }}>
              <GraduationCap size={26} color="#38bdf8" style={{ marginBottom: 14 }} />
              <h3 className="display-font" style={{ margin: '0 0 10px' }}>Schools &amp; Universities</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
                Virtual heritage field trips for Grade 8–12 History and BS Architecture/GIS classes—complete with interactive quizzes, 3D inspection tasks, and campus seat licenses.
              </p>
            </div>

            <div className="glass-card" style={{ padding: 26 }}>
              <ShieldCheck size={26} color="#2dd4bf" style={{ marginBottom: 14 }} />
              <h3 className="display-font" style={{ margin: '0 0 10px' }}>SSD-Hardened &amp; Monetizable</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.92rem' }}>
                Layered Express + SQLite architecture with Helmet CSP, Zod strict schemas, Scrypt auth, ad-supported free tier, Scholar Pro subscriptions, and one-click future site expansion.
              </p>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
