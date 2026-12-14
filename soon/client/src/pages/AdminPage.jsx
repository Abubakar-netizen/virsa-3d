import { useEffect, useState } from 'react';
import { PlusCircle, ShieldCheck, BarChart2, Users } from 'lucide-react';
import { apiRequest } from '../api/client.js';
import { useAuth } from '../context/AuthContext.jsx';

export default function AdminPage() {
  const { user, setAuthModalOpen } = useAuth();
  const [overview, setOverview] = useState(null);
  const [error, setError] = useState('');

  // New site form
  const [slug, setSlug] = useState('');
  const [name, setName] = useState('');
  const [tagline, setTagline] = useState('');
  const [region, setRegion] = useState('Soon Valley, Khushab, Punjab');
  const [era, setEra] = useState('');
  const [status, setStatus] = useState('live');
  const [coordinates, setCoordinates] = useState('');
  const [modelEmbedUrl, setModelEmbedUrl] = useState('');
  const [modelFastGlbUrl, setModelFastGlbUrl] = useState('');
  const [summary, setSummary] = useState('');
  const [historicalNarrative, setHistoricalNarrative] = useState('');
  const [createMsg, setCreateMsg] = useState('');

  useEffect(() => {
    if (user?.role !== 'admin') return;
    apiRequest('/admin/overview')
      .then((res) => setOverview(res))
      .catch((err) => setError(err.message));
  }, [user]);

  if (!user || user.role !== 'admin') {
    return (
      <div className="container section-pad">
        <div className="glass-card" style={{ padding: 34, maxWidth: 560, margin: '0 auto', textAlign: 'center' }}>
          <ShieldCheck size={34} color="#f2ce8a" style={{ marginBottom: 12 }} />
          <h1 className="display-font" style={{ marginTop: 0 }}>Admin Heritage Studio</h1>
          <p style={{ color: 'var(--text-secondary)' }}>
            Protected by Role-Based Access Control (RBAC). Sign in with an Admin account to add new 3D sites, view school inquiries, and track monetization stats.
          </p>
          <button type="button" className="btn btn-primary" onClick={() => setAuthModalOpen(true)}>
            Sign In as Admin
          </button>
        </div>
      </div>
    );
  }

  async function handleCreateSite(e) {
    e.preventDefault();
    setCreateMsg('');
    setError('');
    try {
      const res = await apiRequest('/sites', {
        method: 'POST',
        body: JSON.stringify({
          slug,
          name,
          tagline,
          region,
          era,
          status,
          coordinates,
          modelEmbedUrl: modelEmbedUrl || null,
          modelFastGlbUrl: modelFastGlbUrl || null,
          summary,
          historicalNarrative,
        }),
      });
      setCreateMsg(`Published "${res.site.name}" successfully! Visit /sites/${res.site.slug}`);
      setSlug('');
      setName('');
      setTagline('');
      setEra('');
      setCoordinates('');
      setModelEmbedUrl('');
      setModelFastGlbUrl('');
      setSummary('');
      setHistoricalNarrative('');
    } catch (err) {
      setError(err.message);
    }
  }

  return (
    <div className="container section-pad">
      <div className="section-header">
        <span className="eyebrow">
          <ShieldCheck size={13} />
          Admin Heritage Studio
        </span>
        <h1 className="section-title">Manage Sites, Inquiries &amp; Monetization</h1>
        <p className="section-subtitle">
          Launch future GitHub Pages 3D models into your portal in seconds—validated with strict Zod &amp; HTTPS security rules.
        </p>
      </div>

      {overview && (
        <div className="hero-telemetry-grid" style={{ marginBottom: 34 }}>
          <div className="telemetry-pill">
            <strong>{overview.stats.totalSites}</strong>
            <span>Heritage Sites</span>
          </div>
          <div className="telemetry-pill">
            <strong>{overview.stats.totalViews}</strong>
            <span>Total Site Views</span>
          </div>
          <div className="telemetry-pill">
            <strong>{overview.stats.paidMembers} / {overview.stats.totalUsers}</strong>
            <span>Paid / Total Users</span>
          </div>
          <div className="telemetry-pill">
            <strong>{overview.stats.inquiries.length}</strong>
            <span>School Inquiries</span>
          </div>
        </div>
      )}

      <div className="grid-2">
        {/* Add Future 3D Site Form */}
        <div className="glass-card" style={{ padding: 26 }}>
          <h2 className="display-font" style={{ marginTop: 0 }}>
            <PlusCircle size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
            Add New 3D Heritage Site
          </h2>
          <form onSubmit={handleCreateSite}>
            <div className="form-grid-2">
              <div className="form-field">
                <label htmlFor="site-name">Monument Name</label>
                <input id="site-name" className="input" required value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Katas Raj Temple Complex" />
              </div>
              <div className="form-field">
                <label htmlFor="site-slug">URL Slug (lowercase-hyphen)</label>
                <input id="site-slug" className="input" required value={slug} onChange={(e) => setSlug(e.target.value)} placeholder="katas-raj-temple" />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="site-tagline">Tagline</label>
              <input id="site-tagline" className="input" required value={tagline} onChange={(e) => setTagline(e.target.value)} placeholder="Salt Range Sacred Pond · 4K 3D Digital Twin" />
            </div>

            <div className="form-grid-3">
              <div className="form-field">
                <label htmlFor="site-era">Historical Era</label>
                <input id="site-era" className="input" required value={era} onChange={(e) => setEra(e.target.value)} placeholder="7th Century CE" />
              </div>
              <div className="form-field">
                <label htmlFor="site-coords">GPS Coordinates</label>
                <input id="site-coords" className="input" required value={coordinates} onChange={(e) => setCoordinates(e.target.value)} placeholder="32.7235° N, 72.9502° E" />
              </div>
              <div className="form-field">
                <label htmlFor="site-status">Status</label>
                <select id="site-status" className="input" value={status} onChange={(e) => setStatus(e.target.value)}>
                  <option value="live">Live 3D Model</option>
                  <option value="in_progress">In Progress</option>
                  <option value="coming_soon">Coming Soon</option>
                </select>
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="site-region">Region</label>
              <input id="site-region" className="input" required value={region} onChange={(e) => setRegion(e.target.value)} />
            </div>

            <div className="form-field">
              <label htmlFor="site-embed">GitHub Pages 3D Model HTTPS URL (Optional)</label>
              <input id="site-embed" className="input" type="url" value={modelEmbedUrl} onChange={(e) => setModelEmbedUrl(e.target.value)} placeholder="https://abubakar-netizen.github.io/next-site-3d/" />
            </div>

            <div className="form-field">
              <label htmlFor="site-fast-glb">Fast Web Twin .glb URL (Recommended &lt;15 MB for instant loading)</label>
              <input id="site-fast-glb" className="input" type="url" value={modelFastGlbUrl} onChange={(e) => setModelFastGlbUrl(e.target.value)} placeholder="https://abubakar-netizen.github.io/next-site-3d/static/web_twin.glb" />
            </div>

            <div className="form-field">
              <label htmlFor="site-summary">Short Summary</label>
              <textarea id="site-summary" className="input" rows={2} required value={summary} onChange={(e) => setSummary(e.target.value)} />
            </div>

            <div className="form-field">
              <label htmlFor="site-narrative">Historical Narrative</label>
              <textarea id="site-narrative" className="input" rows={3} required value={historicalNarrative} onChange={(e) => setHistoricalNarrative(e.target.value)} />
            </div>

            {error && <p style={{ color: '#fca5a5', fontSize: '0.86rem' }}>{error}</p>}
            {createMsg && <p style={{ color: 'var(--emerald)', fontSize: '0.86rem' }}>{createMsg}</p>}

            <button type="submit" className="btn btn-primary">Publish Site to Portal</button>
          </form>
        </div>

        {/* School Leads + Ad Slot Metrics */}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 24 }}>
          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>
              <BarChart2 size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
              Ad &amp; Sponsor Slot Performance
            </h2>
            <div className="table-scroll">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Slot</th>
                    <th>Sponsor</th>
                    <th>Impressions</th>
                    <th>Clicks</th>
                  </tr>
                </thead>
                <tbody>
                  {(overview?.ads || []).map((ad) => (
                    <tr key={ad.id}>
                      <td className="mono">{ad.slotKey}</td>
                      <td>{ad.sponsorName}</td>
                      <td className="mono">{ad.impressions}</td>
                      <td className="mono" style={{ color: 'var(--emerald)' }}>{ad.clicks}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>
              <Users size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
              Recent School &amp; University Leads
            </h2>
            {(!overview?.stats?.inquiries || overview.stats.inquiries.length === 0) ? (
              <p style={{ color: 'var(--text-secondary)' }}>No school inquiries yet.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Institution</th>
                      <th>Students</th>
                      <th>Email</th>
                    </tr>
                  </thead>
                  <tbody>
                    {overview.stats.inquiries.map((inq) => (
                      <tr key={inq.id}>
                        <td>{inq.institutionName}</td>
                        <td className="mono">{inq.studentCount}</td>
                        <td className="mono">{inq.email}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
