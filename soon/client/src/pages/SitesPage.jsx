import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { MapPin, ThumbsUp, Eye, ArrowRight } from 'lucide-react';
import { apiRequest } from '../api/client.js';
import AdBanner from '../components/AdBanner.jsx';

export default function SitesPage() {
  const [sites, setSites] = useState([]);
  const [filter, setFilter] = useState('all');
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    setLoading(true);
    const query = filter === 'all' ? '' : `?status=${filter}`;
    apiRequest(`/sites${query}`)
      .then((res) => setSites(res.sites || []))
      .catch(() => {})
      .finally(() => setLoading(false));
  }, [filter]);

  async function handleVote(slug) {
    try {
      const updated = await apiRequest(`/sites/${slug}/vote`, { method: 'POST' });
      setSites((prev) => prev.map((s) => (s.slug === slug ? { ...s, voteCount: updated.voteCount } : s)));
    } catch {
      // ignore rate limit
    }
  }

  return (
    <div className="container section-pad">
      <div className="section-header">
        <span className="eyebrow">Soon Valley &amp; Salt Range Digital Archive</span>
        <h1 className="section-title">3D Heritage Sites &amp; Upcoming Expeditions</h1>
        <p className="section-subtitle">
          Every monument has its own dedicated 3D viewport, historical &amp; geodetic data card, and curated photography gallery. Vote on upcoming sites to shape our next UAV expedition.
        </p>
      </div>

      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 28 }}>
        {[
          { key: 'all', label: 'All Heritage Sites' },
          { key: 'live', label: 'Live 3D Twins' },
          { key: 'in_progress', label: 'Phase 2 In Progress' },
          { key: 'coming_soon', label: 'Coming Soon' },
        ].map((item) => (
          <button
            key={item.key}
            type="button"
            className={`btn btn-sm ${filter === item.key ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setFilter(item.key)}
          >
            {item.label}
          </button>
        ))}
      </div>

      {loading ? (
        <p style={{ color: 'var(--text-secondary)' }}>Loading Soon Valley heritage archive...</p>
      ) : (
        <div className="grid-3">
          {sites.map((site) => (
            <article key={site.id} className="glass-card" style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
              <div style={{ position: 'relative', height: 220 }}>
                <img src={site.heroImage} alt={site.name} style={{ width: '100%', height: '100%', objectFit: 'cover' }} />
                <div style={{ position: 'absolute', top: 14, left: 14 }}>
                  <span className={`status-badge status-${site.status}`}>
                    {site.status === 'live' ? 'Live 3D Model' : site.status === 'in_progress' ? 'In Progress' : 'Coming Soon'}
                  </span>
                </div>
              </div>

              <div style={{ padding: 22, display: 'flex', flexDirection: 'column', flex: 1 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--sandstone)', fontSize: '0.78rem', marginBottom: 6 }}>
                  <MapPin size={13} />
                  <span>{site.region}</span>
                </div>
                <h2 className="display-font" style={{ margin: '0 0 6px', fontSize: '1.22rem' }}>
                  {site.name}
                </h2>
                <p className="mono" style={{ fontSize: '0.75rem', color: 'var(--text-muted)', margin: '0 0 12px' }}>
                  {site.era} · {site.coordinates}
                </p>
                <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem', margin: '0 0 18px', flex: 1 }}>
                  {site.summary}
                </p>

                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 10 }}>
                  <Link to={`/sites/${site.slug}`} className="btn btn-primary btn-sm">
                    <span>{site.status === 'live' ? 'Open 3D & Data' : 'View Site Plan'}</span>
                    <ArrowRight size={14} />
                  </Link>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                    <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--text-muted)', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <Eye size={13} /> {site.viewCount}
                    </span>
                    <button type="button" className="btn btn-secondary btn-sm" onClick={() => handleVote(site.slug)}>
                      <ThumbsUp size={13} />
                      <span>{site.voteCount}</span>
                    </button>
                  </div>
                </div>
              </div>
            </article>
          ))}
        </div>
      )}
    </div>
  );
}
