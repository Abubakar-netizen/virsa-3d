import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Sparkles, ExternalLink } from 'lucide-react';
import { apiRequest } from '../api/client.js';
import { useAuth } from '../context/AuthContext.jsx';

export default function AdBanner({ slotKey = 'hero_banner' }) {
  const { isAdFree } = useAuth();
  const [ad, setAd] = useState(null);

  useEffect(() => {
    if (isAdFree) return;
    let active = true;
    apiRequest('/monetization/ads')
      .then((res) => {
        if (!active) return;
        const found = res.ads.find((a) => a.slotKey === slotKey) || res.ads[0];
        if (found) {
          setAd(found);
          apiRequest('/monetization/ads/track', {
            method: 'POST',
            body: JSON.stringify({ slotKey: found.slotKey, eventType: 'impression' }),
          }).catch(() => {});
        }
      })
      .catch(() => {});
    return () => {
      active = false;
    };
  }, [slotKey, isAdFree]);

  if (isAdFree) {
    return (
      <div
        style={{
          padding: '10px 18px',
          borderRadius: 10,
          background: 'rgba(45, 212, 191, 0.08)',
          border: '1px solid rgba(45, 212, 191, 0.25)',
          fontSize: '0.84rem',
          color: 'var(--emerald)',
          display: 'flex',
          alignItems: 'center',
          gap: 8,
        }}
      >
        <Sparkles size={15} />
        <span>Ad-Free Heritage Pro Mode Active — Supporting Soon Valley Digital Preservation.</span>
      </div>
    );
  }

  if (!ad) return null;

  function trackClick() {
    apiRequest('/monetization/ads/track', {
      method: 'POST',
      body: JSON.stringify({ slotKey: ad.slotKey, eventType: 'click' }),
    }).catch(() => {});
  }

  return (
    <aside className="ad-slot" aria-label="Sponsored heritage partner">
      <div style={{ maxWidth: 760 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 4 }}>
          <span className="status-badge status-coming_soon">{ad.badgeText}</span>
          <strong style={{ color: 'var(--sandstone-light)', fontSize: '0.92rem' }}>{ad.sponsorName}</strong>
        </div>
        <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '0.9rem' }}>{ad.headline}</p>
      </div>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <Link to={ad.targetUrl} onClick={trackClick} className="btn btn-primary btn-sm">
          <span>{ad.ctaLabel}</span>
          <ExternalLink size={14} />
        </Link>
        <Link to="/membership" className="btn btn-secondary btn-sm">
          Remove Ads
        </Link>
      </div>
    </aside>
  );
}
