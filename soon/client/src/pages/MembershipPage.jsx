import { useEffect, useState } from 'react';
import { Check, Crown, DollarSign, TrendingUp } from 'lucide-react';
import { apiRequest } from '../api/client.js';
import { useAuth } from '../context/AuthContext.jsx';

export default function MembershipPage() {
  const { user, setUser, setAuthModalOpen } = useAuth();
  const [plans, setPlans] = useState([]);
  const [statusMsg, setStatusMsg] = useState('');

  useEffect(() => {
    apiRequest('/monetization/plans')
      .then((res) => setPlans(res.plans || []))
      .catch(() => {});
  }, []);

  async function selectPlan(tier) {
    if (!user) {
      setAuthModalOpen(true);
      return;
    }
    setStatusMsg('');
    try {
      const res = await apiRequest('/monetization/subscribe', {
        method: 'POST',
        body: JSON.stringify({ tier }),
      });
      setUser(res.user);
      setStatusMsg(`Success! Your account is now active on ${tier.replace('_', ' ')} tier.`);
    } catch (err) {
      setStatusMsg(err.message);
    }
  }

  return (
    <div className="container section-pad">
      <div className="section-header">
        <span className="eyebrow">
          <Crown size={13} />
          Research &amp; Heritage Access Plans
        </span>
        <h1 className="section-title">Explorer, Scholar Pro &amp; Campus Plans</h1>
        <p className="section-subtitle">
          Choose the Virsa 3D workspace tier that fits your archaeology, education, or multi-view 3D reconstruction needs.
        </p>
      </div>

      {statusMsg && (
        <div
          style={{
            padding: '12px 18px',
            borderRadius: 10,
            background: 'rgba(45, 212, 191, 0.14)',
            border: '1px solid rgba(45, 212, 191, 0.4)',
            color: 'var(--emerald)',
            marginBottom: 24,
          }}
        >
          {statusMsg}
        </div>
      )}

      <div className="grid-3" style={{ marginBottom: 48 }}>
        {plans.map((plan) => {
          const isCurrent = user?.subscriptionTier === plan.id;
          return (
            <div
              key={plan.id}
              className="glass-card"
              style={{
                padding: 28,
                display: 'flex',
                flexDirection: 'column',
                borderColor: plan.id === 'scholar_pro' ? 'var(--border-bright)' : undefined,
              }}
            >
              <span className="status-badge status-coming_soon" style={{ alignSelf: 'flex-start', marginBottom: 12 }}>
                {plan.badge}
              </span>
              <h2 className="display-font" style={{ margin: '0 0 8px', fontSize: '1.35rem' }}>{plan.name}</h2>
              <div style={{ margin: '10px 0 18px' }}>
                <strong style={{ fontSize: '2rem', color: 'var(--sandstone-light)' }}>
                  {plan.pricePkr === 0 ? 'Free' : `PKR ${plan.pricePkr.toLocaleString()}`}
                </strong>
                {plan.pricePkr > 0 && (
                  <span style={{ color: 'var(--text-secondary)', fontSize: '0.88rem' }}>
                    {' '} / {plan.interval} (~${plan.priceUsd})
                  </span>
                )}
              </div>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 10, flex: 1, marginBottom: 22 }}>
                {plan.features.map((feat, i) => (
                  <div key={i} style={{ display: 'flex', alignItems: 'flex-start', gap: 8, fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                    <Check size={16} color="#2dd4bf" style={{ flexShrink: 0, marginTop: 3 }} />
                    <span>{feat}</span>
                  </div>
                ))}
              </div>

              <button
                type="button"
                className={`btn ${isCurrent ? 'btn-secondary' : 'btn-primary'}`}
                onClick={() => selectPlan(plan.id)}
                disabled={isCurrent}
              >
                {isCurrent ? 'Current Active Plan' : user ? `Activate ${plan.name}` : 'Sign In to Activate'}
              </button>
            </div>
          );
        })}
      </div>

      {/* Institutional & Conservation Benefits */}
      <div className="grid-2">
        <div className="glass-card" style={{ padding: 26 }}>
          <h3 className="display-font" style={{ marginTop: 0 }}>
            <DollarSign size={18} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Included Across Research Tiers
          </h3>
          <ul style={{ color: 'var(--text-secondary)', lineHeight: 1.75, paddingLeft: 18 }}>
            <li><strong>Interactive 3D Twins:</strong> Full orbit, 4K texture/clay/wireframe inspection, and live Amb Temple benchmarks.</li>
            <li><strong>YOLOE AI Damage Reports:</strong> Clickable 3D damage overlays with ICOMOS conservation treatment recommendations.</li>
            <li><strong>Custom 3D Generator Studio:</strong> Upload multi-view datasets up to 2 GB to reconstruct <code>.glb</code> meshes with metrology.</li>
          </ul>
        </div>

        <div className="glass-card" style={{ padding: 26 }}>
          <h3 className="display-font" style={{ marginTop: 0 }}>
            <TrendingUp size={18} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            Campus &amp; Archaeology Department Support
          </h3>
          <p style={{ color: 'var(--text-secondary)', lineHeight: 1.75, marginBottom: 0 }}>
            Universities, architectural conservation teams, and Soon Valley educators receive multi-seat portal accounts, calibrated measurement export, and guided field-trip curriculum packs.
          </p>
        </div>
      </div>
    </div>
  );
}
