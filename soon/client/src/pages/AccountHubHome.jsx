import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowRight,
  Box,
  Clock3,
  Compass,
  Cpu,
  Layers,
  LogOut,
  Mail,
  Shield,
  Sparkles,
  UploadCloud,
  UserCheck,
} from 'lucide-react';
import { apiRequest } from '../api/client';
import { useAuth } from '../context/AuthContext';

export default function AccountHubHome() {
  const { user, logout } = useAuth();
  const [jobsCount, setJobsCount] = useState(0);
  const [sites, setSites] = useState([]);

  useEffect(() => {
    apiRequest('/generator/jobs')
      .then((res) => setJobsCount((res.jobs || []).length))
      .catch(() => {});
    apiRequest('/sites')
      .then((res) => setSites(res.sites || []))
      .catch(() => {});
  }, []);

  const expiryText = user?.sessionExpiresAt
    ? new Date(user.sessionExpiresAt).toLocaleString()
    : 'Active 3-Day Window';

  return (
    <div>
      {/* Hero Backdrop with Virsa 3D Picture, Logo, Motto, Account Card & Dual Core Options */}
      <section
        style={{
          position: 'relative',
          padding: '54px 0 68px',
          backgroundImage:
            'linear-gradient(135deg, rgba(7, 10, 15, 0.90) 10%, rgba(12, 18, 28, 0.72) 52%, rgba(7, 10, 15, 0.95) 100%), url(/images/amb-temple-detail.jpg)',
          backgroundSize: 'cover',
          backgroundPosition: 'center',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <div className="container">
          {/* Virsa 3D Header Strip: Logo + Motto + Signed-in Account Profile */}
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fit, minmax(min(280px, 100%), 1fr))',
              gap: 24,
              alignItems: 'stretch',
              marginBottom: 40,
            }}
          >
            {/* Brand & Motto Card */}
            <div className="glass-card" style={{ padding: '26px 28px', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginBottom: 16 }}>
                  <div
                    style={{
                      width: 56,
                      height: 56,
                      borderRadius: 15,
                      display: 'grid',
                      placeItems: 'center',
                      background: 'linear-gradient(135deg, var(--sandstone), #9e6b24)',
                      color: '#090b10',
                      fontWeight: 900,
                      fontFamily: 'var(--font-display)',
                      fontSize: '1.25rem',
                    }}
                  >
                    V3D
                  </div>
                  <div>
                    <div className="display-font" style={{ fontSize: '1.65rem', fontWeight: 700, letterSpacing: '0.04em' }}>
                      VIRSA 3D
                    </div>
                    <div className="mono" style={{ fontSize: '0.74rem', color: 'var(--sandstone-light)', letterSpacing: '0.16em', textTransform: 'uppercase' }}>
                      Preserving Heritage • Salt Range Digital Twin Lab
                    </div>
                  </div>
                </div>

                <h1 className="display-font" style={{ fontSize: 'clamp(1.7rem, 3vw, 2.35rem)', lineHeight: 1.18, margin: '0 0 10px' }}>
                  Explore Amb Temple or Build Your Own 3D Model
                </h1>
                <p style={{ color: 'var(--text-secondary)', margin: 0, fontSize: '0.96rem' }}>
                  Our motto: <strong style={{ color: 'var(--sandstone-light)' }}>&ldquo;Preserving Heritage through Photogrammetric Precision &amp; Structural AI.&rdquo;</strong> Choose whether to enter the advanced Virsa 3D Temple experience or generate a brand-new 3D twin from your dataset.
                </p>
              </div>
            </div>

            {/* Logged-in User Account Card */}
            <div className="glass-card" style={{ padding: '24px 26px', borderColor: 'var(--border-bright)', display: 'flex', flexDirection: 'column', justifyContent: 'space-between' }}>
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 14 }}>
                  <span className="eyebrow">
                    <UserCheck size={14} />
                    Account Overview
                  </span>
                  <button type="button" className="btn btn-secondary btn-sm" onClick={logout}>
                    <LogOut size={13} />
                    <span>Sign Out</span>
                  </button>
                </div>

                <h2 className="display-font" style={{ margin: '0 0 4px', fontSize: '1.35rem' }}>
                  {user?.name}
                </h2>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--text-secondary)', fontSize: '0.88rem', marginBottom: 16 }}>
                  <Mail size={14} color="var(--sandstone)" />
                  <span>{user?.email}</span>
                </div>

                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10 }}>
                  <div style={{ padding: '10px 12px', borderRadius: 10, background: 'rgba(255,255,255,0.04)' }}>
                    <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                      Role &amp; Tier
                    </div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', marginTop: 2, textTransform: 'capitalize' }}>
                      {user?.role} ({user?.subscriptionTier})
                    </div>
                  </div>
                  <div style={{ padding: '10px 12px', borderRadius: 10, background: 'rgba(255,255,255,0.04)' }}>
                    <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)', textTransform: 'uppercase' }}>
                      Custom 3D Models
                    </div>
                    <div style={{ fontWeight: 700, fontSize: '0.9rem', marginTop: 2 }}>
                      {jobsCount} Saved in Studio
                    </div>
                  </div>
                </div>
              </div>

              <div
                style={{
                  marginTop: 14,
                  paddingTop: 12,
                  borderTop: '1px solid rgba(255,255,255,0.08)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'space-between',
                  flexWrap: 'wrap',
                  gap: 8,
                  fontSize: '0.8rem',
                  color: 'var(--emerald)',
                }}
              >
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                  <Clock3 size={14} />
                  3-Day Auth Active until: <strong style={{ color: 'var(--text-primary)' }}>{expiryText}</strong>
                </span>
                <span className="mono" style={{ color: 'var(--text-muted)' }}>
                  Logins: {user?.loginCount || 1}
                </span>
              </div>
            </div>
          </div>

          {/* TWO CORE PLATFORM OPTIONS */}
          <div style={{ marginBottom: 14 }}>
            <span className="mono" style={{ fontSize: '0.76rem', letterSpacing: '0.14em', color: 'var(--sandstone-light)', textTransform: 'uppercase' }}>
              Select Your Workspace Mission
            </span>
          </div>

          <div className="grid-2" style={{ gap: 24 }}>
            {/* Option 1: Look for Virsa 3D Model */}
            <Link
              to="/virsa-model"
              className="glass-card"
              style={{
                padding: '30px 28px',
                borderColor: 'rgba(212, 163, 89, 0.45)',
                background: 'linear-gradient(145deg, rgba(16, 22, 34, 0.92), rgba(28, 22, 14, 0.86))',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                transition: 'transform 0.2s ease, border-color 0.2s ease',
              }}
            >
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
                  <span className="status-badge status-live">Option 01 • Flagship Twin</span>
                  <Compass size={26} color="var(--sandstone-light)" />
                </div>
                <h2 className="display-font" style={{ margin: '0 0 10px', fontSize: '1.65rem' }}>
                  Look for Virsa 3D Model
                </h2>
                <p style={{ color: 'var(--text-secondary)', margin: '0 0 20px', fontSize: '0.95rem' }}>
                  Launch the full interactive <strong>Amb Hindu Shahi Temple</strong> 3D viewer featuring 4 specialized inspection modes: Real 3D Model, Research Results, Crimson AI Damage Detection (clickable defect diagnostics), and Building Length Measurement.
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: 14, borderTop: '1px solid rgba(255,255,255,0.08)' }}>
                <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--sandstone-light)' }}>
                  4-Tab Viewer • YOLOE Damage AI • Metrology
                </span>
                <span className="btn btn-primary btn-sm">
                  <span>Open Virsa 3D Model</span>
                  <ArrowRight size={15} />
                </span>
              </div>
            </Link>

            {/* Option 2: Upload Dataset to Generate 3D Model */}
            <Link
              to="/generate"
              className="glass-card"
              style={{
                padding: '30px 28px',
                borderColor: 'rgba(56, 189, 248, 0.45)',
                background: 'linear-gradient(145deg, rgba(14, 22, 36, 0.92), rgba(10, 26, 38, 0.88))',
                display: 'flex',
                flexDirection: 'column',
                justifyContent: 'space-between',
                transition: 'transform 0.2s ease, border-color 0.2s ease',
              }}
            >
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 16 }}>
                  <span className="status-badge status-in_progress">Option 02 • Generic 3D Engine</span>
                  <UploadCloud size={26} color="var(--cyan)" />
                </div>
                <h2 className="display-font" style={{ margin: '0 0 10px', fontSize: '1.65rem' }}>
                  Upload Dataset to Generate 3D Model
                </h2>
                <p style={{ color: 'var(--text-secondary)', margin: '0 0 20px', fontSize: '0.95rem' }}>
                  Upload 4–24 multi-view images or a <code>.zip</code> dataset of any building, sculpture, or heritage artifact. Our standalone 5-stage pipeline reconstructs your vertex-colored <code>.glb</code> mesh, runs AI damage detection, and measures dimensions.
                </p>
              </div>
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', paddingTop: 14, borderTop: '1px solid rgba(255,255,255,0.08)' }}>
                <span className="mono" style={{ fontSize: '0.78rem', color: 'var(--cyan)' }}>
                  pycolmap SfM • YOLOE • Alpha Mesh • GLB Export
                </span>
                <span className="btn btn-primary btn-sm" style={{ background: 'linear-gradient(135deg, #38bdf8, #0284c7)', color: '#04121f' }}>
                  <span>Launch 3D Generator</span>
                  <ArrowRight size={15} />
                </span>
              </div>
            </Link>
          </div>
        </div>
      </section>

      {/* Quick Platform Directory Strip */}
      <section className="section-pad" style={{ paddingTop: 44, paddingBottom: 56 }}>
        <div className="container">
          <div className="grid-3">
            <Link to="/pipeline" className="glass-card" style={{ padding: 22 }}>
              <Cpu size={22} color="var(--sandstone-light)" style={{ marginBottom: 10 }} />
              <h3 className="display-font" style={{ margin: '0 0 6px', fontSize: '1.15rem' }}>5-Stage SV-H3D Pipeline</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', margin: 0 }}>
                Review COLMAP + LightGlue, YOLOE-11s-seg, occlusion pruning, Poisson reconstruction, and metrology benchmarks.
              </p>
            </Link>
            <Link to="/sites" className="glass-card" style={{ padding: 22 }}>
              <Layers size={22} color="var(--emerald)" style={{ marginBottom: 10 }} />
              <h3 className="display-font" style={{ margin: '0 0 6px', fontSize: '1.15rem' }}>
                Salt Range Heritage Atlas ({sites.length || 3})
              </h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', margin: 0 }}>
                Explore Amb Hindu Shahi Temple, Tulaja Fort, and Uchali Lake conservation roadmaps.
              </p>
            </Link>
            <Link to="/education-tourism" className="glass-card" style={{ padding: 22 }}>
              <Sparkles size={22} color="var(--cyan)" style={{ marginBottom: 10 }} />
              <h3 className="display-font" style={{ margin: '0 0 6px', fontSize: '1.15rem' }}>Ask Lilli &amp; Guides</h3>
              <p style={{ color: 'var(--text-secondary)', fontSize: '0.88rem', margin: 0 }}>
                Click the floating <strong>Ask Lilli</strong> assistant in the bottom-right anytime for interactive guidance on every Virsa 3D feature.
              </p>
            </Link>
          </div>
        </div>
      </section>
    </div>
  );
}
