import { Link } from 'react-router-dom';
import { Compass, Sparkles } from 'lucide-react';

export default function Footer() {
  return (
    <footer className="footer">
      <div className="container" style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 28 }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10, marginBottom: 10 }}>
            <Compass size={20} color="#f2ce8a" />
            <strong className="display-font" style={{ color: 'var(--text-primary)', fontSize: '1.05rem' }}>
              VIRSA 3D — Preserving Heritage
            </strong>
          </div>
          <p style={{ margin: 0, lineHeight: 1.65 }}>
            Digital preservation, structural AI inspection, and 3D monument reconstruction for Soon Valley &amp; the Salt Range, Punjab, Pakistan (SV-H3D · FAST-NUCES, supervised by Mr. Umar Iqbal).
          </p>
        </div>

        <div>
          <strong style={{ color: 'var(--sandstone-light)', display: 'block', marginBottom: 10 }}>3D Platform</strong>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <Link to="/virsa-model">Virsa 3D Temple Viewer</Link>
            <Link to="/generate">3D Dataset Generator Studio</Link>
            <Link to="/sites">Soon Valley Heritage Atlas</Link>
            <Link to="/pipeline">5-Stage Model Pipeline</Link>
          </div>
        </div>

        <div>
          <strong style={{ color: 'var(--sandstone-light)', display: 'block', marginBottom: 10 }}>Research &amp; Programs</strong>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <Link to="/education-tourism">Schools &amp; Heritage Tourism</Link>
            <Link to="/membership">Researcher &amp; Campus Access</Link>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6, color: 'var(--cyan)', marginTop: 6, fontSize: '0.82rem' }}>
              <Sparkles size={14} />
              <span>AI Assistant Lilli · Damage AI · 3D Metrology</span>
            </div>
          </div>
        </div>
      </div>
    </footer>
  );
}
