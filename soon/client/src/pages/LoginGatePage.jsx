import { useState } from 'react';
import { ShieldCheck, Sparkles, Compass, UploadCloud, Clock3, KeyRound } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function LoginGatePage() {
  const { login, register } = useAuth();
  const [mode, setMode] = useState('login');
  const [name, setName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError('');
    setSubmitting(true);
    try {
      if (mode === 'login') {
        await login(email, password);
      } else {
        await register(name, email, password);
      }
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div
      style={{
        minHeight: '100vh',
        position: 'relative',
        display: 'grid',
        placeItems: 'center',
        padding: '32px 20px',
        backgroundImage:
          'linear-gradient(125deg, rgba(6, 9, 14, 0.90) 15%, rgba(9, 14, 24, 0.72) 55%, rgba(6, 9, 14, 0.94) 100%), url(/images/hero-soon-valley.jpg)',
        backgroundSize: 'cover',
        backgroundPosition: 'center',
        backgroundAttachment: 'fixed',
      }}
    >
      <div
        className="container"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(min(290px, 100%), 1fr))',
          gap: 32,
          alignItems: 'center',
          maxWidth: 1120,
        }}
      >
        {/* Left Branding & Platform Motto */}
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 16, marginBottom: 22 }}>
            <div
              style={{
                width: 60,
                height: 60,
                borderRadius: 16,
                display: 'grid',
                placeItems: 'center',
                background: 'linear-gradient(135deg, var(--sandstone), #9d6b24)',
                color: '#090b10',
                fontWeight: 900,
                fontFamily: 'var(--font-display)',
                fontSize: '1.35rem',
                boxShadow: '0 10px 30px rgba(212, 163, 89, 0.35)',
              }}
            >
              V3D
            </div>
            <div>
              <div className="display-font" style={{ fontSize: '1.9rem', fontWeight: 700, lineHeight: 1.1 }}>
                VIRSA 3D
              </div>
              <div
                className="mono"
                style={{ fontSize: '0.78rem', letterSpacing: '0.16em', color: 'var(--sandstone-light)', textTransform: 'uppercase' }}
              >
                Preserving Heritage
              </div>
            </div>
          </div>

          <span className="eyebrow" style={{ marginBottom: 18 }}>
            <ShieldCheck size={14} />
            Authenticated Digital Heritage Studio
          </span>

          <h1
            className="display-font"
            style={{
              fontSize: 'clamp(2rem, 4vw, 3.1rem)',
              lineHeight: 1.12,
              margin: '0 0 16px',
            }}
          >
            From Ancient Soon Valley Temples to Custom 3D Twins
          </h1>

          <p style={{ color: 'var(--text-secondary)', fontSize: '1.02rem', margin: '0 0 26px', maxWidth: 540 }}>
            Sign in to enter the Virsa 3D Workspace. Explore the flagship Amb Hindu Shahi Temple digital twin with red YOLOE AI damage inspection &amp; 3D metrology, or upload your own multi-view dataset to reconstruct a new 3D model.
          </p>

          <div style={{ display: 'grid', gap: 12, maxWidth: 500 }}>
            <div className="glass-card" style={{ padding: '12px 16px', display: 'flex', alignItems: 'center', gap: 12 }}>
              <Compass size={19} color="var(--sandstone-light)" />
              <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                <strong style={{ color: 'var(--text-primary)' }}>Virsa 3D Temple Viewer:</strong> Real Mesh, Damage AI &amp; Length Metrology
              </span>
            </div>
            <div className="glass-card" style={{ padding: '12px 16px', display: 'flex', alignItems: 'center', gap: 12 }}>
              <UploadCloud size={19} color="var(--cyan)" />
              <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                <strong style={{ color: 'var(--text-primary)' }}>3D Dataset Generator:</strong> Run our 5-stage pipeline on your own photos
              </span>
            </div>
            <div className="glass-card" style={{ padding: '12px 16px', display: 'flex', alignItems: 'center', gap: 12 }}>
              <Clock3 size={19} color="var(--emerald)" />
              <span style={{ fontSize: '0.9rem', color: 'var(--text-secondary)' }}>
                <strong style={{ color: 'var(--text-primary)' }}>3-Day Persistent Access:</strong> Accounts stored in SQLite; return anytime in 3 days or re-login with your credentials
              </span>
            </div>
          </div>
        </div>

        {/* Right Authentication Gate Card */}
        <div className="glass-card" style={{ padding: '32px 28px', borderColor: 'var(--border-bright)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 18 }}>
            <div>
              <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--sandstone-light)', letterSpacing: '0.12em' }}>
                MEMBER GATEWAY
              </span>
              <h2 className="display-font" style={{ margin: '4px 0 0', fontSize: '1.55rem' }}>
                {mode === 'login' ? 'Sign In to Continue' : 'Create Researcher Account'}
              </h2>
            </div>
            <KeyRound size={24} color="var(--sandstone-light)" />
          </div>

          <div
            style={{
              display: 'grid',
              gridTemplateColumns: '1fr 1fr',
              gap: 8,
              padding: 4,
              borderRadius: 12,
              background: 'rgba(255,255,255,0.04)',
              border: '1px solid rgba(255,255,255,0.08)',
              marginBottom: 20,
            }}
          >
            <button
              type="button"
              onClick={() => {
                setMode('login');
                setError('');
              }}
              className={`btn btn-sm ${mode === 'login' ? 'btn-primary' : 'btn-secondary'}`}
              style={{ width: '100%' }}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('register');
                setError('');
              }}
              className={`btn btn-sm ${mode === 'register' ? 'btn-primary' : 'btn-secondary'}`}
              style={{ width: '100%' }}
            >
              Register Account
            </button>
          </div>

          <form onSubmit={handleSubmit}>
            {mode === 'register' && (
              <div className="form-field">
                <label htmlFor="gate-name">Full Name</label>
                <input
                  id="gate-name"
                  className="input"
                  type="text"
                  required
                  minLength={2}
                  value={name}
                  onChange={(e) => setName(e.target.value)}
                  placeholder="Dr. Ayesha Khan / Researcher"
                />
              </div>
            )}

            <div className="form-field">
              <label htmlFor="gate-email">Email Address</label>
              <input
                id="gate-email"
                className="input"
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="you@virsa3d.pk"
              />
            </div>

            <div className="form-field">
              <label htmlFor="gate-password">Password</label>
              <input
                id="gate-password"
                className="input"
                type="password"
                required
                minLength={mode === 'register' ? 8 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === 'register' ? 'Minimum 8 characters' : 'Enter your password'}
              />
            </div>

            {error && (
              <div
                style={{
                  background: 'rgba(239, 68, 68, 0.14)',
                  border: '1px solid rgba(239, 68, 68, 0.45)',
                  color: '#fca5a5',
                  padding: '10px 12px',
                  borderRadius: 10,
                  fontSize: '0.85rem',
                  marginBottom: 14,
                }}
              >
                {error}
              </div>
            )}

            <button type="submit" className="btn btn-primary" style={{ width: '100%', padding: '13px 18px' }} disabled={submitting}>
              <Sparkles size={16} />
              <span>
                {submitting
                  ? 'Authenticating...'
                  : mode === 'login'
                    ? 'Enter Virsa 3D Platform'
                    : 'Register & Enter Platform'}
              </span>
            </button>
          </form>

          <div
            style={{
              marginTop: 18,
              padding: '12px 14px',
              borderRadius: 10,
              background: 'rgba(212, 163, 89, 0.08)',
              border: '1px solid rgba(212, 163, 89, 0.22)',
              fontSize: '0.82rem',
              color: 'var(--text-secondary)',
            }}
          >
            <strong style={{ color: 'var(--sandstone-light)' }}>Session Policy:</strong> Once logged in, your browser holds an encrypted <strong>3-day (72h)</strong> session. When you return 3 days later, sign in again with your saved credentials.
          </div>
        </div>
      </div>
    </div>
  );
}
