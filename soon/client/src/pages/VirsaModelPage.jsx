import { useEffect, useRef, useState } from 'react';
import { Link } from 'react-router-dom';
import { ArrowLeft, ExternalLink, Globe, Maximize2, ShieldAlert, Ruler, Cpu } from 'lucide-react';

export default function VirsaModelPage() {
  const [sourceMode, setSourceMode] = useState('local'); // 'local' (/virsa-viewer/) | 'github'
  const iframeRef = useRef(null);

  // Verify bundled /virsa-viewer/ (with all 24 damage crop images) is reachable; fallback cleanly to GitHub Pages
  useEffect(() => {
    fetch('/virsa-viewer/api/damage/inspection.json', { method: 'HEAD' })
      .then((res) => {
        if (!res.ok) setSourceMode('github');
      })
      .catch(() => setSourceMode('github'));
  }, []);
  const iframeUrl =
    sourceMode === 'local'
      ? '/virsa-viewer/'
      : 'https://abubakar-netizen.github.io/virsa-3d/';

  function jumpToViewerTab(tabName) {
    if (sourceMode !== 'local') {
      setSourceMode('local');
      setTimeout(() => {
        try {
          iframeRef.current?.contentWindow?.switchActiveTab?.(tabName);
        } catch {
          // ignore cross-origin/load race
        }
      }, 650);
      return;
    }
    try {
      iframeRef.current?.contentWindow?.switchActiveTab?.(tabName);
    } catch {
      // fallback silently
    }
  }

  return (
    <div style={{ padding: '26px 0 60px' }}>
      <div className="container">
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'flex-end',
            flexWrap: 'wrap',
            gap: 16,
            marginBottom: 20,
          }}
        >
          <div>
            <Link to="/" className="btn btn-secondary btn-sm" style={{ marginBottom: 12 }}>
              <ArrowLeft size={14} />
              <span>Back to Account Hub</span>
            </Link>
            <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
              <span className="eyebrow">Amb Hindu Shahi Temple • Soon Valley</span>
              <span className="status-badge status-live">Advanced 4-Tab Viewer Active</span>
            </div>
            <h1 className="display-font" style={{ margin: '10px 0 4px', fontSize: 'clamp(1.6rem, 3vw, 2.3rem)' }}>
              Virsa 3D Temple Digital Twin
            </h1>
            <p style={{ color: 'var(--text-secondary)', margin: 0, maxWidth: 740, fontSize: '0.94rem' }}>
              Inspect the 15.0m stepped Shikhara in Real 3D, analyze research outputs, click crimson <strong>AI Damage Detection</strong> zones for structural diagnostics, or select points in <strong>Building Length Measurement</strong>.
            </p>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
            <button
              type="button"
              onClick={() => setSourceMode('local')}
              className={`btn btn-sm ${sourceMode === 'local' ? 'btn-primary' : 'btn-secondary'}`}
            >
              <Cpu size={14} />
              <span>Local Studio Viewer</span>
            </button>
            <button
              type="button"
              onClick={() => setSourceMode('github')}
              className={`btn btn-sm ${sourceMode === 'github' ? 'btn-primary' : 'btn-secondary'}`}
            >
              <Globe size={14} />
              <span>GitHub Pages Live</span>
            </button>
            <a
              href={iframeUrl}
              target="_blank"
              rel="noreferrer"
              className="btn btn-secondary btn-sm"
            >
              <Maximize2 size={14} />
              <span>Fullscreen</span>
              <ExternalLink size={12} />
            </a>
          </div>
        </div>

        {/* Highlight Banner for Damage & Metrology */}
        <div
          className="glass-card"
          style={{
            padding: '12px 18px',
            marginBottom: 16,
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            flexWrap: 'wrap',
            gap: 14,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap', fontSize: '0.86rem' }}>
            <button
              type="button"
              onClick={() => jumpToViewerTab('damage')}
              className="btn btn-sm btn-secondary"
              style={{ borderColor: 'rgba(239, 68, 68, 0.45)', color: '#fca5a5' }}
            >
              <ShieldAlert size={15} />
              <span>Open AI Damage Detection</span>
            </button>
            <button
              type="button"
              onClick={() => jumpToViewerTab('measure')}
              className="btn btn-sm btn-secondary"
              style={{ borderColor: 'rgba(56, 189, 248, 0.45)', color: 'var(--cyan)' }}
            >
              <Ruler size={15} />
              <span>Open 3D Measurement</span>
            </button>
          </div>
          <Link to="/generate" className="btn btn-secondary btn-sm">
            Want to upload your own photos? Open Generator
          </Link>
        </div>

        {/* Embedded Full 4-Tab Virsa 3D Engine */}
        <div className="glass-card" style={{ overflow: 'hidden', padding: 0, borderColor: 'var(--border-bright)' }}>
          <iframe
            ref={iframeRef}
            key={iframeUrl}
            src={iframeUrl}
            title="Virsa 3D Amb Hindu Shahi Temple Interactive Viewer"
            className="viewer-iframe-box"
            allow="fullscreen"
          />
        </div>
      </div>
    </div>
  );
}
