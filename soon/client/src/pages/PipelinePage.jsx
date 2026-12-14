import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { CheckCircle2, Layers, Shield, Cpu, ArrowRight } from 'lucide-react';
import { apiRequest } from '../api/client.js';

export default function PipelinePage() {
  const [stages, setStages] = useState([]);
  const [selectedStage, setSelectedStage] = useState(1);

  useEffect(() => {
    apiRequest('/pipeline')
      .then((res) => setStages(res.stages || []))
      .catch(() => {});
  }, []);

  const current = stages.find((s) => s.stageNumber === selectedStage) || stages[0];

  return (
    <div className="container section-pad">
      <div className="section-header">
        <span className="eyebrow">
          <Layers size={13} />
          SV-H3D Scientific Methodology · FAST-NUCES
        </span>
        <h1 className="section-title">How We Built This 3D Model: 5-Stage Engineering Pipeline</h1>
        <p className="section-subtitle">
          A transparent visual breakdown of how the Virsa3D Team transformed raw drone imagery of the Amb Hindu Shahi Temple into a 2.92M-face 4K digital twin and AI-segmented conservation dataset.
        </p>
      </div>

      {/* Interactive Master Diagram */}
      <div className="glass-card" style={{ overflow: 'hidden', marginBottom: 34 }}>
        <img
          src="/images/pipeline-stages.svg"
          alt="5-Stage 3D Reconstruction Architecture"
          style={{ width: '100%', display: 'block', maxHeight: 460, objectFit: 'cover' }}
        />
      </div>

      {/* Interactive Stage Tabs */}
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 24 }}>
        {stages.map((st) => (
          <button
            key={st.stageNumber}
            type="button"
            className={`btn btn-sm ${selectedStage === st.stageNumber ? 'btn-primary' : 'btn-secondary'}`}
            onClick={() => setSelectedStage(st.stageNumber)}
          >
            Stage 0{st.stageNumber}
          </button>
        ))}
      </div>

      {/* Selected Stage Deep Dive */}
      {current && (
        <div className="glass-card" style={{ padding: 28, marginBottom: 44 }}>
          <div className="grid-2" style={{ alignItems: 'center' }}>
            <div>
              <span className="status-badge status-live" style={{ marginBottom: 12 }}>
                {current.keyMetric}
              </span>
              <h2 className="display-font" style={{ margin: '6px 0 8px', fontSize: '1.65rem' }}>
                {current.title}
              </h2>
              <p className="mono" style={{ color: 'var(--sandstone-light)', fontSize: '0.82rem', margin: '0 0 16px' }}>
                {current.subtitle} · {current.toolset}
              </p>
              <p style={{ color: 'var(--text-secondary)', lineHeight: 1.75, marginBottom: 18 }}>
                {current.description}
              </p>

              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                {current.technicalDetails.map((item, idx) => (
                  <div key={idx} style={{ display: 'flex', alignItems: 'flex-start', gap: 10 }}>
                    <CheckCircle2 size={17} color="#2dd4bf" style={{ flexShrink: 0, marginTop: 3 }} />
                    <span style={{ fontSize: '0.92rem' }}>{item}</span>
                  </div>
                ))}
              </div>
            </div>

            <div>
              <img
                src={current.visualImage}
                alt={current.title}
                style={{
                  width: '100%',
                  height: 340,
                  objectFit: 'cover',
                  borderRadius: 14,
                  border: '1px solid var(--border-bright)',
                }}
              />
            </div>
          </div>
        </div>
      )}

      {/* Visual Ablation Proof + SSD Architecture */}
      <div className="grid-2">
        <div className="glass-card" style={{ padding: 26 }}>
          <h3 className="display-font" style={{ marginTop: 0 }}>
            <Cpu size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
            Viewpoint Ablation Coverage Proof
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Why our 3-tier flight outperformed standard overhead drone surveys:
          </p>

          {[
            { label: 'Config A · Nadir-Only (42 Cameras)', pct: 78.45, color: '#f59e0b', note: '21.55% vertical voids' },
            { label: 'Config B · Nadir + Oblique (114 Cameras)', pct: 99.72, color: '#38bdf8', note: '0.28% voids' },
            { label: 'Config C · SV-H3D Full (146 Cameras)', pct: 99.98, color: '#2dd4bf', note: '0.02% voids · 2.10 mm/px' },
          ].map((bar) => (
            <div key={bar.label} style={{ marginBottom: 16 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: '0.84rem', marginBottom: 6 }}>
                <span>{bar.label}</span>
                <strong className="mono" style={{ color: bar.color }}>{bar.pct}%</strong>
              </div>
              <div style={{ height: 10, borderRadius: 999, background: 'rgba(255,255,255,0.08)', overflow: 'hidden' }}>
                <div style={{ width: `${bar.pct}%`, height: '100%', background: bar.color, borderRadius: 999 }} />
              </div>
              <span className="mono" style={{ fontSize: '0.73rem', color: 'var(--text-muted)' }}>{bar.note}</span>
            </div>
          ))}
        </div>

        <div className="glass-card" style={{ padding: 26 }}>
          <h3 className="display-font" style={{ marginTop: 0 }}>
            <Shield size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
            AI Conservation &amp; Generic 3D Studio
          </h3>
          <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
            Beyond the Amb Temple benchmark twin, Virsa 3D extends the 5-stage methodology to user-uploaded multi-view datasets and automated structural inspection:
          </p>
          <ul style={{ color: 'var(--text-secondary)', paddingLeft: 18, lineHeight: 1.75, fontSize: '0.9rem' }}>
            <li><strong>Epipolar Dense MVS:</strong> Calibrated SIFT bundle adjustment fused with DIS optical-flow epipolar triangulation across covisible views.</li>
            <li><strong>Screened Poisson &amp; Photo Projection:</strong> Watertight surface reconstruction trimmed of boundary floaters and colored directly from calibrated cameras.</li>
            <li><strong>YOLOE AI Damage Detection:</strong> Pixel-to-3D structural crack, spalling, salt efflorescence, and void highlighting in crimson red.</li>
            <li><strong>3D Metrology Tool:</strong> Interactive two-point raycast distance measurement calibrated in real-world meters.</li>
          </ul>
          <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap' }}>
            <Link to="/virsa-model" className="btn btn-primary btn-sm">
              <span>Inspect Amb Temple Twin</span>
              <ArrowRight size={14} />
            </Link>
            <Link to="/generate" className="btn btn-secondary btn-sm">
              <span>Open 3D Generator Studio</span>
            </Link>
          </div>
        </div>
      </div>
    </div>
  );
}
