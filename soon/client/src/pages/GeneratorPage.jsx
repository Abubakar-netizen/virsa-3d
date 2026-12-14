import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  ArrowLeft,
  CheckCircle2,
  Cpu,
  Download,
  FileArchive,
  Loader2,
  Ruler,
  ShieldAlert,
  Sparkles,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { apiRequest } from '../api/client';
import GeneratedModelViewer from '../components/GeneratedModelViewer';

const PIPELINE_STEPS = [
  { key: 'sfm_sparse_dense', label: '1. Photo Calibration, SfM & Dense MVS' },
  { key: 'semantic_segmentation', label: '2. Meta SAM 2.1 / YOLOE Consensus' },
  { key: 'normal_occlusion_pruning', label: '3. Camera-Oriented Normals & SOR' },
  { key: 'mesh_export', label: '4. Screened Poisson + UV Photo Mesh' },
  { key: 'damage_metrology', label: '5. Z-Buffer Damage AI & Metrology' },
];

export default function GeneratorPage() {
  const [title, setTitle] = useState('');
  const [description, setDescription] = useState('');
  const [maxImages, setMaxImages] = useState(60);
  const [selectedFiles, setSelectedFiles] = useState([]);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState('');

  const [jobs, setJobs] = useState([]);
  const [activeJob, setActiveJob] = useState(null);
  const [selectedRegion, setSelectedRegion] = useState(null);

  async function fetchJobs(pickJobId = null) {
    try {
      const data = await apiRequest('/generator/jobs');
      const list = data.jobs || [];
      setJobs(list);
      const targetId = pickJobId || activeJob?.id || list[0]?.id;
      if (targetId) {
        const detail = await apiRequest(`/generator/jobs/${targetId}`);
        setActiveJob(detail.job);
      } else {
        setActiveJob(null);
      }
    } catch {
      // handled gracefully
    }
  }

  useEffect(() => {
    fetchJobs();
  }, []);

  // Poll active running job every 2s
  useEffect(() => {
    if (!activeJob || !['queued', 'running'].includes(activeJob.status)) return;
    const timer = setInterval(async () => {
      try {
        const detail = await apiRequest(`/generator/jobs/${activeJob.id}`);
        setActiveJob(detail.job);
        setJobs((prev) => prev.map((j) => (j.id === detail.job.id ? { ...j, ...detail.job } : j)));
      } catch {
        // ignore transient poll error
      }
    }, 2000);
    return () => clearInterval(timer);
  }, [activeJob?.id, activeJob?.status]);

  async function handleStartJob(e) {
    e.preventDefault();
    setError('');
    if (!selectedFiles.length) {
      setError('Please select at least 4 dataset images or a .zip archive.');
      return;
    }

    setSubmitting(true);
    try {
      const formData = new FormData();
      formData.append('title', title.trim() || 'Custom Heritage Scan');
      formData.append('description', description.trim());
      formData.append('maxImages', String(maxImages));
      for (const file of selectedFiles) {
        formData.append('files', file);
      }

      const res = await fetch('/api/generator/jobs', {
        method: 'POST',
        credentials: 'include',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data?.error || 'Upload failed.');
      }

      setTitle('');
      setDescription('');
      setSelectedFiles([]);
      await fetchJobs(data.job.id);
    } catch (err) {
      setError(err.message);
    } finally {
      setSubmitting(false);
    }
  }

  async function handleSelectJob(jobId) {
    setSelectedRegion(null);
    const detail = await apiRequest(`/generator/jobs/${jobId}`);
    setActiveJob(detail.job);
  }

  async function handleDeleteJob(jobId) {
    await apiRequest(`/generator/jobs/${jobId}`, { method: 'DELETE' });
    setSelectedRegion(null);
    const remaining = jobs.filter((j) => j.id !== jobId);
    setJobs(remaining);
    if (activeJob?.id === jobId) {
      if (remaining[0]) {
        handleSelectJob(remaining[0].id);
      } else {
        setActiveJob(null);
      }
    }
  }

  const activeStageIdx = PIPELINE_STEPS.findIndex((s) => s.key === activeJob?.currentStage);

  return (
    <div style={{ padding: '28px 0 70px' }}>
      <div className="container">
        <Link to="/" className="btn btn-secondary btn-sm" style={{ marginBottom: 14 }}>
          <ArrowLeft size={14} />
          <span>Back to Account Hub</span>
        </Link>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-end', flexWrap: 'wrap', gap: 16, marginBottom: 28 }}>
          <div>
            <span className="eyebrow">Standalone Generic 5-Stage 3D Studio</span>
            <h1 className="display-font" style={{ margin: '10px 0 6px', fontSize: 'clamp(1.7rem, 3.2vw, 2.5rem)' }}>
              Upload Dataset to Generate 3D Model
            </h1>
            <p style={{ color: 'var(--text-secondary)', margin: 0, maxWidth: 740 }}>
              Upload multi-view photos (4–40 overlapping views or a <code>.zip</code> dataset). Our separate photogrammetry &amp; AI pipeline builds an interactive 3D mesh (<code>.glb</code>), crimson damage overlay, and dimensional metrology without modifying any Amb Temple research script.
            </p>
          </div>
        </div>

        <div className="generator-layout">
          {/* Left Column: Upload Form + Job History */}
          <div style={{ display: 'grid', gap: 20 }}>
            <form className="glass-card" style={{ padding: 24 }} onSubmit={handleStartJob}>
              <h2 className="display-font" style={{ margin: '0 0 14px', fontSize: '1.28rem', display: 'flex', alignItems: 'center', gap: 8 }}>
                <UploadCloud size={20} color="var(--cyan)" />
                <span>New 3D Reconstruction</span>
              </h2>

              <div className="form-field">
                <label htmlFor="gen-title">Model / Monument Title</label>
                <input
                  id="gen-title"
                  className="input"
                  required
                  minLength={2}
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="e.g. Carved Stone Pillar Scan"
                />
              </div>

              <div className="form-field">
                <label htmlFor="gen-desc">Notes / Survey Location (Optional)</label>
                <input
                  id="gen-desc"
                  className="input"
                  value={description}
                  onChange={(e) => setDescription(e.target.value)}
                  placeholder="Multi-view smartphone capture"
                />
              </div>

              <div className="form-field">
                <label htmlFor="gen-quality">Dataset Sampling &amp; Fidelity Preset</label>
                <select
                  id="gen-quality"
                  className="input"
                  value={maxImages}
                  onChange={(e) => setMaxImages(Number(e.target.value))}
                >
                  <option value={24}>Standard Scan (up to 24 views • Fast)</option>
                  <option value={60}>High-Fidelity Heritage Scan (up to 60 views)</option>
                  <option value={120}>Full Archive Quality (up to 120 views • Best Detail)</option>
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="gen-files">Dataset Images (4–250 photos) or Large .ZIP (up to 2 GB)</label>
                <label
                  htmlFor="gen-files"
                  style={{
                    border: '1px dashed rgba(56, 189, 248, 0.45)',
                    borderRadius: 12,
                    padding: '18px 14px',
                    textAlign: 'center',
                    cursor: 'pointer',
                    background: 'rgba(56, 189, 248, 0.06)',
                  }}
                >
                  <FileArchive size={24} color="var(--cyan)" style={{ marginBottom: 6 }} />
                  <div style={{ fontSize: '0.88rem', fontWeight: 600 }}>
                    {selectedFiles.length
                      ? `${selectedFiles.length} file(s) selected`
                      : 'Click to pick .JPG / .PNG photos or large .ZIP dataset'}
                  </div>
                  <div style={{ fontSize: '0.75rem', color: 'var(--text-muted)', marginTop: 4 }}>
                    Supports 4 to 250 photos or a single .ZIP archive up to 2 GB
                  </div>
                </label>
                <input
                  id="gen-files"
                  type="file"
                  multiple
                  accept=".jpg,.jpeg,.png,.webp,.zip"
                  style={{ display: 'none' }}
                  onChange={(e) => setSelectedFiles(Array.from(e.target.files || []))}
                />
                <label
                  htmlFor="gen-folder"
                  className="btn btn-secondary btn-sm"
                  style={{ marginTop: 8, width: '100%', cursor: 'pointer' }}
                >
                  Or Select Entire Image Folder
                </label>
                <input
                  id="gen-folder"
                  type="file"
                  webkitdirectory=""
                  directory=""
                  multiple
                  style={{ display: 'none' }}
                  onChange={(e) => setSelectedFiles(Array.from(e.target.files || []))}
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
                    fontSize: '0.84rem',
                    marginBottom: 14,
                  }}
                >
                  {error}
                </div>
              )}

              <button
                type="submit"
                className="btn btn-primary"
                style={{ width: '100%' }}
                disabled={submitting}
              >
                <Sparkles size={16} />
                <span>{submitting ? 'Uploading Dataset...' : 'Launch 5-Stage 3D Pipeline'}</span>
              </button>
            </form>

            {/* Saved Reconstructions List */}
            <div className="glass-card" style={{ padding: 20 }}>
              <h3 className="display-font" style={{ margin: '0 0 12px', fontSize: '1.1rem' }}>
                Your Generated Models ({jobs.length})
              </h3>
              {jobs.length === 0 ? (
                <p style={{ color: 'var(--text-muted)', fontSize: '0.86rem', margin: 0 }}>
                  No custom scans yet. Upload 4+ multi-view photos above to create your first 3D twin.
                </p>
              ) : (
                <div style={{ display: 'grid', gap: 10 }}>
                  {jobs.map((job) => (
                    <div
                      key={job.id}
                      style={{
                        padding: '11px 12px',
                        borderRadius: 10,
                        border:
                          activeJob?.id === job.id
                            ? '1px solid var(--cyan)'
                            : '1px solid rgba(255,255,255,0.08)',
                        background:
                          activeJob?.id === job.id
                            ? 'rgba(56, 189, 248, 0.10)'
                            : 'rgba(255,255,255,0.03)',
                        display: 'flex',
                        justifyContent: 'space-between',
                        alignItems: 'center',
                        gap: 8,
                      }}
                    >
                      <button
                        type="button"
                        onClick={() => handleSelectJob(job.id)}
                        style={{
                          flex: 1,
                          textAlign: 'left',
                          background: 'none',
                          border: 'none',
                          color: 'inherit',
                          cursor: 'pointer',
                          padding: 0,
                        }}
                      >
                        <div style={{ fontWeight: 700, fontSize: '0.9rem' }}>{job.title}</div>
                        <div className="mono" style={{ fontSize: '0.72rem', color: 'var(--text-muted)', marginTop: 2 }}>
                          {job.status.toUpperCase()} • {job.progressPct}% • {job.imageCount} imgs
                        </div>
                      </button>
                      <button
                        type="button"
                        className="btn btn-secondary btn-sm"
                        title="Delete scan"
                        onClick={() => handleDeleteJob(job.id)}
                      >
                        <Trash2 size={13} />
                      </button>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Right Column: Live Progress + Interactive 3D Viewport */}
          <div className="glass-card" style={{ padding: 24, minHeight: 540 }}>
            {!activeJob ? (
              <div style={{ padding: '70px 20px', textAlign: 'center', color: 'var(--text-secondary)' }}>
                <Cpu size={42} color="var(--cyan)" style={{ marginBottom: 14 }} />
                <h2 className="display-font" style={{ margin: '0 0 8px' }}>Ready for Generic 3D Reconstruction</h2>
                <p style={{ maxWidth: 460, margin: '0 auto', fontSize: '0.94rem' }}>
                  Upload a multi-view image dataset on the left. Once submitted, this panel streams live progress across all 5 pipeline stages and opens your interactive <code>.glb</code> 3D model here.
                </p>
              </div>
            ) : (
              <div>
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', flexWrap: 'wrap', gap: 14, marginBottom: 18 }}>
                  <div>
                    <span className="mono" style={{ fontSize: '0.72rem', color: 'var(--cyan)' }}>
                      JOB #{activeJob.id} • {activeJob.imageCount} INPUT VIEWS
                    </span>
                    <h2 className="display-font" style={{ margin: '4px 0 4px', fontSize: '1.5rem' }}>
                      {activeJob.title}
                    </h2>
                    {activeJob.description && (
                      <p style={{ color: 'var(--text-secondary)', margin: 0, fontSize: '0.88rem' }}>
                        {activeJob.description}
                      </p>
                    )}
                  </div>

                  {activeJob.status === 'completed' && (
                    <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                      {activeJob.modelGlbUrl && (
                        <a href={activeJob.modelGlbUrl} download className="btn btn-primary btn-sm">
                          <Download size={14} />
                          <span>Download .GLB</span>
                        </a>
                      )}
                      {activeJob.pointcloudPlyUrl && (
                        <a href={activeJob.pointcloudPlyUrl} download className="btn btn-secondary btn-sm">
                          <Download size={14} />
                          <span>Download .PLY</span>
                        </a>
                      )}
                    </div>
                  )}
                </div>

                {/* Stage Progress Stepper */}
                <div style={{ marginBottom: 20, padding: 16, borderRadius: 12, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 8, fontSize: '0.84rem' }}>
                    <span style={{ fontWeight: 600 }}>
                      {activeJob.status === 'completed'
                        ? 'Pipeline Complete — 3D Model Ready'
                        : activeJob.status === 'failed'
                          ? `Failed: ${activeJob.errorMessage}`
                          : activeJob.report?.lastMessage || `Running ${activeJob.currentStage}...`}
                    </span>
                    <span className="mono" style={{ color: 'var(--cyan)' }}>{activeJob.progressPct}%</span>
                  </div>
                  <div style={{ height: 8, borderRadius: 999, background: 'rgba(255,255,255,0.08)', overflow: 'hidden', marginBottom: 12 }}>
                    <div
                      style={{
                        height: '100%',
                        width: `${activeJob.progressPct}%`,
                        background: activeJob.status === 'failed'
                          ? '#ef4444'
                          : 'linear-gradient(90deg, var(--sandstone), var(--cyan))',
                        transition: 'width 0.35s ease',
                      }}
                    />
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(140px, 1fr))', gap: 8 }}>
                    {PIPELINE_STEPS.map((st, idx) => {
                      const done = activeJob.status === 'completed' || (activeStageIdx >= 0 && idx < activeStageIdx);
                      const running = activeJob.status === 'running' && idx === activeStageIdx;
                      return (
                        <div
                          key={st.key}
                          className="mono"
                          style={{
                            fontSize: '0.7rem',
                            padding: '6px 8px',
                            borderRadius: 8,
                            border: running
                              ? '1px solid var(--cyan)'
                              : done
                                ? '1px solid rgba(45, 212, 191, 0.35)'
                                : '1px solid rgba(255,255,255,0.08)',
                            color: done ? 'var(--emerald)' : running ? 'var(--cyan)' : 'var(--text-muted)',
                            display: 'flex',
                            alignItems: 'center',
                            gap: 5,
                          }}
                        >
                          {done ? <CheckCircle2 size={12} /> : running ? <Loader2 size={12} /> : null}
                          <span>{st.label}</span>
                        </div>
                      );
                    })}
                  </div>
                </div>

                {/* Completed Stats & Three.js Model Viewer */}
                {activeJob.status === 'completed' && activeJob.modelGlbUrl && (
                  <>
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(135px, 1fr))', gap: 10, marginBottom: 16 }}>
                      <div className="glass-card" style={{ padding: '10px 12px' }}>
                        <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>DIMENSIONS (W×H×D)</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: '0.88rem', marginTop: 2 }}>
                          {activeJob.report?.dimensions
                            ? `${activeJob.report.dimensions.width_m} × ${activeJob.report.dimensions.height_m} × ${activeJob.report.dimensions.depth_m} m`
                            : 'N/A'}
                        </div>
                      </div>
                      <div className="glass-card" style={{ padding: '10px 12px' }}>
                        <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>HEALTH SCORE</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: '0.88rem', marginTop: 2, color: 'var(--emerald)' }}>
                          {activeJob.report?.health_score ?? 'N/A'} / 100
                        </div>
                      </div>
                      <div className="glass-card" style={{ padding: '10px 12px' }}>
                        <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>MESH TOPOLOGY</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: '0.88rem', marginTop: 2 }}>
                          {activeJob.report?.mesh_faces || 0} Faces
                        </div>
                      </div>
                      <div className="glass-card" style={{ padding: '10px 12px' }}>
                        <div className="mono" style={{ fontSize: '0.68rem', color: 'var(--text-muted)' }}>RECONSTRUCTION</div>
                        <div className="mono" style={{ fontWeight: 700, fontSize: '0.78rem', marginTop: 2, color: 'var(--cyan)' }}>
                          {activeJob.report?.reconstruction_mode || 'pycolmap'}
                        </div>
                      </div>
                    </div>

                    <GeneratedModelViewer
                      modelGlbUrl={activeJob.modelGlbUrl}
                      damageOverlayUrl={activeJob.damageOverlayUrl}
                      dimensions={activeJob.report?.dimensions}
                      inspection={activeJob.inspection}
                      selectedRegionId={selectedRegion?.region_id}
                      onSelectRegion={setSelectedRegion}
                    />

                    {selectedRegion && (
                      <div
                        className="glass-card"
                        style={{
                          marginTop: 14,
                          padding: 16,
                          borderColor: 'rgba(239, 68, 68, 0.5)',
                          background: 'rgba(239, 68, 68, 0.08)',
                        }}
                      >
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 6, color: '#fca5a5' }}>
                          <ShieldAlert size={16} />
                          <strong>{selectedRegion.region_id} — {selectedRegion.damage_type}</strong>
                        </div>
                        <p style={{ margin: '0 0 6px', fontSize: '0.86rem', color: 'var(--text-secondary)' }}>
                          <strong>Cause:</strong> {selectedRegion.probable_cause}
                        </p>
                        <p style={{ margin: 0, fontSize: '0.86rem', color: 'var(--emerald)' }}>
                          <strong>Recommended Action:</strong> {selectedRegion.conservation_action}
                        </p>
                      </div>
                    )}
                  </>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
