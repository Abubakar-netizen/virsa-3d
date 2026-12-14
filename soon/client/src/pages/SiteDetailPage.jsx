import { useEffect, useState } from 'react';
import { useParams, Link } from 'react-router-dom';
import {
  ArrowLeft,
  BarChart3,
  Camera,
  Compass,
  Database,
  GraduationCap,
  MapPin,
  MessageSquare,
  Star,
  X,
} from 'lucide-react';
import { apiRequest } from '../api/client.js';
import ThreeDTwinViewport from '../components/ThreeDTwinViewport.jsx';
import AdBanner from '../components/AdBanner.jsx';

export default function SiteDetailPage() {
  const { slug } = useParams();
  const [site, setSite] = useState(null);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState('data');
  const [lightboxPhoto, setLightboxPhoto] = useState(null);

  // Review form state
  const [authorName, setAuthorName] = useState('');
  const [visitorType, setVisitorType] = useState('Tourist');
  const [rating, setRating] = useState(5);
  const [comment, setComment] = useState('');
  const [reviewMsg, setReviewMsg] = useState('');

  useEffect(() => {
    apiRequest(`/sites/${slug}`)
      .then((res) => setSite(res.site))
      .catch((err) => setError(err.message));
  }, [slug]);

  async function submitReview(e) {
    e.preventDefault();
    setReviewMsg('');
    try {
      const res = await apiRequest(`/sites/${slug}/reviews`, {
        method: 'POST',
        body: JSON.stringify({
          authorName,
          visitorType,
          rating: Number(rating),
          comment,
        }),
      });
      setSite((prev) => ({
        ...prev,
        reviews: [res.review, ...(prev.reviews || [])],
      }));
      setAuthorName('');
      setComment('');
      setReviewMsg('Thank you! Your field note has been published.');
    } catch (err) {
      setReviewMsg(err.message);
    }
  }

  if (error) {
    return (
      <div className="container section-pad">
        <p style={{ color: '#fca5a5' }}>{error}</p>
        <Link to="/sites" className="btn btn-secondary">
          <ArrowLeft size={15} /> Back to Heritage Atlas
        </Link>
      </div>
    );
  }

  if (!site) {
    return <div className="container section-pad">Loading monument dossier...</div>;
  }

  const telemetryEntries = Object.entries(site.telemetry || {});
  const samRows = site.benchmarks?.sam2d || [];
  const ablationRows = site.benchmarks?.ablation || [];

  return (
    <div className="container section-pad">
      <Link to="/sites" className="btn btn-secondary btn-sm" style={{ marginBottom: 20 }}>
        <ArrowLeft size={14} />
        <span>Back to Soon Valley Atlas</span>
      </Link>

      {/* Site Header */}
      <div style={{ marginBottom: 28 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 10 }}>
          <span className={`status-badge status-${site.status}`}>
            {site.status === 'live' ? 'Live 3D Digital Twin' : site.status.replace('_', ' ')}
          </span>
          <span className="mono" style={{ fontSize: '0.8rem', color: 'var(--sandstone-light)' }}>
            <MapPin size={13} style={{ verticalAlign: 'middle', marginRight: 4 }} />
            {site.coordinates} {site.elevationM ? `· ${site.elevationM} m ASL` : ''}
          </span>
        </div>
        <h1 className="section-title" style={{ marginTop: 6, marginBottom: 8 }}>{site.name}</h1>
        <p className="section-subtitle">{site.tagline} — {site.era}</p>
      </div>

      {/* 1. Interactive 3D Model Section */}
      <section style={{ marginBottom: 40 }}>
        <ThreeDTwinViewport site={site} />
      </section>

      {/* 2. Data, Benchmarks, Photos, Tourism & Edu Tabs */}
      <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginBottom: 24 }}>
        {[
          { key: 'data', label: 'Archaeological & Geodetic Data', icon: Database },
          { key: 'gallery', label: `Site Photography (${site.photos?.length || 0})`, icon: Camera },
          { key: 'benchmarks', label: 'Scientific Benchmarks', icon: BarChart3 },
          { key: 'tourism', label: 'Tourism & School Guide', icon: Compass },
        ].map((tab) => {
          const Icon = tab.icon;
          return (
            <button
              key={tab.key}
              type="button"
              className={`btn btn-sm ${activeTab === tab.key ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setActiveTab(tab.key)}
            >
              <Icon size={15} />
              <span>{tab.label}</span>
            </button>
          );
        })}
      </div>

      {activeTab === 'data' && (
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Historical &amp; Architectural Narrative</h2>
            <p style={{ color: 'var(--text-secondary)', lineHeight: 1.75 }}>{site.historicalNarrative}</p>
            <div style={{ marginTop: 18, padding: 14, borderRadius: 10, background: 'rgba(212,163,89,0.08)', border: '1px solid var(--border-subtle)' }}>
              <strong style={{ color: 'var(--sandstone-light)', display: 'block', marginBottom: 4 }}>Region &amp; Preservation Context</strong>
              <span style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>{site.region}</span>
            </div>
          </div>

          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Geodetic &amp; 3D Mesh Telemetry</h2>
            {telemetryEntries.length === 0 ? (
              <p style={{ color: 'var(--text-secondary)' }}>Survey parameters will populate once drone capture completes.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <tbody>
                    {telemetryEntries.map(([key, value]) => (
                      <tr key={key}>
                        <td style={{ color: 'var(--text-secondary)', textTransform: 'capitalize' }}>
                          {key.replace(/([A-Z])/g, ' $1')}
                        </td>
                        <td className="mono" style={{ color: 'var(--sandstone-light)', fontWeight: 600 }}>
                          {String(value)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'gallery' && (
        <div>
          {(!site.photos || site.photos.length === 0) ? (
            <div className="glass-card" style={{ padding: 28 }}>
              <img src={site.heroImage} alt={site.name} style={{ width: '100%', maxHeight: 400, objectFit: 'cover', borderRadius: 12 }} />
              <p style={{ color: 'var(--text-secondary)', marginTop: 12 }}>Primary site expedition preview. Additional field gallery photos will be uploaded during survey phase.</p>
            </div>
          ) : (
            <div className="grid-2">
              {site.photos.map((photo) => (
                <figure
                  key={photo.id}
                  className="glass-card"
                  style={{ margin: 0, overflow: 'hidden', cursor: 'pointer' }}
                  onClick={() => setLightboxPhoto(photo)}
                >
                  <img
                    src={photo.imageUrl}
                    alt={photo.caption}
                    style={{ width: '100%', height: 270, objectFit: 'cover', display: 'block' }}
                  />
                  <figcaption style={{ padding: 16 }}>
                    <p style={{ margin: '0 0 6px', fontSize: '0.92rem' }}>{photo.caption}</p>
                    <span className="mono" style={{ fontSize: '0.74rem', color: 'var(--sandstone)' }}>
                      Credit: {photo.photographer}
                    </span>
                  </figcaption>
                </figure>
              ))}
            </div>
          )}
        </div>
      )}

      {activeTab === 'benchmarks' && (
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Meta SAM 2.1 Semantic Segmentation</h2>
            {samRows.length === 0 ? (
              <p style={{ color: 'var(--text-secondary)' }}>Benchmarks become available after Stage 4 semantic voxel verification.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Class</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1</th>
                      <th>2D IoU</th>
                    </tr>
                  </thead>
                  <tbody>
                    {samRows.map((row) => (
                      <tr key={row.cls}>
                        <td>{row.cls}</td>
                        <td className="mono">{row.precision}</td>
                        <td className="mono">{row.recall}</td>
                        <td className="mono">{row.f1}</td>
                        <td className="mono" style={{ color: 'var(--emerald)' }}>{row.iou}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>

          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Controlled Viewpoint Ablation</h2>
            {ablationRows.length === 0 ? (
              <p style={{ color: 'var(--text-secondary)' }}>Ablation comparisons will publish with the site digital twin.</p>
            ) : (
              <div className="table-scroll">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th>Cameras</th>
                      <th>Coverage</th>
                      <th>Vertical Voids</th>
                    </tr>
                  </thead>
                  <tbody>
                    {ablationRows.map((row) => (
                      <tr key={row.config}>
                        <td>{row.config}</td>
                        <td className="mono">{row.cameras}</td>
                        <td className="mono" style={{ color: 'var(--cyan)' }}>{row.coverage}</td>
                        <td className="mono">{row.voids}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </div>
      )}

      {activeTab === 'tourism' && (
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>
              <Compass size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
              Tourist Field Guide
            </h2>
            <p><strong>Best Season:</strong> <span style={{ color: 'var(--text-secondary)' }}>{site.tourismGuide?.bestSeason || 'October – March'}</span></p>
            <p><strong>Nearest Hub:</strong> <span style={{ color: 'var(--text-secondary)' }}>{site.tourismGuide?.nearestHub || 'Naushera, Soon Valley'}</span></p>
            <p><strong>Access:</strong> <span style={{ color: 'var(--text-secondary)' }}>{site.tourismGuide?.accessDifficulty || 'Local guide advised'}</span></p>
            {site.tourismGuide?.localTips?.length > 0 && (
              <ul>
                {site.tourismGuide.localTips.map((tip, idx) => (
                  <li key={idx} style={{ color: 'var(--text-secondary)', marginBottom: 6 }}>{tip}</li>
                ))}
              </ul>
            )}
          </div>

          <div className="glass-card" style={{ padding: 26 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>
              <GraduationCap size={18} style={{ verticalAlign: 'middle', marginRight: 8 }} />
              School &amp; University Lab Module
            </h2>
            <p><strong>Target Levels:</strong> <span style={{ color: 'var(--text-secondary)' }}>{site.educationPack?.gradeLevels || 'High School & BS GIS/Architecture'}</span></p>
            {site.educationPack?.learningOutcomes?.length > 0 && (
              <ul>
                {site.educationPack.learningOutcomes.map((item, idx) => (
                  <li key={idx} style={{ color: 'var(--text-secondary)', marginBottom: 6 }}>{item}</li>
                ))}
              </ul>
            )}
            <Link to="/education-tourism" className="btn btn-primary btn-sm" style={{ marginTop: 10 }}>
              Request Campus License for Your School
            </Link>
          </div>
        </div>
      )}

      {/* Visitor Reviews & Field Notes */}
      <section style={{ marginTop: 48 }}>
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 26 }}>
            <h3 className="display-font" style={{ marginTop: 0 }}>
              <MessageSquare size={17} style={{ verticalAlign: 'middle', marginRight: 8 }} />
              Tourist &amp; Educator Field Notes
            </h3>
            {(site.reviews || []).length === 0 ? (
              <p style={{ color: 'var(--text-secondary)' }}>Be the first visitor or teacher to share feedback on this monument!</p>
            ) : (
              <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
                {site.reviews.map((rev) => (
                  <div key={rev.id} style={{ padding: 14, borderRadius: 10, background: 'rgba(255,255,255,0.03)', border: '1px solid rgba(255,255,255,0.08)' }}>
                    <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 6 }}>
                      <strong>{rev.authorName} <span className="mono" style={{ fontSize: '0.75rem', color: 'var(--sandstone)' }}>({rev.visitorType})</span></strong>
                      <span style={{ color: '#fbbf24', display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                        <Star size={13} fill="#fbbf24" /> {rev.rating}/5
                      </span>
                    </div>
                    <p style={{ margin: 0, color: 'var(--text-secondary)', fontSize: '0.9rem' }}>{rev.comment}</p>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div className="glass-card" style={{ padding: 26 }}>
            <h3 className="display-font" style={{ marginTop: 0 }}>Leave a Field Note or Review</h3>
            <form onSubmit={submitReview}>
              <div className="form-field">
                <label htmlFor="rev-name">Your Name</label>
                <input
                  id="rev-name"
                  className="input"
                  required
                  value={authorName}
                  onChange={(e) => setAuthorName(e.target.value)}
                  placeholder="e.g. Hamza Raza"
                />
              </div>
              <div className="form-grid-2">
                <div className="form-field">
                  <label htmlFor="rev-type">Role</label>
                  <select id="rev-type" className="input" value={visitorType} onChange={(e) => setVisitorType(e.target.value)}>
                    <option value="Tourist">Tourist</option>
                    <option value="Student">Student</option>
                    <option value="Educator">Educator</option>
                    <option value="Researcher">Researcher</option>
                  </select>
                </div>
                <div className="form-field">
                  <label htmlFor="rev-rating">Rating</label>
                  <select id="rev-rating" className="input" value={rating} onChange={(e) => setRating(e.target.value)}>
                    <option value={5}>5 / 5 Stars</option>
                    <option value={4}>4 / 5 Stars</option>
                    <option value={3}>3 / 5 Stars</option>
                    <option value={2}>2 / 5 Stars</option>
                    <option value={1}>1 / 5 Stars</option>
                  </select>
                </div>
              </div>
              <div className="form-field">
                <label htmlFor="rev-comment">Your Experience</label>
                <textarea
                  id="rev-comment"
                  className="input"
                  rows={3}
                  required
                  value={comment}
                  onChange={(e) => setComment(e.target.value)}
                  placeholder="Share how this 3D twin or Soon Valley guide helped you..."
                />
              </div>
              {reviewMsg && <p style={{ color: 'var(--emerald)', fontSize: '0.86rem' }}>{reviewMsg}</p>}
              <button type="submit" className="btn btn-primary">Post Verified Note</button>
            </form>
          </div>
        </div>
      </section>

      {/* Lightbox Modal */}
      {lightboxPhoto && (
        <div className="modal-backdrop" onClick={() => setLightboxPhoto(null)}>
          <div className="glass-card" style={{ maxWidth: 920, width: '94vw', padding: 18 }} onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
              <strong>{lightboxPhoto.caption}</strong>
              <button className="btn btn-secondary btn-sm" onClick={() => setLightboxPhoto(null)}>
                <X size={16} />
              </button>
            </div>
            <img src={lightboxPhoto.imageUrl} alt={lightboxPhoto.caption} style={{ width: '100%', maxHeight: '76vh', objectFit: 'contain', borderRadius: 10 }} />
          </div>
        </div>
      )}
    </div>
  );
}
