import { useState } from 'react';
import { Compass, GraduationCap, MapPin, Copy, Check, Send } from 'lucide-react';
import { apiRequest } from '../api/client.js';

export default function EduTourismPage() {
  const [tab, setTab] = useState('tourism');
  const [copied, setCopied] = useState(false);

  // Interactive Quiz State for Schools
  const [quizAnswer, setQuizAnswer] = useState(null);

  // School inquiry form
  const [institutionName, setInstitutionName] = useState('');
  const [contactName, setContactName] = useState('');
  const [email, setEmail] = useState('');
  const [studentCount, setStudentCount] = useState(60);
  const [planInterest, setPlanInterest] = useState('School & University Campus');
  const [notes, setNotes] = useState('');
  const [submitMessage, setSubmitMessage] = useState('');
  const [submitError, setSubmitError] = useState('');

  function copyCoords() {
    navigator.clipboard?.writeText('32.5084334, 71.9363274');
    setCopied(true);
    setTimeout(() => setCopied(false), 2000);
  }

  async function handleSchoolSubmit(e) {
    e.preventDefault();
    setSubmitMessage('');
    setSubmitError('');
    try {
      const res = await apiRequest('/monetization/school-inquiry', {
        method: 'POST',
        body: JSON.stringify({
          institutionName,
          contactName,
          email,
          studentCount: Number(studentCount),
          planInterest,
          notes,
        }),
      });
      setSubmitMessage(res.message);
      setInstitutionName('');
      setContactName('');
      setEmail('');
      setNotes('');
    } catch (err) {
      setSubmitError(err.message);
    }
  }

  return (
    <div className="container section-pad">
      <div className="section-header">
        <span className="eyebrow">Education &amp; Eco-Tourism Hub</span>
        <h1 className="section-title">Value for Tourists, Schools &amp; Universities</h1>
        <p className="section-subtitle">
          Whether you are planning an unforgettable Soon Valley weekend expedition or conducting a virtual archaeology lab for 50 students, Virsa 3D bridges physical heritage and interactive learning.
        </p>
      </div>

      <div style={{ display: 'flex', gap: 12, marginBottom: 30, flexWrap: 'wrap' }}>
        <button
          type="button"
          className={`btn ${tab === 'tourism' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setTab('tourism')}
        >
          <Compass size={17} />
          <span>Soon Valley Tourism Planner</span>
        </button>
        <button
          type="button"
          className={`btn ${tab === 'schools' ? 'btn-primary' : 'btn-secondary'}`}
          onClick={() => setTab('schools')}
        >
          <GraduationCap size={17} />
          <span>Schools &amp; University Lab</span>
        </button>
      </div>

      {tab === 'tourism' && (
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 28 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Soon Valley Heritage Route</h2>
            <p style={{ color: 'var(--text-secondary)' }}>
              Recommended 2-Day Cultural &amp; Geo-Tourism Loop starting from Islamabad (M-2 Balkassar Interchange) or Lahore via Khushab &amp; Naushera:
            </p>

            {[
              { step: 'Stop 01 · Naushera & Uchali Lake', desc: 'Arrive at Soon Valley gateway. Sunset walk along Ramsar saline wetland & migratory bird viewpoints.' },
              { step: 'Stop 02 · Amb Sharif & Amb Shahi Temple', desc: 'Morning hike to 822.5 m Salt Range ridge with local community guide. Inspect the 9th-century Shikhara in real life.' },
              { step: 'Stop 03 · Kanhatti Gardens & Sakesar Peak', desc: 'Afternoon tea near Kanhatti waterfall terraces and panoramic Salt Range crest views.' },
            ].map((item) => (
              <div key={item.step} style={{ padding: 14, borderRadius: 10, background: 'rgba(255,255,255,0.03)', border: '1px solid var(--border-subtle)', marginBottom: 12 }}>
                <strong style={{ color: 'var(--sandstone-light)' }}>{item.step}</strong>
                <p style={{ margin: '6px 0 0', color: 'var(--text-secondary)', fontSize: '0.88rem' }}>{item.desc}</p>
              </div>
            ))}

            <div style={{ marginTop: 18, display: 'flex', alignItems: 'center', justifyContent: 'space-between', flexWrap: 'wrap', gap: 10, padding: 14, borderRadius: 10, background: 'rgba(56,189,248,0.08)', border: '1px solid rgba(56,189,248,0.25)' }}>
              <span className="mono" style={{ fontSize: '0.82rem' }}>
                <MapPin size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
                GPS: 32.5084334° N, 71.9363274° E
              </span>
              <button type="button" className="btn btn-cyan btn-sm" onClick={copyCoords}>
                {copied ? <Check size={14} /> : <Copy size={14} />}
                <span>{copied ? 'Copied!' : 'Copy GPS'}</span>
              </button>
            </div>
          </div>

          <div className="glass-card" style={{ overflow: 'hidden', display: 'flex', flexDirection: 'column' }}>
            <img src="/images/site-uchali-lake.jpg" alt="Uchali Lake Soon Valley" style={{ width: '100%', height: 260, objectFit: 'cover' }} />
            <div style={{ padding: 26 }}>
              <h3 className="display-font" style={{ marginTop: 0 }}>Responsible Heritage Tourism</h3>
              <ul style={{ color: 'var(--text-secondary)', lineHeight: 1.75, paddingLeft: 18 }}>
                <li>Best visiting window: <strong>October – March</strong> (12°C–24°C).</li>
                <li>Support Soon Valley locals by booking Naushera/Amb Sharif village guides and family-run eco-lodges.</li>
                <li>Zero-trace rule: never carve on sandstone ashlar blocks or disturb fragile plinth masonry.</li>
                <li>Use our live 3D Digital Twin beforehand to plan photography angles and heritage learning stops.</li>
              </ul>
            </div>
          </div>
        </div>
      )}

      {tab === 'schools' && (
        <div className="grid-2">
          <div className="glass-card" style={{ padding: 28 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Interactive Classroom Challenge</h2>
            <p style={{ color: 'var(--text-secondary)' }}>
              Sample STEM &amp; History Lab Exercise included in the Virsa 3D School Campus Edition:
            </p>
            <div style={{ padding: 16, borderRadius: 12, background: 'rgba(212,163,89,0.08)', border: '1px solid var(--border-subtle)', marginBottom: 18 }}>
              <strong style={{ display: 'block', marginBottom: 10 }}>
                Q: Why did our UAV photogrammetry pipeline add oblique &amp; vertical sweeps (146 cameras) instead of top-down Nadir-only (42 cameras)?
              </strong>
              {[
                { id: 'a', text: 'To reduce battery consumption during flight', correct: false },
                { id: 'b', text: 'To eliminate 21.55% vertical wall voids on the 13.5m Shikhara, reaching 99.98% coverage', correct: true },
                { id: 'c', text: 'To turn sandstone textures into wireframe only', correct: false },
              ].map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setQuizAnswer(opt)}
                  className="btn btn-secondary btn-sm"
                  style={{ width: '100%', justifyContent: 'flex-start', marginBottom: 8, textAlign: 'left' }}
                >
                  {opt.text}
                </button>
              ))}
              {quizAnswer && (
                <p style={{ marginTop: 10, marginBottom: 0, color: quizAnswer.correct ? 'var(--emerald)' : '#fca5a5', fontSize: '0.88rem' }}>
                  {quizAnswer.correct
                    ? 'Correct! Cross-view oblique imaging drops vertical voids from 21.55% to 0.02%.'
                    : 'Not quite — hint: check how vertical temple facades look from a straight top-down camera!'}
                </p>
              )}
            </div>

            <h3 className="display-font" style={{ fontSize: '1.15rem' }}>Included in School Curriculum Pack</h3>
            <ul style={{ color: 'var(--text-secondary)', paddingLeft: 18, lineHeight: 1.7 }}>
              <li>45-minute Guided Virtual Field Trip Lesson Plan (History + Physics + GIS).</li>
              <li>50 Student Portal Accounts with full 3D inspection &amp; studio access.</li>
              <li>Downloadable Meta SAM 2.1 &amp; M3C2 engineering case study for universities.</li>
            </ul>
          </div>

          <div className="glass-card" style={{ padding: 28 }}>
            <h2 className="display-font" style={{ marginTop: 0 }}>Request School / University License</h2>
            <p style={{ color: 'var(--text-secondary)', fontSize: '0.9rem' }}>
              Bring Virsa 3D to your school, college, or university department (PKR 4,999/month campus pass or custom workshop).
            </p>
            <form onSubmit={handleSchoolSubmit}>
              <div className="form-field">
                <label htmlFor="sch-inst">School / University Name</label>
                <input id="sch-inst" className="input" required value={institutionName} onChange={(e) => setInstitutionName(e.target.value)} placeholder="e.g. Beaconhouse / FAST-NUCES" />
              </div>
              <div className="form-grid-2">
                <div className="form-field">
                  <label htmlFor="sch-contact">Coordinator Name</label>
                  <input id="sch-contact" className="input" required value={contactName} onChange={(e) => setContactName(e.target.value)} placeholder="Ms. Sadia / Prof. Ali" />
                </div>
                <div className="form-field">
                  <label htmlFor="sch-email">Official Email</label>
                  <input id="sch-email" className="input" type="email" required value={email} onChange={(e) => setEmail(e.target.value)} placeholder="coord@school.edu.pk" />
                </div>
              </div>
              <div className="form-grid-2">
                <div className="form-field">
                  <label htmlFor="sch-count">Estimated Students</label>
                  <input id="sch-count" className="input" type="number" min={1} max={10000} required value={studentCount} onChange={(e) => setStudentCount(e.target.value)} />
                </div>
                <div className="form-field">
                  <label htmlFor="sch-plan">Interest</label>
                  <select id="sch-plan" className="input" value={planInterest} onChange={(e) => setPlanInterest(e.target.value)}>
                    <option value="School & University Campus">School &amp; University Campus</option>
                    <option value="Virtual Field Trip Workshop">Virtual Field Trip Workshop</option>
                    <option value="Research Partnership">Research Partnership</option>
                  </select>
                </div>
              </div>
              <div className="form-field">
                <label htmlFor="sch-notes">Notes (Optional)</label>
                <textarea id="sch-notes" className="input" rows={2} value={notes} onChange={(e) => setNotes(e.target.value)} placeholder="Preferred dates or department details..." />
              </div>

              {submitError && <p style={{ color: '#fca5a5', fontSize: '0.86rem' }}>{submitError}</p>}
              {submitMessage && <p style={{ color: 'var(--emerald)', fontSize: '0.86rem' }}>{submitMessage}</p>}

              <button type="submit" className="btn btn-primary">
                <Send size={15} />
                <span>Submit Campus Inquiry</span>
              </button>
            </form>
          </div>
        </div>
      )}
    </div>
  );
}
