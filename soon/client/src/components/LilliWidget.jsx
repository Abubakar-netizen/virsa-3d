import { useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Bot, Send, Sparkles, Trash2, X, ShieldAlert, ArrowUpRight } from 'lucide-react';
import { apiRequest } from '../api/client';

const QUICK_PROMPTS = [
  'How do I generate a 3D model?',
  'How does AI damage detection work?',
  'How to measure temple height?',
  'Tell me about Amb Temple & 5 stages',
];

export default function LilliWidget() {
  const navigate = useNavigate();
  const [open, setOpen] = useState(false);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState('');
  const [sending, setSending] = useState(false);
  const scrollRef = useRef(null);

  useEffect(() => {
    if (!open) return;
    apiRequest('/lilli/history')
      .then((res) => setMessages(res.messages || []))
      .catch(() => {});
  }, [open]);

  useEffect(() => {
    if (scrollRef.current) {
      scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
    }
  }, [messages, open]);

  async function sendMessage(textToSend) {
    const trimmed = (textToSend ?? input).trim();
    if (!trimmed || sending) return;
    if (!textToSend) setInput('');

    const optimisticUser = {
      id: `u-${Date.now()}`,
      role: 'user',
      content: trimmed,
      tone: 'neutral',
      actions: [],
    };
    setMessages((prev) => [...prev, optimisticUser]);
    setSending(true);

    try {
      const res = await apiRequest('/lilli/chat', {
        method: 'POST',
        body: JSON.stringify({ message: trimmed }),
      });
      setMessages((prev) => [...prev, res.reply]);
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          id: `err-${Date.now()}`,
          role: 'lilli',
          content: err.message || 'Could not reach Lilli.',
          tone: 'firm',
          actions: [],
        },
      ]);
    } finally {
      setSending(false);
    }
  }

  async function handleClear() {
    await apiRequest('/lilli/history', { method: 'DELETE' });
    setMessages([]);
  }

  const lastFirm = messages[messages.length - 1]?.tone === 'firm';

  return (
    <div
      style={{
        position: 'fixed',
        right: 'clamp(10px, 2.4vw, 22px)',
        bottom: 'clamp(10px, 2.4vw, 22px)',
        zIndex: 90,
      }}
    >
      {!open ? (
        <button
          type="button"
          onClick={() => setOpen(true)}
          className="btn btn-primary"
          style={{
            borderRadius: 999,
            padding: '12px 18px',
            boxShadow: '0 14px 36px rgba(0, 0, 0, 0.55)',
          }}
        >
          <Sparkles size={17} />
          <span>Ask Lilli • AI Guide</span>
        </button>
      ) : (
        <div
          className="glass-card"
          style={{
            width: 'min(395px, calc(100vw - 20px))',
            height: 'min(540px, calc(100dvh - 84px))',
            display: 'flex',
            flexDirection: 'column',
            overflow: 'hidden',
            borderColor: lastFirm ? '#ef4444' : 'var(--border-bright)',
            boxShadow: '0 24px 64px rgba(0, 0, 0, 0.78)',
            background: 'rgba(10, 15, 24, 0.96)',
          }}
        >
          {/* Header */}
          <div
            style={{
              padding: '14px 16px',
              borderBottom: '1px solid rgba(255,255,255,0.08)',
              display: 'flex',
              justifyContent: 'space-between',
              alignItems: 'center',
              background: lastFirm
                ? 'linear-gradient(90deg, rgba(239, 68, 68, 0.22), rgba(15, 23, 42, 0.9))'
                : 'linear-gradient(90deg, rgba(212, 163, 89, 0.16), rgba(56, 189, 248, 0.10))',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <div
                style={{
                  width: 34,
                  height: 34,
                  borderRadius: '50%',
                  display: 'grid',
                  placeItems: 'center',
                  background: lastFirm ? '#ef4444' : 'var(--sandstone)',
                  color: '#070a0f',
                }}
              >
                {lastFirm ? <ShieldAlert size={18} /> : <Bot size={18} />}
              </div>
              <div>
                <div className="display-font" style={{ fontWeight: 700, fontSize: '1.02rem' }}>
                  Lilli
                </div>
                <div className="mono" style={{ fontSize: '0.67rem', color: lastFirm ? '#fca5a5' : 'var(--sandstone-light)' }}>
                  {lastFirm ? 'BOUNDARY MODE • RESPECT REQUIRED' : 'VIRSA 3D EXPERT & SITE GUIDE'}
                </div>
              </div>
            </div>
            <div style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="btn btn-secondary btn-sm" onClick={handleClear} title="Clear history">
                <Trash2 size={13} />
              </button>
              <button type="button" className="btn btn-secondary btn-sm" onClick={() => setOpen(false)} title="Close Lilli">
                <X size={14} />
              </button>
            </div>
          </div>

          {/* Messages Body */}
          <div
            ref={scrollRef}
            style={{
              flex: 1,
              overflowY: 'auto',
              padding: 14,
              display: 'flex',
              flexDirection: 'column',
              gap: 12,
            }}
          >
            {messages.length === 0 && (
              <div
                style={{
                  padding: 14,
                  borderRadius: 12,
                  background: 'rgba(212, 163, 89, 0.08)',
                  border: '1px solid rgba(212, 163, 89, 0.25)',
                  fontSize: '0.86rem',
                }}
              >
                <strong>Hi! I&apos;m Lilli.</strong> I know everything about <strong>Virsa 3D</strong>, Amb Temple&apos;s 5-stage reconstruction, red AI damage detection, 3D measurement, and how to upload datasets to build your own 3D model. Ask nicely and I&apos;ll walk you right through!
              </div>
            )}

            {messages.map((m) => (
              <div
                key={m.id}
                style={{
                  alignSelf: m.role === 'user' ? 'flex-end' : 'flex-start',
                  maxWidth: '88%',
                }}
              >
                <div
                  style={{
                    padding: '10px 13px',
                    borderRadius: 12,
                    fontSize: '0.85rem',
                    whiteSpace: 'pre-wrap',
                    background:
                      m.role === 'user'
                        ? 'rgba(56, 189, 248, 0.18)'
                        : m.tone === 'firm'
                          ? 'rgba(239, 68, 68, 0.16)'
                          : 'rgba(255, 255, 255, 0.06)',
                    border:
                      m.role === 'user'
                        ? '1px solid rgba(56, 189, 248, 0.35)'
                        : m.tone === 'firm'
                          ? '1px solid rgba(239, 68, 68, 0.55)'
                          : '1px solid rgba(255, 255, 255, 0.1)',
                    color: m.tone === 'firm' ? '#fecaca' : 'var(--text-primary)',
                  }}
                >
                  {m.content}
                </div>

                {m.actions?.length > 0 && (
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginTop: 6 }}>
                    {m.actions.map((act) => (
                      <button
                        key={act.to}
                        type="button"
                        onClick={() => {
                          navigate(act.to);
                          setOpen(false);
                        }}
                        className="btn btn-secondary btn-sm"
                        style={{ fontSize: '0.72rem', padding: '5px 9px' }}
                      >
                        <span>{act.label}</span>
                        <ArrowUpRight size={12} />
                      </button>
                    ))}
                  </div>
                )}
              </div>
            ))}
          </div>

          {/* Quick Suggestions */}
          <div
            style={{
              padding: '8px 12px',
              display: 'flex',
              gap: 6,
              overflowX: 'auto',
              borderTop: '1px solid rgba(255,255,255,0.06)',
            }}
          >
            {QUICK_PROMPTS.map((q) => (
              <button
                key={q}
                type="button"
                onClick={() => sendMessage(q)}
                style={{
                  flex: '0 0 auto',
                  fontSize: '0.72rem',
                  padding: '5px 10px',
                  borderRadius: 999,
                  background: 'rgba(212, 163, 89, 0.1)',
                  border: '1px solid rgba(212, 163, 89, 0.25)',
                  color: 'var(--sandstone-light)',
                  cursor: 'pointer',
                }}
              >
                {q}
              </button>
            ))}
          </div>

          {/* Input */}
          <form
            onSubmit={(e) => {
              e.preventDefault();
              sendMessage();
            }}
            style={{
              padding: 10,
              display: 'flex',
              gap: 8,
              borderTop: '1px solid rgba(255,255,255,0.08)',
            }}
          >
            <input
              className="input"
              style={{ padding: '9px 12px', fontSize: '0.86rem' }}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder="Ask Lilli anything about Virsa 3D..."
              disabled={sending}
            />
            <button type="submit" className="btn btn-primary btn-sm" disabled={sending || !input.trim()}>
              <Send size={14} />
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
