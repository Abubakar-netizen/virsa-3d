import { useState } from 'react';
import { NavLink, Link } from 'react-router-dom';
import { Crown, LogOut, Menu, Shield, X } from 'lucide-react';
import { useAuth } from '../context/AuthContext';

export default function Navbar() {
  const { user, logout, setAuthModalOpen } = useAuth();
  const [menuOpen, setMenuOpen] = useState(false);

  const closeMenu = () => setMenuOpen(false);

  return (
    <header className="navbar">
      <div className="container navbar-inner">
        <Link to="/" className="brand-lockup" onClick={closeMenu}>
          <div className="brand-emblem" aria-hidden="true">
            <span className="display-font" style={{ fontWeight: 800, fontSize: '0.95rem' }}>
              V3D
            </span>
          </div>
          <div>
            <div className="brand-title">VIRSA 3D</div>
            <span className="brand-sub">Preserving Heritage</span>
          </div>
        </Link>

        <nav className={`nav-links ${menuOpen ? 'open' : ''}`} aria-label="Primary navigation">
          <NavLink to="/" end onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Account Hub
          </NavLink>
          <NavLink to="/virsa-model" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Virsa 3D Model
          </NavLink>
          <NavLink to="/generate" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            3D Generator
          </NavLink>
          <NavLink to="/sites" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Atlas
          </NavLink>
          <NavLink to="/pipeline" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Pipeline
          </NavLink>
          <NavLink to="/education-tourism" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Edu &amp; Tourism
          </NavLink>
          <NavLink to="/membership" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
            Membership
          </NavLink>
          {user?.role === 'admin' && (
            <NavLink to="/admin" onClick={closeMenu} className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}>
              Admin
            </NavLink>
          )}
        </nav>

        <div className="nav-actions" style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          {user ? (
            <>
              <Link
                to="/membership"
                onClick={closeMenu}
                className="mono"
                style={{
                  display: 'inline-flex',
                  alignItems: 'center',
                  gap: 6,
                  fontSize: '0.75rem',
                  padding: '6px 10px',
                  borderRadius: 999,
                  background: 'rgba(212, 163, 89, 0.14)',
                  border: '1px solid rgba(212, 163, 89, 0.35)',
                  color: 'var(--sandstone-light)',
                  maxWidth: 150,
                  overflow: 'hidden',
                  textOverflow: 'ellipsis',
                  whiteSpace: 'nowrap',
                }}
              >
                {user.role === 'admin' ? <Shield size={13} /> : <Crown size={13} />}
                <span>{user.name}</span>
              </Link>
              <button type="button" className="btn btn-secondary btn-sm" onClick={logout} title="Sign out" aria-label="Sign out">
                <LogOut size={14} />
              </button>
            </>
          ) : (
            <button type="button" className="btn btn-primary btn-sm" onClick={() => setAuthModalOpen(true)}>
              Sign In
            </button>
          )}
          <button
            type="button"
            className="btn btn-secondary btn-sm nav-toggle"
            onClick={() => setMenuOpen((v) => !v)}
            aria-label="Toggle navigation menu"
            aria-expanded={menuOpen}
          >
            {menuOpen ? <X size={16} /> : <Menu size={16} />}
          </button>
        </div>
      </div>
    </header>
  );
}
