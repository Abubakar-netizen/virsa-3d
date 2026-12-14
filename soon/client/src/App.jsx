import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AuthProvider, useAuth } from './context/AuthContext';
import Navbar from './components/Navbar';
import Footer from './components/Footer';
import AuthModal from './components/AuthModal';
import LilliWidget from './components/LilliWidget';
import LoginGatePage from './pages/LoginGatePage';
import AccountHubHome from './pages/AccountHubHome';
import VirsaModelPage from './pages/VirsaModelPage';
import GeneratorPage from './pages/GeneratorPage';
import SitesPage from './pages/SitesPage';
import SiteDetailPage from './pages/SiteDetailPage';
import PipelinePage from './pages/PipelinePage';
import EduTourismPage from './pages/EduTourismPage';
import MembershipPage from './pages/MembershipPage';
import AdminPage from './pages/AdminPage';

function WorkspaceRouter() {
  const { user, loading } = useAuth();

  if (loading) {
    return (
      <div
        style={{
          minHeight: '100vh',
          display: 'grid',
          placeItems: 'center',
          background: '#070a0f',
          color: 'var(--sandstone-light)',
        }}
      >
        <div className="mono">Verifying Virsa 3D Session...</div>
      </div>
    );
  }

  if (!user) {
    return <LoginGatePage />;
  }

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column' }}>
      <Navbar />
      <main style={{ flex: 1 }}>
        <Routes>
          <Route path="/" element={<AccountHubHome />} />
          <Route path="/virsa-model" element={<VirsaModelPage />} />
          <Route path="/generate" element={<GeneratorPage />} />
          <Route path="/sites" element={<SitesPage />} />
          <Route path="/sites/:slug" element={<SiteDetailPage />} />
          <Route path="/pipeline" element={<PipelinePage />} />
          <Route path="/education-tourism" element={<EduTourismPage />} />
          <Route path="/membership" element={<MembershipPage />} />
          <Route path="/admin" element={<AdminPage />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </main>
      <Footer />
      <AuthModal />
      <LilliWidget />
    </div>
  );
}

export default function App() {
  return (
    <AuthProvider>
      <BrowserRouter>
        <WorkspaceRouter />
      </BrowserRouter>
    </AuthProvider>
  );
}
