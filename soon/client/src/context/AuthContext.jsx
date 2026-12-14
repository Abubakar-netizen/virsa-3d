import { createContext, useContext, useEffect, useState } from 'react';
import { apiRequest } from '../api/client.js';

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const [authModalOpen, setAuthModalOpen] = useState(false);

  async function refreshUser() {
    try {
      const data = await apiRequest('/auth/me');
      setUser(data.user || null);
    } catch {
      setUser(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    refreshUser();
  }, []);

  async function login(emailOrObj, password) {
    const payload =
      typeof emailOrObj === 'object' && emailOrObj !== null
        ? { email: emailOrObj.email, password: emailOrObj.password }
        : { email: emailOrObj, password };
    const data = await apiRequest('/auth/login', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    setUser(data.user);
    setAuthModalOpen(false);
    return data.user;
  }

  async function register(nameOrObj, email, password) {
    const payload =
      typeof nameOrObj === 'object' && nameOrObj !== null
        ? { name: nameOrObj.name, email: nameOrObj.email, password: nameOrObj.password }
        : { name: nameOrObj, email, password };
    const data = await apiRequest('/auth/register', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    setUser(data.user);
    setAuthModalOpen(false);
    return data.user;
  }

  async function logout() {
    await apiRequest('/auth/logout', { method: 'POST' });
    setUser(null);
  }

  const isAdFree = user?.subscriptionTier === 'scholar_pro' || user?.subscriptionTier === 'school_campus';

  return (
    <AuthContext.Provider
      value={{
        user,
        setUser,
        loading,
        isAdFree,
        authModalOpen,
        setAuthModalOpen,
        login,
        register,
        logout,
        refreshUser,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth() {
  return useContext(AuthContext);
}
