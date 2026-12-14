const API_BASE = '/api';

export async function apiRequest(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, {
    credentials: 'include',
    headers: {
      'Content-Type': 'application/json',
      ...(options.headers || {}),
    },
    ...options,
  });

  const text = await res.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : {};
  } catch {
    data = { error: 'Unexpected server response' };
  }

  if (!res.ok) {
    const message = data?.details?.[0]?.message || data?.error || `Request failed (${res.status})`;
    throw new Error(message);
  }
  return data;
}
