// Runtime API configuration. Empty string uses same-origin relative /api paths (local Flask dev).
// Production Static Web Apps builds overwrite this file via frontend/scripts/build.mjs.
window.__API_BASE_URL__ = window.__API_BASE_URL__ || '';

window.apiUrl = function apiUrl(path) {
  if (!path || /^(?:https?:|data:|blob:)/i.test(path)) return path;
  const base = String(window.__API_BASE_URL__ || '').replace(/\/+$/, '');
  if (!base) return path;
  return path.startsWith('/') ? `${base}${path}` : `${base}/${path}`;
};

