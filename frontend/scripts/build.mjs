import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(__dirname, '..');
const publicDir = path.join(frontendDir, 'public');
const srcDir = path.join(frontendDir, 'src');
const distDir = path.join(frontendDir, 'dist');
const distAssetsDir = path.join(distDir, 'assets');

function readEnvFile(filePath) {
  if (!fs.existsSync(filePath)) return {};
  const out = {};
  for (const rawLine of fs.readFileSync(filePath, 'utf8').split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || line.startsWith('#')) continue;
    const eq = line.indexOf('=');
    if (eq === -1) continue;
    const key = line.slice(0, eq).trim();
    let value = line.slice(eq + 1).trim();
    if ((value.startsWith('"') && value.endsWith('"')) || (value.startsWith("'") && value.endsWith("'"))) {
      value = value.slice(1, -1);
    }
    out[key] = value;
  }
  return out;
}

const fileEnv = {
  ...readEnvFile(path.join(frontendDir, '.env')),
  ...readEnvFile(path.join(frontendDir, '.env.production')),
};

const apiBaseUrl = (
  process.env.VITE_API_URL ||
  process.env.API_BASE_URL ||
  fileEnv.VITE_API_URL ||
  fileEnv.API_BASE_URL ||
  ''
).trim().replace(/\/+$/, '');

fs.rmSync(distDir, { recursive: true, force: true });
fs.mkdirSync(distAssetsDir, { recursive: true });

fs.cpSync(publicDir, distDir, { recursive: true });
fs.cpSync(srcDir, distAssetsDir, { recursive: true });

const configJs = `// Generated at build time by frontend/scripts/build.mjs
window.__API_BASE_URL__ = ${JSON.stringify(apiBaseUrl)};

window.apiUrl = function apiUrl(path) {
  if (!path || /^(?:https?:|data:|blob:)/i.test(path)) return path;
  const base = String(window.__API_BASE_URL__ || '').replace(/\\/+$/, '');
  if (!base) return path;
  return path.startsWith('/') ? \`\${base}\${path}\` : \`\${base}/\${path}\`;
};
`;

fs.writeFileSync(path.join(distAssetsDir, 'config.js'), configJs, 'utf8');

const requiredOutputs = [
  'index.html',
  'staticwebapp.config.json',
  path.join('assets', 'config.js'),
  path.join('assets', 'app.js'),
  path.join('assets', 'styles.css'),
];

for (const rel of requiredOutputs) {
  const full = path.join(distDir, rel);
  if (!fs.existsSync(full) || fs.statSync(full).size === 0) {
    throw new Error(`Build verification failed: missing or empty ${full}`);
  }
}

console.log(`Frontend production build written to ${distDir}`);
console.log(`Configured API base URL: ${apiBaseUrl || '(same-origin relative /api)'}`);
if (!apiBaseUrl) {
  console.warn('Warning: VITE_API_URL / API_BASE_URL is empty. Set $env:VITE_API_URL before running npm run build for Azure Static Web Apps deployment.');
}

