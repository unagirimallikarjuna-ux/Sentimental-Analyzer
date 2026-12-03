import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import express from 'express';
import { createProxyMiddleware } from 'http-proxy-middleware';
import { createServer as createViteServer } from 'vite';

const PORT = Number(process.env.PORT || 3000);
const PYTHON_API_PORT = Number(process.env.PYTHON_API_PORT || 8001);
const PYTHON_API_URL = `http://127.0.0.1:${PYTHON_API_PORT}`;

let pythonProcess: ChildProcess | null = null;

async function isPythonHealthy(): Promise<boolean> {
  try {
    const res = await fetch(`${PYTHON_API_URL}/api/health`);
    if (!res.ok) return false;
    const data = (await res.json()) as { status?: string };
    return data?.status === 'ok';
  } catch {
    return false;
  }
}

async function ensurePythonBackend(): Promise<void> {
  if (await isPythonHealthy()) {
    return;
  }

  const venvUvicorn = path.resolve(process.cwd(), '.venv/bin/uvicorn');
  const cmd = fs.existsSync(venvUvicorn) ? venvUvicorn : 'uvicorn';

  pythonProcess = spawn(
    cmd,
    ['backend.main:app', '--host', '127.0.0.1', '--port', String(PYTHON_API_PORT)],
    {
      cwd: process.cwd(),
      stdio: ['ignore', 'pipe', 'pipe'],
      env: { ...process.env, PYTHONUNBUFFERED: '1' },
    },
  );

  pythonProcess.stdout?.on('data', (chunk) => {
    process.stdout.write(`[python-api] ${chunk}`);
  });
  pythonProcess.stderr?.on('data', (chunk) => {
    process.stderr.write(`[python-api] ${chunk}`);
  });

  // Wait up to 20s for FastAPI to load NLTK + scikit-learn model
  for (let i = 0; i < 40; i++) {
    if (await isPythonHealthy()) {
      return;
    }
    await new Promise((r) => setTimeout(r, 500));
  }
  throw new Error('Python FastAPI backend failed to respond on /api/health within 20 seconds.');
}

function cleanup(): void {
  if (pythonProcess && !pythonProcess.killed) {
    pythonProcess.kill('SIGTERM');
    pythonProcess = null;
  }
}

process.on('SIGINT', () => {
  cleanup();
  process.exit(0);
});
process.on('SIGTERM', () => {
  cleanup();
  process.exit(0);
});

async function startServer(): Promise<void> {
  await ensurePythonBackend();

  const app = express();

  app.use(
    '/api',
    createProxyMiddleware({
      target: PYTHON_API_URL,
      changeOrigin: true,
      pathRewrite: (reqPath) => `/api${reqPath}`,
    }),
  );

  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server listening on http://localhost:${PORT} (proxying /api -> ${PYTHON_API_URL})`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  cleanup();
  process.exit(1);
});
