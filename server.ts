import express from 'express';
import fs from 'fs';
import path from 'path';
import { createServer as createViteServer } from 'vite';

const LAX_FILES = [
  'README.md',
  'requirements.txt',
  'requirements-train.txt',
  'LICENSE',
  '.gitignore',
  '.gitattributes',
  'lax/__init__.py',
  'lax/main.py',
  'lax/config.toml',
  'lax/core/__init__.py',
  'lax/core/config.py',
  'lax/core/logging.py',
  'lax/core/state_machine.py',
  'lax/core/ipc.py',
  'lax/audio/__init__.py',
  'lax/audio/capture.py',
  'lax/audio/playback.py',
  'lax/audio/vad.py',
  'lax/audio/wakeword.py',
  'lax/audio/speaker.py',
  'lax/audio/asr.py',
  'lax/audio/tts.py',
  'lax/audio/barge_in.py',
  'lax/brain/__init__.py',
  'lax/brain/llm_client.py',
  'lax/brain/persona.py',
  'lax/brain/emotion.py',
  'lax/brain/context.py',
  'lax/brain/prompts/system_base.txt',
  'lax/brain/prompts/few_shot_examples.txt',
  'lax/brain/prompts/templates.txt',
  'lax/memory/__init__.py',
  'lax/memory/schema.sql',
  'lax/memory/db.py',
  'lax/memory/retrieval.py',
  'lax/memory/consolidation.py',
  'lax/automation/__init__.py',
  'lax/automation/allowlist.json',
  'lax/automation/audit.py',
  'lax/automation/registry.py',
  'lax/automation/tools/__init__.py',
  'lax/gui/__init__.py',
  'lax/gui/avatar.py',
  'lax/gui/app.py',
  'lax/scripts/benchmark.py',
  'lax/scripts/enroll_speaker.py',
  'lax/scripts/train_emotion.py',
  'lax/scripts/persona_finetune.py',
];

async function startServer() {
  const app = express();
  const PORT = 3000;

  app.get('/api/lax/files', (_req, res) => {
    const result: Record<string, string> = {};
    for (const relPath of LAX_FILES) {
      const fullPath = path.resolve(process.cwd(), relPath);
      if (fs.existsSync(fullPath)) {
        result[relPath] = fs.readFileSync(fullPath, 'utf-8');
      }
    }
    res.json({ files: result });
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distPath = path.join(process.cwd(), 'dist');
    app.use(express.static(distPath));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distPath, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://localhost:${PORT}`);
  });
}

startServer();
