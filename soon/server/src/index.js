import { env } from './config/env.js';
import { getDb } from './db/database.js';
import { createApp } from './app.js';

// Initialize SQLite schema & idempotent heritage seed data on startup
getDb();

const app = createApp();
app.listen(env.port, () => {
  console.log(`Virsa 3D Server listening on http://localhost:${env.port} (${env.nodeEnv})`);
});
