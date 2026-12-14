import { createApp } from '../server/src/app.js';
import { getDb } from '../server/src/db/database.js';

getDb();
const app = createApp();

export default app;
