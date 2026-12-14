# Virsa 3D — Preserving Heritage

Full-stack Soon Valley Heritage Preservation, 3D Digital Twin, Education & Eco-Tourism platform built on **SSD (Software Systems Design & Secure Software Design)** principles.

## Run Locally

```powershell
# 1. Install dependencies (already installed)
npm.cmd run install:all

# 2. Build production frontend & start full-stack server on http://localhost:4000
npm.cmd run build
npm.cmd start

# Or run dev mode in two terminals:
npm.cmd run dev:server   # Express + SQLite API on :4000
npm.cmd run dev:client   # Vite React dev server on :5173
```

## Run Security & API Tests

```powershell
npm.cmd test
```

## Architecture & Security Highlights
- **Layered SSD Backend (`server/src/`)**: `config/` -> `db/` (`node:sqlite` WAL + prepared statements) -> `repositories/` -> `services/` -> `middleware/` -> `routes/`.
- **Zero-Vulnerability Controls**: Helmet CSP (`frame-src` allowlisting `https://abubakar-netizen.github.io`), strict CORS, rate limiting, Zod `.strict()` schema validation, `scrypt` per-user salted password hashing, `timingSafeEqual`, and HMAC-SHA256 `HttpOnly` session cookies.
- **Admin Credentials (Local Demo)**: `admin@virsa3d.pk` / `Virsa3D!SaltRange2026` (change via `ADMIN_SEED_EMAIL` and `ADMIN_SEED_PASSWORD` in `.env` before deploying).
