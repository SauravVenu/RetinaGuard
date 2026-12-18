# RetinaGuard — Vercel Frontend Deployment Guide

This guide covers deploying the RetinaGuard Next.js 14 frontend (`frontend/`) on **Vercel** with a same-origin API proxy to the FastAPI backend on Render.

> **Important:** RetinaGuard is an educational and research screening prototype, not a clinically validated diagnostic system. Never expose backend secrets or internal backend URLs via `NEXT_PUBLIC_*` environment variables.

---

## 1. Same-Origin API Proxy Architecture

In production, all browser requests from the Next.js frontend target relative paths under `/api/backend/*`:

```text
Browser (https://<app>.vercel.app)
  └─ fetch("/api/backend/auth/login", { credentials: "include", headers: { "X-Requested-With": "RetinaGuard-Web" } })
       └─ Next.js rewrite (frontend/next.config.mjs)
            └─ ${BACKEND_INTERNAL_URL}/auth/login  (FastAPI on Render)
```

### Why this architecture is used
- **Same-origin cookies:** FastAPI issues `rg_access_token` as `HttpOnly; Secure; SameSite=Lax; Path=/`. Because the browser communicates solely with the Vercel origin, `SameSite=Lax` works reliably across all browsers (including Safari ITP) without weakening cookie flags or introducing `localStorage` tokens.
- **No exposed backend URL:** `BACKEND_INTERNAL_URL` is a **server-side only** environment variable consumed by `frontend/next.config.mjs` `rewrites()`. It is never embedded in client-side JavaScript bundles.
- **CSRF protection preserved:** Every authenticated request continues to send `X-Requested-With: RetinaGuard-Web`, enforced by FastAPI on cookie-authenticated mutations.
- **Local development preserved:** When `NODE_ENV !== "production"`, `frontend/src/services/api.ts` continues to target `NEXT_PUBLIC_API_URL` (default `http://127.0.0.1:8000`), and `/api/backend/:path*` also rewrites to `http://127.0.0.1:8000` by default.

---

## 2. Vercel Project Settings & Environment Variables

- **Root Directory:** `frontend`
- **Framework Preset:** `Next.js` (Next.js 14.2.x)
- **Build Command:** `npm run build`
- **Install Command:** `npm install`

### Environment Variables

| Variable | Scope | Where to Set | Required in Production? | Safe to Expose Publicly? |
|---|---|---|---|---|
| `BACKEND_INTERNAL_URL` | **Server-side only** | Vercel Dashboard (Production / Preview) | **Yes** (`https://<render-service>.onrender.com`) | **No** — never prefix with `NEXT_PUBLIC_` |
| `NEXT_PUBLIC_API_URL` | Local dev only | Local `.env` (`http://127.0.0.1:8000`) | **No** (ignored in production builds) | Localhost dev only |

**Never set on Vercel:** `DATABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `RETINAGUARD_JWT_SECRET`, or `RETINAGUARD_CHECKPOINT_SHA256` — all remain strictly on the Render backend.

---

## 3. Production Security Headers

`frontend/next.config.mjs` disables `X-Powered-By` (`poweredByHeader: false`) and attaches security headers to all non-proxy routes (`/((?!api/backend/).*)`):
- `X-Content-Type-Options: nosniff`
- `X-Frame-Options: DENY`
- `Referrer-Policy: strict-origin-when-cross-origin`
- `Permissions-Policy: camera=(), microphone=(), geolocation=()`
- `Strict-Transport-Security: max-age=31536000; includeSubDomains` (production HTTPS only)

`/api/backend/*` responses keep FastAPI's own security headers without duplication.

---

## 4. Known Limitations

1. **Cold starts & proxy timeouts:** Free-tier backend services (e.g., Render Free) sleep after 15 minutes of inactivity; the first proxied request after sleep may take 20–45 seconds while the backend starts and verifies the EfficientNet-B0 checkpoint.
2. **Large image uploads:** FastAPI enforces a 15 MB image upload cap, while Vercel Hobby routing/proxy limits may constrain very large multi-megabyte request payloads. Standard compressed retinal fundus PNG/JPEG files (<4 MB) are recommended on free tiers.
3. **Content-Security-Policy (CSP):** Intentionally omitted for now so Next.js 14 inline hydration scripts, `data:image/png;base64,...` Grad-CAM overlays, client-side `jsPDF` `blob:` downloads, and Supabase short-lived signed image URLs are not broken. A nonce-based CSP can be added in a future hardening pass.
