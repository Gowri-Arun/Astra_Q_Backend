# Deploying Astra-Q (Render free tier)

End-to-end walkthrough for deploying the backend (this repo) and the frontend (AstraQ_Frontend) on Render's free tier, with Firebase Spark and Neo4j AuraDB Free. Total cost: ₹0.

## 0. Prerequisites & credential hygiene

- Both repos pushed to GitHub.
- **Rotate the Firebase service-account key if it was ever in a working tree that got shared/zipped**: Firebase Console → Project settings → Service accounts → *Generate new private key*; then Google Cloud Console → IAM & Admin → Service Accounts → delete the old key id. Keep the JSON **outside** any repo.
- Base64-encode the key for Render:
  - PowerShell: `[Convert]::ToBase64String([IO.File]::ReadAllBytes("serviceAccountKey.json")) | Set-Clipboard`
  - bash: `base64 -w0 serviceAccountKey.json`
- Neo4j AuraDB Free instance created (console.neo4j.io) and the KG populated (`python kg_pipeline/populate_kg.py` locally against it).
- A Gemini API key (aistudio.google.com).

## 1. Backend — Render Web Service (Docker)

1. Render dashboard → **New → Web Service** → connect the `AstraQ_Backend` repo, branch `main`.
2. **Runtime:** Docker (the Dockerfile is at the repo root and honors Render's `$PORT`).
3. **Instance type:** Free. **Region:** Singapore (closest to India).
4. **Health check path:** `/health/ready`.
5. **Environment variables:**

   | Variable | Value |
   |---|---|
   | `FIREBASE_SERVICE_ACCOUNT_B64` | base64 of the (rotated) service-account JSON |
   | `GEMINI_API_KEY` | your key |
   | `GEMINI_MODELS` | `gemini-2.5-flash-lite,gemini-2.5-flash` (or newer) |
   | `NEO4J_URI` | `neo4j+s://<id>.databases.neo4j.io` |
   | `NEO4J_USERNAME` / `NEO4J_PASSWORD` | from the Aura console |
   | `ENABLE_KG` | `true` |
   | `AUTH_REQUIRED` | `true` |
   | `FRONTEND_ORIGINS` | `https://<your-frontend>.onrender.com` (set after step 2; comma-separate extras) |
   | `CHAT_RATE_LIMIT_PER_MINUTE` | `20` |
   | `LOG_FORMAT` | `json` |

6. Deploy. Verify `https://<backend>.onrender.com/health` shows `firebase: true, neo4j: true, faiss: true`.

## 2. Frontend — Render Static Site

1. **New → Static Site** → connect `AstraQ_Frontend`, branch `main`.
2. **Build command:** `npm ci && npm run build` · **Publish directory:** `dist`.
3. **Redirect/rewrite rule** (required for SPA routing): `/*` → `/index.html`, action **Rewrite**.
4. **Environment variables** (build-time):

   | Variable | Value |
   |---|---|
   | `VITE_API_BASE_URL` | `https://<backend>.onrender.com/api` |
   | `VITE_FIREBASE_API_KEY` … `VITE_FIREBASE_APP_ID` | from Firebase Console → Project settings → Web app config |

5. Deploy, note the site URL, then go back to the backend service and set `FRONTEND_ORIGINS` to it (exact origin, no trailing slash). Redeploy the backend.

## 3. Firebase console steps

- **Authentication → Settings → Authorized domains:** add `<your-frontend>.onrender.com` (without this, login fails with `auth/unauthorized-domain`).
- Email/Password provider enabled.

## 4. Post-deploy smoke checklist

- [ ] Sign up + log in on the production URL
- [ ] Chat: a KG question ("which products does INSAT-3D provide?") and a RAG question ("how does rainfall estimation work?") both answer with sources
- [ ] Response headers include `X-RateLimit-*`; no CORS errors in devtools
- [ ] `/explorer`, `/satellites`, `/search` load with real data
- [ ] Create a share link, open it in an incognito window
- [ ] After ~20 min idle, the first visit shows the "warming up" banner and then recovers

## Free-tier behavior & mitigations

| Reality | Mitigation |
|---|---|
| Backend sleeps after ~15 min idle → ~50 s cold start | The frontend pings `/health/ready` on load and shows a warm-up banner. Optional: enable the keep-alive workflow (`.github/workflows/keep-alive.yml` — uncomment the schedule and set `RENDER_URL`); note Render free gives 750 instance-hours/month, enough for one always-on service. |
| 512 MB RAM | Already engineered for: fastembed (no torch), no spaCy, lazy loading. Don't add torch-based deps to `requirements.txt`. |
| AuraDB Free pauses after ~3 idle days | Resume from console.neo4j.io. Until then KG chat falls back to RAG and KG pages show "unavailable". |
| Single instance | In-memory rate limit/cache are per-instance by design. Don't scale horizontally without swapping them for Redis. |

## Updating the deployment

- **Code:** push to `main` → Render auto-deploys (or use Manual Deploy).
- **Corpus/index:** rebuild locally (`python -m rag_pipeline.build_vector_index`), commit `rag_pipeline/faiss_store/`, push.
- **Knowledge graph:** run `kg_pipeline/populate_kg.py` locally against the Aura instance; no redeploy needed.
