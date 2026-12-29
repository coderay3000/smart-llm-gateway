# SmartLLM Gateway

OpenAI-compatible, production-style LLM Gateway built with FastAPI, Redis, PostgreSQL, Scikit-learn, Prometheus metrics, Docker Compose, and a LangSmith-style HTML/CSS/JS observability console.

## Key Features

- **OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`)**: Drop-in replacement contract validated with Pydantic v2.
- **6-route Tiered Intent Router (`chat`, `code`, `math`, `reasoning`, `summary`, `creative`)**:
  - Layer 1: Deterministic regex rules (English + Hinglish).
  - Layer 2: Local `TF-IDF + LogisticRegression` classifier (`ml/router_model.joblib`).
  - Layer 3: Safe fallback to `reasoning` (long prompts) or `chat`.
- **Resilience Engine**: Shared `httpx.AsyncClient` connection pooling, typed error hierarchy (`retryable` vs non-retryable), exponential backoff with jitter, per-provider Circuit Breaker (`CLOSED -> OPEN -> HALF_OPEN`), and cross-provider auto-fallback (Groq <-> Gemini).
- **Redis Exact Cache & Atomic Rate Limiting**: SHA-256 canonical prompt cache with TTL plus Lua-script sliding-window per-client limiter (fail-open when Redis is unavailable).
- **API Key Auth**: SHA-256 hashed keys verified with constant-time `hmac.compare_digest` via `Authorization: Bearer` or `X-API-Key`.
- **PostgreSQL Audit Logs & Shadow Pricing**: Tracks every request, route layer, token usage, latency, fallback reason, and illustrative USD savings vs a flagship baseline.
- **Observability Console (`/dashboard/`)**: Built in pure HTML/CSS/JS with a LangSmith-inspired UI (Overview KPIs, route/provider charts, latency spark bars, searchable Trace Explorer, slide-over Trace Inspector Drawer, live Playground, Circuit Breaker status, Prometheus `/metrics` viewer, Light/Dark theme).

## Architecture

```mermaid
flowchart LR
  Client[Client / Playground UI] --> Auth[SHA-256 API Key Auth]
  Auth --> RL[Redis Lua Rate Limiter]
  RL --> Router[Tiered Router: Regex + TF-IDF]
  Router --> Cache{Redis Exact Cache}
  Cache -- Hit --> Out[Response + X-Request-ID]
  Cache -- Miss --> CB[Resilience: Backoff + Circuit Breaker]
  CB --> Primary[Primary Provider]
  CB -- 429 / Timeout / 5xx --> Fallback[Backup Provider]
  Primary --> Save[Cache + Postgres Log + Prometheus]
  Fallback --> Save
  Save --> Out
```

## Quick Start (Docker Compose)

1. Copy `.env.example` to `.env` and fill your free Groq/Gemini API keys, active model IDs, and `GATEWAY_API_KEYS`:

```env
GROQ_API_KEY=your_key
GROQ_MODEL=openai/gpt-oss-20b
GEMINI_API_KEY=your_key
GEMINI_MODEL=gemini-3.5-flash-lite
GATEWAY_API_KEYS=dev:sk-gw-local-dev-key,devpilot:sk-gw-devpilot-key
```

2. Build and start the stack (gateway maps host port `8001` -> container `8000`):

```powershell
docker compose up --build -d
docker compose ps
```

3. Open the endpoints:
   - **Observability Console (LangSmith-style UI):** `http://127.0.0.1:8001/dashboard/`
   - **Swagger OpenAPI Docs:** `http://127.0.0.1:8001/docs`
   - **Readiness Check:** `http://127.0.0.1:8001/health/ready`
   - **Prometheus Metrics:** `http://127.0.0.1:8001/metrics`

## Sample Request

```powershell
curl.exe -X POST http://127.0.0.1:8001/v1/chat/completions `
  -H "Authorization: Bearer sk-gw-local-dev-key" `
  -H "Content-Type: application/json" `
  -d "{\"model\":\"auto\",\"messages\":[{\"role\":\"user\",\"content\":\"Debug my slow SQL join query\"}]}"
```

Send the exact same request twice to verify Redis caching (`cache_hit: true` and `estimated_cost_usd: 0.0`).

## Local Development, Tests & ML Evaluation

```powershell
pip install -r requirements.txt
pip install pytest pytest-asyncio
python ml/train_router.py
python ml/evaluate.py
python -m pytest -v
```

### Verified Local Results

- **Automated tests:** `36 passed, 0 failed` (`pytest`, fully mocked with zero live API quota spend).
- **ML Router (`ml/dataset.csv`, 210 samples across 6 classes):**
  - 5-fold CV macro F1: `0.658 (+/- 0.044)`
  - 20% holdout accuracy: `71.4%` (`0.714`)
  - Avg tiered routing latency: `16.6 ms/request` (`ml_confidence_threshold=0.55`; lowering `ML_CONFIDENCE_THRESHOLD` in `.env`, e.g. to `0.35`, reduces default fallbacks to `chat`).

### Optional Load Testing

```powershell
pip install locust
locust -f loadtest/locustfile.py --host http://127.0.0.1:8001
```

## Project Structure

```text
app/                FastAPI core, auth, cache, rate limiter, router, resilience, db, metrics
dashboard/          LangSmith-style HTML/CSS/JS observability console (index.html, styles.css, app.js)
ml/                 Balanced 6-route dataset, TF-IDF trainer, evaluation script, joblib model
tests/              36 pytest unit & end-to-end tests with in-memory fakes
loadtest/           Locust traffic script for cache/routing benchmarking
.github/workflows/  GitHub Actions CI (compile check, pytest, Docker build)
Dockerfile          Slim non-root Python 3.12 image
docker-compose.yml  Gateway + Redis 7 + PostgreSQL 16 orchestration
```

## Roadmap (v2)

- Semantic caching using embeddings (`pgvector` / Redis Stack)
- Streaming SSE responses (`stream: true`)
- Tune router confidence threshold & expand Hinglish/English evaluation dataset
- Dedicated Grafana dashboard provisioned from `/metrics`
