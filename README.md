# ollamaMQ

`ollamaMQ` is a high-performance, asynchronous message queue dispatcher and load balancer designed to sit in front of one or more [Ollama](https://ollama.ai/) or [LM Studio](https://lmstudio.ai/) API instances. It acts as a smart proxy that queues incoming requests from multiple users and dispatches them in parallel to multiple backends using a fair-share round-robin scheduler with least-connections load balancing.

![Rust](https://img.shields.io/badge/rust-2024-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Ollama](https://img.shields.io/badge/Ollama-Proxy-7ed321.svg)

## 🚀 Features

- **Multi-Backend Load Balancing**: Distribute requests across multiple Ollama or LM Studio instances using a **Least Connections + Round Robin** strategy. Automatically detects backend API type (Ollama `/api/*` vs OpenAI `/v1/*`) and routes each request only to a compatible backend — even when a specific model is requested, so an Ollama-family call never reaches an LM Studio server that merely lists the same model.
- **Model-Aware Routing**: Automatically identifies the requested model from the request body and routes it only to backends that list that model. Among those, selection is load-aware: first to backends where the model is already loaded and ready (Ollama `/api/ps`, LM Studio loaded instances; vLLM-style backends that don't report loaded state count as ready when they list the model), then to cold backends with nothing loaded, and only as a last resort to a backend that would have to evict a different loaded model — so a request for `qwen3.8-27b` goes to the server that has it in GPU memory instead of making a busy server with another model load it. Name matching is deterministic and bounded — exact, `:tag`/case-insensitive, or publisher-/quant-suffixed variants of the same id (`qwen3.8-27b` reaches `unsloth/qwen3.8-27b@q8_0`) — but never arbitrary substrings (so it will not be routed to an unrelated `...-abliterated` build).
- **Smart Model Matching**: Robust matching that handles common variations like `:latest` tags and case-insensitivity. For example, a request for `llama3` will correctly match `llama3:latest` on the backend.
- **Model Control**: Load and unload models on connected backends (Ollama and LM Studio 0.3.6+) directly from the TUI (`L`/`U`) or the admin HTTP API — without touching the backend servers themselves.
- **Parallel Processing**: Unlike basic proxies, `ollamaMQ` can process multiple requests simultaneously (one per available backend), significantly increasing throughput for multiple users.
- **Aggregated Model Listings**: `GET /api/tags` and `GET /v1/models` are answered by the proxy from **every** compatible backend at once, not routed to one of them. Each backend's own listing is merged (so per-model metadata like `size`, `digest` and `details` is preserved exactly as that backend reported it) and deduplicated by name/id. Clients therefore see everything the proxy can route to, and the list no longer changes from one poll to the next depending on which backend happened to answer.
- **Backend Health Checks**: Automatically monitors backend status every 10 seconds. All backends are probed **concurrently**, each request bounded by its own 5-second timeout, so one unresponsive backend can't hold up everyone else's status. Probes cover both API type (Ollama vs OpenAI) and the list of currently available models (via `/api/tags` and `/v1/models`). Endpoints a backend rejects are remembered and skipped until re-checked, so incompatible backends don't spam warnings. Offline instances are temporarily skipped and marked in the TUI.
- **Fail-Fast for Unsatisfiable Requests**: If no online backend can ever serve a queued request (wrong API family or model absent everywhere), it is answered with `503` after `stuck_timeout` seconds instead of hanging forever. Requests merely waiting for a busy or loading backend are unaffected.
- **Backend Cooldown and Requeue**: When an inference call fails with a 5xx or a connection error (not a timeout), the backend rests for `settings.backend_cooldown_secs` seconds (default 5), doubling with each failure in a row up to 12x, and the request goes back to the front of its user's queue, at most twice. A backend that fails fast (a dead runner, or a host that just went down) would otherwise always look free and take every waiting request before the next health probe. A health probe that sees the backend come back online ends the cooldown.
- **Per-Model Concurrency Limits**: Each model entry's `max_concurrent_requests` caps how many in-flight requests one backend may serve for that model, bounded globally by `settings.max_concurrent_per_backend`; when that setting is omitted, the default is derived from the highest configured `max_concurrent_requests` across all model entries (so a per-model limit of N isn't silently capped at 1), falling back to 1 — the historical one-request-per-backend behavior — when no models are configured. Set it explicitly to let a single backend handle several requests at once. The limit is keyed on the model's base name, so it applies no matter how the client spells it — `qwen3.8-27b`, `qwen/qwen3.8-27b` and `unsloth/qwen3.8-27b@q8_0` all draw on the same budget as the configured entry.
- **Metadata Reads Never Queue**: `/`, `/api/tags`, `/api/ps`, `/api/version`, `/api/show`, `/v1/models` and `/v1/models/{model}` don't run inference, so they neither wait for a free backend slot nor occupy one — a chat UI polling `/api/tags` on a timer is answered immediately instead of queueing behind a multi-minute generation (or a model load) with the default `max_concurrent_per_backend: 1`.
- **Per-User Queuing**: Each user (identified by the `X-User-ID` header) has their own FIFO queue, capped at 100 waiting requests — beyond that the proxy answers `429` rather than growing the queue.
- **Bounded Memory**: A queued request holds its whole body until a backend takes it, so bodies are capped two ways: `settings.max_body_bytes` per request (default 64 MiB, `413` beyond it) and `settings.max_queued_bytes` across all queues at once (default 512 MiB, `503` beyond it). A request is always admitted when the queues are empty, so an oversized body can never lock the proxy out of making progress. `/api/blobs/{digest}` keeps a separate 1 GiB allowance for model-layer uploads.
- **Fair-Share Scheduling**: Prevents any single user from monopolizing all available backends. A user's turn is decided by their **recent** load: every dispatched request adds to a score that halves every 5 minutes, so a long-idle user isn't punished for past traffic and a newcomer can't monopolize the proxy while "catching up". Requests are charged when dispatched regardless of outcome, so a client whose requests always fail or disconnect can't keep jumping the queue.
- **Transparent Header Forwarding**: Full support for all HTTP headers (including `X-User-ID`) passed to and from the backend, ensuring compatibility with tools like **Claude Code**.
- **VIP & Boost Modes**: Absolute priority (VIP) or increased frequency (Boost) for specific users. VIP, Boost and blocked users/IPs are saved and restored on restart.
- **Web Dashboard**: The same live view in your browser at `/ui` — backends, users, queues and activity, with VIP/Boost/block controls. Optional (`--no-webui`).
- **Real-Time TUI Dashboard**: Monitor backend health, active requests, queue depths, and throughput in real-time.
- **OpenAI Compatibility**: Supports standard OpenAI-compatible endpoints.
- **Async Architecture**: Built on `tokio` and `axum` for high concurrency.

![ollamaMQ TUI Dashboard](demo.gif)

## 🛠️ Installation

Ensure you have [Rust](https://rustup.rs/) (2024 edition or later) and [Ollama](https://ollama.ai/) installed.

### Option 1: Install via Cargo (Recommended)

```bash
cargo install ollamaMQ
```

### Option 2: From Source

1. Clone the repository:

   ```bash
   git clone https://github.com/Chleba/ollamaMQ.git
   cd ollamaMQ
   ```

2. Build and install locally:
   ```bash
   cargo install --path .
   ```

## 🏃 Usage

### Docker Installation

#### Using Docker Compose (Recommended)

1. Ensure Docker and Docker Compose are installed.
2. Start your local Ollama instance (defaulting to `localhost:11434`).
3. Run:
   ```bash
   docker compose up -d
   ```

   This pulls the published `chlebon/ollamamq` image — nothing is compiled on your machine. To build from your checkout instead (for development), add the build file:
   ```bash
   docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build
   ```
   or `docker build -t chlebon/ollamamq .` for the plain CLI.

#### Using Docker CLI

Run the published image:

```bash
docker run -d \
  --name ollamamq \
  -p 11435:11435 \
  -v ollamamq_data:/data \
  --restart unless-stopped \
  chlebon/ollamamq
```

### API Proxying

Point your LLM clients to the `ollamaMQ` port (`11435`) and include the `X-User-ID` header.

#### Supported Endpoints:

- `GET /health` (Internal health check)
- `GET /` (Backend Status)
- `POST /api/generate`
- `POST /api/chat`
- `POST /api/embed`
- `POST /api/embeddings`
- `GET /api/tags` (answered by the proxy — merged from all Ollama-compatible backends; decision-model backends contribute their model *names*, never a live listing, since they implement no `/api/*` route)
- `POST /api/show`
- `POST /api/create`
- `POST /api/copy`
- `DELETE /api/delete`
- `POST /api/pull`
- `POST /api/push`
- `GET/HEAD/POST /api/blobs/{digest}`
- `GET /api/ps`
- `GET /api/version`
- `POST /v1/chat/completions` (OpenAI Compatible)
- `POST /v1/completions` (OpenAI Compatible)
- `POST /v1/embeddings` (OpenAI Compatible)
- `GET /v1/models` (OpenAI Compatible — answered by the proxy, merged from all backends that can list models, and always answered in OpenAI's `data`/`id` envelope regardless of which backend answered first)
- `GET /v1/models/{model}` (OpenAI Compatible)
- `POST /v1/systemone` (System One decision models — CLM, Laya, Kev; routed to those backends **only**)


#### Example (cURL):

```bash
curl -X POST http://localhost:11435/api/chat \
  -H "X-User-ID: developer-1" \
  -d '{
    "model": "qwen3.5:35b",
    "messages": [{"role": "user", "content": "Explain quantum computing."}],
    "stream": true
  }'
```

#### Decision-model backends (System One)

A third backend family: "decision model" servers — `clm-serve` ([CLM](https://github.com/Contrastive-LM/CLM)), `laya-serve` ([Laya](https://github.com/NandhaKishorM/laya)), `kev.serve` ([Kev](https://github.com/jaredpalmer/kev)) — which answer `POST /v1/systemone` with typed decisions (`choice` / `score` / `noul`) instead of text. The body is passed through byte-for-byte (never parsed), and it goes **only** to backends of this family: these servers implement **no `/api/*` route at all**, so `/api/chat`, `/api/tags` and `/v1/chat/completions` are never sent to them, and they never answer a route their family cannot serve — such a request is refused, not misrouted. Only `/v1/systemone` is proxied; `/v1/rank` and Kev's `/v1/systemone/permute|separate` are not.

- **Detection** — a backend answering `GET /v1/models` with `{"models":[{"name":…}]}` (CLM, Kev) is identified as System One; a 2xx `GET /health` marks a backend online when nothing else identifies it. Laya exposes no listing endpoint and therefore cannot be positively detected — pin it with `kind: systemone` on the backend entry. Auth on all three is `Authorization: Bearer <key>`, which is exactly what the existing `token:` key already sends (`CLM_API_KEY` / `LAYA_API_KEY` / `KEV_API_KEY`).
- **Model names** — CLM and Kev are listed by the probe automatically. A Laya server has nothing to list, so its checkpoints must be declared under `models:`: there, a `models:` entry makes a name **routable**, not merely pinned, and a `models:` entry with no `backends:` selector is admitted on *every* backend — use an explicit selector as soon as you run more than one backend.
- **Listings** — decision-model names appear in the aggregated `GET /v1/models` **and** `GET /api/tags` even though only `/v1/systemone` can serve them. That is deliberate: ollamaMQ aggregates one namespace and routes by capability. `/v1/models` always answers in OpenAI's `data`/`id`, `/api/tags` always in Ollama's `models`/`name`; names for a backend that cannot list anything are synthesised from proxy state and appended after the live entries, so real metadata (`size`, `digest`, `description`) always wins.
- **Model control is not available** for this family — see [Model Control](#model-control-admin-api).
- ⚠️ **`laya-serve` binds `0.0.0.0:8000` and `clm-serve` binds `0.0.0.0:8700` open by default** — anyone on the LAN can run inference against them. Bind them to loopback or set their API key. `kev.serve` binds `127.0.0.1:8008`.
- `clm-serve` needs a separate vLLM pooling encoder (default `http://127.0.0.1:8090/v1/embeddings`) and answers `502` while that is down. That is CLM replying, not ollamaMQ declaring the backend dead.

```bash
curl -X POST http://localhost:11435/v1/systemone \
  -H "X-User-ID: developer-1" \
  -d '{"model": "clm-latest", "state": "billed twice, refund please or we cancel",
       "questions": {"refund": {"type": "noul", "instructions": "Is a refund justified?"}}}'
```

### Client Identification

Each client gets its own queue, named by the first of these that is present:

1. the `X-User-ID` header;
2. the `X-OpenWebUI-User-Name` header — [Open WebUI](https://openwebui.com) sends it (with the logged-in user's name, e.g. from your SSO) when you set `ENABLE_FORWARD_USER_INFO_HEADERS=true`;
3. otherwise `anonymous (<client>)`, taken from the `User-Agent` (for example `anonymous (curl)`), so scripts and monitoring pollers show up separately instead of as one `anonymous`.

The **Last IP** shown for a user and used by "Block IP" is the TCP peer address. Behind a reverse proxy or a Docker bridge that is the proxy's address, not the client's. If every request reaches ollamaMQ through a proxy **you** control and that proxy sets `X-Forwarded-For` (or `X-Real-IP`), start ollamaMQ with `--trust-forwarded-for` (or `TRUST_FORWARDED_FOR=true`) to use the original client address instead. Leave it off otherwise: those headers are client-controlled, so a client that can reach ollamaMQ directly could forge an address and slip past an IP block.

### Model Control (Admin API)

Models can be loaded and unloaded on connected backends without touching the backend servers. Supported backends:

- **Ollama** — no dedicated endpoint exists; loading is a `POST /api/generate` with an empty prompt (the scheduler loads the model and returns immediately), unloading is the same call with `keep_alive: 0`.
- **LM Studio 0.3.6+** — the native `POST /api/v1/models/load` / `POST /api/v1/models/unload` endpoints (unload targets a specific loaded instance). Older LM Studio versions are detected and a friendly error points at the `lms load`/`lms unload` CLI.
- Plain OpenAI backends (vLLM, etc.) have no control API and are rejected with a clear error.
- **System One decision-model servers (CLM, Laya, Kev)** have no model-control API either — no load/unload, no `keep_alive`, not even `/api/ps`. Residency is configured on the server itself (e.g. `LAYA_PRELOAD`, `LAYA_MAX_LOADED`), so a `models:` entry for these backends only makes the name routable and pins it; it never starts a load.

All three endpoints are served by the proxy itself (they are never proxied to a backend) and are protected by the same optional `OLLAMA_MQ_API_KEY` auth as the proxy routes.

#### `GET /admin/models`

Per-backend inventory: index, URL, online status, detected API type, LM Studio flag, active request count, available models, currently loaded models, and any in-flight control operation.

```bash
curl -s http://localhost:11435/admin/models | python3 -m json.tool
```

#### `POST /admin/models/load` and `POST /admin/models/unload`

Body:

```json
{ "backend": 0, "model": "llama3", "num_ctx": 16384, "keep_alive": 3600, "identifier": "big-ctx" }
```

`backend` accepts:

- a **numeric index** (0-based, in the order of `--backend-urls`),
- a **URL** (exact or substring match), or
- `"any"` — the proxy picks a suitable online, idle backend (for load: the first backend where the model resolves; for unload: the first backend that actually has it loaded).

`model` is resolved against each backend's model list: exact match, then `:latest`/case-insensitive, then a *unique* substring (admin ops only). Ambiguous names are rejected — the proxy never guesses.

Optional fields (load only):

- `num_ctx` — max context window, sent as Ollama `options.num_ctx` or LM Studio `context_length` (omitted = backend default).
- `keep_alive` — overrides `--load-keep-alive` (seconds) for this load. `-1` = keep forever.
- `identifier` — free-form label shown with the operation in the TUI and API responses.

Responses:

| Status | Meaning |
| ------ | ------- |
| `202`  | Accepted — the operation started in the background (response body contains the canonical model name and the backend URL). |
| `400`  | Bad request — empty model, backend offline, unsupported backend type, or unloading a model that is not loaded. |
| `404`  | Unknown backend, model not found on the backend, or no suitable backend for `"any"`. |
| `409`  | Conflict — another control operation is already in flight on that backend, or the backend is busy with active requests. |

```bash
# Load (llama3 resolves to llama3:latest)
curl -s -X POST http://localhost:11435/admin/models/load \
  -H "Content-Type: application/json" \
  -d '{"backend": 0, "model": "llama3"}'

# Unload by URL (frees GPU memory on Ollama)
curl -s -X POST http://localhost:11435/admin/models/unload \
  -H "Content-Type: application/json" \
  -d '{"backend": "http://10.0.0.2:11434", "model": "qwen2.5:7b"}'

# Let the proxy pick a backend
curl -s -X POST http://localhost:11435/admin/models/load \
  -H "Content-Type: application/json" \
  -d '{"backend": "any", "model": "llama3:latest"}'

# With API-key auth enabled
curl -s http://localhost:11435/admin/models -H "Authorization: Bearer supersecret"
```

**Note:** Ollama keeps a model loaded for `keep_alive` seconds only (its own default is 5 minutes). A control "load" sends the `--load-keep-alive` value (default 24 h) so the model actually stays resident; an "unload" sends `keep_alive: 0`.

### Web Dashboard

Open `http://localhost:11435/ui` (use your host and port). It mirrors the TUI: Backend Instances, Active Users, Queue Status and Blocked Items, refreshing every couple of seconds, with the same keys — `h`/`l`/`Tab` switch panel, `j`/`k` (or the arrows) move, `Space`/`Enter` expand a backend's models, `p` VIP, `b` Boost, `x` block user, `X` block IP, `u` unblock. Click a row to select it.

It is served by the proxy itself (a single embedded page — nothing extra to install or build) and backed by:

- `GET /admin/state` — users, backends and recent activity as JSON (request and response bodies are never included)
- `POST /admin/users/{id}/{vip|boost|block|unblock}` and `POST /admin/ips/{ip}/{block|unblock}` — the actions
- `GET /icon.svg` — the dashboard icon

These `/admin/*` routes use the same optional API-key auth (see Security) as the rest of the admin API; the page asks for the key when one is configured. `/ui` and `/icon.svg` themselves are public. **Without an API key, anyone who can reach the port can block users**, so set `OLLAMA_MQ_API_KEY` (or keep the port private) if that matters.

To turn it off, as you would with `--no-tui`: pass `--no-webui`, set `NO_WEBUI=true`, or set `webui: false` under `settings:` in `appconf.yaml`. The page and the dashboard-only admin routes then return 404.

### Logging

`ollamaMQ` uses [`tracing`](https://docs.rs/tracing) and behaves differently depending on the mode:

- **TUI mode** (default, interactive terminal): Logs are written to the `ollamamq.log` file in the current working directory. This keeps the terminal clear for the dashboard. Default level is `info`.
- **`--no-tui` mode** (Docker/CI/service): Logs are written to **stderr** at a default level of `debug`, so you can see everything — backend health checks, per-request routing, backend detection, and errors. This is ideal for capturing output via the systemd journal, Docker, or piping to a file.

Override the level at any time with the standard `RUST_LOG` environment variable:

```bash
# Most verbose (all debug detail)
RUST_LOG=debug ollamaMQ --no-tui

# Quieter (info + errors only)
RUST_LOG=info ollamaMQ --no-tui
```

### Running as a systemd Service

To run `ollamaMQ` as a background service with full log visibility in the journal:

1. Copy the provided service file to your system's unit directory:

   ```bash
   sudo cp ollamamq.service /etc/systemd/system/
   ```

2. Edit the file and set the correct `ExecStart` path to your installed binary (e.g. `~/.cargo/bin/ollamaMQ`) and your backend URLs:

   ```ini
   ExecStart=/usr/local/bin/ollamaMQ --no-tui --port 11435 --backend-urls http://localhost:11434
   ```

   > **Note:** If you installed `ollamaMQ` with `cargo install`, the binary is at `~/.cargo/bin/ollamaMQ`, **not** `/usr/local/bin/ollamaMQ`. Point `ExecStart` at the real path, or create a symlink so the default path works:
   >
   > ```bash
   > # Find the real path
   > which ollamaMQ
   >
   > # Option A: edit ExecStart to use the real path
   > # Option B: symlink it to the expected location
   > sudo ln -s "$HOME/.cargo/bin/ollamaMQ" /usr/local/bin/ollamaMQ
   > ```

3. Reload systemd, then enable and start the service:

   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable --now ollamamq
   ```

4. Follow the logs in real time via the journal:

   ```bash
   journalctl -u ollamamq -f
   ```

   Or show the most recent 100 lines:

   ```bash
   journalctl -u ollamamq -n 100
   ```

Because `--no-tui` defaults to `debug` logging on stderr, **all** dispatcher events (backend health, request routing, errors) are captured in the journal — no separate log file needed.

## ⚙️ Configuration (`appconf.yaml`)

Everything about your `ollamaMQ` instance lives in one YAML file with three sections: **backends** (what to connect to), **settings** (runtime options) and **models** (which models to load where). The default path is `appconf.yaml` in the working directory; override it with `-c/--model-config`. A missing file is fine — defaults apply.

```yaml
# --- Backends: every Ollama / LM Studio / OpenAI-compatible server you want to use
backends:
  - http://10.137.1.1:11434      # plain URL — no auth
  - url: http://10.137.1.2:1234   # object form adds an optional API token,
    token: "some-api-key"         # sent as `Authorization: Bearer <token>`
  - url: http://10.137.1.3:8000   # and can pin the API family for a backend
    kind: systemone               # nothing can detect (a Laya-style server)

# --- Runtime settings (all optional — defaults shown)
settings:
  port: 11435                  # proxy listen port (default 11435)
  host: 127.0.0.1              # bind interface; use 0.0.0.0 for LAN/Docker access (default 127.0.0.1)
  timeout: 300                 # per-request timeout in seconds (default 300)
  load_keep_alive: 86400       # how long model-control loads stay resident; -1 = forever (default 86400)
  allow_all_routes: false      # also proxy non-standard endpoints as fallback (default false)
  webui: true                  # serve the web dashboard at /ui (default true; --no-webui or NO_WEBUI=true also disable it)
  stuck_timeout: 60            # fail-fast 503 after N s when no backend can ever serve a queued request (default 60)
  max_concurrent_per_backend: 1  # global cap of in-flight requests per backend; raise to let one backend handle
                                 # several at once. When omitted, the default is derived from the highest configured
                                 # models[].max_concurrent_requests (1 if no models are set), so a per-model limit
                                 # isn't silently capped at 1.
                                 # Metadata reads (/api/tags, /api/ps, /api/show, /v1/models, ...) are exempt: they
                                 # neither wait for a slot nor take one.
  max_body_bytes: 67108864       # largest request body accepted, 413 beyond it (default 64 MiB).
                                 # /api/blobs/{digest} keeps its own 1 GiB allowance.
  max_queued_bytes: 536870912    # total bytes of request bodies waiting in all queues, 503 beyond it
                                 # (default 512 MiB); a request is always admitted when the queues are empty
  backend_cooldown_secs: 5       # rest after a failed inference call (5xx or connection error), doubling per
                                 # failure in a row up to 12x; the request is requeued, at most twice (default 5)
  request_log_path: ollamamq-requests.jsonl   # request/response JSONL log file (default shown)
  request_log_max_bytes: 10485760             # rotate when the file exceeds this (default 10 MiB)
  request_log_max_files: 5                    # rotated files kept as .0 .1 ... (default 5)
  log_content_limit: 65536                    # max body bytes captured per record, min 1024 (default 64 KiB)

# --- Models to load on startup / reload, via the model-control logic
models:
  - name: "gpt-oss:120b"        # model name as the backend knows it
    identifier: "my-gpt"        # label attached to this entry's load op (TUI / admin API)
    max_ctx: 128000             # context window — Ollama num_ctx / LM Studio context_length
    keep_alive: 86400           # seconds the model stays resident after load (Ollama; -1 = forever)
    max_concurrent_requests: 3  # in-flight requests allowed for this model on one backend (default 1)
    backends:                   # which backends to load it on — every backend whose URL contains the string is
                                #   targeted, so `- :11434` covers all backends on that port. A non-empty list also
                                #   PINS routing for this model (see below); omitted/empty = any suitable backend
      - http://10.137.1.1:11434
```

> **Upgrading:** `max_body_bytes` replaces a flat 1 GiB limit that applied to every route. If you push bodies larger than 64 MiB through anything other than `/api/blobs/{digest}`, raise it.

**How it's applied:**

- `backends` and `settings` are read at **startup only** — restart to change them.
- A backend's optional `token` is sent as `Authorization: Bearer <token>` on every request the proxy makes to that backend — proxied inference, model listings/metadata reads, health probes and model load/unload. It's meant for backends behind an authenticated reverse proxy (LM Studio, vLLM, …). Client credentials are for proxy-level authentication and never reach the backend: when a token is configured it always wins — any client `Authorization` header is replaced and any client `X-Api-Key` header is stripped; without a configured token the client's own `Authorization`/`X-Api-Key` headers are forwarded untouched.
- `models` is applied automatically at startup (once backend probes have run) and re-applied any time you press **`r`** in the TUI. Application is additive: each target endpoint is checked live first (Ollama `/api/ps`, LM Studio loaded instances), so models already resident there — e.g. still loaded from an earlier run because of long `keep_alive` — are skipped instead of being loaded twice; everything else gets a load started. It never unloads anything, and loads for the same backend run one at a time (backends reject parallel control ops). Every attempt, including skips, is reported in the TUI Logs panel (`⟳ CTL`) and in the log output.
- A backend won't accept a load while it is serving requests, so each entry **waits for that backend to go idle** (up to 5 minutes) before loading. Without this, restarting the proxy under live traffic meant every configured model was refused on the spot and never retried — leaving models unloaded, or loaded with the wrong `max_ctx`.
- Explicit CLI flags override file values when given (e.g. `--backend-urls` over `backends`, `--port`/`--host`/`--timeout` over `settings`).
- A non-empty `models[].backends` list also **pins routing**: requests for that model are only sent to the listed backends (case-insensitive substring URL match, the same rule as load targeting) and never to other suitable ones. If none of the pinned backends is online/eligible, the request fails with HTTP 503 after `stuck_timeout` (error: `no configured backend available for model '<model>'`) instead of being routed elsewhere. If `backends` is empty/omitted, or the model is not in the config at all, the existing behavior applies — any online backend that lists the model may serve it.
- A `models:` entry does two things: it **loads** the model where the backend supports control, and it makes the name **routable** on the selected backends even where nothing can list it. The second half is the only way to reach a decision-model server with no listing endpoint (Laya), and it applies to backends without model control as well — for them the entry names and pins, it does not load.

See [`appconf.yaml.example`](appconf.yaml.example) for a fully commented template.

## Request logging

Every proxied request (`IN`) and upstream response (`OUT`) is written as JSON lines to `settings.request_log_path` (default `ollamamq-requests.jsonl`). Each line is one JSON object:

| field | meaning |
| --- | --- |
| `ts` | unix time in milliseconds |
| `dir` | `IN` (proxied request) or `OUT` (upstream response) |
| `user` | client address |
| `model` | model name, when resolvable (otherwise null) |
| `backend` | upstream backend URL (may be null; `<all backends>` for aggregated model listings) |
| `method` | HTTP method |
| `path` | request path |
| `status` | response status code (responses only) |
| `bytes` | total body size in bytes |
| `content_type` | body content type |
| `content` | body preview, truncated to `log_content_limit` with a `...[truncated: N bytes total]` marker |

**Rotation:** when the file exceeds `request_log_max_bytes` it is renamed to `.0` (existing `.0` → `.1`, etc.), at most `request_log_max_files` rotated files are kept and the oldest is deleted. The current file size is re-read at startup, so sizing/rotation survives restarts.

**TUI:** the bottom "Requests" panel shows these newest-first with a one-line content preview; press **Enter** on a row for the full-content detail view (`j`/`k` or `PgUp`/`PgDn` scroll, `q`/`Esc`/`Enter` close).

> **Note:** request/response headers are deliberately **not** logged — this keeps API keys out of the file.

## 🐳 Docker

### Docker Compose

The included `docker-compose.yml` provides a ready-to-use configuration:

```yaml
services:
  ollamamq:
    image: chlebon/ollamamq:latest
    container_name: ollamamq
    ports:
      - "11435:11435"
    environment:
      # URLs of backend servers (Ollama, LM Studio, etc.)
      - BACKEND_URLS=http://host.docker.internal:11434,http://host.docker.internal:1234
      - PORT=11435
      - TIMEOUT=300
      - RUST_LOG=info
    command: ["--no-tui"]
    volumes:
      - ollamamq_data:/data
    extra_hosts:
      - "host.docker.internal:host-gateway"
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "wget", "--no-verbose", "--tries=1", "--spider", "http://127.0.0.1:11435/health"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 10s

volumes:
  ollamamq_data:
```

**Note for Linux Users:**
When running in Docker on Linux to access a host-based Ollama:

1.  **Listen on all interfaces:** Ollama must be configured to listen on `0.0.0.0`. You can do this by setting `export OLLAMA_HOST=0.0.0.0` before starting the Ollama service (or editing the systemd unit file).
2.  **Firewall:** Ensure your firewall (e.g., `ufw`) allows traffic from the Docker bridge (usually `172.17.0.1/16`) to port `11434`.
3.  **Host Gateway:** The `extra_hosts` setting in `docker-compose.yml` maps `host.docker.internal` to your host's IP address.

### Dockerfile

The Dockerfile uses a multi-stage build:

- **Build stage**: Uses `rust:1.97-alpine` (pinned) to compile the release binary
- **Runtime stage**: Uses `alpine:3.20` with `ca-certificates` and `libgcc` for a minimal footprint (~10MB)

### Persistent Data

ollamaMQ keeps its state in its working directory. The Docker image runs from `/data`, which is a volume:

| File | Contents |
| ---- | -------- |
| `blocked_items.json` | Blocked users and IPs, plus the VIP and boosted user — restored on startup |
| `ollamamq-requests.jsonl` | Request/response log (see [Request logging](#request-logging)) |
| `appconf.yaml` | Optional configuration (see Configuration) |

`docker-compose.yml` mounts the named volume `ollamamq_data` there, so these survive restarts and re-creates (image upgrades, `docker compose up -d --build`). With `docker run`, add `-v ollamamq_data:/data`. When you run the binary directly, the files live in the current directory.

### Environment Variables

| Variable       | Description                                        | Default                  |
| -------------- | -------------------------------------------------- | ------------------------ |
| `BACKEND_URLS` | URLs of the backend servers (Ollama, LM Studio, …) | `http://localhost:11434` |
| `OLLAMA_URLS`  | Legacy alias for `BACKEND_URLS` (used only when `BACKEND_URLS` is unset) | — |
| `PORT`        | Port for ollamaMQ to listen on | `11435`                  |
| `HOST`        | Host/interface to bind to      | `0.0.0.0`                |
| `TIMEOUT`     | Request timeout in seconds     | `300`                    |
| `OLLAMA_MQ_API_KEY` | Optional API key; enables auth when set | *(unset — auth disabled)* |
| `NO_WEBUI`    | Set to `true` to disable the web dashboard | *(unset — dashboard enabled)* |
| `TRUST_FORWARDED_FOR` | Set to `true` to take client addresses from `X-Forwarded-For` / `X-Real-IP` (only behind a proxy you control) | *(unset — use the TCP peer)* |

### 🔒 Security (Optional API-Key Auth)

By default, `ollamaMQ` only listens on loopback (`127.0.0.1`), so it is only reachable from the local machine. If you expose it to the network with `--host 0.0.0.0`, set the `OLLAMA_MQ_API_KEY` environment variable to a secret key to protect the proxy. Auth is **opt-in**: if the variable is unset or empty, behavior is unchanged and no key is required.

When a key is set, every request **except `/health`** must present it via one of two headers:

- `Authorization: Bearer <key>`
- `X-API-Key: <key>`

Requests with a missing or wrong key get `401 Unauthorized` (`{"error":"unauthorized"}`). The `/health` endpoint always stays unauthenticated so health checks and Docker healthchecks keep working.

```bash
# Enable auth
OLLAMA_MQ_API_KEY=supersecret ollamaMQ --no-tui

# Call the API with the key (either header works)
curl -X POST http://localhost:11435/api/chat \
  -H "Authorization: Bearer supersecret" \
  -H "X-User-ID: developer-1" \
  -d '{"model": "llama3", "messages": [{"role": "user", "content": "Hi"}]}'

# ...or with X-API-Key
curl http://localhost:11435/api/tags -H "X-API-Key: supersecret"

# /health never requires a key
curl http://localhost:11435/health
```

In Docker, just pass the variable through — the binary reads it directly from the environment:

```bash
docker run -d --name ollamamq -p 11435:11435 \
  -e OLLAMA_MQ_API_KEY=supersecret \
  chlebon/ollamamq
```

### Port Configuration

- **11435**: The proxy port that clients connect to (exposed by default)
- **11434**: The Ollama server port (internal, not exposed)

To change the proxy port, use the `PORT` environment variable:

```bash
docker run -d \
  --name ollamamq \
  -p 8080:8080 \
  -e PORT=8080 \
  chlebon/ollamamq
```

## 📦 Publishing to Docker Hub

Pushing a version tag (`v*`) publishes the image automatically via `.github/workflows/docker-publish.yml` (it needs the repository secrets `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN`).

To publish by hand, use the `publish-docker.sh` script. It reads the version from `Cargo.toml`, builds the multi-arch image (`linux/amd64` + `linux/arm64`, same as CI) tagged `v<version>` and `latest`, shows the exact build/push commands and asks for confirmation before pushing anything:

```bash
./publish-docker.sh
```

The script relies on an existing `docker login`. Alternatively, export `DOCKERHUB_USERNAME` and `DOCKERHUB_TOKEN` (a Docker Hub access token) before running it — the token is piped to `docker login --password-stdin` and is never stored by the script.

## 🧪 Development

### Stress Testing

You can use the provided `test_dispatcher.sh` script to simulate multiple users and verify the dispatcher's behavior under load:

```bash
./test_dispatcher.sh
```

![ollamaMQ Stress Test](demo-test.gif)

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details (if applicable).
