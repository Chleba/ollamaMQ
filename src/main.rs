use axum::{
    Router,
    extract::{Request, State},
    http::StatusCode,
    middleware::{self, Next},
    response::Response,
    routing::{any, get, post},
};
use clap::Parser;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use tokio::sync::Notify;
use tracing::info;
use tracing_subscriber::EnvFilter;

mod config;
mod control;
mod dispatcher;
mod lock;
mod reqlog;
mod tui;
mod webui;

use crate::control::{admin_model_load, admin_model_unload, admin_models_state};
use crate::dispatcher::{AppState, proxy_handler, run_worker};
use crate::lock::LockExt;
use crate::webui::{admin_ip_action, admin_state, admin_user_action, icon, ui_page};

use std::io::IsTerminal;

/// True when the environment variable is set to a truthy value (`1`, `true`,
/// `yes`, `on`; case-insensitive).
fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| {
        matches!(v.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on")
    })
}

#[derive(Parser, Debug)]
#[command(author, version, about, long_about = None)]
struct Args {
    /// Port to listen on (overrides appconf.yaml `settings.port`)
    #[arg(short, long)]
    port: Option<u16>,

    /// Host/interface to bind to (overrides appconf.yaml `settings.host`)
    #[arg(short = 'H', long)]
    host: Option<String>,

    /// Backend server URLs (e.g., Ollama, LM Studio) — comma-separated list.
    /// Overrides appconf.yaml `backends`.
    #[arg(
        short,
        long,
        value_delimiter = ',',
        alias = "ollama-urls"
    )]
    backend_urls: Option<Vec<String>>,

    /// Request timeout in seconds (overrides appconf.yaml `settings.timeout`)
    #[arg(short, long)]
    timeout: Option<u64>,

    /// Disable TUI dashboard
    #[arg(long)]
    no_tui: bool,

    /// Disable the web dashboard (`/ui` and its admin API). Also disabled by
    /// NO_WEBUI=true or appconf.yaml `settings.webui: false`.
    #[arg(long)]
    no_webui: bool,

    /// Allow all routes (enable fallback proxy; overrides
    /// appconf.yaml `settings.allow_all_routes`)
    #[arg(long, default_value_t = false)]
    allow_all_routes: bool,

    /// How long (seconds) models stay loaded after a model-control "load"
    /// request (sent as Ollama `keep_alive`; LM Studio loads are unaffected
    /// beyond its own TTL). Ollama's own default is only 5 minutes.
    /// Overrides appconf.yaml `settings.load_keep_alive`.
    #[arg(long)]
    load_keep_alive: Option<i64>,

    /// Take the client address from `X-Forwarded-For` / `X-Real-IP` instead of
    /// the TCP peer (also enabled by TRUST_FORWARDED_FOR=true). Only safe when
    /// every request reaches ollamaMQ through a proxy you control; otherwise a
    /// client can spoof its address and slip past IP blocks.
    #[arg(long, default_value_t = false)]
    trust_forwarded_for: bool,

    /// Path to the central configuration file: backends, settings and the
    /// models to load onto them. Applied at startup; reload with 'r' in the TUI.
    #[arg(short = 'c', long, default_value = config::DEFAULT_CONFIG_FILE)]
    model_config: String,
}

struct TuiState {
    visible: bool,
    toggle_notify: Arc<Notify>,
}

/// Constant-time string comparison to avoid timing side-channels when checking API keys.
fn constant_time_eq(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Build the 401 response with JSON content type and a Bearer challenge hint.
fn unauthorized_response() -> Response {
    Response::builder()
        .status(StatusCode::UNAUTHORIZED)
        .header("content-type", "application/json")
        .header("www-authenticate", "Bearer")
        .body(axum::body::Body::from("{\"error\":\"unauthorized\"}"))
        .unwrap()
}

/// Optional API-key auth middleware. If no key is configured (state is None),
/// all requests pass through untouched.
async fn auth_middleware(
    State(api_key): State<Option<String>>,
    request: Request,
    next: Next,
) -> Response {
    let Some(expected) = api_key else {
        return next.run(request).await;
    };

    let headers = request.headers();
    let provided = headers
        .get("x-api-key")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.to_string())
        .or_else(|| {
            headers
                .get("authorization")
                .and_then(|v| v.to_str().ok())
                // Auth-scheme is case-insensitive per RFC 7235; "Bearer " is 7 ASCII bytes.
                .and_then(|v| {
                    if v.len() > 7 && v.get(..7)?.eq_ignore_ascii_case("Bearer ") {
                        Some(v[7..].to_string())
                    } else {
                        None
                    }
                })
        });

    let provided = match provided {
        Some(p) => p,
        None => return unauthorized_response(),
    };

    if constant_time_eq(&provided, &expected) {
        next.run(request).await
    } else {
        unauthorized_response()
    }
}

/// Normalize a backend URL from the CLI or config: strip trailing slashes
/// and add `http://` when no scheme is given.
fn normalize_backend_url(url: String) -> String {
    let trimmed = url.trim_end_matches('/').to_string();
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        format!("http://{}", trimmed)
    } else {
        trimmed
    }
}

#[tokio::main]
async fn main() {
    let args = Args::parse();

    // Central config file: backends, settings and models. CLI flags win
    // whenever they are explicitly given; a missing file is fine (defaults).
    let file_cfg = match config::load_config(&args.model_config) {
        Ok(cfg) => cfg,
        Err(e) => {
            if !e.contains("No such file") && std::path::Path::new(&args.model_config).exists() {
                eprintln!("Warning: {}", e);
            }
            info!("No model config loaded from '{}': {}", args.model_config, e);
            config::AppConfig::default()
        }
    };

    let port = args.port.or(file_cfg.settings.port).unwrap_or(11435);
    let host = args
        .host
        .or(file_cfg.settings.host)
        .unwrap_or_else(|| "127.0.0.1".to_string());
    let timeout = args.timeout.or(file_cfg.settings.timeout).unwrap_or(300);
    let load_keep_alive = args
        .load_keep_alive
        .or(file_cfg.settings.load_keep_alive)
        .unwrap_or(86400);
    let stuck_timeout = file_cfg.settings.stuck_timeout.unwrap_or(60);
    // Default the global per-backend cap to the highest configured per-model
    // concurrency so `max_concurrent_requests: N` isn't silently capped at 1
    // when `settings.max_concurrent_per_backend` is omitted.
    let max_concurrent_per_backend = file_cfg
        .settings
        .max_concurrent_per_backend
        .unwrap_or_else(|| {
            file_cfg
                .models
                .iter()
                .map(|m| m.max_concurrent_requests)
                .max()
                .unwrap_or(1)
        });
    let request_log_path = file_cfg
        .settings
        .request_log_path
        .clone()
        .unwrap_or_else(|| "ollamamq-requests.jsonl".to_string());
    let request_log_max_bytes = file_cfg.settings.request_log_max_bytes.unwrap_or(10 * 1024 * 1024);
    let request_log_max_files = file_cfg.settings.request_log_max_files.unwrap_or(5);
    let log_content_limit = file_cfg
        .settings
        .log_content_limit
        .map(|v| v.max(1024))
        .unwrap_or(65_536);
    // Request bodies are buffered whole (a queued request may wait before a
    // backend takes it), so the body limit is a per-request memory commitment.
    // It used to be a flat 1 GiB on every route.
    let max_body_bytes = file_cfg.settings.max_body_bytes.unwrap_or(64 * 1024 * 1024);
    let max_queued_bytes = file_cfg
        .settings
        .max_queued_bytes
        .unwrap_or(512 * 1024 * 1024);
    let allow_all_routes =
        args.allow_all_routes || file_cfg.settings.allow_all_routes.unwrap_or(false);
    let use_webui =
        !args.no_webui && !env_flag("NO_WEBUI") && file_cfg.settings.webui.unwrap_or(true);

    // `kind:` per backend, in config order, collected before `file_cfg.backends`
    // is consumed below. Only the config file can carry one: `--backend-urls`
    // takes bare URLs, so those backends stay probe-classified (an empty slice
    // pins nothing).
    let backend_kinds: Vec<Option<String>> = if args.backend_urls.is_some() {
        Vec::new()
    } else {
        file_cfg.backends.iter().map(|b| b.kind.clone()).collect()
    };

    // (url, optional auth token) per backend. The CLI --backend-urls always
    // wins; tokens only come from appconf.yaml.
    let backends: Vec<(String, Option<String>)> = if let Some(urls) = args.backend_urls {
        urls.into_iter()
            .map(|u| (normalize_backend_url(u), None))
            .collect()
    } else if file_cfg.backends.is_empty() {
        vec![(
            normalize_backend_url("http://localhost:11434".to_string()),
            None,
        )]
    } else {
        file_cfg
            .backends
            .into_iter()
            .map(|b| (normalize_backend_url(b.url), b.token))
            .collect()
    };

    // Determine if we should run TUI
    let use_tui = !args.no_tui && std::io::stdout().is_terminal();

    // Keep the guard alive for the duration of main
    let _guard: Option<tracing_appender::non_blocking::WorkerGuard>;

    if use_tui {
        let file_appender = tracing_appender::rolling::never(".", "ollamamq.log");
        let (non_blocking, g) = tracing_appender::non_blocking(file_appender);
        _guard = Some(g);

        tracing_subscriber::fmt()
            .with_writer(non_blocking)
            .with_ansi(false)
            .with_env_filter(
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
            )
            .init();
    } else {
        _guard = None;
        tracing_subscriber::fmt()
            .with_env_filter(
                EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("debug")),
            )
            .init();
    }

    // Start the size-rotated request log; fall back to a no-op logger when
    // the path is unwritable. The writer task handle is kept alive for the
    // process lifetime (same pattern as `_guard` above).
    let (reqlog, _reqlog_guard) = match crate::reqlog::RequestLogger::start(
        request_log_path,
        request_log_max_bytes,
        request_log_max_files,
    ) {
        Ok(x) => x,
        Err(e) => {
            tracing::error!("request log disabled: {e}");
            (
                crate::reqlog::RequestLogger::disabled(),
                tokio::task::spawn(async {}),
            )
        }
    };

    let state = Arc::new(AppState::new(
        backends,
        timeout,
        load_keep_alive,
        stuck_timeout,
        max_concurrent_per_backend,
        args.model_config.clone(),
        file_cfg.models,
        reqlog,
        log_content_limit,
        max_queued_bytes,
    ));

    // Pin the `kind:`-configured API families now, BEFORE the health loop
    // starts: a Laya-style backend answers nothing that identifies it, so a
    // probe round running first would classify it `???` and leave it there for
    // a whole tick.
    state.apply_backend_kinds(&backend_kinds);
    if let Some(secs) = file_cfg.settings.backend_cooldown_secs {
        state.backend_cooldown_ms.store(
            secs.saturating_mul(1000),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    let trust_forwarded_for = args.trust_forwarded_for || env_flag("TRUST_FORWARDED_FOR");
    state
        .trust_forwarded_for
        .store(trust_forwarded_for, std::sync::atomic::Ordering::Relaxed);
    if trust_forwarded_for {
        info!("Trusting X-Forwarded-For / X-Real-IP for client addresses");
    }

    let worker_state = state.clone();
    tokio::spawn(async move {
        run_worker(worker_state).await;
    });

    // Apply appconf.yaml once backends have been probed by the health loop
    // (first probe round runs immediately; wait up to 30 s for it).
    {
        let st = state.clone();
        tokio::spawn(async move {
            if st.model_config.lock_or_recover().is_empty() {
                return;
            }
            for _ in 0..60 {
                let probed = {
                    let backends = st.backends.lock_or_recover();
                    // "Probed" means "answered at least one endpoint", not "has
                    // a non-empty family set". A System One backend is perfectly
                    // routable while answering nothing that used to classify a
                    // family, and a backend that answers nothing at all is never
                    // a load target either way — so insisting on
                    // `api_type != Unknown` made a CLM-only deployment sit out
                    // this whole 30 s loop before its model config was applied.
                    backends
                        .iter()
                        .all(|b| b.is_online || !b.api_type.is_empty())
                };
                if probed {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(500)).await;
            }
            let n = control::apply_model_config(&st);
            info!("Model config applied ({} entries)", n);
        });
    }

    // Optional API-key auth: enabled only when OLLAMA_MQ_API_KEY is set (non-empty).
    let api_key = std::env::var("OLLAMA_MQ_API_KEY")
        .ok()
        .filter(|k| !k.is_empty());

    let mut app = Router::new()
        // Ollama API Endpoints (Explicitly listed)
        .route("/", any(proxy_handler))
        .route("/api/generate", any(proxy_handler))
        .route("/api/chat", any(proxy_handler))
        .route("/api/embed", any(proxy_handler))
        .route("/api/embeddings", any(proxy_handler))
        .route("/api/tags", any(proxy_handler))
        .route("/api/show", any(proxy_handler))
        .route("/api/create", any(proxy_handler))
        .route("/api/copy", any(proxy_handler))
        .route("/api/delete", any(proxy_handler))
        .route("/api/pull", any(proxy_handler))
        .route("/api/push", any(proxy_handler))
        // Model-layer uploads are the one route that legitimately carries
        // hundreds of megabytes, so it keeps its own allowance. A route layer
        // sits inside the router-wide one below, so this value wins here.
        .route(
            "/api/blobs/{digest}",
            any(proxy_handler).layer(axum::extract::DefaultBodyLimit::max(
                dispatcher::BLOB_BODY_LIMIT,
            )),
        )
        .route("/api/ps", any(proxy_handler))
        .route("/api/version", any(proxy_handler))
        // OpenAI Compatible Endpoints
        .route("/v1/chat/completions", any(proxy_handler))
        .route("/v1/completions", any(proxy_handler))
        .route("/v1/embeddings", any(proxy_handler))
        .route("/v1/models", any(proxy_handler))
        .route("/v1/models/{model}", any(proxy_handler))
        // System One decision-model API (CLM / Laya / Kev). Pass-through like
        // every other proxy route — the body is never parsed — and the route
        // table routes it to a System One backend and nowhere else.
        .route("/v1/systemone", any(proxy_handler))
        // Local admin API (model load/unload control) — never proxied to
        // backends, protected by the same optional API-key auth.
        .route("/admin/models", get(admin_models_state))
        .route("/admin/models/load", post(admin_model_load))
        .route("/admin/models/unload", post(admin_model_unload));

    // Web dashboard data and user actions (the page itself is `/ui`), behind
    // the same optional API-key auth as the rest of the admin API.
    if use_webui {
        app = app
            .route("/admin/state", get(admin_state))
            .route("/admin/users/{id}/{action}", post(admin_user_action))
            .route("/admin/ips/{ip}/{action}", post(admin_ip_action));
    }

    // Optional fallback
    if allow_all_routes {
        app = app.fallback(proxy_handler);
    }

    // Protect all proxy routes (including the fallback) with optional API-key auth.
    // /health is registered separately below and stays unauthenticated.
    let app = app
        .layer(middleware::from_fn_with_state(api_key, auth_middleware))
        .layer(axum::extract::DefaultBodyLimit::max(max_body_bytes))
        .with_state(state.clone());

    let mut shell = Router::new().route("/health", get(|| async { "OK" }));
    if use_webui {
        // The page and icon are public; the page sends the API key (when one
        // is configured) with its `/admin/*` calls.
        shell = shell.route("/ui", get(ui_page)).route("/icon.svg", get(icon));
        info!("Web dashboard enabled at /ui");
    }
    let app = shell.merge(app).with_state(state.clone());

    let addr = format!("{}:{}", host, port);
    let listener = tokio::net::TcpListener::bind(&addr).await.unwrap();
    info!("Dispatcher running on http://{}", addr);

    if use_tui {
        let tui_state = Arc::new(Mutex::new(TuiState {
            visible: true,
            toggle_notify: Arc::new(Notify::new()),
        }));

        tokio::spawn(async move {
            axum::serve(
                listener,
                app.into_make_service_with_connect_info::<SocketAddr>(),
            )
            .await
            .unwrap();
        });

        // Run TUI on the main thread
        tui_loop(tui_state, state).await;
    } else {
        // Just run the server on the main thread
        axum::serve(
            listener,
            app.into_make_service_with_connect_info::<SocketAddr>(),
        )
        .await
        .unwrap();
    }
}

async fn tui_loop(tui_state: Arc<Mutex<TuiState>>, state: Arc<AppState>) {
    let mut dashboard = tui::TuiDashboard::new();
    let toggle_notify = Arc::new(tui_state.lock_or_recover().toggle_notify.clone());

    loop {
        let visible = {
            let tui_state = tui_state.lock_or_recover();
            tui_state.visible
        };

        if visible {
            match dashboard.run(&state) {
                Ok(continue_loop) => {
                    if !continue_loop {
                        return;
                    }
                }
                Err(e) => {
                    eprintln!("TUI error: {}", e);
                    return;
                }
            }
        } else {
            toggle_notify.notified().await;
        }
    }
}
