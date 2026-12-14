//! Model control: manually load/unload models on connected backends.
//!
//! Backend contracts (verified against upstream sources/docs):
//!
//! * **Ollama** has no dedicated load/unload endpoint. Loading is
//!   `POST /api/generate` with an empty prompt (the model is scheduled into
//!   memory and an empty response is returned immediately). Unloading is the
//!   same endpoint with `keep_alive: 0` (the response carries
//!   `done_reason: "unload"`). Models only stay resident for the request's
//!   `keep_alive` (server default 5m), so explicit loads send a long
//!   `keep_alive` (configurable via `--load-keep-alive`).
//! * **LM Studio** (0.3.6+, beta REST API): `POST /api/v1/models/load` with
//!   `{"model": "<key>"}` (synchronous, blocks until loaded), and
//!   `POST /api/v1/models/unload` with `{"instance_id": "<id>"}` where the
//!   instance id comes from `GET /api/v1/models` -> `loaded_instances[].id`.

use crate::dispatcher::{
    ApiFamily, ApiSet, AppState, BackendApiType, BackendStatus, LmModelInfo, smart_model_match_one,
};
use crate::lock::LockExt;
use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

/// How many finished control ops to remember for TUI feedback.
const MAX_HISTORY: usize = 20;

/// How long a finished op stays visible in the TUI.
pub const RESULT_VISIBLE: Duration = Duration::from_secs(10);

/// How long applying the model config waits for a backend to go idle before
/// attempting the load anyway.
///
/// `start_model_control` refuses to load while a backend has requests in
/// flight — loading can evict the model those requests are using. Config apply
/// runs at startup and on TUI 'r', so on a proxy restarted under live traffic
/// every entry used to be rejected on the spot and never retried: the
/// configured models, and in particular their `max_ctx`, were silently never
/// applied. Waiting for the in-flight requests to drain fixes that; the bound
/// keeps a permanently busy backend from parking the task forever.
const CONFIG_APPLY_IDLE_WAIT: Duration = Duration::from_secs(300);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlAction {
    Load,
    Unload,
}

impl ControlAction {
    pub fn label(self) -> &'static str {
        match self {
            ControlAction::Load => "load",
            ControlAction::Unload => "unload",
        }
    }

    /// Present-participle form for UI text ("loading llama3…").
    pub fn verb(self) -> &'static str {
        match self {
            ControlAction::Load => "loading",
            ControlAction::Unload => "unloading",
        }
    }
}

/// Extra options for a model-control "load" (from a profile or the admin
/// API). All fields optional; `None` falls back to existing defaults.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    /// Max context window: Ollama `options.num_ctx`, LM Studio
    /// `context_length`.
    pub num_ctx: Option<u64>,
    /// `keep_alive` override (seconds) for Ollama loads. `-1` keeps the
    /// model loaded indefinitely (Ollama semantics).
    pub keep_alive: Option<i64>,
    /// Free-form identifier/label shown with the op.
    pub identifier: Option<String>,
}

/// A model control operation currently running on a backend.
/// At most one operation per backend at a time.
#[derive(Clone, Debug)]
pub struct ControlOp {
    pub backend_idx: usize,
    pub action: ControlAction,
    /// Model name as typed by the user.
    pub requested: String,
    /// Resolved backend model name / key.
    pub canonical: String,
    /// Optional identifier/label attached to the op (e.g. from a profile).
    pub identifier: Option<String>,
    pub started: Instant,
}

/// Terminal record of a finished control op (kept for TUI feedback).
#[derive(Clone, Debug)]
pub struct ControlResult {
    pub backend_idx: usize,
    pub action: ControlAction,
    pub model: String,
    pub identifier: Option<String>,
    pub ok: bool,
    pub error: Option<String>,
    pub finished_at: Instant,
}

/// Outcome of probing a single backend. Shared by the periodic health loop
/// and the immediate re-probe that runs after a control op finishes.
pub struct BackendProbe {
    pub is_online: bool,
    pub api_type: BackendApiType,
    pub available_models: HashSet<String>,
    pub loaded_models: HashSet<String>,
    /// Actual context window per resident model (see
    /// `BackendStatus::loaded_ctx`). Empty when the backend doesn't report it.
    pub loaded_ctx: HashMap<String, u64>,
    /// True when the backend speaks the LM Studio native REST API.
    pub lmstudio: bool,
    /// LM Studio native model list (keys, display names, loaded instance ids).
    pub native_models: Vec<LmModelInfo>,
    /// Endpoints probed this round that the backend rejected (HTTP error, or
    /// 2xx with an error body instead of the expected payload). The caller
    /// should remember these and skip them on subsequent probes.
    pub bad_endpoints: HashSet<String>,
    /// Endpoints probed this round that answered successfully — any previous
    /// "bad" memory for these is stale and can be dropped.
    pub good_endpoints: HashSet<String>,
}

/// Per-request timeout for health probes.
///
/// Probes must NOT inherit the shared client's request timeout: that is sized
/// for inference (`settings.timeout`, 300 s by default), so a backend that
/// accepts connections but never answers would hold the health loop for
/// minutes per endpoint. A backend that cannot answer a metadata endpoint in
/// this long is effectively down, which is exactly what the probe records.
pub const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Probe one backend: online status, API type, available models, loaded
/// models, and (for LM Studio) the native model list.
///
/// `timeout` bounds every individual HTTP request made here (see
/// [`PROBE_TIMEOUT`]); it is a parameter so tests can drive it down.
///
/// `token`, when set, is sent as `Authorization: Bearer <token>` on every
/// request made here.
pub async fn probe_backend(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    skip: &HashSet<String>,
    timeout: Duration,
) -> BackendProbe {
    let mut is_online = false;
    let mut detected_type = BackendApiType::Unknown;
    let mut models = HashSet::new();
    let mut loaded = HashSet::new();
    let mut loaded_ctx: HashMap<String, u64> = HashMap::new();
    let mut lmstudio = false;
    let mut native_models: Vec<LmModelInfo> = Vec::new();
    let mut bad_endpoints: HashSet<String> = HashSet::new();
    let mut good_endpoints: HashSet<String> = HashSet::new();
    // Set when `/v1/models` answered in the System One envelope. Decisive:
    // those servers expose no `/api/*` route at all, so any other flavour bit
    // seen this round is a false tag (see the mask before `BackendProbe`).
    let mut systemone_listed = false;

    // Every request here carries the backend's configured token when one is set.
    let authed = |req: reqwest::RequestBuilder| match token {
        Some(t) => req.header("Authorization", format!("Bearer {}", t)),
        None => req,
    };

    // Probe Ollama API: /api/tags → expects {"models": [...]}
    if !skip.contains("/api/tags") {
        let check_url = format!("{}/api/tags", url);
        match authed(client.get(&check_url).timeout(timeout)).send().await {
            Ok(res) if res.status().is_success() => {
                is_online = true;
                let body = res.text().await.unwrap_or_default();
                match serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|j| j.get("models").and_then(|m| m.as_array()).cloned())
                {
                    Some(models_json) => {
                        detected_type = detected_type.merge(BackendApiType::Ollama);
                        good_endpoints.insert("/api/tags".to_string());
                        debug!("Backend {} confirmed Ollama API via /api/tags", url);
                        for m in models_json {
                            if let Some(name) = m.get("name").and_then(|n| n.as_str()) {
                                models.insert(name.to_string());
                            }
                        }
                    }
                    // 2xx but no models array: e.g. LM Studio answers unknown
                    // endpoints with a 200 + {"error": ...} body. Remember the
                    // endpoint instead of warning on every cycle.
                    None => {
                        bad_endpoints.insert("/api/tags".to_string());
                        debug!(
                            "Backend {} /api/tags has no 'models' array (not an Ollama endpoint). Body: {}",
                            url,
                            body.chars().take(200).collect::<String>()
                        );
                    }
                }
            }
            Ok(res) => {
                bad_endpoints.insert("/api/tags".to_string());
                debug!(
                    "Backend {} /api/tags returned status: {}",
                    url,
                    res.status()
                );
            }
            Err(e) => {
                // Connection-level failure: backend may be down; don't remember.
                debug!("Backend {} /api/tags error: {}", url, e);
            }
        }

        // Also check for loaded models via /api/ps if it was an Ollama-like response
        if is_online && !skip.contains("/api/ps") {
            let ps_url = format!("{}/api/ps", url);
            match authed(client.get(&ps_url).timeout(timeout)).send().await {
                Ok(res) if res.status().is_success() => {
                    let body = res.text().await.unwrap_or_default();
                    match serde_json::from_str::<serde_json::Value>(&body)
                        .ok()
                        .and_then(|j| j.get("models").and_then(|m| m.as_array()).cloned())
                    {
                        Some(models_json) => {
                            good_endpoints.insert("/api/ps".to_string());
                            for m in models_json {
                                if let Some(name) = m.get("name").and_then(|n| n.as_str()) {
                                    loaded.insert(name.to_string());
                                }
                                // Newer Ollama versions report the runner's
                                // actual context window here.
                                if let (Some(name), Some(ctx)) = (
                                    m.get("name").and_then(|n| n.as_str()),
                                    m.get("context_length").and_then(|c| c.as_u64()),
                                ) {
                                    loaded_ctx.insert(name.to_string(), ctx);
                                }
                            }
                        }
                        None => {
                            bad_endpoints.insert("/api/ps".to_string());
                            debug!("Backend {} /api/ps has no 'models' array", url);
                        }
                    }
                }
                Ok(res) => {
                    bad_endpoints.insert("/api/ps".to_string());
                    debug!("Backend {} /api/ps returned status: {}", url, res.status());
                }
                Err(e) => {
                    debug!("Backend {} /api/ps error: {}", url, e);
                }
            }
        }
    }

    // Probe `/v1/models`. TWO families answer this endpoint, in two different
    // envelopes, so both are read here:
    //  * OpenAI servers (LM Studio, vLLM, …): `{"data":[{"id":…}]}`
    //  * System One decision models (CLM, Kev, hosted Jev):
    //    `{"models":[{"name":…}]}` — verified live against `clm-serve`.
    // The shapes are mutually exclusive in practice; if a body somehow carries
    // both, `data` wins, because that is the contract a client on this route
    // expects and the OpenAI tag is the more specific claim.
    //
    // Reading the System One shape here is also what makes those model names
    // *routable*: `available_models` has exactly one writer (`apply_probe`) and
    // its inputs are this probe plus the names declared in appconf.yaml, so a
    // name NEITHER supplies is a name every request naming it gets a 503 for
    // (`model_routable` rejects the backend until `stuck_timeout`).
    if !skip.contains("/v1/models") {
        let check_url = format!("{}/v1/models", url);
        match authed(client.get(&check_url).timeout(timeout)).send().await {
            Ok(res) if res.status().is_success() => {
                is_online = true;
                let body = res.text().await.unwrap_or_default();
                let parsed = serde_json::from_str::<serde_json::Value>(&body).ok();
                let openai_data = parsed
                    .as_ref()
                    .and_then(|j| j.get("data").and_then(|d| d.as_array()).cloned());
                let systemone_models = parsed
                    .as_ref()
                    .and_then(|j| j.get("models").and_then(|m| m.as_array()).cloned());
                match (openai_data, systemone_models) {
                    (Some(data_json), _) => {
                        detected_type = detected_type.merge(BackendApiType::OpenAi);
                        good_endpoints.insert("/v1/models".to_string());
                        debug!("Backend {} confirmed OpenAI API via /v1/models", url);
                        for m in data_json {
                            if let Some(id) = m.get("id").and_then(|i| i.as_str()) {
                                models.insert(id.to_string());
                            }
                        }
                    }
                    // The System One envelope is *not* the OpenAI family:
                    // tagging CLM/Kev as OpenAI would put them in rotation for
                    // `/v1/chat/completions`, which they 404.
                    (None, Some(models_json)) => {
                        let names: Vec<String> = models_json
                            .iter()
                            .filter_map(|m| {
                                m.get("name").and_then(|n| n.as_str()).map(String::from)
                            })
                            .collect();
                        if names.is_empty() {
                            // A `models` array without `name` fields is neither
                            // envelope (LM Studio answers foreign endpoints
                            // with a 200 + error object): remember the endpoint.
                            bad_endpoints.insert("/v1/models".to_string());
                            debug!(
                                "Backend {} /v1/models has a 'models' array without 'name' fields (neither an OpenAI nor a System One endpoint). Body: {}",
                                url,
                                body.chars().take(200).collect::<String>()
                            );
                        } else {
                            detected_type = detected_type.merge(ApiSet::SYSTEMONE);
                            systemone_listed = true;
                            good_endpoints.insert("/v1/models".to_string());
                            debug!(
                                "Backend {} confirmed System One API via /v1/models ({} model(s))",
                                url,
                                names.len()
                            );
                            models.extend(names);
                        }
                    }
                    (None, None) => {
                        bad_endpoints.insert("/v1/models".to_string());
                        debug!(
                            "Backend {} /v1/models has no 'data' or 'models' array (not an OpenAI or System One endpoint). Body: {}",
                            url,
                            body.chars().take(200).collect::<String>()
                        );
                    }
                }
            }
            Ok(res) => {
                bad_endpoints.insert("/v1/models".to_string());
                debug!(
                    "Backend {} /v1/models returned status: {}",
                    url,
                    res.status()
                );
            }
            Err(e) => {
                debug!("Backend {} /v1/models error: {}", url, e);
            }
        }
    }

    // Probe LM Studio native API for loaded models + model metadata
    // (loaded_instances non-empty). LM-Studio-specific endpoint; Ollama and
    // generic OpenAI servers 404 it. The outcome is remembered so we stop
    // re-probing backends that don't have the endpoint.
    if !skip.contains("/api/v1/models") {
        match probe_lmstudio_native(client, url, token, timeout).await {
            NativeProbeOutcome::Found(ls_loaded, ls_native, ls_ctx) => {
                lmstudio = true;
                native_models = ls_native;
                loaded.extend(ls_loaded);
                for (k, v) in ls_ctx {
                    loaded_ctx.insert(k, v);
                }
                good_endpoints.insert("/api/v1/models".to_string());
            }
            NativeProbeOutcome::Rejected => {
                bad_endpoints.insert("/api/v1/models".to_string());
            }
            NativeProbeOutcome::Unknown => {}
        }
    }

    // Last thing that can establish LIVENESS: a server with no model-listing
    // endpoint at all. `laya.serve` is exactly that — it answers `/health` and
    // `/v1/systemone` and 404s `/api/tags`, `/v1/models` and even `/` — so
    // without this round it was recorded offline and never received the
    // requests it does serve.
    //
    // Liveness ONLY: the body is never inspected for family clues. `/health` is
    // a generic convention, so Laya's `{"status":"ok",...}` and CLM's
    // `{"ok":true,...}` prove the same thing and say nothing about which API to
    // route; a backend whose family matters but cannot be detected by a real
    // endpoint is pinned with `kind:` in appconf.yaml (see
    // `crate::config::Backend::kind`).
    //
    // Probe-internal on purpose: `/health` is NOT added to the proxy route
    // table, and ollamaMQ answers its own `/health` locally (main.rs).
    if !is_online && !skip.contains("/health") {
        let check_url = format!("{}/health", url);
        match authed(client.get(&check_url).timeout(timeout)).send().await {
            Ok(res) if res.status().is_success() => {
                is_online = true;
                good_endpoints.insert("/health".to_string());
                debug!(
                    "Backend {} is online via /health (no endpoint identified its API family)",
                    url
                );
            }
            Ok(res) => {
                bad_endpoints.insert("/health".to_string());
                debug!("Backend {} /health returned status: {}", url, res.status());
            }
            Err(e) => {
                debug!("Backend {} /health error: {}", url, e);
            }
        }
    }

    // Fallback: just check root if both specific probes failed
    if !is_online && !skip.contains("/") {
        let check_url = format!("{}/", url);
        match authed(client.get(&check_url).timeout(timeout)).send().await {
            Ok(res) if res.status().is_success() => {
                is_online = true;
                good_endpoints.insert("/".to_string());
            }
            Ok(res) => {
                bad_endpoints.insert("/".to_string());
                debug!("Backend {} / returned status: {}", url, res.status());
            }
            Err(e) => {
                debug!("Backend {} / error: {}", url, e);
            }
        }
    }

    // A System One model listing is positive identification of a server that
    // has no `/api/*` surface whatsoever, so the Ollama / OpenAI bits any other
    // probe merged this round were false positives (a proxy answering 200 with
    // a foreign body, a port that is really two servers, ...). Leaving them in
    // would put the backend in rotation for `/api/chat` and
    // `/v1/chat/completions`, which it can only reject. The `lmstudio` flag and
    // the native model list are separate observations and stay untouched.
    let detected_type = if systemone_listed {
        detected_type.intersection(ApiSet::SYSTEMONE)
    } else {
        detected_type
    };

    BackendProbe {
        is_online,
        api_type: detected_type,
        available_models: models,
        loaded_models: loaded,
        loaded_ctx,
        lmstudio,
        native_models,
        bad_endpoints,
        good_endpoints,
    }
}

/// Merge a fresh probe result into backend state, including endpoint memory:
/// endpoints that answered successfully clear their "bad" flag; rejected ones
/// are remembered so future probes skip them. Shared by the periodic health
/// loop and the one-shot re-probes after control ops / config apply.
///
/// This is the single admission rule for `available_models`, and it has TWO
/// inputs: what the probe discovered, plus what the operator declared for this
/// backend in `appconf.yaml` (`BackendStatus::declared_models`). The result is
/// their UNION — a name the probe cannot discover (Laya has no listing
/// endpoint) is still a name clients will send, and `model_routable` rejects
/// any backend that does not list it; conversely a declared entry never
/// removes a discovered one, so a backend's real listing always stays
/// authoritative for what it actually serves.
///
/// `api_type` follows the same "configuration outranks observation" rule: a
/// family pinned with `kind:` is re-asserted every round instead of being
/// overwritten by a probe that cannot see it.
pub fn apply_probe(b: &mut BackendStatus, probe: BackendProbe) {
    b.is_online = probe.is_online;
    if b.forced_api.is_empty() {
        b.api_type = probe.api_type;
    } else {
        b.api_type = b.forced_api;
    }
    let mut available = probe.available_models;
    available.extend(b.declared_models.iter().cloned());
    b.available_models = Arc::new(available);
    b.loaded_models = Arc::new(probe.loaded_models);
    // Loaded state is only KNOWN when the latest probe actually got data from
    // a loaded-models endpoint; otherwise "available" implies "ready".
    b.loaded_state_known = probe
        .good_endpoints
        .iter()
        .any(|e| e == "/api/ps" || e == "/api/v1/models");
    b.loaded_ctx = probe.loaded_ctx;
    b.lmstudio = probe.lmstudio;
    b.native_models = Arc::new(probe.native_models);
    for e in &probe.good_endpoints {
        b.known_bad_endpoints.remove(e);
    }
    b.known_bad_endpoints
        .extend(probe.bad_endpoints.iter().cloned());
}

/// Outcome of probing the LM Studio native model list. Distinguishes a real
/// "endpoint exists and answered" from "backend rejected it" (remember as bad)
/// from "couldn't tell" (connection error / unparseable — remember nothing).
enum NativeProbeOutcome {
    /// Endpoint exists; `(loaded_names, native_model_list, loaded_ctx)`.
    Found(HashSet<String>, Vec<LmModelInfo>, HashMap<String, u64>),
    /// Backend answered with an HTTP error — the endpoint doesn't exist here.
    Rejected,
    /// Connection-level failure or unparseable body — say nothing.
    Unknown,
}

/// Probe LM Studio's native `/api/v1/models` endpoint.
async fn probe_lmstudio_native(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    timeout: Duration,
) -> NativeProbeOutcome {
    let mut req = client
        .get(format!("{}/api/v1/models", url))
        .timeout(timeout);
    if let Some(t) = token {
        req = req.header("Authorization", format!("Bearer {}", t));
    }
    let res = match req.send().await {
        Ok(r) => r,
        Err(_) => return NativeProbeOutcome::Unknown,
    };
    if !res.status().is_success() {
        return NativeProbeOutcome::Rejected;
    }
    let body = match res.text().await.ok() {
        Some(b) => b,
        None => return NativeProbeOutcome::Unknown,
    };
    let json = match serde_json::from_str::<serde_json::Value>(&body).ok() {
        Some(j) => j,
        None => return NativeProbeOutcome::Unknown,
    };
    let models_json = match json.get("models").and_then(|m| m.as_array()) {
        Some(a) => a.clone(),
        None => return NativeProbeOutcome::Unknown,
    };

    let mut loaded = HashSet::new();
    let mut loaded_ctx: HashMap<String, u64> = HashMap::new();
    let mut native = Vec::new();
    for m in models_json {
        let key = m
            .get("key")
            .and_then(|k| k.as_str())
            .unwrap_or_default()
            .to_string();
        let display_name = m
            .get("display_name")
            .and_then(|d| d.as_str())
            .map(|s| s.to_string());
        let instances = m
            .get("loaded_instances")
            .and_then(|li| li.as_array())
            .cloned()
            .unwrap_or_default();
        let instance_ids: Vec<String> = instances
            .iter()
            .filter_map(|i| i.get("id").and_then(|v| v.as_str()).map(|s| s.to_string()))
            .collect();

        if !instance_ids.is_empty() {
            // Insert both "key" and instance "id" to maximize match coverage
            // with available_models.
            if !key.is_empty() {
                loaded.insert(key.clone());
            }
            for id in &instance_ids {
                loaded.insert(id.to_string());
            }
            // First loaded instance's actual context window (all instances of
            // a key share the load config in practice).
            let ctx = instances.iter().find_map(|i| {
                i.get("config")
                    .and_then(|c| c.get("context_length"))
                    .and_then(|v| v.as_u64())
            });
            if let Some(ctx) = ctx {
                let ctx_key = if key.is_empty() {
                    instance_ids[0].clone()
                } else {
                    key.clone()
                };
                loaded_ctx.insert(ctx_key, ctx);
            }
        }
        native.push(LmModelInfo {
            key: key.clone(),
            display_name,
            loaded_instance_ids: instance_ids,
        });
    }
    NativeProbeOutcome::Found(loaded, native, loaded_ctx)
}

pub fn resolve_model_name(b: &BackendStatus, requested: &str) -> Option<String> {
    let req = requested.trim();
    if req.is_empty() {
        return None;
    }

    // 1. Exact match
    if b.available_models.contains(req) {
        return Some(req.to_string());
    }

    // 2. Smart match (handles :latest tags and case), deterministic order
    let mut available: Vec<&String> = b.available_models.iter().collect();
    available.sort();
    if let Some(m) = available.iter().find(|m| smart_model_match_one(req, m)) {
        return Some((*m).clone());
    }

    // 3. Case-insensitive substring (user typed part of the backend name);
    //    only accept when exactly one model matches to avoid guessing.
    let req_low = req.to_lowercase();
    let subs: Vec<&String> = available
        .iter()
        .copied()
        .filter(|m| m.to_lowercase().contains(&req_low))
        .collect();
    if subs.len() == 1 {
        return Some(subs[0].clone());
    }

    // 4. LM Studio native list: key or display name (exact, then unique substring)
    if b.lmstudio {
        let mut native: Vec<&LmModelInfo> = b.native_models.iter().collect();
        native.sort_by(|a, c| a.key.cmp(&c.key));
        if let Some(m) = native.iter().find(|m| {
            m.key.eq_ignore_ascii_case(req)
                || m.display_name
                    .as_deref()
                    .map(|d| d.eq_ignore_ascii_case(req))
                    .unwrap_or(false)
        }) {
            return Some(m.key.clone());
        }
        let subs: Vec<&LmModelInfo> = native
            .iter()
            .copied()
            .filter(|m| {
                m.key.to_lowercase().contains(&req_low)
                    || m.display_name
                        .as_deref()
                        .map(|d| d.to_lowercase().contains(&req_low))
                        .unwrap_or(false)
            })
            .collect();
        if subs.len() == 1 {
            return Some(subs[0].key.clone());
        }
    }

    None
}

/// True when `name` resolves to a model that is already resident on backend
/// `b`, per its latest probe (`loaded_models`: Ollama `/api/ps`, LM Studio
/// loaded instances). Used when applying the model config so models still
/// loaded from an earlier ollamaMQ run (long keep_alive) are not loaded
/// twice. Unresolvable names return false — `start_model_control` reports
/// those as errors instead.
fn is_already_loaded(b: &BackendStatus, name: &str) -> bool {
    match resolve_model_name(b, name) {
        Some(canonical) => b
            .loaded_models
            .iter()
            .any(|m| smart_model_match_one(&canonical, m)),
        None => false,
    }
}

/// The actual context window of the resident instance of `name` on backend
/// `b`, when the backend reports one (Ollama `/api/ps` `context_length`;
/// LM Studio loaded-instance `config.context_length`). `None` when the model
/// isn't resident or the backend doesn't expose its context size.
fn resident_ctx(b: &BackendStatus, name: &str) -> Option<u64> {
    let canonical = resolve_model_name(b, name)?;
    b.loaded_models
        .iter()
        .find(|m| smart_model_match_one(&canonical, m))
        .and_then(|m| b.loaded_ctx.get(m))
        .or_else(|| b.loaded_ctx.get(&canonical))
        .copied()
}

/// Does this backend expose a model load/unload API?
///
/// A *containment* test, deliberately not set equality: `api_type` is a bitset
/// that probes merge, so a backend speaking Ollama's `/api/generate` keeps that
/// load path no matter which other families are later observed on it (e.g.
/// `Ollama|SystemOne`). Comparing the set for equality against `Ollama`/`Both`
/// would silently take model control away from any backend that gained a
/// second family. A SystemOne-only backend has no model-control API at all
/// (load is implicit there), so it stays `false`.
fn supports_control(b: &BackendStatus) -> bool {
    b.lmstudio || b.api_type.contains(ApiFamily::Ollama)
}

/// Resolve which backend indices a `appconf.yaml` entry targets: the listed
/// backend URLs (exact or substring match against configured backends), or
/// every backend when the list is empty ("any suitable").
fn config_targets(state: &AppState, cfg: &crate::config::ModelConfig) -> Vec<usize> {
    let urls: Vec<String> = state
        .backends
        .lock_or_recover()
        .iter()
        .map(|b| b.url.clone())
        .collect();
    config_target_indices(&urls, cfg)
}

/// `config_targets` on a bare URL list, so the selection can also be resolved
/// while the backend state is still being built (`AppState::new`, where the
/// declared model names per backend are derived). Kept separate from the
/// `AppState` entry point rather than duplicating the matching rules: load
/// targeting, request pinning and the declared-name set must agree.
fn config_target_indices(urls: &[String], cfg: &crate::config::ModelConfig) -> Vec<usize> {
    if cfg.backends.is_empty() {
        return (0..urls.len()).collect();
    }
    // Every backend matching a selector is a target, not just the first: an
    // entry like `- :11434` is meant to cover all the Ollama backends. Results
    // are deduped and keep configuration order, so overlapping selectors don't
    // queue the same model twice on one backend.
    let mut targets: Vec<usize> = Vec::new();
    for u in &cfg.backends {
        let u_low = u.trim_end_matches('/').to_lowercase();
        if u_low.is_empty() {
            continue; // an empty selector would match every backend
        }
        for (i, url) in urls.iter().enumerate() {
            if url.to_lowercase().contains(&u_low) && !targets.contains(&i) {
                targets.push(i);
            }
        }
    }
    targets
}

/// The model names each backend has DECLARED for it in `appconf.yaml`
/// `models:`, indexed like `urls`. One entry per backend, deduped, in config
/// order; empty for a backend nothing declares.
///
/// This is what makes a name routable on a backend that cannot list its own
/// models (`laya.serve` answers no listing endpoint, so `multilingual` is only
/// knowable from the config file). The selector is `config_targets`' — the
/// backends an entry loads a model onto are exactly the backends it declares it
/// for, so "declared" never means "guessed".
pub fn declared_models_for(
    urls: &[String],
    configs: &[crate::config::ModelConfig],
) -> Vec<Vec<String>> {
    let mut per_backend = vec![Vec::<String>::new(); urls.len()];
    for cfg in configs {
        for idx in config_target_indices(urls, cfg) {
            let names = &mut per_backend[idx];
            if !names.iter().any(|n| n == &cfg.name) {
                names.push(cfg.name.clone());
            }
        }
    }
    per_backend
}

/// Recompute the declared model names from the CURRENT `model_config` and admit
/// them into each backend's `available_models`.
///
/// Called after a config reload (`reload_model_config`), where the declared set
/// changed but the last probe has not run again yet; the next probe round
/// rebuilds `available_models` from scratch (discovered names union declared
/// names), so names removed from the file disappear then rather than being
/// tracked here.
///
/// Lock order: `model_config` is read and released BEFORE `backends` is taken
/// (model_config -> queues -> backends).
pub fn apply_declared_models(state: &AppState) {
    let configs = state.model_config.lock_or_recover().clone();
    let urls: Vec<String> = state
        .backends
        .lock_or_recover()
        .iter()
        .map(|b| b.url.clone())
        .collect();
    let declared = declared_models_for(&urls, &configs);
    let mut backends = state.backends.lock_or_recover();
    for (b, names) in backends.iter_mut().zip(declared) {
        if names.is_empty() {
            continue;
        }
        let mut available: HashSet<String> = b.available_models.iter().cloned().collect();
        let known = available.len();
        available.extend(names.iter().cloned());
        if available.len() != known {
            b.available_models = Arc::new(available);
        }
        b.declared_models = names;
    }
}

/// Wait until backend `idx` can accept a control op: no control op already in
/// flight, and no requests being served. Returns false when `deadline` passes
/// first (the caller then attempts anyway and reports the usual rejection).
///
/// Locks are taken one at a time, so this never nests `backends` inside
/// `control_ops`.
async fn wait_until_idle(state: &Arc<AppState>, idx: usize, deadline: Duration) -> bool {
    let started = Instant::now();
    loop {
        let control_busy = state.control_ops.lock_or_recover().contains_key(&idx);
        let serving = state
            .backends
            .lock_or_recover()
            .get(idx)
            .is_some_and(|b| b.active_requests > 0);
        if !control_busy && !serving {
            return true;
        }
        if started.elapsed() >= deadline {
            return false;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// Apply the current `appconf.yaml` contents: start a load for every model
/// entry on its target backends, except models that are already resident
/// there — each endpoint is checked live first, so models still loaded from
/// an earlier ollamaMQ run (long keep_alive) are skipped instead of being
/// loaded twice. A resident model whose context window differs from its
/// configured `max_ctx` is unloaded and reloaded with the configured value.
/// Loads for the same backend run sequentially (the backend
/// rejects parallel control ops); different backends proceed in parallel.
/// Returns the number of entries applied.
pub fn apply_model_config(state: &Arc<AppState>) -> usize {
    let configs = state.model_config.lock_or_recover().clone();
    if configs.is_empty() {
        return 0;
    }

    // Group model entries by backend so each backend loads one model at a time.
    let mut by_backend: std::collections::HashMap<usize, Vec<crate::config::ModelConfig>> =
        std::collections::HashMap::new();
    for cfg in configs {
        for idx in config_targets(state, &cfg) {
            by_backend.entry(idx).or_default().push(cfg.clone());
        }
    }

    let mut started = 0;
    for (backend_idx, cfgs) in by_backend {
        let st = state.clone();
        started += cfgs.len();
        tokio::spawn(async move {
            for cfg in cfgs {
                // Wait for an earlier control op to finish AND for in-flight
                // requests to drain — a load is refused while either is true.
                if !wait_until_idle(&st, backend_idx, CONFIG_APPLY_IDLE_WAIT).await {
                    warn!(
                        "load '{}': backend {} still busy after {}s; attempting anyway",
                        cfg.name,
                        backend_idx,
                        CONFIG_APPLY_IDLE_WAIT.as_secs()
                    );
                }

                // Check the endpoint live (the health loop only ticks every 10 s,
                // and a just-finished op's re-probe may still be in flight): if
                // the model is already resident — e.g. loaded by a previous
                // ollamaMQ run with long keep_alive — skip it instead of loading
                // it twice.
                let (url, token) = st
                    .backends
                    .lock_or_recover()
                    .get(backend_idx)
                    .map(|b| (b.url.clone(), b.token.clone()))
                    .unwrap_or_default();
                if !url.is_empty() {
                    let probe = probe_backend(
                        &st.client,
                        &url,
                        token.as_deref(),
                        &HashSet::new(),
                        PROBE_TIMEOUT,
                    )
                    .await;
                    let mut backends = st.backends.lock_or_recover();
                    if let Some(b) = backends.get_mut(backend_idx) {
                        apply_probe(b, probe);
                    }
                }

                let (resident, lmstudio, native_models, control_timeout) = {
                    let backends = st.backends.lock_or_recover();
                    let b = backends.get(backend_idx);
                    let resident =
                        b.is_some_and(|b| b.is_online && is_already_loaded(b, &cfg.name));
                    (
                        resident,
                        b.map(|b| b.lmstudio).unwrap_or(false),
                        b.map(|b| b.native_models.clone()).unwrap_or_default(),
                        Duration::from_secs(st.timeout.max(600)),
                    )
                };

                // A resident model is only "done" when it also runs with the
                // configured max_ctx. Models loaded by an earlier ollamaMQ
                // run, the backend's own UI, a JIT auto-load or a TUI load
                // (which sends no context) may have the wrong context window;
                // in that case unload and reload with the configured value
                // instead of skipping.
                if let Some(want) = cfg.max_ctx.filter(|_| resident) {
                    let actual = st
                        .backends
                        .lock_or_recover()
                        .get(backend_idx)
                        .and_then(|b| resident_ctx(b, &cfg.name));
                    match actual {
                        Some(a) if a == want => {}
                        Some(a) => {
                            warn!(
                                "load '{}': resident on {} with context {} != configured {}; reloading",
                                cfg.name, url, a, want
                            );
                            st.log_event(crate::dispatcher::LogEvent {
                                at: std::time::SystemTime::now(),
                                dir: "CTL",
                                user: "-".into(),
                                model: Some(cfg.name.clone()),
                                backend: None,
                                info: format!(
                                    "reloading '{}' on {}: context {} != configured {}",
                                    cfg.name, url, a, want
                                ),
                                content: None,
                            });
                            let token = st
                                .backends
                                .lock_or_recover()
                                .get(backend_idx)
                                .and_then(|b| b.token.clone());
                            let canonical = {
                                let backends = st.backends.lock_or_recover();
                                backends
                                    .get(backend_idx)
                                    .and_then(|b| resolve_model_name(b, &cfg.name))
                            };
                            if let Some(canonical) = canonical {
                                if let Err(e) = execute_unload(
                                    &st.client,
                                    &url,
                                    token.as_deref(),
                                    lmstudio,
                                    &canonical,
                                    control_timeout,
                                    &native_models,
                                )
                                .await
                                {
                                    warn!("unload of '{}' failed: {}", canonical, e);
                                }
                                // Give the backend a moment to release the model.
                                tokio::time::sleep(Duration::from_secs(1)).await;
                                let probe = probe_backend(
                                    &st.client,
                                    &url,
                                    token.as_deref(),
                                    &HashSet::new(),
                                    PROBE_TIMEOUT,
                                )
                                .await;
                                let mut backends = st.backends.lock_or_recover();
                                if let Some(b) = backends.get_mut(backend_idx) {
                                    apply_probe(b, probe);
                                }
                            }
                        }
                        None => {
                            // Backend doesn't report the resident context;
                            // keep the old skip behavior rather than flapping.
                        }
                    }
                }

                let skip = st
                    .backends
                    .lock_or_recover()
                    .get(backend_idx)
                    .filter(|b| b.is_online)
                    .is_some_and(|b| is_already_loaded(b, &cfg.name));
                if skip {
                    info!("load '{}' skipped: already loaded on {}", cfg.name, url);
                    st.log_event(crate::dispatcher::LogEvent {
                        at: std::time::SystemTime::now(),
                        dir: "CTL",
                        user: "-".into(),
                        model: Some(cfg.name.clone()),
                        backend: None,
                        info: format!("load '{}' skipped: already loaded on {}", cfg.name, url),
                        content: None,
                    });
                    continue;
                }

                let options = LoadOptions {
                    num_ctx: cfg.max_ctx,
                    keep_alive: cfg.keep_alive,
                    identifier: cfg.identifier.clone(),
                };
                let info = match start_model_control(
                    &st,
                    backend_idx,
                    ControlAction::Load,
                    cfg.name.clone(),
                    options,
                ) {
                    Ok(canonical) => format!("load '{}' started", canonical),
                    Err(e) => format!("load '{}' rejected: {}", cfg.name, e),
                };
                st.log_event(crate::dispatcher::LogEvent {
                    at: std::time::SystemTime::now(),
                    dir: "CTL",
                    user: "-".into(),
                    model: Some(cfg.name.clone()),
                    backend: None,
                    info,
                    content: None,
                });
            }
        });
    }
    started
}

/// Re-read the config file, swap in its `models` section, and apply it.
/// Returns the number of model entries in the new config. (Backends and
/// settings from the file are only read at startup.)
pub fn reload_model_config(state: &Arc<AppState>) -> Result<usize, String> {
    let configs = crate::config::load_config(&state.model_config_path)?.models;
    let n = configs.len();
    *state.model_limits.lock_or_recover() = crate::dispatcher::build_model_limits(&configs);
    *state.model_config.lock_or_recover() = configs;
    // The newly declared model names must become routable now, not at the next
    // health tick: until a probe runs again `available_models` still reflects
    // the previous file (see `apply_declared_models`).
    apply_declared_models(state);
    apply_model_config(state);
    Ok(n)
}

#[allow(clippy::too_many_arguments)]
async fn execute_load(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    lmstudio: bool,
    canonical: &str,
    control_timeout: Duration,
    load_keep_alive: i64,
    options: &LoadOptions,
) -> Result<(), String> {
    if lmstudio {
        let mut body = json!({ "model": canonical });
        if let Some(num_ctx) = options.num_ctx {
            body["context_length"] = json!(num_ctx);
        }
        let mut req = client
            .post(format!("{}/api/v1/models/load", url))
            .timeout(control_timeout)
            .json(&body);
        if let Some(t) = token {
            req = req.header("Authorization", format!("Bearer {}", t));
        }
        let res = req
            .send()
            .await
            .map_err(|e| format!("request failed: {}", e))?;
        if res.status().is_success() {
            let ok_body = res.text().await.unwrap_or_default();
            debug!("LM Studio load '{}' response: {}", canonical, ok_body);
            Ok(())
        } else if res.status() == StatusCode::NOT_FOUND {
            Err(format!(
                "backend {} has no /api/v1/models/load (LM Studio < 0.3.6?); load the model via the LM Studio app or `lms load`",
                url
            ))
        } else {
            Err(err_from_response(res).await)
        }
    } else {
        // Ollama: empty-prompt generate loads the model into memory.
        // An explicit long keep_alive makes the load "sticky" (Ollama's
        // default is only 5 minutes).
        let mut body = json!({
            "model": canonical,
            "stream": false,
            "keep_alive": options.keep_alive.unwrap_or(load_keep_alive),
        });
        if let Some(num_ctx) = options.num_ctx {
            body["options"] = json!({ "num_ctx": num_ctx });
        }
        let mut req = client
            .post(format!("{}/api/generate", url))
            .timeout(control_timeout)
            .json(&body);
        if let Some(t) = token {
            req = req.header("Authorization", format!("Bearer {}", t));
        }
        let res = req
            .send()
            .await
            .map_err(|e| format!("request failed: {}", e))?;
        if res.status().is_success() {
            let _ = res.text().await;
            Ok(())
        } else {
            Err(err_from_response(res).await)
        }
    }
}

async fn fetch_lmstudio_instance_id(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    canonical: &str,
    control_timeout: Duration,
) -> Result<String, String> {
    let mut req = client
        .get(format!("{}/api/v1/models", url))
        .timeout(control_timeout);
    if let Some(t) = token {
        req = req.header("Authorization", format!("Bearer {}", t));
    }
    let res = req
        .send()
        .await
        .map_err(|e| format!("request failed: {}", e))?;
    let body = res
        .text()
        .await
        .map_err(|e| format!("read failed: {}", e))?;
    let v: Value = serde_json::from_str(&body)
        .map_err(|e| format!("invalid /api/v1/models response: {}", e))?;
    let models = v
        .get("models")
        .and_then(|m| m.as_array())
        .ok_or_else(|| "invalid /api/v1/models response".to_string())?;
    let entry = models
        .iter()
        .find(|m| {
            let key = m.get("key").and_then(|k| k.as_str()).unwrap_or("");
            let id = m.get("id").and_then(|k| k.as_str()).unwrap_or("");
            key == canonical || id == canonical
        })
        .ok_or_else(|| format!("model '{}' not found in backend model list", canonical))?;
    entry
        .get("loaded_instances")
        .and_then(|li| li.as_array())
        .and_then(|arr| arr.iter().next())
        .and_then(|i| i.get("id").and_then(|v| v.as_str()))
        .map(|s| s.to_string())
        .ok_or_else(|| {
            format!(
                "model '{}' has no loaded instance on this backend",
                canonical
            )
        })
}

async fn execute_unload(
    client: &reqwest::Client,
    url: &str,
    token: Option<&str>,
    lmstudio: bool,
    canonical: &str,
    control_timeout: Duration,
    cached_native: &[LmModelInfo],
) -> Result<(), String> {
    if lmstudio {
        // Unload needs the loaded *instance id*. Use the health-check cache when
        // possible, otherwise fetch a fresh native listing.
        let instance_id = match cached_native
            .iter()
            .find(|m| m.key == canonical)
            .and_then(|m| m.loaded_instance_ids.first().cloned())
        {
            Some(id) => id,
            None => {
                fetch_lmstudio_instance_id(client, url, token, canonical, control_timeout).await?
            }
        };

        let body = json!({ "instance_id": instance_id });
        let mut req = client
            .post(format!("{}/api/v1/models/unload", url))
            .timeout(control_timeout)
            .json(&body);
        if let Some(t) = token {
            req = req.header("Authorization", format!("Bearer {}", t));
        }
        let res = req
            .send()
            .await
            .map_err(|e| format!("request failed: {}", e))?;
        if res.status().is_success() {
            let _ = res.text().await;
            Ok(())
        } else if res.status() == StatusCode::NOT_FOUND {
            Err(format!(
                "backend {} has no /api/v1/models/unload (LM Studio < 0.3.6?); unload the model via the LM Studio app or `lms unload`",
                url
            ))
        } else {
            Err(err_from_response(res).await)
        }
    } else {
        // Ollama: empty-prompt generate with keep_alive 0 expires the runner.
        let body = json!({
            "model": canonical,
            "stream": false,
            "keep_alive": 0,
        });
        let mut req = client
            .post(format!("{}/api/generate", url))
            .timeout(control_timeout)
            .json(&body);
        if let Some(t) = token {
            req = req.header("Authorization", format!("Bearer {}", t));
        }
        let res = req
            .send()
            .await
            .map_err(|e| format!("request failed: {}", e))?;
        if res.status().is_success() {
            // Ollama signals success with done_reason: "unload".
            if let Ok(v) = res.json::<Value>().await {
                let done_reason = v.get("done_reason").and_then(|d| d.as_str()).unwrap_or("");
                if done_reason != "unload" {
                    warn!(
                        "Ollama unload of '{}' returned done_reason={:?}; model may still be resident",
                        canonical, done_reason
                    );
                }
            }
            Ok(())
        } else {
            Err(err_from_response(res).await)
        }
    }
}

/// Extract a human-readable error from an HTTP error response body.
async fn err_from_response(res: reqwest::Response) -> String {
    let status = res.status();
    let text = res.text().await.unwrap_or_default();
    let msg = serde_json::from_str::<Value>(&text)
        .ok()
        .and_then(|v| {
            v.get("error").and_then(|e| {
                e.as_str()
                    .map(|s| s.to_string())
                    .or_else(|| Some(e.to_string()))
            })
        })
        .unwrap_or(text);
    let msg: String = if msg.chars().count() > 300 {
        let truncated: String = msg.chars().take(300).collect();
        format!("{}…", truncated)
    } else {
        msg
    };
    format!("HTTP {}: {}", status, msg)
}

/// Validate the request, resolve the model name, register the op and spawn
/// the async work. Returns the resolved canonical model name.
///
/// Lock order is `control_ops` before `backends` (mirrored by the completion
/// task) to avoid deadlocks.
pub fn start_model_control(
    state: &Arc<AppState>,
    backend_idx: usize,
    action: ControlAction,
    model: String,
    options: LoadOptions,
) -> Result<String, String> {
    let canonical = {
        let ops = state.control_ops.lock_or_recover();
        if ops.contains_key(&backend_idx) {
            return Err("a model control operation is already in progress on this backend".into());
        }
        let backends = state.backends.lock_or_recover();
        let b = backends
            .get(backend_idx)
            .ok_or_else(|| format!("unknown backend index {}", backend_idx))?;
        if !b.is_online {
            return Err("backend is offline".into());
        }
        if b.active_requests > 0 {
            return Err(
                "backend is busy with active requests; wait for them to finish before changing loaded models".into(),
            );
        }
        if !supports_control(b) {
            return Err(format!(
                "backend {} does not expose a model load/unload API (detected type: {})",
                b.url,
                b.api_type.display()
            ));
        }
        if action == ControlAction::Unload {
            let is_loaded = b
                .loaded_models
                .iter()
                .any(|m| smart_model_match_one(&model, m));
            if !is_loaded {
                return Err(format!(
                    "model '{}' is not currently loaded on this backend",
                    model.trim()
                ));
            }
        }
        let mut available: Vec<&String> = b.available_models.iter().collect();
        available.sort();
        resolve_model_name(b, &model).ok_or_else(|| {
            format!(
                "model '{}' not found on backend {}; available: {:?}",
                model.trim(),
                b.url,
                available
            )
        })?
    };

    let url = state
        .backends
        .lock_or_recover()
        .get(backend_idx)
        .map(|b| b.url.clone())
        .unwrap_or_default();
    info!(
        "Model control: {} '{}' (requested: {}) on {}{}",
        action.label(),
        canonical,
        model.trim(),
        url,
        options
            .identifier
            .as_deref()
            .map(|id| format!(" [id: {}]", id))
            .unwrap_or_default()
    );

    state.control_ops.lock_or_recover().insert(
        backend_idx,
        ControlOp {
            backend_idx,
            action,
            requested: model.trim().to_string(),
            canonical: canonical.clone(),
            identifier: options.identifier.clone(),
            started: Instant::now(),
        },
    );

    let state = state.clone();
    let op_model = canonical.clone();
    let identifier = options.identifier.clone();
    let load_options = LoadOptions {
        num_ctx: options.num_ctx,
        keep_alive: options.keep_alive,
        identifier: options.identifier.clone(),
    };
    tokio::spawn(async move {
        let canonical = op_model;
        let (backend_url, token, lmstudio, timeout, keep_alive, cached_native) = {
            let backends = state.backends.lock_or_recover();
            let b = &backends[backend_idx];
            (
                b.url.clone(),
                b.token.clone(),
                b.lmstudio,
                state.timeout,
                load_options.keep_alive.unwrap_or(state.load_keep_alive),
                b.native_models.clone(),
            )
        };
        // Loading big models can take a long time; never let the proxy request
        // timeout truncate a control operation.
        let control_timeout = Duration::from_secs(timeout.max(600));
        let result = if action == ControlAction::Load {
            execute_load(
                &state.client,
                &backend_url,
                token.as_deref(),
                lmstudio,
                &canonical,
                control_timeout,
                keep_alive,
                &load_options,
            )
            .await
        } else {
            execute_unload(
                &state.client,
                &backend_url,
                token.as_deref(),
                lmstudio,
                &canonical,
                control_timeout,
                &cached_native,
            )
            .await
        };

        match &result {
            Ok(()) => info!(
                "Model control finished: {} '{}' on {}",
                action.label(),
                canonical,
                backend_url
            ),
            Err(e) => warn!(
                "Model control failed: {} '{}' on {}: {}",
                action.label(),
                canonical,
                backend_url,
                e
            ),
        }

        // Drop the in-flight op, record the outcome, then refresh the
        // backend's model state immediately (instead of waiting for the 10s
        // health tick).
        {
            let mut ops = state.control_ops.lock_or_recover();
            ops.remove(&backend_idx);
            let mut hist = state.control_history.lock_or_recover();
            hist.push_back(ControlResult {
                backend_idx,
                action,
                model: canonical.clone(),
                identifier: identifier.clone(),
                ok: result.is_ok(),
                error: result.clone().err(),
                finished_at: Instant::now(),
            });
            if hist.len() > MAX_HISTORY {
                hist.pop_front();
            }
        }

        let probe = probe_backend(
            &state.client,
            &backend_url,
            token.as_deref(),
            &HashSet::new(),
            PROBE_TIMEOUT,
        )
        .await;
        {
            let mut backends = state.backends.lock_or_recover();
            if let Some(b) = backends.get_mut(backend_idx) {
                apply_probe(b, probe);
                if result.is_ok() && action == ControlAction::Load {
                    b.current_model = Some(canonical.clone());
                }
            }
        }

        // Wake the dispatcher: the backend is no longer control-busy and the
        // requested model may now be loaded/available.
        state.notify.notify_one();
    });

    Ok(canonical)
}

// ---------------------------------------------------------------------------
// Admin HTTP API
// ---------------------------------------------------------------------------

/// Request body for `POST /admin/models/load` and `POST /admin/models/unload`.
#[derive(Debug, Deserialize)]
pub struct ControlRequest {
    /// Backend selector: numeric index (0-based), URL (exact or substring),
    /// or the string `"any"` to let the proxy pick a suitable backend.
    pub backend: Value,
    /// Model name as the client knows it (resolved against the backend).
    pub model: String,
    /// Optional max context window (Ollama `options.num_ctx` / LM Studio
    /// `context_length`).
    pub num_ctx: Option<u64>,
    /// Optional `keep_alive` override (seconds) for Ollama loads.
    pub keep_alive: Option<i64>,
    /// Optional identifier/label attached to the operation.
    pub identifier: Option<String>,
}

type AdminError = (StatusCode, Value);

fn parse_backend_selector(
    state: &AppState,
    sel: &Value,
    action: ControlAction,
    model: &str,
) -> Result<usize, AdminError> {
    let backends = state.backends.lock_or_recover();
    let n = backends.len();

    let idx = if let Some(i) = sel.as_u64() {
        i as usize
    } else if let Some(s) = sel.as_str() {
        let s = s.trim();
        if s.eq_ignore_ascii_case("any") {
            (0..n)
                .find(|&i| {
                    let b = &backends[i];
                    if !b.is_online || b.active_requests > 0 || !supports_control(b) {
                        return false;
                    }
                    match action {
                        ControlAction::Load => resolve_model_name(b, model).is_some(),
                        ControlAction::Unload => b.loaded_models.iter().any(|m| smart_model_match_one(model, m)),
                    }
                })
                .ok_or_else(|| {
                    (
                        StatusCode::NOT_FOUND,
                        json!({ "error": format!("no suitable backend found to {} model '{}'", action.label(), model) }),
                    )
                })?
        } else if let Ok(i) = s.parse::<usize>() {
            i
        } else {
            let s_low = s.to_lowercase();
            (0..n)
                .find(|&i| {
                    let u = backends[i].url.to_lowercase();
                    u == s_low || u.contains(&s_low)
                })
                .ok_or_else(|| {
                    (
                        StatusCode::NOT_FOUND,
                        json!({ "error": format!("no backend matching '{}'", s) }),
                    )
                })?
        }
    } else {
        return Err((
            StatusCode::BAD_REQUEST,
            json!({ "error": "'backend' must be a number (index) or a URL string" }),
        ));
    };

    if idx >= n {
        return Err((
            StatusCode::NOT_FOUND,
            json!({ "error": format!("backend index {} out of range (0..{})", idx, n) }),
        ));
    }
    Ok(idx)
}

async fn handle_control(
    state: Arc<AppState>,
    action: ControlAction,
    req: ControlRequest,
) -> Response {
    let model = req.model.trim().to_string();
    if model.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({ "error": "'model' is required" })),
        )
            .into_response();
    }

    let idx = match parse_backend_selector(&state, &req.backend, action, &model) {
        Ok(i) => i,
        Err((status, body)) => return (status, Json(body)).into_response(),
    };

    let url = state
        .backends
        .lock_or_recover()
        .get(idx)
        .map(|b| b.url.clone())
        .unwrap_or_default();

    let options = LoadOptions {
        num_ctx: req.num_ctx,
        keep_alive: req.keep_alive,
        identifier: req.identifier,
    };
    let echo_options = options.clone();

    match start_model_control(&state, idx, action, model, options) {
        Ok(canonical) => (
            StatusCode::ACCEPTED,
            Json(json!({
                "status": "accepted",
                "action": action.label(),
                "backend": url,
                "model": canonical,
                "num_ctx": echo_options.num_ctx,
                "keep_alive": echo_options.keep_alive,
                "identifier": echo_options.identifier,
            })),
        )
            .into_response(),
        Err(e) => {
            let status = if e.contains("already in progress") || e.contains("busy") {
                StatusCode::CONFLICT
            } else if e.contains("not found") {
                StatusCode::NOT_FOUND
            } else {
                StatusCode::BAD_REQUEST
            };
            (status, Json(json!({ "error": e }))).into_response()
        }
    }
}

/// `POST /admin/models/load`
pub async fn admin_model_load(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ControlRequest>,
) -> impl IntoResponse {
    handle_control(state, ControlAction::Load, req).await
}

/// `POST /admin/models/unload`
pub async fn admin_model_unload(
    State(state): State<Arc<AppState>>,
    Json(req): Json<ControlRequest>,
) -> impl IntoResponse {
    handle_control(state, ControlAction::Unload, req).await
}

/// `GET /admin/models` — per-backend model inventory + in-flight operations.
pub async fn admin_models_state(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let ops = state.control_ops.lock_or_recover();
    let backends = state.backends.lock_or_recover();
    let arr: Vec<Value> = backends
        .iter()
        .enumerate()
        .map(|(i, b)| {
            let mut available: Vec<String> = b.available_models.iter().cloned().collect();
            available.sort();
            let mut loaded: Vec<String> = b.loaded_models.iter().cloned().collect();
            loaded.sort();
            json!({
                "index": i,
                "url": b.url,
                "online": b.is_online,
                "api": b.api_type.display(),
                "lmstudio": b.lmstudio,
                "active_requests": b.active_requests,
                "available_models": available,
                "loaded_models": loaded,
                "operation": ops.get(&i).map(|op| json!({
                    "action": op.action.label(),
                    "model": op.canonical,
                    "requested": op.requested,
                    "elapsed_secs": op.started.elapsed().as_secs(),
                })),
            })
        })
        .collect();
    Json(Value::Array(arr))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dispatcher::BackendStatus;
    use axum::{
        Router,
        routing::{get, post},
    };

    fn test_backend(
        api_type: BackendApiType,
        lmstudio: bool,
        available: &[&str],
        loaded: &[&str],
    ) -> BackendStatus {
        BackendStatus {
            url: "http://test:11434".into(),
            token: None,
            active_requests: 0,
            processed_count: 0,
            is_online: true,
            api_type,
            available_models: Arc::new(available.iter().map(|s| s.to_string()).collect()),
            loaded_models: Arc::new(loaded.iter().map(|s| s.to_string()).collect()),
            loaded_state_known: false,
            loaded_ctx: HashMap::new(),
            current_model: None,
            active_by_model: HashMap::new(),
            lmstudio,
            native_models: Arc::default(),
            known_bad_endpoints: HashSet::new(),
            rejected_families: HashSet::new(),
            family_fail_counts: HashMap::new(),
            forced_api: BackendApiType::EMPTY,
            declared_models: Vec::new(),
            down_until: None,
            fail_streak: 0,
        }
    }

    #[test]
    fn resolve_exact_match() {
        let b = test_backend(
            BackendApiType::Ollama,
            false,
            &["llama3:latest", "qwen2.5:7b"],
            &[],
        );
        assert_eq!(
            resolve_model_name(&b, "qwen2.5:7b").as_deref(),
            Some("qwen2.5:7b")
        );
    }

    #[test]
    fn resolve_smart_match_strips_tag_and_case() {
        let b = test_backend(BackendApiType::Ollama, false, &["llama3:latest"], &[]);
        assert_eq!(
            resolve_model_name(&b, "llama3").as_deref(),
            Some("llama3:latest")
        );
        assert_eq!(
            resolve_model_name(&b, "LLaMA3").as_deref(),
            Some("llama3:latest")
        );
    }

    #[test]
    fn resolve_substring_unique_only() {
        // "qwen" is not a full (tag-stripped) name of either model, but a
        // substring of both -> ambiguous, no guess.
        let b = test_backend(
            BackendApiType::Ollama,
            false,
            &["qwen2.5:7b", "qwen3:8b"],
            &[],
        );
        assert_eq!(resolve_model_name(&b, "qwen"), None);
        // A unique substring resolves fine
        let b2 = test_backend(
            BackendApiType::Ollama,
            false,
            &["qwen2.5:7b", "llama3:latest"],
            &[],
        );
        assert_eq!(
            resolve_model_name(&b2, "qwen").as_deref(),
            Some("qwen2.5:7b")
        );
    }

    #[test]
    fn resolve_lmstudio_display_name() {
        let mut b = test_backend(BackendApiType::OpenAi, true, &["mock/qwen2-7b"], &[]);
        b.native_models = Arc::new(vec![LmModelInfo {
            key: "mock/qwen2-7b".into(),
            display_name: Some("Mock Qwen2 7B".into()),
            loaded_instance_ids: Vec::new(),
        }]);
        assert_eq!(
            resolve_model_name(&b, "Mock Qwen2 7B").as_deref(),
            Some("mock/qwen2-7b")
        );
        assert_eq!(
            resolve_model_name(&b, "qwen2").as_deref(),
            Some("mock/qwen2-7b")
        );
    }

    #[tokio::test]
    async fn probe_gives_up_on_a_black_holed_backend() {
        // Reachable but never answers — the case that used to hold the health
        // loop for the whole inference timeout, once per endpoint.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind black-holed backend");
        let url = format!("http://{}", listener.local_addr().expect("local addr"));
        let acceptor = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((sock, _)) = listener.accept().await {
                held.push(sock); // hold it open, answer nothing
            }
        });

        // A client carrying the shared inference timeout: the probe must use
        // its own budget rather than inheriting this one.
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(300))
            .build()
            .expect("build client");

        let started = std::time::Instant::now();
        let probe = probe_backend(
            &client,
            &url,
            None,
            &HashSet::new(),
            Duration::from_millis(200),
        )
        .await;
        let elapsed = started.elapsed();
        acceptor.abort();

        assert!(
            !probe.is_online,
            "a backend that never answers is not online"
        );
        assert!(
            elapsed < Duration::from_secs(5),
            "probe took {:?} — it inherited the client timeout",
            elapsed
        );
    }

    #[test]
    fn resolve_unknown_model() {
        let b = test_backend(BackendApiType::Ollama, false, &["llama3:latest"], &[]);
        assert_eq!(resolve_model_name(&b, "does-not-exist"), None);
        assert_eq!(resolve_model_name(&b, "   "), None);
    }

    /// Spin up an in-process backend mock speaking both Ollama and
    /// LM Studio endpoints; records received control requests. The mock
    /// tracks resident Ollama models (name -> context_length): an unload
    /// generate (`keep_alive: 0`) removes the model, any other generate
    /// re-adds it with the requested `num_ctx`. `/api/ps` reports both.
    async fn start_mock_backend() -> (
        String,
        std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>>,
    ) {
        let calls: std::sync::Arc<std::sync::Mutex<Vec<(String, Value)>>> =
            std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let resident: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<String, u64>>> =
            std::sync::Arc::new(std::sync::Mutex::new(
                [("qwen2.5:7b".to_string(), 2048u64)].into_iter().collect(),
            ));

        let c = calls.clone();
        let resident_gen = resident.clone();
        let generate = move |Json(body): Json<Value>| {
            let c = c.clone();
            let resident = resident_gen.clone();
            async move {
                c.lock_or_recover()
                    .push(("/api/generate".into(), body.clone()));
                if body.get("keep_alive").and_then(|k| k.as_i64()) == Some(0) {
                    if let Some(name) = body.get("model").and_then(|m| m.as_str()) {
                        resident.lock_or_recover().remove(name);
                    }
                    Json(json!({"model": body["model"], "done": true, "done_reason": "unload"}))
                } else {
                    if let Some(name) = body.get("model").and_then(|m| m.as_str()) {
                        let ctx = body
                            .get("options")
                            .and_then(|o| o.get("num_ctx"))
                            .and_then(|v| v.as_u64())
                            .unwrap_or(2048);
                        resident.lock_or_recover().insert(name.to_string(), ctx);
                    }
                    Json(json!({"model": body["model"], "done": true}))
                }
            }
        };

        let c = calls.clone();
        let ls_load = move |Json(body): Json<Value>| {
            let c = c.clone();
            async move {
                c.lock_or_recover()
                    .push(("/api/v1/models/load".into(), body.clone()));
                Json(
                    json!({"type": "llm", "instance_id": body["model"], "status": "loaded", "load_time_seconds": 0.1}),
                )
            }
        };

        let c = calls.clone();
        let resident_ls_unload = resident.clone();
        let ls_unload = move |Json(body): Json<Value>| {
            let c = c.clone();
            let resident = resident_ls_unload.clone();
            async move {
                c.lock_or_recover()
                    .push(("/api/v1/models/unload".into(), body.clone()));
                if let Some(id) = body.get("instance_id").and_then(|v| v.as_str()) {
                    resident.lock_or_recover().remove(id);
                }
                Json(json!({"instance_id": body["instance_id"]}))
            }
        };

        let resident_ps = resident.clone();
        let resident_native = resident.clone();
        let app = Router::new()
            .route(
                "/api/tags",
                get(|| async {
                    Json(json!({"models": [{"name": "llama3:latest"}, {"name": "qwen2.5:7b"}]}))
                }),
            )
            .route(
                "/api/ps",
                get(move || async move {
                    let resident = resident_ps.lock_or_recover();
                    let models: Vec<Value> = resident
                        .iter()
                        .map(|(name, ctx)| json!({"name": name, "context_length": ctx}))
                        .collect();
                    Json(json!({ "models": models }))
                }),
            )
            .route("/api/generate", post(generate))
            .route(
                "/api/v1/models",
                get(move || async move {
                    let resident = resident_native.lock_or_recover();
                    let mut models = vec![json!({
                        "key": "mock/qwen2-7b",
                        "id": "mock/qwen2-7b",
                        "display_name": "Mock Qwen2 7B",
                        "loaded_instances": [{"id": "mock/qwen2-7b-instance"}]
                    })];
                    if let Some(ctx) = resident.get("qwen2.5:7b") {
                        models.push(json!({
                            "key": "qwen2.5:7b",
                            "id": "qwen2.5:7b",
                            "display_name": "Qwen 2.5 7B",
                            "loaded_instances": [{
                                "id": "qwen2.5:7b",
                                "config": {"context_length": ctx}
                            }]
                        }));
                    }
                    Json(json!({ "models": models }))
                }),
            )
            .route("/api/v1/models/load", post(ls_load))
            .route("/api/v1/models/unload", post(ls_unload));

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (format!("http://{addr}"), calls)
    }

    #[tokio::test]
    async fn probe_detects_ollama_and_lmstudio() {
        let (url, _calls) = start_mock_backend().await;
        let client = reqwest::Client::new();
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

        assert!(probe.is_online);
        // This mock speaks both Ollama and LM Studio -> Both + lmstudio flag
        assert!(probe.api_type == BackendApiType::Both || probe.api_type == BackendApiType::Ollama);
        assert!(probe.lmstudio);
        assert!(probe.available_models.contains("llama3:latest"));
        assert!(probe.loaded_models.contains("qwen2.5:7b")); // from /api/ps
        assert!(probe.loaded_models.contains("mock/qwen2-7b-instance")); // native
        assert_eq!(probe.native_models.len(), 2);
        assert!(probe.native_models.iter().any(|m| m.key == "mock/qwen2-7b"));
        assert_eq!(probe.loaded_ctx.get("qwen2.5:7b"), Some(&2048));
    }

    #[tokio::test]
    async fn probe_classifies_and_skips_bad_endpoints() {
        // Mock mimics LM Studio for the Ollama endpoints: /api/tags works, but
        // /api/ps answers 200 with an error body and /v1/models is a 404.
        let extra_hits = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let h1 = extra_hits.clone();
        let h2 = extra_hits.clone();
        let app = Router::new()
            .route(
                "/api/tags",
                get(|| async { Json(json!({"models": [{"name": "llama3:latest"}]})) }),
            )
            .route(
                "/api/ps",
                get(move || async move {
                    h1.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    (
                        StatusCode::OK,
                        Json(json!({"error": "Unexpected endpoint or method. (GET /api/ps)"})),
                    )
                        .into_response()
                }),
            )
            .route(
                "/v1/models",
                get(move || async move {
                    h2.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    (
                        StatusCode::NOT_FOUND,
                        Json(json!({"error": "Unexpected endpoint or method. (GET /v1/models)"})),
                    )
                        .into_response()
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let url = format!("http://{addr}");

        let client = reqwest::Client::new();
        // Full probe: both rejection styles are remembered as bad.
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;
        assert!(probe.is_online);
        assert!(probe.good_endpoints.contains("/api/tags"));
        assert!(
            probe.bad_endpoints.contains("/api/ps"),
            "200+error body must be bad"
        );
        assert!(
            probe.bad_endpoints.contains("/v1/models"),
            "404 must be bad"
        );

        // Second probe skipping the bad endpoints: they are not hit again,
        // while good endpoints stay fresh.
        let skip = probe.bad_endpoints.clone();
        let probe2 = probe_backend(&client, &url, None, &skip, PROBE_TIMEOUT).await;
        assert_eq!(extra_hits.load(std::sync::atomic::Ordering::SeqCst), 2);
        assert!(probe2.good_endpoints.contains("/api/tags"));
    }

    /// Mock for the `/v1/models` classification tests: answers
    /// `GET /v1/models` with `v1_models`, `GET /api/tags` with `api_tags` when
    /// one is given, and otherwise 404s — including every `/api/*` path, which
    /// is exactly how the System One servers (CLM, Kev, Laya) behave, since they
    /// implement no Ollama route at all.
    async fn start_listing_mock(v1_models: Value, api_tags: Option<Value>) -> String {
        let models_body = v1_models;
        let tags_body = api_tags;
        let app = Router::new()
            .route(
                "/v1/models",
                get(move || {
                    let body = models_body.clone();
                    async move { Json(body) }
                }),
            )
            .route(
                "/api/tags",
                get(move || {
                    let body = tags_body.clone();
                    async move {
                        match body {
                            Some(v) => (StatusCode::OK, Json(v)).into_response(),
                            None => (
                                StatusCode::NOT_FOUND,
                                Json(json!({ "detail": "Not Found" })),
                            )
                                .into_response(),
                        }
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    /// How `clm-serve` and `kev.serve` answer `GET /v1/models` (captured live):
    /// a `models`/`name` array, i.e. the System One envelope. It must be read
    /// here at all, because `available_models` has one writer (`apply_probe`) and
    /// a model name the probe misses is a name that 503s.
    #[tokio::test]
    async fn probe_classifies_system_one_model_listing() {
        let url = start_listing_mock(
            json!({"models": [
                {"name": "clm-latest", "description": "decision model"},
                {"name": "clm-raw"}
            ]}),
            None,
        )
        .await;
        let client = reqwest::Client::new();
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

        assert!(probe.is_online, "a listing answer means the backend is up");
        assert_eq!(
            probe.api_type,
            ApiSet::SYSTEMONE,
            "must be SystemOne only — neither ??? nor the OpenAI bit"
        );
        // The names reach `available_models` via the probe's model set, which is
        // what makes `POST /v1/systemone {"model":"clm-latest"}` routable.
        assert!(probe.available_models.contains("clm-latest"));
        assert!(probe.available_models.contains("clm-raw"));
        assert!(probe.good_endpoints.contains("/v1/models"));
        // These servers have no model-control or native-list surface.
        assert!(!probe.lmstudio);
        assert!(probe.native_models.is_empty());
        assert!(probe.loaded_models.is_empty());
    }

    #[tokio::test]
    async fn probe_still_classifies_openai_model_listing() {
        let url = start_listing_mock(json!({"object": "list", "data": [{"id": "a"}]}), None).await;
        let client = reqwest::Client::new();
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

        assert!(probe.is_online);
        assert_eq!(probe.api_type, BackendApiType::OpenAi);
        assert!(probe.available_models.contains("a"));
    }

    /// The two envelopes are mutually exclusive in practice; a body carrying
    /// both is answered as OpenAI, and only `data` is read out of it.
    #[tokio::test]
    async fn probe_prefers_openai_shape_when_a_body_has_both() {
        let url = start_listing_mock(
            json!({
                "data": [{"id": "a"}],
                "models": [{"name": "not-an-openai-model"}]
            }),
            None,
        )
        .await;
        let client = reqwest::Client::new();
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

        assert_eq!(probe.api_type, BackendApiType::OpenAi);
        assert!(probe.available_models.contains("a"));
        assert!(
            !probe.available_models.contains("not-an-openai-model"),
            "the ignored shape must not contribute names"
        );
    }

    /// A System One listing is positive identification, so a flavour bit merged
    /// from another probe this round is a false tag: it would put the backend in
    /// rotation for `/api/chat` / `/v1/chat/completions`, which it can only
    /// reject. (A CLM answers `/api/tags` with 404, so today this cannot happen
    /// — it is the guard against a front-end or port-swap making it happen.)
    #[tokio::test]
    async fn probe_suppresses_cross_family_tags_for_a_system_one_backend() {
        let url = start_listing_mock(
            json!({"models": [{"name": "clm-latest"}]}),
            // An Ollama-shaped answer on top of the System One listing.
            Some(json!({"models": [{"name": "llama3:latest"}]})),
        )
        .await;
        let client = reqwest::Client::new();
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

        assert_eq!(
            probe.api_type,
            ApiSet::SYSTEMONE,
            "no Ollama/OpenAI residue"
        );
        assert!(probe.available_models.contains("clm-latest"));
    }

    #[test]
    fn supports_control_is_containment_not_set_equality() {
        assert!(supports_control(&test_backend(
            BackendApiType::Ollama,
            false,
            &[],
            &[]
        )));
        assert!(supports_control(&test_backend(
            BackendApiType::Both,
            false,
            &[],
            &[]
        )));
        // The regression this guards: probing merged a second family into a
        // backend that still has Ollama's `/api/generate` load path.
        assert!(supports_control(&test_backend(
            BackendApiType::OLLAMA.union(ApiSet::SYSTEMONE),
            false,
            &[],
            &[]
        )));
        // System One alone has no model-control API — load is implicit there.
        assert!(!supports_control(&test_backend(
            ApiSet::SYSTEMONE,
            false,
            &[],
            &[]
        )));
        assert!(!supports_control(&test_backend(
            BackendApiType::OpenAi,
            false,
            &[],
            &[]
        )));
        // LM Studio's native API is its own positive observation.
        assert!(supports_control(&test_backend(
            ApiSet::SYSTEMONE,
            true,
            &[],
            &[]
        )));
    }

    #[test]
    fn apply_probe_merges_endpoint_memory() {
        let mut b = test_backend(BackendApiType::Ollama, false, &[], &[]);
        b.known_bad_endpoints.insert("/v1/models".to_string());

        // A probe where the endpoint now works clears the bad memory.
        apply_probe(
            &mut b,
            BackendProbe {
                is_online: true,
                api_type: BackendApiType::Ollama,
                available_models: HashSet::new(),
                loaded_models: HashSet::new(),
                loaded_ctx: HashMap::new(),
                lmstudio: false,
                native_models: Vec::new(),
                bad_endpoints: HashSet::new(),
                good_endpoints: ["/v1/models".to_string()].into_iter().collect(),
            },
        );
        assert!(!b.known_bad_endpoints.contains("/v1/models"));

        // A probe where another endpoint is rejected extends the memory.
        apply_probe(
            &mut b,
            BackendProbe {
                is_online: true,
                api_type: BackendApiType::Ollama,
                available_models: HashSet::new(),
                loaded_models: HashSet::new(),
                loaded_ctx: HashMap::new(),
                lmstudio: false,
                native_models: Vec::new(),
                bad_endpoints: ["/api/ps".to_string()].into_iter().collect(),
                good_endpoints: HashSet::new(),
            },
        );
        assert!(b.known_bad_endpoints.contains("/api/ps"));
    }

    /// A backend that answers `GET /health` with `body` and 404s everything
    /// else — the `laya.serve` surface (`/health` and `POST /v1/systemone` only;
    /// `/api/tags`, `/v1/models`, `/api/v1/models` and even `/` are 404).
    async fn start_health_only_mock(body: Value) -> String {
        let app = Router::new().route(
            "/health",
            get(move || {
                let body = body.clone();
                async move { (StatusCode::OK, Json(body)).into_response() }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        format!("http://{addr}")
    }

    /// A `BackendProbe` that reports nothing but `api_type` — stands in for a
    /// probe round whose observations must not override configuration.
    fn probe_claiming(api_type: BackendApiType) -> BackendProbe {
        BackendProbe {
            is_online: true,
            api_type,
            available_models: HashSet::new(),
            loaded_models: HashSet::new(),
            loaded_ctx: HashMap::new(),
            lmstudio: false,
            native_models: Vec::new(),
            bad_endpoints: HashSet::new(),
            good_endpoints: HashSet::new(),
        }
    }

    /// The `/health` fallback exists because `laya.serve` answers NOTHING that
    /// identifies it: it was recorded OFFLINE while serving `POST /v1/systemone`
    /// in ~240 ms, so every decide naming its checkpoint waited out
    /// `stuck_timeout` and 503'd.
    ///
    /// Liveness only: the body shape is not read, so both Laya's
    /// `{"status":"ok",…}` and CLM's `{"ok":true,…}` count, and neither gains a
    /// guessed API family (a guessed family would put Laya in rotation for
    /// routes it can only reject).
    #[tokio::test]
    async fn health_only_backend_is_online_but_unclassified() {
        for body in [
            json!({"status": "ok", "loaded": ["multilingual"], "device": "auto"}),
            json!({"ok": true, "models": ["clm-latest"]}),
        ] {
            let url = start_health_only_mock(body).await;
            let client = reqwest::Client::new();
            let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;

            assert!(probe.is_online, "/health 2xx must mean online");
            assert!(probe.good_endpoints.contains("/health"));
            assert!(
                probe.api_type.is_empty(),
                "/health must not classify the family, got {:?}",
                probe.api_type
            );
            // And it is not mistaken for a loaded-models or native-list reporter.
            assert!(!probe.lmstudio);
            assert!(probe.loaded_models.is_empty());
            assert!(probe.native_models.is_empty());
        }
    }

    /// `kind: systemone` is configuration, not an observation. A Laya-style
    /// backend's probe result is `???` forever, so a round that overwrote the
    /// pin with what it saw would make the backend permanently unroutable.
    #[tokio::test]
    async fn kind_pinned_family_survives_probe_rounds() {
        let url = start_health_only_mock(json!({ "status": "ok" })).await;
        let state = AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1,
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        );
        state.apply_backend_kinds(&[Some("systemone".into())]);

        // Round 1 — the real probe of a `/health`-only backend: online, and it
        // classifies nothing at all.
        let probe = probe_backend(&state.client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;
        assert!(
            probe.api_type.is_empty(),
            "precondition: not self-identifying"
        );
        {
            let mut backends = state.backends.lock_or_recover();
            apply_probe(&mut backends[0], probe);
        }
        {
            let backends = state.backends.lock_or_recover();
            assert!(backends[0].is_online, "/health marks it online");
            assert_eq!(
                backends[0].api_type,
                ApiSet::SYSTEMONE,
                "the pin survives a round that saw nothing"
            );
        }

        // Round 2 — even a probe that positively claims another family must not
        // talk the pin out of existence.
        {
            let mut backends = state.backends.lock_or_recover();
            apply_probe(&mut backends[0], probe_claiming(BackendApiType::OpenAi));
        }
        assert_eq!(
            state.backends.lock_or_recover()[0].api_type,
            ApiSet::SYSTEMONE,
            "probes never override `kind:`"
        );
    }

    /// An absent or unrecognised `kind:` keeps today's behaviour: the backend is
    /// classified by probes, so a typo in the config file cannot pin a working
    /// Ollama / LM Studio backend to the wrong family.
    #[test]
    fn unknown_or_absent_kind_pins_nothing() {
        let state = AppState::new(
            vec![
                ("http://127.0.0.1:1".into(), None),
                ("http://127.0.0.1:2".into(), None),
            ],
            30,
            86400,
            60,
            1,
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        );
        state.apply_backend_kinds(&[Some("somethingelse".into()), None]);
        let backends = state.backends.lock_or_recover();
        assert!(
            backends[0].api_type.is_empty(),
            "unknown kind must leave the backend probe-classified"
        );
        assert!(backends[0].forced_api.is_empty());
        assert!(backends[1].api_type.is_empty());
        assert!(backends[1].forced_api.is_empty());
    }

    /// `available_models` is discovered UNION declared. CLM's discovered names
    /// must survive (a declared entry may never hide a model a backend really
    /// serves), and Laya's `multilingual` — undeclarable by any probe, because
    /// it has no listing endpoint — must be admitted from appconf.yaml.
    #[test]
    fn apply_probe_unions_declared_with_discovered_models() {
        let mut b = test_backend(BackendApiType::SYSTEMONE, false, &[], &[]);
        b.declared_models = vec!["multilingual".to_string()];

        let mut discovered = HashSet::new();
        discovered.insert("clm-latest".to_string());
        discovered.insert("clm-raw".to_string());
        let mut probe = probe_claiming(BackendApiType::SYSTEMONE);
        probe.available_models = discovered.clone();
        apply_probe(&mut b, probe);

        assert_eq!(
            *b.available_models,
            discovered
                .iter()
                .cloned()
                .chain(["multilingual".to_string()])
                .collect::<HashSet<String>>(),
            "discovered and declared, neither side dropped"
        );

        // A declared name the backend also lists is not duplicated (a set) and
        // a probe with nothing to report still keeps the declared one routable.
        let mut probe_empty = probe_claiming(BackendApiType::SYSTEMONE);
        probe_empty.available_models = discovered.clone();
        probe_empty
            .available_models
            .insert("multilingual".to_string());
        apply_probe(&mut b, probe_empty);
        assert_eq!(b.available_models.len(), 3);
    }

    /// A declared name is declared for the backends the entry also loads onto —
    /// the same selector, so "declared" never means "guessed".
    #[test]
    fn declared_models_follow_the_load_selector() {
        let urls = vec![
            "http://127.0.0.1:8772".to_string(),
            "http://192.168.1.79:8700".to_string(),
        ];
        let entry = |name: &str, backends: Vec<String>| crate::config::ModelConfig {
            name: name.into(),
            identifier: None,
            max_ctx: None,
            keep_alive: None,
            max_concurrent_requests: 1,
            backends,
        };

        let declared = declared_models_for(
            &urls,
            &[
                entry("multilingual", vec![":8772".into()]),
                // No selector = "any suitable backend", like load targeting.
                entry("clm-latest", vec![]),
                entry("multilingual", vec![":8772".into()]),
            ],
        );
        assert_eq!(declared[0], vec!["multilingual", "clm-latest"]);
        assert_eq!(declared[1], vec!["clm-latest"]);
        // Nothing declared at all = no names, so nothing is invented.
        assert_eq!(
            declared_models_for(&urls, &[]),
            vec![Vec::<String>::new(), Vec::<String>::new()]
        );
    }

    /// The whole Laya path in one test: a backend answering only `/health`, a
    /// `kind: systemone` pin, and a `models:` entry naming its checkpoint. After
    /// ONE probe round it is online, SystemOne-typed and `multilingual` is in
    /// `available_models` — i.e. routable instead of 503 after `stuck_timeout`.
    #[tokio::test]
    async fn health_only_backend_with_declared_model_becomes_routable() {
        let url = start_health_only_mock(json!({
            "status": "ok", "loaded": ["multilingual"], "device": "auto"
        }))
        .await;
        let state = AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1,
            "appconf.yaml".into(),
            vec![crate::config::ModelConfig {
                name: "multilingual".into(),
                identifier: None,
                max_ctx: None,
                keep_alive: None,
                max_concurrent_requests: 1,
                backends: vec![],
            }],
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        );
        state.apply_backend_kinds(&[Some("systemone".into())]);
        assert!(
            state.backends.lock_or_recover()[0]
                .declared_models
                .contains(&"multilingual".to_string()),
            "AppState::new derives the declared set from the model config"
        );

        let probe = probe_backend(&state.client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;
        {
            let mut backends = state.backends.lock_or_recover();
            apply_probe(&mut backends[0], probe);
        }
        let backends = state.backends.lock_or_recover();
        assert!(backends[0].is_online);
        assert_eq!(backends[0].api_type, ApiSet::SYSTEMONE);
        assert!(
            backends[0].available_models.contains("multilingual"),
            "the declared name must be routable: {:?}",
            backends[0].available_models
        );
    }

    /// A config reload re-declares names immediately — between the reload and
    /// the next probe round there is no other chance to become routable.
    #[test]
    fn apply_declared_models_admits_names_without_a_probe_round() {
        let state = AppState::new(
            vec![("http://127.0.0.1:8772".into(), None)],
            30,
            86400,
            60,
            1,
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        );
        // Whatever a probe last saw on this backend.
        {
            let mut backends = state.backends.lock_or_recover();
            apply_probe(&mut backends[0], probe_claiming(ApiSet::SYSTEMONE));
        }

        let entry = crate::config::ModelConfig {
            name: "multilingual".into(),
            identifier: None,
            max_ctx: None,
            keep_alive: None,
            max_concurrent_requests: 1,
            backends: vec![":8772".into()],
        };
        *state.model_config.lock_or_recover() = vec![entry];
        apply_declared_models(&state);

        let backends = state.backends.lock_or_recover();
        assert_eq!(
            *backends[0].available_models,
            ["multilingual".to_string()]
                .into_iter()
                .collect::<HashSet<String>>()
        );
        assert_eq!(backends[0].declared_models, vec!["multilingual"]);
    }

    #[tokio::test]
    async fn ollama_load_and_unload_bodies() {
        let (url, calls) = start_mock_backend().await;
        let client = reqwest::Client::new();
        let to = Duration::from_secs(5);

        // Load: empty-prompt generate with long keep_alive
        execute_load(
            &client,
            &url,
            None,
            false,
            "llama3:latest",
            to,
            86400,
            &LoadOptions::default(),
        )
        .await
        .unwrap();
        // Unload: empty-prompt generate with keep_alive 0
        execute_unload(&client, &url, None, false, "llama3:latest", to, &[])
            .await
            .unwrap();

        let calls = calls.lock_or_recover();
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "/api/generate");
        assert_eq!(calls[0].1["model"], "llama3:latest");
        assert_eq!(calls[0].1["keep_alive"], 86400);
        assert!(calls[0].1.get("prompt").is_none()); // empty prompt => load
        assert_eq!(calls[1].0, "/api/generate");
        assert_eq!(calls[1].1["keep_alive"], 0);
    }

    #[tokio::test]
    async fn ollama_load_options_num_ctx_and_keep_alive() {
        let (url, calls) = start_mock_backend().await;
        let client = reqwest::Client::new();
        let to = Duration::from_secs(5);

        let options = LoadOptions {
            num_ctx: Some(16384),
            keep_alive: Some(3600),
            identifier: Some("big-ctx".into()),
        };
        execute_load(
            &client,
            &url,
            None,
            false,
            "llama3:latest",
            to,
            86400,
            &options,
        )
        .await
        .unwrap();

        let calls = calls.lock_or_recover();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["keep_alive"], 3600); // override beats default
        assert_eq!(calls[0].1["options"]["num_ctx"], 16384);
        assert!(calls[0].1.get("prompt").is_none()); // empty prompt => load
    }

    #[tokio::test]
    async fn lmstudio_load_options_context_length() {
        let (url, calls) = start_mock_backend().await;
        let client = reqwest::Client::new();
        let to = Duration::from_secs(5);

        let options = LoadOptions {
            num_ctx: Some(8192),
            ..LoadOptions::default()
        };
        execute_load(
            &client,
            &url,
            None,
            true,
            "mock/qwen2-7b",
            to,
            86400,
            &options,
        )
        .await
        .unwrap();

        let calls = calls.lock_or_recover();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "/api/v1/models/load");
        assert_eq!(calls[0].1["model"], "mock/qwen2-7b");
        assert_eq!(calls[0].1["context_length"], 8192);
    }

    #[tokio::test]
    async fn lmstudio_load_unload_uses_instance_id() {
        let (url, calls) = start_mock_backend().await;
        let client = reqwest::Client::new();
        let to = Duration::from_secs(5);

        execute_load(
            &client,
            &url,
            None,
            true,
            "mock/qwen2-7b",
            to,
            86400,
            &LoadOptions::default(),
        )
        .await
        .unwrap();
        execute_unload(&client, &url, None, true, "mock/qwen2-7b", to, &[])
            .await
            .unwrap();

        {
            let calls = calls.lock_or_recover();
            assert_eq!(calls.len(), 2);
            assert_eq!(calls[0].0, "/api/v1/models/load");
            assert_eq!(calls[0].1["model"], "mock/qwen2-7b");
            assert_eq!(calls[1].0, "/api/v1/models/unload");
            // Unload must target the loaded instance id, not the model key
            assert_eq!(calls[1].1["instance_id"], "mock/qwen2-7b-instance");
        }

        // Cache-first: a cached instance id is used without re-fetching the list
        let cached = vec![LmModelInfo {
            key: "mock/qwen2-7b".into(),
            display_name: None,
            loaded_instance_ids: vec!["cached-instance".into()],
        }];
        execute_unload(&client, &url, None, true, "mock/qwen2-7b", to, &cached)
            .await
            .unwrap();
        {
            let calls = calls.lock_or_recover();
            assert_eq!(calls.len(), 3);
            assert_eq!(calls[2].0, "/api/v1/models/unload");
            assert_eq!(calls[2].1["instance_id"], "cached-instance");
        }
    }

    #[test]
    fn already_loaded_resident_model() {
        let b = test_backend(
            BackendApiType::Ollama,
            false,
            &["llama3:latest", "qwen2.5:7b"],
            &["qwen2.5:7b"],
        );
        assert!(is_already_loaded(&b, "qwen2.5:7b"));
        // Smart match: tag/case variations of the resident model count too
        assert!(is_already_loaded(&b, "QWEN2.5"));
        assert!(!is_already_loaded(&b, "llama3")); // available but not resident
        assert!(!is_already_loaded(&b, "nope")); // unresolvable -> false (error path)
    }

    #[test]
    fn already_loaded_lmstudio_instance() {
        let b = test_backend(
            BackendApiType::OpenAi,
            true,
            &["mock/qwen2-7b"],
            &["mock/qwen2-7b", "mock/qwen2-7b-instance"],
        );
        assert!(is_already_loaded(&b, "mock/qwen2-7b"));
    }

    #[tokio::test]
    async fn apply_model_config_skips_resident_models() {
        let (url, calls) = start_mock_backend().await;
        let state = Arc::new(AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1, // max concurrent per backend
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        ));
        // Simulate a probed backend: model available AND resident.
        {
            let mut backends = state.backends.lock_or_recover();
            backends[0].is_online = true;
            backends[0].api_type = BackendApiType::Ollama;
            backends[0].available_models = Arc::new(["qwen2.5:7b".to_string()].into());
            backends[0].loaded_models = Arc::new(["qwen2.5:7b".to_string()].into());
        }
        state
            .model_config
            .lock_or_recover()
            .push(crate::config::ModelConfig {
                name: "qwen2.5:7b".into(),
                identifier: None,
                max_ctx: None,
                keep_alive: None,
                max_concurrent_requests: 1,
                backends: Vec::new(),
            });

        assert_eq!(apply_model_config(&state), 1);

        // Wait for the skip event to land in the log ring.
        let mut info = String::new();
        for _ in 0..200 {
            if let Some(ev) = state.logs.lock_or_recover().iter().find(|e| e.dir == "CTL") {
                info = ev.info.clone();
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            info.contains("skipped"),
            "expected a skip event, got: {}",
            info
        );

        // No load request may have hit the backend.
        let calls = calls.lock_or_recover();
        assert!(
            calls.is_empty(),
            "no control call expected, got {:?}",
            calls
        );
    }

    #[tokio::test]
    async fn apply_model_config_reloads_resident_model_with_wrong_ctx() {
        let (url, calls) = start_mock_backend().await;
        let state = Arc::new(AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1, // max concurrent per backend
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        ));
        // Simulate a probed backend: model resident with context 2048 (the
        // mock's /api/ps reports context_length), config wants 16384.
        {
            let mut backends = state.backends.lock_or_recover();
            backends[0].is_online = true;
            backends[0].api_type = BackendApiType::Ollama;
            backends[0].available_models = Arc::new(["qwen2.5:7b".to_string()].into());
            backends[0].loaded_models = Arc::new(["qwen2.5:7b".to_string()].into());
            backends[0].loaded_ctx.insert("qwen2.5:7b".into(), 2048);
        }
        state
            .model_config
            .lock_or_recover()
            .push(crate::config::ModelConfig {
                name: "qwen2.5:7b".into(),
                identifier: None,
                max_ctx: Some(16384),
                keep_alive: None,
                max_concurrent_requests: 1,
                backends: Vec::new(),
            });

        assert_eq!(apply_model_config(&state), 1);

        // Wait for the load op to finish and be recorded in history.
        let mut ok = false;
        for _ in 0..200 {
            if state
                .control_history
                .lock_or_recover()
                .back()
                .is_some_and(|r| r.ok)
            {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ok, "reload should succeed");

        // Unload + reload with the configured context_length must have been
        // sent (the mock speaks LM Studio native, so the control path is
        // /api/v1/models/unload + /api/v1/models/load).
        let calls = calls.lock_or_recover();
        assert!(
            calls
                .iter()
                .any(|(ep, b)| ep == "/api/v1/models/unload" && b["instance_id"] == "qwen2.5:7b"),
            "expected an unload call, got {:?}",
            *calls
        );
        assert!(
            calls.iter().any(|(ep, b)| ep == "/api/v1/models/load"
                && b["model"] == "qwen2.5:7b"
                && b["context_length"] == 16384),
            "expected a reload with context_length 16384, got {:?}",
            *calls
        );
    }

    #[tokio::test]
    async fn config_targets_match_every_selected_backend() {
        let state = AppState::new(
            vec![
                ("http://10.0.0.1:11434".into(), None),
                ("http://10.0.0.2:11434".into(), None),
                ("http://10.0.0.3:1234".into(), None),
            ],
            30,
            86400,
            60,
            1,
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        );
        let cfg = |backends: Vec<String>| crate::config::ModelConfig {
            name: "llama3".into(),
            identifier: None,
            max_ctx: None,
            keep_alive: None,
            max_concurrent_requests: 1,
            backends,
        };

        // A port selector covers BOTH Ollama backends — only the first one
        // used to be targeted, so the model silently loaded on one of them.
        assert_eq!(
            config_targets(&state, &cfg(vec![":11434".into()])),
            vec![0, 1]
        );
        // An exact URL still resolves to exactly its backend.
        assert_eq!(
            config_targets(&state, &cfg(vec!["http://10.0.0.2:11434".into()])),
            vec![1]
        );
        // Overlapping selectors are deduped, keeping configuration order.
        assert_eq!(
            config_targets(&state, &cfg(vec!["10.0.0.3".into(), ":1234".into()])),
            vec![2]
        );
        // No list at all = every backend.
        assert_eq!(config_targets(&state, &cfg(vec![])), vec![0, 1, 2]);
        // An unmatched selector targets nothing...
        assert!(config_targets(&state, &cfg(vec!["10.9.9.9".into()])).is_empty());
        // ...and an empty selector must not silently match everything.
        assert!(config_targets(&state, &cfg(vec!["".into()])).is_empty());
    }

    /// A configured backend token is sent with health probes: without it the
    /// auth-gated mock answers 401 and reads as offline; with it the same
    /// backend is online and Ollama-typed.
    #[tokio::test]
    async fn probe_sends_configured_token() {
        let app = Router::new().route(
            "/api/tags",
            get(|headers: axum::http::HeaderMap| async move {
                if headers.get("authorization").and_then(|v| v.to_str().ok())
                    == Some("Bearer sekrit")
                {
                    Json(json!({ "models": [{ "name": "llama3" }]})).into_response()
                } else {
                    (
                        StatusCode::UNAUTHORIZED,
                        Json(json!({ "error": "unauthorized" })),
                    )
                        .into_response()
                }
            }),
        );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let url = format!("http://{addr}");
        let client = reqwest::Client::new();

        // No token: every probe request gets 401/404 -> offline.
        let probe = probe_backend(&client, &url, None, &HashSet::new(), PROBE_TIMEOUT).await;
        assert!(!probe.is_online);

        // With the token: online and Ollama-typed with its model listed.
        let probe = probe_backend(
            &client,
            &url,
            Some("sekrit"),
            &HashSet::new(),
            PROBE_TIMEOUT,
        )
        .await;
        assert!(probe.is_online);
        assert_eq!(probe.api_type, BackendApiType::Ollama);
        assert!(probe.available_models.contains("llama3"));
    }

    #[tokio::test]
    async fn apply_model_config_waits_for_a_busy_backend() {
        let (url, calls) = start_mock_backend().await;
        let state = Arc::new(AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1, // max concurrent per backend
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        ));
        {
            let mut backends = state.backends.lock_or_recover();
            backends[0].is_online = true;
            backends[0].api_type = BackendApiType::Ollama;
            backends[0].available_models = Arc::new(["llama3:latest".to_string()].into());
            // A generation is in flight — a load is refused outright while it runs.
            backends[0].active_requests = 1;
        }
        state
            .model_config
            .lock_or_recover()
            .push(crate::config::ModelConfig {
                name: "llama3".into(),
                identifier: None,
                max_ctx: None,
                keep_alive: None,
                max_concurrent_requests: 1,
                backends: Vec::new(),
            });

        apply_model_config(&state);

        // While the backend serves that request the entry waits: it is neither
        // loaded nor recorded as a failed op (it used to be rejected here and
        // never retried).
        tokio::time::sleep(Duration::from_millis(800)).await;
        assert!(
            calls.lock_or_recover().is_empty(),
            "no load may be issued while the backend is serving"
        );
        assert!(
            state.control_history.lock_or_recover().is_empty(),
            "the entry must be waiting, not abandoned"
        );

        // The request finishes; the load then proceeds on its own.
        state.backends.lock_or_recover()[0].active_requests = 0;

        let mut ok = false;
        for _ in 0..200 {
            if state
                .control_history
                .lock_or_recover()
                .back()
                .is_some_and(|r| r.ok)
            {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ok, "load should run once the backend goes idle");
        let calls = calls.lock_or_recover();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1["model"], "llama3:latest");
    }

    #[tokio::test]
    async fn apply_model_config_loads_missing_models() {
        let (url, calls) = start_mock_backend().await;
        let state = Arc::new(AppState::new(
            vec![(url.clone(), None)],
            30,
            86400,
            60,
            1, // max concurrent per backend
            "appconf.yaml".into(),
            Vec::new(),
            crate::reqlog::RequestLogger::disabled(),
            65_536,
            512 * 1024 * 1024,
        ));
        // llama3 is available but NOT resident (mock /api/ps lists only qwen2.5:7b).
        {
            let mut backends = state.backends.lock_or_recover();
            backends[0].is_online = true;
            backends[0].api_type = BackendApiType::Ollama;
            backends[0].available_models = Arc::new(["llama3:latest".to_string()].into());
        }
        state
            .model_config
            .lock_or_recover()
            .push(crate::config::ModelConfig {
                name: "llama3".into(),
                identifier: None,
                max_ctx: None,
                keep_alive: None,
                max_concurrent_requests: 1,
                backends: Vec::new(),
            });

        apply_model_config(&state);

        // Wait for the load op to finish and be recorded in history.
        let mut ok = false;
        for _ in 0..200 {
            if state
                .control_history
                .lock_or_recover()
                .back()
                .is_some_and(|r| r.ok)
            {
                ok = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(ok, "load should succeed");

        let calls = calls.lock_or_recover();
        assert_eq!(calls.len(), 1);
        // The mock speaks both Ollama and LM Studio, so the load may go out on
        // either path — what matters is exactly one load for the canonical name.
        assert_eq!(calls[0].1["model"], "llama3:latest"); // smart-matched canonical name
    }
}
