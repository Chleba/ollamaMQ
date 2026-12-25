use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet, VecDeque},
    fs,
    net::IpAddr,
    sync::{Arc, Mutex},
};
use tokio::sync::Notify;
use tracing::{debug, info, warn};

use super::api::{ApiFamily, ApiSet, BackendApiType};
use super::models::build_model_limits;
use super::task::Task;
use crate::lock::LockExt;

const BLOCKED_FILE: &str = "blocked_items.json";
/// What survives a restart: the block lists and the VIP / boost users. Lives in
/// `blocked_items.json` (the name predates VIP/boost); fields added later are
/// `#[serde(default)]` so files written by older versions still load.
#[derive(Serialize, Deserialize, Default)]
pub(super) struct BlockedConfig {
    pub(super) ips: HashSet<IpAddr>,
    pub(super) users: HashSet<String>,
    #[serde(default)]
    pub(super) vip_user: Option<String>,
    #[serde(default)]
    pub(super) boost_user: Option<String>,
}
/// One entry from LM Studio's native model list (`GET /api/v1/models`):
/// the model key, optional display name, and ids of currently loaded instances
/// (used by model control to resolve the `instance_id` for unloading).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LmModelInfo {
    pub key: String,
    pub display_name: Option<String>,
    pub loaded_instance_ids: Vec<String>,
}
#[derive(Clone, PartialEq, Eq)]
pub struct BackendStatus {
    pub url: String,
    /// Optional API key for this backend (from appconf.yaml), sent as
    /// `Authorization: Bearer <token>` on every request the proxy makes to
    /// it — proxied inference, metadata reads, health probes and model
    /// control ops. A configured token always wins: client-supplied Authorization/X-Api-Key headers are replaced with the backend token before dispatch.
    pub token: Option<String>,
    pub active_requests: usize,
    pub processed_count: usize,
    pub is_online: bool,
    pub api_type: BackendApiType,
    /// Reference-counted: replaced wholesale by each probe, but cloned by
    /// the TUI on every frame (a backend can list hundreds of models).
    pub available_models: Arc<HashSet<String>>,
    pub loaded_models: Arc<HashSet<String>>,
    /// True when the backend reported loaded-model data in its latest probe
    /// (Ollama `/api/ps` or LM Studio `/api/v1/models`). `false` means the
    /// loaded state is UNKNOWN (no such endpoint, or it is skipped as bad) —
    /// for such backends (e.g. vLLM) "available" implies "ready to serve".
    pub loaded_state_known: bool,
    /// Actual context window of each resident model, keyed by model name/key
    /// (Ollama `/api/ps` `context_length`; LM Studio loaded instance
    /// `config.context_length`). Used to detect resident models whose
    /// context doesn't match the configured `max_ctx`.
    pub loaded_ctx: HashMap<String, u64>,
    pub current_model: Option<String>,
    /// In-flight request count keyed by `model_concurrency_key`. Only
    /// populated for requests that carry a model; enforces the per-model
    /// `max_concurrent_requests` limits from appconf.yaml (Plan D).
    pub active_by_model: HashMap<String, u32>,
    /// True when the backend speaks the LM Studio native REST API
    /// (`/api/v1/models*`), which enables model load/unload control.
    pub lmstudio: bool,
    /// LM Studio native model list (empty for other backend types).
    /// Reference-counted for the same reason as `available_models`.
    pub native_models: Arc<Vec<LmModelInfo>>,
    /// Endpoints this backend is known to reject (remembered from probes);
    /// the health loop skips them until a full re-probe.
    pub known_bad_endpoints: HashSet<String>,
    /// API families learned (from real traffic) to be rejected by this
    /// backend, e.g. Ollama-family requests answered with an endpoint error
    /// by an LM Studio server. The scheduler excludes such backends for that
    /// family until a request of the family succeeds or the backend restarts.
    pub rejected_families: HashSet<ApiFamily>,
    /// Consecutive endpoint-rejection responses per API family; at 2 the
    /// family moves into `rejected_families`. Cleared on any success.
    pub family_fail_counts: HashMap<ApiFamily, u8>,
    /// API family pinned by this backend's `kind:` config key, empty when the
    /// family is to be learned from probes (see [`crate::config::Backend::kind`]).
    /// Configuration, not an observation: `apply_probe` keeps this value instead
    /// of the probe's, because a Laya-style backend answers nothing that
    /// identifies it and would otherwise be classified `???` forever.
    pub forced_api: ApiSet,
    /// Model names declared for this backend in `appconf.yaml` `models:`,
    /// resolved with the same selector that decides where models get loaded
    /// (`control::config_targets`). Admitted into `available_models` by
    /// `apply_probe` alongside whatever the probe discovered, because a name the
    /// operator wrote down is a name they will send requests for — and
    /// `model_routable` rejects any backend that does not list it.
    ///
    /// Only meaningful for backends that cannot list their own models (Laya has
    /// no listing endpoint); for backends that can, the union is a no-op in
    /// practice because the declared names are also the discovered ones.
    pub declared_models: Vec<String>,
    /// While `Some(t)` and `t` is in the future, the backend is cooling down
    /// after a failed inference call and takes no new inference requests.
    pub down_until: Option<std::time::Instant>,
    /// Consecutive failed inference calls; each one doubles the cooldown.
    pub fail_streak: u32,
}
pub struct AppState {
    pub queues: Mutex<HashMap<String, VecDeque<Task>>>,
    pub processing_counts: Mutex<HashMap<String, usize>>,
    pub processed_counts: Mutex<HashMap<String, usize>>,
    pub dropped_counts: Mutex<HashMap<String, usize>>,
    pub user_ips: Mutex<HashMap<String, IpAddr>>,
    pub blocked_ips: Mutex<HashSet<IpAddr>>,
    pub blocked_users: Mutex<HashSet<String>>,
    pub vip_user: Mutex<Option<String>>,
    pub boost_user: Mutex<Option<String>>,
    /// Round counter driving the boost user's every-other-turn slot. Atomic
    /// rather than a `Mutex` so it is not part of the lock stack the scheduler
    /// already holds while choosing a task.
    pub global_counter: std::sync::atomic::AtomicUsize,
    /// Fair-share scheduling scores, keyed by user. See [`FairShare`].
    pub fair_share: Mutex<HashMap<String, FairShare>>,
    pub notify: Notify,
    pub backend_freed: Notify,
    pub backends: Mutex<Vec<BackendStatus>>,
    /// Last backend index handed a request, for round-robin among equally
    /// loaded backends. Atomic for the same reason as `global_counter`.
    pub last_backend_idx: std::sync::atomic::AtomicUsize,
    pub timeout: u64,
    /// How long a request may wait when no backend can *ever* serve it
    /// (all offline / wrong API family / model absent everywhere) before the
    /// proxy answers 503 instead of letting the client hang. Requests that
    /// are merely waiting for a busy or loading backend are exempt.
    pub stuck_timeout: std::time::Duration,
    /// Shared HTTP client for proxying and backend control probes.
    pub client: reqwest::Client,
    /// In-flight model control operations, keyed by backend index
    /// (at most one per backend). Backends with an entry are treated as busy
    /// by the scheduler.
    pub control_ops: Mutex<HashMap<usize, crate::control::ControlOp>>,
    /// Recent finished control operations (bounded), for TUI feedback.
    pub control_history: Mutex<VecDeque<crate::control::ControlResult>>,
    /// `keep_alive` (seconds) sent with control "load" requests so explicitly
    /// loaded models stay resident (Ollama's own default is only 5 minutes).
    pub load_keep_alive: i64,
    /// Max simultaneous in-flight requests per backend (default 1 — the
    /// historical behavior). Per-model sub-limits come from `model_limits`.
    pub max_concurrent_per_backend: u32,
    /// Per-model concurrency limits keyed by `model_concurrency_key`; rebuilt
    /// whenever the model config changes. Unlisted models default to 1.
    pub model_limits: Mutex<HashMap<String, u32>>,
    /// Model configuration from `appconf.yaml` (models to load on backends,
    /// with load settings). Re-read with the TUI 'r' key.
    pub model_config: Mutex<Vec<crate::config::ModelConfig>>,
    /// Path of the model config file.
    pub model_config_path: String,
    /// Ring buffer of recent request/control events for the TUI Logs panel.
    pub logs: Mutex<VecDeque<LogEvent>>,
    /// Size-rotated request/response content logger (no-op when disabled).
    pub reqlog: crate::reqlog::RequestLogger,
    /// Max bytes of body content captured per record in the request log.
    pub log_content_limit: usize,
    /// Ceiling on `queued_bytes` (`settings.max_queued_bytes`).
    pub max_queued_bytes: u64,
    /// Bytes of request bodies currently waiting in the queues. Queued tasks
    /// own their whole body, so the per-user request cap alone still allowed
    /// gigabytes to pile up; this bounds it in bytes. Read and updated only
    /// under the `queues` lock, so the checks are atomic with the push/pop.
    pub queued_bytes: std::sync::atomic::AtomicU64,
    /// Base cooldown, in milliseconds, after a backend fails an inference
    /// call (`settings.backend_cooldown_secs`, default 5 s).
    pub backend_cooldown_ms: std::sync::atomic::AtomicU64,
    /// When set, the client address is taken from `X-Forwarded-For` /
    /// `X-Real-IP` instead of the TCP peer (see [`client_ip`]). Off by default:
    /// those headers are client-controlled, so trusting them is only safe when
    /// every request arrives through a proxy you operate.
    pub trust_forwarded_for: std::sync::atomic::AtomicBool,
}
/// One line of the TUI Logs panel: a request entering ("IN") or leaving
/// ("OUT") the proxy, or a model-control action ("CTL").
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LogEvent {
    pub at: std::time::SystemTime,
    /// "IN" | "OUT" | "CTL"
    pub dir: &'static str,
    pub user: String,
    pub model: Option<String>,
    pub backend: Option<String>,
    /// Status code or short note ("queued", "dropped", …).
    pub info: String,
    /// Optional body/response content preview (truncated to the configured
    /// limit) for IN/OUT events; None for drops and control actions.
    /// Reference-counted: the TUI snapshots the newest events on every frame,
    /// and these strings run to `log_content_limit` (64 KiB by default).
    pub content: Option<Arc<String>>,
}
/// Half-life of a user's fair-share score: load older than this counts half
/// as much when deciding whose turn it is.
/// Default base cooldown after a failed inference call.
pub const DEFAULT_BACKEND_COOLDOWN_MS: u64 = 5_000;
/// A request goes back to the queue at most this many times after a backend
/// failure; the next failure is answered to the client.
pub const MAX_REQUEUES: u8 = 2;
pub(super) const FAIR_SHARE_HALF_LIFE: std::time::Duration = std::time::Duration::from_secs(300);
/// Recent scheduling load for one user, as an exponentially decaying score.
///
/// Ordering used to be by `processed_counts`, which is cumulative since
/// startup and only counts fully delivered responses. Two things went wrong
/// with that: a client whose requests always failed or disconnected never
/// incremented it and so kept permanent priority over everyone else, and on a
/// long-lived proxy a newcomer started thousands of requests "behind" an
/// incumbent and monopolized every backend until it caught up. This score is
/// charged when a request is DISPATCHED — whatever the outcome — and halves
/// every [`FAIR_SHARE_HALF_LIFE`], so the order reflects recent load only.
#[derive(Clone, Copy, Debug)]
pub struct FairShare {
    pub(super) score: f64,
    /// Both the decay reference point and the user's last-seen time.
    pub(super) updated: std::time::Instant,
}
impl FairShare {
    pub(super) fn new(now: std::time::Instant) -> Self {
        Self {
            score: 0.0,
            updated: now,
        }
    }

    /// The score as of `now`, after decay. Cheap and side-effect free.
    pub(super) fn value_at(&self, now: std::time::Instant) -> f64 {
        let elapsed = now.saturating_duration_since(self.updated).as_secs_f64();
        self.score * 0.5f64.powf(elapsed / FAIR_SHARE_HALF_LIFE.as_secs_f64())
    }

    /// Roll the decay forward to `now` without adding load — marks the user
    /// as seen while keeping the decay maths exact.
    pub(super) fn touch(&mut self, now: std::time::Instant) {
        self.score = self.value_at(now);
        self.updated = now;
    }

    /// Roll forward and charge one dispatched request.
    pub(super) fn charge(&mut self, now: std::time::Instant) {
        self.touch(now);
        self.score += 1.0;
    }

    /// When this user was last seen (request arrived or was dispatched).
    pub(super) fn last_seen(&self) -> std::time::Instant {
        self.updated
    }
}
/// Longest a user with nothing queued and nothing in flight is kept in the
/// per-user bookkeeping.
pub(super) const USER_RETENTION: std::time::Duration = std::time::Duration::from_secs(3600);
/// Hard ceiling on tracked users; the least recently seen idle ones are
/// dropped beyond it, whatever their retention.
const MAX_TRACKED_USERS: usize = 10_000;
/// How often idle users are pruned.
pub(super) const USER_PRUNE_INTERVAL: std::time::Duration = std::time::Duration::from_secs(60);
/// Most requests one user may have waiting before further ones are refused.
pub(super) const MAX_QUEUED_PER_USER: usize = 100;
/// Body limit for `/api/blobs/{digest}`, which carries raw model layers rather
/// than JSON. Every other route uses `settings.max_body_bytes`.
pub const BLOB_BODY_LIMIT: usize = 1024 * 1024 * 1024;
/// How many log events to keep in the ring buffer.
const MAX_LOG_EVENTS: usize = 300;
/// How many of the newest events may keep their (potentially large) content; older ones have it stripped to bound memory.
const MAX_LOG_CONTENT_EVENTS: usize = 100;
impl AppState {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        backends: Vec<(String, Option<String>)>,
        timeout: u64,
        load_keep_alive: i64,
        stuck_timeout_secs: u64,
        max_concurrent_per_backend: u32,
        model_config_path: String,
        model_config: Vec<crate::config::ModelConfig>,
        reqlog: crate::reqlog::RequestLogger,
        log_content_limit: usize,
        max_queued_bytes: u64,
    ) -> Self {
        let saved = Self::load_blocked_items();
        // Which declared `models:` entries belong to which backend, resolved
        // once here with the same selector the loader uses. The names are not
        // put into `available_models` here: `apply_probe` stays the single
        // admission rule (see `BackendStatus::declared_models`), and the health
        // loop's first round runs immediately at startup.
        let urls: Vec<String> = backends.iter().map(|(u, _)| u.clone()).collect();
        let declared = crate::control::declared_models_for(&urls, &model_config);
        let backends = backends
            .into_iter()
            .enumerate()
            .map(|(i, (url, token))| BackendStatus {
                url,
                token,
                active_requests: 0,
                processed_count: 0,
                is_online: true,
                api_type: BackendApiType::Unknown,
                available_models: Arc::default(),
                loaded_models: Arc::default(),
                loaded_state_known: false,
                loaded_ctx: HashMap::new(),
                current_model: None,
                active_by_model: HashMap::new(),
                lmstudio: false,
                native_models: Arc::default(),
                known_bad_endpoints: HashSet::new(),
                rejected_families: HashSet::new(),
                family_fail_counts: HashMap::new(),
                forced_api: ApiSet::EMPTY,
                declared_models: declared.get(i).cloned().unwrap_or_default(),
                down_until: None,
                fail_streak: 0,
            })
            .collect();

        let client = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(timeout))
            .build()
            .unwrap();

        Self {
            queues: Mutex::new(HashMap::new()),
            processing_counts: Mutex::new(HashMap::new()),
            processed_counts: Mutex::new(HashMap::new()),
            dropped_counts: Mutex::new(HashMap::new()),
            user_ips: Mutex::new(HashMap::new()),
            blocked_ips: Mutex::new(saved.ips),
            blocked_users: Mutex::new(saved.users),
            vip_user: Mutex::new(saved.vip_user),
            boost_user: Mutex::new(saved.boost_user),
            global_counter: std::sync::atomic::AtomicUsize::new(0),
            fair_share: Mutex::new(HashMap::new()),
            notify: Notify::new(),
            backend_freed: Notify::new(),
            backends: Mutex::new(backends),
            last_backend_idx: std::sync::atomic::AtomicUsize::new(0),
            timeout,
            stuck_timeout: std::time::Duration::from_secs(stuck_timeout_secs),
            client,
            control_ops: Mutex::new(HashMap::new()),
            control_history: Mutex::new(VecDeque::new()),
            load_keep_alive,
            max_concurrent_per_backend,
            model_limits: Mutex::new(build_model_limits(&model_config)),
            model_config: Mutex::new(model_config),
            model_config_path,
            logs: Mutex::new(VecDeque::new()),
            reqlog,
            log_content_limit,
            max_queued_bytes,
            queued_bytes: std::sync::atomic::AtomicU64::new(0),
            backend_cooldown_ms: std::sync::atomic::AtomicU64::new(DEFAULT_BACKEND_COOLDOWN_MS),
            trust_forwarded_for: std::sync::atomic::AtomicBool::new(false),
        }
    }

    /// Pin the API family of backends whose `appconf.yaml` entry carried a
    /// `kind:` (`[(url, token)]` order is the config order — the caller passes
    /// one entry per backend, in the same order, empty when the backends came
    /// from `--backend-urls`). An empty/unknown `kind:` leaves that backend to
    /// probe classification.
    ///
    /// Must run BEFORE the health loop starts: the pin is what makes an
    /// undetectable backend routable from the first probe round, and applying it
    /// later would let a round classify it as `???` in between.
    pub fn apply_backend_kinds(&self, kinds: &[Option<String>]) {
        let mut backends = self.backends.lock_or_recover();
        for (b, kind) in backends.iter_mut().zip(kinds) {
            let Some(pinned) = ApiSet::from_kind(kind.as_deref()) else {
                if let Some(k) = kind.as_deref().filter(|k| !k.trim().is_empty()) {
                    warn!(
                        "Backend {} has unknown kind '{}' — classifying it from probes instead",
                        b.url, k
                    );
                }
                continue;
            };
            b.forced_api = pinned;
            b.api_type = pinned;
            info!(
                "Backend {} kind pinned to {} (probes will not override it)",
                b.url,
                pinned.display()
            );
        }
    }

    fn load_blocked_items() -> BlockedConfig {
        fs::read_to_string(BLOCKED_FILE)
            .ok()
            .and_then(|content| serde_json::from_str::<BlockedConfig>(&content).ok())
            .unwrap_or_default()
    }

    fn save_blocked_items(&self) {
        let config = BlockedConfig {
            ips: self.blocked_ips.lock_or_recover().clone(),
            users: self.blocked_users.lock_or_recover().clone(),
            vip_user: self.vip_user.lock_or_recover().clone(),
            boost_user: self.boost_user.lock_or_recover().clone(),
        };
        if let Ok(content) = serde_json::to_string_pretty(&config) {
            let _ = fs::write(BLOCKED_FILE, content);
        }
    }

    /// Toggle `user_id` as the VIP (absolute priority). Setting it clears the
    /// same user's boost, and the choice is saved across restarts.
    pub fn toggle_vip(&self, user_id: &str) {
        toggle_exclusive(&self.vip_user, &self.boost_user, user_id);
        self.save_blocked_items();
    }

    /// Toggle `user_id` as the boosted user. Setting it clears the same user's
    /// VIP, and the choice is saved across restarts.
    pub fn toggle_boost(&self, user_id: &str) {
        toggle_exclusive(&self.boost_user, &self.vip_user, user_id);
        self.save_blocked_items();
    }

    pub fn block_ip(&self, ip: IpAddr) {
        {
            let mut ips = self.blocked_ips.lock_or_recover();
            ips.insert(ip);
        }
        self.save_blocked_items();
        warn!("IP blocked: {}", ip);
    }

    pub fn block_user(&self, user_id: String) {
        {
            let mut users = self.blocked_users.lock_or_recover();
            users.insert(user_id.clone());
        }
        self.save_blocked_items();
        warn!("User blocked: {}", user_id);
    }

    #[allow(dead_code)]
    pub fn unblock_ip(&self, ip: IpAddr) {
        {
            let mut ips = self.blocked_ips.lock_or_recover();
            ips.remove(&ip);
        }
        self.save_blocked_items();
        info!("IP unblocked: {}", ip);
    }

    #[allow(dead_code)]
    pub fn unblock_user(&self, user_id: &str) {
        {
            let mut users = self.blocked_users.lock_or_recover();
            users.remove(user_id);
        }
        self.save_blocked_items();
        info!("User unblocked: {}", user_id);
    }

    pub fn is_ip_blocked(&self, ip: &IpAddr) -> bool {
        self.blocked_ips.lock_or_recover().contains(ip)
    }

    pub fn is_user_blocked(&self, user_id: &str) -> bool {
        self.blocked_users.lock_or_recover().contains(user_id)
    }

    /// Append an event to the logs ring buffer (bounded).
    pub fn log_event(&self, ev: LogEvent) {
        let mut logs = self.logs.lock_or_recover();
        logs.push_back(ev);
        while logs.len() > MAX_LOG_EVENTS {
            logs.pop_front();
        }
        // Bound memory: only the newest MAX_LOG_CONTENT_EVENTS may keep
        // their (potentially large) content — strip it from older events,
        // walking the ring from the front (oldest first).
        let mut content_events = logs.iter().filter(|e| e.content.is_some()).count();
        let mut i = 0;
        while content_events > MAX_LOG_CONTENT_EVENTS {
            if let Some(e) = logs.get_mut(i).filter(|e| e.content.is_some()) {
                e.content = None;
                content_events -= 1;
            }
            i += 1;
        }
    }
}
/// Toggle `id` in `slot`, clearing it from `other` when it was just set, so a
/// user is never both VIP and boosted.
pub(super) fn toggle_exclusive(
    slot: &Mutex<Option<String>>,
    other: &Mutex<Option<String>>,
    id: &str,
) {
    {
        let mut s = slot.lock_or_recover();
        if s.as_deref() == Some(id) {
            *s = None;
            return;
        }
        *s = Some(id.to_string());
    }
    let mut o = other.lock_or_recover();
    if o.as_deref() == Some(id) {
        *o = None;
    }
}
/// Give back the queue-memory budget held by a task that has left a queue.
/// Saturating, so a task queued outside the normal enqueue path can never wrap
/// the counter and lock out every later request.
pub(super) fn release_queued_bytes(state: &AppState, bytes: u64) {
    let _ = state.queued_bytes.try_update(
        std::sync::atomic::Ordering::Relaxed,
        std::sync::atomic::Ordering::Relaxed,
        |held| Some(held.saturating_sub(bytes)),
    );
}
/// Drop per-user bookkeeping for users that are gone.
///
/// Every one of these maps is keyed by the client-supplied `X-User-ID` header
/// and nothing ever removed from them, so a client could grow them without
/// bound just by varying the header. A user is prunable only while nothing of
/// theirs is queued or in flight; beyond that they are kept for
/// [`USER_RETENTION`] so the dashboard still shows recent activity, and the
/// least recently seen are dropped early once more than [`MAX_TRACKED_USERS`]
/// are tracked.
pub(super) fn prune_idle_users(state: &AppState, retention: std::time::Duration) {
    let now = std::time::Instant::now();

    // Candidates: nothing queued, nothing being served.
    let mut idle: Vec<(String, std::time::Instant)> = {
        let queues = state.queues.lock_or_recover();
        let processing = state.processing_counts.lock_or_recover();
        let scores = state.fair_share.lock_or_recover();
        scores
            .iter()
            .filter(|(u, _)| {
                queues.get(*u).is_none_or(|q| q.is_empty())
                    && processing.get(*u).copied().unwrap_or(0) == 0
            })
            .map(|(u, s)| (u.clone(), s.last_seen()))
            .collect()
    };
    if idle.is_empty() {
        return;
    }

    // Stalest first, so an over-cap trim drops the least recently seen.
    idle.sort_by_key(|(_, seen)| *seen);
    let tracked = state.fair_share.lock_or_recover().len();
    let over_cap = tracked.saturating_sub(MAX_TRACKED_USERS);

    let mut remove: Vec<String> = idle
        .iter()
        .enumerate()
        .filter(|(i, (_, seen))| *i < over_cap || now.saturating_duration_since(*seen) > retention)
        .map(|(_, (user, _))| user.clone())
        .collect();
    if remove.is_empty() {
        return;
    }

    // Re-check emptiness while removing: a request may have arrived since the
    // candidate list was built, and dropping a queue with a task still in it
    // would lose that request.
    {
        let mut queues = state.queues.lock_or_recover();
        remove.retain(|u| queues.get(u).is_none_or(|q| q.is_empty()));
        for u in &remove {
            queues.remove(u);
        }
    }
    for u in &remove {
        state.processing_counts.lock_or_recover().remove(u);
        state.processed_counts.lock_or_recover().remove(u);
        state.dropped_counts.lock_or_recover().remove(u);
        state.user_ips.lock_or_recover().remove(u);
        state.fair_share.lock_or_recover().remove(u);
    }
    debug!("pruned {} idle user(s) from per-user state", remove.len());
}
