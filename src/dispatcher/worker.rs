use axum::{
    body::Bytes,
    http::{HeaderMap, StatusCode},
};
use futures_util::StreamExt;
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};
use tracing::{debug, warn};

use super::api::{families_for_route, is_inference_path, is_metadata_path};
use super::families::{apply_family_learning, family_compatible, is_endpoint_rejection};
use super::health::{backend_cooling, health_check_round, mark_backend_failed, mark_backend_ok};
use super::models::{
    backend_has_capacity, model_concurrency_key, model_loaded_on, model_pin_for, model_routable,
    pin_url_matches,
};
use super::state::{
    AppState, FairShare, LogEvent, MAX_REQUEUES, USER_PRUNE_INTERVAL, USER_RETENTION,
    prune_idle_users, release_queued_bytes,
};
use super::task::{ResponsePart, Task};
use crate::lock::LockExt;

/// Attach the backend's configured auth token to outgoing `headers`. A
/// configured token ALWAYS wins: it replaces any client-supplied
/// `Authorization` header and any client `X-Api-Key` header is removed, so
/// client credentials (which authenticate the client to the proxy, not the
/// proxy to the backend) never leak upstream. Without a configured token,
/// client headers pass through untouched. A token that cannot be encoded as
/// an HTTP header value is skipped rather than failing the request (client
/// credentials are stripped regardless).
fn attach_backend_token(headers: &mut HeaderMap, token: Option<&str>) {
    let t = match token {
        Some(t) => t,
        None => return,
    };
    headers.remove(axum::http::header::AUTHORIZATION);
    headers.remove("x-api-key");
    if let Ok(v) = format!("Bearer {}", t).parse() {
        headers.insert(axum::http::header::AUTHORIZATION, v);
    }
}
pub async fn run_worker(state: Arc<AppState>) {
    let client = state.client.clone();
    let mut current_idx = 0;

    // Background Health Check
    let health_state = state.clone();
    let health_client = client.clone();
    tokio::spawn(async move {
        let mut cycle: u32 = 0;
        loop {
            // Every ~1 min do a full re-probe of all endpoints so remembered
            // "bad" ones are re-verified (the backend may have been upgraded).
            let full_reprobe = cycle.is_multiple_of(6);
            cycle += 1;
            health_check_round(
                &health_state,
                &health_client,
                full_reprobe,
                crate::control::PROBE_TIMEOUT,
            )
            .await;
            tokio::time::sleep(std::time::Duration::from_secs(10)).await;
        }
    });

    // Bound the per-user bookkeeping (see `prune_idle_users`).
    let prune_state = state.clone();
    tokio::spawn(async move {
        loop {
            tokio::time::sleep(USER_PRUNE_INTERVAL).await;
            prune_idle_users(&prune_state, USER_RETENTION);
        }
    });

    loop {
        let selection_opt = {
            // Snapshot the model config once, before the queues lock, so the
            // per-task pin lookup below never takes model_config (lock order:
            // model_config -> queues -> backends).
            let configs = state.model_config.lock_or_recover().clone();
            let mut queues = state.queues.lock_or_recover();
            // Backends with a model control op (load/unload) in flight are treated as
            // busy: loading a new model can evict whatever is currently running.
            let control_busy: HashSet<usize> = state
                .control_ops
                .lock_or_recover()
                .keys()
                .copied()
                .collect();
            // Model pins for every queued task, computed BEFORE taking the
            // backends lock (the model_config lock must not nest under it —
            // config reloads run concurrently). A pin restricts a model's
            // requests to the backends listed in appconf.yaml (strict).
            let task_pins: HashMap<(String, usize), Vec<String>> = queues
                .iter()
                .flat_map(|(user, q)| {
                    q.iter()
                        .enumerate()
                        .filter_map(|(pos, t)| match &t.requested_model {
                            Some(model) => {
                                model_pin_for(model, &configs).map(|pin| ((user.clone(), pos), pin))
                            }
                            None => None,
                        })
                })
                .collect();
            let mut backends = state.backends.lock_or_recover();
            let mut last_idx = state
                .last_backend_idx
                .load(std::sync::atomic::Ordering::Relaxed);

            // 1. Pick a user and peek at their front task to know required API family
            let vip = state.vip_user.lock_or_recover().clone();
            let boost = state.boost_user.lock_or_recover().clone();
            let counter = state
                .global_counter
                .load(std::sync::atomic::Ordering::Relaxed);

            let mut active_users: Vec<String> = queues
                .iter()
                .filter(|(_, q)| !q.is_empty())
                .map(|(u, _)| u.clone())
                .collect();

            if active_users.is_empty() {
                None
            } else {
                {
                    // Least recent load first. One acquisition for the whole
                    // sort: the comparator used to lock and release the counts
                    // twice per comparison — O(n log n) acquisitions, nested
                    // inside the four locks already held here.
                    let now = std::time::Instant::now();
                    let scores = state.fair_share.lock_or_recover();
                    active_users.sort_by(|a, b| {
                        let a_load = scores.get(a).map_or(0.0, |s| s.value_at(now));
                        let b_load = scores.get(b).map_or(0.0, |s| s.value_at(now));
                        a_load
                            .partial_cmp(&b_load)
                            .unwrap_or(std::cmp::Ordering::Equal)
                            .then_with(|| a.cmp(b))
                    });
                }

                // Build candidate order: VIP first, then boost on every other
                // turn, then fair-share round-robin over the rest. The order is
                // a permutation of `active_users` held as indices — it used to
                // be built by cloning the user ids into two more Vec<String>
                // and de-duplicating with O(n) string comparisons.
                let mut order: Vec<usize> = Vec::with_capacity(active_users.len());
                let position_of = |name: &String| active_users.iter().position(|u| u == name);
                if let Some(i) = vip.as_ref().and_then(&position_of) {
                    order.push(i);
                }
                if counter.is_multiple_of(2)
                    && let Some(i) = boost.as_ref().and_then(&position_of)
                    && !order.contains(&i)
                {
                    order.push(i);
                }
                if current_idx >= active_users.len() {
                    current_idx = 0;
                }
                let rest: Vec<usize> = (0..active_users.len())
                    .filter(|i| !order.contains(i))
                    .collect();
                current_idx += 1;
                if !rest.is_empty() {
                    let start = current_idx % rest.len();
                    order.extend(rest[start..].iter().copied());
                    order.extend(rest[..start].iter().copied());
                }

                let limits = state.model_limits.lock_or_recover();
                let sel_now = std::time::Instant::now();

                // Try users in candidate order. Within a user's queue, pick
                // the FIRST routable task (not just the front) so an
                // unroutable request — e.g. an Ollama-family call with every
                // Ollama backend offline — can't starve everything behind it.
                let mut selection: Option<(String, Task, usize, String, Option<String>, bool)> =
                    None;
                'users: for &ui in &order {
                    let user_id = &active_users[ui];
                    let queue_len = queues.get(user_id).map(|q| q.len()).unwrap_or(0);
                    for pos in 0..queue_len {
                        let task_ref = match queues.get(user_id).and_then(|q| q.get(pos)) {
                            Some(t) => t,
                            None => continue,
                        };
                        let route_families = families_for_route(&task_ref.method, &task_ref.path);
                        // Metadata reads are cheap and don't use the model
                        // runner: they ignore backend capacity and in-flight
                        // control ops, and are not accounted against either.
                        let metadata = is_metadata_path(&task_ref.path);
                        debug!(
                            "Request for user {}: pos={} path={} family={:?}",
                            user_id, pos, task_ref.path, route_families
                        );

                        // Backend pin for this task (pre-computed above, before
                        // the backends lock): Some(urls) restricts routing to
                        // exactly those backends; None = no restriction.
                        let pin = task_pins.get(&(user_id.clone(), pos)).cloned();

                        // Find eligible backends: online, has capacity (global per-backend
                        // cap + per-model limit), and support the required API + Model.
                        // `limits` is taken once per selection round, above —
                        // it used to be locked and dropped for every task examined.
                        let model_key = task_ref
                            .requested_model
                            .as_deref()
                            .map(model_concurrency_key);
                        let model_limit = match &model_key {
                            Some(k) => limits.get(k).copied().unwrap_or(1),
                            None => 0, // unused for model-less requests
                        };
                        let mut eligible_indices: Vec<usize> = backends.iter()
                            .enumerate()
                            .filter(|(i, b)| {
                                let online = b.is_online;
                                let free = metadata
                                    || backend_has_capacity(
                                        b,
                                        model_key.as_deref(),
                                        model_limit,
                                        state.max_concurrent_per_backend,
                                    );
                                let no_op = metadata || !control_busy.contains(i);
                                // A backend cooling down after a failed
                                // call takes no new work (metadata excepted).
                                let cooling = !metadata && backend_cooling(b, sel_now);
                                if cooling {
                                    debug!("Backend {} rejected: cooling down", b.url);
                                    return false;
                                }
                                if !online || !free || !no_op {
                                    debug!(
                                        "Backend {} rejected: online={}, active={}/{}, control_op={}",
                                        b.url,
                                        online,
                                        b.active_requests,
                                        state.max_concurrent_per_backend,
                                        !no_op
                                    );
                                }
                                online && free && no_op
                            })
                            .filter(|(_, b)| {
                                // The backend must speak the request's API dialect — ALWAYS,
                                // even when a specific model is requested. (Previously this was
                                // only checked in the no-model case, which let Ollama-family
                                // requests reach LM Studio backends that merely listed a
                                // matching model.) Unknown-type backends are allowed until the
                                // health check classifies them; families observed rejecting
                                // real traffic are excluded (see apply_family_learning).
                                if !family_compatible(b, route_families) {
                                    debug!(
                                        "Backend {} rejected: route families {:?} not supported by {:?}",
                                        b.url, route_families, b.api_type
                                    );
                                    return false;
                                }

                                // If a specific model is requested, backend MUST also have it.
                                match &task_ref.requested_model {
                                    Some(model) => {
                                        let has_model = model_routable(model, &b.available_models);
                                        if !has_model {
                                            debug!(
                                                "Backend {} rejected: model '{}' not found. Available: {:?}",
                                                b.url, model, b.available_models
                                            );
                                        }
                                        has_model
                                    }
                                    None => true,
                                }
                            })
                            .map(|(i, _)| i)
                            .collect();

                        // Apply the pin filter upstream of tiering/selection: a
                        // pinned model may only be served by its listed backends.
                        if let Some(ref pins) = pin {
                            eligible_indices.retain(|&i| {
                                pins.iter().any(|p| pin_url_matches(p, &backends[i].url))
                            });
                        }

                        // Model-load-aware selection among eligible backends (see model_loaded_on):
                        //   tier 1 — the requested model is confirmed loaded on the backend, or the
                        //            backend doesn't report loaded state at all (e.g. vLLM: "available"
                        //            means "ready to serve");
                        //   tier 2 — the backend reports loaded state but has nothing loaded (cold
                        //            start; loading the requested model evicts nothing);
                        //   tier 3 — last resort: the backend has a DIFFERENT model loaded; on-demand
                        //            loading would evict it (slow, and may fail).
                        // No eligible backend (all busy, offline or cooling): there is
                        // nothing to tier, and the request waits below.
                        let eligible_indices = if eligible_indices.is_empty() {
                            eligible_indices
                        } else if let Some(ref model) = task_ref.requested_model {
                            let tier1: Vec<usize> = eligible_indices
                                .iter()
                                .cloned()
                                .filter(|&i| {
                                    let b = &backends[i];
                                    model_loaded_on(b, model) || !b.loaded_state_known
                                })
                                .collect();
                            if !tier1.is_empty() {
                                if tier1.len() < eligible_indices.len() {
                                    debug!(
                                        "model '{}' ready on {} of {} eligible backend(s) — routing to loaded backend(s)",
                                        model,
                                        tier1.len(),
                                        eligible_indices.len()
                                    );
                                }
                                tier1
                            } else {
                                let tier2: Vec<usize> = eligible_indices
                                    .iter()
                                    .cloned()
                                    .filter(|&i| {
                                        let b = &backends[i];
                                        b.loaded_state_known && b.loaded_models.is_empty()
                                    })
                                    .collect();
                                if !tier2.is_empty() {
                                    debug!(
                                        "no backend has model '{}' loaded; using cold backend(s) (nothing loaded to evict)",
                                        model
                                    );
                                    tier2
                                } else {
                                    warn!(
                                        "no backend has model '{}' loaded and every eligible backend has a different model loaded; falling back to on-demand load (may evict a loaded model)",
                                        model
                                    );
                                    eligible_indices
                                }
                            }
                        } else {
                            eligible_indices
                        };

                        if eligible_indices.is_empty() {
                            // Can this request EVER be served in the current known state? If
                            // some backend is family-compatible and (has the model / needs no
                            // model), it may just be busy or loading — keep waiting. Otherwise
                            // nothing will ever pick it up: warn once, then fail fast with 503
                            // after stuck_timeout instead of letting the client hang forever.
                            let satisfiable = backends.iter().any(|b| {
                                family_compatible(b, route_families)
                                    && match &task_ref.requested_model {
                                        // A pinned model is only satisfiable by a backend
                                        // that also passes the pin filter — strict pinning
                                        // fails with 503 instead of routing elsewhere.
                                        Some(model) => {
                                            model_routable(model, &b.available_models)
                                                && pin.as_ref().is_none_or(|pins| {
                                                    pins.iter().any(|p| pin_url_matches(p, &b.url))
                                                })
                                        }
                                        None => true,
                                    }
                            });

                            if !satisfiable && task_ref.queued_at.elapsed() >= state.stuck_timeout {
                                let dropped = queues.get_mut(user_id).unwrap().remove(pos).unwrap();
                                release_queued_bytes(&state, dropped.body.len() as u64);
                                state
                                    .global_counter
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                let waited = dropped.queued_at.elapsed().as_secs();
                                // Pinned models get a distinct, user-diagnosable message.
                                let (log_info, error_msg) = match &pin {
                                    Some(_) => {
                                        let model =
                                            dropped.requested_model.clone().unwrap_or_default();
                                        (
                                            format!(
                                                "503 no pinned backend can serve model '{}' (waited {}s)",
                                                model, waited
                                            ),
                                            format!(
                                                "no configured backend available for model '{}'",
                                                model
                                            ),
                                        )
                                    }
                                    None => (
                                        format!("503 no backend can serve (waited {}s)", waited),
                                        "no backend available to serve this request".to_string(),
                                    ),
                                };
                                let mut dropped_counts = state.dropped_counts.lock_or_recover();
                                *dropped_counts.entry(user_id.clone()).or_insert(0) += 1;
                                drop(dropped_counts);
                                state.log_event(LogEvent {
                                    at: std::time::SystemTime::now(),
                                    dir: "OUT",
                                    user: user_id.clone(),
                                    model: dropped.requested_model.clone(),
                                    backend: None,
                                    info: log_info,
                                    content: None,
                                });
                                let responder = dropped.responder;
                                tokio::spawn(async move {
                                    let body =
                                        serde_json::json!({ "error": error_msg }).to_string();
                                    let mut headers = HeaderMap::new();
                                    headers.insert(
                                        axum::http::header::CONTENT_TYPE,
                                        axum::http::HeaderValue::from_static("application/json"),
                                    );
                                    let _ = responder
                                        .send(ResponsePart::Status(
                                            StatusCode::SERVICE_UNAVAILABLE,
                                            headers,
                                        ))
                                        .await;
                                    let _ = responder
                                        .send(ResponsePart::Chunk(Bytes::from(body)))
                                        .await;
                                });
                                continue 'users;
                            }

                            if !task_ref.stuck_warned {
                                let msg_prefix = if satisfiable {
                                    match &pin {
                                        // Satisfiable: some pinned backend may still serve
                                        // the request, so there is no 503 to promise — we
                                        // are merely waiting for it.
                                        Some(pins) => format!(
                                            "model '{}' is pinned to backend(s) {} which are not currently eligible; waiting for a pinned backend to become eligible",
                                            task_ref.requested_model.as_deref().unwrap_or("-"),
                                            pins.join(", ")
                                        ),
                                        None => "No backend free".to_string(),
                                    }
                                } else {
                                    match &pin {
                                        Some(pins) => format!(
                                            "no backend can serve model '{}' (pinned to: {}); will fail with 503 after {}s",
                                            task_ref.requested_model.as_deref().unwrap_or("-"),
                                            pins.join(", "),
                                            state.stuck_timeout.as_secs()
                                        ),
                                        None => format!(
                                            "No backend can serve; will fail with 503 after {}s",
                                            state.stuck_timeout.as_secs()
                                        ),
                                    }
                                };
                                warn!(
                                    "{} for {} {} (model: {}, family: {:?}) for user {}",
                                    msg_prefix,
                                    task_ref.method,
                                    task_ref.path,
                                    task_ref.requested_model.as_deref().unwrap_or("-"),
                                    route_families,
                                    user_id
                                );
                                if let Some(task_mut) =
                                    queues.get_mut(user_id).and_then(|q| q.get_mut(pos))
                                {
                                    task_mut.stuck_warned = true;
                                }
                            }
                            continue;
                        }

                        let task = queues.get_mut(user_id).unwrap().remove(pos).unwrap();
                        release_queued_bytes(&state, task.body.len() as u64);
                        state
                            .global_counter
                            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        // Charge the user for the work now, not on success:
                        // a request that fails or is abandoned still consumed
                        // a backend, and must not buy priority for the next.
                        {
                            let now = std::time::Instant::now();
                            state
                                .fair_share
                                .lock_or_recover()
                                .entry(user_id.clone())
                                .or_insert_with(|| FairShare::new(now))
                                .charge(now);
                        }

                        // Round-Robin among eligible backends with min connections
                        let min_conns = eligible_indices
                            .iter()
                            .map(|&i| backends[i].active_requests)
                            .min()
                            .unwrap();
                        let candidates_backends: Vec<usize> = eligible_indices
                            .iter()
                            .cloned()
                            .filter(|&i| backends[i].active_requests == min_conns)
                            .collect();
                        let candidate_pos = candidates_backends
                            .iter()
                            .position(|&i| i > last_idx)
                            .unwrap_or(0);
                        let selected_backend_idx = candidates_backends[candidate_pos];

                        last_idx = selected_backend_idx;
                        state
                            .last_backend_idx
                            .store(last_idx, std::sync::atomic::Ordering::Relaxed);
                        if !metadata {
                            backends[selected_backend_idx].active_requests += 1;
                            if let Some(ref m) = task.requested_model {
                                let k = model_concurrency_key(m);
                                *backends[selected_backend_idx]
                                    .active_by_model
                                    .entry(k)
                                    .or_insert(0) += 1;
                            }
                            backends[selected_backend_idx].current_model =
                                task.requested_model.clone();
                        }

                        selection = Some((
                            user_id.clone(),
                            task,
                            selected_backend_idx,
                            backends[selected_backend_idx].url.clone(),
                            backends[selected_backend_idx].token.clone(),
                            metadata,
                        ));
                        break 'users;
                    }
                }

                selection
            }
        };

        match selection_opt {
            Some((user_id, task, backend_idx, backend_url, backend_token, metadata)) => {
                let state_clone = state.clone();
                let client_clone = client.clone();
                let url = format!("{}{}", backend_url, task.path);

                tokio::spawn(async move {
                    let log_model = task.requested_model.clone();
                    let route_families = families_for_route(&task.method, &task.path);
                    let log_out =
                        |info: String, backend: Option<String>, content: Option<Arc<String>>| {
                            state_clone.log_event(LogEvent {
                                at: std::time::SystemTime::now(),
                                dir: "OUT",
                                user: user_id.clone(),
                                model: log_model.clone(),
                                backend,
                                info,
                                content,
                            });
                        };

                    // Set only when a response was delivered to the client in
                    // full; `processed_count` used to be bumped on every exit
                    // path, so the TUI counted blocked, abandoned and errored
                    // requests as throughput.
                    let mut delivered = false;
                    // Backend health bookkeeping and requeue decision.
                    let inference = !metadata && is_inference_path(&task.path);
                    let mut host_failed = false;
                    let mut host_ok = false;
                    let mut requeue_now = false;

                    let is_blocked = {
                        let user_ips = state_clone.user_ips.lock_or_recover();
                        let blocked_ips = state_clone.blocked_ips.lock_or_recover();
                        let blocked_users = state_clone.blocked_users.lock_or_recover();
                        blocked_users.contains(&user_id)
                            || user_ips
                                .get(&user_id)
                                .map(|ip| blocked_ips.contains(ip))
                                .unwrap_or(false)
                    };

                    if is_blocked || task.responder.is_closed() {
                        let mut dropped = state_clone.dropped_counts.lock_or_recover();
                        *dropped.entry(user_id.clone()).or_insert(0) += 1;
                        log_out("dropped (blocked)".into(), Some(backend_url.clone()), None);
                    } else {
                        {
                            let mut processing = state_clone.processing_counts.lock_or_recover();
                            *processing.entry(user_id.clone()).or_insert(0) += 1;
                        }

                        // Response size + bounded content prefix for the
                        // request log (appends stop at log_content_limit, but
                        // total_bytes keeps counting).
                        let mut total_bytes: u64 = 0;
                        let mut content_acc: Vec<u8> = Vec::new();
                        // `task.method`/`task.path` are moved into the request
                        // builder below; capture strings for log records.
                        let method_str = task.method.to_string();
                        let path_str = task.path.clone();

                        // Attach this backend's configured auth token; it
                        // overrides any client credentials (which never reach
                        // the backend).
                        let mut headers = task.headers.clone();
                        attach_backend_token(&mut headers, backend_token.as_deref());

                        let res_fut = client_clone
                            .request(task.method.clone(), &url)
                            .headers(headers)
                            .body(task.body.clone())
                            .send();

                        // Race the upstream call against the client hanging up.
                        // A non-streaming backend (Ollama with `stream:false`) sends no
                        // headers until generation finishes, so without this the proxy
                        // would never notice an abandoned request and the backend would
                        // run it to completion. Dropping `res_fut` closes the upstream
                        // connection, which is how Ollama learns to cancel.
                        let mut client_gone = false;
                        let res = tokio::select! {
                            r = res_fut => {
                                let outcome = r;
                                // A 5xx or a transport error (not a timeout: a slow
                                // call is not a dead host) counts against the backend.
                                // The request goes back to the queue instead of failing,
                                // up to MAX_REQUEUES times, while the client still waits.
                                host_failed = inference
                                    && match &outcome {
                                        Ok(r) => r.status().is_server_error(),
                                        Err(e) => !e.is_timeout(),
                                    };
                                host_ok = inference
                                    && matches!(&outcome, Ok(r) if !r.status().is_server_error());
                                requeue_now = host_failed
                                    && task.requeues < MAX_REQUEUES
                                    && !task.responder.is_closed();
                                if requeue_now {
                                    let why = match &outcome {
                                        Ok(r) => format!("status {}", r.status().as_u16()),
                                        Err(e) => format!("error: {}", e),
                                    };
                                    warn!(
                                        "Backend {} failed {} {} for user {} ({}); requeued ({}/{})",
                                        backend_url,
                                        method_str,
                                        path_str,
                                        user_id,
                                        why,
                                        task.requeues + 1,
                                        MAX_REQUEUES
                                    );
                                    log_out(
                                        format!("requeued after backend failure ({})", why),
                                        Some(backend_url.clone()),
                                        None,
                                    );
                                }
                                if requeue_now { None } else { Some(outcome) }
                            }
                            _ = task.responder.closed() => {
                                client_gone = true;
                                None
                            }
                        };

                        match res {
                            None => {
                                if client_gone {
                                    let mut dropped = state_clone.dropped_counts.lock_or_recover();
                                    *dropped.entry(user_id.clone()).or_insert(0) += 1;
                                    drop(dropped);
                                    state_clone.reqlog.log(crate::reqlog::ReqRecord {
                                        ts: crate::reqlog::now_unix_millis(),
                                        dir: "OUT",
                                        user: task.user.clone(),
                                        model: log_model.clone(),
                                        backend: Some(backend_url.clone()),
                                        method: method_str.clone(),
                                        path: path_str.clone(),
                                        status: None,
                                        bytes: Some(0),
                                        content_type: None,
                                        content: Some(Arc::new(
                                            "client disconnected before response; upstream request cancelled"
                                                .to_string(),
                                        )),
                                    });
                                    log_out(
                                        "dropped (client gone, upstream cancelled)".into(),
                                        Some(backend_url.clone()),
                                        None,
                                    );
                                }
                            }
                            Some(Ok(response)) => {
                                let status = response.status();
                                let mut headers = response.headers().clone();
                                headers.remove(axum::http::header::TRANSFER_ENCODING);
                                headers.remove(axum::http::header::CONTENT_LENGTH);
                                let resp_content_type = headers
                                    .get(axum::http::header::CONTENT_TYPE)
                                    .and_then(|v| v.to_str().ok())
                                    .map(str::to_string);

                                if task
                                    .responder
                                    .send(ResponsePart::Status(status, headers))
                                    .await
                                    .is_ok()
                                {
                                    let mut stream = response.bytes_stream();
                                    let mut client_disconnected = false;
                                    // Keep a short prefix of the first body chunk so we can
                                    // tell "endpoint rejected" error bodies apart from normal
                                    // application errors (learning hook below).
                                    let mut first_prefix: Option<String> = None;
                                    loop {
                                        // Also watch the client between chunks, so a hang-up
                                        // during a long pause (prompt eval, thinking) cancels
                                        // promptly instead of at the next chunk.
                                        let chunk_res = tokio::select! {
                                            c = stream.next() => match c {
                                                Some(c) => c,
                                                None => break,
                                            },
                                            _ = task.responder.closed() => {
                                                client_disconnected = true;
                                                break;
                                            }
                                        };
                                        match chunk_res {
                                            Ok(chunk) => {
                                                if first_prefix.is_none() {
                                                    let n = chunk.len().min(512);
                                                    first_prefix = Some(
                                                        String::from_utf8_lossy(&chunk[..n])
                                                            .into_owned(),
                                                    );
                                                }
                                                let n = chunk.len();
                                                total_bytes += n as u64;
                                                if content_acc.len() < state_clone.log_content_limit
                                                {
                                                    let room = state_clone.log_content_limit
                                                        - content_acc.len();
                                                    content_acc
                                                        .extend_from_slice(&chunk[..n.min(room)]);
                                                }
                                                if task
                                                    .responder
                                                    .send(ResponsePart::Chunk(chunk))
                                                    .await
                                                    .is_err()
                                                {
                                                    client_disconnected = true;
                                                    break;
                                                }
                                            }
                                            Err(_) => break,
                                        }
                                    }

                                    // Learn from the response: endpoint rejections (405 /
                                    // "Unexpected endpoint or method") mark this backend as
                                    // incompatible with the request's API family after two
                                    // strikes; any other response clears that memory.
                                    let prefix = first_prefix.unwrap_or_default();
                                    apply_family_learning(
                                        &state_clone,
                                        backend_idx,
                                        route_families,
                                        is_endpoint_rejection(status, &prefix),
                                    );

                                    if !client_disconnected {
                                        delivered = true;
                                        let mut counts =
                                            state_clone.processed_counts.lock_or_recover();
                                        *counts.entry(user_id.clone()).or_insert(0) += 1;
                                        drop(counts);
                                        let content_str = Arc::new(crate::reqlog::truncate_utf8(
                                            &content_acc,
                                            state_clone.log_content_limit,
                                        ));
                                        state_clone.reqlog.log(crate::reqlog::ReqRecord {
                                            ts: crate::reqlog::now_unix_millis(),
                                            dir: "OUT",
                                            user: task.user.clone(),
                                            model: log_model.clone(),
                                            backend: Some(backend_url.clone()),
                                            method: method_str.clone(),
                                            path: path_str.clone(),
                                            status: Some(status.as_u16()),
                                            bytes: Some(total_bytes),
                                            content_type: resp_content_type,
                                            content: Some(content_str.clone()),
                                        });
                                        log_out(
                                            format!(
                                                "{} {} -> {} resp={}B",
                                                method_str,
                                                path_str,
                                                status.as_u16(),
                                                total_bytes
                                            ),
                                            Some(backend_url.clone()),
                                            Some(content_str),
                                        );
                                    } else {
                                        let mut dropped =
                                            state_clone.dropped_counts.lock_or_recover();
                                        *dropped.entry(user_id.clone()).or_insert(0) += 1;
                                        log_out(
                                            "dropped (client gone)".into(),
                                            Some(backend_url.clone()),
                                            None,
                                        );
                                    }
                                }
                            }
                            Some(Err(e)) => {
                                let err_msg = Arc::new(format!("upstream error: {}", e));
                                state_clone.reqlog.log(crate::reqlog::ReqRecord {
                                    ts: crate::reqlog::now_unix_millis(),
                                    dir: "OUT",
                                    user: task.user.clone(),
                                    model: log_model.clone(),
                                    backend: Some(backend_url.clone()),
                                    method: method_str,
                                    path: path_str,
                                    status: None,
                                    bytes: Some(total_bytes),
                                    content_type: None,
                                    content: Some(err_msg.clone()),
                                });
                                let _ = task.responder.send(ResponsePart::Error(e)).await;
                                let mut dropped = state_clone.dropped_counts.lock_or_recover();
                                *dropped.entry(user_id.clone()).or_insert(0) += 1;
                                log_out(
                                    "dropped (backend error)".into(),
                                    Some(backend_url.clone()),
                                    Some(err_msg),
                                );
                            }
                        }

                        {
                            let mut processing = state_clone.processing_counts.lock_or_recover();
                            if let Some(count) = processing.get_mut(&user_id) {
                                *count = count.saturating_sub(1);
                            }
                        }
                    }

                    {
                        let mut backends = state_clone.backends.lock_or_recover();
                        let b = &mut backends[backend_idx];
                        // Metadata reads were never accounted at dispatch.
                        if !metadata {
                            b.active_requests = b.active_requests.saturating_sub(1);
                            if let Some(ref m) = task.requested_model {
                                let k = model_concurrency_key(m);
                                if let Some(c) = b.active_by_model.get_mut(&k) {
                                    *c = c.saturating_sub(1);
                                    if *c == 0 {
                                        b.active_by_model.remove(&k);
                                    }
                                }
                            }
                            // Nothing of ours is running here any more, so the
                            // backend has no current model. It used to keep
                            // showing the last model it ever touched.
                            if b.active_requests == 0 {
                                b.current_model = None;
                            }
                        }
                        if delivered {
                            b.processed_count += 1;
                        }
                        if host_failed {
                            let base = state_clone
                                .backend_cooldown_ms
                                .load(std::sync::atomic::Ordering::Relaxed);
                            let cooldown = mark_backend_failed(b, base, std::time::Instant::now());
                            warn!(
                                "Backend {} cooling down for {} ms (failure {} in a row)",
                                b.url,
                                cooldown.as_millis(),
                                b.fail_streak
                            );
                        } else if host_ok {
                            mark_backend_ok(b);
                        }
                    }
                    if requeue_now {
                        let mut task = task;
                        task.requeues += 1;
                        state_clone.queued_bytes.fetch_add(
                            task.body.len() as u64,
                            std::sync::atomic::Ordering::Relaxed,
                        );
                        state_clone
                            .queues
                            .lock_or_recover()
                            .entry(user_id.clone())
                            .or_default()
                            .push_front(task);
                        state_clone.notify.notify_one();
                    }
                    state_clone.backend_freed.notify_one();
                });
            }
            None => {
                // Tick at least once per second so stuck-timeout drops are
                // enforced even when no new events arrive.
                tokio::select! {
                    _ = state.notify.notified() => {},
                    _ = state.backend_freed.notified() => {},
                    _ = tokio::time::sleep(std::time::Duration::from_secs(1)) => {},
                }
            }
        }
    }
}
