use std::{collections::HashSet, sync::Arc};
use tracing::info;

use super::state::{AppState, BackendStatus};
use crate::lock::LockExt;

/// True while the backend is cooling down after a failed inference call.
pub(super) fn backend_cooling(b: &BackendStatus, now: std::time::Instant) -> bool {
    b.down_until.is_some_and(|t| now < t)
}
/// Record a failed inference call: the cooldown doubles with each failure in
/// a row (base, 2x, 4x, 8x), capped at 12x the base (60 s at the default).
pub(super) fn mark_backend_failed(
    b: &mut BackendStatus,
    base_ms: u64,
    now: std::time::Instant,
) -> std::time::Duration {
    b.fail_streak = b.fail_streak.saturating_add(1);
    let factor = 1u64 << (b.fail_streak - 1).min(4);
    let ms = base_ms
        .saturating_mul(factor)
        .min(base_ms.saturating_mul(12));
    let cooldown = std::time::Duration::from_millis(ms);
    b.down_until = Some(now + cooldown);
    cooldown
}
/// A served inference call ends the failure streak.
pub(super) fn mark_backend_ok(b: &mut BackendStatus) {
    b.fail_streak = 0;
    b.down_until = None;
}
/// One pass of the background health check: probe every backend and merge the
/// results into `state`.
///
/// Backends are probed CONCURRENTLY. Probing them one after another let a
/// single unresponsive backend hold up everyone else's status for the whole
/// round — combined with the probe timeout (see [`crate::control::PROBE_TIMEOUT`])
/// that could stall the loop for minutes while the scheduler routed on stale
/// online/loaded state.
/// One backend to probe in a health round: (index, url, token,
/// was_online, known-bad endpoints to skip).
type ProbeTarget = (usize, String, Option<String>, bool, HashSet<String>);
pub(super) async fn health_check_round(
    state: &Arc<AppState>,
    client: &reqwest::Client,
    full_reprobe: bool,
    probe_timeout: std::time::Duration,
) {
    // Snapshot what to probe, and which endpoints to skip, in one lock pass.
    let to_check: Vec<ProbeTarget> = {
        let backends = state.backends.lock_or_recover();
        backends
            .iter()
            .enumerate()
            .map(|(i, b)| {
                // Skip endpoints this backend is known to reject — except on a
                // full re-probe or right after recovery from offline (memory
                // may be stale after a restart). Never skip both primary API
                // probes: online status must stay re-establishable.
                let skip = if full_reprobe || !b.is_online {
                    HashSet::new()
                } else {
                    let mut s = b.known_bad_endpoints.clone();
                    if s.contains("/api/tags") && s.contains("/v1/models") {
                        s.clear();
                    }
                    s
                };
                (i, b.url.clone(), b.token.clone(), b.is_online, skip)
            })
            .collect()
    };

    let probes = futures_util::future::join_all(to_check.into_iter().map(
        |(idx, url, token, was_online, skip)| {
            let client = client.clone();
            async move {
                let probe = crate::control::probe_backend(
                    &client,
                    &url,
                    token.as_deref(),
                    &skip,
                    probe_timeout,
                )
                .await;
                (idx, url, was_online, probe)
            }
        },
    ))
    .await;

    let mut any_changed = false;
    for (idx, url, was_online, probe) in probes {
        let mut backends = state.backends.lock_or_recover();
        let Some(b) = backends.get_mut(idx) else {
            continue;
        };

        // A backend that just recovered from offline may have been
        // restarted: clear learned endpoint/family memory so it is
        // re-learned from scratch.
        if !was_online && probe.is_online {
            b.known_bad_endpoints.clear();
            b.rejected_families.clear();
            b.family_fail_counts.clear();
            // A restarted backend starts without cooldown.
            b.down_until = None;
            b.fail_streak = 0;
        }

        let newly_bad: Vec<String> = probe
            .bad_endpoints
            .iter()
            .filter(|e| !b.known_bad_endpoints.contains(*e))
            .cloned()
            .collect();

        // What the round actually CHANGED: compare the merged state with the
        // state it replaced, not with the raw probe. `apply_probe` unions
        // declared model names into `available_models` and keeps a `kind:`-pinned
        // family, neither of which ever equals the probe's own values, so a
        // state-vs-probe comparison would flag a change on every single round
        // and wake the dispatcher every 10 s for nothing.
        let was_api_type = b.api_type;
        let now_online = probe.is_online;
        let prev_available = b.available_models.clone();
        let prev_loaded = b.loaded_models.clone();
        crate::control::apply_probe(b, probe);
        let changed = b.is_online != now_online
            || b.api_type != was_api_type
            || b.available_models != prev_available
            || b.loaded_models != prev_loaded;

        if !was_online && now_online {
            info!("Backend {} status changed to: ONLINE", url);
        } else if was_online && !now_online {
            info!("Backend {} status changed to: OFFLINE", url);
        }
        if b.api_type != was_api_type {
            info!(
                "Backend {} API type detected: {}",
                url,
                b.api_type.display()
            );
        }
        for e in &newly_bad {
            info!(
                "Backend {} does not serve {} — remembered, will skip it until re-check",
                url, e
            );
        }

        any_changed |= changed;
    }

    // Wake the dispatcher if anything relevant to scheduling changed (model
    // finished loading, backend came online, etc.) so queued requests are
    // re-evaluated immediately.
    if any_changed {
        state.notify.notify_one();
    }
}
