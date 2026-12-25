use axum::http::StatusCode;
use tracing::{debug, info};

use super::api::{ApiFamily, ApiSet};
use super::state::{AppState, BackendStatus};
use crate::lock::LockExt;

/// Which families this backend could serve `route` with: what it speaks ∩ what
/// the route accepts. A backend that has not been classified yet (`api_type`
/// empty) is a candidate for every family the route accepts, exactly as the old
/// `Unknown` variant was.
fn route_candidates(b: &BackendStatus, route: ApiSet) -> ApiSet {
    if b.api_type.is_empty() {
        route
    } else {
        b.api_type.intersection(route)
    }
}
/// True when the backend can speak the request's API dialect. Unknown-type
/// backends are allowed until the health check classifies them; families this
/// backend has been observed rejecting in real traffic (see
/// `apply_family_learning`) are excluded until a request of that family
/// succeeds or the backend restarts.
pub(super) fn family_compatible(b: &BackendStatus, route: ApiSet) -> bool {
    let candidates = route_candidates(b, route);
    if candidates.is_empty() {
        return false;
    }
    // Excluded only when the backend has been seen rejecting *every* family
    // this route could be served by — a `/v1/models` request is answered by
    // OpenAI and System One backends alike, so one rejecting family must not
    // disqualify a backend that still serves the other.
    !candidates
        .members()
        .all(|family| b.rejected_families.contains(&family))
}
/// Which single family a response on `route` teaches something about, if any.
///
/// For every route that existed before the System One family this is exactly
/// the family the old prefix rule named, so learning behaviour is unchanged.
/// A multi-family route (`GET /v1/models`) is only attributable when the
/// backend's own detected type pins it to one of the two, and a catch-all route
/// (`/`) or an unclassified backend teaches nothing — a wrong strike removes a
/// healthy backend from rotation for that family.
pub(super) fn learnable_family(b: &BackendStatus, route: ApiSet) -> Option<ApiFamily> {
    if let Some(family) = route.single() {
        return Some(family);
    }
    if route == ApiSet::ALL || b.api_type.is_empty() {
        return None;
    }
    b.api_type.intersection(route).single()
}
/// Heuristic: did this response reject the request's API *dialect* (as opposed
/// to a normal application error like model-not-found)? Conservative on purpose
/// — only structural endpoint/method rejections count, so ordinary errors never
/// poison the scheduler.
pub(super) fn is_endpoint_rejection(status: StatusCode, body_prefix: &str) -> bool {
    // 405 Method Not Allowed is always structural.
    if status.as_u16() == 405 {
        return true;
    }
    let text = body_prefix.trim();
    if !text.starts_with('{') {
        return false;
    }
    // The body must parse as JSON *in this prefix*. A dialect rejection is a
    // short error object, so it always fits; a prefix that is truncated
    // mid-JSON therefore belongs to some long body — a streaming completion,
    // say — and must not be scanned for "endpoint"/"method" as raw text. Doing
    // so let an assistant reply that happened to be cut mid-sentence while
    // discussing HTTP methods count as a strike against the backend, and two
    // strikes drop it from rotation for that API family.
    let Some(value) = serde_json::from_str::<serde_json::Value>(text).ok() else {
        return false;
    };
    let Some(error_text) = value.get("error").and_then(|e| e.as_str()) else {
        return false;
    };
    let error_text = error_text.to_lowercase();
    error_text.contains("endpoint") || error_text.contains("method")
}
/// Record a traffic observation for one backend + API family. Two consecutive
/// endpoint rejections mark the family as rejected (the scheduler then excludes
/// this backend for that family); any non-rejection response clears the memory.
pub(super) fn apply_family_learning(
    state: &AppState,
    backend_idx: usize,
    route: ApiSet,
    rejected: bool,
) {
    let mut backends = state.backends.lock_or_recover();
    let Some(b) = backends.get_mut(backend_idx) else {
        return;
    };
    // Nothing to learn from a path no family owns, or one the answer is
    // ambiguous about (see `learnable_family`).
    let Some(family) = learnable_family(b, route) else {
        return;
    };
    if rejected {
        let count = b.family_fail_counts.entry(family).or_insert(0);
        *count += 1;
        if *count >= 2 && !b.rejected_families.contains(&family) {
            b.rejected_families.insert(family);
            info!(
                "Backend {} learned: rejecting {}-family requests ({} consecutive endpoint errors)",
                b.url,
                family.display(),
                count
            );
        }
    } else if b.family_fail_counts.remove(&family).is_some() || b.rejected_families.remove(&family)
    {
        debug!(
            "Backend {} serves {}-family requests again; cleared rejection memory",
            b.url,
            family.display()
        );
    }
}
