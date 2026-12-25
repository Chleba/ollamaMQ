use std::collections::{HashMap, HashSet};

use super::state::BackendStatus;

/// Per-pair normalization used by both the set-level matcher and model-name
/// resolution in `control.rs`: compares names ignoring the `:tag` suffix and
/// case (so `llama3` matches `llama3:latest`).
pub fn smart_model_match_one(requested: &str, model: &str) -> bool {
    let requested_low = requested.to_lowercase();
    let requested_no_tag = requested_low.split(':').next().unwrap_or(&requested_low);
    let model_low = model.to_lowercase();
    let model_no_tag = model_low.split(':').next().unwrap_or(&model_low);
    requested_no_tag == model_no_tag
}
/// Bounded normalization for model-name comparison: lowercase, drop the
/// `:tag` suffix and any LM Studio-style `@quant` suffix.
fn normalize_model_id(id: &str) -> String {
    let low = id.to_lowercase();
    let no_tag = low.split(':').next().unwrap_or(&low);
    no_tag.split('@').next().unwrap_or(no_tag).to_string()
}
/// If a model config entry pins `requested` (by normalized name or identifier)
/// to a non-empty backend list, return that list. First matching entry wins
/// (config file order). Returns None when the model is not pinned.
pub(super) fn model_pin_for(
    requested: &str,
    configs: &[crate::config::ModelConfig],
) -> Option<Vec<String>> {
    let requested_norm = normalize_model_id(requested);
    configs
        .iter()
        .find(|c| {
            !c.backends.is_empty()
                && (requested_norm == normalize_model_id(&c.name)
                    || c.identifier
                        .as_deref()
                        .map(|id| !id.is_empty() && requested_norm == normalize_model_id(id))
                        .unwrap_or(false))
        })
        .map(|c| c.backends.clone())
}
/// Case-insensitive substring backend URL match for pin routing: the pin
/// URL is normalized with `trim_end_matches('/')` + `to_lowercase()`, and a
/// backend matches when its (lowercased) URL contains it — consistent with
/// `control::config_targets` load targeting, so the same `backends:` entry
/// that loads a model also routes requests for it.
pub(super) fn pin_url_matches(pin_url: &str, backend_url: &str) -> bool {
    let pin_low = pin_url.trim_end_matches('/').to_lowercase();
    backend_url.to_lowercase().contains(&pin_low)
}
/// Publisher-agnostic part of a normalized id (`owner/model` -> `model`).
fn model_base(id: &str) -> String {
    let n = normalize_model_id(id);
    match n.rsplit_once('/') {
        Some((_, m)) => m.to_string(),
        None => n,
    }
}
/// Key under which per-model concurrency is both limited and counted.
///
/// Every site that reads `models[].max_concurrent_requests` or touches
/// `active_by_model` MUST use this one function. Keying the limits by one
/// normalization and the in-flight counters by another meant a config entry
/// `qwen/qwen3.8-27b` never matched a client asking for `qwen3.8-27b`: the
/// limit silently fell back to 1, and the two spellings accumulated in
/// separate counters, so the cap could be exceeded on a single backend.
///
/// It is the publisher-stripped base name — the same normalization the routing
/// rules apply to bare requests — so two publishers' builds of one model share
/// a budget. That errs toward protecting the backend.
pub(super) fn model_concurrency_key(id: &str) -> String {
    model_base(id)
}
/// True when `requested` matches `listed` under the bounded rules shared by
/// `model_routable`: tag/case-insensitive equality (`smart_model_match_one`),
/// or equality after full normalization (lowercase, strip `:tag` and `@quant`),
/// or — for bare requested names only — publisher-stripped base equality.
fn name_matches_listed(requested: &str, listed: &str) -> bool {
    if smart_model_match_one(requested, listed)
        || normalize_model_id(listed) == normalize_model_id(requested)
    {
        return true;
    }
    if !requested.contains('/') {
        return model_base(requested) == model_base(listed);
    }
    false
}
/// Scheduler-side routability check. Deterministic and bounded — no arbitrary
/// substring matching (which could route `qwen3.8-27b` to an unrelated
/// `huihui-qwen3.8-27b-abliterated`). A backend is eligible when any listed id
/// matches via `name_matches_listed`:
/// - equals the request after tag/case normalization (`smart_model_match_one`), or
/// - equals it after full normalization (handles `@quant` suffixes on either side), or,
/// - for bare requested names only — equals its publisher-stripped base, so a
///   client asking `llama3` can reach `meta-llama/llama3:latest`.
///
/// Owner-prefixed requests are strict: the backend must list that exact id up to
/// tag/quant normalization.
pub(super) fn model_routable(requested: &str, available: &HashSet<String>) -> bool {
    available.iter().any(|m| name_matches_listed(requested, m))
}
/// True when the requested model is resident on this backend per its latest
/// probe: either in `loaded_models` (Ollama `/api/ps`, LM Studio loaded
/// instance keys/ids) or — for LM Studio — a native-list entry with loaded
/// instances whose key or display name matches the request.
pub fn model_loaded_on(b: &BackendStatus, requested: &str) -> bool {
    if model_routable(requested, &b.loaded_models) {
        return true;
    }
    if b.lmstudio {
        return b.native_models.iter().any(|m| {
            !m.loaded_instance_ids.is_empty()
                && (name_matches_listed(requested, &m.key)
                    || m.display_name
                        .as_deref()
                        .map(|d| name_matches_listed(requested, d))
                        .unwrap_or(false))
        });
    }
    false
}
/// Per-model concurrency limits keyed by `model_concurrency_key`, from the
/// `models:` section of appconf.yaml. Unlisted models default to 1 at lookup.
pub fn build_model_limits(configs: &[crate::config::ModelConfig]) -> HashMap<String, u32> {
    configs
        .iter()
        .map(|c| (model_concurrency_key(&c.name), c.max_concurrent_requests))
        .collect()
}
/// True when the backend has room for one more in-flight request: under the
/// global per-backend cap, and — for model requests — under that model's limit.
pub(super) fn backend_has_capacity(
    b: &BackendStatus,
    model_key: Option<&str>,
    model_limit: u32,
    cap: u32,
) -> bool {
    if b.active_requests >= cap as usize {
        return false;
    }
    match model_key {
        Some(k) => *b.active_by_model.get(k).unwrap_or(&0) < model_limit,
        None => true,
    }
}
