use axum::{
    http::{Method, StatusCode},
    response::IntoResponse,
};
use std::collections::HashSet;
use tracing::debug;

use super::api::{ApiFamily, families_for_route};
use super::families::family_compatible;
use super::state::AppState;
use crate::lock::LockExt;

/// `/api/tags`: Ollama's model list.
const OLLAMA_LIST_SHAPES: &[(&str, &str)] = &[("models", "name")];
/// `/v1/models` is shared by two families with two different envelopes:
/// OpenAI's `{"data":[{"id":…}]}` and the System One servers'
/// `{"models":[{"name":…}]}`. Both are *read*, but the answer is written in the
/// FIRST shape listed — the route's own envelope — and `data`/`id` is first
/// because this route is advertised as OpenAI-compatible and OpenAI SDK clients
/// require `data`. A System One backend ordered first must not re-key it.
const V1_MODELS_SHAPES: &[(&str, &str)] = &[("data", "id"), ("models", "name")];
/// The entry shape(s) of a model-listing endpoint: `(array key, name field)`,
/// **first = the envelope that route answers in**, the rest accepted on input
/// only, or `None` for any path that is not a listing.
pub(super) fn model_list_shapes(path: &str) -> Option<&'static [(&'static str, &'static str)]> {
    match path {
        "/api/tags" => Some(OLLAMA_LIST_SHAPES),
        "/v1/models" => Some(V1_MODELS_SHAPES),
        _ => None,
    }
}
/// Re-key one listing entry to the envelope's name field (`id` ⇄ `name`),
/// leaving every other field exactly as that backend reported it. Only needed
/// when a `/v1/models` answer arrives in the other family's envelope.
fn retitled_entry(entry: &serde_json::Value, from: &str, to: &str) -> serde_json::Value {
    if from == to {
        return entry.clone();
    }
    let serde_json::Value::Object(map) = entry else {
        return entry.clone();
    };
    let mut map = map.clone();
    if let Some(value) = map.remove(from) {
        map.insert(to.to_string(), value);
    }
    serde_json::Value::Object(map)
}
/// Answer a model listing from EVERY compatible backend at once.
///
/// `/api/tags` and `/v1/models` used to be proxied like any other request, so
/// a client saw whichever single backend the scheduler happened to pick: with
/// several backends holding different models the advertised list changed from
/// one poll to the next, and no client could see everything the proxy is able
/// to route to. Each backend is asked for its own listing and the entries are
/// merged, so per-model metadata (size, digest, details, ...) stays exactly as
/// that backend reported it instead of being synthesized here.
///
/// Entries are deduped by name/id with the first backend winning, and the first
/// answering body is reused so its extra top-level fields survive. Returns
/// `None` when no compatible backend produced a listing AND none of them knows
/// a single model name — the caller then falls back to the normal queued proxy
/// path.
///
/// A backend that cannot answer its listing route at all still contributes. Laya
/// has no `/v1/models` and no `/api/tags` (both are its own 404), so a Laya-only
/// deployment advertised *nothing* and a client — which discovers models by
/// listing them — never sent a request for a model the proxy routes perfectly
/// well. The names such a backend already reports in `available_models` (what
/// the probe discovered plus what `appconf.yaml` declared) are contributed as
/// minimal entries carrying only this route's name field. They are appended
/// after every live entry, and a name some backend did list keeps that backend's
/// rich entry — synthesised entries never shadow size/digest/description.
///
/// A System One backend contributes to `/api/tags` too, a route its family does
/// not serve. It is *not asked* anything there — `/api/*` requests must never
/// reach a System One server — only its known names are listed, on the grounds
/// that this route advertises what the proxy can route to and those models are
/// routable (through `/v1/systemone`). No other family works that way: a backend
/// that cannot serve the route's family contributes nothing, which is what keeps
/// an existing Ollama / LM Studio / OpenAI deployment's listings exactly as they
/// were — they answer their listing route and take the live-body path.
///
/// Both listing envelopes are *read*, but only one is ever *answered*, and which
/// one is decided by the ROUTE, never by whichever backend happens to answer
/// first (that ordering was a real regression: with a System One backend
/// configured first, `GET /v1/models` answered `{"models":[{"name":…}]}` and
/// broke OpenAI SDK clients on a route the README advertises as
/// OpenAI-compatible). So `/v1/models` always emits `{"data":[{"id":…}]}` and
/// `/api/tags` always `{"models":[{"name":…}]}`; an entry read through the other
/// envelope is re-keyed to the answer's name field, and the first answerer's own
/// foreign array key is dropped so the reply is one envelope, not two.
///
/// Backends are queried without the client's headers (as health probes are),
/// so a backend that demands its own credentials on this endpoint contributes
/// nothing to the merge — except via its own configured `token`, which is
/// attached like everywhere else.
pub(super) async fn aggregate_model_list(
    state: &AppState,
    endpoint: &str,
) -> Option<axum::response::Response> {
    let shapes = model_list_shapes(endpoint)?;
    // The envelope this route answers in: the first declared shape, fixed by
    // the route itself (`/v1/models` → OpenAI's `data`/`id`, `/api/tags` →
    // Ollama's `models`/`name`). Everything after `shapes[0]` is accepted on
    // input only.
    let (out_key, out_field) = *shapes
        .first()
        .expect("a listing endpoint declares at least one shape");
    let route = families_for_route(&Method::GET, endpoint);

    /// The model names we know a backend serves even if it cannot list them,
    /// sorted because `available_models` is a `HashSet` whose iteration order
    /// changes every process run and a listing route must not shuffle.
    fn sorted_names(models: &std::sync::Arc<HashSet<String>>) -> Vec<String> {
        let mut names: Vec<String> = models.iter().cloned().collect();
        names.sort();
        names
    }

    // Backends that get asked for their own listing, and the names of those
    // that must not be asked but have models to advertise anyway (below).
    let mut probed: Vec<(String, Option<String>, Vec<String>)> = Vec::new();
    let mut state_only: Vec<Vec<String>> = Vec::new();
    {
        let backends = state.backends.lock_or_recover();
        for b in backends.iter() {
            if !b.is_online {
                continue;
            }
            let names = sorted_names(&b.available_models);
            if family_compatible(b, route) {
                probed.push((b.url.clone(), b.token.clone(), names));
            } else if b.api_type.contains(ApiFamily::SystemOne) && !names.is_empty() {
                // A System One server has no listing route outside `/v1/models`
                // at all — `/api/*` requests must never reach one, so asking it
                // for `/api/tags` is both pointless and forbidden. Its models
                // are still routable and their names are known (declared in
                // `appconf.yaml`, kept in `available_models`), and the point of
                // the merged listing is that a client sees everything this proxy
                // can route to. Names only, and only for this family: a backend
                // of any other family that cannot serve this route contributes
                // nothing here, exactly as before.
                state_only.push(names);
            }
        }
    }
    if probed.is_empty() && state_only.is_empty() {
        return None;
    }

    let bodies = futures_util::future::join_all(probed.into_iter().map(|(base, token, names)| {
        let client = state.client.clone();
        let url = format!("{}{}", base, endpoint);
        async move {
            let body = async {
                let mut req = client.get(&url).timeout(crate::control::PROBE_TIMEOUT);
                if let Some(t) = &token {
                    req = req.header("Authorization", format!("Bearer {}", t));
                }
                let res = req.send().await.ok()?;
                if !res.status().is_success() {
                    return None;
                }
                res.json::<serde_json::Value>().await.ok()
            }
            .await;
            // The names travel with the answer so a backend that says
            // nothing still gets to contribute its own models.
            (body, names)
        }
    }))
    .await;

    // The first answering body, with the array key *it* reported its listing
    // under — on a route shared by two families that is not the key the merged
    // answer is written in.
    let mut envelope: Option<(serde_json::Value, &'static str)> = None;
    let mut merged: Vec<serde_json::Value> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut answered = 0usize;
    // Backends that gave no parseable listing, plus the names of backends that
    // were never asked at all: they are contributed in a second pass below,
    // once every live entry is in, so a bare synthesised entry can never take a
    // rich one's place whatever the backend order is.
    for (body, names) in bodies {
        // A backend that answers 200 with an error object (LM Studio does this
        // for foreign endpoints) has no listing to contribute. Likewise one
        // whose listing uses a shape this endpoint does not recognise, one that
        // answers the listing route with its own 404 and one that never
        // answers at all — all of them fall back to what we know about them.
        let shape = body.as_ref().and_then(|body| {
            shapes
                .iter()
                .copied()
                .find(|(key, _)| body.get(*key).is_some_and(|v| v.is_array()))
        });
        let (Some(body), Some((array_key, name_field))) = (body, shape) else {
            if !names.is_empty() {
                state_only.push(names);
            }
            continue;
        };
        let entries = body
            .get(array_key)
            .and_then(|m| m.as_array())
            .expect("array shape was just checked");
        // The merged list is always written in the route's own envelope, so an
        // entry read through the other one is re-keyed on the way in.
        for entry in entries {
            match entry.get(name_field).and_then(|v| v.as_str()) {
                // Already listed by an earlier backend.
                Some(id) if !seen.insert(id.to_string()) => continue,
                Some(_) => merged.push(retitled_entry(entry, name_field, out_field)),
                // Unnamed entry: pass it through rather than dropping it.
                None => merged.push(entry.clone()),
            }
        }
        answered += 1;
        if envelope.is_none() {
            envelope = Some((body, array_key));
        }
    }

    // The backends that could not list themselves, in backend order: one entry
    // per known name, written in this route's own envelope, skipping any name a
    // live entry already carried (first writer wins, and live writers went first).
    let mut from_state = 0usize;
    for names in state_only {
        for name in names {
            if !seen.insert(name.clone()) {
                continue;
            }
            from_state += 1;
            let mut entry = serde_json::Map::new();
            entry.insert(out_field.to_string(), serde_json::Value::String(name));
            merged.push(serde_json::Value::Object(entry));
        }
    }

    // `array_key` is the key the first answering backend reported its listing
    // under — on a shared route that is not the key the answer uses, in which
    // case that array must not survive alongside the merged one. When nobody
    // answered but somebody has names, a fresh envelope is synthesised: the
    // names are routable and the client must learn them, rather than receiving
    // the backend's own 404 through the normal proxy path. `out_key` as the
    // consumed key makes the foreign-key removal below a no-op for it.
    let (mut envelope, consumed_key) = match envelope {
        Some(pair) => pair,
        None if merged.is_empty() => return None,
        None => (serde_json::Value::Object(serde_json::Map::new()), out_key),
    };
    debug!(
        "aggregated {} at {} model(s) from {} backend(s)",
        endpoint,
        merged.len(),
        answered
    );
    if from_state > 0 {
        debug!(
            "{} model(s) in the {} answer came from backend state: those backend(s) \
             do not answer their listing route",
            from_state, endpoint
        );
    }
    if consumed_key != out_key
        && let Some(map) = envelope.as_object_mut()
    {
        map.remove(consumed_key);
    }
    envelope[out_key] = serde_json::Value::Array(merged);
    Some((StatusCode::OK, axum::Json(envelope)).into_response())
}
