use super::families::{family_compatible, is_endpoint_rejection, learnable_family};
use super::health::health_check_round;
use super::listing::{aggregate_model_list, model_list_shapes};
use super::models::{backend_has_capacity, model_concurrency_key, model_routable};
use super::proxy::client_ip;
use super::state::{
    BlockedConfig, FAIR_SHARE_HALF_LIFE, MAX_QUEUED_PER_USER, prune_idle_users, toggle_exclusive,
};
use super::task::extract_requested_model;
use super::*;
use crate::lock::LockExt;
use axum::{
    body::Bytes,
    extract::{ConnectInfo, State},
    http::{HeaderMap, Method, StatusCode},
    response::IntoResponse,
};
use std::{
    collections::{HashMap, HashSet},
    net::IpAddr,
    sync::{Arc, Mutex},
};
use tokio::sync::mpsc;

#[test]
fn saved_state_from_older_versions_still_loads() {
    let old = r#"{"ips":["10.0.0.1"],"users":["mallory"]}"#;
    let cfg: BlockedConfig = serde_json::from_str(old).unwrap();
    assert!(cfg.users.contains("mallory"));
    assert_eq!(cfg.vip_user, None);
    assert_eq!(cfg.boost_user, None);
}

#[test]
fn saved_state_round_trips_vip_and_boost() {
    let cfg = BlockedConfig {
        vip_user: Some("alice".into()),
        boost_user: Some("bob".into()),
        ..Default::default()
    };
    let back: BlockedConfig = serde_json::from_str(&serde_json::to_string(&cfg).unwrap()).unwrap();
    assert_eq!(back.vip_user.as_deref(), Some("alice"));
    assert_eq!(back.boost_user.as_deref(), Some("bob"));
}

#[test]
fn vip_and_boost_are_mutually_exclusive_and_toggle() {
    let vip = Mutex::new(None);
    let boost = Mutex::new(None);
    toggle_exclusive(&boost, &vip, "alice");
    assert_eq!(boost.lock().unwrap().as_deref(), Some("alice"));
    // Making the same user VIP takes them out of boost.
    toggle_exclusive(&vip, &boost, "alice");
    assert_eq!(vip.lock().unwrap().as_deref(), Some("alice"));
    assert_eq!(*boost.lock().unwrap(), None);
    // A second press clears it.
    toggle_exclusive(&vip, &boost, "alice");
    assert_eq!(*vip.lock().unwrap(), None);
}

fn set(items: &[&str]) -> HashSet<String> {
    items.iter().map(|s| s.to_string()).collect()
}

#[test]
fn metadata_paths_are_classified() {
    for p in [
        "/",
        "/api/tags",
        "/api/ps",
        "/api/version",
        "/api/show",
        "/v1/models",
        "/v1/models/llama3",
    ] {
        assert!(is_metadata_path(p), "{p} should be a metadata read");
    }
    // Anything that can run inference, transfer a model or mutate state
    // is scheduled normally.
    for p in [
        "/api/generate",
        "/api/chat",
        "/api/embed",
        "/api/embeddings",
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/embeddings",
        "/api/pull",
        "/api/push",
        "/api/create",
        "/api/copy",
        "/api/delete",
        "/api/blobs/sha256:abc",
    ] {
        assert!(!is_metadata_path(p), "{p} must not bypass scheduling");
    }
}

#[test]
fn model_field_extracts_the_requested_model() {
    let parse = |b: &str| extract_requested_model(b.as_bytes());
    assert_eq!(
        parse(r#"{"model":"llama3","stream":true}"#).as_deref(),
        Some("llama3")
    );
    // Everything but `model` is skipped by the deserializer rather than
    // allocated — a big ignored field must not change the outcome.
    let big = format!(
        r#"{{"messages":[{{"role":"user","content":"{}"}}],"model":"qwen3"}}"#,
        "x".repeat(10_000)
    );
    assert_eq!(parse(&big).as_deref(), Some("qwen3"));
    // Field order must not matter either.
    assert_eq!(
        parse(r#"{"model":"a","options":{"num_ctx":8}}"#).as_deref(),
        Some("a")
    );

    // Leading whitespace is fine.
    assert_eq!(parse("  \n\t{\"model\":\"b\"}").as_deref(), Some("b"));

    // No model, not an object, not JSON, empty → None, as before.
    assert_eq!(parse(r#"{"stream":true}"#), None);
    // A top-level array must NOT be read positionally into `model`.
    assert_eq!(parse(r#"["llama3"]"#), None);
    assert_eq!(parse(r#""llama3""#), None);
    assert_eq!(parse("not json at all"), None);
    assert_eq!(parse(""), None);
    // A non-string `model` is not a usable name.
    assert_eq!(parse(r#"{"model":123}"#), None);
    assert_eq!(parse(r#"{"model":null}"#), None);
}

#[test]
fn pair_matching_handles_tags_and_case() {
    // Case-insensitive, tag-stripped — but publisher-strict at pair level;
    // cross-publisher matching happens in model_routable via base compare.
    assert!(smart_model_match_one("qwen3.8-27b", "QWEN3.8-27B"));
    assert!(smart_model_match_one("llama3:latest", "llama3"));
    assert!(!smart_model_match_one("mistral", "llama3:latest"));
}

#[test]
fn normalized_matching_strips_owner_and_quant() {
    // Client asks "qwen3.8-27b"; server lists publisher/quant variants of it.
    assert!(model_routable(
        "qwen3.8-27b",
        &set(&["unsloth/qwen3.8-27b@q8_0"])
    ));
    assert!(model_routable("qwen3.8-27b", &set(&["qwen/qwen3.8-27b"])));
    // Quant suffixes on either side are normalized away (same model family).
    assert!(model_routable(
        "unsloth/qwen3.8-27b@q8_0",
        &set(&["unsloth/qwen3.8-27b@q4_k_m"])
    ));
}

#[test]
fn matching_rejects_substring_lookalikes() {
    // No arbitrary substring matching: these share name fragments but are
    // different models and must NOT be routable for "qwen3.8-27b".
    let lookalikes = set(&[
        "huihui-qwen3.8-27b-abliterated",
        "ovisocr2@q8_0",
        "llama3:latest",
        "mistral-7b",
        "text-embedding-nomic",
    ]);
    assert!(!model_routable("qwen3.8-27b", &lookalikes));
}

#[test]
fn owner_prefixed_requests_are_strict() {
    // A request that names a publisher must reach a backend listing that
    // exact id (up to tag/quant normalization), not just the same base name.
    let avail = set(&["qwen/qwen3.8-27b", "unsloth/qwen3.8-27b@q8_0"]);
    assert!(model_routable("unsloth/qwen3.8-27b@q8_0", &avail));
    assert!(!model_routable(
        "unsloth/qwen3.8-27b@q4_k_m",
        &set(&["qwen/qwen3.8-27b"])
    ));
}

#[test]
fn bare_names_match_across_publishers() {
    // "llama3" reaches meta-llama/llama3:latest (publisher stripped), but a
    // different base name does not match on prefix alone.
    assert!(model_routable(
        "llama3",
        &set(&["meta-llama/llama3:latest"])
    ));
    assert!(!model_routable(
        "llama3",
        &set(&["meta-llama/llama3.1:latest"])
    ));
}

fn backend_with(api_type: BackendApiType, rejected: &[ApiFamily]) -> BackendStatus {
    BackendStatus {
        url: "http://test".into(),
        token: None,
        active_requests: 0,
        processed_count: 0,
        is_online: true,
        api_type,
        available_models: Arc::default(),
        loaded_models: Arc::default(),
        loaded_state_known: false,
        loaded_ctx: HashMap::new(),
        current_model: None,
        active_by_model: HashMap::new(),
        lmstudio: false,
        native_models: Arc::default(),
        known_bad_endpoints: HashSet::new(),
        rejected_families: rejected.iter().copied().collect(),
        family_fail_counts: HashMap::new(),
        forced_api: BackendApiType::EMPTY,
        declared_models: Vec::new(),
        down_until: None,
        fail_streak: 0,
    }
}

#[test]
fn model_loaded_on_matches_ollama_ps() {
    let mut b = backend_with(BackendApiType::Ollama, &[]);
    b.loaded_state_known = true;
    b.loaded_models = Arc::new(set(&["qwen3.8-27b:latest"]));
    assert!(model_loaded_on(&b, "qwen3.8-27b"));
    assert!(!model_loaded_on(&b, "other-model"));
}

#[test]
fn model_loaded_on_matches_lmstudio_key_with_quant() {
    let mut b = backend_with(BackendApiType::OpenAi, &[]);
    b.lmstudio = true;
    b.loaded_state_known = true;
    b.loaded_models = Arc::new(set(&["unsloth/qwen3.8-27b@q8_0"]));
    // Bare request name reaches the publisher/quant-prefixed loaded key.
    assert!(model_loaded_on(&b, "qwen3.8-27b"));
}

#[test]
fn model_loaded_on_matches_lmstudio_display_name() {
    let mut b = backend_with(BackendApiType::OpenAi, &[]);
    b.lmstudio = true;
    b.loaded_state_known = true;
    b.native_models = Arc::new(vec![LmModelInfo {
        key: "unsloth/qwen3.8-27b@q8_0".into(),
        display_name: Some("Qwen3.8 27B".into()),
        loaded_instance_ids: vec!["unsloth/qwen3.8-27b@q8_0".into()],
    }]);
    // The display name matches directly (no `:tag`/`@quant` on either side).
    assert!(model_loaded_on(&b, "Qwen3.8 27B"));
    // The key matches via the shared bounded rules (bare-name base compare).
    assert!(model_loaded_on(&b, "qwen3.8-27b"));
}

#[test]
fn model_loaded_on_ignores_unloaded_native_entries() {
    let mut b = backend_with(BackendApiType::OpenAi, &[]);
    b.lmstudio = true;
    b.loaded_state_known = true;
    b.native_models = Arc::new(vec![LmModelInfo {
        key: "unsloth/qwen3.8-27b@q8_0".into(),
        display_name: Some("Qwen3.8 27B".into()),
        loaded_instance_ids: Vec::new(),
    }]);
    // Listed but with no loaded instances: not resident.
    assert!(!model_loaded_on(&b, "qwen3.8-27b"));
    assert!(!model_loaded_on(&b, "Qwen3.8 27B"));
}

#[test]
fn model_loaded_on_no_match() {
    let mut b = backend_with(BackendApiType::OpenAi, &[]);
    b.lmstudio = true;
    b.loaded_state_known = true;
    b.loaded_models = Arc::new(set(&["ovisocr2@q4_k_m"]));
    assert!(!model_loaded_on(&b, "qwen3.8-27b"));
}

#[test]
fn endpoint_rejection_heuristic() {
    // 405 is always structural, regardless of the body.
    assert!(is_endpoint_rejection(StatusCode::METHOD_NOT_ALLOWED, ""));
    assert!(is_endpoint_rejection(
        StatusCode::METHOD_NOT_ALLOWED,
        "whatever"
    ));
    // LM Studio's signature: 200 + error JSON mentioning endpoint/method.
    let lm = r#"{"error":"Unexpected endpoint or method. (GET /api/tags)"}"#;
    assert!(is_endpoint_rejection(StatusCode::OK, lm));
    // Normal application errors are not dialect rejections.
    assert!(!is_endpoint_rejection(
        StatusCode::NOT_FOUND,
        r#"{"error":"model 'x' not found"}"#
    ));
    assert!(!is_endpoint_rejection(
        StatusCode::INTERNAL_SERVER_ERROR,
        "boom"
    ));
    assert!(!is_endpoint_rejection(
        StatusCode::OK,
        r#"{"message":"ok"}"#
    ));

    // A body prefix truncated mid-JSON is NOT evidence either way: real
    // rejections are short and parse whole. This is the first 512 bytes of
    // a streaming answer that happens to discuss HTTP methods.
    let truncated = r#"{"model":"llama3","created_at":"2026-01-01T00:00:00Z","response":"The endpoint you want depends on the request method"#;
    assert!(!is_endpoint_rejection(StatusCode::OK, truncated));
    // Same shape, but complete and with no error field: still not one.
    let complete = r#"{"model":"llama3","response":"use the POST method on that endpoint"}"#;
    assert!(!is_endpoint_rejection(StatusCode::OK, complete));
    // A non-string error field is not a message to match on.
    assert!(!is_endpoint_rejection(
        StatusCode::OK,
        r#"{"error":{"code":42}}"#
    ));
}

#[test]
fn family_compatibility_rules() {
    // Unknown type is allowed until the health check classifies it.
    assert!(family_compatible(
        &backend_with(BackendApiType::Unknown, &[]),
        ApiSet::OLLAMA
    ));
    // Ollama-only backend cannot serve OpenAI-family requests (and vice versa).
    assert!(!family_compatible(
        &backend_with(BackendApiType::Ollama, &[]),
        ApiSet::OPENAI
    ));
    assert!(family_compatible(
        &backend_with(BackendApiType::Ollama, &[]),
        ApiSet::OLLAMA
    ));
    // Both = Ollama + OpenAI: everything the two-family world had.
    assert!(family_compatible(
        &backend_with(BackendApiType::Both, &[]),
        ApiSet::OPENAI
    ));
    assert!(family_compatible(
        &backend_with(BackendApiType::Both, &[]),
        ApiSet::OLLAMA
    ));
    // …but it does not include the new family: that needs its own bit.
    assert!(!family_compatible(
        &backend_with(BackendApiType::Both, &[]),
        ApiSet::SYSTEMONE
    ));
    assert!(family_compatible(
        &backend_with(ApiSet::ALL, &[]),
        ApiSet::SYSTEMONE
    ));
    // Learned rejections override the detected type.
    let b = backend_with(BackendApiType::Both, &[ApiFamily::Ollama]);
    assert!(!family_compatible(&b, ApiSet::OLLAMA));
    assert!(family_compatible(&b, ApiSet::OPENAI));
}

#[test]
fn api_set_is_a_bitset() {
    let both = ApiSet::OLLAMA.union(ApiSet::OPENAI);
    assert_eq!(both, ApiSet::BOTH);
    assert!(both.contains(ApiFamily::Ollama) && both.contains(ApiFamily::OpenAi));
    assert!(!both.contains(ApiFamily::SystemOne));
    assert!(ApiSet::EMPTY.is_empty());
    assert!(!both.is_empty());
    assert_eq!(ApiSet::OLLAMA.intersection(ApiSet::OPENAI), ApiSet::EMPTY);
    assert_eq!(ApiSet::OLLAMA.intersection(ApiSet::BOTH), ApiSet::OLLAMA);
    // A probe only ever adds flavours, and a set no enum variant could have
    // named is representable: Ollama + OpenAI + System One.
    assert_eq!(ApiSet::Unknown.merge(ApiSet::Ollama), ApiSet::Ollama);
    assert_eq!(ApiSet::Ollama.merge(ApiSet::OpenAi), ApiSet::BOTH);
    let everything = ApiSet::BOTH.merge(ApiSet::SYSTEMONE);
    assert_eq!(everything, ApiSet::ALL);
    // Only a single-family set names one family; mixed and empty sets do not.
    assert_eq!(ApiSet::SYSTEMONE.single(), Some(ApiFamily::SystemOne));
    assert_eq!(ApiSet::BOTH.single(), None);
    assert_eq!(ApiSet::EMPTY.single(), None);
    assert_eq!(ApiSet::SYSTEMONE.display(), "SystemOne");
    assert_eq!(ApiSet::EMPTY.display(), "???");
    assert_eq!(format!("{:?}", ApiSet::BOTH), "O+OA");
    assert_eq!(format!("{:?}", everything), "O+OA+SO");
}

/// The `kind:` config key resolves leniently (a typo in a config file is
/// invisible) but never guesses: anything that is not a known family name —
/// including an empty value — pins nothing, leaving the backend to probe
/// classification.
#[test]
fn api_set_from_kind() {
    assert_eq!(
        ApiSet::from_kind(Some("systemone")),
        Some(ApiSet::SYSTEMONE)
    );
    assert_eq!(
        ApiSet::from_kind(Some("SystemOne")),
        Some(ApiSet::SYSTEMONE)
    );
    assert_eq!(
        ApiSet::from_kind(Some(" system-one ")),
        Some(ApiSet::SYSTEMONE)
    );
    assert_eq!(
        ApiSet::from_kind(Some("SYSTEM_ONE")),
        Some(ApiSet::SYSTEMONE)
    );
    assert_eq!(ApiSet::from_kind(Some("ollama")), None);
    assert_eq!(ApiSet::from_kind(Some("")), None);
    assert_eq!(ApiSet::from_kind(Some("   ")), None);
    assert_eq!(ApiSet::from_kind(None), None);
}

/// The prefix rule that decided routing before the System One family
/// existed, reproduced verbatim from the old `detect_api_family` (including
/// its `ApiFamily::Unknown`, now `ApiSet::ALL`), so the route table below
/// is checked against the *behaviour being preserved* rather than against
/// the new implementation.
fn legacy_route_families(path: &str) -> ApiSet {
    if path.starts_with("/api/") {
        ApiSet::OLLAMA
    } else if path.starts_with("/v1/") {
        ApiSet::OPENAI
    } else {
        ApiSet::ALL
    }
}

/// THE REGRESSION GUARD. Every proxy route registered in `main.rs`
/// (each is `any(proxy_handler)`; the method column records how clients
/// actually use it) with the family set it must be routed with. A row that
/// changes family means existing Ollama / LM Studio / OpenAI traffic
/// changes which backends it can reach.
/// The route's own answer envelope is the FIRST declared listing shape (see
/// `aggregate_model_list`); the remaining shapes are accepted on input only.
/// `/v1/models` therefore always answers OpenAI's `data`/`id` and `/api/tags`
/// always Ollama's `models`/`name`, whatever the backends answer with.
#[test]
fn each_listing_route_answers_in_its_own_envelope() {
    assert_eq!(
        model_list_shapes("/v1/models").expect("v1 models is a listing")[0],
        ("data", "id")
    );
    assert_eq!(
        model_list_shapes("/api/tags").expect("api tags is a listing")[0],
        ("models", "name")
    );
    assert!(model_list_shapes("/v1/chat/completions").is_none());
}

#[test]
fn route_table_keeps_every_registered_routes_family() {
    let models_pair = ApiSet::OPENAI.union(ApiSet::SYSTEMONE);
    let table: Vec<(Method, &str, ApiSet)> = vec![
        // Root: "Ollama is running" — any backend may answer, as before.
        (Method::GET, "/", ApiSet::ALL),
        // Ollama API endpoints.
        (Method::POST, "/api/generate", ApiSet::OLLAMA),
        (Method::POST, "/api/chat", ApiSet::OLLAMA),
        (Method::POST, "/api/embed", ApiSet::OLLAMA),
        (Method::POST, "/api/embeddings", ApiSet::OLLAMA),
        (Method::GET, "/api/tags", ApiSet::OLLAMA),
        (Method::POST, "/api/show", ApiSet::OLLAMA),
        (Method::POST, "/api/create", ApiSet::OLLAMA),
        (Method::POST, "/api/copy", ApiSet::OLLAMA),
        (Method::POST, "/api/delete", ApiSet::OLLAMA),
        (Method::POST, "/api/pull", ApiSet::OLLAMA),
        (Method::POST, "/api/push", ApiSet::OLLAMA),
        (Method::PUT, "/api/blobs/sha256:aaaa", ApiSet::OLLAMA),
        (Method::GET, "/api/ps", ApiSet::OLLAMA),
        (Method::GET, "/api/version", ApiSet::OLLAMA),
        // OpenAI-compatible endpoints.
        (Method::POST, "/v1/chat/completions", ApiSet::OPENAI),
        (Method::POST, "/v1/completions", ApiSet::OPENAI),
        (Method::POST, "/v1/embeddings", ApiSet::OPENAI),
        // Listing endpoints. `/v1/models` (and `/v1/models/{model}`) is now
        // shared with the System One servers, which answer it with
        // `{"models":[{"name":…}]}` instead of OpenAI's envelope.
        (Method::GET, "/v1/models", models_pair),
        (Method::GET, "/v1/models/clm-latest", models_pair),
        // NEW in P1: the decision-model route. The old prefix rule handed
        // it to OpenAI backends, which 404 it — it must reach System One
        // backends and nothing else.
        (Method::POST, "/v1/systemone", ApiSet::SYSTEMONE),
    ];

    for (method, path, expected) in &table {
        let got = families_for_route(method, path);
        assert_eq!(&got, expected, "family set of {} changed", path);
        // `any(proxy_handler)` means the family may not depend on method.
        assert_eq!(
            families_for_route(&Method::GET, path),
            got,
            "{}: family must not depend on the method",
            path
        );
    }

    // Every row except the deliberately changed ones must be exactly what
    // the old prefix rule decided — and a row listed as changed must
    // actually differ, so this list cannot silently go stale.
    let changed = ["/v1/models", "/v1/models/clm-latest", "/v1/systemone"];
    for (_, path, expected) in &table {
        if changed.contains(path) {
            assert_ne!(
                *expected,
                legacy_route_families(path),
                "{}: listed as changed but agrees with the legacy rule — stale row",
                path
            );
        } else {
            assert_eq!(
                *expected,
                legacy_route_families(path),
                "{}: must keep the family it has today",
                path
            );
        }
    }
}

#[test]
fn unregistered_paths_keep_todays_classification() {
    // Paths that are not in main.rs's route table: reachable only through
    // the optional `allow_all_routes` fallback (`/v1/rank`, the Kev/CLM
    // extra routes — P3 work), never proxied (`/health`, `/admin/*`: both
    // are served by ollamaMQ itself), or simply unknown. P1 changes none.
    for path in [
        "/v1/rank",
        "/v1/systemone/permute",
        "/v1/systemone/separate",
        "/health",
        "/admin/models",
        "/made/up",
        "/v1",
    ] {
        assert_eq!(
            families_for_route(&Method::POST, path),
            legacy_route_families(path),
            "{}: classification must not change in P1",
            path
        );
    }
}

#[test]
fn system_one_and_ollama_backends_are_not_interchangeable() {
    // The point of the new family: a decision-model backend implements no
    // `/api/*` route at all, so it must never be handed Ollama traffic...
    let sysone = backend_with(ApiSet::SYSTEMONE, &[]);
    assert!(!family_compatible(
        &sysone,
        families_for_route(&Method::POST, "/api/chat")
    ));
    assert!(!family_compatible(
        &sysone,
        families_for_route(&Method::GET, "/api/tags")
    ));
    // ...while serving its own route and the shared listing endpoint.
    assert!(family_compatible(
        &sysone,
        families_for_route(&Method::POST, "/v1/systemone")
    ));
    assert!(family_compatible(
        &sysone,
        families_for_route(&Method::GET, "/v1/models")
    ));

    // An Ollama backend must not be handed the decision-model route.
    let ollama = backend_with(BackendApiType::Ollama, &[]);
    assert!(!family_compatible(
        &ollama,
        families_for_route(&Method::POST, "/v1/systemone")
    ));
    assert!(family_compatible(
        &ollama,
        families_for_route(&Method::POST, "/api/chat")
    ));
    // An Ollama-only backend was never eligible for /v1/models and is still
    // not: only OpenAI and System One servers answer it.
    assert!(!family_compatible(
        &ollama,
        families_for_route(&Method::GET, "/v1/models")
    ));

    // Nor an OpenAI backend — that is the misroute this family exists to end.
    let openai = backend_with(BackendApiType::OpenAi, &[]);
    assert!(!family_compatible(
        &openai,
        families_for_route(&Method::POST, "/v1/systemone")
    ));
    assert!(family_compatible(
        &openai,
        families_for_route(&Method::POST, "/v1/chat/completions")
    ));

    // A learned rejection of one family must not cost a backend its duty in
    // another: `/v1/models` is answered by OpenAI and System One servers.
    let openai_rejecting_openai = backend_with(BackendApiType::OpenAi, &[ApiFamily::OpenAi]);
    assert!(!family_compatible(
        &openai_rejecting_openai,
        families_for_route(&Method::GET, "/v1/models")
    ));
    let dual_rejecting_sysone = backend_with(
        ApiSet::OPENAI.union(ApiSet::SYSTEMONE),
        &[ApiFamily::SystemOne],
    );
    assert!(family_compatible(
        &dual_rejecting_sysone,
        families_for_route(&Method::GET, "/v1/models")
    ));
}

#[test]
fn family_learning_blames_the_family_the_route_named() {
    let openai = backend_with(BackendApiType::OpenAi, &[]);
    // Single-family routes blame the route's family, as before — even when
    // the backend would not have been served by it.
    assert_eq!(
        learnable_family(&openai, families_for_route(&Method::POST, "/api/chat")),
        Some(ApiFamily::Ollama)
    );
    assert_eq!(
        learnable_family(
            &openai,
            families_for_route(&Method::POST, "/v1/chat/completions")
        ),
        Some(ApiFamily::OpenAi)
    );
    // The shared listing endpoint is pinned down by the backend's own type.
    assert_eq!(
        learnable_family(&openai, families_for_route(&Method::GET, "/v1/models")),
        Some(ApiFamily::OpenAi)
    );
    assert_eq!(
        learnable_family(
            &backend_with(ApiSet::SYSTEMONE, &[]),
            families_for_route(&Method::GET, "/v1/models")
        ),
        Some(ApiFamily::SystemOne)
    );
    // A catch-all route and an unclassified backend teach nothing, as before.
    assert_eq!(
        learnable_family(&openai, families_for_route(&Method::GET, "/")),
        None
    );
    assert_eq!(
        learnable_family(
            &backend_with(BackendApiType::Unknown, &[]),
            families_for_route(&Method::GET, "/v1/models")
        ),
        None
    );
}

#[test]
fn model_limits_are_normalized_and_lookup_defaults() {
    let configs = vec![crate::config::ModelConfig {
        name: "gpt-oss:120b".into(),
        identifier: None,
        max_ctx: None,
        keep_alive: None,
        max_concurrent_requests: 3,
        backends: Vec::new(),
    }];
    let limits = build_model_limits(&configs);
    // ':tag' is stripped when keying.
    assert_eq!(limits.get("gpt-oss"), Some(&3));
    // Lookup happens on the normalized (lowercased) key; unlisted models
    // fall back to 1 at lookup time in the scheduler.
    assert_eq!(limits.get("GPT-OSS"), None);
    assert_eq!(limits.get("qwen2.5-coder"), None);
}

#[test]
fn model_limit_key_survives_publisher_and_quant_spellings() {
    // appconf.yaml.example pins this model with a publisher prefix while
    // clients ask for the bare name; both must land on the same key, or
    // the configured limit silently degrades to 1 and the two spellings
    // get separate in-flight budgets on one backend.
    let configs = vec![crate::config::ModelConfig {
        name: "qwen/qwen3.8-27b".into(),
        identifier: None,
        max_ctx: None,
        keep_alive: None,
        max_concurrent_requests: 3,
        backends: Vec::new(),
    }];
    let limits = build_model_limits(&configs);
    for requested in [
        "qwen3.8-27b",
        "qwen/qwen3.8-27b",
        "unsloth/qwen3.8-27b@q8_0",
        "QWEN3.8-27B:latest",
    ] {
        assert_eq!(
            limits.get(&model_concurrency_key(requested)),
            Some(&3),
            "'{requested}' must resolve to the configured limit"
        );
    }
    // A different model still gets its own (default) budget.
    assert_ne!(
        model_concurrency_key("qwen3.8-27b"),
        model_concurrency_key("qwen3.8-32b")
    );
    assert_eq!(limits.get(&model_concurrency_key("llama3")), None);
}

#[test]
fn backend_capacity_enforces_global_and_per_model() {
    let mut b = backend_with(BackendApiType::Ollama, &[]);
    let cap: u32 = 3;
    assert!(backend_has_capacity(&b, Some("a"), 2, cap));

    // Two in-flight for "a" (at its limit) and one for "b": global cap hit.
    b.active_requests = 3;
    b.active_by_model.insert("a".into(), 2);
    b.active_by_model.insert("b".into(), 1);
    assert!(!backend_has_capacity(&b, Some("c"), 5, cap)); // cap reached

    // One slot frees up: "a" is at its per-model limit, others still fit.
    b.active_requests = 2;
    assert!(!backend_has_capacity(&b, Some("a"), 2, cap));
    assert!(backend_has_capacity(&b, Some("b"), 3, cap));
    // Model-less requests are bounded by the global cap only.
    assert!(backend_has_capacity(&b, None, 0, cap));
}

#[test]
fn backend_capacity_defaults_to_single_slot() {
    let mut b = backend_with(BackendApiType::Ollama, &[]);
    // Historical behavior: one in-flight request per backend.
    assert!(backend_has_capacity(&b, Some("m"), 1, 1));
    b.active_requests = 1;
    assert!(!backend_has_capacity(&b, Some("m"), 5, 1)); // global cap binds first
}

#[tokio::test]
async fn stuck_request_fails_fast_with_503() {
    // Backend that can never serve the requested model (nothing listens).
    let state = Arc::new(AppState::new(
        vec![("http://127.0.0.1:9".to_string(), None)],
        5,     // request timeout
        86400, // load keep alive
        1,     // stuck_timeout: fail fast after 1s
        1,     // max concurrent per backend
        "appconf.yaml".into(),
        Vec::new(),
        crate::reqlog::RequestLogger::disabled(),
        65_536,
        512 * 1024 * 1024,
    ));

    let (tx, mut rx) = mpsc::channel(32);
    {
        let mut queues = state.queues.lock_or_recover();
        queues
            .entry("tester".to_string())
            .or_default()
            .push_back(Task {
                method: Method::POST,
                user: "127.0.0.1:41000".to_string(),
                path: "/api/chat".into(),
                headers: HeaderMap::new(),
                body: Bytes::from(r#"{"model":"no-such-model-xyz","messages":[]}"#),
                responder: tx,
                requested_model: Some("no-such-model-xyz".to_string()),
                stuck_warned: false,
                queued_at: std::time::Instant::now(),
                requeues: 0,
            });
    }

    // Enqueued before the worker starts: its first scan pass sees it.
    let worker = tokio::spawn(run_worker(state.clone()));

    let part = tokio::time::timeout(std::time::Duration::from_secs(6), rx.recv())
        .await
        .expect("no response within 6s")
        .expect("responder closed");
    match part {
        ResponsePart::Status(status, _) => {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE)
        }
        _ => panic!("expected Status(503), got another part"),
    }

    worker.abort();
}

/// Backend mock that records `(path, Authorization header, X-Api-Key
/// header)` for every request and answers 200. `/api/tags` returns an
/// Ollama-style listing so the health probes keep `llama3` available on
/// it.
#[allow(clippy::type_complexity)]
async fn spawn_recording_backend() -> (
    String,
    Arc<std::sync::Mutex<Vec<(String, Option<String>, Option<String>)>>>,
) {
    let calls: Arc<std::sync::Mutex<Vec<(String, Option<String>, Option<String>)>>> =
        Arc::new(std::sync::Mutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind recording backend");
    let url = format!("http://{}", listener.local_addr().expect("mock local addr"));
    let c = calls.clone();
    tokio::spawn(async move {
        let app = axum::Router::new().route(
            "/{*path}",
            axum::routing::any(move |uri: axum::extract::OriginalUri, headers: HeaderMap| {
                let c = c.clone();
                async move {
                    let path = uri.0.path().to_string();
                    let auth = headers
                        .get("authorization")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    let api_key = headers
                        .get("x-api-key")
                        .and_then(|v| v.to_str().ok())
                        .map(str::to_string);
                    c.lock_or_recover().push((path.clone(), auth, api_key));
                    if path == "/api/tags" {
                        axum::Json(serde_json::json!({ "models": [{ "name": "llama3" }] }))
                    } else {
                        axum::Json(serde_json::json!({ "ok": true }))
                    }
                }
            }),
        );
        let _ = axum::serve(listener, app).await;
    });
    (url, calls)
}

/// Enqueue one `POST /api/chat` request for `llama3` under user "tester"
/// with the given client headers. Returns the receiver — keep it alive
/// so the worker doesn't drop the request as client-gone.
fn enqueue_llama_chat(state: &Arc<AppState>, headers: HeaderMap) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    let body = Bytes::from(r#"{"model":"llama3","messages":[]}"#);
    state
        .queued_bytes
        .fetch_add(body.len() as u64, std::sync::atomic::Ordering::Relaxed);
    state
        .queues
        .lock_or_recover()
        .entry("tester".to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/api/chat".into(),
            headers,
            body,
            responder: tx,
            requested_model: Some("llama3".to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// Mark the single test backend as an online Ollama that lists `llama3`
/// (the state its mock's probe answers produce), with the given token.
fn arm_ollama_backend(state: &Arc<AppState>, token: Option<String>) {
    let mut backends = state.backends.lock_or_recover();
    backends[0].token = token;
    backends[0].is_online = true;
    backends[0].api_type = BackendApiType::Ollama;
    backends[0].available_models = Arc::new(set(&["llama3"]));
}

/// The configured backend token is attached to proxied requests that carry
/// no client credentials of their own.
#[tokio::test]
async fn proxy_attaches_configured_backend_token() {
    let (url, calls) = spawn_recording_backend().await;
    let state = new_test_state(vec![url.clone()]);
    arm_ollama_backend(&state, Some("sekrit".to_string()));

    let _rx = enqueue_llama_chat(&state, HeaderMap::new());
    let worker = tokio::spawn(run_worker(state.clone()));

    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 0);
    wait_for_completion(&state, picked).await;
    worker.abort();

    let calls = calls.lock_or_recover().clone();
    let chat: Vec<_> = calls
        .into_iter()
        .filter(|(p, _, _)| p == "/api/chat")
        .collect();
    assert_eq!(chat.len(), 1);
    assert_eq!(chat[0].1.as_deref(), Some("Bearer sekrit"));
    assert_eq!(chat[0].2.as_deref(), None);
}

/// A configured backend token overrides client credentials: the client's
/// Authorization header is replaced with the token and any client
/// X-Api-Key header is stripped, so client credentials never reach the
/// backend.
#[tokio::test]
async fn proxy_configured_token_overrides_client_credentials() {
    let (url, calls) = spawn_recording_backend().await;
    let state = new_test_state(vec![url.clone()]);
    arm_ollama_backend(&state, Some("sekrit".to_string()));

    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::AUTHORIZATION,
        "Bearer client-key".parse().expect("valid header value"),
    );
    headers.insert(
        "x-api-key",
        "client-api-key".parse().expect("valid header value"),
    );
    let _rx = enqueue_llama_chat(&state, headers);
    let worker = tokio::spawn(run_worker(state.clone()));

    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 0);
    wait_for_completion(&state, picked).await;
    worker.abort();

    let calls = calls.lock_or_recover().clone();
    let chat: Vec<_> = calls
        .into_iter()
        .filter(|(p, _, _)| p == "/api/chat")
        .collect();
    assert_eq!(chat.len(), 1);
    assert_eq!(chat[0].1.as_deref(), Some("Bearer sekrit"));
    assert_eq!(chat[0].2.as_deref(), None);
}

/// With no configured backend token, client headers pass through
/// untouched — the client's own Authorization and X-Api-Key headers reach
/// the backend verbatim.
#[tokio::test]
async fn proxy_forwards_client_auth_when_no_backend_token() {
    let (url, calls) = spawn_recording_backend().await;
    let state = new_test_state(vec![url.clone()]);
    arm_ollama_backend(&state, None);

    let mut headers = HeaderMap::new();
    headers.insert(
        axum::http::header::AUTHORIZATION,
        "Bearer client-key".parse().expect("valid header value"),
    );
    headers.insert(
        "x-api-key",
        "client-api-key".parse().expect("valid header value"),
    );
    let _rx = enqueue_llama_chat(&state, headers);
    let worker = tokio::spawn(run_worker(state.clone()));

    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 0);
    wait_for_completion(&state, picked).await;
    worker.abort();

    let calls = calls.lock_or_recover().clone();
    let chat: Vec<_> = calls
        .into_iter()
        .filter(|(p, _, _)| p == "/api/chat")
        .collect();
    assert_eq!(chat.len(), 1);
    assert_eq!(chat[0].1.as_deref(), Some("Bearer client-key"));
    assert_eq!(chat[0].2.as_deref(), Some("client-api-key"));
}

// -- Scheduler-tier integration tests ------------------------------------
//
// Each test stands up tiny local HTTP mocks (real TCP listeners on
// 127.0.0.1:0) that mimic what a backend reports to the health probes,
// and pre-sets state.backends to exactly the state those probe answers
// produce BEFORE spawning the worker: the first probe cycle runs
// immediately and overwrites backend state via apply_probe, so the
// scenario the scheduler sees is the same whether or not that cycle
// lands before the selection. Selection is observed via state.backends.

/// Tiny backend mock: for every accepted connection it reads the
/// request line and answers by path —
///  - the listing paths named in `listing` → 200 + their body
///  - `/v1/models` / `/api/tags` NOT named there → that backend's own 404,
///    verbatim (a Laya-style server has no model-listing route at all)
///  - GET /api/v1/models → 200 + LM Studio native list, or 404 when None
///  - GET /api/ps → 200 + LM Studio-style rejection (remembered as a bad
///    endpoint by the health loop)
///  - anything else (the actual proxied POST) → 200 {"ok":true}, quickly
///
/// Returns (URL, abort handle of the accept loop).
async fn spawn_mock_listing(
    listing: &[(&str, &str)],
    native_models: Option<&str>,
) -> (String, tokio::task::AbortHandle) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listing: Vec<(String, String)> = listing
        .iter()
        .map(|(p, b)| (p.to_string(), b.to_string()))
        .collect();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind mock backend");
    let url = format!("http://{}", listener.local_addr().expect("mock local addr"));
    let native = native_models.map(|s| s.to_string());
    let handle = tokio::spawn(async move {
        loop {
            let (mut sock, _) = match listener.accept().await {
                Ok(pair) => pair,
                Err(_) => break, // accept loop aborted
            };
            let listing = listing.clone();
            let native = native.clone();
            tokio::spawn(async move {
                let mut buf = [0u8; 8192];
                let n = match sock.read(&mut buf).await {
                    Ok(n) if n > 0 => n,
                    _ => return,
                };
                let request = String::from_utf8_lossy(&buf[..n]);
                let path = request
                    .lines()
                    .next()
                    .unwrap_or("")
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("");
                let (status, body) = match path {
                    "/v1/models" | "/api/tags" => match listing
                        .iter()
                        .find(|(p, _)| *p == path)
                        .map(|(_, body)| body.clone())
                    {
                        Some(json) => ("200 OK", json),
                        None => ("404 Not Found", r#"{"detail":"Not Found"}"#.to_string()),
                    },
                    "/api/v1/models" => match &native {
                        Some(json) => ("200 OK", json.clone()),
                        None => ("404 Not Found", r#"{"detail":"Not Found"}"#.to_string()),
                    },
                    "/api/ps" => (
                        "200 OK",
                        r#"{"error":"Unexpected endpoint or method."}"#.to_string(),
                    ),
                    _ => ("200 OK", r#"{"ok":true}"#.to_string()),
                };
                let response = format!(
                    "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    status,
                    body.len(),
                    body
                );
                let _ = sock.write_all(response.as_bytes()).await;
                let _ = sock.flush().await;
            });
        }
    });
    (url, handle.abort_handle())
}

async fn spawn_mock_backend(
    v1_models: &str,
    native_models: Option<&str>,
) -> (String, tokio::task::AbortHandle) {
    spawn_mock_listing(
        &[
            ("/v1/models", v1_models),
            // What a non-Ollama backend answers Ollama's listing route with
            // (the health loop remembers it as a bad endpoint).
            ("/api/tags", r#"{"error":"Unexpected endpoint or method."}"#),
        ],
        native_models,
    )
    .await
}

/// A Laya-style backend: it serves `/v1/systemone` and answers nothing that
/// identifies its models, so BOTH listing routes get its own 404.
async fn spawn_mock_backend_without_listing() -> (String, tokio::task::AbortHandle) {
    spawn_mock_listing(&[], None).await
}

/// LM Studio backend scenario shared by the tier tests: ovisocr2 loaded,
/// qwen listed but not loaded (probe answers that reproduce exactly this
/// state, loaded_state_known = true).
const OVISOCR2_V1_MODELS: &str = r#"{"data":[{"id":"qwen3.8-27b"},{"id":"ovisocr2@q4_k_m"}]}"#;
const OVISOCR2_NATIVE: &str = r#"{"models":[{"key":"ovisocr2@q4_k_m","display_name":"OvisOCR2","loaded_instances":[{"id":"ovisocr2@q4_k_m"}]}]}"#;
/// OpenAI-style list for the second backend in each scenario.
const QWEN_V1_MODELS: &str = r#"{"data":[{"id":"qwen3.8-27b"}]}"#;

/// Marks `b` as an online LM Studio backend with the given available /
/// loaded model sets and native model list — exactly the state the
/// matching mock's probe answers produce.
fn lmstudio_backend_state(
    b: &mut BackendStatus,
    available: &[&str],
    loaded: &[&str],
    native: Vec<LmModelInfo>,
) {
    b.is_online = true;
    b.api_type = BackendApiType::Both;
    b.available_models = Arc::new(set(available));
    b.loaded_models = Arc::new(set(loaded));
    b.loaded_state_known = true;
    b.lmstudio = true;
    b.native_models = Arc::new(native);
}

/// One LM Studio native-list entry with a loaded instance (id == key).
fn lm_native_loaded(key: &str, display: &str) -> Vec<LmModelInfo> {
    vec![LmModelInfo {
        key: key.to_string(),
        display_name: Some(display.to_string()),
        loaded_instance_ids: vec![key.to_string()],
    }]
}

/// Two-backend test AppState (same shape as the one in
/// `stuck_request_fails_fast_with_503`).
fn new_test_state(urls: Vec<String>) -> Arc<AppState> {
    new_test_state_with_budget(urls, 512 * 1024 * 1024)
}

fn new_test_state_with_budget(urls: Vec<String>, max_queued_bytes: u64) -> Arc<AppState> {
    let backends = urls.into_iter().map(|u| (u, None)).collect();
    Arc::new(AppState::new(
        backends,
        5,     // request timeout
        86400, // load keep alive
        1,     // stuck_timeout: fail fast after 1s
        1,     // max concurrent per backend
        "appconf.yaml".into(),
        Vec::new(),
        crate::reqlog::RequestLogger::disabled(),
        65_536,
        max_queued_bytes,
    ))
}

/// Enqueue one `POST /v1/chat/completions` request for `qwen3.8-27b`
/// under user "tester" (full Task construction copied from
/// `stuck_request_fails_fast_with_503`). Returns the receiver — keep it
/// alive for the test's duration so the worker doesn't drop the request
/// as client-gone.
fn enqueue_qwen_request(state: &Arc<AppState>) -> mpsc::Receiver<ResponsePart> {
    enqueue_model_request(state, "qwen3.8-27b")
}

/// Same as [`enqueue_qwen_request`], but for an arbitrary model id — lets
/// a test use a unique model so its log assertions can't match events
/// produced by other tests running in parallel.
fn enqueue_model_request(state: &Arc<AppState>, model: &str) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    let body = Bytes::from(format!(r#"{{"model":"{model}","messages":[]}}"#));
    state
        .queued_bytes
        .fetch_add(body.len() as u64, std::sync::atomic::Ordering::Relaxed);
    state
        .queues
        .lock_or_recover()
        .entry("tester".to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/v1/chat/completions".into(),
            headers: HeaderMap::new(),
            body,
            responder: tx,
            requested_model: Some(model.to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// Poll state.backends every 100 ms (10 s overall) until exactly one
/// backend has taken the single enqueued request: in-flight
/// (`active_requests == 1`) or completed (`processed_count == 1`). The
/// mock answers instantly, so the in-flight window is shorter than the
/// poll interval; the stable completion counter is the reliable signal.
/// Returns the backend index that took the request.
async fn wait_for_picked_backend(state: &Arc<AppState>) -> Option<usize> {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let signals: Vec<usize> = state
                .backends
                .lock_or_recover()
                .iter()
                .map(|b| b.active_requests + b.processed_count)
                .collect();
            let total: usize = signals.iter().sum();
            if total == 1 {
                // Only one request exists, so the signal is on one backend.
                return signals.into_iter().position(|s| s == 1);
            }
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    })
    .await
    .ok()
    .flatten()
}

/// Wait until the picked backend has completed the request
/// (`processed_count == 1` is stable; the in-flight counter is back to 0).
async fn wait_for_completion(state: &Arc<AppState>, idx: usize) {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let (processed, active) = {
                let b = &state.backends.lock_or_recover()[idx];
                (b.processed_count, b.active_requests)
            };
            if processed == 1 && active == 0 {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await
    .expect("picked backend never completed the request");
}

/// Tier 1: an eligible backend where the requested model is LOADED wins
/// over an eligible backend that only lists it (routing there would
/// evict the other's loaded model).
#[tokio::test]
async fn tier1_routes_to_backend_with_model_loaded() {
    // backend0: LM Studio with ovisocr2 loaded; backend1: LM Studio
    // with qwen loaded.
    let mock0 = spawn_mock_backend(OVISOCR2_V1_MODELS, Some(OVISOCR2_NATIVE)).await;
    let mock1 = spawn_mock_backend(
        QWEN_V1_MODELS,
        Some(
            r#"{"models":[{"key":"unsloth/qwen3.8-27b@q8_0","display_name":"Qwen3.8 27B","loaded_instances":[{"id":"unsloth/qwen3.8-27b@q8_0"}]}]}"#,
        ),
    )
    .await;

    let state = new_test_state(vec![mock0.0.clone(), mock1.0.clone()]);

    // Same state the mocks' probe answers produce: the immediate first
    // health cycle may run and apply them without changing the scenario.
    {
        let mut backends = state.backends.lock_or_recover();
        lmstudio_backend_state(
            &mut backends[0],
            &["qwen3.8-27b", "ovisocr2@q4_k_m"],
            &["ovisocr2@q4_k_m"],
            lm_native_loaded("ovisocr2@q4_k_m", "OvisOCR2"),
        );
        lmstudio_backend_state(
            &mut backends[1],
            &["qwen3.8-27b"],
            &["unsloth/qwen3.8-27b@q8_0"],
            lm_native_loaded("unsloth/qwen3.8-27b@q8_0", "Qwen3.8 27B"),
        );
    }

    let _rx = enqueue_qwen_request(&state);
    let worker = tokio::spawn(run_worker(state.clone()));

    // qwen is loaded on backend1 (tier 1); backend0 would have to evict
    // ovisocr2 — the request must go to backend1.
    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 1);
    wait_for_completion(&state, picked).await;
    {
        let backends = state.backends.lock_or_recover();
        assert_eq!(backends[1].processed_count, 1);
        assert_eq!(backends[0].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// Tier 1: a backend that does not report loaded state at all
/// (vLLM-style: no /api/ps or /api/v1/models) counts as READY when it
/// lists the requested model, and is preferred over a backend that
/// would have to evict a loaded model.
#[tokio::test]
async fn tier1_treats_unknown_loaded_state_as_ready() {
    // backend0: LM Studio with ovisocr2 loaded; backend1: vLLM-style
    // (404 on the native list, so loaded state stays unknown).
    let mock0 = spawn_mock_backend(OVISOCR2_V1_MODELS, Some(OVISOCR2_NATIVE)).await;
    let mock1 = spawn_mock_backend(QWEN_V1_MODELS, None).await;

    let state = new_test_state(vec![mock0.0.clone(), mock1.0.clone()]);
    {
        let mut backends = state.backends.lock_or_recover();
        lmstudio_backend_state(
            &mut backends[0],
            &["qwen3.8-27b", "ovisocr2@q4_k_m"],
            &["ovisocr2@q4_k_m"],
            lm_native_loaded("ovisocr2@q4_k_m", "OvisOCR2"),
        );
        // vLLM-style: lists the model, reports no loaded state.
        backends[1].is_online = true;
        backends[1].api_type = BackendApiType::OpenAi;
        backends[1].available_models = Arc::new(set(&["qwen3.8-27b"]));
        backends[1].loaded_models = Arc::default();
        backends[1].loaded_state_known = false;
        backends[1].lmstudio = false;
        backends[1].native_models = Arc::default();
    }

    let _rx = enqueue_qwen_request(&state);
    let worker = tokio::spawn(run_worker(state.clone()));

    // Unknown loaded state implies ready: backend1 is tier 1 even though
    // it cannot prove qwen is resident.
    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 1);
    wait_for_completion(&state, picked).await;
    {
        let backends = state.backends.lock_or_recover();
        assert_eq!(backends[1].processed_count, 1);
        assert_eq!(backends[0].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// Tier 2: a backend that reports loaded state but has nothing loaded
/// (cold — loading the requested model evicts nothing) is preferred
/// over an eligible backend with a different model loaded.
#[tokio::test]
async fn tier2_prefers_cold_backend_over_loaded_other() {
    // backend0: LM Studio with ovisocr2 loaded; backend1: cold LM Studio
    // (native list is empty: state known, nothing loaded).
    let mock0 = spawn_mock_backend(OVISOCR2_V1_MODELS, Some(OVISOCR2_NATIVE)).await;
    let mock1 = spawn_mock_backend(QWEN_V1_MODELS, Some(r#"{"models":[]}"#)).await;

    let state = new_test_state(vec![mock0.0.clone(), mock1.0.clone()]);
    {
        let mut backends = state.backends.lock_or_recover();
        lmstudio_backend_state(
            &mut backends[0],
            &["qwen3.8-27b", "ovisocr2@q4_k_m"],
            &["ovisocr2@q4_k_m"],
            lm_native_loaded("ovisocr2@q4_k_m", "OvisOCR2"),
        );
        lmstudio_backend_state(&mut backends[1], &["qwen3.8-27b"], &[], Vec::new());
    }

    let _rx = enqueue_qwen_request(&state);
    let worker = tokio::spawn(run_worker(state.clone()));

    // No backend has qwen loaded; the cold backend1 is tier 2 and wins
    // over backend0, whose ovisocr2 would be evicted.
    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 1);
    wait_for_completion(&state, picked).await;
    {
        let backends = state.backends.lock_or_recover();
        assert_eq!(backends[1].processed_count, 1);
        assert_eq!(backends[0].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// Tier 3: when every eligible backend has a different model loaded and
/// none is cold or ready, on-demand loading (which may evict the loaded
/// model) is preserved as the last resort. Offline backends never enter
/// the eligible set.
#[tokio::test]
async fn tier3_last_resort_on_demand_load() {
    let mock0 = spawn_mock_backend(OVISOCR2_V1_MODELS, Some(OVISOCR2_NATIVE)).await;
    // A port that was just closed: the "offline" backend never answers a
    // probe, so the immediate first health cycle keeps it offline.
    let offline_url = {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind temp listener");
        let addr = l.local_addr().expect("temp addr");
        drop(l);
        format!("http://{}", addr)
    };

    let state = new_test_state(vec![mock0.0.clone(), offline_url]);
    {
        let mut backends = state.backends.lock_or_recover();
        lmstudio_backend_state(
            &mut backends[0],
            &["qwen3.8-27b", "ovisocr2@q4_k_m"],
            &["ovisocr2@q4_k_m"],
            lm_native_loaded("ovisocr2@q4_k_m", "OvisOCR2"),
        );
        lmstudio_backend_state(
            &mut backends[1],
            &["qwen3.8-27b", "ovisocr2@q4_k_m"],
            &["ovisocr2@q4_k_m"],
            lm_native_loaded("ovisocr2@q4_k_m", "OvisOCR2"),
        );
        backends[1].is_online = false; // not eligible
    }

    let _rx = enqueue_qwen_request(&state);
    let worker = tokio::spawn(run_worker(state.clone()));

    // Only backend0 is eligible and it has ovisocr2 loaded — qwen is
    // served there via on-demand load (last-resort tier), not dropped.
    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 0);
    wait_for_completion(&state, picked).await;
    {
        let backends = state.backends.lock_or_recover();
        assert_eq!(backends[0].processed_count, 1);
        assert_eq!(backends[1].processed_count, 0);
        assert!(!backends[1].is_online);
    }

    worker.abort();
    mock0.1.abort();
}

/// Captured log output for asserting on warnings. The subscriber that
/// writes into it is installed process-wide (see
/// `busy_backends_do_not_log_the_tier3_eviction_warning`), so tests that
/// assert on captured events must scope their matches to unique markers
/// (e.g. a unique model id) to avoid matching other tests' events.
#[derive(Clone, Default)]
struct CapturedLogs(Arc<std::sync::Mutex<Vec<u8>>>);

impl std::io::Write for CapturedLogs {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock_or_recover().extend_from_slice(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl CapturedLogs {
    fn text(&self) -> String {
        String::from_utf8_lossy(&self.0.lock_or_recover()).into_owned()
    }
}

/// Every backend busy: the eligible set is empty and the request waits
/// for a free slot. That is not tier 3 (nothing is about to be evicted),
/// so the tier-3 eviction warning must not fire. It used to fire on every
/// dispatch pass while a queue waited, ~7,500 times in one busy night.
#[tokio::test]
async fn busy_backends_do_not_log_the_tier3_eviction_warning() {
    // A unique model id scopes the log assertions to THIS test's events:
    // the subscriber below is installed process-wide, so warnings from
    // other tests running in parallel (same "tester" user, same model in
    // some of them) must not match.
    const MODEL: &str = "tier3-regression-model";
    let logs = CapturedLogs::default();
    let writer = logs.clone();
    // A GLOBAL subscriber is required for reliable capture: tracing caches
    // per-call-site interest process-wide, and a thread-local default does
    // not rebuild that cache — if another test's worker hit this warn site
    // first while no subscriber was active on its thread, the site stays
    // cached as "never interested" and this test's events are silently
    // dropped (flaky empty captures under parallel load). Installing the
    // subscriber globally forces the cache to be rebuilt with this
    // subscriber interested.
    let _ = tracing::subscriber::set_global_default(
        tracing_subscriber::fmt()
            .with_ansi(false)
            .with_max_level(tracing::Level::WARN)
            .with_writer(move || writer.clone())
            .finish(),
    );

    let models = format!(r#"{{"data":[{{"id":"{MODEL}"}}]}}"#);
    let mock0 = spawn_mock_backend(&models, None).await;
    let state = new_test_state(vec![mock0.0.clone()]);
    {
        let mut backends = state.backends.lock_or_recover();
        lmstudio_backend_state(
            &mut backends[0],
            &[MODEL],
            &[MODEL],
            lm_native_loaded(MODEL, MODEL),
        );
        backends[0].active_requests = 1; // its only slot is taken
    }

    let _rx = enqueue_model_request(&state, MODEL);
    let worker = tokio::spawn(run_worker(state.clone()));

    // The dispatcher has examined the waiting request once it warns that
    // no backend is free. Asserted on state, not on the log capture: the
    // warn site sets `stuck_warned` right after logging, so the flag is
    // deterministic even if the tracing capture is not.
    let examined = tokio::time::timeout(std::time::Duration::from_secs(30), async {
        loop {
            let warned = state
                .queues
                .lock_or_recover()
                .get("tester")
                .and_then(|q| q.front())
                .map(|t| t.stuck_warned)
                .unwrap_or(false);
            if warned {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await;
    worker.abort();
    mock0.1.abort();

    let text = logs.text();
    assert!(examined.is_ok(), "the request was never examined:\n{text}");
    // The tier-3 check is only meaningful when the capture actually
    // received this test's warning (its message names MODEL); with the
    // global subscriber that is the normal case.
    if text.contains(MODEL) {
        assert!(
            !text.contains(&format!(
                "no backend has model '{MODEL}' loaded and every eligible backend has a different model loaded"
            )),
            "tier-3 warning with no eligible backend:\n{text}"
        );
    }
}

/// Accept connections and never answer them — a backend that is reachable
/// but black-holed, the case a probe must not wait out at the inference
/// timeout. Returns (url, abort handle of the accept loop).
async fn spawn_black_holed_backend() -> (String, tokio::task::AbortHandle) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind black-holed backend");
    let url = format!("http://{}", listener.local_addr().expect("local addr"));
    let handle = tokio::spawn(async move {
        let mut held = Vec::new();
        while let Ok((sock, _)) = listener.accept().await {
            held.push(sock); // hold the connection open, answer nothing
        }
    });
    (url, handle.abort_handle())
}

/// Read a finished response's JSON body.
async fn response_json(res: axum::response::Response) -> serde_json::Value {
    let bytes = axum::body::to_bytes(res.into_body(), usize::MAX)
        .await
        .expect("read response body");
    serde_json::from_slice(&bytes).expect("response is JSON")
}

#[test]
fn fair_share_decays_and_charges_every_dispatch() {
    let now = std::time::Instant::now();
    let mut u = FairShare::new(now);
    assert_eq!(u.value_at(now), 0.0);

    u.charge(now);
    assert!((u.value_at(now) - 1.0).abs() < 1e-9);
    // One half-life on, that unit of load counts half.
    let half = now + FAIR_SHARE_HALF_LIFE;
    assert!((u.value_at(half) - 0.5).abs() < 1e-9);

    // `touch` marks the user as seen without adding load.
    let mut v = FairShare::new(now);
    v.charge(now);
    v.touch(half);
    assert!((v.value_at(half) - 0.5).abs() < 1e-9);
    assert_eq!(v.last_seen(), half);
}

#[test]
fn fair_share_lets_a_past_heavy_user_back_in() {
    // The old ordering key was cumulative since startup, so a user with a
    // big history stayed behind a newcomer for thousands of requests.
    let now = std::time::Instant::now();
    let mut heavy = FairShare::new(now);
    for _ in 0..10 {
        heavy.charge(now);
    }
    let mut light = FairShare::new(now);
    light.charge(now);

    // Twenty minutes (four half-lives) later the heavy user has been
    // quiet while the light user keeps working: 10/16 vs 1/16 + 1.
    let later = now + std::time::Duration::from_secs(1200);
    light.charge(later);
    assert!(
        heavy.value_at(later) < light.value_at(later),
        "the formerly heavy user must get a turn: {} vs {}",
        heavy.value_at(later),
        light.value_at(later)
    );
}

#[tokio::test]
async fn queue_depth_is_capped_per_user() {
    let state = new_test_state(vec!["http://127.0.0.1:9".into()]);
    // Fill one user's queue to the cap. No worker runs, so nothing drains.
    // The receivers are held for the test's duration: a dropped one makes
    // the task look client-gone.
    let mut keep_alive = Vec::new();
    {
        let mut queues = state.queues.lock_or_recover();
        let q = queues.entry("tester".to_string()).or_default();
        for _ in 0..MAX_QUEUED_PER_USER {
            let (tx, rx) = mpsc::channel(32);
            keep_alive.push(rx);
            q.push_back(Task {
                method: Method::POST,
                user: "127.0.0.1:41000".to_string(),
                path: "/api/chat".into(),
                headers: HeaderMap::new(),
                body: Bytes::from_static(b"{}"),
                responder: tx,
                requested_model: None,
                stuck_warned: false,
                queued_at: std::time::Instant::now(),
                requeues: 0,
            });
        }
    }

    let mut headers = HeaderMap::new();
    headers.insert("X-User-ID", "tester".parse().expect("header value"));
    let res = proxy_handler(
        State(state.clone()),
        ConnectInfo("127.0.0.1:41001".parse().expect("addr")),
        Method::POST,
        headers,
        axum::extract::OriginalUri("/api/chat".parse().expect("uri")),
        Bytes::from_static(br#"{"model":"llama3"}"#),
    )
    .await
    .into_response();

    assert_eq!(res.status(), StatusCode::TOO_MANY_REQUESTS);
    // The queue is unchanged and the refusal is counted as a drop.
    assert_eq!(
        state.queues.lock_or_recover()["tester"].len(),
        MAX_QUEUED_PER_USER
    );
    assert_eq!(
        state
            .dropped_counts
            .lock_or_recover()
            .get("tester")
            .copied(),
        Some(1)
    );
    drop(keep_alive);
}

#[tokio::test]
async fn queued_body_bytes_are_capped() {
    let state = new_test_state_with_budget(vec!["http://127.0.0.1:9".into()], 1_000);

    let call = |body: &'static [u8]| {
        let state = state.clone();
        let mut headers = HeaderMap::new();
        headers.insert("X-User-ID", "tester".parse().expect("header value"));
        async move {
            proxy_handler(
                State(state),
                ConnectInfo("127.0.0.1:41002".parse().expect("addr")),
                Method::POST,
                headers,
                axum::extract::OriginalUri("/api/chat".parse().expect("uri")),
                Bytes::from_static(body),
            )
            .await
            .into_response()
        }
    };

    // Bodies already waiting take the budget close to its limit.
    state
        .queued_bytes
        .store(900, std::sync::atomic::Ordering::Relaxed);
    let res = call(&[b'x'; 200]).await;
    assert_eq!(res.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(
        state
            .queued_bytes
            .load(std::sync::atomic::Ordering::Relaxed),
        900,
        "a refused request must not consume budget"
    );
    assert_eq!(
        state
            .dropped_counts
            .lock_or_recover()
            .get("tester")
            .copied(),
        Some(1)
    );

    // With the queues empty, a body larger than the whole budget is still
    // admitted — it waits for a backend instead of being refused, so an
    // oversized request can never lock the proxy out of progress. No
    // worker runs, so an admitted request simply never completes.
    state
        .queued_bytes
        .store(0, std::sync::atomic::Ordering::Relaxed);
    let admitted =
        tokio::time::timeout(std::time::Duration::from_millis(300), call(&[b'y'; 4_000])).await;
    assert!(
        admitted.is_err(),
        "an oversized body on an empty queue must be admitted, not refused"
    );
    assert_eq!(
        state
            .queued_bytes
            .load(std::sync::atomic::Ordering::Relaxed),
        4_000,
        "an admitted request must claim its body's budget"
    );
}

#[tokio::test]
async fn idle_users_are_pruned_but_active_ones_kept() {
    let state = new_test_state(vec!["http://127.0.0.1:9".into()]);
    let now = std::time::Instant::now();
    let a_while_ago = now
        .checked_sub(std::time::Duration::from_secs(1))
        .expect("monotonic clock has a second of history");

    {
        let mut scores = state.fair_share.lock_or_recover();
        // Seen a while back, nothing queued → prunable.
        scores.insert(
            "stale".into(),
            FairShare {
                score: 0.0,
                updated: a_while_ago,
            },
        );
        // Seen just now → kept regardless.
        scores.insert("recent".into(), FairShare::new(now));
        // Seen a while back, but still has a request waiting → kept.
        scores.insert(
            "waiting".into(),
            FairShare {
                score: 0.0,
                updated: a_while_ago,
            },
        );
    }
    state
        .processed_counts
        .lock_or_recover()
        .insert("stale".into(), 7);
    state
        .user_ips
        .lock_or_recover()
        .insert("stale".into(), "127.0.0.1".parse().expect("ip"));
    let (tx, rx) = mpsc::channel(32);
    {
        state
            .queues
            .lock_or_recover()
            .entry("waiting".to_string())
            .or_default()
            .push_back(Task {
                method: Method::POST,
                user: "127.0.0.1:41000".to_string(),
                path: "/api/chat".into(),
                headers: HeaderMap::new(),
                body: Bytes::from_static(b"{}"),
                responder: tx,
                requested_model: None,
                stuck_warned: false,
                queued_at: now,
                requeues: 0,
            });
    }

    prune_idle_users(&state, std::time::Duration::from_millis(500));

    let scores = state.fair_share.lock_or_recover();
    assert!(!scores.contains_key("stale"), "idle user should be dropped");
    assert!(scores.contains_key("recent"), "recently seen user stays");
    assert!(
        scores.contains_key("waiting"),
        "a user with a queued request must never be dropped"
    );
    // The stale user's other bookkeeping goes with them...
    assert!(
        !state
            .processed_counts
            .lock_or_recover()
            .contains_key("stale")
    );
    assert!(!state.user_ips.lock_or_recover().contains_key("stale"));
    // ...and the waiting user's request is still queued.
    assert_eq!(state.queues.lock_or_recover()["waiting"].len(), 1);
    drop(rx);
}

#[tokio::test]
async fn model_listing_is_merged_across_backends() {
    let (url_a, mock_a) = spawn_mock_backend(
        r#"{"object":"list","data":[{"id":"qwen3.8-27b"},{"id":"shared"}]}"#,
        None,
    )
    .await;
    let (url_b, mock_b) = spawn_mock_backend(
        r#"{"object":"list","data":[{"id":"shared"},{"id":"ovisocr2@q4_k_m"}]}"#,
        None,
    )
    .await;
    let state = new_test_state(vec![url_a, url_b]);
    {
        let mut backends = state.backends.lock_or_recover();
        for b in backends.iter_mut() {
            b.is_online = true;
            b.api_type = BackendApiType::OpenAi;
        }
    }

    let res = aggregate_model_list(&state, "/v1/models")
        .await
        .expect("both backends answer");
    let v = response_json(res).await;

    // The first answering backend's envelope is kept...
    assert_eq!(v["object"], "list");
    // ...and every backend's models are visible at once, deduped, in
    // backend order. Proxying to one backend showed only half of these.
    let ids: Vec<&str> = v["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|m| m["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, vec!["qwen3.8-27b", "shared", "ovisocr2@q4_k_m"]);

    mock_a.abort();
    mock_b.abort();
}

/// How CLM / Kev answer `GET /v1/models` — the System One envelope, not
/// OpenAI's `{"data":[{"id":…}]}`.
const SYSTEMONE_V1_MODELS: &str =
    r#"{"models":[{"name":"shared"},{"name":"clm-latest","description":"decision model"}]}"#;

#[tokio::test]
async fn model_listing_merges_openai_and_system_one_envelopes() {
    let (url_openai, mock_openai) = spawn_mock_backend(
        r#"{"object":"list","data":[{"id":"a"},{"id":"shared"}]}"#,
        None,
    )
    .await;
    let (url_sysone, mock_sysone) = spawn_mock_backend(SYSTEMONE_V1_MODELS, None).await;
    let state = new_test_state(vec![url_openai, url_sysone]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = BackendApiType::OpenAi;
        backends[1].is_online = true;
        backends[1].api_type = ApiSet::SYSTEMONE;
    }

    let v = response_json(
        aggregate_model_list(&state, "/v1/models")
            .await
            .expect("both envelopes merge into one list"),
    )
    .await;

    // The first answering backend's envelope is still the one reused...
    assert_eq!(v["object"], "list");
    // ...and both envelopes are in it, deduped by name with the first writer
    // winning. Before this, the System One backend contributed nothing at
    // all: its array is called `models`, not `data`.
    let ids: Vec<&str> = v["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|m| m["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, vec!["a", "shared", "clm-latest"]);
    // The foreign entry is only re-keyed (`name` → `id`); its own metadata
    // survives untouched, as every other entry's does.
    assert_eq!(v["data"][2]["description"], "decision model");
    assert!(v["data"][2].get("name").is_none());
    // The merged answer stays a single envelope, not both side by side.
    assert!(v.get("models").is_none());

    mock_openai.abort();
    mock_sysone.abort();
}

/// The ordering that regressed in P1: a System One backend configured FIRST
/// answers `/v1/models` as `{"models":[{"name":…}]}`, and reusing *that*
/// body as the answer envelope re-keyed the merged list — breaking OpenAI SDK
/// clients on a route the README advertises as OpenAI-compatible. The answer
/// envelope is fixed by the route, so it stays `data`/`id`.
#[tokio::test]
async fn v1_models_answers_in_openai_envelope_when_system_one_is_first() {
    let (url_sysone, mock_sysone) = spawn_mock_backend(SYSTEMONE_V1_MODELS, None).await;
    let (url_openai, mock_openai) = spawn_mock_backend(QWEN_V1_MODELS, None).await;
    let state = new_test_state(vec![url_sysone, url_openai]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = ApiSet::SYSTEMONE;
        backends[1].is_online = true;
        backends[1].api_type = BackendApiType::OpenAi;
    }

    let v = response_json(
        aggregate_model_list(&state, "/v1/models")
            .await
            .expect("both backends answer"),
    )
    .await;

    let ids: Vec<&str> = v["data"]
        .as_array()
        .expect("data array — the first answerer must not re-key it")
        .iter()
        .map(|m| m["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, vec!["shared", "clm-latest", "qwen3.8-27b"]);
    // One envelope, never both: the array the System One body reported its
    // listing under is dropped once it has been read into `data`.
    assert!(v.get("models").is_none());
    // The foreign entry keeps its own metadata through the re-key.
    assert_eq!(v["data"][1]["description"], "decision model");
    assert!(v["data"][1].get("name").is_none());

    mock_sysone.abort();
    mock_openai.abort();
}

#[tokio::test]
async fn model_listing_skips_incompatible_and_offline_backends() {
    let (url_a, mock_a) = spawn_mock_backend(QWEN_V1_MODELS, None).await;
    let (url_b, mock_b) =
        spawn_mock_backend(r#"{"object":"list","data":[{"id":"never-listed"}]}"#, None).await;
    let state = new_test_state(vec![url_a, url_b]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = BackendApiType::OpenAi;
        // Speaks a different dialect: must not be asked for /v1/models.
        backends[1].is_online = true;
        backends[1].api_type = BackendApiType::Ollama;
    }

    let v = response_json(
        aggregate_model_list(&state, "/v1/models")
            .await
            .expect("the OpenAI backend answers"),
    )
    .await;
    let ids: Vec<&str> = v["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|m| m["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, vec!["qwen3.8-27b"]);

    // With no compatible backend online there is nothing to merge, and the
    // caller falls back to the normal queued proxy path.
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = false;
    }
    assert!(aggregate_model_list(&state, "/v1/models").await.is_none());

    mock_a.abort();
    mock_b.abort();
}

/// Mark `b` as an online System One backend that serves `models` and cannot
/// list them itself (what `kind: systemone` + a Laya server produce).
fn systemone_backend_state(b: &mut BackendStatus, models: &[&str]) {
    b.is_online = true;
    b.api_type = ApiSet::SYSTEMONE;
    b.available_models = Arc::new(set(models));
}

/// Laya answers `GET /v1/models` with its own 404, so before this fallback
/// the listing route had nothing to merge, returned `None`, and the request
/// was proxied — handing the client Laya's 404. A model nobody can list is a
/// model nobody sends, however well it routes, so the names the proxy already
/// knows (`available_models`: declared in `appconf.yaml`, kept by the probe)
/// are answered instead, in the envelope of the route being asked.
#[tokio::test]
async fn model_listing_falls_back_to_backend_state_when_nothing_answers() {
    let (url, mock) = spawn_mock_backend_without_listing().await;
    let state = new_test_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        systemone_backend_state(&mut backends[0], &["multilingual"]);
    }

    let res = aggregate_model_list(&state, "/v1/models")
        .await
        .expect("a known name is enough to answer");
    assert_eq!(res.status(), StatusCode::OK);
    let v = response_json(res).await;
    assert_eq!(v["data"], serde_json::json!([{"id": "multilingual"}]));
    // The route's envelope, not the other one — synthesising does not
    // re-key `/v1/models` into the System One shape.
    assert!(v.get("models").is_none());

    let res = aggregate_model_list(&state, "/api/tags")
        .await
        .expect("the same names answer /api/tags");
    assert_eq!(res.status(), StatusCode::OK);
    let v = response_json(res).await;
    assert_eq!(v["models"], serde_json::json!([{"name": "multilingual"}]));
    assert!(v.get("data").is_none());

    mock.abort();
}

/// The mixed deployment: Laya (no listing endpoint, configured first) next
/// to a CLM that answers its own. Both must be visible, and CLM's rich entry
/// must survive a same-named synthesised one — synthesised entries are
/// appended after the live ones precisely so they can never shadow metadata
/// (`description`, `release_date`, `size`, `digest`) that only the backend
/// itself can report.
#[tokio::test]
async fn model_listing_keeps_live_entries_over_synthesised_ones() {
    let (url_laya, mock_laya) = spawn_mock_backend_without_listing().await;
    let (url_clm, mock_clm) = spawn_mock_backend(SYSTEMONE_V1_MODELS, None).await;
    let state = new_test_state(vec![url_laya, url_clm]);
    {
        let mut backends = state.backends.lock_or_recover();
        // `clm-latest` is a name Laya knows about too (shared deployment):
        // CLM's entry for it must win even though Laya is listed first.
        systemone_backend_state(&mut backends[0], &["clm-latest", "multilingual"]);
        systemone_backend_state(&mut backends[1], &["shared", "clm-latest"]);
    }

    let v = response_json(
        aggregate_model_list(&state, "/v1/models")
            .await
            .expect("the answering backend plus the silent one's names merge"),
    )
    .await;
    let ids: Vec<&str> = v["data"]
        .as_array()
        .expect("data array")
        .iter()
        .map(|m| m["id"].as_str().expect("id"))
        .collect();
    assert_eq!(ids, vec!["shared", "clm-latest", "multilingual"]);
    // No duplicates, and the live entry kept its own metadata.
    assert_eq!(ids.len(), ids.iter().collect::<HashSet<_>>().len());
    assert_eq!(v["data"][1]["description"], "decision model");
    // The synthesised entry carries nothing but the route's name field.
    assert_eq!(v["data"][2], serde_json::json!({"id": "multilingual"}));

    mock_laya.abort();
    mock_clm.abort();
}

/// Every backend failed the listing route: the answer is a synthesised 200,
/// not `None` (which would let the request fall through to a backend's 404).
#[tokio::test]
async fn model_listing_synthesises_200_instead_of_falling_through() {
    let (url_a, mock_a) = spawn_mock_backend_without_listing().await;
    let (url_b, mock_b) = spawn_mock_backend_without_listing().await;
    let state = new_test_state(vec![url_a, url_b]);
    {
        let mut backends = state.backends.lock_or_recover();
        systemone_backend_state(&mut backends[0], &["multilingual"]);
        systemone_backend_state(&mut backends[1], &["clm-latest"]);
    }

    for (endpoint, key, field) in [
        ("/v1/models", "data", "id"),
        ("/api/tags", "models", "name"),
    ] {
        let res = aggregate_model_list(&state, endpoint)
            .await
            .expect("names are enough: no fall-through to a backend 404");
        assert_eq!(res.status(), StatusCode::OK, "{endpoint} must answer 200");
        let v = response_json(res).await;
        let names: Vec<&str> = v[key]
            .as_array()
            .unwrap_or_else(|| panic!("{endpoint} answers in its own {key} envelope"))
            .iter()
            .map(|m| m[field].as_str().expect(field))
            .collect();
        assert_eq!(names, vec!["multilingual", "clm-latest"]);
    }

    mock_a.abort();
    mock_b.abort();
}

/// The other side of the fallback, and the reason it is limited to the
/// System One family: a backend of another family that cannot serve this
/// route still contributes nothing, so an existing Ollama / LM Studio /
/// OpenAI deployment keeps taking the live-body path (or the normal proxy
/// fall-through) with byte-identical output.
#[tokio::test]
async fn model_listing_invents_nothing_for_an_incompatible_family() {
    let (url, mock) = spawn_mock_backend_without_listing().await;
    let state = new_test_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = BackendApiType::Ollama;
        backends[0].available_models = Arc::new(set(&["llama3"]));
    }

    // `/v1/models` is not an Ollama route: nothing is asked, nothing is
    // invented, and the caller falls back to the normal queued proxy path.
    assert!(aggregate_model_list(&state, "/v1/models").await.is_none());

    mock.abort();
}

#[tokio::test]
async fn metadata_request_is_served_by_a_busy_backend() {
    let (url, mock) = spawn_mock_backend(QWEN_V1_MODELS, None).await;
    let state = new_test_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = BackendApiType::OpenAi;
        backends[0].available_models = Arc::new(set(&["qwen3.8-27b"]));
        // A generation holds the only slot (max_concurrent_per_backend = 1)
        // and a model load is running on top of it.
        backends[0].active_requests = 1;
    }
    state.control_ops.lock_or_recover().insert(
        0,
        crate::control::ControlOp {
            backend_idx: 0,
            action: crate::control::ControlAction::Load,
            requested: "qwen3.8-27b".into(),
            canonical: "qwen3.8-27b".into(),
            identifier: None,
            started: std::time::Instant::now(),
        },
    );

    // Queued first: a chat request that cannot run until the slot frees.
    let _chat_rx = enqueue_qwen_request(&state);
    // Queued behind it, same user: a metadata read.
    let (tx, mut rx) = mpsc::channel(32);
    state
        .queues
        .lock_or_recover()
        .entry("tester".to_string())
        .or_default()
        .push_back(Task {
            method: Method::GET,
            user: "127.0.0.1:41000".to_string(),
            path: "/v1/models".into(),
            headers: HeaderMap::new(),
            body: Bytes::new(),
            responder: tx,
            requested_model: None,
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });

    let worker = tokio::spawn(run_worker(state.clone()));

    // The metadata read is answered even though the backend is at capacity
    // AND control-busy — it never waits on the generation ahead of it.
    let part = tokio::time::timeout(std::time::Duration::from_secs(10), rx.recv())
        .await
        .expect("metadata request was not served within 10s");
    match part {
        Some(ResponsePart::Status(status, _)) => assert_eq!(status, StatusCode::OK),
        other => panic!("expected a status part, got {:?}", other.is_some()),
    }

    {
        let backends = state.backends.lock_or_recover();
        // It never took the inference slot: still just the generation.
        assert_eq!(backends[0].active_requests, 1);
        // And it did not evict the chat request, which is still waiting.
        assert_eq!(state.queues.lock_or_recover()["tester"].len(), 1);
    }

    worker.abort();
    mock.abort();
}

#[tokio::test]
async fn abandoned_requests_are_not_counted_as_throughput() {
    let (url, mock) = spawn_mock_backend(QWEN_V1_MODELS, None).await;
    let state = new_test_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = true;
        backends[0].api_type = BackendApiType::OpenAi;
        backends[0].available_models = Arc::new(set(&["qwen3.8-27b"]));
    }

    // The client hangs up before the request is dispatched.
    drop(enqueue_qwen_request(&state));
    let worker = tokio::spawn(run_worker(state.clone()));

    let dropped = tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            if state
                .dropped_counts
                .lock_or_recover()
                .get("tester")
                .copied()
                .unwrap_or(0)
                > 0
            {
                return;
            }
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(dropped.is_ok(), "the abandoned request was never resolved");

    {
        let backends = state.backends.lock_or_recover();
        // It reached a backend, but no response was delivered — it is not
        // throughput. `processed_count` used to be bumped on every exit
        // path, including this one.
        assert_eq!(backends[0].processed_count, 0);
        assert_eq!(backends[0].active_requests, 0);
        // With nothing in flight the backend has no current model; it used
        // to keep displaying the last one it ever touched.
        assert!(backends[0].current_model.is_none());
    }
    // Leaving the queue returns the body's share of the memory budget.
    assert_eq!(
        state
            .queued_bytes
            .load(std::sync::atomic::Ordering::Relaxed),
        0
    );

    worker.abort();
    mock.abort();
}

/// A backend that answers health probes (GET) with a one-model listing but
/// never answers `POST /api/chat` — like Ollama on a `stream:false`
/// request, which sends nothing until generation ends. Reports how long the
/// chat connection stayed open before the proxy closed it.
async fn spawn_silent_generation_backend() -> (
    String,
    tokio::sync::mpsc::UnboundedReceiver<&'static str>,
    tokio::task::AbortHandle,
) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let handle = tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let tx = tx.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 8192];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                if buf[..n].starts_with(b"GET") {
                    let body = r#"{"models":[{"name":"llama3"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    return;
                }
                let _ = tx.send("generation started");
                // "Generate" for up to 10 s, watching for the proxy hanging up.
                let outcome = tokio::time::timeout(std::time::Duration::from_secs(10), async {
                    loop {
                        match sock.read(&mut buf).await {
                            Ok(0) | Err(_) => return,
                            Ok(_) => continue,
                        }
                    }
                })
                .await;
                let _ = tx.send(if outcome.is_ok() {
                    "cancelled"
                } else {
                    "ran to completion"
                });
            });
        }
    });
    (url, rx, handle.abort_handle())
}

/// A client that hangs up while a non-streaming generation is running must
/// close the upstream connection (so Ollama cancels the generation) and free
/// the backend slot — not hold both until the backend finishes.
#[tokio::test]
async fn client_disconnect_cancels_non_streaming_upstream() {
    let (url, mut events, mock) = spawn_silent_generation_backend().await;
    let state = new_test_state(vec![url]);
    arm_ollama_backend(&state, None);
    let rx = enqueue_llama_chat(&state, HeaderMap::new());
    let worker = tokio::spawn(run_worker(state.clone()));

    let started = tokio::time::timeout(std::time::Duration::from_secs(5), events.recv()).await;
    assert_eq!(started.ok().flatten(), Some("generation started"));
    assert_eq!(state.backends.lock_or_recover()[0].active_requests, 1);

    drop(rx); // the client gives up (e.g. its own 120 s timeout)

    let outcome = tokio::time::timeout(std::time::Duration::from_secs(3), events.recv()).await;
    assert_eq!(
        outcome.ok().flatten(),
        Some("cancelled"),
        "upstream connection was not closed after the client left"
    );
    let freed = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        while state.backends.lock_or_recover()[0].active_requests != 0 {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await;
    assert!(
        freed.is_ok(),
        "backend slot not released after cancellation"
    );
    assert_eq!(
        state
            .dropped_counts
            .lock_or_recover()
            .get("tester")
            .copied(),
        Some(1)
    );

    worker.abort();
    mock.abort();
}

#[tokio::test]
async fn health_round_probes_backends_concurrently() {
    // Three black-holed backends: every endpoint burns the full probe
    // budget, so a sequential round would take three times as long.
    let mut urls = Vec::new();
    let mut aborts = Vec::new();
    for _ in 0..3 {
        let (url, abort) = spawn_black_holed_backend().await;
        urls.push(url);
        aborts.push(abort);
    }
    let state = new_test_state(urls);
    let client = reqwest::Client::builder()
        .build()
        .expect("build probe client");
    let probe_timeout = std::time::Duration::from_millis(200);

    let started = std::time::Instant::now();
    health_check_round(&state, &client, true, probe_timeout).await;
    let elapsed = started.elapsed();
    for a in aborts {
        a.abort();
    }

    // One backend's own endpoint probes stay sequential (~4 x 200 ms);
    // three backends in sequence would be ~2.4 s.
    assert!(
        elapsed < std::time::Duration::from_millis(1800),
        "health round took {:?} — backends look sequential",
        elapsed
    );
    for b in state.backends.lock_or_recover().iter() {
        assert!(!b.is_online, "black-holed backend must be marked offline");
    }
}

// -- Backend-pinning tests -------------------------------------------------
//
// A non-empty `backends:` list in the model config pins routing: requests
// for that model may only go to the listed backends (strict — no fallback
// to other online backends, 503 after stuck_timeout when none can serve).

/// OpenAI-style mock model list for a single bare model id "m".
const M_V1_MODELS: &str = r#"{"data":[{"id":"m"}]}"#;

/// Marks `b` as an online OpenAI backend listing the given models (no
/// loaded-state reporting) — exactly the state the matching mock's probe
/// answers produce.
fn openai_backend_state(b: &mut BackendStatus, available: &[&str]) {
    b.is_online = true;
    b.api_type = BackendApiType::OpenAi;
    b.available_models = Arc::new(set(available));
    b.loaded_models = Arc::default();
    b.loaded_state_known = false;
}

/// Enqueue one `POST /v1/chat/completions` request for `model` under user
/// "tester" (same shape as enqueue_qwen_request). Returns the receiver —
/// keep it alive for the test's duration.
fn enqueue_chat_request(state: &Arc<AppState>, model: &str) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    state
        .queues
        .lock()
        .unwrap()
        .entry("tester".to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/v1/chat/completions".into(),
            headers: HeaderMap::new(),
            body: Bytes::from(format!(r#"{{"model":"{}","messages":[]}}"#, model)),
            responder: tx,
            requested_model: Some(model.to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// Append a model entry to the test state's model config (the pin under
/// test). `backends` empty = the entry does NOT pin.
fn pin_model(state: &Arc<AppState>, name: &str, identifier: Option<&str>, backends: Vec<String>) {
    state
        .model_config
        .lock()
        .unwrap()
        .push(crate::config::ModelConfig {
            name: name.to_string(),
            identifier: identifier.map(|s| s.to_string()),
            max_ctx: None,
            keep_alive: None,
            max_concurrent_requests: 1,
            backends,
        });
}

/// Two-backend test AppState with a per-backend cap high enough that a
/// pre-busy backend (active_requests = 1) still has capacity for the
/// enqueued request (same shape as new_test_state).
fn new_test_state_cap(urls: Vec<String>, cap: u32) -> Arc<AppState> {
    let backends = urls.into_iter().map(|u| (u, None)).collect();
    Arc::new(AppState::new(
        backends,
        5,     // request timeout
        86400, // load keep alive
        1,     // stuck_timeout: fail fast after 1s
        cap,   // max concurrent per backend
        "appconf.yaml".into(),
        Vec::new(),
        crate::reqlog::RequestLogger::disabled(),
        65_536,
        512 * 1024 * 1024,
    ))
}

/// Wait until the single enqueued request has been COMPLETED by one of the
/// backends (processed_count == 1) and return which one. Unlike
/// wait_for_picked_backend this ignores pre-set active_requests counts.
async fn wait_for_served_by(state: &Arc<AppState>) -> Option<usize> {
    tokio::time::timeout(std::time::Duration::from_secs(10), async {
        loop {
            let done = state
                .backends
                .lock()
                .unwrap()
                .iter()
                .map(|b| b.processed_count)
                .collect::<Vec<_>>();
            if let Some(pos) = done.iter().position(|&c| c == 1) {
                return pos;
            }
            tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        }
    })
    .await
    .ok()
}

/// Pinning restricts eligibility: a model pinned to backend A must be
/// served by A even when the unpinned min-active-requests selection would
/// pick the freer backend B.
#[tokio::test]
async fn pin_restricts_eligibility() {
    let mock0 = spawn_mock_backend(M_V1_MODELS, None).await; // A: pinned
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await; // B: freer

    let state = new_test_state_cap(vec![mock0.0.clone(), mock1.0.clone()], 2);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &["m"]);
        openai_backend_state(&mut backends[1], &["m"]);
        // B has fewer active requests: unpinned selection would pick B.
        backends[0].active_requests = 1;
    }
    pin_model(&state, "m", None, vec![mock0.0.clone()]);

    let _rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    // The pin forces backend A despite B being freer.
    let served = wait_for_served_by(&state)
        .await
        .expect("no backend served the request within 10s");
    assert_eq!(served, 0);
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[0].processed_count, 1);
        assert_eq!(backends[1].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// A pin matches by identifier as well as name: entry name "x/y" with
/// identifier "m" pins requests for model "m" to backend A only.
#[tokio::test]
async fn pin_matches_by_identifier() {
    let mock0 = spawn_mock_backend(M_V1_MODELS, None).await; // A: pinned
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await;

    let state = new_test_state(vec![mock0.0.clone(), mock1.0.clone()]);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &["m"]);
        openai_backend_state(&mut backends[1], &["m"]);
    }
    pin_model(&state, "x/y", Some("m"), vec![mock0.0.clone()]);

    let _rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    // Unpinned round-robin (last_backend_idx = 0) would pick backend 1;
    // the identifier pin forces backend A.
    let picked = wait_for_picked_backend(&state)
        .await
        .expect("no backend picked up the request within 10s");
    assert_eq!(picked, 0);
    wait_for_completion(&state, picked).await;
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[0].processed_count, 1);
        assert_eq!(backends[1].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// A pin URL matches by substring (case-insensitive), consistent with
/// `control::config_targets` load targeting: a scheme-less `backends:`
/// entry (as in appconf.yaml.example) routes as well as loads. The pin is
/// derived from backend A's actual URL with the `http://` prefix
/// stripped, so only A's full URL contains it.
#[tokio::test]
async fn pin_matches_by_substring_url() {
    let mock0 = spawn_mock_backend(M_V1_MODELS, None).await; // A: pinned
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await;

    let state = new_test_state(vec![mock0.0.clone(), mock1.0.clone()]);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &["m"]);
        openai_backend_state(&mut backends[1], &["m"]);
    }
    // Substring pin: A's URL without the scheme (B is a different port).
    let pin_url = mock0.0.trim_start_matches("http://").to_string();
    assert!(
        !pin_url.is_empty() && pin_url != mock0.0 && !mock1.0.contains(&pin_url),
        "pin must be a proper substring of A's URL only: pin={} a={} b={}",
        pin_url,
        mock0.0,
        mock1.0
    );
    pin_model(&state, "m", None, vec![pin_url]);

    let _rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    let served = wait_for_served_by(&state)
        .await
        .expect("no backend served the request within 10s");
    assert_eq!(served, 0);
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[0].processed_count, 1);
        assert_eq!(backends[1].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// A model absent from the config is unpinned: both backends stay
/// eligible and selection follows the existing min-active-requests rule
/// (the freer backend B wins).
#[tokio::test]
async fn unpinned_model_unchanged() {
    let mock0 = spawn_mock_backend(M_V1_MODELS, None).await;
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await;

    let state = new_test_state_cap(vec![mock0.0.clone(), mock1.0.clone()], 2);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &["m"]);
        openai_backend_state(&mut backends[1], &["m"]);
        // Backend A is busier: min-active selection must pick B.
        backends[0].active_requests = 1;
    }
    // No config entry for "m" at all (state was built with an empty list).

    let _rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    let served = wait_for_served_by(&state)
        .await
        .expect("no backend served the request within 10s");
    assert_eq!(served, 1);
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[1].processed_count, 1);
        assert_eq!(backends[0].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// A config entry with an empty `backends:` list is NOT a pin: the model
/// stays eligible on every backend (min-active selection picks the freer
/// backend B; a spurious pin to nothing would 503 instead).
#[tokio::test]
async fn empty_backends_not_a_pin() {
    let mock0 = spawn_mock_backend(M_V1_MODELS, None).await;
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await;

    let state = new_test_state_cap(vec![mock0.0.clone(), mock1.0.clone()], 2);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &["m"]);
        openai_backend_state(&mut backends[1], &["m"]);
        backends[0].active_requests = 1; // B is freer
    }
    pin_model(&state, "m", None, Vec::new()); // empty list → no pin

    let _rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    let served = wait_for_served_by(&state)
        .await
        .expect("no backend served the request within 10s");
    assert_eq!(served, 1);
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[1].processed_count, 1);
        assert_eq!(backends[0].processed_count, 0);
    }

    worker.abort();
    mock0.1.abort();
    mock1.1.abort();
}

/// Strict pinning: when the only pinned backend is offline, an online
/// unpinned backend that lists the model must NOT serve it — the request
/// fails with 503 and the pinned error message after the stuck timeout.
#[tokio::test]
async fn pin_all_pinned_offline_fails_503() {
    // A: a port that was just closed: the "offline" pinned backend never
    // answers a probe (its available list is empty, like after an
    // outage), so nothing about it is satisfiable.
    let offline_url = {
        let l = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind temp listener");
        let addr = l.local_addr().expect("temp addr");
        drop(l);
        format!("http://{}", addr)
    };
    // B: online and lists the model, but is not in the pin.
    let mock1 = spawn_mock_backend(M_V1_MODELS, None).await;

    let state = new_test_state(vec![offline_url.clone(), mock1.0.clone()]);
    {
        let mut backends = state.backends.lock().unwrap();
        openai_backend_state(&mut backends[0], &[]);
        backends[0].is_online = false; // pinned backend offline
        openai_backend_state(&mut backends[1], &["m"]);
    }
    pin_model(&state, "m", None, vec![offline_url.clone()]);

    let mut rx = enqueue_chat_request(&state, "m");
    let worker = tokio::spawn(run_worker(state.clone()));

    // stuck_timeout is 1s: the request must be dropped with 503 and the
    // pinned (user-diagnosable) error message.
    let part = tokio::time::timeout(std::time::Duration::from_secs(6), rx.recv())
        .await
        .expect("no response within 6s")
        .expect("responder closed");
    match part {
        ResponsePart::Status(status, _) => {
            assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE)
        }
        _ => panic!("expected Status(503), got another part"),
    }
    let chunk = tokio::time::timeout(std::time::Duration::from_secs(2), rx.recv())
        .await
        .expect("no body within 2s")
        .expect("responder closed");
    match &chunk {
        ResponsePart::Chunk(bytes) => {
            let body = String::from_utf8_lossy(bytes);
            assert!(
                body.contains(r#"no configured backend available for model 'm'"#),
                "unexpected 503 body: {}",
                body
            );
        }
        _ => panic!("expected Chunk with the error body, got another part"),
    }

    // The unpinned online backend must never have served the request.
    {
        let backends = state.backends.lock().unwrap();
        assert_eq!(backends[1].processed_count, 0);
        assert_eq!(backends[1].active_requests, 0);
    }

    worker.abort();
    mock1.1.abort();
}

fn headers(pairs: &[(&str, &str)]) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in pairs {
        h.insert(
            axum::http::HeaderName::from_bytes(k.as_bytes()).unwrap(),
            v.parse().unwrap(),
        );
    }
    h
}

#[test]
fn client_ip_ignores_forwarding_headers_unless_trusted() {
    let peer: IpAddr = "172.17.0.1".parse().unwrap();
    let h = headers(&[("x-forwarded-for", "203.0.113.9")]);
    assert_eq!(client_ip(&h, peer, false), peer);
    assert_eq!(
        client_ip(&h, peer, true),
        "203.0.113.9".parse::<IpAddr>().unwrap()
    );
}

#[test]
fn client_ip_prefers_leftmost_valid_forwarded_for_then_real_ip() {
    let peer: IpAddr = "172.17.0.1".parse().unwrap();
    let h = headers(&[("x-forwarded-for", "garbage, 198.51.100.7, 10.0.0.2")]);
    assert_eq!(
        client_ip(&h, peer, true),
        "198.51.100.7".parse::<IpAddr>().unwrap()
    );
    let h = headers(&[("x-forwarded-for", "nope"), ("x-real-ip", "2001:db8::1")]);
    assert_eq!(
        client_ip(&h, peer, true),
        "2001:db8::1".parse::<IpAddr>().unwrap()
    );
    assert_eq!(client_ip(&HeaderMap::new(), peer, true), peer);
}
