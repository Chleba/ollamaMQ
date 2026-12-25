use axum::{
    body::{Body, Bytes},
    extract::{ConnectInfo, State},
    http::{HeaderMap, Method, StatusCode},
    response::IntoResponse,
};
use futures_util::StreamExt;
use std::{
    net::{IpAddr, SocketAddr},
    sync::Arc,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tracing::warn;

use super::listing::{aggregate_model_list, model_list_shapes};
use super::state::{AppState, FairShare, LogEvent, MAX_QUEUED_PER_USER};
use super::task::{ResponsePart, Task, extract_requested_model};
use crate::lock::LockExt;

/// Who a request is attributed to. `X-User-ID` wins; Open WebUI (with
/// ENABLE_FORWARD_USER_INFO_HEADERS) sends its own user-name header instead.
/// Clients that identify nobody — scrapers, health pollers, plain scripts —
/// are told apart by their `User-Agent` product (e.g. `anonymous (Go-http-client)`)
/// so they don't all pile into one anonymous bucket. A request with no
/// `User-Agent` either stays plain `anonymous`.
fn client_label(headers: &HeaderMap) -> String {
    let named = ["X-User-ID", "X-OpenWebUI-User-Name"].iter().find_map(|h| {
        headers
            .get(*h)
            .and_then(|v| v.to_str().ok())
            .filter(|v| !v.is_empty())
    });
    if let Some(name) = named {
        return name.to_string();
    }
    let product = headers
        .get(axum::http::header::USER_AGENT)
        .and_then(|v| v.to_str().ok())
        .and_then(|ua| ua.split(['/', ' ']).next())
        .filter(|p| !p.is_empty());
    match product {
        Some(p) => format!("anonymous ({p})"),
        None => "anonymous".to_string(),
    }
}
/// The address a request is attributed to (IP blocking, the dashboard's
/// "Last IP"). The TCP peer, unless `trust` is set and a proxy supplied the
/// original client: the first valid address in `X-Forwarded-For` (the
/// leftmost entry is the original client), else `X-Real-IP`.
pub(super) fn client_ip(headers: &HeaderMap, peer: IpAddr, trust: bool) -> IpAddr {
    if !trust {
        return peer;
    }
    let forwarded = headers
        .get("X-Forwarded-For")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| {
            v.split(',')
                .find_map(|part| part.trim().parse::<IpAddr>().ok())
        });
    forwarded
        .or_else(|| {
            headers
                .get("X-Real-IP")
                .and_then(|v| v.to_str().ok())
                .and_then(|v| v.trim().parse::<IpAddr>().ok())
        })
        .unwrap_or(peer)
}
pub async fn proxy_handler(
    State(state): State<Arc<AppState>>,
    ConnectInfo(addr): ConnectInfo<SocketAddr>,
    method: Method,
    headers: HeaderMap,
    axum::extract::OriginalUri(uri): axum::extract::OriginalUri,
    body: Bytes,
) -> impl IntoResponse {
    let path = uri.path().to_string();
    let ip = client_ip(
        &headers,
        addr.ip(),
        state
            .trust_forwarded_for
            .load(std::sync::atomic::Ordering::Relaxed),
    );
    let user_id = client_label(&headers);

    if state.is_ip_blocked(&ip) {
        warn!("Blocked request from IP: {} for user: {}", ip, user_id);
        return (StatusCode::FORBIDDEN, "IP blocked").into_response();
    }

    if state.is_user_blocked(&user_id) {
        warn!("Blocked request from user: {} (IP: {})", user_id, ip);
        return (StatusCode::FORBIDDEN, "User blocked").into_response();
    }

    {
        let mut ips = state.user_ips.lock_or_recover();
        ips.insert(user_id.clone(), ip);
    }

    // Mark the user as seen (without charging them) so idle-user pruning has
    // an accurate last-seen even for requests that never get dispatched.
    {
        let now = std::time::Instant::now();
        state
            .fair_share
            .lock_or_recover()
            .entry(user_id.clone())
            .or_insert_with(|| FairShare::new(now))
            .touch(now);
    }

    // Model listings are answered from every backend at once instead of being
    // routed to one of them (see `aggregate_model_list`). If nothing can be
    // merged, fall through to the normal queued path.
    if method == Method::GET
        && model_list_shapes(&path).is_some()
        && let Some(response) = aggregate_model_list(&state, &path).await
    {
        let ts = crate::reqlog::now_unix_millis();
        for (dir, info) in [
            ("IN", format!("GET {} body=0B", path)),
            ("OUT", format!("GET {} -> 200 aggregated", path)),
        ] {
            state.reqlog.log(crate::reqlog::ReqRecord {
                ts,
                dir,
                user: addr.to_string(),
                model: None,
                backend: Some("<all backends>".to_string()),
                method: "GET".to_string(),
                path: path.clone(),
                status: (dir == "OUT").then_some(200),
                bytes: Some(0),
                content_type: None,
                content: None,
            });
            state.log_event(LogEvent {
                at: std::time::SystemTime::now(),
                dir,
                user: user_id.clone(),
                model: None,
                backend: Some("<all backends>".to_string()),
                info,
                content: None,
            });
        }
        return response;
    }

    let (tx, rx) = mpsc::channel(32);
    let mut task_headers = headers.clone();
    task_headers.remove(axum::http::header::HOST);

    let requested_model = extract_requested_model(&body);

    let task_method = method.as_str().to_string();
    // Request-log content is captured before `body` moves into the Task.
    let body_len = body.len() as u64;
    let content = Arc::new(crate::reqlog::truncate_utf8(&body, state.log_content_limit));
    let task = Task {
        path: path.clone(),
        method,
        user: addr.to_string(),
        headers: task_headers,
        responder: tx,
        body,
        requested_model: requested_model.clone(),
        stuck_warned: false,
        queued_at: std::time::Instant::now(),
        requeues: 0,
    };

    {
        let mut queues = state.queues.lock_or_recover();
        let queue = queues.entry(user_id.clone()).or_default();
        // A per-user ceiling: queued tasks hold their whole request body, so
        // an unbounded queue is an unbounded memory commitment.
        if queue.len() >= MAX_QUEUED_PER_USER {
            drop(queues);
            warn!(
                "User {} already has {} requests queued; refusing this one",
                user_id, MAX_QUEUED_PER_USER
            );
            *state
                .dropped_counts
                .lock_or_recover()
                .entry(user_id.clone())
                .or_insert(0) += 1;
            state.log_event(LogEvent {
                at: std::time::SystemTime::now(),
                dir: "OUT",
                user: user_id.clone(),
                model: requested_model.clone(),
                backend: None,
                info: format!("429 queue full ({} waiting)", MAX_QUEUED_PER_USER),
                content: None,
            });
            return (
                StatusCode::TOO_MANY_REQUESTS,
                axum::Json(serde_json::json!({
                    "error": "too many queued requests for this user"
                })),
            )
                .into_response();
        }
        // Bodies are held for as long as the request waits, so the request
        // count alone did not bound the memory: 100 queued requests at the
        // maximum body size is gigabytes. A request is always admitted when
        // the queues are empty, so an oversized body can never lock the proxy
        // out of making progress.
        let queued_now = state
            .queued_bytes
            .load(std::sync::atomic::Ordering::Relaxed);
        if queued_now > 0 && queued_now + body_len > state.max_queued_bytes {
            drop(queues);
            warn!(
                "queued bodies at {} B (limit {}); refusing a {} B request from {}",
                queued_now, state.max_queued_bytes, body_len, user_id
            );
            *state
                .dropped_counts
                .lock_or_recover()
                .entry(user_id.clone())
                .or_insert(0) += 1;
            state.log_event(LogEvent {
                at: std::time::SystemTime::now(),
                dir: "OUT",
                user: user_id.clone(),
                model: requested_model.clone(),
                backend: None,
                info: format!("503 queue memory full ({} B waiting)", queued_now),
                content: None,
            });
            return (
                StatusCode::SERVICE_UNAVAILABLE,
                axum::Json(serde_json::json!({
                    "error": "proxy queue is full; retry shortly"
                })),
            )
                .into_response();
        }
        queue.push_back(task);
        state
            .queued_bytes
            .fetch_add(body_len, std::sync::atomic::Ordering::Relaxed);
    }

    state.reqlog.log(crate::reqlog::ReqRecord {
        ts: crate::reqlog::now_unix_millis(),
        dir: "IN",
        user: addr.to_string(),
        model: requested_model.clone(),
        backend: None,
        method: task_method.clone(),
        path: path.clone(),
        status: None,
        bytes: Some(body_len),
        content_type: headers
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string),
        content: Some(content.clone()),
    });

    state.log_event(crate::dispatcher::LogEvent {
        at: std::time::SystemTime::now(),
        dir: "IN",
        user: user_id.clone(),
        model: requested_model.clone(),
        backend: None,
        info: format!("{} {} body={}B", task_method, path, body_len),
        content: Some(content),
    });

    state.notify.notify_one();

    let mut rx = rx;
    match rx.recv().await {
        Some(ResponsePart::Status(status, headers)) => {
            let stream = ReceiverStream::new(rx).map(|part| match part {
                ResponsePart::Chunk(chunk) => Ok(chunk),
                ResponsePart::Error(e) => Err(e),
                _ => Ok(Bytes::new()),
            });

            let mut res = Body::from_stream(stream).into_response();
            *res.status_mut() = status;
            *res.headers_mut() = headers;
            res
        }
        Some(ResponsePart::Error(e)) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            format!("Backend error: {}", e),
        )
            .into_response(),
        _ => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Worker failed to respond",
        )
            .into_response(),
    }
}
