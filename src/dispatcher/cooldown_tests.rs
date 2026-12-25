//! Tests for the backend cooldown and the requeue of a request whose
//! backend failed. They start real local HTTP backends, so they live apart
//! from the `tests` module.
use super::health::health_check_round;
use super::*;
use crate::lock::LockExt;
use axum::{
    body::Bytes,
    http::{HeaderMap, Method, StatusCode},
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::time::Duration;
use tokio::sync::mpsc;

type Script = Arc<dyn Fn(usize) -> (u16, u64) + Send + Sync>;

fn cooldown_state(urls: Vec<String>) -> Arc<AppState> {
    Arc::new(AppState::new(
        urls.into_iter().map(|u| (u, None)).collect(),
        5,     // request timeout
        86400, // load keep alive
        30,    // stuck_timeout
        1,     // max concurrent per backend
        "appconf.yaml".into(),
        Vec::new(),
        crate::reqlog::RequestLogger::disabled(),
        65_536,
        512 * 1024 * 1024,
    ))
}

/// Mark every backend as an online Ollama that lists `llama3`.
fn arm_all(state: &Arc<AppState>) {
    for b in state.backends.lock_or_recover().iter_mut() {
        b.is_online = true;
        b.api_type = BackendApiType::Ollama;
        b.available_models = Arc::new(["llama3".to_string()].into_iter().collect());
    }
}

fn enqueue(state: &Arc<AppState>, user: &str) -> mpsc::Receiver<ResponsePart> {
    let (tx, rx) = mpsc::channel(32);
    let body = Bytes::from(r#"{"model":"llama3","messages":[]}"#);
    state.queued_bytes.fetch_add(body.len() as u64, SeqCst);
    state
        .queues
        .lock_or_recover()
        .entry(user.to_string())
        .or_default()
        .push_back(Task {
            method: Method::POST,
            user: "127.0.0.1:41000".to_string(),
            path: "/api/chat".into(),
            headers: HeaderMap::new(),
            body,
            responder: tx,
            requested_model: Some("llama3".to_string()),
            stuck_warned: false,
            queued_at: std::time::Instant::now(),
            requeues: 0,
        });
    rx
}

/// First part the client receives: `Some(status)`, or `None` when the
/// proxy reported a transport error instead of a status.
async fn first_status(rx: &mut mpsc::Receiver<ResponsePart>) -> Option<u16> {
    let part = tokio::time::timeout(Duration::from_secs(15), rx.recv())
        .await
        .expect("no response within 15 s")
        .expect("responder closed");
    match part {
        ResponsePart::Status(s, _) => Some(s.as_u16()),
        ResponsePart::Error(_) => None,
        ResponsePart::Chunk(_) => panic!("chunk before status"),
    }
}

/// Ollama-like mock: lists `llama3` on `/api/tags`; every inference POST
/// is counted, recorded, and answered with `script(call_index)` =
/// (status, delay ms). 5xx answers carry a dead-runner error body.
async fn spawn_scripted_backend(
    script: Script,
) -> (String, Arc<AtomicUsize>, Arc<std::sync::Mutex<Vec<Bytes>>>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let bodies: Arc<std::sync::Mutex<Vec<Bytes>>> = Arc::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind scripted backend");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let (c, b) = (calls.clone(), bodies.clone());
    tokio::spawn(async move {
        let app = axum::Router::new().route(
            "/{*path}",
            axum::routing::any(
                move |method: Method, uri: axum::extract::OriginalUri, body: Bytes| {
                    let (c, b, script) = (c.clone(), b.clone(), script.clone());
                    async move {
                        let path = uri.0.path().to_string();
                        if method == Method::GET && path == "/api/tags" {
                            return (
                                StatusCode::OK,
                                axum::Json(serde_json::json!({"models": [{"name": "llama3"}]})),
                            );
                        }
                        if method != Method::POST {
                            return (StatusCode::NOT_FOUND, axum::Json(serde_json::json!({})));
                        }
                        let n = c.fetch_add(1, SeqCst);
                        b.lock_or_recover().push(body);
                        let (status, delay) = script(n);
                        tokio::time::sleep(Duration::from_millis(delay)).await;
                        let status = StatusCode::from_u16(status).expect("status");
                        if status.is_server_error() {
                            (
                                status,
                                axum::Json(serde_json::json!(
                                    {"error": "llama runner process has terminated"}
                                )),
                            )
                        } else {
                            (
                                status,
                                axum::Json(serde_json::json!(
                                    {"message": {"role": "assistant", "content": "ok"}, "done": true}
                                )),
                            )
                        }
                    }
                },
            ),
        );
        let _ = axum::serve(listener, app).await;
    });
    (url, calls, bodies)
}

/// Mock that lists `llama3` but closes every inference connection without
/// answering (a host that died between two health probes).
async fn spawn_dropping_backend() -> (String, Arc<AtomicUsize>) {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    let posts = Arc::new(AtomicUsize::new(0));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind dropping backend");
    let url = format!("http://{}", listener.local_addr().expect("addr"));
    let p = posts.clone();
    tokio::spawn(async move {
        while let Ok((mut sock, _)) = listener.accept().await {
            let p = p.clone();
            tokio::spawn(async move {
                let mut buf = vec![0u8; 16384];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let head = String::from_utf8_lossy(&buf[..n]).to_string();
                if head.starts_with("GET /api/tags") {
                    let body = r#"{"models":[{"name":"llama3"}]}"#;
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                } else if head.starts_with("POST") {
                    p.fetch_add(1, SeqCst);
                    // Drop the socket without an answer.
                } else {
                    let _ = sock
                        .write_all(b"HTTP/1.1 404 Not Found\r\ncontent-length: 0\r\nconnection: close\r\n\r\n")
                        .await;
                }
            });
        }
    });
    (url, posts)
}

fn always(status: u16, delay_ms: u64) -> Script {
    Arc::new(move |_| (status, delay_ms))
}

/// S5c of the field test: a host that answers 500 at once used to receive
/// every waiting request while the healthy host was busy.
#[tokio::test]
async fn fast_500_backend_does_not_swallow_the_queue() {
    let (bad, bad_calls, _) = spawn_scripted_backend(always(500, 0)).await;
    let (good, _, _) = spawn_scripted_backend(always(200, 150)).await;
    let state = cooldown_state(vec![bad, good]);
    arm_all(&state);
    let mut rxs: Vec<_> = (0..4).map(|_| enqueue(&state, "priming")).collect();
    let worker = tokio::spawn(run_worker(state.clone()));
    for rx in rxs.iter_mut() {
        assert_eq!(first_status(rx).await, Some(200));
    }
    worker.abort();
    assert!(
        bad_calls.load(SeqCst) <= 1,
        "the failing host kept getting calls"
    );
}

/// S5 of the field test: a host that drops connections (died after the
/// last probe) used to turn the whole queue into errors.
#[tokio::test]
async fn dropping_backend_does_not_swallow_the_queue() {
    let (bad, bad_posts) = spawn_dropping_backend().await;
    let (good, _, _) = spawn_scripted_backend(always(200, 150)).await;
    let state = cooldown_state(vec![bad, good]);
    arm_all(&state);
    let mut rxs: Vec<_> = (0..4).map(|_| enqueue(&state, "priming")).collect();
    let worker = tokio::spawn(run_worker(state.clone()));
    for rx in rxs.iter_mut() {
        assert_eq!(first_status(rx).await, Some(200));
    }
    worker.abort();
    assert!(
        bad_posts.load(SeqCst) <= 1,
        "the dead host kept getting calls"
    );
}

/// A request is tried at most 1 + MAX_REQUEUES (= 3) times; the third
/// failure reaches the client.
#[tokio::test]
async fn request_gets_the_error_after_two_requeues() {
    let (bad, bad_calls, _) = spawn_scripted_backend(always(500, 0)).await;
    let state = cooldown_state(vec![bad]);
    arm_all(&state);
    state.backend_cooldown_ms.store(50, SeqCst);
    let mut rx = enqueue(&state, "priming");
    let worker = tokio::spawn(run_worker(state.clone()));
    assert_eq!(first_status(&mut rx).await, Some(500));
    worker.abort();
    assert_eq!(bad_calls.load(SeqCst), 3);
}

/// After the cooldown the host is tried again; a success clears its
/// failure streak.
#[tokio::test]
async fn backend_serves_again_after_its_cooldown() {
    let script: Script = Arc::new(|n| if n == 0 { (500, 0) } else { (200, 0) });
    let (url, calls, _) = spawn_scripted_backend(script).await;
    let state = cooldown_state(vec![url]);
    arm_all(&state);
    state.backend_cooldown_ms.store(50, SeqCst);
    let mut rx = enqueue(&state, "priming");
    let worker = tokio::spawn(run_worker(state.clone()));
    assert_eq!(first_status(&mut rx).await, Some(200));
    worker.abort();
    assert_eq!(calls.load(SeqCst), 2);
    let b = &state.backends.lock_or_recover()[0];
    assert_eq!(b.fail_streak, 0);
    assert!(b.down_until.is_none());
}

/// A host that comes back online (restarted) starts without cooldown.
#[tokio::test]
async fn health_round_clears_cooldown_of_a_restarted_backend() {
    let (url, _, _) = spawn_scripted_backend(always(200, 0)).await;
    let state = cooldown_state(vec![url]);
    {
        let mut backends = state.backends.lock_or_recover();
        backends[0].is_online = false;
        backends[0].down_until = Some(std::time::Instant::now() + Duration::from_secs(60));
        backends[0].fail_streak = 3;
    }
    let client = state.client.clone();
    health_check_round(&state, &client, true, Duration::from_secs(2)).await;
    let b = &state.backends.lock_or_recover()[0];
    assert!(b.is_online);
    assert!(b.down_until.is_none());
    assert_eq!(b.fail_streak, 0);
}
