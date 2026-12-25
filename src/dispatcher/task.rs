use axum::{
    body::Bytes,
    http::{HeaderMap, Method, StatusCode},
};
use serde::Deserialize;
use tokio::sync::mpsc;

/// Minimal view of a request body used to pull out the requested model.
/// Deserializing into this instead of `serde_json::Value` lets serde skip
/// every other field (`IgnoredAny`) rather than allocating the whole tree —
/// request bodies routinely carry hundreds of KB of chat history.
#[derive(Deserialize)]
struct ModelField {
    #[serde(default)]
    model: Option<String>,
}
/// Pull the requested model name out of a request body.
///
/// Only JSON *objects* are considered: serde deserializes a top-level array
/// into `ModelField` positionally (`["llama3"]` would yield `llama3`), so the
/// leading byte is checked first. That also means non-JSON bodies — an
/// `/api/blobs` layer upload, say — are rejected without entering the parser.
pub(super) fn extract_requested_model(body: &[u8]) -> Option<String> {
    if body
        .iter()
        .find(|b| !b.is_ascii_whitespace())
        .is_none_or(|b| *b != b'{')
    {
        return None;
    }
    serde_json::from_slice::<ModelField>(body)
        .ok()
        .and_then(|m| m.model)
}
pub enum ResponsePart {
    Status(StatusCode, HeaderMap),
    Chunk(Bytes),
    Error(reqwest::Error),
}
pub struct Task {
    pub method: Method,
    pub path: String,
    /// Client identity (ConnectInfo addr string) so OUT request-log records
    /// carry the same user as their IN record.
    pub user: String,
    pub headers: HeaderMap,
    pub body: Bytes,
    pub responder: mpsc::Sender<ResponsePart>,
    pub requested_model: Option<String>,
    /// Set once a "no backend available" warning has been logged for this
    /// task, so stuck requests are visible without spamming the log.
    pub stuck_warned: bool,
    /// When the request was queued; used to fail fast (503) when no backend
    /// can ever serve it instead of letting the client hang forever.
    pub queued_at: std::time::Instant,
    /// How many times this request went back to the queue after its backend
    /// failed (connection error or 5xx). Bounded by [`MAX_REQUEUES`].
    pub requeues: u8,
}
