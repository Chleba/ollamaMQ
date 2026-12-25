mod api;
mod families;
mod health;
mod listing;
mod models;
mod proxy;
mod state;
mod task;
mod worker;

#[cfg(test)]
mod cooldown_tests;
#[cfg(test)]
mod tests;

// Re-exports preserve the pre-split public paths of `crate::dispatcher`;
// some are unused in-crate, hence the allow.
#[allow(unused_imports)]
pub use api::{ApiFamily, ApiSet, BackendApiType, families_for_route, is_metadata_path};
#[allow(unused_imports)]
pub use models::{build_model_limits, model_loaded_on, smart_model_match_one};
pub use proxy::proxy_handler;
#[allow(unused_imports)]
pub use state::{
    AppState, BLOB_BODY_LIMIT, BackendStatus, DEFAULT_BACKEND_COOLDOWN_MS, FairShare, LmModelInfo,
    LogEvent, MAX_REQUEUES,
};
#[allow(unused_imports)]
pub use task::{ResponsePart, Task};
pub use worker::run_worker;
