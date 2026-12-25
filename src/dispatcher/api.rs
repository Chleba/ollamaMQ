use axum::http::Method;

/// Which API flavours a backend speaks — and, on the route side of the
/// scheduler, which flavours a route is allowed to be served by.
///
/// This replaced the enum `BackendApiType { Unknown, Ollama, OpenAi, Both }`.
/// Three families need 2³ subsets, so an enum runs out of variants at the very
/// moment a third family (`SystemOne`, the decision-model servers) is added;
/// a bitset accepts whatever combination results from probing and needs no new
/// plumbing per family. `EMPTY` is the old `Unknown`: nothing detected (yet),
/// which keeps a backend eligible for every family until a probe or real
/// traffic classifies it.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct ApiSet(u8);
impl ApiSet {
    /// Nothing known about this backend (the old `BackendApiType::Unknown`).
    pub const EMPTY: ApiSet = ApiSet(0);
    /// Ollama's native `/api/*` API.
    pub const OLLAMA: ApiSet = ApiSet(1 << 0);
    /// OpenAI's `/v1/*` API as served by LM Studio, vLLM and friends.
    pub const OPENAI: ApiSet = ApiSet(1 << 1);
    /// "System One" decision-model servers (CLM, Laya, Kev): `POST
    /// /v1/systemone`, plus a `{"models":[{"name":…}]}` model list on all of
    /// them except Laya. No `/api/*` route at all.
    pub const SYSTEMONE: ApiSet = ApiSet(1 << 2);
    /// Ollama + OpenAI: what a backend serving both flavours is tagged with.
    pub const BOTH: ApiSet = ApiSet(1 << 0 | 1 << 1);
    /// Every known family — the set of a route that any backend may serve.
    pub const ALL: ApiSet = ApiSet(1 << 0 | 1 << 1 | 1 << 2);

    /// One entry per bit, in `members()` order.
    const FAMILIES: [ApiFamily; 3] = [ApiFamily::Ollama, ApiFamily::OpenAi, ApiFamily::SystemOne];

    /// Short labels for the dashboard and log lines, indexed by bit pattern.
    const NAMES: [&'static str; 8] = [
        "???",
        "Ollama",
        "OpenAI",
        "O+OA",
        "SystemOne",
        "O+SO",
        "OA+SO",
        "O+OA+SO",
    ];

    const fn bit(family: ApiFamily) -> u8 {
        match family {
            ApiFamily::Ollama => 1 << 0,
            ApiFamily::OpenAi => 1 << 1,
            ApiFamily::SystemOne => 1 << 2,
        }
    }

    pub const fn contains(self, family: ApiFamily) -> bool {
        self.0 & Self::bit(family) != 0
    }

    pub const fn union(self, other: ApiSet) -> ApiSet {
        ApiSet(self.0 | other.0)
    }

    pub const fn intersection(self, other: ApiSet) -> ApiSet {
        ApiSet(self.0 & other.0)
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The families in this set, in declaration order.
    pub fn members(self) -> impl Iterator<Item = ApiFamily> {
        Self::FAMILIES
            .into_iter()
            .filter(move |f| self.contains(*f))
    }

    /// The one family in this set, or `None` when it holds none or several.
    pub fn single(self) -> Option<ApiFamily> {
        let mut members = self.members();
        let one = members.next()?;
        if members.next().is_some() {
            None
        } else {
            Some(one)
        }
    }

    /// Probe-side merge: a probe only ever *adds* flavours it observed.
    pub const fn merge(self, other: ApiSet) -> ApiSet {
        self.union(other)
    }

    pub const fn display(self) -> &'static str {
        Self::NAMES[(self.0 & 0b0111) as usize]
    }

    /// The family pinned by a backend's `kind:` config key (see
    /// [`crate::config::Backend::kind`]). Case/separator insensitive
    /// (`systemone`, `SystemOne`, `system-one` all pin the same family).
    ///
    /// `None` for absent AND for unrecognised values: a key this build doesn't
    /// know must leave the backend to probe classification like any other,
    /// not disable it. Spelling is matched leniently on purpose — a typo here
    /// is invisible in the config file, so an unknown value is logged by the
    /// caller rather than silently pinned to something else.
    pub fn from_kind(kind: Option<&str>) -> Option<ApiSet> {
        let normalised: String = kind?
            .trim()
            .to_lowercase()
            .chars()
            .filter(|c| !matches!(c, '-' | '_' | ' '))
            .collect();
        match normalised.as_str() {
            "systemone" => Some(ApiSet::SYSTEMONE),
            _ => None,
        }
    }
}
/// Old variant spellings of the enum this replaced, so the probe / model-control
/// code (`control.rs`) and its tests keep speaking in flavour names. Note that
/// `supports_control` is now a *containment* test (`api_type.contains(ApiFamily::
/// Ollama)`) rather than `matches!(…, Ollama | Both)`: exact set equality would
/// drop model control from any backend whose merged set grew a second family.
/// These aliases stay for the sites where a whole set is named, not tested.
#[allow(non_upper_case_globals)]
impl ApiSet {
    pub const Unknown: ApiSet = ApiSet::EMPTY;
    pub const Ollama: ApiSet = ApiSet::OLLAMA;
    pub const OpenAi: ApiSet = ApiSet::OPENAI;
    pub const Both: ApiSet = ApiSet::BOTH;
}
/// The backend-side set keeps its historical name across the crate.
pub type BackendApiType = ApiSet;
impl std::fmt::Debug for ApiSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.display())
    }
}
/// Which API family a request belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ApiFamily {
    Ollama,
    OpenAi,
    /// Decision-model servers (CLM, Laya, Kev): `POST /v1/systemone`.
    SystemOne,
}
impl ApiFamily {
    pub fn display(self) -> &'static str {
        match self {
            ApiFamily::Ollama => "Ollama",
            ApiFamily::OpenAi => "OpenAI",
            ApiFamily::SystemOne => "SystemOne",
        }
    }
}
/// Which backend families may serve `(method, path)`.
///
/// Replaces the prefix rule (`/api/*` → Ollama, `/v1/*` → OpenAI), which sent
/// `/v1/systemone` to LM Studio / vLLM backends that answer it with a 404: a
/// route's family is now looked up rather than guessed from its prefix. Every
/// pre-existing route keeps the family it had — only `/v1/models` (now shared
/// with System One servers, which answer it with a different envelope) and the
/// new `/v1/systemone` differ, and `route_table_keeps_every_registered_routes_family`
/// guards the whole table against accidental changes.
///
/// `ApiSet::ALL` means "any backend may answer", the old `ApiFamily::Unknown`.
/// The method is part of the signature because the route table is keyed by
/// method; no route currently discriminates on it.
pub fn families_for_route(_method: &Method, path: &str) -> ApiSet {
    // Exact routes whose family the old prefix rule got wrong.
    if path == "/v1/systemone" {
        return ApiSet::SYSTEMONE;
    }
    if path.starts_with("/api/") {
        ApiSet::OLLAMA
    } else if path == "/v1/models" || path.starts_with("/v1/models/") {
        // Same endpoint name, two envelopes (see `aggregate_model_list`).
        ApiSet::OPENAI.union(ApiSet::SYSTEMONE)
    } else if path.starts_with("/v1/") {
        // Chat, completions, embeddings — and anything else under `/v1/` that
        // a fallback-routed client sends: unchanged from the prefix rule.
        ApiSet::OPENAI
    } else {
        // `/` and anything unrecognized: unchanged, any backend may answer.
        ApiSet::ALL
    }
}
/// True for endpoints that only read backend metadata — no inference.
///
/// These neither wait for a free slot nor occupy one: they don't touch the
/// model runner, so a `/api/tags` poll (the kind chat UIs issue on a timer)
/// must not queue behind a multi-minute generation under the default
/// `max_concurrent_per_backend: 1`, nor behind a model load/unload. Everything
/// else — generate, chat, embeddings, blob uploads, pulls — is scheduled
/// normally.
pub fn is_metadata_path(path: &str) -> bool {
    matches!(
        path,
        "/" | "/api/tags" | "/api/ps" | "/api/version" | "/api/show" | "/v1/models"
    ) || path.starts_with("/v1/models/")
}
/// Inference routes. A 5xx or a transport error on one of them counts against
/// the backend, and the request may go back to the queue.
pub(super) fn is_inference_path(path: &str) -> bool {
    matches!(
        path,
        "/api/chat"
            | "/api/generate"
            | "/api/embed"
            | "/api/embeddings"
            | "/v1/chat/completions"
            | "/v1/completions"
            | "/v1/embeddings"
    )
}
