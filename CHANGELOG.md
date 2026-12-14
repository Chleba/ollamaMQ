# Changelog

## 0.6.0

### Added

- **Optional Web Dashboard** (#5): a browser UI at `/ui` mirroring the TUI —
  backend status, per-user queues, VIP/boost controls and IP/user blocking,
  with keyboard navigation and 1.5 s live polling. The admin API endpoints
  (`GET /admin/state`, `POST /admin/users/{id}/{action}`,
  `POST /admin/ips/{ip}/{action}`) sit behind the existing API-key
  middleware; `/ui` itself is public. Enable/disable with `--no-webui`, the
  `NO_WEBUI` env var or `settings.webui: false`.
- **Persistent VIP/Boost/Bans** (#5): VIP and boost selections now persist
  alongside blocked users/IPs in `blocked_items.json` (with `#[serde(default)]`
  back-compat for older state files), and survive restarts — including in
  Docker, where all runtime state lives in the `/data` volume.
- **Client Identification** (#5): requests are attributed via `X-User-ID`,
  then `X-OpenWebUI-User-Name`, then the User-Agent product (e.g.
  `anonymous (Go-http-client)`), so keyless clients no longer all pile into a
  single `anonymous` bucket. New `--trust-forwarded-for` flag takes the client
  address from `X-Forwarded-For`/`X-Real-IP` when running behind a proxy you
  operate (off by default — those headers are client-controlled).
- **Prebuilt Docker Image** (#5): `docker-compose.yml` now pulls
  `chlebon/ollamamq:latest` instead of building locally (source builds use the
  new `docker-compose.build.yml` overlay), and a GitHub Actions workflow
  publishes multi-arch (amd64+arm64) images on `v*` tags.
- **Backend Cooldown & Requeue** (#6): when a backend fails an inference call
  (5xx or connection error), it is put on an exponential cooldown (5 s base,
  capped at 12×, configurable via `settings.backend_cooldown_secs`) and the
  request is requeued onto the same user's queue front — up to 2 requeues per
  request — instead of failing the client immediately. A restarted backend
  starts without cooldown; health probes clear it.

### Fixed

- **Non-Streaming Client Disconnects Cancel the Upstream Request** (#7): when
  a client gives up on a `"stream": false` request, the proxy now cancels the
  upstream generation instead of letting the backend run it to completion —
  dropping `res_fut` closes the connection, which is how Ollama learns to
  cancel. Between-chunk pauses (prompt evaluation, thinking) are covered too.
  No behaviour change while the client stays connected.
- **Backend Health vs. Client Disconnects**: when a client disconnects while
  the upstream call is still in flight, the outcome is unknowable — backend
  health bookkeeping is skipped on that path so a backend is never cooled down
  because its client walked away.
- **Test Reliability**: the tier-3 eviction warning regression test no longer
  flakes under parallel test load (tracing call-site interest cache primed by
  other tests silently dropped its captured events; the subscriber is now
  installed globally and assertions are scoped to a unique model id).
