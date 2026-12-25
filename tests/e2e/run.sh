#!/usr/bin/env bash
# E2E test for model load/unload control (Phase 1).
# Needs: python3 (mock backends), cargo (builds the proxy), free ports 11990/11991/11999.
set -euo pipefail
cd "$(dirname "$0")/../.."

# PIDs of the processes this script starts (empty until launched).
MOCK_PID=""
PROXY_PID=""
CHAT_PID=""
SCRATCH=""

# Kill only the processes this script started — never a process-wide pkill,
# which could take down an unrelated production proxy or mock.
cleanup() {
  local pid
  for pid in "$MOCK_PID" "$PROXY_PID" "$CHAT_PID"; do
    if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
      wait "$pid" 2>/dev/null || true
    fi
  done
  if [ -n "$SCRATCH" ] && [ -d "$SCRATCH" ]; then
    rm -rf "$SCRATCH"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Fail the run if a previous run left the test ports in use.
# Match by test port only — never touch a production proxy on other ports.
if ss -tln 2>/dev/null | grep -qE ":(11990|11991|11999)\b"; then
  echo "ERROR: test ports still in use:"; ss -tln | grep -E ":(11990|11991|11999)\b"; exit 1
fi

SCRATCH="$(mktemp -d /tmp/ollamamq-e2e.XXXXXX)"
PASS=0; FAIL=0
check() { # name, expected, actual
  if [ "$2" == "$3" ]; then PASS=$((PASS+1)); echo "PASS: $1";
  else FAIL=$((FAIL+1)); echo "FAIL: $1 (expected [$2], got [$3])"; fi
}

# Poll a URL until it answers 2xx/3xx, or the timeout (seconds) expires.
wait_http() { # url, timeout_secs
  local url="$1" timeout="$2"
  local deadline=$((SECONDS + timeout))
  while [ "$SECONDS" -lt "$deadline" ]; do
    if curl -sf -o /dev/null "$url" 2>/dev/null; then return 0; fi
    sleep 0.2
  done
  return 1
}

BUILD_OUT="$(cargo build 2>&1)" || {
  echo "ERROR: cargo build failed — aborting e2e run:" >&2
  echo "$BUILD_OUT" | tail -30 >&2
  exit 1
}
echo "$BUILD_OUT" | tail -1

MQ_E2E_CALLS="$SCRATCH/calls.jsonl" python3 tests/e2e/mock_backends.py > "$SCRATCH/mocks.log" 2>&1 &
MOCK_PID=$!

# Isolate from any appconf.yaml in the repo (its backends/load_keep_alive
# would override the test's expectations).
cat > "$SCRATCH/appconf.yaml" <<'YAML'
backends: []
models: []
YAML

./target/debug/ollamaMQ --no-tui --port 11999 --model-config "$SCRATCH/appconf.yaml" --backend-urls http://127.0.0.1:11990,http://127.0.0.1:11991 > "$SCRATCH/proxy.log" 2>&1 &
PROXY_PID=$!

# Wait for both mock backends and the proxy to actually serve before
# asserting — replaces the old fixed sleeps.
if ! wait_http http://127.0.0.1:11990/api/tags 15; then
  echo "ERROR: mock backend on 11990 never became ready" >&2
  tail -20 "$SCRATCH/mocks.log" >&2
  exit 1
fi
if ! wait_http http://127.0.0.1:11991/v1/models 15; then
  echo "ERROR: mock backend on 11991 never became ready" >&2
  tail -20 "$SCRATCH/mocks.log" >&2
  exit 1
fi
if ! wait_http http://127.0.0.1:11999/api/tags 15; then
  echo "ERROR: proxy on 11999 never became ready" >&2
  tail -20 "$SCRATCH/proxy.log" >&2
  exit 1
fi

P=http://127.0.0.1:11999
JH='Content-Type: application/json'
calls() { python3 -c "
import json,sys
want_server, want_path = sys.argv[1], sys.argv[2]
rows = [json.loads(l) for l in open('$SCRATCH/calls.jsonl')]
hits = [r for r in rows if r['server']==want_server and r['path']==want_path]
print(json.dumps(hits[-1]['body'], sort_keys=True) if hits else 'NONE')
" "$1" "$2"; }

echo "=== A: initial /admin/models ==="
ADMIN=$(curl -s $P/admin/models)
echo "$ADMIN" | python3 -m json.tool | head -30 || true
check "A: backend0 api type"      "Ollama"  "$(echo "$ADMIN" | python3 -c 'import json,sys; print(json.load(sys.stdin)[0]["api"])')"
check "A: backend0 loaded"        '["qwen2.5:7b"]' "$(echo "$ADMIN" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)[0]["loaded_models"]))')"
check "A: backend1 lmstudio flag" "True"    "$(echo "$ADMIN" | python3 -c 'import json,sys; print(json.load(sys.stdin)[1]["lmstudio"])')"
check "A: backend1 loaded"        '["mock/qwen2-7b-instruct"]' "$(echo "$ADMIN" | python3 -c 'import json,sys; print(json.dumps(json.load(sys.stdin)[1]["loaded_models"]))')"

echo "=== B: load llama3 on backend 0 (Ollama, name resolution) ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":0,"model":"llama3"}')
check "B: status 202"  "202" "$(echo "$R" | tail -1)"
check "B: canonical"   "llama3:latest" "$(echo "$R" | head -1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["model"])')"
sleep 0.7
check "B: ollama got generate load body" \
  '{"keep_alive": 86400, "model": "llama3:latest", "stream": false}' \
  "$(calls ollama /api/generate)"

echo "=== D: unload on backend 1 (LM Studio, instance id) ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/unload -d '{"backend":1,"model":"mock/qwen2-7b-instruct"}')
check "D: status 202" "202" "$(echo "$R" | tail -1)"
check "D: lmstudio unload body" '{"instance_id": "mock/qwen2-7b-instruct"}' "$(calls lmstudio /api/v1/models/unload)"

echo "=== E: unload qwen2.5 on backend 0 (keep_alive 0 path) ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/unload -d '{"backend":0,"model":"qwen2.5"}')
check "E: status 202" "202" "$(echo "$R" | tail -1)"
sleep 0.7
check "E: ollama got unload body" '{"keep_alive": 0, "model": "qwen2.5:7b", "stream": false}' "$(calls ollama /api/generate)"

echo "=== F/G/L: error paths ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":0,"model":"no-such-model"}')
check "F: unknown model 404" "404" "$(echo "$R" | tail -1)"
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":99,"model":"llama3"}')
check "G: unknown backend 404" "404" "$(echo "$R" | tail -1)"
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":0,"model":"   "}')
check "L: empty model 400" "400" "$(echo "$R" | tail -1)"

echo "=== H: backend 'any' selector ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":"any","model":"qwen2.5:7b"}')
check "H: status 202" "202" "$(echo "$R" | tail -1)"
check "H: picked backend 0" "http://127.0.0.1:11990" "$(echo "$R" | head -1 | python3 -c 'import json,sys; print(json.load(sys.stdin)["backend"])')"

echo "=== I: busy backend rejected ==="
curl -s -X POST $P/api/chat -H "X-User-ID: e2e" -d '{"model":"qwen2.5:7b","messages":[{"role":"user","content":"hi"}]}' > "$SCRATCH/chat.out" &
CHAT_PID=$!
sleep 2
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":0,"model":"llama3"}')
check "I: busy backend 409" "409" "$(echo "$R" | tail -1)"
echo "I: error: $(echo "$R" | head -1)"

echo "=== J/K: duplicate op 409 + visible in /admin/models ==="
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":1,"model":"mock/llama-8b"}')
check "J: first load 202" "202" "$(echo "$R" | tail -1)"
sleep 0.3
ADMIN=$(curl -s $P/admin/models)
check "K: op visible in admin state" "load" "$(echo "$ADMIN" | python3 -c 'import json,sys; print(json.load(sys.stdin)[1]["operation"]["action"])')"
R=$(curl -s -w '\n%{http_code}' -H "$JH" -X POST $P/admin/models/load -d '{"backend":1,"model":"mock/llama-8b"}')
check "J: duplicate 409" "409" "$(echo "$R" | tail -1)"
sleep 2.5  # let the 2s mock load finish

echo "=== final call log ==="
cat "$SCRATCH/calls.jsonl"

# The chat request hangs on purpose (busy-backend test); its exit status is
# not an assertion. Teardown of all processes happens in the EXIT trap.
wait "$CHAT_PID" 2>/dev/null || true

echo
echo "RESULT: $PASS passed, $FAIL failed"
[ "$FAIL" -eq 0 ]
