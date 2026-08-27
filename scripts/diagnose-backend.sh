#!/usr/bin/env bash
# Reports what the local OpenAI-compatible backend actually is and how it is configured.
# Run this ON the machine hosting the model server.
#
#   ./scripts/diagnose-backend.sh              # discover the endpoint automatically
#   ./scripts/diagnose-backend.sh http://host:8011/v1
#
# Endpoint discovery matters because the port the server logs is not necessarily the port
# you can reach: a containerised server publishes an arbitrary host port, so the argv says
# 30000 while the API is on 8011.
set -u

BASE="${1:-}"
PROXY_PORT="${ANTHROPIC_PROXY_PORT:-8787}"

hr() { printf '\n\033[1m=== %s ===\033[0m\n' "$1"; }
warn() { printf '  !! %s\n' "$1"; }
ok() { printf '  ok %s\n' "$1"; }

# ---------------------------------------------------------------------------
hr "GPUs"
if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv
  GPU_COUNT=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l | tr -d ' ')
  # A card sitting near zero usage while another is full means the model was never sharded.
  IDLE=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 500 {print $1}' | tr '\n' ' ')
  [ -n "${IDLE// /}" ] && warn "GPU(s) ${IDLE}sitting idle - the model is not sharded across all cards (missing --tp ${GPU_COUNT})"
else
  GPU_COUNT=0
  echo "  nvidia-smi unavailable"
fi

# ---------------------------------------------------------------------------
hr "Serving process"
SERVE_ARGS=$(ps -eo pid,cmd 2>/dev/null | grep -Ei 'sglang\.launch_server|vllm|llama[-_]server|ollama serve' | grep -v grep | head -4)
if [ -n "$SERVE_ARGS" ]; then
  echo "$SERVE_ARGS" | cut -c1-400
else
  echo "  no serving process matched"
fi

# Pull the interesting flags back out of the argv so they can be cross-checked below.
MODEL_ARG=$(printf '%s' "$SERVE_ARGS" | grep -oE '\-\-served-model-name[= ][^ ]+' | head -1 | sed 's/.*[= ]//')
CTX_ARG=$(printf '%s' "$SERVE_ARGS" | grep -oE '\-\-(context-length|max-model-len)[= ][0-9]+' | head -1 | grep -oE '[0-9]+')
TOOL_PARSER=$(printf '%s' "$SERVE_ARGS" | grep -oE '\-\-tool-call-parser[= ][^ ]+' | head -1 | sed 's/.*[= ]//')
REASON_PARSER=$(printf '%s' "$SERVE_ARGS" | grep -oE '\-\-reasoning-parser[= ][^ ]+' | head -1 | sed 's/.*[= ]//')
TP_ARG=$(printf '%s' "$SERVE_ARGS" | grep -oE '\-\-(tp|tensor-parallel-size)[= ][0-9]+' | head -1 | grep -oE '[0-9]+')

[ -n "$TOOL_PARSER" ] && ok "tool-call parser: $TOOL_PARSER" || warn "no --tool-call-parser: the model's tool calls will arrive as plain text"
[ -n "$REASON_PARSER" ] && ok "reasoning parser: $REASON_PARSER" || echo "  no --reasoning-parser (fine for non-thinking models)"
[ -n "$CTX_ARG" ] && ok "context length: $CTX_ARG  -> set ANTHROPIC_PROXY_CONTEXT_WINDOW=$CTX_ARG"
if [ "$GPU_COUNT" -gt 1 ] && [ -z "$TP_ARG" ]; then
  warn "$GPU_COUNT GPUs present but no --tp flag: only one card is being used"
fi

# ---------------------------------------------------------------------------
hr "Container port mappings"
if command -v docker >/dev/null 2>&1 && docker ps >/dev/null 2>&1; then
  docker ps --format '  {{.Names}}: {{.Ports}}' 2>/dev/null | head -10
  # The published host port is the one to talk to, not the port inside the container.
  DOCKER_PORTS=$(docker ps --format '{{.Ports}}' 2>/dev/null | grep -oE '0\.0\.0\.0:[0-9]+' | cut -d: -f2 | sort -u | tr '\n' ' ')
  [ -n "${DOCKER_PORTS// /}" ] && echo "  published host ports: $DOCKER_PORTS"
else
  DOCKER_PORTS=""
  echo "  docker unavailable or no permission"
fi

# ---------------------------------------------------------------------------
hr "Listening ports"
(ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null) | awk 'NR==1 || /LISTEN/' | head -20

# ---------------------------------------------------------------------------
hr "Endpoint discovery"
# Probe every plausible port rather than trusting a default. An OpenAI-compatible server
# answers /v1/models with a JSON object containing a data array.
probe_models() {
  local body
  body=$(curl -s --max-time 4 "$1/models" 2>/dev/null)
  case "$body" in *'"data"'*) return 0 ;; esac
  return 1
}

# contains reports whether haystack contains needle, without spawning a pipeline.
contains() {
  case "$1" in *"$2"*) return 0 ;; esac
  return 1
}

CANDIDATES=""
for p in $DOCKER_PORTS 8011 30000 8000 8001 8080 11434 1234 5000; do
  case " $CANDIDATES " in *" $p "*) continue;; esac
  CANDIDATES="$CANDIDATES $p"
done

if [ -n "$BASE" ]; then
  echo "  using the endpoint you supplied: $BASE"
else
  for p in $CANDIDATES; do
    for path in /v1 ""; do
      cand="http://localhost:${p}${path}"
      if probe_models "$cand"; then
        BASE="$cand"
        ok "found an OpenAI-compatible API at $BASE"
        break 2
      fi
    done
  done
fi

if [ -z "$BASE" ]; then
  warn "no OpenAI-compatible API answered on: $CANDIDATES"
  warn "pass the URL explicitly, e.g. ./scripts/diagnose-backend.sh http://localhost:8011/v1"
  exit 1
fi

# ---------------------------------------------------------------------------
hr "Models advertised at ${BASE}/models"
MODELS_JSON=$(curl -s --max-time 10 "${BASE}/models")
echo "$MODELS_JSON" | head -c 1200; echo

MODEL=$(printf '%s' "$MODELS_JSON" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
[ -z "$MODEL" ] && MODEL="$MODEL_ARG"
if [ -z "$MODEL" ]; then
  warn "could not determine a model name; stopping"
  exit 1
fi
ok "model: $MODEL  -> set ANTHROPIC_PROXY_DEFAULT_MODEL=$MODEL"

# ---------------------------------------------------------------------------
hr "Native tool-calling probe"
# The decisive check: a structured tool_calls array, or the call leaking as text?
TOOL_RESP=$(curl -s --max-time 90 "${BASE}/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"What is in the file /etc/hostname? Use the read_file tool.\"}],
    \"tools\": [{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a file from disk\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Absolute path\"}},\"required\":[\"path\"]}}}],
    \"tool_choice\": \"auto\",
    \"max_tokens\": 256
  }")
echo "$TOOL_RESP" | head -c 1500; echo

if contains "$TOOL_RESP" '"tool_calls"'; then
  ok "structured tool_calls returned - native tool calling works"
elif contains "$TOOL_RESP" '<tool_call>' || contains "$TOOL_RESP" '<function=' || contains "$TOOL_RESP" '<tool_code'; then
  warn "the tool call leaked into content as text - the tool-call parser does not match this model"
  warn "the proxy will recover it (RECOVER_TEXT_TOOL_CALLS=1), but fix the server flag"
else
  warn "no tool call at all - the model may be too small to use tools under instruction load"
fi

# ---------------------------------------------------------------------------
hr "Reasoning-leak probe"
REASON_RESP=$(curl -s --max-time 90 "${BASE}/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Think step by step: what is 17*23?\"}],\"max_tokens\":300}")
echo "$REASON_RESP" | head -c 1200; echo

if contains "$REASON_RESP" '"reasoning_content"'; then
  ok "reasoning is returned in its own field"
elif contains "$REASON_RESP" '<think>'; then
  warn "<think> is inline in content - keep ANTHROPIC_PROXY_STRIP_REASONING=1"
else
  ok "no reasoning markup (expected for a non-thinking model)"
fi

# ---------------------------------------------------------------------------
hr "anthropic-proxy process"
# A supervised proxy restarts after being killed, and its unit may set environment
# variables that outrank .env, or run from a directory where .env is never read. Both
# make configuration edits appear to do nothing.
PROXY_PID=$( (ss -lntpH 2>/dev/null || true) | grep -oE "pid=[0-9]+" | head -1 | cut -d= -f2)
if [ -z "$PROXY_PID" ]; then
  PROXY_PID=$(pgrep -f 'anthropic-proxy serve' 2>/dev/null | head -1)
fi
if [ -n "$PROXY_PID" ]; then
  echo "  pid $PROXY_PID"
  ps -o pid,ppid,lstart,cmd -p "$PROXY_PID" 2>/dev/null | tail -n +2 | cut -c1-200
  PROXY_CWD=$(readlink /proc/"$PROXY_PID"/cwd 2>/dev/null)
  if [ -n "$PROXY_CWD" ]; then
    if [ -f "$PROXY_CWD/.env" ]; then
      ok "working directory $PROXY_CWD contains the .env it will read"
    else
      warn "working directory is $PROXY_CWD, which has no .env - the file you edited is not being read"
    fi
  fi
  # Environment variables beat the .env file, so any set here are the values in force.
  ENV_OVERRIDES=$(tr '\0' '\n' < /proc/"$PROXY_PID"/environ 2>/dev/null | grep '^ANTHROPIC_PROXY_')
  if [ -n "$ENV_OVERRIDES" ]; then
    warn "environment variables are set on the process and OUTRANK .env:"
    printf '     %s\n' $ENV_OVERRIDES
  fi
  PPID_OF=$(ps -o ppid= -p "$PROXY_PID" 2>/dev/null | tr -d ' ')
  if [ -n "$PPID_OF" ] && [ "$PPID_OF" = "1" ]; then
    warn "parent is pid 1: the proxy is supervised and will respawn if killed - stop it via its service manager"
  fi
else
  echo "  no anthropic-proxy process found"
fi

hr "anthropic-proxy configuration"
# The proxy publishes its resolved configuration at the root path, which is the quickest
# way to spot a stale binary or an .env still pointing somewhere else.
PROXY_INFO=$(curl -s --max-time 5 "http://localhost:${PROXY_PORT}/" 2>/dev/null)
if [ -z "$PROXY_INFO" ]; then
  echo "  no proxy answering on :${PROXY_PORT}"
else
  echo "$PROXY_INFO" | head -c 1200; echo
  PROXY_UPSTREAM=$(printf '%s' "$PROXY_INFO" | grep -o '"upstream":"[^"]*"' | cut -d'"' -f4)
  PROXY_FORMAT=$(printf '%s' "$PROXY_INFO" | grep -o '"tool_format":"[^"]*"' | cut -d'"' -f4)
  case "$PROXY_UPSTREAM" in
    *"${BASE#http://localhost}"*|*"$(printf '%s' "$BASE" | grep -oE '[0-9]+$')"*) ;;
    *) warn "proxy upstream is $PROXY_UPSTREAM but the live API is at $BASE - update .env" ;;
  esac
  [ "$PROXY_FORMAT" = "xml" ] && warn "proxy is in xml tool mode; set ANTHROPIC_PROXY_TOOL_FORMAT=native"
  if ! contains "$PROXY_INFO" 'context_window'; then
    warn "this proxy build predates the context-window guard - rebuild and restart it"
  fi
fi

printf '\n\033[1m=== done ===\033[0m\n'
