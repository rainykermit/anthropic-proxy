#!/usr/bin/env bash
# Isolates a failing tool-result round trip by talking to the model server directly,
# bypassing the proxy. Each variant differs by one field, so whichever one fails names
# the cause.
#
#   ./scripts/repro-tool-loop.sh [base_url] [model]
#
# base_url defaults to http://localhost:8011/v1 (the published SGLang port).
set -u

BASE="${1:-http://localhost:8011/v1}"
MODEL="${2:-}"

if [ -z "$MODEL" ]; then
  MODEL=$(curl -s --max-time 10 "${BASE}/models" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
fi
if [ -z "$MODEL" ]; then
  echo "could not determine the model name; pass it as the second argument" >&2
  exit 1
fi
echo "backend: $BASE"
echo "model:   $MODEL"

TOOLS='[{"type":"function","function":{"name":"read_file","description":"Read a file from disk","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}}]'

# run <label> <messages-json> [extra-top-level-json]
run() {
  local label="$1" messages="$2" extra="${3:-}"
  local body status
  body=$(printf '{"model":"%s","messages":%s,"tools":%s,"max_tokens":128%s}' "$MODEL" "$messages" "$TOOLS" "$extra")

  printf '\n\033[1m--- %s ---\033[0m\n' "$label"
  status=$(curl -s -o /tmp/repro_body.$$ -w '%{http_code}' --max-time 120 \
    "${BASE}/chat/completions" -H 'Content-Type: application/json' -d "$body")
  echo "HTTP $status"
  head -c 900 /tmp/repro_body.$$; echo
  rm -f /tmp/repro_body.$$
  [ "$status" = "200" ] && echo "  => OK" || echo "  => FAILED"
}

ASSISTANT_NO_CONTENT='{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/etc/hostname\"}"}}]}'
ASSISTANT_EMPTY_CONTENT='{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/etc/hostname\"}"}}]}'
ASSISTANT_NULL_CONTENT='{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":"{\"path\":\"/etc/hostname\"}"}}]}'
USER='{"role":"user","content":"What is in the file /etc/hostname?"}'
TOOL_RESULT='{"role":"tool","tool_call_id":"call_1","content":"biggus-machina"}'
TOOL_RESULT_NAMED='{"role":"tool","tool_call_id":"call_1","name":"read_file","content":"biggus-machina"}'

# Baseline: does a plain tools request work at all? The verifier says yes, but confirm
# directly so a failure below cannot be blamed on something earlier in the chain.
run "1. tools request, no history" "[$USER]"

# The failing shape, exactly as the proxy sent it before this was changed.
run "2. tool result, assistant WITHOUT content key" "[$USER,$ASSISTANT_NO_CONTENT,$TOOL_RESULT]"

# The shape the proxy sends now.
run "3. tool result, assistant with content \"\"" "[$USER,$ASSISTANT_EMPTY_CONTENT,$TOOL_RESULT]"

# What the OpenAI API itself returns for a tool-call turn.
run "4. tool result, assistant with content null" "[$USER,$ASSISTANT_NULL_CONTENT,$TOOL_RESULT]"

# Some chat templates want the tool name repeated on the result message.
run "5. tool result carrying a name field" "[$USER,$ASSISTANT_EMPTY_CONTENT,$TOOL_RESULT_NAMED]"

# Streaming, since that is what Claude Code actually uses.
run "6. tool result, streaming" "[$USER,$ASSISTANT_EMPTY_CONTENT,$TOOL_RESULT]" ',"stream":true'

cat <<'NOTE'

Reading the result:
  1 fails            -> the problem is not specific to tool results.
  2 fails, 3 passes  -> the missing content key was the cause; the proxy fix covers it.
  2 and 3 both fail  -> the runtime cannot replay tool calls at all. Check its logs:
                        docker logs qwen-sglang --tail 60
  5 passes, 3 fails  -> the chat template requires a name on the tool message.
  6 fails, 3 passes  -> the failure is in the streaming path only.
NOTE
