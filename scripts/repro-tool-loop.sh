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
# Same call with arguments as a JSON object rather than an OpenAI-spec string. Qwen chat
# templates render arguments with `| tojson`, which double-encodes a string and shows the
# model a malformed version of its own previous turn.
ASSISTANT_OBJECT_ARGS='{"role":"assistant","content":"","tool_calls":[{"id":"call_1","type":"function","function":{"name":"read_file","arguments":{"path":"/etc/hostname"}}}]}'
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

# The leading hypothesis for a reply that ignores the tool result.
run "7. tool result, arguments as an OBJECT not a string" "[$USER,$ASSISTANT_OBJECT_ARGS,$TOOL_RESULT]"

# Claude Code always resends the tool list; this checks whether doing so is what derails
# the model on the turn that should simply read the result and answer.
run "8. tool result, arguments as object, no tools resent" "[$USER,$ASSISTANT_OBJECT_ARGS,$TOOL_RESULT]" ',"tool_choice":"none"'

# Variant 8 changed two things at once: it dropped the tools AND forbade calling one.
# These isolate which mattered, and whether instruction alone is enough. A client such as
# Claude Code must keep its tools available on every turn, so a fix that works only by
# removing them is not usable.
SYSTEM_PLAIN='{"role":"system","content":"You are a helpful coding assistant with access to tools."}'
SYSTEM_STRICT='{"role":"system","content":"You are a helpful coding assistant with access to tools. When a tool result is provided, you MUST answer the user directly using that result. Do NOT call the same tool again. Do NOT output JSON or code fences. Reply in plain prose."}'

run "9. tools kept, tool_choice auto, plain system prompt" "[$SYSTEM_PLAIN,$USER,$ASSISTANT_EMPTY_CONTENT,$TOOL_RESULT]" ',"tool_choice":"auto"'
run "10. tools kept, strict system prompt telling it to answer" "[$SYSTEM_STRICT,$USER,$ASSISTANT_EMPTY_CONTENT,$TOOL_RESULT]" ',"tool_choice":"auto"'

cat <<'NOTE'

Reading the result:
  1 fails            -> the problem is not specific to tool results.
  2 fails, 3 passes  -> the missing content key was the cause; the proxy fix covers it.
  2 and 3 both fail  -> the runtime cannot replay tool calls at all. Check its logs:
                        docker logs qwen-sglang --tail 60
  5 passes, 3 fails  -> the chat template requires a name on the tool message.
  6 fails, 3 passes  -> the failure is in the streaming path only.

Then, among the runs that return HTTP 200, read the assistant text in each:
  the answer should mention "biggus-machina". If 3 returns junk such as an empty
  ```json fence but 7 answers correctly, the chat template is double-encoding the
  arguments string and the proxy should send arguments as an object for this backend.
  If 8 is the only correct one, resending the tool list is derailing the model.

Variants 9 and 10 decide what happens next:
  10 answers correctly  -> instruction is enough. The proxy can append that guidance to
                           the system prompt, and this model stays usable.
  9 and 10 both fail    -> the model keeps re-calling its tools no matter how it is told
                           not to. That is a capability ceiling, not a configuration
                           problem, and the fix is a larger model.
NOTE
