#!/usr/bin/env bash
# Reports what the local OpenAI-compatible backend actually is and how it is configured.
# Run this ON the Ubuntu server. Usage: ./scripts/diagnose-backend.sh [base_url]
# base_url defaults to http://localhost:30000/v1 (SGLang). vLLM usually uses :8000/v1.
set -uo pipefail

BASE="${1:-http://localhost:30000/v1}"

hr() { printf '\n=== %s ===\n' "$1"; }

hr "GPUs"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free --format=csv 2>/dev/null || echo "nvidia-smi unavailable"

hr "Serving process command line"
# Show the full argv of whatever is serving the model, so we can see every launch flag.
ps -eo pid,etime,cmd | grep -Ei 'sglang|vllm|llama[-_]server|ollama' | grep -v grep || echo "no serving process matched"

hr "Listening ports"
(ss -lntp 2>/dev/null || netstat -lntp 2>/dev/null) | grep -E ':(8000|8080|11434|30000|8787)\b' || echo "none of the usual ports are listening"

hr "Models advertised at ${BASE}/models"
curl -s --max-time 10 "${BASE}/models" || echo "request failed"

hr "Server info (SGLang only)"
curl -s --max-time 10 "${BASE%/v1}/get_server_info" || echo "not an SGLang server, or endpoint unavailable"

hr "Native tool-calling probe"
# The single most important check: does the backend return a structured tool_calls array,
# or does it emit the call as plain text inside content?
MODEL=$(curl -s --max-time 10 "${BASE}/models" | grep -o '"id"[[:space:]]*:[[:space:]]*"[^"]*"' | head -1 | sed 's/.*"\([^"]*\)"$/\1/')
echo "probing model: ${MODEL:-<none found>}"
curl -s --max-time 60 "${BASE}/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{
    \"model\": \"${MODEL}\",
    \"messages\": [{\"role\":\"user\",\"content\":\"What is in the file /etc/hostname? Use the read_file tool.\"}],
    \"tools\": [{\"type\":\"function\",\"function\":{\"name\":\"read_file\",\"description\":\"Read a file from disk\",\"parameters\":{\"type\":\"object\",\"properties\":{\"path\":{\"type\":\"string\",\"description\":\"Absolute path\"}},\"required\":[\"path\"]}}}],
    \"tool_choice\": \"auto\",
    \"max_tokens\": 256
  }"

hr "Reasoning-leak probe"
# If <think> shows up in .content here, the backend has no reasoning parser configured
# and the proxy must strip it.
curl -s --max-time 60 "${BASE}/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"${MODEL}\",\"messages\":[{\"role\":\"user\",\"content\":\"Think step by step: what is 17*23?\"}],\"max_tokens\":300}"

printf '\n\n=== done ===\n'
