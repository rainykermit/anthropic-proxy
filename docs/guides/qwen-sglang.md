# Running Claude Code against Qwen on SGLang or vLLM

This guide covers the server side. The proxy can only translate what the model server
gives it, so most "the model ignores my tools" and "the model forgot the conversation"
problems are fixed here rather than in `.env`.

## A known-good configuration

Verified end to end on two RTX 3090s (driver 570.211.01, CUDA 12.8), scoring 100% on every
check across ten consecutive runs, including tool calling and the tool-result round trip:

| | |
| --- | --- |
| Model | `QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ` (4-bit, ~17 GB) |
| Runtime | `vllm/vllm-openai:v0.11.0` — newest tag satisfying `cuda>=12.8` |
| Sharding | `--tensor-parallel-size 2 --enable-expert-parallel` |
| Precision | `--dtype float16` (AWQ Marlin kernels reject bfloat16) |
| Memory | `--gpu-memory-utilization 0.85`, `--max-num-seqs 32` |
| Context | `--max-model-len 131072`; 260k KV tokens available |
| Tools | `--enable-auto-tool-choice --tool-call-parser qwen3_coder` |
| Measured | 7.92 GiB weights per GPU, ~20 GiB total per card |

Proxy side: `CONTEXT_WINDOW=131072`, `CLIENT_CONTEXT_WINDOW=200000`, `TOOL_FORMAT=native`,
`DROP_IMAGES=1`, and the Qwen sampling block from `.env.example`.

Two settings need care. `--gpu-memory-utilization 0.90` starts, compiles and captures CUDA
graphs, then dies at the final warmup allocating 76 MiB; 0.85 leaves the headroom that step
needs and still yields twice the KV cache the context requires. And SGLang cannot serve
this model at all on Ampere -- see below.

## 1. Confirm what you are actually running

```bash
./scripts/diagnose-backend.sh http://localhost:30000/v1
```

The two probes at the end matter most:

- **Native tool-calling probe.** A healthy server returns a `tool_calls` array in the
  response. If the call instead appears as text inside `content` — `<tool_call>{...}` or
  `<function=...>` — the server was started without a matching tool-call parser. Fix the
  launch flags; the proxy's `RECOVER_TEXT_TOOL_CALLS` fallback will keep you working in
  the meantime, but it is a safety net, not a substitute.
- **Reasoning-leak probe.** If `<think>` appears in `content`, the server has no reasoning
  parser. Keep `ANTHROPIC_PROXY_STRIP_REASONING=1` so those tokens do not reach your
  terminal as assistant output.

## 2. Pick a model that can actually drive an agent loop

Claude Code sends a system prompt plus fifteen-odd tool schemas — roughly 15k tokens of
instructions — before your question. Models below about 30B parameters do not reliably
follow that much instruction while also calling tools correctly. A 7B model will look
like it is "not understanding the request" no matter how well the proxy is configured.

On two 24GB cards, `Qwen3-Coder-30B-A3B-Instruct` is the best fit. It is a
mixture-of-experts model with only ~3B parameters active per token, so it runs at small-model
speed while following instructions like a much larger one, and it is trained specifically
for agentic tool use with a 256k native context.

**How well the weights shard depends on the runtime, not just the model.** Measured on
two 3090s with the same 16.8 GB 4-bit build:

| Runtime | Weights per GPU | KV cache |
| --- | --- | --- |
| SGLang v0.5.2 | 15.2 GB | 97k tokens |
| vLLM v0.11.0 | 7.9 GB | 277k tokens |

SGLang's Marlin conversion nearly doubles the per-card footprint. Always budget from the
runtime's own startup log -- `Load weight end ... mem usage=` in SGLang,
`Model loading took N GiB` in vLLM -- never from the file size or a naive halving.

Quantization on 2x24GB:

| Quant | Weights | Verdict |
| --- | --- | --- |
| 8-bit (GPTQ/compressed-tensors) | ~32GB | **Best choice.** Splits to ~16GB per card with `--tp 2`, leaving ample room for KV cache at 128k context. Minimal quality loss. |
| 4-bit AWQ | ~17GB | Fits easily and leaves room for very long context, but quantization authors warn this MoE loses noticeable quality at 4-bit. Use if you need the headroom. |
| BF16 | ~60GB | Does not fit. |

## 3. Fetch the weights first

Download before changing the service. The unit uses `Restart=always`, so a model path that
does not resolve produces a crash loop rather than a clear error, and the failure is much
easier to read from a download command.

```bash
hf download QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ --dry-run   # inspect first
hf download QuantTrio/Qwen3-Coder-30B-A3B-Instruct-AWQ
```

Files land in `~/.cache/huggingface/hub/`. Mount that directory into the container and
SGLang resolves the model by repo id, so no path inside the unit needs to change when you
switch models.

Two notes. Older `huggingface_hub` documentation shows a `--local-dir-use-symlinks` flag;
it has been removed, and the default cache behaviour is what you want here anyway. And
check the size before committing to a download: the full-precision
`Qwen/Qwen3-Coder-30B-A3B-Instruct` is 61 GB and does not fit in 48 GB of VRAM, while the
4-bit AWQ build is under 17 GB.

```bash
curl -s "https://huggingface.co/api/models/REPO_ID?blobs=true" \
  | python3 -c "import json,sys; d=json.load(sys.stdin); print(f\"{sum(f.get('size') or 0 for f in d['siblings'])/1e9:.1f} GB\")"
```

## 4. Launch the server

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-Coder-30B-A3B-Instruct \
  --tp 2 \
  --enable-expert-parallel \
  --context-length 131072 \
  --tool-call-parser qwen3_coder \
  --host 0.0.0.0 \
  --port 30000 \
  --mem-fraction-static 0.85
```

Flag by flag, and why each one matters:

- `--tp 2` shards the model across both cards. Without it everything lands on GPU 0 and
  the second card sits idle — which is exactly what `nvidia-smi` shows on a misconfigured
  box: one card pinned near 24GB, the other at 4MiB.
- Expert parallelism is **required** for this model at `--tp 2`: its expert tensors do not
  divide evenly across two ranks. The flag name depends on the SGLang version --
  `--expert-parallel-size 2` on v0.5.2, `--enable-expert-parallel` on newer builds. Check
  before you write the unit, because an unknown flag exits the container instantly and
  `Restart=always` turns that into a silent loop:

  ```bash
  sudo docker pull lmsysorg/sglang:TAG        # pull separately, see below
  sudo timeout 180 docker run --rm lmsysorg/sglang:TAG \
    python3 -m sglang.launch_server --help 2>&1 | grep -E 'expert-parallel|tool-call-parser'
  ```

  Pull the image in its own command. If the first run of a tag is piped into `grep`, the
  pull progress is filtered out along with everything else and a multi-gigabyte download
  looks like a hung terminal. `timeout` bounds it either way.

  The same command confirms your tool-call parser exists in that version, which is the
  other thing worth checking before committing to a tag.
- `--context-length` is the number that must match `ANTHROPIC_PROXY_CONTEXT_WINDOW`.
  If the server's window is smaller than what the proxy believes, requests fail upstream;
  if it is larger, you are wasting VRAM you could give the KV cache.
- `--tool-call-parser qwen3_coder` is what turns the model's tool syntax into a real
  `tool_calls` array. Use `qwen25` for Qwen2.5 models. **Omitting this is the single most
  common cause of "the model ignores its tools."**
- `--mem-fraction-static` is the share of VRAM reserved for weights plus KV cache. Lower
  it to 0.80 if you hit out-of-memory at startup.

### Running it in Docker

If the server runs in a container, the port you publish is the port to talk to -- not the
port inside the container. With `-p 8011:30000` the API is on **8011**, even though the
server's own arguments say 30000. Point `ANTHROPIC_PROXY_UPSTREAM_URL` at the published
port.

```bash
docker rm -f qwen-sglang 2>/dev/null
docker run -d --name qwen-sglang \
  --gpus all \
  --shm-size 16g \
  -p 8011:30000 \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  lmsysorg/sglang:latest \
  python3 -m sglang.launch_server \
    --model-path Qwen/Qwen3-Coder-30B-A3B-Instruct \
    --served-model-name Qwen3-Coder-30B-A3B-Instruct \
    --host 0.0.0.0 --port 30000 \
    --tp 2 \
    --enable-expert-parallel \
    --context-length 131072 \
    --tool-call-parser qwen3_coder \
    --mem-fraction-static 0.85
```

Two container-specific notes:

- **`--gpus all` is not `--tp 2`.** The first makes both cards *visible*; the second makes
  the model actually *use* them. Without `--tp`, one card fills up and the other sits at
  a few MiB. Check with `nvidia-smi` after startup.
- **The image tag decides which parsers exist.** A tool-call parser cannot predate the
  model it parses: an image released before a given model shipped will reject
  `--tool-call-parser` for it with an "invalid choice" error at startup. If you are
  pinning a version rather than using `latest`, pin one released after your model.
- **`latest` is not a safe default.** It tracks the newest CUDA, which will outrun your
  driver. Check the image's own requirement rather than reasoning from the driver alone:

  ```bash
  sudo docker run --rm --entrypoint printenv lmsysorg/sglang:TAG NVIDIA_REQUIRE_CUDA
  nvidia-smi | head -3     # "CUDA Version:" here must satisfy the above
  ```

  A mismatch is not a graceful failure. `nvidia-container-cli` refuses to create the
  container with `unsatisfied condition: cuda>=NN`, and with `Restart=always` systemd
  loops on it indefinitely rather than surfacing the error.
- **Beware architecture-suffixed tags.** SGLang publishes `-b200` and `-gb200` builds for
  Blackwell datacenter cards. On consumer Ampere or Ada hardware you want a plain
  `-cuNNN` tag. At the time of writing every `cu128` tag is Blackwell-only, so the newest
  generally usable CUDA 12.x build is `v0.5.2-cu126`.

### SGLang cannot serve AWQ MoE on Ampere

On consumer Ampere cards (RTX 3090, sm_86) SGLang's AWQ mixture-of-experts path is broken.
It converts AWQ weights to `awq_marlin` kernels at load, then dies during CUDA graph
capture inside `fused_marlin_moe` with `CUDA error: an illegal memory access was
encountered`. Forcing fp16 clears an earlier dtype error but not this one, and the log also
notes there is no tuned MoE kernel config for the 3090. This is tracked upstream in
sgl-project/sglang#9838 (this exact model and quantization) and #18875 (MoE with expert
parallelism failing on Ampere under both the Marlin and Triton backends).

**Use vLLM for AWQ MoE on this hardware.** The proxy speaks to any OpenAI-compatible
server, so only the backend changes. Note the differing flag names:

| SGLang | vLLM |
| --- | --- |
| `--context-length` | `--max-model-len` |
| `--tp` | `--tensor-parallel-size` |
| `--mem-fraction-static` | `--gpu-memory-utilization` |
| `--tool-call-parser X` | `--enable-auto-tool-choice --tool-call-parser X` |
| serves on 30000 | serves on 8000 |

Pin the vLLM tag the same way: `vllm/vllm-openai:latest` requires CUDA 13.0, while
`v0.11.0` requires 12.8 and runs on a 570-series driver.

SGLang remains a good choice for dense models on this hardware -- Qwen2.5-Coder-7B ran on
it without trouble. The limitation is specific to quantized MoE.

### Two settings this hardware requires

**`--dtype float16`.** SGLang converts AWQ weights to `awq_marlin` kernels at runtime, and
the Marlin MoE kernel only accepts fp16. With the default `--dtype auto` the model loads
as bfloat16 and the server dies during CUDA graph capture with
`RuntimeError: expected scalar type Half but found BFloat16`. The weights load fine first,
so the failure looks like a memory problem when it is a dtype mismatch.

**A context length the KV cache can actually hold.** After the weights are placed, the
startup log reports what is left:

```
KV Cache is allocated. #tokens: 97366, K size: 2.23 GB, V size: 2.23 GB
```

`--context-length` must not exceed that token count, or a long request fails at runtime
even though the server started cleanly. Read the number from the log and set the context
below it, then set `ANTHROPIC_PROXY_CONTEXT_WINDOW` to the same value. To buy more, raise
`--mem-fraction-static` a little or halve KV memory with `--kv-cache-dtype fp8_e5m2`.

For a thinking model such as `Qwen3-32B`, add `--reasoning-parser qwen3` so reasoning is
returned in its own field, and switch the proxy's sampling to `TEMPERATURE=0.6` and
`TOP_P=0.95`.

The vLLM equivalent uses `--max-model-len` instead of `--context-length`,
`--tensor-parallel-size` instead of `--tp`, and additionally requires
`--enable-auto-tool-choice` alongside `--tool-call-parser`.

## 5. Point the proxy at it

Copy `.env.example` to `.env`. Its defaults already match the command above. The two
values you must keep in sync by hand:

```bash
ANTHROPIC_PROXY_DEFAULT_MODEL=Qwen/Qwen3-Coder-30B-A3B-Instruct   # exactly as /v1/models reports it
ANTHROPIC_PROXY_CONTEXT_WINDOW=131072                             # same as --context-length
ANTHROPIC_PROXY_CLIENT_CONTEXT_WINDOW=200000                      # what Claude Code assumes
```

That third value is easy to overlook and matters as much as the other two. Claude Code
decides when to compact a conversation from the token counts it is told, and it assumes
the window of the Claude model ID it thinks it is talking to -- 200000 for the Claude 4
family. Against a smaller local window it would never compact in time, so the proxy would
reach its own limit first and start dropping the oldest turns. The client would carry on
referring to files and decisions that are no longer in the prompt, which is
indistinguishable from the model losing its memory.

Setting `CLIENT_CONTEXT_WINDOW` scales reported input counts by
`CLIENT_CONTEXT_WINDOW / CONTEXT_WINDOW`, so the client's own compaction triggers just
before the proxy would have to trim. Trimming remains as a backstop rather than the
routine mechanism.

Set it for a text-only model as well:

```bash
ANTHROPIC_PROXY_DROP_IMAGES=1     # Qwen2.5-Coder and Qwen3-Coder cannot accept images
```

Then:

```bash
make build && ./anthropic-proxy serve
```

## 6. Point Claude Code at the proxy

```bash
export ANTHROPIC_BASE_URL=http://your-server:8787
export ANTHROPIC_API_KEY=anything
export CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY=1
claude
```

If the proxy listens on anything other than localhost, set
`ANTHROPIC_PROXY_CLIENT_KEY` and use that exact value as `ANTHROPIC_API_KEY`.

### Running the proxy under systemd

If the proxy runs as a service, rebuilding does **not** change what is serving traffic.
The old process keeps running until the unit is restarted, and killing it by PID only
makes systemd respawn it:

```bash
cd ~/anthropic-proxy && git pull && make build && sudo systemctl restart anthropic-proxy
sudo journalctl -u anthropic-proxy -n 20 --no-pager
```

Two things decide which configuration a supervised proxy actually uses, and neither is
visible from the `.env` on disk:

- **Working directory.** `.env` is read relative to the process's current directory, so
  the unit needs `WorkingDirectory=/home/gustavo/anthropic-proxy` (or an explicit
  `EnvironmentFile=` pointing at the file).
- **Environment variables outrank the file.** Inline `Environment=` lines in the unit beat
  anything in `.env`, silently.

Check what the running process really has, rather than inferring it:

```bash
systemctl cat anthropic-proxy
sudo tr '\0' '\n' < /proc/$(systemctl show -p MainPID --value anthropic-proxy)/environ | grep ANTHROPIC_PROXY
```

`./scripts/diagnose-backend.sh` performs both of these checks automatically and warns when
the file you edited is not the configuration in force.

## 7. Verify the whole path before trusting it

`diagnose-backend.sh` checks the model server. This checks the assembled system the way
Claude Code will actually use it:

```bash
./scripts/verify-claude-code.py --url http://localhost:8787
```

It drives the proxy through a realistic Claude Code workload -- full system prompt, real
tool schemas, streaming SSE, and a complete tool-result round trip -- and reports eight
checks. The ones that matter most:

- **Tool calling.** Does the model emit a well-formed `tool_use` block with non-empty
  arguments naming a tool that was actually offered? A model that fails here will never
  take an action in Claude Code, no matter how good its prose is.
- **Tool-result round trip.** Fed a tool result, does the model use it in its answer?
  This is the agent loop; if it fails, every task stalls after the first step.
- **Multi-turn memory.** Can the model recall a fact from earlier in the conversation?
  Failure here means history is being lost between the client and the model.
- **Deployed version.** Does the running binary match the checked-out source? Under a
  service manager, rebuilding does not replace the running process, so a fix that is
  merely undeployed looks exactly like a fix that does not work. This check runs first for
  that reason: treat any other failure as unreliable until it passes.

Run it after every model swap and after any change to `.env`. It is the fastest way to
tell a model problem from a configuration problem.

A single run is not enough to judge a model. Sampling makes behaviour probabilistic, so a
check can pass once and still fail regularly in use. Measure a rate instead:

```bash
./scripts/verify-claude-code.py --repeat 10
```

Anything below 100% on **Tool calling** or **Tool-result round trip** means intermittent
failures in real work, because a single Claude Code turn needs both to succeed and a task
chains many turns. Two checks at 80% and 25% give roughly a one-in-five chance of a clean
two-step turn.

Reliability on these two checks degrades as more tools are offered, and Claude Code offers
around fifteen. A model measured against the two tools this script uses will do worse in
practice, not better.

When a check fails, `./scripts/repro-tool-loop.sh` narrows it down: it sends ten variants
of the same tool-result conversation directly to the model server, each differing by one
field, so whichever one succeeds names the cause. Two real bugs were found this way that
both looked like "the model is too small" from the outside -- a missing `content` key
causing an upstream 500, and an omitted `tool_choice` making the model replay its previous
tool call instead of answering. Neither was a capability problem.

To exercise the proxy without a GPU -- useful when changing proxy settings, or to see what
a misconfigured server looks like -- run the bundled mock:

```bash
# Terminal 1: a backend that imitates a server started WITHOUT the right parsers.
./scripts/mock-backend.py --mode bad --port 39000

# Terminal 2:
ANTHROPIC_PROXY_UPSTREAM_URL=http://127.0.0.1:39000/v1/chat/completions \
ANTHROPIC_PROXY_DEFAULT_MODEL=mock-qwen ./anthropic-proxy serve

# Terminal 3:
./scripts/verify-claude-code.py
```

All eight checks still pass against `--mode bad`, because the proxy strips the leaked
reasoning and recovers the tool calls from the text channel. That is the safety net
working; fix the server flags anyway, since the net costs quality and latency.

## Troubleshooting

| Symptom | Cause | Fix |
| --- | --- | --- |
| Model never calls tools | No `--tool-call-parser`, or `TOOL_FORMAT=xml` | Add the parser flag; set `TOOL_FORMAT=native` |
| Raw `<tool_call>` or `<function=` markup in output | Wrong tool-call parser for the model | Match the parser to the model family |
| `<think>` text in your terminal | No `--reasoning-parser` | Keep `STRIP_REASONING=1`; add the server flag |
| Model forgets earlier turns | Server context window smaller than the transcript | Raise `--context-length`; set `CONTEXT_WINDOW` to match |
| Repeats itself, ignores corrections | Temperature too high (client sends 1) or exactly 0 | Use the sampling block in `.env.example` |
| Upstream 400 partway into a session | `max_tokens` plus prompt exceeds the window | Set `CONTEXT_WINDOW` and `MAX_OUTPUT_TOKENS` |
| Tool runs with no arguments | Malformed JSON arguments from the model | Already repaired by the proxy; check logs for `discarded malformed tool call` |
| Model repeats its tool call as fenced JSON instead of using the result | `tool_choice` absent from the request | Fixed in the proxy: `tool_choice` now defaults to `"auto"` whenever tools are present |
| Upstream 500 only on turns that replay a tool call | Assistant message sent with no `content` key | Fixed in the proxy: `content` is always sent, even alongside `tool_calls` |
| One GPU full, one idle | Missing `--tp 2` | Add `--tp 2` (plus `--enable-expert-parallel` for MoE models) |
| Container exits 125, `unsatisfied condition: cuda>=NN` | Image needs a newer CUDA than the driver provides | Pin a tag whose `NVIDIA_REQUIRE_CUDA` your driver satisfies |
| `expected scalar type Half but found BFloat16` at graph capture | AWQ Marlin kernels need fp16 | Add `--dtype float16` |
| `unrecognized arguments: --flag` | Flag renamed between SGLang versions | Check `--help` in the exact image before writing the unit |
| Long requests fail although the server started | `--context-length` exceeds the allocated KV cache | Set it below the `KV Cache is allocated. #tokens:` figure |
| `peer access is not supported between these two devices` | No NVLink; traffic goes over PCIe | Harmless warning; `--disable-custom-all-reduce` silences it |
| vLLM OOMs at `_dummy_sampler_run` after graph capture | `--gpu-memory-utilization` left no room for the logits all-gather | Lower it to 0.85 and cap `--max-num-seqs`; the KV cache usually has room to spare |
| Every current inference image refuses to start | Driver too old for the image's CUDA | Check `nvidia-smi` against the image's `NVIDIA_REQUIRE_CUDA`; consider upgrading the driver rather than pinning ever-older images |
| Service restarts forever with no useful output | `Restart=always` looping a startup failure | `systemctl stop` first, then read `journalctl -u <unit> -n 50` |
| A fix that clearly landed still does not work | Service still running the old binary | `make build && sudo systemctl restart anthropic-proxy`; the Deployed version check catches this |
| Every response is preceded by a few seconds of delay | `localhost` in the upstream URL resolving to IPv6 first | Use `127.0.0.1`; these servers bind IPv4 only |
| Client shows a 502 after a long stall | Model server not running | `systemctl status qwen-sglang`; the proxy reports upstream failures verbatim |
| Model forgets things although the window is set | `CLIENT_CONTEXT_WINDOW` unset, so the client never compacts | Set it to the window the client assumes, normally 200000 |
| Turn fails whenever the model server restarts | Retries disabled | `ANTHROPIC_PROXY_UPSTREAM_RETRIES=2` (the default) |
| Pasting a screenshot fails the request | Text-only model sent an image part | `ANTHROPIC_PROXY_DROP_IMAGES=1` |

Run the proxy with `ANTHROPIC_PROXY_LOG_LEVEL=debug` while bringing up a new model. It
logs the resolved upstream model, tool count, and any history trimming for each request.
