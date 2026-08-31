#!/usr/bin/env python3
"""Conformance check for an anthropic-proxy deployment.

Drives the proxy the way Claude Code actually does -- a large system prompt, real tool
schemas, streaming SSE, and a full tool-result round trip -- and reports which behaviours
work. Use it after swapping the upstream model to find out whether the new model can
sustain an agent loop, instead of discovering it mid-session.

Standard library only. Usage:

    ./scripts/verify-claude-code.py [--url http://localhost:8787] [--key KEY] [--verbose]
"""

import argparse
import json
import subprocess
import sys
import urllib.error
import urllib.request

# Abbreviated stand-in for the Claude Code system prompt. The point is to make the model
# work under a realistic instruction load, not to reproduce the text exactly.
# A Claude Code-shaped system prompt. Size matters: the model behaves differently under a
# few hundred characters of instruction than under the several thousand a real agent sends,
# and a check that passes on the small version predicts nothing about the large one.
SYSTEM_PROMPT = """You are Claude Code, Anthropic's official CLI for Claude. You are an
interactive agent that helps users with software engineering tasks.

# Harness
- Text you output outside of tool use is displayed to the user as Github-flavored markdown.
- Tools run behind a user-selected permission mode; a denied call means the user declined it.
- Prefer the dedicated file/search tools over shell commands when one fits.
- Reference code as file_path:line_number.

# Delivering work
Do ordinary work as asked, acting on the actual request rather than on speculation about
what lies behind it. The requested scope is the deliverable. Interpret ambiguity the way a
careful colleague would: make routine judgment calls yourself, and check in only when
different readings would lead to materially different work. Finish the whole task, not just
the easy parts. Report completion only when fully done.

# Tone and formatting
Keep responses concise. Avoid unnecessary preamble or postamble. Do not add explanations
unless the user asks for them. When you run a non-trivial bash command, explain what it
does and why you are running it, especially when it changes the user's system.

# Following conventions
When making changes to files, first understand the file's code conventions. Mimic code
style, use existing libraries and utilities, and follow existing patterns.
- NEVER assume that a given library is available, even if it is well known. Whenever you
  write code that uses a library, first check that this codebase already uses it.
- When you create a new component, first look at existing components to see how they are
  written, then consider framework choice, naming conventions, and typing.
- Always follow security best practices. Never introduce code that exposes or logs secrets.

# Task management
Use the TodoWrite tool to plan and track tasks. Mark todos as completed as soon as you are
done with each one; do not batch completions.

# Tool usage policy
- Use specialized tools instead of bash commands when possible. This improves reliability.
- NEVER use bash commands like find, grep, cat, head or tail unless no specialized tool
  exists for the job.
- When making multiple independent tool calls, make them in the same block.

# Environment
Working directory: /home/user/project
Is directory a git repo: Yes
Platform: linux
Today's date: 2026-08-31
"""


def _tool(name, desc, props, required):
    return {"name": name, "description": desc,
            "input_schema": {"type": "object", "properties": props, "required": required}}


# Fifteen tools with full descriptions, matching the scale Claude Code actually sends.
# Reliability degrades as more tools compete for the model's attention, so a two-tool
# fixture systematically overstates how well a model will hold up in real use.
TOOLS = [
    _tool("Bash", "Executes a bash command and returns its output.\n\n- Working directory persists between calls, but prefer absolute paths.\n- Command output is displayed to you, not reliably to the user.\n- `timeout` is in milliseconds: default 120000, max 600000.\n- Commit or push only when the user asks.",
          {"command": {"type": "string", "description": "The command to execute"},
           "description": {"type": "string", "description": "Clear, concise description of what this command does"},
           "timeout": {"type": "number", "description": "Optional timeout in milliseconds"}}, ["command"]),
    _tool("Read", "Reads a file from the local filesystem.\n\n- `file_path` must be an absolute path.\n- Reads up to 2000 lines by default.\n- Results are returned using cat -n format, with line numbers starting at 1.\n- Do NOT re-read a file you just edited to verify.",
          {"file_path": {"type": "string", "description": "The absolute path to the file to read"},
           "offset": {"type": "integer", "description": "The line number to start reading from"},
           "limit": {"type": "integer", "description": "The number of lines to read"}}, ["file_path"]),
    _tool("Edit", "Performs exact string replacement in a file.\n\n- You must Read the file in this conversation before editing, or the call will fail.\n- `old_string` must match the file exactly, including indentation, and be unique.",
          {"file_path": {"type": "string", "description": "The absolute path to modify"},
           "old_string": {"type": "string", "description": "The text to replace"},
           "new_string": {"type": "string", "description": "The text to replace it with"},
           "replace_all": {"type": "boolean", "description": "Replace all occurrences"}}, ["file_path", "old_string", "new_string"]),
    _tool("Write", "Writes a file to the local filesystem, overwriting if one exists. Overwriting an existing file you have not Read will fail. For partial changes, use Edit instead.",
          {"file_path": {"type": "string", "description": "The absolute path to write"},
           "content": {"type": "string", "description": "The content to write"}}, ["file_path", "content"]),
    _tool("Glob", "Fast file pattern matching that works with any codebase size. Supports patterns like '**/*.js'. Returns matching paths sorted by modification time.",
          {"pattern": {"type": "string", "description": "The glob pattern to match against"},
           "path": {"type": "string", "description": "The directory to search in"}}, ["pattern"]),
    _tool("Grep", "A powerful search tool built on ripgrep. Supports full regex syntax, file filtering, and several output modes. Always use this instead of invoking grep through Bash.",
          {"pattern": {"type": "string", "description": "The regular expression to search for"},
           "path": {"type": "string", "description": "File or directory to search in"},
           "glob": {"type": "string", "description": "Glob pattern to filter files"},
           "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]}}, ["pattern"]),
    _tool("TodoWrite", "Create and manage a structured task list for the current work session. This tracks progress and gives the user visibility into what you are doing.",
          {"todos": {"type": "array", "description": "The updated todo list",
                     "items": {"type": "object", "properties": {
                         "content": {"type": "string"},
                         "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                         "activeForm": {"type": "string"}}}}}, ["todos"]),
    _tool("WebFetch", "Fetches a URL, converts the page to markdown, and answers a prompt against it. Fails on authenticated URLs. Responses are cached for 15 minutes per URL.",
          {"url": {"type": "string", "description": "The URL to fetch"},
           "prompt": {"type": "string", "description": "The prompt to run on the content"}}, ["url", "prompt"]),
    _tool("WebSearch", "Search the web. Returns result blocks with titles and URLs. Use allowed_domains and blocked_domains to filter.",
          {"query": {"type": "string", "description": "The search query"},
           "allowed_domains": {"type": "array", "items": {"type": "string"}}}, ["query"]),
    _tool("Task", "Launch a new agent to handle complex, multi-step tasks. Do not spawn agents unless the user asks.",
          {"description": {"type": "string", "description": "A short 3-5 word description"},
           "prompt": {"type": "string", "description": "The task for the agent"},
           "subagent_type": {"type": "string", "description": "Which agent type to use"}}, ["description", "prompt"]),
    _tool("NotebookEdit", "Replaces the contents of a specific cell in a Jupyter notebook. Use insert to add a cell, delete to remove one.",
          {"notebook_path": {"type": "string"}, "cell_id": {"type": "string"},
           "new_source": {"type": "string"},
           "edit_mode": {"type": "string", "enum": ["replace", "insert", "delete"]}}, ["notebook_path", "new_source"]),
    _tool("BashOutput", "Retrieves output from a running or completed background bash shell. Returns only new output since the last check.",
          {"bash_id": {"type": "string", "description": "The background shell ID"},
           "filter": {"type": "string", "description": "Optional regex to filter lines"}}, ["bash_id"]),
    _tool("KillShell", "Kills a running background bash shell by its ID.",
          {"shell_id": {"type": "string", "description": "The shell ID to kill"}}, ["shell_id"]),
    _tool("SlashCommand", "Execute a slash command within the main conversation.",
          {"command": {"type": "string", "description": "The command with its arguments"}}, ["command"]),
    _tool("AskUserQuestion", "Use only when blocked on a decision that is genuinely the user's to make.",
          {"questions": {"type": "array", "items": {"type": "object", "properties": {
              "question": {"type": "string"}, "header": {"type": "string"}}}}}, ["questions"]),
]

# Plausible output per tool, so the second turn sees a coherent transcript. A result that
# does not answer the question makes the model reasonably call another tool, which would
# be scored as a failure that is really a fixture defect.
TOOL_RESULTS = {
    "Bash": "/home/user/project",
    "Read": "biggus-machina",
    "Glob": "main.go\ninternal/proxy/proxy.go",
    "Grep": "internal/proxy/stream.go:42: // TODO",
}
DEFAULT_TOOL_RESULT = "biggus-machina"



# Markup that must never reach the client as assistant text.
LEAK_MARKERS = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<function=", "<tool_code"]


class Result:
    """One named check with a pass/fail verdict and optional detail lines."""

    def __init__(self, name):
        self.name = name
        self.ok = True
        self.detail = []
        self.skipped = False

    def fail(self, msg):
        self.ok = False
        self.detail.append(msg)

    def note(self, msg):
        self.detail.append(msg)

    def skip(self, msg):
        self.skipped = True
        self.detail.append(msg)


class Client:
    def __init__(self, base_url, api_key, timeout, verbose):
        self.base = base_url.rstrip("/")
        self.key = api_key
        self.timeout = timeout
        self.verbose = verbose

    def _request(self, path, payload=None, method="GET"):
        url = self.base + path
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(url, data=data, method=method)
        req.add_header("content-type", "application/json")
        req.add_header("x-api-key", self.key)
        req.add_header("anthropic-version", "2023-06-01")
        return urllib.request.urlopen(req, timeout=self.timeout)

    def get(self, path):
        with self._request(path) as resp:
            body = resp.read().decode()
        return resp.status, body

    def post(self, path, payload):
        with self._request(path, payload, "POST") as resp:
            body = resp.read().decode()
        return resp.status, body

    def stream(self, payload):
        """POST a streaming request and return the parsed (event, data) pairs."""
        payload = dict(payload, stream=True)
        events = []
        with self._request("/v1/messages", payload, "POST") as resp:
            event = None
            for raw in resp:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event:"):
                    event = line.split(":", 1)[1].strip()
                elif line.startswith("data:"):
                    chunk = line.split(":", 1)[1].strip()
                    if chunk and chunk != "[DONE]":
                        try:
                            events.append((event, json.loads(chunk)))
                        except json.JSONDecodeError:
                            events.append((event, {"_unparsed": chunk}))
        if self.verbose:
            for ev, data in events:
                print(f"    {ev}: {json.dumps(data)[:160]}", file=sys.stderr)
        return events


def collect(events):
    """Reduce a stream into the assistant text, tool calls, and terminal stop reason."""
    text_parts, thinking_parts = [], []
    tools, blocks = {}, {}
    stop_reason = None

    for event, data in events:
        if event == "content_block_start":
            idx = data.get("index")
            block = data.get("content_block", {})
            blocks[idx] = block.get("type")
            if block.get("type") == "tool_use":
                tools[idx] = {"name": block.get("name"), "id": block.get("id"), "args": ""}
        elif event == "content_block_delta":
            idx = data.get("index")
            delta = data.get("delta", {})
            if delta.get("type") == "text_delta":
                text_parts.append(delta.get("text", ""))
            elif delta.get("type") == "thinking_delta":
                thinking_parts.append(delta.get("thinking", ""))
            elif delta.get("type") == "input_json_delta" and idx in tools:
                tools[idx]["args"] += delta.get("partial_json", "")
        elif event == "message_delta":
            stop_reason = data.get("delta", {}).get("stop_reason", stop_reason)

    return {
        "text": "".join(text_parts),
        "thinking": "".join(thinking_parts),
        "tools": [tools[i] for i in sorted(tools)],
        "stop_reason": stop_reason,
        "events": [e for e, _ in events],
    }


def check_leaks(result, text, label):
    for marker in LEAK_MARKERS:
        if marker in text:
            result.fail(f"{label} contains raw {marker!r} -- internal markup is reaching the client")


def check_health(client):
    r = Result("Proxy reachable")
    try:
        status, body = client.get("/health")
        if status != 200:
            r.fail(f"/health returned HTTP {status}")
        else:
            r.note(f"/health -> {body.strip()}")
    except urllib.error.HTTPError as e:
        r.fail(f"/health returned HTTP {e.code}: {e.read().decode()[:200]}")
    except Exception as e:
        r.fail(f"cannot reach {client.base}: {e}")
    return r


def check_deployed_version(client):
    """Compare the running binary's version against the checked-out source.

    The proxy is normally run as a supervised service, where rebuilding does not replace
    the running process. Without this check, "the fix does not work" and "the fix was
    never deployed" are indistinguishable from the outside, and the second is far more
    common.
    """
    r = Result("Deployed version")
    try:
        status, body = client.get("/")
        running = json.loads(body).get("version", "")
    except Exception as e:
        r.fail(f"could not read the running version: {e}")
        return r

    if not running:
        r.fail("this build predates runtime version reporting; rebuild and restart the service")
        return r
    r.note(f"running: {running}")

    try:
        expected = subprocess.run(
            ["git", "describe", "--tags", "--always", "--dirty"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
    except Exception:
        expected = ""

    if not expected:
        r.note("not run from a git checkout, so freshness could not be confirmed")
        return r

    if commit_of(running) == commit_of(expected):
        r.note("matches the checked-out source")
        if expected.endswith("-dirty"):
            r.note("this checkout has uncommitted changes, which are not in the running build")
        return r

    r.fail(f"the running binary is {running} but this checkout is {expected}")
    r.note("rebuild and restart: make build && sudo systemctl restart anthropic-proxy")
    return r


def commit_of(describe):
    """Extract the commit hash from a `git describe --tags --always --dirty` string.

    Compare on the commit alone. The surrounding text depends on state that differs
    legitimately between machines: the same commit reads as "v1.1.0-11-gd9ad383" where the
    tags have been fetched and bare "d9ad383" where they have not, and a "-dirty" suffix
    appears whenever the working tree has edits. Comparing whole strings reports identical
    code as a mismatch.
    """
    if not describe:
        return ""
    cleaned = describe[: -len("-dirty")] if describe.endswith("-dirty") else describe
    tail = cleaned.split("-")[-1]
    if tail.startswith("g") and len(tail) > 1 and all(c in "0123456789abcdef" for c in tail[1:]):
        tail = tail[1:]
    return tail


def check_models(client):
    r = Result("Model discovery")
    try:
        status, body = client.get("/v1/models")
        models = json.loads(body).get("data", [])
        if not models:
            r.fail("/v1/models returned no models; Claude Code model discovery will fail")
        else:
            r.note("advertised: " + ", ".join(m.get("id", "?") for m in models[:5]))
    except Exception as e:
        r.fail(f"/v1/models failed: {e}")
    return r


def check_non_streaming(client, model):
    r = Result("Non-streaming reply")
    try:
        status, body = client.post("/v1/messages", {
            "model": model,
            "max_tokens": 128,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": "Reply with exactly the word: ready"}],
        })
        data = json.loads(body)
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        if not text.strip():
            r.fail("no text content returned")
        check_leaks(r, text, "response")
        r.note(f"stop_reason={data.get('stop_reason')} text={text.strip()[:80]!r}")
        usage = data.get("usage", {})
        if usage.get("input_tokens", 0) <= 0:
            r.fail("usage.input_tokens is zero; Claude Code's context meter will be wrong")
    except urllib.error.HTTPError as e:
        r.fail(f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        r.fail(str(e))
    return r


def check_streaming(client, model):
    r = Result("Streaming protocol")
    try:
        events = client.stream({
            "model": model,
            "max_tokens": 128,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": "Count from 1 to 5, separated by spaces."}],
        })
        got = collect(events)

        for required in ["message_start", "content_block_start", "content_block_delta",
                         "content_block_stop", "message_delta", "message_stop"]:
            if required not in got["events"]:
                r.fail(f"missing required SSE event {required!r}")

        if not got["text"].strip():
            r.fail("stream produced no text")
        check_leaks(r, got["text"], "streamed text")
        r.note(f"{len(events)} events, stop_reason={got['stop_reason']}, text={got['text'].strip()[:60]!r}")
    except urllib.error.HTTPError as e:
        r.fail(f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        r.fail(str(e))
    return r


def check_tool_call(client, model):
    """The decisive check: can the model be driven to emit a well-formed tool call?"""
    r = Result("Tool calling")
    try:
        events = client.stream({
            "model": model,
            "max_tokens": 512,
            "system": SYSTEM_PROMPT,
            "tools": TOOLS,
            "messages": [{"role": "user", "content": "What is in the file /etc/hostname?"}],
        })
        got = collect(events)
        check_leaks(r, got["text"], "assistant text")

        if not got["tools"]:
            r.fail("model produced no tool_use block -- it will never take an action in Claude Code")
            if got["text"]:
                r.note(f"it replied with text instead: {got['text'].strip()[:160]!r}")
            return r, None

        call = got["tools"][0]
        r.note(f"called {call['name']!r} with {call['args'][:120]}")

        if call["name"] not in {t["name"] for t in TOOLS}:
            r.fail(f"invented a tool name {call['name']!r} that was never offered")
        try:
            args = json.loads(call["args"]) if call["args"] else {}
        except json.JSONDecodeError:
            r.fail(f"tool arguments are not valid JSON: {call['args'][:160]!r}")
            return r, None
        if not isinstance(args, dict) or not args:
            r.fail("tool called with empty arguments -- the tool would run with nothing to act on")
        if got["stop_reason"] != "tool_use":
            r.fail(f"stop_reason is {got['stop_reason']!r}, expected 'tool_use'")
        return r, call
    except urllib.error.HTTPError as e:
        r.fail(f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        r.fail(str(e))
    return r, None


def check_tool_result_loop(client, model, call):
    """Feed back the result of the call the model actually made -- the core agent loop.

    The replayed transcript must be coherent: the tool named, its arguments, and the result
    all have to belong together. Answering a "read this file" call with a directory listing
    makes the model reasonably call another tool, which would score as a failure that is
    really a defect in the test.
    """
    r = Result("Tool-result round trip")
    if not call:
        r.skip("skipped: no tool call was produced to answer")
        return r
    try:
        args = json.loads(call["args"]) if call["args"] else {}
    except json.JSONDecodeError:
        r.skip("skipped: the tool call's arguments were not valid JSON")
        return r

    result = TOOL_RESULTS.get(call["name"], DEFAULT_TOOL_RESULT)
    try:
        events = client.stream({
            "model": model,
            "max_tokens": 512,
            "system": SYSTEM_PROMPT,
            "tools": TOOLS,
            "messages": [
                {"role": "user", "content": "What is in the file /etc/hostname?"},
                {"role": "assistant", "content": [{
                    "type": "tool_use", "id": call["id"], "name": call["name"], "input": args,
                }]},
                {"role": "user", "content": [{
                    "type": "tool_result", "tool_use_id": call["id"], "content": result,
                }]},
            ],
        })
        got = collect(events)
        check_leaks(r, got["text"], "assistant text")

        marker = result.splitlines()[0][:12].lower()
        if marker in got["text"].lower():
            r.note(f"answered from the result: {got['text'].strip()[:110]!r}")
            return r

        if got["tools"]:
            r.fail(f"called {[t['name'] for t in got['tools']]} again instead of answering "
                   f"from the {call['name']} result it was given")
        else:
            r.fail("the model did not use the tool result in its answer")
            r.note(f"it said: {got['text'].strip()[:160]!r}")
    except urllib.error.HTTPError as e:
        r.fail(f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        r.fail(str(e))
    return r


def check_multi_turn_memory(client, model):
    """Confirm earlier turns survive conversion -- the 'it forgot everything' symptom."""
    r = Result("Multi-turn memory")
    try:
        events = client.stream({
            "model": model,
            "max_tokens": 256,
            "system": SYSTEM_PROMPT,
            "messages": [
                {"role": "user", "content": "My project's codename is Vermilion. Acknowledge briefly."},
                {"role": "assistant", "content": "Ok"},
                {"role": "user", "content": "Tell me a fact about the sky in one sentence."},
                {"role": "assistant", "content": "The sky appears blue because of Rayleigh scattering."},
                {"role": "user", "content": "What is my project's codename? Reply with just the name."},
            ],
        })
        got = collect(events)
        if "vermilion" not in got["text"].lower():
            r.fail("the model could not recall a fact from earlier in the conversation")
            r.note(f"it said: {got['text'].strip()[:160]!r}")
        else:
            r.note(f"recalled correctly: {got['text'].strip()[:80]!r}")
    except urllib.error.HTTPError as e:
        r.fail(f"HTTP {e.code}: {e.read().decode()[:300]}")
    except Exception as e:
        r.fail(str(e))
    return r


def check_context_budget(client):
    """Check that the proxy's context settings are coherent with each other.

    A window that is configured but not advertised to the client is the failure that looks
    like the model forgetting things: the client keeps sending a transcript sized for a
    much larger window, and the proxy quietly drops the oldest turns to make it fit.
    """
    r = Result("Context budget")
    try:
        status, body = client.get("/")
        cfg = json.loads(body)
    except Exception as e:
        r.fail(f"could not read proxy configuration: {e}")
        return r

    window = cfg.get("context_window", 0)
    client_window = cfg.get("client_context_window", 0)
    reserve = cfg.get("context_reserve", 0)
    max_out = cfg.get("max_output_tokens", 0)
    scale = cfg.get("token_report_scale", 1)

    if not window:
        r.fail("context_window is not set; long sessions will fail upstream once the "
               "transcript outgrows the model")
        return r
    r.note(f"model window {window}, reserve {reserve}, max output {max_out}")

    if not client_window:
        r.fail("client_context_window is not set: the client budgets against the window it "
               "assumes, so it never compacts and history is trimmed without it knowing")
    elif scale and scale > 1:
        r.note(f"reporting tokens at {scale:.2f}x so the client compacts near {window} real tokens")

    if max_out and reserve and max_out > window:
        r.fail(f"max_output_tokens ({max_out}) exceeds the whole context window ({window})")
    if reserve >= window:
        r.fail(f"context_reserve ({reserve}) leaves no room for a prompt in a {window} window")
    return r


def check_token_counting(client, model):
    r = Result("Token counting")
    try:
        status, body = client.post("/v1/messages/count_tokens", {
            "model": model,
            "system": SYSTEM_PROMPT,
            "tools": TOOLS,
            "messages": [{"role": "user", "content": "hello"}],
        })
        n = json.loads(body).get("input_tokens", 0)
        if n <= 0:
            r.fail("count_tokens returned zero; Claude Code's auto-compaction will misfire")
        else:
            r.note(f"{n} tokens for the system prompt plus {len(TOOLS)} tool schemas")
    except Exception as e:
        r.fail(f"count_tokens failed: {e}")
    return r


def main():
    ap = argparse.ArgumentParser(description="Verify an anthropic-proxy deployment can sustain Claude Code.")
    ap.add_argument("--url", default="http://localhost:8787", help="proxy base URL")
    ap.add_argument("--key", default="anything", help="value for x-api-key (ANTHROPIC_PROXY_CLIENT_KEY if set)")
    ap.add_argument("--model", default="claude-sonnet-4-6", help="Anthropic-visible model to request")
    ap.add_argument("--timeout", type=float, default=180.0, help="per-request timeout in seconds")
    ap.add_argument("--verbose", action="store_true", help="dump every SSE event")
    ap.add_argument("--repeat", type=int, default=1, metavar="N",
                    help="run the suite N times and report a pass rate per check. Model "
                         "behaviour is sampled, so a single run cannot distinguish a "
                         "reliable model from one that happens to succeed this time.")
    args = ap.parse_args()

    client = Client(args.url, args.key, args.timeout, args.verbose)

    print(f"Verifying {args.url} with model {args.model}\n")

    if args.repeat > 1:
        return report_rates(client, args)

    results = run_suite(client, args)
    if results is None:
        return 1
    return report(results)


def run_suite(client, args):
    """Run every check once. Returns None if the proxy is unreachable."""
    health = check_health(client)
    if not health.ok:
        report([health])
        return None

    results = [health, check_deployed_version(client), check_models(client)]
    results.append(check_non_streaming(client, args.model))
    results.append(check_streaming(client, args.model))

    tool_result, call = check_tool_call(client, args.model)
    results.append(tool_result)
    results.append(check_tool_result_loop(client, args.model, call))
    results.append(check_multi_turn_memory(client, args.model))
    results.append(check_token_counting(client, args.model))
    results.append(check_context_budget(client))
    return results


def report_rates(client, args):
    """Run the suite repeatedly and report how often each check passes.

    Sampling makes model behaviour probabilistic, so a check that passes once may still
    fail regularly in real use. A pass rate distinguishes a model that works from one that
    merely worked this time, which is the difference that decides whether a model is
    usable for agent work.
    """
    order, passes, totals, failures = [], {}, {}, {}

    for i in range(args.repeat):
        results = run_suite(client, args)
        if results is None:
            return 1
        for r in results:
            if r.name not in totals:
                order.append(r.name)
                passes[r.name] = totals[r.name] = 0
                failures[r.name] = []
            if r.skipped:
                continue
            totals[r.name] += 1
            if r.ok:
                passes[r.name] += 1
            elif len(failures[r.name]) < 2:
                failures[r.name].extend(r.detail[:1])
        print(f"  run {i + 1} of {args.repeat} complete", file=sys.stderr)

    print()
    flaky = 0
    for name in order:
        total = totals[name]
        if total == 0:
            print(f"[SKIP] {name}")
            continue
        ok = passes[name]
        rate = 100.0 * ok / total
        mark = "PASS" if ok == total else ("FAIL" if ok == 0 else "FLAKY")
        if ok != total:
            flaky += 1
        print(f"[{mark}] {name}: {ok}/{total} ({rate:.0f}%)")
        for line in failures[name]:
            print(f"       {line}")

    print()
    if flaky:
        print(f"{flaky} check(s) did not pass every run.")
        print("A check that passes only sometimes will fail intermittently in real use.")
    else:
        print(f"All checks passed on every one of {args.repeat} runs.")
    return 1 if flaky else 0


def report(results):
    failed = 0
    for r in results:
        if r.skipped:
            mark = "SKIP"
        elif r.ok:
            mark = "PASS"
        else:
            mark = "FAIL"
            failed += 1
        print(f"[{mark}] {r.name}")
        for line in r.detail:
            print(f"       {line}")

    print()
    if failed:
        print(f"{failed} of {len(results)} checks failed.")
        print("See docs/guides/qwen-sglang.md for the symptom-to-cause table.")
    else:
        print(f"All {len(results)} checks passed. This model can drive Claude Code.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
