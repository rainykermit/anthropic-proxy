#!/usr/bin/env python3
"""Mock OpenAI-compatible backend that imitates a Qwen server.

--mode good : behaves like a server started with the correct tool-call and reasoning
              parsers (structured tool_calls, reasoning in its own field).
--mode bad  : behaves like a server started WITHOUT those parsers -- reasoning inline in
              <think> tags and tool calls emitted as literal <tool_call> text. This is the
              misconfiguration the proxy is meant to repair.

It answers from the conversation it is given, so a wrong answer means the proxy mangled
the history rather than that the mock is being unhelpful.
"""
import argparse, json, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MODE = "good"
MODEL = "mock-qwen"


def decide(messages, has_tools):
    """Return (text, tool_call or None) based on the conversation received."""
    blob = json.dumps(messages)
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            c = m.get("content")
            last_user = c if isinstance(c, str) else json.dumps(c)
            break

    # Answer only if the tool result actually arrived in the transcript.
    if "biggus-machina" in blob:
        return "The file /etc/hostname contains biggus-machina.", None
    # Answer only if the earlier turn naming the codename survived conversion.
    if "codename" in last_user.lower():
        return ("Vermilion" if "Vermilion" in blob else "I don't have that information."), None
    if "/etc/hostname" in last_user and has_tools:
        return "I'll read that file.", {"name": "read_file", "arguments": {"path": "/etc/hostname"}}
    if "ready" in last_user.lower():
        return "ready", None
    if "1 to 5" in last_user:
        return "1 2 3 4 5", None
    return "Acknowledged.", None


def sse(handler, obj):
    handler.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
    handler.wfile.flush()


def chunk(delta, finish=None, usage=None):
    c = {"id": "chatcmpl-mock", "model": MODEL,
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    if usage:
        c["usage"] = usage
    return c


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.endswith("/models"):
            self._json({"object": "list", "data": [{"id": MODEL, "object": "model"}]})
        else:
            self.send_error(404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        messages = body.get("messages", [])
        has_tools = bool(body.get("tools"))
        text, tool = decide(messages, has_tools)
        usage = {"prompt_tokens": 1200, "completion_tokens": 20, "total_tokens": 1220}

        if body.get("stream"):
            self._sse_headers()
            if MODE == "bad":
                # Reasoning leaks inline, split across chunks the way a real stream does.
                for part in ["<th", "ink>The user wants a file. I should ", "use read_file.</think>"]:
                    sse(self, chunk({"content": part}))
                    time.sleep(0.005)
            else:
                sse(self, chunk({"reasoning_content": "Deciding which tool to use."}))

            for word in text.split(" "):
                sse(self, chunk({"content": word + " "}))
                time.sleep(0.005)

            if tool:
                if MODE == "bad":
                    # Tool call arrives as plain text, split mid-marker.
                    raw = f'<tool_call>\n{{"name": "{tool["name"]}", "arguments": {json.dumps(tool["arguments"])}}}\n</tool_call>'
                    for i in range(0, len(raw), 17):
                        sse(self, chunk({"content": raw[i:i + 17]}))
                        time.sleep(0.005)
                    sse(self, chunk({}, "stop", usage))
                else:
                    sse(self, chunk({"tool_calls": [{
                        "index": 0, "id": "call_mock", "type": "function",
                        "function": {"name": tool["name"], "arguments": json.dumps(tool["arguments"])},
                    }]}))
                    sse(self, chunk({}, "tool_calls", usage))
            else:
                sse(self, chunk({}, "stop", usage))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            return

        msg = {"role": "assistant", "content": text}
        finish = "stop"
        if tool:
            if MODE == "bad":
                msg["content"] = f'<think>reasoning</think>{text}<tool_call>{{"name": "{tool["name"]}", "arguments": {json.dumps(tool["arguments"])}}}</tool_call>'
            else:
                msg["tool_calls"] = [{"id": "call_mock", "type": "function",
                                      "function": {"name": tool["name"], "arguments": json.dumps(tool["arguments"])}}]
                finish = "tool_calls"
        self._json({"id": "chatcmpl-mock", "model": MODEL, "usage": usage,
                    "choices": [{"index": 0, "message": msg, "finish_reason": finish}]})

    def _json(self, obj):
        raw = json.dumps(obj).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _sse_headers(self):
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["good", "bad"], default="good")
    ap.add_argument("--port", type=int, default=39000)
    a = ap.parse_args()
    MODE = a.mode
    print(f"mock backend ({a.mode}) on :{a.port}", file=sys.stderr)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
