"""Fake llama-server for testing the harness without a model.

Replays each task's ground-truth calls as OpenAI tool calls, so a correct harness
must score every session as a success. --mode wrong corrupts string arguments in
turn 1 (state/response mismatch). --mode noisy also injects a malformed call,
an unknown tool and a schema error, to exercise the validity metrics.

  python tests/mock_server.py --bfcl-root <path> --port 8099 [--mode gt|noisy|silent|wrong]
"""

import argparse
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import bfcl_env as env  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--bfcl-root", required=True)
ap.add_argument("--port", type=int, default=8099)
ap.add_argument("--mode", default="gt", choices=["gt", "noisy", "silent", "wrong"])
ap.add_argument("--extra-tasks", nargs="*", default=[], help="also serve our own tasks (data/long_tasks.jsonl, data/demo_tasks.jsonl)")
A = ap.parse_args()

BF = env.BFCL(A.bfcl_root)
TASKS = BF.load_tasks()
if A.extra_tasks:
    from harness.run import load_extra_tasks
    for f in A.extra_tasks:
        TASKS.update(load_extra_tasks(f))
BY_FIRST = {t.turns[0][0]["content"]: t for t in TASKS.values() if t.turns and t.turns[0]}


def plan_for(task):
    inst = BF.new_instances(task.involved_classes, task.initial_config)
    owner = env.method_owner(inst)
    return [[env.parse_call_string(c, owner) for c in turn] for turn in task.ground_truth]


def reply(messages):
    first_user = next(m["content"] for m in messages if m["role"] == "user")
    task = BY_FIRST.get(first_user)
    if task is None:  # not a benchmark task (e.g. the demo's cache warm-up)
        return {"role": "assistant", "content": "Hello."}, []
    turn = sum(m["role"] == "user" for m in messages) - 1
    last_user = max(i for i, m in enumerate(messages) if m["role"] == "user")
    done = sum(m["role"] == "tool" and not m.get("tool_call_id", "").startswith("bad")
               for m in messages[last_user:])
    plan = plan_for(task)[turn]
    if A.mode == "silent" or done >= len(plan):
        return {"role": "assistant", "content": "Done."}, []
    name, kwargs = plan[done]
    if A.mode == "wrong" and turn == 1:
        kwargs = {k: (v + "X" if isinstance(v, str) else v) for k, v in kwargs.items()}
    calls = [{"id": f"c{turn}_{done}", "type": "function",
              "function": {"name": name, "arguments": json.dumps(kwargs)}}]
    if A.mode == "noisy" and done == 0 and turn == 0:
        # three invalid calls, then the correct one
        calls = [
            {"id": "bad1", "type": "function", "function": {"name": name, "arguments": "{not json"}},
            {"id": "bad2", "type": "function", "function": {"name": "no_such_tool", "arguments": "{}"}},
            {"id": "bad3", "type": "function", "function": {"name": name, "arguments": json.dumps({"zzz": 1})}},
        ] + calls
    return {"role": "assistant", "content": "", "tool_calls": calls}, calls


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def _stream(self, msg, calls, n_prompt):
        """llama-server style SSE: reasoning, content, tool-call pieces, then timings."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        def ev(delta, finish=None, extra=None):
            e = {"choices": [{"index": 0, "delta": delta, "finish_reason": finish}], **(extra or {})}
            self.wfile.write(f"data: {json.dumps(e)}\n\n".encode())
        ev({"reasoning_content": "Let me "})
        ev({"reasoning_content": "check."})
        if msg.get("content"):
            ev({"content": msg["content"]})
        for i, c in enumerate(calls):
            a = c["function"]["arguments"]
            ev({"tool_calls": [{"index": i, "id": c["id"], "type": "function",
                                "function": {"name": c["function"]["name"], "arguments": a[: len(a) // 2]}}]})
            ev({"tool_calls": [{"index": i, "function": {"arguments": a[len(a) // 2:]}}]})
        ev({}, "tool_calls" if calls else "stop",
           {"timings": {"prompt_n": n_prompt, "cache_n": 0, "prompt_ms": 1000.0, "predicted_n": 20, "predicted_ms": 2000.0}})
        self.wfile.write(b"data: [DONE]\n\n")

    def do_GET(self):
        if self.path == "/health":
            self._send({"status": "ok"})
        elif self.path == "/props":
            self._send({"mock": True, "mode": A.mode})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert body["cache_prompt"] is False or body["cache_prompt"] is True
        msg, calls = reply(body["messages"])
        n_prompt = len(json.dumps(body["messages"]) + json.dumps(body["tools"])) // 4
        if body.get("stream"):
            return self._stream(msg, calls, n_prompt)
        self._send({
            "choices": [{"message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
            "usage": {"prompt_tokens": n_prompt, "completion_tokens": 20},
            "timings": {"prompt_n": 0 if body["cache_prompt"] else n_prompt, "cache_n": 0,
                        "prompt_ms": n_prompt / 1.4 * 1000, "predicted_n": 20, "predicted_ms": 20 / 1.11 * 1000},
        })


ThreadingHTTPServer(("127.0.0.1", A.port), H).serve_forever()
