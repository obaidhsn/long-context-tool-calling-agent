"""Task 8 live demo: chat with the agent on the Pi and watch every tool call.

The agent runs on the same BFCL backends (TradingBot + MessageAPI, long-context
mode) as the benchmark, with our final settings: prompt caching on, tool-output
filter on (Task 7). For each model request it shows the thinking (optional),
each tool call with its result, and the timing: prompt tokens, how many came
from the cache, prefill and decode speed, and how full the 16k context is.

Two ways to drive it:

  # 1. replay a benchmark task: press Enter to send each scripted user turn;
  #    after every turn the demo checks it against BFCL's correct answer (PASS/FAIL)
  python3 -m harness.demo --bfcl-root third_party/gorilla/berkeley-function-call-leaderboard \
      --task multi_turn_long_context_100 --replay

  # 2. free chat on the same app state: type your own requests
  python3 -m harness.demo --bfcl-root third_party/gorilla/berkeley-function-call-leaderboard \
      --task multi_turn_long_context_100

Start llama-server first (see docs/task8_demo.md), or pass --launch-server "<command>".
Commands while chatting: /next (replay: send the next turn), /state, /stats, /reset, /help, /quit.
--save transcript.md writes everything shown (without colours) for the backup.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import bfcl_env as env
from .context_filter import FilterConfig, filter_output
from .run import QWEN3_SAMPLING, load_extra_tasks
from .runner import BFCL_MULTITURN_HINT

# ---------- output ----------
COLOR = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
STYLE = {"dim": "2", "bold": "1", "user": "1;34", "tool": "36", "result": "32", "answer": "1",
         "pass": "1;32", "fail": "1;31", "warn": "33", "stats": "35"}


class Out:
    def __init__(self, save: str | None):
        self.f = open(save, "w") if save else None

    def __call__(self, text: str = "", style: str | None = None, end: str = "\n"):
        shown = f"\033[{STYLE[style]}m{text}\033[0m" if (COLOR and style) else text
        print(shown, end=end, flush=True)
        if self.f:
            self.f.write(text + end)
            self.f.flush()


# ---------- llama-server, streaming ----------
def stream_chat(url: str, body: dict, on_reasoning, on_content) -> dict:
    """POST with stream=true; call back on each reasoning/content piece; return the assembled
    message, finish reason and timings. Falls back to a plain JSON reply if the server sends one."""
    body = dict(body, stream=True)
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.monotonic()
    msg = {"role": "assistant", "content": "", "reasoning_content": ""}
    calls: dict[int, dict] = {}
    finish, timings, usage = None, {}, {}
    with urllib.request.urlopen(req, timeout=6 * 3600) as r:
        if "text/event-stream" not in (r.headers.get("Content-Type") or ""):
            out = json.loads(r.read())  # server ignored stream=true
            m = out["choices"][0]["message"]
            if m.get("reasoning_content"):
                on_reasoning(m["reasoning_content"])
            if m.get("content"):
                on_content(m["content"])
            return {"message": m, "finish": out["choices"][0].get("finish_reason"),
                    "timings": out.get("timings") or {}, "usage": out.get("usage") or {},
                    "wall_ms": (time.monotonic() - t0) * 1000}
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            timings = ev.get("timings") or timings
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                d = ch.get("delta") or {}
                if d.get("reasoning_content"):
                    msg["reasoning_content"] += d["reasoning_content"]
                    on_reasoning(d["reasoning_content"])
                if d.get("content"):
                    msg["content"] += d["content"]
                    on_content(d["content"])
                for tc in d.get("tool_calls") or []:
                    c = calls.setdefault(tc.get("index", 0), {"id": None, "type": "function",
                                                               "function": {"name": "", "arguments": ""}})
                    c["id"] = tc.get("id") or c["id"]
                    fn = tc.get("function") or {}
                    c["function"]["name"] += fn.get("name") or ""
                    c["function"]["arguments"] += fn.get("arguments") or ""
                finish = ch.get("finish_reason") or finish
    if calls:
        msg["tool_calls"] = [calls[i] for i in sorted(calls)]
    return {"message": msg, "finish": finish, "timings": timings, "usage": usage,
            "wall_ms": (time.monotonic() - t0) * 1000}


# ---------- Pi health ----------
def pi_health() -> str:
    parts = []
    try:
        parts.append(f"{int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000:.0f}°C")
    except (OSError, ValueError):
        pass
    try:
        mem = {l.split(":")[0]: int(l.split()[1]) for l in Path("/proc/meminfo").read_text().splitlines()}
        parts.append(f"RAM used {(mem['MemTotal'] - mem['MemAvailable']) / 2**20:.1f}/{mem['MemTotal'] / 2**20:.1f} GiB")
    except (OSError, KeyError, ValueError):
        pass
    return " · ".join(parts)


def short(v, n=60):
    s = json.dumps(v) if not isinstance(v, str) else repr(v)
    return s if len(s) <= n else s[: n - 3] + "..."


class Demo:
    def __init__(self, a):
        self.a = a
        self.out = Out(a.save)
        self.bfcl = env.BFCL(a.bfcl_root)
        tasks = self.bfcl.load_tasks()
        for f in a.extra_tasks or []:
            tasks.update(load_extra_tasks(f))
        if a.task not in tasks:
            raise SystemExit(f"unknown task {a.task}")
        self.task = tasks[a.task]
        self.classes = a.classes.split(",")
        self.tools = self.bfcl.tools_for(self.classes, self.task.excluded_functions)
        self.tools_by_name = {t["function"]["name"]: t for t in self.tools}
        self.filter = FilterConfig(a.filter_max_items, a.filter_max_chars) if a.filter_outputs else None
        p = QWEN3_SAMPLING["on" if a.thinking == "on" else "off"]
        self.sampling = {"temperature": p["temperature"], "top_p": p["top_p"], "top_k": p["top_k"],
                         "min_p": 0.0, "max_tokens": a.max_tokens or p["max_tokens"]}
        self.n_ctx = a.ctx
        self.reset()

    def reset(self):
        self.inst = self.bfcl.new_instances(self.classes, self.task.initial_config)
        self.owner = env.method_owner(self.inst)
        self.gt_inst = self.bfcl.new_instances(self.classes, self.task.initial_config)
        self.gt_owner = env.method_owner(self.gt_inst)
        self.messages = [{"role": "system", "content": BFCL_MULTITURN_HINT}] if self.a.system_prompt == "bfcl" else []
        self.results_all = []
        self.turn = 0
        self.totals = {"requests": 0, "prompt": 0, "cached": 0, "prefill_ms": 0.0, "decode": 0,
                       "decode_ms": 0.0, "wall_ms": 0.0, "raw_chars": 0, "shown_chars": 0, "passed": 0, "scored": 0}

    # ----- one user turn -----
    def user_turn(self, text: str):
        o = self.out
        o(f"\nyou> {text}", "user")
        self.messages.append({"role": "user", "content": text})
        t_turn = time.monotonic()
        for step in range(env.MAX_STEPS_PER_TURN):
            o("  thinking" if self.a.thinking == "on" else "  ...", "dim", end="")
            shown = {"r": 0, "c": False}

            def on_reasoning(piece):
                shown["r"] += 1
                if self.a.show_thinking:
                    o(piece.replace("\n", "\n  "), "dim", end="")
                elif shown["r"] % 20 == 0:
                    o(".", "dim", end="")

            def on_content(piece):
                if not shown["c"]:
                    o("\nagent> ", "answer", end="")
                    shown["c"] = True
                o(piece, "answer", end="")

            body = {"messages": self.messages, "tools": self.tools, "tool_choice": "auto", "seed": self.a.seed,
                    "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": self.a.thinking == "on"},
                    **self.sampling}
            try:
                r = stream_chat(self.a.server_url, body, on_reasoning, on_content)
            except (urllib.error.URLError, OSError) as e:
                o(f"\n  server error: {e}", "fail")
                return
            o("")
            msg = r["message"]
            calls = msg.get("tool_calls") or []
            assistant = {"role": "assistant", "content": msg.get("content") or ""}
            if calls:
                assistant["tool_calls"] = calls
            self.messages.append(assistant)
            self.show_stats(r)
            if not calls:
                break
            for k, tc in enumerate(calls):
                fn = tc.get("function", {})
                v = env.check_call(self.tools_by_name, fn.get("name"), fn.get("arguments", "{}"))
                args = ", ".join(f"{k2}={short(x, 40)}" for k2, x in (v.get("args") or {}).items())
                o(f"  → {fn.get('name')}({args})", "tool")
                if not (v["exists"] and v["schema_valid"]):
                    o(f"    invalid call: {'; '.join(v.get('problems', [])) or 'not a known tool'}", "warn")
                result = (env.execute(self.owner, fn.get("name"), v["args"]) if v["well_formed"]
                          else "Error during execution: could not parse the call's arguments as JSON")
                if v["well_formed"] and v["exists"]:
                    self.results_all.append(result)
                seen = filter_output(result, self.filter)
                self.totals["raw_chars"] += len(result)
                self.totals["shown_chars"] += len(seen)
                note = f"  [{len(result):,} chars → {len(seen):,} shown]" if seen != result else ""
                o(f"    ← {seen[:200]}{'…' if len(seen) > 200 else ''}{note}", "result")
                self.messages.append({"role": "tool", "tool_call_id": tc.get("id") or f"call_{self.turn}_{step}_{k}",
                                      "content": seen})
        o(f"  turn time {time.monotonic() - t_turn:.0f} s", "stats")

    def show_stats(self, r):
        t, u = r["timings"], r["usage"]
        cached = t.get("cache_n", 0) or 0
        prefilled = t.get("prompt_n", 0) or 0
        prompt = u.get("prompt_tokens") or (prefilled + cached)
        pre_ms, dec_n, dec_ms = t.get("prompt_ms") or 0, t.get("predicted_n") or 0, t.get("predicted_ms") or 0
        T = self.totals
        T["requests"] += 1; T["prompt"] += prompt; T["cached"] += cached
        T["prefill_ms"] += pre_ms; T["decode"] += dec_n; T["decode_ms"] += dec_ms; T["wall_ms"] += r["wall_ms"]
        speed = lambda n, ms: f"{n / (ms / 1000):.1f} tok/s" if ms else "-"  # noqa: E731
        width = 20
        fill = min(width, round(width * prompt / self.n_ctx)) if self.n_ctx else 0
        bar = "█" * fill + "░" * (width - fill)
        self.out(f"  [{bar}] context {prompt:,}/{self.n_ctx:,} tok · cached {cached:,} · "
                 f"prefill {prefilled:,} in {pre_ms / 1000:.1f} s ({speed(prefilled, pre_ms)}) · "
                 f"decode {dec_n:,} in {dec_ms / 1000:.1f} s ({speed(dec_n, dec_ms)}) · {pi_health()}", "stats")

    def score_turn(self, ti: int):
        gt_results = []
        for call in self.task.ground_truth[ti]:
            name, kwargs = env.parse_call_string(call, self.gt_owner)
            gt_results.append(env.execute(self.gt_owner, name, kwargs))
        bad = [c for c in self.task.involved_classes if not env.state_matches(self.inst[c], self.gt_inst[c])[0]]
        missing = env.responses_contained(gt_results, self.results_all)
        self.totals["scored"] += 1
        expected = ", ".join(self.task.ground_truth[ti]) or "(no call)"
        if not bad and not missing:
            self.totals["passed"] += 1
            self.out(f"  PASS turn {ti + 1}: matches BFCL's answer: {expected}", "pass")
        else:
            why = f"app state differs ({', '.join(bad)})" if bad else "a needed tool result is missing"
            self.out(f"  FAIL turn {ti + 1}: {why}. Expected: {expected}", "fail")

    def show_state(self):
        for c, obj in self.inst.items():
            self.out(f"  {c}:", "bold")
            for k, v in env.public_state(obj).items():
                if k in ("long_context",) or callable(v):
                    continue
                self.out(f"    {k} = {short(v, 100)}")

    def show_totals(self):
        T = self.totals
        hit = T["cached"] / T["prompt"] if T["prompt"] else 0
        self.out(f"  requests {T['requests']} · prompt tokens {T['prompt']:,} ({hit:.0%} from cache) · "
                 f"prefill {T['prefill_ms'] / 1000:.0f} s · decode {T['decode']:,} tok in {T['decode_ms'] / 1000:.0f} s · "
                 f"tool output {T['raw_chars']:,} → {T['shown_chars']:,} chars"
                 + (f" · turns passed {T['passed']}/{T['scored']}" if T["scored"] else ""), "stats")

    def warm_up(self):
        """Load the system prompt + 30 tool schemas (~3k tokens) into the server's prompt cache,
        so the first real turn reuses them instead of spending over a minute on prefill."""
        body = {"messages": self.messages + [{"role": "user", "content": "hi"}], "tools": self.tools,
                "tool_choice": "auto", "cache_prompt": True, "max_tokens": 1,
                "chat_template_kwargs": {"enable_thinking": self.a.thinking == "on"}}
        self.out("Warming up: loading the tool list into the prompt cache ...", "dim", end="")
        t0 = time.monotonic()
        try:
            r = stream_chat(self.a.server_url, body, lambda _: None, lambda _: None)
            n = (r["timings"].get("prompt_n") or 0) + (r["timings"].get("cache_n") or 0)
            self.out(f" {n:,} tokens in {time.monotonic() - t0:.0f} s", "dim")
        except (urllib.error.URLError, OSError) as e:
            self.out(f" skipped ({e})", "warn")

    # ----- main loop -----
    def run(self):
        o, t = self.out, self.task
        o(f"Task {t.id}: {len(t.turns)} scripted turns · tools {len(self.tools)} · "
          f"thinking {self.a.thinking} · filter {'on' if self.filter else 'off'} · {pi_health()}", "bold")
        if self.a.warmup:
            self.warm_up()
        if self.a.replay:
            o("Replay mode: press Enter (or /next) to send the next scripted turn.", "dim")
        o("Type /help for commands.", "dim")
        while True:
            if self.a.replay and self.turn < len(t.turns):
                nxt = t.turns[self.turn][-1]["content"]
                o(f"\n[turn {self.turn + 1}/{len(t.turns)}] next: {nxt[:110]}{'…' if len(nxt) > 110 else ''}", "dim")
            try:
                line = "\n" if self.a.auto else sys.stdin.readline()
            except KeyboardInterrupt:
                line = "/quit"
            if line == "":
                line = "/quit\n"
            cmd = line.strip()
            if cmd in ("/quit", "/exit", "/q"):
                break
            if cmd == "/help":
                o("  /next  send the next scripted turn (replay)   /state  show the app state\n"
                  "  /stats totals so far   /reset  start over   /quit", "dim")
            elif cmd == "/state":
                self.show_state()
            elif cmd == "/stats":
                self.show_totals()
            elif cmd == "/reset":
                self.reset()
                o("  reset to the task's starting state", "dim")
            elif cmd in ("", "/next") and self.a.replay:
                if self.turn >= len(t.turns):
                    o("  all scripted turns done (/stats, /quit)", "dim")
                    if self.a.auto:
                        break
                    continue
                for m in t.turns[self.turn][:-1]:
                    self.messages.append(m)
                self.user_turn(t.turns[self.turn][-1]["content"])
                self.score_turn(self.turn)
                self.turn += 1
            elif cmd:
                self.user_turn(cmd)
        o("")
        self.show_totals()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bfcl-root", required=True)
    ap.add_argument("--task", default="a1_demo_1",
                    help="app state (and script, with --replay); a1_demo_1 is in no split (spec: demo outside the evaluation set)")
    ap.add_argument("--extra-tasks", nargs="*", default=["data/long_tasks.jsonl", "data/demo_tasks.jsonl"],
                    help="our own tasks: long tasks (a1_long_context_*) and the demo task (a1_demo_1)")
    ap.add_argument("--classes", default="TradingBot,MessageAPI")
    ap.add_argument("--replay", action="store_true", help="send the task's own user turns and score each one")
    ap.add_argument("--auto", action="store_true", help="with --replay: run all turns without waiting for Enter")
    ap.add_argument("--server-url", default="http://127.0.0.1:8080")
    ap.add_argument("--launch-server", help="full llama-server command to start (and stop at the end)")
    ap.add_argument("--ctx", type=int, default=16384, help="server context size, for the context bar")
    ap.add_argument("--thinking", choices=["on", "off"], default="on")
    ap.add_argument("--show-thinking", action="store_true", help="print the model's thinking as it streams")
    ap.add_argument("--max-tokens", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--system-prompt", choices=["none", "bfcl"], default="none")
    ap.add_argument("--no-filter", dest="filter_outputs", action="store_false", help="turn the Task 7 filter off")
    ap.add_argument("--filter-max-items", type=int, default=20)
    ap.add_argument("--filter-max-chars", type=int, default=300)
    ap.add_argument("--save", help="write a plain-text transcript here")
    ap.add_argument("--no-warmup", dest="warmup", action="store_false",
                    help="skip loading the tool list into the prompt cache before the first turn")
    a = ap.parse_args()
    if a.auto and not a.replay:
        ap.error("--auto needs --replay")
    a.extra_tasks = [f for f in (a.extra_tasks or []) if Path(f).is_file()]
    proc = None
    if a.launch_server:
        print("starting llama-server ...", flush=True)
        proc = subprocess.Popen(shlex.split(a.launch_server), stdout=open("demo_server.log", "w"),
                                stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    while True:
        try:
            with urllib.request.urlopen(a.server_url.rstrip("/") + "/health", timeout=5) as r:
                if r.status == 200:
                    break
        except Exception:
            pass
        if not proc or time.monotonic() - t0 > 600:
            raise SystemExit(f"llama-server not reachable at {a.server_url}")
        time.sleep(1)
    if proc:
        print(f"server ready in {time.monotonic() - t0:.0f} s", flush=True)
    try:
        Demo(a).run()
    finally:
        if proc:
            proc.terminate()


if __name__ == "__main__":
    main()
