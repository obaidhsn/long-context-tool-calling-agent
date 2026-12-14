"""Decision-point probe: at the steps where the base model went wrong, does a model ever do it right?

Before training on a model's answers at its failure points (LoRA on a teacher's answers, or DPO on
the model's own right vs wrong answer), this measures whether right answers exist there at all.

  find    From dev trace runs (lora/collect_traces), list every real failure point: a turn that
          failed with no earlier failure in the same session (later failures are often only
          knock-ons of the changed state), at the first step where the model left the expected
          calls: it answered or asked instead of calling, called a later step first, or called the
          right function with wrong arguments. The exact request (messages, tools) comes from
          transcripts.jsonl. Only dev tasks are accepted (the split's leak check).
  sample  Send each point's exact request K times to a llama-server (same sampling as the traces)
          and grade the first action of each answer:
            right     its first call is the expected next call (same function and arguments)
            lookup    its first call is another function that reads state (get_*, *_by_name, ...);
                      may lead to the right call, so it is counted apart, not as right
            wrong     a different action call, or the expected function with other arguments
            no_call   an answer or a question without any call
            invalid   a call that does not parse
  report  One table per model: share of samples per grade, and how many points have at least one
          right sample (those are the points training can use).

  python3 -m lora.probe_decisions find --split splits/tasks_TradingBot_MessageAPI.json \
      --out $OUT/probe/points.jsonl $OUT/results/lora_traces_qwen3-4b/seed[0-9]
  python3 -m lora.probe_decisions sample --points $OUT/probe/points.jsonl --label qwen3-4b \
      --server-url http://127.0.0.1:8081 --k 8 --out $OUT/probe/samples_qwen3-4b.jsonl
  python3 -m lora.probe_decisions report $OUT/probe/samples_*.jsonl

The grade looks at the first action only, not at the whole turn: it shows whether the right
decision ever appears, not whether the turn would then pass.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def jl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def parse_call(s: str) -> tuple[str, dict]:
    """'f(a=1,b='x')' (the official scorer's format) -> ('f', {'a': 1, 'b': 'x'})."""
    node = ast.parse(s.strip(), mode="eval").body
    if not isinstance(node, ast.Call):
        raise ValueError(s)
    name = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
    return name, {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords}


def same_call(a: tuple[str, dict], b: tuple[str, dict]) -> bool:
    return a[0] == b[0] and a[1] == b[1]


READ_PREFIXES = ("get_", "list_", "search_", "find_", "check_", "view_", "display_")


def is_read(name: str) -> bool:
    return name.startswith(READ_PREFIXES) or name.endswith("_by_name") or name == "message_get_login_status"


def decision_step(expected: list[str], steps: list[dict]):
    """First step where the model leaves the expected calls, and the next expected call there.

    steps: requests.jsonl records of one turn, in order, each with "calls" (name, args, valid flags).
    Returns (step, next_expected, kind) or None when the model never left them (e.g. a turn that
    failed only on extra calls or state)."""
    exp = [parse_call(e) for e in expected]
    i = 0                                           # next expected call
    for st in steps:
        calls = st.get("calls") or []
        if i >= len(exp):
            return None
        if not calls:
            return st["step"], expected[i], "no_call"
        for c in calls:
            if not (c.get("well_formed") and c.get("exists")):
                return st["step"], expected[i], "invalid"
            mc = (c["name"], c.get("args") or {})
            if same_call(mc, exp[i]):
                i += 1
                if i >= len(exp):
                    break
                continue
            if mc[0] == exp[i][0]:
                return st["step"], expected[i], "wrong_args"
            if any(same_call(mc, e) or mc[0] == e[0] for e in exp[i + 1:]):
                return st["step"], expected[i], "skipped"   # went to a later expected call first
            if is_read(mc[0]):
                continue                                    # an extra read: harmless here
            return st["step"], expected[i], "wrong_action"
    return None


def find_points(runs: list[Path], split: dict) -> tuple[list[dict], Counter]:
    from lora.build_sft_data import split_ids
    dev, test = split_ids(split)
    val = set(split.get("val_tasks") or [])
    stats, points = Counter(), []
    for run in runs:
        ses = {s["task"]: s for s in jl(run / "sessions.jsonl")}
        off = {o["task"]: o for o in jl(run / "official_scores.jsonl")}
        reqs = defaultdict(list)
        for r in jl(run / "requests.jsonl"):
            reqs[(r["task"], r["turn"])].append(r)
        trans = {(t["task"], t["turn"], t["step"]): t for t in jl(run / "transcripts.jsonl")}
        seed = (json.loads((run / "metadata.json").read_text()).get("config") or {}).get("seed")
        for task, s in ses.items():
            if task in test:
                raise SystemExit(f"{run}: {task} is a test task; only dev runs may be probed")
            if task not in dev:
                stats["skipped_not_dev"] += 1
                continue
            o = off.get(task) or {}
            ot = o.get("official_turns") or []
            tc = ((o.get("tool_calls") or {}).get("turns")) or []
            earlier_fail = False
            for tr in s["turns"]:
                t = tr["turn"]
                passed = bool(tr["passed"]) and t < len(ot) and bool(ot[t])
                if passed:
                    continue
                if earlier_fail:
                    stats["knock_on"] += 1
                    continue
                earlier_fail = True
                expected = (tc[t] if t < len(tc) else {}).get("expected") or []
                d = decision_step(expected, sorted(reqs[(task, t)], key=lambda r: r["step"]))
                if d is None:
                    stats["no_decision_step"] += 1
                    continue
                step, nxt, kind = d
                rec = trans.get((task, t, step))
                if rec is None:
                    stats["no_transcript"] += 1
                    continue
                stats["points"] += 1
                points.append({"task": task, "turn": t, "step": step, "seed": seed, "run": str(run),
                               "val_task": task in val, "kind": kind, "next_expected": nxt,
                               "expected": expected, "messages": rec["messages"], "tools": rec["tools"],
                               "original": rec["response"]})
    return points, stats


def grade(resp: dict, next_expected: str) -> tuple[str, str | None]:
    """Grade the first action of one answer (llama-server message). Returns (grade, first call)."""
    calls = resp.get("tool_calls") or []
    text = resp.get("content") or ""
    if not calls:
        return ("invalid", None) if "<tool_call>" in text else ("no_call", None)
    fn = calls[0].get("function") or {}
    try:
        args = fn.get("arguments") or "{}"
        args = json.loads(args) if isinstance(args, str) else args
        if not isinstance(args, dict):
            raise ValueError
    except ValueError:
        return "invalid", fn.get("name")
    name = fn.get("name") or ""
    shown = f"{name}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
    if same_call((name, args), parse_call(next_expected)):
        return "right", shown
    if name != parse_call(next_expected)[0] and is_read(name):
        return "lookup", shown
    return "wrong", shown


def chat(url: str, body: dict, timeout: float = 3600) -> dict:
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def run_sampling(points: list[dict], url: str, k: int, label: str, out: Path, cfg: dict, post=chat) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["task"], r["turn"], r["seed"], r["sample"]) for r in jl(out)}
    with out.open("a", encoding="utf-8") as f:
        for pi, p in enumerate(points):
            for j in range(k):
                if (p["task"], p["turn"], p["seed"], j) in done:
                    continue
                body = {"messages": p["messages"], "tools": p["tools"], "tool_choice": "auto",
                        "temperature": cfg["temperature"], "top_p": cfg["top_p"], "top_k": cfg["top_k"],
                        "min_p": cfg["min_p"], "max_tokens": cfg["max_tokens"], "seed": 1000 + j,
                        "cache_prompt": True, "chat_template_kwargs": {"enable_thinking": cfg["thinking"]}}
                ch = post(url, body)["choices"][0]
                msg = ch["message"]
                g, first = grade(msg, p["next_expected"])
                f.write(json.dumps({
                    "label": label, "task": p["task"], "turn": p["turn"], "step": p["step"], "seed": p["seed"],
                    "sample": j, "kind": p["kind"], "val_task": p["val_task"], "next_expected": p["next_expected"],
                    "grade": g, "first_call": first, "finish_reason": ch.get("finish_reason"),
                    "response": {"content": msg.get("content") or "",
                                 "reasoning_content": msg.get("reasoning_content") or "",
                                 "tool_calls": msg.get("tool_calls") or []},
                }, ensure_ascii=False) + "\n")
                f.flush()
            print(f"[{label}] point {pi + 1}/{len(points)} {p['task']} t{p['turn']} ({p['kind']})", flush=True)


def report(files: list[Path]) -> str:
    rows = defaultdict(list)
    for fp in files:
        for r in jl(fp):
            rows[r["label"]].append(r)
    lines = []
    grades = ["right", "lookup", "wrong", "no_call", "invalid"]
    head = f"{'model':16}{'samples':>9}" + "".join(f"{g:>9}" for g in grades) + f"{'points with >=1 right':>24}"
    lines += [head, "-" * len(head)]
    for label, rs in sorted(rows.items()):
        c = Counter(r["grade"] for r in rs)
        per = defaultdict(list)
        for r in rs:
            per[(r["task"], r["turn"], r["seed"])].append(r["grade"])
        anyr = sum(1 for g in per.values() if "right" in g)
        lines.append(f"{label:16}{len(rs):>9}" + "".join(f"{c[g] / len(rs):>9.0%}" for g in grades)
                     + f"{f'{anyr}/{len(per)}':>24}")
    lines.append("")
    lines.append("by kind of original failure (share of right samples):")
    kinds = sorted({r["kind"] for rs in rows.values() for r in rs})
    for label, rs in sorted(rows.items()):
        parts = []
        for kd in kinds:
            sub = [r for r in rs if r["kind"] == kd]
            if sub:
                parts.append(f"{kd} {sum(r['grade'] == 'right' for r in sub) / len(sub):.0%} (n={len(sub)})")
        lines.append(f"  {label}: " + ", ".join(parts))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a1 = sub.add_parser("find")
    a1.add_argument("runs", nargs="+")
    a1.add_argument("--split", required=True)
    a1.add_argument("--out", required=True)
    a2 = sub.add_parser("sample")
    a2.add_argument("--points", required=True)
    a2.add_argument("--label", required=True)
    a2.add_argument("--server-url", required=True)
    a2.add_argument("--k", type=int, default=8)
    a2.add_argument("--out", required=True)
    a3 = sub.add_parser("report")
    a3.add_argument("files", nargs="+")
    a = ap.parse_args(argv)

    if a.cmd == "find":
        split = json.loads(Path(a.split).read_text(encoding="utf-8"))
        runs = [Path(r) for r in a.runs if ".partial." not in r]
        points, stats = find_points(runs, split)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            for p in points:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(dict(stats), "->", a.out)
        print(Counter(p["kind"] for p in points))
    elif a.cmd == "sample":
        points = jl(Path(a.points))
        meta = json.loads((Path(points[0]["run"]) / "metadata.json").read_text())["config"]
        cfg = {k: meta[k] for k in ("temperature", "top_p", "top_k", "min_p", "max_tokens", "thinking")}
        print(f"{len(points)} points x {a.k} samples, sampling {cfg}")
        run_sampling(points, a.server_url, a.k, a.label, Path(a.out), cfg)
        print(report([Path(a.out)]))
    else:
        print(report([Path(f) for f in a.files]))


if __name__ == "__main__":
    main()
