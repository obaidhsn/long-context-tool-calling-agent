"""Step 2: turn dev-split traces into LoRA training examples (stdlib only).

One example = one model request, exactly as llama-server received it, with the model's
own reply (thinking + text + tool calls) as the target. Only requests from turns that
passed are kept. The harness sends earlier assistant replies back WITHOUT their
thinking, so per-request examples match what the model sees at inference; a single
whole-conversation example would not.

Kept: turns that passed the harness checker AND, when official_scores.jsonl exists,
BFCL's official checker. Dropped: any turn with a request that hit max_tokens
(finish_reason "length"), an invalid tool call (bad JSON, unknown tool, schema error),
or an unparsed <tool_call>.

Leak protection: every run's task IDs must be in the split's dev groups (trace +
extra_trace). A run that contains any test task stops the script.

  python3 -m lora.build_sft_data results/lora_traces/seed* \
      --split splits/tasks_TradingBot_MessageAPI.json --out data/lora

Writes data/lora/train.jsonl, val.jsonl and manifest.json. Validation examples come
from whole dev tasks held out of training (--val-tasks or --n-val), never from a
turn of a task that is also in train.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path


class LeakError(RuntimeError):
    pass


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def split_ids(split: dict) -> tuple[set[str], set[str]]:
    test = set(split["test"]) | set(split.get("extra_test", []))
    dev = set(split["trace"]) | set(split.get("extra_trace", [])) | set(split.get("dev_also", []))
    if test & dev:
        raise LeakError(f"split assigns tasks to both test and dev: {sorted(test & dev)}")
    return dev, test


def check_run(run: Path, dev: set[str], test: set[str]) -> dict:
    """Return the run's metadata after checking it holds dev tasks only, thinking on."""
    meta_p = run / "metadata.json"
    if not meta_p.exists():
        raise FileNotFoundError(f"{run}: no metadata.json (not a harness run folder)")
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    ids = set(meta.get("task_ids") or [])
    seen = {r["task"] for r in read_jsonl(run / "transcripts.jsonl")}
    leaked = sorted((ids | seen) & test)
    if leaked:
        raise LeakError(f"{run}: contains held-out TEST tasks {leaked}; refusing to build training data")
    unknown = sorted((ids | seen) - dev)
    if unknown:
        raise LeakError(f"{run}: tasks {unknown} are not in the dev split")
    if not meta.get("config", {}).get("thinking"):
        raise ValueError(f"{run}: was run with thinking off; the baseline and these examples use thinking on")
    return meta


def run_model(run: Path) -> str | None:
    """File name of the GGUF llama-server ran for this run (from /props in metadata.json)."""
    meta = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    path = (meta.get("server_props") or {}).get("model_path")
    return Path(path).name if path else None


def check_models(runs: list[Path], match: str | None, allow_mixed: bool) -> dict[str, str | None]:
    """Traces must come from the model being trained: one model, and it must contain --model-match."""
    models = {str(r): run_model(r) for r in runs}
    names = set(models.values())
    if len(names) > 1 and not allow_mixed:
        raise LeakError(f"runs come from different models {sorted(map(str, names))}; train one model's "
                        f"traces at a time (or --allow-mixed-models)")
    if match:
        bad = {r: m for r, m in models.items() if not m or match.lower() not in m.lower()}
        if bad:
            raise LeakError(f"runs not made with a '{match}' model: {bad}")
    return models


def turn_verdicts(run: Path) -> dict[tuple[str, int], bool]:
    """(task, turn) -> passed, from the harness checker and (if present) the official one."""
    out: dict[tuple[str, int], bool] = {}
    for s in read_jsonl(run / "sessions.jsonl"):
        for t in s.get("turns", []):
            out[(s["task"], t["turn"])] = bool(t.get("passed"))
    official = read_jsonl(run / "official_scores.jsonl")
    for o in official:
        turns = o.get("official_turns")
        if turns is None:
            continue
        for i in range(len(turns)):
            key = (o["task"], i)
            out[key] = out.get(key, False) and bool(turns[i])
        # turns the official checker did not report are not trusted
        for key in [k for k in out if k[0] == o["task"] and k[1] >= len(turns)]:
            out[key] = False
    return out


def bad_requests(run: Path) -> set[tuple[str, int]]:
    """(task, turn) pairs with an invalid call, an unparsed call or a truncated reply."""
    bad = set()
    for r in read_jsonl(run / "requests.jsonl"):
        key = (r["task"], r["turn"])
        if r.get("finish_reason") == "length":
            bad.add(key)
        for c in r.get("calls", []):
            if not (c.get("well_formed") and c.get("exists") and c.get("schema_valid")):
                bad.add(key)
    return bad


def target_message(resp: dict) -> dict:
    msg = {"role": "assistant", "content": resp.get("content") or "",
           "reasoning_content": resp.get("reasoning_content") or ""}
    calls = []
    for tc in resp.get("tool_calls") or []:
        fn = tc.get("function", {})
        calls.append({"type": "function",
                      "function": {"name": fn.get("name"), "arguments": fn.get("arguments", "{}")}})
    if calls:
        msg["tool_calls"] = calls
    return msg


def turn_signature(steps: list[dict]) -> str:
    acts = [[(tc["function"]["name"], tc["function"]["arguments"])
             for tc in (s["response"].get("tool_calls") or [])] for s in steps]
    return hashlib.sha1(json.dumps(acts, sort_keys=True).encode()).hexdigest()


def collect(runs: list[Path], dev: set[str], test: set[str]) -> tuple[dict, dict]:
    """Group passing turns: (task, turn) -> list of candidates, each a list of request records."""
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    stats = defaultdict(int)
    attempts = stats.setdefault("_attempts", defaultdict(int))     # (task, turn) -> runs that reached it
    for run in runs:
        check_run(run, dev, test)
        verdict = turn_verdicts(run)
        bad = bad_requests(run)
        by_turn: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for rec in read_jsonl(run / "transcripts.jsonl"):
            by_turn[(rec["task"], rec["turn"])].append(rec)
            stats["requests_seen"] += 1
        if not by_turn:
            print(f"WARNING: {run} has no transcripts.jsonl lines (was it run with lora.collect_traces?)",
                  file=sys.stderr)
        n_req = len(read_jsonl(run / "requests.jsonl"))
        n_tr = sum(len(v) for v in by_turn.values())
        if n_req != n_tr:
            print(f"WARNING: {run}: {n_tr} transcript lines but {n_req} requests; turns with missing "
                  f"steps are dropped", file=sys.stderr)
        for key, recs in by_turn.items():
            stats["turns_seen"] += 1
            attempts[key] += 1
            if not verdict.get(key, False):
                stats["turns_failed"] += 1
                continue
            if key in bad or any(r.get("finish_reason") == "length" for r in recs):
                stats["turns_dropped_invalid_or_truncated"] += 1
                continue
            if any(not r.get("thinking", True) for r in recs):
                stats["turns_dropped_thinking_off"] += 1
                continue
            recs = sorted(recs, key=lambda r: r["step"])
            if [r["step"] for r in recs] != list(range(len(recs))):
                stats["turns_dropped_missing_steps"] += 1
                continue
            groups[key].append({"run": str(run), "seed": recs[0].get("seed"), "steps": recs,
                                "sig": turn_signature(recs)})
            stats["turns_passed"] += 1
    return groups, stats


def pick(cands: list[dict], k: int, rng: random.Random) -> list[dict]:
    """Up to k candidates, preferring different action sequences."""
    cands = sorted(cands, key=lambda c: (str(c["seed"]), c["run"]))
    rng.shuffle(cands)
    chosen, sigs = [], set()
    for c in cands:                      # first pass: one per distinct action sequence
        if c["sig"] not in sigs and len(chosen) < k:
            chosen.append(c)
            sigs.add(c["sig"])
    for c in cands:                      # then fill with different reasoning for the same actions
        if c not in chosen and len(chosen) < k:
            chosen.append(c)
    return chosen


def build(args) -> dict:
    split = json.loads(Path(args.split).read_text(encoding="utf-8"))
    dev, test = split_ids(split)
    runs = []
    for r in map(Path, args.runs):
        if ".partial." in r.name:          # interrupted runs moved aside by sample_dev.sh
            print(f"skipping interrupted run {r}", file=sys.stderr)
            continue
        runs.append(r)
    models = check_models(runs, args.model_match, args.allow_mixed_models)
    groups, stats = collect(runs, dev, test)
    attempts = stats.pop("_attempts", {})

    rng = random.Random(args.seed)
    if args.val_tasks is not None:
        val_tasks = {t for t in args.val_tasks.split(",") if t}
    elif split.get("val_tasks") is not None:       # pool split (lora.make_pool_split)
        val_tasks = set(split["val_tasks"])
    else:
        bfcl_dev = sorted(set(split["trace"]))
        val_tasks = set(random.Random(args.seed).sample(bfcl_dev, min(args.n_val, len(bfcl_dev))))
    bad_val = val_tasks - dev
    if bad_val:
        raise LeakError(f"--val-tasks must be dev tasks; not dev: {sorted(bad_val)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out_dir / "train.jsonl", "w", encoding="utf-8"),
             "val": open(out_dir / "val.jsonl", "w", encoding="utf-8")}
    counts = defaultdict(int)
    chars = defaultdict(int)
    longest = 0
    per_task = defaultdict(int)
    try:
        for (task, turn) in sorted(groups):
            part = "val" if task in val_tasks else "train"
            cands = groups[(task, turn)]
            k = args.max_per_turn
            easy_max = getattr(args, "easy_max", None)
            # a turn passed in every run is easy: keep fewer copies, so hard turns weigh more
            if easy_max is not None and len(cands) >= attempts.get((task, turn), 0):
                k = min(k, easy_max)
                counts["easy_turns"] += 1
            elif easy_max is not None:
                counts["hard_turns"] += 1
            for cand in pick(cands, k, rng):
                for rec in cand["steps"]:
                    msgs = rec["messages"] + [target_message(rec["response"])]
                    n_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs) + \
                        len(json.dumps(rec["tools"], ensure_ascii=False))
                    if args.max_chars and n_chars > args.max_chars:
                        counts["dropped_too_long"] += 1
                        continue
                    ex = {"id": f"{Path(cand['run']).name}:{task}:t{turn}:s{rec['step']}",
                          "task": task, "turn": turn, "step": rec["step"], "seed": cand["seed"],
                          "run": cand["run"], "tools": rec["tools"], "messages": msgs}
                    files[part].write(json.dumps(ex, ensure_ascii=False) + "\n")
                    counts[part] += 1
                    chars[part] += n_chars
                    longest = max(longest, n_chars)
                    per_task[task] += 1
    finally:
        for f in files.values():
            f.close()

    manifest = {
        "runs": [str(r) for r in runs], "models": models, "split": args.split, "val_tasks": sorted(val_tasks),
        "max_per_turn": args.max_per_turn, "easy_max": getattr(args, "easy_max", None), "seed": args.seed, "max_chars": args.max_chars,
        "stats": dict(stats), "examples": dict(counts),
        "approx_tokens": {k: int(v / 3.5) for k, v in chars.items()},   # rough: ~3.5 chars per token
        "longest_example_chars": longest, "examples_per_task": dict(sorted(per_task.items())),
        "dev_tasks_without_examples": sorted(dev - set(per_task)),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", help="run folders made by lora.collect_traces (dev split only)")
    ap.add_argument("--split", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-tasks", help="comma-separated dev task IDs held out for validation")
    ap.add_argument("--n-val", type=int, default=3, help="if --val-tasks is not given: BFCL dev tasks to hold out")
    ap.add_argument("--max-per-turn", type=int, default=4, help="max sampled versions kept per (task, turn)")
    ap.add_argument("--easy-max", type=int, default=None,
                    help="max versions kept for a turn that passed in every run (default: same as --max-per-turn)")
    ap.add_argument("--max-chars", type=int, default=0, help="drop examples longer than this (0 = keep all)")
    ap.add_argument("--seed", type=int, default=624)
    ap.add_argument("--model-match", help="every run's GGUF name must contain this, e.g. qwen3-4b or qwen3-1.7b")
    ap.add_argument("--allow-mixed-models", action="store_true",
                    help="allow traces from different GGUFs (e.g. F16 and BF16 of the same model)")
    args = ap.parse_args(argv)
    try:
        m = build(args)
    except LeakError as e:
        sys.exit(f"LEAK CHECK FAILED: {e}")
    print(json.dumps({k: m[k] for k in ("examples", "approx_tokens", "stats", "val_tasks",
                                         "dev_tasks_without_examples")}, indent=2))


if __name__ == "__main__":
    main()
