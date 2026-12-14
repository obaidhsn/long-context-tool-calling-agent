"""Training set built around the model's mistakes (issues), not around tasks.

Input: decision points and graded answers from lora.probe_decisions (find + sample), from as many
dev tasks as possible (our dev split and the extra BFCL tasks of lora.make_pool_split), and,
optionally, a normal training set from lora.build_sft_data to mix in.

  - Target: an answer graded "right" at a failure point (the expected next call), sampled from the
    model itself at the exact request where it once went wrong. Only the first call is graded, so
    an answer is kept only if all of its calls parse.
  - Balanced by issue, not by task: at most --per-point answers per point, --per-task per task,
    and --per-kind per kind of mistake (no_call, wrong_args, skipped).
  - Held out by task: the split's val tasks (the same 3 as build_sft_data) and a share of the other
    tasks (--holdout-frac) never reach train.jsonl. Their points go to val.jsonl, so the validation
    loss measures the decision itself on tasks the model was not trained on, and a second probe on
    those points (probe_heldout.jsonl) measures each issue before and after training.
  - Normal examples (--normal DIR/train.jsonl) are mixed in at --normal-ratio x the decision
    examples, so the model keeps its other behaviour (no extra calls where none are needed).

  python3 -m lora.build_decision_data --split splits/tasks_TradingBot_MessageAPI.json \
      --points P1.jsonl P2.jsonl --samples S1.jsonl S2.jsonl --normal $OUT/data/lora_qwen3-4b \
      --out $OUT/data/decision_qwen3-4b
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from lora.build_sft_data import LeakError, split_ids, target_message  # noqa: E402


def jl(path) -> list[dict]:
    p = Path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def default_val_tasks(split: dict, n: int = 3, seed: int = 624) -> set[str]:
    """As lora.build_sft_data: the split's val_tasks, else the same random 3 of its BFCL dev tasks."""
    if split.get("val_tasks") is not None:
        return set(split["val_tasks"])
    trace = sorted(set(split.get("dev_also") or split["trace"]))
    return set(random.Random(seed).sample(trace, min(n, len(trace))))


def calls_parse(resp: dict) -> bool:
    for tc in resp.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            a = fn.get("arguments") or "{}"
            if not isinstance(json.loads(a) if isinstance(a, str) else a, dict):
                return False
        except ValueError:
            return False
        if not fn.get("name"):
            return False
    return True


def build(split: dict, points: list[dict], samples: list[dict], normal: list[dict], *, per_point: int,
          per_task: int, per_kind: int | None, holdout_frac: float, normal_ratio: float, seed: int):
    dev, test = split_ids(split)
    rng = random.Random(seed)
    by_point = {(p["task"], p["turn"], p["seed"]): p for p in points}
    for p in points:
        if p["task"] in test:
            raise LeakError(f"point on a test task: {p['task']}")
        if p["task"] not in dev:
            raise LeakError(f"point on a task outside dev: {p['task']}")
    for e in normal:
        if e["task"] in test:
            raise LeakError(f"normal example on a test task: {e['task']}")

    val_tasks = default_val_tasks(split)
    others = sorted({p["task"] for p in points} - val_tasks)
    n_hold = round(holdout_frac * len(others))
    held = val_tasks | set(random.Random(seed).sample(others, n_hold))

    right = defaultdict(list)
    stats = Counter()
    for s in samples:
        key = (s["task"], s["turn"], s["seed"])
        if key not in by_point:
            stats["samples_without_point"] += 1
            continue
        stats[f"samples_{s['grade']}"] += 1
        if s["grade"] == "right" and s.get("finish_reason") != "length" and calls_parse(s["response"]):
            right[key].append(s)

    def example(p, s, j):
        return {"id": f"decision:{p['task']}:t{p['turn']}:s{p['step']}:seed{p['seed']}:{j}",
                "task": p["task"], "turn": p["turn"], "step": p["step"], "seed": p["seed"],
                "kind": p["kind"], "tools": p["tools"],
                "messages": p["messages"] + [target_message(s["response"])]}

    train, val, heldout_points = [], [], []
    for key, p in sorted(by_point.items()):
        if p["task"] in held:
            heldout_points.append(p)
    for key, p in sorted(by_point.items()):
        got = right.get(key, [])
        stats["points_with_right" if got else "points_without_right"] += 1
        chosen = rng.sample(got, min(per_point, len(got)))
        for j, s in enumerate(chosen):
            (val if p["task"] in held else train).append(example(p, s, j))

    # caps: per task, then per kind (random within the cap, so no task or issue dominates)
    def cap(rows, field, n):
        if not n:
            return rows
        groups = defaultdict(list)
        for r in rows:
            groups[r[field]].append(r)
        out = []
        for _, g in sorted(groups.items()):
            out += rng.sample(g, min(n, len(g)))
        return out

    train = cap(cap(train, "task", per_task), "kind", per_kind)
    n_norm = min(len(normal), round(normal_ratio * len(train)))
    mixed = [e for e in normal if e["task"] not in held]
    norm = rng.sample(mixed, min(n_norm, len(mixed)))
    stats.update(train_decision=len(train), train_normal=len(norm), val_decision=len(val),
                 heldout_points=len(heldout_points))
    manifest = {
        "held_out_tasks": sorted(held), "stats": dict(stats),
        "train_by_kind": dict(Counter(e["kind"] for e in train)),
        "train_by_task": dict(sorted(Counter(e["task"] for e in train).items())),
        "val_by_kind": dict(Counter(e["kind"] for e in val)),
        "settings": {"per_point": per_point, "per_task": per_task, "per_kind": per_kind,
                     "holdout_frac": holdout_frac, "normal_ratio": normal_ratio, "seed": seed},
    }
    all_train = train + norm
    rng.shuffle(all_train)
    return all_train, val, heldout_points, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, help="split that defines dev and test (a pool split covers both sets)")
    ap.add_argument("--points", nargs="+", required=True)
    ap.add_argument("--samples", nargs="+", required=True)
    ap.add_argument("--normal", help="folder with train.jsonl from lora.build_sft_data (optional)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-point", type=int, default=2)
    ap.add_argument("--per-task", type=int, default=6)
    ap.add_argument("--per-kind", type=int, default=0, help="max decision examples per kind of mistake (0: no cap)")
    ap.add_argument("--holdout-frac", type=float, default=0.2, help="share of non-val tasks held out")
    ap.add_argument("--normal-ratio", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=624)
    a = ap.parse_args(argv)
    split = json.loads(Path(a.split).read_text(encoding="utf-8"))
    points = [p for f in a.points for p in jl(f)]
    samples = [s for f in a.samples for s in jl(f)]
    normal = jl(Path(a.normal) / "train.jsonl") if a.normal else []
    try:
        train, val, held, man = build(split, points, samples, normal, per_point=a.per_point, per_task=a.per_task,
                                      per_kind=a.per_kind or None, holdout_frac=a.holdout_frac,
                                      normal_ratio=a.normal_ratio, seed=a.seed)
    except LeakError as e:
        raise SystemExit(f"refused: {e}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("train.jsonl", train), ("val.jsonl", val), ("probe_heldout.jsonl", held)):
        with (out / name).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out / "manifest.json").write_text(json.dumps(man, indent=2))
    print(json.dumps({k: man[k] for k in ("stats", "train_by_kind", "val_by_kind")}, indent=1))
    if not val:
        print("warning: no right answers on held-out tasks: the validation loss cannot be measured")


if __name__ == "__main__":
    main()
