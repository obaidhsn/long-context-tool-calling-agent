"""Extra LoRA training tasks: a split file that adds BFCL tasks outside our tool subset.

Our split (splits/tasks_TradingBot_MessageAPI.json) uses the 33 BFCL multi_turn_long_context
tasks whose tools are only TradingBot and MessageAPI: 13 test, 20 trace. The other 167 tasks of
that file use other tool classes too. Those are different scenarios, so they can be used for
training without touching the test set. By default only the ones that use TradingBot or
MessageAPI (with one other class) are taken; --all takes all of them.

The file written here is read by:
  - harness.run / lora.collect_traces:  --split <file> --which trace --classes <its "classes">
    runs the extra tasks only ("trace");
  - lora.build_sft_data:  dev = trace + extra_trace + dev_also (our original dev tasks), test =
    the original test + extra_test, unchanged, so the leak check still refuses any test task;
    validation stays on "val_tasks": 3 of our original dev tasks, the same ones the first run used.

  python3 -m lora.make_pool_split --bfcl-root third_party/gorilla/berkeley-function-call-leaderboard \
      --split splits/tasks_TradingBot_MessageAPI.json --out outputs/lora/data/pool_split.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def pool_split(base: dict, tasks: dict[str, list[str]], take_all: bool, n_val: int, seed: int) -> dict:
    """tasks: id -> involved classes. Returns the new split (pure function, tested)."""
    test = set(base["test"]) | set(base.get("extra_test", []))
    dev = set(base["trace"]) | set(base.get("extra_trace", []))
    ours = set(base["classes"])
    order = lambda s: int(s.rsplit("_", 1)[1])
    pool = sorted((i for i, cls in tasks.items()
                   if i not in test and i not in dev and (take_all or set(cls) & ours)), key=order)
    if set(pool) & test:
        raise RuntimeError("pool contains test tasks")
    classes = list(base["classes"]) + sorted({c for i in pool for c in tasks[i]} - ours)
    # the same held-out dev tasks as lora.build_sft_data picks for the original split
    val = sorted(random.Random(seed).sample(sorted(set(base["trace"])), min(n_val, len(base["trace"]))))
    return {
        "classes": classes,
        "dataset": base.get("dataset"),
        "test": list(base["test"]),
        "trace": pool,
        "extra_test": list(base.get("extra_test", [])),
        "extra_trace": list(base.get("extra_trace", [])),
        "dev_also": sorted(dev),
        "val_tasks": val,
        "note": "LoRA training pool: 'trace' = extra BFCL tasks (not in test or our dev); 'dev_also' = our "
                "original dev tasks; test unchanged. Made by lora/make_pool_split.py.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bfcl-root", required=True)
    ap.add_argument("--split", required=True, help="our split (test tasks stay held out)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--all", action="store_true", help="all other tasks, not only those using our classes")
    ap.add_argument("--n-val", type=int, default=3)
    ap.add_argument("--seed", type=int, default=624, help="as lora.build_sft_data, so val is unchanged")
    a = ap.parse_args(argv)
    from harness.bfcl_env import BFCL
    tasks = {t.id: list(t.involved_classes) for t in BFCL(a.bfcl_root).load_tasks().values()}
    base = json.loads(Path(a.split).read_text(encoding="utf-8"))
    sp = pool_split(base, tasks, a.all, a.n_val, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(sp, indent=1))
    print(f"{len(sp['trace'])} extra training tasks, classes {sp['classes']}, val {sp['val_tasks']} -> {a.out}")


if __name__ == "__main__":
    main()
