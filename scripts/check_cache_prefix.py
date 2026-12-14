"""Task 4 check: does the chat template render earlier turns identically?

llama-server reuses a cached prompt only up to the first token that differs from what it processed
before. So if the template re-rendered history differently (dropped or rewrote an earlier turn), the
cache hit on the next request would stop short of the previous prompt. This reads requests.jsonl of
finished runs and checks, for every pair of consecutive requests in a session, that
    cached_tokens(next) >= prompt_tokens(previous),
i.e. the whole previous prompt was found unchanged at the start of the next one.

  python3 scripts/check_cache_prefix.py results/pi_qwen3_4b_q4_k_m_traces_fa0_t2_cache_think_*_filt

Only runs with prompt caching on (--cache-prompt) can be checked. Exit code 1 if any pair falls short.
"""
import json
import sys
from pathlib import Path


def main(folders):
    pairs = short = 0
    misses = []
    prompt = cached = 0
    for f in folders:
        rq = Path(f) / "requests.jsonl"
        if not rq.is_file():
            continue
        rows = [json.loads(l) for l in rq.open() if l.strip()]
        by_task = {}
        for r in rows:
            by_task.setdefault(r["task"], []).append(r)
        for task, rs in by_task.items():
            for a, b in zip(rs, rs[1:]):
                pairs += 1
                prompt += b["prompt_tokens"]
                cached += b["cached_tokens"]
                if b["cached_tokens"] < a["prompt_tokens"]:
                    short += 1
                    misses.append((f, task, b.get("turn"), b.get("step"), a["prompt_tokens"], b["cached_tokens"]))
    if not pairs:
        raise SystemExit("no request pairs found (were these runs made with --cache-prompt?)")
    print(f"run folders: {len(folders)}, consecutive request pairs: {pairs}")
    print(f"whole previous prompt reused from the cache: {pairs - short}/{pairs} ({(pairs - short) / pairs:.1%})")
    print(f"prompt tokens served from the cache (requests after the first): {cached / prompt:.1%}")
    for m in misses[:20]:
        print("  short:", m)
    sys.exit(1 if short else 0)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(sys.argv[1:])
