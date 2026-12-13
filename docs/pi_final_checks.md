# Final checks: template, demo task, 4B memory

## Template renders earlier turns identically (spec Task 4)

llama-server reuses a cached prompt only up to the first token that differs from what it has already
processed. If the chat template re-rendered history differently (rewrote or dropped an earlier turn), the
cache hit on the next request would stop short of the previous prompt. `scripts/check_cache_prefix.py`
checks every pair of consecutive requests in our caching runs for `cached(next) >= prompt(previous)`:

| Runs | Request pairs | Whole previous prompt reused | Prompt tokens from cache |
|---|---|---|---|
| Pi, 4B Q4_K_M imatrix + filter, 18 tasks | 144 | 144 (100%) | 94.6% |
| Pi, 1.7B Q4_K_M imatrix + filter, 18 tasks | 135 | 135 (100%) | 94.7% |
| GPU, 4B Q4_K_M imatrix + filter, 3 seeds | 425 | 425 (100%) | 94.4% |

The harness sends earlier assistant turns back without their thinking text, so the tokens the model
generated in its last reply are not reused; everything before them is (the 5.4–5.6% not from cache).

```bash
python3 scripts/check_cache_prefix.py results/pi_qwen3_4b_q4_k_m_traces_fa0_t2_cache_think_*_filt
```

## Demo task outside the evaluation set (spec Task 8)

All 33 BFCL long-context tasks that use only TradingBot + MessageAPI are already in our test or trace
split, so the demo uses its own task, `a1_demo_1` (`data/demo_tasks.jsonl`), which is in no split.
It starts from a real BFCL state and has a functional check for each turn:

1. "What is SYNX trading at right now?" -> `get_stock_info(symbol='SYNX')`
2. "Add SYNX to my watchlist, then buy 12 shares at exactly the price you just found." ->
   `add_to_watchlist`, `place_order(..., price=345.67, amount=12)`: needs the price from turn 1's output
3. "Send Alice (USR003) exactly: 'Bought 12 SYNX today.'" -> `send_message(...)`

`bash scripts/demo_pi.sh` now runs this task on the final model (4B Q4_K_M + traces imatrix) by default.

## 4B memory on the Pi

The 18-task 4B run peaked at 7,571 MiB server RSS on the 8 GB Pi (1.7B: 4,196 MiB). RSS counts the
memory-mapped GGUF too, so `scripts/pi_mem_check.sh` splits the peak into llama.cpp's own buffers and
the mapped file, and tries `--no-mmap` and an 8k context (our 4B sessions peak at 6,761 tokens). Results go
to `results/pi_mem_check.md`.
