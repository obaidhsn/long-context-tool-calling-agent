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
Recorded on 14 Dec with `CTX=8192`: 3/3 turns passed, turn 2 bought at 345.67 (the price from turn 1),
96% of prompt tokens from the cache, about 15 minutes in total. Browser player: `results/demo/demo_player.html`
(waits for Enter shortened to 3 s, model time unchanged); transcript: `results/demo/transcript_a1_demo_1_20261214_1800.txt`.

## 4B memory on the Pi

The 18-task 4B run peaked at 7,571 MiB server RSS on the 8 GB Pi (1.7B: 4,196 MiB). RSS also counts
the memory-mapped GGUF, which Linux can drop and re-read, so the lowest MemAvailable of the whole Pi
is the better measure of real pressure. `scripts/pi_mem_check.sh` ran turn 1 of the demo task per variant
(`results/pi_mem_check.md`, 14 Dec):

| Server setting | Peak server RSS | Lowest MemAvailable (whole Pi) | Turn 1 | First call |
|---|---|---|---|---|
| default, `-c 16384` | 7,414 MiB | 2,562 MiB | passed | 279 s |
| **`-c 8192`** | **6,294 MiB** | **3,751 MiB** | passed | 278 s |

- An 8k context saves about 1.1 GB at the same speed. Our 4B sessions peak at 6,761 tokens with the
  filter, so 8k is enough; the final demo runs with it.
- Even at 16k the Pi kept 2.5 GB free, so the 7.4 GB RSS overstates the pressure.
- The `--no-mmap` variants did not run: our llama.cpp (`efbf6e80a`) replaced that flag with
  `--load-mode none` (`common/arg.cpp`), so the server exited at once with `invalid argument`. The script
  now uses `--load-mode none`, and the harness stops as soon as a launched server exits (it used to
  wait 30 minutes).
