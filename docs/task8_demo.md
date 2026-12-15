# Task 8: live demo on the Pi

`harness/demo.py` runs the agent live, on the same app backends as the benchmark
(TradingBot + MessageAPI, long-context mode), with our final settings: prompt caching
and the Task 7 tool-output filter. You see every step as it happens.

## What the audience sees

```
you> Could you help me out by finding the current price and trading details for 'Quasar Ltd.'?
  thinking.....
  [████░░░░░░░░░░░░░░░░] context 3,285/16,384 tok · cached 3,001 · prefill 284 in 6.1 s (46.6 tok/s) · decode 210 in 32.0 s (6.6 tok/s) · 61°C · RAM used 2.4/7.9 GiB
  → get_stock_info(symbol='QUAS')
    ← {"price": 725.89, "percent_change": -0.03, ... "... 480 more items not shown"]}  [7,984 chars → 463 shown]
agent> Quasar Ltd. (QUAS) is trading at $725.89, down 0.03% ...
  turn time 45 s
  PASS turn 1: matches BFCL's answer: get_stock_info(symbol='QUAS')
```

(Numbers here are an illustration; real ones come from the Pi.)

- **→ / ←**: each tool call and its result. The note `[7,984 chars → 463 shown]` is the
  filter at work.
- **context bar**: how full the 16k context is, and how much came from the prompt cache.
- **PASS / FAIL** (replay mode): the turn checked against BFCL's correct answer, using the
  same rules as the benchmark.

## Run it on the Pi

```bash
cd ~/long-context-tool-calling-agent && git pull
bash scripts/demo_pi.sh                       # replay task 100: press Enter for each turn
```

It starts llama-server (Q8_0, `-t 2 -tb 4 -fa off`, as in our runs), waits until it is
ready, then opens the demo. Before the first turn it loads the tool list (about 3k tokens) into the prompt cache, so the
audience does not wait over a minute for the first answer (`--no-warmup` turns this off).
For the final setup use `MODEL=qwen3-1.7b-q4_k_m-traces`: task 100 took about 5.5 minutes for
both turns on the Pi (9 Dec), both PASS. When you quit, the server stops. A plain-text transcript is
saved in `results/demo/`.

Options:

| What | Command |
|---|---|
| Another task | `TASK=a1_long_context_1 bash scripts/demo_pi.sh` |
| Type your own requests | `CHAT=1 bash scripts/demo_pi.sh` |
| Show the thinking text | `SHOW_THINKING=1 bash scripts/demo_pi.sh` |
| Faster, no thinking | `THINKING=off bash scripts/demo_pi.sh` |
| Other model | `MODEL=qwen3-1.7b-q4_k_m bash scripts/demo_pi.sh` |
| Record a backup | `REC=1 bash scripts/demo_pi.sh` |

Commands inside the demo: Enter or `/next` (next scripted turn), `/state` (show the app
state, e.g. the watchlist), `/stats` (totals so far), `/reset`, `/quit`.

## Backup recording

`REC=1` records the whole terminal session. It uses `asciinema` if installed
(`pip install asciinema`; play with `asciinema play file.cast`), otherwise the built-in
`script` (play with `scriptreplay -t file.timing file.typescript`). Either way it plays
back at the real speed in a terminal, with no Pi needed. For slides, a screen recording
of the playback works as a video.

To play a `script` recording in any browser (for the slides, or if the Pi fails on the day):

```bash
python3 scripts/typescript_to_cast.py results/demo/X.typescript results/demo/X.timing results/demo/X.cast
python3 scripts/cast_to_html.py results/demo/X.cast results/demo/demo_player.html
```

`results/demo/demo_player.html` is the 14 Dec recording of the final stack (4B Q4_K_M + imatrix, 8k context,
demo task a1_demo_1, 3/3 PASS, about 15 minutes), with 1×/2×/4× speed and "skip long waits". Add
`--max-input-wait 3` to `typescript_to_cast.py` to shorten the waits for Enter. The 10 Dec 1.7B recording
(task 100) is `results/demo/demo_player_1.7b_task100.html`.

## Test without a model

```bash
python3 tests/mock_server.py --bfcl-root <BFCL> --port 8099 &
python3 -m harness.demo --bfcl-root <BFCL> --task multi_turn_long_context_104 --replay --auto \
    --server-url http://127.0.0.1:8099
```

`tests/test_demo.py` does this automatically: correct calls must PASS, wrong ones FAIL.

## Picking the demo task

Pick a task that is short, passes, and stays well below 16k context. Task 100 (2 turns)
passed on the Pi with both Q8_0 and Q4_K_M + imatrix. Once the Task 7 filter runs on
the Pi finish, check their times with `harness.compare_runs` and pick from those.
