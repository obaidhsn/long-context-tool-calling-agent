#!/bin/bash
# Task 8: start llama-server with the final Pi settings and open the live demo.
#
#   bash scripts/demo_pi.sh                                   # replay the demo task a1_demo_1 (in no split), Enter = next turn
#   TASK=multi_turn_long_context_100 bash scripts/demo_pi.sh  # another task (note: 100 is a test task)
#   CHAT=1 bash scripts/demo_pi.sh                            # free chat on the task's app state
#   REC=1 bash scripts/demo_pi.sh                             # also record the terminal (backup video)
#
# Options: MODEL (file in ~/models, no .gguf; default qwen3-4b-q4_k_m-traces, the final model)  THINKING=on|off
#          SHOW_THINKING=1  CTX=16384  SERVER_EXTRA="--load-mode none" (extra llama-server flags)
#          EXTRA="any other harness.demo flags"
cd "$(dirname "$0")/.." || exit 1
B="third_party/gorilla/berkeley-function-call-leaderboard"
MODEL="${MODEL:-qwen3-4b-q4_k_m-traces}"
TASK="${TASK:-a1_demo_1}"
CTX="${CTX:-16384}"
THINKING="${THINKING:-on}"
[ -f "$HOME/models/$MODEL.gguf" ] || { echo "model not found: $HOME/models/$MODEL.gguf"; exit 1; }
pgrep -f llama-server >/dev/null && { echo "a llama-server is already running (pkill -f llama-server)"; exit 1; }

SERVER="$HOME/llama.cpp/build-baseline/bin/llama-server -m $HOME/models/$MODEL.gguf -c $CTX -t 2 -tb 4 -fa off --jinja -np 1 --port 8080 --cache-ram 0 ${SERVER_EXTRA:-}"
ARGS="--bfcl-root $B --task $TASK --ctx $CTX --thinking $THINKING --launch-server \"$SERVER\""
[ -z "$CHAT" ] && ARGS="$ARGS --replay"
[ -n "$SHOW_THINKING" ] && ARGS="$ARGS --show-thinking"
mkdir -p results/demo
STAMP=$(date +%Y%m%d_%H%M)
ARGS="$ARGS --save results/demo/transcript_${TASK}_${STAMP}.txt $EXTRA"

echo "Pi: $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null)  model=$MODEL task=$TASK"
if [ -n "$REC" ]; then
  if command -v asciinema >/dev/null; then
    asciinema rec -q -c "python3 -m harness.demo $ARGS" "results/demo/demo_${STAMP}.cast"
    echo "recorded: results/demo/demo_${STAMP}.cast  (play: asciinema play <file>)"
  else
    script -q --log-timing "results/demo/demo_${STAMP}.timing" -c "python3 -m harness.demo $ARGS" "results/demo/demo_${STAMP}.typescript"
    echo "recorded: results/demo/demo_${STAMP}.typescript (play: scriptreplay -t results/demo/demo_${STAMP}.timing results/demo/demo_${STAMP}.typescript)"
  fi
else
  eval python3 -m harness.demo $ARGS
fi
