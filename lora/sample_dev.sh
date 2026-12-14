#!/usr/bin/env bash
# sample_dev.sh - step 1: collect thinking-on traces on the DEV split only, several seeds.
#
# Run on the GPU machine from the repo root. Starts one llama-server (BF16 GGUF, all
# layers on the GPU, same flags as the gpu_bf16_think runs) and runs the dev split
# once per seed through lora.collect_traces.
#
#   BFCL=third_party/gorilla/berkeley-function-call-leaderboard \
#   MODEL=~/models/qwen3-1.7b-bf16.gguf SEEDS="0 1 2 3 4 5" bash lora/sample_dev.sh
#
# Time: about 37 min per seed on the GPU used for gpu_bf16_think_18_tasks (21 dev tasks).
# Output: results/lora_traces/seed<N>/ with the normal harness files + transcripts.jsonl.
set -euo pipefail

BFCL=${BFCL:?set BFCL to the berkeley-function-call-leaderboard folder}
MODEL=${MODEL:-$HOME/models/qwen3-1.7b-bf16.gguf}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/build-cuda/bin/llama-server}
SEEDS=${SEEDS:-0 1 2 3 4 5}
PORT=${PORT:-8081}
CTX=${CTX:-16384}
OUT_ROOT=${OUT_ROOT:-results/lora_traces}
SPLIT=${SPLIT:-splits/tasks_TradingBot_MessageAPI.json}
EXTRA=${EXTRA-data/long_tasks.jsonl}           # EXTRA="": BFCL tasks only (the extra-task pool)
CLASSES=${CLASSES:-}                            # tool classes of SPLIT, if not TradingBot,MessageAPI
# Same harness setup as the final config: prompt caching + Task 7 tool-output filter.
# FLAGS="" reproduces the older unfiltered setup.
FLAGS=${FLAGS---cache-prompt --filter-outputs}
# llama-server options of the final config: flash attention off (the "fa0" GPU runs, -fa off on the Pi).
# --cache-ram 2048: llama-server's host-RAM prompt cache defaults to 8 GiB per server, which ran
# servers out of memory in quant/. The slot's own KV cache still
# serves prefix reuse, so outputs do not change (quant/pipeline.py).
SERVER_ARGS=${SERVER_ARGS--fa off --cache-ram 2048}

[[ -x "$LLAMA_SERVER" ]] || { echo "llama-server not found at $LLAMA_SERVER (set LLAMA_SERVER=)" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
mkdir -p "$OUT_ROOT"

"$LLAMA_SERVER" -m "$MODEL" -c "$CTX" -ngl 99 --jinja -np 1 $SERVER_ARGS --host 127.0.0.1 --port "$PORT" \
  > "$OUT_ROOT/server_$PORT.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT

for _ in $(seq 1 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server did not start, see $OUT_ROOT/server.log" >&2; exit 1; }

for s in $SEEDS; do
  out="$OUT_ROOT/seed$s"
  if [[ -f "$out/bfcl_scores.json" && -f "$out/transcripts.jsonl" ]]; then
    echo "[$(date +%T)] seed $s already done ($out), skipping"; continue
  fi
  if [[ -d "$out" ]]; then   # an interrupted run: the harness appends, so start that seed clean
    mv "$out" "$out.partial.$(date +%Y%m%d_%H%M%S)"
  fi
  echo "[$(date +%T)] seed $s -> $out"
  python3 -m lora.collect_traces --bfcl-root "$BFCL" \
    --split "$SPLIT" --which trace ${EXTRA:+--extra-tasks "$EXTRA"} ${CLASSES:+--classes "$CLASSES"} \
    --server-url "http://127.0.0.1:$PORT" --thinking on --seed "$s" $FLAGS --out "$out"
done

echo "[$(date +%T)] done. Next: python3 -m lora.build_sft_data $OUT_ROOT/seed* --split $SPLIT --out data/lora"
