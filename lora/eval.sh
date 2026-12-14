#!/usr/bin/env bash
# eval.sh - step 5: score a model (optionally + adapter) with the normal harness, several seeds.
#
# WHICH=val   the dev tasks held out by build_sft_data (data/lora/manifest.json). Use this
#             while choosing rank / lr / epochs / checkpoint. Cheap, and not the test set.
# WHICH=test  the 18 held-out test tasks. Run ONCE per final candidate, after choices are frozen.
#
#   # baseline, same build and flags (needed for a fair comparison):
#   MODEL=~/models/qwen3-1.7b-f16.gguf NAME=f16_base WHICH=val bash lora/eval.sh
#   # merged LoRA model:
#   MODEL=~/models/qwen3-1.7b-lora-r16-f16.gguf NAME=f16_lora_r16 WHICH=val bash lora/eval.sh
#   # adapter on top of the unchanged F16 model:
#   MODEL=~/models/qwen3-1.7b-f16.gguf LORA=~/models/qwen3-1.7b-lora-r16-adapter-f16.gguf \
#     NAME=f16_lora_r16_adapter WHICH=val bash lora/eval.sh
#
# Output: results/lora_eval/<NAME>_<WHICH>_seed<N>/ (normal harness folders with bfcl_scores.json).
set -euo pipefail

BFCL=${BFCL:?set BFCL to the berkeley-function-call-leaderboard folder}
MODEL=${MODEL:?set MODEL to a GGUF}
NAME=${NAME:?set NAME for the result folders}
WHICH=${WHICH:-val}
LORA=${LORA:-}
SEEDS=${SEEDS:-0 1 2}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/build-cuda/bin/llama-server}
PORT=${PORT:-8082}
CTX=${CTX:-16384}
SPLIT=${SPLIT:-splits/tasks_TradingBot_MessageAPI.json}
EXTRA=${EXTRA:-data/long_tasks.jsonl}
# Same harness setup as the final config: prompt caching + Task 7 tool-output filter.
# FLAGS="" reproduces the older unfiltered setup.
FLAGS=${FLAGS---cache-prompt --filter-outputs}
# llama-server options of the final config: flash attention off (the "fa0" GPU runs, -fa off on the Pi).
# --cache-ram 2048: llama-server's host-RAM prompt cache defaults to 8 GiB per server, which ran
# servers out of memory in quant/. The slot's own KV cache still
# serves prefix reuse, so outputs do not change (quant/pipeline.py).
SERVER_ARGS=${SERVER_ARGS--fa off --cache-ram 2048}
MANIFEST=${MANIFEST:-data/lora/manifest.json}
OUT_ROOT=${OUT_ROOT:-results/lora_eval}

case "$WHICH" in
  val)
    ids=$(python3 -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['val_tasks']))" "$MANIFEST")
    [[ -n "$ids" ]] || { echo "no val_tasks in $MANIFEST" >&2; exit 1; }
    sel=(--ids "$ids" --extra-tasks "$EXTRA") ;;
  test)
    echo "Scoring the HELD-OUT TEST split. Do this only for frozen final candidates." >&2
    sel=(--split "$SPLIT" --which test --extra-tasks "$EXTRA") ;;
  *) echo "WHICH must be val or test" >&2; exit 1 ;;
esac

lora_args=()
[[ -n "$LORA" ]] && lora_args=(--lora "$LORA")
mkdir -p "$OUT_ROOT"
"$LLAMA_SERVER" -m "$MODEL" ${lora_args[@]+"${lora_args[@]}"} -c "$CTX" -ngl 99 --jinja -np 1 $SERVER_ARGS \
  --host 127.0.0.1 --port "$PORT" > "$OUT_ROOT/${NAME}_${WHICH}_server_$PORT.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 600); do curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null || { echo "server did not start" >&2; exit 1; }

for s in $SEEDS; do
  out="$OUT_ROOT/${NAME}_${WHICH}_seed$s"
  [[ -f "$out/bfcl_scores.json" ]] && { echo "exists: $out"; continue; }
  [[ -d "$out" ]] && mv "$out" "$out.partial.$(date +%Y%m%d_%H%M%S)"
  echo "[$(date +%T)] $NAME $WHICH seed $s -> $out"
  python3 -m harness.run --bfcl-root "$BFCL" "${sel[@]}" \
    --server-url "http://127.0.0.1:$PORT" --thinking on --seed "$s" $FLAGS --out "$out"
done

python3 -m lora.compare "$OUT_ROOT"/*_"${WHICH}"_seed*
