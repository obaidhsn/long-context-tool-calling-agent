#!/usr/bin/env bash
# probe.sh - decision-point probe for one model (lora/probe_decisions.py): start llama-server with
# the same options as the traces, sample K answers at every failure point, grade them, stop.
#
#   MODEL=$WORK/models/qwen3-4b-f16.gguf LABEL=qwen3-4b POINTS=$OUT/probe/points.jsonl \
#   OUT=$OUT/probe LLAMA_SERVER=$WORK/bin/llama-server PORT=8081 bash lora/probe.sh
#
# Output: $OUT/samples_$LABEL.jsonl (one line per answer, with the full answer) and a table.
# Rerunning skips the answers already in that file.
set -euo pipefail

MODEL=${MODEL:?set MODEL to a GGUF}
LABEL=${LABEL:?set LABEL, e.g. qwen3-4b}
POINTS=${POINTS:?set POINTS to the points.jsonl from probe_decisions find}
OUT=${OUT:?set OUT to the output folder}
LLAMA_SERVER=${LLAMA_SERVER:-$HOME/llama.cpp/build-cuda/bin/llama-server}
PORT=${PORT:-8081}
CTX=${CTX:-16384}
K=${K:-8}
SERVER_ARGS=${SERVER_ARGS--fa off --cache-ram 2048}     # as lora/sample_dev.sh

[[ -x "$LLAMA_SERVER" ]] || { echo "llama-server not found at $LLAMA_SERVER" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
mkdir -p "$OUT"

"$LLAMA_SERVER" -m "$MODEL" -c "$CTX" -ngl 99 --jinja -np 1 $SERVER_ARGS --host 127.0.0.1 --port "$PORT" \
  > "$OUT/server_${LABEL}_$PORT.log" 2>&1 &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null || true' EXIT
for _ in $(seq 1 600); do
  curl -sf "http://127.0.0.1:$PORT/health" >/dev/null && break
  kill -0 $SERVER_PID 2>/dev/null || break
  sleep 1
done
curl -sf "http://127.0.0.1:$PORT/health" >/dev/null \
  || { echo "server did not start, see $OUT/server_${LABEL}_$PORT.log" >&2; tail -5 "$OUT/server_${LABEL}_$PORT.log" >&2; exit 1; }

python3 -m lora.probe_decisions sample --points "$POINTS" --label "$LABEL" --k "$K" \
  --server-url "http://127.0.0.1:$PORT" --out "$OUT/samples_$LABEL.jsonl"
