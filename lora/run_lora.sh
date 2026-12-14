#!/usr/bin/env bash
# run_lora.sh - LoRA fine-tuning of Qwen3-4B, then the whole merged model quantized to Q4_K_M with a
# traces imatrix: the format of the team's best GPU result (4B Q4_K_M + traces, filter + prompt caching,
# 0.829 +- 0.013 official per-turn, feature/harness-bfcl-scoring). Runs on any Linux machine with one or
# more CUDA GPUs. One step per call:
#
#   bash lora/run_lora.sh setup      every new session: packages, BFCL, llama.cpp, Qwen3-4B, self-tests
#   bash lora/run_lora.sh traces     dev-split traces from the F16 model, one run per seed (resumable)
#   bash lora/run_lora.sh data       training set (dev tasks only) + template check
#   bash lora/run_lora.sh train      dry run, then LoRA training
#   bash lora/run_lora.sh quantize   merge -> BF16 master -> traces imatrix on the merged model -> Q4_K_M
#   bash lora/run_lora.sh score      optional: the LoRA Q4_K_M on the 18 test tasks, 3 seeds, same setup
#                                    as the 0.829 base runs
#
# Task 6 with pruning (PRUNE_N=4 before every step): `prune` removes the PRUNE_N least important decoder
#   layers (lora/prune_layers.py, block influence on calib_traces.txt) and builds the pruned model alone as
#   Q4_K_M + its own traces imatrix (the "pruning without repair" ablation, and the file for the Pi speed
#   check). `prune_score` scores that file on the test split. `train` and `quantize` then repair the
#   pruned model with LoRA. Traces still come from the full 4B, so the full model teaches the pruned one.
#     PRUNE_N=4 bash lora/run_lora.sh setup|traces|data   (as above; same traces and data as the full model)
#     PRUNE_N=4 bash lora/run_lora.sh prune          ~20 min: prune + GGUF + imatrix + Q4_K_M
#     PRUNE_N=4 bash lora/run_lora.sh prune_score    ~1 h: pruned, no repair, 18 test tasks x 3 seeds
#     PRUNE_N=4 bash lora/run_lora.sh train          LoRA repair on the pruned model
#     PRUNE_N=4 bash lora/run_lora.sh quantize       merged -> imatrix -> Q4_K_M
#     PRUNE_N=4 bash lora/run_lora.sh score          pruned + repaired, 18 test tasks x 3 seeds
#
# POOL=1 (before every step): more training tasks. `traces` also runs the 44 other BFCL long-context
#   tasks that use TradingBot or MessageAPI (POOL_ALL=1: all 167 non-split tasks; never a test task),
#   `data` trains on those plus our dev tasks, keeping 1 version of turns the model always passes
#   (EASY_MAX) and up to 4 of the others. Validation stays on the same 3 dev tasks. Outputs get the
#   name lora-r16-pool, so the first run's files are kept. Example: POOL=1 bash lora/run_lora.sh traces
#
# OUT_DIR: outputs to keep (traces, data, adapter, the final GGUF; a few GB). Finished work is skipped,
#   so after an interruption run `setup` again, then the step you were on.
# WORK: scratch that `setup` rebuilds (llama.cpp, Qwen3-4B in HF and F16 GGUF form): about 45 GB.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
OUT_DIR=${OUT_DIR:-$REPO/outputs/lora}         # outputs/ is in .gitignore
WORK=${WORK:-$REPO/outputs/lora_work}
SEEDS=${SEEDS:-0 1 2 3}                        # trace seeds
SCORE_SEEDS=${SCORE_SEEDS:-0 1 2}
POOL=${POOL:-0}
POOL_ALL=${POOL_ALL:-0}
POOL_SEEDS=${POOL_SEEDS:-$SEEDS}
EASY_MAX=${EASY_MAX:-1}
PRUNE_N=${PRUNE_N:-0}                          # Task 6: decoder layers to remove before the LoRA repair
if [[ $PRUNE_N -gt 0 ]]; then NAME=${NAME:-lora-r16-prune$PRUNE_N}
elif [[ $POOL == 1 ]]; then NAME=${NAME:-lora-r16-pool}; else NAME=${NAME:-lora-r16}; fi
TRAIN_ARGS=${TRAIN_ARGS:---rank 16 --alpha 32 --lr 1e-4 --epochs 2 --grad-accum 8}
MAX_LEN=${MAX_LEN:-8192}                       # with the filter, 4B contexts stay under ~7.1k tokens
LLAMA_REPO=${LLAMA_REPO:-https://github.com/ggml-org/llama.cpp}
LLAMA_COMMIT=${LLAMA_COMMIT:-efbf6e80a5c121584736b5face7cfced9da707dd}   # the Pi build (quant/config.py)
BFCL_COMMIT=${BFCL_COMMIT:-6ea57973c7a6097fd7c5915698c54c17c5b1b6c8}    # harness/README.md
MODEL_ID=Qwen/Qwen3-4B
PREFIX=qwen3-4b

LLAMA_DIR=$WORK/llama.cpp
BIN=$WORK/bin
MODELS=$WORK/models
BASE=$MODELS/Qwen3-4B
F16=$MODELS/$PREFIX-f16.gguf                   # collects the traces
CALIB=$REPO/quant/artifacts/calib_traces.txt   # the team's traces calibration text (16 dev tasks)
BFCL=$REPO/third_party/gorilla/berkeley-function-call-leaderboard
TRACES=$OUT_DIR/results/lora_traces_$PREFIX
DATA=$OUT_DIR/data/lora_$PREFIX
POOL_SPLIT=$OUT_DIR/data/pool_split_$PREFIX.json
POOL_TRACES=$OUT_DIR/results/lora_traces_pool_$PREFIX
[[ $POOL == 1 ]] && DATA=$OUT_DIR/data/lora_pool_$PREFIX
DATA=${DATA_DIR:-$DATA}                         # DATA_DIR: train on another data folder (e.g. build_decision_data)
RUN=$OUT_DIR/runs/$PREFIX-$NAME
OUT_MODELS=$OUT_DIR/models
LORA_Q=$OUT_MODELS/$PREFIX-$NAME-q4_k_m.gguf   # the file for the Pi
PRUNED=$MODELS/Qwen3-4B-prune$PRUNE_N          # pruned HF model (scratch)
PRUNED_Q=$OUT_MODELS/$PREFIX-prune$PRUNE_N-q4_k_m.gguf   # pruned, no repair (ablation + Pi speed check)
TRAIN_BASE=$BASE                               # the model LoRA trains on and merges into
[[ $PRUNE_N -gt 0 ]] && TRAIN_BASE=$PRUNED
SCORE_OUT=$OUT_DIR/results/lora_eval
SPLIT=splits/tasks_TradingBot_MessageAPI.json
NGPU=${NGPU:-$(nvidia-smi -L 2>/dev/null | grep -c '^GPU' || true)}

export BFCL LLAMA_DIR
log() { echo "[$(date +%T)] $*"; }
need() { [[ -e "$1" ]] || { echo "missing $1: run '$2' first" >&2; exit 1; }; }
free_gb() { df -BG --output=avail "$1" 2>/dev/null | tail -1 | tr -dc '0-9'; }

start_server() {   # start_server <model> <port>: llama-server for the template check
  "$BIN/llama-server" -m "$1" -c 16384 -ngl 99 --jinja -np 1 -fa off --cache-ram 2048 \
    --host 127.0.0.1 --port "$2" > "$WORK/server_$2.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 300); do curl -sf "http://127.0.0.1:$2/health" >/dev/null && return 0; sleep 1; done
  echo "llama-server did not start, see $WORK/server_$2.log" >&2; exit 1
}

run_lanes() {      # run_lanes "<seeds>" <function> [args]: one lane per GPU, seeds dealt out round-robin
  local seeds=($1); shift
  local n=$NGPU i j mine pids=() rc=0
  (( n > ${#seeds[@]} )) && n=${#seeds[@]}
  (( n < 1 )) && n=1
  for ((i = 0; i < n; i++)); do
    mine=""
    for ((j = i; j < ${#seeds[@]}; j += n)); do mine+="${seeds[j]} "; done
    ( set -o pipefail
      export CUDA_VISIBLE_DEVICES=$i LANE_SEEDS="${mine% }" LANE_PORT=$((8081 + 2 * i))
      "$@" 2>&1 | sed -u "s/^/[gpu$i] /" ) &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  return $rc
}

step_setup() {
  mkdir -p "$OUT_DIR" "$WORK" "$BIN" "$MODELS"
  nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader
  log "$NGPU GPU(s); model $MODEL_ID"
  echo "  free disk: $WORK $(free_gb "$WORK") GB, $OUT_DIR $(free_gb "$OUT_DIR") GB"

  log "python packages"
  pip install -q "peft>=0.13" huggingface_hub
  # peft raises (instead of skipping) when an old torchao is installed; torchao is not used here
  if ! python3 -c "from peft.import_utils import is_torchao_available as f; f()" >/dev/null 2>&1; then
    log "removing an installed torchao version that peft rejects (not used by this pipeline)"
    pip uninstall -y -q torchao
  fi
  python3 - <<'EOF'
import torch, transformers, peft
v = tuple(int(x) for x in transformers.__version__.split(".")[:2])
print(f"  torch {torch.__version__}, transformers {transformers.__version__}, peft {peft.__version__}")
assert v >= (4, 51), "Qwen3 needs transformers >= 4.51"
assert torch.cuda.is_available(), "no CUDA GPU found"
EOF

  log "BFCL at ${BFCL_COMMIT:0:9}, list cap"
  if [[ ! -d "$REPO/third_party/gorilla/.git" ]]; then
    git clone -q --filter=blob:none --sparse https://github.com/ShishirPatil/gorilla.git "$REPO/third_party/gorilla"
    git -C "$REPO/third_party/gorilla" sparse-checkout set berkeley-function-call-leaderboard
  fi
  git -C "$REPO/third_party/gorilla" checkout -q "$BFCL_COMMIT"
  (cd "$REPO" && python3 scripts/cap_long_context.py >/dev/null && python3 scripts/cap_long_context.py --status)

  log "llama.cpp at ${LLAMA_COMMIT:0:9}"
  [[ -d "$LLAMA_DIR/.git" ]] || git clone -q --filter=blob:none "$LLAMA_REPO" "$LLAMA_DIR"
  git -C "$LLAMA_DIR" checkout -q "$LLAMA_COMMIT"
  local arch gpu cache
  arch=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
  gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1 | tr ' ' '_')
  cache=$OUT_DIR/bin/${LLAMA_COMMIT:0:9}-$gpu
  if [[ ! -x "$cache/llama-server" || ! -x "$cache/llama-quantize" || ! -x "$cache/llama-imatrix" ]]; then
    log "building llama-server, llama-quantize, llama-imatrix for CUDA arch $arch (20-40 min, first time only)"
    # flags as quant/pipeline.py (tested on T4s), plus static linking so the binaries can be cached
    cmake -S "$LLAMA_DIR" -B "$LLAMA_DIR/build-cuda" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$arch" \
      -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF \
      -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_CUDA_NO_VMM=ON -DBUILD_SHARED_LIBS=OFF > "$WORK/cmake.log" 2>&1 \
      || { tail -20 "$WORK/cmake.log"; exit 1; }
    cmake --build "$LLAMA_DIR/build-cuda" --config Release -j "$(nproc)" \
      --target llama-server llama-quantize llama-imatrix > "$WORK/build.log" 2>&1 \
      || { tail -30 "$WORK/build.log"; exit 1; }
    mkdir -p "$cache"
    cp "$LLAMA_DIR"/build-cuda/bin/{llama-server,llama-quantize,llama-imatrix} "$cache/"
  fi
  for t in llama-server llama-quantize llama-imatrix; do ln -sf "$cache/$t" "$BIN/$t"; done
  "$BIN/llama-server" --version 2>&1 | grep -m1 version

  log "Qwen3-4B on $MODELS"
  [[ -f "$BASE/config.json" ]] || python3 -c "from huggingface_hub import snapshot_download as d; d('$MODEL_ID', local_dir='$BASE')" >/dev/null
  [[ -f "$F16" ]] || python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$BASE" --outtype f16 --outfile "$F16" \
    > "$WORK/convert_f16.log" 2>&1 || { tail -5 "$WORK/convert_f16.log"; exit 1; }
  echo "  free disk after setup: $WORK $(free_gb "$WORK") GB"

  log "self-tests (no model)"
  (cd "$REPO" && BFCL_ROOT="$BFCL" bash tests/run_mock_tests.sh > "$WORK/mock_tests.log" 2>&1) \
    && echo "  harness mock tests: passed" || { echo "  harness mock tests FAILED:"; tail -20 "$WORK/mock_tests.log"; exit 1; }
  # discover inside tests/: some Python setups have another package named "tests" installed, which hides
  # this repo's tests/ folder (it has no __init__.py) from "python3 -m unittest tests/test_lora_data.py"
  (cd "$REPO" && python3 -m unittest discover -s tests -p test_lora_data.py 2>&1 | tail -1)
  log "setup done"
}

lane_traces() {
  cd "$REPO" && MODEL="$F16" LLAMA_SERVER="$BIN/llama-server" OUT_ROOT="$TRACES" SEEDS="$LANE_SEEDS" \
    PORT="$LANE_PORT" bash lora/sample_dev.sh
}

lane_pool_traces() {
  cd "$REPO" && MODEL="$F16" LLAMA_SERVER="$BIN/llama-server" OUT_ROOT="$POOL_TRACES" SEEDS="$LANE_SEEDS" \
    PORT="$LANE_PORT" SPLIT="$POOL_SPLIT" EXTRA="" CLASSES="$POOL_CLASSES" bash lora/sample_dev.sh
}

step_traces() {
  need "$F16" setup
  log "traces: seeds $SEEDS -> $TRACES on $NGPU GPU(s) (finished seeds are skipped)"
  run_lanes "$SEEDS" lane_traces
  [[ $POOL == 1 ]] || return 0
  if [[ ! -f "$POOL_SPLIT" ]]; then
    (cd "$REPO" && python3 -m lora.make_pool_split --bfcl-root "$BFCL" --split "$SPLIT" --out "$POOL_SPLIT" \
       $([[ $POOL_ALL == 1 ]] && echo --all))
  fi
  POOL_CLASSES=$(python3 -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['classes']))" "$POOL_SPLIT")
  export POOL_CLASSES
  log "extra-task traces: $(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))['trace']))" \
    "$POOL_SPLIT") tasks, seeds $POOL_SEEDS -> $POOL_TRACES (finished seeds are skipped)"
  run_lanes "$POOL_SEEDS" lane_pool_traces
}

step_data() {
  need "$F16" setup
  ls -d "$TRACES"/seed[0-9]* >/dev/null 2>&1 || { echo "no traces in $TRACES: run 'traces' first" >&2; exit 1; }
  log "training set -> $DATA"
  if [[ $POOL == 1 ]]; then
    need "$POOL_SPLIT" "POOL=1 traces"
    ls -d "$POOL_TRACES"/seed[0-9]* >/dev/null 2>&1 || { echo "no traces in $POOL_TRACES: run 'POOL=1 ... traces'" >&2; exit 1; }
    (cd "$REPO" && python3 -m lora.build_sft_data \
       $(ls -d "$TRACES"/seed[0-9]* "$POOL_TRACES"/seed[0-9]* | grep -v '\.partial\.') \
       --model-match "$PREFIX" --split "$POOL_SPLIT" --easy-max "$EASY_MAX" --out "$DATA")
    python3 -c "import json,sys; m=json.load(open(sys.argv[1])); print('  examples', m['examples'], 'approx tokens', m['approx_tokens'])" "$DATA/manifest.json"
  else
  (cd "$REPO" && python3 -m lora.build_sft_data $(ls -d "$TRACES"/seed[0-9]* | grep -v '\.partial\.') \
     --model-match "$PREFIX" --split "$SPLIT" --out "$DATA")
  fi
  log "template check: training text vs llama-server's"
  start_server "$F16" 8091
  (cd "$REPO" && python3 -m lora.check_template --model "$BASE" --data "$DATA/train.jsonl" \
     --server-url http://127.0.0.1:8091 -n 5) || { kill $SERVER_PID; exit 1; }
  kill $SERVER_PID
}

step_train() {
  need "$DATA/train.jsonl" data
  need "$TRAIN_BASE/config.json" "$([[ $PRUNE_N -gt 0 ]] && echo prune || echo setup)"
  log "dry run (renders and tokenizes every example); base model $TRAIN_BASE"
  (cd "$REPO" && python3 -m lora.train_lora --model "$TRAIN_BASE" --data "$DATA" --out "$RUN" --max-len "$MAX_LEN" \
     $TRAIN_ARGS --dry-run 2>&1 | tail -25)
  log "training -> $RUN (GPU 0)"
  (cd "$REPO" && CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
     python3 -m lora.train_lora --model "$TRAIN_BASE" --data "$DATA" --out "$RUN" --max-len "$MAX_LEN" $TRAIN_ARGS)
}

step_quantize() {
  local adapter=$RUN/adapter_best
  [[ -d "$adapter" ]] || adapter=$RUN/adapter
  need "$adapter" train
  need "$TRAIN_BASE/config.json" setup
  mkdir -p "$OUT_MODELS"
  # three 8 GB copies exist at once (merged HF, BF16 master, F16 for the imatrix); the base F16 is not
  # needed here and `setup` rebuilds it if traces or data are run again
  if [[ -f "$F16" && $(free_gb "$WORK") -lt 30 ]]; then
    log "low disk ($(free_gb "$WORK") GB): removing the base F16 GGUF for now"
    rm -f "$F16"
  fi
  # The three 8 GB intermediates (merged HF folder, BF16 master, F16 for the imatrix) go to scratch ($WORK),
  # only the final files to $OUT_DIR. Scratch paths are fixed first: in "A=x B=$A cmd" bash assigns left to
  # right, so B would see the new A.
  local scratch=$MODELS
  log "merge, BF16 master, traces imatrix recomputed on the merged model, whole model to Q4_K_M"
  echo "  scratch: $scratch ($(free_gb "$scratch") GB free); outputs: $OUT_MODELS ($(free_gb "$OUT_MODELS") GB free)"
  (cd "$REPO" && CUDA_VISIBLE_DEVICES=0 ADAPTER="$adapter" NAME="$NAME" BASE="$TRAIN_BASE" PREFIX="$PREFIX" \
     MASTER_TYPE=bf16 QUANTS=Q4_K_M IMATRIX_CALIB="$CALIB" MASTER_DIR="$scratch" \
     MERGED_DIR="$scratch/$PREFIX-$NAME-hf" MODELS="$OUT_MODELS" QUANTIZE="$BIN/llama-quantize" \
     IMATRIX_TOOL="$BIN/llama-imatrix" EXPECTED_COMMIT="${LLAMA_COMMIT:0:9}" CLEANUP=1 KEEP_F16="${KEEP_F16:-0}" \
     bash lora/convert_to_gguf.sh)
  log "for the Pi: $LORA_Q"
  [[ ${KEEP_F16:-0} == 1 ]] && log "merged F16 kept for probing: $MODELS/$PREFIX-$NAME-f16.gguf"
  return 0
}

step_prune() {
  [[ $PRUNE_N -gt 0 ]] || { echo "set PRUNE_N (e.g. PRUNE_N=4)" >&2; exit 1; }
  need "$BASE/config.json" setup
  need "$BIN/llama-imatrix" setup
  mkdir -p "$OUT_MODELS"
  if [[ ! -f "$PRUNED/config.json" ]]; then
    log "scoring the layers on $CALIB and removing $PRUNE_N -> $PRUNED"
    (cd "$REPO" && CUDA_VISIBLE_DEVICES=0 python3 -m lora.prune_layers --model "$BASE" --out "$PRUNED" \
       --n "$PRUNE_N" --calib "$CALIB")
  fi
  cp "$PRUNED/prune_info.json" "$OUT_DIR/prune${PRUNE_N}_info.json"
  python3 -c "import json,sys; i=json.load(open(sys.argv[1])); print('  dropped', i['dropped'], '| layers', i['layers_before'], '->', i['layers_after'], '| held-out perplexity', round(i['ppl_before'],3), '->', round(i['ppl_after'],3))" "$PRUNED/prune_info.json"
  if [[ ! -f "$PRUNED_Q" ]]; then
    local bf16=$MODELS/$PREFIX-prune$PRUNE_N-bf16.gguf f16=$MODELS/$PREFIX-prune$PRUNE_N-f16.gguf
    local imat=$OUT_MODELS/$PREFIX-prune$PRUNE_N-imatrix.gguf
    log "GGUF: the pruned model must convert and load in llama.cpp (spec, Task 6)"
    python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$PRUNED" --outtype bf16 --outfile "$bf16" > "$WORK/convert_prune.log" 2>&1 \
      || { tail -10 "$WORK/convert_prune.log"; exit 1; }
    python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$PRUNED" --outtype f16 --outfile "$f16" >> "$WORK/convert_prune.log" 2>&1 \
      || { tail -10 "$WORK/convert_prune.log"; exit 1; }
    log "traces imatrix recomputed on the pruned model (same settings as quant/: 400 x 512)"
    "$BIN/llama-imatrix" -m "$f16" -f "$CALIB" -o "$imat" -ngl 99 -c 512 -b 512 --chunks 400 \
      --parse-special --no-ppl 2>&1 | tail -3
    log "Q4_K_M -> $PRUNED_Q"
    "$BIN/llama-quantize" --imatrix "$imat" "$bf16" "$PRUNED_Q" Q4_K_M 2>&1 | tail -2
    rm -f "$f16"
    (cd "$OUT_MODELS" && sha256sum "$(basename "$PRUNED_Q")" > "$PREFIX-prune$PRUNE_N-sha256.txt")
  fi
  log "load check: llama-server starts on the pruned Q4_K_M"
  start_server "$PRUNED_Q" 8093
  curl -sf http://127.0.0.1:8093/props | python3 -c "import json,sys; p=json.load(sys.stdin); print('  loaded:', p.get('model_path'), '| n_ctx', p.get('default_generation_settings',{}).get('n_ctx'))"
  kill $SERVER_PID
  ls -l "$PRUNED_Q"
  log "for the Pi speed check: $PRUNED_Q  (scp it to the Pi's ~/models/)"
}

lane_prune_score() {
  cd "$REPO" && LLAMA_SERVER="$BIN/llama-server" OUT_ROOT="$SCORE_OUT" SEEDS="$LANE_SEEDS" PORT="$LANE_PORT" \
    WHICH=test MODEL="$PRUNED_Q" NAME="gpu_${PREFIX}_q4_k_m_traces_prune${PRUNE_N}_filt" bash lora/eval.sh
}

step_prune_score() {
  need "$PRUNED_Q" prune
  need "$BIN/llama-server" setup
  log "pruned (no repair) Q4_K_M on the test split, seeds $SCORE_SEEDS (filter + prompt caching, -fa off)"
  run_lanes "$SCORE_SEEDS" lane_prune_score
  (cd "$REPO" && python3 -m lora.compare "$SCORE_OUT"/gpu_${PREFIX}_q4_k_m_traces_prune${PRUNE_N}_filt_test_seed*)
}

lane_score() {
  cd "$REPO" && LLAMA_SERVER="$BIN/llama-server" OUT_ROOT="$SCORE_OUT" SEEDS="$LANE_SEEDS" PORT="$LANE_PORT" \
    WHICH=test MODEL="$LORA_Q" NAME="gpu_${PREFIX}_q4_k_m_traces_${NAME}_filt" bash lora/eval.sh
}

step_score() {
  need "$LORA_Q" quantize
  need "$BIN/llama-server" setup
  log "LoRA Q4_K_M on the test split, seeds $SCORE_SEEDS (filter + prompt caching, -fa off)"
  run_lanes "$SCORE_SEEDS" lane_score
  (cd "$REPO" && python3 -m lora.compare "$SCORE_OUT"/gpu_${PREFIX}_q4_k_m_traces_${NAME}_filt_test_seed*)
  echo "Compare with base 4B Q4_K_M + traces, same setup: 0.829 +- 0.013 official per-turn, 0.556 sessions"
  echo "(results/gpu_4b_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed*, feature/harness-bfcl-scoring)."
}

case "${1:-}" in
  setup)    step_setup ;;
  traces)   step_traces ;;
  data)     step_data ;;
  train)    step_train ;;
  quantize) step_quantize ;;
  score)    step_score ;;
  prune)    step_prune ;;
  prune_score) step_prune_score ;;
  *) sed -n '2,32p' "$0"; exit 1 ;;
esac
