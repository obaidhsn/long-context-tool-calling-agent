#!/usr/bin/env bash
# convert_to_gguf.sh - step 4: turn a trained adapter into the GGUF files the Pi runs.
#
# Qwen3-1.7B, deployed as F16 (default):
#   ADAPTER=runs/lora_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
#
# Qwen3-4B, deployed quantized (F16 4B does not fit the Pi's 8 GB at 16k context). Same route as
# scripts/make_qwen3_4b_ggufs.sh: lossless BF16 master, then llama-quantize, plain (no imatrix):
#   BASE=~/models/Qwen3-4B PREFIX=qwen3-4b MASTER_TYPE=bf16 QUANTS="Q8_0 Q4_K_M" \
#   ADAPTER=runs/lora4b_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
#
# Qwen3-1.7B, final config (Q4_K_M + traces imatrix). The imatrix is recomputed on the MERGED model
# from the team's calibration text, with the same llama-imatrix settings as quant/ (quant/README.md,
# "Hand-off to LoRA"), then used for llama-quantize:
#   MASTER_TYPE=bf16 QUANTS=Q4_K_M IMATRIX_CALIB=quant/artifacts/calib_traces.txt \
#   ADAPTER=runs/lora_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
# (IMATRIX=file reuses an existing imatrix instead, e.g. the base model's, for comparison.)
#
# Produces:
#   $MASTER_DIR/<PREFIX>-<NAME>-<master>.gguf    merged model at MASTER_TYPE (f16 or bf16).
#                                                1.7B: this is the file the Pi runs.
#   $MODELS/<PREFIX>-<NAME>-<quant>.gguf         one per QUANTS entry, made from the master
#                                                (with the imatrix when IMATRIX or IMATRIX_CALIB is set).
#   $MODELS/<PREFIX>-<NAME>-imatrix.gguf         IMATRIX_CALIB only: the recomputed imatrix.
#   $MODELS/<PREFIX>-<NAME>-adapter-f16.gguf     adapter only, for llama-server --lora on the
#                                                unchanged base GGUF (quick A/B; some speed cost).
#   $MODELS/<PREFIX>-<NAME>-sha256.txt
#
# Use llama.cpp at the Pi's commit (efbf6e80a) so the GGUF layout and quantization match the Pi.
set -euo pipefail

ADAPTER=${ADAPTER:?set ADAPTER to the adapter folder from lora.train_lora}
NAME=${NAME:?set NAME, e.g. lora-r16}
BASE=${BASE:-$HOME/models/Qwen3-1.7B}
PREFIX=${PREFIX:-qwen3-1.7b}
MASTER_TYPE=${MASTER_TYPE:-f16}
QUANTS=${QUANTS:-}
MODELS=${MODELS:-$HOME/models}
MASTER_DIR=${MASTER_DIR:-$MODELS}           # 4B: point this at scratch disk; the master is ~8 GB
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-efbf6e80a}
PY=${PY:-python3}
QUANTIZE=${QUANTIZE:-}
IMATRIX=${IMATRIX:-}                         # existing imatrix file to quantize with
IMATRIX_CALIB=${IMATRIX_CALIB:-}             # or: calibration text to recompute it on the merged model
IMATRIX_TOOL=${IMATRIX_TOOL:-}
IMATRIX_CHUNKS=${IMATRIX_CHUNKS:-400}        # quant/ settings: -c 512 -b 512 --chunks 400 --parse-special
TENSOR_TYPES=${TENSOR_TYPES:-}               # mixed precision: file with one --tensor-type pattern per line
                                             # (quant/artifacts/recipe_mixed_tensor_types.txt, 1.7B only)
CLEANUP=${CLEANUP:-0}                        # 1: delete the merged HF folder and big GGUF intermediates at the end

case "$MASTER_TYPE" in f16|bf16) ;; *) echo "MASTER_TYPE must be f16 or bf16" >&2; exit 1 ;; esac
if [[ -n "$QUANTS" && -z "$QUANTIZE" ]]; then
  for b in build-baseline build-cuda build; do
    [[ -x "$LLAMA_DIR/$b/bin/llama-quantize" ]] && QUANTIZE="$LLAMA_DIR/$b/bin/llama-quantize" && break
  done
  [[ -x "${QUANTIZE:-}" ]] || { echo "llama-quantize not found; build it or set QUANTIZE=" >&2; exit 1; }
fi

if [[ -n "$IMATRIX" && -n "$IMATRIX_CALIB" ]]; then echo "set IMATRIX or IMATRIX_CALIB, not both" >&2; exit 1; fi
if [[ -n "$IMATRIX$IMATRIX_CALIB" && -z "$QUANTS" ]]; then echo "an imatrix only matters with QUANTS" >&2; exit 1; fi
[[ -z "$IMATRIX" || -f "$IMATRIX" ]] || { echo "IMATRIX not found: $IMATRIX" >&2; exit 1; }
[[ -z "$IMATRIX_CALIB" || -f "$IMATRIX_CALIB" ]] || { echo "IMATRIX_CALIB not found: $IMATRIX_CALIB" >&2; exit 1; }
[[ -z "$TENSOR_TYPES" || -f "$TENSOR_TYPES" ]] || { echo "TENSOR_TYPES not found: $TENSOR_TYPES" >&2; exit 1; }
if [[ -n "$IMATRIX_CALIB" && -z "$IMATRIX_TOOL" ]]; then
  for b in build-cuda build-baseline build; do
    [[ -x "$LLAMA_DIR/$b/bin/llama-imatrix" ]] && IMATRIX_TOOL="$LLAMA_DIR/$b/bin/llama-imatrix" && break
  done
  [[ -x "${IMATRIX_TOOL:-}" ]] || { echo "llama-imatrix not found; build it or set IMATRIX_TOOL=" >&2; exit 1; }
fi

commit=$(git -C "$LLAMA_DIR" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [[ "$commit" != "$EXPECTED_COMMIT"* ]]; then
  echo "WARNING: llama.cpp is at $commit, the Pi build is $EXPECTED_COMMIT. Check it out or record the difference." >&2
fi

mkdir -p "$MODELS" "$MASTER_DIR"
merged_hf=${MERGED_DIR:-$MODELS/${PREFIX}-$NAME-hf}   # set MERGED_DIR to keep this folder elsewhere
master="$MASTER_DIR/$PREFIX-$NAME-$MASTER_TYPE.gguf"
adapter_gguf="$MODELS/$PREFIX-$NAME-adapter-f16.gguf"
outputs=("$master" "$adapter_gguf")

echo "[$(date +%T)] merge -> $merged_hf"
"$PY" -m lora.merge_lora --model "$BASE" --adapter "$ADAPTER" --out "$merged_hf"

echo "[$(date +%T)] merged model ($MASTER_TYPE) -> $master"
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$merged_hf" --outtype "$MASTER_TYPE" --outfile "$master"

if [[ -n "$IMATRIX_CALIB" ]]; then
  # quant/ computed its imatrix on an F16 GGUF; do the same (F16 also runs on GPUs without bf16)
  imat_model="$master"
  if [[ "$MASTER_TYPE" != f16 ]]; then
    imat_model="$MASTER_DIR/$PREFIX-$NAME-f16.gguf"
    echo "[$(date +%T)] merged model (f16, for the imatrix) -> $imat_model"
    "$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$merged_hf" --outtype f16 --outfile "$imat_model"
  fi
  IMATRIX="$MODELS/$PREFIX-$NAME-imatrix.gguf"
  echo "[$(date +%T)] imatrix on the merged model ($IMATRIX_CHUNKS chunks of 512) -> $IMATRIX"
  "$IMATRIX_TOOL" -m "$imat_model" -f "$IMATRIX_CALIB" -o "$IMATRIX" -ngl 99 -c 512 -b 512 \
    --chunks "$IMATRIX_CHUNKS" --parse-special --no-ppl 2>&1 | tail -3
  [[ -f "$IMATRIX" ]] || { echo "llama-imatrix wrote no file" >&2; exit 1; }
  outputs+=("$IMATRIX")
fi

imat_args=()
[[ -n "$IMATRIX" ]] && imat_args=(--imatrix "$IMATRIX")
if [[ -n "$TENSOR_TYPES" ]]; then
  while IFS= read -r pat; do [[ -n "$pat" ]] && imat_args+=(--tensor-type "$pat"); done < "$TENSOR_TYPES"
fi
for q in $QUANTS; do
  out="$MODELS/$PREFIX-$NAME-$(echo "$q" | tr '[:upper:]' '[:lower:]')${TENSOR_TYPES:+-mixed}.gguf"
  echo "[$(date +%T)] quantize $q${TENSOR_TYPES:+ + recipe $(basename "$TENSOR_TYPES")}${IMATRIX:+ (imatrix $(basename "$IMATRIX"))} -> $out"
  "$QUANTIZE" ${imat_args[@]+"${imat_args[@]}"} "$master" "$out" "$q" 2>&1 | tail -2
  outputs+=("$out")
done

echo "[$(date +%T)] adapter only -> $adapter_gguf"
"$PY" "$LLAMA_DIR/convert_lora_to_gguf.py" "$ADAPTER" --base "$BASE" --outtype f16 --outfile "$adapter_gguf"

{
  echo "# llama.cpp commit: $commit"
  echo "# base: $BASE  adapter: $ADAPTER  master: $MASTER_TYPE  quants: ${QUANTS:-none}"
  echo "# tensor types: ${TENSOR_TYPES:-none}"
  echo "# imatrix: ${IMATRIX:-none}${IMATRIX_CALIB:+ (recomputed from $IMATRIX_CALIB, $IMATRIX_CHUNKS chunks)}"
  echo "# date: $(date -Iseconds 2>/dev/null || date)"
  for f in "${outputs[@]}"; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done
} > "$MODELS/$PREFIX-$NAME-sha256.txt"

ls -l "${outputs[@]}"
if [[ "$CLEANUP" == 1 ]]; then   # keep the quantized files, adapter, imatrix and checksums
  rm -rf "$merged_hf"
  [[ -n "$QUANTS" ]] && rm -f "$master"
  if [[ -n "${imat_model:-}" && "${imat_model:-}" != "$master" && "${KEEP_F16:-0}" != 1 ]]; then
    rm -f "$imat_model"           # KEEP_F16=1 keeps the merged F16 (e.g. to probe the fine-tuned model)
  fi
  echo "cleaned up intermediates"
fi
echo "Next: score on the GPU (lora/eval.sh) against the base model in the SAME format, then the Pi."
