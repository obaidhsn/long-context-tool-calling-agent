# LoRA fine-tuning (Task 6): Qwen3-1.7B F16 and Qwen3-4B quantized

LoRA on Qwen3-1.7B (deployed on the Pi as F16 GGUF) or Qwen3-4B (deployed quantized; see the 4B
section). Training runs on a CUDA GPU (the
machine that made the `gpu_bf16_think_*` results); nothing here runs on the Pi except the
final model.

## The idea

- **Training data = the model's own correct answers, dev split only.** We run the 21 dev
  tasks (20 BFCL `trace` + L5) several times with thinking on, keep the turns that both
  checkers pass, and train on those requests. Ground-truth replays can't be used directly:
  they contain no thinking text, and the baseline runs with thinking on.
- **One example = one request, exactly as the model saw it.** The harness sends earlier
  assistant replies back without their thinking, so the target is only the newest reply:
  `<think>…</think>` + text + tool calls + `<|im_end|>`. Loss is on the target only.
- **No quantization step.** Train on the original BF16 HF weights, then either merge and
  convert to F16 GGUF, or convert the adapter alone and load it with `--lora`.
- **Leak protection.** `build_sft_data` stops if any run contains a test task. Hyperparameters
  are chosen on 3 held-out *dev* tasks (`WHICH=val`); the test split is scored once at the end.

## Files

| File | Step | What it does |
|---|---|---|
| `sample_dev.sh` | 1 | Starts llama-server (BF16 GGUF, GPU) and runs the dev split once per seed |
| `collect_traces.py` | 1 | `harness.run` plus `transcripts.jsonl`: every request and reply in full |
| `build_sft_data.py` | 2 | Keeps clean passing turns, leak check, train/val split, writes `data/lora/` |
| `check_template.py` | 2b | Checks HF renders prompts exactly like llama-server |
| `train_lora.py` | 3 | PEFT LoRA in BF16, gradient checkpointing, loss on target tokens only |
| `merge_lora.py`, `convert_to_gguf.sh` | 4 | Merged F16 GGUF + adapter-only F16 GGUF + checksums |
| `eval.sh`, `compare.py` | 5 | Harness scoring over seeds; mean ± sd table |
| `qwen3_chat_template.jinja` | tests | The exact template llama-server reported in `/props` (gpu_bf16 seed0 run) |
| `../tests/test_lora_data.py` | tests | Leak check, turn selection, train/val separation, target location in the template |

## Run it (GPU machine, from the repo root)

Both `sample_dev.sh` and `eval.sh` run the harness with `--cache-prompt --filter-outputs` (the final
setup since 10 Dec), so the model is trained on the same shortened tool outputs it sees in use, and
the examples are much shorter. Set `FLAGS=""` for the older unfiltered setup. Compare base and LoRA
with the same FLAGS.

```bash
pip install -r lora/requirements.txt        # after a CUDA build of torch
export BFCL=third_party/gorilla/berkeley-function-call-leaderboard
python3 -m unittest tests/test_lora_data.py -v

# 1. traces: about 37 min per seed (6 seeds: about 4 h, unattended)
MODEL=~/models/qwen3-1.7b-bf16.gguf SEEDS="0 1 2 3 4 5" nohup bash lora/sample_dev.sh > results/lora_sample.log 2>&1 &

# 2. dataset (prints examples, approx tokens, dev tasks with no passing turn)
python3 -m lora.build_sft_data results/lora_traces/seed* \
    --split splits/tasks_TradingBot_MessageAPI.json --out data/lora
# 2b. with a llama-server --jinja running (e.g. start sample_dev.sh's command by hand):
python3 -m lora.check_template --model ~/models/Qwen3-1.7B --data data/lora/train.jsonl --server-url http://127.0.0.1:8081

# 3. train (dry run first: renders and tokenizes everything, prints one decoded target)
python3 -m lora.train_lora --model ~/models/Qwen3-1.7B --data data/lora --out runs/lora_r16 --dry-run
python3 -m lora.train_lora --model ~/models/Qwen3-1.7B --data data/lora --out runs/lora_r16

# 4. GGUFs (llama.cpp at efbf6e80a)
ADAPTER=runs/lora_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh

# 5. choose on val, then test once
MODEL=~/models/qwen3-1.7b-f16.gguf        NAME=f16_base     WHICH=val bash lora/eval.sh
MODEL=~/models/qwen3-1.7b-lora-r16-f16.gguf NAME=f16_lora_r16 WHICH=val bash lora/eval.sh
MODEL=~/models/qwen3-1.7b-lora-r16-f16.gguf NAME=f16_lora_r16 WHICH=test bash lora/eval.sh
```

Then copy the merged GGUF to the Pi and measure it like `qwen3-1.7b-f16.gguf`
(`MODEL=… bash scripts/baseline_bench.sh`, plus a few harness sessions).

## Qwen3-4B

**4B can't run in F16 on the Pi**: about 9.9 GiB at 16k context against 8 GB of RAM
(`docs/qwen3_4b_memory.md` on `feature/qwen3-4b-memory`). So 4B trains on the original BF16 weights
like 1.7B, and the merged model is then quantized the way `scripts/make_qwen3_4b_ggufs.sh` does it
(BF16 master GGUF, then plain `llama-quantize`). Which format goes to the Pi (Q8_0 or Q4_K_M) is
decided by that memory sweep; `QUANTS` makes both.

```bash
hf download Qwen/Qwen3-4B --local-dir ~/models/Qwen3-4B
python3 ~/llama.cpp/convert_hf_to_gguf.py ~/models/Qwen3-4B --outtype f16  --outfile ~/models/qwen3-4b-f16.gguf
python3 ~/llama.cpp/convert_hf_to_gguf.py ~/models/Qwen3-4B --outtype bf16 --outfile ~/models/qwen3-4b-bf16.gguf
for q in Q8_0 Q4_K_M; do ~/llama.cpp/build-cuda/bin/llama-quantize ~/models/qwen3-4b-bf16.gguf ~/models/qwen3-4b-${q,,}.gguf $q; done

# 1. traces from the 4B model itself (F16 GGUF on the GPU)
MODEL=~/models/qwen3-4b-f16.gguf OUT_ROOT=results/lora_traces_qwen3-4b bash lora/sample_dev.sh
# 2. dataset; --model-match stops if any run used another model
python3 -m lora.build_sft_data results/lora_traces_qwen3-4b/seed* --model-match qwen3-4b \
    --split splits/tasks_TradingBot_MessageAPI.json --out data/lora_qwen3-4b
# 3. train
python3 -m lora.train_lora --model ~/models/Qwen3-4B --data data/lora_qwen3-4b --out runs/qwen3-4b-lora-r16
# 4. merged BF16 master -> Q8_0 + Q4_K_M, plus adapter-only GGUF
BASE=~/models/Qwen3-4B PREFIX=qwen3-4b MASTER_TYPE=bf16 QUANTS="Q8_0 Q4_K_M" \
  ADAPTER=runs/qwen3-4b-lora-r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
# 5. base vs LoRA in the SAME format
export MANIFEST=data/lora_qwen3-4b/manifest.json
MODEL=~/models/qwen3-4b-q8_0.gguf          NAME=qwen3-4b_q8_0_base     WHICH=val bash lora/eval.sh
MODEL=~/models/qwen3-4b-lora-r16-q8_0.gguf NAME=qwen3-4b_q8_0_lora-r16 WHICH=val bash lora/eval.sh
```

4B notes (estimates, not measured):
- **GPU:** the 4B weights are about 8 GB in BF16. Plan on a 24 GB+ card (L4, A100, RTX 3090/4090).
  On 16 GB, `--max-len 8192` may fit but drops the long examples.
- **Time:** about 2.4x the 1.7B compute per token, so training takes roughly 1-3.5 h. Trace collection is
  slower too; time the first seed.
- **Quantizing after training can erase part of the gain**, more at Q4_K_M than at Q8_0. That's why
  step 5 compares base and LoRA in the same format. If Q4_K_M loses the gain, the fallback is
  training against the dequantized Q4_K_M weights (not implemented yet).
- **Baseline:** 4B so far has one seed, Q8_0 on a host CPU: 0.787 official per-turn accuracy,
  3/18 sessions. Score the base model over 3 seeds in the chosen format before comparing.

## Qwen3-4B: fine-tune, then the whole model to Q4_K_M + traces imatrix (`run_lora.sh`)

The model to beat is base Qwen3-4B Q4_K_M + traces imatrix with the tool-output filter and prompt caching:
0.829 +- 0.013 official per-turn accuracy and 0.556 sessions passed on the test split, 3 seeds, GPU
(`results/gpu_4b_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed*`, branch `feature/harness-bfcl-scoring`).
`lora/run_lora.sh` trains a LoRA on Qwen3-4B and produces the same format, so the two compare directly:

```bash
bash lora/run_lora.sh setup      # every session: BFCL, llama.cpp efbf6e80a (CUDA), Qwen3-4B (HF + F16 GGUF), self-tests
bash lora/run_lora.sh traces     # dev split, F16 model, filter + prompt caching, seeds 0-3 (resumable)
bash lora/run_lora.sh data       # training set (dev tasks only, leak and model checks), template check
bash lora/run_lora.sh train      # dry run, then LoRA training (rank 16, BF16 weights frozen)
bash lora/run_lora.sh quantize   # merge -> BF16 master -> traces imatrix recomputed on the merged model
                                 # (quant/ settings: calib_traces.txt, 400 x 512) -> whole model Q4_K_M
bash lora/run_lora.sh score      # optional: the LoRA model on the 18 test tasks, 3 seeds, same setup as the base
```

The file for the Pi is `$OUT_DIR/models/qwen3-4b-lora-r16-q4_k_m.gguf`. Q4_K_M keeps parts of `attn_v` and
`ffn_down` at 6-bit by design, as in the base model's file; no other mixed-precision recipe is applied.

Settings are environment variables: `OUT_DIR` (outputs to keep, default `outputs/lora`), `WORK` (scratch,
default `outputs/lora_work`, about 45 GB), `SEEDS`, `SCORE_SEEDS`, `NAME`, `TRAIN_ARGS`, `MAX_LEN` (default
8192: with the filter, 4B contexts stayed under about 7.1k tokens). Finished seeds and files are skipped, so
after an interruption run `setup` again and continue with the step you were on. llama-server runs with
`-fa off` and `--cache-ram 2048` (its default 8 GiB host-RAM prompt cache per server ran servers out of
memory in quant/). With 2 or more GPUs, `traces` and `score` run one llama-server per GPU.

### Second run: more training tasks (`POOL=1`)

The first LoRA (`lora-r16`, 21 dev tasks) scored about the same as the base model. Its data are the
model's own correct answers, so turns it rarely gets right give it little to learn from. `POOL=1` adds
the BFCL long-context tasks that are in neither our test nor our dev split: by default the 44 that use
TradingBot or MessageAPI together with one other tool class (`POOL_ALL=1`: all 167). They are other
scenarios, so the test set stays untouched (`lora/make_pool_split.py`; the leak check still refuses any
test task). Turns the model passed in every seed keep 1 version (`EASY_MAX=1`), the others up to 4, so
harder turns weigh more. Validation uses the same 3 dev tasks as the first run.

```bash
POOL=1 bash lora/run_lora.sh traces     # the first run's traces are reused; then the extra tasks
POOL=1 bash lora/run_lora.sh data
POOL=1 bash lora/run_lora.sh train
POOL=1 bash lora/run_lora.sh quantize   # -> $OUT_DIR/models/qwen3-4b-lora-r16-pool-q4_k_m.gguf
POOL=1 bash lora/run_lora.sh score
```

Outputs are named `lora-r16-pool`, so the first run's files are kept. `POOL_SEEDS` sets the seeds for the
extra tasks (default: `SEEDS`).

## Task 6: depth pruning + LoRA repair (Qwen3-4B)

The spec's Task 6 asks for at least one further compression step; structured pruning with a light recovery
fine-tune is one of its three options. Here: remove the `PRUNE_N` least important of Qwen3-4B's 36 decoder
layers, then repair the shallower model with the LoRA pipeline above. The traces come from the full 4B, so
the full model teaches the pruned one. Removing whole layers keeps a standard Qwen3 graph, so the model
converts to GGUF and runs in llama.cpp unchanged (`prune` checks both).

How layers are ranked (`lora/prune_layers.py`): block influence from ShortGPT, BI = mean over tokens of
1 - cos(layer input, layer output), on 64 chunks of 512 tokens of `quant/artifacts/calib_traces.txt`
(dev tasks only). Lowest BI goes first; the first and last layers are never removed. `prune_info.json`
keeps every layer's score and the held-out perplexity before and after.

```bash
export PRUNE_N=4                    # 4 of 36 layers, about 11% fewer weights
bash lora/run_lora.sh setup         # every session
bash lora/run_lora.sh traces        # full 4B F16 on the dev tasks (skip if already done)
bash lora/run_lora.sh data
bash lora/run_lora.sh prune         # ~20 min: prune, GGUF, imatrix, Q4_K_M, load check
bash lora/run_lora.sh prune_score   # ~1 h: pruned WITHOUT repair, 18 test tasks x 3 seeds (ablation)
bash lora/run_lora.sh train         # LoRA repair on the pruned model
bash lora/run_lora.sh quantize      # merged -> imatrix -> Q4_K_M
bash lora/run_lora.sh score         # pruned + repaired, 18 test tasks x 3 seeds
```

Files: `$OUT_DIR/models/qwen3-4b-prune4-q4_k_m.gguf` (pruned only) and
`$OUT_DIR/models/qwen3-4b-lora-r16-prune4-q4_k_m.gguf` (pruned + repaired); copy either to the Pi's
`~/models/` for the speed check. Compare both with the base 4B Q4_K_M + traces imatrix:
0.829 +- 0.013 official per-turn, 30/54 sessions (`results/gpu_4b_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed*`).
Push `$OUT_DIR/results/lora_eval/` and `$OUT_DIR/prune4_info.json` for the report.

Checked here (CPU, tiny random Qwen3, `tests/test_prune_layers.py`): the lowest-score layers are removed
and the ends kept, the rest are renumbered so the KV cache still lines up (greedy output with and without
the cache is identical), and the pruned model saves and reloads. Not checked here: the GGUF conversion and
the real 4B scores, which `prune` does on the GPU before any training.

## Starting settings and how to change them

- `--rank 16 --alpha 32 --lr 1e-4 --epochs 2 --grad-accum 8`, all 7 projection layers. With
  this little data, watch `val_loss` in `train_log.jsonl`: if it rises after the first
  evaluation, lower `--epochs` or `--lr`, or use `adapter_best/`.
- `--max-per-turn 4` (build): at most 4 sampled versions of the same (task, turn), preferring
  different action sequences, so easy turns don't dominate.
- `--dtype auto`: bf16 on GPUs with native bf16 (A100, L4, RTX 30xx/40xx), fp16 with loss
  scaling otherwise (T4, V100). The run stops if the loss is not finite 3 times.
- Out of GPU memory: `--max-len 12288` (drops the longest examples; the count is printed),
  or `--attn flash_attention_2` if flash-attn is installed.

## What is and isn't verified

Verified here (no GPU): the leak check, turn selection and train/val separation (unit tests);
that with the real Qwen3 template the prompt is an exact prefix of the full text and the
target is `<think>…</think>…<|im_end|>`, with earlier same-turn steps shown without
thinking, as at inference; that `collect_traces` records each request (deep copy) against a
stub server; shell syntax; Python compiles; `compare.py` on the existing GPU results.

Not verified yet, check on the GPU machine:
- `train_lora.py`, `merge_lora.py` and the conversion have not run (no torch/GPU here). Run
  `--dry-run` first.
- HF vs llama-server rendering: run `check_template.py` before training (it assumes
  llama-server's `/apply-template` accepts `tools`).
- GPU memory at 16k tokens and the training time (estimate: 30 min–1.5 h).
- Whether LoRA helps. The FP16 test baseline is 0.649 ± 0.113 official per-turn accuracy over
  3 seeds; a gain smaller than that spread is not evidence.
- That the merged model scores the same in F16 as in BF16: score the merged GGUF on the GPU
  before using Pi time.

### Decision-point probe (`lora/probe_decisions.py`, `lora/probe.sh`)

Before training on answers at the base model's failure points, this checks whether right answers
exist there. `find` lists every real failure point in the dev traces (a failed turn with no earlier
failure in the session, at the first step where the model left the expected calls) with its exact
request from `transcripts.jsonl`. `probe.sh` sends each point K times to a model and grades the first
action: right (the expected next call), lookup (another read call), wrong, no_call or invalid. `report`
compares models. It looks at the first action only, not at whether the turn would then pass.

### Training on the issues (`lora/build_decision_data.py`)

Builds a training set from the right answers the probe found at failure points, gathered from as many
dev tasks as possible (our dev split and the extra BFCL tasks of `make_pool_split.py`). It balances by
issue, not by task: at most `--per-point` answers per point, `--per-task` per task and `--per-kind`
per kind of mistake. Whole tasks are held out (the split's 3 val tasks plus `--holdout-frac` of the
others): their points go to `val.jsonl`, so the validation loss measures the decision on tasks never
trained on, and to `probe_heldout.jsonl`, to probe each issue before and after training. Normal
examples from `build_sft_data` are mixed in (`--normal-ratio`) so the model doesn't start making calls
where none are needed. Train on it with `DATA_DIR=<folder> NAME=<name> bash lora/run_lora.sh train`;
`KEEP_F16=1` on `quantize` keeps the merged F16 for the probe.
