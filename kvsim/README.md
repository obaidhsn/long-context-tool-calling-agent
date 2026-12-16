# kvsim: KIVI-style KV-cache quantization (Task 5, beyond Q4_0 / Q8_0)

The spec asks for KV-cache techniques beyond llama.cpp's plain q4_0 / q8_0. llama.cpp has no
kernels for them, so they are simulated on a GPU: Qwen3-1.7B's Hugging Face weights in FP16, with
attention and the KV cache computed in `engine.py`. Each method quantizes the cache and dequantizes
it back in place (fake quantization), so the model sees exactly what the low-bit cache would hold.
Quality and memory are real; speed is not measured.

| Method | Keys | Values | Residual |
|---|---|---|---|
| `f16` | 16-bit | 16-bit | n/a |
| `q8_0`, `q4_0` | llama.cpp blocks of 32 | same | none (sanity check against llama.cpp) |
| `asym4_pt` | 4-bit min-max, per-token | 4-bit per-token | none |
| `kivi4_r0`, `kivi2_r0` | 4 / 2-bit, **per-channel** (groups of 32 tokens) | per-token | none |
| `kivi4`, `kivi2` | as above | as above | last 128 tokens kept in FP16 (KIVI) |

The ablation reads left to right: asymmetric vs symmetric, per-channel vs per-token keys, residual window.

## Files
- `methods.py` methods and their storage cost (no torch)
- `kvcache.py` fake-quantized cache; `engine.py` Qwen3 forward over it, checked against transformers
- `kld.py` KL divergence from the FP16 cache on 8k windows of the held-out traces (same text as the llama.cpp study)
- `server.py` OpenAI-compatible server shaped like llama-server, so `harness.run` is used unchanged
- `orchestrate.py` smoke test, then the full study on 2 GPUs, heartbeat every 2 min, resume
- `summarize.py` writes `SUMMARY.md`
- `kaggle/kvsim_kaggle.ipynb` the Kaggle notebook

## Run
Kaggle, GPU T4 x2, Internet on: run the notebook with Save & Run All. Locally, without a GPU:
`python -m unittest kvsim.tests.test_pure` checks the output parser, sizes and summary.
