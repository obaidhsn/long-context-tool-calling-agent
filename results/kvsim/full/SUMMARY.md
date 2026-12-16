# KIVI-style KV-cache quantization (Task 5, beyond Q4_0 / Q8_0)

Qwen3-1.7B, FP16 weights from Hugging Face, attention and KV cache computed by `kvsim.engine`.
Each method quantizes and dequantizes the cache in place (fake quantization), so quality is that of
the real format; speed is not measured (no llama.cpp kernels exist for these formats).

## 1. Quality: KL divergence from the FP16 cache

3 windows of 8192 tokens of held-out agent traces, processed in 512-token chunks; KLD on the second half of each window.
Engine check against transformers (512 tokens): KLD 0.00002, top-1 agreement 100.0%, decode-step KLD 0.00002.

| Method | K bits | V bits | Residual | KiB/token (16k) | GiB at 16k | GiB at 32k | KLD | KLD p99 | Top-1 % | llama.cpp KLD |
|---|---|---|---|---|---|---|---|---|---|---|
| f16 | 16 | 16 | n/a | 112.0 | 1.75 | 3.50 | 0 | 0 | 100 | 0 |
| q8_0 | 8 (llama.cpp) | 8 (llama.cpp) | none | 59.5 | 0.93 | 1.86 | 0.0006 | 0.0043 | 97.75 | 0.0003 |
| q4_0 | 4 (llama.cpp) | 4 (llama.cpp) | none | 31.5 | 0.49 | 0.98 | 0.8806 | 8.4263 | 50.81 | 0.1565 |
| asym4_pt | 4, per-token | 4, per-token | none | 35.0 | 0.55 | 1.09 | 0.4491 | 5.2375 | 64.97 |  |
| kivi4_r0 | 4, per-channel | 4, per-token | none | 35.1 | 0.55 | 1.10 | 0.0014 | 0.0153 | 94.22 |  |
| kivi4 | 4, per-channel | 4, per-token | 128 | 35.7 | 0.56 | 1.11 | 0.0015 | 0.0151 | 94.61 |  |
| kivi2_r0 | 2, per-channel | 2, per-token | none | 21.2 | 0.33 | 0.66 | 0.1880 | 2.4921 | 68.33 |  |
| kivi2 | 2, per-channel | 2, per-token | 128 | 21.9 | 0.34 | 0.67 | 0.1661 | 2.4045 | 70.81 |  |

Method labels: `q8_0` llama.cpp q8_0 / q8_0 (sanity check); `q4_0` llama.cpp q4_0 / q4_0; `asym4_pt` 4-bit min-max, keys and values per-token; `kivi4_r0` KIVI 4-bit, no residual window; `kivi4` KIVI 4-bit, 128-token residual; `kivi2_r0` KIVI 2-bit, no residual window; `kivi2` KIVI 2-bit, 128-token residual

## 2. Early-detail tasks through the harness

Tasks a1_long_context_1, a1_long_context_4, a1_long_context_6; thinking on, prompt caching on, same harness and scorer as the llama.cpp runs.
Early detail = sessions passed out of tasks x seeds.

| KV method | Seeds | Early detail passed | Session success | Per-turn acc. (harness) | Per-turn acc. (official) | Turns passed | Call validity | Aborted | Decode tokens / request | Minutes / session | Prompt reused | Peak GPU GiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| f16 | 3 | 3/9 | 0.333 ± 0.000 | 0.846 ± 0.000 | 0.846 ± 0.000 | 33/39 | 100.0% | 0 | 967 | 6.4 | 85% | 7.06 |
| q4_0 | 3 | 0/9 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0.000 ± 0.000 | 0/39 | 0.0% | 0 | 2238 | 8.5 | 75% | 6.90 |
| kivi4 | 3 | 1/9 | 0.111 ± 0.192 | 0.718 ± 0.089 | 0.718 ± 0.089 | 28/39 | 95.2% | 0 | 907 | 5.9 | 85% | 6.97 |
| kivi2 | 3 | 0/9 | 0.000 ± 0.000 | 0.763 ± 0.011 | 0.763 ± 0.011 | 29/38 | 95.9% | 1 | 664 | 4.8 | 85% | 7.05 |

### Sessions passed per task (out of seeds run)

| KV method | a1_long_context_1 | a1_long_context_4 | a1_long_context_6 |
|---|---|---|---|
| f16 | 0/3 | 0/3 | 3/3 |
| q4_0 | 0/3 | 0/3 | 0/3 |
| kivi4 | 0/3 | 0/3 | 1/3 |
| kivi2 | 0/3 | 0/3 | 0/3 |

## Notes

- Memory columns are the real storage cost of each format (scales and zero points included, the FP16
  residual window counted); the simulation itself keeps an FP16 buffer.
- `q8_0` and `q4_0` reproduce llama.cpp's block formats; their KLD should be close to the llama.cpp column,
  which checks the simulation. Seed noise in session success is about 0.03 to 0.07 (earlier study).
- Speed on the Pi is not measured: llama.cpp has no CPU kernels for per-channel 2- or 4-bit keys.
