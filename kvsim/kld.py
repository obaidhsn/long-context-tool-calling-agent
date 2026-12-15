"""KL divergence of each KV method from the FP16 cache, on held-out agent traces.

  python -m kvsim.kld --text quant/artifacts/eval_traces.txt --out kld.json

Same text and window length as the llama.cpp KV study (8k-token windows of the 5 held-out trace
sessions): each window is processed in 512-token chunks, so later chunks attend to the quantized
cache of earlier ones, and KLD is taken on the second half of every window, where most of the
context is cached. First checks the engine against the Hugging Face model; exits 3 if that fails.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

DEFAULT_METHODS = ["q8_0", "q4_0", "asym4_pt", "kivi4_r0", "kivi4", "kivi2_r0", "kivi2"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default = "Qwen/Qwen3-1.7B")
    parser.add_argument("--text", required = True)
    parser.add_argument("--out", required = True)
    parser.add_argument("--methods", default = " ".join(DEFAULT_METHODS))
    parser.add_argument("--windows", type = int, default = 3)
    parser.add_argument("--window", type = int, default = 8192)
    parser.add_argument("--chunk", type = int, default = 512)
    parser.add_argument("--batch", type = int, default = 4, help = "methods evaluated side by side")
    parser.add_argument("--validate-tokens", type = int, default = 512)
    parser.add_argument("--dtype", default = "float16", choices = ["float16", "float32"])
    args = parser.parse_args()

    import torch
    import torch.nn.functional as F
    from .engine import Engine
    from .methods import get

    t_start = time.time()
    engine = Engine(args.model, args.window + 8, dtype = getattr(torch, args.dtype))
    print(f"model loaded in {engine.load_seconds:.0f} s", flush = True)
    text = Path(args.text).read_text(encoding = "utf-8")
    ids = engine.tokenizer(text, add_special_tokens = False).input_ids
    print(f"{len(ids)} tokens in {args.text}", flush = True)

    validation = engine.validate_against_hf(ids[:args.validate_tokens])
    print("check against transformers:", json.dumps(validation), flush = True)
    result = {"model": args.model, "text": args.text, "text_tokens": len(ids), "window": args.window,
              "chunk": args.chunk, "validation": validation, "methods": {}}
    out = Path(args.out)
    out.parent.mkdir(parents = True, exist_ok = True)
    if not validation["passed"]:
        out.write_text(json.dumps(result, indent = 2))
        print("engine does not match transformers: stopping", flush = True)
        sys.exit(3)

    windows = [ids[i * args.window:(i + 1) * args.window] for i in range(args.windows)]
    windows = [w for w in windows if len(w) == args.window]
    if not windows:
        raise SystemExit(f"text has {len(ids)} tokens, fewer than one window of {args.window}")
    result["windows"] = len(windows)
    score_from = args.window // 2
    names = [name for name in args.methods.split() if name != "f16"]
    if args.dtype == "float32":
        args.batch = min(args.batch, 2)            # FP32 caches are twice the size
    per_token = {name: [] for name in names}
    agree = {name: [] for name in names}
    for begin in range(0, len(names), args.batch):
        batch = names[begin:begin + args.batch]
        reference = engine.new_cache(get("f16"), args.window)
        caches = {name: engine.new_cache(get(name), args.window) for name in batch}
        for number, window in enumerate(windows):
            reference.reset()
            for cache in caches.values():
                cache.reset()
            tokens = torch.tensor(window, device = engine.device)
            for start in range(0, args.window, args.chunk):
                piece = tokens[start:start + args.chunk]
                log_ref = F.log_softmax(engine.forward(piece, reference, all_logits = True), -1)
                keep = max(0, score_from - start)
                for name, cache in caches.items():
                    log_q = F.log_softmax(engine.forward(piece, cache, all_logits = True), -1)
                    if keep < piece.shape[0]:
                        lr, lq = log_ref[keep:], log_q[keep:]
                        kld = (lr.exp() * (lr - lq)).sum(-1)
                        per_token[name].append(kld.cpu())
                        agree[name].append((lr.argmax(-1) == lq.argmax(-1)).float().cpu())
                    del log_q
                del log_ref
            print(f"[{time.strftime('%H:%M:%S')}] methods {', '.join(batch)}: window {number + 1}/{len(windows)} done",
                  flush = True)
        del reference, caches
        torch.cuda.empty_cache()

    for name in names:
        values = torch.cat(per_token[name])
        method = get(name)
        result["methods"][name] = {
            "label": method.label, "kld_mean": values.mean().item(),
            "kld_p99": torch.quantile(values, 0.99).item(), "kld_max": values.max().item(),
            "top1_agree_pct": 100 * torch.cat(agree[name]).mean().item(), "scored_tokens": int(values.numel()),
            "finite": bool(torch.isfinite(values).all().item()),
            "kib_per_token_16k": method.kib_per_token(16384), "gib_16k": method.gib_at(16384),
            "gib_32k": method.gib_at(32768),
        }
        print(f"{name:10s} KLD {result['methods'][name]['kld_mean']:.4f}  "
              f"top-1 {result['methods'][name]['top1_agree_pct']:.2f}%", flush = True)
    result["seconds"] = round(time.time() - t_start, 1)
    out.write_text(json.dumps(result, indent = 2))


if __name__ == "__main__":
    main()
