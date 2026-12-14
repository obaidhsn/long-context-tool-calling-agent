"""Task 6: structured pruning of whole decoder layers (depth pruning), before a LoRA repair.

Score every decoder layer by how much it changes the hidden state on our own trace text, then drop
the N layers that change it least, and save a normal (just shallower) HF model. The result is a plain
Qwen3 model with fewer layers, so it converts to GGUF and runs in llama.cpp without any graph change.

Score (Block Influence, as in ShortGPT, Men et al. 2024): for layer i with input x and output y,
  BI_i = mean over tokens of (1 - cos(x, y)).
A layer whose output points the same way as its input mostly passes the residual stream through, so
removing it costs the least. The first and last layers are protected by default (they map embeddings in
and out and always score high in the literature).

  python3 -m lora.prune_layers --model ~/models/Qwen3-4B --out ~/models/Qwen3-4B-prune4 --n 4 \
      --calib quant/artifacts/calib_traces.txt

Writes <out>/prune_info.json: every layer's score, the dropped layers, and the perplexity on held-out
calibration chunks before and after (a quick check of the damage before the LoRA repair).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch


def chunks(tok, text: str, seq: int, n: int, offset: int = 0) -> list[torch.Tensor]:
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    out = []
    for k in range(offset, offset + n):
        s = k * seq
        if s + seq > len(ids):
            break
        out.append(ids[s:s + seq].unsqueeze(0))
    return out


def decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def block_influence(model, batches, device) -> list[float]:
    layers = decoder_layers(model)
    sums = [0.0] * len(layers)
    counts = [0] * len(layers)
    inputs: dict[int, torch.Tensor] = {}
    hooks = []

    def pre(i):
        def f(_mod, args, kwargs):
            x = args[0] if args else kwargs.get("hidden_states")
            inputs[i] = x.detach()
        return f

    def post(i):
        def f(_mod, _args, _kwargs, out):
            y = out[0] if isinstance(out, (tuple, list)) else out
            x = inputs.pop(i)
            cos = torch.nn.functional.cosine_similarity(x.float(), y.float(), dim=-1)  # [batch, seq]
            sums[i] += (1 - cos).sum().item()
            counts[i] += cos.numel()
        return f

    for i, layer in enumerate(layers):
        hooks.append(layer.register_forward_pre_hook(pre(i), with_kwargs=True))
        hooks.append(layer.register_forward_hook(post(i), with_kwargs=True))
    try:
        for b in batches:
            model(input_ids=b.to(device), use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    return [s / max(c, 1) for s, c in zip(sums, counts)]


@torch.no_grad()
def perplexity(model, batches, device) -> float:
    nll, n = 0.0, 0
    for b in batches:
        b = b.to(device)
        out = model(input_ids=b, labels=b, use_cache=False)
        nll += out.loss.item() * (b.shape[1] - 1)
        n += b.shape[1] - 1
    return math.exp(nll / max(n, 1))


def drop_layers(model, drop: list[int]) -> None:
    """Remove layers in place and renumber the rest, so the KV cache indexes them correctly."""
    keep = [l for i, l in enumerate(decoder_layers(model)) if i not in set(drop)]
    model.model.layers = torch.nn.ModuleList(keep)
    for new_idx, layer in enumerate(keep):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
    cfg = model.config
    old_n = cfg.num_hidden_layers
    cfg.num_hidden_layers = len(keep)
    lt = getattr(cfg, "layer_types", None)
    if isinstance(lt, list) and len(lt) == old_n:
        cfg.layer_types = [t for i, t in enumerate(lt) if i not in set(drop)]
    mwl = getattr(cfg, "max_window_layers", None)
    if isinstance(mwl, int) and mwl > len(keep):
        cfg.max_window_layers = len(keep)


def choose(scores: list[float], n: int, protect_first: int, protect_last: int) -> list[int]:
    L = len(scores)
    allowed = [i for i in range(L) if i >= protect_first and i < L - protect_last]
    if n > len(allowed):
        raise SystemExit(f"cannot drop {n} of {len(allowed)} unprotected layers")
    return sorted(sorted(allowed, key=lambda i: scores[i])[:n])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model folder (e.g. ~/models/Qwen3-4B)")
    ap.add_argument("--out", required=True, help="where to save the pruned HF model")
    ap.add_argument("--n", type=int, default=4, help="number of decoder layers to drop")
    ap.add_argument("--calib", default="quant/artifacts/calib_traces.txt", help="our trace text (dev tasks only)")
    ap.add_argument("--seq", type=int, default=512, help="tokens per calibration chunk")
    ap.add_argument("--samples", type=int, default=64, help="chunks used to score the layers")
    ap.add_argument("--ppl-samples", type=int, default=16, help="other chunks for the before/after perplexity")
    ap.add_argument("--protect-first", type=int, default=1)
    ap.add_argument("--protect-last", type=int, default=1)
    ap.add_argument("--drop", help="comma-separated layer ids to drop instead of choosing by score")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dtype = getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, low_cpu_mem_usage=True)
    except TypeError:  # transformers < 4.56 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, low_cpu_mem_usage=True)
    model.to(a.device).eval()
    L = len(decoder_layers(model))

    text = Path(a.calib).read_text()
    score_b = chunks(tok, text, a.seq, a.samples)
    ppl_b = chunks(tok, text, a.seq, a.ppl_samples, offset=a.samples)  # not used for scoring
    if not score_b:
        raise SystemExit(f"calibration text too short for {a.seq}-token chunks")
    print(f"{L} layers; scoring on {len(score_b)} x {a.seq} tokens, perplexity on {len(ppl_b)} other chunks")

    scores = block_influence(model, score_b, a.device)
    if a.drop:
        drop = sorted(int(x) for x in a.drop.split(","))
    else:
        drop = choose(scores, a.n, a.protect_first, a.protect_last)
    order = sorted(range(L), key=lambda i: scores[i])
    print("least important first:", ", ".join(f"{i}:{scores[i]:.4f}" for i in order[:max(8, len(drop))]))
    print("dropping layers:", drop)

    ppl_before = perplexity(model, ppl_b, a.device) if ppl_b else None
    drop_layers(model, drop)
    ppl_after = perplexity(model, ppl_b, a.device) if ppl_b else None
    if ppl_b:
        print(f"perplexity on held-out trace chunks: {ppl_before:.3f} -> {ppl_after:.3f}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for extra in ("generation_config.json",):  # keep the sampling defaults if the source has them
        src = Path(a.model) / extra
        if src.is_file() and not (out / extra).exists():
            (out / extra).write_text(src.read_text())
    info = {"source": str(a.model), "layers_before": L, "layers_after": L - len(drop), "dropped": drop,
            "method": "block influence (1 - cos(in, out)), ShortGPT" if not a.drop else "given by --drop",
            "scores": {str(i): round(s, 6) for i, s in enumerate(scores)},
            "calib": a.calib, "seq": a.seq, "samples": len(score_b),
            "ppl_before": ppl_before, "ppl_after": ppl_after, "ppl_samples": len(ppl_b),
            "seconds": round(time.time() - t0, 1)}
    (out / "prune_info.json").write_text(json.dumps(info, indent=2))
    print(f"-> {out} ({L} -> {L - len(drop)} layers), prune_info.json written")


if __name__ == "__main__":
    main()
