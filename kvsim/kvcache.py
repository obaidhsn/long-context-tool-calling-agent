"""Fake-quantized KV cache: values are quantized and dequantized in place when written.

Layout per layer: K and V buffers [kv_heads, max_ctx, head_dim] in FP16. Tokens [0, quantized_upto)
hold dequantized low-bit values, tokens [quantized_upto, length) are still FP16 (KIVI's residual
window and an unfilled per-channel group).
"""

from __future__ import annotations

import torch

from .methods import GROUP, Method, Spec


def _sym8(x: torch.Tensor) -> torch.Tensor:
    """llama.cpp q8_0 on [..., D]: blocks of 32, d = amax / 127, q = round(x / d)."""
    shape = x.shape
    xb = x.float().reshape(*shape[:-1], shape[-1] // GROUP, GROUP)
    d = (xb.abs().amax(-1, keepdim = True) / 127.0).half().float()
    inv = torch.where(d > 0, 1.0 / d, torch.zeros_like(d))
    q = torch.round(xb * inv).clamp(-127, 127)
    return (q * d).reshape(shape).to(x.dtype)


def _sym4(x: torch.Tensor) -> torch.Tensor:
    """llama.cpp q4_0 on [..., D]: d = (signed value of largest magnitude) / -8,
    q = min(15, int(x / d + 8.5)), value = (q - 8) * d."""
    shape = x.shape
    xb = x.float().reshape(*shape[:-1], shape[-1] // GROUP, GROUP)
    index = xb.abs().argmax(-1, keepdim = True)
    d = (xb.gather(-1, index) / -8.0).half().float()
    inv = torch.where(d != 0, 1.0 / d, torch.zeros_like(d))
    q = torch.clamp(torch.trunc(xb * inv + 8.5), 0, 15)
    return ((q - 8) * d).reshape(shape).to(x.dtype)


def _asym(x: torch.Tensor, bits: int, dim: int) -> torch.Tensor:
    """Min-max quantization with an FP16 scale and zero point per group; `dim` is the axis of
    length GROUP that one group spans (the tensor is already shaped into groups)."""
    levels = (1 << bits) - 1
    xf = x.float()
    low = xf.amin(dim, keepdim = True).half().float()
    high = xf.amax(dim, keepdim = True)
    scale = ((high - low) / levels).half().float()
    inv = torch.where(scale > 0, 1.0 / scale, torch.zeros_like(scale))
    q = torch.round((xf - low) * inv).clamp(0, levels)
    return (q * scale + low).to(x.dtype)


def fake_quant(x: torch.Tensor, spec: Spec) -> torch.Tensor:
    """x: [heads, tokens, head_dim]. For axis "channel", tokens must be a multiple of GROUP."""
    if spec.kind == "none":
        return x
    if spec.kind == "sym8":
        return _sym8(x)
    if spec.kind == "sym4":
        return _sym4(x)
    heads, tokens, dim = x.shape
    if spec.axis == "token":
        grouped = x.reshape(heads, tokens, dim // GROUP, GROUP)
        return _asym(grouped, spec.bits, -1).reshape(heads, tokens, dim)
    if tokens % GROUP:
        raise ValueError(f"per-channel quantization needs whole groups of {GROUP} tokens, got {tokens}")
    grouped = x.reshape(heads, tokens // GROUP, GROUP, dim)
    return _asym(grouped, spec.bits, 2).reshape(heads, tokens, dim)


class KVCache:
    def __init__(self, layers: int, kv_heads: int, head_dim: int, max_ctx: int, method: Method,
                 device, dtype = torch.float16):
        self.k = torch.zeros(layers, kv_heads, max_ctx, head_dim, dtype = dtype, device = device)
        self.v = torch.zeros_like(self.k)
        self.max_ctx = max_ctx
        self.length = 0
        self.quantized_upto = 0
        self.set_method(method)

    def set_method(self, method: Method) -> None:
        self.method = method
        self.reset()

    def reset(self) -> None:
        self.length = 0
        self.quantized_upto = 0

    # ---- what gets quantized ----
    def target(self, length: int) -> int:
        """Tokens [0, target) must be stored quantized once the cache holds `length` tokens."""
        if not self.method.quantized:
            return 0
        target = max(0, length - self.method.residual)
        if self.method.channel_aligned:
            target = (target // GROUP) * GROUP
        return max(target, self.quantized_upto)

    def write(self, layer: int, start: int, k: torch.Tensor, v: torch.Tensor, target: int) -> None:
        """Store k, v ([kv_heads, n, head_dim]) at positions start.., then quantize up to target."""
        end = start + k.shape[1]
        if end > self.max_ctx:
            raise ValueError(f"KV cache full: {end} > {self.max_ctx}")
        self.k[layer, :, start:end] = k
        self.v[layer, :, start:end] = v
        lo = self.quantized_upto
        if target > lo:
            self.k[layer, :, lo:target] = fake_quant(self.k[layer, :, lo:target], self.method.k)
            self.v[layer, :, lo:target] = fake_quant(self.v[layer, :, lo:target], self.method.v)

    def commit(self, length: int, target: int) -> None:
        self.length = length
        self.quantized_upto = max(self.quantized_upto, target)

    def truncate(self, keep: int) -> int:
        """Keep the first `keep` tokens (prompt-prefix reuse). A per-channel group that would
        lose tokens is dropped whole, because its scales were computed with those tokens."""
        keep = min(keep, self.length)
        if keep < self.quantized_upto:
            if self.method.channel_aligned:
                keep = (keep // GROUP) * GROUP
            self.quantized_upto = keep
        self.length = keep
        return keep
