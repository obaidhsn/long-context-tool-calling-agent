"""KV-cache methods compared in the study, and their storage cost. No torch needed here.

Every method stores the cache as fake-quantized FP16: values are quantized and immediately
dequantized in place, so attention sees exactly what a real low-bit cache would return. The
quality numbers are therefore those of the real format; speed is not (see README).

Spec fields
  kind  "sym8"  llama.cpp q8_0: blocks of 32 along the head dimension, one FP16 scale
        "sym4"  llama.cpp q4_0: blocks of 32, one FP16 scale, values -8..7
        "asym"  min-max (scale and zero point in FP16), `bits` bits, groups of 32
  axis  "token"   one group = 32 channels of one token (per-token)
        "channel" one group = 32 tokens of one channel (per-channel, KIVI's choice for keys)

KIVI (Liu et al., ICML 2024): keys per-channel, values per-token, asymmetric, and the most
recent `residual` tokens kept in full precision until they fill a group.
"""

from __future__ import annotations

from dataclasses import dataclass, field

GROUP = 32                       # group size, tokens (per-channel) or channels (per-token)
LAYERS, KV_HEADS, HEAD_DIM = 28, 8, 128          # Qwen3-1.7B
ELEMENTS_PER_TOKEN = LAYERS * KV_HEADS * HEAD_DIM   # for K, and again for V


@dataclass(frozen = True)
class Spec:
    kind: str = "none"           # none | sym8 | sym4 | asym
    bits: int = 16
    axis: str = "token"          # token | channel

    def bits_per_element(self) -> float:
        if self.kind == "none":
            return 16.0
        if self.kind == "sym8":
            return (GROUP * 8 + 16) / GROUP          # 8.5, as llama.cpp q8_0
        if self.kind == "sym4":
            return (GROUP * 4 + 16) / GROUP          # 4.5, as llama.cpp q4_0
        return self.bits + 2 * 16 / GROUP            # scale + zero point per group


@dataclass(frozen = True)
class Method:
    name: str
    k: Spec = field(default_factory = Spec)
    v: Spec = field(default_factory = Spec)
    residual: int = 0            # most recent tokens kept in FP16
    label: str = ""

    @property
    def quantized(self) -> bool:
        return self.k.kind != "none" or self.v.kind != "none"

    @property
    def channel_aligned(self) -> bool:
        return self.k.axis == "channel" or self.v.axis == "channel"

    def kib_per_token(self, context: int) -> float:
        """Average cache size per token at a given context length, residual window included."""
        full = min(context, self.residual + (GROUP - 1 if self.channel_aligned else 0)) if self.quantized else context
        share_full = full / max(1, context)
        bits = 0.0
        for spec in (self.k, self.v):
            bits += share_full * 16 + (1 - share_full) * spec.bits_per_element()
        return ELEMENTS_PER_TOKEN * bits / 8 / 1024

    def gib_at(self, context: int) -> float:
        return self.kib_per_token(context) * context / 1024 / 1024


METHODS = {
    "f16": Method("f16", label = "FP16 cache (reference)"),
    "q8_0": Method("q8_0", Spec("sym8", 8), Spec("sym8", 8), label = "llama.cpp q8_0 / q8_0 (sanity check)"),
    "q4_0": Method("q4_0", Spec("sym4", 4), Spec("sym4", 4), label = "llama.cpp q4_0 / q4_0"),
    "asym4_pt": Method("asym4_pt", Spec("asym", 4, "token"), Spec("asym", 4, "token"),
                       label = "4-bit min-max, keys and values per-token"),
    "kivi4_r0": Method("kivi4_r0", Spec("asym", 4, "channel"), Spec("asym", 4, "token"),
                       label = "KIVI 4-bit, no residual window"),
    "kivi4": Method("kivi4", Spec("asym", 4, "channel"), Spec("asym", 4, "token"), residual = 128,
                    label = "KIVI 4-bit, 128-token residual"),
    "kivi2_r0": Method("kivi2_r0", Spec("asym", 2, "channel"), Spec("asym", 2, "token"),
                       label = "KIVI 2-bit, no residual window"),
    "kivi2": Method("kivi2", Spec("asym", 2, "channel"), Spec("asym", 2, "token"), residual = 128,
                    label = "KIVI 2-bit, 128-token residual"),
}

# llama.cpp numbers from the earlier Kaggle study (results/quant/SUMMARY.md, F16 weights,
# 8k windows of the same held-out traces), used as a sanity check for the simulation.
LLAMA_CPP_REFERENCE_KLD = {"q8_0": 0.0003, "q4_0": 0.1565}


def get(name: str) -> Method:
    if name not in METHODS:
        raise KeyError(f"unknown KV method {name!r}; known: {', '.join(METHODS)}")
    return METHODS[name]
