"""Qwen3 forward pass with an explicit, fake-quantized KV cache.

The Hugging Face weights are loaded, but attention is computed here so the cache is fully under
our control and independent of the transformers Cache API (which changes between releases).
`validate_against_hf` checks this forward against the Hugging Face model before any result counts.
"""

from __future__ import annotations

import math
import time

import torch
import torch.nn.functional as F

from .kvcache import KVCache
from .methods import Method, get


class Engine:
    def __init__(self, model_id: str, max_ctx: int, device: str = "cuda", dtype = torch.float16,
                 method: str = "f16", prefill_chunk: int = 1024):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        t0 = time.time()
        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype = dtype)
        except TypeError:                      # newer transformers renamed the argument
            model = AutoModelForCausalLM.from_pretrained(model_id, dtype = dtype)
        self.model = model.to(device = self.device, dtype = dtype).eval()
        config = self.model.config
        self.config = config
        self.n_heads = config.num_attention_heads
        self.n_kv = config.num_key_value_heads
        self.head_dim = getattr(config, "head_dim", None) or config.hidden_size // self.n_heads
        self.groups = self.n_heads // self.n_kv
        self.layers = self.model.model.layers
        self.max_ctx = max_ctx
        self.prefill_chunk = prefill_chunk
        scaling = getattr(config, "rope_scaling", None)
        if scaling and scaling.get("rope_type", scaling.get("type")) not in (None, "default"):
            raise RuntimeError(f"rope scaling {scaling} is not implemented in kvsim.engine")
        if getattr(config, "use_sliding_window", False):
            raise RuntimeError("sliding-window attention is not implemented in kvsim.engine")
        theta = float(getattr(config, "rope_theta", 1_000_000.0))
        inv_freq = 1.0 / (theta ** (torch.arange(0, self.head_dim, 2, dtype = torch.float32) / self.head_dim))
        positions = torch.arange(max_ctx, dtype = torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim = -1)
        self.cos = emb.cos().to(self.device, dtype)
        self.sin = emb.sin().to(self.device, dtype)
        self.eos_ids = self._eos_ids()
        self.cache = self.new_cache(get(method), max_ctx)
        self.load_seconds = time.time() - t0

    def _eos_ids(self) -> set:
        ids = set()
        for token in ("<|im_end|>", "<|endoftext|>"):
            token_id = self.tokenizer.convert_tokens_to_ids(token)
            if isinstance(token_id, int) and token_id >= 0:
                ids.add(token_id)
        generation = getattr(self.model, "generation_config", None)
        eos = getattr(generation, "eos_token_id", None)
        if isinstance(eos, int):
            ids.add(eos)
        elif isinstance(eos, (list, tuple)):
            ids.update(eos)
        return ids

    def new_cache(self, method: Method, max_ctx: int) -> KVCache:
        return KVCache(len(self.layers), self.n_kv, self.head_dim, max_ctx, method, self.device, self.dtype)

    # ------------------------------------------------------------------ forward
    @staticmethod
    def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        half = x.shape[-1] // 2
        rotated = torch.cat((-x[..., half:], x[..., :half]), dim = -1)
        return x * cos + rotated * sin

    @torch.inference_mode()
    def forward(self, ids: torch.Tensor, cache: KVCache, all_logits: bool = False) -> torch.Tensor:
        """Process `ids` (1-D) at positions cache.length.. and return logits (FP32) for the last
        token, or for every token if all_logits."""
        start = cache.length
        n = ids.shape[0]
        end = start + n
        if end > cache.max_ctx:
            raise ValueError(f"context full: {end} > {cache.max_ctx}")
        target = cache.target(end)
        cos, sin = self.cos[start:end], self.sin[start:end]
        if n > 1:
            query_pos = torch.arange(start, end, device = self.device)[:, None]
            key_pos = torch.arange(end, device = self.device)[None, :]
            mask = (key_pos <= query_pos).repeat(self.groups, 1)           # [groups * n, end]
        else:
            mask = None
        hidden = self.model.model.embed_tokens(ids).float()                # residual stream in FP32
        scale = 1.0 / math.sqrt(self.head_dim)
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            x = layer.input_layernorm(hidden).to(self.dtype)
            q = attention.q_proj(x).view(n, self.n_heads, self.head_dim)
            k = attention.k_proj(x).view(n, self.n_kv, self.head_dim)
            v = attention.v_proj(x).view(n, self.n_kv, self.head_dim)
            q = attention.q_norm(q).to(self.dtype).transpose(0, 1)          # [heads, n, d]
            k = attention.k_norm(k).to(self.dtype).transpose(0, 1)          # [kv, n, d]
            v = v.transpose(0, 1)
            q = self._rotate(q, cos, sin)
            k = self._rotate(k, cos, sin)
            cache.write(index, start, k, v, target)
            keys = cache.k[index, :, :end].unsqueeze(0)
            values = cache.v[index, :, :end].unsqueeze(0)
            # grouped-query attention without copying K/V: the query heads that share one KV head
            # (q head i uses KV head i // groups) become extra query rows of that head
            grouped = q.reshape(self.n_kv, self.groups * n, self.head_dim).unsqueeze(0)
            out = F.scaled_dot_product_attention(grouped, keys, values, attn_mask = mask, scale = scale)
            out = out[0].reshape(self.n_heads, n, self.head_dim).transpose(0, 1).reshape(n, -1)
            hidden = hidden + attention.o_proj(out).float()
            x = layer.post_attention_layernorm(hidden).to(self.dtype)
            hidden = hidden + layer.mlp(x).float()
        cache.commit(end, target)
        if not all_logits:
            hidden = hidden[-1:]
        hidden = self.model.model.norm(hidden).to(self.dtype)
        return self.model.lm_head(hidden).float()

    def prefill(self, ids: torch.Tensor, cache: KVCache, all_logits: bool = False, chunk: int | None = None):
        chunk = chunk or self.prefill_chunk
        outputs = []
        logits = None
        for begin in range(0, ids.shape[0], chunk):
            logits = self.forward(ids[begin:begin + chunk], cache, all_logits)
            if all_logits:
                outputs.append(logits)
        return torch.cat(outputs) if all_logits else logits

    # ------------------------------------------------------------------ checks
    @torch.inference_mode()
    def validate_against_hf(self, ids: list, chunk: int = 128) -> dict:
        """Compare this forward (FP16 cache, chunked prefill, then token-by-token decode) with the
        Hugging Face model on the same tokens."""
        tokens = torch.tensor(ids, device = self.device)
        reference = self.model(tokens[None]).logits[0].float()
        cache = self.new_cache(get("f16"), len(ids) + 8)
        split = len(ids) - 16
        ours = [self.prefill(tokens[:split], cache, all_logits = True, chunk = chunk)]
        for position in range(split, len(ids)):
            ours.append(self.forward(tokens[position:position + 1], cache))
        ours = torch.cat(ours)
        # rows where the transformers reference itself overflowed (FP16) are left out and counted
        usable = torch.isfinite(reference).all(-1)
        usable_decode = usable.clone()
        usable_decode[:split] = False
        log_ref = F.log_softmax(reference, -1)
        log_ours = F.log_softmax(ours, -1)
        kld = (log_ref.exp() * (log_ref - log_ours)).sum(-1)
        top1 = (reference.argmax(-1) == ours.argmax(-1)).float()
        result = {"tokens": len(ids), "kld_mean": kld[usable].mean().item(), "kld_max": kld[usable].max().item(),
                  "top1_agree": top1[usable].mean().item(), "decode_kld_mean": kld[usable_decode].mean().item(),
                  "reference_nonfinite_rows": int((~usable).sum().item()),
                  "finite": bool(torch.isfinite(ours).all().item())}
        result["passed"] = (result["finite"] and usable.sum().item() >= len(ids) // 2 and result["kld_mean"] < 0.01 and result["top1_agree"] > 0.95
                            and result["decode_kld_mean"] < 0.02)
        del cache
        torch.cuda.empty_cache()
        return result

    def render(self, messages: list, tools: list | None, thinking: bool) -> list:
        text = self.tokenizer.apply_chat_template(messages, tools = tools or None, add_generation_prompt = True,
                                                  tokenize = False, enable_thinking = thinking)
        return self.tokenizer(text, add_special_tokens = False).input_ids
