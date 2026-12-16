"""A small OpenAI-compatible chat server over kvsim.engine, shaped like llama-server for the harness.

  python -m kvsim.server --port 8301 --ctx 32768 --method f16

Endpoints: GET /health, GET /props, GET /stats, POST /v1/chat/completions,
POST /admin/kv {"method": "kivi4"} (switch the KV method and clear the cache).

Behaviour copied from llama-server where the harness depends on it: one slot; prompt-prefix
reuse when the request sets cache_prompt; HTTP 400 when the prompt does not fit the context;
generation stops at the context end with finish_reason "length"; Qwen3 output split into
reasoning_content, content and tool_calls; `timings` with prompt_n, cache_n, prompt_ms,
predicted_n and predicted_ms.
"""

from __future__ import annotations

import argparse
import json
import re
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_output(text: str) -> tuple:
    """Split a Qwen3 completion into (reasoning, content, tool_calls). Unparsable tool-call blocks
    stay in content, as llama-server leaves them (the harness counts them as invalid calls)."""
    reasoning = ""
    rest = text
    if "</think>" in rest:
        head, rest = rest.split("</think>", 1)
        reasoning = head.replace("<think>", "", 1).strip()
    elif rest.lstrip().startswith("<think>"):
        reasoning = rest.lstrip()[len("<think>"):].strip()      # ran out of tokens while thinking
        rest = ""
    calls = []
    kept = []
    position = 0
    for match in TOOL_CALL.finditer(rest):
        kept.append(rest[position:match.start()])
        position = match.end()
        try:
            payload = json.loads(match.group(1))
            name = payload["name"]
            arguments = payload.get("arguments", {})
            if not isinstance(name, str):
                raise ValueError("name is not a string")
            if not isinstance(arguments, str):
                arguments = json.dumps(arguments, ensure_ascii = False)
            calls.append({"type": "function", "id": "call_" + uuid.uuid4().hex[:24],
                          "function": {"name": name, "arguments": arguments}})
        except Exception:
            kept.append(match.group(0))
    kept.append(rest[position:])
    content = "".join(kept).strip()
    return reasoning, content, calls


def common_prefix(a: list, b: list) -> int:
    limit = min(len(a), len(b))
    index = 0
    while index < limit and a[index] == b[index]:
        index += 1
    return index


def sample(logits, generator, temperature: float, top_k: int, top_p: float, min_p: float) -> int:
    """llama.cpp's default order: top-k, top-p, min-p on the untempered distribution, then temperature."""
    import torch

    if temperature is None or temperature <= 0:
        return int(torch.argmax(logits).item())
    k = top_k if top_k and top_k > 0 else logits.shape[-1]
    values, indices = torch.topk(logits, min(k, logits.shape[-1]))
    probs = torch.softmax(values, -1)
    keep = values.shape[0]
    if top_p is not None and top_p < 1.0:
        cumulative = torch.cumsum(probs, -1)
        keep = min(keep, int((cumulative < top_p).sum().item()) + 1)
    if min_p and min_p > 0:
        keep = min(keep, max(1, int((probs >= min_p * probs[0]).sum().item())))
    values, indices = values[:keep], indices[:keep]
    final = torch.softmax(values / temperature, -1)
    choice = torch.multinomial(final, 1, generator = generator)
    return int(indices[choice].item())


class State:
    def __init__(self, engine, model_id: str, ctx: int):
        self.engine = engine
        self.model_id = model_id
        self.ctx = ctx
        self.lock = threading.Lock()
        self.tokens: list = []        # tokens whose K/V are in the cache, in order
        self.requests = 0
        self.prefill_tokens = 0
        self.cached_tokens = 0
        self.errors = 0

    def set_method(self, name: str) -> dict:
        import torch
        from .methods import get

        with self.lock:
            self.engine.cache.set_method(get(name))
            self.tokens = []
            self.requests = self.prefill_tokens = self.cached_tokens = self.errors = 0
            torch.cuda.reset_peak_memory_stats()
            return self.props()

    def props(self) -> dict:
        method = self.engine.cache.method
        return {"engine": "kvsim (transformers weights, own attention)", "model": self.model_id,
                "n_ctx": self.ctx, "kv_method": method.name, "kv_label": method.label,
                "kv_residual": method.residual, "dtype": str(self.engine.dtype),
                "default_generation_settings": {"n_ctx": self.ctx}}

    def stats(self) -> dict:
        import torch

        return {**self.props(), "requests": self.requests, "prefill_tokens": self.prefill_tokens,
                "cached_tokens": self.cached_tokens, "errors": self.errors,
                "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "kv_buffer_gib": round(2 * self.engine.cache.k.numel() * 2 / 2**30, 3)}

    def chat(self, body: dict) -> tuple:
        import torch

        engine = self.engine
        kwargs = body.get("chat_template_kwargs") or {}
        thinking = bool(kwargs.get("enable_thinking", True))
        with self.lock:
            t_start = time.monotonic()
            ids = engine.render(body["messages"], body.get("tools"), thinking)
            if len(ids) >= self.ctx:
                return 400, {"error": {"code": 400, "type": "exceed_context_size_error",
                                       "message": f"the request exceeds the available context size "
                                                  f"({len(ids)} tokens, n_ctx {self.ctx})",
                                       "n_prompt_tokens": len(ids), "n_ctx": self.ctx}}
            cache = engine.cache
            keep = common_prefix(self.tokens, ids) if body.get("cache_prompt", False) else 0
            keep = min(keep, len(ids) - 1)                 # at least one token is evaluated
            keep = cache.truncate(keep)
            self.tokens = self.tokens[:keep]
            todo = torch.tensor(ids[keep:], device = engine.device)
            torch.cuda.synchronize()
            t0 = time.monotonic()
            logits = engine.prefill(todo, cache)[-1]
            torch.cuda.synchronize()
            prompt_ms = (time.monotonic() - t0) * 1000
            self.tokens.extend(ids[keep:])

            seed = int(body.get("seed", 0) or 0)
            generator = torch.Generator(device = engine.device).manual_seed(seed)
            budget = int(body.get("max_tokens") or 4096)
            temperature = float(body.get("temperature", 0.8))
            top_k = int(body.get("top_k", 40))
            top_p = float(body.get("top_p", 0.95))
            min_p = float(body.get("min_p", 0.05))
            generated, finish = [], "length"
            t1 = time.monotonic()
            while True:
                if not torch.isfinite(logits).all():
                    self.errors += 1
                    raise RuntimeError("non-finite logits (FP16 overflow?)")
                token = sample(logits, generator, temperature, top_k, top_p, min_p)
                generated.append(token)
                if token in engine.eos_ids:
                    finish = "stop"
                    break
                if len(generated) >= budget or cache.length >= self.ctx:
                    break
                logits = engine.forward(torch.tensor([token], device = engine.device), cache)[-1]
                self.tokens.append(token)
            torch.cuda.synchronize()
            predicted_ms = (time.monotonic() - t1) * 1000
            text_ids = [t for t in generated if t not in engine.eos_ids]
            text = engine.tokenizer.decode(text_ids, skip_special_tokens = False)
            reasoning, content, calls = parse_output(text)
            if calls:
                finish = "tool_calls"
            self.requests += 1
            self.prefill_tokens += len(ids) - keep
            self.cached_tokens += keep
            message = {"role": "assistant", "content": content}
            if reasoning:
                message["reasoning_content"] = reasoning
            if calls:
                message["tool_calls"] = calls
            response = {
                "id": "chatcmpl-" + uuid.uuid4().hex[:16], "object": "chat.completion",
                "created": int(time.time()), "model": self.model_id,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": len(generated),
                          "total_tokens": len(ids) + len(generated)},
                "timings": {"prompt_n": len(ids) - keep, "cache_n": keep, "prompt_ms": round(prompt_ms, 2),
                            "predicted_n": len(generated), "predicted_ms": round(predicted_ms, 2),
                            "total_ms": round((time.monotonic() - t_start) * 1000, 2)},
            }
            return 200, response


def make_handler(state: State):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, payload: dict) -> None:
            data = json.dumps(payload).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/health"):
                self._send(200, {"status": "ok"})
            elif self.path.startswith("/props"):
                self._send(200, state.props())
            elif self.path.startswith("/stats"):
                self._send(200, state.stats())
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except Exception:
                self._send(400, {"error": {"message": "invalid JSON"}})
                return
            try:
                if self.path.startswith("/admin/kv"):
                    self._send(200, state.set_method(body["method"]))
                elif self.path.startswith("/v1/chat/completions"):
                    code, payload = state.chat(body)
                    t = payload.get("timings", {})
                    print(f"[{time.strftime('%H:%M:%S')}] request {state.requests}: status {code}, "
                          f"prompt {payload.get('usage', {}).get('prompt_tokens', '-')} "
                          f"(new {t.get('prompt_n', '-')}, cached {t.get('cache_n', '-')}), "
                          f"generated {t.get('predicted_n', '-')} in {t.get('predicted_ms', 0) / 1000:.0f} s", flush = True)
                    self._send(code, payload)
                else:
                    self._send(404, {"error": "not found"})
            except Exception as error:
                traceback.print_exc()
                state.engine.cache.reset()          # the cache may be half-written: start clean
                state.tokens = []
                self._send(500, {"error": {"code": 500, "message": f"{type(error).__name__}: {error}"}})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default = "Qwen/Qwen3-1.7B")
    parser.add_argument("--port", type = int, default = 8301)
    parser.add_argument("--ctx", type = int, default = 32768)
    parser.add_argument("--method", default = "f16")
    parser.add_argument("--dtype", default = "float16", choices = ["float16", "float32"])
    args = parser.parse_args()

    import torch
    from .engine import Engine

    engine = Engine(args.model, args.ctx, dtype = getattr(torch, args.dtype), method = args.method)
    print(f"model loaded in {engine.load_seconds:.0f} s, KV buffers "
          f"{2 * engine.cache.k.numel() * 2 / 2**30:.2f} GiB for {args.ctx} tokens", flush = True)
    state = State(engine, args.model, args.ctx)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(state))
    print(f"kvsim server ready on port {args.port}, method {args.method}", flush = True)
    server.serve_forever()


if __name__ == "__main__":
    main()
