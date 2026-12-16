"""Write SUMMARY.md and summary.json for a kvsim run folder (the `full` folder of kvsim_out).

  python -m kvsim.summarize /kaggle/working/kvsim_out/full
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from .methods import LLAMA_CPP_REFERENCE_KLD, METHODS, get


def mean_sd(values: list) -> str:
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def spec_text(spec) -> str:
    if spec.kind == "none":
        return "16"
    if spec.kind in ("sym8", "sym4"):
        return f"{spec.bits} (llama.cpp)"
    return f"{spec.bits}, per-{spec.axis}"


def load_runs(root: Path) -> dict:
    runs = {}
    for scores_file in sorted((root / "harness").glob("*_seed*/bfcl_scores.json")):
        run_dir = scores_file.parent
        method, seed = run_dir.name.rsplit("_seed", 1)
        sessions = [json.loads(line) for line in (run_dir / "sessions.jsonl").read_text().splitlines() if line.strip()]
        info = json.loads((run_dir / "kv_run.json").read_text()) if (run_dir / "kv_run.json").exists() else {}
        runs.setdefault(method, []).append({"seed": int(seed), "scores": json.loads(scores_file.read_text()),
                                            "sessions": sessions, "info": info})
    return runs


def main() -> None:
    root = Path(sys.argv[1])
    lines = ["# KIVI-style KV-cache quantization (Task 5, beyond Q4_0 / Q8_0)", ""]
    lines += ["Qwen3-1.7B, FP16 weights from Hugging Face, attention and KV cache computed by `kvsim.engine`.",
              "Each method quantizes and dequantizes the cache in place (fake quantization), so quality is that of",
              "the real format; speed is not measured (no llama.cpp kernels exist for these formats).", ""]
    summary = {"kld": None, "harness": {}}

    kld_file = root / "kld.json"
    if kld_file.exists():
        kld = json.loads(kld_file.read_text())
        summary["kld"] = kld
        v = kld["validation"]
        lines += ["## 1. Quality: KL divergence from the FP16 cache", "",
                  f"{kld.get('windows')} windows of {kld['window']} tokens of held-out agent traces, processed in "
                  f"{kld['chunk']}-token chunks; KLD on the second half of each window.",
                  f"Engine check against transformers ({v['tokens']} tokens): KLD {v['kld_mean']:.5f}, "
                  f"top-1 agreement {100 * v['top1_agree']:.1f}%, decode-step KLD {v['decode_kld_mean']:.5f}.", "",
                  "| Method | K bits | V bits | Residual | KiB/token (16k) | GiB at 16k | GiB at 32k | KLD | KLD p99 | Top-1 % | llama.cpp KLD |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        f16 = get("f16")
        lines.append(f"| f16 | 16 | 16 | n/a | {f16.kib_per_token(16384):.1f} | {f16.gib_at(16384):.2f} | "
                     f"{f16.gib_at(32768):.2f} | 0 | 0 | 100 | 0 |")
        for name, m in kld["methods"].items():
            method = get(name)
            reference = LLAMA_CPP_REFERENCE_KLD.get(name)
            lines.append(f"| {name} | {spec_text(method.k)} | {spec_text(method.v)} | {method.residual or 'none'} | "
                         f"{m['kib_per_token_16k']:.1f} | {m['gib_16k']:.2f} | {m['gib_32k']:.2f} | {m['kld_mean']:.4f} | "
                         f"{m['kld_p99']:.4f} | {m['top1_agree_pct']:.2f} | {reference if reference is not None else ''} |")
        lines += ["", "Method labels: " + "; ".join(f"`{n}` {METHODS[n].label}" for n in kld["methods"]), ""]

    runs = load_runs(root)
    if runs:
        tasks = sorted({s["task"] for rs in runs.values() for r in rs for s in r["sessions"]})
        lines += ["## 2. Early-detail tasks through the harness", "",
                  f"Tasks {', '.join(tasks)}; thinking on, prompt caching on, same harness and scorer as the llama.cpp runs.",
                  "Early detail = sessions passed out of tasks x seeds.", "",
                  "| KV method | Seeds | Early detail passed | Session success | Per-turn acc. (harness) | Per-turn acc. (official) "
                  "| Turns passed | Call validity | Aborted | Decode tokens / request | Minutes / session | Prompt reused | Peak GPU GiB |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        order = [m for m in METHODS if m in runs] + [m for m in runs if m not in METHODS]
        for method in order:
            rs = sorted(runs[method], key = lambda r: r["seed"])
            sessions = [s for r in rs for s in r["sessions"]]
            passed = sum(bool(s["session_success"]) for s in sessions)
            calls = sum(s["n_calls"] for s in sessions)
            valid = sum(s["n_calls_valid"] for s in sessions)
            requests = sum(s["n_requests"] for s in sessions)
            decode = sum(s.get("total_decode_tokens", 0) for s in sessions)
            cached = sum(s.get("total_cached_tokens", 0) for s in sessions)
            prompt = sum(s.get("total_prompt_tokens", 0) for s in sessions)
            peak = max((r["info"].get("server", {}).get("peak_allocated_gib", 0) for r in rs), default = 0)
            row = {
                "seeds": [r["seed"] for r in rs], "early_detail_passed": passed, "sessions": len(sessions),
                "session_success": [r["scores"].get("official_session_success_rate") for r in rs],
                "per_turn_harness": [r["scores"].get("harness_per_turn_accuracy") for r in rs],
                "per_turn_official": [r["scores"].get("official_per_turn_accuracy") for r in rs],
                "turns_passed": sum(s["turns_passed"] for s in sessions), "turns_run": sum(s["n_turns_run"] for s in sessions),
                "call_validity": valid / calls if calls else None, "aborted": sum(bool(s["aborted"]) for s in sessions),
                "decode_per_request": decode / requests if requests else None,
                "minutes_per_session": statistics.mean(s["session_wall_ms"] for s in sessions) / 60000 if sessions else None,
                "prompt_reused": cached / prompt if prompt else None, "peak_gpu_gib": peak,
                "per_task": {t: sum(bool(s["session_success"]) for s in sessions if s["task"] == t) for t in tasks},
            }
            summary["harness"][method] = row
            clean = lambda xs: [x for x in xs if x is not None]
            validity = "n/a" if row["call_validity"] is None else f"{100 * row['call_validity']:.1f}%"
            lines.append(f"| {method} | {len(rs)} | {passed}/{len(sessions)} | {mean_sd(clean(row['session_success']))} | "
                         f"{mean_sd(clean(row['per_turn_harness']))} | {mean_sd(clean(row['per_turn_official']))} | "
                         f"{row['turns_passed']}/{row['turns_run']} | {validity} | "
                         f"{row['aborted']} | {row['decode_per_request'] or 0:.0f} | {row['minutes_per_session'] or 0:.1f} | "
                         f"{100 * (row['prompt_reused'] or 0):.0f}% | {peak:.2f} |")
        lines += ["", "### Sessions passed per task (out of seeds run)", "",
                  "| KV method | " + " | ".join(tasks) + " |", "|---|" + "---|" * len(tasks)]
        for method in order:
            row = summary["harness"][method]
            lines.append(f"| {method} | " + " | ".join(f"{row['per_task'][t]}/{len(row['seeds'])}" for t in tasks) + " |")
        lines.append("")

    lines += ["## Notes", "",
              "- Memory columns are the real storage cost of each format (scales and zero points included, the FP16",
              "  residual window counted); the simulation itself keeps an FP16 buffer.",
              "- `q8_0` and `q4_0` reproduce llama.cpp's block formats; their KLD should be close to the llama.cpp column,",
              "  which checks the simulation. Seed noise in session success is about 0.03 to 0.07 (earlier study).",
              "- Speed on the Pi is not measured: llama.cpp has no CPU kernels for per-channel 2- or 4-bit keys.", ""]
    (root / "SUMMARY.md").write_text("\n".join(lines))
    (root / "summary.json").write_text(json.dumps(summary, indent = 2, default = str))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
