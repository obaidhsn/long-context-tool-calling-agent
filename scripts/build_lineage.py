"""Build the improvement lineage (spec: "one documented chain from baseline to final stack ... marked as
kept or discarded") and the Pareto plots, straight from the result folders in results/.

Pi metrics (latency, memory, power, energy, thermal) come from the Pi runs on the 4 lineage tasks that
every step ran (BFCL 100, 104, 132, 143). Accuracy comes from the host runs on all 18 test tasks, 3 seeds
(the spec allows accuracy on a host with identical weights); where only the Kaggle quantization study has
the configuration, that is used and marked.

  python3 scripts/build_lineage.py            # -> docs/lineage.md, docs/figures/pareto_*.png
"""
from __future__ import annotations

import glob
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"
TASKS = ["100", "104", "132", "143"]

# step id, change, decision, Pi folder prefix (before _<task>), host accuracy source, why
STEPS = [
    ("L0", "Baseline: BF16, default build, stateless client, no prompt cache", "baseline",
     "pi_bf16_think", ("gpu", "gpu_bf16_think_18_tasks_seed"), "spec baseline"),
    ("L1", "F16 weights instead of BF16", "kept",
     "pi_f16_think", ("gpu", "gpu_fp16_think_18_tasks_seed"), "A76 has FP16 arithmetic but no BF16, so BF16 is slow"),
    ("L2", "Native build, -fa off, -t 2 -tb 4 (core pinning tried, dropped)", "kept",
     "pi_f16_fa0_t2_think", ("same", "L1"), "runtime only: same weights as L1"),
    ("L3", "Prompt caching (each turn processes only its new tokens)", "kept",
     "pi_f16_fa0_t2_cache_think", ("gpu", "gpu_fp16_fa0_cache_think_18_tasks_seed"), "removes quadratic re-prefill"),
    ("L4", "Q8_0 weights", "kept",
     "pi_q8_0_fa0_t2_cache_think", ("gpu", "gpu_q8_0_fa0_cache_think_18_tasks_seed"), "half the bytes per decoded token"),
    ("L5a", "Q4_0 weights", "discarded",
     "pi_q4_0_fa0_t2_cache_think", ("gpu", "gpu_q4_0_fa0_cache_think_18_tasks_seed"), "accuracy drop"),
    ("L5b", "Q4_K_M weights, no imatrix", "discarded",
     "pi_q4_k_m_fa0_t2_cache_think", ("gpu", "gpu_q4_k_m_fa0_cache_think_18_tasks_seed"), "accuracy drop"),
    ("L5c", "Q4_K_M + importance matrix from our traces", "kept (with L7)",
     "pi_q4_k_m_traces_fa0_t2_cache_think", ("kaggle", "q4_k_m-traces"), "imatrix recovers most of the Q4 loss"),
    ("L6", "KV cache Q8_0 + 32k context", "discarded",
     "pi_q4_k_m_c32k_fa0_t2_cache_think", ("kaggle", "q4_k_m-traces__kv-q8_0-q8_0-c32k"), "slower on the Pi, lower accuracy"),
    ("L7", "Tool-output filter (Task 7), on Q8_0", "kept",
     "pi_q8_0_fa0_t2_cache_think_filt", ("gpu_note", "gpu_fp16_fa0_cache_think_18_tasks_filt_seed", "FP16 + filter"), "long filler lists never reach the model"),
    ("L8", "Q4_K_M + traces imatrix, with the filter", "kept",
     "pi_q4_k_m_traces_fa0_t2_cache_think_filt", ("gpu", "gpu_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed"), "1.9x faster than L7"),
    ("L9", "Qwen3-4B Q4_K_M + traces imatrix + filter (size selection)", "kept: final",
     "pi_qwen3_4b_q4_k_m_traces_fa0_t2_cache_think_filt", ("gpu", "gpu_4b_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed"), "+22 pts accuracy at 2.3 GiB weights"),
    ("L10", "Q3_K_M + traces imatrix on L9 (4B)", "discarded",
     "pi_qwen3_4b_q3_k_m_traces_fa0_t2_cache_think_filt",
     ("text", "no host run; Pi, same 15 tasks: 83.9% vs 88.7% (L9) | Pi: 8/15 vs 10/15 | -"),
     "smaller (-1.5 GB) but slower (prefill 8.4 vs 13.3 tok/s), more energy, less accurate"),
    ("L11", "Task 6: depth pruning of L9 (2/4/6/8 of 36 layers), no repair yet", "discarded (so far)", None,
     ("text", "2 layers 0.750, 4: 0.421, 6: 0.197, 8: 0.000 (Kaggle GPU sweep, 1 seed; results not in repo yet) | 2 layers 8/18, 4: 1/18 | -"),
     "even 2 layers cost 8 pts vs 0.829, for at most ~5% speed; light repair (spec) pending"),
]


def pi_folder(prefix: str, task: str) -> Path | None:
    filt = prefix.endswith("_filt")
    base = prefix[:-5] if filt else prefix
    sfx = "_filt" if filt else ""
    # _r2/_r3: re-runs of a session that did not finish (e.g. F16 task 132, memory thrash on the first try)
    for name in (f"{base}_{task}_cap500{sfx}", f"{base}_{task}{sfx}", f"{base}_{task}_cap500_r3", f"{base}_{task}_cap500_r2"):
        p = R / name / "sessions.jsonl"
        if p.is_file() and p.read_text().strip():
            return p
    return None


def pi_metrics(prefix: str | None) -> dict | None:
    if not prefix:
        return None
    S = []
    for t in TASKS:
        p = pi_folder(prefix, t)
        lines = [l for l in p.read_text().splitlines() if l.strip()] if p else []
        if lines:  # a folder without a finished session is skipped
            S.append(json.loads(lines[0]))
    if not S:
        return None
    g = lambda k: [s[k] for s in S if s.get(k) is not None]  # noqa: E731
    turns = sum(s["n_turns_run"] for s in S)
    wall = sum(s["session_wall_ms"] for s in S)
    return {"tasks": len(S), "wall_min": wall / 60000, "turn_s": wall / 1000 / turns,
            "first_call_s": st.mean(g("warm_time_to_first_call_ms")) / 1000,
            "peak_mib": max(g("peak_server_rss_mib") or [0]),
            "energy_kj": st.mean(g("energy_j_pmic")) / 1000 if g("energy_j_pmic") else None,
            "power_w": st.mean(g("mean_power_w_pmic")) if g("mean_power_w_pmic") else None,
            "max_temp": max(g("max_temp_c") or [0]), "throttled": sum(bool(x) for x in g("throttled_during")),
            "valid": sum(g("n_calls_valid")), "calls": sum(g("n_calls")),
            "pi_turns": f"{sum(s['turns_passed'] for s in S)}/{turns}",
            "aborted": sum(bool(s.get("aborted")) for s in S)}


def host_acc(src) -> dict | None:
    kind = src[0]
    if kind == "text":  # a result that is not a host run in results/ (stated with its source)
        return {"text": src[1]}
    if kind in ("gpu", "gpu_note"):
        folders = sorted(glob.glob(str(R / (src[1] + "?"))))
        if not folders:
            return None
        per, ok, n, ab = [], 0, 0, 0
        for f in folders:
            S = [json.loads(l) for l in open(Path(f) / "sessions.jsonl")]
            per.append(sum(s["turns_passed"] for s in S) / sum(s["n_turns_run"] for s in S))
            ok += sum(bool(s["session_success"]) for s in S)
            n += len(S)
            ab += sum(bool(s.get("aborted")) for s in S)
        note = "GPU" + (f", {src[2]}" if kind == "gpu_note" else "")
        return {"acc": st.mean(per), "sd": st.stdev(per) if len(per) > 1 else 0, "sessions": f"{ok}/{n}",
                "aborted": f"{ab}/{n}", "seeds": len(per), "note": note}
    if kind == "kaggle":
        rows = json.loads((R / "quant/summary.json").read_text()) if (R / "quant/summary.json").is_file() else None
        md = (R / "quant/SUMMARY.md").read_text()
        for line in md.splitlines():
            cells = [c.strip() for c in line.strip("|").split("|")]
            if len(cells) > 8 and cells[0] == src[1] and "±" in cells[3]:  # section 5 (task metrics)
                acc, sd = (float(x) for x in cells[3].split("±"))
                sess = float(cells[2].split("±")[0])
                return {"acc": acc, "sd": sd, "sessions": f"{round(sess * 54)}/54", "aborted": f"{cells[8]}/54",
                        "seeds": int(cells[1]), "note": "Kaggle quant study"}
        return None
    return None


def main():
    rows, pts = [], []
    acc_by = {}
    for sid, change, dec, prefix, src, why in STEPS:
        pi = pi_metrics(prefix)
        acc = acc_by.get(src[1]) if src[0] == "same" else host_acc(src)
        acc_by[sid] = acc
        rows.append((sid, change, dec, pi, acc, why, src))
        if pi and acc and "acc" in acc:
            pts.append((sid, dec, pi, acc))

    f = lambda x, nd=0: "-" if x is None else f"{x:,.{nd}f}"  # noqa: E731
    head = ("| Step | Change | Decision | Pi: 4-task time (min) | Pi: s per turn | Pi: first call (s) | Pi: peak RSS (MiB) "
            "| Pi: energy / session (kJ) | Pi: power (W) | Pi: max °C (throttled) | Pi: call validity | Pi: turns | "
            "Host: per-turn acc. (18 tasks) | Host: sessions | Host: aborted | Why |")
    lines = [head, "|" + "---|" * 16]
    for sid, change, dec, pi, acc, why, src in rows:
        if pi:
            pic = (f"{f(pi['wall_min'],1)} | {f(pi['turn_s'])} | {f(pi['first_call_s'])} | {f(pi['peak_mib'])} | "
                   f"{f(pi['energy_kj'],1)} | {f(pi['power_w'],2)} | {f(pi['max_temp'],1)} ({pi['throttled']}/{pi['tasks']}) | "
                   f"{pi['valid']}/{pi['calls']} | {pi['pi_turns']}" + (f" ({pi['tasks']} tasks)" if pi['tasks'] < 4 else ""))
        else:
            pic = " | ".join(["-"] * 9)
        if acc and "text" in acc:
            ac = acc["text"]
        elif acc:
            src_note = "" if acc["note"] == "GPU" else f" ({acc['note']})"
            if src[0] == "same":
                src_note = " (same weights as L1)"
            ac = f"{acc['acc']:.1%} ± {acc['sd']:.1%}{src_note} | {acc['sessions']} | {acc['aborted']}"
        else:
            ac = "- | - | -"
        lines.append(f"| {sid} | {change} | **{dec}** | {pic} | {ac} | {why} |")
    explored = [
        "## Explored, not adopted (no Pi deployment)", "",
        "| What | Result | Why not adopted | Where |",
        "|---|---|---|---|",
        "| KIVI-style KV-cache quantization (Task 5, keys per-channel, values per-token), simulated on GPU, 1.7B | "
        "KIVI-4: KLD 0.0015, 35.7 KiB/token (68% less than FP16, 40% less than q8_0); early-detail tasks 1/9 sessions "
        "(FP16 3/9), per-turn 0.718 vs 0.846 | no llama.cpp CPU kernels, so it cannot run on the Pi; costs accuracy on the "
        "long tasks. Note: the simulated q4_0 (KLD 0.88) is much worse than llama.cpp's real q4_0 (0.157), so its 0/9 is "
        "not llama.cpp's behaviour | `results/kvsim/SUMMARY.md` (PR #44) |",
        "| LoRA r16 on 4B, trained on its own correct dev answers (self-distillation) | 0.855 +- 0.037 per turn (2 seeds) vs "
        "0.829 +- 0.013 base | gain inside the seed spread: too little data to teach anything new | `results/lora_eval/` (PR #46) |",
        ""]

    md = ["# Improvement lineage: baseline to final stack", "",
          "Generated by `scripts/build_lineage.py` from the run folders in `results/`.", "",
          "- **Pi columns**: the 4 lineage tasks every step ran on the Pi (BFCL 100, 104, 132, 143), from each "
          "session's `sessions.jsonl`: total session time, mean seconds per turn, warm time to the first call, peak "
          "llama-server RSS, PMIC energy and mean power per session, highest temperature (sessions that touched a "
          "throttle flag), well-formed schema-valid calls, turns passed.",
          "- **Host columns**: per-turn accuracy (harness scorer) and sessions passed on all 18 test tasks, mean ± sd "
          "over seeds (3). The spec allows accuracy on a host with identical weights. Aborted = the session hit the "
          "16k context limit.",
          "- Each step builds on the last kept one. Discarded steps stay in the table with the reason.", "",
          *lines, "", *explored,
          "![Pareto: time vs accuracy](figures/pareto_time.png)", "",
          "![Pareto: energy vs accuracy](figures/pareto_energy.png)", "",
          "![Pareto: memory vs accuracy](figures/pareto_memory.png)", ""]
    mem = R / "pi_mem_check.md"
    if mem.is_file():  # deployment setting for the final stack: context size (docs/pi_final_checks.md)
        md += ["## Final stack memory on the Pi (context size)", "",
               *mem.read_text().splitlines()[2:], "",
               "8k context: same speed, about 1.1 GB less; 4B sessions peak at 6,761 tokens. Used for the demo.", ""]
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs/lineage.md").write_text("\n".join(md))
    print("\n".join(lines))
    plots(pts)


def plots(pts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
    figs = ROOT / "docs/figures"
    figs.mkdir(parents=True, exist_ok=True)
    specs = [("time", "wall_min", "Pi: total session time for the 4 lineage tasks (minutes, log scale)", True),
             ("energy", "energy_kj", "Pi: energy per session (kJ, log scale)", True),
             ("memory", "peak_mib", "Pi: peak llama-server memory (MiB)", False)]
    for name, key, xlabel, logx in specs:
        fig, ax = plt.subplots(figsize=(9, 5.6), dpi=160)
        fig.patch.set_facecolor("white")
        # total time only compares across steps that ran all 4 tasks (L6 ran 2); per-session values compare anyway
        P = [(sid, dec, pi[key], acc["acc"]) for sid, dec, pi, acc in pts
             if pi.get(key) and (key != "wall_min" or pi["tasks"] == len(TASKS))]
        kept = [p for p in P if not p[1].startswith("discarded")]
        # Pareto frontier: lower x and higher accuracy are better
        front, best = [], -1
        for p in sorted(P, key=lambda p: p[2]):
            if p[3] > best:
                front.append(p)
                best = p[3]
        ax.plot([p[2] for p in front], [p[3] * 100 for p in front], color=INK2, lw=1, ls="--", zorder=1,
                label="Pareto frontier")
        for sid, dec, x, y in P:
            disc = dec.startswith("discarded")
            ax.scatter(x, y * 100, s=70 if not disc else 80, marker="X" if disc else "o",
                       color=ORANGE if disc else BLUE, edgecolor="white", linewidth=2, zorder=3)
        if logx:
            ax.set_xscale("log")
        fig.canvas.draw()
        placed = []  # label boxes already drawn (display coords); try 4 spots per label, keep the first free one
        pts_px = [ax.transData.transform((x, y * 100)) for _, _, x, y in P]
        for sid, dec, x, y in sorted(P, key=lambda p: p[2]):
            for dx, dy in ((7, 5), (7, -14), (-9, 6), (-9, -14)):
                t = ax.annotate(sid, (x, y * 100), xytext=(dx, dy), textcoords="offset points", fontsize=9,
                                color=INK, ha="left" if dx > 0 else "right")
                bb = t.get_window_extent(fig.canvas.get_renderer()).expanded(1.05, 1.1)
                hits_label = any(bb.overlaps(b) for b in placed)
                hits_point = any(bb.contains(px, py) for px, py in pts_px if (px, py) != tuple(ax.transData.transform((x, y * 100))))
                if not (hits_label or hits_point):
                    placed.append(bb)
                    break
                t.remove()
            else:
                placed.append(ax.annotate(sid, (x, y * 100), xytext=(7, 5), textcoords="offset points", fontsize=9,
                                          color=INK).get_window_extent(fig.canvas.get_renderer()))
        ax.scatter([], [], marker="o", color=BLUE, label="kept")
        ax.scatter([], [], marker="X", color=ORANGE, label="discarded")
        ax.set_xlabel(xlabel, color=INK2, fontsize=10)
        ax.set_ylabel("Per-turn accuracy, 18 test tasks (%)", color=INK2, fontsize=10)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.legend(frameon=False, fontsize=9, loc="lower left" if name != "memory" else "lower right")
        titles = {"time": "Session time on the Pi against accuracy (L6 left out: it ran 2 of the 4 tasks)",
                  "energy": "Energy per session on the Pi against accuracy",
                  "memory": "Peak memory on the Pi against accuracy"}
        ax.set_title(titles[name], loc="left", fontsize=12, color=INK, pad=12)
        fig.tight_layout()
        fig.savefig(figs / f"pareto_{name}.png", facecolor="white")
        plt.close(fig)
    print(f"-> docs/lineage.md, docs/figures/pareto_{{time,energy,memory}}.png")


if __name__ == "__main__":
    main()
