#!/bin/bash
# 4B memory check on the Pi: why does llama-server peak at ~7.5 GB, and how do we bring it down?
#
# Runs the first turn of the demo task (a1_demo_1) once per server variant, same settings as the final
# runs (Q4_K_M + traces imatrix, -t 2 -tb 4 -fa off, prompt caching, tool-output filter):
#   default        as the 18-task 4B run           (-c 16384, weights memory-mapped)
#   nommap         --load-mode none                (no mmap: weights read into RAM once, no file-backed copy;
#                                                   our llama.cpp efbf6e80a replaced --no-mmap with --load-mode)
#   c8k            -c 8192                         (half the KV cache; our 4B sessions peak at 6,761 tokens)
#   nommap_c8k     both
# For each it logs the server's peak RSS split into anonymous memory (llama.cpp's own buffers) and
# file-backed memory (the mmapped GGUF), plus the lowest MemAvailable of the whole Pi during the run.
#
#   bash scripts/pi_mem_check.sh                 # all four, ~20-25 min
#   VARIANTS="default nommap" bash scripts/pi_mem_check.sh
# Output: results/pi_mem_<variant>/ (normal run folder + mem_samples.tsv) and results/pi_mem_check.md
cd "$(dirname "$0")/.." || exit 1
B="third_party/gorilla/berkeley-function-call-leaderboard"
MODEL="${MODEL:-qwen3-4b-q4_k_m-traces}"
VARIANTS="${VARIANTS:-default nommap c8k nommap_c8k}"
BIN="$HOME/llama.cpp/build-baseline/bin/llama-server"
[ -f "$HOME/models/$MODEL.gguf" ] || { echo "model not found: $HOME/models/$MODEL.gguf"; exit 1; }
pgrep -f llama-server >/dev/null && { echo "a llama-server is already running (pkill -f llama-server)"; exit 1; }

sampler() {  # sampler <file>: every 2 s, server RSS split + the Pi's MemAvailable
  echo -e "t\trss_mib\tanon_mib\tfile_mib\tmem_available_mib" > "$1"
  while true; do
    pid=$(pgrep -x llama-server | head -1)   # the server process itself (the harness command line also contains "llama-server -m")
    a=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo)
    if [ -n "$pid" ] && [ -r /proc/$pid/status ]; then
      read -r rss anon file < <(awk '/^VmRSS/ {r=$2} /^RssAnon/ {a=$2} /^RssFile/ {f=$2} END {print int(r/1024), int(a/1024), int(f/1024)}' /proc/$pid/status)
      echo -e "$(date +%T)\t$rss\t$anon\t$file\t$a" >> "$1"
    fi
    sleep 2
  done
}

for v in $VARIANTS; do
  case $v in
    default)    FLAGS="-c 16384" ;;
    nommap)     FLAGS="-c 16384 --load-mode none" ;;
    c8k)        FLAGS="-c 8192" ;;
    nommap_c8k) FLAGS="-c 8192 --load-mode none" ;;
    *) echo "unknown variant $v"; continue ;;
  esac
  OUT="results/pi_mem_$v"
  [ -f "$OUT/sessions.jsonl" ] && { echo "skip $v (done)"; continue; }
  rm -rf "$OUT"; mkdir -p "$OUT"
  while [ "$(vcgencmd measure_temp | tr -dc '0-9.' | cut -d. -f1)" -ge 60 ]; do sleep 10; done
  echo "$(date +%T) $v: $FLAGS"
  sampler "$OUT/mem_samples.tsv" & SP=$!
  python3 -m harness.run --bfcl-root "$B" --extra-tasks data/demo_tasks.jsonl --ids a1_demo_1 --max-turns 1 \
    --cache-prompt --filter-outputs --thinking on --seed 0 \
    --launch-server "$BIN -m $HOME/models/$MODEL.gguf $FLAGS -t 2 -tb 4 -fa off --jinja -np 1 --port 8080 --cache-ram 0" \
    --out "$OUT" > "$OUT.log" 2>&1
  kill $SP 2>/dev/null; pkill -f llama-server; sleep 3
  tail -1 "$OUT.log"
done

python3 - "$VARIANTS" <<'PY'
import csv, json, sys
from pathlib import Path
rows = ["| variant | peak RSS MiB | of which own buffers (anon) | of which mapped file | lowest MemAvailable MiB | turn 1 passed | first call s |",
        "|---|---|---|---|---|---|---|"]
for v in sys.argv[1].split():
    d = Path(f"results/pi_mem_{v}")
    if not (d / "sessions.jsonl").is_file():
        continue
    s = json.loads((d / "sessions.jsonl").read_text().splitlines()[0])
    m = list(csv.DictReader(open(d / "mem_samples.tsv"), delimiter="\t"))
    # peak RSS from the harness monitor (it tracks the launched server's pid); the split from our samples,
    # only if they caught the server (runs before the pgrep fix sampled the wrong process)
    peak = max(m, key=lambda r: int(r["rss_mib"])) if m else {}
    if int(peak.get("rss_mib") or 0) < 500:
        peak = {}
    low = min((int(r["mem_available_mib"]) for r in m), default=None)
    rows.append(f"| {v} | {s.get('peak_server_rss_mib', 0):.0f} | {peak.get('anon_mib','-')} | {peak.get('file_mib','-')} | {low} | "
                f"{s['turns_passed']}/{s['n_turns_run']} | {s['warm_time_to_first_call_ms']/1000:.0f} |")
Path("results/pi_mem_check.md").write_text("# 4B memory check on the Pi (demo task, turn 1)\n\n" + "\n".join(rows) + "\n")
print("\n".join(rows)); print("-> results/pi_mem_check.md")
PY
