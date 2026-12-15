"""Run the whole KIVI-style KV-cache study on Kaggle (2 x T4): smoke test, then the full run.

  python -m kvsim.orchestrate

Phases
  smoke  engine check against transformers, a short KLD run, and one turn of a1_long_context_1
         with the FP16 and the KIVI 2-bit cache. The full run starts only if all of it passed.
  full   KLD of every method on 8k-token windows of held-out traces, then the early-detail
         tasks (a1_long_context_1, 4, 6) x seeds x KV configurations through the real harness.

Environment (all optional)
  SMOKE              "both" (default), "only" or "skip"
  CONFIGS            KV methods run through the harness, in priority order (default "f16 kivi4 kivi2 q4_0")
  SEEDS              default "0 1 2"
  TASKS              default "a1_long_context_1 a1_long_context_4 a1_long_context_6"
  CTX                context length of the server (default 32768)
  DEADLINE_HOURS     no job starts if it would end after this (default 11)
  HEARTBEAT_SECONDS  default 120
  OUT_DIR            default /kaggle/working/kvsim_out
  RESUME_DIR         an earlier kvsim_out: finished jobs are copied, not rerun
  MODEL_ID           default Qwen/Qwen3-1.7B
"""

from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
BFCL_ROOT = REPO / "third_party" / "gorilla" / "berkeley-function-call-leaderboard"
EVAL_TEXT = REPO / "quant" / "artifacts" / "eval_traces.txt"
LONG_TASKS = "data/long_tasks.jsonl"
MOCK = os.environ.get("KVSIM_MOCK") == "1"     # plumbing test without a GPU: replays ground truth


class Settings:
    def __init__(self):
        on_kaggle = Path("/kaggle/working").is_dir()
        self.out = Path(os.environ.get("OUT_DIR", "/kaggle/working/kvsim_out" if on_kaggle else str(REPO / "outputs" / "kvsim_out")))
        self.smoke = os.environ.get("SMOKE", "both")
        self.configs = os.environ.get("CONFIGS", "f16 kivi4 kivi2 q4_0").split()
        self.seeds = [int(s) for s in os.environ.get("SEEDS", "0 1 2").split()]
        self.tasks = os.environ.get("TASKS", "a1_long_context_1 a1_long_context_4 a1_long_context_6").split()
        self.ctx = int(os.environ.get("CTX", "32768"))
        self.deadline_hours = float(os.environ.get("DEADLINE_HOURS", "11"))
        self.heartbeat = int(os.environ.get("HEARTBEAT_SECONDS", "120"))
        resume = os.environ.get("RESUME_DIR", "").strip()
        self.resume = Path(resume) if resume else None
        self.model = os.environ.get("MODEL_ID", "Qwen/Qwen3-1.7B")
        self.dtype = os.environ.get("DTYPE", "float16")      # float32 only fits a T4 with CTX 16384


S = Settings()
T0 = time.monotonic()
LOGS = S.out / "logs"
LOGS.mkdir(parents = True, exist_ok = True)
PRINT = threading.Lock()


def log(message: str) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    with PRINT:
        print(line, flush = True)
        with open(LOGS / "orchestrator.log", "a", encoding = "utf-8") as handle:
            handle.write(line + "\n")


def elapsed() -> str:
    seconds = int(time.monotonic() - T0)
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def run(command: list, log_path: Path, gpu: int | None = None, timeout: float = 3600) -> int:
    log_path.parent.mkdir(parents = True, exist_ok = True)
    env = dict(os.environ, PYTHONUNBUFFERED = "1")
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    with open(log_path, "a", encoding = "utf-8") as handle:
        handle.write(f"\n$ {' '.join(str(c) for c in command)}\n")
        handle.flush()
        try:
            return subprocess.run([str(c) for c in command], stdout = handle, stderr = subprocess.STDOUT,
                                  cwd = str(REPO), env = env, timeout = timeout).returncode
        except subprocess.TimeoutExpired:
            handle.write(f"\n!! timed out after {timeout / 60:.0f} min\n")
            return -999


def tail(path: Path, lines: int = 15) -> str:
    try:
        return "\n".join(path.read_text(encoding = "utf-8", errors = "replace").splitlines()[-lines:])
    except FileNotFoundError:
        return "(no log)"


def count_lines(path: Path) -> int:
    try:
        with open(path, encoding = "utf-8") as handle:
            return sum(1 for line in handle if line.strip())
    except FileNotFoundError:
        return 0


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output = True, text = True, timeout = 20).stdout
        return max(1, len([line for line in out.splitlines() if line.startswith("GPU")]))
    except Exception:
        return 1


def gpu_memory() -> str:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output = True, text = True, timeout = 20).stdout
        parts = []
        for line in out.strip().splitlines():
            index, used, total, util = [x.strip() for x in line.split(",")]
            parts.append(f"GPU{index} {int(used) / 1024:.1f}/{int(total) / 1024:.0f} GiB {util}%")
        return ", ".join(parts)
    except Exception:
        return "nvidia-smi unavailable"


def http(url: str, body: dict | None = None, timeout: float = 30) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data = data, headers = {"Content-Type": "application/json"},
                                     method = "POST" if body is not None else "GET")
    with urllib.request.urlopen(request, timeout = timeout) as response:
        return json.loads(response.read())


class Lane:
    def __init__(self, index: int, gpu: int):
        self.index = index
        self.gpu = gpu
        self.port = 8301 + index
        self.url = f"http://127.0.0.1:{self.port}"
        self.process = None
        self.method = None
        self.status = "idle"
        self.status_since = time.monotonic()
        self.run_dir = None
        self.harness_log = None
        self.server_log = LOGS / f"server_lane{index}.log"

    def set_status(self, text: str, run_dir: Path | None = None, harness_log: Path | None = None) -> None:
        self.status, self.status_since, self.run_dir, self.harness_log = text, time.monotonic(), run_dir, harness_log

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def start(self, method: str) -> None:
        self.stop()
        self.set_status(f"loading model (method {method})")
        env = dict(os.environ, PYTHONUNBUFFERED = "1", CUDA_VISIBLE_DEVICES = str(self.gpu))
        handle = open(self.server_log, "a", encoding = "utf-8")
        handle.write(f"\n===== start {time.strftime('%H:%M:%S')} method {method}\n")
        handle.flush()
        command = [sys.executable, "-u", "-m", "kvsim.server", "--model", S.model,
                   "--port", str(self.port), "--ctx", str(S.ctx), "--method", method, "--dtype", S.dtype]
        if MOCK:
            command = [sys.executable, "-u", "quant/tests/mock_server_extra.py", "--bfcl-root", str(BFCL_ROOT),
                       "--port", str(self.port)]
        self.process = subprocess.Popen(command,
                                        cwd = str(REPO), env = env, stdout = handle, stderr = subprocess.STDOUT)
        deadline = time.monotonic() + 1200
        while time.monotonic() < deadline:
            if not self.alive():
                raise RuntimeError(f"lane {self.index}: server exited {self.process.returncode}\n{tail(self.server_log)}")
            try:
                if http(self.url + "/health", timeout = 5).get("status") == "ok":
                    self.method = method
                    log(f"lane {self.index} (GPU{self.gpu}): server ready, method {method}")
                    return
            except Exception:
                pass
            time.sleep(3)
        raise RuntimeError(f"lane {self.index}: server not ready after 20 min\n{tail(self.server_log)}")

    def stop(self) -> None:
        if self.alive():
            self.process.terminate()
            try:
                self.process.wait(30)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        self.method = None

    def use(self, method: str) -> None:
        if MOCK:
            if not self.alive() or self.method != method:
                self.start(method)
            return
        if not self.alive():
            self.start(method)
        elif self.method != method:
            http(self.url + "/admin/kv", {"method": method}, timeout = 120)
            self.method = method
        else:
            http(self.url + "/admin/kv", {"method": method}, timeout = 120)     # clears cache and counters


# --------------------------------------------------------------------------------------- jobs
def harness_job(lane: Lane, root: Path, method: str, seed: int, smoke: bool) -> dict:
    name = f"{method}_seed{seed}"
    run_dir = root / "harness" / name
    if (run_dir / "bfcl_scores.json").exists():
        return {"job": name, "status": "done before"}
    if S.resume and not smoke:
        previous = S.resume / "full" / "harness" / name
        if (previous / "bfcl_scores.json").exists():
            shutil.copytree(previous, run_dir, dirs_exist_ok = True)
            log(f"{name}: copied from {previous}")
            return {"job": name, "status": "resumed"}
    harness_log = root / "logs" / f"harness_{name}.log"
    failures = []
    for attempt in (1, 2):
        if run_dir.exists():
            run_dir.rename(run_dir.with_name(f"{name}.partial.{int(time.time())}"))
        lane.set_status(f"{'smoke ' if smoke else ''}harness {method} seed {seed}"
                        + (f" (attempt {attempt})" if attempt > 1 else ""), run_dir, harness_log)
        try:
            lane.use(method)
        except Exception as error:
            failures.append(f"server: {str(error).splitlines()[0]}")
            lane.stop()
            continue
        t0 = time.monotonic()
        command = [sys.executable, "-m", "harness.run", "--bfcl-root", BFCL_ROOT, "--ids", ",".join(S.tasks[:1] if smoke else S.tasks),
                   "--extra-tasks", LONG_TASKS, "--thinking", "on", "--seed", seed, "--server-url", lane.url,
                   "--cache-prompt", "--out", run_dir]
        if smoke:
            command += ["--max-turns", "1"]
        limit = (45 if smoke else 240) * 60
        limit = max(600, min(limit, T0 + S.deadline_hours * 3600 + 2400 - time.monotonic()))
        code = run(command, harness_log, timeout = limit)
        minutes = (time.monotonic() - t0) / 60
        stats = {}
        try:
            stats = http(lane.url + "/stats", timeout = 30)
        except Exception:
            pass
        if code == 0 and (run_dir / "bfcl_scores.json").exists():
            (run_dir / "kv_run.json").write_text(json.dumps({"method": method, "seed": seed, "tasks": S.tasks,
                                                             "ctx": S.ctx, "minutes": round(minutes, 1),
                                                             "attempts": attempt, "earlier_failures": failures,
                                                             "server": stats}, indent = 2))
            shutil.copy(lane.server_log, run_dir / "server_lane.log")
            return {"job": name, "status": "ok", "minutes": minutes}
        reason = f"harness exit {code}" + ("" if lane.alive() else f", server died (exit {lane.process.returncode if lane.process else '?'})")
        failures.append(reason)
        log(f"{name} failed: {reason}\n{tail(harness_log, 10)}")
        if not lane.alive():
            lane.stop()
    return {"job": name, "status": "failed", "failures": failures}


def kld_job(lane: Lane, root: Path, smoke: bool) -> dict:
    out = root / "kld.json"
    if out.exists():
        return {"job": "kld", "status": "done before"}
    if S.resume and not smoke and (S.resume / "full" / "kld.json").exists():
        shutil.copy(S.resume / "full" / "kld.json", out)
        log("kld: copied from resume dir")
        return {"job": "kld", "status": "resumed"}
    lane.stop()                                    # the KLD run needs the GPU memory
    lane.set_status(f"{'smoke ' if smoke else ''}KL divergence", harness_log = root / "logs" / "kld.log")
    command = [sys.executable, "-m", "kvsim.kld", "--model", S.model, "--text", EVAL_TEXT, "--out", out, "--dtype", S.dtype]
    if smoke:
        command += ["--windows", "1", "--window", "2048", "--methods", "q8_0 q4_0 kivi2", "--batch", "3"]
    t0 = time.monotonic()
    if MOCK:
        command = [sys.executable, "-c", "import json,sys; json.dump({'window': 8192, 'chunk': 512, 'windows': 1, "
                   "'validation': {'tokens': 512, 'kld_mean': 0.0001, 'top1_agree': 0.99, 'decode_kld_mean': 0.0001, "
                   "'passed': True}, 'methods': {'q8_0': {'kld_mean': 0.0004, 'kld_p99': 0.003, 'top1_agree_pct': 99.0, "
                   "'finite': True, 'kib_per_token_16k': 59.5, 'gib_16k': 0.93, 'gib_32k': 1.86}}}, open(sys.argv[1], 'w'))", out]
    code = run(command, root / "logs" / "kld.log", gpu = lane.gpu, timeout = (40 if smoke else 120) * 60)
    status = "ok" if code == 0 and out.exists() else "failed"
    if status == "failed":
        log(f"KLD failed (exit {code}):\n{tail(root / 'logs' / 'kld.log', 20)}")
    return {"job": "kld", "status": status, "minutes": (time.monotonic() - t0) / 60, "exit": code}


# ---------------------------------------------------------------------------------- heartbeat
class Progress:
    def __init__(self):
        self.phase = "setup"
        self.total = 0
        self.done = []
        self.failed = []
        self.skipped = []
        self.durations = []


P = Progress()


def heartbeat(lanes: list, stop: threading.Event) -> None:
    while not stop.wait(S.heartbeat):
        parts = [f"HEARTBEAT t+{elapsed()} phase={P.phase} jobs done {len(P.done)}/{P.total}"
                 + (f", failed {len(P.failed)}" if P.failed else "") + (f", skipped {len(P.skipped)}" if P.skipped else "")]
        for lane in lanes:
            since = int((time.monotonic() - lane.status_since) / 60)
            detail = ""
            if lane.run_dir is not None:
                sessions = count_lines(lane.run_dir / "sessions.jsonl")
                requests = count_lines(lane.run_dir / "requests.jsonl")
                detail = f", sessions {sessions}, requests {requests}"
            last = ""
            if lane.server_log.exists():
                lines = [l for l in tail(lane.server_log, 40).splitlines() if "request " in l]
                if lines:
                    last = " | last: " + lines[-1].split("] ", 1)[-1][:110]
            parts.append(f"  lane{lane.index}/GPU{lane.gpu}: {lane.status} for {since} min{detail}{last}")
        if P.durations and P.phase == "full":
            remaining = P.total - len(P.done) - len(P.failed) - len(P.skipped)
            average = sum(P.durations) / len(P.durations)
            parts.append(f"  ETA about {remaining * average / max(1, len(lanes)):.0f} min "
                         f"({remaining} jobs left, {average:.0f} min per job)")
        parts.append(f"  {gpu_memory()}")
        log("\n".join(parts))


def record(result: dict) -> None:
    status = result["status"]
    if status in ("ok", "done before", "resumed"):
        P.done.append(result["job"])
        if status == "ok" and result.get("minutes") and result["job"] != "kld":
            P.durations.append(result["minutes"])
    elif status == "skipped":
        P.skipped.append(result["job"])
    else:
        P.failed.append(result["job"])
    extra = f" in {result['minutes']:.0f} min" if result.get("minutes") else ""
    log(f"job {result['job']}: {status}{extra}")


# -------------------------------------------------------------------------------------- phases
def smoke_phase(lanes: list) -> bool:
    P.phase = "smoke"
    root = S.out / "smoke"
    (root / "logs").mkdir(parents = True, exist_ok = True)
    if (root / "SMOKE_PASSED").exists():
        log("smoke test already passed in this output folder")
        return True
    if S.resume and (S.resume / "smoke" / "SMOKE_PASSED").exists():
        shutil.copytree(S.resume / "smoke", root, dirs_exist_ok = True)
        log("smoke test passed in the resumed run: skipped")
        return True
    P.total = 3
    results = {}

    def lane_a():
        results["kld"] = kld_job(lanes[0], root, smoke = True)
        record(results["kld"])
        results["f16"] = harness_job(lanes[0], root, "f16", 0, smoke = True)
        record(results["f16"])

    def lane_b(lane):
        results["kivi2"] = harness_job(lane, root, "kivi2", 0, smoke = True)
        record(results["kivi2"])

    threads = [threading.Thread(target = lane_a)]
    if len(lanes) > 1:
        threads.append(threading.Thread(target = lane_b, args = (lanes[1],)))
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if len(lanes) == 1:
        lane_b(lanes[0])

    problems = []
    kld_file = root / "kld.json"
    if kld_file.exists():
        kld = json.loads(kld_file.read_text())
        v = kld.get("validation", {})
        log(f"smoke: engine vs transformers KLD {v.get('kld_mean', float('nan')):.5f}, top-1 {100 * v.get('top1_agree', 0):.1f}%, "
            f"decode KLD {v.get('decode_kld_mean', float('nan')):.5f}, passed {v.get('passed')}")
        if not v.get("passed"):
            problems.append("engine does not match transformers")
        for name, m in kld.get("methods", {}).items():
            log(f"smoke: KLD {name} {m['kld_mean']:.4f}, top-1 {m['top1_agree_pct']:.1f}%")
            if not m.get("finite"):
                problems.append(f"non-finite KLD for {name}")
        methods = kld.get("methods", {})
        if "q8_0" in methods and methods["q8_0"]["kld_mean"] > 0.01:
            problems.append(f"q8_0 KLD {methods['q8_0']['kld_mean']:.4f} is far above llama.cpp's 0.0003")
    else:
        problems.append("KLD smoke produced no kld.json")
    for method in ("f16", "kivi2"):
        run_dir = root / "harness" / f"{method}_seed0"
        sessions = run_dir / "sessions.jsonl"
        if not sessions.exists():
            problems.append(f"{method}: no sessions.jsonl")
            continue
        session = json.loads(sessions.read_text().splitlines()[0])
        requests = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text().splitlines() if line.strip()]
        log(f"smoke: {method}: requests {session['n_requests']}, calls {session['n_calls']} "
            f"(valid {session['n_calls_valid']}), turns passed {session['turns_passed']}/{session['n_turns_run']}, "
            f"aborted {session['aborted']}, max context {session['max_context_tokens']}, "
            f"decode {sum(r.get('decode_tokens') or 0 for r in requests)} tokens in "
            f"{sum(r.get('decode_ms') or 0 for r in requests) / 1000:.0f} s")
        if session["n_requests"] < 1:
            problems.append(f"{method}: no request finished")
        if session["aborted"] and "server_error" in str(session["aborted"]):
            problems.append(f"{method}: {session['aborted'][:200]}")
        if requests and not any(r.get("decode_tokens") for r in requests):
            problems.append(f"{method}: nothing was generated")
    parse_problem = method_calls_parse(root)
    if parse_problem:
        problems.append(parse_problem)
    if problems:
        text = "# Smoke test FAILED\n\n" + "\n".join(f"- {p}" for p in problems) + "\n\nLogs: " + str(root / "logs") + "\n"
        (S.out / "SMOKE_FAILED.md").write_text(text)
        log("SMOKE TEST FAILED, full run not started:\n" + "\n".join(problems))
        return False
    (root / "SMOKE_PASSED").write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    log("SMOKE TEST PASSED: starting the full run")
    return True


def method_calls_parse(root: Path) -> str:
    """At least one tool call must have been parsed in the smoke sessions (a1 tasks start with calls)."""
    calls = 0
    for method in ("f16", "kivi2"):
        path = root / "harness" / f"{method}_seed0" / "sessions.jsonl"
        if path.exists():
            calls += json.loads(path.read_text().splitlines()[0]).get("n_calls", 0)
    return "" if calls > 0 else "no tool call was parsed in either smoke session (output parsing?)"


def full_phase(lanes: list) -> None:
    P.phase = "full"
    root = S.out / "full"
    (root / "logs").mkdir(parents = True, exist_ok = True)
    jobs = queue.Queue()
    for method in S.configs:
        for seed in S.seeds:
            jobs.put((method, seed))
    P.total = 1 + len(S.configs) * len(S.seeds)
    P.done, P.failed, P.skipped, P.durations = [], [], [], []
    deadline = T0 + S.deadline_hours * 3600

    def worker(lane: Lane, first_kld: bool):
        if first_kld:
            record(kld_job(lane, root, smoke = False))
        while True:
            try:
                method, seed = jobs.get_nowait()
            except queue.Empty:
                break
            name = f"{method}_seed{seed}"
            estimate = (sum(P.durations) / len(P.durations) if P.durations else 50) * 60
            already = (root / "harness" / name / "bfcl_scores.json").exists() or (
                S.resume and (S.resume / "full" / "harness" / name / "bfcl_scores.json").exists())
            if not already and time.monotonic() + estimate > deadline:
                record({"job": name, "status": "skipped"})
                log(f"{name}: skipped, it would end after the {S.deadline_hours} h deadline")
                continue
            try:
                record(harness_job(lane, root, method, seed, smoke = False))
            except Exception as error:
                record({"job": name, "status": "failed", "failures": [str(error)]})
        lane.set_status("finished")
        lane.stop()

    threads = [threading.Thread(target = worker, args = (lane, lane.index == 0)) for lane in lanes]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def main() -> None:
    S.out.mkdir(parents = True, exist_ok = True)
    log(f"kvsim study: model {S.model}, ctx {S.ctx}, configs {S.configs}, seeds {S.seeds}, tasks {S.tasks}, "
        f"smoke {S.smoke}, resume {S.resume}")
    if not BFCL_ROOT.is_dir():
        sys.exit(f"BFCL not found at {BFCL_ROOT}")
    if not EVAL_TEXT.exists():
        sys.exit(f"held-out trace text not found at {EVAL_TEXT}")
    (S.out / "settings.json").write_text(json.dumps({k: str(v) for k, v in vars(S).items()}, indent = 2))

    log("downloading the model (once, for both GPUs)")
    code = 0 if MOCK else run([sys.executable, "-c", f"from huggingface_hub import snapshot_download; "
                                      f"print(snapshot_download('{S.model}', allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja']))"],
               LOGS / "download.log", timeout = 1800)
    if code != 0:
        sys.exit(f"model download failed:\n{tail(LOGS / 'download.log')}")

    lanes = [Lane(i, i) for i in range(int(os.environ.get("KVSIM_LANES", min(2, gpu_count()))))]
    stop = threading.Event()
    beat = threading.Thread(target = heartbeat, args = (lanes, stop), daemon = True)
    beat.start()
    exit_code = 0
    try:
        if S.smoke != "skip":
            if not smoke_phase(lanes):
                exit_code = 2
            elif S.smoke == "only":
                log("SMOKE=only: stopping after the smoke test")
        if exit_code == 0 and S.smoke != "only":
            full_phase(lanes)
    finally:
        stop.set()
        for lane in lanes:
            lane.stop()
    if exit_code == 0 and S.smoke != "only":
        P.phase = "summary"
        code = run([sys.executable, "-m", "kvsim.summarize", S.out / "full"], LOGS / "summary.log", timeout = 600)
        log(f"summary exit {code}: {S.out / 'full' / 'SUMMARY.md'}")
        log(f"done in {elapsed()}: {len(P.done)} jobs ok, {len(P.failed)} failed {P.failed}, {len(P.skipped)} skipped {P.skipped}")
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
