"""Convert a `script --log-timing` recording (typescript + timing) to an asciinema v2 .cast file,
which plays in any browser with asciinema-player (see results/demo/*.html).

  python3 scripts/typescript_to_cast.py results/demo/demo_X.typescript results/demo/demo_X.timing results/demo/demo_X.cast \
      [--max-input-wait 3]

--max-input-wait N shortens only the pauses where the demo sat waiting for someone to press Enter (right after a
"[turn k/n] next: ..." prompt or a "PASS/FAIL turn k" line) to N seconds. Model time (warm-up, thinking,
tool calls) is never changed.
"""
import codecs
import json
import re
import sys
from pathlib import Path


INPUT_WAIT = re.compile(r"(^\[turn \d+/\d+\] next: .*|^\s*(PASS|FAIL) turn \d+: .*)$")


def main(ts_path, timing_path, out_path, max_input_wait=None):
    data = Path(ts_path).read_bytes()
    pos = data.index(b"\n") + 1                       # first line is the "Script started ..." header
    dec = codecs.getincrementaldecoder("utf-8")("replace")
    events, t, shown, cut = [], 0.0, "", 0.0
    for line in Path(timing_path).read_text().split("\n"):
        parts = line.split()
        if len(parts) == 3:                           # newer multi-stream format: "O delay bytes"
            kind, delay, n = parts
            if kind != "O":
                t += float(delay)
                continue
        elif len(parts) == 2:                         # classic format: "delay bytes"
            delay, n = parts
        else:
            continue
        d = float(delay)
        if max_input_wait is not None and d > max_input_wait:
            last = re.sub(r"\x1b\[[0-9;]*m", "", shown).rstrip("\r\n").split("\n")[-1].replace("\r", "")
            if INPUT_WAIT.match(last):   # waiting for a keypress, not for the model
                cut += d - max_input_wait
                d = max_input_wait
        t += d
        chunk = data[pos: pos + int(n)]
        pos += int(n)
        text = dec.decode(chunk)
        if text:
            events.append([round(t, 6), "o", text])
            shown = (shown + text)[-2000:]
    full = "".join(e[2] for e in events)
    plain = re.sub(r"\x1b\[[0-9;]*m", "", full)
    cols = min(200, max(80, max(len(l) for l in plain.replace("\r", "").split("\n")) + 1))
    header = {"version": 2, "width": cols, "height": 42, "title": Path(ts_path).stem,
              "env": {"TERM": "xterm-256color", "SHELL": "/bin/bash"}}
    with open(out_path, "w") as f:
        f.write(json.dumps(header) + "\n")
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    note = f", {cut:.0f} s of waiting for Enter cut" if cut else ""
    print(f"{out_path}: {len(events)} events, {t:.0f} s, {cols} columns{note}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("typescript")
    ap.add_argument("timing")
    ap.add_argument("out")
    ap.add_argument("--max-input-wait", type=float, help="seconds kept of each wait for a keypress")
    a = ap.parse_args()
    main(a.typescript, a.timing, a.out, a.max_input_wait)
