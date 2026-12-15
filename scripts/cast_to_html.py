"""Wrap an asciinema .cast recording in one self-contained HTML player page (asciinema-player from jsDelivr).

  python3 scripts/cast_to_html.py results/demo/demo_X.cast results/demo/demo_player.html
"""
import json
import sys
from pathlib import Path

TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Pi agent demo recording</title>
<meta name="claude:search" content="A terminal recording of a tool-calling agent running on a Raspberry Pi 5, replayed in the browser. The viewer presses play to watch the agent think, call stock-trading tools and pass two benchmark turns, with speed and skip-waits controls. Looks like a dark terminal window under a short header, like an asciinema cast.">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/asciinema-player@3.8.0/dist/bundle/asciinema-player.css">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@400;700&display=swap">
<style>
/* VOICE: plain, technical, calm. IDEA: a terminal on a bench, played back like a tape.
   PICTURE: the terminal itself, full width. COLOUR/TYPE: ink black terminal, white page, one teal accent; Inter + JetBrains Mono.
   LAYOUT: short title line, player, control row, three facts. */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d1416);--ink:light-dark(#14161a,#e6ecee);--mute:light-dark(#5b636b,#93a1a6);--acc:light-dark(#0b5d63,#5fc1c8);--line:light-dark(#dfe3e6,#24343a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,sans-serif;overflow-x:clip}
.band{padding:clamp(20px,3vw,40px) max(4vw,14px);max-width:1400px;margin:0 auto}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style></head><body>
<style>
h1{font-size:clamp(24px,3vw,34px);line-height:1.1;margin:0 0 6px;text-wrap:balance}
.sub{color:var(--mute);margin:0 0 18px;max-width:75ch}
#player{border-radius:10px;overflow:hidden;background:#121314;min-height:200px}
.ctl{display:flex;flex-wrap:wrap;gap:10px;align-items:center;margin:14px 0 4px}
.ctl button{font:600 15px Inter,sans-serif;min-height:44px;padding:0 16px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--ink);cursor:pointer}
.ctl button[aria-pressed=true]{background:var(--acc);border-color:var(--acc);color:light-dark(#fff,#0d1416)}
.ctl button:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
.ctl .sep{width:1px;height:28px;background:var(--line);margin:0 4px}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,220px),1fr));gap:12px 28px;margin-top:22px;padding-top:18px;border-top:1px solid var(--line)}
.facts b{display:block;font-size:22px;white-space:nowrap}.facts span{color:var(--mute);font-size:14px}
</style>
<div class="band">
<h1>Live demo backup: the agent on the Raspberry Pi</h1>
<p class="sub">__SUB__ Press play; the recording runs at real speed unless you change it below.</p>
<div id="player"></div>
<div class="ctl" role="group" aria-label="Playback">
<button data-speed="1" aria-pressed="true">1×</button><button data-speed="2" aria-pressed="false">2×</button><button data-speed="4" aria-pressed="false">4×</button>
<span class="sep"></span>
<button id="idle" aria-pressed="false">Skip long waits</button>
</div>
<div class="facts">__FACTS__</div>
</div>
<script src="https://cdn.jsdelivr.net/npm/asciinema-player@3.8.0/dist/bundle/asciinema-player.min.js"></script>
<script>{
const CAST = __CAST__;
const el = document.getElementById('player');
let speed = 1, skip = false, player = null;
const make = (start) => {
  if (player) { player.dispose(); el.innerHTML = ''; }
  player = AsciinemaPlayer.create({ data: CAST }, el, {
    speed, idleTimeLimit: skip ? 2 : undefined, fit: 'width', poster: 'npt:0:30',
    terminalFontFamily: "'JetBrains Mono', ui-monospace, monospace", startAt: start || 0, autoPlay: !!start
  });
};
const now = () => { try { return player ? player.getCurrentTime() : 0; } catch (e) { return 0; } };
document.querySelectorAll('[data-speed]').forEach(b => b.addEventListener('click', () => {
  speed = +b.dataset.speed;
  document.querySelectorAll('[data-speed]').forEach(x => x.setAttribute('aria-pressed', x === b));
  make(now());
}));
document.getElementById('idle').addEventListener('click', e => {
  skip = !skip; e.currentTarget.setAttribute('aria-pressed', skip); make(0);
});
make(0);
}</script>
</body></html>
"""


DEFAULT_SUB = ("Recorded on the Pi on 10 Dec 2026. Qwen3-1.7B Q4_K_M + imatrix, prompt caching and "
               "tool-output filter on, BFCL task 100.")
DEFAULT_FACTS = [["2 / 2", "turns passed, checked against BFCL"],
                 ["7 min", "whole session, including server start"],
                 ["95%", "of prompt tokens served from the cache"],
                 ["8,048 → 527", "characters of tool output the model saw"]]


def main(cast_path, out_path, sub=DEFAULT_SUB, facts=None):
    cast = Path(cast_path).read_text()
    facts = facts or DEFAULT_FACTS
    html = (TEMPLATE.replace("__CAST__", json.dumps(cast).replace("</", "<\\/"))
            .replace("__SUB__", sub)
            .replace("__FACTS__", "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in facts)))
    Path(out_path).write_text(html)
    print(f"{out_path}: {len(html):,} bytes")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cast")
    ap.add_argument("out")
    ap.add_argument("--sub", default=DEFAULT_SUB, help="one line under the title: when, which model, which task")
    ap.add_argument("--facts", help='JSON list of [figure, label] pairs shown under the player')
    a = ap.parse_args()
    main(a.cast, a.out, a.sub, json.loads(a.facts) if a.facts else None)
