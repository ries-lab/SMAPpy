"""The density comparison's table (`density_compare.py`): per density and method, each half's true walkers per
100 um^2 and the in-focus recall, precision and walkers called, own tracks and shared linking.

    python benchmarks/kinesin_sim/density_table.py DIR [--classify]

``--classify``: the whole workflow through *Classify tracks* (`density_compare.py classify`, NAME.TAG.classify.json).
"""
import json
import sys
from pathlib import Path

d = Path(sys.argv[1])
print("| density | method | how | GFP true / 100 um2 | GFP recall / precision / called | far-red true / 100 um2 "
      "| far-red recall / precision / called |")
print("|---|---|---|---|---|---|---|")
classify = "--classify" in sys.argv
pattern = "x*.classify.json" if classify else "x*.score.json"
for f in sorted(d.glob(pattern), key=lambda p: (int(p.name.split(".")[0][1:]), p.name)):
    name, method = f.name.split(".")[0], f.name.split(".")[1]
    r = json.loads(f.read_text())
    if classify:
        r = {"own_tracks, classified": r}
    for how in (("own_tracks, classified",) if classify else ("own_tracks", "shared_linking")):
        s = r.get(how)
        if not s:
            continue
        cells = [f"{s[ch]['true_walkers_per_100um2']:.0f} | {s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}"
                 f" / {s[ch]['detected']}" for ch in ("0", "1")]
        print(f"| {name} | {method} | {how.replace('_', ' ')} | " + " | ".join(cells) + " |")
