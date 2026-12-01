"""How long are movie 6's walkers, and its chance walkers?  netfit's own offset-linked tracks (`density_compare.py
real_own`) and the shuffled control, counted by the walking test at rising minimum track lengths (localizations in
own frames); and Fit moving spots' (`real.fms.hdf5`, its own tracks) beside them.

    python benchmarks/kinesin_sim/real_lengths.py DIR      DIR: $KINESIN_SIM_OUT/density
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import score_baseline as SB  # noqa: E402
from smappy.io.formats import load  # noqa: E402

LENGTHS = (5, 8, 10, 15, 20, 30)


def table(path):
    locs = load(str(path)); locs = locs[0] if isinstance(locs, tuple) else locs
    f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
    x, y, tid = np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"]), np.asarray(locs["track_id"])
    left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
    out = {}
    for ch, (cx, cy, r) in compare.CIRCLES.items():
        parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
        inside = np.hypot(x / compare.PX - compare.ROI[0] - cx, y / compare.PX - compare.ROI[1] - cy) <= r
        sel = (c == ch) & (f % 2 == parity) & inside
        runs, walk = SB.walking_of(tid[sel], x[sel], y[sel], f[sel] // 2)
        n = np.asarray(runs.n)[walk]
        area = np.pi * (r * compare.PX / 1000) ** 2
        out[ch] = {L: 100 * int((n >= L).sum()) / area for L in LENGTHS}
        out[ch]["median_len"] = float(np.median(n)) if len(n) else 0.0
    return out


d = Path(sys.argv[1])
rows = {"netfit own tracks": d / "real_own.movie.KD0_s0.hdf5", "netfit, shuffled": d / "real_own.shuffled.KD0_s0.hdf5",
        "Fit moving spots own tracks": d / "real.fms.hdf5"}
res = {k: table(v) for k, v in rows.items() if v.exists()}
for ch, name in ((0, "GFP"), (1, "far-red")):
    print(f"\n{name}: walkers per 100 um^2 with at least L localizations (median length of the walkers)")
    print("| | " + " | ".join(f"L >= {L}" for L in LENGTHS) + " | median |")
    print("|---" * (len(LENGTHS) + 2) + "|")
    for k, v in res.items():
        print(f"| {k} | " + " | ".join(f"{v[ch][L]:.1f}" for L in LENGTHS) + f" | {v[ch]['median_len']:.0f} |")
    if "netfit own tracks" in res and "netfit, shuffled" in res:
        a, b = res["netfit own tracks"][ch], res["netfit, shuffled"][ch]
        print("| netfit above chance | " + " | ".join(f"{a[L] - b[L]:.1f}" for L in LENGTHS) + " | |")
        print("| netfit movie / shuffled | " + " | ".join(f"{a[L] / max(b[L], 1e-9):.1f}" for L in LENGTHS) + " | |")
