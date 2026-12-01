"""Movie 6's walkers as *Classify tracks* calls them, at rising minimum track length, movie against its shuffled
control (`density_compare.py real_own` / `real_fms_own`): does a length cut remove the chance walkers that pass the
classifier?

    python benchmarks/kinesin_sim/real_classified_lengths.py DIR [NAME ...]     DIR: $KINESIN_SIM_OUT/density
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import score_baseline as SB  # noqa: E402
from smappy.io.formats import load  # noqa: E402

LENGTHS = (5, 8, 10, 15)
d = Path(sys.argv[1])
names = sys.argv[2:] or ["fms", "KD0_s0"]
print("| method | half | " + " | ".join(f"L >= {L}: movie (shuffled)" for L in LENGTHS) + " |")
print("|---|---|" + "---|" * len(LENGTHS))
for name in names:
    res = {}
    for label in ("movie", "shuffled"):
        locs = load(str(d / f"real_own.{label}.{name}.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
        f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
        x, y, tid, err = (np.asarray(locs[k]) for k in ("x_nm", "y_nm", "track_id", "xy_err_nm"))
        left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
        for ch, (cx, cy, r) in compare.CIRCLES.items():
            parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
            inside = np.hypot(x / compare.PX - compare.ROI[0] - cx, y / compare.PX - compare.ROI[1] - cy) <= r
            sel = (c == ch) & (f % 2 == parity) & inside
            runs, walk = SB.classified_walkers(tid[sel], x[sel], y[sel], f[sel] // 2, err[sel])
            n = np.asarray(runs.n)[walk]
            area = np.pi * (r * compare.PX / 1000) ** 2
            res[label, ch] = {L: 100 * int((n >= L).sum()) / area for L in LENGTHS}
    for ch, half in ((0, "GFP"), (1, "far-red")):
        cells = [f"{res['movie', ch][L]:.1f} ({res['shuffled', ch][L]:.1f})" for L in LENGTHS]
        print(f"| {name} | {half} | " + " | ".join(cells) + " |")
