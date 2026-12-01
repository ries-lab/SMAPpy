"""`linkcheck.py`'s two-layer linking with the gap's settings varied: memory and the cost per skipped frame
(`smappy.tracking.offsets.GAP_COST`, `GAP_GROWTH`).

    python benchmarks/kinesin_sim/linkcheck_gap.py NAME ...     NAME: x1 x2 x4 real
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402
import stateclass as SC  # noqa: E402
import smappy.tracking.offsets as O  # noqa: E402
from smappy.tracking.cut import cut_tracks  # noqa: E402

SETTINGS = {"memory 1": (1, 0.5, 1.0), "memory 2, gap cost 0.5": (2, 0.5, 1.0), "memory 2, gap cost 2": (2, 2.0, 1.0),
            "memory 3, gap cost 2": (3, 2.0, 1.0), "memory 3, gap cost 2, growth 1.5": (3, 2.0, 1.5)}


def link(locs, memory, max_still=0.4):
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "own_index", "off_dx_px",
                                          "off_dy_px", "off_sx_px", "off_sy_px", "p_still", "p_walk")}
    tid = np.full(len(g["x_nm"]), -1)
    nxt = 0
    for ch in (0, 1):
        for parity in (0, 1):
            r = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(r):
                continue
            f, x, y = g["own_index"][r].astype(int), g["x_nm"][r] / compare.PX, g["y_nm"][r] / compare.PX
            t, _ = O.link_layers(f, x, y, g["off_dx_px"][r], g["off_dy_px"][r], g["off_sx_px"][r], g["off_sy_px"][r],
                                 g["p_still"][r], max_still=max_still, memory=memory)
            t = cut_tracks(t, f, x, y, walking=np.nan_to_num(g["p_walk"][r]) > 0.5)
            _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
            t = np.where((t >= 0) & (cnt[inv] >= 2), t, -1)
            tid[r] = np.where(t >= 0, t + nxt, -1)
            nxt = int(tid.max()) + 1 if (tid >= 0).any() else nxt
    return tid


if __name__ == "__main__":
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    for name in sys.argv[1:]:
        if name == "real":
            tables = {}
            for label in ("movie", "shuffled"):
                t = load(str(DC.OUT / f"real_own.{label}.KD0_s0.hdf5")); tables[label] = t[0] if isinstance(t, tuple) else t
        else:
            t = load(str(DC.OUT / f"{name}.netfit_KD0_s0.hdf5")); locs = t[0] if isinstance(t, tuple) else t
        for v, (mem, cost, growth) in SETTINGS.items():
            O.GAP_COST, O.GAP_GROWTH = cost, growth
            if name == "real":
                r = {}
                for label, lc in tables.items():
                    tid = link(lc, mem)
                    SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(lc["p_walk"], float)), 0.3, 0.6)
                    r[label] = DC.own_counts(SC.CG.table_with(lc, tid))
                print(f"real {v:32s}", {ch: f"{r['movie'][ch]['walkers_per_100um2']:.1f} "
                      f"({r['shuffled'][ch]['walkers_per_100um2']:.1f})" for ch in (0, 1)}, flush=True)
            else:
                tid = link(locs, mem)
                SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)), 0.3, 0.6)
                s = SB.score(DC.recipe_of(name), SC.CG.table_with(locs, tid), track_ids=tid, filt=DC.NO_FILTER)
                print(f"{name} {v:32s}", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}" for ch in (0, 1)},
                      flush=True)
        SB.classified_walkers = SC._classified
