"""Does the cut serve Fit moving spots' tracks too? (docs/tracking-network-plan.md, section 4.3.)  Its own tracks
(`density_compare.py baseline` / `real_fms_own`) cut by `smappy.tracking.cut` -- at jumps only, and at jumps and
turns where its motion filter puts a localization on a walking path (a velocity recorded, ``vx_nm_s`` finite) --
then *Classify tracks*, scored as the rest: against the truth on x1, x2, x4, and on movie 6 with its shuffled control.

    python benchmarks/kinesin_sim/fmscut.py NAME ...     NAME: x1 x2 x4 real
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import cutglue as CG  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402
from smappy.tracking.cut import cut_tracks  # noqa: E402


def variants(locs):
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "track_id")}
    vx = np.asarray(locs["vx_nm_s"], float) if "vx_nm_s" in locs.columns else np.full(len(g["x_nm"]), np.nan)
    out = {v: np.full(len(g["x_nm"]), -1) for v in ("uncut", "jumps", "jumps + walking turns")}
    nxt = {v: 0 for v in out}
    for ch in (0, 1):
        for parity in (0, 1):
            r = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(r):
                continue
            t, f, x, y = g["track_id"][r], g["frame"][r] // 2, g["x_nm"][r] / compare.PX, g["y_nm"][r] / compare.PX
            ids = {"uncut": t, "jumps": cut_tracks(t, f, x, y, None),
                   "jumps + walking turns": cut_tracks(t, f, x, y, np.isfinite(vx[r]))}
            for v, tv in ids.items():
                tv = np.asarray(tv)
                out[v][r] = np.where(tv >= 0, tv + nxt[v], -1)
                nxt[v] = int(out[v].max()) + 1 if (out[v] >= 0).any() else nxt[v]
    return out


if __name__ == "__main__":
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    for name in sys.argv[1:]:
        if name == "real":
            res = {}
            for label in ("movie", "shuffled"):
                t = load(str(DC.OUT / f"real_own.{label}.fms.hdf5")); locs = t[0] if isinstance(t, tuple) else t
                for v, tid in variants(locs).items():
                    res.setdefault(v, {})[label] = DC.own_counts(CG.table_with(locs, tid))
            for v, r in res.items():
                print(f"real {v:24s}", {ch: f"{r['movie'][ch]['walkers_per_100um2']:.1f} "
                      f"({r['shuffled'][ch]['walkers_per_100um2']:.1f})" for ch in (0, 1)}, flush=True)
        else:
            t = load(str(DC.OUT / f"{name}.fms.hdf5")); locs = t[0] if isinstance(t, tuple) else t
            for v, tid in variants(locs).items():
                s = SB.score(DC.recipe_of(name), CG.table_with(locs, tid), track_ids=tid, filt=DC.NO_FILTER)
                print(f"{name} {v:24s}", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}" for ch in (0, 1)},
                      flush=True)
