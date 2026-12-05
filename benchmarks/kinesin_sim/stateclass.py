"""netfit's motion state in *Classify tracks* (docs/decode/tracks-plan.md): the workflow so far -- netfit KD's offset
tracks with still localizations left out (`density_compare.relinked`, 0.4), cut at jumps and turns
(`cutglue.cut_tracks`), *Classify tracks* -- and two uses of the state netfit predicts per localization (its mean
over a track's localizations, `p_walk`):

* **gate** -- a track *Classify tracks* calls a walker stays one only where its mean walking probability reaches
  ``gate``: a check against the classifier's false walkers (diffusers, chance chains);
* **promote** -- a track *Classify tracks* does not call a walker becomes one where its mean walking probability
  reaches ``promote``, it holds at least `PROMOTE_MIN_LOCS` localizations and moves at least
  `compare.MIN_DISPLACEMENT_NM` (400 nm): walkers the classifier's segmentation misses.

Scored as the rest of the comparison: against the truth on the simulations x1, x2, x4, and on movie 6 with its
shuffled control.

    python benchmarks/kinesin_sim/stateclass.py NAME ...     NAME: x1 x2 x4 real   (in $KINESIN_SIM_OUT/density)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import cutglue as CG  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402

PROMOTE_MIN_LOCS = 8
VARIANTS = {"classify": (None, None), "gate 0.3": (0.3, None), "gate 0.5": (0.5, None), "gate 0.7": (0.7, None),
            "promote 0.6": (None, 0.6), "gate 0.3 + promote 0.6": (0.3, 0.6)}
_classified = SB.classified_walkers


def cut_ids(locs):
    """The workflow's tracks: relinked without still localizations, then cut, per half and laser."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "track_id")}
    tid = np.full(len(g["x_nm"]), -1)
    nxt = 0
    for ch in (0, 1):
        for parity in (0, 1):
            rows = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(rows):
                continue
            t = CG.cut_tracks(g["track_id"][rows], g["x_nm"][rows], g["y_nm"][rows], g["frame"][rows] // 2)
            tid[rows] = np.where(t >= 0, t + nxt, -1)
            nxt = int(tid.max()) + 1 if (tid >= 0).any() else nxt
    return tid


def mean_walk(tid, p_walk, p_still=None, still=0.5, min_locs=3):
    """Each track id's mean walking probability; with ``p_still`` over the rows below ``still`` alone where a
    track has ``min_locs`` of them (`track_classes.ClassOptions.state_moving`)."""
    ok = (tid >= 0) & np.isfinite(p_walk)
    ids, inv = np.unique(tid[ok], return_inverse=True)
    s = np.bincount(inv, weights=p_walk[ok])
    n = np.bincount(inv)
    m = s / n
    if p_still is not None:
        mv = (np.nan_to_num(p_still[ok], nan=1.0) < still).astype(float)
        nm = np.bincount(inv, weights=mv)
        sm = np.bincount(inv, weights=p_walk[ok] * mv)
        m = np.where(nm >= min_locs, sm / np.maximum(nm, 1), m)
    return dict(zip(ids.tolist(), m.tolist()))


def with_state(pw, gate, promote, pw_gate=None):
    """`score_baseline.classified_walkers` with the gate and the promotion of the module's docstring."""
    def walkers(tid, x, y, k, err):
        from smappy import traces as T
        r, walk = _classified(tid, x, y, k, err)
        ids = np.asarray(r.ids)
        if gate is not None:
            pg = pw if pw_gate is None else pw_gate
            walk = [j for j in walk if pg.get(int(ids[j]), 0.0) >= gate]
        if promote is not None:
            xs, ys, fs = x[r.order], y[r.order], k[r.order].astype(float)
            st = T.statistics(r, xs, ys, fs)
            have = set(walk)
            for j in range(len(r.n)):
                if j in have or ids[j] < 0:
                    continue
                if (pw.get(int(ids[j]), 0.0) >= promote and r.n[j] >= PROMOTE_MIN_LOCS
                        and st["displacement_nm"][j] >= compare.MIN_DISPLACEMENT_NM):
                    walk.append(j)
        return r, walk
    return walkers


def classes_with_state(pw, gate, promote):
    """Every track's class (`score_baseline.classes_of`) with the network's state as gate and promotion
    (`with_state`): a walker below the gate becomes *unclear*, a promoted track a walker."""
    def classes(tid, x, y, k, err):
        base = SB.classes_of(tid, x, y, k, err)
        r, walk = with_state(pw, gate, promote)(tid, x, y, k, err)
        walkers = {int(r.ids[j]) for j in walk}
        out = {i: ("unclear" if c == "walker" else c) for i, c in base.items()}
        out.update({i: "walker" for i in walkers})
        return out
    return classes


if __name__ == "__main__":
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    for name in sys.argv[1:]:
        res = {}
        if name == "real":
            tables = {}
            for label in ("movie", "shuffled"):
                locs = load(str(DC.OUT / f"real_own.{label}.KD0_s0.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
                locs = DC.relinked(locs, CG.MAX_STILL)
                tid = cut_ids(locs)
                tables[label] = (CG.table_with(locs, tid), mean_walk(tid, np.asarray(locs["p_walk"], float)))
            for v, (gate, promote) in VARIANTS.items():
                r = {}
                for label, (t, pw) in tables.items():
                    SB.classified_walkers = with_state(pw, gate, promote)
                    r[label] = DC.own_counts(t)
                res[v] = r
                print(f"real {v:24s}", {ch: f"{r['movie'][ch]['walkers_per_100um2']:.1f} "
                      f"({r['shuffled'][ch]['walkers_per_100um2']:.1f})" for ch in (0, 1)}, flush=True)
        else:
            locs = load(str(DC.OUT / f"{name}.netfit_KD0_s0.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
            locs = DC.relinked(locs, CG.MAX_STILL)
            tid = cut_ids(locs)
            t, pw = CG.table_with(locs, tid), mean_walk(tid, np.asarray(locs["p_walk"], float))
            for v, (gate, promote) in VARIANTS.items():
                SB.classified_walkers = with_state(pw, gate, promote)
                s = SB.score(DC.recipe_of(name), t, track_ids=tid, filt=DC.NO_FILTER)
                res[v] = s
                print(f"{name} {v:24s}", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}" for ch in s},
                      flush=True)
        SB.classified_walkers = _classified
        with open(DC.OUT / f"stateclass.{name}.json", "w") as fh:
            json.dump(res, fh, indent=1, default=float)
