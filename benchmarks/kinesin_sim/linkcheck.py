"""The integration plan's checks on the linker (docs/tracking-network-plan.md, section 4): netfit KD's localizations
(with the cue columns of `density_compare.netfit_locs`) linked four ways by `smappy.tracking.offsets`, each cut by
`smappy.tracking.cut` (turns only where the network calls both stretches walking, ``p_walk`` > 0.5) and classified
by *Classify tracks* with the network's state as gate (0.3) and promotion (0.6) (`stateclass.with_state`):

* ``dropped, memory 1`` -- still localizations left out, consecutive frames only (the workflow so far);
* ``dropped, memory 3`` -- the same with gaps of up to 3 own frames;
* ``layers`` -- still and moving localizations linked apart, memory 3;
* ``layers + pauses`` -- and walkers joined across their pauses (`offsets.bridge_pauses`);
* ``together, memory 1 / 2`` -- every localization in one linking, still or not: with the network's state as the
  classifier's gate the chance chains through still spots are taken out there, and the layers split a slow
  diffuser at every flip of its state (`diffcheck.py`).

Scored against the truth on the simulations x1, x2, x4 and on movie 6 with its shuffled control; besides the
walkers, the still layer's tracks of at least 20 localizations (stuck molecules) are counted.

    python benchmarks/kinesin_sim/linkcheck.py NAME ...     NAME: x1 x2 x4 real
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402
import stateclass as SC  # noqa: E402
from smappy.tracking.cut import cut_tracks  # noqa: E402
from smappy.tracking.offsets import bridge_pauses, link_by_offsets, link_layers  # noqa: E402

#: the model whose tables are linked (`density_compare.py netfit` / `real_own` with its models)
MODEL = os.environ.get("KINESIN_MODEL", "KD0_s0")
VARIANTS = ("dropped, memory 1", "dropped, memory 3", "layers", "layers + pauses", "together, memory 1",
            "together, memory 2", "layers, still memory 10", "layers, still memory 10, gate 4",
            "layers, still memory 10, gate 5", "layers, still memory 10, gate 6")


def link(locs, variant, max_still=0.4, cut=True):
    """Track ids and the layer, per half and laser, the variant's way, then cut (``cut``)."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "own_index", "off_dx_px",
                                          "off_dy_px", "off_sx_px", "off_sy_px", "p_still", "p_walk")}
    tid = np.full(len(g["x_nm"]), -1)
    layer = np.zeros(len(g["x_nm"]), np.int8)
    nxt = 0
    for ch in (0, 1):
        for parity in (0, 1):
            r = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(r):
                continue
            f, x, y = g["own_index"][r].astype(int), g["x_nm"][r] / compare.PX, g["y_nm"][r] / compare.PX
            args = (f, x, y, g["off_dx_px"][r], g["off_dy_px"][r], g["off_sx_px"][r], g["off_sy_px"][r])
            if variant.startswith("together"):        # every localization in one linking, the still ones too
                t = link_by_offsets(*args, memory=int(variant.split()[-1]))
                lay = (np.nan_to_num(g["p_still"][r]) > max_still).astype(np.int8)
            elif variant.startswith("dropped"):
                mem = int(variant.split()[-1])
                t = link_by_offsets(*args, memory=mem, use=~(np.nan_to_num(g["p_still"][r]) > max_still))
                lay = np.zeros(len(r), np.int8)
            elif variant.startswith("layers, still memory 10"):
                sg = float(variant.split()[-1]) if "gate" in variant else None
                t, lay = link_layers(*args, g["p_still"][r], max_still=max_still, memory=1, still_memory=10,
                                     still_gate=sg)
            else:
                t, lay = link_layers(*args, g["p_still"][r], max_still=max_still, memory=3)
                if variant.endswith("pauses"):
                    t = bridge_pauses(t, lay, f, x, y)
            if cut:
                t = cut_tracks(t, f, x, y, walking=np.nan_to_num(g["p_walk"][r]) > 0.5)
            # singletons are no tracks
            _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
            t = np.where((t >= 0) & (cnt[inv] >= 2), t, -1)
            tid[r] = np.where(t >= 0, t + nxt, -1)
            layer[r] = lay
            nxt = int(tid.max()) + 1 if (tid >= 0).any() else nxt
    return tid, layer


def stuck_tracks(tid, layer, min_len=20):
    ok = (tid >= 0) & (layer == 1)
    _, cnt = np.unique(tid[ok], return_counts=True)
    return int((cnt >= min_len).sum())


if __name__ == "__main__":
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    for name in sys.argv[1:]:
        res = {}
        if name == "real":
            tables = {}
            for label in ("movie", "shuffled"):
                t = load(str(DC.OUT / f"real_own{DC.RO}.{label}.{MODEL}.hdf5")); tables[label] = t[0] if isinstance(t, tuple) else t
            for v in VARIANTS:
                r = {}
                for label, locs in tables.items():
                    tid, layer = link(locs, v)
                    SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)), 0.3, 0.6)
                    r[label] = DC.own_counts(SC.CG.table_with(locs, tid))
                    r[label]["stuck_tracks"] = stuck_tracks(tid, layer)
                res[v] = r
                print(f"real {v:20s}", {ch: f"{r['movie'][ch]['walkers_per_100um2']:.1f} "
                      f"({r['shuffled'][ch]['walkers_per_100um2']:.1f})" for ch in (0, 1)},
                      "stuck tracks", r["movie"]["stuck_tracks"], flush=True)
        else:
            t = load(str(DC.OUT / f"{name}.netfit_{MODEL}.hdf5")); locs = t[0] if isinstance(t, tuple) else t
            for v in VARIANTS:
                tid, layer = link(locs, v)
                SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)), 0.3, 0.6)
                s = SB.score(DC.recipe_of(name), SC.CG.table_with(locs, tid), track_ids=tid, filt=DC.NO_FILTER)
                s["stuck_tracks"] = stuck_tracks(tid, layer)
                res[v] = s
                print(f"{name} {v:20s}", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f} "
                      f"(fragments {s[ch].get('tracks_per_called_walker', float('nan')):.2f})" for ch in (0, 1)},
                      "stuck tracks", s["stuck_tracks"], flush=True)
        SB.classified_walkers = SC._classified
        with open(DC.OUT / f"linkcheck.{name}{DC.RO if name == 'real' else ''}.{MODEL}.json", "w") as fh:
            json.dump(res, fh, indent=1, default=float)
