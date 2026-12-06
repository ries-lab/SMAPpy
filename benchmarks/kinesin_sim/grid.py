"""The network's linking over a grid of settings and with tracklet stitching (docs/tracking-network-plan.md §9),
on the shipped tiers' tables -- GFP through *tracking mid* (TM, the tables tagged FINM), far-red through *tracking
dim* (TD, the far-red half of FIN), as *auto* chooses on movies 1, 2, 6 and 7:

* the simulations x1, x2, x4 against the truth: walkers' recall (in focus) / precision through *Classify tracks*
  with the network's state as gate and promotion (`stateclass.with_state`), and tracks per called walker
  (fragmentation);
* movies 1 - 7 beside their shuffled controls: walkers per 100 um^2.

Each arm is a set of `track_net.LinkOptions`; each half and laser linked on its own in its own frames, as the plugin
links.  Results to ``$KINESIN_SIM_OUT/density/grid.<NAME>.json``, one line per arm printed.

    python benchmarks/kinesin_sim/grid.py NAME ...        NAME: x1 x2 x4 m1 .. m7
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import density_compare as DC  # noqa: E402
import score_baseline as SB  # noqa: E402
import stateclass as SC  # noqa: E402

# the arms as they were measured: the state linker's defaults before round O (2026-12-06), which made O1 the
# defaults (`StateOptions`, `LinkOptions.states` / ``states_both``); every arm states both explicitly below
UNTUNED = dict(still_memory=10, offset_weight=0.8, max_cost=6.0)
TUNED = dict(still_memory=2, offset_weight=0.95, max_cost=4.0)
C2 = dict(join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7), lines=True,
          lines_more=dict(min_walk=0.5))
ARMS = {
    "A0 shipped": dict(),
    "A1 together g5": dict(layers=False, gate=5.0),
    "A2 still0.7 g5 m2": dict(max_still=0.7, gate=5.0, memory=2),
    "A3 still0.6 g5": dict(max_still=0.6, gate=5.0),
    "A4 together g5 m2": dict(layers=False, gate=5.0, memory=2),
    "A5 together g3": dict(layers=False),
    "A6 layers g5": dict(gate=5.0),
    "S0 shipped+join": dict(join=True),
    "S1 together g5+join": dict(layers=False, gate=5.0, join=True),
    "S2 shipped+join c6": dict(join=True, join_cost=6.0),
    "S3 shipped+join c10": dict(join=True, join_cost=10.0),
    "S4 still0.7 g5 m2+join": dict(max_still=0.7, gate=5.0, memory=2, join=True),
    "S5 shipped+join gap3": dict(join=True, join_gap=3),
    "J1 join lone": dict(join=True, join_more=dict(lone=True)),
    "J2 join min3": dict(join=True, join_more=dict(min_len=3)),
    "J3 join c5": dict(join=True, join_cost=5.0),
    "J4 join nodir": dict(join=True, join_more=dict(direction=0.0)),
    "J5 join dir6": dict(join=True, join_more=dict(direction=6.0)),
    "J6 join gap2": dict(join=True, join_gap=2),
    "J7 join c4 gap2": dict(join=True, join_cost=4.0, join_gap=2),
    "W1 join walk": dict(join=True, join_more=dict(max_diff=0.3, min_walk=0.5)),
    "W2 join walk c5": dict(join=True, join_cost=5.0, join_more=dict(max_diff=0.3, min_walk=0.5)),
    "W3 join walk gap2 c5": dict(join=True, join_cost=5.0, join_gap=2, join_more=dict(max_diff=0.3, min_walk=0.5)),
    "W4 join walk0.7 c5": dict(join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7)),
    "W5 join nodiff": dict(join=True, join_more=dict(max_diff=0.3)),
    "W6 together g5+join walk": dict(layers=False, gate=5.0, join=True, join_cost=5.0,
                                     join_more=dict(max_diff=0.2, min_walk=0.7)),
    "W7 still0.7 g5 m2+join walk": dict(max_still=0.7, gate=5.0, memory=2, join=True, join_cost=5.0,
                                        join_more=dict(max_diff=0.2, min_walk=0.7)),
    "F1 fill": dict(fill=True),
    "F2 fill+join walk": dict(fill=True, join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7)),
    "F3 fill g5": dict(fill=True, gate=5.0),
    "F4 fill+join": dict(fill=True, join=True),
    "F5 fill+join nodiff": dict(fill=True, join=True, join_more=dict(max_diff=0.3)),
    "L1 lines": dict(lines=True),
    "L2 fill+lines": dict(fill=True, lines=True),
    "L3 fill+lines strict": dict(fill=True, lines=True, lines_more=dict(max_extra=9.5, max_chi_dof=3.0)),
    "L4 fill+lines loose": dict(fill=True, lines=True, lines_more=dict(max_extra=20.0, max_chi_dof=6.0)),
    "L5 fill+lines+join walk": dict(fill=True, lines=True, join=True, join_cost=5.0,
                                    join_more=dict(max_diff=0.2, min_walk=0.7)),
    "G1 segments": dict(segments=True),
    "G2 fill+segments": dict(fill=True, segments=True),
    "G3 segments nopause": dict(segments=True, segments_more=dict(switch_chi=0.0)),
    "G4 segments strict": dict(segments=True, segments_more=dict(walk_extra=9.5, jump_chi=6.0, still_chi=6.0)),
    "G5 fill+segments nodiff": dict(fill=True, segments=True, segments_more=dict(jump_chi=0.0)),
    "C1 join walk+lines": dict(join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7), lines=True),
    "C2 join walk+lines walk": dict(join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7), lines=True,
                                    lines_more=dict(min_walk=0.5)),
    "C3 g5 join walk+lines walk": dict(gate=5.0, join=True, join_cost=5.0, join_more=dict(max_diff=0.2, min_walk=0.7),
                                       lines=True, lines_more=dict(min_walk=0.5)),
    "C4 lines walk": dict(lines=True, lines_more=dict(min_walk=0.5)),
    "C5 together g5+join walk+lines walk": dict(layers=False, gate=5.0, join=True, join_cost=5.0,
                                                join_more=dict(max_diff=0.2, min_walk=0.7), lines=True,
                                                lines_more=dict(min_walk=0.5)),
    "P1 together g5 pauses": dict(layers=False, gate=5.0, pauses=True),
    "P2 together g5+join walk+lines walk pauses": dict(layers=False, gate=5.0, join=True, join_cost=5.0,
                                                       join_more=dict(max_diff=0.2, min_walk=0.7), lines=True,
                                                       lines_more=dict(min_walk=0.5), pauses=True),
    "P3 together g5 pauses3": dict(layers=False, gate=5.0, pauses=True, pause_run=3),
    "I1 states": dict(states=True),
    "I2 states stay0.98": dict(states=True, states_more=dict(stay=0.98)),
    "I3 states c4": dict(states=True, states_more=dict(max_cost=4.0)),
    "I4 states c8": dict(states=True, states_more=dict(max_cost=8.0)),
    "I5 states jit0.2": dict(states=True, states_more=dict(walk_jitter=0.2)),
    # the state linker tuned: a still track's memory, the offset check's floor, the cost cut
    "T1 states mem2": dict(states=True, states_more=dict(still_memory=2)),
    "T2 states off0.95": dict(states=True, states_more=dict(offset_weight=0.95)),
    "T3 states c3": dict(states=True, states_more=dict(max_cost=3.0)),
    "T4 states mem2 off0.95 c4": dict(states=True, states_more=TUNED),
    "T5 states mem2 off0.95 c3": dict(states=True, states_more=dict(TUNED, max_cost=3.0)),
    # look-ahead: a link judged by its continuation over the next two own frames
    "K1 T4 ahead2": dict(states=True, states_more=dict(TUNED, lookahead=2)),
    "K2 T4 ahead2 w2": dict(states=True, states_more=dict(TUNED, lookahead=2, look_weight=2.0)),
    "K3 states ahead2": dict(states=True, states_more=dict(lookahead=2)),
    # forwards and backwards, the links both make
    "B1 T4 both": dict(states=True, states_both=True, states_more=TUNED),
    "B2 T4 both+join walk+lines walk": dict(states=True, states_both=True, states_more=TUNED, **C2),
    # the x(t) line veto after linking
    "V1 T4 veto": dict(states=True, veto=True, states_more=TUNED),
    "V2 states veto": dict(states=True, veto=True),
    # everything
    "X1 T4 ahead2 veto+join walk+lines walk": dict(states=True, veto=True, states_more=dict(TUNED, lookahead=2), **C2),
    "X2 T4 both veto+join walk+lines walk": dict(states=True, states_both=True, veto=True, states_more=TUNED, **C2),
    # round O (2026-12-06): B1 made stricter where it bridges empty gaps and loses simulation precision
    "O1 B1 c3": dict(states=True, states_both=True, states_more=dict(TUNED, max_cost=3.0)),
    "O2 B1 mem1": dict(states=True, states_both=True, states_more=dict(TUNED, memory=1, still_memory=1)),
    "O3 B1 stay0.98": dict(states=True, states_both=True, states_more=dict(TUNED, stay=0.98)),
    "O4 B1 c3 mem1": dict(states=True, states_both=True, states_more=dict(TUNED, max_cost=3.0, memory=1, still_memory=1)),
    "O5 B1 veto40": dict(states=True, states_both=True, veto=True, states_more=TUNED,
                         veto_more=dict(max_extra=40.0, k=8, min_walk=0.8)),
    "O6 B1 veto100": dict(states=True, states_both=True, veto=True, states_more=TUNED,
                          veto_more=dict(max_extra=100.0, k=10, min_walk=0.8)),
    "O7 B1 c3+join walk+lines walk": dict(states=True, states_both=True, states_more=dict(TUNED, max_cost=3.0), **C2),
}
for _kw in ARMS.values():
    _kw.setdefault("states", False)
    _kw.setdefault("states_both", False)
    if _kw["states"]:
        _kw["states_more"] = dict(UNTUNED, **(_kw.get("states_more") or {}))
MOVING = bool(os.environ.get("GRID_MOVING"))     # the gate on each track's moving rows alone
ONLY = os.environ.get("GRID_ARMS")
if ONLY:
    ARMS = {k: v for k, v in ARMS.items() if any(k.startswith(a) for a in ONLY.split(","))}


def _load(path):
    from smappy.io.formats import load
    t = load(str(path))
    return t[0] if isinstance(t, tuple) else t


def shipped(path_mid, path_dim):
    """GFP's rows from TM's table, far-red's from TD's: one table, as *auto* would make it."""
    from smappy.locs import concat
    a, b = _load(path_mid), _load(path_dim)
    a = a[np.asarray(a["camera_channel"]) == 0]
    b = b[np.asarray(b["camera_channel"]) == 1]
    t = concat([a, b])
    return t[np.argsort(np.asarray(t["frame"]), kind="stable")]


def link(locs, kw):
    """Track ids, each half and laser linked on its own (`track_net.link_cues`)."""
    from smappy.track_net import CUE_COLUMNS, LinkOptions, link_cues
    opts = LinkOptions(**kw)
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "camera_channel", "own_index", *CUE_COLUMNS)}
    ph = np.asarray(locs["photons"], float)
    err = np.asarray(locs["xy_err_nm"], float) / compare.PX if "xy_err_nm" in locs else None
    tid = np.full(len(g["x_nm"]), -1)
    nxt = 0
    for ch in (0, 1):
        for parity in (0, 1):
            r = np.flatnonzero((g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if not len(r):
                continue
            t, _ = link_cues(g["own_index"][r].astype(int), g["x_nm"][r] / compare.PX, g["y_nm"][r] / compare.PX,
                             {c: g[c][r].astype(float) for c in CUE_COLUMNS}, opts, photons=ph[r],
                             loc_err=err[r] if err is not None else None)
            tid[r] = np.where(t >= 0, t + nxt, -1)
            nxt = int(tid.max()) + 1 if (tid >= 0).any() else nxt
    return tid


def lengths(tid):
    _, c = np.unique(tid[tid >= 0], return_counts=True)
    return c


def run(name):
    SB.WALK_TEST = "classify"
    res = {}
    if name.startswith("m"):
        ro = "" if name == "m6" else f".{name}"
        tables = {lab: shipped(DC.OUT / f"real_own{ro}.{lab}.FINM.hdf5", DC.OUT / f"real_own{ro}.{lab}.FIN.hdf5")
                  for lab in ("movie", "shuffled")}
    else:
        tables = {"sim": shipped(DC.OUT / f"{name}.netfit_FINM.hdf5", DC.OUT / f"{name}.netfit_FIN.hdf5")}
    cache = {}
    gates = [float(g) for g in os.environ.get("GRID_GATES", "0.3").split(",")]
    for (arm, kw), gate in [(a, g) for a in ARMS.items() for g in gates]:
        base, arm = arm, (arm if gate == 0.3 else f"{arm} gate{gate}")
        t0 = time.time()
        r = {}
        for lab, locs in tables.items():
            if (base, lab) not in cache:
                cache[(base, lab)] = link(locs, kw)
            tid = cache[(base, lab)]
            pw = np.asarray(locs["p_walk"], float)
            SB.classified_walkers = SC.with_state(SC.mean_walk(tid, pw), gate, max(0.6, gate + 0.1),
                                                  SC.mean_walk(tid, pw, np.asarray(locs["p_still"], float))
                                                  if MOVING else None)
            table = SC.CG.table_with(locs, tid)
            if lab == "sim":
                s = SB.score(DC.recipe_of(name), table, track_ids=tid, filt=DC.NO_FILTER)
                r = {int(ch): {k: s[ch].get(k) for k in ("recall_in_focus", "precision", "tracks_per_called_walker",
                                                         "covered_share_median", "detected")} for ch in s}
            else:
                c = DC.own_counts(table)
                r[lab] = {int(ch): c[ch]["walkers_per_100um2"] for ch in c}
            L = lengths(tid)
            r.setdefault("track_len", {})[lab] = [float(np.percentile(L, q)) for q in (50, 90)] if len(L) else []
        r["seconds"] = round(time.time() - t0, 1)
        res[arm] = r
        if name.startswith("m"):
            print(f"{name} {arm:24s} " + "  ".join(f"ch{ch} {r['movie'][ch]:.1f} ({r['shuffled'][ch]:.1f})"
                                                  for ch in (0, 1)) + f"  {r['seconds']} s", flush=True)
        else:
            print(f"{name} {arm:24s} " + "  ".join(
                f"ch{ch} {r[ch]['recall_in_focus']:.2f} / {r[ch]['precision']:.2f} frag "
                f"{r[ch]['tracks_per_called_walker']:.2f} cov {r[ch]['covered_share_median'] or float('nan'):.2f}"
                for ch in (0, 1)) + f"  {r['seconds']} s", flush=True)
    SB.classified_walkers = SC._classified
    tag = os.environ.get("GRID_TAG", "")
    with open(DC.OUT / f"grid{tag}.{name}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    for name in sys.argv[1:]:
        run(name)
