"""Are the molecules sorted into the right classes?  Not only the walkers: for every true state (walking, stuck,
diffusing) the share of its localizations that *Classify tracks* calls walker, stuck, diffusing, stopped, unclear
or short, or that are in no track (`score_baseline.class_table`); on movie 6 each class's share of the
localizations and its tracks per 100 um^2, beside the shuffled control.

Workflows: ``oracle:SOURCE`` -- SOURCE's localizations (``fms`` or a model) on perfect links
(`score_baseline.oracle_ids`), the ceiling of linking, simulations only; ``fms`` -- *Fit moving spots*' own tracks, *Classify tracks* as it is; a netfit model (``KD0_s0``,
``KC0_s0``, the tables of `density_compare.py netfit` / `real_own`) -- linked in two layers, still memory 10, cut,
and classified with the network's state as gate (0.3) and promotion (0.6) (`linkcheck.py`, `stateclass.py`).

    python benchmarks/kinesin_sim/classshare.py WORKFLOW NAME ...     NAME: x1 x2 x4 real

``linker:TAG`` -- a model without track outputs (``KB``: moving data, no offsets or state), its tables as
`cross_models.py` writes them under TAG, linked by *Link tracks*' global assignment (300 nm, memory 3 own frames,
minimum 5) and cut at jumps -- turns need a walking state, which it lacks -- then *Classify tracks* without the
network's state: the best a network without the extra outputs gets today (docs/tracking-network-plan.md §8).

``KINESIN_LINK`` names another of `linkcheck.VARIANTS` for the netfit workflows (default: two layers, still
memory 10).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cutglue as CG
import density_compare as DC
import linkcheck as LC
import score_baseline as SB
import stateclass as SC

from smappy.io.formats import load

#: the columns printed, in this order (the rest is small)
#: the linking of the netfit workflows (`linkcheck.VARIANTS`)
LINK = os.environ.get("KINESIN_LINK", "layers, still memory 10")
SHOWN = ("walker", "stuck", "diffusing", "stopped", "unclear", "short", "unlinked")


def _load(path):
    t = load(str(path))
    return t[0] if isinstance(t, tuple) else t


def tracks_of(locs, workflow):
    """Track ids and the classes' rule, the workflow's way."""
    if workflow.startswith("oracle:"):          # perfect links, *Classify tracks* as it is
        return np.full(len(np.asarray(locs["x_nm"])), -1), SB.classes_of
    if workflow == "fms":
        return np.asarray(locs["track_id"]), SB.classes_of
    if workflow.startswith("linker:"):
        from smappy.tracking.cut import cut_tracks
        tid = DC.linked_ids(locs, DC.NETFIT_FILTER, algorithm="global")
        own = np.asarray(locs["frame"]) // 2
        tid = cut_tracks(tid, own, np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float),
                         floor=0.0)
        return tid, SB.classes_of
    tid, _ = LC.link(locs, LINK)
    return tid, SC.classes_with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)), 0.3, 0.6)


def shares(tab, row):
    t = np.asarray(tab["table"])
    r = t[tab["rows"].index(row)]
    return {c: r[tab["cols"].index(c)] / max(r.sum(), 1) for c in SHOWN}, int(r.sum())


if __name__ == "__main__":
    SB.WALK_TEST = "classify"
    workflow = sys.argv[1]
    res = {}
    for name in sys.argv[2:]:
        if name == "real":
            r = {}
            for label in ("movie", "shuffled"):
                f = f"real_own{DC.RO}.{label}.{workflow.split(':')[-1]}.hdf5"
                locs = _load(DC.OUT / f)
                tid, rule = tracks_of(locs, workflow)
                SB.CLASS_OF = rule
                if workflow != "fms" and not workflow.startswith("linker:"):
                    SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)),
                                                          0.3, 0.6)
                r[label] = DC.own_counts(CG.table_with(locs, tid))
                SB.classified_walkers = SC._classified
            res[name] = r
            for ch in (0, 1):
                for what in ("class_share", "class_tracks_per_100um2"):
                    m, s = r["movie"][ch][what], r["shuffled"][ch][what]
                    fmt = "{:.2f}" if what == "class_share" else "{:.1f}"
                    print(f"{workflow} real half {ch} {what:24s}",
                          "  ".join(f"{c} {fmt.format(m.get(c, 0))} ({fmt.format(s.get(c, 0))})" for c in SHOWN),
                          flush=True)
        else:
            src = workflow.split(":")[-1]
            SB.ORACLE = workflow.startswith("oracle:")
            locs = _load(DC.OUT / (f"{name}.fms.hdf5" if src == "fms" else f"{name}.netfit_{src}.hdf5"))
            tid, rule = tracks_of(locs, workflow)
            SB.CLASS_OF = rule
            if workflow != "fms" and not workflow.startswith("linker:") and not SB.ORACLE:
                SB.classified_walkers = SC.with_state(SC.mean_walk(tid, np.asarray(locs["p_walk"], float)), 0.3, 0.6)
            s = SB.score(DC.recipe_of(name), CG.table_with(locs, tid), track_ids=tid, filt=DC.NO_FILTER)
            SB.classified_walkers = SC._classified
            res[name] = {ch: {"classes": s[ch]["classes"], "recall_in_focus": s[ch]["recall_in_focus"],
                              "precision": s[ch]["precision"], "speed_ratio_median": s[ch]["speed_ratio_median"],
                              "covered_share_median": s[ch]["covered_share_median"]} for ch in s}
            for ch in s:
                print(f"{workflow} {name} half {ch}: walkers {s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}",
                      flush=True)
                for st in ("walking", "stuck", "diffusing"):
                    sh, n = shares(s[ch]["classes"], st)
                    print(f"   true {st:9s} (n {n:6d}):", "  ".join(f"{c} {sh[c]:.2f}" for c in SHOWN), flush=True)
    SB.CLASS_OF = None
    with open(DC.OUT / f"classshare{DC.RO}.{workflow.replace(':', '_')}.{LINK.replace(' ', '_').replace(',', '')}.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)
