"""Today's kinesin pipeline -- fit, filter, link, walking test (`compare.py`)
-- scored against the simulator's truth.

Per half, in its laser's frames, inside its lit disc, as `compare.py` counts:

* **the truth**: each molecule's spots of that colour (a dimer's two dyes of
  one colour are one spot), its state per frame.  A *true walker* is a
  molecule with a walking run -- consecutive frames of its laser in state 0 --
  of at least `MIN_RUN` frames and `compare.MIN_DISPLACEMENT_NM`: what the
  walking test could see at best.
* **matching**: a fit is the nearest true spot of its frame and colour within
  `MATCH_NM` (a second-half fit put on the main half by the recipe's map).
* **the stages a true walker is lost at**: located (`MIN_RUN` of its walking
  frames fitted and passing), linked (one track holds `MIN_RUN` of them),
  called a walker (that track passes the walking test).
* **a detected walker** is right when most of its fits are one molecule's
  and most of those walking; otherwise it is false, named by what most of its
  fits are (stuck, diffusing, cytosolic, unmatched) or *mixed*.
* **speed and ends** of the right ones: the line fitted along the track
  against time, for the fits and for the molecule's true positions in the
  same frames; the track's first and last frame against the walking run's.
* **per localization**, every passing fit's true state against what the
  pipeline made of it: in a walker track, in another track, in none.

    python benchmarks/kinesin_sim/score_baseline.py RECIPE.sim.yaml [LOCS.hdf5]

Without LOCS the recipe is fitted as `compare.fit` does (``$CUTOFF``, default 1.2) and the table saved
beside it; the scores are printed and written to ``<recipe>.score.json``.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare

PX = compare.PX
MATCH_NM = 200.0
MIN_RUN = 5
#: a true spot dimmer than this is no spot (a molecule bound for a sliver of the frame)
MIN_TRUE_PHOTONS = 1.0
#: a walker *in focus*: MIN_RUN frames of a walking run within this of the focal plane
#: spanning the displacement -- half the preset's walking spots are further and
#: hardly ever fitted (the cell is 2.5 um, its filaments up to 1.2 um high)
FOCUS_NM = 300.0
STATES = ("walking", "stuck", "diffusing", "cytosolic")


def _half_geometry(recipe):
    from smappy.simulate.camera import illumination_discs, split_layout
    from smappy.simulate.source import read_recipe
    settings = read_recipe(recipe)
    lasers = settings.acquisition.lasers(settings.n_frames)
    h = np.asarray(split_layout(settings)["transformation"], float)
    out = []
    for ch, (centre, radius_px) in enumerate(illumination_discs(settings)):
        parity = int(np.flatnonzero(lasers == ch + 1)[0] % 2)
        out.append((parity, centre, radius_px))
    return out, h


def _to_main(x, y, h):
    p = np.c_[x / PX, y / PX, np.ones(len(x))] @ h.T
    return p[:, 0] / p[:, 2] * PX, p[:, 1] / p[:, 2] * PX


def truth_spots(truth, ch, parity, inside, with_z=False):
    """The truth of colour ``ch + 1`` as one spot per molecule and frame:
    mean place, summed photons, its state; frames as the laser's own count."""
    t = {k: np.asarray(truth[k]) for k in ("frame", "x_nm", "y_nm", "channel", "photons",
                                           "track_id_true", "state_true", "component", "z_nm")}
    sel = (t["channel"] == ch + 1) & (t["photons"] >= MIN_TRUE_PHOTONS) & (t["frame"] % 2 == parity) & inside(t["x_nm"], t["y_nm"])
    t = {k: v[sel] for k, v in t.items()}
    key = t["track_id_true"].astype(np.int64) * 100000 + t["frame"]
    u, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    w = np.bincount(inv, weights=t["photons"])
    first = np.unique(inv, return_index=True)[1]
    return {"mol": u // 100000, "k": (u % 100000) // 2,
            "x": np.bincount(inv, weights=t["x_nm"]) / n,
            "y": np.bincount(inv, weights=t["y_nm"]) / n,
            "photons": w, "state": t["state_true"][first], "component": t["component"][first],
            "z": np.bincount(inv, weights=t["z_nm"]) / n}


def walking_runs(ts):
    """Per molecule, its runs of consecutive own frames walking: (mol, k0, k1
    inclusive, displacement nm, rows)."""
    runs = []
    order = np.lexsort((ts["k"], ts["mol"]))
    mol, k, st = ts["mol"][order], ts["k"][order], ts["state"][order]
    walk = st == 0
    brk = np.r_[True, (mol[1:] != mol[:-1]) | (k[1:] != k[:-1] + 1) | (walk[1:] != walk[:-1])]
    starts = np.flatnonzero(brk)
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        if not walk[a]:
            continue
        rows = order[a:b]
        d = np.hypot(ts["x"][rows[-1]] - ts["x"][rows[0]], ts["y"][rows[-1]] - ts["y"][rows[0]])
        runs.append((int(mol[a]), int(k[a]), int(k[b - 1]), float(d), rows))
    return runs


def _slope(t, x, y):
    """Speed along the line through the points: the slope of the projection
    on their principal axis against time, nm per own frame."""
    p = np.c_[x - x.mean(), y - y.mean()]
    axis = np.linalg.svd(p, full_matrices=False)[2][0]
    return abs(np.polyfit(t, p @ axis, 1)[0])


def walking_of(tid, x, y, k):
    """The walking test of `compare.walkers` on tracks already made: the runs
    of ``tid`` (-1 none) and the indices of those that pass."""
    from smappy import traces as T
    r = T.runs(tid, k)
    xs, ys, fs = x[r.order], y[r.order], k[r.order].astype(float)
    st = T.statistics(r, xs, ys, fs)
    ok = ((st["displacement_nm"] >= compare.MIN_DISPLACEMENT_NM)
          & (st["eccentricity"] >= compare.MIN_ECCENTRICITY) & (r.n >= MIN_RUN))
    walk = [j for j in np.flatnonzero(ok)
            if compare.steady(*(v[r.start[j]:r.start[j] + r.n[j]] for v in (xs, ys, fs)))]
    return r, walk


#: how tracks made elsewhere are called walkers: "walking" -- `compare.walkers`' test, steady
#: progress and an elongated cloud, which refuses pauses -- or "classify" -- *Classify tracks*
#: (`track_classes.classify`, walks, pauses and diffusion by `segment_tracks`), class walker
WALK_TEST = os.environ.get("KINESIN_WALK_TEST", "walking")


#: each track's class for the class table (`class_table`): a callable ``(tid, x, y, k, err) -> {id: class name}``
#: (`classes_of`, or `stateclass.classes_with_state`); None: no table
CLASS_OF = None


def classes_of(tid, x, y, k, err):
    """*Classify tracks*' class of every track, by name (the kinesin preset's timing)."""
    from smappy.track_classes import CLASSES, classify
    rows = classify(tid, k, x, y, err, own_frame_s=0.1, exposure_s=0.05)
    return {int(i): CLASSES[int(c)] for i, c in zip(rows["id"], rows["class"])}


#: the class table on perfect links (`oracle_ids`) instead of the tracks given: the ceiling linking can reach
ORACLE = False
#: the longest gap, own frames, a perfect link bridges
ORACLE_GAP = 2


def oracle_ids(mol, k):
    """Tracks from the truth: each molecule's matched localizations, cut where it was not found for more than
    `ORACLE_GAP` own frames; -1 where unmatched."""
    tid = np.full(len(mol), -1, np.int64)
    ok = np.flatnonzero(mol >= 0)
    o = ok[np.lexsort((k[ok], mol[ok]))]
    if not len(o):
        return tid
    new = np.r_[True, (mol[o][1:] != mol[o][:-1]) | (np.diff(k[o]) > ORACLE_GAP)]
    tid[o] = np.cumsum(new) - 1
    return tid


def class_table(state, tid, classes):
    """Localizations by true state (rows: `STATES`, then ``unmatched``) and called class (columns: *Classify
    tracks*' `CLASSES`, then ``unlinked``) -- whether the molecules end up in the right class, not only the
    walkers.  ``state`` per localization (-1 unmatched), ``tid`` its track (-1 none), ``classes`` by track id."""
    from smappy.track_classes import CLASSES
    cols = list(CLASSES) + ["unlinked"]
    rows = list(STATES) + ["unmatched"]
    tab = np.zeros((len(rows), len(cols)), int)
    called = np.array([classes.get(int(t), "unlinked") if t >= 0 else "unlinked" for t in tid])
    for i, st in enumerate(state):
        tab[st if st >= 0 else len(STATES), cols.index(called[i])] += 1
    return {"rows": rows, "cols": cols, "table": tab.tolist()}


def classified_walkers(tid, x, y, k, err):
    """The runs of ``tid`` and the indices of those *Classify tracks* calls walkers (own frames
    100 ms apart, 50 ms exposure, the kinesin preset's)."""
    from smappy import traces as T
    from smappy.track_classes import CLASSES, classify
    r = T.runs(tid, k)
    rows = classify(tid, k, x, y, err, own_frame_s=0.1, exposure_s=0.05)
    walkers = set(np.asarray(rows["id"])[np.asarray(rows["class"]) == CLASSES.index("walker")].tolist())
    return r, [j for j in range(len(r.n)) if int(r.ids[j]) in walkers]


def score_half(locs, truth, ch, parity, centre, radius_px, h, track_ids=None, filt=None):
    """``track_ids``, one per row of ``locs`` (-1: in none), scores tracks
    made elsewhere instead of linking the passing fits; ``filt`` replaces
    `compare.FILTER`."""
    inside = (lambda x, y: np.hypot(x / PX - centre[0], y / PX - centre[1]) <= radius_px)
    area = np.pi * (radius_px * PX / 1000) ** 2
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "xy_err_nm", "logl_rel",
                                          "sigma_nm", "camera_channel", "photons")}
    own = (g["camera_channel"] == ch) & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"])
    filt = filt or compare.FILTER
    keep = own & (g["xy_err_nm"] <= filt["xy_err_nm"]) \
        & (g["logl_rel"] >= filt["logl_rel"]) & (g["sigma_nm"] <= filt["sigma_nm"])
    x, y, k = g["x_nm"][keep], g["y_nm"][keep], g["frame"][keep] // 2
    if track_ids is None:
        _, r, walk = compare.walkers(x, y, k)
    else:
        if WALK_TEST == "classify":
            r, walk = classified_walkers(np.asarray(track_ids)[keep], x, y, k, g["xy_err_nm"][keep])
        else:
            r, walk = walking_of(np.asarray(track_ids)[keep], x, y, k)

    # each passing fit's true spot
    # the truth is on the main half's chip: its disc there
    cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]
    inside_main = (lambda x, y: np.hypot(x / PX - cm[0] / cm[2], y / PX - cm[1] / cm[2]) <= radius_px)
    ts = truth_spots(truth, ch, parity, inside_main)
    xm, ym = (x, y) if ch == 0 else _to_main(x, y, h)
    match = np.full(len(x), -1)
    from scipy.spatial import cKDTree
    by_k = {}
    for i, kk in enumerate(ts["k"]):
        by_k.setdefault(kk, []).append(i)
    for kk in np.unique(k):
        rows = np.flatnonzero(k == kk)
        cand = by_k.get(kk)
        if not cand:
            continue
        cand = np.asarray(cand)
        d, j = cKDTree(np.c_[ts["x"][cand], ts["y"][cand]]).query(np.c_[xm[rows], ym[rows]])
        ok = d <= MATCH_NM
        match[rows[ok]] = cand[j[ok]]
    fit_mol = np.where(match >= 0, ts["mol"][np.maximum(match, 0)], -1)
    fit_state = np.where(match >= 0, ts["state"][np.maximum(match, 0)], -1)

    classes = None
    if CLASS_OF is not None and track_ids is not None:
        tk = oracle_ids(fit_mol, k) if ORACLE else np.asarray(track_ids)[keep]
        classes = class_table(fit_state, tk, CLASS_OF(tk, x, y, k, g["xy_err_nm"][keep]))

    # the truth's walkers and how far each got
    runs = [w for w in walking_runs(ts) if w[2] - w[1] + 1 >= MIN_RUN
            and w[3] >= compare.MIN_DISPLACEMENT_NM]
    walker_mols = sorted({w[0] for w in runs})
    focused = set()
    for w in runs:
        rows_f = w[4][np.abs(ts["z"][w[4]]) <= FOCUS_NM]
        if len(rows_f) >= MIN_RUN and np.hypot(np.ptp(ts["x"][rows_f]), np.ptp(ts["y"][rows_f])) \
                >= compare.MIN_DISPLACEMENT_NM:
            focused.add(w[0])
    track_of = np.full(len(x), -1)
    for j in range(len(r.n)):
        track_of[r.order[r.start[j]:r.start[j] + r.n[j]]] = j
    walk_set = set(walk)

    # detected walkers: right or false
    detected = []
    for j in walk:
        rows = r.order[r.start[j]:r.start[j] + r.n[j]]
        m = fit_mol[rows]
        vals, counts = np.unique(m, return_counts=True)
        top = vals[counts.argmax()]
        purity = counts.max() / len(rows)
        st = fit_state[rows][m == top]
        if top >= 0 and purity >= 0.5 and np.mean(st == 0) >= 0.5:
            kind = "right"
        elif purity < 0.5:
            kind = "mixed"
        elif top < 0:
            kind = "unmatched"
        else:
            kind = STATES[int(np.bincount(st, minlength=4).argmax())]
        detected.append({"track": int(j), "mol": int(top), "purity": float(purity),
                         "kind": kind, "rows": rows})

    stage = {}
    for mol in walker_mols:
        mine = [w for w in runs if w[0] == mol]
        wk = set()
        for w in mine:
            wk.update(range(w[1], w[2] + 1))
        rows = np.flatnonzero((fit_mol == mol) & np.isin(k, list(wk)))
        tracks = track_of[rows]
        per_track = np.bincount(tracks[tracks >= 0]) if (tracks >= 0).any() else np.zeros(0, int)
        found = [d for d in detected if d["mol"] == mol and d["kind"] == "right"]
        stage[mol] = ("called" if found else
                      "linked" if per_track.size and per_track.max() >= MIN_RUN else
                      "located" if len(rows) >= MIN_RUN else "missed")

    # speed and ends of the right ones
    errors = []
    for d in detected:
        if d["kind"] != "right":
            continue
        rows = d["rows"]
        rows = rows[fit_mol[rows] == d["mol"]]
        kk = k[rows].astype(float)
        if len(np.unique(kk)) < 3:
            continue
        v_fit = _slope(kk, x[rows], y[rows])
        tr = match[rows]
        v_true = _slope(kk, ts["x"][tr], ts["y"][tr])
        best = max((w for w in runs if w[0] == d["mol"]),
                   key=lambda w: len(set(range(w[1], w[2] + 1)) & set(kk.astype(int))),
                   default=None)
        e = {"speed_fit_nm_s": v_fit / 0.1, "speed_true_nm_s": v_true / 0.1,
             "length": len(rows)}
        if best is not None:
            e["start_err"] = int(k[d["rows"]].min() - best[1])
            e["end_err"] = int(k[d["rows"]].max() - best[2])
            e["run_length"] = int(best[2] - best[1] + 1)
        errors.append(e)

    # identity (joining.py): per in-focus true walker, the tracks of MIN_RUN or more fits its
    # walking fits fall in and the largest share in one; per such track, the changes of
    # molecule along it (matched fits only, in time order)
    long_track = np.zeros(len(r.n) + 1, bool)
    long_track[:-1] = r.n >= MIN_RUN
    fragments, best_share = [], []
    for mol in focused:
        wk = set()
        for w in runs:
            if w[0] == mol:
                wk.update(range(w[1], w[2] + 1))
        rows = np.flatnonzero((fit_mol == mol) & np.isin(k, list(wk)))
        if not len(rows):
            continue
        tr = track_of[rows]
        tr = tr[(tr >= 0) & long_track[tr]]
        counts = np.bincount(tr) if len(tr) else np.zeros(1, int)
        fragments.append(int((counts >= 2).sum()))
        best_share.append(counts.max() / len(rows))
    # pauses (Jonas, 2026-12-01): a walker's own pause (its fits in state stuck) belongs in its
    # track; a stuck molecule it passes must not be joined on (stuck - walk - stuck).  Per
    # in-focus true walker with MIN_PAUSE or more pause fits, the share of them in the track
    # holding most of its walking fits; per track holding MIN_RUN or more of a true walker's
    # walking fits, whether it also holds MIN_PAUSE or more fits of *other* molecules in state
    # stuck, before or after the walker's fits (ends) or between them (inside)
    MIN_PAUSE = 3
    pause_kept, pause_all = 0, 0
    pause_share = []
    for mol in focused:
        wk = set()
        for w in runs:
            if w[0] == mol:
                wk.update(range(w[1], w[2] + 1))
        walking_rows = np.flatnonzero((fit_mol == mol) & np.isin(k, list(wk)))
        tr = track_of[walking_rows]
        tr = tr[tr >= 0]
        pause_rows = np.flatnonzero((fit_mol == mol) & (fit_state == 1))
        if len(pause_rows) < MIN_PAUSE or not len(tr):
            continue
        best = np.bincount(tr).argmax()
        kept = int((track_of[pause_rows] == best).sum())
        pause_kept += kept
        pause_all += len(pause_rows)
        pause_share.append(kept / len(pause_rows))
    walker_tracks, foreign_ends, foreign_inside = 0, 0, 0
    for j in np.flatnonzero(long_track[:-1]):
        rows = r.order[r.start[j]:r.start[j] + r.n[j]]
        walking = rows[(fit_state[rows] == 0) & np.isin(fit_mol[rows], walker_mols)]
        if len(walking) < MIN_RUN:
            continue
        mols, counts = np.unique(fit_mol[walking], return_counts=True)
        main = mols[counts.argmax()]
        walker_tracks += 1
        main_k = k[rows[fit_mol[rows] == main]]
        other = rows[(fit_mol[rows] >= 0) & (fit_mol[rows] != main) & (fit_state[rows] == 1)]
        if len(other) < MIN_PAUSE:
            continue
        outside = (k[other] < main_k.min()) | (k[other] > main_k.max())
        if outside.sum() >= MIN_PAUSE:
            foreign_ends += 1
        elif (~outside).sum() >= MIN_PAUSE:
            foreign_inside += 1
    switches = 0
    n_long = int(long_track.sum())
    for j in np.flatnonzero(long_track[:-1]):
        rows = r.order[r.start[j]:r.start[j] + r.n[j]]
        m = fit_mol[rows[np.argsort(k[rows], kind="stable")]]
        m = m[m >= 0]
        switches += int((np.diff(m) != 0).sum())

    # per localization: true state against what became of it
    pred = np.where(track_of < 0, 2, np.where(np.isin(track_of, list(walk_set)), 0, 1))
    confusion = np.zeros((5, 3), int)
    np.add.at(confusion, (np.where(fit_state >= 0, fit_state, 4), pred), 1)

    kinds = {d["kind"] for d in detected}
    n_frames = int(g["frame"].max() // 2 + 1)
    stages = {s: sum(v == s for v in stage.values()) for s in ("called", "linked", "located", "missed")}
    return {
        "true_walkers": len(walker_mols),
        "true_walkers_per_100um2": 100 * len(walker_mols) / area,
        "stage": stages,
        "recall": stages["called"] / max(len(walker_mols), 1),
        "in_focus_walkers": len(focused),
        "stage_in_focus": {st: sum(stage[m] == st for m in focused)
                           for st in ("called", "linked", "located", "missed")},
        "recall_in_focus": sum(stage[m] == "called" for m in focused) / max(len(focused), 1),
        "called_out_of_focus": sum(v == "called" and m not in focused for m, v in stage.items()),
        "detected": len(detected),
        "detected_kind": {kd: sum(d["kind"] == kd for d in detected) for kd in sorted(kinds)},
        "precision": sum(d["kind"] == "right" for d in detected) / max(len(detected), 1),
        # walker tracks holding another molecule's fits too: swaps and mislinks
        "impure_walker_tracks": sum(d["purity"] < 0.9 for d in detected),
        "tracks_per_called_walker": (sum(d["kind"] == "right" for d in detected)
                                     / max(stages["called"], 1)),
        "speed_ratio_median": (float(np.median([e["speed_fit_nm_s"] / e["speed_true_nm_s"]
                                                for e in errors])) if errors else None),
        "speed_true_median_nm_s": (float(np.median([e["speed_true_nm_s"] for e in errors]))
                                   if errors else None),
        "start_err_median": (float(np.median([e["start_err"] for e in errors if "start_err" in e]))
                             if errors else None),
        "end_err_median": (float(np.median([e["end_err"] for e in errors if "end_err" in e]))
                           if errors else None),
        "covered_share_median": (float(np.median([e["length"] / e["run_length"] for e in errors
                                                  if "run_length" in e])) if errors else None),
        "fragments_per_walker_mean": float(np.mean(fragments)) if fragments else None,
        "best_share_median": float(np.median(best_share)) if best_share else None,
        "tracks": n_long,
        "switches_per_100_tracks": 100 * switches / max(n_long, 1),
        "own_pause_fits_kept": pause_kept, "own_pause_fits": pause_all,
        "own_pause_share_median": float(np.median(pause_share)) if pause_share else None,
        "walker_tracks": walker_tracks,
        "foreign_stuck_at_ends": foreign_ends, "foreign_stuck_inside": foreign_inside,
        "confusion_rows": list(STATES) + ["unmatched"],
        "confusion_cols": ["walker track", "other track", "unlinked"],
        "confusion": confusion.tolist(),
        "rejected": int((own & ~keep).sum()), "passing": int(keep.sum()),
        "frames": n_frames,
        "walker_stage_by_mol": {int(m): s for m, s in stage.items()},
        "errors": errors,
        "classes": classes,
    }


def score(recipe, locs, track_ids=None, filt=None):
    from smappy.io.tiff import open_stack
    truth = open_stack(recipe).truth()
    halves, h = _half_geometry(recipe)
    return {ch: score_half(locs, truth, ch, *geo, h, track_ids=track_ids, filt=filt)
            for ch, geo in enumerate(halves)}


def report(out):
    lines = []
    for ch, s in out.items():
        name = ("GFP (left)", "far-red (right)")[int(ch)]
        lines.append(f"== {name}: {s['true_walkers']} true walkers "
                     f"({s['true_walkers_per_100um2']:.1f} per 100 um2), {s['passing']} passing fits, "
                     f"{s['rejected']} rejected")
        lines.append(f"   stage reached: {s['stage']}  recall {s['recall']:.2f}")
        lines.append(f"   in focus (|z| <= {FOCUS_NM:.0f} nm): {s['in_focus_walkers']} walkers, stage "
                     f"{s['stage_in_focus']}  recall {s['recall_in_focus']:.2f}; called but not in focus "
                     f"{s['called_out_of_focus']}")
        lines.append(f"   detected walkers {s['detected']}: {s['detected_kind']}  precision "
                     f"{s['precision']:.2f}  tracks per walker {s['tracks_per_called_walker']:.2f}")
        if s["speed_ratio_median"] is not None:
            lines.append(f"   speed fit/true {s['speed_ratio_median']:.2f} (true median "
                         f"{s['speed_true_median_nm_s']:.0f} nm/s); start err {s['start_err_median']:+.0f},"
                         f" end err {s['end_err_median']:+.0f} frames; run covered "
                         f"{s['covered_share_median']:.2f}")
        lines.append("   per localization (rows truth, cols " + ", ".join(s["confusion_cols"]) + "):")
        for name_r, row in zip(s["confusion_rows"], s["confusion"]):
            tot = max(sum(row), 1)
            lines.append(f"     {name_r:10s} " + " ".join(f"{v:7d}" for v in row)
                         + "   " + " ".join(f"{v / tot:5.2f}" for v in row))
    return "\n".join(lines)


if __name__ == "__main__":
    recipe = Path(sys.argv[1])
    cutoff = float(os.environ.get("CUTOFF", "1.2"))
    tag = "" if cutoff == 1.2 else f"_c{cutoff:g}"
    if len(sys.argv) > 2:
        from smappy.io.formats import load
        locs = load(sys.argv[2])
        locs = locs[0] if isinstance(locs, tuple) else locs
    else:
        from smappy.io.formats import save
        locs = compare.fit(recipe, layout=("right-left mirrored", "left"), cutoff=cutoff)
        save(locs, str(recipe.parent / (recipe.name.split(".")[0] + f"{tag}.locs.hdf5")))
    out = score(recipe, locs)
    with open(recipe.parent / (recipe.name.split(".")[0] + f"{tag}.score.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(report(out))
