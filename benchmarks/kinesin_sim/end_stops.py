"""Why do walker tracks start or end with a stop?  (RESULTS.md §9)

Tracks as *Fit moving spots* and *Classify tracks* make them, on the dynamic
layer's usual fits (N = 40, 7 px, cutoff 1.2, `compare.FILTER`; the tables
`joining_data.py` writes): *Link tracks*' simple linker per half and laser in
own frames (300 nm, memory 3; `joining.today`), tracks of 5+ localizations,
called walkers by `track_classes.classify`; each walker's segments as
`classify` made them (`segment_tracks` with the track's own precision,
`track_sigma`, over all tracks of the half, so the diffusion grid is the
same).  A walker *starts* (*ends*) *with a stop* when its first (last) segment
is a pause.

Per end pause, from the fits alone (movie 6 and the simulations alike):

* its length in localizations and own frames, and the share of those frames
  holding a fit (``fill``);
* ``progress``: the pause's own slope along the neighbouring walk's
  direction, over that walk's speed -- 1 a walk misread, 0 a real stop;
* ``evidence``: chi^2 of walk + pause joined into one walk, less walk and
  pause apart, in the track's precision -- what the stop buys, against the
  ``PENALTY log n`` a pause after a walk costs (`segment_tracks`);
* photons and PSF width against the walk's (focus, another molecule).

From the truth (simulations; each fit the nearest true spot of its frame
within 200 nm, as `score_baseline`): the track's molecule is the one most of
its walking-segment fits are; an end pause is *own paused* (most of its fits
the track's molecule in state stuck), *own walking* (the molecule, walking),
*other* (another molecule) or *unmatched* (no molecule: noise, a residual of
the running median); for own pauses, the true pause's length and whether the
molecule is still paused when the track ends (``truncated``: a pause longer
than the median's +-40 own frames is absorbed by it); the molecule's |z| at
the pause and during the walk.

The segmentation's own rate (``--null``): each walker track's own frames and
precision, its positions replaced by a straight walk at its speed plus
Gaussian noise (each fit's noise its track's sigma times its ``xy_err_nm``
over the track's median: the ends' larger scatter kept), segmented the same
way -- end stops from a molecule that never stops.

The running median (``--raw``): at each walker's first (last) place, the
spot's amplitude in the raw movie over own frames `RAW_FROM` - `RAW_TO` before
its start (after its end), less the same place's on the track's other side
in time, over the walker's own amplitude -- a molecule that stayed on where
the track stopped, its stay absorbed by the median, leaves it near 1.

Variants by environment: ``END_SEG_KW`` options of `segment_tracks` (a python
dict, e.g. ``"{'min_pause': 5}"``), ``END_LINK`` the linker's "memory,jump",
``END_SIGMA`` a bound on a walker's track precision (nm), ``END_TAG`` a suffix
for the output.

    python benchmarks/kinesin_sim/end_stops.py base1|base2|slow1|real6 [--null] [--raw]

Writes ``<name>_end_stops<tag>.json`` to ``$KINESIN_SIM_OUT``.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import admit
import combine
import compare
import joining
import score_baseline as S

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))
OWN_S, EXPOSURE_S = 0.1, 0.05
#: options of `segment_tracks` tried against today's (``KW`` env: python dict literal)
SEG_KW = eval(os.environ.get("END_SEG_KW", "{}"))
#: the linker's memory and largest jump (``END_LINK`` "memory,jump"; today's 3, 300 nm)
LINK = tuple(float(v) for v in os.environ.get("END_LINK", "3,300").split(","))


def linked(x, y, k):
    from smappy.tracking.link import link_tracks
    tid, _ = link_tracks(x, y, k, max_jump_nm=LINK[1], memory=int(LINK[0]), min_length=1)
    return joining.final_ids(tid)


# ---------------------------------------------------------------- tracks
def walker_segments(x, y, k, err, tid=None, seg_kw=None):
    """Today's tracks, the classes and the segmentation; ``tid`` given skips the linking."""
    from smappy.track_classes import CLASSES, ClassOptions, classify, track_sigma
    from smappy.tracking.processive import segment_tracks
    if tid is None:
        tid = linked(x, y, k)
    floor = np.clip(np.nan_to_num(err, nan=30.0), 5.0, None)
    sig = track_sigma(tid, k, x, y, floor)
    kw = dict(SEG_KW, **(seg_kw or {}))
    if kw:
        # classify with these options: its segmentation is the same call
        import smappy.tracking.processive as P
        orig = P.segment_tracks

        def patched(*a, **q):
            q.update(kw)
            return orig(*a, **q)
        P.segment_tracks = patched
        try:
            rows = classify(tid, k, x, y, err, own_frame_s=OWN_S, exposure_s=EXPOSURE_S)
        finally:
            P.segment_tracks = orig
    else:
        rows = classify(tid, k, x, y, err, own_frame_s=OWN_S, exposure_s=EXPOSURE_S)
    walk = np.asarray(rows["class"]) == CLASSES.index("walker")
    # a walker's track precision bounded (``END_SIGMA`` nm; RESULTS.md §9: false walkers' is poor)
    walk &= np.asarray(rows["sigma_nm"]) <= float(os.environ.get("END_SIGMA", "inf"))
    walkers = np.asarray(rows["id"])[walk]
    seg = segment_tracks(tid, k * OWN_S, x, y, sig, exposure=EXPOSURE_S,
                         min_score=ClassOptions().min_score, **kw)
    return tid, sig, {int(w) for w in walkers}, seg


def _line_chi2(t, x, y, s2):
    """chi^2 of the points about their least-squares line (both axes)."""
    if len(t) < 2:
        return 0.0
    tm = t - t.mean()
    tt = (tm * tm).sum()
    out = 0.0
    for v in (x, y):
        vm = v - v.mean()
        slope = (tm * vm).sum() / tt if tt > 0 else 0.0
        out += ((vm - slope * tm) ** 2).sum()
    return out / s2


def _mean_chi2(x, y, s2):
    return (((x - x.mean()) ** 2).sum() + ((y - y.mean()) ** 2).sum()) / s2


def end_pauses(tid, sig, walkers, seg, x, y, k, photons, width):
    """Per walker track: its first and last segment's kinds, and per end pause its numbers."""
    from smappy.tracking.processive import PAUSE, WALK
    sg = seg.segments
    out = []
    for t in sorted(walkers):
        mine = np.flatnonzero(sg["track"] == t)
        if not len(mine):
            continue
        rows_t = np.flatnonzero(tid == t)
        s2 = float(np.median(sig[rows_t])) ** 2
        rec = {"id": int(t), "n": len(rows_t), "span": int(np.ptp(k[rows_t]) + 1),
               "kinds": [int(v) for v in sg["kind"][mine]], "ends": {}}
        walk_rows = np.flatnonzero((tid == t) & (seg.state == 0))
        for side, s, nb in (("start", mine[0], mine[1] if len(mine) > 1 else -1),
                            ("end", mine[-1], mine[-2] if len(mine) > 1 else -1)):
            if sg["kind"][s] != PAUSE:
                continue
            pr = np.flatnonzero(seg.segment == s)
            pr = pr[np.argsort(k[pr])]
            e = {"n": len(pr), "span": int(np.ptp(k[pr]) + 1),
                 "frames": [int(k[pr].min()), int(k[pr].max())]}
            e["fill"] = e["n"] / e["span"]
            e["photons_ratio"] = float(np.median(photons[pr]) / np.median(photons[walk_rows])) \
                if len(walk_rows) else np.nan
            e["width_ratio"] = float(np.median(width[pr]) / np.median(width[walk_rows])) \
                if len(walk_rows) else np.nan
            e["rows"] = pr
            e["neighbour"] = int(sg["kind"][nb]) if nb >= 0 else -1
            if nb >= 0 and sg["kind"][nb] == WALK:
                wr = np.flatnonzero(seg.segment == nb)
                v = np.array([sg["vx"][nb], sg["vy"][nb]]) * OWN_S      # nm per own frame
                speed = float(np.hypot(*v))
                u = v / max(speed, 1e-9)
                tp = k[pr].astype(float)
                along = x[pr] * u[0] + y[pr] * u[1]
                slope = np.polyfit(tp, along, 1)[0] if np.ptp(tp) > 0 else 0.0
                e["progress"] = float(slope / max(speed, 1e-9))
                e["walk_speed_nm_s"] = speed / OWN_S
                both = np.r_[wr, pr]
                e["evidence"] = float(_line_chi2(k[both].astype(float), x[both], y[both], s2)
                                      - _line_chi2(k[wr].astype(float), x[wr], y[wr], s2)
                                      - _mean_chi2(x[pr], y[pr], s2))
                e["log_n"] = float(np.log(max(rec["n"], 2)))
                # where the stop sits against the walk's line, at the walk's end: across it, and
                # along it beyond the end (behind the start), nm
                tw = k[wr].astype(float)
                px_ = np.polyfit(tw, x[wr], 1)
                py_ = np.polyfit(tw, y[wr], 1)
                te = tw.max() if side == "end" else tw.min()
                ex, ey = np.polyval(px_, te), np.polyval(py_, te)
                d = np.r_[x[pr].mean() - ex, y[pr].mean() - ey]
                sign = 1.0 if side == "end" else -1.0
                e["along_nm"] = float(sign * (d @ u))
                e["across_nm"] = float(abs(d[0] * u[1] - d[1] * u[0]))
                e["gap"] = int(abs(k[pr].min() - k[wr].max()) if side == "end"
                               else abs(k[wr].min() - k[pr].max()))
            rec["ends"][side] = e
        out.append(rec)
    return out


# ---------------------------------------------------------------- truth
def match(x, y, k, ch, ts, h):
    from scipy.spatial import cKDTree
    xm, ym = (x, y) if ch == 0 else S._to_main(x, y, h)
    m = np.full(len(x), -1)
    by_k = {}
    for i, kk in enumerate(ts["k"]):
        by_k.setdefault(int(kk), []).append(i)
    for kk in np.unique(k):
        rows = np.flatnonzero(k == kk)
        cand = by_k.get(int(kk))
        if not cand:
            continue
        cand = np.asarray(cand)
        d, j = cKDTree(np.c_[ts["x"][cand], ts["y"][cand]]).query(np.c_[xm[rows], ym[rows]])
        ok = d <= S.MATCH_NM
        m[rows[ok]] = cand[j[ok]]
    return m


def truth_of(records, tid, seg, k, m, ts):
    """Each walker track's molecule and each end pause's category (module docstring)."""
    mol = np.where(m >= 0, ts["mol"][np.maximum(m, 0)], -1)
    state = np.where(m >= 0, ts["state"][np.maximum(m, 0)], -1)
    # the truth per molecule and own frame
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ts["mol"], ts["k"]))}
    for rec in records:
        walk_rows = np.flatnonzero((tid == rec["id"]) & (seg.state == 0))
        mm = mol[walk_rows]
        mm = mm[mm >= 0]
        if not len(mm):
            rec["mol"] = -1
            continue
        main = int(np.bincount(mm).argmax())
        rec["mol"] = main
        # a right walker as `score_baseline` judges one: most fits the molecule, most of those walking
        all_rows = np.flatnonzero(tid == rec["id"])
        mine = mol[all_rows] == main
        rec["right"] = bool(mine.mean() >= 0.5 and np.mean(state[all_rows][mine] == 0) >= 0.5)
        zw = [abs(ts["z"][key[(main, int(kk))]]) for kk in k[walk_rows] if (main, int(kk)) in key]
        rec["z_walk"] = float(np.median(zw)) if zw else np.nan
        for side, e in rec["ends"].items():
            pr = e["rows"]
            pm, ps = mol[pr], state[pr]
            own = pm == main
            if own.mean() > 0.5:
                e["truth"] = "own " + ("paused", "walking", "diffusing", "cytosolic")[
                    int(np.argmax([np.sum(ps[own] == c) for c in (1, 0, 2, 3)]))]
            elif np.mean(pm >= 0) > 0.5:
                o = pm[(pm >= 0) & (pm != main)]
                st = ps[(pm >= 0) & (pm != main)]
                e["truth"] = "other " + S.STATES[int(np.bincount(st, minlength=4).argmax())] \
                    if len(o) else "mixed"
            else:
                e["truth"] = "unmatched"
            # the molecule over the pause's frames, and its true pause
            k0, k1 = e["frames"]
            idx = [key.get((main, kk)) for kk in range(k0, k1 + 1)]
            st = np.array([ts["state"][i] if i is not None else -1 for i in idx])
            z = np.array([abs(ts["z"][i]) if i is not None else np.nan for i in idx])
            e["mol_state_share"] = {n: float(np.mean(st == c)) for c, n in
                                    ((0, "walking"), (1, "stuck"), (-1, "absent"))}
            e["z_pause"] = float(np.nanmedian(z)) if np.isfinite(z).any() else np.nan
            # the molecule's own progress over the pause's frames, along the walk, over the walk's
            # speed (its fits' line): 1 it walked on, 0 it stood
            if "progress" in e:
                wr = np.flatnonzero((tid == rec["id"]) & (seg.state == 0))
                pts = [(kk, key[(main, kk)]) for kk in range(k0, k1 + 1) if (main, kk) in key]
                wts = [(int(kk), key[(main, int(kk))]) for kk in k[wr] if (main, int(kk)) in key]
                if len(pts) >= 2 and len(wts) >= 3:
                    wk = np.array([a for a, _ in wts], float)
                    wi = np.array([b for _, b in wts])
                    vx = np.polyfit(wk, ts["x"][wi], 1)[0]
                    vy = np.polyfit(wk, ts["y"][wi], 1)[0]
                    v = np.hypot(vx, vy)
                    pk = np.array([a for a, _ in pts], float)
                    pi = np.array([b for _, b in pts])
                    along = (ts["x"][pi] * vx + ts["y"][pi] * vy) / max(v, 1e-9)
                    e["true_progress"] = float(np.polyfit(pk, along, 1)[0] / max(v, 1e-9))
            if e["truth"] == "own paused":
                # the true pause (consecutive own frames stuck) holding the pause's middle
                c = (k0 + k1) // 2
                a = b = c
                while key.get((main, a - 1)) is not None and ts["state"][key[(main, a - 1)]] == 1:
                    a -= 1
                while key.get((main, b + 1)) is not None and ts["state"][key[(main, b + 1)]] == 1:
                    b += 1
                e["true_pause"] = int(b - a + 1)
                e["truncated"] = bool(b > k1 + 2) if side == "end" else bool(a < k0 - 2)
                e["detached_after"] = bool(key.get((main, b + 1)) is None) if side == "end" \
                    else None
            if e["truth"] == "unmatched":
                # where the molecule is: still there, beside the fits?
                e["unmatched_dist_nm"] = None
    return records


# ---------------------------------------------------------------- the null
def null_tracks(records, tid, sig, x, y, k, err, rng):
    """Straight walks on the walkers' own frames, at their speed, with their noise."""
    xs, ys, ks, es, ids = [], [], [], [], []
    for rec in records:
        rows = np.flatnonzero(tid == rec["id"])
        rows = rows[np.argsort(k[rows])]
        tt = k[rows].astype(float)
        e = err[rows]
        s = float(np.median(sig[rows]))
        noise = s * e / np.median(e)
        # its speed: the line through its walking fits
        v = rec.get("speed_nm_frame")
        if v is None:
            p = np.polyfit(tt, x[rows], 1)[0], np.polyfit(tt, y[rows], 1)[0]
            v = float(np.hypot(*p))
        ang = rng.uniform(0, 2 * np.pi)
        xs.append(v * tt * np.cos(ang) + rng.normal(0, 1, len(tt)) * noise)
        ys.append(v * tt * np.sin(ang) + rng.normal(0, 1, len(tt)) * noise)
        ks.append(k[rows])
        es.append(e)
        ids.append(np.full(len(rows), rec["id"]))
    return (np.concatenate(xs), np.concatenate(ys), np.concatenate(ks), np.concatenate(es),
            np.concatenate(ids))


# ---------------------------------------------------------------- the raw movie
#: own frames looked at beyond a track's end (before its start): past the linker's memory, up
#: to the running median's half window
RAW_FROM, RAW_TO = 4, 40


def own_photons(name):
    """Each half's own frames in photons, (frames, h, w) per half's parity, full chip width."""
    from smappy.io.tiff import open_stack
    if name == "real6":
        import real_dynamic as RD
        frames = np.concatenate([b for _, b in open_stack(compare.MOVIE).frames(chunk=100)])
        photons = (frames.astype(np.float32) - RD.OFFSET) * RD.CONVERSION
    else:
        from smappy.simulate.source import read_recipe
        cam = read_recipe(OUT / f"{name}.sim.yaml").camera
        frames = np.concatenate([b for _, b in open_stack(OUT / f"{name}.sim.yaml").frames(chunk=100)])
        photons = (frames.astype(np.float32) - cam.offset) * cam.conversion
    return photons


def amplitude(own, x_px, y_px, ks):
    """Mean spot amplitude (photons in 3x3 px less 9 annulus medians) at a place over own frames."""
    n, h, w = own.shape
    ks = [q for q in ks if 0 <= q < n]
    xi, yi = round(x_px), round(y_px)
    if not ks or not (6 <= xi < w - 6 and 6 <= yi < h - 6):
        return np.nan
    patch = own[ks, yi - 5:yi + 6, xi - 5:xi + 6]
    yy, xx = np.mgrid[-5:6, -5:6]
    rr = np.hypot(xx, yy)
    ring = patch[:, (rr >= 3.5) & (rr <= 5.5)]
    core = patch[:, 4:7, 4:7].reshape(len(ks), -1)
    return float(np.mean(core.sum(1) - 9 * np.median(ring, axis=1)))


def raw_ends(records, tid, x, y, k, own):
    """Per walker end: the spot's amplitude in the raw frames at the track's first (last) place
    before its start (after its end), against the same place after the track (before it): a
    molecule that stays where the track stopped leaves the spot there; over the walk's own
    amplitude."""
    out = []
    for r in records:
        rows = np.flatnonzero(tid == r["id"])
        rows = rows[np.argsort(k[rows])]
        k0, k1 = int(k[rows[0]]), int(k[rows[-1]])
        own_amp = np.nanmedian([amplitude(own, x[i] / S.PX, y[i] / S.PX, [int(k[i])]) for i in rows])
        for side in ("start", "end"):
            pts = rows[:3] if side == "start" else rows[-3:]
            px, py = np.median(x[pts]) / S.PX, np.median(y[pts]) / S.PX
            beyond = (range(k0 - RAW_TO, k0 - RAW_FROM + 1) if side == "start"
                      else range(k1 + RAW_FROM, k1 + RAW_TO + 1))
            other = (range(k1 + RAW_FROM, k1 + RAW_TO + 1) if side == "start"
                     else range(k0 - RAW_TO, k0 - RAW_FROM + 1))
            a, b = amplitude(own, px, py, beyond), amplitude(own, px, py, other)
            e = r["ends"].get(side)
            out.append({"side": side, "stop": e is not None, "truth": (e or {}).get("truth"),
                        "right": r.get("right"), "beyond": a, "other": b, "own": own_amp,
                        "truncated": (e or {}).get("truncated")})
    return out


def raw_summary(rows):
    out = {}
    for key, sel in (("stop", lambda q: q["stop"]), ("no stop", lambda q: not q["stop"])):
        q = [v for v in rows if sel(v) and np.isfinite(v["beyond"]) and np.isfinite(v["other"])
             and np.isfinite(v["own"]) and v["own"] > 0]
        if not q:
            continue
        d = np.array([(v["beyond"] - v["other"]) / v["own"] for v in q])
        out[key] = {"n": len(q), "excess_median": float(np.median(d)),
                    "excess_mean": float(np.mean(d)), "share_above_0.3": float(np.mean(d > 0.3)),
                    "own_median": float(np.median([v["own"] for v in q]))}
    return out


# ---------------------------------------------------------------- per half
def half_rows(g, ch, inside):
    own = g["camera_channel"] == ch
    parity = int(np.bincount((g["frame"][own] % 2).astype(int)).argmax())
    return np.flatnonzero(own & (g["frame"] % 2 == parity) & inside(g["x_nm"], g["y_nm"])), parity


def summary(records):
    out = _summary(records)
    if records and "right" in records[0]:
        out["right"] = _summary([r for r in records if r.get("right")])
        out["false"] = _summary([r for r in records if not r.get("right")])
    return out


def _summary(records):
    n = len(records)
    st = [r for r in records if "start" in r["ends"]]
    en = [r for r in records if "end" in r["ends"]]
    either = sum(("start" in r["ends"]) or ("end" in r["ends"]) for r in records)
    inner = sum(1 in r["kinds"][1:-1] for r in records if len(r["kinds"]) > 2)
    out = {"walkers": n, "start_stop": len(st), "end_stop": len(en), "either": either,
           "inner_pause": inner}
    es = [e for r in records for e in r["ends"].values()]
    if es:
        for key in ("n", "span", "fill", "progress", "evidence", "photons_ratio", "width_ratio",
                    "gap", "along_nm", "across_nm"):
            v = np.array([e.get(key, np.nan) for e in es], float)
            out[key + "_median"] = float(np.nanmedian(v)) if np.isfinite(v).any() else None
        ln = np.array([e.get("log_n", np.nan) for e in es])
        ev = np.array([e.get("evidence", np.nan) for e in es])
        ok = np.isfinite(ev)
        out["evidence_below_2pen"] = float(np.mean(ev[ok] < 2 * 2.0 * ln[ok])) if ok.any() else None
        # an end pause held to what an inner one needs: walk - pause - walk pays 4 units of
        # PENALTY log n over one walk, walk - pause at an end 1 (`segment_tracks`' penalties)
        out["evidence_above_inner"] = float(np.mean(ev[ok] >= 4 * 2.0 * ln[ok])) if ok.any() else None
        keep = {id(e) for e in es if np.isfinite(e.get("evidence", np.nan))
                and e["evidence"] >= 4 * 2.0 * e["log_n"]}
        out["either_if_inner_cost"] = sum(any(id(e) in keep or not np.isfinite(e.get("evidence", np.nan))
                                              for e in r["ends"].values()) for r in records)
        out["progress_above_half"] = float(np.nanmean(np.array([e.get("progress", np.nan)
                                                                for e in es]) > 0.5))
        tr = [e.get("truth") for e in es if e.get("truth")]
        if tr:
            out["truth"] = {c: tr.count(c) for c in sorted(set(tr))}
            own = [e for e in es if e.get("truth") == "own paused"]
            if own:
                out["own_true_pause_median"] = float(np.median([e["true_pause"] for e in own]))
                out["own_truncated"] = sum(e["truncated"] for e in own)
                out["own_detached_after"] = sum(bool(e.get("detached_after")) for e in own)
            zp = [e["z_pause"] for e in es if np.isfinite(e.get("z_pause", np.nan))]
            out["z_pause_median"] = float(np.median(zp)) if zp else None
            zw = [r["z_walk"] for r in records if np.isfinite(r.get("z_walk", np.nan))]
            out["z_walk_median"] = float(np.median(zw)) if zw else None
            for cat in sorted(set(tr)):
                sel = [e for e in es if e.get("truth") == cat]
                out["by_truth_" + cat] = {
                    key: float(np.nanmedian([e.get(key, np.nan) for e in sel]))
                    for key in ("span", "fill", "progress", "true_progress", "evidence",
                                "photons_ratio", "along_nm", "across_nm")}
                out["by_truth_" + cat]["n"] = len(sel)
                out["by_truth_" + cat]["absent_share"] = float(np.mean(
                    [e["mol_state_share"]["absent"] for e in sel]))
    return out


def run(name, null=False, seg_kw=None, raw=False):
    std = combine._table(str(OUT / f"{name}_dyn40_c1.2.locs.hdf5"))
    g = admit.admitted(std, std, None)
    res = {}
    if name == "real6":
        geo = {ch: (np.r_[cx, cy], r, None) for ch, (cx, cy, r) in compare.CIRCLES.items()}
        truth = h = None
    else:
        from smappy.io.tiff import open_stack
        recipe = OUT / f"{name}.sim.yaml"
        halves, h = S._half_geometry(recipe)
        truth = open_stack(recipe).truth()
        geo = {ch: (np.asarray(c, float), r, p) for ch, (p, c, r) in enumerate(halves)}
    photons = own_photons(name) if raw else None
    for ch, (centre, radius, parity) in geo.items():
        def inside(x, y, c=centre, r=radius):
            return np.hypot(x / S.PX - c[0], y / S.PX - c[1]) <= r
        rows, par = half_rows(g, ch, inside)
        x, y = g["x_nm"][rows].astype(float), g["y_nm"][rows].astype(float)
        k = (g["frame"][rows] // 2).astype(np.int64)
        err, ph, wd = g["xy_err_nm"][rows], g["photons"][rows], g["sigma_nm"][rows]
        tid, sig, walkers, seg = walker_segments(x, y, k, err, seg_kw=seg_kw)
        rec = end_pauses(tid, sig, walkers, seg, x, y, k, ph, wd)
        if truth is not None:
            cm = h @ np.r_[centre, 1.0] if ch == 1 else np.r_[centre, 1.0]

            def inside_main(xx, yy, c=cm, r=radius):
                return np.hypot(xx / S.PX - c[0] / c[2], yy / S.PX - c[1] / c[2]) <= r
            ts = S.truth_spots(truth, ch, parity if parity is not None else par, inside_main)
            rec = truth_of(rec, tid, seg, k, match(x, y, k, ch, ts, h), ts)
            res[f"{ch}_truth_ends"] = true_end_pauses(ts)
        res[ch] = summary(rec)
        if raw:
            ends = raw_ends(rec, tid, x, y, k, photons[par::2])
            res[f"{ch}_raw"] = raw_summary(ends)
            for side in ("start", "end"):
                res[f"{ch}_raw"][side] = raw_summary([v for v in ends if v["side"] == side])
            if truth is not None:
                res[f"{ch}_raw"]["right"] = raw_summary([v for v in ends if v["right"]])
                res[f"{ch}_raw"]["own paused"] = raw_summary([v for v in ends if v["truth"] == "own paused"])
            print(f"   raw: {json.dumps(res[f'{ch}_raw'], default=float)}", flush=True)
        res[f"{ch}_records"] = [{**r, "ends": {s: {q: v for q, v in e.items() if q != "rows"}
                                               for s, e in r["ends"].items()}} for r in rec]
        if null:
            xn, yn, kn, en, idn = null_tracks(rec, tid, sig, x, y, k, err,
                                              np.random.default_rng(ch))
            _, sign, _, segn = walker_segments(xn, yn, kn, en, tid=idn, seg_kw=seg_kw)
            recn = end_pauses(idn, sign, {int(v) for v in np.unique(idn)}, segn, xn, yn, kn,
                              np.ones(len(xn)), np.ones(len(xn)))
            res[f"{ch}_null"] = summary(recn)
        print(f"{name} {('GFP', 'far-red')[ch]}: {json.dumps(res[ch], default=float)}", flush=True)
        if null:
            print(f"   null: {json.dumps(res[f'{ch}_null'], default=float)}", flush=True)
    return res


def true_end_pauses(ts):
    """The simulator's biology: of the walking runs (MIN_RUN+, 400 nm), the share preceded
    (followed) directly by a pause of the same molecule, and those pauses' lengths."""
    runs = [w for w in S.walking_runs(ts) if w[2] - w[1] + 1 >= S.MIN_RUN
            and w[3] >= compare.MIN_DISPLACEMENT_NM]
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(zip(ts["mol"], ts["k"]))}
    before, after, lb, la = 0, 0, [], []
    for mol, k0, k1, _, _ in runs:
        i = key.get((mol, k0 - 1))
        if i is not None and ts["state"][i] == 1:
            before += 1
            a = k0 - 1
            while key.get((mol, a - 1)) is not None and ts["state"][key[(mol, a - 1)]] == 1:
                a -= 1
            lb.append(k0 - a)
        i = key.get((mol, k1 + 1))
        if i is not None and ts["state"][i] == 1:
            after += 1
            b = k1 + 1
            while key.get((mol, b + 1)) is not None and ts["state"][key[(mol, b + 1)]] == 1:
                b += 1
            la.append(b - k1)
    return {"runs": len(runs), "pause_before": before, "pause_after": after,
            "pause_before_median": float(np.median(lb)) if lb else None,
            "pause_after_median": float(np.median(la)) if la else None,
            "pause_after_over_40": int(sum(v > 40 for v in la))}


if __name__ == "__main__":
    name = sys.argv[1]
    res = run(name, null="--null" in sys.argv, raw="--raw" in sys.argv)
    tag = os.environ.get("END_TAG", "")
    with open(OUT / f"{name}_end_stops{tag}.json", "w") as fh:
        json.dump({str(a): b for a, b in res.items()}, fh, indent=1, default=float)
