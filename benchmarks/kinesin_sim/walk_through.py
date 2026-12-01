"""Are the stops at a walker track's start or end walk-throughs?  (Jonas, 2026-12-01.)

A walker passes a spot that stays (a stuck or slow molecule); the linker follows the walker
up to it and then stays on the spot while the walker walks on -- an end stop -- or picks the
walker up as it leaves the spot -- a start stop.  Two signs, on the kinesin workflow's own
fits of movie 6 (*Fit moving spots* as saved beside the movie, *Classify tracks* at its
defaults run here, its segments from `segment_tracks` exactly as the call cut them):

* **brightness**: the stop's localizations against the walk's beside it -- photons and PSF
  width, medians over each.  A different molecule at the stop need not be as bright.
* **the path beyond the stop**: localizations of the same colour (dynamic layer, any track
  but this one, or none) on the walk's line carried on past the stop at the walk's speed.
  The walk's line is the adjacent walk segment's (`segment_tracks`' velocity); the walker is
  at the stop's centre at ``t_a``, where that line passes closest to it.  For an end stop, own
  frames from ``t_a + 1`` to the stop's end + `AFTER`: is there a fit within `ACROSS_NM` of the
  line, at least `BEYOND_NM` past the stop's centre, and within `ALONG_NM` + 0.3 v |dt| of where
  the walk would be?  (A second control: the same line `SHIFT` own frames earlier and later --
  walkers share filaments, so the line carries more than a line across it.)  A start stop the same backwards in time, from the stop's start -
  `AFTER` to ``t_a - 1``, on the far side.  A stop's *continuation* is the share of searched
  frames with such a fit.  **Control**: the same search with the line turned by +-90 degrees
  (the same place, time and density; mean of the two).  **Baseline**: the same search beyond
  the ends of walker tracks without a stop there (where the track ends with walking): what
  any lost walker leaves.

    python benchmarks/kinesin_sim/walk_through.py [default|relaxed] [--figure N]

Writes ``walk_through_<variant>.json`` (per stop) and, with ``--figure``, kymographs of the N
stops with the most continuation to ``$KINESIN_SIM_OUT``.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

DATA = Path("/Users/ries/Library/Mobile Documents/com~apple~CloudDocs/Vienna/Data/smappy test/"
            "Nestor_KinesinTracking_DualColor/261126_NC_hU2OS_674_M5")
OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim"))
AFTER = 10            # own frames searched beyond the stop
ACROSS_NM = 150.0
ALONG_NM = 200.0
BEYOND_NM = 150.0
MIN_SPEED_NM_S = 100.0
SHIFT = 40            # own frames: the time-shifted control


def classified(variant):
    """The workflow's table with *Classify tracks* run on it, and its segmentation."""
    from smappy import track_classes as TC
    from smappy.io.formats import load
    from smappy.plugins import Context
    from smappy.plugins import classify_tracks as CT
    from smappy.track_fit import RECORD
    from smappy.tracking.processive import segment_tracks
    name = "" if variant == "default" else "_" + variant
    t = load(str(DATA / f"hU2OS_674_Alternate_640i10_488i3_6_kinesinworkflow{name}_locs.hdf5"))
    t = t[0] if isinstance(t, tuple) else t
    s = CT.ClassifyTracks.Settings()
    res = CT.ClassifyTracks().run(Context(locs=t), s)
    locs = res.locs if res.locs is not None else t
    # the segmentation exactly as `track_classes.classify` makes it
    colour = CT.colours_of(locs)
    frame = np.asarray(locs["frame"], np.int64)
    record = (locs.metadata or {}).get(RECORD)
    first, step, _ = CT.own_frames_of(locs, colour, record, s.timing.excitation)
    own = TC.own_index(frame, colour, first, step)
    frame_s = record.get("frame_time_s") or 0.05
    own_s = frame_s * next(iter(step.values()))
    exposure_s = s.timing.exposure_ms / 1000.0 if s.timing.exposure_ms > 0 else frame_s
    static = np.asarray(locs["layer"], np.int64) == 1
    tid = np.asarray(locs["track_id"], np.int64)
    x, y = np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)
    floor = np.clip(np.nan_to_num(np.asarray(locs["xy_err_nm"], float), nan=30.0), 5.0, None)
    moving = np.where(static, -1, tid)
    sig = TC.track_sigma(moving, own, x, y, floor)
    copts, _ = CT.options_of(s)
    seg = segment_tracks(moving, own * own_s, x, y, sig, exposure=exposure_s,
                         min_score=copts.min_score)
    return locs, seg, own, own_s, colour, sig


def continuation(P, u, v, t_a, frames, cand_k, cand_xy, sign):
    """Share of ``frames`` with a candidate on the line from P along ``u`` (unit) at ``v`` nm
    per own frame, beyond P on the side ``sign`` (+1 after t_a, -1 before), and the rows."""
    if not len(frames):
        return np.nan, []
    hits, rows = 0, []
    for k in frames:
        m = np.flatnonzero(cand_k == k)
        if not len(m):
            continue
        d = cand_xy[m] - P
        along = d @ u
        across = np.abs(d @ np.array([-u[1], u[0]]))
        dt = abs(k - t_a)
        expect = v * (k - t_a)          # signed: behind P before t_a, ahead after
        ok = (across <= ACROSS_NM) & (sign * along >= BEYOND_NM) \
            & (np.abs(along - expect) <= ALONG_NM + 0.3 * v * dt)
        if ok.any():
            hits += 1
            rows.append(int(m[ok][0]))
    return hits / len(frames), rows


def analyse(variant):
    from smappy import track_classes as TC
    from smappy.tracking.processive import PAUSE, WALK
    locs, seg, own, own_s, colour, sig = classified(variant)
    cls = np.asarray(locs["track_class"], np.int64)
    tid = np.asarray(locs["track_id"], np.int64)
    layer = np.asarray(locs["layer"], np.int64)
    x, y = np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)
    photons = np.asarray(locs["photons"], float)
    psf = np.asarray(locs["sigma_nm"], float)
    sg = seg.segments
    out = []
    walkers = np.unique(tid[(cls == TC.WALKER) & (tid >= 0)])
    for w in walkers:
        mine = np.flatnonzero(sg["track"] == w)
        if not len(mine):
            continue
        rows_w = np.flatnonzero(tid == w)
        c = int(colour[rows_w[0]])
        cand = np.flatnonzero((colour == c) & (layer == 0) & (tid != w))
        cand_k, cand_xy = own[cand], np.c_[x[cand], y[cand]]
        for end, si, wi in (("start", mine[0], mine[1] if len(mine) > 1 else None),
                            ("end", mine[-1], mine[-2] if len(mine) > 1 else None)):
            kind = int(sg["kind"][si])
            stop = kind == PAUSE
            if stop:
                if wi is None or int(sg["kind"][wi]) != WALK:
                    continue
                walk = wi
            elif kind == WALK:
                walk = si
            else:
                continue
            vx, vy = sg["vx"][walk] * own_s, sg["vy"][walk] * own_s     # nm per own frame
            v = float(np.hypot(vx, vy))
            if v * 1 / own_s < MIN_SPEED_NM_S:
                continue
            u = np.array([vx, vy]) / v
            seg_rows = rows_w[seg.segment[rows_w] == si]
            walk_rows = rows_w[seg.segment[rows_w] == walk]
            if not len(walk_rows):
                continue
            k0, k1 = int(own[rows_w].min()), int(own[rows_w].max())
            if stop:
                P = np.array([x[seg_rows].mean(), y[seg_rows].mean()])
                s0, s1 = int(own[seg_rows].min()), int(own[seg_rows].max())
            else:   # the track's last (first) fit, on its walk
                edge = rows_w[np.argmax(own[rows_w])] if end == "end" else rows_w[np.argmin(own[rows_w])]
                P = np.array([x[edge], y[edge]])
                s0 = s1 = int(own[edge])
            # when the walk's line passes P
            wk = own[walk_rows].astype(float)
            wx0 = np.array([x[walk_rows].mean(), y[walk_rows].mean()])
            t_a = wk.mean() + float((P - wx0) @ u) / v
            if end == "end":
                frames = np.arange(int(np.floor(t_a)) + 1, s1 + AFTER + 1)
                sign = 1
            else:
                frames = np.arange(s0 - AFTER, int(np.ceil(t_a)))
                sign = -1
            frames = frames[(frames >= 0)]
            share, hit_rows = continuation(P, u, v, t_a, frames, cand_k, cand_xy, sign)
            ctrl = []
            for rot in (np.array([[0, -1], [1, 0]]), np.array([[0, 1], [-1, 0]])):
                ctrl.append(continuation(P, rot @ u, v, t_a, frames, cand_k, cand_xy, sign)[0])
            # the same line at another time: what the filament itself carries
            n_own = int(own[colour == c].max()) + 1
            shifted = [continuation(P, u, v, t_a + dk, frames + dk, cand_k, cand_xy, sign)[0]
                       for dk in (-SHIFT, SHIFT)
                       if len(frames) and frames.min() + dk >= 0 and frames.max() + dk < n_own]
            hit_tracks = [int(tid[cand[r]]) for r in hit_rows]
            hit_walker = [int(cls[cand[r]] == TC.WALKER) for r in hit_rows]
            rec = {"track": int(w), "colour": c, "end": end, "stop": stop,
                   "n_stop": len(seg_rows) if stop else 0, "n_walk": len(walk_rows),
                   "speed_nm_s": v / own_s, "frames": len(frames),
                   "continuation": share, "control": float(np.nanmean(ctrl)),
                   "control_time": float(np.nanmean(shifted)) if shifted else np.nan,
                   "hits": len(hit_rows), "hits_in_other_walker": int(sum(hit_walker)),
                   "hits_unlinked": int(sum(t < 0 for t in hit_tracks)),
                   "hit_rows": [int(cand[r]) for r in hit_rows],
                   "track_k": [k0, k1], "P": P.tolist(), "u": u.tolist(), "t_a": float(t_a),
                   "sigma_track_nm": float(np.median(sig[rows_w]))}
            if stop:
                rec["photons_ratio"] = float(np.median(photons[seg_rows]) / np.median(photons[walk_rows]))
                rec["psf_ratio"] = float(np.median(psf[seg_rows]) / np.median(psf[walk_rows]))
                rec["walk_photons"] = float(np.median(photons[walk_rows]))
            out.append(rec)
    return locs, out


def positive_control(variant, min_walk_rows=16):
    """The test's sensitivity: walker tracks cut in the middle of a walk of `min_walk_rows` or
    more fits, the search run beyond the cut with the walker's own later fits among the
    candidates -- what a walk-through would give, with this movie's detection and density."""
    from smappy import track_classes as TC
    from smappy.tracking.processive import WALK
    locs, seg, own, own_s, colour, _ = classified(variant)
    cls = np.asarray(locs["track_class"], np.int64)
    tid = np.asarray(locs["track_id"], np.int64)
    layer = np.asarray(locs["layer"], np.int64)
    x, y = np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)
    sg = seg.segments
    out = []
    for si in np.flatnonzero((sg["kind"] == WALK) & (sg["n"] >= min_walk_rows)):
        w = int(sg["track"][si])
        rows_w = np.flatnonzero(tid == w)
        if not len(rows_w) or cls[rows_w[0]] != TC.WALKER:
            continue
        walk_rows = rows_w[seg.segment[rows_w] == si]
        walk_rows = walk_rows[np.argsort(own[walk_rows])]
        half = walk_rows[: len(walk_rows) // 2]
        vx, vy = sg["vx"][si] * own_s, sg["vy"][si] * own_s
        v = float(np.hypot(vx, vy))
        if v / own_s < MIN_SPEED_NM_S:
            continue
        u = np.array([vx, vy]) / v
        c = int(colour[rows_w[0]])
        kept = set(rows_w[own[rows_w] <= own[half[-1]]].tolist())
        cand = np.array([r for r in np.flatnonzero((colour == c) & (layer == 0)) if r not in kept])
        cand_k, cand_xy = own[cand], np.c_[x[cand], y[cand]]
        P = np.array([x[half[-1]], y[half[-1]]])
        t_a = float(own[half[-1]])
        frames = np.arange(int(t_a) + 1, int(t_a) + AFTER + 1)
        share, _ = continuation(P, u, v, t_a, frames, cand_k, cand_xy, 1)
        out.append({"colour": c, "end": "end", "continuation": share})
        # reversed in time: the second half kept, the search back into the first
        second = walk_rows[len(walk_rows) // 2:]
        kept = set(rows_w[own[rows_w] >= own[second[0]]].tolist())
        cand = np.array([r for r in np.flatnonzero((colour == c) & (layer == 0)) if r not in kept])
        cand_k, cand_xy = own[cand], np.c_[x[cand], y[cand]]
        P = np.array([x[second[0]], y[second[0]]])
        t_a = float(own[second[0]])
        frames = np.arange(max(int(t_a) - AFTER, 0), int(t_a))
        share, _ = continuation(P, u, v, t_a, frames, cand_k, cand_xy, -1)
        out.append({"colour": c, "end": "start", "continuation": share})
    return out


def summary(recs):
    lines = []
    for c, name in ((0, "GFP"), (1, "far-red")):
        for end in ("start", "end"):
            s = [r for r in recs if r["colour"] == c and r["end"] == end and r["stop"]]
            b = [r for r in recs if r["colour"] == c and r["end"] == end and not r["stop"]]
            if not s:
                continue

            def m(rr, k):
                v = np.array([r[k] for r in rr], float)
                return np.nanmean(v) if len(v) else np.nan

            def frac(rr, thr=0.3):
                v = np.array([r["continuation"] for r in rr], float)
                return np.nanmean(v >= thr) if len(v) else np.nan
            ph = np.array([r["photons_ratio"] for r in s])
            ps = np.array([r["psf_ratio"] for r in s])
            lines.append(
                f"  {name:7s} {end:5s}: {len(s):3d} stops  continuation {m(s, 'continuation'):.2f} "
                f"(control {m(s, 'control'):.2f}; >= 0.3: {frac(s):.2f})  |  {len(b):3d} walking ends "
                f"{m(b, 'continuation'):.2f} (control {m(b, 'control'):.2f}; >= 0.3: {frac(b):.2f})  |  "
                f"stop/walk photons {np.median(ph):.2f} [{np.percentile(ph, 25):.2f}-{np.percentile(ph, 75):.2f}],"
                f" > 1.5: {np.mean(ph > 1.5):.2f}; PSF {np.median(ps):.2f}")
    return "\n".join(lines)


def figure(locs, recs, n, path):
    """Kymographs of the n stops with the most continuation: the raw movie read along the
    walk's line (`kymograph.sample` on the stop colour's own frames), the track's fits and the
    hits drawn on it."""
    import matplotlib
    matplotlib.use("Agg")
    import compare
    import matplotlib.pyplot as plt

    from smappy.io.tiff import open_stack
    from smappy.plugins.raw_offset import chip_map, overlay_record, roi_corner
    from smappy.plugins.track_view import TrackView
    top = sorted([r for r in recs if r["stop"]], key=lambda r: -r["continuation"])[:n]
    if not top:
        return
    source = open_stack(compare.MOVIE)
    frames = np.concatenate([b for _, b in source.frames(chunk=100)]).astype(np.float32)
    w = frames.shape[2] // 2
    left = frames[:, :, :w].mean(axis=(1, 2))
    gfp = int(left[1::2].mean() > left[0::2].mean())
    px = float(np.mean((locs.metadata or {}).get("pixelsize_nm") or 105.6))
    sizes = np.array([px, px])
    regions = (locs.metadata.get("channels") or {}).get("regions")
    rects = ([tuple(float(v) for v in (r[0], r[1], r[0] + r[2], r[1] + r[3])) for r in regions[:2]]
             if regions else [(0.0, 0.0, float(frames.shape[2]), float(frames.shape[1]))])
    corner = np.asarray(roi_corner(source, rects), np.float64)
    cmap = chip_map(locs, TrackView.Settings(), sizes) if overlay_record(locs) is not None else None
    fig, axes = plt.subplots(1, len(top), figsize=(2.4 * len(top), 6), squeeze=False)
    x = np.asarray(locs["x_nm"], float)
    y = np.asarray(locs["y_nm"], float)
    tid = np.asarray(locs["track_id"], np.int64)
    for ax, r in zip(axes[0], top):
        P, u = np.array(r["P"]), np.array(r["u"])
        s = np.arange(-2000.0, 2000.0, px / 2)
        line = P[None, :] + s[:, None] * u[None, :]
        chip = line / sizes
        if r["colour"] == 1 and cmap is not None:
            chip = cmap.to_secondary(chip)
        lx, ly = (chip - corner).T * px
        parity = gfp if r["colour"] == 0 else 1 - gfp
        own = frames[parity::2]
        k0, k1 = r["track_k"]
        ks = np.arange(max(k0 - 15, 0), min(k1 + 16, len(own)))
        from scipy.ndimage import map_coordinates
        img = np.array([map_coordinates(own[k], [ly / px, lx / px], order=1) for k in ks])
        ax.imshow(img, aspect="auto", cmap="gray", extent=(s[0], s[-1], ks[-1], ks[0]))
        rows = np.flatnonzero(tid == r["track"])
        kk = (np.asarray(locs["frame"], np.int64)[rows] - parity) // 2
        ax.plot((np.c_[x[rows], y[rows]] - P) @ u, kk, ".", color="#1f77b4", ms=4)
        hr = np.array(r["hit_rows"], int)
        if len(hr):
            hk = (np.asarray(locs["frame"], np.int64)[hr] - parity) // 2
            ax.plot((np.c_[x[hr], y[hr]] - P) @ u, hk, "x", color="#e0453a", ms=6)
        ax.set_title(f"{('GFP', 'far-red')[r['colour']]} {r['end']} stop\ntrack {r['track']}, "
                     f"cont. {r['continuation']:.2f}\nphotons x{r['photons_ratio']:.2f}", fontsize=8)
        ax.set_xlabel("along the walk (nm)", fontsize=8)
    axes[0][0].set_ylabel("own frame", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    variant = sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("--") else "default"
    locs, recs = analyse(variant)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"walk_through_{variant}.json", "w") as fh:
        json.dump(recs, fh, indent=1, default=float)
    print(f"#### movie 6, kinesin workflow ({variant}): walker tracks' start / end -- stops against "
          f"walking ends; continuation = share of searched own frames with a fit on the walk's "
          f"line beyond (control: the line turned 90 deg)")
    print(summary(recs))
    pos = positive_control(variant)
    for c, name in ((0, "GFP"), (1, "far-red")):
        for end in ("start", "end"):
            v = np.array([r["continuation"] for r in pos if r["colour"] == c and r["end"] == end])
            if len(v):
                print(f"  positive control, {name} {end}: {len(v)} walks cut in the middle, "
                      f"continuation {v.mean():.2f}, >= 0.3 in {np.mean(v >= 0.3):.2f}")
    if "--figure" in sys.argv:
        n = int(sys.argv[sys.argv.index("--figure") + 1])
        figure(locs, recs, n, OUT / f"walk_through_{variant}.png")
