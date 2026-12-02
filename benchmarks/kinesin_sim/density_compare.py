"""netfit against today's kinesin workflow (*Fit moving spots*) on the kinesin preset at rising density
(docs/decode/tracks-plan.md, "Against Fit moving spots").

    python benchmarks/kinesin_sim/density_compare.py simulate NAME FACTOR [SEED]   the preset, densities x FACTOR
    python benchmarks/kinesin_sim/density_compare.py baseline NAME                 Fit moving spots, scored
    python benchmarks/kinesin_sim/density_compare.py netfit NAME MODEL0 MODEL1     netfit per half, scored
    python benchmarks/kinesin_sim/density_compare.py real MOVIE [MODEL0 MODEL1]    movie 6 counted, netfit or FMS

FACTOR scales the walkers', the stuck and the diffusing molecules' densities (components 0 - 2); the haze and the
aggregates stay.  Everything goes to ``$KINESIN_SIM_OUT/density`` as ``NAME.*``.

**Scored with `score_baseline.score`**, per half in its own frames inside its lit disc, two ways:

* *own tracks* -- the method's localizations and its own track ids, every localization counted (no extra filter):
  the workflow end to end (Fit moving spots' admission, motion filter and linker; netfit's localizations linked
  by its predicted offsets);
* *shared linking* -- the localizations through the scorer's filter and `compare.walkers`' linker and walking
  test, the same for both: the localizer alone.

netfit reads each half in its own frames, in photons (the movie's camera: 0.24 e-/ADU, offset 100), with the
model trained for that half (`benchmarks/decode/tracks/kinesin/make_kin.py`), and writes the fits where the chip
has them, as the fitters do -- the second half not mirrored back (a Gaussian is symmetric) and not overlaid.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare  # noqa: E402
import run_sim  # noqa: E402
import score_baseline as SB  # noqa: E402

OUT = Path(os.environ.get("KINESIN_SIM_OUT", Path(tempfile.gettempdir()) / "kinesin_sim")) / "density"
#: the real movie counted by `real_own` and `real_fms_own` (1 - 7; movie 6 by default, its files untagged)
REAL = os.environ.get("KINESIN_REAL", "6")
RO = "" if REAL == "6" else f".m{REAL}"
#: what netfit's localizations must pass for the shared linking: its own sigma, the scorer's width cap
NETFIT_FILTER = {"xy_err_nm": 40.0, "logl_rel": -1e9, "sigma_nm": 250.0}
NO_FILTER = {"xy_err_nm": 1e9, "logl_rel": -1e9, "sigma_nm": 1e9}


def recipe_of(name):
    return OUT / f"{name}.sim.yaml"


def simulate(name, factor, seed=1, walkers=None):
    from smappy.plugins import Context
    from smappy.plugins.simulate import Simulate, preset_values
    values = preset_values("Kinesin tracking (two colours)")
    changes = {f"components.{i}.structure.density_um2":
               str(values["components"][i]["structure.density_um2"] * float(factor)) for i in (0, 1, 2)}
    if walkers is not None:           # the walkers' density on its own (0: a movie of stuck and diffusing molecules)
        changes["components.0.structure.density_um2"] = str(float(walkers))
    s = run_sim.settings_with(changes)
    s.seed = int(seed)
    OUT.mkdir(parents=True, exist_ok=True)
    s.camera.path = str(recipe_of(name))
    t = time.time()
    Simulate().run(Context(), s)
    print(f"{name}: x{factor} simulated in {time.time() - t:.0f} s")


def _score_both(name, locs, track_ids, filt_shared, tag):
    r = recipe_of(name)
    own = SB.score(r, locs, track_ids=track_ids, filt=NO_FILTER) if track_ids is not None else None
    shared = SB.score(r, locs, filt=filt_shared)
    out = {"own_tracks": own, "shared_linking": shared}
    with open(OUT / f"{name}.{tag}.score.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for how, s in out.items():
        if s is not None:
            print(f"--- {name} {tag}, {how}"); print(SB.report(s))
    return out


def baseline(name):
    from smappy.io.formats import save
    from smappy.plugins import Context
    from smappy.plugins.fit_tracks import FitTracks
    s = FitTracks.Settings()
    s.source.path = str(recipe_of(name))
    s.channels.split = "two channels"
    s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
    s.excitation.mode = "auto"
    s.beads.source = "none"
    s.output.save = False
    t = time.time()
    locs = FitTracks().run(Context(), s).locs
    save(locs, str(OUT / f"{name}.fms.hdf5"))
    print(f"{name}: Fit moving spots in {time.time() - t:.0f} s, {len(locs)} localizations")
    tid = np.asarray(locs["track_id"]) if "track_id" in locs.columns else None
    return _score_both(name, locs, tid, compare.FILTER, "fms")


def netfit(name, model0, model1, device="cuda"):
    """Each half through its model in its own frames; offsets link (gated by their sigmas) when the model has them."""
    from smappy.io.formats import save
    t = time.time()
    locs = netfit_locs(recipe_of(name), model0, model1, device)
    tag = "netfit_" + Path(model0).parent.name
    save(locs, str(OUT / f"{name}.{tag}.hdf5"))
    print(f"{name}: netfit in {time.time() - t:.0f} s, {len(locs)} localizations")
    has_tracks = (np.asarray(locs["track_id"]) >= 0).any()
    return _score_both(name, locs, np.asarray(locs["track_id"]) if has_tracks else None, NETFIT_FILTER, tag)


def classified(name, tag):
    """The whole workflow through *Classify tracks* (version 3, `score_baseline.classified_walkers`): each method's
    own tracks -- Fit moving spots' linker, netfit KD's offsets, netfit KB linked by *Link tracks*' linker with Fit
    moving spots' settings (300 nm, memory 3, minimum 5) -- every localization of a track counted, the class
    walker scored against the truth.  -> NAME.TAG.classify.json"""
    from smappy.io.formats import load
    SB.WALK_TEST = "classify"
    locs = load(str(OUT / f"{name}.{tag}.hdf5"))
    locs = locs[0] if isinstance(locs, tuple) else locs
    tid = np.asarray(locs["track_id"]) if "track_id" in locs.columns else np.full(len(locs), -1)
    if not (tid >= 0).any():
        tid = linked_ids(locs, NETFIT_FILTER)
    out = SB.score(recipe_of(name), locs, track_ids=tid, filt=NO_FILTER)
    with open(OUT / f"{name}.{tag}.classify.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(f"--- {name} {tag}, classified"); print(SB.report(out))
    return out


def linked_ids(locs, filt, algorithm="simple"):
    """*Link tracks*' linker (300 nm, memory 3, minimum 5; ``algorithm`` simple or global) per half and laser parity
    on the rows passing ``filt``; -1 elsewhere."""
    from smappy.tracking.link import link_tracks
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "frame", "xy_err_nm", "sigma_nm", "camera_channel")}
    ok = (g["xy_err_nm"] <= filt["xy_err_nm"]) & (g["sigma_nm"] <= filt["sigma_nm"])
    tid = np.full(len(g["x_nm"]), -1)
    nxt = 0
    for ch in (0, 1):
        for parity in (0, 1):
            rows = np.flatnonzero(ok & (g["camera_channel"] == ch) & (g["frame"] % 2 == parity))
            if len(rows) < 2:
                continue
            t, _ = link_tracks(g["x_nm"][rows], g["y_nm"][rows], g["frame"][rows] // 2, max_jump_nm=300.0, memory=3,
                               min_length=5, algorithm=algorithm)
            t = np.asarray(t)
            tid[rows] = np.where(t >= 0, t + nxt, -1)
            nxt = int(tid.max()) + 1
    return tid


def shuffled_movie(movie, seed=0):
    """Movie 6 with each laser's frames (even, odd) in a random order among themselves, as a plain TIFF beside the
    others: the control for a method that links in time.  The camera's metadata are not carried over -- give the
    fitter the Fusion BT's values (`fms_camera`) and add the ROI's corner back (`compare.ROI`)."""
    import tifffile
    out = OUT / f"movie{REAL}_shuffled_s{seed}.tif"
    if out.exists():
        return out
    with tifffile.TiffFile(str(movie)) as tf:
        frames = np.stack([pg.asarray() for pg in tf.pages])
    idx = np.arange(len(frames))
    rng = np.random.default_rng(seed)
    for parity in (0, 1):
        sel = idx[parity::2]
        idx[parity::2] = rng.permutation(sel)
    tifffile.imwrite(str(out), frames[idx])
    return out


def fms_camera(s):
    """The Fusion BT's values as the camera database gives them for movie 6."""
    s.camera.conversion, s.camera.offset, s.camera.em_on = 0.24, 100.0, False
    s.camera.pixelsize_um, s.camera.read_noise_e, s.camera.frame_time_ms = 0.1056, 5.6, 50.0
    return s


def real_fms_own(movie, seed=0):
    """Fit moving spots' own tracks on movie 6 and on its shuffled control, counted as `real_own` counts netfit's
    (`own_counts`, the walking test or *Classify tracks* by ``KINESIN_WALK_TEST``)."""
    from smappy.io.formats import load, save
    from smappy.plugins import Context
    from smappy.plugins.fit_tracks import FitTracks
    out = {}
    for label, path in (("movie", Path(movie)), ("shuffled", shuffled_movie(movie, seed))):
        cache = OUT / f"real_own{RO}.{label}.fms.hdf5"
        if cache.exists():
            locs = load(str(cache)); locs = locs[0] if isinstance(locs, tuple) else locs
        else:
            s = FitTracks.Settings()
            s.source.path = str(path)
            s.channels.split = "two channels"
            s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
            s.excitation.mode = "auto"
            s.beads.source = "none"
            s.output.save = False
            if label == "shuffled":
                fms_camera(s)
            locs = FitTracks().run(Context(), s).locs
            if label == "shuffled":                       # a plain TIFF has no ROI: put the chip's corner back
                locs.columns["x_nm"] = np.asarray(locs["x_nm"]) + compare.ROI[0] * compare.PX
                locs.columns["y_nm"] = np.asarray(locs["y_nm"]) + compare.ROI[1] * compare.PX
            save(locs, str(cache))
        out[label] = own_counts(locs)
    with open(OUT / f"real_own{RO}.fms.{SB.WALK_TEST}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for ch in (0, 1):
        print(f"real, Fit moving spots' own tracks ({SB.WALK_TEST}), half {ch}: {out['movie'][ch]['walkers_per_100um2']:.1f}"
              f" walkers per 100 um2, shuffled {out['shuffled'][ch]['walkers_per_100um2']:.1f}")
    return out


def real(movie, model0=None, model1=None, device="cuda"):
    """Movie 6 counted as RESULTS.md counts it (`compare.real_stats`: walkers per 100 um^2 in the lit discs, and
    the same with the frames shuffled): netfit's localizations with its filter, or Fit moving spots' without
    models."""
    from smappy.io.formats import save
    if model0 is None:
        from smappy.plugins import Context
        from smappy.plugins.fit_tracks import FitTracks
        s = FitTracks.Settings()
        s.source.path = str(movie)
        s.channels.split = "two channels"
        s.channels.layout, s.channels.main_channel = "right-left mirrored", "left"
        s.excitation.mode = "auto"
        s.beads.source = "none"
        s.output.save = False
        locs, tag, filt = FitTracks().run(Context(), s).locs, "fms", compare.FILTER
    else:
        locs = netfit_locs(movie, model0, model1, device, origin=compare.ROI)
        tag, filt = "netfit_" + Path(model0).parent.name, NETFIT_FILTER
    save(locs, str(OUT / f"real.{tag}.hdf5"))
    old, new = dict(compare.FILTER), dict(filt)          # filt may be compare.FILTER itself
    compare.FILTER.clear(); compare.FILTER.update(new)
    try:
        stats = compare.real_stats(locs)
    finally:
        compare.FILTER.clear(); compare.FILTER.update(old)
    with open(OUT / f"real.{tag}.json", "w") as fh:
        json.dump(stats, fh, indent=1, default=float)
    for ch, st in stats.items():
        print(f"real {tag} half {ch}: walkers {st['walkers_per_100um2']:.1f} per 100 um2, shuffled "
              f"{st['walkers_shuffled_per_100um2']:.1f}; {st['locs_per_frame_um2']:.3f} locs/frame/um2")
    return stats


def real_own(movie, model0, model1, device="cuda", seed=0):
    """Movie 6 counted with netfit's own offset-linked tracks: walkers per 100 um^2 in each lit disc, by
    `score_baseline.walking_of` on the track ids, every localization counted; the control the same with each
    half's own frames shuffled before the network reads them, so its offsets can link only by chance."""
    from smappy.io.formats import save
    out = {}
    for label, shuffle in (("movie", None), ("shuffled", seed)):
        locs = netfit_locs(movie, model0, model1, device, origin=compare.ROI, shuffle=shuffle)
        save(locs, str(OUT / f"real_own{RO}.{label}.{Path(model0).parent.name}.hdf5"))
        out[label] = own_counts(locs)
    with open(OUT / f"real_own{RO}.{Path(model0).parent.name}.json", "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for ch in (0, 1):
        print(f"real, netfit's own tracks, half {ch}: {out['movie'][ch]['walkers_per_100um2']:.1f} walkers per 100 um2,"
              f" shuffled {out['shuffled'][ch]['walkers_per_100um2']:.1f}")
    return out


def own_counts(locs):
    """`compare.real_stats`' walkers per 100 um^2 per lit disc, own frames, but on the table's track ids."""
    f, c = np.asarray(locs["frame"]), np.asarray(locs["camera_channel"])
    x, y, tid = np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"]), np.asarray(locs["track_id"])
    left_even = np.sum((c == 0) & (f % 2 == 0)) >= np.sum((c == 0) & (f % 2 == 1))
    out = {}
    for ch, (cx, cy, r) in compare.CIRCLES.items():
        parity = (0 if left_even else 1) if ch == 0 else (1 if left_even else 0)
        inside = np.hypot(x / compare.PX - compare.ROI[0] - cx, y / compare.PX - compare.ROI[1] - cy) <= r
        sel = (c == ch) & (f % 2 == parity) & inside
        if SB.WALK_TEST == "classify":
            runs, walk = SB.classified_walkers(tid[sel], x[sel], y[sel], f[sel] // 2, np.asarray(locs["xy_err_nm"])[sel])
        else:
            runs, walk = SB.walking_of(tid[sel], x[sel], y[sel], f[sel] // 2)
        area = np.pi * (r * compare.PX / 1000) ** 2
        out[ch] = {"walkers_per_100um2": 100 * len(walk) / area, "walkers": len(walk),
                   "tracks": int((np.asarray(runs.n) >= SB.MIN_RUN).sum()), "localizations": int(sel.sum())}
        if SB.CLASS_OF is not None:
            # each class's share of the localizations and its tracks (>= MIN_RUN) per 100 um^2
            cl = SB.CLASS_OF(tid[sel], x[sel], y[sel], f[sel] // 2, np.asarray(locs["xy_err_nm"])[sel])
            called = np.array([cl.get(int(t), "unlinked") if t >= 0 else "unlinked" for t in tid[sel]])
            names, counts = np.unique(called, return_counts=True)
            out[ch]["class_share"] = {str(n): float(c / max(len(called), 1)) for n, c in zip(names, counts)}
            long_ids = {int(i) for i, n in zip(runs.ids, runs.n) if n >= SB.MIN_RUN and i >= 0}
            per = {}
            for i in long_ids:
                per[cl.get(i, "unlinked")] = per.get(cl.get(i, "unlinked"), 0) + 1
            out[ch]["class_tracks_per_100um2"] = {n: 100 * c / area for n, c in per.items()}
    return out


def netfit_locs(path, model0, model1, device="cuda", origin=(0, 0), shuffle=None):
    """Both halves' localizations, chip coordinates (``origin``: the camera ROI's corner, pixels).  ``shuffle``
    (a seed): each half's own frames read in a random order, labelled as if in order -- the control."""
    from smappy.io.tiff import open_stack
    from smappy.dynamic_layer import brightness, own_frames
    from smappy.locs import Localizations
    from smappy.netfit.predict import Predictor
    src = open_stack(str(path))
    movie = np.concatenate([b for _, b in src.frames(chunk=100)]).astype(np.float32)
    photons = (movie - 100.0) * 0.24
    W = photons.shape[2] // 2
    halves = [photons[:, :, :W], photons[:, :, W:]]
    own, _ = own_frames(brightness(halves))
    cols = {k: [] for k in ("x_nm", "y_nm", "frame", "xy_err_nm", "logl_rel", "sigma_nm", "camera_channel",
                            "photons", "background", "prob", "track_id", "own_index", "off_dx_px", "off_dy_px",
                            "off_sx_px", "off_sy_px", "p_still", "p_walk", "p_diff")}
    next_id = 0
    for ch, model in enumerate((model0, model1)):
        p = Predictor(model, device)
        frames = np.asarray(own[ch])
        order = (np.random.default_rng(shuffle + ch).permutation(len(frames)) if shuffle is not None
                 else np.arange(len(frames)))
        out = p(halves[ch][frames[order]])
        k = p.window
        f_own = np.asarray(out["frame"], int) + k                 # index into this half's own frames
        x_px, y_px = np.asarray(out["x_pix"], float), np.asarray(out["y_pix"], float)
        z = np.asarray(out["z_nm"], float)
        from smappy.calibrate.gaussian_psf import record_of_file
        from smappy.netfit.train import settings_from_dict
        ts = settings_from_dict(p.metadata["settings"])
        rec = record_of_file(ts.calibration)
        sigma = z + (rec["sigma_ref_nm"] if rec else 0.0)
        err = np.hypot(np.asarray(out["x_err_pix"]), np.asarray(out["y_err_pix"])) / np.sqrt(2) * compare.PX
        if p.model.layout.track_off:
            off, sig, state = _cues(p, halves[ch][frames[order]], out)
            xy = np.c_[np.asarray(out["x_pix"]), np.asarray(out["y_pix"])]
            tid = link_offsets(np.asarray(out["frame"], int), xy, off, sig)
        else:
            tid, off, sig = None, np.full((len(x_px), 2), np.nan), np.full((len(x_px), 2), np.nan)
            state = np.full((len(x_px), 3), np.nan)
        if state.shape[1] < 3:
            state = np.full((len(x_px), 3), np.nan)
        cols["own_index"].append(np.asarray(out["frame"], int))
        cols["off_dx_px"].append(off[:, 0]); cols["off_dy_px"].append(off[:, 1])
        cols["off_sx_px"].append(sig[:, 0]); cols["off_sy_px"].append(sig[:, 1])
        cols["p_still"].append(state[:, 0]); cols["p_walk"].append(state[:, 1]); cols["p_diff"].append(state[:, 2])
        cols["x_nm"].append((x_px + (W if ch == 1 else 0) + origin[0]) * compare.PX)
        cols["y_nm"].append((y_px + origin[1]) * compare.PX)
        cols["frame"].append(np.asarray(frames)[f_own])
        cols["xy_err_nm"].append(err)
        cols["logl_rel"].append(np.zeros(len(x_px)))
        cols["sigma_nm"].append(sigma)
        cols["camera_channel"].append(np.full(len(x_px), ch))
        cols["photons"].append(np.asarray(out["photons"], float))
        cols["background"].append(np.asarray(out["background"], float))
        cols["prob"].append(np.asarray(out["prob"], float))
        if tid is not None:
            tid = np.where(tid >= 0, tid + next_id, -1); next_id = int(tid.max()) + 1 if (tid >= 0).any() else next_id
        cols["track_id"].append(tid if tid is not None else np.full(len(x_px), -1))
    return Localizations({k: np.concatenate(v) for k, v in cols.items()})


def _cues(p, frames, out):
    """Each detection's track outputs at its cell: offsets to t - 1 (dx, dy, pixels), their sigmas, and the motion
    state's probabilities (still, walking, diffusing) where the model has them -- the network run once more over
    ``frames``, keeping its raw maps."""
    import torch
    lay = p.model.layout
    k = p.window
    x = torch.as_tensor(frames)
    r0, c0, hh, ww = p.crop(*frames.shape[-2:])
    x = (x[..., r0:r0 + hh, c0:c0 + ww] - p.scaling.input_offset) / p.scaling.input_scale
    n = len(frames) - 2 * k
    fo = np.asarray(out["frame"], int)
    off, sig = np.zeros((len(fo), 2)), np.ones((len(fo), 2))
    S = lay.track_state
    state = np.full((len(fo), max(S, 1)), np.nan)
    col = np.clip(np.round(np.asarray(out["x_pix"]) - c0).astype(int), 0, ww - 1)
    row = np.clip(np.round(np.asarray(out["y_pix"]) - r0).astype(int), 0, hh - 1)
    with torch.no_grad():
        for a in range(0, n, 16):
            b = min(a + 16, n)
            y = p.model(x[a:b + 2 * k][None].to(p.device), b - a).cpu().numpy()
            sel = (fo >= a) & (fo < b)
            ii, rr, cc = fo[sel] - a, row[sel], col[sel]
            off[sel] = np.stack([y[ii, lay.trk, rr, cc], y[ii, lay.trk + 1, rr, cc]], 1)
            sig[sel] = np.stack([y[ii, lay.trk + 4, rr, cc], y[ii, lay.trk + 5, rr, cc]], 1)
            if S:
                logits = np.stack([y[ii, lay.trk_state + s, rr, cc] for s in range(S)], 1)
                e = np.exp(logits - logits.max(1, keepdims=True))
                state[sel] = e / e.sum(1, keepdims=True)
    return off, sig, state


def link_offsets(fo, xy, off, sig, use=None, gate=3.0):
    """Each own frame's detections linked to the previous own frame's by the predicted offset to t - 1, one to one
    within ``gate`` of its sigmas (`movie_eval.link`'s gated mode); ``use`` (bool per detection) the ones linked at
    all, the rest -1.  Track ids, singletons -1."""
    from scipy.optimize import linear_sum_assignment
    use = np.ones(len(fo), bool) if use is None else np.asarray(use, bool)
    tid = np.arange(len(fo))
    by = {f: np.flatnonzero((fo == f) & use) for f in np.unique(fo[use])}
    for f in sorted(by):
        if f - 1 not in by or not len(by[f - 1]):
            continue
        a, b = by[f], by[f - 1]
        guess = xy[a] + off[a]
        s = np.maximum(sig[a], 0.05)
        d = np.hypot((guess[:, None, 0] - xy[None, b, 0]) / s[:, None, 0], (guess[:, None, 1] - xy[None, b, 1]) / s[:, None, 1])
        c = np.where(d <= gate, d, 1e6)
        i, j = linear_sum_assignment(c)
        for u, v in zip(i, j):
            if c[u, v] < 1e6:
                tid[a[u]] = tid[b[v]]
    tid = np.where(use, tid, -1)
    _, inv, counts = np.unique(tid, return_inverse=True, return_counts=True)
    return np.where((counts[inv] >= 2) & use, inv, -1)


def relinked(locs, max_still=None):
    """``locs`` (with the cue columns of `netfit_locs`) linked again by `link_offsets`, per half: with ``max_still``
    the localizations whose still probability exceeds it left out of the linking (track -1) -- a stuck molecule or a
    pause is never chained into a walk."""
    g = {k: np.asarray(locs[k]) for k in ("x_nm", "y_nm", "camera_channel", "own_index", "off_dx_px", "off_dy_px",
                                          "off_sx_px", "off_sy_px", "p_still")}
    tid = np.full(len(g["x_nm"]), -1)
    nxt = 0
    for ch in (0, 1):
        rows = np.flatnonzero(g["camera_channel"] == ch)
        use = np.ones(len(rows), bool) if max_still is None else ~(g["p_still"][rows] > max_still)
        t = link_offsets(g["own_index"][rows].astype(int), np.c_[g["x_nm"][rows], g["y_nm"][rows]] / compare.PX,
                         np.c_[g["off_dx_px"][rows], g["off_dy_px"][rows]], np.c_[g["off_sx_px"][rows], g["off_sy_px"][rows]],
                         use)
        tid[rows] = np.where(t >= 0, t + nxt, -1)
        nxt = int(tid.max()) + 1 if (tid >= 0).any() else nxt
    out = type(locs)({k: np.asarray(locs[k]) for k in locs.columns})
    out.columns["track_id"] = tid
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "simulate":
        simulate(sys.argv[2], float(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 1,
                 float(sys.argv[5]) if len(sys.argv) > 5 else None)
    elif cmd == "baseline":
        baseline(sys.argv[2])
    elif cmd == "netfit":
        netfit(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "classify":
        for tag in sys.argv[3:]:
            classified(sys.argv[2], tag)
    elif cmd == "real_fms_own":
        real_fms_own(sys.argv[2])
    elif cmd == "recount":                    # saved real_own tables counted again (KINESIN_WALK_TEST)
        from smappy.io.formats import load
        res = {}
        for name in sys.argv[2:]:
            for label in ("movie", "shuffled"):
                locs = load(str(OUT / f"real_own{RO}.{label}.{name}.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
                if not (np.asarray(locs["track_id"]) >= 0).any():
                    locs.columns["track_id"] = linked_ids(locs, NETFIT_FILTER)
                res[f"{name}.{label}"] = own_counts(locs)
                print(name, label, {ch: round(v["walkers_per_100um2"], 1) for ch, v in res[f"{name}.{label}"].items()})
        with open(OUT / f"real_own{RO}.recount.{SB.WALK_TEST}.json", "w") as fh:
            json.dump(res, fh, indent=1, default=float)
    elif cmd == "still":                      # relink without still localizations, classify, score: NAME TAG TAU ...
        from smappy.io.formats import load
        SB.WALK_TEST = "classify"
        name, tag = sys.argv[2], sys.argv[3]
        for tau in sys.argv[4:]:
            if name == "real":
                res = {}
                for label in ("movie", "shuffled"):
                    locs = load(str(OUT / f"real_own{RO}.{label}.{tag}.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
                    res[label] = own_counts(relinked(locs, float(tau)))
                print(f"real {tag} still <= {tau}:", {ch: f"{res['movie'][ch]['walkers_per_100um2']:.1f} "
                      f"({res['shuffled'][ch]['walkers_per_100um2']:.1f})" for ch in (0, 1)})
                with open(OUT / f"real_own{RO}.{tag}.still{tau}.json", "w") as fh:
                    json.dump(res, fh, indent=1, default=float)
            else:
                locs = load(str(OUT / f"{name}.{tag}.hdf5")); locs = locs[0] if isinstance(locs, tuple) else locs
                rl = relinked(locs, float(tau))
                s = SB.score(recipe_of(name), rl, track_ids=np.asarray(rl["track_id"]), filt=NO_FILTER)
                with open(OUT / f"{name}.{tag}_still{tau}.classify.json", "w") as fh:
                    json.dump(s, fh, indent=1, default=float)
                print(f"{name} {tag} still <= {tau}:", {ch: f"{s[ch]['recall_in_focus']:.2f} / {s[ch]['precision']:.2f}"
                      for ch in s})
    elif cmd == "real_own":
        real_own(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "real":
        real(sys.argv[2], *(sys.argv[3:5] if len(sys.argv) > 4 else ()))
