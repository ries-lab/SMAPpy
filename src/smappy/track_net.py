"""*Fit moving spots (network)*'s work (`plugins.fit_tracks_net`, docs/tracking-network-plan.md): moving molecules
localized and linked by a netfit model trained with moving molecules (`netfit.motion`), which predicts for each
localization where its molecule was in the frame before -- an offset with a sigma per axis -- and its motion state
(still, walking, diffusing).

**The engine** (`NetTrackEngine`): as *Fit moving spots*' (`track_fit.TrackEngine`), the movie held whole, each
half cut from the chip (`channels.ChannelLayout`, flipped as the layout says) and read in its own frames --
under alternating excitation the frames its laser lit (`dynamic_layer.own_frames`) -- then, in place of the
static layer, the motion filter and the Gaussian fit, the half's network (`netfit.predict.Predictor`) over those
frames.  Each localization keeps its cues: ``off_dx_px``, ``off_dy_px`` (where it was in the own frame before,
chip pixels, a flipped half's x turned back) with their sigmas ``off_sx_px``, ``off_sy_px``, and ``p_still``,
``p_walk``, ``p_diff``.  The network reads ``window`` frames around the one it fits, so the first and last
``(window - 1) / 2`` own frames of each half have no localizations.  Each half's lit area is measured from its
median frame as *Fit moving spots* measures it (`track_fit.lit_mask`), for the densities of *Classify tracks*.

**The linking** (`link_cues`, `link_table`; the checks in docs/tracking-network-plan.md, section 5): each colour
in its own frames, by the offsets (`tracking.offsets`) -- in two layers, the localizations the network calls
still (``p_still`` above *still above*) linked apart with their own long memory and their own gate, so a stuck
molecule or a pause is never chained into a walk and is not lost either -- then cut at jumps (not between two
diffusing localizations) and at turns while walking (`tracking.cut`).  Without layers (a diffusion project: the
network calls half of a slow diffuser's localizations still, and the layers would cut it at every flip) every
localization is linked in one, with the moving memory.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .track_fit import TrackEngine, TrackOptions

#: the cue columns a tracking model's localizations carry
CUE_COLUMNS = ("off_dx_px", "off_dy_px", "off_sx_px", "off_sy_px", "p_still", "p_walk", "p_diff")
#: the frames a half's median is taken over, at most, for its lit area
LIT_FRAMES = 200


@dataclass
class LinkOptions:
    """The linking's numbers (the plugin's *tracks* part)."""
    layers: bool = True                    # the still localizations linked apart
    max_still: float = 0.4                 # still above this: the still layer
    memory: int = 1                        # own frames a moving track may skip
    still_memory: int = 10                 # own frames a still track may skip
    gate: float = 3.0                      # no link beyond this many offset sigmas
    still_gate: float = 5.0                # the still layer's (docs/tracking-network-plan.md: stuck molecules less broken)
    cut: bool = True                       # cut at jumps and walking turns


def has_cues(locs) -> bool:
    """Whether a table carries a tracking model's cues (offsets and state)."""
    return all(c in locs for c in CUE_COLUMNS[:4]) and "p_still" in locs


def link_cues(frame, x, y, cue: dict, options: LinkOptions):
    """Track ids (-1: no track; a single localization is none) and the layer (1 still) of one colour's
    localizations: ``frame`` its own frames, ``x``, ``y`` and the cues' offsets and sigmas in pixels, ``cue`` the
    columns of `CUE_COLUMNS` by name."""
    from .tracking.cut import cut_tracks
    from .tracking.offsets import link_by_offsets, link_layers
    f = np.asarray(frame, np.int64)
    args = (f, x, y, cue["off_dx_px"], cue["off_dy_px"], cue["off_sx_px"], cue["off_sy_px"])
    p_still = np.nan_to_num(np.asarray(cue["p_still"], float))
    if options.layers:
        t, layer = link_layers(*args, p_still, max_still=options.max_still, memory=int(options.memory),
                               still_memory=int(options.still_memory), gate=options.gate,
                               still_gate=options.still_gate)
    else:
        t = link_by_offsets(*args, memory=int(options.memory), gate=options.gate)
        layer = (p_still > options.max_still).astype(np.int8)
    if options.cut:
        walking = np.nan_to_num(np.asarray(cue["p_walk"], float)) > 0.5
        diffusing = np.nan_to_num(np.asarray(cue["p_diff"], float)) > 0.5
        t = cut_tracks(t, f, x, y, walking=walking, diffusing=diffusing)
    _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
    return np.where((t >= 0) & (cnt[inv] >= 2), t, -1), layer


def link_table(locs, own_frame, options: LinkOptions, pixel_nm: float):
    """``locs`` with ``track_id``, its length and ``layer``: each colour (``channel``, else ``camera_channel``)
    linked on its own in ``own_frame`` (`link_cues`), the ids numbered over the colours; and the number of
    tracks."""
    from .group import length_column
    from .locs import Localizations
    from .mathparse import remember
    from .plugins.link_tracks import WRITTEN
    n = len(locs)
    if not n:
        return locs, 0
    colour = np.asarray(locs["channel"] if "channel" in locs else locs["camera_channel"] if "camera_channel" in locs
                        else np.zeros(n), np.int64)
    own = np.asarray(own_frame, np.int64)
    x, y = np.asarray(locs["x_nm"], float) / pixel_nm, np.asarray(locs["y_nm"], float) / pixel_nm
    cues = {c: np.asarray(locs[c], float) for c in CUE_COLUMNS}
    track = np.full(n, -1, np.int64)
    layer = np.zeros(n, np.int8)
    nxt = 0
    for c in np.unique(colour):
        r = np.flatnonzero(colour == c)
        t, lay = link_cues(own[r], x[r], y[r], {k: v[r] for k, v in cues.items()}, options)
        track[r] = np.where(t >= 0, t + nxt, -1)
        layer[r] = lay
        nxt = int(track.max()) + 1 if (track >= 0).any() else nxt
    ids, inv, cnt = np.unique(track, return_inverse=True, return_counts=True)
    length = np.where(track >= 0, cnt[inv], 0).astype(np.int64)
    metadata = dict(locs.metadata)
    metadata[WRITTEN] = sorted(set(metadata.get(WRITTEN, [])) | {"track_id"})
    out = Localizations({**locs.columns, "track_id": track, length_column("track_id"): length, "layer": layer},
                        metadata)
    for name in ("track_id", length_column("track_id"), "layer", "lit"):
        if name in out:
            remember(out, name, "", grouped="max")
    return out, int(len(ids[ids >= 0]))


def moved_with_offsets(locs, move, pixel_nm):
    """``move(locs)`` -- a map of the positions such as the beads' overlay of the halves -- with the offsets
    moved too: where each molecule was in the frame before is moved by the same map, and the offset is again
    the difference.  A mirror in the map (a split camera's second half) turns the offsets with the positions;
    left as they were, they pointed the wrong way and the second colour's tracks fell apart."""
    from .locs import Localizations
    after = move(locs)
    if not has_cues(locs):
        return after
    x, y = np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float)
    before = Localizations({**locs.columns, "x_nm": x + np.asarray(locs["off_dx_px"], float) * pixel_nm,
                            "y_nm": y + np.asarray(locs["off_dy_px"], float) * pixel_nm}, dict(locs.metadata))
    was = move(before)
    after.columns["off_dx_px"] = ((np.asarray(was["x_nm"], float) - np.asarray(after["x_nm"], float))
                                  / pixel_nm).astype(np.float32)
    after.columns["off_dy_px"] = ((np.asarray(was["y_nm"], float) - np.asarray(after["y_nm"], float))
                                  / pixel_nm).astype(np.float32)
    return after


class NetTrackEngine(TrackEngine):
    """The movie in, each half through its network at the end (`end`), the localizations with their cues out --
    driven by `pipeline.drive` as every fitter's engine is.  ``predictors`` one per half (the same object may
    serve both); ``layout`` the halves on the frames (`channels.ChannelLayout`), None for the whole chip.
    Positions on the chip, ``camera_channel`` the half, ``frame`` the movie's; `own_frames`, `said`,
    `own_index` and `record` as *Fit moving spots*'."""

    def __init__(self, camera, predictors, layout=None, excitation: str = "auto",
                 frame_time_s: Optional[float] = None, report: Callable[[str], None] = lambda text: None):
        self.camera, self.layout = camera, layout
        self.predictors = list(predictors)
        self.options = TrackOptions(excitation=excitation, static_half_frames=0, motion=False, static_spots=False)
        self.frame_time_s = frame_time_s
        self.report = report
        self.model = self.predictors[0]
        self.finders, self.engines, self._split = [], [], None
        self.chip = None
        self._blocks: List[np.ndarray] = []
        self._first: Optional[int] = None
        self.own_frames: List[np.ndarray] = []
        self.said: List[str] = []
        self.paths: List[int] = []
        self.lit_area_um2: List[Optional[float]] = []
        self.duplicates: List[int] = []
        self.stats = {"frames": 0, "localizations": 0, "network_seconds": 0.0}

    @property
    def finder(self):
        return None

    def end(self):
        if not self._blocks:
            return None
        import time

        from .camera import to_photons
        from .dynamic_layer import brightness, own_frames
        frames = np.concatenate(self._blocks)
        self._blocks = []
        first = self._first or 0
        photons = to_photons(frames, self.camera)
        del frames
        halves = self.halves(photons)
        own, self.said = own_frames(brightness(halves), self.options.excitation)
        if len(self.predictors) < len(halves):
            self.predictors = self.predictors + [self.predictors[-1]] * (len(halves) - len(self.predictors))
        parts = []
        self.own_frames, self.lit_area_um2, self.duplicates = [], [], []
        for c, half in enumerate(halves):
            o = np.asarray(own[c])
            self.own_frames.append(first + o)
            self.duplicates.append(0)
            if len(halves) > 1:
                self.report(f"colour {c + 1}: network")
            else:
                self.report("network")
            t0 = time.perf_counter()
            locs, lit_area = self._half(c, half[o], o, first)
            self.stats["network_seconds"] += time.perf_counter() - t0
            self.lit_area_um2.append(lit_area)
            if locs is not None and len(locs):
                parts.append(locs)
        if not parts:
            return None
        from .locs import concat
        joined = concat(parts) if len(parts) > 1 else parts[0]
        joined = joined[np.argsort(np.asarray(joined["frame"]), kind="stable")]
        self.stats["localizations"] = len(joined)
        return joined

    def _half(self, c: int, stack: np.ndarray, own: np.ndarray, first: int):
        """One half's own frames ``stack`` through its network: the table on the chip, and the lit area."""
        from .calibrate.gaussian_psf import as_widths
        from .dynamic_layer import pedestal_map
        from .locs import Localizations, to_nm
        from .track_fit import _at, lit_mask
        p = self.predictors[c]
        (px, py), assumed = self.camera.pixelsize_nm_or_default
        step = max(1, len(stack) // LIT_FRAMES)
        lit = lit_mask(pedestal_map(stack[::step])) if len(stack) else None
        lit_area = float(lit.sum()) * px * py * 1e-6 if lit is not None else None
        if len(stack) <= 2 * p.window:
            return None, lit_area
        out = p(stack)
        n = len(out["frame"])
        if not n:
            return None, lit_area
        idx = np.asarray(out["frame"], np.int64) + p.window              # into this half's own frames
        xh, yh = np.asarray(out["x_pix"], float), np.asarray(out["y_pix"], float)
        dx = np.asarray(out.get("off_dx_pix", np.zeros(n)), float)
        dy = np.asarray(out.get("off_dy_pix", np.zeros(n)), float)
        roi = np.array(self.camera.roi_offset, float)
        if self.layout is not None:
            here = self.layout.on_frame(c, np.c_[xh, yh])
            there = self.layout.on_frame(c, np.c_[xh + dx, yh + dy])     # a flipped half's offsets turned back
            chip, off = here + roi, there - here
        else:
            chip, off = np.c_[xh, yh] + roi, np.c_[dx, dy]
        cols = {"frame": first + own[idx], "x_pix": chip[:, 0], "y_pix": chip[:, 1],
                "x_err_pix": out["x_err_pix"], "y_err_pix": out["y_err_pix"], "z_nm": out["z_nm"],
                "z_err_nm": out["z_err_nm"], "photons": out["photons"], "photons_err": out["photons_err"],
                "background": out["background"], "prob": out["prob"]}
        cols = dict(as_widths(cols, (p.metadata or {}).get("psf"), None if assumed else (px, py)))
        cue = {"off_dx_px": off[:, 0], "off_dy_px": off[:, 1],
               "off_sx_px": out.get("off_sx_pix", np.full(n, np.nan)),
               "off_sy_px": out.get("off_sy_pix", np.full(n, np.nan))}
        for name in ("p_still", "p_walk", "p_diff"):
            cue[name] = out.get(name, np.full(n, np.nan))
        for name, v in cols.items():
            cols[name] = np.asarray(v, np.int64) if name == "frame" else np.asarray(v, np.float32)
        table = to_nm(Localizations(cols, {"units": "pixel"}), (px, py), assumed=assumed, keep_pixels=False)
        for name, v in cue.items():
            table.columns[name] = np.asarray(v, np.float32)
        if self.layout is not None:
            table.columns["camera_channel"] = np.full(n, c, np.int8)
        table.columns["layer"] = np.zeros(n, np.int8)
        if lit is not None:
            table.columns["lit"] = _at(lit, xh, yh).astype(np.int8)
        return table, lit_area

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['localizations']} localizations from {s['frames']} frames "
                f"({s['network_seconds']:.1f} s in the network)")
