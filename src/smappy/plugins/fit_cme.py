"""*CME events*: every clathrin-coated structure of a TIRF movie as a track, with its intensity in
every frame of its life and in a few frames before and after it -- the input of *CME analysis*
(`plugins/cme_analysis.py`), as *Fit moving spots* is of *Classify tracks*.  The plan and what
Jonas's movies and the simulation showed: ``docs/cme-plan.md``.

A fitter of its own, built as *Fit moving spots* is: the standard parts by name, an engine that
holds the whole movie (`CMEEngine`: ``push`` keeps the frames, ``end`` works), because the frames
before and after each track are measured only once the tracks are known.  At the end, the
standard detection and free-width Gaussian fit find the structures and their positions in every
frame; `smappy.cme.measure` links them, measures every track in every frame jointly with its
neighbours (positions and width held), joins the pieces of one structure, extends each track into
the frames where it is significant, splits
it at a gap at background, measures the structures' brightness over the movie (divided out only
on request), and measures each track.  One colour; the
second (dynamin, AP2) will be added as *Fit moving spots*' was.

The table has one row per track and frame, whether the spot was detected there or not
(``measured``: `smappy.cme.MEASURED`), so an event's intensity profile is its rows; the tracks
are a region table of ``track_id``.  What is fitted, extended and split is the method's
(`smappy.cme`, whose docstring says where it departs from cmeAnalysis); the classes, the lifetime
distribution, the cohorts and the densities are *CME analysis*'.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional

import numpy as np

from ..pipeline import FitSettings
from . import Cite, Context, FormState, Plot, Result, param, register
from .fit import (
    CameraSettings,
    DetectionSettings,
    FinishSettings,
    FitRegionSettings,
    GaussianModelSettings,
    OutputSettings,
    SourceSettings,
    _FitPlugin,
)

#: the region table's name, under ``track_id``
LABEL = "CME events"
#: the table's metadata key of what the fit found that the analysis needs (`CMEEngine.record`)
RECORD = "cme_events"


# ---------------------------------------------------------------------- parts
@dataclass
class CMETracksSettings:
    """The detections linked into tracks."""
    max_jump_nm: float = param(300.0, label="max jump", unit="nm", min=1.0,
                               help="the farthest a structure moves between two frames")
    memory: int = param(2, label="memory", unit="frames", min=0,
                        help="frames a track survives undetected: its gaps")
    min_length: int = param(2, label="minimum length", unit="frames", min=1,
                            help="detections in a track; one-frame tracks are mostly noise")
    compound_nm: float = param(250.0, label="compound within", unit="nm", min=0.0, advanced=True,
                               help="a track that starts or ends this near another that goes "
                                    "on is a merge or a split: both are compound")


@dataclass
class CMEMeasureSettings:
    """Every track measured in every frame, jointly with its neighbours."""
    buffer_frames: int = param(5, label="frames around", min=0,
                               help="measured before each track appears and after it is gone: "
                                    "where it should be at background")
    sigma_nm: float = param(0.0, label="PSF sigma", unit="nm", min=0.0,
                            help="the width the intensities are fitted with; 0: auto, the most "
                                 "common width of the tracks")
    smooth_frames: int = param(5, label="smoothing", unit="frames", min=1,
                               advanced=True,
                               help="each track's positions: a running median this long")
    window_sigmas: float = param(3.0, label="window", unit="sigma", min=1.5, advanced=True,
                                 help="the pixels around each position that are fitted; "
                                      "windows that overlap are fitted together")
    plane: bool = param(True, label="background plane", advanced=True,
                        help="the background under a group a plane; off: flat")
    alpha: float = param(0.05, label="significance", min=0.001, max=0.5,
                         help="a frame's spot is there when its amplitude is this "
                              "unlikely to be noise")
    extend: bool = param(True, label="extend tracks",
                         help="a track's own frames include the significant ones next to its "
                              "first and last detection: a pit's dim start, its last frames")
    hotspots: bool = param(True, label="split at gaps",
                           help="a gap where the spot is at background, with at least five "
                                "detections either side, is two events at one place")


@dataclass
class CMEGainSettings:
    """The structures' brightness over the movie: always measured and shown, divided out on request."""
    on: bool = param(False, label="divide it out",
                     help="divide the intensities by the structures' brightness over the movie; "
                          "off: it is shown only -- a rise may be the pits' own, stalled by the "
                          "light and gathering clathrin")
    smooth_frames: int = param(15, label="smoothed over", unit="frames", min=1, advanced=True,
                               help="the brightness curve's running median and mean")


def _detection() -> DetectionSettings:
    # lower than the fitters' 1.7: dim, early pits are wanted, and the linker and the joint fit's
    # significance sort out what is noise (a simulation: more of each pit's frames found at 1.0)
    return DetectionSettings(cutoff=1.0)


def _fit() -> FitSettings:
    return FitSettings(roisize=9)


@dataclass
class CMEFitSettings:
    """The standard fitters' parts under their names (`fit._Reading`, `_Writing`, `_Finishing`),
    detection set for dim pits, and three of its own."""
    source: SourceSettings = field(default_factory=SourceSettings)
    camera: CameraSettings = param(default_factory=CameraSettings, label="microscope",
                                   collapsed=True, kind="microscope")
    detection: DetectionSettings = field(default_factory=_detection)
    region: FitRegionSettings = param(default_factory=FitRegionSettings, label="fit region",
                                      collapsed=True)
    model: GaussianModelSettings = field(default_factory=GaussianModelSettings)
    fit: FitSettings = field(default_factory=_fit)
    tracks: CMETracksSettings = param(default_factory=CMETracksSettings, label="tracks")
    measure: CMEMeasureSettings = param(default_factory=CMEMeasureSettings, label="intensities")
    gain: CMEGainSettings = param(default_factory=CMEGainSettings, label="brightness over time")
    output: OutputSettings = field(default_factory=OutputSettings)
    finish: FinishSettings = param(default_factory=FinishSettings, label="after the fit",
                                   collapsed=True)


def options_of(settings: CMEFitSettings, pixel_nm: float):
    """`smappy.cme.CMEOptions` from the form."""
    from ..cme import CMEOptions
    t, m = settings.tracks, settings.measure
    return CMEOptions(max_jump_nm=float(t.max_jump_nm), memory=int(t.memory),
                      min_length=int(t.min_length), buffer_frames=int(m.buffer_frames),
                      smooth_frames=int(m.smooth_frames),
                      sigma_px=(float(m.sigma_nm) / pixel_nm) if m.sigma_nm > 0 else None,
                      window_sigmas=float(m.window_sigmas), plane=bool(m.plane),
                      alpha=float(m.alpha), gain=bool(settings.gain.on),
                      gain_smooth_frames=int(settings.gain.smooth_frames),
                      compound_nm=float(t.compound_nm), hotspots=bool(m.hotspots),
                      extend=bool(m.extend))


# ---------------------------------------------------------------------- the engine
class CMEEngine:
    """The movie in, everything at its end (`end`), the tracks' rows out -- driven by
    `pipeline.drive` as every fitter's engine is: ``push`` holds the blocks, ``flush`` has
    nothing to give, ``end`` (the source's end) does the work.  After `end`, ``measured`` is
    `smappy.cme.measure`'s result and `record` what the analysis needs."""

    def __init__(self, camera, finder, model, fit, settings: CMEFitSettings,
                 report: Callable[[str], None] = lambda text: None):
        from ..pipeline import LocalizationEngine
        self.camera, self.finder, self.model = camera, finder, model
        self.settings = settings
        self.report = report
        self.engine = LocalizationEngine(camera, finder, model, fit)
        (px, py), _ = camera.pixelsize_nm_or_default
        self.pixel_nm = float(np.sqrt(px * py))
        self.options = options_of(settings, self.pixel_nm)
        frame_ms = getattr(camera, "frame_time_ms", None)
        self.frame_time_s = frame_ms / 1000.0 if frame_ms else None
        self._blocks: List[np.ndarray] = []
        self._first: Optional[int] = None
        self.measured: Optional[dict] = None
        self.cell_area_um2: Optional[float] = None
        self.n_frames = 0
        self.stats = {"frames": 0, "localizations": 0, "detections": 0, "tracks": 0}

    def push(self, frames: np.ndarray, first_frame: int = 0) -> None:
        frames = np.asarray(frames)
        if frames.ndim == 2:
            frames = frames[None]
        if self._first is None:
            self._first = int(first_frame)
        self._blocks.append(frames)
        self.stats["frames"] += len(frames)
        return None

    def flush(self) -> None:
        return None

    def end(self):
        if not self._blocks:
            return None
        from ..camera import to_photons
        from ..cme import cell_mask as cme_cell_mask, measure
        from ..locs import Localizations
        if not self.frame_time_s:
            raise ValueError("CME events needs the frame time, for lifetimes in seconds: set it in "
                             "the microscope part (frame time)")
        frames = np.concatenate(self._blocks)
        self._blocks = []
        first = self._first or 0
        self.n_frames = len(frames)
        self.report("detecting and fitting")
        self.engine.detect(frames, 0)
        batch = self.engine.take()
        fitted = self.engine.fitted(batch) if batch is not None else None
        photons = to_photons(frames, self.camera)
        del frames
        (px, py), _ = self.camera.pixelsize_nm_or_default
        ox, oy = self.camera.roi_offset
        if fitted is None or not len(fitted):
            self.cell = np.ones(photons.shape[1:], bool)
            self.cell_area_um2 = float(self.cell.sum() * px * py * 1e-6)
            return None
        self.stats["detections"] = len(fitted)
        x = np.asarray(fitted["x_nm"], np.float64) / px - ox
        y = np.asarray(fitted["y_nm"], np.float64) / py - oy
        sigma = (np.asarray(fitted["sigma_nm"], np.float64) / self.pixel_nm if "sigma_nm" in fitted
                 else None)
        out = measure(photons, fitted["frame"], x, y, self.options, self.pixel_nm, self.frame_time_s,
                      sigma_fit=sigma, photons_fit=fitted["photons"],
                      excess=float(self.camera.excess_noise),
                      readvar=float(self.camera.readout_variance) / max(self.camera.excess_noise, 1.0),
                      report=self.report)
        self.measured = out
        rows = out["rows"]
        # the cell: where the structures were found, significant in a frame they were detected in
        seen = (rows["measured"] == 0) & (rows["p_spot"] < self.options.alpha)
        self.cell = cme_cell_mask(rows["x"][seen], rows["y"][seen], photons.shape[1:], self.pixel_nm)
        self.cell_area_um2 = float(self.cell.sum() * px * py * 1e-6)
        det = rows["detection"]
        has = det >= 0
        n = len(det)

        def from_fit(name):
            v = np.full(n, np.nan, np.float32)
            if name in fitted:
                v[has] = np.asarray(fitted[name], np.float32)[det[has]]
            return v
        alpha = self.options.alpha
        columns = {
            "frame": (first + rows["frame"]).astype(np.int64),
            "x_nm": ((rows["x"] + ox) * px).astype(np.float32),
            "y_nm": ((rows["y"] + oy) * py).astype(np.float32),
            "photons": rows["photons"].astype(np.float32),
            "photons_raw": rows["photons_raw"].astype(np.float32),
            "photons_err": rows["photons_err"].astype(np.float32),
            "background": rows["bg"].astype(np.float32),
            "p_spot": rows["p_spot"].astype(np.float32),
            "significant": (rows["p_spot"] < alpha).astype(np.int8),
            "overlap": rows["overlap"].astype(np.int8),
            "measured": rows["measured"].astype(np.int8),
            "track_id": rows["track"].astype(np.int64),
            "sigma_nm": from_fit("sigma_nm"),
            "xy_err_nm": from_fit("xy_err_nm"),
        }
        locs = Localizations(columns, dict(fitted.metadata))
        locs = locs[np.lexsort((np.asarray(locs["track_id"]), np.asarray(locs["frame"])))]
        self.stats["localizations"] = len(locs)
        self.stats["tracks"] = len(out["ids"])
        return locs

    def record(self) -> dict:
        """What *CME analysis* needs of the fit, kept in the table's metadata (`RECORD`)."""
        from ..cme import MEASURED, VISIBILITY
        out = self.measured or {}
        o = self.options
        return {"n_frames": int(self.n_frames), "first_frame": int(self._first or 0),
                "frame_time_s": self.frame_time_s, "buffer_frames": int(o.buffer_frames),
                "alpha": float(o.alpha), "sigma_px": float(out.get("sigma", np.nan)),
                "pixel_nm": self.pixel_nm, "cell_area_um2": self.cell_area_um2,
                "compound_nm": float(o.compound_nm),
                "gain": [float(g) for g in out.get("gain", [])], "gain_said": out.get("said", ""),
                "gain_divided": bool(o.gain),
                "measured": {str(k): v for k, v in MEASURED.items()},
                "visibility": {str(k): v for k, v in VISIBILITY.items()}}

    def __str__(self) -> str:
        s = self.stats
        return (f"{s['tracks']} tracks from {s['detections']} detections in {s['frames']} frames; "
                f"{s['localizations']} rows")


# ---------------------------------------------------------------------- the plugin
@register("Localize/CME events")
class CMEEvents(_FitPlugin):
    name = "CME events"
    description = ("Clathrin-coated structures in a TIRF movie as tracks: detected and linked, "
                   "every track measured in every frame with its neighbours and a few frames "
                   "before and after it, the brightness over time measured; the tracks as regions.")
    Settings = CMEFitSettings
    cites = (Cite("10.1016/j.devcel.2013.06.019", "measuring clathrin-coated structures in every frame (cmeAnalysis)"),
             Cite("10.1038/nmeth.1449", "the maximum likelihood fit"),
             Cite("10.1038/nmeth.2488", "the camera's noise per pixel",
                  when={"fit.per_pixel_noise": True}))
    version = "3"
    channel_part = "none"

    def model(self, settings, camera):
        return settings.model.model()

    #: bytes a pixel of the movie costs at the engine's peak: the frames as read (2) and as
    #: photons (4), and the fit's working copies (about 4)
    BYTES_PER_PIXEL = 10

    def preflight(self, ctx: Context, settings):
        """The camera question first; then whether the whole movie fits in memory."""
        asked = super().preflight(ctx, settings)
        if asked is not None:
            return asked
        try:
            from ..import_columns import gigabytes
            from ..undo import memory
            from .fit import _open
            source = _open(settings.source, watch=False)
            src = settings.source
            stop = min(src.stop, source.n_frames) if src.stop else source.n_frames
            need = max(stop - src.start, 0) * int(np.prod(source.shape)) * self.BYTES_PER_PIXEL
            available = memory()[1]
        except Exception:          # noqa: BLE001 -- an estimate is no reason to refuse a run
            return None
        if not available or need <= available:
            return None
        return (f"This movie needs about {gigabytes(need)} at once, and {gigabytes(available)} "
                "is available to SMAPpy. Fit a part of it (the source's first and last frame) "
                "to need less. Run anyway?")

    def engine(self, settings, camera, finder, model, source=None):
        engine = CMEEngine(camera, finder, model, settings.fit, settings,
                           report=getattr(self, "_report", None) or (lambda text: None))
        self._engine = engine
        return engine

    def provenance(self, camera, finder, model, settings, source) -> dict:
        from . import settings_values
        record = super().provenance(camera, finder, model, settings, source)
        record["cme_events"] = {name: settings_values(getattr(settings, name))
                                for name in ("tracks", "measure", "gain")}
        return record

    def finish(self, ctx: Context, settings, locs):
        """*after the fit*'s steps, then the fit's record into the table's metadata."""
        from .after_fit import finish_localizations, with_session_merge
        done = finish_localizations(locs, with_session_merge(settings.finish, ctx.session),
                                    ctx.report, warn=ctx.warn)
        from .after_fit import Finished
        locs = done.locs
        engine = getattr(self, "_engine", None)
        if engine is not None:
            locs.metadata[RECORD] = engine.record()
        return Finished(locs, changed=True, notes=done.notes, plots=done.plots,
                        history=done.history)

    def run(self, ctx: Context, settings) -> Result:
        from ..region_runs import column_table
        from . import settings_values
        if settings.source.live:
            raise ValueError("CME events needs the whole movie (the frames before and after each "
                             "track): it fits no live acquisition")
        self._report = ctx.report
        try:
            result = super().run(ctx, settings)
        finally:
            self._report = None
        locs = result.locs
        engine = getattr(self, "_engine", None)
        if locs is None or not len(locs) or engine is None or engine.measured is None:
            return result
        out = engine.measured
        ids, values = region_values(out, engine)
        step = {"label": LABEL, "plugin": self.path, "version": self.version,
                "parameters": settings_values(settings)}
        table = column_table(locs, "track_id", LABEL, ids, values, step, session=ctx.session)
        vis = values["visibility"]
        lines = [result.text,
                 f"{len(ids)} tracks: {int(np.sum(vis == 0))} complete, {int(np.sum(vis == 1))} "
                 f"cut by the movie's start or end, {int(np.sum(vis == 2))} present throughout; "
                 f"{int(np.sum(values['compound'] > 0))} compound (merges and splits)",
                 f"PSF sigma {out['sigma'] * engine.pixel_nm:.0f} nm; {out['n_extended']} tracks "
                 f"extended into significant frames, {out['hotspots']} split at gaps at background",
                 f"the structures' brightness at the movie's end: {out['gain'][-1]:.2f} times its start "
                 f"({out['said']}; " + ("divided out)" if settings.gain.on else "shown, not divided out)"),
                 f"the tracks kept as 'per track_id: {LABEL}'; CME analysis classifies them"]
        gain = np.asarray(out["gain"])
        dt = engine.frame_time_s
        plots = {**result.plots,
                 "events": Plot(lambda figure: draw_events(figure, values, gain, dt), panels=3,
                                size=(13, 3.8))}
        return replace(result, text="\n".join(lines), plots=plots,
                       id_regions={"track_id": {LABEL: table}},
                       data={**result.data, "tracks": len(ids), "region_values": values,
                             "gain_end": float(gain[-1]) if len(gain) else 1.0})

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        state = super().describe(ctx, settings)
        state.shown["source.live"] = False
        state.shown["source.live_timeout"] = False
        return state


def region_values(out: dict, engine: CMEEngine):
    """``(ids, values)`` of the region table from `smappy.cme.measure`'s: positions in nm on the
    chip, frames the movie's."""
    ids, v = out["ids"], dict(out["values"])
    (px, py), _ = engine.camera.pixelsize_nm_or_default
    ox, oy = engine.camera.roi_offset
    first = engine._first or 0
    v["x_nm"] = (v.pop("x_px") + ox) * px
    v["y_nm"] = (v.pop("y_px") + oy) * py
    v["frame_first"] = v["frame_first"] + first
    v["frame_last"] = v["frame_last"] + first
    return ids, v


def draw_events(figure, values, gain, frame_time_s) -> None:
    """The lifetimes of the complete tracks, their maximum intensities against their lifetimes,
    and the structures' brightness over the movie."""
    a, b, c = figure.subplots(1, 3)
    vis = values["visibility"]
    life = values["lifetime_s"]
    top = values["photons_max"]
    ok = (vis == 0) & (values["compound"] == 0)
    a.hist(life[ok], bins=np.arange(0, max(np.nanmax(life[ok]) if ok.any() else 10, 10) + frame_time_s,
                                     frame_time_s), color="#3b8fd9")
    a.set(xlabel="lifetime (s)", ylabel="tracks", title="complete single tracks")
    b.scatter(life[ok], top[ok], s=4, alpha=0.4, color="#3b8fd9")
    b.set(xscale="log", yscale="log", xlabel="lifetime (s)", ylabel="maximum photons",
          title="brightness and lifetime")
    t = np.arange(len(gain)) * frame_time_s
    c.plot(t, gain, color="#e0453a")
    c.axhline(1.0, color="0.5", lw=0.8)
    c.set(xlabel="time (s)", ylabel="relative to the start", title="the structures' brightness")
