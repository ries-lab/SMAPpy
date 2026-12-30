"""*Fit moving spots*: a fitter for walkers -- kinesin on microtubules -- in dense, dim,
high-background widefield movies of one colour, or of two from a split camera, one dye in each
half, often lit in turn.  Two colours only add inputs, steps and outputs (Jonas, 2026-11-29): the
beads, the overlay, a colour per localization and per track; the rest is the same.

A fitter of its own, not an option of the standard ones, which stay as they are
(``docs/track-fit-plan.md``, agreed 2026-11-29).  It bundles what the kinesin benchmarks showed
works (``benchmarks/kinesin_sim/RESULTS.md``), reusing the standard parts: per half, in its own
frames, the static layer taken out, the motion filter, detection at a low cutoff and the
Gaussian fit in a small box, the dim fits the filter vouches for kept (`smappy.track_fit`, whose
docstring has the steps); then the halves put on top of each other by the beads' registration
(*Overlay channels*' way, `channel_overlay`), each colour linked into tracks in its own frames
(*Link tracks*' linker, `tracking.link`), and the tracks handed back as regions: a region table
of ``track_id`` with each track's colour, length, speed, eccentricity and whether it walks
(`traces.walking`).

It also fits the static layer's spots -- the stuck molecules -- where the running median was
computed exactly, as rows with ``layer`` 1, linked apart; marks every fit lit or not (``lit``);
and keeps a record of the own frames and lit areas (`track_fit.RECORD`).  What it leaves to
plugins on the regions: the classes and the pairing of the colours (*Classify tracks*, which also
counts the stuck molecules), kymographs (*Track view*).  A motion-aware linker was tried and gave nothing
(RESULTS.md section 6), so the linker is today's.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ..dynamic_layer import EXCITATION
from ..pipeline import FitSettings
from ..traces import (
    WALK_MAX_JUMP_SHARE,
    WALK_MIN_DISPLACEMENT_NM,
    WALK_MIN_ECCENTRICITY,
    WALK_MIN_PROGRESS,
)
from ..track_fit import LOOSE_FILTER, USUAL_FILTER
from . import Cite, Context, FormState, Plot, Result, param, register
from .after_fit import Finished
from .fit import (
    CameraSettings,
    ChannelsSettings,
    DetectionSettings,
    FinishSettings,
    FitRegionSettings,
    GaussianModelSettings,
    OutputSettings,
    SourceSettings,
    _FitPlugin,
    _open,
    preview_index,
)
from .overlay_channels import SOURCES, OverlaySettings

#: the region table's name, under ``track_id``
LABEL = "Fit moving spots"


# ---------------------------------------------------------------------- parts
@dataclass
class ExcitationSettings:
    """Which frames light which half."""
    mode: str = param("simultaneous", label="excitation", choices=EXCITATION,
                      help="simultaneous: every frame is every half's; alternating: each half "
                           "lit every other frame, found from the brightness of the half that "
                           "stands out most (never the laser metadata), or typed")


@dataclass
class StaticLayerSettings:
    """What stays put, taken out before the fit: each pixel's running median."""
    on: bool = param(True, label="subtract it",
                     help="fit the frames less each pixel's running median, plus a flat "
                          "pedestal; off: the raw frames")
    half_frames: int = param(40, label="median over +-", unit="frames", min=2,
                             help="own frames each side; shorter erases walkers slower "
                                  "than about 250 nm per this many own frames")
    every: int = param(5, label="computed every", unit="frames", min=1, advanced=True,
                       help="the median computed exactly at every n-th frame and "
                            "interpolated between; 1: exact everywhere")
    spots: bool = param(True, label="fit its spots",
                        help="fit the static layer where it is computed exactly, every n-th "
                             "frame: the stuck molecules, as rows with layer 1")
    duplicate_nm: float = param(150.0, label="same spot within", unit="nm", min=0.0,
                                advanced=True,
                                help="a dynamic fit this near a static spot in its frame is "
                                     "the same molecule and is dropped")
    link_nm: float = param(150.0, label="spots linked within", unit="nm", min=1.0,
                           advanced=True,
                           help="the farthest a static spot moves between two of the "
                                "static layer's frames and is still one molecule")
    link_memory: int = param(1, label="spots' memory", unit="frames", min=0, advanced=True,
                             help="the static layer's frames a static spot may be missed in")


@dataclass
class MotionSettings:
    """The motion filter's paths, and the dim fits they vouch for."""
    on: bool = param(True, label="admit dim fits along paths",
                     help="keep dim fits near the motion filter's walking paths; off: the "
                          "fits passing the usual cutoff and filter alone")
    speed_min_um_s: float = param(0.2, label="speeds from", unit="um/s", min=0.01,
                                  help="the slowest speed in the filter's bank")
    speed_max_um_s: float = param(1.0, label="speeds to", unit="um/s", min=0.01,
                                  help="the fastest speed in the filter's bank")
    n_speeds: int = param(5, label="speeds", min=1, advanced=True,
                          help="speeds in the bank, evenly from the slowest to the fastest")
    n_directions: int = param(16, label="directions", min=4, advanced=True,
                              help="directions per speed")
    threshold: float = param(4.0, label="threshold", min=0.0,
                             help="the motion score a path's points reach (a z-score); "
                                  "the Preview redraws a new one without a new filter")
    near_nm: float = param(200.0, label="near a path", unit="nm", min=1.0, advanced=True,
                           help="how close to a path's point in its frame a dim fit must be")
    usual_cutoff: float = param(1.2, label="usual cutoff", min=0.0, advanced=True,
                                help="a fit whose candidate passes this cutoff (detection's "
                                     "kind) and the usual filter is kept without a path")
    usual_xy_err_nm: float = param(USUAL_FILTER["xy_err_nm"], label="usual xy_err",
                                   unit="nm", min=0.0, advanced=True,
                                   help="the usual filter: xy_err_nm at most this")
    usual_logl_rel: float = param(USUAL_FILTER["logl_rel"], label="usual logl_rel",
                                  advanced=True, help="the usual filter: logl_rel at least this")
    usual_sigma_nm: float = param(USUAL_FILTER["sigma_nm"], label="usual sigma", unit="nm",
                                  min=0.0, advanced=True, help="the usual filter: sigma_nm at most this")
    loose_xy_err_nm: float = param(LOOSE_FILTER["xy_err_nm"], label="admitted xy_err",
                                   unit="nm", min=0.0, advanced=True,
                                   help="the loose filter for admitted fits: xy_err_nm at most this")
    loose_sigma_nm: float = param(LOOSE_FILTER["sigma_nm"], label="admitted sigma", unit="nm",
                                  min=0.0, advanced=True,
                                  help="the loose filter for admitted fits: sigma_nm at most this")

    def speeds(self) -> tuple:
        lo, hi = sorted((float(self.speed_min_um_s), float(self.speed_max_um_s)))
        return tuple(np.linspace(lo, hi, max(int(self.n_speeds), 1)))


@dataclass
class BeadsSettings(OverlaySettings):
    """The registration that puts the second half onto the first: *Overlay channels*' fields."""
    source: str = param("none", label="registration from",
                        choices=(("none", "none (one colour)"),) + SOURCES,
                        help="a saved registration, beads fitted as two channels, or bead "
                             "movies to fit; none leaves each half where the chip has it")


@dataclass
class TracksSettings:
    """Each colour linked into tracks in its own frames, and the walking test."""
    max_jump_nm: float = param(300.0, label="max jump", unit="nm", min=1.0,
                               help="the farthest a spot moves between its own frames")
    memory: int = param(3, label="memory", unit="frames", min=0,
                        help="own frames a track survives unseen")
    min_length: int = param(5, label="minimum length", min=2,
                            help="localizations in a track; shorter ones get track_id -1")
    min_displacement_nm: float = param(WALK_MIN_DISPLACEMENT_NM, label="walks",
                                       unit="nm", min=0.0,
                                       help="the walking test: at least this far from the first point to the last")
    min_eccentricity: float = param(WALK_MIN_ECCENTRICITY, label="eccentricity",
                                    min=1.0, help="the walking test: spread along the track over "
                                                  "spread across at least this")
    min_progress: float = param(WALK_MIN_PROGRESS, label="steady", min=-1.0, max=1.0,
                                advanced=True,
                                help="the walking test: rank correlation of the place along "
                                     "the track with time at least this")
    max_jump_share: float = param(WALK_MAX_JUMP_SHARE, label="largest jump", min=0.0,
                                  max=1.0, advanced=True,
                                  help="the walking test: the largest step's share of the way at most")


def _detection() -> DetectionSettings:
    return DetectionSettings(cutoff=0.6)


def _fit() -> FitSettings:
    return FitSettings(roisize=7)


@dataclass
class TrackFitSettings:
    """The standard fitters' parts under their names (`fit._Reading`, `_Writing`, `_Finishing`),
    with the detection's cutoff and the fit box set for dim moving spots, and five of its own."""
    source: SourceSettings = field(default_factory=SourceSettings)
    camera: CameraSettings = param(default_factory=CameraSettings, label="microscope",
                                   collapsed=True, kind="microscope")
    # whole chip: one colour; two channels: two colours, one in each half, with beads, the overlay
    # and a colour per localization and track
    channels: ChannelsSettings = param(default_factory=ChannelsSettings, label="channels", collapsed=True)
    excitation: ExcitationSettings = param(default_factory=ExcitationSettings, label="excitation")
    static: StaticLayerSettings = param(default_factory=StaticLayerSettings, label="static layer")
    detection: DetectionSettings = field(default_factory=_detection)
    region: FitRegionSettings = param(default_factory=FitRegionSettings, label="fit region",
                                      collapsed=True)
    model: GaussianModelSettings = field(default_factory=GaussianModelSettings)
    motion: MotionSettings = param(default_factory=MotionSettings, label="motion filter")
    fit: FitSettings = field(default_factory=_fit)
    beads: BeadsSettings = param(default_factory=BeadsSettings, label="beads", collapsed=True)
    tracks: TracksSettings = param(default_factory=TracksSettings, label="tracks")
    output: OutputSettings = field(default_factory=OutputSettings)
    finish: FinishSettings = param(default_factory=FinishSettings, label="after the fit",
                                   collapsed=True)


def options_of(settings: TrackFitSettings):
    """The engine's numbers (`track_fit.TrackOptions`) from the form."""
    from ..track_fit import TrackOptions
    m, s = settings.motion, settings.static
    return TrackOptions(
        excitation=settings.excitation.mode,
        static_half_frames=int(s.half_frames) if s.on else 0, static_every=int(s.every),
        motion=bool(m.on), speeds_um_s=m.speeds(), n_directions=int(m.n_directions),
        threshold=float(m.threshold), usual_cutoff=float(m.usual_cutoff),
        usual_filter={"xy_err_nm": m.usual_xy_err_nm, "logl_rel": m.usual_logl_rel,
                      "sigma_nm": m.usual_sigma_nm},
        loose_filter={"xy_err_nm": m.loose_xy_err_nm, "logl_rel": -np.inf,
                      "sigma_nm": m.loose_sigma_nm},
        near_nm=float(m.near_nm), static_spots=bool(s.spots),
        duplicate_nm=float(s.duplicate_nm))


# ---------------------------------------------------------------------- the linking
def link_colours(locs, own_frame, tracks: TracksSettings,
                 static: Optional["StaticLayerSettings"] = None):
    """``locs`` with ``track_id`` and ``track_length``: each colour (``channel``) linked on its
    own by *Link tracks*' linker, jumps and memory counted in ``own_frame`` -- the half's own
    frames, so a memory of 3 is three frames the half was lit in -- and the number of tracks.

    The static layer's spots (``layer`` 1) are linked apart, by ``static``'s distance and memory
    counted in the static layer's frames (``own_frame // every``), and numbered after the dynamic
    tracks: a stuck molecule is one track over the movie, never joined to a walker's."""
    from ..group import length_column
    from ..locs import Localizations
    from ..mathparse import remember
    from ..tracking.link import link_tracks
    from .link_tracks import WRITTEN
    n = len(locs)
    if not n:
        return locs, 0
    colour = np.asarray(locs["channel"] if "channel" in locs else np.zeros(n), np.int64)
    own_frame = np.asarray(own_frame, np.int64)
    layer = np.asarray(locs["layer"], np.int64) if "layer" in locs else np.zeros(n, np.int64)
    track = np.full(n, -1, np.int64)
    length = np.zeros(n, np.int64)
    dyn = layer == 0
    x, y = np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"])
    if dyn.any():
        track[dyn], length[dyn] = link_tracks(x[dyn], y[dyn], own_frame[dyn],
                                              max_jump_nm=tracks.max_jump_nm,
                                              memory=int(tracks.memory),
                                              min_length=int(tracks.min_length), groups=colour[dyn])
    st = ~dyn
    if st.any():
        s = static or StaticLayerSettings()
        t, ln = link_tracks(x[st], y[st], own_frame[st] // max(int(s.every), 1),
                            max_jump_nm=s.link_nm, memory=int(s.link_memory), min_length=1,
                            groups=colour[st])
        t = np.where(t >= 0, t + int(track.max()) + 1, -1)       # after every dynamic id
        track[st], length[st] = t, ln
    metadata = dict(locs.metadata)
    metadata[WRITTEN] = sorted(set(metadata.get(WRITTEN, [])) | {"track_id"})
    out = Localizations({**locs.columns, "track_id": track,
                         length_column("track_id"): length}, metadata)
    remember(out, "track_id", "", grouped="max")
    remember(out, length_column("track_id"), "", grouped="max")
    if "admitted" in out:
        remember(out, "admitted", "", grouped="max")      # a blink with an admitted fit in it
    for name in ("layer", "lit"):
        if name in out:
            remember(out, name, "", grouped="max")
    return out, int(len(np.unique(track[track >= 0])))


def track_values(locs, frame_time_s: Optional[float], tracks: TracksSettings):
    """``(ids, values)`` of the region table: per track its colour (two colours only), n, first and last frame,
    duration, displacement, speed (a line fitted against time, `traces.line_velocity`),
    eccentricity, the share of admitted fits and the walking test (`traces.walking`)."""
    from .. import traces as T
    r = T.runs(locs["track_id"], locs["frame"])
    x = np.asarray(locs["x_nm"], np.float64)[r.order]
    y = np.asarray(locs["y_nm"], np.float64)[r.order]
    frame = np.asarray(locs["frame"], np.float64)[r.order]
    clock = frame_time_s is not None and frame_time_s > 0
    t = frame * frame_time_s if clock else frame
    st = T.statistics(r, x, y, t)
    walk = T.walking(r, x, y, t, st, tracks.min_displacement_nm, tracks.min_eccentricity,
                     tracks.min_progress, tracks.max_jump_share)
    vx, vy = T.line_velocity(r, x, y, t)
    unit = "s" if clock else "frames"
    admitted = (np.asarray(locs["admitted"], np.float64)[r.order] if "admitted" in locs
                else np.zeros(len(x)))
    values = {}
    if "channel" in locs:                   # two colours: each track's
        colour = np.asarray(locs["channel"], np.float64)[r.order]
        values["channel"] = r.first(colour) if len(r.ids) else np.zeros(0)
    if "layer" in locs:                     # 1: a static-layer spot's track
        values["layer"] = r.first(np.asarray(locs["layer"], np.float64)[r.order]) if len(r.ids) else np.zeros(0)
    values.update({"n_locs": st["n_locs"], "frame_first": r.first(frame) if len(r.ids) else np.zeros(0),
              "frame_last": r.last(frame) if len(r.ids) else np.zeros(0),
              f"duration_{unit}": st["duration"], "displacement_nm": st["displacement_nm"],
              ("speed_nm_s" if clock else "speed_nm_per_frame"): np.hypot(vx, vy),
              "eccentricity": st["eccentricity"],
              "admitted_share": r.sums(admitted) / np.maximum(r.n, 1) if len(r.ids) else np.zeros(0),
              "walking": walk.astype(np.float64)})
    return r.ids, values


# ---------------------------------------------------------------------- the plugin
@register("Localize/Track fit")
class FitTracks(_FitPlugin):
    name = "Fit moving spots"
    description = ("Fit walkers in dense, dim widefield movies of one or two colours: the static "
                   "layer taken out, dim fits kept along the motion filter's paths, two colours' "
                   "halves overlaid by beads, linked into tracks, the tracks as regions.")
    Settings = TrackFitSettings
    cites = (Cite("10.1038/nmeth.1449", "the maximum likelihood fit"),)
    version = "3"
    channel_part = "choice"
    preview_help = ("one frame of each half with the frames the median needs around it: raw, "
                    "static and dynamic layers, the usual (+) and admitted (x) fits, the motion "
                    "score and its paths' points.  A new threshold redraws without a new filter.")

    # ---------------------------------------------------------- the engine
    def model(self, settings, camera):
        return settings.model.model()

    #: bytes a pixel of the movie costs at the engine's peak (`TrackEngine.end`): the frames as
    #: read and joined (2 x 2), as photons (4), each half's static and dynamic layer (2 x 4)
    BYTES_PER_PIXEL = 16

    def preflight(self, ctx: Context, settings):
        """The camera question first; then, since the whole movie is held at once, whether it
        fits in the memory there is -- within the limit when the computer is shared with an
        acquisition (`smappy.resources`) -- rather than swapping the acquisition out."""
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
            need = (max(stop - src.start, 0) * int(np.prod(source.shape))
                    * self.BYTES_PER_PIXEL)
            available = memory()[1]
        except Exception:          # noqa: BLE001 -- an estimate is no reason to refuse a run
            return None
        if not available or need <= available:
            return None
        return (f"This movie needs about {gigabytes(need)} at once, and "
                f"{gigabytes(available)} is available to SMAPpy. Fitting it may slow the "
                "computer down, or an acquisition running beside it.\n\n"
                "Fit a part of it (the source's first and last frame) to need less. Run anyway?")

    def _halves(self, settings, camera, source):
        """``(layout or None, one finder per half)`` -- a `TieredFinder` at detection's cutoff,
        in the drawn region's wrapper when there is one."""
        from ..track_fit import TieredFinder
        from .fit import ChannelRegionFinder, RegionFinder
        base = settings.detection.finder(settings.fit.n_threads)
        region = settings.region
        shapes = list(region.shapes) if region.active() else None
        if settings.channels.two:
            layout = settings.channels.layout_for(camera, source.shape)
            finders = []
            for c in range(layout.n_channels):
                tiered = TieredFinder(base, settings.motion.usual_cutoff)
                finders.append(ChannelRegionFinder(tiered, shapes, layout, c) if shapes else tiered)
            return layout, finders
        tiered = TieredFinder(base, settings.motion.usual_cutoff)
        return None, [RegionFinder(tiered, shapes) if shapes else tiered]

    def engine(self, settings, camera, finder, model, source=None):
        from ..track_fit import TrackEngine
        if source is None:
            source = _open(replace(settings.source, live=False), watch=False)
        layout, finders = self._halves(settings, camera, source)
        frame_ms = getattr(camera, "frame_time_ms", None)
        engine = TrackEngine(camera, finders, model, settings.fit, layout, options_of(settings),
                             frame_time_s=frame_ms / 1000.0 if frame_ms else None,
                             report=getattr(self, "_report", None) or (lambda text: None))
        if layout is not None:
            engine.chip = settings.channels.chip_layout(camera, source.shape)
        self._engine = engine
        return engine

    def provenance(self, camera, finder, model, settings, source) -> dict:
        from . import settings_values
        record = super().provenance(camera, finder, model, settings, source)
        record["track_fit"] = {name: settings_values(getattr(settings, name))
                               for name in ("excitation", "static", "motion", "tracks")}
        return record

    # ---------------------------------------------------------- after the fit
    def finish(self, ctx: Context, settings, locs) -> Finished:
        """The halves overlaid (*beads*), the *after the fit* steps (drift and the like), then
        each colour linked in its own frames."""
        from .. import channel_overlay as co
        from .after_fit import finish_localizations, with_session_merge
        from .overlay_channels import registration_for, with_fitter
        from .registration import registration_plot
        notes, plots = [], {}
        engine = getattr(self, "_engine", None)
        two = "camera_channel" in locs and settings.channels.two
        if engine is not None and engine.said:
            notes.append("own frames: " + ("; ".join(f"colour {c + 1} {s}" for c, s in enumerate(engine.said))
                                           if two else engine.said[0]))
        if two and settings.beads.source != "none" and len(locs):
            beads = with_fitter(settings.beads, settings)
            transform, how, measured, path = registration_for(locs, beads, ctx.report, ctx.stop)
            problem = co.check_layout(locs, transform)
            if problem:
                ctx.warn(problem)
            locs = co.overlay_table(locs, transform, path=path)
            notes.append(f"the second half put onto the first: registration {how}")
            if measured is not None:
                plots["beads"] = registration_plot(measured)
        elif two:
            from ..locs import Localizations
            channel = np.asarray(locs["camera_channel"]).astype(np.int32)
            locs = Localizations({**locs.columns, "channel": channel}, dict(locs.metadata))
            notes.append("no registration (beads: none): each half where the chip has it")
        wanted = replace(settings.finish, overlay=False)
        done = finish_localizations(locs, with_session_merge(wanted, ctx.session), ctx.report,
                                    warn=ctx.warn)
        locs = done.locs
        own = (engine.own_index(locs["frame"], locs["camera_channel"] if "camera_channel" in locs
                                else None)
               if engine is not None and engine.own_frames else np.asarray(locs["frame"]))
        ctx.report("linking")
        locs, n_tracks = link_colours(locs, own, settings.tracks, settings.static)
        if engine is not None and engine.own_frames:
            from ..track_fit import RECORD
            locs.metadata[RECORD] = engine.record()
            dropped = sum(engine.duplicates)
            if engine.record()["static_spots"]:
                n_static = int(np.sum(np.asarray(locs["layer"]) == 1)) if "layer" in locs else 0
                notes.append(f"static layer: {n_static} spots fitted (layer 1), {dropped} dynamic "
                             f"fits dropped as the same molecule")
        t = settings.tracks
        notes.append(f"track_id: {n_tracks} tracks (maximum jump {t.max_jump_nm:g} nm, memory "
                     f"{t.memory} own frames, at least {t.min_length} localizations"
                     + (", each colour on its own)" if two else ")"))
        return Finished(locs, changed=True, notes=done.notes + notes,
                        plots={**done.plots, **plots}, history=done.history, kept=done.kept)

    def run(self, ctx: Context, settings) -> Result:
        from ..region_runs import column_table
        from . import settings_values
        if settings.source.live:
            raise ValueError("Fit moving spots needs the whole movie (a running median over later "
                             "frames): it fits no live acquisition")
        self._report = ctx.report
        try:
            result = super().run(ctx, settings)
        finally:
            self._report = None
        locs = result.locs
        if locs is None or "track_id" not in locs or not len(locs):
            return result
        frame_ms = getattr(self._engine.camera, "frame_time_ms", None)
        ids, values = track_values(locs, frame_ms / 1000.0 if frame_ms else None, settings.tracks)
        step = {"label": LABEL, "plugin": self.path, "version": self.version,
                "parameters": settings_values(settings)}
        table = column_table(locs, "track_id", LABEL, ids, values, step, session=ctx.session)
        lines = [result.text]
        two = "channel" in values
        colour = values["channel"] if two else np.zeros(len(ids))
        static = values["layer"] > 0 if "layer" in values else np.zeros(len(ids), bool)
        walking = (values["walking"] > 0) & ~static
        located = np.asarray(locs["channel"]) if two else np.zeros(len(locs))
        for c in np.unique(colour).astype(int):
            m = colour == c
            n_admitted = int(np.sum((located == c) & (np.asarray(locs["admitted"]) > 0)))
            lines.append((f"colour {c + 1}: " if two else "")
                         + f"{int((m & ~static).sum())} tracks, {int((m & walking).sum())} walk; "
                         f"{n_admitted} admitted fits"
                         + (f"; {int((m & static).sum())} static spots' tracks" if static.any() else ""))
        lines.append(f"the tracks kept as 'per track_id: {LABEL}'")
        speed = values.get("speed_nm_s", values.get("speed_nm_per_frame"))
        plots = {**result.plots, "tracks": Plot(lambda figure: draw_tracks(
            figure, locs, ids, walking, colour, speed, "speed_nm_s" in values), panels=2, size=(10, 4.2))}
        return replace(result, text="\n".join(lines), plots=plots,
                       id_regions={"track_id": {LABEL: table}},
                       data={**result.data, "tracks": len(ids), "walking": int(walking.sum()),
                             "region_values": values})

    # ---------------------------------------------------------- the form
    def describe(self, ctx: Optional[Context], settings) -> FormState:
        from .overlay_channels import shown as overlay_shown
        state = super().describe(ctx, settings)
        state.shown["source.live"] = False
        state.shown["source.live_timeout"] = False
        state.shown["finish.overlay"] = False
        state.shown["finish.overlay_channels"] = False
        two = settings.channels.two
        state.shown["beads"] = two
        beads = settings.beads.source != "none"
        for name, on in overlay_shown(settings.beads).items():
            state.shown[f"beads.{name}"] = beads and on
        state.shown["beads.channels"] = False        # the fitter's own arrangement (`with_fitter`)
        state.titles["beads"] = ("beads: none" if not beads
                                 else f"beads: {dict(SOURCES)[settings.beads.source]}")
        state.active["static.half_frames"] = settings.static.on
        for name in ("every", "spots", "duplicate_nm", "link_nm", "link_memory"):
            state.active[f"static.{name}"] = settings.static.on
        for name in ("duplicate_nm", "link_nm", "link_memory"):
            state.active[f"static.{name}"] = settings.static.on and settings.static.spots
        for name in ("speed_min_um_s", "speed_max_um_s", "n_speeds", "n_directions", "threshold",
                     "near_nm", "loose_xy_err_nm", "loose_sigma_nm"):
            state.active[f"motion.{name}"] = settings.motion.on
        return state

    # ---------------------------------------------------------- the preview
    def preview(self, ctx: Context, settings, frame: int = 0) -> Result:
        """One frame of each half, with the own frames the median needs around it: raw, static
        and dynamic layers, the fits kept (usual +, admitted x) and the motion score with its
        paths' points.  The filter's score is kept for these frames and settings, so a new
        threshold redraws without it."""
        from ..camera import to_photons
        from ..dynamic_layer import brightness, own_frames
        from ..track_fit import fit_half
        src = settings.source
        if not src.path:
            raise ValueError("choose a source file")
        source = _open(replace(src, live=False), watch=False)
        camera = self._camera(settings)
        if camera is None:
            raise ValueError(f"could not read the camera from {src.path}")
        camera.require("conversion", "offset")
        options = options_of(settings)
        n = source.n_frames
        index = preview_index(ctx, frame, n)
        half = options.static_half_frames
        # every other frame may be another half's: twice the own frames, and the filter's window
        span = 2 * (max(half, 8) + 6)
        start, stop = max(index - span, 0), min(index + span + 1, n)
        frames = np.concatenate([b for _, b in source.frames(chunk=stop - start, start=start, stop=stop)])
        engine = self.engine(settings, camera, None, settings.model.model(), source)
        halves = engine.halves(to_photons(frames, camera))
        own, said = own_frames(brightness(halves), options.excitation)
        key = repr((replace(settings, motion=replace(settings.motion, threshold=0.0),
                            output=OutputSettings(), finish=FinishSettings(),
                            tracks=TracksSettings(), beads=BeadsSettings()), index))
        cache = getattr(self, "_preview_cache", None)
        scores = cache[1] if cache is not None and cache[0] == key else {}
        frame_ms = getattr(camera, "frame_time_ms", None) or 0.0
        rows, lines = [], []
        for c, h in enumerate(halves):
            o = own[c]
            k = int(np.argmin(np.abs(o + start - index)))
            lo, hi = max(k - max(half, 8), 0), min(k + max(half, 8) + 1, len(o))
            step = float(np.median(np.diff(o))) if len(o) > 1 else 1.0
            done = fit_half(h[o[lo:hi]], engine.engines[c], engine.finders[c], engine.engines[c].camera,
                            options, step * frame_ms / 1000.0, fit_frames=[k - lo],
                            score=scores.get(c))
            scores[c] = done["score"]
            locs = done["locs"]
            (px, py), _ = camera.pixelsize_nm_or_default
            ox, oy = engine.engines[c].camera.roi_offset        # a whole-chip fit's: on the chip
            x, y = np.asarray(locs["x_nm"]) / px - ox, np.asarray(locs["y_nm"]) / py - oy
            adm = np.asarray(locs["admitted"]) > 0
            pts = done["points"]
            here = pts["t"] == k - lo
            score = None if done["score"] is None else done["score"].score[k - lo]
            rows.append(dict(raw=h[o[k]], static=None if done["static"] is None else done["static"][k - lo],
                             dynamic=done["dynamic"][k - lo], x=x, y=y, admitted=adm,
                             px=pts["x"][here], py=pts["y"][here], score=score,
                             frame=int(o[k] + start)))
            lines.append((f"colour {c + 1}, " if len(halves) > 1 else "") + f"frame {int(o[k] + start)} ({said[c]}): {int((~adm).sum())} usual "
                         f"fits, {int(adm.sum())} admitted, {int(here.sum())} path points")
        self._preview_cache = (key, scores)
        threshold = options.threshold

        def draw(figure) -> None:
            axes = np.asarray(figure.subplots(len(rows), 4, squeeze=False))
            for c, (row, r) in enumerate(zip(axes, rows)):
                vmax = np.percentile(r["raw"], 99.8) or None
                row[0].imshow(r["raw"], cmap="gray", vmax=vmax)
                row[0].set_title((f"colour {c + 1}: " if len(rows) > 1 else "")
                                 + f"raw, frame {r['frame']}", fontsize=9)
                if r["static"] is not None:
                    row[1].imshow(r["static"], cmap="gray", vmax=vmax)
                row[1].set_title("static layer" if r["static"] is not None else "no static layer",
                                 fontsize=9)
                d = r["dynamic"]
                row[2].imshow(d, cmap="gray", vmin=np.percentile(d, 1), vmax=np.percentile(d, 99.8))
                u = ~r["admitted"]
                row[2].plot(r["x"][u], r["y"][u], "+", color="#3b8fd9", ms=7, mew=1.2, ls="none",
                            label="usual")
                row[2].plot(r["x"][~u], r["y"][~u], "x", color="#e0453a", ms=6, mew=1.2, ls="none",
                            label="admitted")
                row[2].set_title("dynamic layer and kept fits", fontsize=9)
                if r["score"] is not None:
                    s = np.where(np.isfinite(r["score"]), r["score"], 0)
                    image = row[3].imshow(s, cmap="magma", vmin=0, vmax=max(2 * threshold, 1))
                    row[3].plot(r["px"], r["py"], "o", mfc="none", color="#2ca02c", ms=8, ls="none")
                    figure.colorbar(image, ax=row[3], fraction=0.046)
                row[3].set_title(f"motion score, paths' points at {threshold:g}", fontsize=9)
                for ax in row:
                    ax.set_xticks([])
                    ax.set_yticks([])

        return Result(text="\n".join(lines), settings=settings,
                      plot=Plot(draw, panels=4 * len(rows), size=(14, 3.6 * len(rows))),
                      data={"frame": index, "halves": rows})


def draw_tracks(figure, locs, ids, walking, colour, speed, clock: bool) -> None:
    """The walking tracks over the field, coloured by colour; and their speeds."""
    from matplotlib.collections import LineCollection
    a, b = figure.subplots(1, 2)
    track = np.asarray(locs["track_id"])
    order = np.lexsort((np.asarray(locs["frame"]), track))
    x = np.asarray(locs["x_nm"])[order] / 1000
    y = np.asarray(locs["y_nm"])[order] / 1000
    tr = track[order]
    walkers = set(np.asarray(ids)[walking].tolist())
    hues = ("#3b8fd9", "#e0453a")
    for c in np.unique(colour).astype(int):
        mine = set(np.asarray(ids)[walking & (colour == c)].tolist())
        segs = []
        for t in mine:
            m = tr == t
            segs.append(np.c_[x[m], y[m]])
        if segs:
            a.add_collection(LineCollection(segs, colors=hues[c % 2], linewidths=1.0,
                                            label=f"colour {c + 1}"))
        mine_speed = speed[walking & (colour == c)]
        b.hist(mine_speed[np.isfinite(mine_speed)], bins=30, histtype="step", color=hues[c % 2],
               label=f"colour {c + 1}")
    a.autoscale()
    a.set_aspect("equal")
    a.invert_yaxis()
    a.set(xlabel="x (um)", ylabel="y (um)", title=f"{len(walkers)} walking tracks")
    b.set(xlabel="speed (nm/s)" if clock else "speed (nm/frame)", ylabel="tracks",
          title="walkers' speeds")
    if len(np.unique(colour)) > 1:
        b.legend(fontsize=8)
