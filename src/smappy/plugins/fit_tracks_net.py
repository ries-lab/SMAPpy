"""*Fit moving spots (network)*: moving molecules -- kinesin walking on microtubules, molecules diffusing or stuck --
localized and linked by a network trained with moving molecules (netfit with track outputs; docs/tracking-network-
plan.md).  Beside *Fit moving spots*, not an option of it or of the DECODE fitter, which stay as they are (Jonas,
2026-12-01: new plugins in the Tracking tab, the general ones not burdened).

What the network adds over *Fit moving spots*' Gaussian fit and nearest-neighbour linking, on the kinesin
simulations and movie 6 (docs/decode/tracks-plan.md, docs/tracking-network-plan.md section 5): about three times
the localizations, each with where its molecule was in the frame before (an offset with its sigma) and its motion
state (still, walking, diffusing); linking by those offsets keeps a walker's own predicted place apart from its
neighbours in dim, crowded movies, and the state keeps stuck molecules and pauses out of chance walks.

The steps (`smappy.track_net`): per half, in its own frames, the half's network (one model, or one per colour);
the halves overlaid by beads (*Overlay channels*' registration, as *Fit moving spots*); *after the fit*'s steps;
each colour linked in two layers by the offsets, the still layer apart with its own memory, then cut at jumps
and walking turns; the tracks a region table of ``track_id``.  The same outputs as *Fit moving spots* -- so
*Classify tracks*, *Track view* and *Tracking summary* work unchanged -- plus the cue columns, which *Classify
tracks* reads as its *network state* and *Link tracks* as its *predicted offsets* linker.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from ..traces import (
    WALK_MAX_JUMP_SHARE,
    WALK_MIN_DISPLACEMENT_NM,
    WALK_MIN_ECCENTRICITY,
    WALK_MIN_PROGRESS,
)
from . import Cite, Context, FormState, Plot, Result, param, register
from ..track_net import LINKERS
from .after_fit import Finished
from .fit import (
    CameraSettings,
    ChannelsSettings,
    FinishSettings,
    OutputSettings,
    SourceSettings,
    _open,
    preview_index,
)
from .fit_decode import DEVICES
from .fit_tracks import LABEL as FMS_LABEL
from .fit_tracks import (
    BeadsSettings,
    ExcitationSettings,
    FitTracks,
    draw_tracks,
    track_values,
)

#: the region table's name, under ``track_id``
LABEL = "Fit moving spots (network)"
MODEL_FILTER = "SMAPpy's tracking models (*.safetensors);;All files (*)"
assert LABEL != FMS_LABEL
#: a model field left empty is *auto*: the half's own shipped tier (`TierChooser`, `track_net.choose_tier`), shown
#: in grey inside the field and offered at the top of its menu as every path field on auto is (`gui.params`);
#: the word itself, as the field held it on 2026-12-03, is read the same
AUTO = "auto"
AUTO_HINT = "auto: the shipped model for this half's brightness and background"


def is_auto(path) -> bool:
    return not path or path == AUTO


class TierChooser:
    """*trained model* on *auto*: the shipped tracking models (`shipped_models`, kind ``tracking``), each half
    given the one its own frames call for (`track_net.half_levels`, `choose_tier`) when the engine reaches it.
    Every tier is downloaded and loaded when the fit starts -- three models of 10 MB, once -- so a choice costs
    nothing but the measurement.  ``device``, ``threshold``, ``window`` and ``metadata`` as a `Predictor`'s, for
    the record and the preview."""

    def __init__(self, entries, predictors):
        self.entries, self.predictors = list(entries), list(predictors)
        first = self.predictors[0]
        self.device, self.threshold, self.metadata = first.device, first.threshold, {}
        self.window = max(p.window for p in self.predictors)

    def choose(self, stack):
        from ..track_net import choose_tier, half_levels
        tiers = [e["trained_for"] for e in self.entries]
        k, said = choose_tier(half_levels(stack), tiers)
        return self.predictors[k], f"model shipped: {self.entries[k]['name']}, {said}"


def tracking_tiers() -> list:
    """The registry's tracking models with the ranges a choice reads (`shipped_models.entries`)."""
    from .. import shipped_models
    return [e for e in shipped_models.entries("tracking")
            if (e.get("trained_for") or {}).get("photons") and (e.get("trained_for") or {}).get("background")]


@dataclass
class NetModelSettings:
    """The trained networks: one, or one per colour."""
    path: str = param("", label="trained model", kind="open_file", file_filter=MODEL_FILTER,
                      help="empty: auto, the shipped model for the (first) half's brightness and background; or "
                           "a model trained with moving molecules (Train a model..., molecules move), or a "
                           "shipped one from the menu, downloaded at the first run")
    path_2: str = param("", label="second colour's", kind="open_file", file_filter=MODEL_FILTER,
                        help="the model for the split camera's second half, trained for its dye; empty: auto, "
                             "the shipped model for that half's own brightness and background")
    threshold: float = param(0.5, label="threshold", min=0.01, max=0.99, advanced=True,
                             help="the detection probability a localization must reach")
    device: str = param("auto", label="device", choices=DEVICES, advanced=True,
                        help="where the network runs; auto: a GPU if there is one")
    batch: int = param(0, label="frames per batch", min=0, advanced=True,
                       help="frames through the network at once; 0: as many as half the GPU's free memory holds")


@dataclass
class NetTracksSettings:
    """How the localizations are linked by their offsets, cut, and what counts as a walk in the region table."""
    linker: str = param("states", label="linker", choices=LINKERS,
                        help="states: one layer, each track's motion state carried, run forwards and backwards "
                             "and the links both make kept; offsets: the still and the moving localizations "
                             "linked apart by the offsets alone")
    track_memory: int = param(2, label="track memory", unit="frames", min=0,
                              help="the most own frames (the frames its colour was lit in) from a moving track's "
                                   "last localization to its next: 1 links consecutive ones, 2 bridges one missed")
    still_track_memory: int = param(2, label="still track memory", unit="frames", min=0, advanced=True,
                                    help="the same for a track whose state is still")
    link_cost: float = param(3.0, label="link cost", min=0.5, advanced=True,
                             help="no link costing more: minus the log of the states' density at the candidate, "
                                  "per pixel squared")
    layers: bool = param(True, label="still ones apart",
                         help="link the localizations the network calls still apart from the moving ones; off "
                              "for slow diffusers, which the network often calls still")
    max_still: float = param(0.4, label="still above", min=0.0, max=1.0, advanced=True,
                             help="the still probability above which a localization is in the still layer")
    memory: int = param(1, label="memory", unit="frames", min=0,
                        help="own frames (the frames its colour was lit in) a moving track may skip")
    still_memory: int = param(10, label="still memory", unit="frames", min=0,
                              help="own frames a still track may skip")
    gate: float = param(3.0, label="gate", unit="sigmas", min=0.5, advanced=True,
                        help="no link further from where the offset puts the molecule than this many of its sigmas")
    still_gate: float = param(5.0, label="still gate", unit="sigmas", min=0.5, advanced=True,
                              help="the still layer's gate")
    cut: bool = param(True, label="cut at jumps and turns",
                      help="cut a track where it jumps (not between diffusing localizations) and where a walk "
                           "turns sharply")
    min_displacement_nm: float = param(WALK_MIN_DISPLACEMENT_NM, label="walks", unit="nm", min=0.0, advanced=True,
                                       help="the region table's walking test: at least this far from start to end")
    min_eccentricity: float = param(WALK_MIN_ECCENTRICITY, label="eccentricity", min=1.0, advanced=True,
                                    help="the walking test: the track's long axis this many times its short one")
    min_progress: float = param(WALK_MIN_PROGRESS, label="steady", min=-1.0, max=1.0, advanced=True,
                                help="the walking test: the steps' correlation along the track")
    max_jump_share: float = param(WALK_MAX_JUMP_SHARE, label="largest jump", min=0.0, max=1.0, advanced=True,
                                  help="the walking test: the largest step at most this share of the displacement")

    def options(self):
        from ..track_net import link_options
        return link_options(self, self.memory)


@dataclass
class NetTrackFitSettings:
    """The fitters' reading, microscope, channels and writing parts by name; the network in place of detection
    and the fit; *Fit moving spots*' excitation and beads."""
    source: SourceSettings = field(default_factory=SourceSettings)
    camera: CameraSettings = param(default_factory=CameraSettings, label="microscope",
                                   collapsed=True, kind="microscope")
    channels: ChannelsSettings = param(default_factory=ChannelsSettings, label="channels", collapsed=True)
    excitation: ExcitationSettings = param(default_factory=ExcitationSettings, label="excitation")
    model: NetModelSettings = param(default_factory=NetModelSettings, label="model")
    beads: BeadsSettings = param(default_factory=BeadsSettings, label="beads", collapsed=True)
    tracks: NetTracksSettings = param(default_factory=NetTracksSettings, label="tracks")
    output: OutputSettings = field(default_factory=OutputSettings)
    finish: FinishSettings = param(default_factory=FinishSettings, label="after the fit", collapsed=True)


def tracking_model_problem(path) -> Optional[str]:
    """Why a model file is no tracking model (None: it is one), read from its header without torch."""
    if is_auto(path):
        return None if tracking_tiers() else ("this SMAPpy lists no shipped tracking models: choose a trained "
                                              "model")
    from .. import shipped_models
    if shipped_models.is_shipped(path):
        # judged by the registry (its kind), not the file: it may not be downloaded yet (`shipped_models.fetch`)
        try:
            e = shipped_models.entry(path)
        except ValueError as error:
            return str(error)
        return None if e.get("kind") == "tracking" else f"{path} is no tracking model (kind {e.get('kind')})"
    try:
        from ..training import model_file
        meta = model_file.read_metadata(path)
    except Exception as error:
        return f"cannot read {path}: {error}"
    track = ((((meta.get("settings") or {}).get("parts") or {}).get("backbone") or {}).get("settings") or {}) \
        .get("track") or {}
    if not track.get("offsets"):
        return (f"{path} was trained without moving molecules: it predicts no offsets to link by -- train one "
                f"with molecules move on, or fit with Fit moving spots or DECODE")
    # the names of `netfit.network.PRUNED_TRACK`, not imported: that module loads torch
    pruned = sorted(k for k in ("presence", "lag2", "anchor") if track.get(k))
    if pruned:
        return (f"{path} is a model of the tracks pilot, with {', '.join(pruned)}, outputs no longer read: train "
                f"one again in the training window")
    return None


@register("Localize/Track fit network")
class FitTracksNet(FitTracks):
    name = "Fit moving spots (network)"
    description = ("Localize and link moving molecules with a network trained on moving molecules: offsets to "
                   "the frame before and each localization's motion state, linked in two layers, cut at jumps "
                   "and walking turns, the halves overlaid by beads, the tracks as regions.")
    Settings = NetTrackFitSettings
    cites = (Cite("10.1038/s41592-021-01236-x", "the network it descends from (DECODE)"),)
    version = "4"            # 2: a Gaussian model's widths in the data's pixels (`gaussian_psf.as_widths`)
    # 4: linked by the motion states, forwards and backwards (`tracking.states.link_states_both`)
    #                          3: *auto*, the shipped tier each half's levels call for, by default
    channel_part = "choice"
    network = True
    part_windows = (("model", "Train a model...", "decode training"),
                    ("model", "Training hosts...", "training hosts"))
    preview_help = ("a few own frames of each half through the network: one frame with its localizations "
                    "coloured by motion state (still, walking, diffusing) and an arrow to where each was the "
                    "frame before.  Nothing is saved and the session is not touched.")

    # ---------------------------------------------------------- the engine
    def region_finder(self, settings, camera=None):
        return None                       # the network finds the molecules

    def model(self, settings, camera):
        from .fit_decode import NO_TORCH, model_file, torch_here
        if not torch_here():
            raise ValueError(NO_TORCH)
        from ..netfit.predict import Predictor
        device = None if settings.model.device == "auto" else settings.model.device
        predictors = []
        from .. import shipped_models
        report = getattr(self, "_report", None)

        def load(path):
            # a shipped model downloaded here the first time (`shipped_models`), its file thereafter
            return Predictor(model_file(shipped_models.resolve(path, report)), device,
                             threshold=settings.model.threshold, batch=settings.model.batch)
        chooser = None
        # one field per half -- the second only on two channels -- each empty for its own shipped tier
        for path in (settings.model.path, settings.model.path_2)[:2 if settings.channels.two else 1]:
            problem = tracking_model_problem(path)
            if problem:
                raise ValueError(problem)
            if is_auto(path):
                if chooser is None:
                    tiers = tracking_tiers()
                    chooser = TierChooser(tiers, [load(shipped_models.token(e["name"])) for e in tiers])
                predictors.append(chooser)
            else:
                predictors.append(load(path))
        return predictors

    def engine(self, settings, camera, finder, model, source=None):
        from ..track_net import NetTrackEngine
        if source is None:
            source = _open(replace(settings.source, live=False), watch=False)
        layout = settings.channels.layout_for(camera, source.shape) if settings.channels.two else None
        frame_ms = getattr(camera, "frame_time_ms", None)
        engine = NetTrackEngine(camera, model, layout, settings.excitation.mode,
                                frame_time_s=frame_ms / 1000.0 if frame_ms else None,
                                report=getattr(self, "_report", None) or (lambda text: None))
        if layout is not None:
            engine.chip = settings.channels.chip_layout(camera, source.shape)
        self._engine = engine
        return engine

    def provenance(self, camera, finder, model, settings, source) -> dict:
        from ..pipeline import _version
        from . import settings_values
        return {"source": str(source) if source is not None else None, "camera": camera.to_dict(),
                "network_tracks": {"models": [str(settings.model.path or AUTO), str(settings.model.path_2 or AUTO)],
                                   "device": model[0].device, "threshold": model[0].threshold,
                                   "window": model[0].window,
                                   "calibration": model[0].metadata.get("calibration_source")},
                "track_fit": {name: settings_values(getattr(settings, name))
                              for name in ("excitation", "model", "tracks")},
                "smappy_version": _version()}

    # ---------------------------------------------------------- after the fit
    def finish(self, ctx: Context, settings, locs) -> Finished:
        """The halves overlaid (*beads*), the *after the fit* steps, then each colour linked by its offsets in
        its own frames (`track_net.link_table`)."""
        from .. import channel_overlay as co
        from ..locs import Localizations
        from ..track_fit import RECORD
        from ..track_net import link_table, moved_with_offsets
        from .after_fit import finish_localizations, with_session_merge
        from .overlay_channels import registration_for, with_fitter
        from .registration import registration_plot
        notes, plots = [], {}
        engine = getattr(self, "_engine", None)
        if not locs.columns or not len(locs):
            return Finished(locs, changed=False, notes=["no localizations"], plots={}, history=[])
        two = "camera_channel" in locs and settings.channels.two
        if engine is not None and engine.chosen:
            notes += [(f"colour {c + 1}: " if two else "") + said for c, said in engine.chosen]
        if engine is not None and engine.said:
            notes.append("own frames: " + ("; ".join(f"colour {c + 1} {s}" for c, s in enumerate(engine.said))
                                           if two else engine.said[0]))
        if two and settings.beads.source != "none" and len(locs):
            beads = with_fitter(settings.beads, settings)
            transform, how, measured, path = registration_for(locs, beads, ctx.report, ctx.stop)
            problem = co.check_layout(locs, transform)
            if problem:
                ctx.warn(problem)
            (bx, by), _ = engine.camera.pixelsize_nm_or_default
            locs = moved_with_offsets(locs, lambda t: co.overlay_table(t, transform, path=path),
                                      float(np.sqrt(bx * by)))
            notes.append(f"the second half put onto the first: registration {how}")
            if measured is not None:
                plots["beads"] = registration_plot(measured)
        elif two:
            channel = np.asarray(locs["camera_channel"]).astype(np.int32)
            locs = Localizations({**locs.columns, "channel": channel}, dict(locs.metadata))
            notes.append("no registration (beads: none): each half where the chip has it")
        wanted = replace(settings.finish, overlay=False)
        done = finish_localizations(locs, with_session_merge(wanted, ctx.session), ctx.report,
                                    warn=ctx.warn)
        locs = done.locs
        own = (engine.own_index(locs["frame"], locs["camera_channel"] if "camera_channel" in locs else None)
               if engine is not None and engine.own_frames else np.asarray(locs["frame"]))
        ctx.report("linking")
        (px, py), _ = engine.camera.pixelsize_nm_or_default if engine is not None else ((100.0, 100.0), True)
        locs, n_tracks = link_table(locs, own, settings.tracks.options(), float(np.sqrt(px * py)))
        if engine is not None and engine.own_frames:
            locs.metadata[RECORD] = engine.record()
        if engine is not None and engine.chosen:
            # which shipped model each half was fitted with on *auto*, and the levels it was chosen for
            locs.metadata["network_tracks_models"] = [{"half": c, "said": said} for c, said in engine.chosen]
        t = settings.tracks
        notes.append(f"track_id: {n_tracks} tracks (offsets within {t.gate:g} sigmas, memory {t.memory} own "
                     f"frames" + (f"; still localizations apart, memory {t.still_memory}" if t.layers else "")
                     + ("; cut at jumps and walking turns" if t.cut else "")
                     + (", each colour on its own)" if two else ")"))
        return Finished(locs, changed=True, notes=done.notes + notes, plots={**done.plots, **plots},
                        history=done.history)

    def run(self, ctx: Context, settings) -> Result:
        from ..region_runs import column_table
        from . import settings_values
        if settings.source.live:
            raise ValueError("Fit moving spots (network) reads each half's own frames from the whole movie: it "
                             "fits no live acquisition")
        self._report = ctx.report
        try:
            result = super(FitTracks, self).run(ctx, settings)
        finally:
            self._report = None
        locs = result.locs
        if locs is None or "track_id" not in locs or not len(locs):
            return result
        frame_ms = getattr(self._engine.camera, "frame_time_ms", None)
        ids, values = track_values(locs, frame_ms / 1000.0 if frame_ms else None, settings.tracks)
        values.update(track_states(locs, ids))
        step = {"label": LABEL, "plugin": self.path, "version": self.version,
                "parameters": settings_values(settings)}
        table = column_table(locs, "track_id", LABEL, ids, values, step, session=ctx.session)
        two = "channel" in values
        colour = values["channel"] if two else np.zeros(len(ids))
        still = values["layer"] > 0 if "layer" in values else np.zeros(len(ids), bool)
        walking = (values["walking"] > 0) & ~still
        lines = [result.text]
        for c in np.unique(colour).astype(int):
            m = colour == c
            lines.append((f"colour {c + 1}: " if two else "")
                         + f"{int((m & ~still).sum())} moving tracks, {int((m & walking).sum())} walk; "
                         f"{int((m & still).sum())} still tracks")
        lines.append(f"the tracks kept as 'per track_id: {LABEL}'")
        speed = values.get("speed_nm_s", values.get("speed_nm_per_frame"))
        plots = {**result.plots, "tracks": Plot(lambda figure: draw_tracks(
            figure, locs, ids, walking, colour, speed, "speed_nm_s" in values), panels=2, size=(10, 4.2))}
        return replace(result, text="\n".join(lines), plots=plots, id_regions={"track_id": {LABEL: table}},
                       data={**result.data, "tracks": len(ids), "walking": int(walking.sum()),
                             "region_values": values})

    # ---------------------------------------------------------- the form
    def describe(self, ctx: Optional[Context], settings) -> FormState:
        from .fit import _FitPlugin
        state = _FitPlugin.describe(self, ctx, settings)
        state.shown["source.live"] = False
        state.shown["source.live_timeout"] = False
        state.shown["finish.overlay"] = False
        state.shown["finish.overlay_channels"] = False
        from .overlay_channels import SOURCES
        from .overlay_channels import shown as overlay_shown
        two = settings.channels.two
        state.shown["beads"] = two
        state.shown["model.path_2"] = two
        beads = settings.beads.source != "none"
        for name, on in overlay_shown(settings.beads).items():
            state.shown[f"beads.{name}"] = beads and on
        state.shown["beads.channels"] = False
        state.titles["beads"] = ("beads: none" if not beads else f"beads: {dict(SOURCES)[settings.beads.source]}")
        from ..track_net import linker_shown
        for name, on in linker_shown(settings.tracks).items():
            state.shown[f"tracks.{name}"] = on
        for name in ("still_memory", "max_still", "still_gate"):
            state.active[f"tracks.{name}"] = settings.tracks.layers
        # the shipped tracking models in both fields' menus, downloaded at the first run (`shipped_models`)
        from .. import shipped_models
        offered = shipped_models.choices("tracking")
        if offered:
            # the menu puts auto, the empty field, above them, worded as the grey text inside it
            state.choices["model.path"] = offered
            state.choices["model.path_2"] = offered
        state.hints["model.path"] = AUTO_HINT if two else "auto: the shipped model for the data's brightness and background"
        state.hints["model.path_2"] = AUTO_HINT
        if not is_auto(settings.model.path) and state.notice is None:
            from . import Notice
            problem = tracking_model_problem(settings.model.path)
            if problem:
                state.notice = Notice(problem)
        return state

    # ---------------------------------------------------------- the preview
    def preview(self, ctx: Context, settings, frame: int = 0) -> Result:
        """A few own frames of each half around ``frame`` through the networks: the frame's localizations,
        coloured by state, with an arrow to where each was in the own frame before."""
        src = settings.source
        if not src.path:
            raise ValueError("choose a source file")
        source = _open(replace(src, live=False), watch=False)
        camera = self._camera(settings)
        if camera is None:
            raise ValueError(f"could not read the camera from {src.path}")
        camera.require("conversion", "offset")
        predictors = self.model(settings, camera)
        n = source.n_frames
        index = preview_index(ctx, frame, n)
        span = 4 * (max(p.window for p in predictors) + 3)
        start, stop = max(index - span, 0), min(index + span + 1, n)
        frames = np.concatenate([b for _, b in source.frames(chunk=stop - start, start=start, stop=stop)])
        engine = self.engine(settings, camera, None, predictors, source)
        engine.push(frames, start)
        locs = engine.end()
        from ..camera import to_photons
        halves = engine.halves(to_photons(frames, camera))
        (px, py), _ = camera.pixelsize_nm_or_default
        roi = np.array(camera.roi_offset, float)
        rows, lines = [], []
        for c, h in enumerate(halves):
            o = engine.own_frames[c] - start
            k = int(np.argmin(np.abs(o + start - index)))
            f = int(o[k] + start)
            if locs is not None and len(locs):
                here = np.asarray(locs["frame"]) == f
                if "camera_channel" in locs:
                    here &= np.asarray(locs["camera_channel"]) == c
                sel = locs[here]
            else:
                sel = None
            if sel is not None and len(sel):
                xy = np.c_[np.asarray(sel["x_nm"]) / px, np.asarray(sel["y_nm"]) / py] - roi
                off = np.c_[np.asarray(sel["off_dx_px"]), np.asarray(sel["off_dy_px"])]
                if engine.layout is not None:          # frame pixels back onto the half's own; offsets drawn flipped
                    xy = _on_half(engine.layout, c, xy)
                state = np.argmax(np.nan_to_num(np.c_[sel["p_still"], sel["p_walk"], sel["p_diff"]]), 1)
            else:
                xy, off, state = np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, int)
            rows.append(dict(raw=h[int(o[k])], xy=xy, off=off, state=state, frame=f,
                             flip=engine.layout.flips[c] if engine.layout is not None else (False, False)))
            counts = np.bincount(state, minlength=3)
            lines.append((f"colour {c + 1}, " if len(halves) > 1 else "")
                         + f"frame {f}: {len(state)} localizations ({counts[0]} still, {counts[1]} walking, "
                         f"{counts[2]} diffusing)")
        hues = ("#808080", "#e0453a", "#3b8fd9")

        def draw(figure) -> None:
            axes = np.atleast_1d(figure.subplots(1, len(rows)))
            for c, (ax, r) in enumerate(zip(axes, rows)):
                ax.imshow(r["raw"], cmap="gray", vmax=np.percentile(r["raw"], 99.8) or None)
                fx = -1.0 if r["flip"][0] else 1.0
                fy = -1.0 if r["flip"][1] else 1.0
                for s, name in enumerate(("still", "walking", "diffusing")):
                    m = r["state"] == s
                    ax.plot(r["xy"][m, 0], r["xy"][m, 1], "o", mfc="none", color=hues[s], ms=7, ls="none",
                            label=name)
                    if m.any():
                        ax.quiver(r["xy"][m, 0], r["xy"][m, 1], fx * r["off"][m, 0], fy * r["off"][m, 1],
                                  color=hues[s], angles="xy", scale_units="xy", scale=1, width=0.004)
                ax.set_title((f"colour {c + 1}: " if len(rows) > 1 else "") + f"frame {r['frame']}", fontsize=9)
                ax.set_xticks([])
                ax.set_yticks([])
            axes[0].legend(fontsize=8, loc="upper right")

        return Result(text="\n".join(lines), settings=settings,
                      plot=Plot(draw, panels=len(rows), size=(6 * len(rows), 5)), data={"frame": index})


def _on_half(layout, c: int, xy) -> np.ndarray:
    """Frame pixels back onto channel ``c``'s own pixels (`ChannelLayout.on_frame` undone)."""
    xy = np.asarray(xy, float).reshape(-1, 2) - layout.regions[c][:2]
    x0, y0, w, h = layout.regions[c]
    fx, fy = layout.flips[c]
    if fx:
        xy[:, 0] = w - 1 - xy[:, 0]
    if fy:
        xy[:, 1] = h - 1 - xy[:, 1]
    return xy


def track_states(locs, ids) -> dict:
    """Per track the mean of the network's state probabilities, ``p_still_mean``, ``p_walk_mean``,
    ``p_diff_mean`` -- what *Classify tracks*' *network state* gates and promotes by."""
    track = np.asarray(locs["track_id"])
    out = {}
    ids = np.asarray(ids)
    pos = np.searchsorted(ids, track)
    ok = (track >= 0) & (pos < len(ids))
    ok[ok] &= ids[pos[ok]] == track[ok]
    n = np.bincount(pos[ok], minlength=len(ids)).astype(float)
    for name in ("p_still", "p_walk", "p_diff"):
        if name not in locs:
            continue
        v = np.nan_to_num(np.asarray(locs[name], float))
        out[f"{name}_mean"] = np.bincount(pos[ok], weights=v[ok], minlength=len(ids)) / np.maximum(n, 1)
    return out
