"""*After the fit*: what is run over a finished table, as one step.

Every fitter has an *after the fit* part with these settings, and runs them
once its last frame is in, before the table is saved; the same settings are
this plugin, which runs them on the session's table -- the fitter's button
*Run these now*, for a fit that finished without them, or a chain.

What a finished fit wants depends on what was fitted, so the steps are fixed
rather than a chain of anything, each shown only where it applies, its
settings only while it is chosen:

* *pixel equalisation* -- a network's pull toward the camera's pixels
  taken out of the picture (`pixel_equalisation.py`): shown only for a
  network's fit (DECODE), and first of all, since the place within a pixel
  is the camera's only for positions as they were fitted.  Its shifts are
  kept as columns, so it stays revertible after everything below.
* *field correction* -- the bias of a fit with the centre spline of a
  field-dependent calibration subtracted (`field_correction.py`): shown only
  where the calibration has a field, and first, since it reads the fitted
  chip position and z before anything moves them.  Ticked in Spline 3D, it
  makes that fit use the centre spline instead of the node splines.
* *astigmatic z* -- z from the widths of an elliptical Gaussian fit
  (`astigmatic_z.py`).  First, so that a drift correction after it can
  correct z too.
* *4Pi z* -- z from a 4Pi fit's interference phase (`fourpi_z.py`), first
  for the same reason.
* *overlay channels* -- a split camera's second half moved onto the first by
  a registration from beads, for two dyes each seen in one half
  (`overlay_channels.py`).  Before the drift: the drift is the sample's, the
  same in both halves, and is best measured on the overlaid table.
* *drift correction* -- none, RCC or COMET (`drift_rcc.py`, `drift_comet.py`).
* *assign colours* -- a channel per localization from its photon ratio, for
  a two-colour fit (`assign_colors.py`).  Last of the three: the correction
  moves positions and the assignment reads photons, so the order changes
  neither answer, but a colour histogram is what one looks at next.
* *then run chain* -- any saved chain, for whatever else the lab does to
  every fit.  A chain that fits is refused: it would fit again.

Each is the shipped plugin with its own settings -- the same code the
Analysis tab runs, so a fit that finishes itself and a table finished by
hand afterwards give the same numbers.  What each step's `keep` hands over
goes with the result (`Finished.kept`) and into the fitted file: the
streamed raw fit is rewritten as the finished table, and the drift curve is
then the only record of what was subtracted.

A step whose input the table does not have is passed over, not failed:
colours on a one-colour fit, z on widths that were never fitted.  That is
what lets one part serve every fitter, and the form hides those steps where
they cannot apply (`shown`).  A step that runs and fails is a note and
nothing more: these run after a fit, and a colour histogram with one mode or
a drift estimate on too few localizations must cost its own step, not the
twenty minutes that produced the table.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass, replace
from datetime import datetime
from typing import Any, Dict, List, Optional

from ..drift import DriftSettings
from ..locs import Localizations
from ..rcc import RCCSettings
from . import Context, FormState, Plugin, Result, param, register
from .assign_colors import AssignColorSettings
from .field_correction import FieldCorrectionSettings
from .astigmatic_z import WIDTHS, AstigmaticZSettings
from .fourpi_z import NEEDS as PHASE, FourPiZSettings
from .overlay_channels import OverlaySettings
from .pixel_equalisation import PixelEqualisationSettings

CHAIN_FILTER = "Chains (*.chain.yaml);;All files (*)"


@dataclass
class AfterFitSettings:
    """The steps in the order they run; each step's settings follow its switch."""
    pixel_equalisation: bool = param(False, label="pixel equalisation",
                                     help="flatten where the localizations sit within their camera "
                                          "pixels, the grid a network draws into the image; cosmetic, "
                                          "and revertible (Analysis/After fit/Pixel equalisation)")
    equalisation: PixelEqualisationSettings = param(default_factory=PixelEqualisationSettings,
                                                    label="pixel equalisation settings",
                                                    collapsed=True)
    field_correction: bool = param(False, label="field correction",
                                   help="fit with the calibration's centre spline and subtract the "
                                        "field's bias afterwards, measured from its field at the "
                                        "table's brightness (Analysis/After fit/Field correction)")
    correction: FieldCorrectionSettings = param(default_factory=FieldCorrectionSettings,
                                                label="field correction settings", collapsed=True)
    astigmatic_z: bool = param(False, label="astigmatic z",
                               help="z from the widths of the elliptical Gaussian, before any "
                                    "drift correction so that it can correct z "
                                    "(Analysis/After fit/Astigmatic z)")
    astigmatic: AstigmaticZSettings = param(default_factory=AstigmaticZSettings,
                                            label="z calibration", collapsed=True)
    fourpi_z: bool = param(True, label="4Pi z",
                           help="z from the interference phase of a 4Pi fit, unwrapped by its "
                                "envelope z (Analysis/After fit/4Pi z)")
    fourpi: FourPiZSettings = param(default_factory=FourPiZSettings, label="4Pi phase",
                                    collapsed=True)
    overlay: bool = param(False, label="overlay channels",
                          help="move the second half of a two-channel fit onto the first, by "
                               "beads; channel is the half (Analysis/After fit/Overlay channels)")
    overlay_channels: OverlaySettings = param(default_factory=OverlaySettings,
                                              label="channel overlay", collapsed=True)
    drift: str = param("none", label="drift correction",
                       choices=(("none", "none"), ("rcc", "RCC"), ("comet", "COMET")),
                       help="estimate the drift from the finished table and subtract it from "
                            "every localization.  Off by default: it is minutes of work on a "
                            "dataset it cannot see beforehand")
    rcc: RCCSettings = param(default_factory=RCCSettings, label="RCC drift",
                             collapsed=True)
    comet: DriftSettings = param(default_factory=DriftSettings, label="COMET drift",
                                 collapsed=True)
    assign_colors: bool = param(True, label="assign colours",
                                help="split the localizations by their photon ratio and "
                                     "write `channel` (Analysis/After fit/Assign colours)")
    colors: AssignColorSettings = param(default_factory=AssignColorSettings,
                                        label="colour assignment", collapsed=True)
    chain: str = param("", label="then chain", kind="open_file", file_filter=CHAIN_FILTER,
                       help="a saved chain run last, on the finished table; empty: none")

    def steps(self) -> List[tuple]:
        """``(plugin, settings)`` in the order they run; empty for none.

        The plugins are imported here rather than at the top of the module:
        their settings are needed to declare the fields above, the plugins
        themselves not until somebody runs one.
        """
        out = []
        if self.pixel_equalisation:
            from .pixel_equalisation import PixelEqualisation
            # always a correction here: a fresh fit has nothing to revert
            out.append((PixelEqualisation(), replace(self.equalisation, action="correct")))
        if self.field_correction:
            from .field_correction import CorrectField
            out.append((CorrectField(), self.correction))
        if self.astigmatic_z:
            from .astigmatic_z import AstigmaticZ
            out.append((AstigmaticZ(), self.astigmatic))
        if self.fourpi_z:
            from .fourpi_z import FourPiZ
            out.append((FourPiZ(), self.fourpi))
        if self.overlay:
            from .overlay_channels import OverlayChannels
            out.append((OverlayChannels(), self.overlay_channels))
        if self.drift == "rcc":
            from .drift_rcc import RCCDrift
            out.append((RCCDrift(), self.rcc))
        elif self.drift == "comet":
            from .drift_comet import CometDrift
            out.append((CometDrift(), self.comet))
        if self.assign_colors:
            from .assign_colors import AssignColors
            out.append((AssignColors(), self.colors))
        if self.chain:
            cls = chain_plugin(self.chain)
            out.append((cls(), cls.Settings()))
        return out

    def summary(self, two_channel: bool = True, widths: bool = True,
                phase: bool = False, split: bool = False, field: bool = False,
                network: bool = False) -> str:
        """What the folded part's title says: the steps that are on, of those
        the table can take (`applicable`)."""
        on = applicable(self, two_channel, widths, phase, split, field, network)
        names = (["pixels"] if on.pixel_equalisation else []) + \
            (["field"] if on.field_correction else []) + \
            (["astigmatic z"] if on.astigmatic_z else []) + \
            (["4Pi z"] if on.fourpi_z else []) + \
            (["overlay"] if on.overlay else []) + \
            ([{"rcc": "RCC", "comet": "COMET"}[on.drift]] if on.drift != "none" else []) + \
            (["colours"] if on.assign_colors else []) + \
            ([_chain_name(on.chain)] if on.chain else [])
        return "after the fit: " + (", ".join(names) or "nothing")


def chain_plugin(path: str) -> type:
    """The chain file at ``path`` as a plugin class, refused if a step fits:
    it would run on a table, open the movie and fit it again."""
    from ..chain import load_class
    cls = load_class(path)
    fits = [step.title() for _, step, plugin in cls.steps
            if plugin.path.startswith("Localize/")]
    if fits:
        raise ValueError(f"the chain {_chain_name(path)!r} fits ({', '.join(fits)}): "
                         "after the fit there is nothing to fit")
    return cls


def _chain_name(path: str) -> str:
    from pathlib import Path
    from ..chain import chain_title
    return chain_title(Path(path))


def applicable(settings: AfterFitSettings, two_channel: bool,
               widths: bool, phase: bool = False, split: bool = False,
               field: bool = False, network: bool = False) -> AfterFitSettings:
    """``settings`` with the steps the table cannot take turned off: colours
    without two channels' photons, astigmatic z without the widths, 4Pi z
    without a phase, the overlay without a two-channel fit's halves, the
    field correction without a field-dependent calibration, the pixel
    equalisation without a network's fit -- a fit of a PSF model has no grid."""
    return replace(settings, assign_colors=settings.assign_colors and two_channel,
                   pixel_equalisation=settings.pixel_equalisation and network,
                   field_correction=settings.field_correction and field,
                   astigmatic_z=settings.astigmatic_z and widths,
                   fourpi_z=settings.fourpi_z and phase,
                   overlay=settings.overlay and split)


def table_can(locs: Localizations, colors: AssignColorSettings) -> Dict[str, bool]:
    """What the table has for the steps that need something: two channels'
    photons (as Assign colours finds them), the elliptical widths, a phase,
    the halves of a two-channel fit (``camera_channel``), a
    field-dependent calibration it was fitted with, and whether a network
    fitted it (DECODE's record, ``decode``)."""
    from .assign_colors import channel_columns
    from .field_correction import can_correct
    try:
        channel_columns(locs, colors.channel1, colors.channel2)
        two = True
    except ValueError:
        two = False
    return {"two_channel": two, "widths": all(c in locs for c in WIDTHS),
            "phase": all(c in locs for c in PHASE), "split": "camera_channel" in locs,
            "field": can_correct(locs.metadata), "network": "decode" in locs.metadata}


def shown(settings: AfterFitSettings, two_channel: bool, widths: bool,
          phase: bool = False, split: bool = False, field: bool = False,
          network: bool = False) -> Dict[str, bool]:
    """Which fields the form shows: a step only where it applies, its
    settings only while it is on, and inside them what their own plugin
    shows (the file or the typed curves of Astigmatic z)."""
    out = {"pixel_equalisation": network,
           "equalisation": network and settings.pixel_equalisation,
           # a fresh fit is always corrected: the action is the plugin's own
           "equalisation.action": False,
           "field_correction": field, "correction": field and settings.field_correction,
           "astigmatic_z": widths,
           "astigmatic": widths and settings.astigmatic_z,
           "fourpi_z": phase, "fourpi": phase and settings.fourpi_z,
           "overlay": split, "overlay_channels": split and settings.overlay,
           "rcc": settings.drift == "rcc", "comet": settings.drift == "comet",
           "assign_colors": two_channel,
           "colors": two_channel and settings.assign_colors}
    from .astigmatic_z import AstigmaticZ
    try:
        inner = AstigmaticZ().describe(None, settings.astigmatic).shown
    except Exception:
        inner = {}
    out.update({f"astigmatic.{name}": on for name, on in inner.items()})
    from .fourpi_z import FourPiZ
    try:
        inner = FourPiZ().describe(None, settings.fourpi).shown
    except Exception:
        inner = {}
    out.update({f"fourpi.{name}": on for name, on in inner.items()})
    from .drift_comet import shown as comet_shown
    out.update({f"comet.{name}": on for name, on in
                comet_shown(settings.comet, fourpi=phase).items()})
    from .overlay_channels import shown as overlay_shown
    out.update({f"overlay_channels.{name}": on
                for name, on in overlay_shown(settings.overlay_channels).items()})
    return out


@dataclass
class Finished:
    """The outcome of the steps: what to save, and what to say."""
    locs: Localizations
    changed: bool = False               # is the streamed file now out of date?
    notes: List[str] = field(default_factory=list)
    plots: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict[str, Any]] = field(default_factory=list)
    # a step's offer to run again (`Result.again`), as the plugin at its path
    # run on the finished table: the drift that ran into its max drift
    again: Optional[Any] = None
    # what each step's `keep` handed over, ``{label: {"plugin", "label",
    # "data"}}`` as a chain keeps its steps' (`chain.restore_kept`): the drift
    # curve above all, which the corrected table no longer says and without
    # which the correction cannot be undone or applied to another file
    kept: Dict[str, Any] = field(default_factory=dict)


def with_session_merge(settings: AfterFitSettings, session) -> AfterFitSettings:
    """The drift steps merge blinks as the session does, as they would when run
    from the Analysis tab (`drift.merge_from_session`)."""
    from ..drift import merge_from_session
    return replace(settings, rcc=merge_from_session(settings.rcc, session),
                   comet=merge_from_session(settings.comet, session))


def finish_localizations(locs: Localizations, settings: AfterFitSettings,
                         report=None, warn=None) -> Finished:
    """Run the steps over a finished table.

    A plain function over a table, so a script can finish a file the same way
    the Localize tab finishes a fit.  The steps the table cannot take are
    passed over (`applicable`); one that fails is a note and nothing more.
    """
    finished = Finished(locs)
    can = table_can(locs, settings.colors)
    try:
        steps = applicable(settings, **can).steps()
    except Exception as error:          # a chain file that cannot be read
        finished.notes.append(f"after the fit: {type(error).__name__}: {error}")
        steps = applicable(replace(settings, chain=""), **can).steps()
    for plugin, sub in steps:
        label = plugin.name or plugin.path.rsplit("/", 1)[-1]
        if report:
            report(f"{label}: starting")
        try:
            step = Context(locs=finished.locs, progress=report)
            if warn is not None:
                step.warn = lambda text, label=label: warn(f"{label}: {text}")
            result = plugin.run(step, sub)
        except Exception as error:
            finished.notes.append(f"{label} failed -- "
                                  f"{type(error).__name__}: {error}")
            continue
        if result.locs is not None:
            finished.locs = result.locs
            finished.changed = True
            finished.history.append(
                {"time": datetime.now().isoformat(timespec="seconds"),
                 "what": plugin.path, "text": result.text,
                 "settings": asdict(sub) if is_dataclass(sub) else sub,
                 "changed": True})
        try:
            saved = plugin.keep(result)
        except Exception:
            saved = None                # the run stands; only the replot is lost
        if saved:
            finished.kept[label] = {"plugin": plugin.path, "label": label, "data": saved}
        # the drift curve and the colour histogram are the whole reason for
        # looking at a finished fit, so they travel with the fit's own result
        for figure in result.figures():
            name = f"{label}: {figure.name}" if figure.name else label
            finished.plots[name] = figure
        finished.notes.append(f"{label}: {result.text.splitlines()[0]}"
                              if result.text else label)
        if result.again is not None and finished.again is None:
            finished.again = again_on_session(plugin, sub, result)
    return finished


def again_on_session(plugin, settings, result):
    """A step's offer to run again, made an offer to run its plugin on the
    session's table -- the finished fit, which stays -- with the plugin's own
    settings class (a step's settings are the base it shares: `DriftSettings`
    for COMET's `CometLayerSettings`)."""
    from dataclasses import fields as dataclass_fields
    from .drift_result import run_again

    own = getattr(plugin, "Settings", None)
    if own is not None and type(settings) is not own and is_dataclass(settings):
        settings = own(**{f.name: getattr(settings, f.name)
                          for f in dataclass_fields(settings) if f.init})
    data = result.data or {}
    drifts = (list(data["drifts"].items()) if data.get("drifts")
              else [("", data["drift"])] if data.get("drift") is not None else [])
    return run_again(drifts, settings, plugin=plugin.path) if drifts else result.again


@register("Analysis/After fit/After the fit")
class AfterFit(Plugin):
    """The fitters' *after the fit*, on the session's table."""

    description = ("What a fitter runs once its last frame is in -- astigmatic z, drift "
                   "correction, colours, a chain -- on the open localizations.")
    Settings = AfterFitSettings
    version = "1"
    changes_locs = True
    # the steps write onto every localization and measure drift on all of them
    grouping = "ungrouped"

    def describe(self, ctx: Optional[Context], settings: AfterFitSettings) -> FormState:
        """The steps the open table can take."""
        locs = getattr(ctx, "locs", None) if ctx is not None else None
        can = (table_can(locs, settings.colors) if locs is not None and len(locs)
               else {"two_channel": True, "widths": True, "phase": True, "split": True,
                  "field": True, "network": True})
        state = FormState(shown=shown(settings, **can))
        state.hints["comet.axial_max_drift_nm"] = settings.comet.max_drift_nm
        return state

    def run(self, ctx: Context, settings: AfterFitSettings) -> Result:
        locs, _ = ctx.ungrouped()
        used = with_session_merge(settings, ctx.session)
        finished = finish_localizations(locs, used, ctx.report, warn=ctx.warn)
        text = "\n".join(finished.notes) or "nothing to run on this table"
        return Result(locs=finished.locs if finished.changed else None, text=text,
                      plots=finished.plots, settings=used, again=finished.again,
                      data={"kept": finished.kept},
                      log={"steps": finished.history} if finished.history else {})

    def keep(self, result: Result) -> Optional[Dict[str, Any]]:
        """Each step's kept result, by its label, as a chain keeps them."""
        return (result.data or {}).get("kept") or None

    def restore(self, saved: Dict[str, Any]) -> Optional[Result]:
        from ..chain import restore_kept
        return restore_kept(saved)
