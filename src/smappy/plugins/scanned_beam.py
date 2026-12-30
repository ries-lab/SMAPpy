"""Scanned beam calibration: a scanning microscope's excitation beam learnt from one bead scanned in 3-D, for
characterising and aligning it (docs/uipsf/scanned-psfs.md §8a, step 3 of its plan).

The fit is uipsf's (`uipsf.workflows.scan_beads`), the reading SMAPpy's (`calibrate.scanned`), the figures
uipsf's (`uipsf.diagnostics.scan_figures`); this is the form over them.  A plugin of its own rather than a
sample of the PSF calibration window (decided with Jonas, 2026-12-08): what it learns is the beam -- where it
enters the objective, the SLM pattern's place, step and size, the aberrations -- not a PSF for a fitter; a scan
holds one bead, no camera, no spline, and most of the window would be hidden for it.  As a plugin it runs in a
chain, a batch and from the assistant as it does here.

What is the microscope's -- its scanner's nm per volt, the objective, the detector and its magnification, what
sets the excitation NA (the PhaseFLUX's iris 65 mm before its SLM, whose Fresnel shadow the pupil sees; an
Abberior's SLM's own area), the relays -- is its entry in the microscope database (`microscope_db`, the
microscope manager), found from the file (`calibrate.scanned.scan_microscope`) or named under *microscope*,
never a constant here: until 2026-12-19 the PhaseFLUX's numbers were the defaults, and every TIFF was read as
the PhaseFLUX's.  On *auto* a value is the one typed, else the file's (an .msr's optics), else the
microscope's, else `GENERIC`'s.  How the PhaseFLUX's were found: `.claude/skills/scanned-beads/SKILL.md`.
Torch is imported in `run` only.
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import Cite, Context, FormState, Notice, Plot, Plugin, Result, Stopped, param, register

TIFF_FILTER = "Bead scans (*.tif *.tiff *.ome.tif *.msr *.obf);;All files (*)"

PATTERN_CHOICES = [("auto", "auto"), ("none", "none"), ("top-hat", "top-hat"), ("half-moon", "half-moon"),
                   ("vortex", "vortex")]
IRIS_CHOICES = [("auto", "auto"), ("shadow", "iris, shadow"), ("disc", "iris, disc"), ("overfilled", "objective")]
POLARISATION_CHOICES = [("auto", "auto"), ("learnt", "learnt"), ("linear", "linear"),
                        ("circular +", "circular, χ +45°"), ("circular -", "circular, χ −45°")]
BEAM_FILTER = "Scanned beam results (*_beam.json);;All files (*)"
#: a vortex half-wave retarder's order m, by Thorlabs' item prefixes
RETARDER_CHOICES = [("none", "none"), ("m = 1", "m = 1 (WPV10L)"), ("m = 2", "m = 2 (WPV10)")]
#: what the light into the plate is and what follows it: the two setups whose zero is dark
SETUP_CHOICES = [("linear", "linear in"), ("circular + HWP", "circular in, HWP after")]
#: the bead's photons over the planes: a bleaching curve (`BLEACH_ORDER`), one count, or one per plane.  "per
#: plane" keeps its name, which saved settings hold; the GUI says slice
PHOTON_CHOICES = [("bleaching", "bleaching"), ("constant", "constant"), ("per plane", "per slice")]
#: the bleaching curve's order: exp(b1 t + b2 t²) over the planes, t in [0, 1]
BLEACH_ORDER = 2
#: the units of an aberration (`uipsf.diagnostics.figures.PHASE_UNITS`), nm of wavefront first; a phase step is
#: always in π
UNIT_CHOICES = [("nm", "nm"), ("waves", "waves"), ("rad", "rad")]
#: the settings that change what is shown, never what is fitted: left out of the log's hash and the report's list
SHOWN_ONLY = ("units",)
#: what an empty value field says: the fit learns it
LEARNT = "learnt"
HELD = "empty: learnt; a value: held at it"

#: the optics a file does not say, the PhaseFLUX confocal's: the objective's NA, the laser, the beads' emission,
#: the APD (90 µm behind ×25); the names `scan_beads.ScanOptions`'
#: each value the fit takes from the microscope, by `ScanOptions`' names: its field (two for the scanner), the
#: key of what an .msr says of it (`calibrate.scanned.msr_optics`), and its parameter in the microscope's entry
SCOPE_VALUES = {
    "na": (("objective.na",), "na", "NA"),
    "excitation_nm": (("excitation_nm",), "excitation_nm", "excitation_nm"),
    "emission_nm": (("detector.emission_nm",), "emission_nm", "emission_nm"),
    "apd_um": (("detector.diameter_um",), "pinhole_um", "detector_um"),
    "pinhole_mag": (("detector.magnification",), "magnification", "detector_magnification"),
    "iris": (("beam.iris",), None, "na_set_by"),
    "iris_mm": (("beam.iris_mm",), None, "iris_to_slm_mm"),
    "slm_to_bfp": (("beam.slm_to_bfp",), None, "slm_to_pupil"),
    "focal_mm": (("objective.focal_mm",), None, "focal_mm"),
    "nm_per_v": (("scan.nm_per_v_x", "scan.nm_per_v_y"), None, "scanner_nm_per_v"),
}
#: what a microscope the database does not know is fitted with: an aperture in a pupil plane (no shadow: that
#: is the PhaseFLUX's iris), an open detector, the relays 1:1 and no scanner calibration (the step typed)
GENERIC = {"na": 1.4, "excitation_nm": 640.0, "emission_nm": 680.0, "apd_um": 0.0, "pinhole_mag": 1.0,
           "iris": "disc", "iris_mm": 0.0, "slm_to_bfp": 1.0, "focal_mm": 1.8, "nm_per_v": None}
#: an entry's ``na_set_by``, as *what sets the NA* names it
NA_SET_BY = {"shadow": "shadow", "disc": "disc", "objective": "overfilled", "overfilled": "overfilled"}

#: what `describe` read of a file, by (path, modification time): it is asked after every edit
_SEEN: Dict[Tuple[str, float], dict] = {}
#: the microscope a file was found to be from (`microscope_of`), by file, stack, name and database revision
_SCOPES: Dict[tuple, tuple] = {}


def _microscope_choices():
    from ..microscope_db import choices
    return choices()


@dataclass
class ScanPart:
    nm_per_v_x: Optional[float] = param(None, label="scanner x", unit="nm/V", min=0.0,
                                        help="the scanner's calibration: what one volt of the scan moves the beam, "
                                             "in the sample; auto: the microscope's (PhaseFLUX: 1324 x, 1907 y)")
    nm_per_v_y: Optional[float] = param(None, label="scanner y", unit="nm/V", min=0.0,
                                        help="the scanner's calibration in y; auto: the microscope's")
    step_nm: Optional[float] = param(None, label="scan step", unit="nm", min=0.0,
                                     help="auto: the file's (a TIFF's Confocal-StepX/Y times the scanner's "
                                          "calibration, an .msr's axes); typed for a file that does not record it")
    z_step_nm: Optional[float] = param(None, label="z step", unit="nm", min=0.0,
                                       help="auto: each plane's stage z_pos from the file; typed, the planes are "
                                            "centred on 0")
    flip: bool = param(False, label="stage moves the sample",
                       help="the stage moved the sample, not the objective: z is the other way")
    z_range_um: float = param(0.0, label="z range", unit="± µm", min=0.0,
                              help="only the planes within this of the stage's zero; 0 all")
    box_um: float = param(1.0, label="bead box", unit="± µm", min=0.2,
                          help="a bead cut from a field of several: this far round its peak, less where a "
                               "neighbour is near")


@dataclass
class ObjectivePart:
    na: Optional[float] = param(None, label="NA", min=0.1, max=1.7,
                                help="the objective's: the learnt NA's upper bound; auto: the file's objective, "
                                     "else the microscope's")
    focal_mm: Optional[float] = param(None, label="focal length", unit="mm", min=0.1,
                                      help="the objective's: with the NA, the back aperture's radius; auto: the "
                                           "microscope's")
    n_imm: float = param(1.518, label="immersion index", min=1.0, max=2.0, advanced=True,
                         help="the immersion medium's refractive index")
    n_med: float = param(1.33, label="sample index", min=1.0, max=2.0,
                         help="the medium the bead is in")
    bead_nm: float = param(100.0, label="bead diameter", unit="nm", min=0.0, help="the beads' size")


@dataclass
class BeamPart:
    beam_from: str = param("", label="beam from", kind="open_file", file_filter=BEAM_FILTER,
                           help="empty: learnt from this scan; a result (_beam.json): its NA, iris, fill and "
                                "aberrations held, only the pattern, bead and detector learnt")
    iris: str = param("auto", label="what sets the NA", choices=IRIS_CHOICES,
                      help="an overfilled iris sets the excitation NA: its Fresnel shadow (it stands before the SLM) or "
                           "a disc in a pupil plane; or the objective's aperture cuts a wide beam.  Auto: the "
                           "microscope's (the PhaseFLUX: a shadow; an Abberior: its SLM's own area, a disc)")
    iris_mm: Optional[float] = param(None, label="iris to SLM", unit="mm", min=0.0,
                                     help="how far before the SLM the iris stands: its Fresnel shadow is what the "
                                          "pupil sees; auto: the microscope's (PhaseFLUX: 65)")
    slm_to_bfp: Optional[float] = param(None, label="SLM to pupil", unit="×", min=0.01,
                                        help="the relays' magnification from the SLM to the objective's back focal "
                                             "plane; auto: the microscope's (PhaseFLUX: 4)")
    na: Optional[float] = param(None, label="excitation NA", min=0.5, max=1.7, help=HELD)
    na_start: Optional[float] = param(None, label="NA to start from", min=0.5, max=1.7, advanced=True,
                                      help="auto: 1.0 for a Gaussian beam, 1.2 with a pattern")
    iris_x: Optional[float] = param(None, label="iris centre x", unit="pupil", min=-0.5, max=0.5,
                                    help=HELD + "; in objective pupil radii")
    iris_y: Optional[float] = param(None, label="iris centre y", unit="pupil", min=-0.5, max=0.5, help=HELD)
    fill: str = param("gauss", label="fill", choices=[("gauss", "Gaussian"), ("flat", "flat")],
                      help="the beam's profile on the iris: a Gaussian with its centre learnt, or flat with a "
                           "fall-off to the rim learnt")
    fill_width: Optional[float] = param(None, label="fill width", unit="pupil", min=0.05, max=20.0,
                                        help=HELD + "; the Gaussian's 1/e field radius")
    fall_off: Optional[float] = param(None, label="fall-off γ", min=0.0, max=1.99,
                                      help=HELD + "; 0 flat to the rim")
    polarisation: str = param("auto", label="polarisation", choices=POLARISATION_CHOICES,
                              help="auto: linear for a half-moon, learnt otherwise")
    angle_deg: Optional[float] = param(None, label="polarisation angle", unit="°", help=HELD)
    modes: str = param("5-11", label="Zernike modes",
                       help="the aberrations' Noll modes, learnt, e.g. 5-11 or 5-15,22; empty: none")


@dataclass
class PatternPart:
    centre_x: Optional[float] = param(None, label="centre x", unit="pupil", min=-0.5, max=0.5,
                                      help=HELD + "; in objective pupil radii, from the objective's axis")
    centre_y: Optional[float] = param(None, label="centre y", unit="pupil", min=-0.5, max=0.5, help=HELD)
    offset: Optional[float] = param(None, label="line offset", unit="pupil", min=-0.5, max=0.5,
                                    help=HELD + "; the step line from the objective's axis, across it")
    rotation_deg: Optional[float] = param(None, label="rotation", unit="°",
                                          help=HELD + "; 0 the step line along x (an x donut)")
    step: Optional[float] = param(None, label="phase step", unit="π", min=0.0, max=2.0, help=HELD)
    radius: Optional[float] = param(None, label="radius", unit="pupil", min=0.2, max=0.98,
                                    help=HELD + "; the top-hat's, objective pupil radii")
    radius_start: float = param(0.7, label="radius to start from", unit="pupil", min=0.25, max=0.95,
                                advanced=True, help="objective pupil radii")
    delta: Optional[float] = param(None, label="other half", unit="rad", min=-3.2, max=3.2,
                                   help=HELD + "; the phase of the half without the step, which moves the zero")
    charge: int = param(1, label="charge", min=-10, max=10,
                        help="the vortex's topological charge; its sign the handedness")
    balance: bool = param(False, label="learn balance",
                          help="the step region's field amplitude over the other's, learnt (off: held at 1): SLM "
                               "pixels that reflect unalike, or light the SLM does not modulate")


@dataclass
class RetarderPart:
    plate: str = param("none", label="plate", choices=RETARDER_CHOICES,
                       help="a vortex half-wave retarder in the beam: a half-wave plate whose fast axis turns by "
                            "m × 180° once round its centre (Thorlabs' zero-order vortex retarders)")
    setup: str = param("linear", label="setup", choices=SETUP_CHOICES,
                       help="linear light into the plate and nothing after it, or circular light and a half-wave "
                            "plate after it; the input's ellipse is learnt in both")
    rotation_deg: Optional[float] = param(None, label="plate rotation", unit="°",
                                          help=HELD + "; its fast axis at φ = 0 (the three lines of a WPV10L), "
                                                      "against the scan's x")
    retardance: Optional[float] = param(None, label="retardance", unit="waves", min=0.25, max=0.75,
                                        help=HELD + "; 0.5 a half-wave plate at its design wavelength")
    centre_x: Optional[float] = param(None, label="centre x", unit="pupil", min=-0.5, max=0.5,
                                      help=HELD + "; in objective pupil radii, from the objective's axis")
    centre_y: Optional[float] = param(None, label="centre y", unit="pupil", min=-0.5, max=0.5, help=HELD)


@dataclass
class DetectorPart:
    diameter_um: Optional[float] = param(None, label="detector", unit="µm", min=0.0,
                                         help="the detector's (or pinhole's) diameter where it is; 0 an open "
                                              "detector; auto: an .msr's pinhole, else the microscope's "
                                              "(PhaseFLUX: the APD acts as 90 µm behind ×25)")
    magnification: Optional[float] = param(None, label="sample to detector", unit="×", min=0.01,
                                           help="the magnification from the sample to that plane; auto: an .msr's "
                                                "objective times Imspector's system magnification, else the "
                                                "microscope's (PhaseFLUX: ×25 to the APD, ×83.3 to the pinhole)")
    emission_nm: Optional[float] = param(None, label="emission", unit="nm", min=300.0, max=1200.0,
                                         help="the beads' emission, for the detection's PSF; auto: the middle of "
                                              "an .msr's detection band, else the microscope's")
    offset: bool = param(True, label="learn its offset",
                         help="the detector's offset from the beam, learnt; off: held centred")


@dataclass
class FitPart:
    background: str = param("one", label="background",
                            choices=[("one", "one"), ("per line", "per line"), ("line ends", "line ends")],
                            help="one; per scan line and plane, learnt; or per line from its end columns: for stripes "
                                 "or a background that changes between planes")
    edge_columns: int = param(5, label="end columns", min=1, max=30,
                              help="columns at each line's end the background is taken from")
    photons: str = param("bleaching", label="photons", choices=PHOTON_CHOICES,
                         help="a bleaching curve (a smooth decay over the planes); constant; or free per slice, "
                              "which takes bleaching and laser drift whatever their course")
    starts: int = param(1, label="starts", min=1, max=10,
                        help="fits from different starts, the best kept: 2-3 when one looks odd")
    iterations: int = param(300, label="iterations", min=10, max=5000, advanced=True,
                            help="L-BFGS iterations per round (two rounds)")
    grid: int = param(64, label="pupil grid", min=16, max=256, advanced=True, help="pupil pixels across")
    errors: bool = param(True, label="errors from the Hessian",
                         help="Poisson errors and correlations: a gradient pair per free parameter")


@dataclass
class ScannedBeamSettings:
    path: str = param("", label="bead scan", kind="open_file", file_filter=TIFF_FILTER,
                      help="a bead z stack from a scanning microscope: a Micro-Manager TIFF, or an Abberior .msr")
    stack: str = param("", label="stack", choices=lambda: [("", "the first")],
                       help="an .msr's z stack, by name (Ch1 {13}) or number (13); empty: the first a laser lit")
    bead: int = param(0, label="bead", min=0, beside=True,
                      help="which bead of the field, brightest first; 0: the whole field when it holds one bead, "
                           "the brightest when it holds more")
    microscope: str = param("", label="microscope", choices=_microscope_choices,
                            help="auto: the one the file names (the microscope database, the microscope manager); "
                                 "what the file does not say -- scanner, detector, what sets the NA -- is its")
    pattern: str = param("auto", label="SLM pattern", choices=PATTERN_CHOICES,
                         help="auto: from the SLM's label, and none for a file named 'bypass' or 'gauss'; top-hat a z "
                              "donut, half-moon an x or y donut, vortex a 2-D donut")
    excitation_nm: Optional[float] = param(None, label="excitation", unit="nm", min=300.0, max=1200.0,
                                           help="the laser's wavelength; auto: an .msr's laser lit for the "
                                                "channel, else the microscope's")
    scan: ScanPart = param(default_factory=ScanPart, label="scan", collapsed=True)
    objective: ObjectivePart = param(default_factory=ObjectivePart, label="objective", collapsed=True)
    beam: BeamPart = param(default_factory=BeamPart, label="beam", collapsed=True)
    mask: PatternPart = param(default_factory=PatternPart, label="pattern", collapsed=True)
    retarder: RetarderPart = param(default_factory=RetarderPart, label="vortex retarder", collapsed=True)
    detector: DetectorPart = param(default_factory=DetectorPart, label="detector", collapsed=True)
    fit: FitPart = param(default_factory=FitPart, label="fit", collapsed=True)
    save: bool = param(True, label="save the result",
                       help="the numbers as <scan>_beam.json beside the scan, for comparing days and to take its "
                            "beam into another scan's fit (beam from)")
    report: bool = param(True, label="report", beside=True,
                         help="a PDF beside the scan, <scan>_beam.pdf: the key numbers, the warnings, the settings "
                              "changed from the defaults and the five figures")
    model_file: bool = param(False, label="model file", beside=True,
                             help="the model as <scan>_beam.h5 beside the scan: its parameters and errors, the input "
                                  "field at the back aperture and the focal intensity, for SimuFLUX and uipsf")
    units: str = param("nm", label="aberration units", choices=UNIT_CHOICES,
                       help="the aberrations' in the text, the pupil figure and the report: nm of wavefront at the "
                            "excitation wavelength, waves or rad; phase steps are always in π")
    log: str = param("", label="log folder", kind="dir", advanced=True,
                     help="empty: the configuration directory; a shared lab folder instead.  Every fit adds a line "
                          "to scanned_beam_log.jsonl there")


@register("Localize/Scanned beam calibration")
class ScannedBeamCalibration(Plugin):
    """A scanning microscope's excitation beam from one bead scanned in 3-D."""
    description = ("learn a scanning microscope's excitation beam from one bead z stack -- its NA, where it "
                   "enters the objective, the SLM pattern's place, step and size, the aberrations -- to "
                   "characterise and align it")
    changes_locs = False
    cites = (Cite("10.1038/s41592-024-02282-x", "the model it extends (uiPSF)"),
             Cite("10.1098/rspa.1959.0200", "vectorial focusing"))
    Settings = ScannedBeamSettings
    version = "3"

    window = "scanned beam calibration"
    form_in_window = True

    def run(self, ctx: Context, settings: ScannedBeamSettings) -> Result:
        from uipsf.solve.stop import Cancelled
        if not settings.path:
            raise ValueError("choose a bead scan")

        def progress(fraction, text):
            ctx.report(f"{text}: {fraction:.0%}")
        try:
            done = fit_one(settings, progress, ctx.stop, ctx.report)
        except Cancelled:
            raise Stopped() from None
        for warning in done.warnings:
            ctx.warn(warning)
        fit = done.fit
        return Result(text=done.text, settings=settings, data=dict(fit.row),
                      plot=_plot(fit, "planes", settings.units),
                      plots={name: _plot(fit, name, settings.units) for name in FIGURES[1:]},
                      title=done.name)

    def describe(self, ctx: Optional[Context], settings: ScannedBeamSettings) -> FormState:
        """What the file says -- planes, step, z range, the SLM's pattern --, which fields are read and shown,
        and what each value field left empty does: learnt, from where."""
        seen, problem = {}, None
        if settings.path:
            s = settings.scan
            try:
                seen = _seen(settings.path, optics(settings)[0]["nm_per_v"], settings.stack)
            except Exception as error:  # noqa: BLE001 -- any unreadable file: the form says why
                problem = f"{Path(settings.path).name}: {error}"
        pattern = settings.pattern if settings.pattern != "auto" else seen.get("pattern", "none")
        state = _form_state(settings, pattern, seen.get("slm", ""), seen.get("optics", {}))
        state.shown["stack"] = "stacks" in seen
        if "stacks" in seen:
            state.choices["stack"] = [("", f"the first, {seen['stacks'][0]}")] + [(n, n) for n in seen["stacks"]]
        if problem:
            state.notice = Notice(problem, kind="warning")
            return state
        if not seen:
            return state
        s = settings.scan
        if "step_nm" in seen:
            state.hints["scan.step_nm"] = "{:.1f} x {:.1f}".format(*seen["step_nm"])
        if "z_nm" in seen:
            lo, hi = seen["z_nm"]
            state.hints["scan.z_step_nm"] = f"{(hi - lo) / max(seen['planes'] - 1, 1):.0f}"
        parts = [f"{seen['planes']} planes of {seen['shape'][0]} x {seen['shape'][1]}"]
        if "step_nm" in seen and s.step_nm is None:
            parts.append("step {:.1f} x {:.1f} nm".format(*seen["step_nm"]))
        if "z_nm" in seen and s.z_step_nm is None:
            parts.append(f"z {seen['z_nm'][0] / 1000:+.1f} to {seen['z_nm'][1] / 1000:+.1f} µm")
        if seen.get("slm"):
            parts.append(f"SLM {seen['slm']}" if not seen["slm"].startswith("SLM") else seen["slm"])
        if "stack" in seen:
            parts.insert(0, seen["stack"])
            parts.append("the beads are found and cut at the run")
        parts.append(f"pattern: {pattern}")
        scope = microscope_of(settings)[0]
        if scope:
            parts.insert(0, scope)
        missing = [what for what, key, typed in (("scan step", "step_nm", s.step_nm),
                                                 ("z positions", "z_nm", s.z_step_nm))
                   if key not in seen and not typed]
        if not scope:
            unknown = (f"no microscope {settings.microscope!r} in the database" if settings.microscope else
                       "the microscope is not recognised")
            state.notice = Notice(f"{', '.join(parts)}; {unknown}: what the file does not say is generic -- an "
                                  "aperture in the pupil, an open detector" + (", and the scan step must be typed"
                                                                               if missing else "")
                                  + ".  Choose it under microscope, or enter it in the microscope manager",
                                  "Microscope manager...", "microscope manager", kind="warning")
            return state
        if missing:
            state.notice = Notice(f"{', '.join(parts)}; the file does not record its {' or '.join(missing)}: type "
                                  "them under scan", kind="warning")
            return state
        parts.append("a fit takes a few minutes")
        state.notice = Notice(", ".join(parts), kind="info")
        return state


def microscope_of(settings: ScannedBeamSettings) -> Tuple[str, Dict[str, object], Optional[str]]:
    """The microscope of ``settings.path`` -- the one *microscope* names, else the one its tags identify
    (`calibrate.scanned.scan_microscope`) -- its name ("" none), what its entry gives of `SCOPE_VALUES` by
    their names here, and the entry's version.  Read once per file, stack, name and database revision: the form
    asks after every edit, and the microscope manager's save is a new revision."""
    from ..calibrate.scanned import scan_microscope
    from ..microscope_db import database, revision
    database()
    path = settings.path or ""
    try:
        mtime = Path(path).stat().st_mtime if path else 0.0
    except OSError:
        mtime = 0.0
    key = (path, mtime, settings.stack, settings.microscope, revision())
    if key not in _SCOPES:
        found = scan_microscope(path, settings.stack, settings.microscope)
        given: Dict[str, object] = {}
        for name, (_, _, parameter) in SCOPE_VALUES.items():
            value = found.values.get(parameter) if found.microscope is not None else None
            if value in (None, ""):
                continue
            try:
                if name == "iris":
                    value = NA_SET_BY.get(str(value).strip().lower())
                elif name == "nm_per_v":
                    value = tuple(float(v) for v in value) if isinstance(value, (list, tuple)) else (float(value),) * 2
                else:
                    value = float(value)
            except (TypeError, ValueError):
                value = None
            if value is not None:
                given[name] = value
        _SCOPES[key] = (found.name, given, found.version)
    return _SCOPES[key]


def _typed(settings, dotted: str):
    value = settings
    for part in dotted.split("."):
        value = getattr(value, part)
    return None if value == "auto" else value


def optics(settings: ScannedBeamSettings, said: Optional[dict] = None,
           scope: Optional[tuple] = None) -> Tuple[dict, dict]:
    """What the fit takes of the microscope, by `ScanOptions`' names (`SCOPE_VALUES`), and where each came
    from: typed, else what the file says (``said``, `calibrate.scanned.msr_optics`), else the microscope's
    entry (its name), else `GENERIC`'s ("default").  The scanner's x and y each typed or not; ``scope`` is
    `microscope_of`'s, found when not given."""
    said = said or {}
    name, given, _ = scope if scope is not None else microscope_of(settings)
    values: Dict[str, object] = {}
    origin: Dict[str, str] = {}
    for key, (fields, file_key, _) in SCOPE_VALUES.items():
        typed = [_typed(settings, f) for f in fields]
        if key == "nm_per_v":
            entry = given.get(key) or (None, None)
            pair = tuple(float(t) if t is not None else e for t, e in zip(typed, entry))
            if any(t is not None for t in typed):
                values[key], origin[key] = (pair if None not in pair else None), "typed"
            elif key in given:
                values[key], origin[key] = tuple(given[key]), name
            else:
                values[key], origin[key] = None, "default"
            continue
        if typed[0] is not None:
            values[key], origin[key] = (typed[0] if key == "iris" else float(typed[0])), "typed"
        elif file_key and said.get(file_key) is not None:
            values[key], origin[key] = float(said[file_key]), "the file"
        elif key in given:
            values[key], origin[key] = given[key], name
        else:
            values[key], origin[key] = GENERIC[key], "default"
    return values, origin


def _hint(value, origin: str) -> str:
    """A field's hint on *auto*: its value and, where it is not the microscope's own, whose."""
    text = dict(IRIS_CHOICES).get(value, value) if isinstance(value, str) else f"{value:g}"
    return text + {"the file": " (the file)", "default": " (no microscope)"}.get(origin, "")


def _form_state(settings: ScannedBeamSettings, pattern: str, slm: str, said: Optional[dict] = None) -> FormState:
    """What is shown, read and hinted for ``pattern``: a pattern's own fields only, the fill's for its kind, the
    beam's greyed and showing the result's values when they come from another fit (*beam from*)."""
    b, m = settings.beam, settings.mask
    iris = iris_of(settings)
    over = iris == "overfilled"
    flat = over or b.fill == "flat"
    shown = {"mask": pattern != "none",
             "mask.centre_x": pattern in ("top-hat", "vortex"), "mask.centre_y": pattern in ("top-hat", "vortex"),
             "mask.offset": pattern == "half-moon", "mask.rotation_deg": pattern == "half-moon",
             "mask.delta": pattern == "half-moon", "mask.radius": pattern == "top-hat",
             "mask.radius_start": pattern == "top-hat", "mask.charge": pattern == "vortex",
             "mask.balance": pattern in ("top-hat", "half-moon"),
             "beam.fill_width": not flat, "beam.fall_off": flat}
    plate = settings.retarder.plate != "none"
    for name in ("setup", "rotation_deg", "retardance", "centre_x", "centre_y"):
        shown[f"retarder.{name}"] = plate
    active = {"beam.iris_mm": iris == "shadow", "fit.edge_columns": settings.fit.background == "line ends",
              "beam.fill": not over, "beam.na": not over, "beam.na_start": not over and b.na is None,
              "beam.iris_x": not over, "beam.iris_y": not over, "mask.radius_start": m.radius is None,
              "detector.offset": optics(settings, said)[0]["apd_um"] > 0}
    hints = {}
    values, origin = optics(settings, said)
    for name, (fields, _, _) in SCOPE_VALUES.items():
        if origin[name] == "typed" and name != "nm_per_v":
            continue
        if name == "nm_per_v":
            for k, where in enumerate(fields):
                if _typed(settings, where) is None:
                    hints[where] = (_hint(values[name][k], origin[name]) if values[name] is not None
                                    else "not known: type it, or the scan step")
            continue
        hints[fields[0]] = _hint(values[name], origin[name])
    if not settings.microscope:
        scope = microscope_of(settings)[0]
        hints["microscope"] = scope or ("not recognised" if settings.path else "from the file")
    for key, value in (("beam.na", f"from {_na_start(pattern, b):g}"), ("beam.iris_x", "from 0"),
                       ("beam.iris_y", "from 0"), ("beam.fill_width", "from 1"), ("beam.fall_off", "from 0.1"),
                       ("beam.angle_deg", "from 0"), ("mask.centre_x", "from 0"), ("mask.centre_y", "from 0"),
                       ("mask.offset", "from 0"), ("mask.rotation_deg", f"from {_rotation_start(m, slm):g}"),
                       ("mask.step", "from 1"), ("mask.radius", f"from {m.radius_start:g}"),
                       ("mask.delta", "from 0"), ("retarder.rotation_deg", "from 0"),
                       ("retarder.retardance", "from 0.5"), ("retarder.centre_x", "from 0"),
                       ("retarder.centre_y", "from 0")):
        hints[key] = f"{LEARNT}, {value}"
    if over:
        hints["beam.na"] = f"the objective's, {values['na'] * OVERFILLED_NA:.3f}"
        hints["beam.iris_x"] = hints["beam.iris_y"] = "0"
    titles = {}
    row = _beam_row(b.beam_from) if b.beam_from else None
    if row is not None:
        for key in ("beam.iris", "beam.iris_mm", "beam.na", "beam.na_start", "beam.iris_x", "beam.iris_y",
                    "beam.fill", "beam.fill_width", "beam.fall_off", "beam.modes"):
            active[key] = False
        shown["beam.fill_width"] = row.get("fill_mode") != "flat"
        shown["beam.fall_off"] = row.get("fill_mode") == "flat"
        held = {"beam.na": f"{row['na']:.3f}", "beam.fall_off": f"{row.get('gamma', 0):.3f}"}
        if row.get("iris_centre") is not None:
            held["beam.iris_x"], held["beam.iris_y"] = (f"{c:+.3f}" for c in row["iris_centre"])
        if row.get("fill") is not None:
            held["beam.fill_width"] = f"{row['fill']:.3f}"
        hints.update({k: f"held, {v}" for k, v in held.items()})
        titles["beam"] = f"beam: from {Path(b.beam_from).name}"
    held_mask = sum(getattr(m, name) is not None for name in ("centre_x", "centre_y", "offset", "rotation_deg",
                                                                "step", "radius", "delta")
                    if shown.get(f"mask.{name}"))
    if pattern != "none":
        titles["mask"] = f"pattern: {pattern}, " + (f"{held_mask} held" if held_mask else "all learnt")
    r = settings.retarder
    if plate:
        held_plate = sum(getattr(r, name) is not None for name in ("rotation_deg", "retardance", "centre_x",
                                                                  "centre_y"))
        setup = dict(SETUP_CHOICES)[r.setup]
        titles["retarder"] = f"vortex retarder: {r.plate}, {setup}, " + (f"{held_plate} held" if held_plate
                                                                           else "all learnt")
    return FormState(active=active, hints=hints, shown=shown, titles=titles)


@dataclass
class Fitted:
    """One scan's fit as the plugin and the window show it: the fit (`scan_beads.ScanFit`), its key numbers as
    text, the warnings, where it was saved, the settings it ran with."""
    name: str
    path: str
    fit: object
    text: str
    warnings: List[str]
    saved: Optional[Path]
    settings: "ScannedBeamSettings"
    tag: str = ""                       # which of a file's scans: an .msr's stack, a bead (`Scan.tag`)

    @property
    def entry(self) -> str:
        """The scan as the window lists it (`scan_entry`): the file, and which of its scans."""
        row = self.fit.row
        return scan_entry(self.path, row.get("stack", self.settings.stack), row.get("bead", self.settings.bead))


def fit_one(settings: ScannedBeamSettings, progress=None, cancel=None, report=None) -> Fitted:
    """Read ``settings.path``, fit it (`scan_beads.fit_best`), say and save what it found: the plugin's run
    and the window's *Fit*, without either.  ``progress(fraction, text)``; `uipsf.solve.stop.Cancelled` when
    ``cancel`` is set."""
    from uipsf.workflows.scan_beads import ScanData, fit_best

    from ..calibrate.scanned import read_scan
    s = settings.scan
    scan = read_scan(settings.path, optics(settings)[0]["nm_per_v"], s.step_nm, s.z_step_nm, settings.stack,
                     settings.bead, s.box_um)
    options = scan_options(settings, scan.slm, scan.name, scan.optics)
    if report is not None:
        report(f"{scan.name}: {scan.stack.shape[0]} planes of {scan.stack.shape[1]} x {scan.stack.shape[2]}, "
               f"{options.mask if options.mask != 'none' else 'Gaussian'} beam")
    fit = fit_best(ScanData(scan.stack, scan.step_nm, scan.z_nm, scan.slm, scan.name), options, progress, cancel)
    row = fit.row
    row["step_from"], row["z_from"] = scan.step_from, scan.z_from
    row.update(_scan_record(scan, settings))
    row["fitted"] = datetime.now().isoformat(timespec="seconds")
    if settings.beam.beam_from:
        row["beam_from"] = Path(settings.beam.beam_from).name
    lines = [f"{what}: {value}" for what, value in key_numbers(row, settings.units)]
    saved = None
    if settings.save:
        saved = save_result(settings.path, row, settings, fit.p, scan.tag)
        lines.append(f"saved as {saved.name}")
    done = Fitted(scan.name, str(settings.path), fit, "\n".join(lines), scan.notes + judge(row), saved, settings,
                  scan.tag)
    try:
        log_fit(done)
    except OSError as error:                            # a shared folder away: said, the fit kept
        done.warnings.append(f"not logged: {error}")
    if settings.report:
        written = write_report([done], report_path(settings.path, scan.tag))
        done.text += f"\nreport: {written.name}"
    if settings.model_file:
        written = export_model(done, model_path(settings.path, scan.tag))
        done.text += f"\nmodel file: {written.name}"
    return done


def open_saved(path, scan_path=None) -> Fitted:
    """A saved result (`save_result`) drawn again from its parameters, without fitting: its scan read again
    (``scan_path``, else where it was fitted, else beside the result) and the model built as the fit built it
    (`scan_beads.model_for`)."""
    import torch

    from uipsf.workflows.scan_beads import DT, ScanData, model_for

    from ..calibrate.scanned import read_scan
    from . import settings_from
    entry = json.loads(Path(path).read_text(encoding="utf-8"))
    if "parameters" not in entry:
        raise ValueError(f"{Path(path).name} holds no model parameters: fit the scan again")
    settings = settings_from(ScannedBeamSettings, entry["settings"])
    candidates = [scan_path, settings.path,
                  str(Path(path).with_name(Path(path).name.replace("_beam.json", ".tif")))]
    found = next((c for c in candidates if c and Path(c).exists()), None)
    if found is None:
        raise FileNotFoundError(f"the scan of {Path(path).name} is not where it was fitted ({settings.path})")
    settings = dataclasses.replace(settings, path=str(found))
    s = settings.scan
    scan = read_scan(found, optics(settings)[0]["nm_per_v"], s.step_nm, s.z_step_nm,
                     entry["result"].get("stack", settings.stack), entry["result"].get("bead", settings.bead),
                     s.box_um)
    options = scan_options(settings, scan.slm, scan.name, scan.optics)
    p = {k: torch.tensor(v, dtype=DT) for k, v in entry["parameters"].items()}
    fit = model_for(ScanData(scan.stack, scan.step_nm, scan.z_nm, scan.slm, scan.name), options, p)
    row = dict(entry["result"])
    fit.row = row
    lines = [f"{what}: {value}" for what, value in key_numbers(row, settings.units)] + \
        [f"opened from {Path(path).name}"]
    return Fitted(scan.name, str(found), fit, "\n".join(lines), scan.notes + judge(row), Path(path), settings,
                  scan.tag)


#: the result's figures, by name, the first the main one
FIGURES = ("planes", "sections", "tilt", "pupil", "alignment")
_SIZES = {"planes": (14, 4.6), "sections": (15, 3.4), "tilt": (12, 6.4), "pupil": (16, 4.2), "alignment": (11, 5.5)}


#: an overfilled objective's NA, as a share of the objective's: just inside the learnt NA's bound (the objective's
#: times the pupil's margin, 1.51 / 1.50), where the aperture cuts and not the iris; the skill's 1.455 for 1.45
OVERFILLED_NA = 1.455 / 1.45


#: the figures that put data beside the model, with a tick between each plane's own contrast and one for all
CONTRASTED = ("planes", "sections")
#: that tick's label, on the result's figure and the window's page
SAME_CONTRAST = "global contrast"


def _draw(name: str):
    def draw(figure, fit, same_contrast: bool = False, units: str = "nm"):
        from uipsf.diagnostics import scan_figures as sf
        if name == "alignment":
            return sf.draw_alignment(figure, fit.row)
        if name in CONTRASTED:
            return getattr(sf, f"draw_{name}")(figure, fit, same_contrast=same_contrast)
        if name == "pupil":
            return sf.draw_pupil(figure, fit, units=units)
        return getattr(sf, f"draw_{name}")(figure, fit)
    return draw


#: each figure's drawing, ``draw(figure, fit, same_contrast=False, units="nm")``: the plugin's result, the
#: window's pages and the report
_DRAW = {name: _draw(name) for name in FIGURES}


def _plot(fit, name: str, units: str = "nm") -> Plot:
    if name in CONTRASTED:                       # a tick on the figure: a redraw, not a run
        return Plot(lambda f, switches: _DRAW[name](f, fit, same_contrast=switches.get(SAME_CONTRAST, False)),
                    panels=2, size=_SIZES[name], switches={SAME_CONTRAST: False})
    return Plot(lambda f: _DRAW[name](f, fit, units=units), panels=2, size=_SIZES[name])


def _na_start(pattern: str, beam: BeamPart) -> float:
    if beam.na_start:
        return float(beam.na_start)
    return 1.0 if pattern == "none" else 1.2


def _rotation_start(mask: PatternPart, slm: str) -> float:
    from ..calibrate.scanned import pattern_rotation
    return float(mask.rotation_deg) if mask.rotation_deg is not None else pattern_rotation(slm)


def scan_options(settings: ScannedBeamSettings, slm: str = "", name: str = "", said: Optional[dict] = None):
    """The settings as `uipsf.workflows.scan_beads.ScanOptions`: the pattern resolved from the file, the optics
    on *auto* from what the file says (``said``) else the microscope's (`optics`), every value field
    typed held (`ScanOptions.fixed`), an overfilled objective as the skill fits it (the iris held open and
    centred, a flat fill), and the beam held at another fit's with *beam from*."""
    import dataclasses

    from uipsf.workflows.scan_beads import ScanOptions, beam_of, parse_modes

    from ..calibrate.scanned import pattern_of
    pattern = settings.pattern if settings.pattern != "auto" else pattern_of(slm, name)
    b, m, o, d, f, s = settings.beam, settings.mask, settings.objective, settings.detector, settings.fit, settings.scan
    seen, _ = optics(settings, said)
    iris = seen["iris"]
    overfilled = iris == "overfilled"
    fixed: Dict[str, object] = {}
    same: Dict[str, object] = {}
    if b.beam_from:
        row = _beam_row(b.beam_from)
        if row is None:
            raise ValueError(f"cannot read a scanned beam result from {b.beam_from}")
        same, fixed = beam_of(row)
    elif overfilled:                             # the objective's aperture cuts: an iris held open and centred
        fixed.update(na=seen["na"] * OVERFILLED_NA, iris_centre=[0.0, 0.0])
    else:
        if b.na is not None:
            fixed["na"] = b.na
        if b.iris_x is not None or b.iris_y is not None:
            fixed["iris_centre"] = [b.iris_x, b.iris_y]
    fill = same.get("fill", "flat" if overfilled else b.fill)
    if not b.beam_from:
        if fill == "gauss" and b.fill_width is not None:
            fixed["fill"] = b.fill_width
        if fill == "flat" and b.fall_off is not None:
            fixed["gamma"] = b.fall_off
    polarisation = b.polarisation if b.polarisation != "auto" else ("linear" if pattern == "half-moon"
                                                                     else "learnt")
    chi = {"linear": 0.0, "circular +": 45.0, "circular -": -45.0}.get(polarisation)
    if chi is not None:
        fixed["ellipticity_deg"] = chi
    if b.angle_deg is not None:
        fixed["angle_deg"] = b.angle_deg
    for name_, value, kinds in (("mask_alpha", m.step, ("top-hat", "half-moon", "vortex")),
                                ("mask_offset", m.offset, ("half-moon",)),
                                ("mask_rotation_deg", m.rotation_deg, ("half-moon",)),
                                ("mask_delta", m.delta, ("half-moon",)),
                                ("mask_radius", m.radius, ("top-hat",))):
        if value is not None and pattern in kinds:
            fixed[name_] = value
    if pattern in ("top-hat", "vortex") and (m.centre_x is not None or m.centre_y is not None):
        fixed["mask_centre"] = [m.centre_x, m.centre_y]
    if seen["apd_um"] and not d.offset:
        fixed["detector_offset_nm"] = [0.0, 0.0]
    r = settings.retarder
    order = {"none": 0, "m = 1": 1, "m = 2": 2}[r.plate]
    if order:
        if r.rotation_deg is not None:
            fixed["retarder_rotation_deg"] = r.rotation_deg
        if r.retardance is not None:
            fixed["retarder_retardance"] = r.retardance
        if r.centre_x is not None or r.centre_y is not None:
            fixed["retarder_centre"] = [r.centre_x, r.centre_y]
    options = ScanOptions(
        na=seen["na"], n_imm=o.n_imm, n_med=o.n_med, excitation_nm=seen["excitation_nm"],
        emission_nm=seen["emission_nm"],
        bead_radius_nm=o.bead_nm / 2, flip=s.flip, z_max_um=s.z_range_um, modes=parse_modes(b.modes),
        na_start=_na_start(pattern, b), fill=fill, iris=True, iris_z_mm=seen["iris_mm"] if iris == "shadow" else 0.0,
        f_obj_mm=seen["focal_mm"], slm_to_bfp=seen["slm_to_bfp"], polarisation="linear" if chi == 0.0 else "elliptical",
        mask=pattern, mask_radius=m.radius_start, mask_rotation_deg=_rotation_start(m, slm), mask_charge=m.charge,
        balance=m.balance and pattern in ("top-hat", "half-moon"), retarder=order,
        retarder_rotation_deg=r.rotation_deg or 0.0, retarder_hwp=bool(order) and r.setup == "circular + HWP",
        apd_um=seen["apd_um"],
        pinhole_mag=seen["pinhole_mag"], per_plane=f.photons == "per plane",
        bleach_order=BLEACH_ORDER if f.photons == "bleaching" else 0, background=f.background,
        edge_columns=f.edge_columns, fixed=fixed, grid=f.grid, iters=f.iterations, starts=f.starts,
        correlations=f.errors)
    return dataclasses.replace(options, **same)


#: results read for *beam from*, by (path, modification time)
_ROWS: Dict[Tuple[str, float], dict] = {}


def _beam_row(path: str) -> Optional[dict]:
    """The result line of a saved fit (`save_result`), or None when it cannot be read."""
    p = Path(path)
    try:
        key = (str(p), p.stat().st_mtime)
        if key not in _ROWS:
            _ROWS.clear()
            _ROWS[key] = json.loads(p.read_text(encoding="utf-8"))["result"]
        return _ROWS[key]
    except (OSError, ValueError, KeyError):
        return None


def _seen(path: str, nm_per_v, stack: str = "") -> dict:
    from ..calibrate.scanned import describe_scan
    p = Path(path)
    key = (f"{p}|{nm_per_v}|{stack}", p.stat().st_mtime)
    if key not in _SEEN:
        _SEEN.clear()
        _SEEN[key] = describe_scan(p, nm_per_v, stack)
    return _SEEN[key]


def iris_of(settings: "ScannedBeamSettings") -> str:
    """*what sets the NA* as the fit takes it: on *auto* the microscope's -- the PhaseFLUX's iris, which stands
    65 mm before its SLM and casts a Fresnel shadow; an Abberior's SLM, used in its first order, so only the
    area its grating covers reaches the sample, a hard edge in a plane conjugate to the pupil (a disc) -- and
    for a microscope not known, a disc."""
    return str(optics(settings)[0]["iris"])


def _scan_record(scan, settings: ScannedBeamSettings) -> dict:
    """What the result line keeps of where the scan came from: an .msr's stack, the bead cut out of the field
    and its box, how many beads the field held, and the optics as the fit took them and from where."""
    scope = microscope_of(settings)
    values, origin = optics(settings, scan.optics, scope)
    out = {"optics": values, "optics_from": origin, "microscope": scope[0] or None,
           "microscope_version": scope[2]}
    if scan.stack_name:
        out["stack"] = scan.stack_name
    if scan.bead:
        out.update(bead=scan.bead, box_px=list(scan.box))
    if scan.beads:
        out["beads_in_field"] = scan.beads
    if scan.optics:
        out["file_optics"] = {k: v for k, v in scan.optics.items() if k != "lasers"}
    if scan.slm_settings:
        out["slm_settings"] = scan.slm_settings
    out["iris"] = values["iris"]
    return out


#: an entry of the window's list: a file, and which of its scans -- "<path>::<stack>::<bead>"
ENTRY_SEP = "::"


def scan_entry(path, stack: str = "", bead: int = 0) -> str:
    """One scan of a file as a string the window lists and keeps its results by: the path alone for a file's
    one stack, whole; else the path, the stack and the bead (`split_entry`)."""
    if not stack and not bead:
        return str(path)
    return ENTRY_SEP.join((str(path), stack, str(int(bead or 0))))


def split_entry(entry: str) -> Tuple[str, str, int]:
    """(path, stack, bead) of a `scan_entry`."""
    parts = str(entry).split(ENTRY_SEP)
    if len(parts) != 3:
        return str(entry), "", 0
    return parts[0], parts[1], int(parts[2] or 0)


def entries_of(path, box_um: float = 1.0) -> List[str]:
    """The scans a file holds, as the window lists them: a TIFF's one; an .msr's lit z stacks
    (`calibrate.scanned.msr_stacks`), a bead each of every one, found as a fit will find them."""
    from ..calibrate import scanned
    if not scanned.is_msr(path):
        return [str(path)]
    from ..io import obf
    out = []
    infos = obf.stacks(path)
    for s in scanned.msr_stacks(path):
        data = obf.read_stack(path, infos[s.index]).astype(float)
        found = scanned.find_beads(data, s.step_nm, box_um)
        out += [scan_entry(path, s.name, k) for k in range(1, len(found) + 1)] or [scan_entry(path, s.name, 0)]
    return out


def entry_label(entry: str) -> str:
    """An entry as the list shows it: "Zstacks.msr  Ch1 {13}  bead 2"."""
    path, stack, bead = split_entry(entry)
    return "  ".join([Path(path).name] + ([stack] if stack else []) + ([f"bead {bead}"] if bead else []))


def _named(path, tag: str, suffix: str) -> Path:
    stem = Path(path).stem + (f"_{tag}" if tag else "")
    return Path(path).with_name(stem + suffix)


def result_path(path, tag: str = "") -> Path:
    """Where a scan's result is saved: ``<scan>_beam.json`` beside it; ``<scan>_<tag>_beam.json`` for one of a
    file's several (`calibrate.scanned.Scan.tag`: an .msr's stack, a bead)."""
    return _named(path, tag, "_beam.json")


def save_result(path, row: dict, settings, parameters: Optional[dict] = None, tag: str = "") -> Path:
    """The result line, the settings and the model's parameters as ``<scan>_beam.json`` beside the scan: what a
    log of the microscope's days reads (§8a step 5), what *beam from* takes, and what `open_saved` draws again
    without fitting."""
    where = result_path(path, tag)
    entry = {"plugin": "Localize/Scanned beam calibration", "version": ScannedBeamCalibration.version,
             "settings": asdict(settings), "result": row}
    if parameters is not None:
        entry["parameters"] = {k: v.detach().cpu().numpy().tolist() for k, v in parameters.items()}
    where.write_text(json.dumps(entry, indent=1, default=_jsonable), encoding="utf-8")
    return where


def report_path(path, tag: str = "") -> Path:
    """Where a scan's report is written: ``<scan>[_<tag>]_beam.pdf`` beside it."""
    return _named(path, tag, "_beam.pdf")


def model_path(path, tag: str = "") -> Path:
    """Where a scan's model file is written: ``<scan>[_<tag>]_beam.h5`` beside it."""
    return _named(path, tag, "_beam.h5")


def export_model(fitted, path) -> Path:
    """The fit as uipsf's scanned-beam model file (`uipsf.export.scanned_model`, model-file version 8): its
    description and parameters with their errors, for uipsf to build it again, and the input field at the back
    aperture and the focal intensity, for SimuFLUX in MATLAB (``h5read``)."""
    from uipsf.export.scanned_model import save_scanned_model
    path = Path(path)
    save_scanned_model(fitted.fit, path)
    return path


# ------------------------------------------------------------------------------------------- the report

#: the comparison table's columns: the window's results table and the report's first page
COLUMNS = ("scan", "pattern", "½ dev / position", "NA", "beam vs axis, µm", "pattern vs beam, µm", "step, π",
           "Strehl", "tilt x / y, nm/µm", "seconds")
#: A4, portrait, in inches: the text pages
_A4 = (8.27, 11.69)


def table_row(fitted) -> list:
    """A fitted scan's numbers for the comparison table (`COLUMNS`), in the microscope's units."""
    from uipsf.workflows.scan_beads import offset, overfilled, pattern_offset, pupil_um
    row = fitted.fit.row
    um, mask = pupil_um(row), row.get("mask", "none")
    beam = pattern = step = ""
    if row.get("iris_centre") is not None and not overfilled(row):
        beam = ", ".join(f"{v * um:+.0f}" for v, _ in offset(row, "iris_centre"))
    elif row.get("fill_centre"):
        beam = ", ".join(f"{v * um:+.0f}" for v, _ in offset(row, "fill_centre"))
    if mask == "half-moon":
        pattern = f"{pattern_offset(row)[0] * um:+.0f} across"
    elif mask != "none" and row.get("iris_centre") is not None:
        pattern = ", ".join(f"{v * um:+.0f}" for v, _ in offset(row, "m_centre", "iris_centre"))
    if mask != "none":
        step = f"{row['mask_params'].get('alpha', float('nan')):.3f}"
    tilt = (row.get("tilt") or {}).get("data")
    lit = row.get("lit") or {}
    return [fitted.name, mask, f"{row['half_deviance'] / max(row['pixels'], 1):.2f}", f"{row['na']:.3f}", beam,
            pattern, step, f"{lit['strehl']:.2f}" if lit else "",
            f"{tilt[0]:+.0f} / {tilt[1]:+.0f}" if tilt else "", f"{row.get('seconds', '')}"]


def changed_settings(settings: ScannedBeamSettings) -> List[Tuple[str, str]]:
    """(name, value) of every setting that differs from the plugin's defaults, by its dotted name: what the
    report says the fit ran with, the rest being the defaults (the PhaseFLUX's)."""
    from ..presets import flatten
    now, default = flatten(asdict(settings)), flatten(asdict(ScannedBeamSettings()))
    labels = _labels(ScannedBeamSettings)
    skip = {"path", "save", "report", "model_file", "log", *SHOWN_ONLY}
    return [(labels.get(k, k), "empty: learnt" if v is None else str(v)) for k, v in now.items()
            if k not in skip and v != default.get(k)]


def _labels(cls, prefix: str = "", title: str = "") -> Dict[str, str]:
    """Every field's dotted name -> its label as the form shows it, under its part's: "objective › NA"."""
    from ..params import _META
    out = {}
    for f in dataclasses.fields(cls):
        info = f.metadata.get(_META)
        label = (info.label if info is not None and info.label else f.name)
        if isinstance(f.default_factory, type) and dataclasses.is_dataclass(f.default_factory):
            out.update(_labels(f.default_factory, f"{prefix}{f.name}.", f"{title}{label} › "))
        else:
            unit = f" ({info.unit})" if info is not None and info.unit else ""
            out[prefix + f.name] = f"{title}{label}{unit}"
    return out


def fitted_when(fitted) -> str:
    """When a fit was made: its row's date, a saved result's file time for one fitted before rows kept it."""
    when = fitted.fit.row.get("fitted")
    if when:
        return when.replace("T", " ")
    if fitted.saved is not None and Path(fitted.saved).exists():
        return datetime.fromtimestamp(Path(fitted.saved).stat().st_mtime).isoformat(sep=" ", timespec="seconds")
    return ""


class _TextPages:
    """Lines put down an A4 page after another, a new page when one is full: the report's text, which is as
    long as the warnings and the settings make it."""

    def __init__(self, pdf):
        from matplotlib.figure import Figure
        self.pdf, self.Figure = pdf, Figure
        self.figure, self.y = Figure(figsize=_A4), 0.95

    @staticmethod
    def height(size: float) -> float:
        return size / 72 / _A4[1] * 1.35

    def room(self, h: float) -> None:
        if self.y - h < 0.05:
            self.pdf.savefig(self.figure)
            self.figure, self.y = self.Figure(figsize=_A4), 0.95

    def put(self, text: str, size: float = 10, weight: str = "normal", width: int = 95, gap: float = 0.006,
            x: float = 0.07, color: str = "black") -> None:
        import textwrap
        for line in textwrap.wrap(text, width) or [""]:
            self.room(self.height(size))
            self.figure.text(x, self.y, line, fontsize=size, weight=weight, va="top", color=color)
            self.y -= self.height(size)
        self.y -= gap

    def pairs(self, pairs, size: float = 8.8) -> None:
        """(what, value) in two columns, each wrapped in its own."""
        import textwrap
        for what, value in pairs:
            w = textwrap.wrap(what, 52) or [""]
            v = [x for part in str(value).split("\n") for x in textwrap.wrap(part, 44)] or [""]
            n = max(len(w), len(v))
            self.room(n * self.height(size))
            for k in range(n):
                if k < len(w):
                    self.figure.text(0.07, self.y, w[k], fontsize=size, va="top", color="0.25")
                if k < len(v):
                    self.figure.text(0.56, self.y, v[k], fontsize=size, va="top")
                self.y -= self.height(size)
            self.y -= 0.004

    def close(self) -> None:
        self.pdf.savefig(self.figure)


def _comparison_page(pdf, fitted_list) -> None:
    """The comparison table (`COLUMNS`), a row per scan, on a landscape A4 page."""
    from matplotlib.figure import Figure
    figure = Figure(figsize=(_A4[1], _A4[0]))
    figure.text(0.04, 0.95, f"Scanned beam calibration: {len(fitted_list)} scans", fontsize=14, weight="bold",
                va="top")
    rows = []
    for f in fitted_list:
        try:
            values = [str(v) for v in table_row(f)]
            values[0] = ("⚠ " if f.warnings else "") + values[0]
            rows.append(values)
        except Exception as error:                      # noqa: BLE001 -- a row that cannot be read: said in it
            rows.append([f.name, f"{type(error).__name__}: {error}"] + [""] * (len(COLUMNS) - 2))
    ax = figure.add_axes((0.03, 0.08, 0.94, 0.8))
    ax.set_axis_off()
    table = ax.table(cellText=rows, colLabels=list(COLUMNS), loc="upper center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.auto_set_column_width(list(range(len(COLUMNS))))
    figure.text(0.04, 0.04, "positions in µm at the back aperture; ⚠: the fit has warnings, on its own page",
                fontsize=7, color="0.3")
    pdf.savefig(figure)


def _scan_pages(pdf, fitted, units: Optional[str] = None) -> None:
    """One scan's pages: its name, date, key numbers, warnings and changed settings, then the five figures;
    the aberrations in ``units``, the fit's *aberration units* when None."""
    from matplotlib.figure import Figure
    text = _TextPages(pdf)
    text.put(fitted.name, 16, "bold", width=60, gap=0.004)
    text.put(str(fitted.path), 8, width=125, color="0.3")
    when = fitted_when(fitted)
    text.put(("fitted " + when if when else "") + (f"; saved as {Path(fitted.saved).name}" if fitted.saved
                                                   else ""), 9, width=120, gap=0.02)
    text.put("Key numbers", 12, "bold")
    units = units or fitted.settings.units
    text.pairs(key_numbers(fitted.fit.row, units))
    text.y -= 0.01
    if fitted.warnings:
        text.put("Warnings", 12, "bold", color="#c06000")
        for warning in fitted.warnings:
            text.put("⚠ " + warning, 9.5, width=100)
        text.y -= 0.01
    changed = changed_settings(fitted.settings)
    text.put("Settings changed from the defaults", 12, "bold")
    if changed:
        text.pairs(changed)
    else:
        text.put("none: the PhaseFLUX confocal's defaults", 9.5)
    text.y -= 0.01
    text.put("±: Poisson uncertainty, a lower bound.  Pupil positions in µm at the objective's back aperture and, "
             f"÷{fitted.fit.row.get('slm_to_bfp', 4.0):g}, at the SLM.", 8, width=125, color="0.3")
    text.close()
    for name in FIGURES:
        figure = Figure(figsize=_SIZES[name], layout="tight")
        try:
            _DRAW[name](figure, fitted.fit, units=units)
        except Exception as error:                      # noqa: BLE001 -- one figure that fails: said in its place
            figure.clear()
            figure.text(0.05, 0.5, f"{name}: {type(error).__name__}: {error}", fontsize=10)
        figure.suptitle(f"{fitted.name}: {name}", fontsize=9, x=0.01, ha="left")
        pdf.savefig(figure)


def write_report(fitted_list, path, units: Optional[str] = None) -> Path:
    """A PDF of the fits in ``fitted_list`` (`Fitted`, from `fit_one` or `open_saved`): for several, the
    comparison table first; then each scan's text page and its five figures, drawn by the window's functions
    at the plugin's sizes (`FIGURES`, `_SIZES`).  Agg figures, never pyplot: written from a worker, a chain or
    a script alike.  The aberrations in ``units`` (`UNIT_CHOICES`), each fit's own *aberration units* when None;
    phase steps in π."""
    from matplotlib.backends.backend_pdf import PdfPages
    fitted_list = list(fitted_list)
    if not fitted_list:
        raise ValueError("no fit to report")
    path = Path(path)
    with PdfPages(path) as pdf:
        if len(fitted_list) > 1:
            _comparison_page(pdf, fitted_list)
        for fitted in fitted_list:
            _scan_pages(pdf, fitted, units)
        info = pdf.infodict()
        info["Title"] = "Scanned beam calibration: " + ", ".join(f.name for f in fitted_list)
        info["Creator"] = "smappy"
    return path


def _jsonable(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ------------------------------------------------------------------------------------------- the log

#: the log's file name, in *log folder* or the configuration directory
LOG_NAME = "scanned_beam_log.jsonl"


def log_path(settings: "ScannedBeamSettings") -> Path:
    """Where fits are logged: *log folder*'s ``scanned_beam_log.jsonl``, the configuration directory's when
    it is empty."""
    from ..config import config_dir
    folder = Path(settings.log).expanduser() if settings.log.strip() else config_dir()
    return folder / LOG_NAME


def settings_hash(settings: "ScannedBeamSettings") -> str:
    """A short hash of what the fit ran with -- every setting but the scan (its file, stack and bead), where it
    is written and what is written -- so that a log's lines fitted alike group together."""
    import hashlib
    values = asdict(settings)
    for name in ("path", "stack", "bead", "save", "report", "model_file", "log", *SHOWN_ONLY):
        values.pop(name, None)
    text = json.dumps(values, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def log_numbers(row: dict) -> Dict[str, object]:
    """The row's key numbers as numbers, for a log read over months (§8a step 5): what `key_numbers` says,
    without its words -- the alignment in µm at the back aperture."""
    from uipsf.workflows.scan_beads import offset, overfilled, pattern_offset, pupil_um
    um = pupil_um(row)
    out: Dict[str, object] = {"pattern": row.get("mask", "none"),
                              "half_deviance_per_position": row["half_deviance"] / max(row["pixels"], 1),
                              "na": row.get("na"), "bead_xyz_nm": row.get("xyz")}
    if row.get("iris_centre") is not None and not overfilled(row):
        out["beam_vs_axis_um"] = [v * um for v, _ in offset(row, "iris_centre")]
    elif row.get("fill_centre"):
        out["beam_vs_axis_um"] = [v * um for v, _ in offset(row, "fill_centre")]
    mask = row.get("mask", "none")
    if mask == "half-moon":
        out["pattern_across_line_um"] = pattern_offset(row)[0] * um
    elif mask != "none" and row.get("iris_centre") is not None:
        out["pattern_vs_beam_um"] = [v * um for v, _ in offset(row, "m_centre", "iris_centre")]
    m = row.get("mask_params") or {}
    for key in ("alpha", "radius", "balance"):
        if key in m:
            out[f"pattern_{key}"] = m[key]
    lit = row.get("lit")
    if lit:
        out.update(rms_waves=lit["rms_waves"], strehl=lit["strehl"], zernike_waves=lit["modes_waves"])
    if (row.get("tilt") or {}).get("data"):
        out["tilt_nm_per_um"] = row["tilt"]["data"]
    if row.get("pinhole_offset_nm"):
        out["detector_offset_nm"] = row["pinhole_offset_nm"]
    if row.get("retarder"):
        out["retarder"] = {k: row["retarder"][k] for k in ("order", "rotation_deg", "retardance", "centre")
                           if k in row["retarder"]}
    return out


def log_fit(fitted: "Fitted") -> Path:
    """One line appended to the log (`log_path`) for a fit: when, which scan (and stack), where its result
    went, its key numbers (`log_numbers`) and the settings' hash, and the microscope and its database entry's
    ``version`` (None: the current entry) -- None for a microscope not known."""
    row = fitted.fit.row
    entry = {"date": row.get("fitted") or datetime.now().isoformat(timespec="seconds"),
             "scan": str(fitted.path), "stack": row.get("stack"), "bead": row.get("bead"),
             "result": str(fitted.saved) if fitted.saved is not None else None,
             "numbers": log_numbers(row), "settings": settings_hash(fitted.settings),
             "plugin_version": ScannedBeamCalibration.version, "microscope": row.get("microscope"),
             "microscope_version": row.get("microscope_version")}
    path = log_path(fitted.settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=_jsonable) + "\n")
    return path


# ------------------------------------------------------------------------------------------- what is said

def key_numbers(row: dict, units: str = "nm") -> List[Tuple[str, str]]:
    """(what, value) for the result's text: the essentials in plain words, the alignment in µm at the back
    aperture and at the SLM, the aberrations in ``units`` (`UNIT_CHOICES`), every phase step and retardance in π.
    As the PhaseFLUX reports' first page (`confocal_report.py`)."""
    from uipsf.workflows.scan_beads import (
        na_sd,
        offset,
        overfilled,
        pattern_offset,
        pupil_um,
        sigmoid_sd,
    )
    sd = row.get("std", {})
    fixed = row.get("fixed") or {}
    beam_from = row.get("beam_from")

    def held(name):
        return f" (from {beam_from})" if beam_from and name in ("na", "iris_centre") else \
            " (held)" if name in fixed else ""

    def pm(x, s, fmt):
        sfmt = fmt.lstrip("+")
        if s and s < 0.001:
            sfmt = ".4f"
        return f"{x:{fmt}} ± {s:{sfmt}}" if s else f"{x:{fmt}}"
    out = [("fit quality, ½ deviance per scan position (1 = Poisson noise)",
            f"{row['half_deviance'] / max(row['pixels'], 1):.2f}")]
    if overfilled(row):
        out.append(("excitation NA", f"the objective's ({row.get('objective_na', 1.45):g}): overfilled"))
    else:
        out.append(("excitation NA (set by the iris)", pm(row["na"], na_sd(row), ".3f") + held("na")))
    lit = row.get("lit")
    if lit:
        from uipsf.diagnostics.scan_figures import wave_factor
        k_units, label = wave_factor(row.get("excitation_nm", 640.0), units)
        fmt = ".0f" if label == "nm" else ".3f"
        big = sorted(lit["modes_waves"].items(), key=lambda kv: -abs(kv[1]))[:3]
        out.append(("aberrations over the lit pupil", f"{lit['rms_waves'] * k_units:{fmt}} {label} RMS, "
                    f"Strehl {lit['strehl']:.2f}; largest: "
                    + ", ".join(f"{k} {v * k_units:+{fmt}}" for k, v in big) + f" {label}"
                    + (f" (from {beam_from})" if beam_from else "")))
    um = pupil_um(row)
    k = row.get("slm_to_bfp", 4.0)

    def at(o):
        bfp = ", ".join(f"{v * um:+.0f} ± {max(e * um, 1):.0f}" for v, e in o)
        slm = ", ".join(f"{v * um / k:+.0f}" for v, _ in o)
        return f"{bfp} µm at the back aperture ({slm} at the SLM)"
    if overfilled(row):
        if row.get("fill_centre"):
            out.append(("the Gaussian beam's centre vs the objective's axis (x, y)", at(offset(row, "fill_centre"))))
    elif row.get("iris_centre") is not None:
        out.append(("the beam (iris) vs the objective's axis (x, y)", at(offset(row, "iris_centre"))
                    + held("iris_centre")))
        if row.get("mask") == "half-moon":
            v, e = pattern_offset(row)
            out.append(("the SLM's step line vs the beam, across the line",
                        f"{v * um:+.0f} ± {max(e * um, 1):.0f} µm at the back aperture ({v * um / k:+.0f} at the "
                        "SLM)" + held("mask_offset")))
        elif row.get("mask", "none") != "none":
            out.append(("the SLM pattern vs the beam (x, y)", at(offset(row, "m_centre", "iris_centre"))
                        + held("mask_centre")))
    m = row.get("mask_params") or {}
    if row.get("mask") == "top-hat":
        rad_sd = sigmoid_sd(m["radius"], 0.2, 0.98, sd.get("m_radius", 0.0))
        out += [("top-hat radius", f"{pm(m['radius'], rad_sd, '.3f')} objective pupil radii, "
                 f"{m['radius'] * row.get('objective_na', 1.45) / row['na']:.2f} of the lit radius"),
                ("top-hat phase step", f"{pm(m['alpha'], sd.get('m_alpha', 0), '.3f')} π" + held("mask_alpha"))]
    elif row.get("mask") == "half-moon":
        out.append(("half-moon phase step and step line's direction (0° along the scan's x)",
                    f"{pm(m['alpha'], sd.get('m_alpha', 0), '.2f')} π{held('mask_alpha')}, "
                    f"{np.degrees(m.get('rotation', 0.0)):+.1f}°{held('mask_rotation_deg')}"))
        if "delta" in m:
            out.append(("phase of the half without the step",
                        f"{pm(m['delta'] / np.pi, sd.get('m_delta', 0) / np.pi, '+.3f')} π{held('mask_delta')}"))
    if "balance" in m:
        out.append(("SLM balance, step region over the other", f"{m['balance']:.3f} in field, "
                    f"{m['balance'] ** 2:.3f} in intensity"))
    if row.get("mask") == "vortex":
        out.append(("vortex phase step and charge",
                    f"{pm(m['alpha'], sd.get('m_alpha', 0), '.3f')} π{held('mask_alpha')}, "
                    f"charge {m.get('charge', 1):+d}"))
    if row.get("retarder"):
        out += _retarder_numbers(row, pm, held)
    t = row.get("tilt")
    if t:
        on = t.get("beam on axis")

        def three(i):
            return f"{t['data'][i]:+.0f} / {t['model'][i]:+.0f}" + (f" / {on[i]:+.0f}" if on else "")
        out.append(("tilt of the focus, nm per µm of z: data / model" + (" / beam on axis" if on else ""),
                    f"x {three(0)}, y {three(1)}"))
    if row.get("pinhole_offset_nm"):
        off = row["pinhole_offset_nm"]
        out.append(("detector offset (x, y)", f"{off[0]:+.0f}, {off[1]:+.0f} nm in the sample, "
                    f"{off[0] * row['pinhole_mag'] / 1000:+.0f}, {off[1] * row['pinhole_mag'] / 1000:+.0f} µm "
                    "at the detector"))
    out.append(("bead at (x, y, z)", "{:+.0f}, {:+.0f}, {:+.0f} nm".format(*row["xyz"])))
    return out


def _retarder_numbers(row: dict, pm, held) -> List[Tuple[str, str]]:
    """The vortex retarder's lines of `key_numbers`: its centre at the back aperture only, the plate being
    wherever it stands and not at the SLM."""
    from uipsf.workflows.scan_beads import offset, pupil_um, retarder_rotation_sd, sigmoid_sd
    r, sd = row["retarder"], row.get("std", {})
    w_sd = sigmoid_sd(r["retardance"], 0.25, 0.75, sd.get("r_retardance", 0.0))
    um = pupil_um(row)
    circular = abs(abs(row.get("ellipticity_deg", 0.0)) - 45.0) < 0.05 and "ellipticity_deg" in (row.get("fixed")
                                                                                              or {})
    phase = " (for circular light only a phase, seen where the retardance is off half a wave)" if circular else ""
    after = ", HWP after" if r.get("hwp_after") else ""
    out = [(f"vortex retarder (m = {r['order']}{after}): rotation, retardance",
             f"{pm(r['rotation_deg'], retarder_rotation_sd(row), '.1f')}°{held('retarder_rotation_deg')}{phase}, "
             f"{pm(2 * r['retardance'], 2 * w_sd, '.3f')} π{held('retarder_retardance')}"),
            ("the retarder's centre vs the objective's axis (x, y)",
             ", ".join(f"{v * um:+.0f} ± {max(e * um, 1):.0f}" for v, e in offset(row, "r_centre"))
             + " µm at the back aperture" + held("retarder_centre")),
            ("light into the plate, polarisation ellipse (ψ, χ; χ ±45° circular)",
             f"{row['angle_deg']:+.1f}°{held('angle_deg')}, {row['ellipticity_deg']:+.1f}°"
             f"{held('ellipticity_deg')}")]
    if "zero_fill" in row:
        out.append(("the zero in the focal plane over the peak, from the fitted beam", f"{row['zero_fill']:.3f}"))
    if "azimuthal_share" in row:
        out.append(("light polarised azimuthally (1: the dark zero of a 2-D donut; radial light fills it with E_z)",
                    f"{row['azimuthal_share']:.3f}"))
    return out


def judge(row: dict) -> List[str]:
    """What says the fit failed, from the skill's experience: a deviance of tens, the bead far out in z,
    photons per plane that jump by orders of magnitude."""
    out = []
    per = row["half_deviance"] / max(row["pixels"], 1)
    if per > 10:
        out.append(f"½ deviance {per:.0f} per scan position: the model does not explain the scan -- look at the "
                   "planes; stripes or a background changing between planes want *background* per scan line")
    if abs(row["xyz"][2]) > 1500:
        out.append(f"the bead was put {row['xyz'][2] / 1000:+.1f} µm from the focus: a failed start or an "
                   "unmodelled background; try more *starts* or a background per scan line")
    photons = np.asarray(row.get("photons") or [], float)
    if len(photons) > 2 and photons.min() > 0 and photons.max() / photons.min() > 100:
        out.append("the photons per plane jump by more than 100x: the fit likely failed")
    if row.get("no_curvature"):
        out.append("the likelihood does not see " + ", ".join(row["no_curvature"]) + ": their errors mean nothing")
    r = row.get("retarder")
    if r and r.get("hwp_after") and row.get("zero_fill", 0.0) > 0.05:
        out.append(f"the zero is filled to {row['zero_fill']:.0%} of the peak: with a half-wave plate after the "
                   "vortex retarder it is dark for any input ellipse, so look at the retardance (light left "
                   "unconverted) and the plate's centre")
    elif r and r["order"] == 1 and row.get("azimuthal_share", 1.0) < 0.9:
        out.append(f"only {row['azimuthal_share']:.0%} of the light through the m = 1 retarder is azimuthal: its "
                   "radial part puts E_z in the donut's zero.  Circular light comes out half radial whatever the "
                   "plate's rotation; linear light at ψ is azimuthal with the plate's rotation at 45° + ψ/2")
    return out

