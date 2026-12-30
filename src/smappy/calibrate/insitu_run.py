"""Blinking movies to an in situ PSF calibration: the PSF calibration window's *in situ* method, for a script too.

smappy reads, uipsf learns, as for beads (`pupil`): the movies are read and their molecules found and
chosen here (`insitu`), uipsf learns the pupil in rounds (`uipsf.workflows.insitu_rounds`), and the
result is saved as the bead calibration's are -- a spline the fitter reads, its model inside it.
What differs from beads (`docs/uipsf/plan.md` §9, M5):

* **Frames, not stacks.**  A movie is thousands of frames, read in blocks of ``block_frames``, coarse to
  fine over the whole movie, until ``molecules`` spots pass the selection (`movie_rois`): how many frames
  that takes depends on the density and the field, which a number of frames did not.  The background's
  median runs within a block.
* **The focus** -- where the objective put its focal plane above the coverslip -- is given, or on
  *auto* estimated from the molecules on the coverslip before learning (`focus_from_data`); the rounds
  refine it either way.
* **The start gives the sign** of astigmatism and spherical aberration: a bead model of the microscope
  (*start from*), or the vertical astigmatism -- the microscope entry's for its 3D lens's state
  (`start_astigmatism`), or typed in, with the microscope's sign.  The twin test
  warns when the data clearly want the other.
* **The spline** is the model sampled at the learnt focus through the heights the molecules were at
  (`insitu_spline`), its z either the height above the coverslip or the height above the plane in
  focus (*spline z*).  It is valid for data imaged at that focus.

torch is imported inside the functions, as in `pupil`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from ..plugins import param
from .insitu import InSituROIs, InSituSettings, choose, concatenate, insitu_units, select

SPLINE_Z = (("focus", "above the plane in focus"), ("height", "above the coverslip"))
#: *hold* before 2026-11-27, what of the start was held; now *learn*, what is learnt (`depth.LEARN_CHOICES`, the
#: fitters' words, less *nothing*: a calibration in situ learns), read through `InSituModelSettings.__post_init__`
HOLDS = (("start", "the start's"), ("all", "every aberration"), ("nothing", "nothing"))
HOLD_LEARNS = {"start": "phase", "all": "blur", "nothing": "apodisation"}
LEARNS = (("blur", "focus and blur"), ("phase", "phase"), ("apodisation", "phase and apodisation"))
FOCUS_FITS = (("learnt", "learnt"), ("coverslip", "from the coverslip"), ("typed", "typed"))
#: the spline's z step on auto, nm: a molecule's PSF changes over ~100 nm
SPLINE_DZ_NM = 20.0
#: the heights the spline reaches beyond the used molecules', nm
SPLINE_MARGIN_NM = 100.0


@dataclass
class InSituModelSettings:
    """What in situ learning needs beyond the microscope and the model's choices."""
    focus_nm: Optional[float] = param(None, label="focus", unit="nm", min=0.0,
                                      help="the focal plane's height above the coverslip, as the objective was "
                                           "moved from it; auto: estimated from the molecules on the coverslip")
    # the start's sign is the data's z: from the microscope's entry for its 3D lens's state, so that it is
    # typed only for a microscope the database does not know (shown then, `psf_window`)
    astigmatism_nm: Optional[float] = param(None, label="astigmatism", unit="nm", advanced=True,
                                            help="the start's vertical astigmatism (Noll 6), with the "
                                                 "microscope's sign; auto: the microscope's, for its 3D lens; "
                                                 "not used with start from")
    learn: str = param("phase", label="learn", choices=LEARNS,
                       help="the focus and the blur alone, the start's whole pupil held; the phase up to the order "
                            "too, γ (the apodisation) and the phase above it held from start from or the "
                            "microscope's pupil, else the microscope's γ; or the apodisation too, the focus then "
                            "pinned")
    # before 2026-11-27: what was held (`HOLDS`), folded into *learn* when read
    hold: str = param("", label="hold", hidden=True, help="before 2026-11-27: what was held; now learn")
    focus_fit: str = param("learnt", label="focus fit", choices=FOCUS_FITS,
                           help="learnt with the pupil; from the coverslip: set by the lowest molecules' edge "
                                "each round, not fitted; typed: held at focus")
    coverslip: bool = param(True, label="on the coverslip",
                            help="the sample touches the coverslip: its lowest molecules pin the focus")
    max_rounds: int = param(4, label="rounds", min=1, max=8,
                            help="at most this many rounds of localising every molecule, choosing and learning")
    spline_z: str = param("focus", label="spline z", choices=SPLINE_Z,
                          help="what the spline's z is: the height above the plane in focus, or above the "
                               "coverslip")

    def __post_init__(self):
        from .depth import learn_key
        if self.hold:
            self.learn = HOLD_LEARNS.get(self.hold, self.learn)
            self.hold = ""
        self.learn = learn_key(self.learn)

    @property
    def held(self) -> str:
        """What of the start is held, the old *hold*'s words: "all", "start" or "nothing"."""
        from .depth import LEARN_HOLDS
        return LEARN_HOLDS[self.learn]


# ------------------------------------------------------------------ reading the movies

#: blocks read from each movie before the selection is asked whether it has enough: spread over the whole
#: movie, so that a movie dense enough to fill every bin from its first block is still sampled through its
#: whole length -- its bleaching, its drift of focus, the late sparse frames
MIN_BLOCKS = 10
#: with *field dependence*: each z bin drawn evenly from this many by this many regions of the field
#: (`insitu.spread_draw`), and the coverslip's edge measured in 3 × 3 (`edge_over_field`); a focus that moves
#: by more than `EDGE_SPAN_NM` over the field against the coverslip is warned about
FIELD_TILES, EDGE_TILES, EDGE_SPAN_NM = 4, 3, 150.0
#: reading stops, with z bins still short, once one bin has this many times its share passing: the short ones
#: are short in these data (below the coverslip, the outermost heights), not for want of frames read
SPARSE_FACTOR = 20


def block_order(n_frames: int, block: int) -> list[int]:
    """Every block's first frame in the order they are read: coarse to fine over the whole movie (the van der
    Corput sequence: 0, ½, ¼, ¾, ⅛, ...), so that wherever reading stops, what was read is spread over all
    of it.  A movie shorter than a block is one block."""
    n = max(1, n_frames // block)
    order, seen, i = [], set(), 0
    while len(order) < n:
        v, f, k = 0.0, 0.5, i
        while k:
            v, k, f = v + f * (k & 1), k >> 1, f / 2
        b = int(v * n)
        if b not in seen:
            seen.add(b)
            order.append(b * block)
        i += 1
    return order


def enough(units, settings: InSituSettings) -> tuple[bool, int]:
    """(whether reading can stop, how many pass the selection): every z bin has its share passing, or one
    has `SPARSE_FACTOR` times it (`quotas` then fills from the others)."""
    state, bins, _ = select(units, settings)
    passing = np.array([st in ("used", "held out", "not drawn") for st in state], bool)
    if not passing.any():
        return False, 0
    pools = np.bincount(bins[passing], minlength=settings.bins)
    need = settings.per_bin
    return bool((pools >= need).all() or pools.max() >= SPARSE_FACTOR * need), int(passing.sum())


def movie_rois(paths, settings: InSituSettings | None = None, camera=None, progress=None) -> InSituROIs:
    """The molecules of the movies at ``paths``, found per block and chosen over all of them at once.  Blocks
    are read from all movies in turn, each coarse to fine (`block_order`), at least `MIN_BLOCKS` of each, until
    the selection has enough (`enough`) or the movies are read.  ``camera`` defaults to the first movie's, as a
    fit would resolve it (`pupil.camera_for`)."""
    from ..camera import to_photons
    from ..io.tiff import open_stack
    from .pupil import camera_for, pixel_size_nm
    from .input import discover_acquisitions
    s = settings or InSituSettings()
    # folders to the acquisitions in them, as the window's Stacks page lists them: its movie indices are these
    paths = [str(p) for p in discover_acquisitions(paths)] if paths else []
    if not paths:
        raise ValueError("no movies")
    camera = camera if camera is not None else camera_for(paths[0])
    s = s.resolved(pixel_size_nm(camera))
    read_noise = float(camera.readout_variance)
    plan = [(m, path, open_stack(path)) for m, path in enumerate(paths)]
    orders = [block_order(src.n_frames, s.block_frames) for _, _, src in plan]
    # the movies in turn, block by block: a short movie runs out and the others go on
    blocks = [(m, orders[m][j]) for j in range(max(map(len, orders))) for m in range(len(plan))
              if j < len(orders[m])]
    first = sum(min(MIN_BLOCKS, len(o)) for o in orders)
    parts, candidates, read = [], 0, {m: [] for m in range(len(plan))}
    passing = 0
    for k, (m, start) in enumerate(blocks):
        if progress is not None:
            progress({"message": f"finding molecules: block {k + 1}, {passing} of {s.molecules} so far",
                      "fraction": min(0.99, max(k / len(blocks), passing / s.molecules))})
        src = plan[m][2]
        stop = min(start + s.block_frames, src.n_frames)
        frames = np.concatenate([b for _, b in src.frames(chunk=s.block_frames, start=start, stop=stop)])
        u, n = insitu_units(to_photons(frames, camera), s, read_noise)
        parts.append((u, start, m))
        read[m].append(start)
        candidates += n
        if k + 1 >= first:
            done, passing = enough(concatenate(parts), s)
            if done:
                break
    sources = [{"path": path, "frames": src.n_frames, "read": sorted(read[m]), "block": s.block_frames}
               for m, path, src in plan]
    rois = choose(concatenate(parts), candidates, pixel_size_nm(camera), s, read_noise,
                  float(camera.excess_noise), sources, camera)
    rois.messages.append(f"{len(parts)} of {len(blocks)} blocks of {s.block_frames} frames read")
    return rois


# ------------------------------------------------------------------ the model and its start

def start_astigmatism(insitu: InSituModelSettings, camera=None) -> tuple[Optional[float], str]:
    """(the start's vertical astigmatism in nm, where it comes from): typed, else the kept pupil's, else the
    microscope entry's for the state its 3D lens was in (``astigmatism_nm``, from bead models of it), else any
    earlier model of it in that state (`microscope_psf.earlier_astigmatism`), else (None, why).  It is what
    sets the sign of z: the twin, every even aberration of the other sign, sees the same molecules mirrored."""
    if insitu.astigmatism_nm is not None:
        return float(insitu.astigmatism_nm), "typed"
    scope = getattr(camera, "microscope", None) or {}
    from ..microscope_db import pupil_of
    kept = (pupil_of(scope) or {}).get("phase_nm") or {}
    if "6" in kept:
        return float(kept["6"]), f"{scope.get('name')}'s objective pupil, for its 3D lens"
    if not scope.get("name"):
        return None, "no microscope recognised"
    # the entry's, else any earlier model of the same microscope, 3D lens state and camera
    # (`microscope_psf.earlier_astigmatism`)
    from ..microscope_db import emission_of
    from .microscope_psf import earlier_astigmatism
    value, where = earlier_astigmatism(scope, emission_of(scope))
    if value is None:
        return None, f"{scope.get('name')}: {where}"
    return float(value), (f"{scope.get('name')}'s, for its 3D lens" if where.startswith("the entry")
                          else where)


def start_shared(model, run_start_from: str, astigmatism_nm: float, wavelength_nm: float, pupil=None):
    """(shared start values, the start model or None): a previous model's (*start from*), else the
    objective's pupil kept with the microscope (``pupil``, `microscope_db.pupil_of`, a bead model's
    description: every phase mode, γ or the magnitude's Zernikes, `uipsf.model.build.start_from`) with the
    vertical astigmatism over it, in radians of the emission wavelength."""
    if run_start_from:
        from uipsf.workflows import start_values

        from .pupil import load_start
        previous = load_start(run_start_from)
        return start_values(model, previous), previous
    from uipsf.model.build import start_from
    pupil_model = model.psf.pupil
    out = start_from(pupil_model, pupil, wavelength_nm)
    if astigmatism_nm and 6 in pupil_model.phase_modes:
        out["pupil.phase"][pupil_model.phase_modes.index(6)] = 2 * math.pi * float(astigmatism_nm) / float(wavelength_nm)
    return out, None


def start_description(previous, kept) -> tuple:
    """(the start's description, where from): the start model's PSF as it describes itself (``previous``, a
    `LearnedPSF`), else the microscope's kept pupil (``kept``, `microscope_db.pupil_of`); (None, "") with
    neither.  One description either way (`uipsf.VectorPSF.describe`), so what in situ holds does not depend
    on where it came from."""
    if previous is not None:
        model = previous.model
        psf = model.channels[0].psf if hasattr(model, "channels") else model.psf
        shared = previous.shared() if callable(getattr(previous, "shared", None)) else previous.shared
        if not hasattr(psf.pupil, "describe"):
            return None, ""
        return psf.describe(shared), "the start model"
    if kept:
        return kept, "the microscope's pupil"
    return None, ""


def held_pupil(previous, kept, order: int, wavelength_nm: float, every: bool = False):
    """What in situ's *hold* the start's holds (`uipsf.model.build.Held`): from the start model (``previous``)
    or else the microscope's kept pupil (`start_description`), the magnitude -- a minimal model's γ, or a
    Zernike model's symmetric modes -- and the phase above ``order`` (the user's decision, November 2026:
    in situ learns σ, the focus and the phase up to the order).  Empty with neither.

    ``every``: the whole pupil, every phase mode whatever its order -- *hold* every aberration, where the
    beads' pupil is taken as the objective's and only what belongs to the sample is learnt (the focus, the
    blur, the coverslip's tilt): the beads' aberrations are known far better than a movie can tell them, and
    with nothing of the pupil to learn the sign of z needs no twin test."""
    from uipsf.model.build import held_from
    description, source = start_description(previous, kept)
    return held_from(description, order, wavelength_nm, every=every, source=source)


# ------------------------------------------------------------------ the spline

def used_heights(run) -> tuple[float, float]:
    """(lowest, highest) height the last round learnt from, nm."""
    params = run.final.calibration.result.params.physical()
    h = params["emitter.xyz"][:, 2].detach().cpu().double().numpy()
    return float(np.min(h)), float(np.max(h))


def insitu_spline(model, shared: dict, heights_nm: tuple, dz_nm: float, roi_size: int, z: str = "focus",
                  upsample: Optional[int] = None, camera=None, extent=None):
    """smappy's `SplineCalibration` of an in situ model: its PSF at the learnt focus, sampled every ``dz_nm``
    through ``heights_nm`` (lowest, highest), normalised as the bead calibrations' (the brightest plane
    sums to 1).  ``z`` "focus": the spline's z is the height above the plane in focus (the sharpest
    plane, z = 0 there), as a bead spline's; "height": the height above the coverslip, the grid then
    reaching down to it, since the spline's z0 must lie on it.  ``extent`` ((x, y) lowest, highest chip
    pixels, `pupil.field_extent`) of a field-dependent model: node splines over it (`pupil.node_splines`), each
    drawn on the same heights and normalised by the centre's scale; the centre is the field's."""
    from uipsf.export import sample_heights

    from ..io.calibration import SplineCalibration
    from .core import spline_coefficients
    from .pupil import UPSAMPLE
    low, high = float(heights_nm[0]), float(heights_nm[1])
    if z == "height":
        low = min(low, 0.0)
    elif z != "focus":
        raise ValueError(f"spline z {z!r}: focus or height")
    up = upsample if upsample is not None else UPSAMPLE if UPSAMPLE is not None else model.psf.upsample
    n = int(np.ceil((high - low) / dz_nm))
    heights = high - np.arange(n + 1) * dz_nm                 # plane 0 the highest, as in a bead stack
    psf = np.maximum(sample_heights(model, shared, heights, roi_size, up).double().numpy(), 0)
    sharpest = float(heights[int(np.argmax(psf.max(axis=(1, 2))))])
    reference = 0.0 if z == "height" else sharpest
    z0 = (high - reference) / dz_nm                            # z = -(index - z0)·dz = height - reference
    scale = float(psf.sum(axis=(1, 2)).max())
    psf /= scale
    field = None
    if extent is not None:
        from .pupil import node_splines

        def psf_at(x, y):
            node = sample_heights(model, shared, heights, roi_size, up, field_xy=(x, y)).double().numpy()
            return np.maximum(node, 0) / scale
        field = node_splines(psf_at, *extent)
    focus = float(shared["geometry.focus"])
    parameters = {"method": "uipsf2_insitu", "normalization": "maximum plane sum = 1",
                  "z_convention": "emitter_nm = -(index-z0)*dz",
                  "z_reference": ("the coverslip: z is the height above it" if z == "height"
                                  else "the plane in focus: z is the height above it"),
                  "focus_nm": focus, "in_focus_height_nm": sharpest, "z_offset_nm": reference,
                  "sampling": {"dz_nm": float(dz_nm), "heights_nm": [float(heights[-1]), high],
                               "roi_size": int(roi_size), "upsample": int(up)}}
    if getattr(camera, "microscope", None):
        parameters["microscope"] = dict(camera.microscope)    # the movie's: what the model describes
    optics = getattr(getattr(getattr(model, "psf", model), "grid", None), "optics", None)
    if optics is not None:                                    # the sample's index it was learnt at (`pupil.learnt_index`)
        parameters.update(sample_index=float(optics.n_med), n_immersion=float(optics.n_imm))
    psf = psf.astype(np.float32)
    out = SplineCalibration(spline_coefficients(psf), float(dz_nm), float(z0), x0=(roi_size - 1) / 2, psf=psf,
                            em_on=None if camera is None else bool(camera.is_em),
                            pixelsize_um=None if camera is None or camera.pixelsize_um is None
                            else np.atleast_1d(np.asarray(camera.pixelsize_um, float)),
                            parameters=parameters)
    from .pupil import _with_field
    _with_field(out, field)
    return out


# ------------------------------------------------------------------ a whole run

@dataclass
class InSituRunResult:
    rois: InSituROIs
    run: object                          # uipsf InSituRun
    model: object                        # the last round's model
    start: object = None                 # the LearnedPSF it started from, or None
    focus_estimate: Optional[float] = None   # the focus from the data, when it was on auto
    calibration: object = None           # the SplineCalibration
    saved: Optional[Path] = None
    messages: list = field(default_factory=list)

    @property
    def cal(self):
        """The last round's uipsf `Calibration`."""
        return self.run.final.calibration


def run_insitu(paths, optics, model, insitu: InSituModelSettings, detection: InSituSettings | None = None,
               spline=None, run=None, camera=None, rois: InSituROIs | None = None, save_to=None, progress=None,
               cancel=None, device=None, pupil: dict | None = None) -> InSituRunResult:
    """Movies to a learnt in situ model and, with *save model*, its spline on disk (module docstring).
    ``optics`` is an `OpticsSettings`, ``model`` a `BeadSettings`; ``rois``, the molecules found already
    (*Detect*), skips finding them; ``device`` is where the model is learnt (default the fastest).
    ``pupil``, a description (`uipsf.VectorPSF.describe`), stands in for the one kept with the microscope:
    what is held and started from without a start model.

    With no start model and no pupil to hold, *hold* the start's holds the microscope's γ
    (`microscope_db.gamma_of`: its entry's ``gamma``, or a minimal pupil kept with it) rather than learning
    it, since γ learnt from molecules trades with the focus; with none, a nominal γ (`NOMINAL_GAMMA`), with
    a warning: on M2 holding 0.36 instead of the beads' 0.08 moved the learnt astigmatism by 0.24 rad."""
    from dataclasses import replace

    import torch

    from uipsf.workflows import insitu_model
    from uipsf.workflows.insitu_rounds import RoundSettings

    from .pupil import RunSettings, SplineSettings, default_save_path, save
    detection = detection or InSituSettings()
    spline = spline or SplineSettings()
    run = run or RunSettings()
    tell = progress or (lambda entry: None)
    if rois is None:
        rois = movie_rois(paths, detection, camera, progress)
    if not len(rois.ids("used")):
        raise ValueError("no molecules chosen: review the detection's settings")
    detection = detection.resolved(rois.pixel_size_nm)
    field_on = bool(getattr(model, "field_dependence", False))
    centre = None
    if field_on:
        # the field's centre: the middle of the molecules' span, as the beads' (`pupil.field_centre`)
        xy = np.asarray(rois.units.centre, float)
        centre = tuple(float(v) for v in (xy.min(0) + xy.max(0)) / 2)
        if detection.field_tiles <= 1:
            # every bin drawn evenly over the field, from the first round on: the detection drew without it
            from .insitu import select
            detection = replace(detection, field_tiles=FIELD_TILES)
            rois.state, rois.bins, rois.edges = select(rois.units, detection)
    o = optics.optics(rois.camera, 1)[0]
    roi = int(rois.units.regions.shape[-1])
    guess = 1000.0 if insitu.focus_nm is None else float(insitu.focus_nm)

    from ..microscope_db import pupil_of
    from .pupil import load_start
    kept = pupil if pupil is not None else pupil_of(getattr(rois.camera, "microscope", None))
    every = insitu.held == "all"
    given = ((pupil or {}).get("phase_nm") or {}).get("6")
    if insitu.astigmatism_nm is None and given is not None:
        # the pupil handed in is the start whole: the recording's microscope is not asked again, which overwrote
        # its astigmatism with the entry's and stopped where the movie's own metadata names no microscope
        astigmatism, why = float(given), "the pupil started from"
    else:
        astigmatism, why = start_astigmatism(insitu, rois.camera)
    if every and not (run.start_from or kept):
        raise ValueError("holding every aberration needs a pupil to hold: a bead model to start from, or one "
                         "kept with the microscope")
    if astigmatism is None and not run.start_from and not every:
        raise ValueError(f"give the start's astigmatism (in situ, more) or a model to start from: {why}")
    messages = []
    # what is held: the start's magnitude (γ, or a Zernike model's symmetric modes) and high orders, or
    # nothing; an m != 0 magnitude is never learnt in situ, where it took the astigmatism over from the phase
    from uipsf.model.build import Held
    spec = model.psf
    held = Held()
    if insitu.held in ("start", "all"):
        held = held_pupil(load_start(run.start_from) if run.start_from else None, kept, spec.order,
                          o.wavelength_nm, every=every)
        if every:
            from uipsf.optics.zernike import noll_to_nm, zernike_modes
            # no phase mode left to learn: the order is the held pupil's own, and a mode up to it that the
            # pupil does not have is held at 0
            top = max([noll_to_nm(j)[0] for j in held.phase] + [2])
            held.phase = {j: held.phase.get(j, 0.0) for j in sorted(set(zernike_modes(top)) | set(held.phase))}
            spec = replace(spec, zernike_order=top)
        if not held.source and spec.magnitude in ("minimal", "held"):
            # γ is the microscope's (its objective's apodisation), not the sample's: from its entry, and only
            # as a last resort a nominal value, which can move the learnt astigmatism by tenths of a radian
            from ..microscope_db import gamma_of
            gamma, na, where = gamma_of(getattr(rois.camera, "microscope", None), o.wavelength_nm)
            if gamma is None:
                from uipsf.model.build import NOMINAL_GAMMA
                gamma, where = NOMINAL_GAMMA, "a nominal value"
                messages.append(f"warning: the microscope gives no γ -- held at the nominal {NOMINAL_GAMMA}, "
                                f"which can bias the astigmatism; learn a bead model of this microscope and "
                                f"add it to the microscope, or type its gamma in the entry")
            held = Held(gamma=gamma, na=na, source=where)
        elif not held.source:
            messages.append("nothing to hold: no start model and no pupil kept with the microscope; the "
                            "magnitude is learnt and the focus pinned")
    source = held.source
    # the magnitude follows what is held: a minimal model's γ held, a Zernike model's modes held over a fixed
    # magnitude; with nothing held γ is learnt
    spec = replace(spec, magnitude=held.kind if source else "minimal")
    focus_fit = insitu.focus_fit
    if not source and focus_fit == "learnt":
        # a learnt symmetric magnitude and a learnt focus trade (140 nm between starts on M2's data)
        focus_fit = "coverslip"
        messages.append("the focus is pinned to the coverslip: with γ learnt it cannot be learnt too")
    if focus_fit == "typed" and insitu.focus_nm is None:
        raise ValueError("a typed focus needs the focus: type it in, or choose the focus from the coverslip")
    edge = insitu.coverslip and focus_fit != "typed"
    if focus_fit == "coverslip" and not insitu.coverslip:
        raise ValueError("a focus from the coverslip needs the sample on the coverslip: type the focus instead")

    def make(focus):
        extra = {} if centre is None else dict(field_centre_px=centre)
        return insitu_model(o, spec, (roi, roi), focus, device=device, held=held, fit_focus=focus_fit == "learnt",
                            fit_tilt=model.fit_tilt, **extra)
    learnt = make(guess)
    start, previous = start_shared(learnt, run.start_from, astigmatism or 0.0, o.wavelength_nm, kept)
    result_focus = None
    from .remote import Learner, trimmed
    noise = rois.batch(ids=rois.ids("used")[:1])[1]
    with Learner(run.run_on) as learn:
        if insitu.focus_nm is None:
            tell({"message": "estimating the focus from the molecules on the coverslip"})
            result_focus, _ = learn("focus_from_data", learnt, rois if learn.host is None else
                                    trimmed(rois, ("used",)), start, noise, guess)
            learnt = make(result_focus)
        start = dict(start, **{"geometry.focus": torch.tensor(learnt.geometry.focus_nm)})
        learned = learn("calibrate_insitu", learnt, rois if learn.host is None else trimmed(rois), start, noise,
                        RoundSettings(max_rounds=insitu.max_rounds, coverslip=edge, twin_test=not every),
                        selection=detection, progress=progress, cancel=cancel)
    learned.final.calibration.learnt_on = learn.record
    result = InSituRunResult(rois, learned, learned.model or learnt, previous, result_focus)
    if source and every:
        messages.insert(0, f"held from {source}: every aberration; learnt: the focus and the blur")
    elif source:
        what = f"γ = {held.gamma:.3f}" if held.gamma is not None else "the symmetric magnitude"
        messages.insert(0, f"held from {source}: {what} and the phase above order {spec.order}")
    if edge and not any(r.focus_prior is not None for r in learned.rounds[1:]) and len(learned.rounds) > 1:
        messages.append("no coverslip edge found: the molecules may lie too deep; the focus is not pinned by "
                        "the coverslip -- type it if it is known")
    sign = getattr(learned, "field_sign", None)
    if sign is not None:
        if learned.field_flipped:
            messages.append(f"the field's astigmatism mirrored fitted better by {-sign.delta_nats:.0f} nats after "
                            f"round 1: taken (the start sets the sign at the field's centre, the data the field's)")
        else:
            messages.append(f"the field's sign: its astigmatism mirrored fits worse by {sign.delta_nats:.0f} nats")
    if field_on and learned.rounds:
        edges = field_edges(learned.final.calibration, rois.pixel_size_nm)
        if edges is not None:
            messages.append(edges.summary())
            if edges.span_nm > EDGE_SPAN_NM:
                messages.append(f"warning: the focus moves by {edges.span_nm:.0f} nm over the field against the "
                                f"coverslip (a tilted coverslip or focal plane): the focus the coverslip set is "
                                f"the field's average; the PSF hardly changes with it")
    result.messages += messages
    cal = learned.final
    if cal.twin is not None:
        result.messages += cal.warnings
    stopped = cal.calibration.result.stop_reason == "cancelled"
    if run.save_model and not stopped:
        result.calibration = calibration_of(result, spline, insitu)
        path = Path(save_to) if save_to else default_save_path(paths, False)
        result.saved = save(path, cal.calibration, result.calibration, overwrite=bool(save_to))
    return result


def heldout_deviance(result: InSituRunResult) -> Optional[float]:
    """How well ``result``'s learnt model explains the molecules held out of its learning (``held out``,
    `insitu.select`: a tenth of the blinks, all their frames): each localised on the model from a grid of
    heights, as the focus is searched for (`uipsf.workflows.insitu_rounds.focus_from_data`), and its deviance
    summed over its pixels and over them -- twice the log-likelihood lost, lower is better.  Two runs on the same molecules (`rois`) compare by
    it: what a model learnt that the data do not support shows here, where the molecules it learnt from
    cannot.  None without any held out."""
    import torch

    from uipsf.workflows.insitu_rounds import FOCUS_SEARCH_NM, FOCUS_SEARCH_STEP_NM, localise_units
    ids = result.rois.ids("held out")
    if not len(ids):
        return None
    dtype = result.model.psf.grid.rho.dtype
    shared = {k: torch.as_tensor(v).detach().to(dtype) for k, v in result.cal.shared().items()}
    _, noise = result.rois.batch(ids=ids[:1])
    heights = np.arange(FOCUS_SEARCH_NM[0], FOCUS_SEARCH_NM[1] + 1, FOCUS_SEARCH_STEP_NM)
    found = localise_units(result.model, shared, result.rois, ids, noise, heights)
    # the mean per pixel back to the sum over the pixels each region uses
    counted = getattr(result.rois, "masked_pixels", None)          # both channels' on a split chip
    pixels = counted(ids) if counted is not None else np.asarray(result.rois.units.masks[ids], bool).reshape(
        len(ids), -1).sum(1)
    return float(np.nansum(np.asarray(found["deviance"], float) * pixels))


def field_edges(cal, pixel_size_nm):
    """The coverslip's edge over the field (`uipsf.workflows.insitu_rounds.edge_over_field`) from the heights
    ``cal`` (a uipsf `Calibration`) learnt its molecules at, with their CRLBs and chip positions; None
    without positions or with too few molecules."""
    from uipsf.workflows.insitu_rounds import edge_over_field
    xy = cal.beads_field_xy() if callable(getattr(cal, "beads_field_xy", None)) else None
    if xy is None:
        return None
    h = cal.result.params.physical()["emitter.xyz"][:, 2].detach().cpu().double().numpy()
    sd = cal.result.std["emitter.xyz"][:, 2].detach().cpu().double().numpy()
    if len(h) != len(xy):
        return None
    return edge_over_field(h, sd, xy, pixel_size_nm, EDGE_TILES)


def calibration_of(result: InSituRunResult, spline=None, insitu: InSituModelSettings | None = None):
    """The run's spline: the saved one, else sampled now as saving would."""
    if result.calibration is None:
        insitu = insitu or InSituModelSettings()
        low, high = used_heights(result.run)
        dz = (spline.dz_nm if spline is not None and spline.dz_nm else None) or SPLINE_DZ_NM
        span = spline.z_range_nm if spline is not None and spline.z_range_nm else None
        cal = result.cal
        model = result.model
        if span:
            sharpest = _sharpest(model, cal.shared(), (low, high), dz)
            low, high = sharpest - span, sharpest + span
        else:
            low, high = low - SPLINE_MARGIN_NM, high + SPLINE_MARGIN_NM
        from .pupil import field_extent
        result.calibration = insitu_spline(model, cal.shared(), (low, high), dz,
                                           int(result.rois.units.regions.shape[-1]), insitu.spline_z,
                                           camera=result.rois.camera, extent=field_extent(cal))
        if getattr(cal, "learnt_on", None):
            result.calibration.parameters["learnt_on"] = dict(cal.learnt_on)
        from uipsf.diagnostics import coverslip_tilt
        tilt = coverslip_tilt(cal)                        # with its CRLB, as a bead model's record keeps it
        if tilt is not None:
            result.calibration.parameters["coverslip_tilt_deg"] = [[float(v), float(e)]
                                                                   for v, e in zip(*tilt, strict=True)]
    return result.calibration


def _sharpest(model, shared, heights, dz) -> float:
    from uipsf.export import sample_heights
    h = np.arange(heights[0], heights[1] + dz, dz)
    psf = sample_heights(model, shared, h, 15).double().numpy()
    return float(h[int(np.argmax(psf.max(axis=(1, 2))))])
