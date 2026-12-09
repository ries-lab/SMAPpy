"""One bead scanned in 3-D by a beam: the beam learnt from it, for characterising and aligning the microscope
(docs/uipsf/scanned-psfs.md §8a, step 2 of its plan).

A scanning microscope's bead z stack -- one fluorescent bead, a raster per plane, the stage stepping in z -- is
fitted with the scanned-beam model: a vectorial beam (`ExcitationBeam`) focused through `MinimalPupil` (Zernike
phase in rad at the excitation wavelength, Noll ``modes``), behind an iris that sets its NA (`model.iris`, its
Fresnel shadow where it stands before the SLM), a Gaussian fill, an elliptical or linear polarisation, the SLM's
pattern (`model.mask`: none, top-hat, half-moon), a bead of known size, and the detector -- open
(`ScannedBeamPSF`) or a disc back-projected into the sample (`ConfocalPSF` with the detection through the
objective's whole aperture and the same path in nm).  A photon count per plane (or a bleaching curve), a
background (one, per scan line, or held from each line's ends), Poisson likelihood, L-BFGS.

What it reports (`ScanFit.row`): the fit's quality, the NA, where the iris and the pattern sit in the pupil,
the pattern's step and size, the aberration over the lit disc (`lit_disc`), the focus's tilt with z and what
causes it (`tilt`), Poisson errors and correlations from the Hessian (`correlations`).  Purpose is the beam, not
localisation (§8a: "no localisation from raster scans").

**Its own coordinates, outside the solver.**  This was the benchmark script `confocal_gauss_stack.py`, moved
here so that SMAPpy's *Scanned beam calibration* and the script run the same fit; the numbers are unchanged.  It
optimises its own coordinates by autograd (the NA through a sigmoid between 0.5 and the objective's, xyz in
units of 100 nm, photons and background as logs), as the first confocal fits did, rather than declaring
`ParamSpec` s for uipsf's solver: the iris and the line background are no component's yet, and several scans
sharing parameters (§8a step 7) is the step that brings the fit into the solver.  It runs on the CPU in float64
(the Fresnel propagation and the Hessian's differences need it), a few minutes per stack on a laptop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

from ..solve.stop import Cancelled, _cancelled

DT = torch.float64
#: xyz is optimised in units of this many nm
POS = 100.0
#: the learnt NA's lower bound (the upper one is the objective's, with the pupil's margin)
NA_LO = 0.5
NOLL = {4: "defocus", 5: "astig 45", 6: "astig 0", 7: "coma y", 8: "coma x", 9: "trefoil y", 10: "trefoil x",
        11: "spherical", 12: "2nd astig 0", 13: "2nd astig 45", 14: "quadrafoil 0", 15: "quadrafoil 45",
        16: "2nd coma x", 17: "2nd coma y", 22: "2nd spherical"}
PATTERNS = ("none", "top-hat", "half-moon", "vortex")
BACKGROUNDS = ("one", "per line", "line ends")
#: what `ScanOptions.fixed` may hold, in physical units: {name: (the fit's coordinate, physical -> coordinate)}.
#: A pair (x, y) may hold one axis and leave the other learnt with None in its place; "phase" is a list in the
#: order of ``modes`` (rad, None for a learnt one).  The user's side of the fit: each parameter learnt, or held at
#: a typed value or at another fit's (`beam_of`), without knowing the optimiser's coordinates.
FIXABLE = {
    "na": ("na", None),                                  # the iris's NA (the pupil's without an iris); `_na_coord`
    "iris_centre": ("iris_centre", float),               # objective pupil radii
    "fill": ("lnfill", lambda x: float(np.log(x))),      # the Gaussian fill's width, `BeamSpec.fill`
    "fill_centre": ("centre", float),
    "gamma": ("gamma", lambda g: float(np.log(g / (2 - g)))),   # the flat fill's fall-off; 0 a flat magnitude
    "angle_deg": ("angle", lambda a: float(np.radians(a))),
    "ellipticity_deg": ("ellipticity", lambda a: float(np.radians(a))),   # 0 linear, ±45 circular
    "phase": ("phase", float),
    "mask_centre": ("m_centre", float),                  # top-hat, vortex
    "mask_offset": ("m_offset", float),                  # half-moon: across its step line, `fit_scan`
    "mask_rotation_deg": ("m_rotation", lambda a: float(np.radians(a))),
    "mask_alpha": ("m_alpha", float),                    # the step in π
    "mask_radius": ("m_radius", lambda r: float(np.log((r - 0.2) / 0.78 / (1 - (r - 0.2) / 0.78)))),
    "mask_delta": ("m_delta", float),
    "detector_offset_nm": ("ph_off", lambda x: float(x) / POS),
    "retarder_rotation_deg": ("r_rotation", lambda a: float(np.radians(a))),   # the plate's fast axis at φ = 0
    "retarder_retardance": ("r_retardance", lambda w: _retardance_coord(w)),     # in waves, 0.5 a half-wave plate
    "retarder_centre": ("r_centre", float),              # objective pupil radii
}


@dataclass
class ScanData:
    """A bead's scan: ``stack`` (K, Y, X) counts, the scan's step (x, y) in nm, each plane's stage position
    ``z_nm`` (as recorded: the workflow turns it into the bead's height, `ScanOptions.flip`), the SLM's label
    and the file's name."""
    stack: np.ndarray
    step_nm: tuple
    z_nm: np.ndarray
    slm: str = ""
    name: str = ""


@dataclass
class ScanOptions:
    """How a scan is fitted; the defaults are the PhaseFLUX confocal's (`.claude/skills/scanned-beads`)."""
    # optics
    na: float = 1.45                    # the objective's: the learnt NA's upper bound
    n_imm: float = 1.518
    n_med: float = 1.33
    excitation_nm: float = 640.0
    emission_nm: float = 680.0
    bead_radius_nm: float = 50.0
    # the scan
    scale: float = 1.0                  # the scan step times this: its calibration's check
    z_scale: float = 1.0                # the stack's step times this
    flip: bool = False                  # z = +z_pos: the stage moved the sample, not the objective
    z_max_um: float = 0.0               # only the planes within this of z_pos 0; 0 all
    # the beam
    modes: tuple = tuple(range(5, 12))  # the pupil phase's Noll modes
    na_start: float = 1.2
    na_fixed: float = 0.0               # hold the (iris's) NA at this; 0 learnt
    fill: str = "gauss"                 # "flat" (γ takes the fall-off) or "gauss" (a fill and its centre)
    hold_gamma: bool = False            # γ = 0: a flat magnitude
    iris: bool = True                   # an iris (NA, centre) inside the objective's aperture
    iris_z_mm: float = 65.0             # the iris this far before the SLM: its Fresnel shadow; 0 a disc there
    f_obj_mm: float = 1.8               # the objective's focal length
    slm_to_bfp: float = 4.0             # SLM to back focal plane magnification
    polarisation: str = "elliptical"    # or "linear"
    angle_start_deg: float = 0.0
    ellipticity_start_deg: float = 0.0
    mask: str = "none"                  # the SLM's pattern, `PATTERNS`
    mask_radius: float = 0.6            # the top-hat's start, objective pupil radii
    mask_rotation_deg: float = 0.0      # the half-moon's start: 0 a step line along x (an x donut), 90 along y
    mask_charge: int = 1                # the vortex's: its sign the handedness
    balance: bool = False               # learn the pattern's π region's amplitude against its 0 region's
    retarder: int = 0                   # a vortex half-wave retarder in the beam, its order m (1, 2); 0 none
    retarder_rotation_deg: float = 0.0  # its rotation's start
    retarder_hwp: bool = False          # a half-wave plate after it (circular light's setup; linear's has none)
    # the detector
    apd_um: float = 90.0                # its diameter, µm, behind ``pinhole_mag``; 0 an open detector
    pinhole_mag: float = 25.0           # sample to detector
    # photons and background
    per_plane: bool = True              # a free photon count per plane; else a bleaching curve
    bleach_order: int = 2
    background: str = "one"             # `BACKGROUNDS`
    edge_columns: int = 5               # "line ends": columns at each end
    # the fit
    hold: tuple = ()                    # held coordinates, 'phase:7=0', 'iris_centre:1=0' (`held_coordinates`)
    fixed: dict = field(default_factory=dict)   # held physical values, `FIXABLE`
    grid: int = 64
    iters: int = 300
    rounds: int = 2
    starts: int = 1
    correlations: bool = True

    @property
    def flat(self) -> bool:
        """γ held at 0: a flat magnitude, no coordinate for it."""
        return self.hold_gamma or self.fixed.get("gamma") == 0

    @property
    def line_background(self) -> bool:
        return self.background == "per line"

    @property
    def edge_background(self) -> int:
        return self.edge_columns if self.background == "line ends" else 0


@dataclass
class ScanFit:
    """A fit and what draws it: the result line, the model and its parameters, the data it saw."""
    row: dict
    psf: object
    model: object                       # mu = model(p, batch), the line background included
    p: dict
    mu: np.ndarray
    stack: np.ndarray
    keep: np.ndarray
    z_nm: np.ndarray                    # the planes' stage positions, as recorded (after `z_max_um`)
    step_nm: tuple
    modes: list
    batch: object
    tilt_curves: tuple = ()
    options: ScanOptions = field(default_factory=ScanOptions)


def _t(x) -> torch.Tensor:
    return torch.tensor(x, dtype=DT)


def cropped(data: ScanData, options: ScanOptions) -> ScanData:
    """``data`` with only the planes within ``z_max_um`` of the stage's zero."""
    if not options.z_max_um:
        return data
    near = np.abs(np.asarray(data.z_nm, float)) <= options.z_max_um * 1000 + 1
    return ScanData(data.stack[near], data.step_nm, np.asarray(data.z_nm)[near], data.slm, data.name)


def _height(z_nm, options: ScanOptions) -> torch.Tensor:
    """The bead's height per plane: −z_pos (the objective moved: SMAPpy's sign), +z_pos with ``flip``."""
    z = np.asarray(z_nm, float)
    return _t(z if options.flip else -z) * options.z_scale


def _mask(stack_shape, options: ScanOptions) -> np.ndarray:
    keep = np.ones(stack_shape, bool)
    keep[..., :, 0] = False                         # the flyback's column
    keep[..., 0, :] = False                         # and the first line, dark in every plane
    if options.line_background or options.edge_background:   # the turnarounds, both ends of every line
        keep[..., :, :2] = False
        keep[..., :, -2:] = False
    return keep


def build(data: ScanData, options: ScanOptions, batch):
    """The PSF, the forward model and the base parameters (everything the fit does not move)."""
    from ..model import BeamSpec, Bleaching, ExcitationBeam, ForwardModel, MinimalPupil, minimal_grid_optics
    from ..model.intensity import PerObservation
    from ..model.iris import FresnelIris, IrisPupil
    from ..model.scanned import ScannedBeamPSF
    from ..optics import Optics
    from ..optics.grid import PupilGrid
    from ..params import Params
    o = Optics(NA=options.na, wavelength_nm=options.excitation_nm, n_imm=options.n_imm, n_med=options.n_med,
               pixel_size_nm=tuple(s * options.scale for s in data.step_nm))
    grid = PupilGrid.build(minimal_grid_optics(o), options.grid, device="cpu", dtype=DT)
    mask = None
    if options.mask != "none":
        from ..model import MaskSpec, make_mask
        own = {"half-moon": ("centre", "rotation", "alpha", "delta"), "top-hat": ("centre", "alpha", "radius"),
               "vortex": ("centre", "alpha")}
        if options.mask not in own:
            raise ValueError(f"no SLM pattern {options.mask!r}; there are {', '.join(PATTERNS)}")
        mask = make_mask(MaskSpec(kind=options.mask, radius=options.mask_radius, charge=int(options.mask_charge),
                                  rotation=np.radians(options.mask_rotation_deg), free=own[options.mask]),
                         grid, aperture_na=options.na)
        if options.balance and options.mask == "vortex":
            raise ValueError("a vortex has no two regions to balance")
        if options.balance:
            mask = _balanced(mask)
    pupil = MinimalPupil(grid, phase_modes=list(options.modes), na=options.na,
                         held_gamma=0.0 if options.flat else None, held_ring_h=0.0,
                         learn_na=not options.iris, mask=mask)
    if options.iris and options.iris_z_mm:
        pupil = FresnelIris(pupil, options.iris_z_mm, options.excitation_nm, options.f_obj_mm / options.slm_to_bfp)
    elif options.iris:
        pupil = IrisPupil(pupil)
    gauss = options.fill == "gauss"
    retarder = None
    if options.retarder:
        from ..model import RetarderSpec
        retarder = RetarderSpec(order=int(options.retarder), rotation=float(np.radians(options.retarder_rotation_deg)),
                                aperture_na=options.na, free=("rotation", "retardance", "centre"),
                                hwp_after=bool(options.retarder_hwp))
    beam = ExcitationBeam(grid, pupil, BeamSpec(polarisation="elliptical", fill=1.0 if gauss else None,
                                                free=("angle", "ellipticity") + (("fill", "centre") if gauss else ()),
                                                retarder=retarder))
    roi = tuple(batch.data.shape[-2:])
    if options.apd_um:
        psf = _confocal(options, beam, pupil, roi)
    else:
        psf = ScannedBeamPSF(beam, roi, sample="bead", bead_radius_nm=options.bead_radius_nm)
    fm = ForwardModel(psf, intensity=PerObservation() if options.per_plane else Bleaching(order=options.bleach_order))
    start = {"xyz": torch.zeros(1, 3, dtype=DT), "photons": torch.ones(1, dtype=DT),
             "background": torch.ones(1, dtype=DT)}
    base = Params(fm.specs(batch, start), n_emitters=1, dtype=DT, device="cpu").physical()
    return psf, _with_lines(fm), {k: v.detach() for k, v in base.items()}


def _balanced(mask):
    """``mask`` with an amplitude in its π region learnt beside its phase: ``mask.balance``, the field there over
    the field in the 0 region.  An SLM's two regions need not reflect alike, and light it does not modulate adds
    to one of them; either leaves light in the zero that α alone cannot.  A study's option."""
    import types

    def indicator(u, v, p):
        if mask.kind == "top-hat":
            r = mask._value(p, "radius", mask.spec.radius)
            return mask.step(r - torch.sqrt(u * u + v * v))
        return mask.step(-v)

    def transmission(self, p):
        u, v = self.coordinates(p)
        a = self._value(p, "alpha", self.spec.alpha) * self.phase(p, u, v)
        amp = 1 + (p["mask.balance"] - 1) * indicator(u, v, p) if "mask.balance" in p else 1.0
        t = (amp * torch.complex(torch.cos(a), torch.sin(a))).mean(-1)
        return t.to(self.grid.kz_imm.dtype)

    mask.transmission = types.MethodType(transmission, mask)
    return mask


def _confocal(options: ScanOptions, beam, pupil, roi):
    """`ConfocalPSF` with the detector as its pinhole, and the detection through the objective's whole aperture:
    the iris is in the excitation path only, so the detection's pupil is the objective's (`MinimalPupil` at its
    NA, with the same phase in nm of path) and not the iris's."""
    import dataclasses

    from ..model.confocal import AIRY, ConfocalPSF, _SharedPath
    from ..model.psf import VectorPSF
    from ..optics.grid import PupilGrid
    if not options.iris:
        raise ValueError("a detector disc needs the iris: without it the learnt NA would cut the detection too")
    o = beam.grid.optics
    radius = options.apd_um * 1e3 / options.pinhole_mag / 2          # the detector back-projected, nm
    au = 2 * radius * o.NA / (AIRY * options.emission_nm)            # in ConfocalPSF's unit, the grid's NA
    psf = ConfocalPSF(beam, roi, emission_nm=options.emission_nm, pinhole_au=au, free=("offset",), sample="bead",
                      bead_radius_nm=options.bead_radius_nm)
    em = PupilGrid.build(dataclasses.replace(o, wavelength_nm=options.emission_nm), beam.grid.size, device="cpu",
                         dtype=DT)
    psf.detection = VectorPSF(em, _SharedPath(pupil.inner, o.wavelength_nm / options.emission_nm),
                              psf.detection.roi_shape, fit_sigma=False)
    return psf


def _with_lines(fm):
    """The forward model with the background map ``line.background`` (K, Y, X) added, where the parameters hold
    one: the beam's image is then fitted with a negligible background of its own."""
    def out(q, batch):
        mu = fm(q, batch)
        return mu + q["line.background"][None, None] if "line.background" in q else mu
    return out


def background_of(p):
    """What the centroids take off: the line background's map, or the one background."""
    return p["line.background"].detach().numpy() if "line.background" in p else float(p["emitter.background"])


def _half_deviance_offset(n, keep):
    n = np.asarray(n, float)[keep]
    return float(np.where(n > 0, n - n * np.log(np.where(n > 0, n, 1.0)), 0.0).sum())


def _batch(data: ScanData, options: ScanOptions, keep):
    from .. import Batch
    return Batch(data=torch.tensor(np.asarray(data.stack, float), dtype=DT)[None, None],
                 z_nm=_height(data.z_nm, options), mask=torch.tensor(keep)[None, None])


def fit_scan(data: ScanData, options: ScanOptions, seed: int = 0, progress=None, cancel=None) -> ScanFit:
    """One start of the fit (``seed`` 0 from a flat phase, others random); ``progress(fraction)`` as it goes,
    `Cancelled` raised when ``cancel`` is set.  ``data`` as cut by ``z_max_um`` (`cropped`)."""
    from ..model.pupil import GRID_MARGIN
    stack = np.asarray(data.stack, float)
    mode_list = list(options.modes)
    keep = _mask(stack.shape, options)
    batch = _batch(data, options, keep)
    psf, fm, base = build(data, options, batch)
    na_lo, na_hi = NA_LO, options.na * GRID_MARGIN
    rng = np.random.default_rng(seed)
    K, Y, X = stack.shape
    step = [h * options.scale for h in data.step_nm]
    b0 = max(float(np.median(np.concatenate([stack[:, :4, :4].ravel(), stack[:, -4:, -4:].ravel()]))), 0.3)
    w = np.clip(stack.sum(0) - K * b0, 0, None)                 # the stack's centroid: a lobed beam's peak is a lobe
    yy, xx = np.mgrid[:Y, :X]
    xy0 = [((w * xx).sum() / w.sum() - (X - 1) / 2) * step[0], ((w * yy).sum() / w.sum() - (Y - 1) / 2) * step[1]]
    if options.line_background or options.edge_background:  # each line's median off, the turnarounds out: the peak
        from scipy.ndimage import gaussian_filter
        flat = stack[:, :, 3:-3] - np.median(stack[:, :, 3:-3], axis=2, keepdims=True)
        sm = gaussian_filter(flat.astype(float), (1, 2, 2))
        k0, y0, x0 = np.unravel_index(np.argmax(sm), sm.shape)
        xy0 = [(x0 + 3 - (X - 1) / 2) * step[0], (y0 - (Y - 1) / 2) * step[1]]
    v = {"phase": _t(np.zeros(len(mode_list)) if seed == 0 else rng.normal(0, 0.3, len(mode_list))),
         "na": _t(float(np.log((options.na_start - na_lo) / (na_hi - options.na_start)))),
         "angle": _t(float(np.radians(options.angle_start_deg))),
         "ellipticity": _t(float(np.radians(options.ellipticity_start_deg))),
         "xyz": _t([xy0[0] / POS, xy0[1] / POS, 0.0]),
         "lnN": _t(np.log(stack[K // 2].sum() * 3.0)) + (torch.zeros(K, dtype=DT) if options.per_plane else 0),
         "bleach": torch.zeros(0 if options.per_plane else options.bleach_order, dtype=DT),
         "lnb": _t(np.log(b0))}
    xn = _t(np.linspace(-1, 1, X))
    if options.line_background:                  # a background per plane and line, a slope along x per plane
        v["B"] = _t(np.median(stack, axis=2).astype(float))
        v["gx"] = torch.zeros(K, dtype=DT)
        v["lnb"] = _t(np.log(1e-3))
    edge = None
    if options.edge_background:                  # held: each line's ends, away from the bead, a line between them
        n = options.edge_background
        left = np.median(stack[:, :, 3:3 + n], axis=2)
        right = np.median(stack[:, :, -3 - n:-3], axis=2)
        xl, xr = 3 + (n - 1) / 2, X - 4 - (n - 1) / 2
        tt = (np.arange(X) - xl) / (xr - xl)
        edge = _t(left[:, :, None] * (1 - tt) + right[:, :, None] * tt)
        v["lnb"] = _t(np.log(1.0))
    if options.fill == "gauss":
        v["lnfill"] = _t(np.log(1.0 if seed == 0 else rng.uniform(0.5, 2.0)))
        v["centre"] = torch.zeros(2, dtype=DT)
    if not options.flat:                         # γ in (0, 2), as `MinimalPupil` bounds it
        v["gamma"] = _t(np.log(0.1 / 1.9))
    if options.iris:                             # the iris's NA in place of the aperture's, and its centre
        v["iris_centre"] = torch.zeros(2, dtype=DT)
    if options.apd_um:
        v["ph_off"] = torch.zeros(2, dtype=DT)
    if options.mask == "half-moon":
        # its centre only across the step line: along it the pattern is the same, and a free centre there is a
        # direction the likelihood does not see (the skill held centre x for an x donut, wrong for a y donut)
        v["m_offset"] = _t(0.0)
    elif options.mask != "none":
        v["m_centre"] = torch.zeros(2, dtype=DT)
    if options.mask != "none":
        v["m_alpha"] = _t(1.0)
    if options.balance:                          # the π region's field amplitude over the 0 region's, log
        v["m_lnbalance"] = _t(0.0)
    if options.mask == "half-moon":
        v["m_rotation"] = _t(float(np.radians(options.mask_rotation_deg)))
        v["m_delta"] = _t(0.0)
    if options.retarder and _turn_learnt(options):
        # the plate's rotation δ and the input's angle ψ both learnt: through a half-wave plate only 2δ − ψ is
        # seen, ψ alone only in what a retardance off half a wave leaves unconverted -- a long diagonal valley in
        # (ψ, δ) that L-BFGS left 125 deviance above the truth.  Its axes as coordinates instead: r_turn = 2δ − ψ
        v["r_turn"] = _t(2 * float(np.radians(options.retarder_rotation_deg)) - float(v["angle"]))
    elif options.retarder:                       # the vortex retarder: rotation (rad), retardance, centre
        v["r_rotation"] = _t(float(np.radians(options.retarder_rotation_deg)))
    if options.retarder:
        v["r_retardance"] = _t(_retardance_coord(0.5))
        v["r_centre"] = torch.zeros(2, dtype=DT)
    if options.mask == "top-hat":                # radius in (0.2, 0.98) objective pupil radii, as `TopHat` bounds it
        r = (options.mask_radius - 0.2) / 0.78
        v["m_radius"] = _t(float(np.log(r / (1 - r))))
    if options.na_fixed:                         # held at a typed NA: the iris's size known, for a profile
        v["na"] = _t(_na_coord(options.na_fixed, na_lo, na_hi))
    hold = [h for h in options.hold if not (options.mask == "half-moon" and h.startswith("m_centre"))]
    held = held_coordinates(hold, mode_list)       # (an old 'm_centre:0=0' for a half-moon: its offset now)
    for name, items in fixed_coordinates(options.fixed, mode_list, na_lo, na_hi).items():
        held.setdefault(name, []).extend(items)
    for name, items in held.items():
        if name not in v:
            raise ValueError(f"cannot hold {name}: the fit has no such coordinate ({', '.join(v)})")
        for i, val in items:
            v[name].data.view(-1)[i] = val
    if options.na_fixed:
        held["na"] = [(0, float(v["na"]))]
    if options.line_background:
        held["lnb"] = [(0, float(v["lnb"]))]
    if options.polarisation == "linear":         # χ = 0: a linear polarisation, its angle learnt
        held["ellipticity"] = [(0, 0.0)]
    for name, t in v.items():
        t.requires_grad_(True)
        if name in held and t.dim() == 0:
            t.register_hook(lambda g: g * 0.0)
        elif name in held:
            m = torch.ones_like(t)
            for i, _ in held[name]:
                m[i] = 0.0
            t.register_hook(lambda g, m=m: g * m)

    def params():
        na = na_lo + (na_hi - na_lo) * torch.sigmoid(v["na"])
        out = dict(base, **{"pupil.phase": v["phase"], ("iris.na" if options.iris else "pupil.na"): na,
                            "beam.angle": v["angle"], "beam.ellipticity": v["ellipticity"],
                            "emitter.xyz": (v["xyz"] * POS)[None], "emitter.background": v["lnb"].exp()[None]})
        if options.per_plane:
            out["emitter.photons_per_slice"] = v["lnN"].exp()[None]
        else:
            out.update({"emitter.photons": v["lnN"].exp()[None], "emitter.bleaching": v["bleach"][None]})
        if "lnfill" in v:
            out.update({"beam.fill": v["lnfill"].exp(), "beam.centre": v["centre"]})
        if options.iris:
            out["iris.centre"] = v["iris_centre"]
        if "ph_off" in v:
            out["pinhole.offset"] = v["ph_off"] * POS
        if "gamma" in v:
            out["pupil.gamma"] = 2 * torch.sigmoid(v["gamma"])
        if "m_centre" in v:
            out["mask.centre"] = v["m_centre"]
        if "m_offset" in v:                      # across the step line: (−sin θ, cos θ)
            th = v["m_rotation"]
            out["mask.centre"] = v["m_offset"] * torch.stack([-torch.sin(th), torch.cos(th)])
        if "m_alpha" in v:
            out["mask.alpha"] = v["m_alpha"]
        if "m_rotation" in v:
            out.update({"mask.rotation": v["m_rotation"], "mask.delta": v["m_delta"]})
        if "m_radius" in v:
            out["mask.radius"] = 0.2 + 0.78 * torch.sigmoid(v["m_radius"])
        if "m_lnbalance" in v:
            out["mask.balance"] = v["m_lnbalance"].exp()
        if "r_turn" in v:
            out["retarder.rotation"] = (v["r_turn"] + v["angle"]) / 2
        elif "r_rotation" in v:
            out["retarder.rotation"] = v["r_rotation"]
        if "r_centre" in v:
            out.update({"retarder.centre": v["r_centre"],
                        "retarder.retardance": 0.25 + 0.5 * torch.sigmoid(v["r_retardance"])})
        if "B" in v:
            out["line.background"] = v["B"][:, :, None] + v["gx"][:, None, None] * xn
        if edge is not None:
            out["line.background"] = edge
        return out

    m = torch.tensor(keep)

    def nll():
        mu = fm(params(), batch)[0, 0].clamp(min=1e-9)
        return ((mu - batch.data[0, 0] * mu.log()) * m).sum()

    opt = torch.optim.LBFGS(list(v.values()), lr=1.0, max_iter=options.iters, history_size=20, tolerance_grad=1e-7,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")
    # L-BFGS evaluates at most 1.25 × max_iter times per step: what the progress counts against
    budget = 1.25 * options.iters * options.rounds
    evaluations = [0]

    def closure():
        if _cancelled(cancel):
            raise Cancelled()
        evaluations[0] += 1
        if progress is not None and evaluations[0] % 5 == 0:
            progress(min(evaluations[0] / budget, 1.0))
        opt.zero_grad()
        L = nll()
        L.backward()
        return L

    for _ in range(options.rounds):
        opt.step(closure)
    with torch.no_grad():
        p = {k: t.detach() for k, t in params().items()}
        L = float(nll())
        mu = fm(p, batch)[0, 0].numpy()
    row = dict(file=os.path.basename(data.name), n_med=options.n_med, scale=options.scale,
               z_scale=options.z_scale, bead_radius_nm=options.bead_radius_nm, flip=options.flip,
               modes=modes_text(mode_list), bleach_order="per plane" if options.per_plane else options.bleach_order,
               seed=seed, half_deviance=round(L - _half_deviance_offset(stack, keep), 1), pixels=int(keep.sum()),
               fill_mode=options.fill, iris=options.iris,
               na=round(float(p["iris.na" if options.iris else "pupil.na"]), 4), iris_z_mm=options.iris_z_mm,
               iris_centre=[round(float(c), 3) for c in p["iris.centre"]] if options.iris else None,
               fill=round(float(p["beam.fill"]), 4) if "beam.fill" in p else None,
               fill_centre=[round(float(c), 3) for c in p["beam.centre"]] if "beam.centre" in p else None,
               gamma=round(float(p["pupil.gamma"]), 4) if "pupil.gamma" in p else 0.0,
               **dict(zip(("angle_deg", "ellipticity_deg"),
                          canonical_ellipse(float(np.degrees(float(p["beam.angle"]))),
                                            float(np.degrees(float(p["beam.ellipticity"])))), strict=True)),
               phase={NOLL.get(j, f"Z{j}"): round(float(c), 3)
                      for j, c in zip(mode_list, v["phase"].detach(), strict=True)},
               apd_um=options.apd_um, pinhole_mag=options.pinhole_mag, emission_nm=options.emission_nm,
               hold=list(options.hold),
               pinhole_offset_nm=[round(float(x) * POS, 1) for x in v["ph_off"].detach()] if "ph_off" in v else None,
               xyz=[round(float(x) * POS, 1) for x in v["xyz"].detach()],
               photons=[round(float(x)) for x in v["lnN"].detach().exp().reshape(-1)],
               bleaching=[round(float(b), 3) for b in v["bleach"].detach()],
               background=round(float(p["emitter.background"]), 2), slm=data.slm, mask=options.mask,
               polarisation=options.polarisation, step_nm=[round(x, 2) for x in data.step_nm],
               mask_params={k.split(".")[1]: ([round(float(x), 4) for x in t.reshape(-1)] if t.numel() > 1
                                             else round(float(t), 4))
                            for k, t in p.items() if k.startswith("mask.")},
               objective_na=options.na, f_obj_mm=options.f_obj_mm, slm_to_bfp=options.slm_to_bfp,
               excitation_nm=options.excitation_nm, background_model=options.background, fixed=dict(options.fixed))
    if "m_offset" in v:
        row["mask_params"]["offset"] = round(float(v["m_offset"].detach()), 4)
    if options.mask == "vortex":
        row["mask_params"]["charge"] = int(options.mask_charge)
    if options.retarder:
        row["retarder"] = retarder_row(options, p)
        beam = _excitation(psf)
        if not options.retarder_hwp:             # after an HWP the light is not azimuthal, and its zero dark anyway
            row["azimuthal_share"] = round(beam.azimuthal_share(p), 4)
        row["zero_fill"] = round(beam.zero_fill(p), 4)
    if options.iris:
        row["lit"] = lit_zernikes(psf, p)
    if options.correlations:
        row["correlations"], row["std"], flat = correlations(v, nll, mode_list, held)
        if flat:
            row["no_curvature"] = flat
    z = np.asarray(data.z_nm, float)
    row["tilt"], row["tilt_whole"], curves = tilts(fm, batch, p, stack, keep, mode_list, step, z)
    return ScanFit(row, psf, fm, p, mu, stack, keep, z, tuple(step), mode_list, batch, curves, options)


def fit_best(data: ScanData, options: ScanOptions, progress=None, cancel=None) -> ScanFit:
    """``options.starts`` fits from different starts, the one of the lowest deviance kept; ``progress(fraction,
    text)`` over all of them.  With a vortex retarder and the ellipticity learnt, each from either handedness
    (`handedness_starts`)."""
    import dataclasses
    import time
    data = cropped(data, options)
    best = None
    runs = [(seed, chi) for chi in handedness_starts(options) for seed in range(options.starts)]
    for k, (seed, chi) in enumerate(runs):
        def tell(fraction, k=k):
            if progress is not None:
                text = f"start {k + 1} of {len(runs)}" if len(runs) > 1 else "fitting"
                progress((k + fraction) / len(runs), text)
        t0 = time.time()
        start = options if chi is None else dataclasses.replace(options, ellipticity_start_deg=chi)
        done = fit_scan(data, start, seed, tell, cancel)
        done.row["seconds"] = round(time.time() - t0, 1)
        if best is None or done.row["half_deviance"] < best.row["half_deviance"]:
            best = done
    return best


def handedness_starts(options: ScanOptions) -> tuple:
    """The ellipticities (°) to start from: ±30° with a vortex retarder whose input's ellipticity is learnt, None
    (the options' own start) otherwise.  Through the plate the handedness is a basin of its own: from χ = 0 a
    simulated χ = +30° ended at −19°, 126 deviance above the truth (iterations 300)."""
    learnt = options.polarisation != "linear" and "ellipticity_deg" not in options.fixed
    return (30.0, -30.0) if options.retarder and learnt else (None,)


def model_for(data: ScanData, options: ScanOptions, p: dict) -> ScanFit:
    """A fit's figures again from its saved parameters ``p``, without fitting: the model built as `fit_scan`
    builds it.  The row holds only what is measured from the model (``lit``, ``tilt``)."""
    data = cropped(data, options)
    stack = np.asarray(data.stack, float)
    keep = _mask(stack.shape, options)
    batch = _batch(data, options, keep)
    psf, fm, _ = build(data, options, batch)
    step = [h * options.scale for h in data.step_nm]
    z = np.asarray(data.z_nm, float)
    row = {"apd_um": options.apd_um}
    if "iris.na" in p:
        row["lit"] = lit_zernikes(psf, p)
    row["tilt"], row["tilt_whole"], curves = tilts(fm, batch, p, stack, keep, list(options.modes), step, z)
    with torch.no_grad():
        mu = fm(p, batch)[0, 0].numpy()
    return ScanFit(row, psf, fm, p, mu, stack, keep, z, tuple(step), list(options.modes), batch, curves, options)


def simulate_scan(options: ScanOptions, truth: dict, shape=(31, 31), step_nm=(40.0, 40.0), z_nm=None,
                  seed: int = 0) -> tuple[ScanData, dict]:
    """A bead scan drawn from the model `fit_scan` fits, with Poisson noise: ``truth`` in physical units by the
    model's names ("iris.na", "iris.centre", "pupil.phase" (rad, per ``options.modes``), "mask.centre",
    "emitter.xyz" (x, y, height; nm), "photons" per plane, "background"), the rest at the model's defaults.  For
    the tests and the page's figures; returns the scan and the parameters it was drawn with."""
    z = np.arange(-1000.0, 1001.0, 200.0) if z_nm is None else np.asarray(z_nm, float)
    K = len(z)
    stack = np.zeros((K, *shape))
    data = ScanData(stack, tuple(step_nm), z, "", "simulated")
    batch = _batch(data, options, np.ones(stack.shape, bool))
    _, fm, base = build(data, options, batch)
    p = dict(base)
    photons = np.broadcast_to(np.asarray(truth.get("photons", 2e5), float), (K,))
    if options.per_plane:
        p["emitter.photons_per_slice"] = _t(photons)[None]
    else:
        p["emitter.photons"] = _t(photons[:1])
        p["emitter.bleaching"] = torch.zeros(1, options.bleach_order, dtype=DT)
    p["emitter.background"] = _t([float(truth.get("background", 2.0))])
    p["emitter.xyz"] = _t([list(truth.get("emitter.xyz", (0.0, 0.0, 0.0)))])
    for name, value in truth.items():
        if name in ("photons", "background", "emitter.xyz"):
            continue
        p[name] = _t(value)
    with torch.no_grad():
        mu = fm(p, batch)[0, 0].numpy()
    data.stack = np.random.default_rng(seed).poisson(mu).astype(float)
    return data, p


def modes_text(modes) -> str:
    """'5-11' for a run of Noll indices, '5-8,11' for more."""
    out, run = [], []
    for j in sorted(modes):
        if run and j != run[-1] + 1:
            out.append(run)
            run = []
        run.append(j)
    if run:
        out.append(run)
    return ",".join(f"{r[0]}-{r[-1]}" if len(r) > 1 else f"{r[0]}" for r in out)


def parse_modes(text: str) -> tuple:
    """'5-11' or '5-8,11' as Noll indices."""
    out = []
    for part in str(text).replace(" ", "").split(","):
        if not part:
            continue
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return tuple(out)


def held_coordinates(hold, mode_list) -> dict:
    """'phase:7=0' (Noll 7), 'iris_centre:1=0', 'm_centre:0=0': {name: [(index, value)]}."""
    held = {}
    for h in hold:
        key, _, val = h.partition("=")
        name, _, idx = key.partition(":")
        i = int(idx or 0)
        if name == "phase":
            i = mode_list.index(i)
        held.setdefault(name, []).append((i, float(val)))
    return held


def _na_coord(na, lo, hi) -> float:
    if not lo < na < hi:
        raise ValueError(f"an NA of {na:g} is outside what the fit can take, {lo:g} to {hi:.3f}")
    return float(np.log((na - lo) / (hi - na)))


def fixed_coordinates(fixed: dict, mode_list, na_lo: float, na_hi: float) -> dict:
    """`ScanOptions.fixed` (physical, `FIXABLE`) as held coordinates {name: [(index, value)]}."""
    held = {}
    for name, value in fixed.items():
        if name not in FIXABLE:
            raise ValueError(f"cannot hold {name!r}; there are {', '.join(FIXABLE)}")
        if name == "gamma" and value == 0:       # a flat magnitude: no coordinate (`ScanOptions.flat`)
            continue
        coord, to = FIXABLE[name]
        if name == "na":
            to = lambda x: _na_coord(x, na_lo, na_hi)   # noqa: E731
        values = list(value) if np.ndim(value) else [value]
        if name == "phase" and len(values) != len(mode_list):
            raise ValueError(f"{len(values)} phases held for {len(mode_list)} modes ({modes_text(mode_list)})")
        held[coord] = [(i, to(x)) for i, x in enumerate(values) if x is not None]
    return held


def _retardance_coord(waves) -> float:
    """A retardance in waves as the fit's coordinate: 0.25 + 0.5·sigmoid(c), a quarter to three quarters of a
    wave, as `RetarderSpec` bounds it."""
    r = (float(waves) - 0.25) / 0.5
    if not 0 < r < 1:
        raise ValueError(f"a vortex retarder's retardance is between 0.25 and 0.75 waves, not {waves}")
    return float(np.log(r / (1 - r)))


def canonical_ellipse(psi_deg: float, chi_deg: float) -> tuple[float, float]:
    """(ψ, χ) in degrees as one names the ellipse: χ in [−45, 45], ψ in (−90, 90].  The fit's coordinates are
    unbounded, and (ψ, χ) is the ellipse (ψ + 90, 90 − χ) and (ψ, χ + 180) up to a global phase: a fit through
    a vortex retarder ended at (−79.6, 60.1) for (10, 30).  Held values are said as typed."""
    chi = (chi_deg + 90.0) % 180.0 - 90.0
    psi = psi_deg
    if chi > 45.0:
        psi, chi = psi + 90.0, 90.0 - chi
    elif chi < -45.0:
        psi, chi = psi + 90.0, -90.0 - chi
    psi = -((-psi + 90.0) % 180.0 - 90.0)
    return round(psi, 1) + 0.0, round(chi, 1) + 0.0         # + 0.0: no -0.0


def _turn_learnt(options: ScanOptions) -> bool:
    """Whether the plate's rotation is learnt as 2δ − ψ (`fit_scan`): it and the input's angle both learnt, and
    the input not held circular -- circular light's ψ is a global phase, and the plate's rotation then δ alone."""
    fixed, hold = options.fixed, [h.split(":")[0] for h in options.hold]
    chi = fixed.get("ellipticity_deg")
    circular = chi is not None and abs(abs(float(chi)) - 45.0) < 1e-9
    return not circular and "retarder_rotation_deg" not in fixed and "angle_deg" not in fixed \
        and "angle" not in hold and "r_rotation" not in hold


def retarder_rotation_sd(row) -> float:
    """The plate's rotation's σ in degrees, from the fit's covariance: r_rotation's own, or (r_turn + ψ)/2's."""
    sd, cor = row.get("std", {}), row.get("correlations", {})
    if "r_turn" in sd:
        a, b = sd["r_turn"], sd.get("angle", 0.0)
        rho = cor.get("r_turn", {}).get("angle", 0.0)
        return float(np.degrees(np.sqrt(max(a * a + b * b + 2 * rho * a * b, 0.0)) / 2))
    return float(np.degrees(sd.get("r_rotation", 0.0)))


def _excitation(psf):
    """The `ExcitationBeam` inside a scanned or confocal PSF."""
    return psf.beam


def retarder_row(options: ScanOptions, p: dict) -> dict:
    """The vortex retarder's parameters in the result's units: its order, rotation in degrees, retardance in
    waves, centre in objective pupil radii.  A retardance w and rotation δ are the plate 1 − w at δ + 90° (the
    fast and slow axes swapped: M changes only its sign), and a fast axis has no sign: so the retardance is said
    at most half a wave and the rotation modulo 180°.  At exactly half a wave the two are one plate, and its
    rotation is known modulo 90° only.

    Nothing of the plate is held for the likelihood's sake.  For circular input its rotation is only a phase of
    the converted light against what a retardance off half a wave leaves unconverted, and for linear input only
    2δ − ψ is seen where the plate is a half wave: both nearly flat, and their errors say so.  Holding one
    (tried) biased the retardance where the plate was not exactly a half-wave plate."""
    w = float(p["retarder.retardance"])
    rotation = float(np.degrees(float(p["retarder.rotation"])))
    if w > 0.5:
        w, rotation = 1.0 - w, rotation + 90.0
    return dict(order=int(options.retarder), rotation_deg=round(rotation % 180.0, 2), retardance=round(w, 4),
                centre=[round(float(c), 4) for c in p["retarder.centre"]], hwp_after=bool(options.retarder_hwp))


def beam_of(row: dict) -> tuple[dict, dict]:
    """Another fit's beam, to hold in this one: (`ScanOptions` fields it needs alike -- the modes, the fill, the
    iris's distance --, `ScanOptions.fixed`).  The beam before the SLM is the same whatever pattern the SLM
    shows, so a Gaussian scan's NA, iris, fill and aberrations hold for the day's donut scans, which then learn
    only their pattern, the bead and the detector.  Not the polarisation: a phase-only SLM shapes one linear
    component, so a pattern's fit takes its own."""
    modes = parse_modes(row["modes"])
    phase = list(row["phase"].values())
    if len(phase) != len(modes):
        raise ValueError("the result's phases do not match its modes")
    fixed = {"na": row["na"], "phase": phase}
    if row.get("iris_centre") is not None:
        fixed["iris_centre"] = list(row["iris_centre"])
    flat = row.get("fill_mode") == "flat"
    if flat:
        fixed["gamma"] = row.get("gamma", 0.0)
    else:
        fixed["fill"], fixed["fill_centre"] = row["fill"], list(row["fill_centre"])
    # a row without a distance was fitted when 45 mm was the default (before 2026-12-09)
    same = {"modes": modes, "fill": "flat" if flat else "gauss", "iris_z_mm": row.get("iris_z_mm", 45.0),
            "iris": bool(row.get("iris", True))}
    return same, fixed


# --------------------------------------------------------------------------------- what the fit says

def tilts(fm, batch, p, stack, keep, mode_list, step, z_nm):
    """The core's tilt (the report's), the whole field's, and what the tilt figure draws: (slopes, z, curves,
    errors, the whole field's curves with its slopes)."""
    slopes, (z, curves) = tilt(fm, batch, p, stack, keep, mode_list, step, z_nm, reach_nm=800.0, core_nm=500.0)
    w_slopes, (_, w_curves) = tilt(fm, batch, p, stack, keep, mode_list, step, z_nm)
    err = centroid_errors(stack.astype(float), background_of(p), step)
    return slopes, w_slopes, (slopes, z, curves, err, dict(w_curves, slopes=w_slopes))


def centroids(img, b, step):
    """[K, 2]: each plane's centre of light (x, y) in nm, the background b taken off and negatives clipped."""
    K, Y, X = img.shape
    w = np.clip(img - b, 0, None)
    yy, xx = np.mgrid[:Y, :X]
    tot = w.sum((1, 2))
    cx = (w * xx).sum((1, 2)) / tot - (X - 1) / 2
    cy = (w * yy).sum((1, 2)) / tot - (Y - 1) / 2
    return np.stack([cx * step[0], cy * step[1]], 1)


def core_centroids(img, b, step, radius_nm=500.0, iters=4):
    """[K, 2]: each plane's centre of light within ``radius_nm`` of itself (iterated from the whole field's).  The
    whole field's centre is pulled by the out-of-focus halo 0.5-1 µm off the beam, at the scan field's edge, where
    data and model differ by a few per cent: summed over a thousand pixels that moves the centre by 20 nm while
    the core agrees within a few.  The core is what the tilt is about."""
    K, Y, X = img.shape
    w = np.clip(img - b, 0, None)
    yy, xx = np.mgrid[:Y, :X]
    xn, yn = (xx - (X - 1) / 2) * step[0], (yy - (Y - 1) / 2) * step[1]
    c = centroids(img, b, step)
    for _ in range(iters):
        m = np.hypot(xn[None] - c[:, 0, None, None], yn[None] - c[:, 1, None, None]) < radius_nm
        wm = w * m
        tot = wm.sum((1, 2))
        c = np.stack([(wm * xn).sum((1, 2)) / tot, (wm * yn).sum((1, 2)) / tot], 1)
    return c


def centroid_errors(img, b, step, radius_nm=500.0):
    """[K, 2]: the Poisson error of each plane's core centre of light (`core_centroids`), nm:
    var = sum(counts (x - c)^2) / signal^2 over the core."""
    K, Y, X = img.shape
    w = np.clip(img - b, 0, None)
    yy, xx = np.mgrid[:Y, :X]
    xn, yn = (xx - (X - 1) / 2) * step[0], (yy - (Y - 1) / 2) * step[1]
    c = core_centroids(img, b, step, radius_nm)
    dx, dy = xn[None] - c[:, 0, None, None], yn[None] - c[:, 1, None, None]
    m = np.hypot(dx, dy) < radius_nm
    tot = (w * m).sum((1, 2))
    return np.stack([np.sqrt((img * m * dx ** 2).sum((1, 2))) / tot,
                     np.sqrt((img * m * dy ** 2).sum((1, 2))) / tot], 1)


def tilt(fm, batch, p, stack, keep, mode_list, step, z_nm, reach_nm=1000.0, core_nm=None):
    """How the beam's centre moves with z, and what makes it move: the centre of light per plane in the data and in
    the model, and in the model again with the beam on the objective's axis (iris and SLM pattern moved together),
    with the iris on the SLM pattern's axis, without coma (Noll 7, 8) and without any aberration.  An
    off-centre iris sends the light in at an angle, which tilts the whole focal cone; coma tilts it too, through the
    asymmetric focus and defocus together.  The slopes are straight lines through the planes within ``reach_nm``
    of the stage's zero, where the light stays in the scan field: nm sideways per µm of z."""
    b = background_of(p)
    variants = {"data": None, "model": {}}
    if "iris.centre" in p:
        if "mask.centre" in p:           # the beam is the SLM pattern's axis: move iris and pattern together
            mc = p["mask.centre"].clone()
            variants["beam on axis"] = {"iris.centre": p["iris.centre"] - mc,
                                        "mask.centre": torch.zeros(2, dtype=mc.dtype)}
            variants["iris on SLM axis"] = {"iris.centre": mc}
        else:
            variants["beam on axis"] = {"iris.centre": torch.zeros(2, dtype=p["iris.centre"].dtype)}
    coma = [i for i, j in enumerate(mode_list) if j in (7, 8)]
    if coma:
        ph = p["pupil.phase"].clone()
        ph[coma] = 0
        variants["no coma"] = {"pupil.phase": ph}
    variants["no aberrations"] = {"pupil.phase": torch.zeros_like(p["pupil.phase"])}
    z = np.asarray(z_nm, float)
    near = np.abs(z) <= reach_nm
    curves, slopes = {}, {}
    with torch.no_grad():
        for name, change in variants.items():
            img = np.where(keep, stack, b) if change is None else fm(dict(p, **change), batch)[0, 0].numpy()
            c = centroids(img, b, step) if core_nm is None else core_centroids(img, b, step, core_nm)
            curves[name] = c
            if near.sum() >= 2:
                fit = np.polyfit(z[near] / 1000.0, c[near], 1)
                slopes[name] = [round(float(fit[0, 0]), 1), round(float(fit[0, 1]), 1)]
            else:                        # a single plane, or planes all beyond the reach: no slope
                slopes[name] = [float("nan"), float("nan")]
    return slopes, (z, curves)


def lit_disc(psf, p):
    """The aberration over the lit part of the pupil: the iris's disc, in waves, with the Noll coefficients on that
    disc as its own unit disc.  The learnt modes live on the objective's whole pupil (NA 1.45), of which the iris
    lights the middle 65 %: over the lit disc much of their "coma" is tilt and defocus, which only move the focus.
    Returns (coefficients {Noll: waves}, the map in waves with piston, tilt and defocus removed, the lit mask)."""
    from ..optics.zernike import zernike
    pupil = psf.pupil
    with torch.no_grad():
        _, phase = pupil.inner(p)       # the objective's phase: not the iris's Fresnel shadow, which is diffraction
    phase = phase.numpy()
    c = p["iris.centre"].numpy() * pupil.inner.na
    na = min(float(p["iris.na"]), pupil.inner.na)   # an iris held open: the objective's aperture is the disc
    ru, rv = (pupil.u.numpy() - c[0]) / na, (pupil.v.numpy() - c[1]) / na
    rho, phi = np.hypot(ru, rv), np.arctan2(rv, ru)
    lit = rho <= 1
    W = phase[lit] / (2 * np.pi)
    js = list(range(1, 23))
    A = np.stack([zernike(j, rho[lit], phi[lit]) for j in js], 1)
    a = np.linalg.lstsq(A, W, rcond=None)[0]
    res = W - A[:, :4] @ a[:4]
    out = np.full(phase.shape, np.nan)
    out[lit] = res
    return dict(zip(js, a, strict=True)), out, lit


def lit_zernikes(psf, p) -> dict:
    """`lit_disc`'s numbers for the result line: waves RMS per mode (5-11), and the whole's RMS and P-V."""
    coef, res, lit = lit_disc(psf, p)
    w = res[lit]
    return {"modes_waves": {NOLL[j]: round(float(coef[j]), 4) for j in range(5, 12)},
            "rms_waves": round(float(w.std()), 4), "pv_waves": round(float(np.ptp(w)), 3),
            "strehl": round(float(np.exp(-(2 * np.pi * w.std()) ** 2)), 3)}


def correlations(v, nll, mode_list, held, h=1e-4):
    """The shared parameters' correlations and standard deviations from the Hessian of the negative log-likelihood
    at the optimum, over every free coordinate (the per-plane photons included, then marginalised by the inverse):
    central differences of the gradient.  In the optimiser's coordinates -- the phases in rad, the iris's centre in
    objective pupil radii and xyz in 100 nm are linear in them; the NA, γ and the fill are not, so their rows read
    as the coordinates'.  Poisson's: the data's excess noise (about twice Poisson) widens every σ by about √2 and
    leaves the correlations.  Returns (correlations, σ, the coordinates the likelihood does not see)."""
    names, coords = [], []
    for name, t in v.items():
        if name in ("B", "gx"):                  # the line background: thousands of nuisances, held here
            continue
        for i in range(t.numel()):
            if any(i == j for j, _ in held.get(name, [])):
                continue
            label = name if t.numel() == 1 else f"{name}[{i}]"
            if name == "phase":
                label = NOLL.get(mode_list[i], f"Z{mode_list[i]}")
            names.append(label)
            coords.append((name, i))

    def grad():
        for t in v.values():
            t.grad = None
        L = nll()
        L.backward()
        return torch.cat([v[n].grad.reshape(-1)[i:i + 1] for n, i in coords])

    n = len(coords)
    H = torch.zeros(n, n, dtype=DT)
    for k, (name, i) in enumerate(coords):
        flat = v[name].data.view(-1)
        flat[i] += h
        gp = grad()
        flat[i] -= 2 * h
        gm = grad()
        flat[i] += h
        H[k] = (gp - gm) / (2 * h)
    H = (H + H.T) / 2
    flat_dirs = [names[k] for k in range(len(names)) if abs(float(H[k, k])) < 1e-12]
    C = torch.linalg.pinv(H)
    sd = torch.sqrt(torch.clamp(torch.diag(C), min=0))
    R = C / torch.outer(sd, sd)
    shared = [k for k, nm in enumerate(names) if not nm.startswith("lnN")]
    corr = {names[a]: {names[b]: round(float(R[a, b]), 3) for b in shared if b != a} for a in shared}
    std = {names[a]: float(f"{float(sd[a]):.3g}") for a in shared}
    return corr, std, flat_dirs


# ---------------------------------------------------------------------- the numbers in the microscope's units

def sigmoid_sd(value, lo, hi, sd_coord):
    """σ of a value lo + (hi − lo)·sigmoid(c) from σ of c."""
    s = (value - lo) / (hi - lo)
    return sd_coord * (hi - lo) * s * (1 - s)


def na_sd(row) -> float:
    """σ of the learnt NA, from its coordinate's."""
    from ..model.pupil import GRID_MARGIN
    return sigmoid_sd(row["na"], NA_LO, row.get("objective_na", 1.45) * GRID_MARGIN,
                      row.get("std", {}).get("na", 0.0))


def overfilled(row) -> bool:
    """The iris held open and centred: the objective's aperture cuts the beam, the fill's centre places it."""
    fixed = row.get("fixed") or {}
    held_open = ("iris_centre" in fixed and "na" in fixed
                 and fixed["na"] >= row.get("objective_na", 1.45) - 1e-9)
    return held_open or any(h.startswith("iris_centre") for h in row.get("hold", []))


def pattern_offset(row) -> tuple[float, float]:
    """A half-moon's step line against the beam's centre (the iris's), across the line, objective pupil radii:
    (value, σ), σ from the covariance of its offset and the iris's centre."""
    th = float(row["mask_params"].get("rotation", 0.0))
    n = np.array([-np.sin(th), np.cos(th)])
    iris = np.array(row.get("iris_centre") or [0.0, 0.0], float)
    value = float(row["mask_params"]["offset"] - n @ iris)
    sd, cor = row.get("std", {}), row.get("correlations", {})
    s = [sd.get("m_offset", 0.0)] + [sd.get(f"iris_centre[{i}]", 0.0) for i in range(2)]
    w = [1.0, -n[0], -n[1]]
    names = ["m_offset", "iris_centre[0]", "iris_centre[1]"]
    var = 0.0
    for a in range(3):
        for b in range(3):
            rho = 1.0 if a == b else cor.get(names[a], {}).get(names[b], 0.0)
            var += w[a] * w[b] * rho * s[a] * s[b]
    return value, float(np.sqrt(max(var, 0.0)))


def offset(row, a, b=None):
    """(value, σ) per axis of centre ``a`` minus centre ``b`` ("iris_centre", "m_centre", "fill_centre",
    "r_centre" the vortex retarder's), or of ``a`` alone: in objective pupil radii, σ from the fit's covariance
    with the two centres' correlation."""
    sd, cor = row.get("std", {}), row.get("correlations", {})
    if a == "fill_centre":
        return [(float(row["fill_centre"][i]), float(sd.get(f"centre[{i}]", 0.0))) for i in range(2)]

    def centre(name):
        return np.array(row["iris_centre"] if name == "iris_centre" else row["retarder"]["centre"]
                        if name == "r_centre" else row["mask_params"]["centre"])
    va = centre(a)
    vb = np.zeros(2) if b is None else centre(b)
    out = []
    for i in range(2):
        na_, nb = f"{a}[{i}]", f"{b}[{i}]"
        s2 = sd.get(na_, 0.0) ** 2
        if b is not None:
            rho = cor.get(na_, {}).get(nb, 0.0)
            s2 += sd.get(nb, 0.0) ** 2 - 2 * rho * sd.get(na_, 0.0) * sd.get(nb, 0.0)
        out.append((float(va[i] - vb[i]), float(np.sqrt(max(s2, 0.0)))))
    return out


def physical_std(row: dict, p: dict, modes) -> dict:
    """The Hessian's σ (``row["std"]``, in the fit's coordinates) in the physical units of the parameters ``p``
    (``modes`` the phase's Noll indices in its order, `ScanFit.modes`),
    by name and shaped as they are: NaN where a value was held or not seen.  Each coordinate's map is the one
    `fit_scan` puts it through -- linear for the phases (rad), centres (objective pupil radii) and angles (rad),
    × `POS` for positions, exp for the fill, background and balance, the bounded sigmoids for the NA, γ, the
    top-hat's radius and the retardance -- so a σ is the delta method's, first order; the photons' are left out
    (the per-plane counts are the Hessian's nuisances)."""
    sd = row.get("std") or {}
    out = {name: np.full(np.shape(_np64(t)), np.nan) for name, t in p.items() if name != "line.background"}

    def put(name, value, index=None):
        if name not in out or value is None:
            return
        if index is None or out[name].ndim == 0:
            out[name] = np.asarray(float(value)) if out[name].ndim == 0 else np.full(out[name].shape, float(value))
        else:
            out[name].reshape(-1)[index] = float(value)

    def value(name):
        return float(_np64(p[name]).reshape(-1)[0])

    na_name = "iris.na" if "iris.na" in p else "pupil.na"
    if "na" in sd:
        put(na_name, na_sd(row))
    for i, j in enumerate(modes):
        put("pupil.phase", sd.get(NOLL.get(j, f"Z{j}")), i)
    linear = {"iris_centre": "iris.centre", "centre": "beam.centre", "m_centre": "mask.centre",
              "r_centre": "retarder.centre", "angle": "beam.angle", "ellipticity": "beam.ellipticity",
              "m_alpha": "mask.alpha", "m_rotation": "mask.rotation", "m_delta": "mask.delta",
              "r_rotation": "retarder.rotation"}
    scaled = {"xyz": ("emitter.xyz", POS), "ph_off": ("pinhole.offset", POS)}
    for label, s in sd.items():
        coord, _, rest = label.partition("[")
        index = int(rest.rstrip("]")) if rest else None
        if coord in linear:
            put(linear[coord], s, index)
        elif coord in scaled:
            put(scaled[coord][0], s * scaled[coord][1], index)
    if "lnfill" in sd and "beam.fill" in p:
        put("beam.fill", value("beam.fill") * sd["lnfill"])
    if "lnb" in sd and "emitter.background" in p:
        put("emitter.background", value("emitter.background") * sd["lnb"])
    if "m_lnbalance" in sd and "mask.balance" in p:
        put("mask.balance", value("mask.balance") * sd["m_lnbalance"])
    if "gamma" in sd and "pupil.gamma" in p:
        g = value("pupil.gamma")
        put("pupil.gamma", sd["gamma"] * g * (1 - g / 2))
    if "m_radius" in sd and "mask.radius" in p:
        put("mask.radius", sigmoid_sd(value("mask.radius"), 0.2, 0.98, sd["m_radius"]))
    if "r_retardance" in sd and "retarder.retardance" in p:
        put("retarder.retardance", sigmoid_sd(value("retarder.retardance"), 0.25, 0.75, sd["r_retardance"]))
    if "r_turn" in sd and "retarder.rotation" in p:
        put("retarder.rotation", np.radians(retarder_rotation_sd(row)))
    return out


def _np64(t) -> np.ndarray:
    return t.detach().cpu().double().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, float)


def pupil_um(row) -> float:
    """One objective pupil radius at the back aperture, µm: the focal length times the NA."""
    return row.get("f_obj_mm", 1.8) * row.get("objective_na", 1.45) * 1000.0
