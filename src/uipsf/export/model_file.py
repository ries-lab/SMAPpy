"""The model file: everything needed to recompute a learned PSF, in one HDF5 file (plan §5.8).

uipsf's only output.  SMAPpy loads it with `load_model`, samples it with
`LearnedPSF.psf` on a grid of its choosing and makes its spline from that
(plan §6), so the spline's format and normalisation have one owner.

**Where.**  A file of its own, or a group of another file: SMAPpy writes the model into its spline
calibration (`save_model`'s ``group``, `EMBEDDED`), so that the spline and what it was drawn from travel as
one file.  `load_model` finds it in either.

**Layout** (``format = "uipsf-model"``, ``version`` = `VERSION`), from the file's or the group's root:

- ``/model``: the components as a JSON description (`describe`; `build`
  makes the same model again), and every shared parameter in physical
  units, ``/model/params/<name>``, with its CRLB beside it in
  ``/model/crlb/<name>`` where it was fitted.  The description has one
  entry per channel (``channels``, the main one first): its optics, pupil
  (the Zernike modes as Noll indices, in the order of the coefficients),
  PSF settings and starting transform.  Channel c ≥ 1's parameters carry
  the prefix ``ch<c>.`` (`model.channels`): ``ch1.pupil.phase``, and its
  transform to the main channel's chip pixels ``ch1.transform`` (the 3×3
  matrix row by row without H₂₂ = 1, SMAPpy's direction, secondary →
  main), photon share ``ch1.share`` and defocus offset ``ch1.dz`` (nm).

For channels split on one chip, ``/model`` also holds the split's
geometry (attribute ``geometry``, JSON) as SMAPpy records it with a dual
calibration (`DualColorCalibration.geometry`: layout, main channel, the two
channels' rectangles and flips on the chip, image shape, coordinate system,
the stacks' camera ROIs).  With it, SMAPpy turns the file into one of its own dual
calibrations, which its global fitter reads: each channel sampled with
`LearnedPSF.psf(…, channel=c)` on one z grid and normalised jointly as
`positive_pair_models` does (its ``photon_normalization`` is then each
channel's share), the secondary's spline in the camera's orientation, and
`LearnedPSF.transform(1)` as its ``transformation``.

**Versions.**  A file is written as `VERSION`, and read up to it.  8: a scanned beam's model, attribute
``modality = "scanned beam"`` at the root (`scanned_model`: a bead scan's fit, `workflows.scan_beads`, with its
description, its parameters and their σ, the input field at the back aperture and the focal intensity); a PSF
file has no ``modality``, and this module's readers refuse one that has (`model_group`).  7: a pupil's phase
mask (a pupil entry's ``mask``, `model.mask.config` with the objective's ``aperture_na``; its parameters
``mask.centre``, ...).  6: a minimal pupil's held γ and h
(``held_gamma``, ``held_ring_h``: in situ holds a bead model's γ), and the options (`BeadSettings`) with the
PSF model's choices nested (``psf``, `PSFModelSettings`).  5: the minimal pupil
(`model.MinimalPupil`: a pupil entry ``kind = "minimal"`` with the objective's ``na``, the parameters
``pupil.gamma`` and ``pupil.ring_h``), the PSF's ``pixel_blur``, and the geometry's drift by name
(``drift``, ``drift_axes``, ``geometry.drift_rate``).  4: a field-dependent pupil (a channel's ``field``
entry, `model.field`, and its coefficients ``field.phase``).  3: a coverslip tilt (``geometry.tilt``, its
settings in the geometry's entry) or a coverslip off its design thickness (``d_cov_nm``,
``d_cov_design_nm`` in the optics).  2 (M4): the ``channels`` list and the geometry.  1: one channel, its
optics, pupil and PSF at the top of the description; still read.
- ``/fit``: objective, stop reason, iterations, condition, the history
  (JSON), the shared covariance with its layout, and the used beads' own
  parameters and CRLBs (``/fit/emitters/<name>``).
- ``/beads``: the bead table (JSON, `BeadTable.as_dicts`), its thresholds
  and the rejection settings.
- ``/diagnostics``: the residual atlas and the held-out report (JSON).
- ``/model/halves``, optional, once a half-split uncertainty was learnt (`diagnostics.halves`): per
  shared parameter its standard deviation from the halves (``<name>``) and every half's value
  (``<name>.values``, [K, 2, ...]); the splits' bead ids and the seed as attributes.  A file without it
  reads as before, so it needs no new version.

JSON rather than one dataset per number: the tables are small and their
fields grow; a reader of another language still finds plain text.  NaN is
written as JSON's ``NaN`` (Python's reading; a bead never scored has NaN
scores).  The data themselves are not stored: the stacks are the user's
files, and the model file stays small (≈ 100 kB).
"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

import h5py
import numpy as np
import torch

from ..model import (
    Bleaching,
    Constant,
    FieldPolynomial,
    ForwardModel,
    MinimalPupil,
    PerObservation,
    PerSliceFactor,
    PixelPupil,
    Planar,
    VectorPSF,
    ZernikePupil,
)
from ..model.channels import Channel, prefix, unpack_transform, view
from ..model.geometry import TILT_PRIOR_RAD, BeadStackGeometry, CoverslipStackGeometry, InSituGeometry
from ..model.mask import config as mask_config
from ..model.mask import make_mask
from ..optics import Optics, PupilGrid

FORMAT = "uipsf-model"
VERSION = 8
#: the coverslip's entries of the optics, left out where they are the defaults so that a version-2 reader
#: still builds the optics of a model that does not need them
_COVERSLIP = {"d_cov_nm": 170_000.0, "d_cov_design_nm": 170_000.0}
CONVENTIONS = 1          # docs/uipsf/conventions.md: axes, signs and units of the stored numbers


def _describe_channel(ch: Channel) -> dict:
    psf, pupil = ch.psf, ch.psf.pupil
    if isinstance(pupil, MinimalPupil):
        pup = dict(kind="minimal", phase_modes=list(pupil.phase_modes), na=pupil.na, saf_damping=pupil.saf_damping,
                   held_gamma=pupil.held_gamma, held_ring_h=pupil.held_ring_h, learn_na=pupil.learn_na)
        if pupil.held_phase:
            pup["held_phase"] = {str(j): v for j, v in pupil.held_phase.items()}
    elif isinstance(pupil, ZernikePupil):
        pup = dict(kind="zernike", phase_modes=list(pupil.phase_modes),
                   magnitude_modes=list(pupil.magnitude_modes), high_na=bool(pupil.high_na))
        # held modes are part of the model, not parameters: written here, absent in older files
        if pupil.held_phase:
            pup["held_phase"] = {str(j): v for j, v in pupil.held_phase.items()}
        if pupil.held_magnitude:
            pup["held_magnitude"] = {str(j): v for j, v in pupil.held_magnitude.items()}
        if pupil.saf_damping:                            # absent in older files: no ring
            pup.update(saf_damping=True, held_ring_h=pupil.held_ring_h)
    elif isinstance(pupil, PixelPupil):
        pup = dict(kind="pixel")
    else:
        raise TypeError(f"no model-file entry for the pupil {type(pupil).__name__}")
    if getattr(pupil, "mask", None) is not None:          # absent in older files: no mask
        pup["mask"] = dict(mask_config(pupil.mask.spec), aperture_na=pupil.mask.aperture_na)
    optics = {k: v for k, v in dataclasses.asdict(psf.grid.optics).items() if _COVERSLIP.get(k, None) != v}
    return dict(name=ch.name, optics=optics, pupil_size=psf.grid.size, pupil=pup,
                psf=dict(kind=psf.kind, analyser=psf.analyser, roi_shape=list(psf.roi_shape),
                         upsample=psf.upsample, bead_radius_nm=psf.bead_radius_nm,
                         sigma_init_nm=list(psf.sigma_init), fit_sigma=psf.fit_sigma,
                         round_sigma=psf.round_sigma, pixel_blur=psf.pixel_blur, learn_n_med=psf.learn_n_med,
                         **(dict(saf_only_depth=True) if psf.saf_only_depth else {}),
                         **(dict(phase_reference_nm=psf.phase_reference_nm) if psf.phase_reference_nm else {})),
                transform=ch.transform.tolist(), share=ch.share, dz_nm=ch.dz_nm, fit_transform=ch.fit_transform,
                **({} if getattr(ch, "field", None) is None else dict(field=ch.field.config())))


def describe(model: ForwardModel) -> dict:
    """The components of ``model`` and their settings, as plain data: what `build` needs."""
    g = model.geometry
    if isinstance(g, InSituGeometry):
        geometry = dict(kind="in situ", focus_nm=g.focus_nm, focus_prior_nm=g.focus_prior_nm, fit_focus=g.fit_focus)
    elif isinstance(g, CoverslipStackGeometry):
        geometry = dict(kind="coverslip stack", sweeps=g.sweeps, focus_nm=g.focus_nm.tolist(),
                        centre_px=list(g.centre_px), pixel_nm=list(g.pixel_nm), height_nm=g.height_nm,
                        fit_plane=g.fit_plane, focus_prior_nm=g.focus_prior_nm, plane_prior=g.plane_prior,
                        curvature=g.curvature)
    else:
        geometry = dict(kind="bead stack", drift=g.drift, drift_axes=g.drift_axes, drift_prior_nm=g.drift_prior_nm,
                        z_scale=g.z_scale, z_scale_prior=g.z_scale_prior)
    if g.fit_tilt or g.tilt_rad is not None:            # absent in older files: no tilt
        geometry.update(fit_tilt=g.fit_tilt, tilt_rad=g.tilt_rad, tilt_prior_rad=g.tilt_prior_rad)
    i = model.intensity
    if isinstance(i, PerSliceFactor):
        intensity = dict(kind="per-slice factor", order=i.order, prior_sigma=i.prior_sigma)
    elif isinstance(i, Bleaching):
        intensity = dict(kind="bleaching", order=i.order)
    elif isinstance(i, PerObservation):
        intensity = dict(kind="per observation")
    else:
        raise TypeError(f"no model-file entry for the intensity {type(i).__name__}")
    background = dict(kind="planar") if isinstance(model.background, Planar) else dict(kind="constant")
    return dict(channels=[_describe_channel(ch) for ch in model.channels], geometry=geometry,
                intensity=intensity, background=background)


def _build_channel(config: dict, device, dtype) -> Channel:
    o = dict(config["optics"])
    o["pixel_size_nm"] = tuple(o["pixel_size_nm"])
    grid = PupilGrid.build(Optics(**o), config["pupil_size"], device=device, dtype=dtype)
    pup = config["pupil"]
    if pup["kind"] == "minimal":
        pupil = MinimalPupil(grid, phase_modes=pup["phase_modes"], na=pup["na"], held_phase=pup.get("held_phase"),
                             saf_damping=pup["saf_damping"], held_gamma=pup.get("held_gamma"),
                             held_ring_h=pup.get("held_ring_h"), learn_na=pup.get("learn_na", False))
    elif pup["kind"] == "zernike":
        pupil = ZernikePupil(grid, phase_modes=pup["phase_modes"], magnitude_modes=pup["magnitude_modes"],
                             high_na=pup["high_na"], held_phase=pup.get("held_phase"),
                             held_magnitude=pup.get("held_magnitude"), saf_damping=pup.get("saf_damping", False),
                             held_ring_h=pup.get("held_ring_h"))
    else:
        pupil = PixelPupil(grid)
    if pup.get("mask"):
        m = dict(pup["mask"])
        pupil.mask = make_mask(m, grid, aperture_na=m.pop("aperture_na", None))
    s = config["psf"]
    psf = VectorPSF(grid, pupil, tuple(s["roi_shape"]), upsample=s["upsample"], kind=s["kind"],
                    analyser=s["analyser"], bead_radius_nm=s["bead_radius_nm"], sigma_nm=tuple(s["sigma_init_nm"]),
                    fit_sigma=s.get("fit_sigma", True), round_sigma=s.get("round_sigma", False),
                    pixel_blur=s["pixel_blur"], learn_n_med=s.get("learn_n_med", False),
                    saf_only_depth=s.get("saf_only_depth", False),
                    phase_reference_nm=s.get("phase_reference_nm", 0.0))
    field = None if config.get("field") is None else FieldPolynomial.from_config(config["field"])
    return Channel(psf, transform=config.get("transform"), share=config.get("share"), dz_nm=config.get("dz_nm"),
                   name=config.get("name"), fit_transform=config.get("fit_transform", True), field=field)


def build(config: dict, device=None, dtype=torch.float32) -> ForwardModel:
    """The `ForwardModel` that ``config`` (`describe`) describes; a version-1 description (one channel,
    its entries at the top) too."""
    channels = [_build_channel(c, device, dtype) for c in config.get("channels", [config])]
    g = config["geometry"]
    tilt = dict(fit_tilt=g.get("fit_tilt", False), tilt_rad=g.get("tilt_rad"),
                tilt_prior_rad=g.get("tilt_prior_rad", TILT_PRIOR_RAD))
    if g.get("kind") == "in situ":
        geometry = InSituGeometry(g["focus_nm"], g["focus_prior_nm"], g["fit_focus"], **tilt)
    elif g.get("kind") == "coverslip stack":
        geometry = CoverslipStackGeometry(g["sweeps"], g["focus_nm"], g["centre_px"], g["pixel_nm"], g["height_nm"],
                                          g["fit_plane"], focus_prior_nm=g["focus_prior_nm"],
                                          plane_prior=g["plane_prior"], curvature=g.get("curvature", False))
    else:
        geometry = BeadStackGeometry(g["drift"], g["drift_prior_nm"], g["z_scale"], g["z_scale_prior"], **tilt,
                                     drift_axes=g["drift_axes"])
    i = config["intensity"]
    intensity = {"bleaching": lambda: Bleaching(i["order"]),
                 "per-slice factor": lambda: PerSliceFactor(i["order"], i["prior_sigma"]),
                 "per observation": PerObservation}[i["kind"]]()
    pixel = channels[0].pixel_size_nm
    background = Planar(pixel) if config["background"]["kind"] == "planar" else Constant()
    return ForwardModel(channels, geometry, intensity, background)


def from_description(description: dict, optics: Optics, roi_px: int = 27, upsample: int = 1,
                     z_max_nm: float = 2000.0, pupil_size: int | None = None, device=None,
                     dtype=torch.float64) -> LearnedPSF:
    """The one-channel model a PSF's description (`VectorPSF.describe`) stands for, with ``optics``: what a
    pupil kept with a microscope (SMAPpy's `microscope_db.keep_pupil`) is drawn as, without its model file.

    The description holds what a bead model learnt that belongs to the objective -- every phase mode in nm of
    wavefront, γ and the learnt NA of a minimal pupil or a Zernike pupil's magnitude modes, the blur -- and
    ``optics`` the rest: the emission it is drawn at (the phase goes through nm, so a pupil learnt at 676 nm
    draws at 700), the immersion, the sample's index and the pixel.  ``optics.NA`` is the objective's: a
    minimal pupil's grid reaches beyond it, and its learnt NA, where it has one, cuts it.  Every parameter is
    the description's, none learnt: a model to draw, as `sample_psf` draws a loaded one.  The pupil grid keeps
    defocus up to ``z_max_nm`` from aliasing (`choose_pupil_size`), the depths a focus in the sample reaches,
    unless ``pupil_size`` is given; on the CPU by default.

    A field-dependent model has one pupil per place on the chip; its description is its centre's, and so is
    the model made here."""
    from ..model.build import start_from
    from ..model.geometry import InSituGeometry
    from ..model.pupil import minimal_grid_optics
    from ..optics import choose_pupil_size
    from ..optics.zernike import noll_to_nm
    # on the CPU unless asked: a model to draw a spline from, in float64, which Apple's GPU has not
    device = torch.device("cpu") if device is None else device
    kind = description.get("kind")
    phase = sorted(int(j) for j in (description.get("phase_nm") or {}))
    if kind == "minimal":
        g = minimal_grid_optics(optics)
        grid = PupilGrid.build(g, pupil_size or choose_pupil_size(g, z_max_nm), device=device, dtype=dtype)
        pupil = MinimalPupil(grid, phase_modes=phase, na=optics.NA)
    elif kind == "zernike":
        grid = PupilGrid.build(optics, pupil_size or choose_pupil_size(optics, z_max_nm), device=device,
                               dtype=dtype)
        magnitude = sorted(int(j) for j in (description.get("magnitude") or {}))
        pupil = ZernikePupil(grid, phase_modes=phase, magnitude_modes=magnitude)
    else:
        raise ValueError(f"a description of kind {kind!r} cannot be drawn: a minimal or a Zernike pupil, "
                         f"kept from a bead model since November 2026")
    sigma = [float(v) for v in (description.get("sigma_nm") or [0.0])]
    # a round blur is described as its value on both axes (`VectorPSF.describe`)
    round_sigma = sigma[0] == sigma[-1]
    sigma = sigma[:1] if round_sigma else sigma[:2]
    psf = VectorPSF(grid, pupil, (int(roi_px), int(roi_px)), upsample=int(upsample),
                    sigma_nm=(sigma[0], sigma[-1]), round_sigma=round_sigma,
                    pixel_blur=bool(description.get("pixel_blur", True)))
    model = ForwardModel([Channel(psf)], InSituGeometry(0.0, None, False), PerObservation(), Constant())
    shared = {spec.name: torch.as_tensor(spec.init, dtype=dtype, device=device).expand(spec.shape).clone()
              for spec in psf.specs()}
    shared.update(start_from(pupil, description, optics.wavelength_nm))
    shared["psf.sigma"] = torch.tensor(sigma, dtype=dtype, device=device)
    order = max([noll_to_nm(j)[0] for j in phase] + [2])
    magnitude_kind = ("minimal" if kind == "minimal" else
                      "symmetric" if all(noll_to_nm(j)[1] == 0 for j in pupil.magnitude_modes) else "free")
    # what a run that starts from this model (in situ, `BeadSettings.from_options`) reads it as
    options = {"psf": {"magnitude": magnitude_kind, "zernike_order": order,
                       "blur": "round" if round_sigma else "free"}}
    return LearnedPSF(model, shared, {}, describe(model), options=options)


#: positions `sample_psf` draws at once
SAMPLE_CHUNK = 256


def sample_psf(model: ForwardModel, shared: dict, xyz_nm, roi_px=None, depth_nm=None, include_bead=False,
               upsample: int | None = None, channel: int = 0, field_xy=None) -> torch.Tensor:
    """The learned PSF of ``channel`` at positions ``xyz_nm`` [N, 3]: [N, Y, X] expected photons per pixel
    for one photon of the emitter, on the CPU.

    x and y are from the centre of the channel's own region, in its own (camera) orientation: SMAPpy
    samples every channel with the emitter on the central knot.  z is the emitter's height above the
    *main* channel's focus, for every channel: the channel's defocus offset is applied here, so both
    channels are sampled on one z grid and a biplane offset is in the PSFs (plan §6.4).  The channel's
    photon share is included, so the channels together hold the emitter's photon, as SMAPpy's
    `positive_pair_models` normalises a pair jointly; with one channel the share is 1.

    The blur is the learned one (with the pixel's under it where the model has it); the bead's size, part of
    the bead stacks and not of a point emitter, is left out unless ``include_bead`` (then ``xyz_nm`` must be
    one stack of equal z steps), and so is the pupil's ring damping (``saf_damping``: the beads' dye above
    the glass): `VectorPSF.for_emitters`.  The stage's z scale is not applied: z is the emitter's, not an
    objective position.  Pixels are
    integrated by summing ``upsample``² sub-samples (default the model's); sample the light at more
    of them for a spline that must not inherit the sampling's error.  ``roi_px`` is the region,
    an int or (Y, X), default the model's.  ``depth_nm``, the emitter's height in the sample (in situ,
    `InSituGeometry`), is one value or one per position.  ``field_xy`` (x, y), chip pixels, is where on
    the chip a field-dependent model (`model.field`) is drawn; default the field's centre.
    """
    base = model.channels[channel].psf
    roi = base.roi_shape if roi_px is None else (roi_px, roi_px) if np.isscalar(roi_px) else tuple(roi_px)
    up = base.upsample if upsample is None else int(upsample)
    # the point-emitter view (`VectorPSF.for_emitters`), or with ``include_bead`` the beads' own
    height = shared.get("geometry.height") if base.saf_only_depth else None    # molecules on the coverslip
    psf = base.resized(roi, up) if include_bead else base.for_emitters(roi, up, height_nm=height)
    dev, dt = base.grid.rho.device, base.grid.rho.dtype
    xyz = torch.as_tensor(xyz_nm, dtype=dt, device=dev).reshape(1, -1, 3)
    shared = {k: torch.as_tensor(v, device=dev) for k, v in shared.items()}
    p = view(shared, channel)
    field = getattr(model.channels[channel], "field", None)
    if field is not None:
        where = field.centre_px if field_xy is None else field_xy
        p = field.apply(p, base.pupil, torch.as_tensor(where, dtype=dt, device=dev).reshape(1, 2))
    if channel > 0:
        xyz = xyz + torch.stack([torch.zeros((), dtype=dt, device=dev)] * 2 + [p[prefix(channel) + "dz"].to(dt)])
    step = None
    if include_bead and base.bead_radius_nm > 0:
        dz = torch.diff(xyz[0, :, 2])
        if len(dz) == 0 or not torch.allclose(dz, dz[0].expand_as(dz), rtol=1e-4, atol=1e-3):
            raise ValueError("include_bead needs one stack with equal z steps")
        step = float(dz[0])
    depth = None
    if depth_nm is not None:
        depth = torch.as_tensor(depth_nm, dtype=dt, device=dev).reshape(-1)
        # one depth for every position, or one per position (in situ: the heights through a fixed focus)
        depth = depth.reshape(1) if depth.numel() == 1 else depth.reshape(1, -1)
    with torch.no_grad():
        # on the CPU, for NumPy, wherever it was computed.  The positions in chunks: the field of one
        # takes about 1.5 MB, and 2500 at once took 3.6 GB, enough to lose a test worker to the memory
        # limit.  Each is drawn on its own except a bead's stack, blurred along z, which stays whole.
        share = model.share(shared, channel)
        n = xyz.shape[1]
        if step is not None or n <= SAMPLE_CHUNK:
            return (share * psf(p, xyz, depth, z_step_nm=step)[0]).cpu()
        parts = []
        for i in range(0, n, SAMPLE_CHUNK):
            d = depth if depth is None or depth.numel() == 1 else depth[:, i:i + SAMPLE_CHUNK]
            parts.append((share * psf(p, xyz[:, i:i + SAMPLE_CHUNK], d)[0]).cpu())
        return torch.cat(parts)


def sample_heights(model: ForwardModel, shared: dict, heights_nm, roi_px=None, upsample: int | None = None,
                   focus_nm: float | None = None, field_xy=None) -> torch.Tensor:
    """An in situ model's PSF for emitters on the region's centre at ``heights_nm`` above the coverslip,
    seen through its focus (``focus_nm``, default the learnt ``geometry.focus``): [N, Y, X] on the CPU, as
    `sample_psf`.  The focus enters as the stage defocus z = −f, the height as the depth in the sample
    (`InSituGeometry`).  ``field_xy`` as `sample_psf`'s."""
    h = torch.as_tensor(heights_nm, dtype=torch.float64).reshape(-1)
    f = float(shared["geometry.focus"] if focus_nm is None else focus_nm)
    xyz = torch.zeros(len(h), 3, dtype=torch.float64)
    xyz[:, 2] = -f
    return sample_psf(model, shared, xyz, roi_px, h, upsample=upsample, field_xy=field_xy)


@dataclass
class LearnedPSF:
    """A loaded model file: the model, its shared parameters and the record of how they were learned."""
    model: ForwardModel
    shared: dict[str, torch.Tensor]                 # physical values
    crlb: dict[str, torch.Tensor]                   # of the fitted ones
    config: dict
    fit: dict = field(default_factory=dict)
    beads: list[dict] = field(default_factory=list)
    thresholds: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    emitters: dict[str, np.ndarray] = field(default_factory=dict)
    geometry: dict | None = None                    # a split chip, as SMAPpy's dual calibration records it
    options: dict = field(default_factory=dict)     # the choices it was learnt with (`BeadSettings`)
    halves: object = None                           # diagnostics.HalfSplits, if the file has them

    def psf(self, xyz_nm, roi_px=None, depth_nm=None, include_bead=False, upsample=None,
            channel: int = 0, field_xy=None) -> torch.Tensor:
        """`sample_psf` on this model."""
        return sample_psf(self.model, self.shared, xyz_nm, roi_px, depth_nm, include_bead, upsample, channel,
                          field_xy)

    @property
    def n_channels(self) -> int:
        return self.model.n_channels

    def shares(self) -> list[float]:
        """Each channel's photon share, the main channel's first; they sum to 1."""
        return [float(self.model.share(self.shared, c)) for c in range(self.n_channels)]

    def transform(self, channel: int = 1) -> np.ndarray:
        """Channel ``channel``'s 3×3 projective map to the main channel's chip pixels (H₂₂ = 1), as SMAPpy's
        `DualColorCalibration.transformation`; the identity for the main channel."""
        if channel == 0:
            return np.eye(3)
        return unpack_transform(torch.as_tensor(_np(self.shared[prefix(channel) + "transform"]))).numpy()

    def dz_nm(self, channel: int = 1) -> float:
        """Channel ``channel``'s defocus offset: the emitter is that much higher above its focal plane."""
        return 0.0 if channel == 0 else float(_np(self.shared[prefix(channel) + "dz"]))

    def zernikes(self, which: str = "phase", channel: int = 0) -> list[tuple[int, float, float]]:
        """(Noll index, coefficient, CRLB) of every ``which`` ("phase", rad, or "magnitude") mode, the held
        ones (`ZernikePupil`) among them with a CRLB of 0, in Noll order."""
        config = self.config["channels"][channel] if "channels" in self.config else self.config
        modes = config["pupil"].get(f"{which}_modes", [])
        name = prefix(channel) + f"pupil.{which}"
        c = _np(self.shared[name])
        s = _np(self.crlb[name]) if name in self.crlb else np.full(len(modes), np.nan)
        out = [(int(j), float(v), float(e)) for j, v, e in zip(modes, c, s, strict=True)]
        out += [(int(j), float(v), 0.0) for j, v in (config["pupil"].get(f"held_{which}") or {}).items()]
        return sorted(out)


def _json(obj) -> str:
    def default(o):
        if isinstance(o, torch.Tensor):
            return o.detach().cpu().double().numpy().tolist()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
        if dataclasses.is_dataclass(o):
            return dataclasses.asdict(o)
        raise TypeError(f"cannot write {type(o).__name__} to the model file")
    return json.dumps(obj, default=default)


def _atlas(atlas) -> dict | None:
    if atlas is None:
        return None
    return dict(mean_deviance=atlas.mean_deviance, checks=atlas.checks,
                findings=[dataclasses.asdict(f) for f in atlas.findings],
                groups={k: dataclasses.asdict(g) for k, g in atlas.groups.items()})


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().double().numpy()        # copy, then cast: MPS has no float64


#: The group of a SMAPpy calibration file its model is written into (`save_model`'s ``group``).
EMBEDDED = "uipsf"


def save_model(cal, path, group: str | None = None) -> None:
    """Write the `Calibration` ``cal`` to ``path`` (module docstring for the layout): the whole file, or
    with ``group`` a group of that name in an existing HDF5 file, replaced if there, the rest of the file
    kept.  SMAPpy writes its spline calibration's model so (`EMBEDDED`), one file that cannot lose it."""
    if group is None:
        with h5py.File(path, "w") as f:
            _write(f, cal)
        return
    with h5py.File(path, "a") as f:
        if group in f:
            del f[group]
        _write(f.create_group(group), cal)


def _write(f, cal) -> None:
    """The layout into ``f``, a file or a group."""
    from .. import __version__
    res = cal.result
    params = res.params
    version = VERSION
    f.attrs.update(format=FORMAT, version=version, conventions=CONVENTIONS,
                   uipsf=__version__)
    m = f.create_group("model")
    m.attrs["config"] = _json(describe(cal.model))
    if getattr(cal, "geometry", None) is not None:
        m.attrs["geometry"] = _json(cal.geometry)
    if getattr(cal, "options", None) is not None:
        m.attrs["options"] = _json(cal.options)
    pg, cg = m.create_group("params"), m.create_group("crlb")
    for n, v in cal.shared().items():
        pg[n] = _np(v)
        if n in res.std:
            cg[n] = _np(res.std[n])
    halves = getattr(cal, "halves", None)
    if halves is not None:
        # optional: a file without it is read as before, so the format's version stays
        hg = m.create_group("halves")
        hg.attrs.update(splits=_json(halves.splits), seed=int(halves.seed))
        for n, v in halves.std.items():
            hg[n] = np.asarray(v, float)
            hg[n + ".values"] = np.asarray(halves.values[n], float)
    fg = f.create_group("fit")
    fg.attrs.update(objective=float(res.objective), stop_reason=res.stop_reason, converged=bool(res.converged),
                    iterations=res.iterations, condition=float(res.condition), remaining=float(res.remaining),
                    history=_json(res.history),
                    covariance_layout=_json([[n, a, b] for n, a, b in params.layout("shared")]))
    fg["covariance_shared"] = _np(res.covariance_shared)
    eg = fg.create_group("emitters")
    for n, v in params.physical().items():
        if params.specs[n].scope == "emitter":
            eg[n] = _np(v)
            if n in res.std:
                eg[n + ".crlb"] = _np(res.std[n])
    bg = f.create_group("beads")
    bg.attrs.update(table=_json(cal.beads.as_dicts()), thresholds=_json(cal.beads.thresholds),
                    settings=_json(cal.settings), used=_json(cal.beads.used), heldout=_json(cal.heldout))
    dg = f.create_group("diagnostics")
    dg.attrs["atlas"] = _json(_atlas(cal.atlas))
    rep = cal.heldout_report
    dg.attrs["heldout"] = _json(None if rep is None else dict(dataclasses.asdict(rep), summary=rep.summary()))


def _field_dependent(model) -> bool:
    return any(getattr(ch, "field", None) is not None for ch in model.channels)


def _layered(cal) -> bool:
    """Whether the model needs version 3 to be read right (module docstring)."""
    g = cal.model.geometry
    return (getattr(g, "fit_tilt", False) or getattr(g, "tilt_rad", None) is not None
            or "geometry.tilt" in cal.shared()
            or any(getattr(ch.psf.grid.optics, k) != v for ch in cal.model.channels for k, v in _COVERSLIP.items()))


def _read(attr):
    return json.loads(attr if isinstance(attr, str) else attr.decode())


def model_group(f):
    """Where a model is in the open HDF5 file ``f``: the file itself (a model file), the `EMBEDDED` group
    (a SMAPpy calibration that carries its model), or None."""
    if f.attrs.get("format") == FORMAT:
        return f if f.attrs.get("modality") is None else None    # a scanned beam's: `scanned_model`
    inner = f.get(EMBEDDED)
    if isinstance(inner, h5py.Group) and inner.attrs.get("format") == FORMAT:
        return inner
    return None


def has_model(path) -> bool:
    """Whether the HDF5 file at ``path`` is a model file or carries a model; False for anything else."""
    try:
        with h5py.File(path, "r") as f:
            return model_group(f) is not None
    except (OSError, ValueError):
        return False


def load_model(path, device=None, dtype=torch.float32, group: str | None = None) -> LearnedPSF:
    """The model at ``path``, ready for `LearnedPSF.psf`: a model file, or a SMAPpy calibration carrying one
    (`EMBEDDED`); with ``group``, the model in that group of the file -- SMAPpy keeps the model a calibration
    started from beside its own (`smappy.calibrate.saved_run`)."""
    with h5py.File(path, "r") as root:
        if group is not None:
            inner = root.get(group)
            f = inner if isinstance(inner, h5py.Group) and inner.attrs.get("format") == FORMAT else None
        else:
            f = model_group(root)
        if f is None and root.attrs.get("modality") is not None:
            raise ValueError(f"{path} is a {root.attrs['modality']}'s model file, not a PSF's: "
                             "uipsf.export.scanned_model.load_scanned_model reads it")
        if f is None:
            raise ValueError(f"{path} is not a uipsf model file and carries no model"
                             + (f" in {group}" if group is not None else ""))
        if int(f.attrs["version"]) > VERSION:
            raise ValueError(f"{path} is model-file version {int(f.attrs['version'])}; this uipsf reads up to "
                             f"{VERSION}")
        config = _read(f["model"].attrs["config"])
        geometry = _read(f["model"].attrs["geometry"]) if "geometry" in f["model"].attrs else None
        options = _read(f["model"].attrs["options"]) if "options" in f["model"].attrs else {}
        model = build(config, device=device, dtype=dtype)       # the fastest device unless given
        dev = model.psf.grid.rho.device
        shared = {n: torch.as_tensor(np.asarray(d), dtype=dtype, device=dev) for n, d in f["model/params"].items()}
        crlb = {n: torch.as_tensor(np.asarray(d), dtype=torch.float64) for n, d in f["model/crlb"].items()}
        halves = None
        if "halves" in f["model"]:
            from ..diagnostics.halves import HalfSplits
            hg = f["model/halves"]
            names = [n for n in hg if not n.endswith(".values")]
            halves = HalfSplits([tuple(pair) for pair in _read(hg.attrs["splits"])],
                                {n: np.asarray(hg[n + ".values"]) for n in names},
                                {n: np.asarray(hg[n]) for n in names}, int(hg.attrs["seed"]))
        fa = f["fit"].attrs
        fit = dict(objective=float(fa["objective"]), stop_reason=str(fa["stop_reason"]),
                   converged=bool(fa["converged"]), iterations=int(fa["iterations"]),
                   condition=float(fa["condition"]), remaining=float(fa["remaining"]),
                   history=_read(fa["history"]), covariance_layout=_read(fa["covariance_layout"]),
                   covariance_shared=np.asarray(f["fit/covariance_shared"]))
        emitters = {n: np.asarray(d) for n, d in f["fit/emitters"].items()}
        ba = f["beads"].attrs
        beads, thresholds = _read(ba["table"]), _read(ba["thresholds"])
        diagnostics = dict(atlas=_read(f["diagnostics"].attrs["atlas"]),
                           heldout=_read(f["diagnostics"].attrs["heldout"]),
                           rejection=_read(ba["settings"]), heldout_beads=_read(ba["heldout"]))
    return LearnedPSF(model, shared, crlb, config, fit, beads, thresholds,
                      diagnostics, emitters, geometry, options, halves)
