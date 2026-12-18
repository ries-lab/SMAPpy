"""4Pi bead stacks into a learned 4Pi calibration: read, find the beads, cut each channel, learn, save.

The Ries-lab 4Pi's bead scans (`io.quadrants`) hold each channel's quadrant as a (z, mirror step, y, x)
stack.  This module turns a set of them into what uiPSF's 4Pi learning takes (`uipsf.workflows.fourpi`,
docs/4pi.md, D7) and the result into SMAPpy's `FourPiCalibration`.  No Qt: the PSF calibration window
calls it as a script does.

* **Photons** are (ADU − offset) · conversion, the camera's own numbers.
* **The beads** are found on the light of all channels, slices and mirror steps summed: the
  interference cancels across channels a quarter turn apart, so the sum is a plain bead.  The finder is
  the bead calibration's (`core.detect_beads`).
* **Each channel's ROI** is centred on the bead's centroid in that channel's own summed image, to the
  pixel: the quadrants are registered to about a pixel by the microscope, and the learning refines the
  maps between them (``ch<c>.transform``).
* **z** is the height in the sample, the stage's position from the middle slice (`scan_z_nm`): a 4Pi's
  objectives stand still and its stage moves the sample, up as its z grows, so a bead is above the
  common focus by as much as the stage was raised.  Until 2026-12-17 it was minus the stage, the rule of a
  stand whose objective moves, and every 4Pi fit came out upside down (docs/4pi.md §38).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from ..plugins import param
from ..channels import FourPiChannelsSettings
from ..fourpi import HEIGHT
from .pupil import PSFModelSettings


@dataclass
class FourPiBeads:
    """The beads of a set of 4Pi stacks: photons (bead, channel, slice, mirror step, y, x), each channel's
    ROI centre on its quadrant (bead, channel, (x, y)), the slices' z (nm), and where each came from."""
    data: np.ndarray
    roi_xy: np.ndarray
    z_nm: np.ndarray
    records: list = field(default_factory=list)

    def batch(self, read_noise_var: float = 1.0):
        """The uiPSF batch: observations z-major (slice, then mirror step), each slice's z repeated."""
        import torch
        import uipsf
        E, C, J, M, Y, X = self.data.shape
        return uipsf.Batch(data=torch.as_tensor(self.data.reshape(E, C, J * M, Y, X), dtype=torch.float32),
                           z_nm=torch.as_tensor(np.repeat(self.z_nm, M), dtype=torch.float32),
                           s=float(read_noise_var), roi_xy=torch.as_tensor(self.roi_xy, dtype=torch.float32))


def stage_z(path, n_slices: int, step_nm: Optional[float]) -> np.ndarray:
    """z of each slice, the stage from the middle slice: ``step_nm`` per slice, or the median step of
    the scan's ``Z Positions.txt`` (µm) beside it.  The median, not the positions: the example scans
    repeat their first reading (54.3205 µm twice, then steps of 50 ± 1 nm), the stage read before it
    moved, and taken as they are the first two slices would be one."""
    from ..io.quadrants import read_z_positions
    if step_nm is None:
        positions = read_z_positions(Path(path).parent)
        if positions is None or len(positions) != n_slices:
            raise ValueError(f"{Path(path).name}: no Z Positions.txt with {n_slices} positions; give the z step")
        step_nm = float(np.median(np.diff(positions))) * 1000
    return (np.arange(n_slices) - (n_slices - 1) // 2) * float(step_nm)


def find_beads(paths: Sequence, conversion: float, offset: float, roi_size: int = 21, step_nm=None,
               settings=None, max_beads: Optional[int] = None) -> FourPiBeads:
    """Every isolated bead in the 4Pi stacks ``paths`` (module docstring), cut to ``roi_size`` pixels in
    every channel.  ``settings`` the bead finder's (`core.CalibrationSettings`), its box set to
    ``roi_size``."""
    from dataclasses import replace

    from ..io.quadrants import read_quadrant_mat
    from .core import CalibrationSettings, detect_beads
    settings = replace(settings or CalibrationSettings(), roi_size=int(roi_size))
    half = roi_size // 2
    data, roi_xy, records, z_ref = [], [], [], None
    for k, path in enumerate(paths):
        stack = (read_quadrant_mat(path).astype(np.float32) - float(offset)) * float(conversion)
        C, J, M, H, W = stack.shape
        z = stage_z(path, J, step_nm)
        if z_ref is None:
            z_ref = z
        elif len(z) != len(z_ref) or np.max(np.abs(z - z_ref)) > 5:
            raise ValueError(f"{Path(path).name}: its slices are not the other stacks' ({len(z)} slices)")
        summed = stack.sum(0).reshape(J * M, H, W)
        found, _ = detect_beads(summed, settings)
        per_channel = stack.sum((1, 2))                                        # (C, H, W)
        for y0, x0 in found:
            centres = [_centroid(per_channel[c], y0, x0, half) for c in range(C)]
            if any(not (half <= cy < H - half and half <= cx < W - half) for cy, cx in centres):
                continue
            data.append(np.stack([stack[c, :, :, cy - half:cy + half + 1, cx - half:cx + half + 1]
                                  for c, (cy, cx) in enumerate(centres)]))
            roi_xy.append([(cx, cy) for cy, cx in centres])
            records.append({"stack": k, "path": str(path), "x_px": int(x0), "y_px": int(y0)})
            if max_beads is not None and len(data) >= max_beads:
                break
        if max_beads is not None and len(data) >= max_beads:
            break
    if not data:
        raise ValueError("no isolated beads were found in the 4Pi stacks")
    return FourPiBeads(np.stack(data), np.asarray(roi_xy, float), z_ref, records)


def _centroid(image, y0, x0, half):
    """The pixel nearest the background-free centroid of ``image`` in the box around (y0, x0)."""
    box = image[max(y0 - half, 0):y0 + half + 1, max(x0 - half, 0):x0 + half + 1].astype(float)
    w = np.clip(box - np.median(box), 0, None)
    if w.sum() <= 0:
        return y0, x0
    yy, xx = np.mgrid[:box.shape[0], :box.shape[1]]
    return (int(round((w * yy).sum() / w.sum())) + max(y0 - half, 0),
            int(round((w * xx).sum() / w.sum())) + max(x0 - half, 0))


def learn(beads: FourPiBeads, NA: float, wavelength_nm: float, n_imm: float, pixel_size_nm,
          steps_rad=(2.0, 0.0, -2.0), spec=None, read_noise_var: float = 1.0, bead_radius_nm: float = 0.0,
          photons_per_observation: bool = True, device=None, progress=None, cancel=None,
          kind: str = "vector", plates: str = "aligned", warm: Optional[dict] = None, magnitude_modes=None,
          same_magnitude: bool = True, n_med: Optional[float] = None, maps=None, start_maps=None,
          run_on: str = "here"):
    """uiPSF's 4Pi model learnt from ``beads`` (`uipsf.workflows.fourpi.learn_fourpi`): a `FourPiFit`.
    ``steps_rad`` the deformable mirrors' steps as set; which way round they act is found from the data.
    ``spec`` the PSF model's choices (`PSFModelSettings`, default the 4Pi form's: `FourPiBeadSettings.psf`,
    the minimal model), both pupils built by uipsf's builder (`uipsf.model.build`) on one grid -- a minimal
    pupil's reaching beyond the NA as one objective's does.  ``n_med`` the buffer's index, the window's *sample
    index*; None takes the sample as index-matched (n_med = n_imm), so a minimal pupil has no supercritical ring
    -- an assumption: a 4Pi buffer can be as low as water's, and is measured only when matched (the user,
    2026-11-02; docs/4pi.md §23).  Below the NA a minimal pupil has its ring, with one h for both objectives
    under ``same_magnitude``; the spec's ``learn_n_med`` learns n_med from there, one for both objectives
    (docs/4pi.md §24).
    A free photon count per observation by default: on the example beads it took the mean deviance from
    1.16 to 1.06, the largest term found (docs/4pi.md §8).  ``kind`` "vector" (the default) follows each
    arm's field through the polarisation optics (``plates``, `uipsf.model.fourpi`; docs/4pi.md §17): it
    fitted uiPSF's beads and movie better than "scalar", at no more time.  Its pupils' magnitude is
    rotationally symmetric, the objectives' apodisation alone: free in every mode it found three optima on
    uiPSF v1's beads by where the learning started (907 711 to 922 288), symmetric one, 914 132, from every
    start, with the phase and z scatter as small (docs/4pi.md §20); the minimal pupil's cos θ^γ is the same
    shape in one number (§23).  A scalar model with symmetric Zernikes keeps every mode: it needs them,
    1 060 569 against 1 107 108.  ``warm``: shared values to start from, another model's of the same beads
    (`learn_fourpi`'s ``values``).  ``magnitude_modes`` a Zernike magnitude's modes (Noll), the spec's if
    None; ``same_magnitude`` one magnitude for both objectives (`FourPiModel`): one γ for minimal pupils.
    The blur is the spec's: one σ for x and y by default (*round*), an x and a y σ apart being astigmatism,
    which the pupils should hold, over the pixel's own blur.  ``maps``: each channel's map onto channel 0
    (`channels.ChannelLayout.maps`), held as given instead of learnt -- for beads that all sit in one place,
    which fix where the channels are there and nothing of their turn or scale (one-bead scans, docs/4pi.md
    §26); None learns them, started from ``start_maps`` where given, else from the beads' centroids.
    ``start_maps`` is the scan's own registration (`channels.register_channels`), measured on every bead the
    scans show: the beads learnt from may be fewer and sit in one part of the field, where their centroids
    fix a shift, or an affine map that holds only near them.  From two beads at 16 and 66 px in x, both in
    the left 40 % of a 168 px channel, the learnt maps of interference001's channels 2 and 3 ran 4-11 px off at its
    right, against a registration of its four beads (docs/4pi.md §35): uiPSF refines the maps where the
    beads tell it something and leaves them near their start elsewhere, so the start is what holds there.
    ``run_on`` as `pupil.RunSettings.run_on`."""
    from .remote import Learner
    spec = spec if spec is not None else FourPiBeadSettings().psf
    batch = beads.batch(read_noise_var)
    C, M = beads.data.shape[1], beads.data.shape[3]
    recipe = {"NA": NA, "wavelength_nm": wavelength_nm, "n_imm": n_imm, "n_med": n_med,
              "pixel_size_nm": pixel_size_nm, "roi_shape": tuple(batch.data.shape[-2:]), "n_channels": C,
              "n_phases": M, "steps_rad": list(steps_rad), "spec": spec, "bead_radius_nm": bead_radius_nm,
              "photons_per_observation": photons_per_observation, "kind": kind, "plates": plates,
              "magnitude_modes": magnitude_modes, "same_magnitude": same_magnitude,
              "maps": None if maps is None else [np.asarray(m, float).tolist() for m in maps]}
    model = build_model(recipe, device=device)
    start = None
    if maps is not None or start_maps is not None:
        from uipsf.model.fourpi_start import rough_start
        start = rough_start(batch, model)
        # held: the model's own, the maps given, not the centroids'; learnt: started from the registration's
        start["transforms"] = None if maps is not None else [np.asarray(m, float) for m in start_maps[1:]]
    with Learner(run_on) as learn:
        fit = learn("learn_fourpi", model, batch, progress=progress, cancel=cancel, values=warm, start=start)
    if fit is not None:                              # what `save` keeps, to start from it again (in situ)
        fit.recipe, fit.learnt_on = recipe, learn.record
    return fit


def build_model(recipe: dict, device=None, roi_shape=None):
    """The `FourPiModel` ``recipe`` describes (`learn`'s arguments, as `save` keeps them with the model):
    the optics, the PSF model's spec, the channels and steps, the bead and the form, and the maps where they
    were held.  ``roi_shape`` replaces the recipe's boxes."""
    from dataclasses import asdict, replace

    import uipsf
    from uipsf.model import PerObservation, make_pupil, pupil_grid
    from uipsf.model.fourpi import FourPiModel
    r = dict(recipe)
    spec = r["spec"]
    if isinstance(spec, dict):
        spec = PSFModelSettings(**{k: v for k, v in spec.items() if k in PSFModelSettings.__dataclass_fields__})
    if r["kind"] == "scalar" and r.get("magnitude_modes") is None and spec.magnitude == "symmetric":
        spec = replace(spec, magnitude="free")       # the scalar model needs every mode (`learn`)
    px = r["pixel_size_nm"]
    px = (px, px) if np.isscalar(px) else tuple(px)
    n_imm, n_med = r["n_imm"], r.get("n_med")
    optics = uipsf.Optics(NA=r["NA"], wavelength_nm=r["wavelength_nm"], n_imm=n_imm,
                          n_med=n_imm if n_med is None else n_med, pixel_size_nm=px)
    grid = pupil_grid(optics, spec, size=64, device=device)
    modes, maps = r.get("magnitude_modes"), r.get("maps")
    pupils = [make_pupil(optics, spec, grid=grid, magnitude_override=modes) for _ in range(2)]
    model = FourPiModel(grid, tuple(roi_shape or r["roi_shape"]), n_channels=r["n_channels"], n_phases=r["n_phases"],
                        n_max=spec.order, steps_rad=r["steps_rad"], bead_radius_nm=r["bead_radius_nm"],
                        pupils=pupils, sigma_nm=(spec.blur_nm, spec.blur_nm), fit_sigma=spec.blur != "fixed",
                        intensity=PerObservation() if r["photons_per_observation"] else None, kind=r["kind"],
                        plates=r["plates"], round_sigma=spec.blur == "round", same_magnitude=r["same_magnitude"],
                        pixel_blur=spec.pixel_blur, learn_n_med=bool(getattr(spec, "learn_n_med", False)),
                        transforms=None if maps is None else [np.asarray(m, float) for m in maps[1:]],
                        fit_transform=maps is None)
    model.recipe = dict(r, spec=asdict(spec))
    return model


def recipe_record(recipe: dict) -> dict:
    """``recipe`` as a file keeps it: the spec a plain dict."""
    from dataclasses import asdict, is_dataclass
    spec = recipe["spec"]
    return dict(recipe, spec=asdict(spec) if is_dataclass(spec) else dict(spec),
                roi_shape=list(recipe["roi_shape"]))


def shared_record(shared: dict) -> dict:
    """A model's learnt shared values as plain lists, by name, to keep in a file."""
    return {k: np.asarray(v.detach().cpu() if hasattr(v, "detach") else v, float).tolist() for k, v in shared.items()}


def model_from_calibration(cal, device=None, roi_shape=None):
    """(`FourPiModel`, shared values) of a 4Pi calibration a pupil model was saved to with its recipe and
    values (`save`), to start from again -- in situ (`calibrate/fourpi_insitu.py`).  None for one without
    them: a bead average, uiPSF v1's, or one saved before they were kept."""
    import torch
    record = (cal.parameters or {}).get("model")
    values = (cal.parameters or {}).get("shared")
    if not record or not values:
        return None
    model = build_model(record, device=device, roi_shape=roi_shape)
    return model, {k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in values.items()}


def save(fit, path, z_range_nm: float = 600.0, dz_nm: float = 25.0, roi_px: Optional[int] = None,
         overwrite: bool = False, layout=None):
    """The learnt model as a `FourPiCalibration` file (`fourpi.save_fourpi_calibration`); the calibration.
    ``layout`` (a `channels.ChannelLayout`) is the geometry its maps are between, kept with it."""
    from uipsf.workflows.fourpi import calibration

    from ..fourpi import save_fourpi_calibration
    extra = {}
    recipe = getattr(fit, "recipe", None)
    if recipe is not None:
        # what `model_from_calibration` rebuilds the model from, to start from it again (in situ)
        extra = {"parameters": {HEIGHT: True, "model": recipe_record(recipe), "shared": shared_record(fit.shared())}}
        if getattr(fit, "learnt_on", None):
            extra["parameters"]["learnt_on"] = dict(fit.learnt_on)
    cal = calibration(fit, z_range_nm=z_range_nm, dz_nm=dz_nm, roi_px=roi_px, **extra)
    if layout is not None:
        cal.layout = layout.to_dict()
    save_fourpi_calibration(path, cal, overwrite=overwrite)
    return cal


# ---------------------------------------------------------------- any scan, through the channel layer
#
# The PSF calibration window's *4Pi beads*.  A scan comes in as the fitter reads its data: through the
# channel layer (`channels`), whatever wrote it -- quadrant .mat scans with their mirror steps, or a
# DCIMG z stack of one phase per slice, the four images on one chip.  The beads are found on channel 0's
# image summed over the scan, the channels registered from the same scans (`channels.register_channels`)
# so that every channel's ROI is cut where the bead is, and those ROIs are what uiPSF learns from; it
# refines the maps itself.


SCAN_REGISTRATIONS = (("scans", "from the scans"), ("beads", "from beads"),
                      ("file", "from a registration file"))


@dataclass
class ScanRegistrationSettings:
    """Where the maps between the channels come from, by which each bead's box is cut in every channel:
    the scans' own beads, or -- for scans of one bead, or of a few in one place, which fix a shift and
    nothing else -- other beads in the same layout (a field of many), or a saved registration.  Spline
    4Pi's *registration* part without *the model's*, which is what is being made here."""
    source: str = param("scans", label="from", choices=SCAN_REGISTRATIONS,
                        help="the scans' own beads, other bead images in the same layout, or a saved "
                             "registration")
    beads: str = param("", label="beads", kind="open_file",
                       help="bead images in this layout (a field of many beads), or a folder of them; "
                            "measured once, kept beside them")
    path: str = param("", label="registration file", kind="open_file",
                      file_filter="Channel registrations (*.json)",
                      help="a channel registration (.json), as beads leave beside them")

    def title(self) -> str:
        return "registration: " + dict(SCAN_REGISTRATIONS).get(self.source, self.source)

    def shown(self) -> dict:
        return {"beads": self.source == "beads", "path": self.source == "file"}


def given_maps(part: ScanRegistrationSettings, layout):
    """The maps ``part`` gives for ``layout``, or None for the scans' own (`scan_beads`)."""
    if part.source == "scans":
        return None
    if part.source == "beads":
        from ..plugins.fit_4pi import registration_from_beads
        return registration_from_beads(part.beads, layout)
    if part.source == "file":
        from ..channels import load_registration
        if not part.path:
            raise ValueError("registration from a file: choose a channel registration (.json)")
        saved = load_registration(part.path)
        if saved.size != layout.size or saved.n_channels != layout.n_channels:
            raise ValueError(f"the registration was measured on {saved.n_channels} channels of {saved.size}, "
                             f"the scans' layout has {layout.n_channels} of {layout.size}")
        return saved.maps
    raise ValueError(f"registration from {part.source!r}: scans, beads or file")


@dataclass
class FourPiBeadSettings:
    """The *4Pi beads* section of the PSF calibration window: the PSF model a section of its own
    (`PSFModelSettings`), as in every other workflow, and 4Pi's own fields."""
    # where the channels are: Spline 4Pi's own *channels* part, so a scan and the fit read the chip alike
    channels: FourPiChannelsSettings = param(default_factory=FourPiChannelsSettings, label="channels")
    registration: ScanRegistrationSettings = param(default_factory=ScanRegistrationSettings,
                                                   label="registration", collapsed=True)
    # the window's drawn region (`drawn_region`), set by `psf_run.inputs`: on the scan's frame, copied onto
    # every channel through the maps
    region: Optional[object] = param(None, label="region", hidden=True,
                                     help="shapes in the scans' frame pixels: only beads found inside are used")
    z_step_nm: float = param(0.0, label="z step", unit="nm", min=0.0, auto_value=0.0,
                             help="the stage's step between slices; auto (0): from the scan's own record")
    mirror_steps: str = param("2, 0, -2", label="mirror steps", unit="rad",
                              help="the scan's phase steps per slice, as set; shown for a scan that has them")
    roi_size: int = param(21, label="box", unit="px", min=9, help="the box each bead is cut to, per channel")
    threshold: float = param(0.05, label="peak threshold", min=0.01, max=1.0,
                             help="a bead's peak, as a fraction of the brightest's (and at least 5 times the "
                                  "noise): lower finds dimmer beads")
    min_distance_px: float = param(0.0, label="isolation", unit="px", min=0.0, beside=True, auto_value=0.0,
                                   help="auto (0): a bead is left out if its neighbours put more than 5 % of its "
                                        "own light into its box; typed: beads closer than this are both left out")
    brightness_range: float = param(2.5, label="outlier factor", min=0.0,
                                    help="beads brighter or dimmer than the median by more than this factor are "
                                         "marked excluded (clusters, dim specks); 0: none")
    bead_diameter_nm: float = param(40.0, label="bead diameter", unit="nm", min=0.0,
                                    help="the beads' size, taken out of the pupil model: its dyes, spread over "
                                         "its height, average the fringe; 0: point-like")
    # the minimal model, as one objective's (the user's, November 2026; docs/4pi.md §23): γ, σ round over the
    # pixel's blur; the sample is taken as index-matched (`learn`), so no supercritical ring and no SAF damping
    psf: PSFModelSettings = param(default_factory=PSFModelSettings, label="PSF model")
    vectorial: bool = param(True, label="vectorial", advanced=True,
                            help="the pupil model follows each arm's dipole fields through the quarter-wave "
                                 "plates and the polarising split: keep it on.  Off: uiPSF v1's scalar "
                                 "model, to compare with v1")
    magnitude_modes: str = param("auto", label="magnitude modes", advanced=True,
                                 help="a Zernike magnitude's modes, Noll indices comma-separated (4, 11); auto: "
                                      "as the PSF model's magnitude says (symmetric: every one with a scalar "
                                      "model); empty or none: a flat magnitude")
    # on by default: one γ for twin objectives (the user's, November 2026)
    same_magnitude: bool = param(True, label="same magnitude", advanced=True,
                                 help="both objectives one magnitude shape (one γ), as twin objectives have; how "
                                      "much light each brings stays free")
    photons_per_observation: bool = param(True, label="photons per frame", advanced=True,
                                          help="a bead's photon count free in every frame, as its light varies")
    model_z_range_nm: float = param(600.0, label="model z range", unit="nm", min=100.0, advanced=True,
                                    help="+- this: the z range the saved model covers")
    model_dz_nm: float = param(20.0, label="model z step", unit="nm", min=5.0, advanced=True,
                               help="the saved model's z step")


def fourpi_shown(settings: FourPiBeadSettings, ring: bool = False, phases: int = 1) -> dict:
    """Which of the 4Pi form's fields it shows (`FormState.shown`, dotted for the PSF part): the typed corners
    only while the channels are typed; the PSF model's as the bead form's (`pupil.model_shown`), the SAF damping
    only with ``ring``, a buffer's index typed below the NA (on *auto* the sample is index-matched, `learn`);
    *learn sample index* always; the *magnitude modes* only for a Zernike magnitude, whose modes they are;
    the *mirror steps* only for scans with more than one of the ``phases`` per slice: `steps_of` reads them for
    no other."""
    from .pupil import model_shown
    shown = {f"channels.{n}": flag for n, flag in settings.channels.shown().items()}
    shown.update({f"registration.{n}": flag for n, flag in settings.registration.shown().items()})
    beads = model_shown("beads", settings.psf.magnitude, ring=ring)
    for name in ("psf.saf_damping", "psf.learn_na", "psf.learn_n_med"):
        shown[name] = beads[name]
    shown["magnitude_modes"] = settings.psf.magnitude in ("free", "symmetric")
    shown["mirror_steps"] = phases > 1
    return shown


def _chip_layout(camera):
    """The channels' rectangles on the chip from the entry of the microscope ``camera`` names, in the setup
    of the scan's day, as Spline 4Pi reads a movie's (`fit_4pi.microscope_layout`); None without one."""
    from ..microscope_db import database, speaks_for_chip
    summary = getattr(camera, "microscope", None) or {}
    entry = database().get(summary["name"]) if summary.get("name") and speaks_for_chip(summary) else None
    if entry is None:
        return None
    return entry.as_of_version(summary.get("version")).channel_layout(str(summary.get("camera") or ""))


def layout_warning(settings: FourPiBeadSettings, source, camera=None):
    """`channels.layout_difference` for a scan: the entry's channels taken where the run recorded others."""
    from ..channels import layout_difference
    return layout_difference(settings.channels, getattr(source, "recorded_layout", None),
                             camera.roi_offset if camera is not None else (0, 0), _chip_layout(camera),
                             source.shape)


def scan_layout(settings: FourPiBeadSettings, source, camera=None):
    """The layout of a scan's frames (`channels.fourpi_layout`, as Spline 4Pi reads a movie's): the source's
    own, the microscope's for ``camera``, typed or 4Pi-SMS, the last three on the chip and put on the camera's
    ROI."""
    from ..channels import fourpi_layout
    part = settings.channels
    roi = camera.roi_offset if camera is not None else (0, 0)
    own = getattr(source, "layout", None)
    entry = _chip_layout(camera) if part.choice(own) == "microscope" else None
    return fourpi_layout(part, own, roi, entry, getattr(source, "recorded_layout", None),
                         source.shape)


def scan_step_nm(path, given: float = 0.0) -> float:
    """The stage's step between slices: ``given``, or the scan's own record -- the step its metadata says was
    set (``z-step_um``), the median step of a ``Z Positions.txt`` beside it (`stage_z`), or the ``Step Size
    (um)`` of the ``.txt`` a 4Pi-SMS DCIMG scan's folder holds.  The set step goes first: the 4Pi software
    writes ``Z Positions.txt`` too, as its stage's scattered read-back."""
    if given:
        return float(given)
    from ..io.tiff import open_stack
    try:
        step = float(open_stack(path).summary.get("z-step_um") or 0)
    except (OSError, ValueError, TypeError):
        step = 0.0                                   # not a file that opens: what lies beside it may say
    if step:
        return abs(step) * 1000
    from ..io.quadrants import read_z_positions
    folder = Path(path).parent
    positions = read_z_positions(folder)
    if positions is not None and len(positions) > 1:
        return abs(float(np.median(np.diff(positions)))) * 1000
    import re
    for text in sorted(folder.glob("*.txt")) + sorted(folder.parent.glob("*.txt")):
        found = re.search(r"Step Size \(um\):\s*([0-9.]+)", text.read_text(encoding="utf-8", errors="replace"))
        if found:
            return float(found.group(1)) * 1000
    raise ValueError(f"{Path(path).name}: no record of the z step beside it; give the z step")


def scan_direction(path) -> int:
    """1 for a scan that raised the sample from slice to slice, -1 for one that lowered it: by the stage's
    z of its planes, else the ``Z Positions.txt`` beside it; upwards where neither is recorded."""
    from ..io.quadrants import is_quadrant_mat, read_z_positions
    from ..io.tiff import open_stack
    planes = [] if is_quadrant_mat(path) else getattr(open_stack(path), "planes", [])
    z = [md["ZPositionUm"] for md in planes if "ZPositionUm" in md]
    if len(z) < 2:
        z = read_z_positions(Path(path).parent)
    return -1 if z is not None and len(z) > 1 and np.median(np.diff(z)) < 0 else 1


def scan_z_nm(path, n_slices: int, step_nm: float = 0.0) -> np.ndarray:
    """z of each slice of a scan: the sample's height from the middle slice, nm (module docstring), by the
    scan's step (`scan_step_nm`) and direction (`scan_direction`)."""
    return scan_direction(path) * (np.arange(n_slices) - (n_slices - 1) // 2) * scan_step_nm(path, step_nm)


def phases_per_slice(path) -> int:
    """How many mirror steps a scan has at every slice: a quadrant file's own (`read_quadrant_mat`), read
    from its shape; one for every other scan, as `read_scan` takes them."""
    from ..io.quadrants import is_quadrant_mat
    if not is_quadrant_mat(path):
        return 1
    import h5py
    with h5py.File(path, "r") as f:
        shape = f[next(k for k in f if k.lower().startswith("qd"))].shape
    return int(shape[1]) if len(shape) == 4 else 1


def scan_facts(paths) -> dict:
    """What the form says of the scans ``paths`` before any is read: ``step``, the z step on *auto* as words
    (`scan_step_nm` of the first scan, as `scan_beads` takes it), and ``phases``, the most mirror steps per
    slice.  Never raises: a scan that cannot be read says so when it is run."""
    from .input import discover_acquisitions
    if not paths:
        return {"step": None, "phases": 1}
    try:
        scans = sorted({Path(s) for p in paths for s in (discover_acquisitions([p]) or [p])}, key=str)
        phases = max(phases_per_slice(s) for s in scans)
    except (OSError, ValueError, StopIteration):
        return {"step": "no record: type it", "phases": 1}
    try:
        step = f"{scan_step_nm(scans[0]):.4g} nm (from the scan)"
    except (OSError, ValueError):
        step = "no record: type it"
    return {"step": step, "phases": phases}


def read_scan(path, settings: FourPiBeadSettings, camera):
    """One scan in photons as (channel, slice, mirror step, y, x), and its layout.  Quadrant files keep
    their mirror steps; any other scan is one phase per slice, its frames the slices."""
    from ..camera import to_photons
    from ..channels import ChannelSource
    from ..io.quadrants import is_quadrant_mat, read_quadrant_mat
    from ..io.tiff import open_stack
    if is_quadrant_mat(path) and settings.channels.layout in ("auto", "file"):
        from ..channels import side_by_side
        raw = read_quadrant_mat(path)                                          # (C, J, M, y, x)
        C, J, M, H, W = raw.shape
        layout = side_by_side(C, W, H, name="quadrant files")
        return to_photons(raw, camera), layout
    base = open_stack(path)
    layout = scan_layout(settings, base, camera)
    source = ChannelSource.wrap(base, layout)
    frames = np.concatenate([b for _, b in source.frames(chunk=200)])         # (J, C, h, w)
    return to_photons(frames, camera).transpose(1, 0, 2, 3)[:, :, None], layout


def scan_beads(paths, settings: FourPiBeadSettings, camera, progress=None):
    """Every bead of the scans ``paths`` in every channel (`FourPiBeads`), with the layout and the
    registration the ROIs were cut by.  A series of files (one DCIMG per slice) is read once, through
    any of its files; a folder is each scan found in it (`input.discover_acquisitions`)."""
    from ..channels import register_channels
    from .input import discover_acquisitions
    tell = progress or (lambda text: None)
    scans, seen, skipped = [], set(), []
    # folders as the window's list holds them: each scan in them, one per series, in the order the Stacks
    # page lists them (`input.discover_acquisitions`, sorted by path) -- a bead's "stack" is its file there,
    # and in the order the files were added the rings of bead12_ fell on bead13_
    paths = sorted({Path(found) for path in paths for found in (discover_acquisitions([path]) or [path])},
                   key=str)
    for path in paths:
        from ..io.tiff import open_stack
        key = tuple(str(p) for p in getattr(open_stack(path), "files", [path]))
        if key in seen:
            continue
        seen.add(key)
        tell(f"reading {Path(path).name} ({len(scans) + 1})")
        try:
            stack, layout = read_scan(path, settings, camera)
        except ValueError as error:
            # a file the channels do not fit, beside the scans in their folder: the 2017 tubulin data's Cell03
            # holds a 168 x 168 crop of one channel saved next to its DCIMG series.  Left out, and said so;
            # refused only when no file fits
            if "do not fit" not in str(error):
                raise
            skipped.append(f"{Path(path).name}: {error}")
            tell(f"left out {skipped[-1]}")
            continue
        scans.append((path, stack, layout))
    if not scans:
        raise ValueError("the channels fit none of the scans -- " + "; ".join(skipped))
    layout = scans[0][2]
    if any(s[2].size != layout.size or s[2].n_channels != layout.n_channels for s in scans):
        raise ValueError("the scans' channels differ in size or number")
    projections = [s[1].sum(axis=(1, 2)) for s in scans]                      # (C, h, w) each
    maps = given_maps(settings.registration, layout)
    if maps is None:
        tell("registering the channels")
        registration = register_channels(projections)
    else:
        from ..channels import Registration
        C = layout.n_channels
        registration = Registration([np.asarray(m, float) for m in maps], [0] * C, [float("nan")] * C,
                                    ["identity"] + [settings.registration.source] * (C - 1))
    layout = layout.with_maps(registration.maps)
    half = int(settings.roi_size) // 2
    data, roi_xy, records = [], [], []
    steps = scans[0][1].shape[2]
    for k, (path, stack, own) in enumerate(scans):
        C, J, M, H, W = stack.shape
        if M != steps:
            raise ValueError("the scans' mirror steps differ")
        found, light = find_spots(projections[k][0], settings.threshold, settings.roi_size)
        wanted = np.ones(len(found), bool)
        if settings.region is not None and len(found):
            from ..drawn_region import keep
            wanted &= keep(found[:, 0], found[:, 1], settings.region, layout, 0)
        if not settings.min_distance_px:
            wanted &= light <= NEIGHBOUR_LIGHT
        found = found[wanted]
        for p0 in isolated(found, settings.min_distance_px) if settings.min_distance_px else found:
            exact = [np.asarray(p0, float) if c == 0 else layout.to_channel(c, [p0])[0] for c in range(C)]
            centres = [np.rint(e).astype(int) for e in exact]
            if any(not (half <= cx < W - half and half <= cy < H - half) for cx, cy in centres):
                continue
            data.append(np.stack([stack[c, :, :, cy - half:cy + half + 1, cx - half:cx + half + 1]
                                  for c, (cx, cy) in enumerate(centres)]))
            roi_xy.append([(cx, cy) for cx, cy in centres])
            x_frame, y_frame = own.on_frame(0, [p0])[0]
            records.append({"stack": k, "path": str(path), "x_px": int(round(x_frame)),
                            "y_px": int(round(y_frame)), "exact_xy": [e.tolist() for e in exact],
                            "brightness": float(stack[0, :, :, centres[0][1], centres[0][0]].max())})
    if not data:
        raise ValueError("no bead lies far enough from every channel's edge for its box")
    J = scans[0][1].shape[1]
    z_nm = scan_z_nm(scans[0][0], J, settings.z_step_nm)
    for path, *_ in scans[1:]:
        if scan_direction(path) != scan_direction(scans[0][0]):
            raise ValueError(f"{Path(path).name} was scanned the other way than {Path(scans[0][0]).name}: "
                             "calibrate scans of one direction together")
    return FourPiBeads(np.stack(data), np.asarray(roi_xy, float), z_nm, records), layout, registration


#: A bead whose neighbours put more than this share of its own light into its box is left out.
NEIGHBOUR_LIGHT = 0.05
#: The share of a bead's light that falls into a box whose centre lies this far (px) beyond the box's half
#: width from it: measured with 21 px boxes on the summed scans of three microscopes, pixels of 100-130 nm
#: (docs/4pi.md §36).  At the half width itself 0.8: the box's corner directions keep more than its sides.
_REACH_PX = (-100, -2, 0, 2, 4, 6, 8, 10, 12, 20)
_REACH = (1.0, 0.93, 0.80, 0.53, 0.22, 0.10, 0.04, 0.015, 0.01, 0.0)


def find_spots(image: np.ndarray, threshold: float, box: int, border: int = 6, sigma: float = 1.5,
               noise: float = 5.0) -> tuple:
    """The beads of one summed scan: their sub-pixel (x, y), and how much of its neighbours' light each has
    in its ``box``, as a share of its own.

    A bead is a maximum of the smoothed image above ``threshold`` of the brightest and ``noise`` robust
    standard deviations.  Both, because each fails alone: a bright bead's diffraction orders lie 18-36 px
    around it at 1-3 % of its peak, 20-40 standard deviations on a clean camera, and a scan whose beads are
    all dim reaches the fraction with its noise.  The background is the local median: under the haze of a
    thick sample the global one took the haze's slope for noise, five times too high.

    **A neighbour counts by its light, not its distance**: its peak over the bead's times the share of a
    bead's light that reaches a box so far away (`_REACH`).  So a speck a box's width off costs a good bead
    nothing, the brighter of a pair may stay where the dimmer goes, and a speck inside the box counts.  Every
    maximum above the noise is a neighbour, also those below ``threshold`` and at the image's edge."""
    from scipy.ndimage import gaussian_filter, maximum_filter, median_filter

    from ..channels import fit_beads
    image = np.asarray(image, np.float64)
    smooth = gaussian_filter(image - median_filter(image, size=41, mode="nearest"), sigma)
    smooth -= np.median(smooth)
    floor = noise * 1.4826 * np.median(np.abs(smooth))
    ys, xs = np.nonzero((smooth == maximum_filter(smooth, size=7)) & (smooth > floor))
    height = smooth[ys, xs]
    h, w = image.shape
    bead = ((smooth == maximum_filter(smooth, size=2 * border + 1))[ys, xs]
            & (height > threshold * smooth.max())
            & (xs >= border) & (xs < w - border) & (ys >= border) & (ys < h - border))
    light = []
    for i in np.nonzero(bead)[0]:
        distance = np.hypot(xs - xs[i], ys - ys[i])
        reach = np.interp(distance - int(box) // 2, _REACH_PX, _REACH)
        reach[i] = 0.0
        light.append(float((height * reach).sum() / height[i]))
    return fit_beads(image, xs[bead], ys[bead]), np.asarray(light, float)


def isolated(positions: np.ndarray, distance: float) -> np.ndarray:
    """The (x, y) ``positions`` with no other closer than ``distance``: both of a close pair go, as in the
    bead calibration (`core.detect_beads`) -- a neighbour in a bead's box is light the model is not of."""
    from scipy.spatial import cKDTree
    positions = np.asarray(positions, float).reshape(-1, 2)
    good = np.ones(len(positions), bool)
    for a, b in cKDTree(positions).query_pairs(float(distance)) if len(positions) > 1 else ():
        good[a] = good[b] = False
    return positions[good]


def brightness_outliers(beads: FourPiBeads, factor: float) -> list:
    """The beads brighter or dimmer than the median bead by more than ``factor`` (none for 0): a cluster of
    beads, or a speck too dim to learn from.  By each bead's ``brightness`` (`scan_beads`)."""
    light = np.array([r.get("brightness", np.nan) for r in beads.records], float)
    if not factor or len(light) < 3:
        return []
    ratio = light / np.nanmedian(light)
    return [i for i, r in enumerate(ratio) if not (1 / factor <= r <= factor)]


def magnitude_modes_of(settings: FourPiBeadSettings) -> Optional[list]:
    """The *magnitude modes* as Noll indices: None for *auto* (the model's default), [] -- a flat magnitude --
    for an empty field or *none*."""
    text = str(settings.magnitude_modes).strip().lower()
    if text == "auto":
        return None
    if text in ("", "none"):
        return []
    try:
        modes = sorted({int(w) for w in text.replace(";", ",").split(",") if w.strip()})
    except ValueError:
        raise ValueError(f"magnitude modes: Noll indices like 4, 11, or auto or none; not {settings.magnitude_modes!r}")
    if any(j < 2 for j in modes):
        raise ValueError("magnitude modes start at Noll 2: piston is the photon count")
    return modes


def steps_of(settings: FourPiBeadSettings, n_steps: int) -> tuple:
    """The mirror steps the learning starts from: as set for a scan with ``n_steps`` of them, (0,) for
    one phase per slice."""
    if n_steps == 1:
        return (0.0,)
    steps = tuple(float(w) for w in str(settings.mirror_steps).replace(";", ",").split(",") if w.strip())
    if len(steps) != n_steps:
        raise ValueError(f"the scans have {n_steps} mirror steps per slice; give {n_steps} under mirror steps")
    return steps


# ---------------------------------------------------------------- after a calibration

def beads_period_nm(beads: FourPiBeads, n_beads: int = 8) -> float:
    """The fringe period the beads show, with no optics: `fourpi.scan_phases` on the centre brightness of
    the ``n_beads`` brightest through the scan (the first mirror step), as the bead average measures it.
    On half of uiPSF's 4Pi example (58 beads) the 8 brightest gave 250.9 nm in 2 s, all 58 251.0 nm in 13 s,
    single beads 249 to 253."""
    from ..fourpi import scan_phases
    data = beads.data[:, :, :, 0]                                              # (E, C, J, h, w)
    h, w = data.shape[-2:]
    centre = data[..., h // 2 - 2:h // 2 + 3, w // 2 - 2:w // 2 + 3].sum(axis=(3, 4))
    brightest = np.argsort(-centre.sum(axis=(1, 2)))[:n_beads]
    dz = float(np.median(np.abs(np.diff(beads.z_nm))))
    return float(2 * np.pi / scan_phases(centre[brightest]).w * dz)


#: below this share of a channel's width or height, the beads learnt from are said not to span the field
SPAN_SHARE = 1 / 3


def coverage_warning(beads: FourPiBeads, layout, registration=None, started: bool = False) -> Optional[str]:
    """What to say when the beads learnt from do not span the field, None when they do: fewer than three
    of them, or spread over less than `SPAN_SHARE` of the first channel's width or height.  The maps
    between the channels are learnt from these beads (`learn`), so away from them they are what they
    started as -- the scan's registration (``started``, measured on ``registration``'s beads) or these
    beads' centroids -- and the model is only as good there as that start."""
    xy = np.asarray(beads.roi_xy, float)[:, 0]
    w, h = layout.regions[0][2:4]
    span = (np.ptp(xy[:, 0]) / w, np.ptp(xy[:, 1]) / h) if len(xy) > 1 else (0.0, 0.0)
    if len(xy) >= 3 and min(span) >= SPAN_SHARE:
        return None
    where = (f"{len(xy)} bead{'s' if len(xy) != 1 else ''}, over {span[0]:.0%} of the channel's width and "
             f"{span[1]:.0%} of its height")
    n = min(registration.pairs[1:]) if registration is not None and len(registration.pairs) > 1 else 0
    start = (f"started from the scan's registration of {n} beads" if started else
             "started from these beads alone")
    return (f"The model was learnt from {where}: the maps between the channels are learnt there and, {start}, "
            f"only extrapolated elsewhere, where Spline 4Pi's fits may be off.  Lower the peak threshold to use "
            f"more beads, or take a scan with beads over the whole field.")


def period_mismatch(model_nm: float, beads_nm: float, wavelength_nm=None, tolerance: float = 0.08):
    """What to say when a pupil model's fringe period is not its beads' (`beads_period_nm`), None when they
    agree within ``tolerance``.  A pupil model's period follows from the emission and the immersion index
    it was given, so a wrong one cannot be learnt away: it lowers the coherence instead.  uiPSF's 4Pi
    example learnt with the 4Pi-SMS example's optics (660 nm, 100 nm pixels, against 600 nm and 129 nm)
    came out at 279.5 nm against its beads' 251 nm, with a coherence of 0.2 (58 beads: 281.6 nm, 0.22-0.25).
    With its own optics it learnt 264.1 nm and 0.77-0.83: even right, a vectorial pupil model's fringe ran
    5 % longer than the beads', so the warning is at 8 %, not at the 4 % the 4Pi-SMS beads' 680 nm model
    was long by."""
    if not (np.isfinite(model_nm) and np.isfinite(beads_nm) and beads_nm > 0):
        return None
    off = model_nm / beads_nm - 1
    if abs(off) <= tolerance:
        return None
    emission = f" ({wavelength_nm:g} nm)" if wavelength_nm else ""
    return (f"The model's fringe period, {model_nm:.1f} nm, is {abs(off):.0%} {'longer' if off > 0 else 'shorter'} "
            f"than the beads' own, {beads_nm:.1f} nm: the emission{emission} or the immersion index under "
            f"microscope is likely not this microscope's, and the model made up for it with a lower "
            f"coherence.  Check the microscope and calibrate again.")


def bead_fits(beads: FourPiBeads, cal, box: int = 15) -> dict:
    """Every frame of every bead fitted with the saved model (`psf.Global4PiPSF`), each channel's box at
    its own pixel and the rest of the model's map in the link: z and the phase against the stage, and per
    bead the slope of z on the stage and its scatter about it over the middle half of the scan."""
    from ..fourpi import link
    from ..psf import Global4PiPSF
    E, C, J, M, H, W = beads.data.shape
    box = min(box, H)               # beads cut smaller than the box: their whole box (a 13 px ROI failed)
    o = (H - box) // 2
    rois = beads.data[..., o:o + box, o:o + box].transpose(0, 2, 3, 1, 4, 5).reshape(-1, C, box, box)
    maps = cal.maps()
    dx, dy = np.zeros((E, C)), np.zeros((E, C))
    if maps is not None:
        from ..channels import ChannelLayout
        layout = ChannelLayout([(0, 0, W, H)] * C, maps=maps)
        for c in range(1, C):
            there = layout.to_channel(c, beads.roi_xy[:, 0])
            dx[:, c], dy[:, c] = (there - beads.roi_xy[:, c]).T
    per = J * M
    lk = link(len(rois), C, dx=np.repeat(dx, per, 0), dy=np.repeat(dy, per, 0))
    model = Global4PiPSF(cal)
    values = model.unpack(model.fit(np.ascontiguousarray(rois, np.float32), lk, iterations=100), lk)
    z = values["z_nm"].reshape(E, J, M).astype(float)
    # beyond the model's z range a fit is held at its edge (`Global4PiPSF.unpack`): no z at all
    z[values["z_err_nm"].reshape(E, J, M) >= cal.shape[0] * cal.dz] = np.nan
    phase = values["phase_rad"].reshape(E, J, M)
    middle = slice(J // 4, 3 * J // 4)
    slope, scatter, phase_slope = {}, {}, {}
    for b in range(E):
        zz, st = z[b, middle].ravel(), np.repeat(beads.z_nm[middle], M)
        ok = np.isfinite(zz)
        if ok.sum() > 3:
            p = np.polyfit(st[ok], zz[ok], 1)
            slope[b], scatter[b] = float(p[0]), float(np.std(zz[ok] - np.polyval(p, st[ok])))
        # z from the phase, unwrapped along the scan, against the stage: the model's period against the
        # data's -- off by as much as the emission wavelength typed is off
        from_phase = np.unwrap(phase[b, middle, 0]) / cal.phase_per_nm
        phase_slope[b] = float(np.polyfit(beads.z_nm[middle], from_phase, 1)[0])
    return {"z": z, "phase": phase, "stage": beads.z_nm, "slope": slope, "scatter": scatter,
            "phase_slope": phase_slope, "phase_per_nm": float(cal.phase_per_nm)}


#: what the *Model* page shows of each channel's volumes
MODEL_PARTS = ("I", "A", "B", "|A, B| / I")


def draw_model(figure, cal, show: str = "I") -> str:
    """The saved model: each channel's ``show`` (`MODEL_PARTS`: the incoherent part I, the interference's
    A and B, or the modulation |A, B| / I) through focus, x against z, and its modulation at the centre
    against z.  One colour scale for the channels, with its bar: the channels' light compared at a glance."""
    V = cal.volumes                                   # (C, 3, z, y, x)
    C, _, Z, H, W = V.shape
    axes = figure.subplots(1, C + 1)
    z = cal.z_index_to_nm(np.arange(Z))
    images = []
    for c in range(C):
        I, A, B = (V[c, k, :, H // 2, :] for k in range(3))
        image = {"I": I, "A": A, "B": B}.get(show)
        images.append(np.hypot(A, B) / np.clip(I, 1e-12 * I.max(), None) if image is None else image)
    if show == "I":
        options = dict(cmap="magma", vmin=0, vmax=max(float(i.max()) for i in images) or 1.0)
    elif show in ("A", "B"):
        lim = max(float(np.abs(i).max()) for i in images) or 1.0
        options = dict(cmap="RdBu_r", vmin=-lim, vmax=lim)
    else:
        options = dict(cmap="viridis", vmin=0, vmax=1)
    for c in range(C):
        im = axes[c].imshow(images[c], aspect="auto", extent=(-W / 2, W / 2, z[-1], z[0]), **options)
        axes[c].set_title(f"channel {c + 1}: {show}", fontsize="small")
        axes[c].set_xlabel("x (px)")
    axes[0].set_ylabel("z (nm)")
    # under the channels, where it runs into neither the modulation's axis nor the maps
    figure.colorbar(im, ax=list(axes[:C]), location="bottom", shrink=0.6, aspect=40,
                    label="modulation" if show not in ("I", "A", "B") else "per pixel, of one photon")
    for c in range(C):
        i, a, b = V[c, 0, :, H // 2, W // 2], V[c, 1, :, H // 2, W // 2], V[c, 2, :, H // 2, W // 2]
        axes[C].plot(z, np.hypot(a, b) / np.maximum(i, 1e-12), label=f"{c + 1}")
    axes[C].set_xlabel("z (nm)")
    axes[C].set_ylabel("modulation at the centre")
    axes[C].set_ylim(0, 1.05)
    axes[C].legend(frameon=False, fontsize="small")
    return f"fringe period {cal.period_nm:.1f} nm, the model's own"


def draw_against_stage(figure, fits: dict, selected=(), excluded=()) -> str:
    """z of every bead against the stage: the envelope's (left) and the phase's, unwrapped (right), each
    less the stage; the selected beads drawn darker, the excluded ones not at all."""
    left, right = figure.subplots(1, 2)
    stage = fits["stage"]
    E, J, M = fits["z"].shape
    for b in range(E):
        if b in excluded:
            continue
        strong = not selected or b in selected
        kw = dict(lw=1.5 if strong else 0.7, alpha=1.0 if strong else 0.35)
        left.plot(stage, np.nanmean(fits["z"][b], axis=1) - stage, **kw)
        phase = np.unwrap(fits["phase"][b, :, 0])
        from_phase = phase / fits["phase_per_nm"]
        offset = np.nanmedian(from_phase - stage)
        right.plot(stage, from_phase - stage - offset, **kw)
    for ax, what in ((left, "envelope z - stage (nm)"), (right, "z from the phase - stage (nm)")):
        ax.set_xlabel("stage z (nm)")
        ax.set_ylabel(what)
        ax.axhline(0, color="0.5", lw=0.5)
    scatter = [v for k, v in fits["scatter"].items() if k not in excluded]
    slopes = [v for k, v in fits.get("phase_slope", {}).items() if k not in excluded]
    if not scatter:
        return ""
    return (f"the envelope's z scatters {np.median(scatter):.1f} nm about the stage (median); z from the "
            f"phase runs at {np.median(slopes):.3f} nm per nm of stage -- far from 1, check the emission "
            "wavelength")


def average_model(found: dict, excluded=(), settings: Optional[FourPiBeadSettings] = None):
    """The 4Pi bead average: I, A and B from the beads themselves (`fourpi.iab_from_beads`), each bead's
    box in every channel moved onto the bead to a fraction of a pixel and its background taken off, the
    model kept with the layout and the registration the boxes were cut by.  Each channel its own PSF where
    the beads' phases and the mirror steps determine it, else one shared by the channels; smoothed along z,
    which a scan of a few beads needs (`iab_from_beads`)."""
    from scipy.ndimage import shift

    from ..fourpi import iab_from_beads
    settings = settings or FourPiBeadSettings()
    beads, layout = found["beads"], found["layout"]
    E, C, J, M, H, W = beads.data.shape
    keep = [i for i in range(E) if i not in set(excluded)]
    if len(keep) < 2:
        raise ValueError("the 4Pi bead average needs at least two beads")
    stacks = []
    for i in keep:
        per = []
        for c in range(C):
            part = np.asarray(beads.data[i, c], float)                           # (J, M, H, W)
            border = np.concatenate([part[..., 0, :], part[..., -1, :], part[..., 0], part[..., -1]], axis=-1)
            part = part - np.median(border, axis=-1)[..., None, None]
            (ex, ey), (cx, cy) = beads.records[i]["exact_xy"][c], beads.roi_xy[i, c]
            # frame by frame: a 4D shift pads and spline-filters the two axes it does not move too, 80
            # times the data of a 13-pixel box; the same numbers (to 1e-15), 20 times faster
            frames = part.reshape(-1, *part.shape[-2:])
            per.append(np.stack([shift(f, (cy - ey, cx - ex), order=3, mode="nearest") for f in frames])
                       .reshape(part.shape))
        stacks.append(per)
    step = float(abs(beads.z_nm[1] - beads.z_nm[0]))
    stacks = np.asarray(stacks)
    if beads.z_nm[-1] > beads.z_nm[0]:
        stacks = stacks[:, :, ::-1]                  # `iab_from_beads`: z falls with the slice
    return iab_from_beads(stacks, dz=step, parameters={HEIGHT: True}, steps=steps_of(settings, M), layout=layout.to_dict(),
                          transforms=np.asarray(layout.maps),
                          scan_of=[beads.records[i].get("stack", 0) for i in keep])


# ---------------------------------------------------------------- what the window shows of a learnt model

def fit_images(fit, beads: FourPiBeads, used) -> dict:
    """The learnt model's images of the beads it was learnt from, as the data are laid out: ``model``
    [E, C, J, M, Y, X] for the ``used`` beads (the fit's emitters, in order), each bead's ``background``
    [E, C] and its phase in every channel and mirror step, ``psi`` [E, M, C] -- the bead's own phase, the
    step and the channel's offset, what demodulates it (`demodulate`)."""
    import torch
    from uipsf.noise import ShiftedPoisson
    from uipsf.solve import Problem
    from uipsf.workflows.fourpi import _device_batch
    used = list(used)
    sub = FourPiBeads(beads.data[used], beads.roi_xy[used], beads.z_nm, [beads.records[i] for i in used])
    batch = _device_batch(sub.batch(), fit.model)
    with torch.no_grad():
        mu = Problem(fit.model, ShiftedPoisson(), batch).expected(fit.result.params).numpy()
    E, C, J, M, Y, X = sub.data.shape
    values = {k: v.detach().cpu().double().numpy() for k, v in fit.result.params.physical().items()}
    steps = np.r_[0.0, values.get("fourpi.steps", np.zeros(0))]
    deltas = np.r_[0.0, values["fourpi.delta"]]
    psi = values["emitter.phase"][:, None, None] + steps[None, :, None] + deltas[None, None, :]
    return {"used": used, "model": mu.reshape(E, C, J, M, Y, X), "background": values["emitter.background"],
            "psi": psi}


def demodulate(images: np.ndarray, background: np.ndarray, psi: np.ndarray):
    """(I, Q) of bead images [E, C, J, M, Y, X] taken at the phases ``psi`` [E, M, C], background [E, C]
    taken off: per bead, channel, slice and pixel the least squares of n_m = I + Re(Q e^{i psi_m}) over the
    mirror steps -- the model-free incoherent part and interference, which needs three steps or more."""
    E, C, J, M, Y, X = images.shape
    if M < 3:
        raise ValueError("demodulating a bead needs three mirror steps or more")
    n = images - background[:, :, None, None, None, None]
    I = np.empty((E, C, J, Y, X))
    Q = np.empty((E, C, J, Y, X), complex)
    for e in range(E):
        for c in range(C):
            ps = psi[e, :, c]
            solve = np.linalg.pinv(np.stack([np.ones(M), np.cos(ps), -np.sin(ps)], 1))      # [3, M]
            coef = np.einsum("km,jmyx->kjyx", solve, n[e, c])
            I[e, c], Q[e, c] = coef[0], coef[1] + 1j * coef[2]
    return I, Q


def modulation_curves(I: np.ndarray, Q: np.ndarray, radius_px: float = 4.0) -> dict:
    """Each channel's modulation through the scan, pooled over the beads: at the centre pixel, and
    Σ|Q| / Σ I within ``radius_px`` of it; [C, J] each."""
    Y, X = I.shape[-2:]
    yy, xx = np.mgrid[:Y, :X]
    disc = np.hypot(yy - (Y - 1) / 2, xx - (X - 1) / 2) <= radius_px
    c, d = (Y // 2, X // 2), disc
    centre = np.abs(Q[..., c[0], c[1]]).sum(0) / np.clip(I[..., c[0], c[1]].sum(0), 1e-12, None)
    pooled = np.abs(Q[..., d]).sum((0, -1)) / np.clip(I[..., d].sum((0, -1)), 1e-12, None)
    return {"centre": centre, "integrated": pooled}


def fit_sections(beads: FourPiBeads, images: dict) -> dict:
    """What *Model vs data* draws of each bead the model was learnt from, and no more: its centre 3x3
    pixels' photons through the scan, ``centre`` [E, C, J, M], and its row through the centre, ``row``
    [E, C, J, M, X], each the data's and the model's, for the ``used`` beads in order.  A few hundred kB
    for a scan of tens of beads where the beads' boxes are tens of MB: what a saved run keeps of them
    (`saved_run`), and what the page draws from, opened from a file or not."""
    used = list(images["used"])
    data, model = beads.data[used].astype(float), np.asarray(images["model"], float)
    Y, X = data.shape[-2:]
    cy, cx = Y // 2, X // 2

    def centre(a):
        return a[..., cy - 1:cy + 2, cx - 1:cx + 2].sum((-2, -1))
    return {"used": used, "z_nm": np.asarray(beads.z_nm, float),
            "centre": {"data": centre(data), "model": centre(model)},
            "row": {"data": data[..., cy, :], "model": model[..., cy, :]}}


def draw_fit(figure, sections: dict, bead: int, step: int = 0, same_contrast: bool = False) -> str:
    """One bead, data against the model, every channel a column: its centre 3x3 pixels through the scan
    at every mirror step, then x-z sections of the data, the model and the residual at ``step``; from
    `fit_sections`.  Each channel's sections on its own contrast, or with ``same_contrast`` (*global
    contrast*) the four channels on one, so that how the light splits between them shows."""
    used = list(sections["used"])
    if bead not in used:
        figure.subplots().axis("off")
        return f"bead {bead} was not used: the model has no image of it"
    k = used.index(bead)
    centre = {key: np.asarray(sections["centre"][key][k], float) for key in ("data", "model")}
    row = {key: np.asarray(sections["row"][key][k], float) for key in ("data", "model")}
    C, J, M, X = row["data"].shape
    z = np.asarray(sections["z_nm"], float)
    order = np.argsort(z)
    axes = figure.subplots(4, C, squeeze=False)
    styles = ("-", "--", ":")
    whole = max(float(row[key][:, :, step].max()) for key in ("data", "model"))
    whole_r = float(np.abs(row["data"][:, :, step] - row["model"][:, :, step]).max()) or 1.0
    for c in range(C):
        ax = axes[0, c]
        for m in range(M):
            d, f = centre["data"][c, :, m], centre["model"][c, :, m]
            line, = ax.plot(z[order], f[order], styles[m % 3], lw=1.2, label=f"model, step {m + 1}")
            ax.plot(z[order], d[order], "o", ms=3, color=line.get_color(), label=f"data, step {m + 1}")
        ax.set_title(f"channel {c + 1}", fontsize="small")
        ax.set_xlabel("stage z (nm)")
        extent = (z[order][0], z[order][-1], -(X // 2), X // 2)
        sections_c = (row["data"][c, order, step].T, row["model"][c, order, step].T)
        top = whole if same_contrast else max(s.max() for s in sections_c)
        for line_no, (name, image) in enumerate((("data", sections_c[0]), ("model", sections_c[1])), start=1):
            axes[line_no, c].imshow(image, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=top,
                                    extent=extent)
            axes[line_no, c].set_title(f"{name}, step {step + 1}", fontsize="small")
        residual = sections_c[0] - sections_c[1]
        r = whole_r if same_contrast else (np.abs(residual).max() or 1.0)
        axes[3, c].imshow(residual, aspect="auto", origin="lower", cmap="RdBu_r", vmin=-r, vmax=r, extent=extent)
        axes[3, c].set_title(f"data − model, ±{100 * r / max(top, 1e-12):.0f} %", fontsize="small")
    axes[0, 0].set_ylabel("photons, centre 3x3")
    for line_no in range(1, 4):
        axes[line_no, 0].set_ylabel("x (px)")
    axes[0, 0].legend(fontsize="x-small", frameon=False, ncol=2)
    return f"bead {bead}: data as dots, the model as lines; below, the sections at mirror step {step + 1}"


def modulation_of(beads: FourPiBeads, images: Optional[dict], cal) -> tuple:
    """(data, model) for `draw_modulation`: each a dict of [C, J] curves.  The data's demodulated with the
    fit's phases, and the model's images of the beads, where there are both a fit and three mirror steps or
    more; else no data, and the saved model's own modulation at the beads' heights (`fourpi.modulation`)."""
    data = model = None
    if images is not None and beads.data.shape[3] >= 3:
        used = images["used"]
        data = modulation_curves(*demodulate(beads.data[used].astype(float), images["background"], images["psi"]))
        model = modulation_curves(*demodulate(images["model"], images["background"], images["psi"]))
    if model is None:
        from ..fourpi import modulation
        model = {key: np.stack([modulation(cal, zz, r) for zz in beads.z_nm], 1)
                 for key, r in (("centre", 0.5), ("integrated", 4.0))}
    return data, model


def draw_modulation(figure, z_nm, data: Optional[dict], model: dict, coherence=None) -> str:
    """Each channel's modulation through the scan, at the centre pixel and within 4 px: the data's,
    demodulated with the fit's phases (`demodulate`), as dots, the model's as lines."""
    axes = figure.subplots(1, 2)
    order = np.argsort(z_nm)
    C = model["centre"].shape[0]
    for ax, key, name in zip(axes, ("centre", "integrated"), ("at the centre pixel", "within 4 px")):
        for c in range(C):
            line, = ax.plot(z_nm[order], model[key][c, order], lw=1.3, label=f"channel {c + 1}")
            if data is not None:
                ax.plot(z_nm[order], data[key][c, order], "o", ms=3, color=line.get_color())
        ax.set(xlabel="stage z (nm)", ylabel="modulation |Q| / I", ylim=(0, 1.05), title=name)
    axes[0].legend(fontsize="small", frameon=False)
    if coherence is not None:
        figure.suptitle("coherence α " + ", ".join(f"{a:.2f}" for a in coherence), fontsize="medium")
    return ("the data (dots), demodulated with the fit's phases, against the model (lines); the bead's size is "
            "in both" if data is not None else "the model's modulation; the data's needs three mirror steps")


def parameter_rows(run_result: dict, cal) -> tuple:
    """(columns, rows) of what the 4Pi model learnt: per channel and for the instrument."""
    from ..fourpi import in_pi, modulation
    rows = []

    def per(name, values, fmt="{:.2f}"):
        rows.append((name, ", ".join(fmt(v) if callable(fmt) else fmt.format(v) for v in values)))
    p = cal.parameters
    fit = run_result.get("fit")
    s = run_result["settings"]
    if fit is not None:
        model = fit.model
        rows.append(("model", f"{model.kind}" + (f", plates {model.plates}, polarisations "
                                                 + "".join(model.polarisations) if model.kind == "vector" else "")))
        values = {k: v.detach().cpu().double().numpy() for k, v in fit.shared().items()}
        rows.append(("objective", f"{float(fit.result.history[-1]['objective']):,.0f}"))
        per("coherence α", values["fourpi.coherence"])
        share = np.r_[1 - values["fourpi.share"].sum(), values["fourpi.share"]]
        per("share of the light", share)
        per("lower arm's fraction", values["fourpi.balance"])      # `ARMS`
        deltas = np.r_[0.0, values["fourpi.delta"]]
        # interference phases in π (`fourpi.in_pi`): a quarter turn between the channels reads 0.5π
        per("phase offset δ", deltas, in_pi)
        if len(deltas) == 4:
            pairs = np.angle(np.exp(1j * (deltas[[1, 3]] - deltas[[0, 2]])))
            per("channel 2 − 1, 4 − 3", pairs, in_pi)
        set_steps = steps_of(s, len(values.get("fourpi.steps", [])) + 1)
        learnt = np.r_[0.0, values.get("fourpi.steps", np.zeros(0))]
        per("mirror steps learnt", learnt, in_pi)
        per("mirror steps set", np.asarray(set_steps) - set_steps[0], in_pi)
        per("objectives' offset Δx, Δy, Δz (nm)", values["fourpi.offset"], "{:.0f}")
        per("blur σ (nm)", values["psf.sigma"], "{:.0f}")
    rows.append(("bead diameter (nm)", f"{getattr(s, 'bead_diameter_nm', 0):g}"))
    rows.append(("fringe period (nm)", f"{cal.period_nm:.1f}"))
    per("model modulation at focus, centre pixel", modulation(cal, 0.0, 0.5))
    per("model modulation at focus, within 4 px", modulation(cal, 0.0, 4.0))
    if "w_per_slice" in p:
        rows.append(("solved", str(p.get("channels", ""))))
    return ("parameter", "value"), rows


#: Which objective each of uiPSF's two 4Pi pupils is, in its order.  Its first (``pupil.*``) sees an emitter
#: at z, away from it as z grows; its second (``lo.pupil.*``) sees it at −z.  With z the height in the
#: sample the first is the objective below -- uiPSF's own names, "up" and "lo", were right while z was
#: minus the stage, and a run saved then has no ``arms`` and keeps them (`draw_pupil_values`).
ARMS = ("lower", "upper")


def arms_mismatch(model, shared: dict) -> dict:
    """How far the second objective's pupil is from the twin of the first (`ARMS`), {"phase": [P, P],
    "magnitude": [P, P]} (NaN outside the aperture) and the coefficients of each: W_1(k) + W_2(−k) and
    M_1(k) − M_2(−k), the phase in radians.  Zero where the arms compensate: the second objective sees the
    emitter from the other side, z → −z, so its pupil makes the first one's PSF -- the same intensity at every
    height -- when it is the first one's twin, A_2(k) = A_1*(−k) (`uipsf.model.fourpi`, "The arms' labels are a gauge").  A mode of azimuthal
    order m flips with (−1)^m under k → −k, so for the even ones (astigmatism, spherical) the mismatch is the
    sum of the two arms' coefficients, for the odd ones (coma, trefoil) their difference: a plain sum of the two
    maps would call opposite comas compensated."""
    from uipsf.model.fourpi import lower_view
    from uipsf.optics.zernike import noll_to_nm, zernike_basis
    up, lo = model.pupils
    grid = model.psf_up.grid
    inside = grid.aperture.detach().cpu().numpy() > 0
    out = {}
    for which, sign in (("phase", 1.0), ("magnitude", -1.0)):
        a = up.coefficients(shared, which)
        b = lo.coefficients(lower_view(shared), which)          # a shared magnitude: the first one's
        modes = sorted(set(a) | set(b))
        c = {j: a.get(j, 0.0) + sign * (-1.0) ** abs(noll_to_nm(j)[1]) * b.get(j, 0.0) for j in modes}
        basis = zernike_basis(grid, modes, high_na=up.high_na and which == "phase").cpu().double().numpy()
        values = np.tensordot(np.array([c[j] for j in modes]), basis, axes=1) if modes else np.zeros(inside.shape)
        out[which] = np.where(inside, values, np.nan)
        out[f"{which}_coefficients"] = c
    return out


def pupil_values(fit) -> dict:
    """What *Pupils* draws of a learnt 4Pi model, as arrays and numbers, the phase in radians: each
    objective's phase and magnitude over the aperture (``phase`` and ``magnitude``, in the order of
    ``arms``, `ARMS`; NaN outside), what the two leave together (`arms_mismatch`), the modes learnt and each arm's coefficients,
    and the emission (``wavelength_nm``) the phase's units are taken at.  Needs uiPSF and PyTorch; what it
    gives needs neither, so a saved run keeps it (`saved_run`) and draws it again (`draw_pupil_values`)."""
    import torch

    from uipsf.model.fourpi import lower_view
    model = fit.model
    shared = {k: v.detach() for k, v in fit.shared().items()}
    out = {"wavelength_nm": float(model.psf_up.grid.optics.wavelength_nm), "phase": [], "magnitude": [],
           "arms": list(ARMS)}
    for psf, values in ((model.psf_up, shared), (model.psf_lo, lower_view(shared))):
        with torch.no_grad():
            magnitude, phase = psf.pupil({k: v for k, v in values.items() if k.startswith("pupil.")})
        inside = psf.grid.aperture.detach().cpu().numpy() > 0
        for name, value in (("phase", phase), ("magnitude", magnitude)):
            out[name].append(np.where(inside, value.detach().cpu().double().numpy(), np.nan))
    mismatch = arms_mismatch(model, shared)
    for name in ("phase", "magnitude"):
        out[f"{name}_mismatch"] = mismatch[name]
        out[f"{name}_mismatch_coefficients"] = {int(j): float(v) for j, v in mismatch[f"{name}_coefficients"].items()}
        out[f"{name}_modes"] = [int(j) for j in getattr(model.pupils[0], f"{name}_modes")]
        out[f"{name}_{ARMS[0]}"] = shared[f"pupil.{name}"].cpu().double().numpy()
        out[f"{name}_{ARMS[1]}"] = shared.get(f"lo.pupil.{name}", shared[f"pupil.{name}"]).cpu().double().numpy()
    return out


def draw_pupils(figure, fit, units: Optional[str] = None) -> str:
    """The two objectives' pupils of a learnt model (`pupil_values`, `draw_pupil_values`)."""
    return draw_pupil_values(figure, pupil_values(fit), units)


def draw_pupil_values(figure, values: dict, units: Optional[str] = None) -> str:
    """The two objectives' pupils over the aperture, phase above (in ``units``, uiPSF's `PHASE_UNIT` if None)
    and magnitude below, how far they are from compensating each other (`arms_mismatch`), and their Zernike
    coefficients side by side, the key aberrations (astigmatism, coma, spherical) in their colours as on the
    one-channel pages (`uipsf.diagnostics.figures.FAMILY_COLOURS`).  The magnitude as the model learns it,
    1 + Σ c_j Z_j, before the pupil is rescaled to the reference energy: its shape is what is learnt, its
    scale is the photons'.  From `pupil_values`, a learnt model's or a saved run's."""
    from matplotlib.patches import Patch

    from uipsf.diagnostics.figures import FAMILY_COLOURS, OTHER, phase_factor
    from uipsf.optics.zernike import zernike_family, zernike_name
    factor, label = phase_factor(values["wavelength_nm"], units)
    one, two = values.get("arms") or ("upper", "lower")          # a run saved before 2026-12-17: `ARMS`
    # The maps in a block on the left, phase and magnitude as columns, the arms and their mismatch as rows;
    # the coefficients on the right.  Side by side in two rows the round maps left most of the page white.
    # The bars horizontal, as wide as the map above them (insets on the map's own drawn box), in rows of
    # their own so they meet no title; the two under the last row level.  The maps pulled together, the
    # left column to its right edge and the right to its left, the block narrow so the charts are wide.
    maps_fig, bars_fig = figure.subfigures(1, 2, width_ratios=[0.55, 1])
    rows = maps_fig.add_gridspec(5, 2, height_ratios=[1, 1, 0.3, 1, 0.3])
    grid = np.array([[maps_fig.add_subplot(rows[r, c]) for c in range(2)] for r in (0, 1, 3)])
    for r in (2, 4):                              # room for the bars and their numbers
        for c in range(2):
            maps_fig.add_subplot(rows[r, c]).set_axis_off()
    for ax in grid[:, 0]:
        ax.set_anchor("E")
    for ax in grid[:, 1]:
        ax.set_anchor("W")

    def bar(mappable, ax):
        """A colour bar under ``ax``, its width."""
        cax = ax.inset_axes([0.0, -0.17, 1.0, 0.07])
        maps_fig.colorbar(mappable, cax=cax, orientation="horizontal")
        cax.tick_params(labelsize="x-small")
    charts = bars_fig.subplots(2, 1, height_ratios=[1.6, 1])     # the phase has many modes, the magnitude few
    maps = {"phase": [np.asarray(m, float) * factor for m in values["phase"]],
            "magnitude": [np.asarray(m, float) for m in values["magnitude"]]}
    mismatch = {"phase": np.asarray(values["phase_mismatch"], float) * factor,
                "magnitude": np.asarray(values["magnitude_mismatch"], float)}
    for ax, row in zip(grid[:, 0], (one, two, "mismatch")):
        ax.set_ylabel(row, fontsize="small")
    for col, (name, unit, cmap) in enumerate((("phase", label, "RdBu_r"), ("magnitude", "", "viridis"))):
        up_ax, lo_ax, both = grid[:, col]
        right = charts[col]
        if name == "phase":
            lim = max(np.nanmax(np.abs(m)) for m in maps[name] + [mismatch[name]]) or 1.0
            lo_v, hi_v = -lim, lim
        else:
            lo_v = min(np.nanmin(m) for m in maps[name])
            hi_v = max(np.nanmax(m) for m in maps[name])
            if hi_v - lo_v < 1e-6:
                lo_v, hi_v = lo_v - 0.5, hi_v + 0.5
        for ax, m in ((up_ax, maps[name][0]), (lo_ax, maps[name][1])):
            im = ax.imshow(m, cmap=cmap, vmin=lo_v, vmax=hi_v)
        up_ax.set_title(name + (f" ({unit})" if unit else ""), fontsize="small")
        # the phase's mismatch on the arms' own scale, so that what is left reads against what each arm has,
        # one bar for the column; the magnitude's is about zero, the arms' about one, so it has its own
        if name == "phase":
            bar(both.imshow(mismatch[name], cmap=cmap, vmin=lo_v, vmax=hi_v), both)
        else:
            r = np.nanmax(np.abs(mismatch[name])) or 1.0
            bar(im, lo_ax)
            bar(both.imshow(mismatch[name], cmap="RdBu_r", vmin=-r, vmax=r), both)
        both.set_title(f"{one} + {two}(−k)" if name == "phase" else f"{one} − {two}(−k)", fontsize="x-small")
        for ax in (up_ax, lo_ax, both):
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
        modes = [int(j) for j in values[f"{name}_modes"]]
        scale = factor if name == "phase" else 1.0
        up = np.asarray(values[f"{name}_{one}"], float) * scale
        lo = np.asarray(values[f"{name}_{two}"], float) * scale
        if len(modes) == 0:
            right.set_axis_off()
            right.text(0.5, 0.5, f"no {name} modes learnt", ha="center", va="center", fontsize="small")
            continue
        x = np.arange(len(modes))
        families = [zernike_family(j) for j in modes]
        colours = [FAMILY_COLOURS.get(f, OTHER) for f in families]
        left_over = values[f"{name}_mismatch_coefficients"]
        # the arms told apart by fill, the aberration by colour: the first solid, the second hatched, the mismatch pale
        right.bar(x - 0.27, up, 0.27, color=colours)
        right.bar(x, lo, 0.27, color="white", edgecolor=colours, hatch="////", lw=0.8)
        right.bar(x + 0.27, [left_over[j] * scale for j in modes], 0.27, color=colours, alpha=0.35)
        right.set_xticks(x)
        right.set_xticklabels([f"{zernike_name(j)}\n{j}" for j in modes], fontsize="x-small", rotation=90)
        for tick, f in zip(right.get_xticklabels(), families):
            if f is not None:
                tick.set_color(FAMILY_COLOURS[f])
                tick.set_fontweight("bold")
        right.axhline(0, color="0.5", lw=0.6)
        right.set_ylabel(f"{name}{f' ({unit})' if unit else ''}", fontsize="small")
        if col == 0:
            right.set_title("Zernike coefficients", fontsize="small")
            handles = [Patch(color="0.45", label=one),
                       Patch(facecolor="white", edgecolor="0.45", hatch="////", label=two),
                       Patch(color="0.45", alpha=0.35, label="mismatch")]
            handles += [Patch(color=c, label=f) for f, c in FAMILY_COLOURS.items()
                        if any(f in (zernike_family(j) for j in values[f"{w}_modes"]) for w in ("phase", "magnitude"))]
            right.legend(handles=handles, fontsize="x-small", frameon=False, ncols=2)
    return ("each objective's pupil as learnt, phase and magnitude, and what is left of them together: the "
            f"{two} pupil turned through the centre, as it sees the emitter from the other side, added to "
            f"the {one} one (its magnitude subtracted) -- zero where the two arms make the same PSF.  The "
            "deformable mirrors' astigmatism shows with opposite signs and cancels there.  The key "
            "aberrations in colour: astigmatism, coma and spherical")


def stack_views(beads: FourPiBeads, images: Optional[dict], excluded=()):
    """`model_views.ModelViews` of the beads for the stack browser: a row per channel, the frames as
    recorded (slice by slice, each mirror step in turn), each bead on its own -- 4Pi beads are not
    averaged, each sits at its own phase -- with the model's images where there are any."""
    from .model_views import ModelViews
    E, C, J, M, Y, X = beads.data.shape
    frames = lambda a: [a[c].reshape(J * M, Y, X).astype(float) for c in range(C)]   # noqa: E731
    shown = {}
    for e in range(E):
        model = None
        if images is not None and e in images["used"]:
            model = frames(images["model"][images["used"].index(e)])
        shown[e] = (frames(beads.data[e]), model)
    first = images["used"][0] if images is not None and images["used"] else 0
    data, model = shown[first]
    views = ModelViews(data, model if model is not None else [], np.repeat(beads.z_nm, M),
                       [f"channel {c + 1}" for c in range(C)], averaged=False)
    views.beads = {e: (d, m if m is not None else []) for e, (d, m) in shown.items()}
    views.states = {e: "excluded" if e in set(excluded) else "used" for e in range(E)}
    return views
