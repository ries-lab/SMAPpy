"""Native HDF5 and SMAP ``*_3Dcal.mat`` cubic-spline PSF calibration files.

This is the one module that has to understand MATLAB's array conventions.
Everything downstream works in a single, explicit convention:

* images are ``(y, x)`` C-contiguous, as they come out of a TIFF reader
* the spline coefficient array is stored as ``(64, nz, ny, nx)`` C-contiguous,
  so the flat index used by the fitter is ``((i*nz + z)*ny + y)*nx + x``
* fit parameters are ordered ``(x, y, photons, background, z)``

In the MATLAB fitter the equivalent array is ``(n1, n2, nz, 64)`` in
column-major order and the first axis -- called ``spline_xsize`` in the C
sources -- is the *first image axis*, i.e. rows, i.e. ``y``.  That is why
MATLAB's ``P(:,1)`` is y and ``P(:,2)`` is x.  We swap the two spatial axes
once, here, so that the rest of the code can call x "x".

The 64 coefficients per grid point are ordered ``i = 16*pz + 4*py + px``
(powers of the z, y, x fractional offsets), matching ``kernel_computeDelta3D``
in ``CPUsplineLib.cpp``; that ordering is preserved by the axis swap because
we swap the corresponding coefficient axes too.

SMAP builds a spline from bead images it has flipped in x when they were
taken with EM gain (``readbeadimages``; its loader flips the data the same
way).  SMAPpy never flips the data, so such a spline is turned into the
camera's orientation here, on load (`_unmirror_x`), and nothing downstream --
the fitter, the simulator, a saved ``.h5`` -- knows that mirroring exists.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field, replace
from functools import lru_cache
from math import comb
from pathlib import Path
from typing import Optional

import numpy as np
import scipy.io


@dataclass
class SplineCalibration:
    """A cubic-spline PSF model in the layout consumed by the SMAPpy fitter."""

    coeff: np.ndarray  # (64, nz, ny, nx) float32, C-contiguous
    dz: float  # z spacing of the calibration stack, nm
    z0: float  # index of the focal plane in the spline z grid
    x0: Optional[float] = None  # lateral centre of the calibration ROI, pixels
    psf: Optional[np.ndarray] = None  # (nz, ny, nx) averaged bead stack, if present
    em_on: Optional[bool] = None  # EM gain used for the bead stack
    pixelsize_um: Optional[np.ndarray] = None
    source: Optional[Path] = None
    parameters: dict = field(default_factory=dict)  # raw calibration parameters
    # a field-dependent calibration: the splines of a grid over the chip (`smappy.field_splines`); then
    # ``coeff`` is the spline at the grid's centre, what a reader that ignores the field fits with
    field_splines: Optional[object] = None

    @property
    def shape(self) -> tuple:
        """Spatial shape of the spline grid, ``(nz, ny, nx)``."""
        return self.coeff.shape[1:]

    def z_index_to_nm(self, z_index: np.ndarray) -> np.ndarray:
        """Convert a spline z index to nm relative to the focal plane."""
        return -(np.asarray(z_index) - self.z0) * self.dz

    def z_nm_to_index(self, z_nm: np.ndarray) -> np.ndarray:
        return -np.asarray(z_nm) / self.dz + self.z0


def _as_struct(obj):
    """Unwrap the 0-d object arrays scipy hands back for MATLAB structs."""
    while isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
        obj = obj.item()
    return obj


def _first(obj):
    """First element of a MATLAB struct array (SXY may be 2-D for spatial cal)."""
    if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size > 1:
        raise NotImplementedError(
            f"spatially varying calibration with {obj.shape} entries is not "
            "supported; only single-channel, single-region calibrations are"
        )
    return _as_struct(obj)


def _to_scalar(v, default=None):
    if v is None:
        return default
    v = np.asarray(v)
    return default if v.size == 0 else v.reshape(-1)[0]


def load_spline_calibration(path) -> SplineCalibration:
    """Load a native SMAPpy HDF5 calibration or SMAP MATLAB v7 calibration.

    What comes back is always in the camera's orientation: a SMAP spline of
    x-mirrored beads is converted (`_unmirror_x`).  Converting a ``_3dcal.mat``
    to ``.h5`` is therefore ``save_spline_calibration(h5,
    load_spline_calibration(mat))``.
    """
    path = Path(path)
    import h5py
    if h5py.is_hdf5(path):
        return _load_native_calibration(path)
    mat = scipy.io.loadmat(path, struct_as_record=False, squeeze_me=True)

    params = mat.get("parameters")
    if "SXY" in mat:
        entry = _first(mat["SXY"])
        cspline = _as_struct(entry.cspline)
        psf = getattr(entry, "PSF", None)
        em_on = _to_scalar(getattr(entry, "EMon", None))
    elif "cspline" in mat:
        # older flat layout written by calibrate3D_g for single-region fits
        entry = None
        cspline = _as_struct(mat["cspline"])
        psf = mat.get("PSF")
        em_on = None
    else:
        raise ValueError(f"{path.name}: no 'SXY' or 'cspline' found; not a 3D "
                         "calibration file")

    par = {}
    if params is not None:
        params = _as_struct(params)
        for name in getattr(params, "_fieldnames", []):
            par[name] = getattr(params, name)
    return smap_spline(cspline, psf, em_on, par, path)


def smap_spline(cspline, psf, em_on, par: dict, path) -> SplineCalibration:
    """One spline of a SMAP ``_3dcal.mat``, in the camera's orientation: ``cspline`` an ``SXY``
    entry's (or the flat layout's), ``psf`` its averaged bead stack, ``em_on`` its ``EMon``, ``par``
    the calibrator's parameters.  `load_spline_calibration` reads the first entry with it, and
    `calibrate.smap_dual` both entries of a two-channel calibration."""
    path = Path(path)
    coeff = _as_struct(cspline.coeff)
    if isinstance(coeff, np.ndarray) and coeff.dtype == object:
        coeff = coeff.flat[0]  # cell array: single channel -> first cell
    coeff = np.asarray(coeff, dtype=np.float32)
    if coeff.ndim != 4 or coeff.shape[3] != 64:
        raise ValueError(f"{path.name}: unexpected coefficient shape "
                         f"{coeff.shape}, expected (n1, n2, nz, 64)")

    coeff = _matlab_coeff_to_c(coeff)

    if psf is not None:
        psf = np.asarray(psf, dtype=np.float32)
        if psf.ndim == 3:
            psf = np.ascontiguousarray(psf.transpose(2, 0, 1))  # -> (nz, ny, nx)
        else:
            psf = None

    flipped = _smap_flipped(_to_scalar(par.get("emmirror")), em_on, path)
    pixelsize = par.get("pixelsize")
    if pixelsize is not None:
        pixelsize = np.asarray(_as_struct(np.asarray(pixelsize).reshape(-1)[0]
                                          if np.asarray(pixelsize).dtype == object
                                          else pixelsize), dtype=float).reshape(-1)

    cal = SplineCalibration(
        coeff=coeff,
        dz=float(_to_scalar(cspline.dz)),
        z0=float(_to_scalar(cspline.z0)),
        x0=_maybe_float(_to_scalar(getattr(cspline, "x0", None))),
        psf=psf,
        em_on=None if em_on is None else bool(em_on),
        pixelsize_um=pixelsize,
        source=path,
        parameters=par,
    )
    return _unmirror_x(cal) if flipped else cal


def _smap_flipped(emmirror, em_on, path) -> bool:
    """Whether SMAP flipped the bead images in x before building the spline.

    OWNER: CHECK ON A REAL FILE (tests/test_calibration.py,
    ``test_smaps_mirror_flag_and_its_record_of_the_flip_agree``, runs with
    SMAPPY_TEST_CAL).  This is read from SMAP's code; no real file was at hand.

    ``parameters.emmirror`` is the calibrator's popup, not the flip:
    1 "EM gain and mirror from metadata", 2 "no mirror", 3 "EM gain used
    (mirrored)", and 0 when the field was never set.  ``readbeadimages``
    flips for 3 always and for 1 only if the file's metadata says EM on; 0
    and 2 do nothing.  What it did comes back as ``isem``, which
    ``calibrate3D_g`` saves as ``SXY.EMon`` -- so ``EMon`` is SMAP's own
    record of the flip, and it decides.  (Until this was read, ``emmirror``
    was taken as a bool, so a file saved with "no mirror", 2, was flipped.)
    Without ``EMon`` (the older flat layout) only ``emmirror`` is left: 1 was
    the old checkbox "EM gain used (mirrored)" before the popup, so 1 and 3
    flip.  Without ``emmirror`` the file did not come from SMAP's bead
    calibrator, and nothing says it was flipped.
    """
    if emmirror is None:
        return False
    emmirror = int(emmirror)
    if em_on is None:
        return emmirror in (1, 3)
    flipped = bool(em_on)
    if (emmirror in (0, 2) and flipped) or (emmirror == 3 and not flipped):
        warnings.warn(
            f"{Path(path).name}: emmirror={emmirror} but EMon={int(flipped)}; "
            f"taking EMon, SMAP's record of the flip, so the spline is "
            f"{'' if flipped else 'not '}x-flipped", stacklevel=3)
    return flipped


# T[q, p] = (-1)^q C(p, q): sum_p a_p (1 - t)^p = sum_q (T a)_q t^q
_REFLECT = np.array([[(-1) ** q * comb(p, q) for p in range(4)] for q in range(4)])


def _unmirror_x(cal: SplineCalibration,
                note: str = "x-flipped on load: SMAP built this spline from x-mirrored beads") -> SplineCalibration:
    """The same calibration in the camera's orientation: S'(u) = S(nx - u).

    The fitter samples ROI pixel j of an emitter at x at u = j - x + c + off
    on the spline's x axis, with c = (R-1)/2 and off = floor((nx+1-R)/2).  A
    spline of mirrored beads was fitted to the ROI flipped (j -> R-1-j,
    x -> R-1-x), i.e. sampled at x - j + c + off, which is nx - u whenever
    nx + 1 - R is even.  So S' is S reflected about the middle of its grid,
    nx/2: x cell k of S' is
    cell nx-1-k of S run backwards, t -> 1 - t, and each cell's cubic in x
    is re-expanded, b_q = (-1)^q sum_{p>=q} C(p, q) a_p on the px digit of
    16*pz + 4*py + px (z and y are untouched).  Flipping the signs of the odd
    terms alone is not this: (1 - t)^p is not (-t)^p.

    The ROI is always odd, so an odd nx makes nx + 1 - R odd and the fitter's
    offset one short; one more cell, a copy of the new last one, gives it
    floor((nx+2-R)/2) = off + 1, the one needed, and a sample clamped past
    that edge still meets the cell the flipped path clamped to.  Measured on
    synthetic splines: the model equals the flipped path to float32 rounding,
    and fits to the size of a one-ulp change in the coefficients
    (tests/test_unmirror.py).
    """
    _, nz, ny, nx = cal.coeff.shape
    c = cal.coeff.astype(np.float64).reshape(4, 4, 4, nz, ny, nx)  # pz,py,px,z,y,x
    c = np.einsum('qp,abpzyx->abqzyx', _REFLECT, c)[..., ::-1]
    # a native file's PSF is the spline's knots, nx+1 across; a SMAP file's is
    # its averaged bead stack, mirrored like the spline but of its own size
    psf = None if cal.psf is None else cal.psf[..., ::-1]
    if nx % 2:
        c = np.concatenate([c, c[..., -1:]], axis=-1)
        if psf is not None and psf.shape[-1] == nx + 1:
            psf = np.concatenate([psf, psf[..., -1:]], axis=-1)
    return replace(
        cal, coeff=np.ascontiguousarray(c.reshape(64, nz, ny, -1), np.float32),
        psf=None if psf is None else np.ascontiguousarray(psf),
        x0=None if cal.x0 is None else nx - cal.x0,
        parameters={**cal.parameters, "smappy_conversion": note})


def _maybe_float(v):
    return None if v is None else float(v)


def _matlab_coeff_to_c(coeff: np.ndarray) -> np.ndarray:
    """``(n1, n2, nz, 64)`` MATLAB order -> ``(64, nz, ny, nx)`` C order.

    MATLAB's first spatial axis is the image row axis (y), so the two spatial
    axes are swapped.  The 64 coefficients are indexed ``16*pz + 4*p1 + p2``
    where ``p1`` belongs to the first spatial axis; swapping the spatial axes
    therefore requires swapping the ``p1``/``p2`` digits of that index as well.
    """
    n1, n2, nz, _ = coeff.shape
    # (n1, n2, nz, 64) -> (64, nz, n1, n2), with n1 = y, n2 = x
    out = np.ascontiguousarray(coeff.transpose(3, 2, 0, 1))
    # reorder the coefficient axis: i = 16*pz + 4*py + px, with py from axis n1
    idx = np.arange(64)
    pz, p1, p2 = idx // 16, (idx // 4) % 4, idx % 4
    out = out[16 * pz + 4 * p2 + p1]
    return np.ascontiguousarray(out, dtype=np.float32)


def compute_delta3d(dx: float, dy: float, dz: float) -> np.ndarray:
    """The 64 monomials ``dz**pz * dy**py * dx**px``, ordered as the coefficients.

    Mirrors ``kernel_computeDelta3D``; ``px`` is the fastest-varying digit.
    """
    powers = np.arange(4)
    cz = np.asarray(dz, dtype=np.float64) ** powers
    cy = np.asarray(dy, dtype=np.float64) ** powers
    cx = np.asarray(dx, dtype=np.float64) ** powers
    return (cz[:, None, None] * cy[None, :, None] * cx[None, None, :]).reshape(64)


def evaluate_spline(cal: SplineCalibration, x: float, y: float, z: float,
                    roisize: int) -> np.ndarray:
    """Render the normalized PSF model into a ``(roisize, roisize)`` image.

    ``x``/``y`` are the emitter position in ROI pixel coordinates and ``z`` is
    in spline index units.  This reproduces the model evaluation of
    ``kernel_splineMLEFit_z_EMCCD`` and exists so the loaded coefficients can be
    checked against the bead stack stored in the same file.
    """
    _, nz, ny, nx = cal.coeff.shape

    xc = -((x - roisize / 2) + 0.5)
    yc = -((y - roisize / 2) + 0.5)
    xstart, ystart, zstart = int(np.floor(xc)), int(np.floor(yc)), int(np.floor(z))
    delta = compute_delta3d(xc - xstart, yc - ystart, z - zstart)

    # SMAP centres the (smaller) ROI inside the (larger) spline grid
    off_x = int(np.floor((nx + 1 - roisize) / 2))
    off_y = int(np.floor((ny + 1 - roisize) / 2))

    ix = np.clip(np.arange(roisize) + xstart + off_x, 0, nx - 1)
    iy = np.clip(np.arange(roisize) + ystart + off_y, 0, ny - 1)
    iz = int(np.clip(zstart, 0, nz - 1))

    block = cal.coeff[:, iz][:, iy[:, None], ix[None, :]]  # (64, roisize, roisize)
    return np.tensordot(delta.astype(np.float32), block, axes=(0, 0))


def keep_microscope(cal, camera) -> None:
    """Record the beads' microscope -- its devices' states -- with a calibration made from them
    (``parameters["microscope"]``, saved with it), so a fit can tell data taken another way."""
    scope = getattr(camera, "microscope", None)
    if scope:
        cal.parameters["microscope"] = dict(scope)


def keep_microscope_in(path, scope: Optional[dict]) -> bool:
    """Write the beads' microscope (``scope``, a `MicroscopeResolution.summary`) into the calibration
    saved at ``path``, a spline's, a dual colour's or a 4Pi model: a bead average and a 4Pi model are
    saved without it, and nothing could then tell a movie taken with the devices set otherwise.  False
    where there is nothing to keep or no place for it (a ``.mat``); never a failure of the calibration."""
    import h5py
    if not scope or not scope.get("name") or Path(path).suffix.lower() == ".mat":
        return False
    kept = False
    try:
        with h5py.File(path, "a") as f:
            for group in (f, f.get("main")):
                if group is None or "parameters_json" not in group:
                    continue
                parameters = dict(json.loads(group["parameters_json"][()]), microscope=dict(scope))
                del group["parameters_json"]
                group.create_dataset("parameters_json", data=json.dumps(parameters))
                kept = True
    except (OSError, ValueError) as error:
        print(f"the microscope could not be kept in {Path(path).name}: {error}")
        return False
    return kept


def recorded_microscope(path) -> Optional[dict]:
    """The microscope a calibration's beads were taken on, as its file keeps it (or the calibration
    inside a fitted file): read without the spline, and once per change of the file, since a form asks
    with every change.  None where it says nothing."""
    try:
        return _microscope_at(str(path), Path(path).stat().st_mtime)
    except OSError:
        return None


@lru_cache(maxsize=32)
def _microscope_at(path: str, stamp: float) -> Optional[dict]:
    import h5py
    try:
        with h5py.File(path, "r") as root:
            f = root.get("calibration") if root.attrs.get("format") == "smappy-localizations" else root
            for group in (f, f.get("main") if f is not None else None):
                if group is not None and "parameters_json" in group:
                    found = json.loads(group["parameters_json"][()]).get("microscope")
                    if found:
                        return found
    except Exception:
        return None
    return None


def microscope_differences(cal_scope: Optional[dict], data_scope: Optional[dict]) -> list:
    """How the beads' microscope and the data's differ, in words: another microscope, or a device
    the PSF follows (the 3D lens, a filter) in another state.  Empty when either is unknown."""
    if not cal_scope or not data_scope:
        return []
    if cal_scope.get("name") != data_scope.get("name"):
        return [f"the beads were taken on {cal_scope.get('name')}, the data on {data_scope.get('name')}"]
    from ..microscope_db import device_differences
    return [f"{device}: {a} for the beads, {b} for the data" + (f" ({detail})" if detail else "")
            for device, a, b, detail in device_differences(cal_scope, data_scope,
                                                           cal_scope.get("followed") or [])
            if a is not None and b is not None]


def warn_on_microscope_mismatch(cal, data_scope: Optional[dict]) -> None:
    """Warn if the calibration's beads were taken with the microscope set otherwise than the data:
    a model of an astigmatic PSF does not describe data taken with the cylindrical lens out."""
    found = microscope_differences((getattr(cal, "parameters", None) or {}).get("microscope"), data_scope)
    if found:
        warnings.warn("the calibration does not match the data's microscope: " + "; ".join(found)
                      + ".  Use beads taken as the data were.", stacklevel=2)


def matched_to_em(cal: SplineCalibration, data_em_on: Optional[bool]) -> SplineCalibration:
    """``cal`` in the orientation of data taken with EM gain ``data_em_on``: mirrored in x when its beads
    were taken the other way, as the DECODE fitter flips its frames (`fit_decode._mirrored`).

    An EM register reads the chip out mirrored, so beads taken with the conventional amplifier and data
    with EM gain (the DECODE example package's) are mirrors of each other.  The spline is reflected
    exactly (`_unmirror_x`), not fitted again, and says so with a warning the fit shows.  Unknown on
    either side, nothing is changed.  A field-dependent calibration is only warned about: mirroring its
    grid of splines needs the chip's width, which a calibration does not know."""
    if cal.em_on is None or data_em_on is None or bool(cal.em_on) == bool(data_em_on):
        return cal
    if getattr(cal, "field_splines", None) is not None:
        warn_on_em_mismatch(cal, data_em_on)
        return cal
    out = _unmirror_x(cal, f"x-flipped for the fit: beads with EM gain {'on' if cal.em_on else 'off'}, "
                           f"data with it {'on' if data_em_on else 'off'}")
    out.em_on = bool(data_em_on)
    warnings.warn(
        f"EM gain mismatch: the calibration's beads were taken with EM gain {'on' if cal.em_on else 'off'}, "
        f"the data with it {'on' if data_em_on else 'off'}; the PSF is mirrored in x to match the data",
        stacklevel=2)
    return out


def warn_on_em_mismatch(cal: SplineCalibration, data_em_on: Optional[bool]) -> None:
    """Warn if bead calibration and data were taken with different EM settings."""
    if cal.em_on is None or data_em_on is None:
        return
    if bool(cal.em_on) != bool(data_em_on):
        warnings.warn(
            f"EM gain mismatch: calibration was acquired with EM "
            f"{'on' if cal.em_on else 'off'} but the data with EM "
            f"{'on' if data_em_on else 'off'}. The PSF model may be mirrored "
            "relative to the data. Acquire both with the same EM setting.",
            stacklevel=2,
        )


def _validate_native_calibration(cal):
    c = np.asarray(cal.coeff)
    if c.ndim != 4 or c.shape[0] != 64 or min(c.shape[1:]) < 3 or not np.isfinite(c).all():
        raise ValueError('invalid spline coefficient array: expected finite (64,nz,ny,nx)')
    if not np.isfinite(cal.dz) or cal.dz <= 0:
        raise ValueError('calibration dz must be positive and finite')
    # z0 may lie outside the grid: a spline drawn for a focus deep in the sample (`calibrate.depth`) has z0 at
    # the coverslip, its planes about the plane in focus far above it, and fits as well (emitter = -(i - z0) dz);
    # refusing it ended an in situ run that could not keep its model (M2 sun1, focus ~1 um)
    if not np.isfinite(cal.z0):
        raise ValueError('calibration z0 must be finite')
    if cal.psf is not None:
        if cal.psf.shape != tuple(n+1 for n in c.shape[1:]) or not np.isfinite(cal.psf).all():
            raise ValueError('native PSF must contain the finite spline knots, shape (nz+1,ny+1,nx+1)')


def save_spline_calibration(path, cal, diagnostics=None, overwrite=False):
    """Save native HDF5, atomically; default refuses an existing destination.

    Arrays stay in fitter order. JSON records carry settings and acquisition
    provenance without Python pickles or MATLAB-specific structures.
    """
    import os
    import tempfile
    import h5py
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(path)
    fd, tmp = tempfile.mkstemp(prefix='.'+path.name, suffix='.tmp', dir=path.parent)
    os.close(fd)
    try:
        with h5py.File(tmp, 'w') as f:
            write_native(f, cal, diagnostics or {})
        if overwrite:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)  # no overwrite race with another writer
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


#: how close the knots' spline must come to the stored coefficients, of their largest, for the knots to stand
#: for them (`knots_rebuild`): float32 rounding -- coefficients computed from float64 knots and the float32 knots
#: stored -- leaves 1e-6 of it on dual calibrations (`calibrate.dual`) and 1e-12 on in situ ones; anything
#: fitted otherwise (SMAP's, a smoothed spline) differs by percent
KNOTS_TOLERANCE = 1e-5


def knots_rebuild(coeff, psf) -> bool:
    """Whether ``coeff`` is what `calibrate.core.spline_coefficients` makes of the knots ``psf``, within
    float32 rounding (`KNOTS_TOLERANCE`): then the knots alone are the spline, 1/64 of its size (a
    localization file's copy, `io.embedded`).  Checked, never assumed."""
    if psf is None or psf.shape != tuple(n + 1 for n in coeff.shape[1:]):
        return False
    from ..calibrate.core import spline_coefficients
    try:
        rebuilt = spline_coefficients(psf)
    except ValueError:
        return False
    scale = float(np.abs(coeff).max())
    return bool(np.abs(rebuilt - coeff).max() <= KNOTS_TOLERANCE * scale) if scale > 0 else not rebuilt.any()


def spline_knots(coeff) -> np.ndarray:
    """The knots ``(nz+1, ny+1, nx+1)`` of the spline with coefficients ``coeff`` ``(64, nz, ny, nx)``: its
    values on the grid -- each cell's constant term, and on the far faces the last cell at its far end, the sum
    of its coefficients along that axis -- one axis at a time.  `calibrate.core.spline_coefficients` of them
    gives ``coeff`` back where it was made that way."""
    nz, ny, nx = coeff.shape[1:]
    c = np.asarray(coeff, np.float64).reshape(4, 4, 4, nz, ny, nx)          # [pz, py, px, z, y, x]
    along_x = np.concatenate([c[:, :, 0], c[:, :, :, :, :, -1:].sum(axis=2)], axis=-1)
    along_y = np.concatenate([along_x[:, 0], along_x[:, :, :, -1:, :].sum(axis=1)], axis=-2)
    knots = np.concatenate([along_y[0], along_y[:, -1:].sum(axis=0)], axis=0)
    return knots.astype(np.float32)


def field_splines_of(group):
    """A calibration group's field-dependent node splines (`write_field_splines`), or None: stored as
    coefficients, or as each node's knots (a localization file's copy, `io.embedded`) and splined again."""
    if 'field' not in group:
        return None
    from ..field_splines import FieldSplines
    g = group['field']
    if 'coeff' in g:
        coeff = g['coeff'][...]
    else:
        from ..calibrate.core import spline_coefficients
        coeff = np.stack([spline_coefficients(k) for k in g['knots'][...]])
    return FieldSplines(coeff, g['xs'][...], g['ys'][...])


def write_native(group, cal, diagnostics=None, knots_only=False):
    """``cal`` into the open HDF5 ``group`` (a file's root, or a localization file's calibration group,
    `io.embedded`) in the native layout.  ``knots_only``: the coefficients left out where the knots rebuild
    them exactly (`knots_rebuild`), which `read_native` then does."""
    import json
    if cal.psf is not None and cal.psf.shape != tuple(n + 1 for n in cal.coeff.shape[1:]):
        # a SMAP file's PSF is its averaged bead stack, not this spline's
        # knots, and the format holds only the knots
        cal = replace(cal, psf=None)
    _validate_native_calibration(cal)
    group.attrs.update(format='smappy-spline-calibration', version=1,
                       coefficient_order='64,z,y,x;16*pz+4*py+px',
                       lateral_unit='pixel', axial_unit='nm',
                       dz=cal.dz, z0=cal.z0)
    if cal.x0 is not None:
        group.attrs['x0'] = cal.x0
    if cal.em_on is not None:
        group.attrs['em_on'] = bool(cal.em_on)
    if knots_only and knots_rebuild(cal.coeff, cal.psf):
        group.attrs['coeff_from'] = 'psf'
    else:
        group.create_dataset('coeff', data=cal.coeff, compression='gzip')
    if cal.psf is not None:
        group.create_dataset('psf', data=cal.psf, compression='gzip')
    group.create_dataset('parameters_json',
                         data=json.dumps(cal.parameters, default=_jsonable))
    fs = getattr(cal, 'field_splines', None)
    if fs is not None:
        # optional, so the version stays: a reader that does not know it fits with ``coeff``,
        # the grid's centre, as with any calibration of one spline
        write_field_splines(group, fs)
    if diagnostics is not None:      # a file always has the group, empty or not
        g = group.create_group('diagnostics')
        for key, value in diagnostics.items():
            if key.endswith('_json'):
                g.create_dataset(key, data=json.dumps(value))
            else:
                a = np.asarray(value)
                g.create_dataset(key, data=a, compression='gzip' if a.ndim else None)


def coefficients_of(group) -> np.ndarray:
    """A native spline's coefficients from ``group``: stored, or rebuilt from its knots (`write_native`)."""
    if 'coeff' in group:
        return np.ascontiguousarray(group['coeff'][...], dtype=np.float32)
    if group.attrs.get('coeff_from') == 'psf' and 'psf' in group:
        from ..calibrate.core import spline_coefficients
        return spline_coefficients(group['psf'][...])
    raise ValueError('calibration has neither coefficients nor the knots they are made from')


def write_field_splines(group, fs) -> None:
    """A field-dependent calibration's node splines ``fs`` into ``group``'s ``field`` (a single calibration's
    file, and each channel of a dual one, `calibrate.dual`)."""
    g = group.create_group('field')
    # half precision on disk, read back as float32: fits move by at most 0.06 nm in z and xy
    # (noise-free spots over Zenodo's field, docs/uipsf/field-dependence.md §12), and a 13 × 13
    # grid's file halves.  Only for coefficients of a normalised PSF, whose largest is ~0.01-1:
    # far from float16's range at either end
    big = float(np.abs(fs.coeff).max()) if fs.coeff.size else 0.0
    half = 1e-3 < big < 1e3
    g.create_dataset('coeff', data=fs.coeff.astype(np.float16) if half else fs.coeff,
                     compression='gzip')
    g.create_dataset('xs', data=fs.xs)
    g.create_dataset('ys', data=fs.ys)


def _jsonable(value):
    """What ``json`` cannot write of a SMAP file's parameters: arrays, structs."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "_fieldnames"):  # a MATLAB struct, as scipy reads it
        return {name: getattr(value, name) for name in value._fieldnames}
    return str(value)


def _load_native_calibration(path):
    import h5py
    with h5py.File(path, 'r') as f:
        if f.attrs.get('format') == 'smappy-localizations':
            from .embedded import calibration_group
            f = calibration_group(f, path)
        return read_native(f, Path(path))


def read_native(f, source):
    """A native spline calibration from the open HDF5 group ``f`` (a file's root, or a localization file's
    copy, `io.embedded`); ``source`` is the file it is in."""
    import json
    if f.attrs.get('format') == 'smappy-dual-color-calibration':
        raise ValueError('Dual-color calibration: use load_dual_color_calibration() and select .main or .secondary')
    if f.attrs.get('format') != 'smappy-spline-calibration' or f.attrs.get('version') != 1:
        raise ValueError(f'{source}: unsupported HDF5 calibration format/version')
    if f.attrs.get('coefficient_order') != '64,z,y,x;16*pz+4*py+px':
        raise ValueError('unsupported calibration coefficient convention')
    if f.attrs.get('lateral_unit') != 'pixel' or f.attrs.get('axial_unit') != 'nm':
        raise ValueError('unsupported calibration coordinate units')
    cal = SplineCalibration(
        coeff=coefficients_of(f),
        dz=float(f.attrs['dz']), z0=float(f.attrs['z0']),
        x0=f.attrs.get('x0'), psf=f['psf'][...] if 'psf' in f else None,
        source=Path(source),
        em_on=bool(f.attrs['em_on']) if 'em_on' in f.attrs else None,
        parameters=json.loads(f['parameters_json'][()]))
    cal.field_splines = field_splines_of(f)
    # written by versions that kept a mirrored spline as it was
    mirrored = bool(f.attrs.get('em_mirror', False))
    _validate_native_calibration(cal)
    return _unmirror_x(cal) if mirrored else cal


def light_at_focus(calibration) -> float:
    """A spline's PSF summed over its pixels at focus (its z0), the mean of the planes 2 either side: what
    one fitted photon of a channel is where its PSF carries the beads' split (`psf.signal_integral`).
    Here, not in `psf`, so that the training on a host without SMAPpy's compiled fitter can take it
    (`netfit.fit_two.biplane_total`)."""
    psf = np.asarray(calibration.psf, float)
    z = min(max(round(float(calibration.z0)), 0), psf.shape[0] - 1)     # z0 may lie outside (a deep focus)
    value = float(psf[max(z - 2, 0):z + 3].sum(axis=(1, 2)).mean())
    return value if np.isfinite(value) and value > 0 else 1.0
