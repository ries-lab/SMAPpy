"""A scanned beam's model file: a bead scan's fit (`workflows.scan_beads`) as uipsf's model file, version 8
(`model_file`, docs/uipsf/scanned-psfs.md §8a step 6).

One family with the widefield model files -- the same ``format``, ``version`` and ``conventions`` attributes
at the root -- told apart by ``modality = "scanned beam"`` (`MODALITY`), so that a PSF reader
(`model_file.load_model`, `has_model`) refuses it instead of taking a beam for a camera's PSF.

**Layout**, from the root:

- ``/model``: ``config`` (JSON): the description -- ``options``, the fit's `ScanOptions` (the optics: NA,
  indices, wavelengths, the iris, the SLM pattern, the retarder, the detector), and ``scan``, the planes' stage
  z, the scan's step, shape, SLM label and name -- enough for `scan_beads.model_for` to build the model again
  without the scan.  ``/model/params/<name>``: every parameter in physical units, as `fit_scan` hands them to the
  model (``iris.na``; ``pupil.phase`` in rad, Noll ``options.modes`` in order; centres in objective pupil radii;
  angles in rad; ``emitter.xyz`` in nm; ...).  ``/model/std/<name>``: their Poisson σ from the Hessian
  (`scan_beads.physical_std`), NaN where held.
- ``/fit``: ``result`` (JSON), the fit's row: its quality, the numbers in the microscope's units, the
  correlations.
- ``/field``, for readers without uipsf -- SimuFLUX in MATLAB through ``h5read``: the input field at the back
  aperture, ``Ex_re``, ``Ex_im``, ``Ey_re``, ``Ey_im`` [P, P] (HDF5 has no complex type MATLAB reads without
  help), on the axes ``na`` [P] (sin θ × n_imm: rows are y, columns x, as `optics.grid.PupilGrid` lays them) and
  ``pupil`` [P] (the same in objective pupil radii, 1 at the objective's NA), with the attributes
  ``wavelength_nm``, ``objective_na``, ``n_imm``, ``n_med``.  It is the objective's pupil with its
  aberrations, the iris, the input beam's fill and the SLM's pattern, times the polarisation's Jones vector:
  what the light is just before the objective focuses it, without the objective's apodisation and Fresnel
  factors, which a focusing code applies itself.  Scaled so that a flat beam has unit power over the
  aperture's area π in pupil-radius units.  **Leutenegger's library** (SimuFLUX's focusing) runs its pupil's x
  against uipsf's: its (x, y) at aperture radius r and polar angle p is this map at u = −x, v = y, with Ex and
  Ey as stored (`tests/uipsf_tests/test_excitation.py`'s oracle; its own E_z is n_imm too small).
- ``/focus``, optional: the excitation intensity a freely rotating dye absorbs, ``intensity`` [Z, Y, X] on the
  axes ``x_nm``, ``y_nm``, ``z_nm`` (z the height above the focus, the objective moved), per nm² of a flat
  beam's unit power (`ExcitationBeam.intensity`).  The beam alone: no detection, no pinhole, no bead.

The scan itself is not stored, as the widefield file stores no stacks.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from dataclasses import field as _field

import h5py
import numpy as np
import torch

from .model_file import CONVENTIONS, FORMAT, VERSION, _json, _read

MODALITY = "scanned beam"
#: the focal intensity's default grid: ``(n_xy, step_xy_nm, n_z, step_z_nm)``, ±750 nm by ±1.5 µm
FOCUS_GRID = (61, 25.0, 61, 50.0)


def _options_dict(options) -> dict:
    out = dataclasses.asdict(options)
    out["modes"], out["hold"] = list(options.modes), list(options.hold)
    return out


def _options_from(values: dict):
    from ..workflows.scan_beads import ScanOptions
    known = {f.name for f in dataclasses.fields(ScanOptions)}
    values = {k: v for k, v in values.items() if k in known}
    values["modes"] = tuple(int(m) for m in values.get("modes", ()))
    values["hold"] = tuple(values.get("hold", ()))
    return ScanOptions(**values)


def input_field(fit) -> tuple[np.ndarray, np.ndarray, object]:
    """(Ex, Ey) [P, P] complex at the back aperture, and the pupil grid they are on (module docstring)."""
    beam = fit.psf.beam
    with torch.no_grad():
        a = beam.objective(fit.p) * beam.amplitude(fit.p)
        J = beam.jones(fit.p).expand(2, *a.shape)
        E = (a * J).cpu().numpy()
    return E[0], E[1], beam.grid


def focal_intensity(fit, grid=FOCUS_GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(intensity [Z, Y, X], xy axis nm, z axis nm): the excitation a freely rotating dye absorbs."""
    n, step, nz, zstep = grid
    xy = (np.arange(n) - (n - 1) / 2) * step
    z = (np.arange(nz) - (nz - 1) / 2) * zstep
    with torch.no_grad():
        intensity = fit.psf.beam.intensity(fit.p, (n, n), (step, step), z).cpu().numpy()
    return intensity, xy, z


def save_scanned_model(fit, path, focus: bool = True, focus_grid=FOCUS_GRID) -> None:
    """Write the `scan_beads.ScanFit` ``fit`` to ``path`` (module docstring for the layout)."""
    from .. import __version__
    from ..workflows.scan_beads import physical_std
    options = fit.options
    with h5py.File(path, "w") as f:
        f.attrs.update(format=FORMAT, version=VERSION, conventions=CONVENTIONS, uipsf=__version__,
                       modality=MODALITY)
        m = f.create_group("model")
        scan = dict(z_nm=[float(z) for z in fit.z_nm], step_nm=[float(s) / options.scale for s in fit.step_nm],
                    shape=list(fit.stack.shape), slm=fit.row.get("slm", ""), name=fit.row.get("file", ""))
        m.attrs["config"] = _json(dict(kind=MODALITY, options=_options_dict(options), scan=scan))
        pg, sg = m.create_group("params"), m.create_group("std")
        for name, t in fit.p.items():
            pg[name] = t.detach().cpu().double().numpy()
        for name, s in physical_std(fit.row, fit.p, fit.modes).items():
            sg[name] = s
        fg = f.create_group("fit")
        fg.attrs["result"] = _json(fit.row)
        Ex, Ey, grid = input_field(fit)
        c = (np.arange(grid.size) - (grid.size - 1) / 2) * 2 / grid.size
        o = grid.optics
        eg = f.create_group("field")
        for name, a in (("Ex_re", Ex.real), ("Ex_im", Ex.imag), ("Ey_re", Ey.real), ("Ey_im", Ey.imag)):
            eg[name] = a
        eg["na"] = c * o.NA
        eg["pupil"] = c * o.NA / options.na
        eg.attrs.update(wavelength_nm=float(o.wavelength_nm), objective_na=float(options.na), n_imm=float(o.n_imm),
                        n_med=float(o.n_med))
        if focus:
            intensity, xy, z = focal_intensity(fit, focus_grid)
            cg = f.create_group("focus")
            cg["intensity"] = intensity
            cg["x_nm"] = cg["y_nm"] = xy
            cg["z_nm"] = z


def is_scanned_model(path) -> bool:
    """Whether the HDF5 file at ``path`` is a scanned beam's model file."""
    try:
        with h5py.File(path, "r") as f:
            return f.attrs.get("format") == FORMAT and f.attrs.get("modality") == MODALITY
    except (OSError, ValueError):
        return False


@dataclass
class ScannedBeamModel:
    """A scanned beam's model file, read: the fit's options and scan description, its parameters and their σ,
    its result row, the stored input field and focus.  `fit` builds the model again; `beam` is its excitation
    beam, for fields and intensities anywhere (`ExcitationBeam.field`, `intensity`)."""
    options: object
    scan: dict
    params: dict
    std: dict
    row: dict
    field: dict = _field(default_factory=dict)
    focus: dict = _field(default_factory=dict)

    def fit(self, stack=None):
        """The model built again (`scan_beads.model_for`): a `ScanFit` whose ``mu`` is the scan's expectation.
        ``stack`` the scan, for residuals and the tilt of the data; without it zeros of the scan's shape."""
        from ..workflows.scan_beads import ScanData, model_for
        s = self.scan
        data = np.zeros(s["shape"]) if stack is None else np.asarray(stack, float)
        with np.errstate(invalid="ignore", divide="ignore"):  # zeros: the data's centroids are NaN, said so
            return model_for(ScanData(data, tuple(s["step_nm"]), np.asarray(s["z_nm"], float), s.get("slm", ""),
                                      s.get("name", "")), self.options, self.params)

    def beam(self):
        """The `ExcitationBeam` with these parameters: ``model.beam().intensity(model.params, ...)``."""
        return self.fit().psf.beam


def load_scanned_model(path) -> ScannedBeamModel:
    """The scanned beam's model file at ``path`` (`save_scanned_model`)."""
    from ..workflows.scan_beads import DT
    with h5py.File(path, "r") as f:
        if f.attrs.get("format") != FORMAT or f.attrs.get("modality") != MODALITY:
            raise ValueError(f"{path} is not a scanned beam's model file")
        if int(f.attrs["version"]) > VERSION:
            raise ValueError(f"{path} is model-file version {int(f.attrs['version'])}; this uipsf reads up to "
                             f"{VERSION}")
        config = _read(f["model"].attrs["config"])
        params = {n: torch.as_tensor(np.asarray(d), dtype=DT) for n, d in f["model/params"].items()}
        std = {n: np.asarray(d) for n, d in f["model/std"].items()}
        row = _read(f["fit"].attrs["result"])
        g = f["field"]
        fld = dict(Ex=np.asarray(g["Ex_re"]) + 1j * np.asarray(g["Ex_im"]),
                   Ey=np.asarray(g["Ey_re"]) + 1j * np.asarray(g["Ey_im"]), na=np.asarray(g["na"]),
                   pupil=np.asarray(g["pupil"]), **{k: float(v) for k, v in g.attrs.items()})
        focus = {k: np.asarray(v) for k, v in f["focus"].items()} if "focus" in f else {}
    return ScannedBeamModel(_options_from(config["options"]), config["scan"], params, std, row, fld, focus)
