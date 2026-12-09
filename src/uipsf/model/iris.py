"""An iris in the excitation beam: the disc that sets a scanned beam's NA, where it is (docs/uipsf/scanned-psfs.md §8a).

On the PhaseFLUX confocal an iris (Ø 1.1 mm) sits in the collimated beam before the SLM and is overfilled: the
beam is flat on it, and the disc it lets through -- not the objective's 1.45 -- sets the excitation's NA.  Two
things about it the data decided (four bead scans, December 2026):

* **It need not be centred on the objective's pupil.**  Off centre it sends the light in at an angle: the focus
  tilts with z (0.17-0.22 mm off axis at the back aperture gave +92 nm/µm in y, as measured), and the defocused
  rings turn lopsided in a way no centred aperture gives.  So its centre is learnt.
* **It is not in a pupil plane.**  65 mm before the SLM (measured) its Fresnel number is a² / (λ z) ≈ 7, so the SLM
  (and the objective's pupil, ×4) sees its shadow with fringes, the edge blurred over √(λ z) ≈ 0.2 mm, a third of
  its radius.  The shadow (at the estimate +45 mm then) won every scan against a hard disc and against −45 mm;
  between 45 and 65 mm the models differ by under half a Poisson sd per pixel, the learnt NA by 0.05; its phase is
  0.015 waves RMS, mostly defocus, which left out would be read as aberration.

Both wrap a pupil (`MinimalPupil`), as a mask does, and leave it unchanged where the parameters hold no
``iris.na``.  Their parameters -- ``iris.na`` (the disc's radius as an NA) and ``iris.centre`` (objective pupil
radii) -- are set by the scanned-bead workflow (`workflows.scan_beads`), which keeps its own coordinates; they are
not `ParamSpec` s of a component the solver frees, because that workflow does not run through the solver yet.
Moved here from the benchmark script `confocal_gauss_stack.py` unchanged in what they compute.
"""
from __future__ import annotations

import numpy as np
import torch


class IrisPupil:
    """The objective's pupil times an iris: a disc of NA ``iris.na`` centred at ``iris.centre`` (objective pupil
    radii), with the sigmoid edge `MinimalPupil` gives its own aperture (one pupil pixel wide).  Everything else
    is the wrapped pupil's (``__getattr__``), so it stands in for it in an `ExcitationBeam`."""

    def __init__(self, pupil):
        self.inner = pupil
        g = pupil.grid
        self.u = (g.u.real if g.u.is_complex() else g.u) * pupil.grid_na
        self.v = (g.v.real if g.v.is_complex() else g.v) * pupil.grid_na
        self.width = max(0.01, 1.0 / g.size) * pupil.grid_na

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def __call__(self, p):
        magnitude, phase = self.inner(p)
        if "iris.na" not in p:
            return magnitude, phase
        c = p["iris.centre"] * self.inner.na
        r = torch.sqrt((self.u - c[0]) ** 2 + (self.v - c[1]) ** 2 + 1e-12)
        return magnitude * torch.sigmoid((p["iris.na"] - r) / self.width), phase


class FresnelIris(IrisPupil):
    """The iris ``z_mm`` before the SLM, in the collimated beam: its shadow on the SLM, which is a pupil plane.

    The disc (soft over one pixel, so its size and centre have gradients) is propagated by the angular spectrum,
    H = exp(−iπ λ z f²), on a grid of its own in the SLM's millimetres: 20 µm pixels, 256 wide (5 mm, the iris
    and its fringes well inside) and wider for a larger z, so that z < N dx² / λ holds.  The complex field is
    then sampled onto the pupil grid: its magnitude multiplies the pupil's, its phase adds.  ``mm_per_na`` is
    one NA unit at the SLM, the objective's focal length over the SLM-to-back-aperture magnification (1.8 / 4 =
    0.45 mm on the PhaseFLUX).  With uipsf's exp(2πi k_z z) a positive z is an iris before the SLM: +45 mm fitted
    the PhaseFLUX scans, −45 mm did not (the iris is 65 mm before it, measured)."""

    DX = 0.020                          # the propagation grid's pixel, mm

    def __init__(self, pupil, z_mm: float, wavelength_nm: float, mm_per_na: float):
        super().__init__(pupil)
        self.z = z_mm
        # wide enough that the angular spectrum holds (z < N dx^2 / λ, with a margin) and the shadow, spreading
        # as z grows, stays inside: 256 up to about 130 mm
        need = 1.25 * abs(z_mm) * wavelength_nm * 1e-6 / self.DX ** 2
        self.N = int(max(256, 2 ** int(np.ceil(np.log2(max(need, 1.0))))))
        self.mm_per_na = mm_per_na
        k = (torch.arange(self.N, dtype=torch.float64) - self.N / 2) * self.DX
        self.yy, self.xx = torch.meshgrid(k, k, indexing="ij")
        f = torch.fft.fftfreq(self.N, d=self.DX, dtype=torch.float64)
        fy, fx = torch.meshgrid(f, f, indexing="ij")
        lam = wavelength_nm * 1e-6
        self.H = torch.exp(-1j * np.pi * lam * z_mm * (fx ** 2 + fy ** 2))
        # where the pupil grid's points fall on the propagation grid, in grid_sample's [-1, 1] (x, y)
        half = self.N / 2 * self.DX
        self.where = torch.stack([self.u * mm_per_na / half, self.v * mm_per_na / half], -1)[None].to(torch.float64)

    def shadow(self, p) -> torch.Tensor:
        """The iris's complex field on the pupil grid."""
        c = p["iris.centre"] * self.inner.na * self.mm_per_na
        a = p["iris.na"] * self.mm_per_na
        r = torch.sqrt((self.xx - c[0]) ** 2 + (self.yy - c[1]) ** 2 + 1e-12)
        disc = torch.sigmoid((a - r) / self.DX).to(torch.complex128)
        field = torch.fft.ifft2(torch.fft.fft2(disc) * self.H)
        ri = torch.stack([field.real, field.imag])[None]
        s = torch.nn.functional.grid_sample(ri, self.where, mode="bilinear", align_corners=False)[0]
        return torch.complex(s[0], s[1])

    def __call__(self, p):
        magnitude, phase = self.inner(p)
        if "iris.na" not in p:
            return magnitude, phase
        a = self.shadow(p)
        return magnitude * a.abs().to(magnitude.dtype), phase + torch.angle(a).to(phase.dtype)
