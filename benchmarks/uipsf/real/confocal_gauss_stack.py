"""A Gaussian beam's z stack on the lab's scanning microscope, the detector wide open: the beam's NA behind an
iris, its fill, polarisation and aberrations learnt from one bead (C2 of docs/uipsf/scanned-psfs.md §9).

    python benchmarks/uipsf/real/confocal_gauss_stack.py STACK.tif \\
        [--n-med 1.33] [--bead-radius 50] [--flip] [--modes 5-11] [--starts 2] \\
        [--out benchmarks/uipsf/results/confocal_gauss_stack.jsonl] [--figures DIR]

The file (2026-12-02, PhaseFLUX on Micro-Manager, not in git): 41 planes of 67 x 62 scan positions, z from -2 to
+2 µm in 100 nm steps, the SLM bypassed, a 2 mm pinhole (taken as open: `ScannedBeamPSF`, no detection model) and
a 1.1 mm iris in the excitation path.  The scan step is the frames' ``Confocal-StepX/Y`` (0.02 / 0.0141 V) times
the scanner's calibration (1324 / 1907 nm/V, the folder's meta file): 26.5 x 26.9 nm.  Read through SMAPpy's
`open_stack`: tifffile's Micro-Manager reader follows a broken index map in these files and returns planes with
the frames' JSON metadata in their first rows.

The optics are the user's (2026-12-03): 640 nm excitation, an oil objective of NA 1.45.  **The iris cuts the beam**,
so the excitation's NA is learnt (`MinimalPupil` with ``learn_na``, between 0.5 and the objective's).  The iris is
overfilled (the user's): the beam is flat on it, and `MinimalPupil`'s γ (cos θ^γ) is left free to take what
illumination falls off towards the rim; ``--fill gauss`` learns a Gaussian fill and its centre instead.
Unknown and scanned over by the options: the medium,
the bead's size, and the stack's direction (``--flip``: the piezo moves the sample, not the objective).

**What is free**: the pupil phase (Noll ``--modes``, rad at 640 nm), the NA, γ, the polarisation ellipse (angle
and ellipticity: the input's polarisation is not known), the bead's xyz, its photons with a smooth bleaching curve
(``--bleach-order``, the counts fall 4.4x over the stack) and one background.  The first scan column is masked
(the flyback's).  Poisson likelihood by L-BFGS through autograd, as `confocal_bead.py`.

``--line-background`` (2026-12-03, a Gaussian scan with an open pinhole and ~1500 counts of background that
jumps between scan lines): a background per plane and line and a slope along x per plane, added to the beam's
image, the turnaround columns at both ends masked.  How to run and judge these fits for every pattern:
`.claude/skills/scanned-beads/SKILL.md`.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

#: the scanner's calibration, nm per volt (x, y): the folder's meta file, 2026-11-27
NM_PER_V = (1324.0, 1907.0)
# the file's scan step and planes, set by `read` (a study's script: one file per run)
STEP_NM = (1324 * 0.02, 1907 * 0.0141)      # (x, y)
Z_NM = np.arange(41) * 100.0 - 2000.0         # the event's z_pos per plane, µm -> nm
POS = 100.0
FIG_DPI = None                                # the figures' resolution, ``--fig-dpi`` (their own default if None)
NOLL = {4: "defocus", 5: "astig 45", 6: "astig 0", 7: "coma y", 8: "coma x", 9: "trefoil y", 10: "trefoil x",
        11: "spherical", 12: "2nd astig 0", 13: "2nd astig 45", 14: "quadrafoil 0", 15: "quadrafoil 45",
        16: "2nd coma x", 17: "2nd coma y", 22: "2nd spherical"}


def read(path):
    """The stack (counts), its scan step (nm, x and y: ``Confocal-StepX/Y`` in volts times `NM_PER_V`), each
    plane's z_pos (nm, from the frame's event) and the SLM's label."""
    import tifffile
    from smappy.io.tiff import open_stack
    s = open_stack(path)
    stack = np.stack([np.asarray(s.frame(i)) for i in range(s.n_frames)]).astype(float)
    with tifffile.TiffFile(path, is_mmstack=False, is_ome=False) as t:
        tags = [pg.tags[51123].value for pg in t.pages]
    first = tags[0]
    step = (float(first["Confocal-StepX"]) * NM_PER_V[0], float(first["Confocal-StepY"]) * NM_PER_V[1])
    z = np.array([json.loads(d["Event"])["z_pos"] * 1000.0 for d in tags])
    slm = first.get("KopinSLM-Label", "") if first.get("KopinSLM-Active") == "1" else "off"
    return stack, step, z, slm


def modes(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


class IrisPupil:
    """The objective's pupil (`MinimalPupil` at its NA) times an iris: a hard disc of NA ``iris.na`` centred at
    ``iris.centre`` (objective pupil radii), the sigmoid edge `MinimalPupil` gives its own aperture.  An iris in the
    beam that is overfilled is a flat beam cut by a disc that need not be centred on the objective's pupil; off
    centre it gives the defocused rings a lopsided, coma-like shape that no centred aperture does.  A study's
    helper, here rather than in uipsf until the data say it is needed."""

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
    """The iris where it is: ``z_mm`` before the SLM (40-50 mm), in the collimated beam, not in a pupil plane.  Its
    Fresnel number there is a^2 / (λ z) = 0.55^2 / (0.64e-3 · 45) ≈ 10, so the SLM (and the objective's pupil, ×4)
    sees the iris's shadow with Fresnel fringes, its edge blurred over √(λ z) ≈ 0.17 mm, a third of its radius.

    The disc (soft over one pixel, so its size and centre have gradients) is propagated by the angular spectrum,
    H = exp(-iπ λ z f^2), on a grid of its own in the SLM's millimetres: 20 µm pixels, 256 wide (5 mm, the iris and
    its fringes well inside) and wider for a larger z, so that z < N dx^2 / λ holds.  The complex field is then
    sampled onto the pupil grid: its magnitude multiplies the pupil's, its phase adds.  One pupil NA unit is
    f_obj / 4 = 0.45 mm at the SLM (the SLM is ×4 to the back focal plane: 500/250 · 200/100).  Which sign of z is
    right depends on the model's phase convention; both are fitted and the data choose."""

    DX = 0.020                          # the propagation grid's pixel, mm

    def __init__(self, pupil, z_mm, wavelength_nm, mm_per_na):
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

    def shadow(self, p):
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


def build(args, batch, mode_list):
    from uipsf.model import BeamSpec, Bleaching, ExcitationBeam, ForwardModel, MinimalPupil, minimal_grid_optics
    from uipsf.model.intensity import PerObservation
    from uipsf.model.scanned import ScannedBeamPSF
    from uipsf.optics import Optics
    from uipsf.optics.grid import PupilGrid
    from uipsf.params import Params
    o = Optics(NA=args.na, wavelength_nm=args.excitation, n_imm=args.n_imm, n_med=args.n_med,
               pixel_size_nm=tuple(s * args.scale for s in STEP_NM))
    grid = PupilGrid.build(minimal_grid_optics(o), args.grid, device="cpu", dtype=torch.float64)
    mask = None
    if args.mask != "none":
        from uipsf.model import MaskSpec, make_mask
        own = {"half-moon": ("centre", "rotation", "alpha", "delta"), "top-hat": ("centre", "alpha", "radius")}
        mask = make_mask(MaskSpec(kind=args.mask, radius=args.mask_radius, rotation=np.radians(args.mask_rotation),
                                  free=own[args.mask]), grid, aperture_na=args.na)
        if args.balance:
            mask = balanced(mask)
    pupil = MinimalPupil(grid, phase_modes=mode_list, na=args.na, held_gamma=0.0 if args.hold_gamma else None,
                         held_ring_h=0.0, learn_na=not args.iris, mask=mask)
    if args.iris and args.iris_z_mm:
        pupil = FresnelIris(pupil, args.iris_z_mm, args.excitation, args.f_obj_mm / args.slm_to_bfp)
    elif args.iris:
        pupil = IrisPupil(pupil)
    gauss = args.fill == "gauss"
    beam = ExcitationBeam(grid, pupil, BeamSpec(polarisation="elliptical", fill=1.0 if gauss else None,
                                                free=("angle", "ellipticity") + (("fill", "centre") if gauss else ())))
    if args.apd_um:
        psf = confocal(args, beam, pupil, tuple(batch.data.shape[-2:]))
    else:
        psf = ScannedBeamPSF(beam, tuple(batch.data.shape[-2:]), sample="bead", bead_radius_nm=args.bead_radius)
    fm = ForwardModel(psf, intensity=PerObservation() if args.per_plane else Bleaching(order=args.bleach_order))
    start = {"xyz": torch.zeros(1, 3), "photons": torch.ones(1), "background": torch.ones(1)}
    base = Params(fm.specs(batch, start), n_emitters=1, dtype=torch.float64, device="cpu").physical()
    return psf, fm, {k: v.detach() for k, v in base.items()}


def balanced(mask):
    """``mask`` with an amplitude in its π region learnt beside its phase: ``mask.balance``, the field there over
    the field in the 0 region (the intensities' ratio is its square).  An SLM's two regions need not reflect alike,
    and light it does not modulate adds to one of them; either leaves light in the zero that α alone cannot.
    The π region is the top-hat's disc and the half-moon's half v′ < 0 (`model.mask`).  A study's helper."""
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


def confocal(args, beam, pupil, roi):
    """`ConfocalPSF` with the APD as its pinhole, and the detection through the objective's whole aperture: the
    iris is in the excitation path only, so the detection's pupil is the objective's (`MinimalPupil` at its NA,
    with the same phase in nm of path) and not the iris's."""
    import dataclasses

    from uipsf.model.confocal import AIRY, ConfocalPSF, _SharedPath
    from uipsf.model.psf import VectorPSF
    from uipsf.optics.grid import PupilGrid
    if not args.iris:
        raise SystemExit("--apd-um needs --iris: without it the learnt NA would cut the detection too")
    o = beam.grid.optics
    radius = args.apd_um * 1e3 / args.pinhole_mag / 2                # the APD back-projected into the sample, nm
    au = 2 * radius * o.NA / (AIRY * args.emission)                  # in ConfocalPSF's unit, the grid's NA
    psf = ConfocalPSF(beam, roi, emission_nm=args.emission, pinhole_au=au, free=("offset",), sample="bead",
                      bead_radius_nm=args.bead_radius)
    inner = pupil.inner
    em = PupilGrid.build(dataclasses.replace(o, wavelength_nm=args.emission), beam.grid.size, device="cpu",
                         dtype=torch.float64)
    psf.detection = VectorPSF(em, _SharedPath(inner, o.wavelength_nm / args.emission), psf.detection.roi_shape,
                              fit_sigma=False)
    return psf


def half_deviance_offset(n, keep):
    n = np.asarray(n, float)[keep]
    return float(np.where(n > 0, n - n * np.log(np.where(n > 0, n, 1.0)), 0.0).sum())


def with_lines(fm):
    """The forward model with the background map ``line.background`` (K, Y, X) added, where the parameters hold
    one (`--line-background`): the beam's image is fitted with a negligible background of its own."""
    def out(q, batch):
        mu = fm(q, batch)
        return mu + q["line.background"][None, None] if "line.background" in q else mu
    return out


def background_of(p):
    """What the centroids take off: the line background's map, or the one background."""
    return p["line.background"].detach().numpy() if "line.background" in p else float(p["emitter.background"])


def fit(args, stack, seed):
    from uipsf import Batch
    from uipsf.model.pupil import GRID_MARGIN
    mode_list = modes(args.modes)
    z = torch.tensor(Z_NM if args.flip else -Z_NM) * args.z_scale     # unflipped: the objective moved (SMAPpy's sign)
    keep = np.ones(stack.shape, bool)
    keep[..., :, 0] = False                         # the flyback's column
    keep[..., 0, :] = False                         # and the first line, dark in every plane
    if args.line_background or args.edge_background:   # the turnarounds, both ends of every line
        keep[..., :, :2] = False
        keep[..., :, -2:] = False
    batch = Batch(data=torch.tensor(stack)[None, None], z_nm=z, mask=torch.tensor(keep)[None, None])
    psf, fm, base = build(args, batch, mode_list)
    fm = with_lines(fm)
    na_lo, na_hi = 0.5, args.na * GRID_MARGIN
    rng = np.random.default_rng(seed)
    K, Y, X = stack.shape
    step = [h * args.scale for h in STEP_NM]
    b0 = max(float(np.median(np.concatenate([stack[:, :4, :4].ravel(), stack[:, -4:, -4:].ravel()]))), 0.3)
    w = np.clip(stack.sum(0) - K * b0, 0, None)                 # the stack's centroid: a lobed beam's peak is a lobe
    yy, xx = np.mgrid[:Y, :X]
    xy0 = [((w * xx).sum() / w.sum() - (X - 1) / 2) * step[0], ((w * yy).sum() / w.sum() - (Y - 1) / 2) * step[1]]
    if args.line_background or args.edge_background:  # each line's median off, the turnarounds out: the peak
        from scipy.ndimage import gaussian_filter
        flat = stack[:, :, 3:-3] - np.median(stack[:, :, 3:-3], axis=2, keepdims=True)
        sm = gaussian_filter(flat.astype(float), (1, 2, 2))
        k0, y0, x0 = np.unravel_index(np.argmax(sm), sm.shape)
        xy0 = [(x0 + 3 - (X - 1) / 2) * step[0], (y0 - (Y - 1) / 2) * step[1]]
    v = {"phase": torch.tensor(np.zeros(len(mode_list)) if seed == 0 else rng.normal(0, 0.3, len(mode_list))),
         "na": torch.tensor(float(np.log((args.na_start - na_lo) / (na_hi - args.na_start)))),
         "angle": torch.tensor(float(np.radians(args.angle_start))), "ellipticity": torch.tensor(0.0),
         "xyz": torch.tensor([xy0[0] / POS, xy0[1] / POS, 0.0]),
         "lnN": torch.tensor(np.log(stack[K // 2].sum() * 3.0)) + (torch.zeros(K) if args.per_plane else 0),
         "bleach": torch.zeros(0 if args.per_plane else args.bleach_order),
         "lnb": torch.tensor(np.log(b0))}
    xn = torch.tensor(np.linspace(-1, 1, X))
    if args.line_background:                     # a background per plane and line, a slope along x per plane
        v["B"] = torch.tensor(np.median(stack, axis=2).astype(float))
        v["gx"] = torch.zeros(K)
        v["lnb"] = torch.tensor(np.log(1e-3))
    edge = None
    if args.edge_background:                     # held: each line's ends, away from the bead, a line between them
        n = args.edge_background
        left = np.median(stack[:, :, 3:3 + n], axis=2)
        right = np.median(stack[:, :, -3 - n:-3], axis=2)
        xl, xr = 3 + (n - 1) / 2, X - 4 - (n - 1) / 2
        t = (np.arange(X) - xl) / (xr - xl)
        edge = torch.tensor(left[:, :, None] * (1 - t) + right[:, :, None] * t)
        v["lnb"] = torch.tensor(np.log(1.0))
    if args.fill == "gauss":
        v["lnfill"] = torch.tensor(np.log(1.0 if seed == 0 else rng.uniform(0.5, 2.0)))
        v["centre"] = torch.zeros(2)
    if not args.hold_gamma:                      # γ in (0, 2), as `MinimalPupil` bounds it
        v["gamma"] = torch.tensor(np.log(0.1 / 1.9))
    if args.iris:                                # the iris's NA in place of the aperture's, and its centre
        v["iris_centre"] = torch.zeros(2)
    if args.apd_um:
        v["ph_off"] = torch.zeros(2)
    if args.mask != "none":
        v["m_centre"] = torch.zeros(2)
        v["m_alpha"] = torch.tensor(1.0)
    if args.balance:                             # the π region's field amplitude over the 0 region's, log
        v["m_lnbalance"] = torch.tensor(0.0)
    if args.mask == "half-moon":
        v["m_rotation"] = torch.tensor(float(np.radians(args.mask_rotation)))
        v["m_delta"] = torch.tensor(0.0)
    if args.mask == "top-hat":                   # radius in (0.2, 0.98) objective pupil radii, as `TopHat` bounds it
        r = (args.mask_radius - 0.2) / 0.78
        v["m_radius"] = torch.tensor(float(np.log(r / (1 - r))))
    if args.na_fixed:                            # held at a typed NA: the iris's size known, for a profile
        v["na"] = torch.tensor(float(np.log((args.na_fixed - na_lo) / (na_hi - args.na_fixed))))
    held = {}                                    # name -> (index, value): a profile's held coordinates
    for h in args.hold:
        key, _, val = h.partition("=")
        name, _, idx = key.partition(":")
        if name == "phase":
            idx = mode_list.index(int(idx))
        held.setdefault(name, []).append((int(idx), float(val)))
    for name, items in held.items():
        for i, val in items:
            v[name].data.view(-1)[i] = val
    if args.na_fixed:
        held["na"] = [(0, float(v["na"]))]
    if args.line_background:
        held["lnb"] = [(0, float(v["lnb"]))]
    if args.polarisation == "linear":            # χ = 0: a linear polarisation, its angle learnt
        held["ellipticity"] = [(0, 0.0)]
    for name, t in v.items():
        t.requires_grad_(True)
        if name in held and t.dim() == 0:
            t.register_hook(lambda g: g * 0.0)
        elif name in held:
            mask = torch.ones_like(t)
            for i, _ in held[name]:
                mask[i] = 0.0
            t.register_hook(lambda g, mask=mask: g * mask)

    def params():
        na = na_lo + (na_hi - na_lo) * torch.sigmoid(v["na"])
        out = dict(base, **{"pupil.phase": v["phase"], ("iris.na" if args.iris else "pupil.na"): na,
                            "beam.angle": v["angle"], "beam.ellipticity": v["ellipticity"],
                             "emitter.xyz": (v["xyz"] * POS)[None], "emitter.background": v["lnb"].exp()[None]})
        if args.per_plane:
            out["emitter.photons_per_slice"] = v["lnN"].exp()[None]
        else:
            out.update({"emitter.photons": v["lnN"].exp()[None], "emitter.bleaching": v["bleach"][None]})
        if "lnfill" in v:
            out.update({"beam.fill": v["lnfill"].exp(), "beam.centre": v["centre"]})
        if args.iris:
            out["iris.centre"] = v["iris_centre"]
        if "ph_off" in v:
            out["pinhole.offset"] = v["ph_off"] * POS
        if "gamma" in v:
            out["pupil.gamma"] = 2 * torch.sigmoid(v["gamma"])
        if "m_centre" in v:
            out.update({"mask.centre": v["m_centre"], "mask.alpha": v["m_alpha"]})
        if "m_rotation" in v:
            out.update({"mask.rotation": v["m_rotation"], "mask.delta": v["m_delta"]})
        if "m_radius" in v:
            out["mask.radius"] = 0.2 + 0.78 * torch.sigmoid(v["m_radius"])
        if "m_lnbalance" in v:
            out["mask.balance"] = v["m_lnbalance"].exp()
        if "B" in v:
            out["line.background"] = v["B"][:, :, None] + v["gx"][:, None, None] * xn
        if edge is not None:
            out["line.background"] = edge
        return out

    m = torch.tensor(keep)

    def nll():
        mu = fm(params(), batch)[0, 0].clamp(min=1e-9)
        return ((mu - batch.data[0, 0] * mu.log()) * m).sum()

    opt = torch.optim.LBFGS(list(v.values()), lr=1.0, max_iter=args.iters, history_size=20, tolerance_grad=1e-7,
                            tolerance_change=1e-10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        L = nll()
        L.backward()
        return L

    for _ in range(args.rounds):
        opt.step(closure)
    with torch.no_grad():
        p = {k: t.detach() for k, t in params().items()}
        L = float(nll())
        mu = fm(p, batch)[0, 0].numpy()
    row = dict(file=os.path.basename(args.stack), n_med=args.n_med, scale=args.scale, z_scale=args.z_scale,
               bead_radius_nm=args.bead_radius,
               flip=args.flip,
               modes=args.modes, bleach_order="per plane" if args.per_plane else args.bleach_order, seed=seed,
               half_deviance=round(L - half_deviance_offset(stack, keep), 1), pixels=int(keep.sum()),
               fill_mode=args.fill, iris=args.iris, na=round(float(p["iris.na" if args.iris else "pupil.na"]), 4),
               iris_z_mm=args.iris_z_mm,
               iris_centre=[round(float(c), 3) for c in p["iris.centre"]] if args.iris else None,
               fill=round(float(p["beam.fill"]), 4) if "beam.fill" in p else None,
               fill_centre=[round(float(c), 3) for c in p["beam.centre"]] if "beam.centre" in p else None,
               gamma=round(float(p["pupil.gamma"]), 4) if "pupil.gamma" in p else 0.0,
               angle_deg=round(float(np.degrees(float(p["beam.angle"]))), 1),
               ellipticity_deg=round(float(np.degrees(float(p["beam.ellipticity"]))), 1),
               phase={NOLL.get(j, f"Z{j}"): round(float(c), 3) for j, c in zip(mode_list, v["phase"].detach(),
                                                                                    strict=True)},
               apd_um=args.apd_um, pinhole_mag=args.pinhole_mag, emission_nm=args.emission, hold=args.hold,
               pinhole_offset_nm=[round(float(x) * POS, 1) for x in v["ph_off"].detach()] if "ph_off" in v else None,
               xyz=[round(float(x) * POS, 1) for x in v["xyz"].detach()],
               photons=[round(float(x)) for x in v["lnN"].detach().exp().reshape(-1)],
               bleaching=[round(float(b), 3) for b in v["bleach"].detach()],
               background=round(float(p["emitter.background"]), 2), slm=args.slm, mask=args.mask,
               polarisation=args.polarisation, step_nm=[round(x, 2) for x in STEP_NM],
               mask_params={k.split(".")[1]: ([round(float(x), 4) for x in t.reshape(-1)] if t.numel() > 1
                                             else round(float(t), 4))
                            for k, t in p.items() if k.startswith("mask.")})
    if args.iris:
        row["lit"] = lit_zernikes(psf, p)
    if args.correlations:
        row["correlations"], row["std"] = correlations(v, nll, mode_list, held)
    row["tilt"], row["tilt_whole"], tilt_curves = tilts(fm, batch, p, stack, keep, mode_list, step)
    return row, (psf, p, mu, keep, tilt_curves)


def tilts(fm, batch, p, stack, keep, mode_list, step):
    """The core's tilt (the report's), the whole field's, and what `tilt_figure` draws."""
    slopes, (z, curves) = tilt(fm, batch, p, stack, keep, mode_list, step, reach_nm=800.0, core_nm=500.0)
    w_slopes, (_, w_curves) = tilt(fm, batch, p, stack, keep, mode_list, step)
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


def tilt(fm, batch, p, stack, keep, mode_list, step, reach_nm=1000.0, core_nm=None):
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
            variants["beam on axis"] = {"iris.centre": p["iris.centre"] - mc, "mask.centre": torch.zeros(2)}
            variants["iris on SLM axis"] = {"iris.centre": mc}
        else:
            variants["beam on axis"] = {"iris.centre": torch.zeros(2)}
    coma = [i for i, j in enumerate(mode_list) if j in (7, 8)]
    if coma:
        ph = p["pupil.phase"].clone()
        ph[coma] = 0
        variants["no coma"] = {"pupil.phase": ph}
    variants["no aberrations"] = {"pupil.phase": torch.zeros_like(p["pupil.phase"])}
    z = np.asarray(Z_NM, float)
    near = np.abs(z) <= reach_nm
    curves, slopes = {}, {}
    with torch.no_grad():
        for name, change in variants.items():
            img = np.where(keep, stack, b) if change is None else fm(dict(p, **change), batch)[0, 0].numpy()
            c = centroids(img, b, step) if core_nm is None else core_centroids(img, b, step, core_nm)
            curves[name] = c
            fit = np.polyfit(z[near] / 1000.0, c[near], 1)
            slopes[name] = [round(float(fit[0, 0]), 1), round(float(fit[0, 1]), 1)]
    return slopes, (z, curves)


def lit_disc(psf, p):
    """The aberration over the lit part of the pupil: the iris's disc, in waves, with the Noll coefficients on that
    disc as its own unit disc.  The learnt modes live on the objective's whole pupil (NA 1.45), of which the iris
    lights the middle 65 %: over the lit disc much of their "coma" is tilt and defocus, which only move the focus.
    Returns (coefficients {Noll: waves}, the map in waves with piston, tilt and defocus removed, the lit mask)."""
    from uipsf.optics.zernike import zernike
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
    leaves the correlations."""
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
    H = torch.zeros(n, n, dtype=torch.float64)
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
    if flat_dirs:                                # a coordinate the likelihood does not see: say so, invert the rest
        print(json.dumps({"no curvature": flat_dirs}), flush=True)
    C = torch.linalg.pinv(H)
    sd = torch.sqrt(torch.clamp(torch.diag(C), min=0))
    R = C / torch.outer(sd, sd)
    shared = [k for k, nm in enumerate(names) if not nm.startswith("lnN")]
    corr = {names[a]: {names[b]: round(float(R[a, b]), 3) for b in shared if b != a} for a in shared}
    std = {names[a]: float(f"{float(sd[a]):.3g}") for a in shared}
    return corr, std


def figures(outdir, row, stack, psf, p, mu, keep, tilt_curves=None, tag="fit", pupil=True):
    """Every second plane as data, model and residual; the xz and yz sections through the bead; the pupil (the
    iris's magnitude and the phase) and the Zernikes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    K, Y, X = stack.shape
    res = np.where(keep, (stack - mu) / np.sqrt(np.maximum(mu, 1)), 0.0)
    planes = list(range(0, K, 2))
    fig, axes = plt.subplots(3, len(planes), figsize=(1.25 * len(planes), 4.6))
    for j, k in enumerate(planes):
        vmax = max(stack[k].max(), mu[k].max())
        axes[0, j].imshow(stack[k], cmap="magma", vmin=0, vmax=vmax)
        axes[1, j].imshow(mu[k], cmap="magma", vmin=0, vmax=vmax)
        axes[2, j].imshow(res[k], cmap="RdBu_r", vmin=-6, vmax=6)
        axes[0, j].set_title(f"{Z_NM[k] / 1000:+.1f}", fontsize=7)
        for a in axes[:, j]:
            a.set_xticks([])
            a.set_yticks([])
    for a, t in zip(axes[:, 0], ("data", "model", "(d − μ)/√μ"), strict=True):
        a.set_ylabel(t, fontsize=8)
    fig.suptitle("columns: stage z_pos in µm; each plane its own scale; residuals ±6", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{tag}_planes.png"), dpi=FIG_DPI or 90)

    cy, cx = np.unravel_index(np.argmax(mu[K // 2]), (Y, X))
    fig, axes = plt.subplots(1, 6, figsize=(15, 3.4))
    z0, z1 = Z_NM[0] / 1000, Z_NM[-1] / 1000
    sections = (("xz", stack[:, cy, :], mu[:, cy, :], res[:, cy, :], STEP_NM[0], X),
                ("yz", stack[:, :, cx], mu[:, :, cx], res[:, :, cx], STEP_NM[1], Y))
    for r, (name, d, m, e, step, n) in enumerate(sections):
        half = n * step / 2000
        ext = [-half, half, z1, z0]
        vmax = d.max() ** 0.5
        a3 = axes[3 * r: 3 * r + 3]
        a3[0].imshow(np.sqrt(np.maximum(d, 0)), cmap="magma", extent=ext, vmax=vmax, interpolation="nearest")
        a3[1].imshow(np.sqrt(np.maximum(m, 0)), cmap="magma", extent=ext, vmax=vmax, interpolation="nearest")
        a3[2].imshow(e, cmap="RdBu_r", extent=ext, vmin=-6, vmax=6, interpolation="nearest")
        for a, t in zip(a3, ("data", "model", "residual"), strict=True):
            a.set_title(f"{name}: {t}", fontsize=9)
            a.set_xlabel(f"{name[0]}, µm", fontsize=8)
            a.tick_params(labelsize=7)
        a3[0].set_ylabel("stage z_pos, µm", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{tag}_sections.png"), dpi=FIG_DPI or 80)
    plt.close(fig)

    if tilt_curves is not None:
        tilt_figure(outdir, tag, *tilt_curves)

    if pupil:
        pupil_figure(outdir, row, psf, p, tag)


def pupil_figure(outdir, row, psf, p, tag):
    """The excitation pupil's magnitude and phase as the beam sees them (shadow and mask included), and the
    aberration over the lit disc without the shadow's phase."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    with torch.no_grad():
        field = psf.beam.objective(p) * psf.beam.amplitude(p)
    field = field.numpy()
    mag = np.abs(field)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    im = axes[0].imshow(mag / mag.max(), cmap="gray")
    axes[0].set_title("excitation pupil magnitude: iris × fill × γ (× mask)", fontsize=9)
    fig.colorbar(im, ax=axes[0])
    lit_any = mag > 0.05 * mag.max()
    im = axes[1].imshow(np.where(lit_any, np.angle(field), np.nan), cmap="twilight", vmin=-np.pi, vmax=np.pi)
    axes[1].set_title("excitation pupil phase, mask included (rad, wrapped)", fontsize=9)
    fig.colorbar(im, ax=axes[1])
    if "iris.na" in p:
        coef, res, lit = lit_disc(psf, p)
        rows, cols = np.where(lit.any(1))[0], np.where(lit.any(0))[0]
        sl = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
        lim = np.nanmax(np.abs(res))
        im = axes[2].imshow(res[sl], cmap="RdBu_r", vmin=-lim, vmax=lim)
        lz = row["lit"]
        axes[2].set_title(f"aberration over the lit iris, waves (tilt, defocus, the shadow's phase removed)\n"
                          f"RMS {lz['rms_waves']:.3f}"
                          f" waves, P-V {lz['pv_waves']:.2f}, Strehl ≈ {lz['strehl']:.2f}", fontsize=9)
        fig.colorbar(im, ax=axes[2])
        names = [NOLL[j] for j in range(5, 12)]
        axes[3].barh(names, [coef[j] for j in range(5, 12)], color="C0")
        axes[3].axvline(0, color="k", lw=0.5)
        axes[3].invert_yaxis()
        axes[3].set_xlabel("waves RMS (Noll over the iris's own disc)")
        axes[3].xaxis.set_major_locator(MaxNLocator(4))
        axes[3].set_title("Zernike coefficients over the lit disc", fontsize=9)
    for a in axes[:3]:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{tag}_pupil.png"), dpi=FIG_DPI or 80)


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


def tilt_figure(outdir, tag, slopes, z, curves, err, whole=None, deviance=None):
    """The beam's centre of light against z, data (with Poisson error bars) against the model and the model with
    the beam on the objective's axis: the two lines that say what tilts the focus.  Below, the deviance per scan
    position in each plane, which says where the model fits and where it does not."""
    import matplotlib.pyplot as plt
    rows = 2 if deviance is not None else 1
    fig, axes = plt.subplots(rows, 2, figsize=(12, 4.2 + 2.2 * (rows - 1)), squeeze=False,
                             gridspec_kw=dict(height_ratios=[2, 1][:rows]), sharex=True)
    zz = z / 1000
    for i, axis in enumerate(("x", "y")):
        a = axes[0, i]
        a.axvspan(-0.8, 0.8, color="0.95", zorder=-2)
        if whole is not None:
            a.plot(zz, whole["data"][:, i], "o", mfc="none", mec="0.6", ms=5,
                   label=f"data, whole field  ({whole['slopes']['data'][i]:+.0f})")
            a.plot(zz, whole["model"][:, i], c="0.6", lw=1,
                   label=f"model, whole field  ({whole['slopes']['model'][i]:+.0f})")
        a.errorbar(zz, curves["data"][:, i], yerr=err[:, i], fmt="o", ms=4, c="k", capsize=2, lw=1,
                   label=f"data  ({slopes['data'][i]:+.0f} nm/µm)")
        a.plot(zz, curves["model"][:, i], c="C0", lw=2.2, label=f"model  ({slopes['model'][i]:+.0f})")
        if "beam on axis" in curves:
            a.plot(zz, curves["beam on axis"][:, i], c="C1", lw=1.6, ls="--",
                   label=f"model, beam on axis  ({slopes['beam on axis'][i]:+.0f})")
        a.set_ylabel(f"centre of light {axis}, nm")
        a.set_title(f"{axis}", fontsize=11, weight="bold", loc="left")
        a.legend(fontsize=8.5, loc="best", framealpha=0.9)
        a.grid(alpha=0.3)
        if deviance is not None:
            d = axes[1, i]
            d.bar(zz, deviance, width=0.8 * (zz[1] - zz[0]), color="0.55")
            d.axhline(1, c="C3", lw=1, ls=":")
            d.set_ylabel("½ deviance\nper position")
            d.set_yscale("log")
            d.grid(alpha=0.3)
        axes[-1, i].set_xlabel("stage z_pos, µm")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, f"{tag}_tilt.png"), dpi=FIG_DPI or 110)
    plt.close(fig)


def redraw_tilt(args, stack):
    """The tilt figure again from a fit's saved parameters, without fitting: the centres of light of the data
    (with error bars), the model and the model with the beam on axis, and the deviance per plane."""
    import matplotlib
    matplotlib.use("Agg")
    from uipsf import Batch
    z = torch.tensor(Z_NM if args.flip else -Z_NM) * args.z_scale
    keep = np.ones(stack.shape, bool)
    batch = Batch(data=torch.tensor(stack)[None, None], z_nm=z, mask=torch.tensor(keep)[None, None])
    psf, fm, _base = build(args, batch, modes(args.modes))
    fm = with_lines(fm)
    p = torch.load(os.path.join(args.figures, f"{args.tag}_params.pt"))
    step = [h * args.scale for h in STEP_NM]
    if args.line_background or args.edge_background:
        keep[..., :, 0] = keep[..., 0, :] = False
        keep[..., :, :2] = keep[..., :, -2:] = False
    slopes, w_slopes, curves = tilts(fm, batch, p, stack, keep, modes(args.modes), step)
    err = curves[3]
    with torch.no_grad():
        mu = fm(p, batch)[0, 0].numpy()
    row = {"apd_um": args.apd_um}
    figures(args.figures, row, stack, psf, p, mu, keep, curves, tag=args.tag, pupil=False)
    print(json.dumps({"tag": args.tag, "tilt_core": slopes, "tilt": w_slopes,
                      "centroid_err_nm": [[round(float(x), 1) for x in e] for e in err]}), flush=True)


def redraw_pupil(args, stack):
    """The pupil figure and the lit-disc numbers from a fit's saved parameters, without fitting again: the model
    built as `fit` builds it, the parameters loaded.  Prints the row's new ``lit``."""
    import matplotlib
    matplotlib.use("Agg")
    from uipsf import Batch
    z = torch.tensor(Z_NM if args.flip else -Z_NM) * args.z_scale
    keep = np.ones(stack.shape, bool)
    batch = Batch(data=torch.tensor(stack)[None, None], z_nm=z, mask=torch.tensor(keep)[None, None])
    psf, _fm, _base = build(args, batch, modes(args.modes))
    p = torch.load(os.path.join(args.figures, f"{args.tag}_params.pt"))
    lit = lit_zernikes(psf, p)
    pupil_figure(args.figures, {"lit": lit}, psf, p, args.tag)
    print(json.dumps({"tag": args.tag, "lit": lit}), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("stack")
    ap.add_argument("--n-med", type=float, default=1.33)
    ap.add_argument("--n-imm", type=float, default=1.518)
    ap.add_argument("--na", type=float, default=1.45, help="the objective's: the learnt NA's upper bound")
    ap.add_argument("--na-start", type=float, default=1.2)
    ap.add_argument("--excitation", type=float, default=640.0)
    ap.add_argument("--bead-radius", type=float, default=50.0)
    ap.add_argument("--scale", type=float, default=1.0, help="the scan step times this: its calibration's check")
    ap.add_argument("--z-scale", type=float, default=1.0, help="the stack's step times this")
    ap.add_argument("--na-fixed", type=float, default=0.0, help="hold the (iris's) NA at this value")
    ap.add_argument("--flip", action="store_true", help="z = +z_pos (the sample moved)")
    ap.add_argument("--modes", default="5-11")
    ap.add_argument("--fill", choices=("flat", "gauss"), default="flat",
                    help="flat: the iris overfilled, γ takes what is left; gauss: a Gaussian fill and centre learnt")
    ap.add_argument("--iris", action="store_true",
                    help="learn an iris (NA and centre) inside the objective's 1.45 in place of a centred NA")
    ap.add_argument("--iris-z-mm", type=float, default=0.0,
                    help="the iris this far before the SLM (mm), its Fresnel shadow on the SLM; 0 a hard disc there")
    ap.add_argument("--f-obj-mm", type=float, default=1.8, help="the objective's focal length")
    ap.add_argument("--slm-to-bfp", type=float, default=4.0, help="SLM to back focal plane magnification")
    ap.add_argument("--apd-um", type=float, default=0.0,
                    help="the APD's diameter, µm: the pinhole (with --pinhole-mag); 0 an open detector")
    ap.add_argument("--pinhole-mag", type=float, default=83.3, help="sample to pinhole plane")
    ap.add_argument("--emission", type=float, default=680.0)
    ap.add_argument("--hold", action="append", default=[],
                    help="hold a coordinate for a profile: 'phase:7=0' (Noll 7), 'iris_centre:1=0', 'ph_off:0=0'")
    ap.add_argument("--correlations", action="store_true",
                    help="the shared parameters' correlations from the Hessian at the optimum")
    ap.add_argument("--mask", choices=("none", "half-moon", "top-hat"), default="none",
                    help="the SLM's pattern: half-moon (PhaseFLUX x / y), top-hat (z); its placement learnt")
    ap.add_argument("--balance", action="store_true",
                    help="learn the π region's amplitude against the 0 region's (an unbalanced SLM pattern)")
    ap.add_argument("--mask-radius", type=float, default=0.6, help="the top-hat's start, objective pupil radii")
    ap.add_argument("--mask-rotation", type=float, default=0.0, help="the half-moon's start, degrees")
    ap.add_argument("--polarisation", choices=("elliptical", "linear"), default="elliptical")
    ap.add_argument("--angle-start", type=float, default=0.0, help="the polarisation's angle to start from, deg")
    ap.add_argument("--hold-gamma", action="store_true", help="γ = 0: a flat magnitude")
    ap.add_argument("--bleach-order", type=int, default=2)
    ap.add_argument("--per-plane", action="store_true", help="a free photon count per plane (`PerObservation`)")
    ap.add_argument("--grid", type=int, default=64)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--edge-background", type=int, default=0,
                    help="a background per plane and line held from N columns at each end, linear between them")
    ap.add_argument("--z-max", type=float, default=0.0, help="only the planes within this of z_pos 0, µm")
    ap.add_argument("--line-background", action="store_true",
                    help="a background per plane and scan line and a slope along x per plane, the turnarounds masked")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--starts", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--figures", default=None)
    ap.add_argument("--fig-dpi", type=float, default=None, help="the figures' resolution, for print")
    ap.add_argument("--tag", default="fit", help="the figures' file names start with it")
    ap.add_argument("--redraw-pupil", action="store_true",
                    help="no fit: the pupil figure and the lit-disc aberrations again from --figures/<tag>_params.pt")
    ap.add_argument("--redraw-tilt", action="store_true",
                    help="no fit: the tilt figure again from --figures/<tag>_params.pt")
    args = ap.parse_args()
    torch.set_default_dtype(torch.float64)
    global STEP_NM, Z_NM, FIG_DPI
    FIG_DPI = args.fig_dpi
    stack, STEP_NM, Z_NM, args.slm = read(args.stack)
    if args.z_max:                                  # only the planes within z_max of the stack's zero
        near = np.abs(Z_NM) <= args.z_max * 1000 + 1
        stack, Z_NM = stack[near], Z_NM[near]
    best = None
    if args.redraw_tilt:
        redraw_tilt(args, stack)
        return
    for seed in range(0 if args.redraw_pupil else args.starts):
        t0 = time.time()
        row, extra = fit(args, stack, seed)
        row["seconds"] = round(time.time() - t0, 1)
        print(json.dumps(row), flush=True)
        if args.out:
            with open(args.out, "a") as f:
                f.write(json.dumps(row) + "\n")
        if best is None or row["half_deviance"] < best[0]["half_deviance"]:
            best = (row, extra)
    if args.redraw_pupil:
        redraw_pupil(args, stack)
        return
    if args.figures:
        figures(args.figures, best[0], stack, *best[1], tag=args.tag)
        torch.save(best[1][1], os.path.join(args.figures, f"{args.tag}_params.pt"))


if __name__ == "__main__":
    main()
