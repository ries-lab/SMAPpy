"""Simulated TIRF movies of clathrin-coated structures, with the truth: when each event starts and
ends, what it is, and its intensity in every frame.  There is no public simulated CME movie with
known lifetimes, so this is what *CME events* and *CME analysis* (`smappy.cme`) are tested and
their pages drawn on (docs/cme-plan.md).

The model, per event, in photons:

* **initiations** at random places inside the cell (an ellipse filling most of the field) and
  random times, at ``initiation_rate`` per um^2 per minute, from before the movie's start (so
  that some are cut by it) to its end;
* **abortive** structures (share ``abortive_share``): lifetimes exponential with mean
  ``abortive_mean_s`` (at least one frame); dim -- their peak ``abortive_photons`` times a
  log-normal spread -- rising and falling as a triangle;
* **productive** pits: lifetimes Rayleigh-distributed with mode ``productive_mode_s`` plus
  ``productive_min_s``; growing over the first 60 % of their life to a peak of
  ``productive_photons`` (log-normal spread), a plateau, and gone within a frame at scission --
  the vesicle leaves the evanescent field;
* **plaques** (``plaque_density`` per um^2): wider than the PSF (``plaque_sigma_px``), bright,
  present the whole movie, slowly fluctuating;
* **visitors** (``visitor_rate``): bright coats moving through the field for a few frames,
  bright from their first frame;
* the **gain** -- every structure's brightness multiplied by ``1 + gain_rise * t / T``, as
  Jonas's movies brighten with the light dose -- and a **background** in the cell, rising by
  ``background_rise``;
* **noise**: Poisson photons, an excess noise factor, and the camera's read noise and offset
  (`counts`).

The truth: per event (``kind``: 0 abortive, 1 productive, 2 plaque, 3 visitor) its first and
last frame in which it emits (clipped to the movie, ``cut`` if clipped), its place, lifetime and
its photons per frame (with the gain) as a list of arrays.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, Optional

import numpy as np

KINDS = {0: "abortive", 1: "productive", 2: "plaque", 3: "visitor"}


@dataclass
class CMESimulationSettings:
    n_frames: int = 150
    frame_time_s: float = 2.0
    shape: tuple = (128, 128)
    pixel_nm: float = 127.0
    sigma_px: float = 1.3
    initiation_rate: float = 1.0          # events per um^2 of cell per minute
    abortive_share: float = 0.6
    abortive_mean_s: float = 8.0
    abortive_photons: float = 250.0
    productive_mode_s: float = 35.0
    productive_min_s: float = 10.0
    productive_photons: float = 1200.0
    photon_spread: float = 0.3            # log-normal sigma of the peaks
    plaque_density: float = 0.1           # per um^2 of cell: Jonas's movies have 0.1-0.17
    plaque_photons: float = 4000.0
    plaque_sigma_px: float = 2.2
    visitor_rate: float = 0.02            # per um^2 per minute
    visitor_photons: float = 2500.0
    visitor_speed_nm_s: float = 150.0
    background: float = 20.0              # photons per pixel in the cell
    background_outside: float = 5.0
    background_rise: float = 0.2
    gain_rise: float = 0.5
    excess: float = 1.0
    read_noise_e: float = 1.5
    conversion: float = 0.5               # e- per ADU
    offset: float = 100.0
    seed: int = 0


def _profile(kind: int, n: int, peak: float, rng) -> np.ndarray:
    """An event's photons over its ``n`` frames, before the gain."""
    t = (np.arange(n) + 0.5) / max(n, 1)
    if kind == 0:                                     # abortive: up and down
        top = rng.uniform(0.3, 0.7)
        shape = np.where(t < top, t / top, (1 - t) / (1 - top))
        return peak * np.clip(shape, 0.15, 1.0)
    if kind == 1:                                     # productive: grow, plateau, gone
        return peak * np.clip(t / 0.6, 0.08, 1.0)
    if kind == 2:                                     # plaque: slow fluctuations
        walk = np.cumsum(rng.normal(0, 0.02, n))
        return peak * np.exp(walk - walk.mean())
    return np.full(n, peak)                           # visitor


def simulate_cme(settings: Optional[CMESimulationSettings] = None, **overrides) -> dict:
    """The movie in photons with noise (``photons``, float32), without (``expected``), in camera
    counts (``counts``, uint16); the ``truth`` (arrays per event and ``traces``, its photons per
    frame), the ``gain`` per frame, the ``cell`` mask and the ``settings`` used."""
    from ..cme import integrated_gaussian
    s = CMESimulationSettings(**{**asdict(settings or CMESimulationSettings()), **overrides})
    rng = np.random.default_rng(s.seed)
    h, w = s.shape
    T, dt = int(s.n_frames), float(s.frame_time_s)
    yy, xx = np.mgrid[0:h, 0:w]
    cell = ((xx - (w - 1) / 2) / (0.45 * w)) ** 2 + ((yy - (h - 1) / 2) / (0.45 * h)) ** 2 <= 1.0
    area_um2 = cell.sum() * (s.pixel_nm / 1000.0) ** 2
    minutes = T * dt / 60.0

    def places(n):
        cy, cx = np.nonzero(cell)
        k = rng.integers(0, len(cx), n)
        return cx[k] + rng.uniform(-0.5, 0.5, n), cy[k] + rng.uniform(-0.5, 0.5, n)

    events = []
    longest = (s.productive_min_s + 4 * s.productive_mode_s) / dt
    n_init = rng.poisson(s.initiation_rate * area_um2 * minutes * (T + longest) / T)
    x, y = places(n_init)
    for i in range(n_init):
        kind = 0 if rng.random() < s.abortive_share else 1
        if kind == 0:
            life = max(int(np.ceil(rng.exponential(s.abortive_mean_s) / dt)), 1)
            peak = s.abortive_photons * np.exp(rng.normal(0, s.photon_spread))
        else:
            life = int(np.ceil((s.productive_min_s + rng.rayleigh(s.productive_mode_s)) / dt))
            peak = s.productive_photons * np.exp(rng.normal(0, s.photon_spread))
        start = int(rng.integers(-int(longest), T))
        events.append((kind, start, life, x[i], y[i], peak, 0.0, 0.0))
    n_plaques = rng.poisson(s.plaque_density * area_um2)
    x, y = places(n_plaques)
    for i in range(n_plaques):
        events.append((2, 0, T, x[i], y[i], s.plaque_photons * np.exp(rng.normal(0, s.photon_spread)),
                       0.0, 0.0))
    n_vis = rng.poisson(s.visitor_rate * area_um2 * minutes)
    x, y = places(n_vis)
    for i in range(n_vis):
        angle = rng.uniform(0, 2 * np.pi)
        v = s.visitor_speed_nm_s * dt / s.pixel_nm
        events.append((3, int(rng.integers(0, T)), int(rng.integers(3, 9)), x[i], y[i],
                       s.visitor_photons * np.exp(rng.normal(0, s.photon_spread)),
                       v * np.cos(angle), v * np.sin(angle)))

    gain = 1.0 + s.gain_rise * np.arange(T) / max(T - 1, 1)
    bg_rise = 1.0 + s.background_rise * np.arange(T) / max(T - 1, 1)
    image = np.zeros((T, h, w), np.float64)
    truth = {k: [] for k in ("kind", "first", "last", "x_px", "y_px", "lifetime_s", "start_frame",
                             "end_frame", "cut", "peak")}
    traces = []
    r = 6
    for kind, start, life, x0, y0, peak, vx, vy in events:
        prof = _profile(kind, life, peak, rng)
        frames = np.arange(start, start + life)
        inside = (frames >= 0) & (frames < T)
        if not inside.any():
            continue
        sigma = s.plaque_sigma_px if kind == 2 else s.sigma_px
        trace = np.zeros(T)
        for k in np.flatnonzero(inside):
            f = int(frames[k])
            cx, cy = x0 + vx * k, y0 + vy * k
            if not (0 <= cx < w and 0 <= cy < h):
                continue
            ix0, ix1 = max(int(cx) - r, 0), min(int(cx) + r + 1, w)
            iy0, iy1 = max(int(cy) - r, 0), min(int(cy) + r + 1, h)
            iy, ix = np.mgrid[iy0:iy1, ix0:ix1]
            n = prof[k] * gain[f]
            image[f, iy0:iy1, ix0:ix1] += n * integrated_gaussian(cx, cy, sigma, ix, iy)
            trace[f] = n
        first, last = int(frames[inside][0]), int(frames[inside][-1])
        truth["kind"].append(kind)
        truth["first"].append(first)
        truth["last"].append(last)
        truth["x_px"].append(x0)
        truth["y_px"].append(y0)
        truth["lifetime_s"].append(life * dt)
        truth["start_frame"].append(start)
        truth["end_frame"].append(start + life - 1)
        truth["cut"].append(bool(start < 0 or start + life > T))
        truth["peak"].append(peak)
        traces.append(trace)
    background = np.where(cell, s.background, s.background_outside)
    image += background[None] * bg_rise[:, None, None]
    expected = image
    photons = rng.poisson(expected).astype(np.float64)
    if s.excess > 1:                                   # EM gain: the variance doubled, about
        photons = rng.gamma(np.maximum(photons, 1e-9) / (s.excess - 1), s.excess - 1) * (photons > 0)
    electrons = photons + rng.normal(0, s.read_noise_e, photons.shape)
    counts = np.clip(np.rint(electrons / s.conversion + s.offset), 0, 65535).astype(np.uint16)
    truth = {k: np.asarray(v) for k, v in truth.items()}
    truth["traces"] = np.array(traces) if traces else np.zeros((0, T))
    return {"photons": photons.astype(np.float32), "expected": expected.astype(np.float32),
            "counts": counts, "truth": truth, "gain": gain, "cell": cell, "settings": s}


def camera_of(settings: CMESimulationSettings):
    """The simulated camera, as the fitters read it."""
    from ..metadata import CameraMetadata
    s = settings
    return CameraMetadata(conversion=s.conversion, offset=s.offset,
                          pixelsize_um=(s.pixel_nm / 1000.0, s.pixel_nm / 1000.0),
                          em_on=s.excess > 1, emgain=100.0 if s.excess > 1 else None,
                          read_noise_e=s.read_noise_e, frame_time_ms=1000.0 * s.frame_time_s,
                          exposure_ms=50.0)


def write_movie(path, sim: dict) -> None:
    """The movie as a TIFF stack of counts, with the pixel size and frame interval in ImageJ's
    tags, so File > Open and the fitters read it."""
    import tifffile
    s = sim["settings"]
    tifffile.imwrite(str(path), sim["counts"], imagej=True,
                     resolution=(1000.0 / s.pixel_nm, 1000.0 / s.pixel_nm),
                     metadata={"unit": "um", "finterval": s.frame_time_s, "axes": "TYX"})
