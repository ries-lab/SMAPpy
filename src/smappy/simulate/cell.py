"""Where a cell is and what the lasers light: the outline molecules live in,
and the lit discs of a widefield microscope's field stop.

M5's kinesin movies (benchmarks/kinesin_sim/measure_movies.py) show both: each
laser lights a disc of the sample with a sharp edge -- about 14 um across in
radius for 488 nm, 13 for 640, the level falling over about a micrometre at
its rim -- and inside it a cell, bright, with a sharp edge too.  Outside the
disc, only excitation leaking past the field stop; the analysis keeps to the
disc, and the simulator puts a flat level there (`outside`).

The outline is a circle whose radius wanders in a few smooth lobes,
``R (1 + sum_k a_k cos(k theta + phi_k))`` for k = 2 .. 5, the a_k Gaussian
of spread falling as 1/k and scaled so that the radius wanders by
*roughness* (its standard deviation over theta, as a share of R); drawn from
the scene's seed alone, so the camera's background and the molecules see
the same cell.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

#: the outline's lobes: cos(k theta) for these k
LOBES = np.arange(2, 6)
#: a filament's or tube's piece shorter than this inside the cell is dropped, nm
MIN_PIECE_NM = 500.0


@dataclass
class Footprint:
    """A cell's outline about ``centre`` (nm), or none (``radius`` 0: the
    cell fills everything)."""
    centre: np.ndarray
    radius: float                    # nm, the mean
    amplitudes: np.ndarray           # of cos(k theta + phase), as shares of the radius
    phases: np.ndarray
    field: float                     # nm, the side of the square field

    @classmethod
    def of(cls, cell, field_nm: float, seed: int) -> "Footprint":
        radius = float(getattr(cell, "footprint_um", 0.0)) * 1000.0
        rng = np.random.default_rng([seed, 10])
        raw = rng.normal(0, 1, len(LOBES)) / LOBES
        phases = rng.uniform(0, 2 * np.pi, len(LOBES))
        spread = np.sqrt(0.5 * np.sum(raw ** 2))             # of the sum over theta
        amplitudes = raw * (float(getattr(cell, "roughness", 0.0)) / max(spread, 1e-12))
        return cls(np.array([field_nm / 2, field_nm / 2]), radius, amplitudes, phases,
                   float(field_nm))

    @property
    def everywhere(self) -> bool:
        return self.radius <= 0

    def edge(self, theta) -> np.ndarray:
        """The outline's radius at angle ``theta``, nm."""
        theta = np.asarray(theta, float)
        wander = np.cos(LOBES * theta[..., None] + self.phases) @ self.amplitudes
        return self.radius * np.maximum(1.0 + wander, 0.05)

    def inside(self, x, y) -> np.ndarray:
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.everywhere:
            return np.ones(np.broadcast(x, y).shape, bool)
        dx, dy = x - self.centre[0], y - self.centre[1]
        return np.hypot(dx, dy) <= self.edge(np.arctan2(dy, dx))

    def cover(self, x, y, pixel_nm: float) -> np.ndarray:
        """The share of a pixel at (x, y) inside the cell: 1 or 0 but along the
        outline, where it falls over one pixel -- a sharp edge, not a jagged one."""
        x, y = np.asarray(x, float), np.asarray(y, float)
        if self.everywhere:
            return np.ones(np.broadcast(x, y).shape)
        dx, dy = x - self.centre[0], y - self.centre[1]
        depth = self.edge(np.arctan2(dy, dx)) - np.hypot(dx, dy)
        return np.clip(depth / pixel_nm + 0.5, 0.0, 1.0)

    def area_um2(self) -> float:
        """The cell's area, um^2 (the field's, without an outline)."""
        if self.everywhere:
            return (self.field / 1000.0) ** 2
        theta = np.linspace(0, 2 * np.pi, 2049)[:-1]
        return float(0.5 * np.mean(self.edge(theta) ** 2) * 2 * np.pi / 1e6)

    def random_points(self, n: int, rng) -> np.ndarray:
        """``n`` points evenly over the cell, (n, 2) nm."""
        if self.everywhere:
            return rng.uniform(0, self.field, (n, 2))
        out = np.zeros((0, 2))
        while len(out) < n:
            p = rng.uniform(0, self.field, (2 * (n - len(out)) + 16, 2))
            out = np.vstack([out, p[self.inside(p[:, 0], p[:, 1])]])
        return out[:n]

    def clip(self, curves: List[np.ndarray]) -> List[np.ndarray]:
        """The pieces of ``curves`` inside the cell, each at least
        `MIN_PIECE_NM` long: a filament ends where the cell does."""
        if self.everywhere:
            return list(curves)
        out = []
        for c in curves:
            keep = self.inside(c[:, 0], c[:, 1])
            edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                piece = c[a:b]
                if len(piece) > 1 and np.hypot(*np.diff(piece[:, :2], axis=0).T).sum() >= MIN_PIECE_NM:
                    out.append(piece)
        return out


def disc(x, y, radius_um: float, edge_um: float, field_nm: float) -> np.ndarray:
    """How much of its laser a point gets, 0 to 1: inside a disc of
    ``radius_um`` about the field's centre, its rim blurred by a Gaussian of
    ``edge_um``; 1 everywhere when the radius is 0."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if radius_um <= 0:
        return np.ones(np.broadcast(x, y).shape)
    from scipy.special import erfc
    d = np.hypot(x - field_nm / 2, y - field_nm / 2)
    if edge_um <= 0:
        return (d <= radius_um * 1000.0).astype(float)
    return 0.5 * erfc((d - radius_um * 1000.0) / (np.sqrt(2.0) * edge_um * 1000.0))


def disc_radius(acquisition, colour: int) -> float:
    """The lit disc's radius for ``colour`` (1 or 2; others as colour 1's), um."""
    if acquisition is None:
        return 0.0
    return float(getattr(acquisition, "disc_2_um" if colour == 2 else "disc_1_um", 0.0))


def lit(acquisition, colour, x, y, field_nm: float) -> np.ndarray:
    """Each point's share of its colour's laser (``colour`` per point)."""
    colour = np.asarray(colour)
    out = np.ones(np.broadcast(colour, np.asarray(x)).shape)
    if acquisition is None:
        return out
    edge = float(getattr(acquisition, "disc_edge_um", 0.0))
    for c in np.unique(colour):
        pick = colour == c
        out[pick] = disc(np.asarray(x)[pick], np.asarray(y)[pick], disc_radius(acquisition, int(c)),
                         edge, field_nm)
    return out


def footprint_of(scene) -> Optional[Footprint]:
    """The scene's cell outline, or None without a cell part."""
    cell = getattr(scene, "cell", None)
    if cell is None:
        return None
    return Footprint.of(cell, scene.field_um * 1000.0, scene.seed)


def summary(scene) -> Dict[str, object]:
    """What the metadata records of the cell and the lit discs."""
    out: Dict[str, object] = {}
    fp = footprint_of(scene)
    if fp is not None and not fp.everywhere:
        out["cell_outline"] = {"centre_nm": fp.centre.tolist(), "radius_nm": fp.radius,
                               "amplitudes": fp.amplitudes.round(4).tolist(),
                               "phases": fp.phases.round(4).tolist(),
                               "lobes": LOBES.tolist(), "area_um2": round(fp.area_um2(), 2)}
    a = getattr(scene, "acquisition", None)
    if a is not None and (a.disc_1_um > 0 or a.disc_2_um > 0):
        out["lit_discs_um"] = {"centre_nm": [scene.field_um * 500.0] * 2,
                               "colour_1": a.disc_1_um, "colour_2": a.disc_2_um,
                               "edge": a.disc_edge_um}
    return out
