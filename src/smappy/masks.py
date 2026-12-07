"""A mask from an image: which localizations lie where an image is bright.

A widefield picture of mitochondria, a rendering of the localizations blurred to the diffraction
limit, a cell outline: thresholded, each is a region of any shape -- a network with holes, many
pieces -- which no ROI drawn by hand follows.  So the mask is never made into polygons: each
localization reads the pixel it lies on (`ImageData.values_at`, nearest pixel, the image's own
place and pixel size), and is inside where that pixel is at or above the threshold.  Outside the
image is outside.

The threshold is Otsu's (Otsu 1979): the level that best splits the image's pixel values into two
classes, by the variance between them, over a 256-bin histogram of the finite values -- the
middle of the best levels where several split alike, not the first.  Works for
a picture with a clear foreground and background; for an image whose bright part is small (a few
spots on a dark field), a typed threshold is the better choice.

Why here and not in a plugin: Mark region and Remove Localizations both use it, and a script gets
the same mask from two arrays.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

#: Otsu's histogram: enough bins for a 16-bit picture's levels to separate, few enough to be cheap
OTSU_BINS = 256


def otsu_threshold(values: np.ndarray, bins: int = OTSU_BINS) -> float:
    """The level that maximises the between-class variance of ``values`` (Otsu 1979), the upper
    edge of the last bin of the dark class.  Non-finite values are left out."""
    v = np.asarray(values, np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        raise ValueError("the image has no finite pixels to threshold")
    low, high = float(v.min()), float(v.max())
    if high <= low:
        raise ValueError("the image is flat: nothing to threshold")
    counts, edges = np.histogram(v, bins=bins, range=(low, high))
    centres = (edges[:-1] + edges[1:]) / 2
    weight = np.cumsum(counts).astype(np.float64)               # pixels at or below each bin
    total = weight[-1]
    mean_below = np.cumsum(counts * centres)
    with np.errstate(invalid="ignore", divide="ignore"):
        m0 = mean_below / weight
        m1 = (mean_below[-1] - mean_below) / (total - weight)
        between = weight * (total - weight) * (m0 - m1) ** 2
    between[~np.isfinite(between)] = -1.0
    # every level in an empty stretch of the histogram splits the pixels alike: the middle of the
    # best ones, not the first, which sits on the edge of the dim class's noise
    best = np.flatnonzero(between >= between.max() * (1 - 1e-9))
    return float(edges[int(best[len(best) // 2]) + 1])


def image_mask(x, y, image, threshold: Optional[float] = None, frame: Optional[int] = None):
    """``(inside, threshold)``: whether each point (``x``, ``y`` in nm) lies on a pixel of
    ``image`` (`images.ImageData`) at or above ``threshold``, and the threshold used -- Otsu's of
    the plane when None."""
    plane = np.asarray(image.plane_at(image.frame if frame is None else frame), np.float32)
    level = otsu_threshold(plane) if threshold is None else float(threshold)
    values = image.values_at(x, y, plane=plane)
    # outside the image `values_at` gives 0, which a threshold above 0 already calls outside;
    # one at or below 0 would take everything beyond the image in, so that is ruled out too
    ny, nx = plane.shape
    back = np.linalg.inv(image.grid)
    u = back[0, 0] * np.asarray(x, np.float64) + back[0, 1] * np.asarray(y, np.float64) + back[0, 2]
    v = back[1, 0] * np.asarray(x, np.float64) + back[1, 1] * np.asarray(y, np.float64) + back[1, 2]
    on = (u >= 0) & (u < nx) & (v >= 0) & (v < ny)
    return on & (values >= level), level
