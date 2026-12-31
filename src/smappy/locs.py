"""Localizations: fit results as a table.

The fitter measures in **camera pixels**, and the table is built in them
(`fit_to_localizations`); :func:`to_nm` converts it at the end of the
pipeline.  A fit's output keeps the nm columns only: the pixel ones were a
second copy of every position, precision and width (24 bytes a localization
for a 2D fit, 20 for 3D), read by nothing but the channel registration, and
the pixel size is in the metadata, so `in_pixels` gives them back.  The
candidate positions `peak_x_pix` / `peak_y_pix` stay: they are where the
peak finder found the spot on the chip, which registration and the
two-channel pairing work with.

Two things are undone here because they are properties of the camera, not
units: the ROI offset on the chip is added to the pixel coordinates, so
positions from different acquisition ROIs are comparable, and photon counts are
scaled back by the EMCCD excess-noise factor the fitter was shielded from.

z is the exception: it comes from the calibration's ``dz`` in nm and has no
pixel equivalent, so ``z_nm`` is always in nm.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence, Dict, Iterator, Optional, Tuple

import numpy as np

from .columns import add_xy_err
from .metadata import CameraMetadata, pixel_sizes
from .psf import FitResult, PSFModel
from .fit_rois import ROIStack


@dataclass
class Localizations:
    """A table of localizations: named columns of equal length."""

    columns: Dict[str, np.ndarray] = field(default_factory=dict)
    metadata: Dict[str, object] = field(default_factory=dict)

    # the arrays `columns` are views into; see `extend`
    _buffers: Dict[str, np.ndarray] = field(default_factory=dict, init=False,
                                            repr=False, compare=False)

    def __len__(self) -> int:
        return 0 if not self.columns else len(next(iter(self.columns.values())))

    def __getitem__(self, key):
        if isinstance(key, str):
            return self.columns[key]
        return Localizations({k: v[key] for k, v in self.columns.items()},
                             dict(self.metadata))

    def __contains__(self, key: str) -> bool:
        return key in self.columns

    def __iter__(self) -> Iterator[str]:
        return iter(self.columns)

    def keys(self):
        return self.columns.keys()

    def extend(self, other: "Localizations") -> None:
        """Append another table with the same columns.

        Each column is kept in a buffer with room to spare and exposed as a
        view of exactly the used length, so a table that is appended to many
        times -- a live acquisition, one block every few seconds -- does not
        copy everything on every block.  `compact` gives the spare room back.
        """
        if not self.columns:
            self.columns = {k: np.asarray(v) for k, v in other.columns.items()}
            self._buffers = dict(self.columns)
            return
        if set(self.columns) != set(other.columns):
            raise ValueError(
                f"attribute mismatch: {sorted(set(self.columns) ^ set(other.columns))}")

        n, m = len(self), len(other)
        if m == 0:
            return
        for k in self.columns:
            column = self.columns[k]
            values = np.asarray(other.columns[k])
            dtype = np.result_type(column.dtype, values.dtype)
            buffer = self._buffers.get(k)
            if (buffer is None or buffer.dtype != dtype
                    or buffer.shape[0] < n + m
                    or column.base is not buffer):
                # 1.5 rather than 2: appending stays amortized O(1) while the
                # spare capacity stays a fraction of a table that is already
                # the largest thing in memory
                buffer = np.empty(max(n + m, int((n + m) * 1.5)), dtype=dtype)
                buffer[:n] = column
                self._buffers[k] = buffer
            buffer[n:n + m] = values
            self.columns[k] = buffer[:n + m]

    def snapshot(self) -> "Localizations":
        """The table as it is now, untouched by any later `extend`.

        A new table over the same arrays, so it costs nothing: `extend` writes
        only past the end of what is there, or into a new buffer, and replaces
        the views in *this* table's `columns` -- never in the snapshot's.  It
        is what a live table hands to anything that reads it on another
        thread, or keeps it while the fit goes on adding to the original.
        """
        return Localizations(dict(self.columns), dict(self.metadata))

    def compact(self) -> "Localizations":
        """Release the spare capacity left by `extend`."""
        self.columns = {k: np.array(v, copy=True) for k, v in self.columns.items()}
        self._buffers = dict(self.columns)
        return self

    def __str__(self) -> str:
        return (f"{len(self)} localizations, columns: "
                f"{', '.join(sorted(self.columns))}")


def fit_to_localizations(result: FitResult, rois: ROIStack, model: PSFModel,
                         cam: CameraMetadata) -> Localizations:
    """Convert raw fit output into a localization table, in camera pixels."""
    p = model.unpack(result)
    excess = cam.excess_noise
    roi_x, roi_y = cam.roi_offset

    # ROI pixel -> image pixel
    # -> chip pixel, by adding the offset of the acquisition ROI
    x_pix = rois.to_image_x(p["x_roi"]) + roi_x
    y_pix = rois.to_image_y(p["y_roi"]) + roi_y

    cols: Dict[str, np.ndarray] = {
        "frame": rois.candidates.frame.astype(np.int64),
        "x_pix": x_pix,
        "y_pix": y_pix,
        "photons": p["photons"] * excess,
        "background": p["background"] * excess,
        "x_err_pix": p["x_err_pix"],
        "y_err_pix": p["y_err_pix"],
        "photons_err": p["photons_err"] * excess,
        "background_err": p["background_err"] * excess,
        "logl": result.logl,
        # log-likelihood per pixel, comparable between ROI sizes and cameras
        "logl_rel": result.logl * excess / rois.roisize ** 2,
        "peak_x_pix": rois.candidates.x + roi_x,
        "peak_y_pix": rois.candidates.y + roi_y,
        "iterations": result.iterations.astype(np.int32),
    }

    if "z_nm" in p:  # z has no pixel equivalent: it comes from the calibration
        cols["z_nm"] = p["z_nm"]
        cols["z_err_nm"] = p["z_err_nm"]
    for name in ("sigma_pix", "sigma_x_pix", "sigma_y_pix", "sigma_x_err_pix", "sigma_y_err_pix"):
        if name in p:
            cols[name] = p[name]

    add_xy_err(cols)

    for key, value in cols.items():
        if key not in ("frame", "iterations"):
            cols[key] = np.asarray(value, dtype=np.float32)

    return Localizations(cols, {"units": "pixel"})


# columns in pixels, and the nm name they get; z is already in nm
# Filter bounds that belong to the table rather than to the session:
# ``metadata[KEPT_BOUNDS] = {field: [lo, hi]}``, opened on every layer when
# the table is loaded.  Remove Localizations' hide flag is the one that needs
# it -- the rows it hides are still in the file, and without its bound a
# reopened file showed them all again.
KEPT_BOUNDS = "kept_bounds"

_PIXEL_COLUMNS = {
    "x_pix": "x_nm", "y_pix": "y_nm",
    "x_err_pix": "x_err_nm", "y_err_pix": "y_err_nm",
    "peak_x_pix": "peak_x_nm", "peak_y_pix": "peak_y_nm",
    "xy_err_pix": "xy_err_nm",
    "sigma_pix": "sigma_nm", "sigma_x_pix": "sigma_x_nm",
    "sigma_y_pix": "sigma_y_nm", "sigma_err_pix": "sigma_err_nm",
    "sigma_x_err_pix": "sigma_x_err_nm", "sigma_y_err_pix": "sigma_y_err_nm",
    # an unlinked two-channel fit: the partner's position against the link's
    "dx_pix": "dx_nm", "dy_pix": "dy_nm",
}


#: which axis a pixel column measures along.  A column that is neither -- a
#: precision, a width -- is scaled by the mean, which is exact for the square
#: pixels almost every microscope has and the only sensible answer otherwise.
_AXIS = {"x_pix": 0, "x_err_pix": 0, "peak_x_pix": 0, "sigma_x_pix": 0,
         "sigma_x_err_pix": 0, "dx_pix": 0,
         "y_pix": 1, "y_err_pix": 1, "peak_y_pix": 1, "sigma_y_pix": 1,
         "sigma_y_err_pix": 1, "dy_pix": 1}


def _base_column(name: str):
    """``sigma_pix_ch1`` -> ``sigma_pix``; anything else unchanged.

    A per-channel column is the same quantity as the one it is a channel of,
    so it converts the same way and measures along the same axis.  The paired
    two-channel fits write both spellings into one table, and a table where
    ``sigma_pix`` had become ``sigma_nm`` while ``sigma_pix_ch1`` was still in
    pixels would be a trap.
    """
    head, sep, tail = name.rpartition("_ch")
    return head if sep and tail.isdigit() else name


def _nm_name(name: str):
    """What a column is called in nm, or None if it is not a length in pixels."""
    if name in _PIXEL_COLUMNS:
        return _PIXEL_COLUMNS[name]
    base = _base_column(name)
    if base is not name and base in _PIXEL_COLUMNS:
        return _PIXEL_COLUMNS[base] + name[len(base):]
    return None


#: the pixel columns a fit's output keeps: the candidate positions on the
#: chip, where the peak finder put them, not a measurement of the emitter
KEPT_PIXEL_COLUMNS = ("peak_x_pix", "peak_y_pix")


def to_nm(locs: Localizations, pixelsize_nm, assumed: bool = False,
          keep_pixels: bool = True) -> Localizations:
    """Return a copy with nm columns for the pixel ones.

    ``keep_pixels`` keeps the pixel columns beside them, as a file loaded in
    pixels does (`io.formats.with_nm`): they are what the file has.  A fit
    passes False and keeps only `KEPT_PIXEL_COLUMNS`.  The pixel size goes
    into the metadata either way -- assumed or not -- so `in_pixels` gives
    the rest back exactly.  Everything downstream -- rendering, grouping,
    every analysis -- reads the nm columns.

    ``pixelsize_nm`` is one number, or x and y for a camera whose pixels are
    not square -- one number means the same in both directions.  ``z_nm`` is
    already in nm and is left untouched.
    """
    if not locs.columns:
        return locs
    x_nm, y_nm = pixel_sizes(pixelsize_nm)
    mean_nm = 0.5 * (x_nm + y_nm)

    columns = {}
    for name, values in locs.columns.items():
        columns[name] = values
        target = _nm_name(name)
        if target is None or target in locs.columns:
            continue
        axis = _AXIS.get(_base_column(name))
        scale = mean_nm if axis is None else (x_nm, y_nm)[axis]
        columns[target] = np.asarray(values, dtype=np.float32) * np.float32(scale)
    # scaled by the mean above; derived again so that it stays the RMS of the
    # two errors when the pixels are not square
    add_xy_err(columns)
    if not keep_pixels:
        columns = {name: values for name, values in columns.items()
                   if _nm_name(name) is None or name in KEPT_PIXEL_COLUMNS}

    metadata = dict(locs.metadata)
    metadata["units"] = "pixel+nm" if keep_pixels else "nm"
    # one number for everything that wants a scale, both when they differ:
    # a tool that asks "how big is a pixel" wants an answer, not a pair
    metadata["pixelsize_nm"] = float(mean_nm)
    if x_nm != y_nm:
        metadata["pixelsize_nm_xy"] = [float(x_nm), float(y_nm)]
    if assumed:
        metadata["pixelsize_assumed"] = True
    return Localizations(columns, metadata)


def table_pixel_sizes(locs: Localizations) -> Tuple[float, float]:
    """The camera pixel, x and y in nm, that the table's nm columns were made with.

    What `to_nm` recorded (``pixelsize_nm_xy`` when the pixels are not
    square, else ``pixelsize_nm``), or else the camera's ``pixelsize_um``.
    """
    meta = locs.metadata
    sizes = pixel_sizes(meta.get("pixelsize_nm_xy") or meta.get("pixelsize_nm"))
    if sizes is None:
        camera = meta.get("camera")
        micron = pixel_sizes(camera.get("pixelsize_um")
                             if isinstance(camera, dict) else None)
        sizes = None if micron is None else (micron[0] * 1e3, micron[1] * 1e3)
    if sizes is None or not all(np.isfinite(sizes)) or min(sizes) <= 0:
        raise ValueError("the table does not record its pixel size, so its nm "
                         "attributes cannot be put back into camera pixels")
    return sizes


def in_pixels(locs: Localizations, *names: str):
    """Columns in camera pixels, by their pixel names (``"x_pix"``, ...).

    A fit's table has the nm columns only, so each is the nm column divided
    by the pixel size along its axis (`table_pixel_sizes`; a precision or a
    width by the mean of the two, as `to_nm` scaled it).  A table that has
    the pixel column itself -- a file saved in pixels -- gives that.  One
    name gives an array, several a tuple; float64 either way.
    """
    out = []
    for name in names:
        if name in locs:
            out.append(np.asarray(locs[name], np.float64))
            continue
        target = _nm_name(name)
        if target is None:
            raise KeyError(f"{name} is not an attribute in pixels")
        if target not in locs:
            raise KeyError(f"no {name} or {target} in the table; it has "
                           f"{', '.join(sorted(locs.keys()))}")
        x_nm, y_nm = table_pixel_sizes(locs)
        axis = _AXIS.get(_base_column(name))
        scale = 0.5 * (x_nm + y_nm) if axis is None else (x_nm, y_nm)[axis]
        out.append(np.asarray(locs[target], np.float64) / scale)
    return out[0] if len(out) == 1 else tuple(out)


def valid(locs: Localizations, max_fit_distance: Optional[float] = None
          ) -> np.ndarray:
    """Mask of usable localizations.

    Drops non-finite results, and -- if ``max_fit_distance`` is given (in
    pixels) -- fits that ran away from their candidate position.  Since the
    fitter no longer clamps x and y to the ROI centre, this is where such fits
    are rejected rather than silently parked on a boundary.
    """
    mask = np.ones(len(locs), dtype=bool)
    for key in ("x_pix", "y_pix", "photons"):
        mask &= np.isfinite(locs[key])
    if "z_nm" in locs:
        mask &= np.isfinite(locs["z_nm"])
    if max_fit_distance is not None:
        mask &= (np.abs(locs["x_pix"] - locs["peak_x_pix"]) < max_fit_distance)
        mask &= (np.abs(locs["y_pix"] - locs["peak_y_pix"]) < max_fit_distance)
    return mask


def concat(tables: "Sequence[Localizations]") -> Localizations:
    """Stack tables that need not share columns; a missing one is NaN.

    Integer columns missing from a table stay integer: an id (`ids.is_id`)
    is -1 there, in none, and any other (``frame``, a flag) 0.  A float
    column that is float32 in one table and float64 in another stays
    float32 -- numpy's promotion would double it for all of them -- unless it
    is a time or an offset (`io.column_types.keeps_float64`).  Metadata
    comes from the first table.
    """
    from .ids import NONE, is_id
    from .io.column_types import keeps_float64
    tables = [t for t in tables if len(t)]
    if not tables:
        return Localizations({}, {})
    names = []
    for t in tables:
        names += [n for n in t.columns if n not in names]
    columns = {}
    for name in names:
        parts = []
        dtypes = [np.asarray(t[name]).dtype for t in tables if name in t]
        dtype = np.result_type(*dtypes)
        if dtype == np.float64 and np.dtype(np.float32) in dtypes \
                and not any(keeps_float64(name, t[name]) for t in tables
                            if name in t and np.asarray(t[name]).dtype == np.float64):
            dtype = np.dtype(np.float32)
        fill = (NONE if is_id(name) else 0) if dtype.kind in "iu" else np.nan
        if fill == NONE and dtype.kind == "u":
            dtype = np.result_type(dtype, np.int64) if dtype.itemsize >= 4 else np.int32
        if dtype.kind in "iu" and any(name not in t for t in tables):
            pass                      # keep the column integer
        elif fill is np.nan and dtype.kind not in "f":
            dtype = np.float32
        for t in tables:
            parts.append(np.asarray(t[name], dtype=dtype) if name in t
                         else np.full(len(t), fill, dtype=dtype))
        columns[name] = np.concatenate(parts)
    return Localizations(columns, dict(tables[0].metadata))


def frames_apart(locs: Localizations) -> np.ndarray:
    """``frame``, shifted per file so that no two files share a frame.

    Files opened together keep their own frame numbers, so frame 120 of one
    and frame 121 of another look consecutive to anything that pairs
    localizations across frames (the pairwise displacement, the bead pairs of a
    channel registration) -- and since both files are in the same camera
    coordinates, such a pair is a plausible-looking wrong one.  File ``k``'s
    frames move up by ``k`` times twice the longest file, so a frame gap
    shorter than a file never crosses into the next one, and within a file
    every gap is what it was.  A table of one file comes back unchanged.
    """
    frame = np.asarray(locs["frame"], np.int64)
    if "filenumber" not in locs or not len(frame):
        return frame
    files = np.asarray(locs["filenumber"], np.int64)
    if files.min() == files.max():
        return frame
    stride = 2 * (int(frame.max()) - min(int(frame.min()), 0) + 1)
    return frame + files * stride
