"""Picasso's HDF5 localization files (Jungmann lab), read and written.

What Picasso (``picassosr``, checked against 0.11.3's ``io.save_locs`` and
``lib.ensure_sanity``, and 1.0.0's ``io.load_locs`` and ``legacy``) puts in a
file:

* ``/locs`` -- **one** compound dataset, a record per localization.  That is
  how it is told from smappy's own HDF5, whose ``/locs`` is a group of
  columns.  ``x``, ``y``, ``sx``, ``sy``, ``lpx``, ``lpy`` are in **nm**
  since Picasso 1.0 and in **camera pixels** before it; ``z`` and ``lpz`` in
  **nm** in both; ``frame`` counts from 0, as here.
* the format -- the root attribute ``picasso_format``, "MAJOR.MINOR", which
  Picasso writes since 1.0 and which alone says which unit the file is in: a
  file without it is in camera pixels.  The unit is never guessed from the
  numbers, and a major version this reader does not know is refused, as
  Picasso itself refuses it: a new one means the content changed its meaning.
* the metadata -- a list of dicts, one per processing step, as JSON in a
  ``/metadata`` dataset since Picasso 0.9 and as a ``.yaml`` beside the file
  before that (and still, by default).  ``Width``, ``Height`` and ``Frames``
  are required when Picasso opens a file, ``Pixelsize`` (nm) is what turns
  pixels into nm.

Reading keeps every field: the ones smappy has a name for get it, the rest
keep Picasso's (``net_gradient``, ``ellipticity``, ``d_zcalib``, a linked
table's ``len`` and ``n``).  ``group``, Picasso's *pick*, is read as
``pick_id``: it is an id column -- every per-region tool runs on picks -- and
``group`` would read as smappy's blink grouping (``group_id``), which it is
not.  Picasso's other lengths (``sx_unc``, ``std_x``, ``area``, ``d_zcalib``,
...) are passed through as they are, so they too are in nm from a 1.0 file
and in camera pixels from an older one.

Writing produces the fields Picasso's Render needs, in camera pixels and
without the format marker: Picasso 1.0 converts such a file as it opens it,
and an older Picasso can read no other.  Picasso's own loader
drops every row with a NaN anywhere, a negative position, width or
precision, or a position outside ``Width`` x ``Height``; the writer drops
them itself and says how many, rather than let them vanish in Picasso.

A table of merged blinks is written as Picasso writes a linked one
(``postprocess.link``): ``len``, the event's frames from its first to its
last, dark frames included, and ``n``, its localizations, with
``photon_rate``, the photons per localization.  Localizations have none of
the three, as in Picasso's unlinked files.  The grouped table does not keep
a blink's last frame, so it is read from the localizations
(`group.last_frames`).

The metadata list is Picasso's record of what was done to the file, one
entry per step, and Picasso reads a key from the **last** entry that has it
(``lib.get_from_metadata``).  A file that came from Picasso keeps its list,
and this program's entry is appended -- with the image's size and pixel
size, which then win, and the steps the session's log has -- as Picasso
appends its own; so a file that goes Picasso -> smappy -> Picasso keeps its
history.  The ranges of a *Filter* step are in the file's unit, and Picasso
1.0 converts them with the localizations of a file without the marker, so
those of a 1.0 file are written back in camera pixels (`_in_pixels`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..locs import Localizations

#: Picasso field -> smappy column; pixel columns are converted to nm on the
#: way in by `formats.with_nm`, with the file's pixel size
READ_NAMES = {
    "x": "x_pix", "y": "y_pix", "lpx": "x_err_pix", "lpy": "y_err_pix",
    "sx": "sigma_pix", "sy": "sigma_y_pix", "bg": "background",
    "z": "z_nm", "lpz": "z_err_nm", "group": "pick_id",
}
#: the same fields since Picasso 1.0, whose lengths are in nm
READ_NAMES_NM = {name: target.replace("_pix", "_nm")
                 for name, target in READ_NAMES.items()}
#: the root attribute with the file's format; its major versions read here
FORMAT_ATTR = "picasso_format"
FORMAT_MAJOR = 1
#: Picasso's columns in camera pixels before 1.0, with the power of the pixel
#: size that takes them to nm (its ``legacy.LEGACY_PIXEL_COLUMNS``);
#: ``convexhull`` is an area or, for 3D clusters, a volume
PIXEL_POWERS = {
    "x": 1, "y": 1, "lpx": 1, "lpy": 1, "sx": 1, "sy": 1, "sx_unc": 1,
    "sy_unc": 1, "std_x": 1, "std_y": 1, "x_pick_rot": 1, "y_pick_rot": 1,
    "d_zcalib": 0.5, "area": 2, "volume": 3,
}
INTEGER_FIELDS = ("frame", "group", "n", "len")


def is_picasso(path: Path) -> bool:
    import h5py
    try:
        with h5py.File(path, "r") as f:
            return isinstance(f.get("locs"), h5py.Dataset)
    except OSError:
        return False


def format_version(path: Path) -> Optional[Tuple[int, int]]:
    """The file's format, ``(major, minor)``; None for a file without one,
    written before Picasso 1.0 or by another program, in camera pixels.

    A version this reader does not know, or cannot make out, is an error:
    read as either unit the positions could be wrong by the pixel size."""
    import h5py
    with h5py.File(path, "r") as f:
        if FORMAT_ATTR not in f.attrs:
            return None
        value = f.attrs[FORMAT_ATTR]
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    found = re.fullmatch(r"\s*(\d+)\.(\d+)\s*", str(value))
    if found is None:
        raise ValueError(
            f"{Path(path).name} gives its Picasso format as {value!r}, which is not a "
            f"version (MAJOR.MINOR), so the unit of its positions is not known.")
    major, minor = int(found[1]), int(found[2])
    if major != FORMAT_MAJOR:
        raise ValueError(
            f"{Path(path).name} is in Picasso's format {major}.{minor}; this version of "
            f"SMAPpy reads {FORMAT_MAJOR}.x, and files from before Picasso 1.0, which "
            f"have no format version. A newer SMAPpy may read it.")
    return major, minor


def read_info(path: Path) -> List[Dict]:
    """The metadata list: the embedded ``/metadata`` JSON, or the ``.yaml``
    beside the file, or nothing.

    Picasso 1.0 keeps the picks of a step in ``/pick_regions`` and only a
    reference to them in the list; they are put back into it, since a table
    or a file made from this one has no such group."""
    import h5py
    with h5py.File(path, "r") as f:
        raw = f["metadata"][()] if "metadata" in f else None
        stored = f.get("pick_regions")
        picks = ({name: stored[name][()] for name in stored}
                 if isinstance(stored, h5py.Group) else {})
    return [_with_picks(entry, picks) for entry in _info_list(path, raw)]


def _with_picks(entry: Dict, picks: Dict) -> Dict:
    """``entry`` with its reference to ``/pick_regions`` resolved, or as it
    is where there is none or it leads nowhere."""
    reference = entry.get("Picks")
    found = (re.search(r"\(/pick_regions/(\d+)\)", reference)
             if isinstance(reference, str) else None)
    if found is None or found[1] not in picks:
        return entry
    raw = picks[found[1]]
    try:
        return {**entry, "Picks": json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))}
    except ValueError:
        return entry


def _info_list(path: Path, raw) -> List[Dict]:
    if raw is not None:
        try:
            info = json.loads(raw.decode() if isinstance(raw, bytes) else str(raw))
            return [d for d in info if isinstance(d, dict)]
        except (ValueError, TypeError):
            pass
    sidecar = path.with_suffix(".yaml")
    if sidecar.exists():
        import yaml
        try:
            # Picasso writes its YAML in the locale's encoding, cp1252 on
            # Windows: a non-ASCII path in it is replaced, the numbers survive
            text = sidecar.read_text(encoding="utf-8", errors="replace")
            return [d for d in yaml.safe_load_all(text) if isinstance(d, dict)]
        except yaml.YAMLError:
            pass
    return []


def from_info(info: Sequence[Dict], key: str):
    """The value of ``key`` in the steps' metadata as Picasso's
    ``lib.get_from_metadata`` reads it: from the last step with one."""
    return next((d[key] for d in reversed(list(info)) if d.get(key)), None)


def unwritten(dataset) -> bool:
    """A table with rows declared and nothing ever written into it.

    HDF5 reads what was never written as the fill value, so such a file
    loads without complaint as millions of localizations at frame 0 and
    (0, 0) -- one 1.5 kB file declared 16.6 million (a converter that made
    the dataset by its shape and stopped before its data, November 2026).
    Data kept outside the file (external raw files, a virtual dataset) has
    no storage here either and is not this."""
    import h5py
    if not dataset.shape or dataset.shape[0] == 0:
        return False
    plist = dataset.id.get_create_plist()
    if plist.get_layout() not in (h5py.h5d.CONTIGUOUS, h5py.h5d.CHUNKED):
        return False
    return plist.get_external_count() == 0 and dataset.id.get_storage_size() == 0


def load(path: Path):
    import h5py

    from ..columns import add_xy_err
    from .formats import FileInfo
    version = format_version(path)       # before the table, which may be large
    names = READ_NAMES if version is None else READ_NAMES_NM
    with h5py.File(path, "r") as f:
        if unwritten(f["locs"]):
            raise ValueError(
                f"{Path(path).name} declares {f['locs'].shape[0]:,} localizations but "
                f"holds none: its /locs table was made and never written, so every row "
                f"would read as 0. Whatever wrote the file stopped before its data.")
        records = f["locs"][...]
    columns = {}
    for name in records.dtype.names:
        values = records[name]
        target = names.get(name, name)
        if name in INTEGER_FIELDS:
            columns[target] = values.astype(np.int64 if name == "frame" else np.int32)
        elif values.dtype.kind == "f":
            columns[target] = values.astype(np.float32)
        else:
            columns[target] = values
    info = read_info(path)
    px = from_info(info, "Pixelsize")
    px = float(px) if px else None
    metadata = {"source": str(path), "picasso": info}
    if version is not None:
        # what `formats.with_nm` adds to a table in pixels: this one it
        # leaves alone, and the export needs the pixel size to go back
        add_xy_err(columns)
        metadata.update(picasso_format="%d.%d" % version, units="nm")
        if px:
            metadata["pixelsize_nm"] = px
    return (Localizations(columns, metadata),
            FileInfo(path.name, str(path), "Picasso", pixelsize_nm=px,
                     metadata={"picasso": info}))


# ------------------------------------------------------------------- write

def _extent(locs: Localizations, x_pix: np.ndarray, y_pix: np.ndarray) -> Tuple[int, int]:
    """The camera image Picasso is told about: the chip region the fit read,
    which the positions are on, or the image a Picasso file said it came
    from, or else as much as the positions need.  This program's entry is
    the last of the list, which Picasso reads first, so it must not say less
    than the file it came from did."""
    camera = locs.metadata.get("camera") or {}
    roi = camera.get("roi") if isinstance(camera, dict) else None
    width = int(np.ceil(np.nanmax(x_pix))) + 1 if len(x_pix) else 1
    height = int(np.ceil(np.nanmax(y_pix))) + 1 if len(y_pix) else 1
    if roi is not None and len(roi) == 4:
        width = max(width, int(roi[0]) + int(roi[2]))
        height = max(height, int(roi[1]) + int(roi[3]))
    before = _before(locs)
    width = max(width, int(from_info(before, "Width") or 0))
    height = max(height, int(from_info(before, "Height") or 0))
    return width, height


def _before(locs: Localizations) -> List[Dict]:
    """The metadata list the table's Picasso file came with, if it did."""
    before = locs.metadata.get("picasso")
    return [d for d in before if isinstance(d, dict)] if isinstance(before, list) else []


def _linked(locs: Localizations, events: Optional[Localizations]
            ) -> Tuple[Optional[Dict[str, np.ndarray]], bool]:
    """Picasso's fields of a linked table -- ``len``, ``n``, ``photon_rate``
    -- and whether ``len`` had to be guessed; None for localizations.

    A table merged here (``metadata["grouped"]``) has its blinks' sizes in
    `n_in_group`; their length needs their last frame, from ``events``, the
    localizations they were merged from.  A blink not found there, or no
    ``events`` at all, is given ``len`` = ``n``, which is right only without
    dark frames.  A table read from a linked Picasso file keeps the ``len``
    and ``n`` it came with.
    """
    from ..group import last_frames
    guessed = False
    if locs.metadata.get("grouped") and "n_in_group" in locs:
        n = np.asarray(locs["n_in_group"], np.int64)
        first = np.asarray(locs["frame"], np.int64)
        last = (last_frames(events, locs["group_id"])
                if events is not None and "group_id" in locs
                else np.full(len(n), -1, np.int64))
        found = last >= first
        guessed = not found.all()
        length = np.where(found, last - first + 1, n)
    elif "len" in locs and "n" in locs:
        n, length = np.asarray(locs["n"], np.int64), np.asarray(locs["len"], np.int64)
    else:
        return None, False
    out = {"len": length, "n": n}
    if "photons" in locs:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["photon_rate"] = np.asarray(locs["photons"], np.float64) / n
    return out, guessed


def _group_ids(values) -> np.ndarray:
    """An id column as Picasso's ``group``: whole numbers.  On merged blinks
    an id written as a recipe is a float (its reduction); a row with none is
    -1 there."""
    values = np.asarray(values)
    if values.dtype.kind == "f":
        values = np.where(np.isfinite(values), np.rint(values), -1)
    return values.astype(np.int32)


def records(locs: Localizations, group: Optional[str] = None,
            events: Optional[Localizations] = None
            ) -> Tuple[np.ndarray, Dict, int, List[str]]:
    """The table as Picasso's records: ``(records, info, dropped, filled)``.

    ``group`` names an id column written as Picasso's ``group`` (its picks),
    ``cluster_id`` say.  ``events`` are the localizations a table of merged
    blinks was made from, for each blink's last frame (`_linked`).
    ``dropped`` counts the rows Picasso would refuse; ``filled`` the fields
    the table has no column for, written as 0 -- and ``len``, when it was
    taken to be ``n``.
    """
    from ..locs import in_pixels, table_pixel_sizes
    px = float(np.mean(table_pixel_sizes(locs)))      # raises with the reason
    x, y = in_pixels(locs, "x_pix", "y_pix")
    filled: List[str] = []

    def pixels(*names):
        for name in names:
            nm = name.replace("_pix", "_nm")
            if nm in locs or name in locs:
                return in_pixels(locs, name)
        return None

    def column(*names):
        return next((np.asarray(locs[n], np.float64) for n in names if n in locs), None)

    fields = {
        "frame": np.asarray(locs["frame"]).astype(np.uint32),
        "x": x, "y": y,
        "photons": column("photons"),
        "sx": pixels("sigma_x_pix", "sigma_pix"),
        "sy": pixels("sigma_y_pix", "sigma_pix"),
        "bg": column("background"),
        "lpx": pixels("x_err_pix", "xy_err_pix"),
        "lpy": pixels("y_err_pix", "xy_err_pix"),
    }
    for name in ("photons", "sx", "sy", "bg", "lpx", "lpy"):
        if fields[name] is None:
            filled.append(name)
            fields[name] = np.zeros(len(locs))
    big, small = np.maximum(fields["sx"], fields["sy"]), np.minimum(fields["sx"], fields["sy"])
    with np.errstate(divide="ignore", invalid="ignore"):
        fields["ellipticity"] = np.where(big > 0, (big - small) / big, 0.0)
    fields["net_gradient"] = np.zeros(len(locs))
    if "z_nm" in locs:
        fields["z"] = np.asarray(locs["z_nm"], np.float64)
        fields["lpz"] = column("z_err_nm")
        if fields["lpz"] is None:
            filled.append("lpz")
            fields["lpz"] = np.zeros(len(locs))
    if group:
        if group not in locs:
            raise ValueError(f"no attribute {group!r} to write as Picasso's group")
        fields["group"] = _group_ids(locs[group])
    linked, guessed = _linked(locs, events)
    if linked is not None:
        fields.update(linked)
        if guessed:
            filled.append("len")

    width, height = _extent(locs, x, y)
    keep = (x < width) & (y < height)
    for name, values in fields.items():
        if values.dtype.kind == "f":
            keep &= np.isfinite(values)
        if name in ("x", "y", "lpx", "lpy", "lpz", "photons", "ellipticity", "sx", "sy"):
            keep &= values >= 0
    integer = {"frame": np.uint32, "group": np.int32, "len": np.int32, "n": np.int32}
    dtype = [(name, integer.get(name, np.float32)) for name in fields]
    out = np.zeros(int(keep.sum()), dtype=dtype)
    for name, values in fields.items():
        out[name] = values[keep]
    frames = locs.metadata.get("n_frames") or (int(np.max(locs["frame"])) + 1 if len(locs) else 0)
    frames = max(int(frames), int(from_info(_before(locs), "Frames") or 0))
    info = {"Generated by": "smappy", "Width": width, "Height": height,
            "Frames": int(frames), "Pixelsize": px}
    return out, info, int(len(locs) - keep.sum()), filled


def _plain(value):
    """``value`` as JSON has it -- tuples as lists, numpy numbers as numbers
    -- so that the JSON and the YAML writer both take it."""
    return json.loads(json.dumps(value, default=lambda v: v.item()
                                 if hasattr(v, "item") else str(v)))


def steps(history: Optional[Sequence[Dict]]) -> List[Dict]:
    """The session's log as the steps of this program's metadata entry: the
    loads and what changed the table, with their settings."""
    return [{k: e[k] for k in ("time", "what", "text", "settings") if k in e}
            for e in history or ()
            if isinstance(e, dict) and (e.get("changed") or e.get("what") == "load")]


def _pixel_power(name: str, columns: Sequence[str]) -> Optional[float]:
    """The power of the pixel size in a Picasso column, None for no length:
    its ``legacy.column_power``, which `_in_pixels` must undo exactly."""
    if name == "convexhull":
        return 3 if {"std_z", "z"} & set(columns) else 2
    if name in PIXEL_POWERS:
        return PIXEL_POWERS[name]
    base = re.sub(r"_(mean|std|min|max)$", "", name)
    return 1 if PIXEL_POWERS.get(base) == 1 else None


def _in_pixels(info: Sequence[Dict], px: float, columns: Sequence[str]) -> List[Dict]:
    """A 1.0 file's metadata list for a file in camera pixels: the ranges of
    its Filter steps over the pixel size.  Picks need nothing, since each
    regions entry says its own format."""
    out = []
    for entry in info:
        entry = dict(entry)
        if (entry["Step"] == "Filter" if "Step" in entry
                else "Filter" in str(entry.get("Generated by", ""))):
            for name, value in entry.items():
                power = _pixel_power(str(name), columns)
                if (power is not None and isinstance(value, (list, tuple)) and len(value) == 2
                        and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                for v in value)):
                    entry[name] = [v / px ** power for v in value]
        out.append(entry)
    return out


def metadata_list(locs: Localizations, entry: Dict,
                  history: Optional[Sequence[Dict]] = None,
                  columns: Sequence[str] = ()) -> List[Dict]:
    """What the file's metadata says: the list a Picasso file came with
    (`load` keeps it in ``metadata["picasso"]``) and this program's entry
    appended, with its steps.  ``columns`` are the written fields, which
    decide the unit of a 1.0 file's range of ``convexhull``."""
    from .. import __version__
    entry = {**entry, "Generated by": f"smappy {__version__}"}
    done = steps(history)
    if done:
        entry["Steps"] = done
    before = _before(locs)
    if locs.metadata.get("picasso_format"):
        before = _in_pixels(before, entry["Pixelsize"], columns)
    return _plain(before + [entry])


def save(locs: Localizations, path: Path, metadata=None, group: Optional[str] = None,
         report: Optional[Callable[[str], None]] = None,
         events: Optional[Localizations] = None) -> Path:
    """Write a Picasso file and its ``.yaml``; ``report`` hears what was
    dropped or filled in.  The steps in the metadata are those of
    ``metadata["history"]``, else of the table's own; ``events`` as for
    `records`."""
    import h5py
    import yaml
    rows, entry, dropped, filled = records(locs, group, events)
    history = (metadata or {}).get("history")
    info = metadata_list(locs, entry, locs.metadata.get("history")
                         if history is None else history, rows.dtype.names)
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", data=rows)
        f.create_dataset("metadata", data=json.dumps(info))
    path.with_suffix(".yaml").write_text(yaml.safe_dump_all(info, sort_keys=False),
                                         encoding="utf-8")
    if report is not None:
        if dropped:
            report(f"{dropped} localizations left out: Picasso refuses a NaN, a "
                   "negative position, width or precision, or a position off the image")
        zeros = [f for f in filled if f != "len"]
        if zeros:
            report(f"no attribute for {', '.join(zeros)}: written as 0")
        if "len" in filled:
            report("len written as n for blinks whose localizations were not "
                   "given: right only without dark frames")
    return path
