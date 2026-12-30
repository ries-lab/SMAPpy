"""Localization file formats: one registry, one ``load`` for all of them.

Every reader turns a file into smappy's column set -- ``x_nm``, ``y_nm``,
``z_nm``, ``frame``, ``photons``, ``xy_err_nm``, ``sigma_nm``,
``logl_rel``, ... -- keeping any extra column under its own name, and
returns it with a :class:`FileInfo`.  Positions are in nm; the pixel size,
where the format records one, is in the info.

    from smappy.io.formats import load
    locs, info = load("run_sml.mat")
"""
from __future__ import annotations

import io
import json
import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..locs import Localizations
from ..metadata import pixel_sizes
from .column_types import narrow, narrow_all, stored_itemsize


# What a table's metadata says about the session rather than about the
# acquisition of one file: a file's own metadata is everything else
# (`own_metadata`).  Kept out of `FileInfo.metadata`, which would otherwise
# hold a saved session's history and file list inside each of its files.
SESSION_KEYS = ("files", "history", "analyses", "roi", "roi_project", "id_regions", "session",
                "named_transformations", "gui", "bounds", "derived", "grouped")


def own_metadata(metadata: Optional[Dict]) -> Dict:
    return {k: v for k, v in (metadata or {}).items()
            if k not in SESSION_KEYS and not str(k).startswith("_")}


@dataclass
class FileInfo:
    name: str
    path: str
    format: str
    n: int = 0
    pixelsize_nm: Optional[float] = None
    # The file's own metadata -- its camera, its fit, a MINFLUX measurement's
    # sequence -- which `Session.add_file` fills from the file's table.  The
    # table's metadata is the first file's once several are open together;
    # this is where the second file's is kept, saved with the session
    # (``metadata["files"]``) and restored by the undo with the file list.
    metadata: Dict = field(default_factory=dict)
    # the file's frame time in ms (`metadata.frame_time_ms`), kept here and
    # not only in the table's camera metadata, which is the first file's
    # once several are open together
    frame_time_ms: Optional[float] = None
    # the columns the file had when it was read (`Session.add_file`).  Files
    # opened together are one table, in which a column one of them lacks is
    # padding in its rows -- NaN, or 0 for an integer column, which for an id
    # reads "in none" -- so this is what tells "file 2 has no z_nm" from
    # "file 2's z is not a number".  None: not known (a session saved before
    # it was kept).
    columns: Optional[List[str]] = None

    def to_dict(self) -> Dict:
        out = {"name": self.name, "path": self.path, "format": self.format, "n": self.n,
               "pixelsize_nm": self.pixelsize_nm, "frame_time_ms": self.frame_time_ms}
        if self.columns is not None:
            out["columns"] = list(self.columns)
        own = own_metadata(self.metadata)
        if own:
            from .embedded import plain
            out["metadata"] = plain(own)     # its calibration as base64 (`io.embedded`)
        return out

    @classmethod
    def from_dict(cls, d: Dict) -> "FileInfo":
        """Back from `to_dict`; keys an older or newer version wrote that
        this one does not have are left out rather than refused."""
        known = {"name", "path", "format", "pixelsize_nm", "metadata", "frame_time_ms",
                 "columns"}
        out = cls(**{k: v for k, v in d.items() if k in known})
        if isinstance(out.metadata, dict):
            from .embedded import unplain
            out.metadata = unplain(dict(out.metadata))
        if out.columns is not None:
            out.columns = [str(c) for c in out.columns]
        return out


@dataclass
class Column:
    """One column of a file before it is read: what `Reader.catalog` lists
    for the column dialog and the memory estimate."""
    name: str                 # as the table will call it
    rows: int
    itemsize: int             # bytes per row once read (`column_types.stored_itemsize`)
    standard: bool = True     # read by *standard*; False: one of the reader's `drop`

    @property
    def nbytes(self) -> int:
        return self.rows * self.itemsize


#: what a table cannot be without: never left out, whatever the choice
REQUIRED = ("x_nm", "y_nm", "x_pix", "y_pix", "frame", "filenumber")


@dataclass
class Reader:
    name: str
    suffixes: Tuple[str, ...]
    load: Callable[..., Tuple[Localizations, FileInfo]]
    sniff: Optional[Callable[[Path], bool]] = None   # beyond the suffix
    needs: Tuple[str, ...] = ()       # extra arguments a GUI must ask for
    # the file's columns without reading them (`Column`), for the column
    # dialog and the memory estimate; None where the format cannot say
    # cheaply (a csv must be parsed, a MATLAB v5 file read whole)
    catalog: Optional[Callable[[Path], List["Column"]]] = None
    # the columns *standard* leaves out: written by the format and read by
    # nothing downstream (`SML_DROP`)
    drop: Tuple[str, ...] = ()
    # whether `load` takes ``columns`` and reads only those -- what lowers
    # the peak; any other reader's table is cut after it is read
    selects: bool = False
    # whether its columns are narrowed (`column_types`); False for smappy's
    # own files, which round-trip exactly as they were saved
    narrows: bool = True


READERS: List[Reader] = []


def register(reader: Reader) -> Reader:
    READERS.append(reader)
    return reader


def reader_for(path) -> Reader:
    path = Path(path)
    name = path.name.lower()
    candidates = [r for r in READERS if any(name.endswith(s) for s in r.suffixes)]
    for r in candidates:
        if r.sniff is None or r.sniff(path):
            return r
    raise ValueError(f"no reader for {path.name}; known: "
                     + ", ".join(f"{r.name} ({' '.join(r.suffixes)})" for r in READERS))


def load(path, reader: Optional[Reader] = None, columns="standard",
         **kwargs) -> Tuple[Localizations, FileInfo]:
    """Read any known format.  ``kwargs`` go to the reader (a csv mapping, say).

    ``reader`` forces one instead of choosing by the file name, which is how a
    `File/Load/<format>` plugin means what it says: without it a `.hdf5` opened
    as SMAP would quietly be read as smappy.

    ``columns`` says which columns to read: ``"standard"`` (the default) all
    but the reader's `Reader.drop`, None or ``"all"`` every one, or a list of names as
    the table calls them.  `REQUIRED` are read whatever it says.  A reader
    that `selects` reads no others; any other is cut after reading, which
    frees the memory but does not lower the peak.
    """
    reader = reader or reader_for(path)
    keep = wanted_columns(reader, columns)
    if keep is not None and reader.selects:
        kwargs["columns"] = keep
    locs, info = reader.load(Path(path), **kwargs)
    _one_value_per_row(locs, reader, path)
    if keep is not None and not reader.selects:
        locs = _only(locs, keep)
    if reader.narrows:
        # float32 but for time, offsets and integers (`column_types`); a
        # selecting reader has done it column by column already
        locs = Localizations(narrow_all(dict(locs.columns)), locs.metadata)
    info.n = len(locs)
    return with_nm(locs, info.pixelsize_nm), info


def _one_value_per_row(locs: Localizations, reader: Reader, path) -> None:
    """Refuse a column with several values per localization.

    Everything after a reader -- filters, grouping, the renderers -- takes a
    column as one value per row, and a 2-D array went through unnoticed until
    merging broadcast it against a weight, 50 minutes and 51 M rows into a
    session (DECODE-Plex's N x 2 ``phot``, 2026-12-01).  A reader splits such
    an array into a column each (`io.decode`); this is the check that it did,
    when the file is opened rather than when the table is first reduced.
    """
    wide = [f"{name} {np.shape(v)}" for name, v in locs.columns.items() if np.ndim(v) != 1]
    if wide:
        raise ValueError(f"{reader.name} reader: {Path(path).name} gave columns with more "
                         f"than one value per localization: {', '.join(wide)}.  "
                         "This is a bug in the reader; please report it.")


def wanted_columns(reader: Reader, columns) -> Optional[Callable[[str], bool]]:
    """``columns`` (see `load`) as a test of a column's name; None for all."""
    if columns is None or columns == "all":
        return None
    if columns == "standard":
        if not reader.drop:
            return None
        dropped = set(reader.drop) - set(REQUIRED)
        return lambda name: name not in dropped
    if isinstance(columns, str):
        raise ValueError(f"columns: 'all', 'standard' or a list of names, not {columns!r}")
    chosen = set(columns) | set(REQUIRED)
    return lambda name: name in chosen


def _only(locs: Localizations, keep: Callable[[str], bool]) -> Localizations:
    return Localizations({c: v for c, v in locs.columns.items() if keep(c)}, locs.metadata)


def catalog(path, reader: Optional[Reader] = None) -> Optional[List[Column]]:
    """The file's columns before reading (`Column`), or None where its format
    cannot list them cheaply or the file cannot be read."""
    reader = reader or reader_for(path)
    if reader.catalog is None:
        return None
    try:
        found = reader.catalog(Path(path))
    except (OSError, KeyError, ValueError):
        return None
    dropped = set(reader.drop) - set(REQUIRED)
    for c in found:
        c.standard = c.name not in dropped
    return found


def estimate_bytes(found: Sequence[Column], columns="standard") -> int:
    """The memory the columns ``columns`` chooses (see `load`) take once read."""
    if columns is None or columns == "all":
        return sum(c.nbytes for c in found)
    if columns == "standard":
        return sum(c.nbytes for c in found if c.standard or c.name in REQUIRED)
    chosen = set(columns) | set(REQUIRED)
    return sum(c.nbytes for c in found if c.name in chosen)


def with_nm(locs: Localizations, pixelsize_nm: Optional[float] = None
            ) -> Localizations:
    """A table in pixels only, given nm columns as a fit's output has them.

    Everything downstream reads nm, so a file that has only `x_pix` / `y_pix`
    -- a SMAP file without ``xnm``, a csv in pixels -- is converted on the
    way in, with the file's pixel size or, failing that, the default one,
    which the table then records as assumed.
    """
    if "x_nm" in locs or "x_pix" not in locs:
        return locs
    from ..locs import to_nm
    from ..metadata import DEFAULT_PIXELSIZE_NM
    size = pixelsize_nm or locs.metadata.get("pixelsize_nm")
    return to_nm(locs, size or DEFAULT_PIXELSIZE_NM, assumed=not size)


@dataclass
class Writer:
    name: str
    suffixes: Tuple[str, ...]          # the first is the default
    save: Callable[..., Path]
    needs: Tuple[str, ...] = ()        # extra arguments a GUI must ask for


WRITERS: List[Writer] = []


def register_writer(writer: Writer) -> Writer:
    WRITERS.append(writer)
    return writer


def writer_for(path) -> Writer:
    name = Path(path).name.lower()
    for w in WRITERS:
        if any(name.endswith(s) for s in w.suffixes):
            return w
    raise ValueError(f"no writer for {Path(path).name}; known: "
                     + ", ".join(f"{w.name} ({' '.join(w.suffixes)})" for w in WRITERS))


def writer_named(name: str) -> Optional[Writer]:
    """A writer by its name: a suffix alone cannot say Picasso from smappy."""
    return next((w for w in WRITERS if w.name == name), None)


def writer_names() -> List[str]:
    return [w.name for w in WRITERS]


def save(locs, path, metadata=None, **kwargs) -> Path:
    """Write a table in whichever format the name asks for."""
    return writer_for(path).save(locs, Path(path), metadata=metadata, **kwargs)


def name_filter() -> str:
    """A Qt file-dialog filter over every reader."""
    every = " ".join(f"*{s}" for r in READERS for s in r.suffixes)
    parts = [f"Localizations ({every})"]
    parts += [f"{r.name} ({' '.join('*' + s for s in r.suffixes)})" for r in READERS]
    return ";;".join(parts + ["All files (*)"])


def save_filter() -> str:
    """The same, over every writer."""
    parts = [f"{w.name} ({' '.join('*' + s for s in w.suffixes)})" for w in WRITERS]
    return ";;".join(parts + ["All files (*)"])


def reader_names() -> List[str]:
    """For a format dropdown; the order the readers were registered in."""
    return [r.name for r in READERS]


def reader_named(name: str) -> Optional[Reader]:
    return next((r for r in READERS if r.name == name), None)


# ------------------------------------------------------------------ smappy
def _load_smappy(path: Path, columns=None) -> Tuple[Localizations, FileInfo]:
    from .hdf5 import load_localizations
    locs = load_localizations(path, columns)
    cam = (locs.metadata.get("camera") or {})
    px = pixel_sizes(cam.get("pixelsize_um"))
    px = px and px[0]
    return locs, FileInfo(path.name, str(path), "smappy",
                          pixelsize_nm=px * 1000 if px else None, metadata=locs.metadata)


def _is_smappy(path: Path) -> bool:
    import h5py
    try:
        with h5py.File(path, "r") as f:
            # a group of columns; Picasso's /locs is one compound dataset
            return isinstance(f.get("locs"), h5py.Group)
    except OSError:
        return False


def _smappy_catalog(path: Path) -> List[Column]:
    import h5py
    with h5py.File(path, "r") as f:
        return [Column(name, int(d.size), d.dtype.itemsize)
                for name, d in f["locs"].items()]


register(Reader("smappy HDF5", (".hdf5", ".h5"), _load_smappy, _is_smappy,
                catalog=_smappy_catalog, selects=True, narrows=False))


def _save_smappy(locs, path: Path, metadata=None) -> Path:
    from .hdf5 import save_localizations
    return save_localizations(path, locs, metadata)


register_writer(Writer("smappy HDF5", (".hdf5", ".h5"), _save_smappy))


# --------------------------------------------------------------- SMAP sml
SML_COLUMNS = {
    "xnm": "x_nm", "ynm": "y_nm", "znm": "z_nm", "frame": "frame",
    "phot": "photons", "bg": "background", "locprecnm": "xy_err_nm",
    "locprecznm": "z_err_nm", "PSFxnm": "sigma_nm", "PSFynm": "sigma_y_nm",
    "LLrel": "logl_rel", "logLikelihood": "logl", "channel": "channel",
    "xnmerr": "x_err_nm", "ynmerr": "y_err_nm", "zerr": "z_err_nm",
    "photerr": "photons_err", "iterations": "iterations",
    "xpix": "x_pix", "ypix": "y_pix", "PSFxpix": "sigma_pix",
}
# The columns *standard* leaves out of a SMAP file (`Reader.drop`), by the
# names the table gives them: copies and pixel versions of what is kept, read
# by nothing downstream.  Of the 30 columns of a real `_sml.mat` 13 are read
# by anything; the rest stay in by default and are offered in the column
# dialog when a file is too large (`gui.columns_dialog`).  ``filenumber`` is
# never a column of its own here: it splits the table into its files.
SML_DROP = ("xnmf", "ynmf", "xpixf", "ypixf", "xpixerr", "ypixerr", "PSFypix")


def _h5_scalar(group, name):
    """A number or a MATLAB char array stored by ``save -v7.3``."""
    if name not in group:
        return None
    return _h5_value(group[name])


def _h5_value(dataset):
    v = np.array(dataset)
    if v.dtype.kind == "u" and v.dtype.itemsize == 2:      # a char array
        return bytes(v.ravel().astype("uint8")).decode("latin-1").strip("\x00")
    return v.ravel()


def _sml_entries_h5(f) -> List[Tuple[str, Dict]]:
    """``saveloc.file`` of a v7.3 file: each file's name and `_sml_info`.

    SMAP saves every file it had open, and a file of several is common: the
    positions of one experiment loaded together, and the image of averaged
    sites, which SMAP adds as a file of its own.  MATLAB writes one file as
    a struct, its fields the values, and several as a struct array, each
    field a column of references, one per file -- where reading the fields
    as values found nothing, and such a file came in without its pixel size
    and camera.
    """
    import h5py
    file = f["saveloc"].get("file")
    if not isinstance(file, h5py.Group):
        return []
    infos, names = file.get("info"), file.get("name")
    if isinstance(infos, h5py.Dataset) and h5py.check_ref_dtype(infos.dtype):
        infos = [f[r] for r in np.ravel(infos[()])]
        names = ([f[r] for r in np.ravel(names[()])] if isinstance(names, h5py.Dataset)
                 and h5py.check_ref_dtype(names.dtype) else [None] * len(infos))
    elif isinstance(infos, h5py.Group):
        infos, names = [infos], [names]
    else:
        return []
    entries = []
    for inf, name in zip(infos, names):
        name = _h5_value(name) if isinstance(name, h5py.Dataset) else None
        info = (_sml_info(lambda k, inf=inf: _h5_scalar(inf, k))
                if isinstance(inf, h5py.Group) else {})
        entries.append((name if isinstance(name, str) else "", info))
    return entries


def _sml_entries_v5(saveloc) -> List[Tuple[str, Dict]]:
    """The same of a v5-v7 file, read by scipy: ``file`` is one struct or an
    array of them."""
    files = getattr(saveloc, "file", None)
    if files is None:
        return []
    entries = []
    for each in np.ravel(np.asarray(files, dtype=object)):
        inf = getattr(each, "info", None)
        info = (_sml_info(lambda k: np.atleast_1d(getattr(inf, k))
                          if hasattr(inf, k) else None) if inf is not None else {})
        name = getattr(each, "name", "")
        entries.append((name if isinstance(name, str) else "", info))
    return entries


def _superseded(name: str, names) -> bool:
    """Whether another field of the same file wins the column ``name`` maps to.

    ``zerr`` is the fit's axial CRLB and ``locprecznm`` the axial precision
    SMAP derives from it; both map to `z_err_nm`, and read in file order the
    later one silently replaced the other.  ``locprecznm`` is the one SMAP's
    analyses read, so it wins.
    """
    return name == "zerr" and "locprecznm" in names


def _load_sml(path: Path, columns=None) -> Tuple[Localizations, FileInfo]:
    """A SMAP ``_sml.mat``; ``columns`` a test of the table's names, which to
    read (`formats.load`).  A v7.3 file is HDF5 and is read a column at a time,
    each narrowed (`column_types`) before the next is read: read whole as
    double first, a 57 M localization file peaked at twice its table."""
    import h5py
    keep, columns = columns, {}
    entries, sites, filenumber = [], None, None
    try:
        f = h5py.File(path, "r")
    except OSError:
        f = None
    if f is not None:
        with f:
            loc = f["saveloc"]["loc"]
            for name in loc:
                if name == "filenumber" or _superseded(name, loc):
                    continue
                target = SML_COLUMNS.get(name, name)
                if keep is not None and not keep(target):
                    continue
                columns[target] = narrow(target, loc[name][()].ravel())
            if "filenumber" in loc:
                filenumber = np.array(loc["filenumber"]).ravel()
            entries = _sml_entries_h5(f)
            # the sites on their files where the localizations are on theirs
            sites = _sml_sites(f, len(entries) if filenumber is not None else 1)
    else:                                                    # MATLAB v5-v7
        import scipy.io as sio
        m = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
        loc = m["saveloc"].loc
        for name in loc._fieldnames:
            if name == "filenumber" or _superseded(name, loc._fieldnames):
                continue
            target = SML_COLUMNS.get(name, name)
            if keep is not None and not keep(target):
                continue
            columns[target] = narrow(target, np.atleast_1d(getattr(loc, name)))
        if "filenumber" in loc._fieldnames:
            filenumber = np.atleast_1d(loc.filenumber)
        try:
            entries = _sml_entries_v5(m["saveloc"])
        except (AttributeError, TypeError, ValueError):
            pass
    numbers = None
    if filenumber is not None and entries:
        columns, numbers = _in_files(columns, filenumber, len(entries))
    if "frame" in columns:
        columns["frame"] = (np.asarray(columns["frame"]) - 1).astype(np.int64)  # MATLAB is 1-based
    for name in ("channel", "iterations"):
        if name in columns:
            columns[name] = np.asarray(columns[name]).astype(np.int32)
    # the table's metadata is the first file's, as a session's is
    info = entries[0][1] if entries else {}
    metadata = _sml_metadata(path, info)
    if numbers is not None and len(entries) > 1:
        # several files stay several, each with its own name, camera and
        # frame time, as a saved session's do (`session._saved_files`): the
        # positions of an experiment share the camera's coordinates, and as
        # one file each one's sites held the others' localizations
        columns["filenumber"] = numbers.astype(np.int32)
        counts = np.bincount(numbers, minlength=len(entries))
        metadata["files"] = [_sml_file(path, k, name, own, int(counts[k]), columns).to_dict()
                             for k, (name, own) in enumerate(entries)]
    if sites:
        metadata["roi_project"] = sites
    locs = Localizations(columns, metadata)
    return locs, FileInfo(path.name, str(path), "SMAP",
                          pixelsize_nm=_sml_pixel_nm(info), metadata=info)


def _sml_metadata(path: Path, info: Dict) -> Dict:
    """One SMAP file's metadata: its `_sml_info` and its camera."""
    metadata = {"units": "nm", "source": str(path), "smap": info}
    camera = _sml_camera(info)
    if camera:
        metadata["camera"] = camera
    return metadata


def _sml_pixel_nm(info: Dict) -> Optional[float]:
    px = pixel_sizes(info.get("pixelsize_um"))
    return px[0] * 1000 if px else None     # the file's one number: its x pixel


def _sml_file(path: Path, number: int, name: str, info: Dict, n: int,
              columns: Dict) -> FileInfo:
    """File ``number`` (from 0) of a SMAP file of several.  SMAP names it by
    the path it was loaded from, on whichever computer that was: the name
    here is its last part, the path the whole."""
    label = re.split(r"[\\/]", name)[-1] if name else ""
    return FileInfo(label or f"{path.name} [{number + 1}]", name or str(path), "SMAP", n=n,
                    pixelsize_nm=_sml_pixel_nm(info), metadata=_sml_metadata(path, info),
                    columns=[c for c in columns if c != "filenumber"])


def _in_files(columns: Dict[str, np.ndarray], filenumber: np.ndarray,
              n_files: int) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """The rows of SMAP's files, numbered from 1, without those of none, and
    their files numbered from 0.

    A row whose ``filenumber`` names none of the file's files is shown by
    SMAP nowhere.  In the files where they were found (two experiments,
    November 2026: 1,493 of 2.9 M rows and 57,246 of 22.4 M, all with
    ``filenumber`` 0) they were all zeros but for ``class``,
    ``origin`` and ``groupindex`` -- leftovers of a SMAP step -- and read
    as localizations they sat at (0, 0) in frame -1.
    """
    number = np.asarray(filenumber).ravel().astype(np.int64)
    keep = (number >= 1) & (number <= n_files)
    if keep.all():
        return columns, number - 1
    return ({name: np.asarray(values)[keep] for name, values in columns.items()},
            number[keep] - 1)


def _sml_info(get: Callable) -> Dict:
    """The camera's numbers of a SMAP file's ``file.info``; ``get(name)`` is
    the field as an array, or None (or a string) where it is missing."""
    info = {}

    def numbers(name):
        v = get(name)
        if isinstance(v, np.ndarray) and v.size and v.dtype.kind in "fiub":
            return v.ravel()
        return None

    px = numbers("cam_pixelsize_um")
    if px is not None:
        info["pixelsize_um"] = _sml_pixel(px)
    for k in ("numberOfFrames", "conversion", "offset", "emgain",
              "exposure", "timediff"):
        v = numbers(k)
        if v is not None:
            info[k] = float(v[0])
    em = numbers("EMon")
    if em is not None:
        info["EMon"] = bool(em[0])
    roi = numbers("roi")
    if roi is not None and roi.size == 4:
        info["roi"] = [int(v) for v in roi]     # x, y on the chip, w, h
    return info


def _sml_pixel(px: np.ndarray):
    """SMAP's ``cam_pixelsize_um``: one number, or x and y where they differ
    -- they do on some setups (117 x 127 nm), and SMAP scaled `ynm` by the
    second."""
    values = [float(v) for v in np.ravel(px)[:2]]
    return values[0] if len(values) == 1 or values[0] == values[1] else values


def _sml_camera(info: Dict) -> Dict:
    """A SMAP file's camera as smappy keeps it: where a fit of smappy's
    records it, so that what moves `x_pix` as well as `x_nm` (drift) finds
    the pixel size, *File properties* shows the conversion, and the chip
    region places the image (SMAP's `xnm` is ``(xpix + roi x) * pixel``, as
    smappy's).

    SMAP's ``timediff`` is the frame time it measured from the timestamps of
    the first and last frames -- or 1, a placeholder some of its loaders
    write, or the exposure.  A frame cannot be shorter than its exposure, so
    a ``timediff`` below it is the placeholder and is dropped.
    """
    camera = {}
    pixel = pixel_sizes(info.get("pixelsize_um"))
    if pixel is not None and min(pixel) > 0:
        camera["pixelsize_um"] = info["pixelsize_um"]
    for smap, ours in (("conversion", "conversion"), ("offset", "offset"),
                       ("emgain", "emgain"), ("EMon", "em_on"), ("roi", "roi")):
        if info.get(smap) is not None:
            camera[ours] = info[smap]
    exposure = info.get("exposure")
    if exposure is not None and exposure > 0:
        camera["exposure_ms"] = float(exposure)
    cycle = info.get("timediff")
    if cycle is not None and cycle > 0 and cycle >= camera.get("exposure_ms", np.inf):
        camera["frame_time_ms"] = float(cycle)
    return camera


# SMAP's site lines, by the names an ROI's lines take here: ``rotationpos``
# is the line the site image is turned along, which is what `direction` is
SML_LINES = (("rotationpos", "direction"), ("line1", "line1"), ("line2", "line2"))
SML_LISTS = ("list1", "list2", "list3", "list4")
DIRECTION_LINE = "direction"            # `roi_manager.core.DIRECTION`


def _sml_sites(f, n_files: int = 1) -> Optional[dict]:
    """The ROI manager's sites of a v7.3 `_sml.mat`, as an ROI project
    (`ROIProject.from_dict`), or None.  SMAP keeps them as objects, which
    `io.mcos` reads; a v5-v7 file keeps them in a store that is not read."""
    from .mcos import read_objects
    sites = read_objects(f, "saveloc/siteexplorer/sites")
    return sml_sites_project(sites, n_files) if sites else None


def sml_sites_project(sites: List[dict], n_files: int = 1) -> Optional[dict]:
    """SMAP's sites -- each a dict of an ``SEsites`` object's properties --
    as an ROI project.

    A site is an ROI at its ``pos`` (nm), numbered by its SMAP ID, with
    *use* and the comment.  Its lines (µm in SMAP) become named lines in nm:
    the orientation line ``rotationpos`` is `direction`, and its angle the
    ROI's (``ROI.angle``, SMAP's ``rotationpos.angle``), which the ROI
    manager turns the ROI by when *rotate* is on; ``line1`` and ``line2``
    keep their names; a line never drawn is all zeros and is left out.  ``line3``, the shape drawn by hand inside the site, is the ROI's
    polygon: a polygon or free-hand outline as drawn, a rectangle
    (``[x y w h]``) by its corners, an ellipse (``[cx cy a b angle]``) as
    64 vertices; a polyline is not a shape and is left out.  SMAP stores
    that shape as it was drawn on the site image, which it turns along the
    orientation line when *rotate* is on (a setting the file does not keep),
    so for such a site the polygon is turned by that angle.  The keyword
    lists ``list1``-``list4`` become annotations with the keywords SMAP
    offered; a list of nothing but ``empty`` is not one.  A site is on its
    file, SMAP's ``info.filenumber`` counted from 1, where the localizations
    are read as ``n_files`` files; on the first where they are one.  The
    ROI size is not in the file (SMAP keeps it in its GUI's settings), so
    the project's stays.
    """
    rois, lists, numbers = [], {}, []
    for site in sites:
        pos = _numbers(site.get("pos"))
        if pos is None or len(pos) < 2:
            continue
        note = site.get("annotation") or {}
        lines = {}
        for smap, name in SML_LINES:
            line = _numbers((note.get(smap) or {}).get("pos"))
            if line is not None and line.size == 4 and np.any(line):
                lines[name] = (line.reshape(2, 2) * 1000).tolist()
        annotations = {}
        for name in SML_LISTS:
            entry = note.get(name) or {}
            words = entry.get("string")
            words = [words] if isinstance(words, str) else list(words or [])
            words = [str(w).strip() for w in words]
            if not words or words == ["empty"]:
                continue
            lists.setdefault(name, words)
            value = _numbers(entry.get("value"))
            if value is not None and value.size and 1 <= int(value[0]) <= len(words):
                annotations[name] = words[int(value[0]) - 1]
        angle = 0.0
        if DIRECTION_LINE in lines:
            (x0, y0), (x1, y1) = lines[DIRECTION_LINE]
            angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
        file = _numbers((site.get("info") or {}).get("filenumber")
                        if isinstance(site.get("info"), dict) else None)
        file = int(file[0]) - 1 if file is not None and file.size \
            and 1 <= file[0] <= n_files else 0
        ident = _numbers(site.get("ID"))
        number = int(ident[0]) if ident is not None and ident.size else len(rois) + 1
        numbers.append(number)
        use = _numbers(note.get("use"))
        comment = note.get("comments")
        rois.append({"file_id": f"file{file}", "center": [float(pos[0]), float(pos[1])],
                     "number": number, "polygon": _sml_shape(note.get("line3")),
                     "lines": lines, "angle": angle, "use": bool(use[0]) if use is not None and use.size else True,
                     "comment": comment if isinstance(comment, str) else "",
                     "origin": {"method": "SMAP", "name": str(site.get("name") or "")},
                     "annotations": annotations})
    if not rois:
        return None
    names = [DIRECTION_LINE] + [n for _, n in SML_LINES[1:]
                                if any(n in r["lines"] for r in rois)]
    sources = [{"id": f"file{k}", "number": k, "name": ""} for k in range(max(n_files, 1))]
    project = {"format_version": 1, "sources": sources,
               "rois": rois, "next_number": max(numbers) + 1, "line_names": names}
    if lists:
        project["annotation_lists"] = lists
    return project


def _numbers(value) -> Optional[np.ndarray]:
    """A MATLAB number read by `io.mcos` as a flat float array, or None."""
    if value is None or isinstance(value, (str, dict, list)):
        return None
    try:
        return np.asarray(value, dtype=float).ravel()
    except (TypeError, ValueError):
        return None


def _sml_shape(entry) -> Optional[list]:
    """SMAP's ``line3`` as polygon vertices in nm, or None (see
    `sml_sites_project`)."""
    if not isinstance(entry, dict) or entry.get("pos") is None:
        return None
    pos = np.asarray(entry["pos"], dtype=float) * 1000
    if pos.ndim == 2 and pos.shape[1] == 2 and len(pos) >= 3:
        if "polyline" in _roi_function(entry):
            return None
        return pos.tolist()
    flat = pos.ravel()
    if flat.size == 4:                                     # x, y, width, height
        x, y, w, h = flat
        return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]
    if flat.size == 5:                                     # centre, semi-axes, angle
        cx, cy, a, b = flat[:4]
        turn = np.deg2rad(flat[4] / 1000)                  # the angle was not in µm
        t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
        x, y = a * np.cos(t), b * np.sin(t)
        return np.column_stack([cx + x * np.cos(turn) - y * np.sin(turn),
                                cy + x * np.sin(turn) + y * np.cos(turn)]).tolist()
    return None


def _roi_function(entry) -> str:
    """The name of the MATLAB function that drew a ``line3``, or ''."""
    found = entry.get("roifun")
    for item in found if isinstance(found, list) else [found]:
        if isinstance(item, dict):
            handle = item.get("function_handle") or {}
            if isinstance(handle, dict) and isinstance(handle.get("function"), str):
                return handle["function"]
    return ""


def _sml_catalog(path: Path) -> List[Column]:
    """A v7.3 file's columns from its HDF5 header; a v5 file is read whole by
    scipy and is under MATLAB v5's 2 GB a variable anyway, so not listed."""
    import h5py
    with h5py.File(path, "r") as f:
        loc = f["saveloc"]["loc"]
        out = []
        for name in loc:
            if name == "filenumber" or _superseded(name, loc):
                continue
            target = SML_COLUMNS.get(name, name)
            out.append(Column(target, int(loc[name].size),
                              stored_itemsize(target, loc[name].dtype)))
        return out


register(Reader("SMAP", ("_sml.mat", ".mat"), _load_sml,
                lambda p: p.name.endswith("_sml.mat") or _has_saveloc(p),
                catalog=_sml_catalog, drop=SML_DROP, selects=True))


def _has_saveloc(path: Path) -> bool:
    import h5py
    try:
        with h5py.File(path, "r") as f:
            return "saveloc" in f
    except OSError:
        try:
            import scipy.io as sio
            return "saveloc" in sio.whosmat(path).__iter__().__next__()
        except Exception:
            return False


# ---------------------------------------------------------------- MINFLUX
# the records and both of Imspector's layouts: `io.minflux`; the `.msr`
# container with its images and beads: `io.msr`

def _load_minflux(path: Path, valid_only: bool = True, z_scale: float = 1.0,
                  every: bool = False):
    from .minflux import load as load_minflux
    return load_minflux(path, valid_only, z_scale, every)


def _load_msr(path: Path, measurements=None, valid_only: bool = True,
              z_scale: float = 1.0, beads: bool = False, every: bool = False):
    from .msr import load as load_msr
    return load_msr(path, measurements, valid_only, z_scale, beads=beads, every=every)


register(Reader("MINFLUX", (".npy", ".zip", ".json"), _load_minflux))
# `needs`: the GUI asks which measurements and images (`MsrImportDialog`)
register(Reader("Abberior MSR", (".msr",), _load_msr, needs=("measurements",)))


# -------------------------------------------------------------------- csv
# header names we recognise (lower-cased, units stripped) -> smappy column
CSV_NAMES = {
    "x": "x_nm", "y": "y_nm", "z": "z_nm", "xnm": "x_nm", "ynm": "y_nm", "znm": "z_nm",
    "x_nm": "x_nm", "y_nm": "y_nm", "z_nm": "z_nm", "frame": "frame", "t": "frame",
    "intensity": "photons", "photons": "photons", "phot": "photons", "n": "photons",
    "uncertainty": "xy_err_nm", "uncertainty_xy": "xy_err_nm",
    "locprecnm": "xy_err_nm", "xy_err_nm": "xy_err_nm",
    "uncertainty_z": "z_err_nm", "locprecznm": "z_err_nm", "z_err_nm": "z_err_nm",
    "sigma": "sigma_nm", "sigma1": "sigma_nm", "sigma2": "sigma_y_nm", "psfxnm": "sigma_nm",
    "sigma_nm": "sigma_nm", "offset": "background", "bkgstd": "background_std",
    "bg": "background", "background": "background", "channel": "channel",
    "llrel": "logl_rel", "logl_rel": "logl_rel", "id": "id",
}
CSV_REQUIRED = ("x_nm", "y_nm")


def _clean(header: str) -> str:
    h = header.strip().strip('"').lower()
    unit = ""
    if "[" in h:
        h, unit = h.split("[", 1)
        unit = unit.rstrip("]").strip()
    return h.strip().replace(" ", "_"), unit


def csv_delimiter(line: str) -> str:
    """The separator of a delimited line: tab, semicolon or comma, the most
    frequent.  One rule for the reader and the mapping dialog, which used to
    disagree -- and neither split a .tsv."""
    counts = {d: line.count(d) for d in ("\t", ";", ",")}
    best = max(counts, key=lambda d: counts[d])
    return best if counts[best] else ","


def csv_columns(path: Path) -> Tuple[List[str], List[str], bool]:
    """(headers, first data row, has_header) -- what a mapping dialog shows."""
    with open(path, "r", encoding="utf-8-sig") as f:
        first = f.readline().rstrip("\r\n")
        second = f.readline().rstrip("\r\n")
    delimiter = csv_delimiter(first)
    # ThunderSTORM quotes its headers, and quoted they matched no conversion: its frames stayed one too high
    cells = [c.strip().strip('"') for c in first.split(delimiter)]
    has_header = not all(_is_number(c) for c in cells)
    row = [c.strip() for c in (second if has_header else first).split(delimiter)]
    headers = cells if has_header else [f"column {i + 1}" for i in range(len(cells))]
    return headers, row, has_header


def _is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


def guess_csv_mapping(headers: Sequence[str]) -> Dict[str, str]:
    """header -> smappy column, for the headers we recognise."""
    mapping = {}
    for h in headers:
        name, unit = _clean(h)
        target = CSV_NAMES.get(name)
        if target and target not in mapping.values():
            mapping[h] = target
    return mapping


#: length units a delimited file may be written in, and what one is in nm;
#: "px" is the camera pixel, given separately
LENGTH_UNITS = {"nm": 1.0, "um": 1e3, "mm": 1e6, "px": None}
#: the lengths a mapping can name: lateral ones are in pixels when the file
#: is, axial ones never are (a pixel has no depth; Picasso and DECODE write z
#: in nm whatever x and y are in)
LATERAL_LENGTHS = ("x_nm", "y_nm", "xy_err_nm", "x_err_nm", "y_err_nm",
                   "sigma_nm", "sigma_y_nm")
AXIAL_LENGTHS = ("z_nm", "z_err_nm")
INTEGER_COLUMNS = ("channel", "id")


def column_name(header: str, index: int = 0) -> str:
    """A header as a column name: units and anything not a word character
    dropped, ``"chi2"`` from ``"chi2"`` and ``"bkgstd"`` from ``"bkgstd [photon]"``.
    """
    import re
    name, _ = _clean(header)
    name = re.sub(r"\W+", "_", name).strip("_")
    return name or f"column_{index + 1}"


def _whole(values: np.ndarray) -> bool:
    """Whether every value is a whole number that fits a 32-bit integer."""
    return bool(len(values)) and bool(np.all(np.isfinite(values))) \
        and bool(np.all(values == np.round(values))) and bool(np.all(np.abs(values) < 2**31))


def _load_csv(path: Path, mapping: Optional[Dict[str, str]] = None,
              units: str = "nm", pixelsize_nm: Optional[float] = None,
              first_frame: Optional[int] = None, conversion: Optional[str] = None
              ) -> Tuple[Localizations, FileInfo]:
    """A delimited text table, every numeric column of it.

    ``mapping`` is header -> smappy column for the ones that mean something
    to smappy (positions, frame, photons, ...); the recognised names
    (ThunderSTORM, SMAP exports, smappy's own) need none.  Every other column
    is read too, under its header as a name (`column_name`): what a column
    means is the user's business, and an export read back must have what it
    was written with.

    ``units`` is what the mapped lengths are in -- nm, um, mm, or px, which
    needs ``pixelsize_nm`` and scales the lateral ones only.  ``first_frame``
    is the number of the first frame in the file (ThunderSTORM and SMAP count
    from 1, smappy from 0).  Without them, a saved `conversion` whose headers
    the file has supplies them (`io.conversions`), and ``conversion`` names
    one to use whatever the headers.
    """
    from .conversions import conversion_for, conversion_named
    headers, _, has_header = csv_columns(path)
    conv = conversion_named(conversion) if conversion else conversion_for(headers)
    if conv is not None:
        mapping = mapping if mapping is not None else (dict(conv.mapping) or None)
        if units == "nm" and conv.units != "nm":
            units = conv.units
        pixelsize_nm = pixelsize_nm or conv.pixelsize_nm
        first_frame = conv.first_frame if first_frame is None else first_frame
    with open(path, encoding="utf-8-sig") as f:
        delimiter = csv_delimiter(f.readline())
    data = np.genfromtxt(path, delimiter=delimiter, skip_header=1 if has_header else 0,
                         dtype=np.float64, encoding="utf-8-sig", invalid_raise=False)
    data = np.atleast_2d(data)
    if data.shape[1] != len(headers):
        data = data.reshape(-1, len(headers))
    mapping = dict(guess_csv_mapping(headers), **{h.strip().strip('"'): t for h, t in (mapping or {}).items()})
    mapping = {h: t for h, t in mapping.items() if t}
    missing = [c for c in CSV_REQUIRED if c not in mapping.values()]
    if missing:
        raise ValueError(f"{path.name}: no column for {', '.join(missing)}; "
                         f"headers are {headers}. Pass mapping={{header: column}}.")
    if units not in LENGTH_UNITS:
        raise ValueError(f"units must be one of {', '.join(LENGTH_UNITS)}, not {units!r}")
    if units == "px" and not pixelsize_nm:
        raise ValueError("positions in pixels need pixelsize_nm")
    lateral = pixelsize_nm if units == "px" else LENGTH_UNITS[units]
    axial = 1.0 if units == "px" else LENGTH_UNITS[units]
    columns = {}
    for i, h in enumerate(headers):
        values = data[:, i]
        target = mapping.get(h)
        if target is None:
            if not np.isfinite(values).any():
                continue                         # text, or empty
            target = column_name(h, i)
            while target in columns or target in mapping.values():
                target += "_"
        if target == "frame":
            columns[target] = (np.nan_to_num(values) - (first_frame or 0)).astype(np.int64)
        elif target in INTEGER_COLUMNS or (h not in mapping and _whole(values)):
            # a column of whole numbers is an id, a count or a flag -- an id
            # column is what a region is (`docs/regions.md`), and one read
            # back as floats would not be one
            columns[target] = np.nan_to_num(values).astype(np.int32)
        else:
            scale = (lateral if target in LATERAL_LENGTHS
                     else axial if target in AXIAL_LENGTHS else 1.0)
            columns[target] = (values * scale).astype(np.float32)
    if "frame" not in columns:
        columns["frame"] = np.zeros(len(data), np.int64)
    ok = np.isfinite(columns["x_nm"]) & np.isfinite(columns["y_nm"])
    columns = {k: v[ok] for k, v in columns.items()}
    locs = Localizations(columns, {"units": "nm", "source": str(path)})
    return locs, FileInfo(path.name, str(path), "csv",
                          pixelsize_nm=pixelsize_nm if units == "px" else None,
                          metadata={"mapping": mapping, "headers": headers,
                                    "units": units, "first_frame": first_frame or 0,
                                    "conversion": conv.name if conv else None})


#: smappy's columns under ThunderSTORM's headers, which more programs read
#: than any other text format; ThunderSTORM counts frames from 1
THUNDERSTORM_NAMES = {
    "frame": "frame", "x_nm": "x [nm]", "y_nm": "y [nm]", "z_nm": "z [nm]",
    "sigma_nm": "sigma [nm]", "photons": "intensity [photon]",
    "background": "offset [photon]", "xy_err_nm": "uncertainty_xy [nm]",
    "z_err_nm": "uncertainty_z [nm]",
}


def _save_csv(locs, path: Path, metadata=None, columns: Optional[Sequence[str]] = None,
              names: str = "smappy") -> Path:
    """Every column, or ``columns``, as delimited text: a comma for .csv, a
    tab for .tsv and .txt.  ``names`` "smappy" writes smappy's own names and
    frames from 0; "ThunderSTORM" writes its headers and frames from 1, and
    the other columns under their own names."""
    columns = [c for c in (columns or locs.keys()) if c in locs]
    if not columns:
        raise ValueError("no attributes to write")
    thunder = names.lower() == "thunderstorm"
    delimiter = "," if path.suffix.lower() == ".csv" else "\t"
    headers, arrays, formats = [], [], []
    for name in columns:
        values = np.asarray(locs[name])
        if values.ndim != 1:
            continue                              # an array per row: not a column
        if thunder:
            headers.append(THUNDERSTORM_NAMES.get(name, name))
            if name == "frame":
                values = values + 1
        else:
            headers.append(name)
        integer = values.dtype.kind in "iub"
        arrays.append(values.astype(np.int64) if integer else values.astype(np.float64))
        formats.append("%d" if integer else "%.9g")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(delimiter.join(headers) + "\n")
        step = 200_000                            # bounded memory for any size
        for start in range(0, len(locs), step):
            # float64 throughout: "%d" prints an integer stored as a float
            # exactly up to 2^53, which no frame or id comes near
            block = np.column_stack([a[start:start + step].astype(np.float64)
                                     for a in arrays])
            np.savetxt(f, block, fmt=formats, delimiter=delimiter)
    return path


def _load_abbelight(path: Path):
    from .abbelight import load_table
    return load_table(path)


def _is_abbelight(path: Path) -> bool:
    from .abbelight import is_table
    return is_table(path)


register(Reader("Abbelight", (".csv",), _load_abbelight, _is_abbelight))     # before csv, which takes any
register(Reader("csv", (".csv", ".txt", ".tsv"), _load_csv, needs=("mapping",)))
register_writer(Writer("csv", (".csv", ".tsv", ".txt"), _save_csv))


# ------------------------------------------------- Picasso and DECODE (HDF5)

def _load_picasso(path: Path):
    from .picasso import load as load_picasso
    return load_picasso(path)


def _is_picasso(path: Path) -> bool:
    from .picasso import is_picasso
    return is_picasso(path)


def _save_picasso(locs, path: Path, metadata=None, **kwargs) -> Path:
    from .picasso import save as save_picasso
    return save_picasso(locs, path, metadata, **kwargs)


def _load_decode(path: Path):
    from .decode import load as load_decode
    return load_decode(path)


def _is_decode(path: Path) -> bool:
    from .decode import is_decode
    return is_decode(path)


register(Reader("Picasso", (".hdf5", ".h5"), _load_picasso, _is_picasso))
register(Reader("DECODE", (".h5", ".hdf5"), _load_decode, _is_decode))
register_writer(Writer("Picasso", (".hdf5", ".h5"), _save_picasso))
