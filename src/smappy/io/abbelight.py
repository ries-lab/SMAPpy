"""Acquisitions of Abbelight's software (NEO): plain BigTIFFs, and everything about them in files beside them.

Read from a SAFe 180's data of 2026-11-19 (software 2.18.4 Alpha 3).  A project is a folder with a
``<name>.abl`` and a folder per acquisition; an acquisition holds one uncompressed TIFF per movie
(``ROI.tif``, or ``00h00m07s384_[638]_Epi_Z0_XY1_ROI.tif`` in a scenario of several positions), which says
nothing but its size.  The rest, all optional here, since a user copies what they think they need:

* ``<project>.abl`` (JSON, in the folder above): the pixel, the exposure, the sensor, the date and the images
  of every acquisition.  An acquisition is found in it by the id of its ``AcquisitionDynamicsParams.json``,
  else by its folder's name: the paths in it are the acquisition computer's.
* ``modality.json``: the objective and the pixel; absent from a scenario's acquisitions.
* ``AcquisitionDynamicsParams.json``: the lasers, each with its changes.  A change is placed by its *time*:
  its ``frameIdx`` counts frames of the live view as well.  In a scenario it describes the moment before the
  start (its one 638 nm laser is off there), so a scenario's lasers are read from ``scenario.ablscenario``.
* ``<image>_Timestamp.txt``: the time of every frame, which the frame time is taken from.  One acquisition's
  exposure reads 44 ms in the ``.abl`` and 50 ms in its scenario, with frames 50.0 ms apart.

`tags` gives these Micro-Manager's names where it has one, as `fourpi_capture` does, so the camera and
microscope databases read them as they read any file, and ``abbelight.<...>`` for what the microscope's entry
makes its devices.

**Three things are not in the files.**  The camera's model and serial number: it is recognised by its sensor's
size.  Where a cropped image lies on the chip (the ``.abl`` gives the whole sensor for a 548 x 548 image):
taken as its centre, which the same cells imaged whole and cropped to 521 x 521 showed to the pixel.  And what
a z stack looks like: its fields (``z stack``, ``Focus z positions``) were empty in what was read, so a stack
is said to be one and its step is left to the user.

`load_table` reads the localizations the software exports, ``Nano-2D_drifted.csv`` and ``Nano-2D_stable.csv``.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Tuple

import numpy as np

from .tiff import ImageSource, _open_files  # tiff imports this module only inside its functions

PARAMS_NAME = "AcquisitionDynamicsParams.json"
MODALITY_NAME = "modality.json"
SCENARIO_NAME = "scenario.ablscenario"
#: the camera's name as a Micro-Manager device: the prefix of its tags
DEVICE = "Abbelight"
PREFIX = "abbelight."

#: the picture the software renders of its localizations, beside the movie: never camera frames
RENDERED = re.compile(r"^image_.*\(\d+(?:\.\d+)?nmPix\)\.tiff?$", re.IGNORECASE)
#: a scenario's image: ``00h00m07s384_[638]_Epi_Z0_XY1_ROI.tif``
SCENARIO_IMAGE = re.compile(r"_\[(?P<laser>[^\]]*)\]_(?P<angle>[^_]+)_Z(?P<z>\d+)_XY(?P<xy>\d+)_", re.IGNORECASE)
_TIFF = (".tif", ".tiff")


# -------------------------------------------------------------- the side files

def is_rendered(path) -> bool:
    """Whether ``path`` is named as the software names the picture it renders of its localizations."""
    return bool(RENDERED.match(Path(path).name))


@lru_cache(maxsize=64)
def _json_at(path: str, stamp: float) -> Optional[dict]:
    try:
        found = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _json(path: Path) -> dict:
    """A side file, read once per change of it; {} where it is absent or cannot be read."""
    try:
        return _json_at(str(path), path.stat().st_mtime) or {}
    except OSError:
        return {}


def _folder(path) -> Path:
    path = Path(path)
    return path if path.is_dir() else path.parent


def _basename(recorded) -> str:
    return PureWindowsPath(str(recorded or "")).name          # splits on / and \ alike


def acquisitions(project: dict) -> List[dict]:
    """A project's acquisitions, in the order they were taken."""
    return [a for s in project.get("Sequences") or [] for a in (s.get("Acquisition") or [])]


def entry(folder) -> Tuple[dict, dict]:
    """``(acquisition, project)``: the acquisition in ``folder`` as a project's ``.abl`` has it, and the
    project; two {} where there is none."""
    folder = Path(folder).absolute()
    own = _json(folder / PARAMS_NAME).get("Id")
    for where in (folder.parent, folder):
        for path in sorted(where.glob("*.abl")):
            project = _json(path)
            found = acquisitions(project)
            for test in (lambda a: own and a.get("Dynamics params file id") == own,
                         lambda a: _basename(a.get("Path")) == folder.name):
                for a in found:
                    if test(a):
                        return a, project
    return {}, {}


def _recorded_images(acquisition: dict) -> List[dict]:
    """The images an acquisition saved, as the ``.abl`` lists them, each with its camera's index."""
    return [dict(f, camera=c.get("Camera index", 0))
            for c in acquisition.get("Saved images") or [] for f in c.get("Files") or []]


def timestamp_file(image) -> Optional[Path]:
    """The frames' times beside an image: ``ROI.tif`` -> ``Timestamp.txt``; None where there is none."""
    image = Path(image)
    stem = image.name.rsplit(".", 1)[0]
    path = image.with_name((stem.rsplit("_", 1)[0] + "_" if "_" in stem else "") + "Timestamp.txt")
    return path if path.is_file() else None


def timestamps(image) -> Optional[np.ndarray]:
    """When each frame was taken, seconds since 1970; None where the file is absent or is not one."""
    path = timestamp_file(image)
    if path is None:
        return None
    try:
        times = np.loadtxt(path, delimiter=",", skiprows=1, usecols=1, ndmin=1, dtype=np.float64)
    except (OSError, ValueError, IndexError):
        return None
    return times if len(times) else None


def images(folder) -> List[Path]:
    """The camera images of the acquisition in ``folder``, in the order taken: those its ``.abl`` lists,
    or without one those with their own times beside them.  Never the picture rendered of the localizations,
    nor a TIFF someone put there."""
    folder = Path(folder)
    listed = [folder / _basename(f.get("File path")) for f in _recorded_images(entry(folder)[0])]
    if listed:
        return [p for p in listed if p.is_file()]
    return [p for p in sorted(folder.iterdir())
            if p.suffix.lower() in _TIFF and not is_rendered(p) and timestamp_file(p)]


def is_acquisition(folder) -> bool:
    """Whether ``folder`` is one the software wrote: its own file is in it, or a project lists it."""
    folder = Path(folder)
    return folder.is_dir() and ((folder / PARAMS_NAME).is_file() or bool(entry(folder)[0]))


def is_abbelight(path) -> bool:
    """Whether ``path`` is an acquisition's folder with images in it, or one of those images."""
    path = Path(path)
    if path.is_file() and (path.suffix.lower() not in _TIFF or is_rendered(path)):
        return False
    folder = _folder(path)
    if not is_acquisition(folder):
        return False
    found = images(folder)
    return bool(found) if path.is_dir() else path.name in {p.name for p in found}


# -------------------------------------------------------------------- the tags

def _scenario_step(image: Path, n_frames: int) -> dict:
    """The imaging step of a scenario that took ``image``: the steps repeat at every position, so it is
    counted from the image's place among the acquisition's.  {} unless the step's frames are the image's."""
    def imaging(node):
        for child in node.get("children") or []:
            if child.get("type") == "imaging":
                yield child
            yield from imaging(child)

    steps = list(imaging(_json(image.parent / SCENARIO_NAME)))
    names = [p.name for p in images(image.parent)]
    if not steps or image.name not in names:
        return {}
    step = steps[names.index(image.name) % len(steps)]
    return step if step.get("nbFrame") == n_frames else {}


def _lasers(folder: Path, t0: Optional[float]) -> Tuple[Dict[str, object], List[Tuple[float, str, object]]]:
    """``(state, changes)`` of the light source: each laser's settings as the movie started at ``t0``, and
    ``(time, setting, value)`` of those made while it ran."""
    state, changes = {}, []
    for name, history in (_json(folder / PARAMS_NAME).get("Light source") or {}).items():
        if not name.startswith("LASER_"):
            continue
        for change in sorted(history or [], key=lambda c: c.get("timestamp", 0.0)):     # stable: the last wins
            if t0 is None or change.get("timestamp", 0.0) <= t0 + 1e-3:
                state[name] = change.get("value")
            else:
                changes.append((float(change["timestamp"]), name, change.get("value")))
    return state, sorted(changes, key=lambda c: c[0])


def _model(acquisition: dict, project: dict) -> str:
    """``SAFe180`` from ``SAFe180NanoSingle2D``.  A scenario's acquisition leaves it empty, and is then given
    its project's, if that names one only."""
    def of(a):
        found = re.match(r"SAFe\d+", str(a.get("hardware_System") or ""))
        return found.group(0) if found else ""
    models = {of(a) for a in acquisitions(project)} - {""}
    return of(acquisition) or (models.pop() if len(models) == 1 else "")


def pixel_nm(folder) -> Optional[float]:
    """The pixel in the sample as the software has it, nm."""
    value = entry(folder)[0].get("Pixel nano size (nm)") or _json(Path(folder) / MODALITY_NAME).get("pixel size")
    return float(value) if value else None


def _camera(acquisition: dict, index: int = 0) -> dict:
    return next((c for c in acquisition.get("Cameras") or [] if c.get("Camera index", 0) == index), {})


def corner(camera: dict, shape: Tuple[int, int]) -> Optional[Tuple[int, int]]:
    """Where on the chip an image's first pixel is, ``(x, y)``: the chip's centre less half the image, which
    the files never say (module docstring).  None without the sensor's size, or binned."""
    width, height = int(camera.get("Sensor width (px)") or 0), int(camera.get("Sensor height (px)") or 0)
    h, w = shape
    if int(camera.get("Camera binning") or 1) != 1 or w > width or h > height:
        return None
    return (width - w) // 2, (height - h) // 2


def tags(image, shape: Tuple[int, int], n_frames: int, times: Optional[np.ndarray] = None) -> Dict[str, object]:
    """What the side files say of ``image`` (module docstring), under Micro-Manager's names where it has one."""
    image = Path(image)
    folder = image.parent
    acquisition, project = entry(folder)
    modality = _json(folder / MODALITY_NAME)
    recorded = next((f for f in _recorded_images(acquisition) if _basename(f.get("File path")) == image.name), {})
    index = recorded.get("camera", 0)
    camera = _camera(acquisition, index)
    step = _scenario_step(image, n_frames)
    out: Dict[str, object] = {"Core-Camera": DEVICE}

    started = acquisition.get("Date time")
    if not started and times is not None:
        started = datetime.fromtimestamp(times[0]).isoformat(timespec="seconds")
    if started:
        out["StartTime"] = str(started)
    pixel = pixel_nm(folder)
    if pixel:
        out["PixelSizeUm"] = pixel / 1000.0
    exposure = step.get("exposure") or 1000.0 * float(camera.get("Exposure time (sec)") or 0.0)
    if exposure:
        out["Exposure-ms"] = round(float(exposure), 4)
    if times is not None and len(times) > 1:
        out[f"{DEVICE}-ActualInterval-ms"] = round(1000.0 * float(np.median(np.diff(times))), 3)
    if camera.get("Readout speed (sec)"):
        out[f"{DEVICE}-ReadoutTime-ms"] = round(1000.0 * float(camera["Readout speed (sec)"]), 4)
    if camera.get("Sensor width (px)") and camera.get("Sensor height (px)"):
        out[f"{DEVICE}-Sensor"] = f"{camera['Sensor width (px)']} x {camera['Sensor height (px)']}"
        out[f"{DEVICE}-Binning"] = int(camera.get("Camera binning") or 1)
    at = corner(camera, shape)
    if at is not None:
        out["ROI"] = f"{at[0]}-{at[1]}-{shape[1]}-{shape[0]}"

    stack = bool(acquisition.get("z stack"))
    out.update(Slices=n_frames if stack else 1, Frames=1 if stack else n_frames)

    own = {"model": _model(acquisition, project), "system": acquisition.get("hardware_System"),
           "detection": acquisition.get("Detection modality"), "tirf_position": acquisition.get("TIRF position"),
           "camera_index": index if len(acquisition.get("Cameras") or []) > 1 else None,
           "imaging": (modality.get("features") or {}).get("imagingType"),
           "color": (modality.get("features") or {}).get("color")}
    for name, part in (modality.get("references") or {}).items():
        if name.startswith("Objective"):
            own.update(objective=" ".join(str(part.get(k) or "") for k in ("manufacturer", "reference")).strip(),
                       magnification=part.get("magnification"), NA=part.get("numerical aperture"))
            if own["NA"]:
                own["NA"] = round(float(own["NA"]), 4)                       # written from single precision
    named = SCENARIO_IMAGE.search(image.name)
    if named:
        own.update(laser=named["laser"], illumination=named["angle"], position=int(named["xy"]))
    for wheel in step.get("filterWheel") or []:
        own[f"filter.{wheel.get('wheelId')}"] = wheel.get("filterId")
    if step:
        for laser in step.get("lasers") or []:
            own[f"laser_{laser.get('id')}.percent"] = laser.get("power") if laser.get("isTurnedOn") else 0
    elif not (folder / SCENARIO_NAME).is_file():
        state, _ = _lasers(folder, None if times is None else float(times[0]))
        for k in sorted({name.split("_")[1] for name in state}):
            on = state.get(f"LASER_{k}_On", True)
            own[f"laser_{k}.percent"] = state.get(f"LASER_{k}_PowerPercentage", 0) if on else 0
    out.update({PREFIX + k: v for k, v in own.items() if v not in (None, "")})
    return out


# ------------------------------------------------------------------ the images

@dataclass
class AbbelightSource(ImageSource):
    """One movie of an acquisition; its metadata is in the files beside it."""

    #: when each frame was taken, seconds since 1970 (`timestamps`)
    times: Optional[np.ndarray] = field(default=None, repr=False)
    #: ``(time, setting, value)`` of the lasers' changes while it ran (`_lasers`)
    changes: List[Tuple[float, str, object]] = field(default_factory=list, repr=False)
    _start: Dict[str, object] = field(default_factory=dict, repr=False)

    def frame_metadata(self, page, index: int) -> Optional[dict]:
        """The frame's time since the first and, where a laser was changed during the movie, its settings."""
        if self.times is None or index >= len(self.times):
            return None
        now = float(self.times[index])
        md: Dict[str, object] = {"ElapsedTime-ms": round(1000.0 * (now - float(self.times[0])), 3)}
        if self.changes:
            md.update(self._start)
            md.update({name: value for t, name, value in self.changes if t <= now})
        return md


def open_abbelight(path) -> AbbelightSource:
    """The movie ``path`` as an `ImageSource`; of a folder its longest, the first of those: a scenario takes
    a snapshot before each movie, and the snapshot is what a folder's first image is."""
    path = Path(path)
    if path.is_dir():
        found = images(path)
        if not found:
            raise FileNotFoundError(f"no camera images of Abbelight's in {path}")
        path = max(found, key=lambda p: p.stat().st_size)         # max keeps the first of equals
    source = _open_files([path])
    times = timestamps(path)
    state, changes = {}, []
    if times is not None and not (path.parent / SCENARIO_NAME).is_file():
        state, changes = _lasers(path.parent, float(times[0]))
        changes = [c for c in changes if c[0] <= times[-1]]
    changed = {name for _, name, _ in changes}
    return AbbelightSource(
        files=source.files, shape=source.shape, dtype=source.dtype, n_frames=source.n_frames,
        n_frames_declared=None, mm_metadata={}, summary=tags(path, source.shape, source.n_frames, times),
        header=source.header, times=times, changes=changes,
        _start={name: value for name, value in state.items() if name in changed})


# ----------------------------------------------------------- the localizations

#: said of a table whose y could not be turned over
UPSIDE_DOWN = ("the height of the images it was fitted from is not known (the project's .abl, or the images, beside "
               "it say), so y is left as Abbelight writes it, running up where SMAPpy's runs down")


def is_table(path) -> bool:
    """Whether ``path`` is a table the software exported: ``Nano-...csv`` in an acquisition's folder, with
    the headers ThunderSTORM writes.  Anywhere else it cannot be told from ThunderSTORM's, and is read as that."""
    path = Path(path)
    if not path.name.lower().startswith("nano-") or not is_acquisition(path.parent):
        return False
    from .formats import csv_columns
    try:
        return path.stat().st_size == 0 or {"x [nm]", "y [nm]"} <= set(csv_columns(path)[0])
    except (OSError, UnicodeDecodeError):
        return False


def _image_shape(folder: Path) -> Optional[Tuple[int, int]]:
    """``(height, width)`` of the acquisition's images; None where it is not known, or they are not all alike."""
    import tifffile
    shapes = {(int(f["Image height (px)"]), int(f["Image width (px)"])) for f in _recorded_images(entry(folder)[0])
              if f.get("Image height (px)") and f.get("Image width (px)")}
    if not shapes:
        for p in images(folder):
            with tifffile.TiffFile(p) as tf:
                shapes.add(tuple(int(v) for v in tf.pages[0].shape[:2]))
    return shapes.pop() if len(shapes) == 1 else None


def load_table(path):
    """``(locs, FileInfo)`` of the software's exported localizations.

    It writes ThunderSTORM's headers, and read as ThunderSTORM's the table is upside down: its y runs up from
    the image's lower edge, where every image and fit here runs down from the upper.  Turned over, 1815
    isolated molecules fitted by both programs agreed to 2 nm.  Turning needs the image's height, so a table
    without its acquisition is left as written, and says so.  And it is moved to where the image lies on the
    chip (`corner`), as a fit here is, so the two lie on each other.

    The table called *stable* is the *drifted* one after the software's drift correction.  It is written in
    blocks of 500 frames, each backwards, so it is put in order of the frames here; and the correction has
    no value for the last frame of a block, whose rows have no position and are left out (834 of 388 358).

    The photons are the software's: about twice those fitted here with the camera's 0.24 e-/ADU, which
    the frames' own noise supports (0.26).  Against the raw pixels of 5838 isolated molecules they are the sum of
    the spot above its background times 0.44 (0.42 to 0.47 by how the background is taken), plus some 1000 for
    every molecule: a conversion near an ORCA-Flash 4.0's 0.46, not this camera's.  They are not corrected, as
    which conversion it used is not in the files; nor is ``xy_err_nm``, which is a function of them alone."""
    import warnings

    from .formats import _load_csv
    path = Path(path)
    if path.stat().st_size == 0:
        raise ValueError(f"{path.name} is empty: Abbelight's software wrote no localizations for this acquisition")
    locs, info = _load_csv(path, first_frame=1)
    folder = path.parent
    shape, pixel = _image_shape(folder), pixel_nm(folder)
    turned = shape is not None and pixel is not None
    if not turned:
        warnings.warn(f"{path.name}: {UPSIDE_DOWN}", stacklevel=2)
    else:
        x0, y0 = corner(_camera(entry(folder)[0]), shape) or (0, 0)
        x, y = (np.asarray(locs[k], np.float64) for k in ("x_nm", "y_nm"))
        locs.columns.update(x_nm=(x + x0 * pixel).astype(np.float32),
                            y_nm=((shape[0] + y0) * pixel - y).astype(np.float32))
    order = np.argsort(locs["frame"], kind="stable")         # one saved again without its frames has them all 0
    locs = type(locs)({k: np.asarray(v)[order] for k, v in locs.columns.items()}, locs.metadata)
    kept = {"y_flipped": turned, "drift_corrected": "stable" in path.name.lower()}
    found = images(folder)
    times = timestamps(found[0]) if len(found) == 1 else None
    if times is not None and len(times) > 1:
        info.frame_time_ms = round(1000.0 * float(np.median(np.diff(times))), 3)
    locs.metadata["abbelight"] = kept
    info.format, info.pixelsize_nm = "Abbelight", pixel
    info.metadata["abbelight"] = kept
    return locs, info


__all__ = ["AbbelightSource", "is_abbelight", "is_rendered", "is_table", "load_table", "open_abbelight", "tags"]
