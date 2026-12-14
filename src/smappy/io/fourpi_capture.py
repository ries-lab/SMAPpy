"""Acquisitions of the Ries-lab 4Pi's own control software (``fourpi``, pymmcore-plus).

It writes one single-page OME-TIFF per recording -- ``<name>_<laser>[_modeNNN_ampNNN]_<cycle>_<step>
.ome.tif`` -- and beside them a ``metadata.json`` that says everything else: the camera, its ROI, the
pixel, which shutters were open, the stage's target and read-back z for each file, and the four
detection channels as rectangles of the ROI (``instrument.quadrants``).  Nothing in the TIFFs is
Micro-Manager's, so without this module the files open as a bare OME series: the frames are right, but
the camera is unknown, the channels have to be typed and the z step given.

What this module adds, all of it read from ``metadata.json``:

* **Which files are one acquisition** (`series`): a recording's laser, deformable-mirror point and,
  when the stage scans z, its cycle -- each cycle of a z scan is a stack of its own, as a 4Pi bead
  scan's repeats are -- its files in step order.  The file names say the same, but the record says
  it without parsing them, and `io.tiff._series_files` asks here first.
* **The tags** (`CaptureSource.summary`): the record flattened to ``fourpi.<path>`` keys, so the
  microscope database can recognise the instrument by its devices, and the few that Micro-Manager's
  own names stand for -- the camera's ``CameraID``, ``PixelSizeUm``, ``ROI``, the exposure and the z
  step -- so the camera database and the bead stacks read them as they read any Micro-Manager file.
* **The channels** (`CaptureSource.layout`): the four quadrants, mirrored as the record says, so the
  4Pi mode and Spline 4Pi read the chip on *auto* without typed corners.
* **Whether the arms interfered** (`interferes`): both 4Pi shutters open.  With one shutter shut the
  four images are one objective's, with no fringes, and the stack is a single-channel bead stack
  (each quadrant on its own), not a 4Pi scan.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

from .tiff import ImageSource  # tiff imports this module only inside its functions

METADATA_NAME = "metadata.json"
#: what the software calls itself in ``run.software.package``
PACKAGE = "fourpi"
#: the prefix of the flattened record's tags
PREFIX = "fourpi."
#: parts of the record that are per recording or per plane: hundreds of entries each, never a tag
PER_RECORDING = ("recordings", "frame_summary", "z.targets_um", "z.offsets_um", "z.actual_um_first_stack")


def _folder(path) -> Path:
    path = Path(path)
    return path if path.is_dir() else path.parent


@lru_cache(maxsize=32)
def _record_at(folder: str, stamp: float) -> Optional[dict]:
    try:
        record = json.loads((Path(folder) / METADATA_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    software = ((record.get("run") or {}).get("software") or {}) if isinstance(record, dict) else {}
    return record if software.get("package") == PACKAGE else None


def record(path) -> Optional[dict]:
    """The ``metadata.json`` of the acquisition ``path`` is (a folder) or is in (a file), None when
    there is none or it is not the 4Pi software's.  Read once per change of the file."""
    meta = _folder(path) / METADATA_NAME
    try:
        stamp = meta.stat().st_mtime
    except OSError:
        return None
    return _record_at(str(meta.parent), stamp)


def is_capture(path) -> bool:
    """Whether ``path`` is a folder the 4Pi software wrote, or one of its images."""
    path = Path(path)
    if path.is_file() and not path.name.lower().endswith((".ome.tif", ".ome.tiff")):
        return False
    return record(path) is not None


def _recordings(rec: dict) -> List[dict]:
    """The record's recordings, in the order they were taken."""
    items = rec.get("recordings") or {}
    out = [dict(v, file=v.get("file", k)) for k, v in items.items()] if isinstance(items, dict) else list(items)
    return sorted(out, key=lambda r: (r.get("index", 0), r.get("file", "")))


def _group(rec: dict, r: dict) -> tuple:
    """Which acquisition a recording belongs to: its laser and mirror point, and its cycle when z is
    scanned (a z stack per cycle); a time series runs over its cycles."""
    z_scan = bool((rec.get("z") or {}).get("active"))
    return (r.get("laser"), json.dumps(r.get("dm_point"), sort_keys=True),
            r.get("cycle") if z_scan else None)


def series(path) -> List[Path]:
    """The files of the acquisition ``path`` names, in acquisition order: the group of the file
    given, or a folder's first.  Only files that were written whole and are there."""
    rec = record(path)
    if rec is None:
        return []
    folder = _folder(path)
    recordings = [r for r in _recordings(rec)
                  if r.get("complete", True) and (folder / r["file"]).is_file()]
    if not recordings:
        return []
    path = Path(path)
    picked = next((r for r in recordings if path.is_file() and r["file"] == path.name), recordings[0])
    key = _group(rec, picked)
    return [folder / r["file"] for r in recordings if _group(rec, r) == key]


def recordings_of(files) -> List[dict]:
    """The record's entry for each of ``files``."""
    files = [Path(f) for f in files]
    if not files:
        return []
    by_name = {r["file"]: r for r in _recordings(record(files[0]) or {})}
    return [by_name.get(f.name, {}) for f in files]


def _flatten(value, key: str, out: Dict[str, object]) -> None:
    if any(key == PREFIX + p or key.startswith(PREFIX + p + ".") for p in PER_RECORDING):
        return
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(v, f"{key}.{k}" if key != PREFIX else PREFIX + str(k), out)
    elif isinstance(value, (str, int, float, bool)) or value is None:
        out[key] = "" if value is None else value
    elif isinstance(value, list) and all(isinstance(v, (str, int, float, bool)) for v in value):
        out[key] = list(value)


def tags(rec: dict) -> Dict[str, object]:
    """The record as tags: ``fourpi.<path>`` for each scalar of it, and Micro-Manager's names for what
    the camera and the bead stacks read (module docstring)."""
    out: Dict[str, object] = {}
    _flatten(rec, PREFIX, out)
    camera = (rec.get("devices") or {}).get("camera") or {}
    device = str(camera.get("label") or "Camera")
    acquisition = rec.get("acquisition") or {}
    instrument = rec.get("instrument") or {}
    out["Core-Camera"] = device
    if camera.get("camera_id"):
        out[f"{device}-CameraID"] = camera["camera_id"]
    if camera.get("camera_name"):
        out[f"{device}-CameraName"] = camera["camera_name"]
    exposure = acquisition.get("exposure_ms") or rec.get("camera_exposure_readback_ms")
    if exposure:
        out["Exposure-ms"] = float(exposure)
        out[f"{device}-Exposure"] = float(exposure)
    roi = acquisition.get("camera_roi") or instrument.get("camera_roi")
    if isinstance(roi, dict) and all(k in roi for k in ("x", "y", "width", "height")):
        out["ROI"] = f"{int(roi['x'])}-{int(roi['y'])}-{int(roi['width'])}-{int(roi['height'])}"
    if instrument.get("pixel_size_um"):
        out["PixelSizeUm"] = float(instrument["pixel_size_um"])
    step = z_step_um(rec)
    if step:
        out["z-step_um"] = step
    return out


def z_step_um(rec: dict) -> Optional[float]:
    """The stage's step between the planes of a z scan, µm, as it was set; None when z was not
    scanned.  The set step, not the read-back positions': the stage is closed-loop, and its readings
    of two bead scans of 2026-12-14 lie 31 nm above the targets with a slope of 1.0002 against them
    and 6 nm of scatter, which at 20 nm steps made the median of their steps 20.1 nm in one scan and
    20.0 in the other."""
    z = rec.get("z") or {}
    if not z.get("active"):
        return None
    step = z.get("step_um") or (rec.get("acquisition") or {}).get("step_size_um")
    return abs(float(step)) if step else None


def plane_metadata(files) -> List[dict]:
    """Per file, what Micro-Manager's per-image metadata would say of its plane: the stage's z target
    (``ZPositionUm``) and the plane's index in the scan (``SliceIndex``), where the record has them."""
    out = []
    for r in recordings_of(files):
        md = {}
        if r.get("z_target_um") is not None:
            md["ZPositionUm"] = float(r["z_target_um"])
        if r.get("step") is not None:
            md["SliceIndex"] = int(r["step"])
        out.append(md)
    return out


def interferes(rec: dict) -> Optional[bool]:
    """Whether both 4Pi arms reached the camera: each 4Pi shutter commanded open at the start.  None
    where the record names no 4Pi shutters."""
    shutters = ((rec.get("devices") or {}).get("shutters") or {}).get("commanded_at_start") or {}
    arms = {k: v for k, v in shutters.items() if "4pi" in k.lower()}
    if len(arms) < 2:
        return None
    return all(bool(v) for v in arms.values())


def layout(rec: dict):
    """The detection channels as a `channels.ChannelLayout` on the frames as written (ROI
    coordinates), from ``instrument.quadrants``; None where the record has none."""
    from ..channels import ChannelLayout
    quadrants = sorted((rec.get("instrument") or {}).get("quadrants") or [],
                       key=lambda q: q.get("channel", 0))
    if not quadrants:
        return None
    return ChannelLayout([(int(q["x"]), int(q["y"]), int(q["width"]), int(q["height"])) for q in quadrants],
                         [(bool(q.get("flip_x")), bool(q.get("flip_y"))) for q in quadrants],
                         name="the acquisition's quadrants")


def open_capture(path) -> "CaptureSource":
    """The acquisition ``path`` names as an `ImageSource`, with its tags, channels and z."""
    import tifffile
    files = series(path)
    if not files:
        raise FileNotFoundError(f"{path}: no complete recording of the 4Pi software's here")
    rec = record(files[0])
    with tifffile.TiffFile(files[0]) as tf:
        page = tf.pages[0]
        shape, dtype = tuple(page.shape), page.dtype
    per_file = int((rec.get("acquisition") or {}).get("frames_per_recording") or 1)
    written = [int(r.get("frames_written") or per_file) for r in recordings_of(files)]
    return CaptureSource(files=files, shape=shape, dtype=dtype, n_frames=int(sum(written)),
                         n_frames_declared=None, mm_metadata={}, summary=tags(rec),
                         layout=layout(rec), interference=interferes(rec),
                         stage_z_um=[r.get("z_actual_um") for r in recordings_of(files)])



@dataclass
class CaptureSource(ImageSource):
    """An acquisition of the 4Pi software's: an OME series whose metadata is its ``metadata.json``."""

    #: the four channels on the frames as written (`layout`), the file's own layout for the 4Pi readers
    layout: object = None
    #: both arms open (`interferes`); None where the record does not say
    interference: Optional[bool] = None
    #: each file's read-back stage z, µm (None where not recorded)
    stage_z_um: list = field(default_factory=list)
