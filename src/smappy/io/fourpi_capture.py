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
* **The tags** (`CaptureSource.summary`): the record flattened to ``fourpi.<path>`` keys, and what the
  databases read under names of their own.  Micro-Manager's for what it has a name for -- the camera's
  ``CameraID``, ``PixelSizeUm``, ``ROI``, the exposure, the z step, ``StartTime`` -- so the camera database,
  the setup's versions and the bead stacks read them as they read any file; and `recording_tags` for what
  differs between the recordings of one run -- the laser, its filter, the arms that were open, each
  arm's deformable mirror -- which the microscope's entry makes its devices.  **What they mean is the
  entry's, not this module's**: which of them shape the PSF, what the states are called, how close two
  mirror settings have to be.
* **The planes** (`CaptureSource.planes`): what each frame's Micro-Manager metadata would say, the stage's
  z target and its read-back, for the bead stacks, the coverslip sweeps and the frame tags alike.
* **The channels** (`CaptureSource.recorded_layout`): the four quadrants, mirrored as the record says.  It
  is the instrument's configuration copied into the run, not a property of the file, and the software
  marks its flips and order unconfirmed: the microscope's entry, where a correction is made, goes
  first (`channels.fourpi_layout`), and a difference is said.
* **Whether the arms interfered** (`interferes`): both 4Pi shutters open.  With one shutter shut the
  four images are one objective's, with no fringes, and the stack is a single-channel bead stack
  (each quadrant on its own), not a 4Pi scan.
* **Which way z runs** (`stage_sign`): the objectives stand still and the stage moves the sample, up as its z
  grows (the record's ``z.plus_direction``: "sample toward the upper objective").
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


def arms_open(rec: dict) -> Optional[Dict[str, bool]]:
    """``{"lower": True, "upper": False}``: each 4Pi arm's shutter as commanded at the start; None where
    the record names none."""
    shutters = ((rec.get("devices") or {}).get("shutters") or {}).get("commanded_at_start") or {}
    arms = {k.lower().rsplit("_", 1)[-1]: bool(v) for k, v in shutters.items() if "4pi" in k.lower()}
    return arms or None


def recording_tags(rec: dict, recording: dict) -> Dict[str, object]:
    """The tags of one acquisition of a run, which the record has per recording or leaves to be put together:

    * ``fourpi.recording.laser`` and ``.filter``: its own laser's and the filter the wheel was moved to
      for it.  A run with 560 and 642 nm has a filter for each, and the wheel's position at the start is
      neither's.
    * ``fourpi.recording.arms``: ``both``, ``lower``, ``upper`` or ``none``.
    * ``fourpi.recording.aotf_percent``: its laser's transmission.
    * ``fourpi.mirror.<arm>``: that arm's deformable mirror (`microscope_db.modes_text`), absent where the
      arm was shut -- its light never reached the camera.  A mirror moved during the run, or swept from
      recording to recording (``dm_point``), was not where the record of the start has it, and says so in
      words, which compare equal to no setting."""
    from ..microscope_db import modes_text
    out: Dict[str, object] = {}
    devices = rec.get("devices") or {}
    laser = recording.get("laser")
    if laser is not None:
        out[PREFIX + "recording.laser"] = laser
    own = (devices.get("lasers") or {}).get(str(laser)) or {}
    name = own.get("filter_name") or (devices.get("filter_wheel") or {}).get("filter_at_start")
    if name:
        out[PREFIX + "recording.filter"] = name
    percent = (own.get("aotf") or {}).get("transmission_percent")
    if percent is not None:
        out[PREFIX + "recording.aotf_percent"] = percent
    arms = arms_open(rec)
    if arms:
        lit = sorted(a for a, is_open in arms.items() if is_open)
        out[PREFIX + "recording.arms"] = "both" if len(lit) > 1 else lit[0] if lit else "none"
    panel = rec.get("panel") or {}
    # both snapshots carry the log, and only the one taken at the end can hold a change made during the run
    moved = any((panel.get(when) or {}).get("dm_changes_during_run") for when in ("at_start", "at_end"))
    for arm, mirror in (((panel.get("at_start") or {}).get("dm") or {}).get("mirrors") or {}).items():
        if arms and not arms.get(arm.lower(), True):
            continue
        kind = str((mirror or {}).get("state") or "unknown")
        if recording.get("dm_point") is not None:
            said = "swept during the run"
        elif moved:
            said = "changed during the run"
        elif kind.lower() == "flat":
            said = "flat"
        elif kind.lower() == "modes":
            said = modes_text({int(j): float(v) for j, v in ((mirror or {}).get("modes_nm") or {}).items()})
        else:
            said = kind
        out[f"{PREFIX}mirror.{arm.lower()}"] = said
    return out


def tags(rec: dict, recording: Optional[dict] = None) -> Dict[str, object]:
    """The record as tags: ``fourpi.<path>`` for each scalar of it, `recording_tags` of ``recording`` (the
    run's first if not given), and Micro-Manager's names for what the camera, the setup's version and
    the bead stacks read (module docstring)."""
    out: Dict[str, object] = {}
    _flatten(rec, PREFIX, out)
    if recording is None:
        recording = next(iter(_recordings(rec)), {})
    out.update(recording_tags(rec, recording))
    started = (rec.get("run") or {}).get("start_local") or (rec.get("run") or {}).get("date")
    if started:
        out["StartTime"] = str(started)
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
    (``ZPositionUm``) and read-back (``ZReadBackUm``) and the plane's index in the scan (``SliceIndex``),
    where the record has them."""
    out = []
    for r in recordings_of(files):
        md = {}
        if r.get("z_target_um") is not None:
            md["ZPositionUm"] = float(r["z_target_um"])
        if r.get("z_actual_um") is not None:
            md["ZReadBackUm"] = float(r["z_actual_um"])
        if r.get("step") is not None:
            md["SliceIndex"] = int(r["step"])
        out.append(md)
    return out


def interferes(rec: dict) -> Optional[bool]:
    """Whether both 4Pi arms reached the camera: each 4Pi shutter commanded open at the start.  None
    where the record names no 4Pi shutters."""
    arms = arms_open(rec)
    return None if arms is None or len(arms) < 2 else all(arms.values())


def stage_sign(rec: dict) -> int:
    """`ImageSource.stage_sign` of the arm that was open: the sample raised moves away from the lower
    objective and towards the upper one.  With both open a 4Pi scan has no single answer, and its reader
    (`calibrate.fourpi_beads.scan_z_nm`) takes the sample's height itself.

    Each arm in its own frame, because a pupil is: learnt with z the wrong way round, one objective's
    pupil comes out as its twin, every even Zernike mode (astigmatism, spherical) with the wrong sign and
    the images as well explained (docs/4pi.md §38)."""
    arms = arms_open(rec) or {}
    return 1 if arms.get("upper") and not arms.get("lower") else -1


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
    recordings = recordings_of(files)
    per_file = int((rec.get("acquisition") or {}).get("frames_per_recording") or 1)
    written = [int(r.get("frames_written") or per_file) for r in recordings]
    n = int(sum(written))
    summary = tags(rec, recordings[0])
    # a z stack or a movie, in the words Micro-Manager's summary has for it (`calibrate.input.acquisition_kind`)
    z_scan = bool((rec.get("z") or {}).get("active"))
    summary.update(Slices=len(files) if z_scan else 1, Frames=1 if z_scan else n)
    return CaptureSource(files=files, shape=shape, dtype=dtype, n_frames=n,
                         n_frames_declared=None, mm_metadata={}, summary=summary,
                         recorded_layout=layout(rec), interference=interferes(rec),
                         stage_sign=stage_sign(rec),
                         planes=[md for md, k in zip(plane_metadata(files), written) for _ in range(k)])


@dataclass
class CaptureSource(ImageSource):
    """An acquisition of the 4Pi software's: an OME series whose metadata is its ``metadata.json``."""

    #: the four channels on the frames as written (`layout`), as the run's record has them
    recorded_layout: object = None
    #: both arms open (`interferes`); None where the record does not say
    interference: Optional[bool] = None
    #: per frame, its plane's metadata (`plane_metadata`)
    planes: list = field(default_factory=list)

    def frame_metadata(self, page, index: int) -> Optional[dict]:
        return self.planes[index] if index < len(self.planes) else None
