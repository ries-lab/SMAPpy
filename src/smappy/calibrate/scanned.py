"""A scanning microscope's bead z stack, read for the scanned-beam fit (*Scanned beam calibration*,
`uipsf.workflows.scan_beads`; docs/uipsf/scanned-psfs.md §8a).

What a scan's file records and what it does not decides what the form must ask.  The PhaseFLUX confocal writes
Micro-Manager TIFFs with, per frame (``MicroManagerMetadata``): the scan step in **volts** (``Confocal-StepX/Y``),
each plane's stage position (``Event`` → ``z_pos``, µm), the SLM's state and label (``KopinSLM-Active``,
``KopinSLM-Label``: ``1Dx`` a half-moon, ``1Dz29px`` a top-hat).  It does not record the scanner's calibration
(nm per volt), the pinhole, the iris or the bypass mirror that sends the beam past the SLM -- the label then
stays at the last pattern, so a file named "Bypass" or "gauss" is a Gaussian beam whatever it says.  A file of
another microscope records none of it: the scan step and z step are typed.

No torch here, and no Qt: the form's notice reads a file through `describe_scan` after every edit.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

#: the Micro-Manager per-frame metadata's TIFF tag
MM_TAG = 51123
#: the PhaseFLUX confocal's scanner, nm per volt (x, y): the data folder's meta file, 2026-11-27
PHASEFLUX_NM_PER_V = (1324.0, 1907.0)


@dataclass
class Scan:
    """A bead scan as read: ``stack`` (K, Y, X) counts, the step (x, y) nm, each plane's stage z (nm), the
    SLM's label ("" when the file has none, "off" when it was not active), the file's name, and where the step
    and the z positions came from (said in the result)."""
    stack: np.ndarray
    step_nm: tuple
    z_nm: np.ndarray
    slm: str
    name: str
    step_from: str = ""
    z_from: str = ""


def frame_metadata(path) -> list:
    """Every page's Micro-Manager metadata (a dict each), [] when the file has none.  Read page by page, not by
    tifffile's Micro-Manager reader, which follows a broken index map in the PhaseFLUX files."""
    import tifffile
    out = []
    with tifffile.TiffFile(str(path), is_mmstack=False, is_ome=False) as t:
        for page in t.pages:
            tag = page.tags.get(MM_TAG)
            value = tag.value if tag is not None else None
            if not isinstance(value, dict):
                return []
            out.append(value)
    return out


def scan_step(first: dict, nm_per_v: Sequence[float]) -> Optional[tuple]:
    """The scan's step (x, y) in nm from a frame's ``Confocal-StepX/Y`` (volts) and the scanner's calibration,
    None when the frame does not say."""
    try:
        return (float(first["Confocal-StepX"]) * float(nm_per_v[0]),
                float(first["Confocal-StepY"]) * float(nm_per_v[1]))
    except (KeyError, TypeError, ValueError):
        return None


def stage_z(frames: Sequence[dict]) -> Optional[np.ndarray]:
    """Each plane's stage z in nm, from its ``Event``'s ``z_pos`` (µm); None when a frame does not say."""
    out = []
    for d in frames:
        try:
            event = d["Event"]
            event = json.loads(event) if isinstance(event, str) else event
            out.append(float(event["z_pos"]) * 1000.0)
        except (KeyError, TypeError, ValueError):
            return None
    return np.asarray(out) if out else None


def slm_label(first: dict) -> str:
    """The SLM's pattern as the frame records it: its label, "off" when it was not active, "" without an SLM."""
    if "KopinSLM-Label" not in first and "KopinSLM-Active" not in first:
        return ""
    return str(first.get("KopinSLM-Label", "")) if str(first.get("KopinSLM-Active")) == "1" else "off"


def pattern_of(slm: str, name: str = "") -> str:
    """The SLM's pattern for the fit ("none", "top-hat", "half-moon") from its label and the file's name.  The
    bypass mirror is in no file and leaves the label at the last pattern, so a name saying "bypass" or "gauss"
    wins; the labels are the PhaseFLUX's: ``1Dx`` / ``1Dy`` half-moons (x and y donuts), ``1Dz..`` top-hats."""
    lowered = Path(name).stem.lower()
    if "bypass" in lowered or re.search(r"(^|[^a-z])gauss", lowered):
        return "none"
    label = slm.strip().lower()
    if label.startswith("1dz"):
        return "top-hat"
    if label.startswith(("1dx", "1dy")):
        return "half-moon"
    return "none"


def pattern_rotation(slm: str) -> float:
    """Where a half-moon's step line starts, degrees: 90 for a ``1Dy`` label (a y donut), 0 otherwise (an x
    donut's line along x).  A start, not a hold: the fit learns the rotation from there."""
    return 90.0 if slm.strip().lower().startswith("1dy") else 0.0


def read_scan(path, nm_per_v: Sequence[float] = PHASEFLUX_NM_PER_V, step_nm: Optional[float] = None,
              z_step_nm: Optional[float] = None) -> Scan:
    """A bead scan: its planes through SMAPpy's `open_stack`, its step from the metadata (or ``step_nm``, typed,
    which wins), its planes' z from the metadata (or ``z_step_nm``, typed, the planes centred on 0)."""
    from ..io.tiff import open_stack
    source = open_stack(path)
    stack = np.stack([np.asarray(source.frame(i)) for i in range(source.n_frames)]).astype(float)
    if stack.ndim != 3:
        raise ValueError(f"{Path(path).name}: expected a stack of 2-D planes, got shape {stack.shape}")
    frames = frame_metadata(path) if str(path).lower().endswith((".tif", ".tiff")) else []
    first = frames[0] if frames else {}
    if step_nm:
        step, step_from = (float(step_nm), float(step_nm)), "typed"
    else:
        step = scan_step(first, nm_per_v)
        if step is None:
            raise ValueError(f"{Path(path).name} does not record its scan step: type it (*scan step*)")
        step_from = (f"Confocal-StepX/Y {float(first['Confocal-StepX']):g} / {float(first['Confocal-StepY']):g} V "
                     f"× {nm_per_v[0]:g} / {nm_per_v[1]:g} nm/V")
    K = stack.shape[0]
    z = None if z_step_nm else stage_z(frames[:K]) if len(frames) >= K else None
    if z is not None:
        z_from = "the frames' stage z_pos"
    elif z_step_nm:
        z, z_from = (np.arange(K) - (K - 1) / 2) * float(z_step_nm), "typed, centred on 0"
    else:
        raise ValueError(f"{Path(path).name} does not record its planes' z: type the z step (*z step*)")
    return Scan(stack, step, np.asarray(z, float), slm_label(first), Path(path).name, step_from, z_from)


def describe_scan(path, nm_per_v: Sequence[float] = PHASEFLUX_NM_PER_V) -> dict:
    """What the form says about a file before a run, without reading its pixels: the planes, the step, the z
    range and the SLM pattern; ``{}`` keys left out where the file does not say."""
    import tifffile
    out = {}
    with tifffile.TiffFile(str(path), is_mmstack=False, is_ome=False) as t:
        out["planes"] = len(t.pages)
        out["shape"] = tuple(t.pages[0].shape)
    frames = frame_metadata(path)
    if frames:
        first = frames[0]
        step = scan_step(first, nm_per_v)
        if step is not None:
            out["step_nm"] = step
        z = stage_z(frames)
        if z is not None:
            out["z_nm"] = (float(z.min()), float(z.max()))
        out["slm"] = slm_label(first)
    out["pattern"] = pattern_of(out.get("slm", ""), Path(path).name)
    return out
