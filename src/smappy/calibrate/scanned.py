"""A scanning microscope's bead z stack, read for the scanned-beam fit (*Scanned beam calibration*,
`uipsf.workflows.scan_beads`; docs/uipsf/scanned-psfs.md §8a).

What a scan's file records and what it does not decides what the form must ask.  The PhaseFLUX confocal writes
Micro-Manager TIFFs with, per frame (``MicroManagerMetadata``): the scan step in **volts** (``Confocal-StepX/Y``),
each plane's stage position (``Event`` → ``z_pos``, µm), the SLM's state and label (``KopinSLM-Active``,
``KopinSLM-Label``: ``1Dx`` a half-moon, ``1Dz29px`` a top-hat).  It does not record the scanner's calibration
(nm per volt), the pinhole, the iris or the bypass mirror that sends the beam past the SLM -- the label then
stays at the last pattern, so a file named "Bypass" or "gauss" is a Gaussian beam whatever it says.  A file of
another microscope records none of it: the scan step and z step are typed.

An Abberior instrument's `.msr` (Imspector's OBF container, `io.obf`) is the other kind: one file holds every
image of a session -- overviews, z stacks, a stack per detector channel -- each with Imspector's whole parameter
tree as XML.  Its step and planes are the stack's own axes, in metres; the tree says which laser lit the channel,
the detector's band, the pinhole and the objective (`msr_optics`), so a fit takes its optics from there
(*auto*).  A channel no laser lit (a second detector left on) is no scan and is not offered (`msr_stacks`).
Such a stack is a field of several beads, where the fit takes one: `find_beads` finds them on the stack's sum
over z, brightest first, and `read_scan` cuts one out, its box kept clear of its neighbours.

What the file does not say is the microscope's: its entry in the microscope database (`microscope_db`), found
from the file as every other file's is -- a tag that stays with the instrument, the PhaseFLUX's SLM serial
(``KopinSLM-Device``), an Abberior's SLM serial in Imspector's tree (`scan_metadata` flattens it to
``imspector/hwr/SLM640/slm/serial``) -- or named (`scan_microscope`).  The scanner's nm per volt, the detector,
what sets the excitation NA and the relays are its parameters there, never a constant here: a TIFF of another
microscope is not read as a PhaseFLUX's.

No torch here, and no Qt: the form's notice reads a file through `describe_scan` after every edit.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

#: the Micro-Manager per-frame metadata's TIFF tag
MM_TAG = 51123
#: the microscope entry's parameter holding its scanner's nm per volt (x, y) -- the PhaseFLUX's 1324 x 1907,
#: from its data folder's meta file, 2026-11-27
SCANNER_PARAMETER = "scanner_nm_per_v"
#: Imspector's files
MSR_SUFFIXES = (".msr", ".obf")
#: a bead's light that must stay out of a neighbour's box: its core's radius, µm (a confocal spot's
#: first minimum is ~0.3 µm at NA 1.4 and 640 nm)
BEAD_CORE_UM = 0.3
#: a peak is a bead of its own where the light between it and a brighter one falls below this share of its
#: height: real beads 0.9-2 µm apart dip to 0.5 or less, a half-moon's two lobes to 0.98 (`find_beads`)
SADDLE = 0.8
#: peaks this close to the field's rim, pixels, are no beads (`find_beads`)
EDGE_PX = 3
#: the smallest box half-width a crowded bead is cut with, µm; below it the bead is said to be crowded
BOX_FLOOR_UM = 0.5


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
    stack_name: str = ""                # an .msr's stack, "Ch1 {13}"; "" for a file of one stack
    bead: int = 0                       # the bead cut out, brightest first from 1; 0 the whole field
    beads: int = 0                      # how many beads the field holds (`find_beads`); 0 not looked
    box: Optional[tuple] = None         # the cut, (x0, y0, width, height) in the stack's pixels
    optics: dict = field(default_factory=dict)   # what the file says of the optics (`msr_optics`)
    slm_settings: dict = field(default_factory=dict)   # the SLMs' pattern and corrections (`msr_slm_settings`)
    notes: List[str] = field(default_factory=list)   # what the reading had to say: a crowded bead

    @property
    def tag(self) -> str:
        """What tells this scan from the file's others in the names of what is saved for it: "Ch1-13_b2" for
        bead 2 of an .msr's stack ``Ch1 {13}``; "" for a file's one stack, whole."""
        parts = []
        if self.stack_name:
            parts.append(re.sub(r"[^A-Za-z0-9]+", "-", self.stack_name).strip("-"))
        if self.bead:
            parts.append(f"b{self.bead}")
        return "_".join(parts)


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
    except (KeyError, TypeError, ValueError, IndexError):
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


def is_msr(path) -> bool:
    return Path(str(path)).suffix.lower() in MSR_SUFFIXES


@dataclass
class MsrStack:
    """A z stack of an .msr, as its header and Imspector's tree describe it: (planes, y, x), the step (x, y) and
    each plane's z in nm, the optics (`msr_optics`) and the SLM's state."""
    index: int
    name: str                           # Imspector's: "Ch1 {13}", the channel and the measurement's number
    channel: str
    shape: tuple
    step_nm: tuple
    z_nm: np.ndarray
    optics: dict
    slm: str
    slm_settings: dict = field(default_factory=dict)    # the SLMs' pattern and corrections (`msr_slm_settings`)


def _imspector(info):
    """The stack's parameter tree (``imspector`` tag) as XML, None when it has none."""
    import xml.etree.ElementTree as ET
    raw = info.tags.get("imspector", b"")
    try:
        root = ET.fromstring(raw) if raw else None
    except ET.ParseError:
        return None
    return root if root is not None and root.find("doc") is not None else None


def _float(node) -> Optional[float]:
    try:
        return float(node.text.split()[0])
    except (AttributeError, IndexError, ValueError):
        return None


def msr_optics(root, channel: str) -> dict:
    """What Imspector's tree says of the optics of ``channel`` (a measurement channel's name, "Ch1"): the lasers
    lit for it (``lasers``, ``excitation_nm`` from the first one's name, "MINFLUX640"), its detector and band
    (``emission_nm`` the band's centre), the pinhole (µm, Airy units) and the sample-to-pinhole magnification
    (the objective's times Imspector's ``system_magnification``), the objective and its NA (from its name,
    "100X_NA1.4_oil_..."), the pixel dwell time.  Keys left out where the tree does not say."""
    out: dict = {}
    if root is None:
        return out
    channels = root.findall("doc/ExpControl/measurement/channels/item")
    ch = next((c for c in channels if (c.findtext("name") or "") == channel), None)
    if ch is None and len(channels) == 1:
        ch = channels[0]
    if ch is not None:
        lasers = [(item.findtext("id") or "", _float(item.find("power/calibrated")))
                  for item in ch.findall("lasers/item") if (item.findtext("active") or "").strip() == "1"]
        out["lasers"] = lasers
        found = re.search(r"(\d{3,4})", lasers[0][0]) if lasers else None
        if found:
            out["excitation_nm"] = float(found.group(1))
        out["detector"] = ch.findtext("detsel/detector") or ""
        lo, hi = _float(ch.find("detsel/spectral_range/min")), _float(ch.find("detsel/spectral_range/max"))
        if lo and hi:
            out["band_nm"] = (lo * 1e9, hi * 1e9)
            out["emission_nm"] = round((lo + hi) / 2 * 1e9, 1)
    size = _float(root.find("doc/Pinhole/size_used"))
    if size:
        out["pinhole_um"] = size * 1e6
        au = _float(root.find("doc/Pinhole/size_used_au"))
        if au:
            out["pinhole_au"] = au
    lens = root.findtext("doc/IX83/light_path/oblens") or ""
    if lens:
        out["objective"] = lens
        found = re.search(r"(\d+)X_NA(\d+(?:\.\d+)?)", lens, re.IGNORECASE)
        if found:
            out["na"] = float(found.group(2))
            system = _float(root.find("hwr/Pinhole/system_magnification"))
            out["magnification"] = float(found.group(1)) * (system or 1.0)
    dwell = _float(root.find("meta_data/dwelltime_per_pixel"))
    if dwell:
        out["dwell_us"] = dwell * 1e6
    return out


def msr_slm(root) -> str:
    """The SLMs on, with their pattern generator's modes, as Imspector records them: "SLM640 modes 0 1".
    What a mode number draws is not in the file, so no pattern is read from it."""
    if root is None:
        return ""
    doc = root.find("doc")
    on = [f"{node.tag} modes {node.findtext('pattern_generator_modes', '').strip()}"
          for node in doc if node.tag.startswith("SLM") and (node.findtext("is_active") or "").strip() == "1"]
    return ", ".join(on)


def _numbers(node) -> Optional[list]:
    try:
        return [float(v) for v in node.text.split()]
    except (AttributeError, ValueError):
        return None


def msr_slm_settings(root) -> Dict[str, dict]:
    """Each SLM that was on, as Imspector set it: its pattern generator's modes, one per half of a split SLM,
    and the pattern's parameters -- the beam's diameter on it (mm), the pattern's radius and aperture limit,
    the grating that sends the first order on, each half's offset (SLM pixels), the vortex's charge -- and the
    aberrations it corrected, per half where Imspector keeps two.  Recorded with the fit: an aberration the
    fit finds is what is left after these corrections, and the units are Imspector's (not documented in the
    file)."""
    out: Dict[str, dict] = {}
    if root is None:
        return out
    doc, hwr = root.find("doc"), root.find("hwr")
    for node in (doc if doc is not None else []):
        if not node.tag.startswith("SLM") or (node.findtext("is_active") or "").strip() != "1":
            continue
        entry: Dict[str, object] = {"modes": _numbers(node.find("pattern_generator_modes"))}
        dev = hwr.find(node.tag) if hwr is not None else None
        if dev is not None:
            entry["driver"] = (dev.findtext("prop_driver") or "").strip()
            entry["split"] = (dev.findtext("split_area") or "").strip() == "1"
            p = dev.find("pattern_parameters")
            if p is not None:
                diameter = _float(p.find("beam_diameter"))
                if diameter is not None:
                    entry["beam_diameter_mm"] = diameter * 1e3
                for key, tag in (("radius", "radius"), ("aperture_limit", "aperture_limit"),
                                 ("vortex_charge", "phase_delay_vortex"), ("rotation", "rotation"),
                                 ("defocus", "defocus")):
                    values = _numbers(p.find(tag))
                    if values is not None:
                        entry[key] = values
                for key, tag in (("offset", "offset"), ("grating", "grating")):
                    items = [[_float(i.find("x")), _float(i.find("y"))] for i in p.findall(f"{tag}/item")]
                    if items:
                        entry[key] = items
                ab = p.find("aberrations")
                if ab is not None:
                    corr = {}
                    for el in ab.iter():
                        value = _float(el) if len(el) == 0 else None
                        if value is not None:
                            name = el.tag if el.tag in ("spherical", "spherical_2nd") else \
                                f"{next(a.tag for a in ab.iter() if el in list(a))} {el.tag}"
                            corr[name] = value
                    entry["corrections"] = corr
        out[node.tag] = entry
    return out


def msr_stacks(path, lit_only: bool = True) -> List[MsrStack]:
    """The z stacks of an .msr (a third axis of more than one plane), each with its step and planes' z from its
    axes and its optics from Imspector's tree; with ``lit_only`` only those whose channel a laser lit, the
    channels of a detector left on with nothing to see being no scan."""
    from ..io import obf
    out = []
    for info in obf.stacks(path):
        res = list(info.res) + [1, 1, 1]
        if res[2] <= 1 or res[0] <= 1 or res[1] <= 1 or any(r > 1 for r in res[3:]):
            continue
        root = _imspector(info)
        channel = re.sub(r"\s*\{\d+\}\s*$", "", info.name).strip()
        optics = msr_optics(root, channel)
        if lit_only and root is not None and not optics.get("lasers"):
            continue
        K = res[2]
        dz = info.length_m[2] / K
        z = (info.offset_m[2] + (np.arange(K) + 0.5) * dz) * 1e9    # an axis's offset is its first pixel's edge
        out.append(MsrStack(info.index, info.name, channel, (K, res[1], res[0]),
                            (info.length_m[0] / res[0] * 1e9, info.length_m[1] / res[1] * 1e9), z, optics,
                            msr_slm(root), msr_slm_settings(root)))
    return out


def choose_stack(stacks: Sequence[MsrStack], stack: str = "") -> MsrStack:
    """The stack named ``stack`` -- its name, "Ch1 {13}", or its measurement's number, "13" --, the first when
    it is empty."""
    if not stacks:
        raise ValueError("the file holds no z stack a laser lit")
    if not stack:
        return stacks[0]
    wanted = stack.strip()
    for s in stacks:
        if s.name == wanted or re.search(r"\{%s\}" % re.escape(wanted.strip("{}")), s.name):
            return s
    raise ValueError(f"no z stack {wanted!r}: the file holds {', '.join(s.name for s in stacks)}")


@dataclass
class Bead:
    """A bead in a field: its peak (x, y) in the stack's pixels, its height over the background on the stack's
    sum, and the box it is cut with (half-width, pixels) -- narrower than asked when a neighbour is near
    (``crowded``)."""
    x: int
    y: int
    height: float
    half_px: int
    crowded: bool = False


def find_beads(stack, step_nm: Sequence[float], box_um: float = 1.0) -> List[Bead]:
    """The beads of a field, brightest first: the peaks of the stack's sum over its planes, smoothed by 200 nm
    -- enough to make one spot of a donut's ring or a half-moon's two lobes, whose zero fills out of focus
    anyway --, each with a dip between it and every brighter one (`SADDLE`) and `EDGE_PX` from the rim, higher
    than a sixth of the brightest's and six times the background's Poisson noise.  Each bead gets a box of ``box_um`` half-width,
    narrowed to keep a neighbour's core (`BEAD_CORE_UM`) out."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    stack = np.asarray(stack, float)
    px = float(np.mean(step_nm))
    sigma = 200.0 / px
    summed = stack.sum(0)
    # the field's edge values carried on beyond it: a mirrored edge (scipy's default) pulls a bead near the rim
    # towards its own reflection, and zeros beyond it move a bright rim's maximum inside, where it reads as a bead
    level = float(np.median(summed))
    image = gaussian_filter(summed - level, sigma, mode="nearest")
    # its noise as counts (Poisson) smoothed over the Gaussian's area: the spread of the smoothed image would
    # take the beads' own tails for noise in a crowded field
    background = 0.0
    noise = np.sqrt(max(level, 1.0)) / (2 * np.sqrt(np.pi) * sigma)
    # local maxima pixel by pixel, each a bead of its own only where the light between it and every brighter one
    # kept dips (`SADDLE`): a maximum over a window would lose a bead on the flank of a brighter neighbour, and
    # a distance alone would take a half-moon's two lobes (430 nm apart, no dip between them) for two beads
    peak = (image == maximum_filter(image, size=3)) & (image > background)
    # never at the field's rim: a line's turnaround there is bright on some scanners, and a bead cut in half
    # is no scan to fit (the fit drops the same 3 columns at each line's end)
    peak[:EDGE_PX], peak[-EDGE_PX:], peak[:, :EDGE_PX], peak[:, -EDGE_PX:] = False, False, False, False
    ys, xs = np.nonzero(peak)
    heights = image[ys, xs] - background
    if not len(heights):
        return []
    bright = (heights >= heights.max() / 6) & (heights >= 6 * noise)      # the background's maxima out first
    ys, xs, heights = ys[bright], xs[bright], heights[bright]
    order = np.argsort(-heights)
    kept: list = []
    t = np.linspace(0.0, 1.0, 64)
    for i in order:
        if all(_dips(image, (ys[i], xs[i]), (ys[j], xs[j]), heights[i], t) for j in kept):
            kept.append(i)
    kept = np.asarray(kept, int)
    ys, xs, heights = ys[kept], xs[kept], heights[kept]
    box = max(int(round(box_um * 1000 / px)), 1)
    core = BEAD_CORE_UM * 1000 / px
    floor = max(int(round(BOX_FLOOR_UM * 1000 / px)), 1)
    out = []
    for i in range(len(ys)):
        others = [max(abs(int(xs[j]) - int(xs[i])), abs(int(ys[j]) - int(ys[i]))) for j in range(len(ys)) if j != i]
        half = box if not others else min(box, int(min(others) - core))
        out.append(Bead(int(xs[i]), int(ys[i]), float(heights[i]), max(half, floor), half < box))
    return out


def _dips(image, a, b, height: float, t) -> bool:
    """Whether the smoothed field falls below `SADDLE` of ``height`` on the line from peak ``a`` to ``b``."""
    from scipy.ndimage import map_coordinates
    line = map_coordinates(image, [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], order=1)
    return float(line.min()) < SADDLE * height


def cut(stack, bead: Bead) -> tuple:
    """The bead's box of the stack, cut at the field's edge: (planes, (x0, y0, width, height))."""
    K, Y, X = np.shape(stack)
    x0, x1 = max(bead.x - bead.half_px, 0), min(bead.x + bead.half_px + 1, X)
    y0, y1 = max(bead.y - bead.half_px, 0), min(bead.y + bead.half_px + 1, Y)
    return np.asarray(stack)[:, y0:y1, x0:x1], (x0, y0, x1 - x0, y1 - y0)


def scan_metadata(path, stack: str = "") -> Dict[str, Any]:
    """The file's tags, flat, for the microscope database to recognise its microscope by: a Micro-Manager
    TIFF's device properties (`io.tiff.camera_tags`, ``KopinSLM-Device``); an .msr's Imspector tree, of the
    stack ``stack`` names, as ``imspector/<path>`` (``imspector/hwr/SLM640/slm/serial``), each leaf's text, the
    first of a repeated path kept."""
    if is_msr(path):
        from ..io import obf
        s = choose_stack(msr_stacks(path), stack)
        root = _imspector(obf.stacks(path)[s.index])
        out: Dict[str, Any] = {}
        if root is None:
            return out

        def walk(node, where):
            children = list(node)
            if not children:
                text = (node.text or "").strip()
                if text and where not in out:
                    out[where] = text
            for child in children:
                walk(child, f"{where}/{child.tag}")
        for child in root:
            walk(child, f"imspector/{child.tag}")
        return out
    from ..io.tiff import camera_tags, open_stack
    return camera_tags(open_stack(path))


def scan_microscope(path, stack: str = "", name: str = ""):
    """The microscope database's resolution for a scan (`microscope_db.MicroscopeResolution`): the microscope
    ``name`` names, else the one the file's tags identify; its ``microscope`` None when neither is known.  A
    file that cannot be read is no file to recognise: nothing is."""
    from ..microscope_db import database
    try:
        tags = scan_metadata(path, stack) if path else {}
    except (OSError, ValueError, KeyError):
        tags = {}
    return database().resolve(tags, microscope=name)


def scanner_of(path, stack: str = "", name: str = "") -> Optional[tuple]:
    """The scanner's nm per volt (x, y) the microscope's entry gives, None without one."""
    value = scan_microscope(path, stack, name).values.get(SCANNER_PARAMETER)
    try:
        return (float(value[0]), float(value[-1])) if isinstance(value, (list, tuple)) else (float(value),) * 2
    except (TypeError, ValueError, IndexError):
        return None


def read_scan(path, nm_per_v: Optional[Sequence[float]] = None, step_nm: Optional[float] = None,
              z_step_nm: Optional[float] = None, stack: str = "", bead: int = 0, box_um: float = 1.0) -> Scan:
    """A bead scan: its planes, its step from the metadata (or ``step_nm``, typed, which wins), its planes' z
    from the metadata (or ``z_step_nm``, typed, the planes centred on 0).  A TIFF's step is in volts: times
    ``nm_per_v``, else the scanner of the file's microscope (`scanner_of`).  An .msr's stack is ``stack``
    (`choose_stack`).  ``bead`` k cuts the k-th brightest bead of the field out (`find_beads`, `cut`); 0 is
    the whole field when it holds one bead, the brightest cut out when it holds more."""
    if is_msr(path):
        scan = _read_msr(path, step_nm, z_step_nm, stack)
    else:
        if nm_per_v is None and not step_nm:
            nm_per_v = scanner_of(path)
        scan = _read_tiff(path, nm_per_v, step_nm, z_step_nm)
    return _with_bead(scan, int(bead or 0), box_um)


def _with_bead(scan: Scan, bead: int, box_um: float) -> Scan:
    found = find_beads(scan.stack, scan.step_nm, box_um)
    scan.beads = len(found)
    if bead == 0 and len(found) <= 1:
        return scan
    k = bead or 1
    if k > len(found):
        raise ValueError(f"{scan.name}: bead {k} asked, the field holds {len(found)}")
    chosen = found[k - 1]
    scan.stack, scan.box = cut(scan.stack, chosen)
    scan.bead = k
    scan.name = f"{scan.name} bead {k}"
    if chosen.crowded:
        scan.notes.append(f"bead {k} has a neighbour near: cut to ±{chosen.half_px * np.mean(scan.step_nm) / 1000:.2f} "
                          f"µm rather than ±{box_um:g} µm")
    w, h = scan.box[2], scan.box[3]
    if min(w, h) < 2 * chosen.half_px + 1:
        scan.notes.append(f"bead {k} is near the field's edge: its box is cut to {w} x {h} pixels")
    return scan


def _read_msr(path, step_nm, z_step_nm, stack: str) -> Scan:
    from ..io import obf
    s = choose_stack(msr_stacks(path), stack)
    info = obf.stacks(path)[s.index]
    data = obf.read_stack(path, info).astype(float)
    if step_nm:
        step, step_from = (float(step_nm), float(step_nm)), "typed"
    else:
        step, step_from = s.step_nm, f"the stack's axes ({s.step_nm[0]:g} x {s.step_nm[1]:g} nm)"
    K = data.shape[0]
    if z_step_nm:
        z, z_from = (np.arange(K) - (K - 1) / 2) * float(z_step_nm), "typed, centred on 0"
    else:
        z, z_from = s.z_nm, "the stack's z axis"
    return Scan(data, step, np.asarray(z, float), s.slm, f"{Path(path).stem} {s.name}", step_from, z_from,
                stack_name=s.name, optics=s.optics, slm_settings=s.slm_settings)


def _read_tiff(path, nm_per_v, step_nm, z_step_nm) -> Scan:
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
        step = scan_step(first, nm_per_v) if nm_per_v is not None else None
        if step is None and nm_per_v is None and "Confocal-StepX" in first:
            raise ValueError(f"{Path(path).name} records its scan step in volts and its microscope's scanner is not "
                             "known: name the microscope, or type the scanner's nm per volt or the scan step")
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


def describe_scan(path, nm_per_v: Optional[Sequence[float]] = None, stack: str = "") -> dict:
    """What the form says about a file before a run, without reading its pixels: the planes, the step, the z
    range and the SLM pattern -- and of an .msr its lit z stacks (``stacks``), the one ``stack`` names
    (``stack``) and its optics; ``{}`` keys left out where the file does not say."""
    if is_msr(path):
        stacks = msr_stacks(path)
        s = choose_stack(stacks, stack)
        return {"planes": s.shape[0], "shape": s.shape[1:], "step_nm": s.step_nm,
                "z_nm": (float(s.z_nm.min()), float(s.z_nm.max())), "slm": s.slm, "pattern": "none",
                "stacks": [t.name for t in stacks], "stack": s.name, "optics": s.optics}
    import tifffile
    out = {}
    with tifffile.TiffFile(str(path), is_mmstack=False, is_ome=False) as t:
        out["planes"] = len(t.pages)
        out["shape"] = tuple(t.pages[0].shape)
    frames = frame_metadata(path)
    if frames:
        first = frames[0]
        step = scan_step(first, nm_per_v) if nm_per_v is not None else None
        if step is not None:
            out["step_nm"] = step
        z = stage_z(frames)
        if z is not None:
            out["z_nm"] = (float(z.min()), float(z.max()))
        out["slm"] = slm_label(first)
    out["pattern"] = pattern_of(out.get("slm", ""), Path(path).name)
    return out
