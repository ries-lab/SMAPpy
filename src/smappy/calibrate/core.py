"""Single-channel experimental PSF calibration, independent of the GUI.

Axes are always z,y,x. Lateral distances are pixels; z distances are objective
nanometres. No camera pixel size, gain conversion, or mirroring is applied.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import re
import time
from typing import Optional

import numpy as np
from scipy import ndimage, signal
from scipy.interpolate import CubicSpline
from scipy.spatial import cKDTree

from ..io.calibration import SplineCalibration
from .input import BeadStack, discover_acquisitions, read_bead_stacks
from ..params import param


@dataclass
class CalibrationSettings:
    roi_size: int = param(27, label="bead box", unit="px", min=7,
                         help="the square cut around each bead; the model's size")
    # auto by default: a padding set by hand failed the check below as soon as
    # max xy shift was raised, with the cause in a field one does not look at
    padding: Optional[int] = param(None, unit="px", min=1, advanced=True,
                                   help="auto: max xy shift + 2, rounded down")
    dz_nm: Optional[float] = param(None, label="z step", unit="nm",
                                   help="auto: from the acquisition")
    detection_sigma_px: float = param(2., label="detection sigma", unit="px",
                                      advanced=True, help="the smoothing before beads are found")
    detection_threshold_sigma: float = param(6., label="threshold",
                                             unit="sigma", help="how far above the background "
                                                                "noise a bead must stand")
    min_distance_px: float = param(25., label="min distance", unit="px",
                                   help="beads closer than this to a neighbour are dropped")
    # 5 robust σ (November 2026): on the DECODE example beads (Evolve, astigmatic) the doubles scored
    # 0.25-0.71 against a median of 0.09 (σ 0.03), 13 of 104; on Zenodo's 1ch_40nm_bead the worst of 58 beads
    # 0.16 against 0.08 (σ 0.02), and on 1ch_FD_bead, whose shapes vary over the chip, 0.73 against 0.25
    # (σ 0.10): none marked in either
    double_k: Optional[float] = param(5., label="doubles (k)", min=1., advanced=True,
                                      help="robust standard deviations above the median shape "
                                           "difference at which a bead is marked a double; auto: "
                                           "none marked")
    max_xy_shift_px: float = param(3., label="max xy shift", unit="px",
                                   advanced=True, help="the largest lateral shift the "
                                                       "alignment allows a bead")
    max_z_shift_nm: float = param(250., label="max z shift", unit="nm",
                                  advanced=True, help="the largest shift in height the "
                                                      "alignment allows a bead")
    alignment_range_nm: float = param(500., label="alignment range", unit="nm",
                                      advanced=True, help="the z range around the focus "
                                                          "the alignment correlates over")
    registration_iterations: int = param(2, label="iterations", min=1,
                                         advanced=True, help="alignment passes")
    rejection_mad: float = param(1.5, label="rejection (MAD)", advanced=True,
                                 help="the shape cut, in robust standard deviations")
    # a Gaussian sigma; deliberately not the MATLAB smoothing lambda
    smooth_z_nm: float = param(20., label="smoothing z", unit="nm",
                               help="the spline's smoothing along z, a Gaussian's sigma")
    smooth_xy_px: float = param(0., label="smoothing xy", unit="px",
                                advanced=True, help="the spline's smoothing across")
    min_beads: int = param(1, label="min beads", min=1, advanced=True,
                           help="the fewest accepted beads to build from")
    brightness_range: Optional[float] = param(6., label="brightness range",
                                              advanced=True,
                                              help="largest accepted "
                                                   "max/min; auto disables "
                                                   "it")
    saturation_adu: Optional[float] = param(None, label="saturation",
                                            unit="ADU", advanced=True,
                                            help="auto: the integer type's "
                                                 "maximum")
    # The window's region, drawn on its Stacks page and set here by `psf_run.inputs`
    # (`drawn_region`: shapes to fit in and to leave out); a script's
    # ``(x, y, width, height)`` box still means one rectangle to fit in (M2's
    # 665LP stacks, one channel of a split chip, October 2026)
    region: Optional[object] = param(None, label="region", hidden=True,
                                     help="shapes in the stack's pixels, or (x, y, width, "
                                          "height): only beads found inside are used")

    @property
    def padding_px(self) -> int:
        """The padding in use: as set, or the smallest that passes `validate`."""
        if self.padding is None:
            return int(np.floor(self.max_xy_shift_px)) + 2
        return int(self.padding)

    def validate(self):
        for name in ('roi_size', 'padding', 'registration_iterations', 'min_beads'):
            v = getattr(self, name)
            if v is None and name == 'padding':
                continue
            if not isinstance(v, (int, np.integer)) or v < 1:
                raise ValueError(f'{name} must be a positive integer')
        if self.roi_size < 7 or self.roi_size % 2 != 1:
            raise ValueError('roi_size must be odd and at least 7')
        if self.double_k is not None and (not np.isfinite(self.double_k) or self.double_k <= 0):
            raise ValueError('double_k must be positive and finite, or None')
        for name in ('detection_sigma_px', 'detection_threshold_sigma',
                     'min_distance_px', 'alignment_range_nm', 'rejection_mad'):
            v = getattr(self, name)
            if not np.isfinite(v) or v <= 0:
                raise ValueError(f'{name} must be positive and finite')
        for name in ('max_xy_shift_px', 'max_z_shift_nm', 'smooth_z_nm', 'smooth_xy_px'):
            v = getattr(self, name)
            if not np.isfinite(v) or v < 0:
                raise ValueError(f'{name} must be nonnegative and finite')
        if self.max_xy_shift_px + 1 >= self.padding_px:
            raise ValueError(f'padding ({self.padding_px} px) must exceed max xy shift '
                             f'({self.max_xy_shift_px:g} px) by more than one pixel; '
                             f'set padding to auto')
        if self.dz_nm is not None and (not np.isfinite(self.dz_nm) or self.dz_nm <= 0):
            raise ValueError('dz_nm must be positive and finite')
        if self.brightness_range is not None and (
                not np.isfinite(self.brightness_range) or self.brightness_range < 1):
            raise ValueError('brightness_range must be at least one and finite, or None')
        if self.saturation_adu is not None and (
                not np.isfinite(self.saturation_adu) or self.saturation_adu <= 0):
            raise ValueError('saturation_adu must be positive and finite, or None')


@dataclass
class BeadCollection:
    volumes: np.ndarray             # bead,z,y,x; border background subtracted
    records: list                   # stable bead id, source, coordinates, brightness
    projections: list              # one per original stack, for review
    sources: list
    dz_nm: float
    settings: CalibrationSettings
    original_volumes: np.ndarray | None = None
    channel_offsets: np.ndarray | None = None
    # EM gain on the camera the beads were taken with, from the files' own
    # metadata; None when they do not say, or disagree.  Kept with the
    # calibration so the fitter can warn about data taken the other way.
    em_on: bool | None = None


@dataclass
class CalibrationResult:
    calibration: SplineCalibration
    beads: BeadCollection
    accepted: np.ndarray
    shifts: np.ndarray              # applied shifts, z planes,y pixels,x pixels
    residuals: np.ndarray
    correlations: np.ndarray
    coarse_shifts: np.ndarray
    coarse_correlations: np.ndarray
    reasons: list
    raw_psf: np.ndarray
    z_crop_start: int
    messages: list = field(default_factory=list)
    refits: dict = field(default_factory=dict)
    channel_calibrations: list = field(default_factory=list)
    channel_raw_psfs: list = field(default_factory=list)

    def save(self, path, overwrite=False):
        from ..io.calibration import save_spline_calibration
        diagnostics = {'accepted': self.accepted, 'shifts_zyx': self.shifts,
                       'coarse_shifts_zyx': self.coarse_shifts,
                       'coarse_correlations': self.coarse_correlations,
                       'residuals': self.residuals, 'correlations': self.correlations,
                       'raw_psf': self.raw_psf,
                       'bead_records_json': self.beads.records,
                       'reasons_json': self.reasons, 'sources_json': self.beads.sources,
                       'messages_json': self.messages, 'z_crop_start': self.z_crop_start}
        diagnostics.update({'refit_'+k: v for k, v in self.refits.items()})
        save_spline_calibration(path, self.calibration, diagnostics, overwrite=overwrite)


# What a saved calibration is called and where it goes, for either mode: the
# window proposes it, and the tutorials save under it.
MICROSCOPE = re.compile(r'(?:^|[_\-. /])(M\d{1,2})(?=$|[_\-. /])')
DATE_IN_NAME = re.compile(r'(?:^|[_\-])(\d{6}|\d{8})(?=$|[_\-])')


def acquisition_date(path):
    """The day the beads were taken, as SMAP writes it: YYMMDD.

    Micro-Manager records it in the summary metadata, which is where it
    belongs; the file's own timestamp is the fallback, since a stack that was
    copied around still dates the experiment better than nothing does.
    """
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    for candidate in (folder / 'metadata.txt', path):
        try:
            if candidate.name == 'metadata.txt' and candidate.is_file():
                # Micro-Manager writes it in UTF-8; only the date is wanted
                with open(candidate, 'r', encoding='utf-8', errors='replace') as handle:
                    text = handle.read(20000)
                found = re.search(r'"Date"\s*:\s*"(\d{4})-(\d{2})-(\d{2})', text)
                if found:
                    return found.group(1)[2:]+found.group(2)+found.group(3)
            elif candidate.is_file() and candidate.suffix.lower() in ('.tif', '.tiff'):
                import tifffile
                with tifffile.TiffFile(candidate) as tf:
                    summary = (tf.micromanager_metadata or {}).get('Summary') or {}
                date = str(summary.get('Date') or summary.get('Time') or '')[:10]
                found = re.match(r'(\d{4})-(\d{2})-(\d{2})', date)
                if found:
                    return found.group(1)[2:]+found.group(2)+found.group(3)
        except Exception:
            pass
    try:
        stamp = time.localtime((folder if folder.exists() else path).stat().st_mtime)
        return time.strftime('%y%m%d', stamp)
    except OSError:
        return ''


def calibration_save_defaults(paths, dual=False):
    """Where to put a calibration, and what to call it.

    ``<date>_<dataset>_<M#>_<3Dcal|2Ccal>``, which is what a calibration has to
    say for itself once a few dozen of them share a drive: when the beads were
    taken, which experiment they belong to, which microscope they came off and
    which kind of fit they are for.  Nothing that the dataset folder already
    says is repeated -- these names carry the date and the microscope more
    often than not.
    """
    modality = '2Ccal' if dual else '3Dcal'
    if not paths:
        return Path.cwd(), 'beads_'+modality
    first = Path(paths[0]).expanduser().resolve()
    stack_folder = first if first.is_dir() else first.parent
    destination = stack_folder.parent
    dataset = destination.name or stack_folder.name or 'beads'
    parts = [dataset]
    date = acquisition_date(first)
    if date and not DATE_IN_NAME.search(dataset):
        parts.insert(0, date)
    if not MICROSCOPE.search(dataset):
        found = MICROSCOPE.search(first.as_posix())     # '/' between folders on Windows too
        if found:
            parts.append(found.group(1))
    parts.append(modality)
    return destination, '_'.join(parts)


def calibration_save_path(path):
    """Native save dialogs may append an extension to an existing extension."""
    path = Path(path)
    name = path.name
    while name.lower().endswith('.h5'):
        name = name[:-3]
    return path.with_name((name or 'beads_calibration')+'.h5')


def detect_beads(images, settings):
    projection = np.max(images, axis=0)
    filtered = ndimage.gaussian_filter(projection.astype(float), settings.detection_sigma_px)
    background = np.median(filtered)
    noise = 1.4826 * np.median(np.abs(filtered - background))
    threshold = background + settings.detection_threshold_sigma * max(noise, np.finfo(float).eps)
    peaks = (filtered == ndimage.maximum_filter(filtered, size=3)) & (filtered > threshold)
    labels, n = ndimage.label(peaks)
    centers = ndimage.center_of_mass(filtered, labels, np.arange(1, n + 1)) if n else []
    yx = np.rint(centers).astype(int).reshape(-1, 2)
    radius = settings.roi_size // 2 + settings.padding_px
    good = ((yx >= radius) & (yx < np.array(images.shape[1:]) - radius)).all(axis=1)
    # Reject both members of a close pair, including a neighbor outside the usable border.
    for a, b in cKDTree(yx).query_pairs(settings.min_distance_px):
        good[a] = good[b] = False
    return yx[good], projection


def saturation_of(images, settings):
    """The ADU at which a pixel counts as saturated: the setting, else the integer type's full scale."""
    if settings.saturation_adu is not None:
        return float(settings.saturation_adu)
    dtype = getattr(images, 'dtype', None) or np.asarray(images).dtype     # a `Planes` is not read for it
    return float(np.iinfo(dtype).max) if np.issubdtype(dtype, np.integer) else None


#: A spot found at half the *detection sigma* this far from every spot found at the whole of it is a
#: neighbour the smoothing merged into a bead (`find_peaks`).  The beads' own projections stay one spot
#: at half the smoothing: on the DECODE and Zenodo example beads not one bead split, where the
#: astigmatic lobes of a defocused plane lie 2 px either side of the centre.
MERGED_PX = 3.0
#: Half the side of the patch of a bead's maximum projection its shape is judged by (`judge_shapes`).
SHAPE_HALF_PX = 8


def _maxima(projection, sigma, threshold_sigma):
    """The 3 × 3 local maxima of ``projection`` smoothed by ``sigma`` above ``threshold_sigma`` robust
    standard deviations of its median, as whole pixels (y, x), with the smoothed image and its median."""
    filtered = ndimage.gaussian_filter(projection.astype(float), sigma)
    background = np.median(filtered)
    noise = 1.4826 * np.median(np.abs(filtered - background))
    threshold = background + threshold_sigma * max(noise, np.finfo(float).eps)
    peaks = (filtered == ndimage.maximum_filter(filtered, size=3)) & (filtered > threshold)
    labels, n = ndimage.label(peaks)
    centers = ndimage.center_of_mass(filtered, labels, np.arange(1, n + 1)) if n else []
    return np.rint(centers).astype(int).reshape(-1, 2), filtered, background


def merged_neighbours(projection, yx, settings):
    """Per spot of ``yx`` (`_maxima` at *detection sigma*), the heights of the neighbours within
    *min distance* that the smoothing merged into it: spots found at half the smoothing farther than
    `MERGED_PX` from every spot of ``yx``.

    *Detection sigma* (2 px) on top of the spot's own width blends a second bead 5-7 px from the first
    into one maximum: on the DECODE example beads 5 of 104 doubles passed isolation so.  A neighbour's
    height is put on the scale of the whole smoothing by the ratio of the two at the spot it lies
    beside, so `select_beads` judges it as it judges any neighbour; the bead's own tail under it makes
    it, if anything, taller."""
    if not len(yx):
        return []
    fine_yx, fine, fine_bg = _maxima(projection, settings.detection_sigma_px / 2,
                                     settings.detection_threshold_sigma)
    if not len(fine_yx):
        return [[] for _ in yx]
    coarse_smoothed = ndimage.gaussian_filter(projection.astype(float), settings.detection_sigma_px)
    coarse_bg = np.median(coarse_smoothed)
    gap, _ = cKDTree(yx).query(fine_yx)
    hidden = fine_yx[gap >= MERGED_PX]
    out = [[] for _ in yx]
    if not len(hidden):
        return out
    for i, near in enumerate(cKDTree(hidden).query_ball_point(yx, settings.min_distance_px)):
        if not near:
            continue
        y, x = yx[i]
        ratio = (coarse_smoothed[y, x] - coarse_bg) / max(fine[y, x] - fine_bg, np.finfo(float).eps)
        out[i] = [float((fine[q, p] - fine_bg) * ratio) for q, p in hidden[near]]
    return out


def find_peaks(images, settings):
    """Every bright spot of one stack ([z, y, x]): its whole pixel (y, x), the stack's projection, each
    spot's height (the smoothed projection at it, above the projection's median) and the heights of the
    neighbours the smoothing merged into it (`merged_neighbours`).

    The maximum over z, smoothed by `detection_sigma_px`, above `detection_threshold_sigma` robust
    standard deviations (1.4826 × MAD) of its median; local maxima over 3 × 3, their centres of mass.
    No border or isolation here: `select_beads` decides those.  The height is local, so a spot beside a
    bead is not credited with the bead's light, as a box around it would be."""
    projection = np.max(images, axis=0)
    yx, filtered, background = _maxima(projection, settings.detection_sigma_px,
                                       settings.detection_threshold_sigma)
    # merged neighbours against every spot, before *region*: a bead just outside it still is one
    hidden = merged_neighbours(projection, yx, settings)
    region = getattr(settings, "region", None)
    if region is not None:
        from ..drawn_region import keep
        inside = keep(yx[:, 1], yx[:, 0], region)
        yx, hidden = yx[inside], [h for h, keep in zip(hidden, inside) if keep]
    heights = filtered[yx[:, 0], yx[:, 1]] - background if len(yx) else np.zeros(0)
    return yx, projection, heights, hidden


def in_region(x, y, region) -> np.ndarray:
    """Which of the pixels (x, y) lie in ``region``: shapes (`drawn_region`), or an (x0, y0, width,
    height) box in the image's pixels."""
    from ..drawn_region import keep
    return keep(x, y, region)


def measure_peaks(images, yx, settings, saturation=None, heights=None, merged=None):
    """What a calibration records of each spot: its whole pixel, its background (one median of its box's
    border over the whole stack, which keeps the axial change of the tails), its brightness (the
    brightest plane's sum above that), its peak and whether it reaches ``saturation``, and whether its
    box (`roi_size` + `padding`) lies inside the image (``inside``).  A box at the edge is clipped, so a
    spot there is measured too: it may still be a neighbour that spoils a bead's isolation.  ``heights``
    (`find_peaks`) are kept as ``height``, what isolation judges a neighbour by, and ``merged`` as
    ``merged``, the heights of the neighbours the detection's smoothing merged into the spot.  The
    spot's maximum projection about its centre is kept as ``_shape`` for `judge_shapes`, which removes
    it: a record is saved as JSON."""
    images = np.asarray(images, np.float32)
    radius = settings.roi_size//2 + settings.padding_px
    Y, X = images.shape[1:]
    records = []
    for i, (y, x) in enumerate(yx):
        volume = images[:, max(y-radius, 0):y+radius+1, max(x-radius, 0):x+radius+1]
        peak_adu = float(np.max(volume))
        border = np.concatenate((volume[:, 0], volume[:, -1],
                                 volume[:, 1:-1, 0], volume[:, 1:-1, -1]), axis=1)
        # One scalar for the whole bead z-stack: preserve axial changes
        # in the background/PSF tails instead of removing them plane-wise.
        background = float(np.median(border))
        brightness = float(np.max((volume - background).sum(axis=(1, 2))))
        records.append({'x_px': int(x), 'y_px': int(y), 'brightness_adu': brightness,
                        'background_adu': background, 'peak_adu': peak_adu,
                        'saturation_adu': saturation,
                        'saturated': bool(saturation is not None and peak_adu >= saturation),
                        'inside': bool(radius <= y < Y - radius and radius <= x < X - radius),
                        'height': float('nan') if heights is None else float(heights[i]),
                        'merged': [] if merged is None else [float(h) for h in merged[i]],
                        '_shape': _shape_patch(images, y, x, settings)})
    return records


def _shape_patch(images, y, x, settings):
    """The maximum over z of a square about (y, x), `SHAPE_HALF_PX` (at most half the bead box) either
    side; None where it would leave the image.  The maximum keeps a bead's shape whatever plane its
    focus is in: the DECODE example beads' foci spread over 13 planes."""
    half = min(SHAPE_HALF_PX, settings.roi_size // 2)
    if not (half <= y < images.shape[1] - half and half <= x < images.shape[2] - half):
        return None
    return np.max(images[:, y - half:y + half + 1, x - half:x + half + 1], axis=0)


def brightness_centre(records, brightness_range, key='brightness_adu'):
    """The typical bead's brightness and the bound below which a spot is a speck, (centre, lower);
    (None, None) with no range or no unsaturated spot.

    The centre is the median weighted by each spot's own light (``key``), so it sits among the beads
    however many specks there are: a speck carries a tenth of a bead's light.  On Zenodo
    `1ch_40nm_bead` detection at 6, 4 and 3 robust σ found 60, 144 and 332 specks beside 58 beads; the
    plain median, even recomputed without the dim ones, fell among the specks at 3σ, this one stayed
    at 13 000-22 000 ADU and kept all 58 beads.  The bound is centre/√range, the bead average's *too dim*
    with this centre.  It decides only what is a speck (`select_beads`, `pupil.single_rois`); the bead
    average's verdict keeps its plain median (`classify_brightness`)."""
    values = np.asarray([r[key] for r in records], float)
    pool = values[~np.asarray([r['saturated'] for r in records], bool) & (values > 0)]
    if brightness_range is None or not len(pool):
        return None, None
    ordered = np.sort(pool)
    cumulative = np.cumsum(ordered)
    centre = float(ordered[np.searchsorted(cumulative, cumulative[-1] / 2)])
    return centre, centre/np.sqrt(brightness_range)


def select_beads(candidates, settings):
    """The beads among every stack's spots (``candidates``: one `measure_peaks` list per stack): inside
    the image, with light above their background, and isolated -- no other spot within
    `min_distance_px` that is itself bright enough to be a bead or saturated, found as a spot of its
    own or merged into this one by the smoothing (``merged``, `merged_neighbours`).  A faint speck beside a
    bead does not cost the bead (on Zenodo `2ch_40nm_bead` a lower detection threshold lost real pairs
    to specks this way); bright dirt, a saturated blob or a neighbour beyond the border still does.
    A neighbour is judged by its local ``height`` (`find_peaks`), not its box, which beside a bead
    holds the bead's light too; the bound is the *too dim* one, over all stacks
    (`brightness_centre`).  With no `brightness_range`, every neighbour counts.  Records come back with
    their stack index."""
    _, lower = brightness_centre([r for stack in candidates for r in stack], settings.brightness_range,
                                 key='height')
    kept = []
    for si, records in enumerate(candidates):
        if not records:
            continue
        yx = np.array([(r['y_px'], r['x_px']) for r in records])
        counts = np.array([lower is None or r['saturated'] or not r['height'] < lower for r in records])
        # a neighbour the smoothing merged into the spot counts as any other would (`merged_neighbours`)
        crowded = np.array([any(lower is None or not h < lower for h in r.get('merged', ())) for r in records],
                           bool)
        for a, b in cKDTree(yx).query_pairs(settings.min_distance_px):
            crowded[a] |= counts[b]
            crowded[b] |= counts[a]
        kept += [dict(r, stack=si) for r, c in zip(records, crowded)
                 if r['inside'] and not c and r['brightness_adu'] > 0]
    return kept


def find_stack_beads(images, settings, saturation=None):
    """The beads of one stack and what is recorded of each, with its projection: `find_peaks`,
    `measure_peaks` and `select_beads` on this stack alone.  A calibration of several stacks selects
    over all of them at once (`collect_beads`, `pupil.single_rois`), so the bound is the same in each."""
    yx, projection, heights, merged = find_peaks(np.asarray(images, np.float32), settings)
    records = judge_shapes(select_beads([measure_peaks(images, yx, settings, saturation, heights, merged)],
                                        settings), settings)
    return [{k: v for k, v in r.items() if k != 'stack'} for r in records], projection


def shape_scores(patches):
    """How far each patch (a bead's maximum projection, `_shape_patch`) is from the median of all: the
    sum of absolute differences of the patches, each less the median of its border, clipped at zero,
    shifted by its centre of mass to the middle (linear interpolation) and divided by its sum; between
    0 and 2.  NaN for a missing or empty patch.

    The maximum projection does not depend on which plane a bead's focus is in, so beads at different
    heights compare; a double's is two spots or one spot too long, and a clump's too wide."""
    out = np.full(len(patches), np.nan)
    shaped = []
    for i, patch in enumerate(patches):
        if patch is None:
            continue
        patch = np.asarray(patch, float)
        border = np.concatenate((patch[0], patch[-1], patch[1:-1, 0], patch[1:-1, -1]))
        patch = np.clip(patch - np.median(border), 0, None)
        total = patch.sum()
        if not total > 0:
            continue
        centre = (np.asarray(patch.shape) - 1) / 2
        patch = ndimage.shift(patch, centre - np.asarray(ndimage.center_of_mass(patch)), order=1)
        shaped.append((i, patch / max(patch.sum(), np.finfo(float).eps)))
    if not shaped:
        return out
    median = np.median([p for _, p in shaped], axis=0)
    median /= max(median.sum(), np.finfo(float).eps)
    for i, patch in shaped:
        out[i] = float(np.abs(patch - median).sum())
    return out


def judge_shapes(records, settings, min_beads=5):
    """Mark the beads whose shape is far from the others' (`shape_scores`) a double: ``double`` True and
    the score as ``shape``, in place; ``_shape`` removed from every record.  Returned for chaining.

    Two beads closer than the smoothing can split -- 2 px on the DECODE example beads -- are one spot to
    any peak search; only the shape tells them.  The median score and its spread (1.4826 × MAD) come
    from the beads, specks out (`brightness_centre`, whose noisy patches score high); a bead is a double
    above the median plus `double_k` spreads, and never below twice the median, so a set of near-perfect
    beads does not mark the merely good.  A speck is scored but never marked: it is *too dim* already.
    Fewer than ``min_beads`` beads have no median to judge by, and *doubles (k)* on auto marks none."""
    patches = [r.pop('_shape', None) for r in records]
    scores = shape_scores(patches)
    _, speck = brightness_centre(records, settings.brightness_range)
    beads = np.array([speck is None or r['saturated'] or r['brightness_adu'] >= speck for r in records], bool)
    pool = scores[beads & np.isfinite(scores)]
    limit = None
    if settings.double_k is not None and len(pool) >= min_beads:
        median = float(np.median(pool))
        spread = 1.4826 * float(np.median(np.abs(pool - median)))
        limit = median + max(settings.double_k * spread, median)
    for r, score, bead in zip(records, scores, beads):
        r['shape'] = float(score)
        r['double'] = bool(limit is not None and bead and score > limit)
    return records


def classify_brightness(records, settings):
    """Each record's brightness verdict, in place: *saturated*, *too dim*, *too bright* (outside
    `brightness_range` about the unsaturated beads' median) or *accepted*.  The bead average drops
    what is not accepted; the pupil model only shows it, since it judges every bead by its fit."""
    # the plain median, as ever: the verdict a user knows; `brightness_centre` only finds specks
    brightness = np.asarray([r['brightness_adu'] for r in records])
    unsaturated = np.asarray([not r['saturated'] for r in records], bool)
    if np.any(unsaturated) and settings.brightness_range is not None:
        center = float(np.median(brightness[unsaturated]))
        half_range = np.sqrt(settings.brightness_range)
        lower, upper = center/half_range, center*half_range
    else:
        lower, upper = None, None
    for rec in records:
        if rec['saturated']:
            reason = 'saturated'
        elif lower is not None and rec['brightness_adu'] < lower:
            reason = 'too dim'
        elif upper is not None and rec['brightness_adu'] > upper:
            reason = 'too bright'
        else:
            reason = 'accepted'
        rec['brightness_reason'] = reason
        rec['brightness_accepted'] = reason == 'accepted'
        rec['brightness_lower_adu'] = lower
        rec['brightness_upper_adu'] = upper
    return lower, upper


def collect_beads(inputs, settings=None, progress=None):
    """Extract only bead volumes; full camera stacks are released acquisition by acquisition.

    Inputs may be paths or an iterable of BeadStack objects for in-memory use.
    Multiple channels are rejected rather than averaged into an invalid PSF.
    """
    settings = settings or CalibrationSettings()
    settings.validate()
    report = progress or (lambda message: None)
    if isinstance(inputs, BeadStack):
        inputs = [inputs]
    elif isinstance(inputs, (str, bytes)) or hasattr(inputs, '__fspath__'):
        inputs = [inputs]
    inputs = list(inputs)
    if not inputs:
        raise ValueError('select at least one acquisition')
    em_states = []
    if isinstance(inputs[0], BeadStack):
        batches = ([s] for s in inputs)
    else:
        paths = discover_acquisitions(inputs)
        batches = (read_bead_stacks(p, settings.dz_nm) for p in paths)
        em_states = [_em_on(p) for p in paths]
    volumes, records, projections, sources = [], [], [], []
    candidates, cut = [], {}
    dz = None
    channels = set()
    radius = settings.roi_size // 2 + settings.padding_px
    for batch in batches:
        for stack in batch:
            report(f'Reading beads: {stack.source} {stack.axes}')
            camera_images = np.asarray(stack.images)
            images = np.asarray(camera_images, dtype=np.float32)
            z = np.asarray(stack.z_nm, dtype=float)
            if (images.ndim != 3 or z.shape != (images.shape[0],) or len(z) < 4
                    or not np.isfinite(images).all() or not np.isfinite(z).all()
                    or np.any(np.diff(z) <= 0)
                    or not np.allclose(np.diff(z), stack.dz, rtol=.02, atol=.1)):
                raise ValueError(f'{stack.source}: invalid images or nonuniform increasing z grid')
            channels.add(str(stack.axes.get('channel', 0)))
            if len(channels) > 1:
                raise ValueError('selected acquisitions contain multiple channels; '
                                 'single-channel calibration cannot pool them')
            if dz is None:
                dz = stack.dz
            if not np.isclose(stack.dz, dz, rtol=.02, atol=.1):
                raise ValueError('selected stacks have different z spacing; resample explicitly')
            si = len(sources)
            sources.append({'path': stack.source, 'axes': stack.axes,
                            'shape': list(images.shape), 'z_nm': z.tolist()})
            yx, projection, heights, merged = find_peaks(images, settings)
            projections.append(projection)
            spots = measure_peaks(images, yx, settings, saturation_of(camera_images, settings), heights, merged)
            candidates.append(spots)
            # cut now, the stack is released after this loop; which are beads is decided over all stacks
            for spot in spots:
                if spot['inside'] and spot['brightness_adu'] > 0:
                    y, x = spot['y_px'], spot['x_px']
                    cut[(si, x, y)] = ((images[:, y-radius:y+radius+1, x-radius:x+radius+1]
                                        - spot['background_adu']) / spot['brightness_adu'])
    for rec in judge_shapes(select_beads(candidates, settings), settings):
        records.append(dict(rec, id=len(records)))
        volumes.append(cut[(rec['stack'], rec['x_px'], rec['y_px'])])
    del cut
    if not records:
        raise ValueError('no isolated beads found; review detection and the bead box')
    classify_brightness(records, settings)
    usable = sum(r['brightness_accepted'] for r in records)
    if usable < settings.min_beads:
        raise ValueError(f'only {usable} brightness-qualified isolated beads found; '
                         f'need {settings.min_beads}. '
                         'Review detection, brightness range, and saturation settings.')
    # Center crop different stack lengths without stretching z or extrapolating.
    nz = min(v.shape[0] for v in volumes)
    nz -= 1 - nz % 2
    for rec, vol in zip(records, volumes):
        rec['start_plane'] = (vol.shape[0] - nz) // 2
    volumes = np.stack([v[r['start_plane']:r['start_plane']+nz]
                        for v, r in zip(volumes, records)]).astype(np.float32)
    known = {state for state in em_states if state is not None}
    em_on = known.pop() if len(known) == 1 and None not in em_states else None
    return BeadCollection(volumes, records, projections, sources, dz, settings,
                          em_on=em_on)


def _em_on(path):
    """Whether a bead acquisition was taken with EM gain, as the fitter would
    read it (the file's metadata and the camera database); None if unknown."""
    try:
        from ..io.tiff import camera_metadata, open_stack
        return camera_metadata(open_stack(path), require=False).em_on
    except Exception:
        return None


def estimate_shift(reference, moving, limits=None, z_window=None, lateral_window=None,
                   return_quality=False):
    """Linear normalized cross-correlation plus local subpixel refinement.

    ``limits`` constrains only the correlation search and is independent of the
    acceptance limits in :class:`CalibrationSettings`. A central ``z_window`` is
    useful after a full-stack coarse pass. Correlation is linear, never circular.
    Returned shifts are applied to ``moving`` in z,y,x order.
    """
    reference = np.asarray(reference, float)
    moving = np.asarray(moving, float)
    if reference.ndim == 4 and reference.shape == moving.shape:
        return estimate_pair_shift(reference, moving, limits, z_window, lateral_window,
                                   return_quality)
    if reference.shape != moving.shape or reference.ndim != 3:
        raise ValueError('reference and moving volumes must have the same 3D shape')
    shape = np.asarray(reference.shape)
    search_slices = [slice(0, n) for n in shape]
    if z_window is not None:
        width = min(shape[0], max(7, int(round(z_window))))
        start = (shape[0]-width)//2
        search_slices[0] = slice(start, start+width)
    if lateral_window is not None:
        for axis in (1, 2):
            width = min(shape[axis], max(5, int(round(lateral_window))))
            start = (shape[axis]-width)//2
            search_slices[axis] = slice(start, start+width)
    search_slices = tuple(search_slices)
    ref_search = reference[search_slices].copy()
    mov_search = moving[search_slices].copy()
    ref_search -= ref_search.mean()
    mov_search -= mov_search.mean()
    if limits is None:
        limits = (np.asarray(ref_search.shape)-3)//2
    limits = np.minimum(np.asarray(limits, float), (np.asarray(ref_search.shape)-3)//2)
    limits = np.maximum(limits, 0)

    # Normalize every linear-correlation lag by the energy in its actual overlap.
    # This retains SMAP's broad peak search without its circular wraparound.
    reverse = (slice(None, None, -1),)*3
    numerator = signal.fftconvolve(ref_search, mov_search[reverse], mode='full')
    ref_energy = signal.fftconvolve(ref_search**2, np.ones_like(mov_search), mode='full')
    mov_energy = signal.fftconvolve(np.ones_like(ref_search), (mov_search**2)[reverse],
                                    mode='full')
    correlation = numerator/np.sqrt(np.maximum(ref_energy*mov_energy, 1e-30))
    center = np.asarray(mov_search.shape)-1
    ranges = [np.arange(-int(np.floor(limit)), int(np.floor(limit))+1)
              for limit in limits]
    block = correlation[np.ix_(*[c+r for c, r in zip(center, ranges)])]
    peak = np.unravel_index(np.nanargmax(block), block.shape)
    initial = np.asarray([r[i] for r, i in zip(ranges, peak)], float)

    # Refine only one pixel around the coarse peak on a fixed, valid overlap.
    lo = np.asarray([s.start for s in search_slices])
    hi = np.asarray([s.stop for s in search_slices])
    lo = np.maximum(lo, np.ceil(initial+2).astype(int))
    hi = np.minimum(hi, np.floor(shape+initial-2).astype(int))
    if np.any(hi-lo < 3):
        quality = float(block[peak])
        return (initial, quality) if return_quality else initial
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    ref = reference[region].ravel()
    ref -= ref.mean()
    ref /= max(np.linalg.norm(ref), 1e-15)

    base = initial.astype(int)

    def correlation_at(lag):
        sample = moving[tuple(slice(a-d, b-d) for a, b, d in zip(lo, hi, base+lag))].ravel()
        sample = sample-sample.mean()
        return np.dot(sample, ref)/max(np.linalg.norm(sample), 1e-15)

    delta, quality = subvoxel_peak(correlation_at)
    shift = initial+delta
    return (shift, quality) if return_quality else shift


def subvoxel_peak(correlation_at):
    """The sub-voxel maximum of a correlation, from its 27 values around a peak.

    ``correlation_at(lag)`` is the normalised correlation with the moving
    stack displaced by a whole-voxel ``lag`` in {-1, 0, 1}^3 from the integer
    peak -- a slice and a dot product, with no resampling.  Their logarithm
    is interpolated by the triquadratic through all 27 (every z^i y^j x^k,
    i, j, k <= 2), and its maximum, found by Newton's method, is the shift,
    limited to a voxel either way.

    The logarithm, because the correlation of two blurred spots is close to
    a Gaussian peak, which it makes a quadratic.  The triquadratic rather
    than a quadratic, because the peak is far flatter in z than across -- at
    20 nm steps the correlation drops 0.05% over a plane and 11% over a
    pixel -- and its z curvature changes with the lateral offset, since an
    astigmatic PSF's width changes with z.  A least-squares quadratic
    averaged that change into the z curvature and pulled every bead towards
    a whole plane, by 0.15 of a plane at a half-plane offset (noiseless, the
    PSF of `tests/test_bead_calibration.py`; the triquadratic: 0.013, the
    Powell refinement 0.07).  With the mixed cubic terms added it still left
    1.3 nm z error on simulated beads all at one height, where the
    triquadratic leaves 0.95.

    This replaced maximising the same correlation over resampled stacks:
    linear interpolation, Powell within a voxel, ~80 evaluations and ~80 ms
    a bead.  Simulated beads (`smappy.simulate`'s PSF, 20000 photons; 3
    stacks of 9 at 20 nm steps, each bead at its own height within +-60 nm
    and off the pixel grid, 3 seeds), against their true shifts:

                                  Powell     this
        refinement, per bead          80 ms      9 ms
        `build_calibration`           6.1 s      2.5 s
        `calibrate_dual`              11.4 s     5.2 s
        z error, rms                  5.7 nm     1.4 nm
        lateral error, rms            0.006 px   0.0035 px
        refitted beads' z error, rms  5.25 nm    5.34 nm

    (40 nm steps: z error 9.4 -> 2.1 nm.)  Linear interpolation smooths the
    moving stack by an amount that depends on the fractional shift, which
    pulls its optimum towards whole voxels.  Only with every bead at the
    same height, on a plane, where interpolation is exact, was it the closer
    of the two: 1.06 nm against 0.95 for one colour, 0.60 against 0.81 for
    two.  (The times are this change alone; `shift_volume` then halved both
    again.)

    Where the values are not all positive or the fit has no maximum within a
    voxel, each axis is fitted on its own (a three-point parabola) and an
    axis without a maximum keeps its integer peak.  Returns the shift from the
    integer peak and the correlation at it.
    """
    values = np.array([correlation_at(lag) for lag in _LAGS])
    centre = float(values[13])
    if np.all(values > 0) and np.all(np.isfinite(values)):
        coeff = _INTERPOLATE@np.log(values)
        delta = np.zeros(3)
        for _ in range(10):
            _, gradient, hessian = _polynomial(coeff, delta)
            if not np.all(np.linalg.eigvalsh(hessian) < 0):
                break
            step = np.linalg.solve(hessian, -gradient)
            delta = delta+step
            if np.max(np.abs(delta)) > 1:
                break
            if np.max(np.abs(step)) < 1e-5:
                return delta, float(np.exp(_polynomial(coeff, delta)[0]))
    delta = np.zeros(3)
    for axis, (lower, upper) in enumerate(((values[4], values[22]), (values[10], values[16]),
                                           (values[12], values[14]))):
        curvature = lower-2*centre+upper
        if curvature < 0:
            delta[axis] = np.clip(.5*(lower-upper)/curvature, -1, 1)
    return delta, centre


# the lags {-1, 0, 1}^3 in z,y,x order (the centre is the 13th), the
# exponents of the triquadratic through them, and the matrix that takes the
# 27 values to its coefficients
_LAGS = np.stack(np.meshgrid(*[[-1, 0, 1]]*3, indexing='ij'), -1).reshape(-1, 3)
_EXPONENTS = np.array([(i, j, k) for i in range(3) for j in range(3) for k in range(3)])
_INTERPOLATE = np.linalg.inv(np.prod(_LAGS[:, None, :].astype(float)**_EXPONENTS[None],
                                     axis=2))


def _polynomial(coeff, delta):
    """Value, gradient and Hessian at ``delta`` of sum_k c_k prod_i delta_i^e_ki."""
    e = _EXPONENTS
    unit = np.eye(3, dtype=int)

    def terms(exponents):  # a negative exponent only ever meets a zero factor
        return np.prod(delta**np.maximum(exponents, 0), axis=1)

    value = float(coeff@terms(e))
    gradient = np.array([coeff@(e[:, a]*terms(e-unit[a])) for a in range(3)])
    hessian = np.array([[coeff@(e[:, a]*(e[:, b]-(a == b))*terms(e-unit[a]-unit[b]))
                         for b in range(3)] for a in range(3)])
    return value, gradient, hessian


def shift_volume(volume, shift):
    """``volume`` translated by ``shift`` (z,y,x), cubic B-spline, zero outside.

    What ``ndimage.shift(volume, shift, order=3, mode='constant')`` gives, in
    a seventh of the time.  A translation moves every voxel by the same
    fraction, so the interpolation weights are the same four numbers at every
    voxel along an axis, and the 3D interpolation is three 1D passes: the
    spline prefilter, then one correlation with those four weights (at the
    whole-voxel offset).  ``ndimage.shift`` evaluates 64 weights per voxel
    instead.  4-9 ms against 27-33 ms for an (81, 31, 31) bead, which halved
    `build_calibration` (2.7 -> 1.25 s, 3 stacks of 9 at 20 nm steps) and
    `calibrate_dual` (5.3 -> 2.5 s).  The boundary is ndimage's too -- the
    coefficients continue by mirroring and a sample from outside the input is
    zero -- so the result is the same to the bit, edges included: zero-padding
    the coefficients instead changed the outermost voxels even at zero shift,
    and with them which beads a bright-edged test stack accepted.
    """
    volume = np.asarray(volume)
    c = volume.astype(float)
    for axis in range(c.ndim):
        c = ndimage.spline_filter1d(c, 3, axis=axis, mode='mirror')
    for axis, s in enumerate(np.asarray(shift, float)):
        # output i samples the spline at i - s: taps at i+k-1 .. i+k+2
        k = int(np.floor(-s))
        f = -s-k
        weights = np.array([(1-f)**3, 3*f**3-6*f**2+4, -3*f**3+3*f**2+3*f+1, f**3])/6
        m = abs(k)+2
        kernel = np.zeros(2*m+1)
        kernel[m+k-1:m+k+3] = weights
        # the coefficients continue by mirroring, as ndimage's do; only a
        # sample taken from outside the input is zero
        c = ndimage.correlate1d(c, kernel, axis=axis, mode='mirror')
        source = np.arange(c.shape[axis])-s
        outside = (source < 0) | (source > c.shape[axis]-1)
        c[(slice(None),)*axis+(outside,)] = 0.
    return c.astype(volume.dtype) if np.issubdtype(volume.dtype, np.floating) else c


def robust_shape_error(sample, reference):
    """Amplitude-invariant normalized error against a leave-one-out 3D PSF.

    A robust amplitude ratio is measured on the reference's brightest quartile;
    the full-volume RMS and correlation then retain sensitivity to broad shape
    disagreement. Background is not refitted because extraction already removes
    one independently measured border background from each bead. The caller
    supplies a leave-one-out reference where possible, so a bead cannot improve
    its own template. Returns shape error and diagnostic correlation.
    """
    sample = np.asarray(sample, float)
    reference = np.asarray(reference, float)
    if sample.shape != reference.shape or sample.ndim not in (3, 4):
        raise ValueError('sample and reference must be matching 3D volumes')
    informative = reference > np.quantile(reference, .75)
    valid = informative & np.isfinite(sample) & np.isfinite(reference) & (
        np.abs(reference) > 1e-12)
    if np.count_nonzero(valid) < 8:
        return np.nan, np.nan
    amplitude = float(np.median(sample[valid]/reference[valid]))
    if not np.isfinite(amplitude) or amplitude <= 0:
        return np.inf, -1.
    matched = sample/amplitude
    signal_power = max(float(np.mean(reference**2)), 1e-20)
    error = float(np.sqrt(np.mean((matched-reference)**2)/signal_power))
    x_centered = reference.ravel()-reference.mean()
    y_centered = matched.ravel()-matched.mean()
    correlation = float(np.dot(x_centered, y_centered) / max(
        np.linalg.norm(x_centered) * np.linalg.norm(y_centered), 1e-15))
    return error, correlation


def spline_coefficients(psf):
    """Tensor-product not-a-knot cubic coefficients in fitter order.

    Three batched 1D transforms replace one 64x64 solve per voxel. Coefficient
    index is 16*pz+4*py+px, and the spatial layout is z,y,x (C contiguous).
    """
    psf = np.asarray(psf, float)
    if psf.ndim != 3 or min(psf.shape) < 4 or not np.isfinite(psf).all():
        raise ValueError('spline input must be finite, 3D, with at least four samples per axis')
    nz, ny, nx = psf.shape
    cx = CubicSpline(np.arange(nx), psf, axis=2).c[::-1]  # px,x,z,y
    cy = CubicSpline(np.arange(ny), cx, axis=3).c[::-1]   # py,y,px,x,z
    cz = CubicSpline(np.arange(nz), cy, axis=4).c[::-1]   # pz,z,py,y,px,x
    return np.ascontiguousarray(cz.transpose(0, 2, 4, 1, 3, 5).reshape(64, nz-1, ny-1, nx-1),
                                dtype=np.float32)


def build_calibration(beads, excluded=(), progress=None):
    """Align and average a collection; excluded contains stable integer bead IDs.

    Alignment follows SMAP's two-stage structure: a broad full-stack correlation,
    rejection before template construction, then central correlation refinements.
    Unlike SMAP, correlations are linear rather than circular and maximum shifts
    are post-search acceptance criteria rather than optimizer bounds.
    """
    s = beads.settings
    s.validate()
    report = progress or (lambda message: None)
    volumes = beads.volumes
    paired = volumes.ndim == 5
    n = len(volumes)
    nz, ny, nx = volumes.shape[-3:]
    excluded = set(excluded)
    if not excluded.issubset(range(n)):
        raise ValueError('excluded contains unknown bead IDs')
    manual = np.array([i not in excluded for i in range(n)])
    brightness_ok = np.array([r.get('brightness_accepted', True) for r in beads.records])
    candidates = manual & brightness_ok
    if candidates.sum() < s.min_beads:
        raise ValueError(f'keep at least {s.min_beads} brightness-qualified beads')
    candidate_ids = np.flatnonzero(candidates)
    p = s.padding_px

    # SMAP seeds registration with the least-deviant half of the unaligned beads,
    # not one possibly atypical bead. The input volumes are already brightness
    # normalized, so squared shape deviation is sufficient for this ranking.
    preliminary = np.mean(volumes[candidates], axis=0)
    deviation = np.mean((volumes[candidate_ids]-preliminary)**2,
                        axis=tuple(range(1, volumes.ndim)))
    reference_count = max(int(np.ceil(len(candidate_ids)/2)), min(5, len(candidate_ids)))
    reference_ids = candidate_ids[np.argsort(deviation)[:reference_count]]
    reference = np.mean(volumes[reference_ids], axis=0)

    lateral_window = min(13, ny, nx)
    if lateral_window % 2 == 0:
        lateral_window -= 1
    full_limits = np.array([(nz-7)//2, (lateral_window-3)//2,
                            (lateral_window-3)//2], float)
    central_planes = min(nz, max(7, int(round(s.alignment_range_nm/beads.dz_nm))))
    refine_limits = np.array([(central_planes-3)//2, full_limits[1], full_limits[2]], float)
    shifts = np.full((n, 3), np.nan)
    coarse_shifts = np.full((n, 3), np.nan)
    coarse_quality = np.full(n, np.nan)
    shifted = np.zeros_like(volumes)

    for i in candidate_ids:
        report(f'Coarse full-stack alignment: bead {i+1}/{n}')
        coarse_shifts[i], coarse_quality[i] = estimate_shift(
            reference, volumes[i], full_limits, lateral_window=lateral_window,
            return_quality=True)
    # Correlation defines shifts relative to an arbitrary seed-reference origin.
    # A robust common translation makes maximum-shift rejection relative to the
    # bead consensus instead of whichever subset happened to seed the reference.
    origin = np.median(coarse_shifts[candidates], axis=0)
    coarse_shifts[candidates] -= origin
    shifts[candidates] = coarse_shifts[candidates]

    def shift_is_acceptable(values):
        z_ok = np.abs(values[:, 0])*beads.dz_nm <= s.max_z_shift_nm
        xy_ok = np.hypot(values[:, 1], values[:, 2]) <= s.max_xy_shift_px
        if paired and beads.channel_offsets is not None:
            total_xy = values[:, None, 1:]+beads.channel_offsets[:, :, 1:]
            xy_ok &= np.all(np.abs(total_xy) <= p-1, axis=(1, 2))
        return z_ok, xy_ok

    def apply_shifts(ids):
        for bead_id in ids:
            if paired and beads.original_volumes is not None:
                for ch in range(volumes.shape[1]):
                    shifted[bead_id, ch] = shift_volume(beads.original_volumes[bead_id, ch],
                            shifts[bead_id]+beads.channel_offsets[bead_id, ch])
                continue
            delta = np.r_[0., shifts[bead_id]] if paired else shifts[bead_id]
            shifted[bead_id] = (shift_volume(volumes[bead_id], delta) if not paired else
                                np.stack([shift_volume(v, delta[1:]) for v in volumes[bead_id]]))

    def overlap_region(mask):
        crop = int(np.ceil(np.max(np.abs(shifts[mask, 0]))))+2
        if nz-2*crop < 7:
            raise ValueError('too little common z overlap after registration')
        region = (slice(crop, nz-crop), slice(p, ny-p), slice(p, nx-p))
        return crop, ((slice(None),)+region if paired else region)

    def normalize_and_score(base_mask, accepted_mask, region):
        """SMAP-like amplitude matching plus leave-one-out robust shape errors."""
        ids = np.flatnonzero(base_mask)
        scaled = shifted.copy()
        factors = np.ones(n)
        for _ in range(4):
            template = np.mean(scaled[accepted_mask], axis=0)
            ref = template[region]
            bright = ref > np.quantile(ref, .75)
            for bead_id in ids:
                sample = shifted[bead_id][region]
                valid = bright & np.isfinite(sample) & (np.abs(ref) > 1e-12)
                factor = np.median(sample[valid]/ref[valid]) if np.any(valid) else np.nan
                if np.isfinite(factor) and factor > 0:
                    factors[bead_id] = factor
                    scaled[bead_id] = shifted[bead_id]/factor
        accepted_count = int(accepted_mask.sum())
        accepted_sum = np.sum(scaled[accepted_mask], axis=0)
        template = accepted_sum / accepted_count
        residual = np.full(n, np.nan)
        correlation = np.full(n, np.nan)
        for bead_id in ids:
            if accepted_mask[bead_id] and accepted_count > 1:
                bead_reference = ((accepted_sum-scaled[bead_id]) /
                                  (accepted_count-1))
            else:
                bead_reference = template
            residual[bead_id], correlation[bead_id] = robust_shape_error(
                scaled[bead_id][region], bead_reference[region])
        return scaled, template, residual, correlation

    def reject_shapes(base_mask, region, rounds):
        accepted_mask = base_mask.copy()
        for _ in range(rounds):
            scaled, template, residual, correlation = normalize_and_score(
                base_mask, accepted_mask, region)
            # The robust error measures local mismatch; the independent
            # correlation prevents a broadly wrong but locally smooth bead from
            # receiving an artificially benign Huber score.
            score = residual/np.maximum(correlation, 1e-6)
            values = score[accepted_mask & np.isfinite(score) & (correlation > 0)]
            if not len(values):
                raise ValueError('no positively correlated beads survive alignment')
            median = np.median(values)
            mad = 1.4826*np.median(np.abs(values-median))
            # Match SMAP's robust mean + N*sample-std behavior. With very small
            # bead counts, pre-trimming by MAD is unstable and can reject one of
            # three nearly identical beads merely because its residual ranks last.
            robust = values
            if len(values) >= 6 and mad > 0:
                robust = values[np.abs(values-median) <= 4*mad]
            center = float(np.mean(robust))
            spread = float(np.std(robust, ddof=1)) if len(robust) > 1 else 0.
            threshold = center+s.rejection_mad*max(spread, 1e-6)
            updated = base_mask & np.isfinite(score) & (correlation > 0) & (score <= threshold)
            if updated.sum() < s.min_beads:
                raise ValueError('too few beads survive alignment/shape rejection')
            accepted_mask = updated
        return accepted_mask, scaled, template, residual, correlation

    apply_shifts(candidate_ids)
    z_ok, xy_ok = shift_is_acceptable(shifts)
    shift_ok = candidates & z_ok & xy_ok
    if shift_ok.sum() < s.min_beads:
        raise ValueError('too few beads remain within maximum z/xy shifts')
    crop_z, score_region = overlap_region(shift_ok)
    accepted, scaled, reference, residuals, correlations = reject_shapes(
        shift_ok, score_region, 1 if s.registration_iterations > 1 else 3)

    # Refine already aligned stacks on the central window, accumulating residual
    # shifts. Each final volume is resampled from its original exactly once.
    for iteration in range(1, s.registration_iterations):
        refine_ids = np.flatnonzero(accepted)
        deltas = np.zeros((len(refine_ids), 3))
        for row, i in enumerate(refine_ids):
            report(f'Central alignment refinement {iteration}/{s.registration_iterations-1}: '
                   f'bead {i+1}/{n}')
            deltas[row], _ = estimate_shift(reference, shifted[i], refine_limits,
                                            z_window=central_planes,
                                            lateral_window=lateral_window,
                                            return_quality=True)
        # A common residual translation is arbitrary; remove it so acceptance
        # limits stay referenced to the bead consensus across all passes.
        deltas -= np.median(deltas, axis=0)
        shifts[refine_ids] += deltas
        apply_shifts(refine_ids)
        z_ok, xy_ok = shift_is_acceptable(shifts)
        shift_ok = accepted & z_ok & xy_ok
        if shift_ok.sum() < s.min_beads:
            raise ValueError('too few beads remain within maximum z/xy shifts')
        crop_z, score_region = overlap_region(shift_ok)
        rounds = 3 if iteration == s.registration_iterations-1 else 1
        accepted, scaled, reference, residuals, correlations = reject_shapes(
            shift_ok, score_region, rounds)

    # Register pre-excluded beads for display/held-out diagnostics only.
    for i in np.flatnonzero(~candidates):
        report(f'Aligning rejected bead {i+1} for independent diagnostics')
        shifts[i], coarse_quality[i] = estimate_shift(
            reference, volumes[i], full_limits, lateral_window=lateral_window,
            return_quality=True)
        coarse_shifts[i] = shifts[i]

    z_ok, xy_ok = shift_is_acceptable(shifts)
    crop_z, region = overlap_region(accepted)
    diagnostic_mask = candidates
    scaled, reference, residuals, correlations = normalize_and_score(
        diagnostic_mask, accepted, region)
    report('Averaging PSF and calculating spline coefficients')
    raw = reference[region].copy()
    if paired:
        models, raws = positive_pair_models(raw, beads.dz_nm, s)
        cal, psf = models[0], models[0].psf
        raw = raws[0]
    else:
        models, raws = [], []
        cal, raw = _single_model(raw, beads.dz_nm, s)
        cal.em_on = getattr(beads, "em_on", None)
        psf = cal.psf
    reasons = []
    for i in range(n):
        if not manual[i]:
            reason = 'manual exclusion'
        elif not brightness_ok[i]:
            reason = beads.records[i].get('brightness_reason', 'brightness outlier')
        elif not z_ok[i] and not xy_ok[i]:
            reason = 'z and xy shift outlier'
        elif not z_ok[i]:
            reason = 'z shift outlier'
        elif not xy_ok[i]:
            reason = 'xy shift outlier'
        elif not accepted[i]:
            reason = 'shape/correlation outlier'
        else:
            reason = 'accepted'
        reasons.append(reason)
    messages = []
    if accepted.sum() < 10:
        messages.append('Fewer than 10 beads: inspect robustness on independent stacks.')
    rejected_shift = candidates & (~z_ok | ~xy_ok)
    if np.any(rejected_shift):
        messages.append(f'{rejected_shift.sum()} beads excluded by maximum shift limits.')
    return CalibrationResult(cal, beads, accepted, shifts, residuals, correlations,
                             coarse_shifts, coarse_quality, reasons, raw, crop_z, messages,
                             channel_calibrations=models, channel_raw_psfs=raws)


def _single_model(raw, dz_nm, s):
    psf = ndimage.gaussian_filter(raw, (s.smooth_z_nm/dz_nm, s.smooth_xy_px,
                                        s.smooth_xy_px), mode='reflect')
    psf = np.maximum(psf, 0)
    norm = float(np.max(psf.sum(axis=(1, 2))))
    if not np.isfinite(norm) or norm <= 0:
        raise ValueError('averaged PSF has no positive signal')
    psf /= norm
    raw /= norm
    cal = SplineCalibration(spline_coefficients(psf), dz_nm,
                            (psf.shape[0]-1)/2, x0=(s.roi_size-1)/2,
                            psf=psf,
                            parameters={'method': 'smappy_bead_spline_v4',
                                        'settings': asdict(s),
                                        'background': 'one median of lateral border pixels across all z planes per bead stack',
                                        'normalization': 'maximum plane sum = 1',
                                        'z_reference': 'aligned stack center',
                                        'z_convention': 'emitter_nm = -(index-z0)*dz',
                                        'lateral_unit': 'pixel'})
    return cal, raw


def calibrate(inputs, settings=None, excluded=None, progress=None):
    """Build one spline calibration from all selected acquisitions or bead stacks.  ``excluded`` (bead ids)
    defaults to the beads `judge_shapes` marks doubles, as the window marks them; () uses every bead."""
    beads = collect_beads(inputs, settings, progress)
    if excluded is None:
        excluded = doubles(beads.records)
    return build_calibration(beads, excluded, progress)


def doubles(records) -> list:
    """The indices of the records `judge_shapes` marked a double."""
    return [i for i, r in enumerate(records) if r.get('double')]


def estimate_pair_shift(reference, moving, limits=None, z_window=None,
                        lateral_window=None, return_quality=False):
    """Sum channel correlation numerators/energies; never correlate across channels."""
    shape = np.array(reference.shape[1:])
    widths = shape.copy()
    if z_window is not None:
        widths[0] = min(shape[0], max(7, int(round(z_window))))
    if lateral_window is not None:
        widths[1:] = np.minimum(shape[1:], max(5, int(lateral_window)))
    starts = (shape-widths)//2
    region = tuple(slice(a, a+w) for a, w in zip(starts, widths))
    ref, mov = reference[(slice(None),)+region].copy(), moving[(slice(None),)+region].copy()
    # Subtract channel means without changing either channel's amplitude scale.
    ref -= ref.mean(axis=(1, 2, 3), keepdims=True)
    mov -= mov.mean(axis=(1, 2, 3), keepdims=True)
    numerator = energy_r = energy_m = 0
    for r, m in zip(ref, mov):
        reverse = (slice(None, None, -1),)*3
        numerator = numerator+signal.fftconvolve(r, m[reverse], mode='full')
        energy_r = energy_r+signal.fftconvolve(r*r, np.ones_like(m), mode='full')
        energy_m = energy_m+signal.fftconvolve(np.ones_like(r), (m*m)[reverse], mode='full')
    corr = numerator/np.sqrt(np.maximum(energy_r*energy_m, 1e-30))
    limits = np.minimum((widths-3)//2, (widths-3)//2 if limits is None else limits).astype(int)
    ranges = [np.arange(-v, v+1) for v in limits]
    block = corr[np.ix_(*[w-1+r for w, r in zip(widths, ranges)])]
    peak = np.unravel_index(np.argmax(block), block.shape)
    initial = np.array([r[i] for r, i in zip(ranges, peak)], float)
    lo = np.maximum(starts, np.ceil(initial+2).astype(int))
    hi = np.minimum(starts+widths, np.floor(shape+initial-2).astype(int))
    if np.any(hi-lo < 3):
        return (initial, float(block[peak])) if return_quality else initial
    region = tuple(slice(a, b) for a, b in zip(lo, hi))
    r = reference[(slice(None),)+region].copy()
    r -= r.mean(axis=(1, 2, 3), keepdims=True)
    r = r.ravel()/max(np.linalg.norm(r), 1e-15)
    base = initial.astype(int)
    def correlation_at(lag):
        sample = moving[(slice(None),)+tuple(slice(a-d, b-d) for a, b, d in zip(lo, hi, base+lag))]
        sample = sample-sample.mean(axis=(1, 2, 3), keepdims=True)
        return np.dot(sample.ravel(), r)/max(np.linalg.norm(sample), 1e-15)
    delta, quality = subvoxel_peak(correlation_at)
    shift = initial+delta
    return (shift, quality) if return_quality else shift

# the planes either side of focus a paired PSF's signal is read over, for the
# normalisation: enough that one plane's noise does not set it, few enough
# that defocus -- light leaving the ROI -- does not
FOCAL_PLANES = 2


def positive_pair_models(raw, dz_nm, settings):
    """The two channels' PSFs, clipped at zero and normalised together.

    Clipped, as the single-channel calibration and SMAP's (`getstackcal`)
    are.  This used to add a constant to each channel instead, large enough
    that a Bernstein bound certified the cubic spline positive everywhere --
    and that constant was the worst noise dip anywhere in the volume, added
    to every pixel of every plane: 11% of the main half's focal signal and
    40% of a half with a fifth of the light, from 9 beads.  A fit's
    background took it, so the photons survived; the background did not --
    it read low by the photons times the constant, and at a photon per pixel
    it sat on the fitter's floor.  Clipping keeps the tails' noise above
    zero, 0.7% and 2.7% of the signal; the light is therefore counted
    before clipping, where that noise averages out, and the photons come
    back within half a per cent.  The spline can still dip a
    little below zero between knots near the clipped tails; the fitter floors
    its model for that (`lm.hpp`, MIN_MODEL), and the dip is recorded here,
    relative to the peak, as ``spline_minimum``.
    """
    s = settings
    psfs = ndimage.gaussian_filter(raw, (0, s.smooth_z_nm/dz_nm, s.smooth_xy_px,
                                        s.smooth_xy_px), mode='reflect')
    centre = (psfs.shape[1]-1)//2
    around = slice(max(centre-FOCAL_PLANES, 0), centre+FOCAL_PLANES+1)
    # the light is counted before clipping, where the tails' noise averages
    # out; the clipped part above zero is noise the fit's background mostly
    # takes, and counted as light it read the photons 1.5% high (9 beads)
    light = [float(psf[around].sum(axis=(1, 2)).mean()) for psf in psfs]
    psfs = np.maximum(psfs, 0)
    # One factor for both channels, so that the pair keeps the beads' split,
    # chosen so that their signal together is one photon at focus: fitted
    # with one shared photon number (biplane, the split taken from the
    # beads) that number is the emitter's total.  Fitted with a photon number
    # per channel (two colours), each is multiplied back by its channel's own
    # share, `photon_normalization`, stored with the PSF.  The light is read
    # over the planes around z = 0, the aligned stack centre -- the plane the
    # calibration calls focus, so a stack taken off focus shifts its z scale
    # and this window together.
    norm = float(sum(light))
    if not np.isfinite(norm) or norm <= 0 or min(light) <= 0:
        raise ValueError('invalid paired PSF normalization')
    models = [SplineCalibration(spline_coefficients(psf/norm), dz_nm,
              (psf.shape[0]-1)/2, x0=(s.roi_size-1)/2, psf=psf/norm,
              parameters={'method': 'smappy_dual_bead_v4', 'settings': asdict(s),
                          'common_normalization': norm,
                          'normalization': 'joint: both channels\' light around '
                                           'focus, before clipping, sums to 1',
                          'photon_normalization': share/norm,
                          'positivity': 'smoothed PSF clipped at zero',
                          'z_reference': 'joint aligned stack center'})
              for psf, share in zip(psfs, light)]
    for model in models:
        model.parameters['spline_minimum'] = (_spline_minimum(model.coeff)
                                              / float(model.psf.max()))
    return models, list(raw/norm)


def _spline_minimum(coeff, samples=4):
    """The lowest value the cubic spline takes, on a grid inside each cell."""
    t = np.linspace(0, 1, samples)
    powers = np.stack([t**0, t, t**2, t**3])
    c = np.asarray(coeff, float).reshape(4, 4, 4, -1)
    return float(np.einsum('ia,jb,kc,ijkn->abcn', powers, powers, powers, c,
                           optimize=True).min())
