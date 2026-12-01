"""Camera frames of the ground truth, and the bead stacks to calibrate them.

For fitting what `simulate` only pretends to have fitted: the same molecules
(`localizations.ground_truth`), drawn as spots on a camera.  The PSF is a
Gaussian integrated over each pixel -- the fitter's own model, so a fit is
expected to find it -- astigmatic behind a cylindrical lens if asked, over a
flat background; photons are Poisson, converted at ``conversion`` e-/ADU on an
``offset``, with Gaussian read noise in ADU.  Pixel k is centred on k, the
fitter's convention: at k + 1/2 every position came out half a pixel off.

With a bead calibration (``optics.calibration``) the spots are drawn with
that measured spline PSF instead (`io.calibration.evaluate_spline`, the
fitter's own model evaluation), which is the way out of fitting the model one
simulated with.  With an EM gain the camera is an EMCCD: the electrons of a
pixel are a gamma of its Poisson count, the multiplication noise that doubles
the variance, and they reach the file multiplied by the gain, as a camera's
do; the fitter divides by it again, from the gain the source reports.

Nothing is dropped, however dim.  Two spots close together in one frame are what a fitter
has to cope with, and the frames are the fitter's test, not the simulator's;
the truth table says for each spot how far its nearest neighbour in the same
frame was (``neighbour_nm``), so a test of precision can take the isolated
ones and a test of crowding all of them.  (Crowding pulls astigmatic z towards
focus: see docs/NOTES.md, "Crowding compresses z".)

Frames are drawn a block at a time and their noise is seeded per frame, so
`render` gives the same frame however the stack is cut -- which is what lets
`smappy.simulate.source` hand a fitter a stack that is never held in memory.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from ..locs import Localizations
from .localizations import spot_sigma  # no cycle: localizations imports camera lazily
from .settings import (BlinkingSettings, CameraOutputSettings, LabellingSettings,
                       OpticsSettings, SimulationSettings, StructureSettings)

# a spot closer to its neighbour than this has that neighbour's light in the
# fit's 13 px ROI (600 nm either way plus a defocused spot): the distance the
# tests call isolated
ISOLATED_NM = 1000.0


def render(truth, start: int = 0, stop: Optional[int] = None,
           dual: Optional[dict] = None, chunk: int = 200) -> np.ndarray:
    """Frames ``start`` .. ``stop`` of ``truth`` as uint16 ADU, (n, y, x).

    ``dual`` -- ``{"sigma_nm": per half}`` -- draws a split camera instead:
    each molecule in both halves, the fraction of its light its component's
    `split_ratio` says in the lower one, placed there by `dual_transformation`.
    """
    s = truth.settings
    stop = s.n_frames if stop is None else min(stop, s.n_frames)
    size = s.camera.size_px
    layout = split_layout(s) if dual else None
    fourpi = fourpi_model(s)
    height, width = layout["shape"] if dual else (size, size)
    if fourpi is not None:
        from ..fourpi import frame_size
        height, width = frame_size(fourpi[1])
    out = np.empty((max(stop - start, 0), height, width), np.uint16)
    background = frame_backgrounds(s)
    plan = background_plan(s, layout) if fourpi is None else None
    em = truth.emission
    xyz = truth.positions()
    blur = getattr(truth, "blur_nm", None)
    extent = getattr(truth, "extent_nm", None)
    if extent is not None and not extent.any():
        extent = None
    for a in range(start, stop, chunk):
        b = min(a + chunk, stop)
        lo, hi = np.searchsorted(em.frame, [a, b])
        image = np.empty((b - a, height, width))
        if plan is None:
            image[:] = background[a:b, None, None]
        else:
            _fill_background(image, plan, a, b)
        rows = np.arange(lo, hi)
        if blur is not None and hi > lo:
            # a molecule that moved within the exposure is drawn at each step of it --
            # or, where the smear is small beside its spot (out of focus), as that
            # spot widened by the smear's variance, which is all the steps would add;
            # a sized one (a vesicle) widened by its extent too
            sized = extent[lo:hi] ** 2 if extent is not None else np.zeros(hi - lo)
            smear = blur[lo:hi].astype(float)
            moved = np.nanmax(np.abs(smear), axis=(1, 2), initial=0.0) > 0.5
            spread = np.nan_to_num(np.nanvar(smear[:, :, :2], axis=1)) if moved.any() \
                else np.zeros((hi - lo, 2))
            width = spot_sigma(xyz[rows, 2], s.optics)
            steps = moved & (spread.sum(axis=1) > 0.25 * width ** 2)
            smooth = (moved & ~steps) | (~moved & (sized > 0))
            spots = _blur_spots(rows[steps], em, xyz, blur)
            if len(spots[0]):
                own = sized[spots[0] - lo]
                _draw_rows(image, s, truth, layout, dual, fourpi, a, *spots, smooth=True,
                           spread=np.column_stack([own, own]) if own.any() else None)
            if smooth.any():
                _draw_rows(image, s, truth, layout, dual, fourpi, a, rows[smooth],
                           xyz[rows[smooth]], em.photons[rows[smooth]], smooth=True,
                           spread=spread[smooth] + sized[smooth, None])
            rows = rows[~(moved | (sized > 0))]
        if len(rows):
            _draw_rows(image, s, truth, layout, dual, fourpi, a, rows, xyz[rows],
                       em.photons[rows])
        for k in range(b - a):
            rng = np.random.default_rng([s.seed, 3, a + k])
            out[a - start + k] = _camera(image[k], rng, s.camera.conversion,
                                         s.camera.offset, s.camera.read_noise,
                                         s.camera.em_gain)
    return out


def _draw_rows(image, s, truth, layout, dual, fourpi, a, rows, xyz, photons,
               smooth: bool = False, spread=None) -> None:
    """Add the spots of emission ``rows`` (at ``xyz``, with ``photons``) into
    the block of frames starting at ``a``: one camera, a split one, a spline
    or a 4Pi model.  ``smooth`` draws Gaussians with `_draw_many`, the
    vectorised drawer the many steps of a smear need; ``spread`` (n, 2) nm²
    widens each Gaussian by that variance in x and y (a smear drawn as one
    spot; a spline or 4Pi spot is drawn at its centre, unwidened)."""
    em = truth.emission
    frame = em.frame[rows] - a
    px = xyz[:, :2] / s.optics.pixelsize_nm
    gaussian = _draw_many if smooth else _draw
    if fourpi is not None:
        from ..fourpi import add_frames
        add_frames(image, fourpi[0], fourpi[1], frame, px[:, 0], px[:, 1], xyz[:, 2],
                   photons, cavity_phases(s)[em.frame[rows]])
    elif dual is None and s.optics.calibration:
        if is_dual_calibration(s.optics.calibration):
            raise ValueError(psf_problem(replace(s, output="camera")))
        _draw_spline(image, frame, px, xyz[:, 2], photons, spline_for(s.optics))
    elif dual is None:
        gaussian(image, frame, px, photons, *_widths(xyz[:, 2], s.optics, spread))
    else:
        ratio = truth.fluorophores.ratio[em.owner[rows]]
        main = px + layout["origin"]
        secondary = layout["to_secondary"](main)
        for half, (at, share) in enumerate(((main, 1 - ratio), (secondary, ratio))):
            if layout["splines"] is not None:
                _draw_spline(image, frame, at, xyz[:, 2], photons * share,
                             layout["splines"][half])
                continue
            optics = replace(s.optics, sigma_nm=dual["sigma_nm"][half])
            gaussian(image, frame, at, photons * share, *_widths(xyz[:, 2], optics, spread))


def _blur_spots(rows, em, xyz, blur):
    """The steps of each smeared row as spots of their own: the emission row
    each comes from, where it was, and its share of the row's photons."""
    if not len(rows):
        return rows, np.zeros((0, 3)), np.zeros(0)
    steps = blur[rows].astype(float)                      # (n, K, 3)
    bound = np.isfinite(steps[:, :, 0])
    n_bound = np.maximum(bound.sum(axis=1), 1)
    row_of, step = np.nonzero(bound)
    at = xyz[rows[row_of]].copy()
    at[:, :steps.shape[2]] += steps[row_of, step]
    return rows[row_of], at, em.photons[rows[row_of]] / n_bound[row_of]


def background_plan(s, layout=None) -> Optional[dict]:
    """How every frame's background is drawn, or None for the one flat level
    of each frame (`frame_backgrounds`) -- a scene that sets none of what
    follows, as every scene before molecules did.

    Per colour (`AcquisitionSettings`): its level in each frame (the scene's
    *background* for colour 1, *background, colour 2* for colour 2), the part
    above *outside* fading with the frames its laser has lit so far
    (*background fades over*); a map, 0 to 1, of where its laser lights the
    cell -- the cell's outline (`cell.Footprint`), the lit disc and the
    varying background multiplied (`lit_maps`); and on a split camera the half
    it is in.  A pixel of a colour's half is ``outside + (level - outside) x
    map`` while its laser is on and *off* while another's is; one camera shows
    the colour whose laser is on (colour 1's with all on).
    """
    from .cell import footprint_of
    a = getattr(s, "acquisition", None)
    if a is None:
        return None
    maps = lit_maps(s, layout)
    fp = footprint_of(s)
    plain = (maps is None and a.excitation != "alternating" and a.background_2 is None
             and not (a.outside_1 or a.outside_2 or a.off_1 or a.off_2)
             and not a.background_fading_frames and (fp is None or fp.everywhere))
    if plain:
        return None
    from .kinetics import draw
    from .molecules import excited_before
    lasers = a.lasers(s.n_frames)
    first = frame_backgrounds(s)
    level = s.background if a.background_2 is None else a.background_2
    spread = s.background_std * level / s.background if s.background > 0 else s.background_std
    second = draw(level, spread, s.n_frames, np.random.default_rng([s.seed, 2, 2]))
    frames = np.arange(s.n_frames)
    fade = np.ones((s.n_frames, 2))
    if a.background_fading_frames > 0:
        for c in (0, 1):
            seen = excited_before(lasers, s.n_frames, np.full(s.n_frames, c + 1), frames)
            fade[:, c] = np.exp(-seen / a.background_fading_frames)
    shape = tuple(layout["shape"]) if layout is not None else (s.camera.size_px, s.camera.size_px)
    if maps is None:
        maps = [np.ones(shape), np.ones(shape)]
    split = layout is not None and layout["splines"] is None
    if split:
        size = s.camera.size_px
        main = np.zeros(shape, bool)
        if shape[1] > shape[0]:
            main[:, :size] = True                           # side by side, the main left
        else:
            main[:size] = True                              # one above the other, the main upper
        halves = [main, ~main]
    else:
        halves = [np.ones(shape, bool)] * 2
    return {"levels": np.column_stack([first, second]), "fade": fade, "lasers": lasers,
            "outside": (a.outside_1, a.outside_2), "off": (a.off_1, a.off_2),
            "maps": maps, "halves": halves, "split": split}


def _fill_background(image, plan, a, b) -> None:
    """A block of frames' backgrounds, as `background_plan` says."""
    lasers = plan["lasers"]
    for c in (0, 1):
        half = plan["halves"][c]
        if lasers is None:
            # all lasers on: a split camera shows each half's own; one camera colour 1's
            on = np.ones(b - a, bool) if (plan["split"] or c == 0) else np.zeros(b - a, bool)
        else:
            on = lasers[a:b] == c + 1
        if not plan["split"] and not on.any():
            continue
        outside = plan["outside"][c]
        level = outside + (plan["levels"][a:b, c] - outside) * plan["fade"][a:b, c]
        lit = outside + (level[:, None] - outside) * plan["maps"][c][half][None]
        if plan["split"]:
            image[:, half] = np.where(on[:, None], lit, plan["off"][c])
        else:
            image[on] = lit[on].reshape((int(on.sum()),) + image.shape[1:])


def lit_maps(s, layout=None) -> Optional[list]:
    """Per colour, where its laser lights the cell, 0 to 1, over the whole
    frame: the cell's outline (a pixel's share inside it), the colour's lit
    disc and the varying background (`background_map`'s field) multiplied --
    drawn on the sample's grid and, on a split camera, read in the second half
    through the map between them.  None when all three are flat, and on a split
    camera with a calibration of its own."""
    from .cell import disc, disc_radius, footprint_of
    a = getattr(s, "acquisition", None)
    fp = footprint_of(s)
    variation = _variation(s)
    discs = [disc_radius(a, c) for c in (1, 2)]
    if variation is None and (fp is None or fp.everywhere) and not any(discs):
        return None
    if layout is not None and layout["splines"] is not None:
        return None
    size = s.camera.size_px
    pixel = s.optics.pixelsize_nm
    yy, xx = (np.mgrid[0:size, 0:size] * pixel).astype(float)
    field = s.field_um * 1000.0
    base = np.ones((size, size)) if variation is None else variation
    if fp is not None and not fp.everywhere:
        base = base * fp.cover(xx, yy, pixel)
    edge = getattr(a, "disc_edge_um", 0.0)
    return [_on_frame(base * disc(xx, yy, discs[c], edge, field), s, layout) for c in (0, 1)]


def _variation(s) -> Optional[np.ndarray]:
    """The varying background on the sample's grid, mean 1 (`background_map`),
    or None while it is flat."""
    from scipy.ndimage import gaussian_filter
    acquisition = getattr(s, "acquisition", None)
    v = getattr(acquisition, "background_variation", 0.0)
    if acquisition is None or v <= 0:
        return None
    size = s.camera.size_px
    rng = np.random.default_rng([s.seed, 9])
    field = gaussian_filter(rng.normal(size=(size, size)),
                            acquisition.background_scale_um * 1000.0 / s.optics.pixelsize_nm,
                            mode="wrap")
    field = (field - field.mean()) / max(field.std(), 1e-12)
    return np.exp(v * field - v ** 2 / 2)


def _on_frame(sample, s, layout) -> np.ndarray:
    """A map on the sample's grid (the main half's pixels) laid on the whole
    frame: itself on one camera; on a split camera beside (or above) itself
    read through the map between the halves."""
    from scipy.ndimage import map_coordinates
    if layout is None:
        return sample
    size = s.camera.size_px
    across = layout["shape"][1] > layout["shape"][0]
    v_px, u_px = np.mgrid[0:size, 0:size].astype(float)
    chip = np.column_stack([u_px.ravel() + (size if across else 0),
                            v_px.ravel() + (0 if across else size), np.ones(size * size)])
    main = chip @ np.asarray(layout["transformation"], float).T      # second half -> main
    main = main[:, :2] / main[:, 2:3]
    second = map_coordinates(sample, [main[:, 1], main[:, 0]], order=1,
                             mode="nearest").reshape(size, size)
    return np.hstack([sample, second]) if across else np.vstack([sample, second])


def background_map(s, layout=None) -> Optional[np.ndarray]:
    """How the background varies over the frame, (height, width), mean 1 --
    or None while it is flat (*background varies by* 0): a smooth random
    field, white noise blurred over *over* and made log-normal,
    ``exp(v f - v^2 / 2)`` with ``f`` of unit spread, so it is positive and
    its mean is 1 whatever ``v``.  Drawn on the sample's grid (one camera, or
    the main half) and, on a split camera, read in the second half through
    the map between them, so both colours see the same cell, mirrored where
    the second half is.  Flat on a split camera with a calibration of its own."""
    sample = _variation(s)
    if sample is None or (layout is not None and layout["splines"] is not None):
        return None
    return _on_frame(sample, s, layout)


def illumination_discs(s) -> list:
    """Per colour, its lit disc on the chip: (centre (x, y) px, radius px) --
    colour 1's in the main half, colour 2's where the map puts it in the
    second (on one camera, both in the frame); a colour lit everywhere gets
    the half's inscribed circle.  What an analysis keeps to, as it keeps to a
    real movie's illuminated circle."""
    from .cell import disc_radius
    a = getattr(s, "acquisition", None)
    pixel = s.optics.pixelsize_nm
    centre = np.full(2, s.field_um * 1000.0 / 2 / pixel)
    out = []
    for c in (1, 2):
        r = disc_radius(a, c) * 1000.0 / pixel or s.camera.size_px / 2
        at = centre
        if c == 2 and s.camera.split:
            at = split_layout(s)["to_secondary"](centre[None])[0]
        out.append((at, r))
    return out


def frame_backgrounds(s: SimulationSettings) -> np.ndarray:
    """The background of every frame, photons per pixel: flat over a frame."""
    from .kinetics import draw
    return draw(s.background, s.background_std, s.n_frames,
                np.random.default_rng([s.seed, 2]))


def _widths(z_nm, optics: OpticsSettings, spread=None):
    """The spot's widths in pixels times sqrt(2), erf's scale: the focus's,
    astigmatic, or widening out of focus (*out of focus*); ``spread`` (n, 2)
    nm² is added to the variances, a smear's."""
    if optics.astigmatism:
        sx, sy = astigmatic_sigmas(z_nm, optics.sigma_nm, optics.focal_offset_nm,
                                   optics.depth_nm)
    elif getattr(optics, "defocus", False):
        sx = sy = defocused_sigma(z_nm, optics.sigma_nm, optics.depth_nm)
    else:
        sx = sy = np.full(len(z_nm), optics.sigma_nm)
    if spread is not None:
        sx, sy = np.sqrt(sx ** 2 + spread[:, 0]), np.sqrt(sy ** 2 + spread[:, 1])
    k = np.sqrt(2.0) / optics.pixelsize_nm
    return sx * k, sy * k


def defocused_sigma(z_nm, sigma_nm: float, depth_nm: float) -> np.ndarray:
    """The width of a spot ``z_nm`` from the focal plane: a Gaussian beam's,
    ``sigma_0 sqrt(1 + (z / d)^2)`` -- the astigmatic model's with both foci
    at the focal plane (`astigmatic_sigmas`)."""
    z = np.asarray(z_nm, dtype=np.float64)
    return sigma_nm * np.sqrt(1 + (z / depth_nm) ** 2)


def camera_truth(truth, dual: Optional[dict] = None) -> Localizations:
    """Every spot drawn, at its true position (drift included), with the
    photons it emitted in that frame and its nearest neighbour's distance."""
    from .localizations import _metadata, molecule_columns
    s = truth.settings
    em = truth.emission
    xyz = truth.positions()
    fl = truth.fluorophores
    columns = {
        "frame": em.frame.astype(np.int64),
        "x_nm": xyz[:, 0].astype(np.float32), "y_nm": xyz[:, 1].astype(np.float32),
        "z_nm": xyz[:, 2].astype(np.float32),
        "photons": em.photons.astype(np.float32),
        "background": frame_backgrounds(s)[em.frame].astype(np.float32),
        "neighbour_nm": neighbour_distance(xyz[:, 0], xyz[:, 1], em.frame).astype(np.float32),
        "channel": fl.channel[em.owner].astype(np.int32),
        "emitter": em.owner.astype(np.int32),
        "component": fl.component[em.owner].astype(np.int32),
        "copy": fl.copy[em.owner].astype(np.int32),
    }
    if truth.state is not None:
        # the tracks' truth, as `localizations` writes it
        columns["track_id_true"] = (truth.track_id if truth.track_id is not None else
                                    np.where(truth.state >= 0, em.owner + 1, -1)).astype(np.int64)
        columns["state_true"] = truth.state.astype(np.int32)
    columns.update(molecule_columns(truth, em.owner))
    metadata = _metadata(truth, "smappy camera frames")
    metadata.update({"pixelsize_nm": s.optics.pixelsize_nm,
                     "conversion": s.camera.conversion, "offset": s.camera.offset,
                     "em_gain": s.camera.em_gain,
                     "psf": s.optics.calibration or "gaussian",
                     "psf_sample_depth": sample_record(s.optics),
                     "read_noise": s.camera.read_noise, "sigma_nm": s.optics.sigma_nm,
                     "astigmatism": ([s.optics.focal_offset_nm, s.optics.depth_nm]
                                     if s.optics.astigmatism else None)})
    if fourpi_model(s) is not None:
        cal = fourpi_model(s)[0]
        metadata["fourpi"] = {"model": s.optics.calibration or "closed form",
                              "period_nm": cal.period_nm, "phase_per_nm": cal.phase_per_nm,
                              "cavity_drift_rad_s": s.camera.cavity_drift_rad_s}
        # the phase each spot was drawn at, the fit's phase_rad wrapped as it is
        phase = cal.phase_per_nm * xyz[:, 2] + cavity_phases(s)[em.frame]
        columns["phase_rad"] = np.angle(np.exp(1j * phase)).astype(np.float32)
    if dual:
        columns["ratio"] = fl.ratio[em.owner].astype(np.float32)
        layout = split_layout(s)
        # where the fit puts them: on the chip, where the main channel's spot was drawn -- its
        # own position plus the main half's corner (`render`), as every fitter reports positions
        geometry = layout["geometry"]
        for axis, name in enumerate(("x_nm", "y_nm")):
            columns[name] = (columns[name] + layout["origin"][axis] * s.optics.pixelsize_nm
                             ).astype(np.float32)
        metadata.update({"sigma_nm": list(dual["sigma_nm"]),
                         "ratios": sorted({float(r) for r in fl.ratio}),
                         "transformation": layout["transformation"].tolist(),
                         "layout": geometry["layout"],
                         "main_channel": geometry["main_channel"],
                         "channels": geometry["channels"]})
    return Localizations(columns, metadata)


def neighbour_distance(x, y, frame) -> np.ndarray:
    """How far the nearest other spot on in the same frame is (inf if none);
    ``frame`` sorted."""
    from scipy.spatial import cKDTree
    out = np.full(len(frame), np.inf)
    edges = np.flatnonzero(np.diff(frame) != 0) + 1
    for block in np.split(np.arange(len(frame)), edges):
        if block.size < 2:
            continue
        d, _ = cKDTree(np.column_stack([x[block], y[block]])).query(
            np.column_stack([x[block], y[block]]), k=2)
        out[block] = d[:, 1]
    return out


def _settings(n_frames, seed, pixelsize_nm, size_px, photons, background, sigma_nm,
              conversion, offset, read_noise, astigmatism, structure, labelling,
              blinking) -> SimulationSettings:
    structure = str(structure)
    shape = (StructureSettings(file=structure) if structure.endswith((".yaml", ".yml"))
             else StructureSettings(preset=structure))
    optics = OpticsSettings(pixelsize_nm=pixelsize_nm, sigma_nm=sigma_nm,
                            astigmatism=astigmatism is not None)
    if astigmatism is not None:
        optics = replace(optics, focal_offset_nm=astigmatism[0], depth_nm=astigmatism[1])
    return SimulationSettings(
        output="camera", n_frames=n_frames, seed=seed, background=background,
        structure=shape, labelling=labelling or LabellingSettings(),
        blinking=replace(blinking or BlinkingSettings(), photons=photons),
        optics=optics,
        camera=CameraOutputSettings(size_px=size_px, conversion=conversion,
                                    offset=offset, read_noise=read_noise))


def camera_frames(n_frames: int = 2000, seed: int = 0, pixelsize_nm: float = 100.0,
                  size_px: int = 100, photons: float = 5000.0,
                  background: float = 20.0, sigma_nm: float = 130.0,
                  conversion: float = 0.5, offset: float = 100.0,
                  read_noise: float = 1.5,
                  astigmatism: Optional[Tuple[float, float]] = None,
                  structure: str = "demo",
                  labelling: Optional[LabellingSettings] = None,
                  blinking: Optional[BlinkingSettings] = None,
                  settings: Optional[SimulationSettings] = None):
    """Raw camera frames of a blinking structure: ``(frames, truth)``.

    ``frames`` is uint16 ADU, (n, y, x); ``truth`` is a `Localizations` of
    every spot drawn (`camera_truth`).  ``photons`` is the mean of a whole
    blink.  ``astigmatism`` -- ``(focal offset, depth)`` in nm, see
    `astigmatic_sigmas` -- makes the widths follow z, and a spline fit with a
    calibration of the same PSF (`bead_stacks`) finds it.  The density a
    fitter sees is the structure's fluorophores times their blinks and
    on-time over the frames -- about eight spots per frame for the demo over
    2000 frames; a short stack wants a lower labelling efficiency.  Everything
    else is `SimulationSettings`, which ``settings`` gives whole.
    """
    from .localizations import ground_truth
    if settings is None:
        settings = _settings(n_frames, seed, pixelsize_nm, size_px, photons, background,
                             sigma_nm, conversion, offset, read_noise, astigmatism,
                             structure, labelling, blinking)
    truth = ground_truth(settings)
    return render(truth), camera_truth(truth)


# ------------------------------------------------------------------ sCMOS
#: the base offset `scmos_frames` draws before each pixel's own is put on
_SCMOS_BASE = 100.0


def scmos_maps(shape=(100, 100), seed: int = 0, conversion: float = 0.5,
               median_noise_e: float = 1.0, hot_fraction: float = 0.01,
               offset: float = 100.0, offset_spread: float = 2.0):
    """An sCMOS's offset and read noise per pixel, in ADU: ``(offset, noise)``.

    The read noise is log-normal about ``median_noise_e`` (a quarter in log, as
    a modern sCMOS's 0.7 to 1.4 e-), and ``hot_fraction`` of the pixels are
    random-telegraph or hot ones at 5 to 30 e-, spread evenly in log; the
    offsets scatter by ``offset_spread`` ADU.  For `scmos_frames` and
    `dark_frames`, and the truth a calibration (`smappy.scmos`) should find.
    """
    rng = np.random.default_rng([seed, 11])
    noise_e = median_noise_e * np.exp(rng.normal(0.0, 0.25, shape))
    hot = rng.random(shape) < hot_fraction
    noise_e[hot] = np.exp(rng.uniform(np.log(5.0), np.log(30.0), int(hot.sum())))
    offsets = offset + rng.normal(0.0, offset_spread, shape)
    return offsets.astype(np.float32), (noise_e / conversion).astype(np.float32)


def dark_frames(offset_adu, noise_adu, n_frames: int = 1000, seed: int = 0) -> np.ndarray:
    """A dark movie of the camera ``scmos_maps`` describes: uint16 ADU."""
    rng = np.random.default_rng([seed, 12])
    out = np.empty((n_frames,) + np.shape(offset_adu), np.uint16)
    for k in range(n_frames):
        adu = offset_adu + rng.normal(0.0, 1.0, np.shape(offset_adu)) * noise_adu
        out[k] = np.clip(np.round(adu), 0, 65535)
    return out


def scmos_frames(offset_adu, noise_adu, seed: int = 0, **options):
    """`camera_frames` on a camera with each pixel's own offset and read noise
    (`scmos_maps`): ``(frames, truth)``.  The frames are drawn without read
    noise and each pixel's noise and offset put on after, which rounds twice
    -- a hundredth of an electron."""
    shape = np.shape(offset_adu)
    if shape[0] != shape[1]:
        raise ValueError("the simulated camera is square")
    frames, truth = camera_frames(seed=seed, size_px=shape[0], offset=_SCMOS_BASE,
                                  read_noise=0.0, **options)
    rng = np.random.default_rng([seed, 13])
    out = np.empty_like(frames)
    for k in range(len(frames)):
        adu = (frames[k] + (offset_adu - _SCMOS_BASE)
               + rng.normal(0.0, 1.0, shape) * noise_adu)
        out[k] = np.clip(np.round(adu), 0, 65535)
    return out, truth


_SPLINES: dict = {}


def spline_calibration(path):
    """A bead calibration, loaded once per path."""
    key = str(path)
    if key not in _SPLINES:
        from ..io.calibration import load_spline_calibration
        _SPLINES[key] = load_spline_calibration(path)
    return _SPLINES[key]


def spline_for(optics):
    """The spline the frames are drawn with: the calibration, or, for a pupil (Zernike) one with a focus typed
    in the sample (``optics.sample``), drawn there (`calibrate.depth.for_sample`), z the height above the
    coverslip.  *auto* and *in situ* find a focus in a movie, which a simulation does not have."""
    cal = spline_calibration(optics.calibration)
    sample = getattr(optics, "sample", None)
    if sample is None or sample.focus == "calibrated":
        return cal
    from ..calibrate.depth import for_sample, has_model
    if not has_model(cal):
        return cal
    if sample.focus != "typed":
        raise ValueError("a simulation has no movie to find the focus in: type it (in the sample, focus typed)")
    return for_sample(cal, sample)[0]


def sample_record(optics):
    """Where in the sample the frames' PSF was drawn (``parameters["sample_depth"]``), or None: the beads'."""
    sample = getattr(optics, "sample", None)
    if not optics.calibration or sample is None or sample.focus != "typed":
        return None
    try:
        return (spline_for(optics).parameters or {}).get("sample_depth")
    except Exception:
        return None


def _draw_spline(image, frame, xy_px, z_nm, photons, cal) -> None:
    """Add the spline PSF of each spot into ``image`` (n, y, x), in place.

    Each spot is evaluated in a ROI of the spline's own size around its pixel
    (`evaluate_spline`, whose x and y are ROI coordinates with pixel k
    centred on k)."""
    from ..io.calibration import evaluate_spline
    if len(frame) == 0:
        return
    height, width = image.shape[1:]
    _, _, ny, nx = cal.coeff.shape
    size = max(min(nx, ny) - 3, 5)
    half = size // 2
    z_index = cal.z_nm_to_index(np.asarray(z_nm, float))
    for k in range(len(frame)):
        cx, cy = xy_px[k]
        ox, oy = int(np.rint(cx)) - half, int(np.rint(cy)) - half
        spot = evaluate_spline(cal, cx - ox, cy - oy, float(z_index[k]), size)
        x0, y0 = max(ox, 0), max(oy, 0)
        x1, y1 = min(ox + size, width), min(oy + size, height)
        if x1 <= x0 or y1 <= y0:
            continue
        image[frame[k], y0:y1, x0:x1] += photons[k] * np.clip(
            spot[y0 - oy:y1 - oy, x0 - ox:x1 - ox], 0, None)


def _draw(image, frame, xy_px, photons, sx, sy) -> None:
    """Add a pixel-integrated Gaussian per spot into ``image`` (n, y, x), in
    place; ``sx``, ``sy`` are the widths in pixels times sqrt(2), erf's scale."""
    from scipy.special import erf
    if len(frame) == 0:
        return
    height, width = image.shape[1:]
    half = int(np.ceil(4 * max(sx.max(), sy.max()) / np.sqrt(2.0)))
    offsets = np.arange(-half, half + 1)
    for k in range(len(frame)):
        cx, cy = xy_px[k]
        ix, iy = int(np.rint(cx)) + offsets, int(np.rint(cy)) + offsets
        keep_x = (ix >= 0) & (ix < width)
        keep_y = (iy >= 0) & (iy < height)
        if not keep_x.any() or not keep_y.any():
            continue
        ix, iy = ix[keep_x], iy[keep_y]
        px = 0.5 * (erf((ix + 0.5 - cx) / sx[k]) - erf((ix - 0.5 - cx) / sx[k]))
        py = 0.5 * (erf((iy + 0.5 - cy) / sy[k]) - erf((iy - 0.5 - cy) / sy[k]))
        image[frame[k], iy[0]:iy[-1] + 1, ix[0]:ix[-1] + 1] += photons[k] * np.outer(py, px)


def _draw_many(image, frame, xy_px, photons, sx, sy, block: int = 20000) -> None:
    """`_draw` for many spots at once, the same pixel-integrated Gaussians
    added with one `np.bincount` per block of spots: the steps of the
    motion blur are ten spots per molecule and frame, and a haze of them
    over a movie is millions, which `_draw`'s loop takes minutes for."""
    from scipy.special import erf
    if len(frame) == 0:
        return
    _, height, width = image.shape
    flat = image.reshape(-1)
    # by width, so each block's window is as large as its own widest spot needs:
    # an out-of-focus haze mixes spots ten times as wide as the focus's
    by_width = np.argsort(np.maximum(sx, sy), kind="stable")
    for a in range(0, len(frame), block):
        sl = by_width[a:a + block]
        half = int(np.ceil(4 * max(sx[sl].max(), sy[sl].max()) / np.sqrt(2.0)))
        offsets = np.arange(-half, half + 1)
        cx, cy = xy_px[sl, 0], xy_px[sl, 1]
        ix = np.rint(cx).astype(np.int64)[:, None] + offsets
        iy = np.rint(cy).astype(np.int64)[:, None] + offsets
        wx, wy = sx[sl][:, None], sy[sl][:, None]
        px = 0.5 * (erf((ix + 0.5 - cx[:, None]) / wx) - erf((ix - 0.5 - cx[:, None]) / wx))
        py = 0.5 * (erf((iy + 0.5 - cy[:, None]) / wy) - erf((iy - 0.5 - cy[:, None]) / wy))
        px[(ix < 0) | (ix >= width)] = 0.0
        py[(iy < 0) | (iy >= height)] = 0.0
        values = photons[sl][:, None, None] * py[:, :, None] * px[:, None, :]
        index = (frame[sl][:, None, None] * height + np.clip(iy, 0, height - 1)[:, :, None]) * width \
            + np.clip(ix, 0, width - 1)[:, None, :]
        flat += np.bincount(index.reshape(-1), weights=values.reshape(-1), minlength=flat.size)


def _camera(image, rng, conversion: float, offset: float, read_noise: float,
            em_gain: float = 0.0):
    """Photons to ADU: Poisson, the EM multiplication if any, the gain and
    offset, Gaussian read noise."""
    electrons = rng.poisson(image)
    if em_gain > 0:
        # the sum of n exponential multiplications is a gamma of shape n:
        # mean n * gain, variance twice the Poisson one's -- the excess factor
        electrons = rng.gamma(electrons, em_gain)
    adu = electrons / conversion + offset + rng.normal(0, read_noise, image.shape)
    return np.clip(np.round(adu), 0, 65535).astype(np.uint16)


# Where the second half of a split camera sees what the first sees: a little
# shifted, turned and magnified, as a dichroic and two light paths leave it.
# Small, but pixels off at the corners -- the reason a transformation is fitted
# rather than a shift assumed.
DUAL_SHIFT_PX, DUAL_ANGLE_DEG, DUAL_SCALE = (1.6, -0.9), 0.4, 1.004


_DUALS: dict = {}


def dual_calibration(path):
    """A dual-colour calibration (`calibrate.dual`), loaded once per path."""
    key = str(Path(path).resolve())
    if key not in _DUALS:
        from ..calibrate.dual import load_dual_color_calibration
        _DUALS[key] = load_dual_color_calibration(path)
    return _DUALS[key]


def is_dual_calibration(path) -> bool:
    """Whether ``path`` is a dual-colour calibration (two PSFs and the map
    between the halves), not a one-camera bead calibration."""
    try:
        import h5py
        if not h5py.is_hdf5(path):
            return False
        with h5py.File(path, "r") as f:
            return f.attrs.get("format") == "smappy-dual-color-calibration"
    except OSError:
        return False


def psf_problem(s: SimulationSettings) -> str:
    """What is wrong with the PSF calibration for this camera, or "": a
    split camera draws a dual-colour calibration's two PSFs, one camera a
    bead calibration's one, a 4Pi camera a 4Pi model or none."""
    path = s.optics.calibration
    fourpi = getattr(s.camera, "fourpi", False)
    if s.output != "camera":
        return ""
    if fourpi and s.camera.split:
        return "4Pi and split camera are two different cameras: tick one"
    if not path:
        return ""
    if not Path(path).is_file():
        return f"no PSF calibration at {path}"
    from ..fourpi import is_fourpi_calibration
    if is_fourpi_calibration(path) != fourpi:
        return (f"{Path(path).name} is a 4Pi model: tick 4Pi" if not fourpi else
                f"{Path(path).name} is not a 4Pi model: a 4Pi camera needs one (PSF "
                f"calibration in the 4Pi mode), or none for a closed-form one")
    if fourpi:
        return ""
    dual = is_dual_calibration(path)
    if s.camera.split and not dual:
        return (f"{Path(path).name} is a one-camera calibration: a split camera needs a "
                f"dual-colour one (PSF calibration in Dual colour mode), or none for "
                f"Gaussian halves")
    if dual and not s.camera.split:
        return (f"{Path(path).name} is a dual-colour calibration: tick split camera, or "
                f"choose a one-camera calibration")
    return ""


_FOURPI: dict = {}


def fourpi_model(s) -> Optional[tuple]:
    """``(model, layout)`` a 4Pi camera draws with, or None for any other
    camera: the PSF calibration's 4Pi model and the layout its maps belong
    to, or `closed_form_fourpi` on four channels of the frame's size side by
    side.  Built once per model and settings."""
    camera = getattr(s, "camera", None)
    if not getattr(camera, "fourpi", False):
        return None
    from ..channels import ChannelLayout, side_by_side
    from ..fourpi import load_fourpi_calibration
    path = s.optics.calibration
    o = s.optics
    key = (str(Path(path).resolve()) if path else None, camera.size_px, o.pixelsize_nm,
           o.sigma_nm, o.astigmatism, o.focal_offset_nm, o.depth_nm)
    if key not in _FOURPI:
        cal = load_fourpi_calibration(path) if path else closed_form_fourpi(s)
        layout = (ChannelLayout.from_dict(cal.layout) if cal.layout else
                  side_by_side(cal.n_channels, camera.size_px, camera.size_px, name="simulation"))
        maps = cal.maps()
        _FOURPI[key] = (cal, layout.with_maps(maps) if maps is not None else layout)
    return _FOURPI[key]


def closed_form_fourpi(s):
    """The 4Pi model of a simulation without a 4Pi calibration
    (`fourpi.model_calibration`): an elliptical Gaussian envelope of the
    optics' width, astigmatic as the optics say, a 260 nm fringe.  Without
    astigmatism the envelope cannot tell z from -z, and neither can a fit."""
    from dataclasses import replace as replaced
    from ..fourpi import model_calibration
    o = s.optics
    # 21 px and 40 nm slices: its spline is 64 numbers a voxel, 50 MB
    # this size, five times that at the tests' 27 px and 20 nm
    cal = model_calibration(size=21, dz=40.0, z_range_nm=800.0, sigma_px=o.sigma_nm / o.pixelsize_nm,
                            astigmatism_nm=2 * o.focal_offset_nm if o.astigmatism else 0.0,
                            depth_nm=o.depth_nm)
    return replaced(cal, pixelsize_nm=(o.pixelsize_nm, o.pixelsize_nm))


def cavity_phases(s) -> np.ndarray:
    """The cavity's phase in every frame, drifting at the set rate."""
    seconds = np.arange(s.n_frames) * s.frame_time_ms / 1000.0
    return s.camera.cavity_drift_rad_s * seconds


def split_layout(s: SimulationSettings) -> dict:
    """How a split camera is laid out and drawn: the frame's ``shape``, the
    main half's corner on it (``origin``, x and y in pixels), the map from a
    main-half position to the secondary half (``to_secondary``, chip
    pixels), its 3x3 the other way (``transformation``, secondary to main,
    as `calibrate.dual` keeps it), the ``geometry`` -- and ``splines``, the
    two PSFs, or None for Gaussians.

    With a dual-colour calibration all of it is the calibration's: its
    halves, its registration, mirror included, and its two splines, so the
    frames are what Spline 3D 2C fitted with that calibration expects --
    each half's spot where and as its model puts it (`multichannel.build_link`).
    Without one, the built-in splitter (`dual_transformation`), upper half
    main, Gaussians of each half's width.
    """
    path = s.optics.calibration
    if path:
        problem = psf_problem(replace(s, output="camera"))
        if problem:
            raise ValueError(problem)
        from ..calibrate.dual import geometry_layout
        cal = dual_calibration(path)
        geometry = dict(cal.geometry)
        # the main channel's corner, in the bead image the calibration was made on
        chip = geometry_layout(geometry)
        corner = np.zeros(2)
        if geometry.get("coordinate_system") == "camera-chip":
            corner = np.array(next((src["roi"][:2] for src in geometry.get("sources") or []
                                    if src.get("roi")), (0, 0)), float)
        origin = np.asarray(chip.regions[0][:2], float) - corner
        return {"shape": tuple(int(v) for v in geometry["image_shape"]),
                "origin": origin, "to_secondary": cal.to_secondary,
                "transformation": np.asarray(cal.transformation, float),
                "geometry": geometry, "splines": (cal.main, cal.secondary)}
    size = s.camera.size_px
    arrangement = getattr(s.camera, "split_arrangement", "up-down")
    h = dual_transformation(size, arrangement)
    forward = np.linalg.inv(h)
    across = arrangement.startswith("right-left")
    return {"shape": (size, 2 * size) if across else (2 * size, size), "origin": np.zeros(2),
            "to_secondary": lambda xy: (np.c_[xy, np.ones(len(xy))] @ forward.T)[:, :2],
            "transformation": h,
            "geometry": dual_geometry(size, arrangement),
            "splines": None}


def dual_geometry(size_px: int = 100, arrangement: str = "up-down") -> dict:
    """The built-in splitter's two channels: a chip of ``size_px`` x ``2 size_px``, the upper half
    main, neither mirrored -- the geometry of `dual_transformation` -- or, ``right-left
    mirrored``, ``2 size_px`` wide, the left half main and the right its mirror image in x,
    as M5's splitter lays them (its database entry: right-left, the reflected arm mirrored)."""
    from ..calibrate.dual import split_geometry
    if arrangement.startswith("right-left"):
        return split_geometry("right-left mirrored", "left", (size_px, 2 * size_px))
    return split_geometry("up-down", "upper", (2 * size_px, size_px))


def dual_transformation(size_px: int = 100, arrangement: str = "up-down") -> np.ndarray:
    """The 3x3 map from the secondary (lower) half to the main (upper) half,
    in chip pixels -- the direction `calibrate.dual` and `ChannelTransform`
    use.  Its inverse is where a molecule in the main half appears below.
    ``right-left mirrored``: the secondary half is the right one, and a
    molecule at x in the left half appears at ``2 size - 1 - x`` there, give
    or take the same small shift, turn and scale."""
    centre = np.array([(size_px - 1) / 2, (size_px - 1) / 2])
    a = np.deg2rad(DUAL_ANGLE_DEG)
    rotation = DUAL_SCALE * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    forward = np.eye(3)                              # main -> secondary
    across = arrangement.startswith("right-left")
    if across:
        mirror = np.diag([-1.0, 1.0])                # about the half's centre
        rotation = rotation @ mirror
    forward[:2, :2] = rotation
    forward[:2, 2] = (centre - rotation @ centre + np.array(DUAL_SHIFT_PX)
                      + ([size_px, 0] if across else [0, size_px]))
    return np.linalg.inv(forward)


def dual_camera_frames(n_frames: int = 2000, seed: int = 0, pixelsize_nm: float = 100.0,
                       size_px: int = 100, photons: float = 7500.0,
                       background: float = 20.0, sigma_nm=(130.0, 145.0),
                       ratios=(0.25, 0.75), conversion: float = 0.5,
                       offset: float = 100.0, read_noise: float = 1.5,
                       astigmatism: Optional[Tuple[float, float]] = None,
                       structure="demo",
                       labelling: Optional[LabellingSettings] = None,
                       blinking: Optional[BlinkingSettings] = None):
    """Frames of a split camera imaging two dyes: ``(frames, truth)``.

    The two-colour counterpart of `camera_frames`: two components, the
    demo's ring and its lines with the scattered points (`ring`, `cross`;
    `scene.two_colour_scene`), each its own dye.  A dichroic sends each
    molecule's light to both halves of the chip -- the upper half the main
    channel, the lower the secondary, placed by `dual_transformation` -- in a
    proportion that is the dye's: ``ratios`` is the fraction in the secondary
    half, one per component.  So every molecule is a pair of spots, and which
    dye it is shows only in how its photons split, which is what the
    two-colour fit and the colour assignment measure.  The halves see
    different wavelengths, so ``sigma_nm`` is a width per half.  ``frames``
    is uint16 ADU, (n, 2 * size_px, size_px); ``truth`` has the main-half
    positions, ``channel`` and ``ratio``, and its metadata the
    transformation.  ``structure`` names the two components' structures.
    """
    from .localizations import ground_truth
    from .scene import two_colour_scene, with_components
    single = _settings(n_frames, seed, pixelsize_nm, size_px, photons, background,
                       sigma_nm[0], conversion, offset, read_noise, astigmatism,
                       "demo", labelling, blinking)
    structures = ("ring", "cross") if structure == "demo" else tuple(structure)
    scene = two_colour_scene(
        n_frames, seed, ratios, structures, output="camera",
        background=single.background, optics=single.optics, camera=single.camera)
    scene = with_components(scene, labelling=single.labelling, blinking=single.blinking)
    truth = ground_truth(scene)
    dual = {"sigma_nm": tuple(sigma_nm)}
    return render(truth, dual=dual), camera_truth(truth, dual=dual)


# A cylindrical lens of moderate strength: the two foci 2 x 300 nm apart and a
# depth of 400 nm, which keeps the spot fittable over about +-600 nm -- the
# structure's z range with room to spare.
ASTIGMATISM = (300.0, 400.0)


def astigmatic_sigmas(z_nm, sigma_nm: float, focal_offset_nm: float, depth_nm: float):
    """The spot's widths in x and y at ``z_nm``, behind a cylindrical lens.

    The textbook model (Huang et al., Science 2008): each axis is a Gaussian
    beam focused at +-``focal_offset_nm``, ``sigma(z) = sigma_0 sqrt(1 + ((z -
    c) / d)^2)``, so a spot is wide in x above focus, wide in y below, and
    round in between.
    """
    z = np.asarray(z_nm, dtype=np.float64)
    sx = sigma_nm * np.sqrt(1 + ((z - focal_offset_nm) / depth_nm) ** 2)
    sy = sigma_nm * np.sqrt(1 + ((z + focal_offset_nm) / depth_nm) ** 2)
    return sx, sy


def bead_stacks(n_stacks: int = 3, seed: int = 0, z_range_nm=(-800.0, 800.0),
                dz_nm: float = 20.0, pixelsize_nm: float = 100.0, size_px: int = 96,
                sigma_nm: float = 130.0, astigmatism=ASTIGMATISM,
                photons: float = 20000.0, background: float = 100.0,
                conversion: float = 0.5, offset: float = 100.0):
    """z-stacks of fluorescent beads for a calibration: a list of (z, y, x) ADU.

    What a bead calibration is measured from -- a few fields of view of beads
    on a coverslip, the objective stepped through focus -- with the same PSF
    `camera_frames` uses, so a calibration built from these fits those.  Nine
    beads per stack on a grid 30 pixels apart, each a little off the pixel
    grid, so the calibration has to register them as a real one does.
    """
    from scipy.special import erf
    rng = np.random.default_rng(seed)
    z = np.arange(z_range_nm[0], z_range_nm[1] + dz_nm / 2, dz_nm)
    # z is where the *objective* is, as a calibration records it: raised by
    # dz, it leaves a bead on the coverslip dz below the focus.  Drawn at +z
    # instead, the calibration came out mirrored and every fitted z with it.
    sx_nm, sy_nm = astigmatic_sigmas(-z, sigma_nm, *astigmatism)
    sx = sx_nm / pixelsize_nm * np.sqrt(2.0)
    sy = sy_nm / pixelsize_nm * np.sqrt(2.0)
    pix = np.arange(size_px)
    stacks = []
    for _ in range(n_stacks):
        image = np.full((len(z), size_px, size_px), background, dtype=np.float64)
        for gy in (18, 48, 78):
            for gx in (18, 48, 78):
                cx, cy = gx + rng.uniform(-0.5, 0.5), gy + rng.uniform(-0.5, 0.5)
                for k in range(len(z)):
                    px = 0.5 * (erf((pix + 0.5 - cx) / sx[k]) - erf((pix - 0.5 - cx) / sx[k]))
                    py = 0.5 * (erf((pix + 0.5 - cy) / sy[k]) - erf((pix - 0.5 - cy) / sy[k]))
                    image[k] += photons * np.outer(py, px)
        adu = rng.poisson(image) / conversion + offset
        stacks.append(np.clip(np.round(adu), 0, 65535).astype(np.uint16))
    return stacks, z


def dual_bead_stacks(n_stacks: int = 3, seed: int = 0, z_range_nm=(-800.0, 800.0),
                     dz_nm: float = 20.0, pixelsize_nm: float = 100.0,
                     size_px: int = 100, sigma_nm=(130.0, 145.0),
                     astigmatism=ASTIGMATISM, photons: float = 20000.0,
                     secondary_share: float = 0.5, background: float = 100.0,
                     conversion: float = 0.5, offset: float = 100.0):
    """Bead z-stacks on the split camera of `dual_camera_frames`: ``(stacks, z)``.

    What a dual-colour bead calibration is measured from: broadband beads,
    seen in both halves, each half's image placed by the same
    `dual_transformation` the acquisition has -- so a calibration from these
    maps the halves as the fit needs them mapped -- with each half's width
    and the same astigmatism.  ``secondary_share`` is the fraction of a
    bead's light in the lower half.  Nine beads per half on a 30 px grid, a
    little off the pixel grid, as in `bead_stacks`; z is the objective
    position, so the beads are drawn at -z (see there).  Each stack is uint16
    ADU, (z, 2 * size_px, size_px).
    """
    rng = np.random.default_rng(seed)
    z = np.arange(z_range_nm[0], z_range_nm[1] + dz_nm / 2, dz_nm)
    forward = np.linalg.inv(dual_transformation(size_px))
    widths = []
    for sigma in sigma_nm:
        sx_nm, sy_nm = astigmatic_sigmas(-z, sigma, *astigmatism)
        widths.append((sx_nm / pixelsize_nm * np.sqrt(2.0), sy_nm / pixelsize_nm * np.sqrt(2.0)))
    stacks = []
    for _ in range(n_stacks):
        image = np.full((len(z), 2 * size_px, size_px), background, dtype=np.float64)
        centres = np.array([(gx + rng.uniform(-0.5, 0.5), gy + rng.uniform(-0.5, 0.5))
                            for gy in (20, 50, 80) for gx in (20, 50, 80)])
        partners = (np.c_[centres, np.ones(len(centres))] @ forward.T)[:, :2]
        planes = np.arange(len(z))
        for half, (xy, share) in enumerate(((centres, 1 - secondary_share),
                                            (partners, secondary_share))):
            sx, sy = widths[half]
            for cx, cy in xy:
                _draw(image, planes, np.tile([cx, cy], (len(z), 1)),
                      np.full(len(z), photons * share), sx, sy)
        stacks.append(_camera(image, rng, conversion, offset, 0.0))
    return stacks, z
