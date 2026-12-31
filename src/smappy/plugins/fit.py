"""Fitting as plugins: raw frames -> localizations.

The fit is assembled from *parts* -- source, camera, detection, PSF model,
fit, output -- each a small settings dataclass, so different fitters share
them and a script builds exactly the same thing::

    from smappy.plugins.fit import GaussianFit, GaussianFitSettings, SourceSettings
    GaussianFit()(None, settings=GaussianFitSettings(
        source=SourceSettings(path="run.ome.tif"),
        camera=CameraSettings(conversion=6.7, offset=400, pixelsize_um=0.127)))

Every part is a field of the wrapper's settings, which the GUI shows as an
expandable section.
"""
from __future__ import annotations

import time
from dataclasses import MISSING, asdict, dataclass, field, is_dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# the region's shapes, the test and the copies onto a split chip's other channels are one module's,
# the PSF calibration's region too (`drawn_region`); kept importable from here
from .. import citations, methods
from ..drawn_region import (REGION_STYLE, RegionSettings, _clip_to_rectangle,  # noqa: F401
                            channel_masks, channel_region, in_region, outline, region_copies)
from ..drawn_region import draw as draw_region  # noqa: F401
from ..figure_layout import arrange, best_grid
from ..detect import AbsoluteCutoff, DoGFilter, DynamicCutoff, GaussFilter, PeakFinder
from ..io import embedded
from ..locs import Localizations
from ..metadata import DEFAULT_PIXELSIZE_NM, CameraMetadata
from ..calibrate.dual import (RegisterSettings, layout_param, main_channel_param,
                              split_position_param)
from ..calibrate.depth import (FOCUS_HELP, LEARN_HELP, LEARN_WORDS, SAMPLE_FOCUS_CHOICES, SampleSettings,
                               holds_focus, learn_order_field, learn_word, learns_pupil)
from ..calibrate.microscope_psf import MICROSCOPE
from ..calibrate.psf_source import (AUTO, FILE, INSITU, INSITU_LEARN, INSITU_LEARNS, SOURCE_HELP, SOURCE_LABEL,
                                    SOURCES, START_HELP, START_LABEL, STARTS, PSFSource)
from ..calibrate.psf_source import react as react_source
from ..calibrate.medium import (cleared, differs, for_drawing, index_field, medium_field, mismatch_text, resolve,
                               settle)
from ..pipeline import FitSettings, fit_stack, provenance
from ..psf import GaussianPSF, SplinePSF
from . import (Cite, Context, FormState, Notice, ParamInfo, Plot, Plugin, PreflightChoice,
               PreflightQuestion, Result, ShapeEdit, param, register)
from .after_fit import AfterFitSettings, Finished, finish_localizations  # noqa: F401 (re-exported)

# a simulation's recipe opens as an acquisition too (`smappy.simulate.source`)
TIFF_FILTER = ("Image stacks (*.tif *.tiff *.ome.tif *.sim.yaml);;"
               "Simulations (*.sim.yaml);;All files (*)")
#: Spline 3D's *focus*: where the focus is in the sample, and how it is known -- the pupil model drawn
#: for it (`smappy.calibrate.depth`) -- or the beads' spline as it was calibrated; the sample part's
FOCUS_CHOICES = SAMPLE_FOCUS_CHOICES
#: frames the auto focus reads, in blocks spread over the movie, before the fit
AUTO_FOCUS_BLOCKS, AUTO_FOCUS_BLOCK_FRAMES = 10, 50


# ---------------------------------------------------------------------- parts
@dataclass
class SourceSettings:
    """Where the frames come from."""
    path: str = param("", label="file", kind="open_file", file_filter=TIFF_FILTER,
                      help="any file of the acquisition: a Micro-Manager TIFF "
                           "series, an NDTiff directory, one image out of a "
                           "folder written one file per frame, or a "
                           "simulation (*.sim.yaml, File > Simulate)")
    start: int = param(0, label="first frame", min=0, advanced=True,
                       help="frames before this one are skipped")
    stop: Optional[int] = param(None, label="last frame", min=1, advanced=True,
                                help="auto: to the end")
    live: bool = param(False, label="live",
                       help="the file is still being written: fit what is there "
                            "and keep watching for new frames")
    live_timeout: float = param(30.0, label="stop after", unit="s idle", min=1,
                                advanced=True, help="live: give up after this long "
                                "without a new frame")
    chunk: int = param(200, label="frames per block", min=1, advanced=True,
                       help="frames read and detected at once; only memory "
                            "and speed depend on it")


@dataclass
class CameraSettings:
    """The microscope and its camera: ADU -> photons and pixel -> nm.  Empty fields come from
    the file, the camera database and the microscope database; shown as one line and a window
    (`gui.microscope_form`), the values locked until unlocked."""
    # recognised from the file's devices; chosen for a file no entry recognises, and else the
    # last one used stands in.  It brings its camera, and its pixel for the 3D lens's state
    microscope: str = param("", label="microscope", choices=lambda: _microscope_choices(),
                            help="auto: recognised from the file's metadata, else the last one "
                                 "used")
    # the camera is normally recognised from the file's own tags, else the microscope's; this
    # is for the file whose camera carries no tag to recognise it by
    camera: str = param("", label="camera", choices=lambda: _camera_choices(),
                        help="auto: identified from the file's metadata, else the microscope's")
    conversion: Optional[float] = param(None, unit="e-/ADU", min=0,
                                        help="photoelectrons per count; auto: "
                                             "from the file or the camera "
                                             "database")
    offset: Optional[float] = param(None, unit="ADU",
                                    help="the count of a pixel that saw no light")
    em_on: Optional[bool] = param(None, label="EM gain on",
                                  help="an EMCCD with its electron multiplication "
                                       "on: the counts are divided by the gain, "
                                       "and the noise is doubled")
    emgain: Optional[float] = param(None, label="EM gain", min=0,
                                    help="the EM gain the camera was set to")
    pixelsize_um: Optional[float] = param(None, label="pixel size", unit="µm", min=0,
                                          help="the pixel's size in the sample, "
                                               "after the magnification")
    pixelsize_y_um: Optional[float] = param(None, label="pixel size y", unit="µm",
                                            min=0,
                                            help="auto: square pixels, the same "
                                                 "as in x, or the microscope's")
    # the fit adds it to the likelihood without EM gain only (`CameraMetadata.
    # readout_variance`), so it is shown only there (`_FitPlugin.describe`)
    read_noise_e: Optional[float] = param(None, label="read noise", unit="e-",
                                          min=0,
                                          help="rms per pixel; auto: the camera's, else 1 "
                                               "(an sCMOS)")
    # metadata, not a setting: kept so a chain that set it still reads (hidden)
    frame_time_ms: Optional[float] = param(None, label="frame time", unit="ms",
                                           min=0, hidden=True,
                                           help="from one frame to the next, kept "
                                                "with the table; auto: from the "
                                                "file, else the exposure")

    def overrides(self) -> Dict[str, Any]:
        """What the user set, to win over the file's metadata."""
        out = {k: v for k, v in asdict(self).items()
               if k not in ("camera", "microscope", "pixelsize_y_um") and v is not None}
        if self.pixelsize_y_um and self.pixelsize_um:
            out["pixelsize_um"] = [self.pixelsize_um, self.pixelsize_y_um]
        return out

    def resolution(self, source):
        """Everything known about the camera behind ``source``, and from where.

        The one place these fields meet a file: the camera database, the
        file's own metadata, then the fields set here, each winning over the
        one before (`io.tiff.resolve_camera`).  The fitters, their parameter
        view and the camera editor all come through
        here, so that none of them can disagree with the fit about a camera.
        """
        from .. import config
        from ..io.tiff import resolve_camera
        resolved = resolve_camera(source, camera=self.camera, overrides=self.overrides(),
                                  microscope=self.microscope,
                                  fallback=str(config.get("last_microscope", "") or ""))
        scope = resolved.microscope
        if scope is not None and not scope.fallback and \
                config.get("last_microscope") != scope.name:
            config.set("last_microscope", scope.name)
        return resolved

    def resolve(self, source, require: bool = True) -> CameraMetadata:
        """The camera the fit uses: `resolution`'s values, or with no file
        these fields alone.  Complete unless ``require`` is False."""
        cam = (CameraMetadata.from_dict(self.overrides()) if source is None
               else self.resolution(source).camera_metadata())
        if require:
            cam.require()
        return cam


@dataclass
class DetectionSettings:
    """Finding candidates in the filtered image."""
    filter: str = param("dog", choices=(("dog", "difference of Gaussians"),
                                        ("gauss", "Gaussian")),
                        help="what the frame is smoothed with before maxima are "
                             "looked for; the difference of Gaussians also "
                             "removes a smooth background")
    sigma: float = param(1.2, label="filter sigma", unit="px", min=0.1,
                         help="the width of the smoothing: about the PSF's")
    cutoff_mode: str = param("dynamic", label="cutoff",
                             choices=(("dynamic", "dynamic (x noise)"),
                                      ("absolute", "absolute (photons)")),
                             help="dynamic: set per frame from the noise of the "
                                  "filtered image; absolute: a fixed value")
    cutoff: float = param(1.7, label="cutoff value", min=0,
                          help="lower finds dimmer molecules, and more noise")

    # what *cutoff value* becomes when *cutoff* is switched (`_FitPlugin.react`):
    # the two read the number on different scales, so 1.7 noise widths kept
    # as 1.7 photons would find every pixel
    CUTOFF_DEFAULTS = {"dynamic": 1.7, "absolute": 20.0}

    def finder(self, n_threads: int = 0) -> PeakFinder:
        image_filter = (DoGFilter(self.sigma) if self.filter == "dog"
                        else GaussFilter(self.sigma))
        cutoff = (DynamicCutoff(self.cutoff) if self.cutoff_mode == "dynamic"
                  else AbsoluteCutoff(self.cutoff))
        return PeakFinder(image_filter, cutoff, n_threads=n_threads)


def region_problem(shapes, layout) -> Optional[str]:
    """A line when the region leaves a channel nothing to fit, else None: a grid over each channel
    judged as its candidates are.  With the shapes copied through the channels it takes a *fit in*
    shape off every channel, or a *leave out* over a whole one -- seldom what was meant, and the
    fit's only sign of it otherwise is a channel with no localizations."""
    if not shapes or layout is None or layout.n_channels < 2:
        return None
    judged = channel_region(shapes, layout)
    empty = []
    for c, (x, y, w, h) in enumerate(layout.regions):
        gx, gy = np.meshgrid(np.linspace(x, x + w - 1, 24), np.linspace(y, y + h - 1, 24))
        if not in_region(gx.ravel(), gy.ravel(), judged).any():
            empty.append(str(c + 1))
    if not empty:
        return None
    which = " and ".join(empty)
    return (f"the fit region leaves nothing of channel{'s' * (len(empty) > 1)} {which} to fit: "
            f"draw a *fit in* shape over the sample, or clear the region")


class _Points:
    """Positions as a Preview draws candidates: ``x``, ``y`` and a length."""

    def __init__(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        self.x, self.y = xy[:, 0], xy[:, 1]

    def __len__(self) -> int:
        return len(self.x)


class RegionFinder:
    """A peak finder that drops the candidates outside the drawn region.

    The region acts on the candidates, not on the image: the frame is
    filtered whole -- a dynamic cutoff is set from the noise of the whole
    frame, as without a region -- and only which peaks go on to be fitted
    changes.  Candidates are whole pixels, so the region is made a pixel mask
    once per frame size (`drawn_region.mask`) and each candidate looked up.
    Everything else is the finder's (`__getattr__`), so a preview still reads
    its cutoff.
    """

    def __init__(self, finder, shapes):
        self._finder = finder
        self.shapes = list(shapes)
        self._mask = None

    def mask_for(self, shape) -> np.ndarray:
        """The region over frames of ``shape`` (..., h, w), made once per size."""
        from ..drawn_region import mask
        shape = tuple(int(v) for v in shape[-2:])
        if self._mask is None or self._mask.shape != shape:
            self._mask = mask(self.shapes, shape)
        return self._mask

    def __call__(self, photons, first_frame: int = 0, **kwargs):
        from ..drawn_region import keep
        candidates, filtered = self._finder(photons, first_frame=first_frame, **kwargs)
        return candidates[keep(candidates.x, candidates.y, self.mask_for(np.shape(photons)))], filtered

    def __getattr__(self, name):
        return getattr(self._finder, name)

    def __str__(self) -> str:
        return f"{self._finder} in {len(self.shapes)} drawn shapes"


class ChannelRegionFinder(RegionFinder):
    """`RegionFinder` for candidates in a channel layer's channel (the main one unless told): the
    region is drawn on the frame, as for a whole-chip fit, and copied onto the other channels
    through the layout's map (`channel_region`); the mask is made on the frame and cut and
    mirrored as the frames are (`drawn_region.channel_masks`), so a candidate looks up its own
    channel's pixel."""

    def __init__(self, finder, shapes, layout, channel: int = 0):
        super().__init__(finder, shapes)
        self.layout, self.channel = layout, channel
        self.judged = channel_region(self.shapes, layout)

    def mask_for(self, shape) -> np.ndarray:
        if self._mask is None:
            self._mask = channel_masks(self.shapes, self.layout)[self.channel]
        return self._mask


@dataclass
class ChannelsSettings:
    """How the camera chip is read: whole, or as a split camera's two channels, and how the split
    lies -- the microscope's arrangement, or chosen for a microscope without an entry
    (`calibrate.dual.resolve_arrangement`); never detected.

    A 1C fitter reads the whole chip unless told: nothing in a file says whether the splitting
    dichroic was in.  On *two channels* each channel is detected and fitted on its own
    (`multichannel.SplitEngine`), positions on the chip where each channel saw them and a
    ``camera_channel`` column.  A two-colour fitter always reads two channels and shows only the
    arrangement."""
    split: str = param("whole chip", label="read", choices=("whole chip", "two channels"),
                       help="two channels: a split camera, each channel detected and fitted on "
                            "its own; whether the dichroic was in, no file says")
    # the arrangement in the words every form asks it in (`calibrate.dual.ArrangementSettings`)
    layout: str = layout_param()
    main_channel: str = main_channel_param()
    split_position: Optional[int] = split_position_param()

    @property
    def two(self) -> bool:
        return self.split == "two channels"

    def chip_layout(self, camera: Optional[CameraMetadata], shape):
        """The two channels as a `channels.ChannelLayout` on the chip (`calibrate.dual.chip_channels`),
        for frames of ``shape`` from this camera ROI: what a two-channel table records
        (``metadata["channels"]``) and a registration is measured between."""
        from ..calibrate.dual import chip_channels
        height, width = (int(v) for v in shape[-2:])
        roi = tuple(camera.roi) if camera is not None and camera.roi is not None \
            else (0, 0, width, height)
        return chip_channels(self, roi, getattr(camera, "microscope", None))[1]

    def layout_for(self, camera: CameraMetadata, shape):
        """The two channels on the frames of this camera ROI: `chip_layout` put on the frames
        (`ChannelLayout.on_camera`)."""
        height, width = (int(v) for v in shape[-2:])
        return self.chip_layout(camera, shape).on_camera(
            camera.roi_offset if camera is not None else (0, 0), (height, width), cut_into=True)


@dataclass
class FitRegionSettings(RegionSettings):
    """Where in the frame to fit: shapes drawn on the preview's frame (`drawn_region`)."""

    def summary(self) -> str:
        return "fit " + super().summary()


@dataclass
class GaussianModelSettings:
    """A free-width Gaussian: x, y, photons, background and sigma."""
    sigma: float = param(1.2, label="start sigma", unit="px", min=0.1,
                         help="the PSF width the fit starts from; it is fitted")
    elliptical: bool = param(False, help="fit sigma_x and sigma_y separately")

    def model(self) -> GaussianPSF:
        return GaussianPSF(sigma=self.sigma, elliptical=self.elliptical)


@dataclass
class SplineModelSettings(PSFSource):
    """An experimental PSF -- from a bead calibration (.h5, or SMAP's ``_3dcal.mat``), the microscope's pupil,
    or learnt from the movie (`calibrate.psf_source`): adds z."""
    source: str = param("", label=SOURCE_LABEL, choices=SOURCES, help=SOURCE_HELP)
    start_from: str = param("", label=START_LABEL, choices=STARTS, help=START_HELP)
    calibration: str = param("", label="calibration", kind="open_file",
                             file_filter="Bead calibrations or fitted files (*.h5 *.hdf5 *_3dcal.mat *.mat)",
                             help="a bead calibration .h5 or a SMAP _3dcal.mat, or a fitted .h5, for the "
                                  "calibration it was fitted with; choosing one sets PSF model to file (the "
                                  "menu: all found for this file)")
    # how much of the PSF the data's own molecules teach before the fit, the rest held from the start's
    # pupil model (`calibrate.depth.insitu_focus`); read, and shown, only in situ
    learn: str = param(INSITU_LEARN, label="learn", choices=INSITU_LEARNS, help=LEARN_HELP)
    learn_order: Optional[int] = learn_order_field()
    # shown only for a calibration with a pupil model beside it (`SplineFit._focus_form`); one
    # place in the sample, the focus -- from the coverslip's edge or typed -- or the beads' spline as it is;
    # the sample part's fields, names and meanings (`depth.SampleSettings`), kept here so that saved
    # settings stay valid
    focus: str = param("edge", label="focus", choices=FOCUS_CHOICES, help=FOCUS_HELP)
    focus_nm: float = param(0.0, label="focus depth", unit="nm", min=0.0,
                            help="how far into the sample the objective was moved from the "
                                 "coverslip; typed here, else found at Preview or Run")
    # the sample's index, a choice with presets, as the sample part's (`calibrate.medium`, `depth.SampleSettings`)
    medium: str = medium_field("the index the calibration was learnt with")
    sample_index: Optional[float] = index_field()
    z_start_nm: float = param(0.0, label="start z", unit="nm", advanced=True,
                              help="where each fit starts in z, relative to "
                                   "the calibration's focal plane")

    def __post_init__(self):
        settle(self.medium, self.sample_index)      # refuses an unknown choice; the pair is read by `resolve`

    def n_med(self):
        """What `depth` is handed as the sample's index (`medium.for_drawing`)."""
        return for_drawing(self.medium, self.sample_index)

    def model(self, camera: Optional[CameraMetadata] = None,
              roisize: Optional[int] = None) -> SplinePSF:
        from ..io.calibration import (load_spline_calibration, matched_to_em,
                                      warn_on_microscope_mismatch)
        if not self.calibration:
            raise ValueError("a spline fit needs a bead calibration file")
        calibration = load_spline_calibration(self.calibration)
        start = 0.0
        if self.focus == "typed":
            # a run resolves the edge to typed first, and in situ to its own spline
            # (`SplineFit.with_focus`); a model without either is the beads' spline
            from ..calibrate.depth import at_depth, in_focus
            calibration = at_depth(calibration, self.focus_nm, self.n_med())
            start = in_focus(calibration)
        elif self.focus == "calibrated":
            from ..calibrate.depth import in_focus
            start = in_focus(calibration)          # an in situ spline's plane in focus, else 0
        if camera is not None:
            # mirrored after the focus: a PSF drawn at depth from the pupil model is in the beads' orientation
            calibration = matched_to_em(calibration, camera.em_on)
            warn_on_microscope_mismatch(calibration, camera.microscope)
        if roisize is not None:
            # the ROI sits in the middle of the calibration grid, and a fit that
            # starts up to a pixel off centre reaches one further: any larger
            # and the model silently repeats its edge
            lateral = min(calibration.shape[1:])
            field = getattr(calibration, "field_splines", None)
            if field is not None and min(field.coeff.shape[-2:]) < lateral:
                # a grid finer than 9 × 9 keeps only the middle of each node's spline
                # (`field_splines.node_cells`): a larger bead box would not help
                lateral = min(field.coeff.shape[-2:])
                if roisize > lateral - 2:
                    raise ValueError(
                        f"the fit box ({roisize} px) must be at least 2 px smaller than "
                        f"the calibration's field splines ({lateral} px across: a "
                        f"{field.shape[0]} × {field.shape[1]} grid keeps only their middle): "
                        f"make the fit box {lateral - 2} px or smaller")
            if roisize > lateral - 2:
                raise ValueError(
                    f"the fit box ({roisize} px) must be at least 2 px smaller than "
                    f"the calibration ({lateral} px across): make the fit box "
                    f"smaller, or the calibration's bead box larger")
        return SplinePSF(calibration, z_start_nm=start + float(self.z_start_nm))


@dataclass
class OutputSettings:
    save: bool = param(True, label="save HDF5",
                       help="write the table to a file as it is fitted")
    path: str = param("", label="file", kind="save_file",
                      file_filter="HDF5 (*.hdf5 *.h5)",
                      help="filled from the source: <acquisition>_locs.hdf5 "
                           "next to the folder the images are in")
    raw_frames: int = param(50, label="raw frames", min=0, advanced=True,
                            help="camera frames kept with the table, in "
                                 "photons, after their average; 0: none")
    show_tags: str = param("PIZStage", label="show image tags", advanced=True,
                           help="image tags drawn while the fit runs and when "
                                "it is done, names or parts of names; empty: "
                                "none (all of them: Analysis/Measure/Time Course)")

    def resolve(self, source_path: str) -> Optional[Path]:
        if not self.save:
            return None
        if self.path:
            return Path(self.path)
        return default_output_path(source_path)


def default_output_path(source_path) -> Path:
    """Where a fit of ``source_path`` is saved unless told otherwise.

    An acquisition that is a folder -- one file per frame, an NDTiff dataset,
    or a Micro-Manager OME series in its own directory -- is named by that
    folder, and the result goes *next to* it rather than into it: the image
    folder stays images only, and ``img_000000000_Default_000`` or
    ``run_MMStack_Pos0`` would name nothing anyway.  A lone stack file is named
    after itself and saved beside it.
    """
    from ..io.ndtiff import is_ndtiff
    from ..io.singles import is_single_image_set

    src = Path(source_path)
    series = src.is_file() and src.name.lower().endswith((".ome.tif", ".ome.tiff"))
    if src.is_dir() or series or is_single_image_set(src) or is_ndtiff(src):
        folder = src if src.is_dir() else src.parent
        return folder.parent / f"{folder.name}_locs.hdf5"
    name = src.name.rsplit(".", 1)[0]
    if src.name.lower().endswith((".sim.yaml", ".sim.yml")):
        name = src.name.rsplit(".", 2)[0]            # run.sim.yaml -> run
    return src.parent / f"{name}_locs.hdf5"


# ------------------------------------------------- once the last frame is in
#
# What a finished fit wants -- z from the widths, the drift taken out, the
# colours put on, a lab's own chain -- cannot be done per block: a drift curve
# is measured *across* the acquisition, and the modes of the colour histogram
# are a property of the whole sample.  Running them at the end, from the fit
# itself, means the file on disk is the finished table rather than a raw fit
# somebody has to remember to correct.  The steps, their order and their
# reasons are `after_fit.py`'s; the names below are kept for scripts.
FinishSettings = AfterFitSettings


#: a live fit's focus on *auto*: it has no frames to find the edge in before it starts, so it fits as
#: calibrated and says so -- it used to refuse at Run, 7 times on two installations in the first usage
#: logs (2026-11), each time followed by the focus typed and the fit started again
LIVE_AUTO_FOCUS = ("a live fit cannot find the focus from the coverslip edge before it starts: fitted as "
                   "calibrated, z above the beads' focus.  Type the focus for z above the coverslip.")
LIVE_INSITU = "in situ needs the movie before the fit: choose another focus for a live fit"


def live_focus_notice(live: bool, mode: str) -> Optional[Notice]:
    """The line under a spline fitter's form while *live* and a focus that needs the frames before the fit
    are both set, so that it is read before Run, not after."""
    if not live:
        return None
    if mode == "auto":
        return Notice(LIVE_AUTO_FOCUS, kind="info")
    if mode == "insitu":
        return Notice(LIVE_INSITU[0].upper() + LIVE_INSITU[1:] + ".")
    return None


def _camera_choices() -> List:
    """The cameras in the database, for a file that identifies none."""
    from ..camera_db import database
    try:
        names = database().names()
    except Exception:
        names = []
    return [("", "auto")] + [(name, name) for name in names]


def _microscope_choices() -> List:
    from ..microscope_db import choices
    return choices()


def camera_resolution(settings):
    """The camera behind a fitter's settings: the database, the file, the
    user's fields -- or None when the source cannot be opened.

    A function of the settings alone, so that the camera editor can be opened
    on what a fitter is set to fit without the fitter that is set to fit it.
    """
    try:
        return settings.camera.resolution(_open(settings.source, watch=False))
    except Exception:
        return None


# -------------------------------------------------------------------- wrappers
#: uiPSF, where the pupil models come from (`_FitPlugin.papers`)
UIPSF = "10.1038/s41592-024-02282-x"


class _FitPlugin(Plugin):
    """What every fitter shares: opening the source, the camera, detection,
    streaming, saving.  The four fitters are thin subclasses that say which
    model they fit and, for two channels (`_TwoChannelFit`), where the
    registration comes from."""

    changes_locs = True
    share_switch = ("source",)       # the computer shared with an acquisition, beside *frames per block*

    preview_help = ("run one frame and draw it: the detected candidates over "
                    "the image, and the filtered image the threshold acts on. "
                    "Nothing is saved and the session is not touched.")

    def model(self, settings, camera: CameraMetadata):
        raise NotImplementedError

    def writes(self, ctx, settings):
        """The localization file, typed or its default beside the movie (`OutputSettings.resolve`):
        a fit run again on the same movie is asked about before it replaces the first (`overwrite`)."""
        output, source = getattr(settings, "output", None), getattr(settings, "source", None)
        path = getattr(source, "path", "")
        if output is None or not path:
            return []
        try:
            resolved = output.resolve(path)
        except Exception:
            return []
        return [] if resolved is None else [("output.path", Path(resolved).expanduser())]

    # ---------------------------------------------------------- the calibration on auto
    #: "single" or "dual" for a fitter that reads a bead calibration (`model.calibration`): then an
    #: empty field is *auto* (`calibration_list`), and a fitted file stands for its calibration
    calibration_kind: Optional[str] = None
    #: two channels' photons in the table: what *after the fit*'s colours need
    two_channel = False
    #: a 4Pi interference phase in the table: what *after the fit*'s 4Pi z needs
    phase = False
    #: the *channels* part: "choice" -- whole chip or two channels (a 1C fitter), "two" -- always
    #: two, the arrangement shown (a two-colour fitter), "own" -- a channels part of its own (4Pi),
    #: "none" -- no channels part
    channel_part = "choice"
    #: the kind of calibration a simulated recipe's (`simulate.source.recipe_calibration`) this
    #: fitter takes, where its model settings do not say; and what it sets beside it
    calibration_kind: Optional[str] = None
    calibration_extras: Dict[str, Any] = {}
    # *after the fit*'s button: its steps on the open table, without fitting again
    part_runs = (("finish", "Run these now", "Analysis/After fit/After the fit"),)

    def found_calibrations(self, settings) -> list:
        """``[(entry, matching)]`` for this file (`calibration_list.find`): the data's microscope,
        its devices' states, its camera and EM gain, and the day it was taken.  Kept per file and
        state of the list, since the form asks with every change."""
        from .. import calibration_list
        from ..microscope_db import acquisition_date
        path = settings.source.path
        listed = calibration_list.list_path()
        stamp = listed.stat().st_mtime if listed.exists() else 0
        key = (path, stamp, settings.camera.microscope, settings.camera.camera)
        if getattr(self, "_found_key", None) == key:
            return self._found_value
        scope, em_on, day = None, None, None
        try:
            resolved = self.resolution(settings)
        except Exception:
            resolved = None
        if resolved is not None:
            camera = resolved.camera_metadata()
            scope, em_on = camera.microscope, camera.em_on
            if resolved.microscope is not None:
                day = acquisition_date(resolved.microscope.metadata or {})
        found = calibration_list.find(scope, em_on, self.calibration_kind == "dual", path, day)
        self._found_key, self._found_value = key, found
        return found

    def psf_start(self, settings) -> tuple:
        """``(where, path, entry)`` of the model the fit uses or in situ starts from (`calibrate.psf_source`), *auto*
        resolved: `FILE` and its path, `AUTO` with the listed calibration's entry, or `MICROSCOPE` without a path.
        A ValueError says what is missing.  In situ takes only a calibration with a pupil model to learn from,
        else the microscope's pupil or its optics in theory.  Asked with every change of the
        form: nothing is drawn here."""
        m = settings.model
        if m.start == MICROSCOPE:
            return MICROSCOPE, "", None
        if m.start == FILE:
            if not m.calibration:
                raise ValueError("choose a calibration file, or another PSF model")
            return FILE, m.calibration, None
        found = self.found_calibrations(settings)
        for entry, matching in found:
            if matching and (not m.in_situ or carries_model(entry.path)):
                return AUTO, entry.path, entry
        dual = self.calibration_kind == "dual"
        if m.in_situ:
            try:
                self.microscope_record(settings)
            except ValueError as error:
                raise ValueError("in situ has nothing to start from: no pupil calibration is listed for this file's "
                                 f"microscope and state, and {error}") from None
            return MICROSCOPE, "", None
        kind = "dual-colour" if dual else "bead"
        others = (f"; {len(found)} other{'s' if len(found) != 1 else ''} listed, for another microscope or state "
                  f"or without a pupil model (choose one from the menu)" if found else "")
        instead = (", take the microscope's pupil, or learn it from this movie (PSF model, in situ)"
                   if self._microscope_choice(settings) else "")
        raise ValueError(f"no {kind} calibration listed for this file's microscope and state{others}: make one with "
                         f"PSF calibration, or choose a file{instead}")

    def with_calibration(self, settings, ctx: Optional[Context] = None):
        """``settings`` with the calibration this run fits with -- or in situ starts from -- written in as a file:
        *auto*'s pick, the microscope's pupil drawn, the calibration a fitted file was fitted with.  The settings
        handed back (and so the history and the file) name the file used, never "auto"."""
        if self.calibration_kind is None or not settings.source.path:
            return settings
        from .. import calibration_list
        m = settings.model
        if self.calibration_kind == "fourpi" and not m.calibration:
            return settings                      # a Preview without a model still shows the channels
        where, chosen, entry = self.psf_start(settings)
        tell = ctx.report if ctx is not None else (lambda text: None)

        def using(path):
            return replace(settings, model=replace(m, **m.starting(path)))
        if where == MICROSCOPE:
            # the pupil kept with the microscope, drawn into a spline once and kept as a file, so that
            # the history and the fitted file name what was fitted with (`calibrate.microscope_psf`)
            from ..calibrate.microscope_psf import sign_unknown
            rec = self.microscope_record(settings)
            path = self.microscope_file(settings, rec)
            name = rec["microscope"]
            if sign_unknown(rec) and ctx is not None:
                ctx.warn(f"{name}'s entry gives no astigmatism and no earlier calibration of it does: nothing says "
                         f"which way z goes, so z may come out upside down, and the movie cannot tell.  Type the "
                         f"3D lens's astigmatism_nm in the microscope manager, or calibrate with beads once")
            if not rec.get("theory"):
                tell(f"calibration: {name}'s pupil, {path.name}")
            elif m.in_situ:
                tell(f"in situ starts from {name}'s optics in theory ({'; '.join(rec['theory'])})")
            else:
                # a start, not a calibration: said where it cannot be missed, with what it was made of
                (ctx.warn if ctx is not None else tell)(
                    f"calibration: {name}'s optics in theory, no beads ({'; '.join(rec['theory'])}): "
                    f"z may be off by tens of nanometres; learn it from the movie (PSF model, in situ), or "
                    f"calibrate with beads")
            return self.from_microscope(using(path), tell)
        if where == AUTO:
            tell(f"calibration on auto: {entry.label()}")
            return using(chosen)
        if embedded.carried_format(chosen) is not None:
            # a fitted file that carries its calibration is one (`io.embedded`): read as it is
            tell(f"calibration: the one {Path(chosen).name} was fitted with, kept in it")
            return settings
        recorded = calibration_list.recorded_calibration(chosen)
        if recorded is None:
            return settings
        if not Path(recorded).is_file():
            raise ValueError(f"{Path(chosen).name} was fitted with {recorded}, which is not "
                             f"there any more")
        tell(f"calibration: {Path(recorded).name}, as {Path(chosen).name} was fitted with")
        return using(recorded)

    def microscope_record(self, settings) -> dict:
        """What the microscope's PSF is drawn from for this file (`microscope_psf.record`), nothing drawn; a
        ValueError says what is missing."""
        from ..calibrate.microscope_psf import record
        return record(self._scope(settings)[0])

    def microscope_file(self, settings, rec: dict, draw: bool = True) -> Path:
        """The calibration file of ``rec`` (`microscope_record`), drawn the first time -- or, for a form, only named."""
        from ..calibrate.microscope_psf import calibration_path, path_for
        scope, em_on = self._scope(settings)
        return calibration_path(scope, em_on) if draw else path_for(rec, em_on)

    def from_microscope(self, settings, tell=lambda text: None):
        """``settings`` with what else follows from a PSF that is the microscope's; two channels need a map."""
        return settings

    def _can_start(self, settings) -> bool:
        """Whether in situ has a start; without one the run says what is missing, and there is no cost to ask about."""
        try:
            return not settings.source.path or bool(self.psf_start(settings))
        except ValueError:
            return False

    def _source_question(self, settings) -> Optional[PreflightQuestion]:
        """*PSF model* on auto with nothing listed, on a microscope in situ can start from: learning offered,
        never done unasked.  None where the run can start, or can only say what is missing."""
        m = settings.model
        if self.calibration_kind not in ("single", "dual") or m.in_situ or not settings.source.path or settings.source.live:
            return None
        try:
            self.psf_start(settings)
            return None
        except ValueError:
            pass
        mine = self._microscope_choice(settings) if m.start == AUTO else None
        if not mine:
            return None
        return PreflightQuestion(
            "No bead calibration is listed for this file's microscope and state.  The PSF can be learnt in situ, "
            f"from this movie's molecules, starting from {mine[1]}: minutes, longer on a CPU, and once for a movie "
            "and its settings.\n\nOr cancel and choose another PSF model.",
            run_label="", choices=(
                PreflightChoice("Learn in situ", settings=replace(settings, model=replace(m, source=INSITU)),
                                help="PSF model set to in situ, then the fit"),))

    def with_focus(self, ctx: Context, settings, source, camera, finder):
        """``settings`` with a focus in the sample on *auto* or *in situ* found and written in; as
        given for a fitter without one (only Spline 3D has it)."""
        return settings

    def focus_plots(self, settings, camera) -> dict:
        """A Preview's figures of the focus found (`with_focus`), by name; none for a fitter
        without one."""
        return {}

    def _calibration_form(self, settings, state) -> None:
        """*PSF model* and what it governs, alike for the spline fitters: *start from*, *learn* and what learning
        asks only in situ; the calibration's row always, saying in grey what *auto* or the microscope stands for,
        every one found in its menu, and typed only where a file is read."""
        if self.calibration_kind is None:
            return
        m = settings.model
        state.shown.update({"model.start_from": m.in_situ, "model.learn": m.in_situ})
        if self.calibration_kind == "fourpi":
            return
        state.shown["model.learn_order"] = m.in_situ and learns_pupil(m.learn)
        state.active["model.calibration"] = m.start != MICROSCOPE
        focus = "model.sample.focus" if self.calibration_kind == "dual" else "model.focus"
        # in situ finds the focus, or holds the typed one: the beads' is not its to choose
        state.choices[focus] = [c for c in SAMPLE_FOCUS_CHOICES if not (m.in_situ and c[0] == "calibrated")]
        if not settings.source.path:
            return
        state.choices["model.calibration"] = [
            (e.path, e.label() if ok else f"{e.label()} -- not this microscope or state")
            for e, ok in self.found_calibrations(settings)]
        try:
            where, _, entry = self.psf_start(settings)
        except ValueError as error:
            state.hints["model.calibration"] = ("auto: none listed for this microscope and state"
                                                if m.start == AUTO else "")
            if m.in_situ and state.notice is None:
                state.notice = Notice(str(error))
            elif state.notice is None and self._source_question(settings) is not None:
                state.notice = Notice("No bead calibration is listed for this file's microscope and state: choose a "
                                      "file, or set PSF model to in situ to learn it from this movie.", kind="info")
            return
        if where == MICROSCOPE:
            mine = self._microscope_choice(settings)
            if mine:
                hint = mine[1]
            else:
                try:
                    self.microscope_record(settings)
                    hint = "microscope"
                except Exception as error:
                    hint = "not drawable"
                    if state.notice is None:
                        state.notice = Notice(f"The microscope's PSF cannot be drawn: {error}")
            state.hints["model.calibration"] = hint if m.start == MICROSCOPE else f"auto: {hint}"
        elif where == AUTO:
            state.hints["model.calibration"] = f"auto: {entry.label()}"

    def _scope(self, settings) -> tuple:
        """(the file's microscope summary, its EM state): what the microscope's pupil is drawn for."""
        resolved = self.resolution(settings)
        if resolved is None:
            raise ValueError("no file to find the microscope of")
        camera = resolved.camera_metadata()
        scope, sizes = camera.microscope, camera.pixelsize_um_xy
        if scope and sizes is not None and (scope.get("values") or {}).get("pixel_nm") is None:
            # the entry gives no pixel for this state: the fit's own, the file's or typed
            scope = {**scope, "values": {**(scope.get("values") or {}), "pixel_nm": [1000.0 * v for v in sizes]}}
        return scope, camera.em_on

    def _microscope_choice(self, settings):
        """``(MICROSCOPE, label)`` for what *microscope* stands for where the file's microscope keeps a pupil for
        its state and colour -- or, keeping none, gives its optics, drawn in theory
        (`microscope_psf.theory_pupil`) -- else None.  Asked with every change of the form: no drawing here."""
        from ..microscope_db import database, emission_of, pupil_of
        try:
            scope, _ = self._scope(settings)
        except Exception:
            return None
        pupil = pupil_of(scope)
        try:
            rec = self.microscope_record(settings)
        except Exception:
            return None
        if rec.get("theory") or not pupil:
            return (MICROSCOPE, f"{scope.get('name')}'s optics in theory ({rec['key'] or 'no pupil kept'})")
        entry = database().get(str(scope.get("name")))
        key = entry.pupil_key(scope.get("states") or {}, emission_of(scope)) if entry else ""
        return (MICROSCOPE, f"{scope.get('name')}'s pupil, {key} (from {pupil.get('source') or 'beads'}, "
                            f"{pupil.get('date') or '?'})")

    def _model_telling(self, ctx: Context, settings, camera: CameraMetadata):
        """`model`, with what it warned about said where the user reads it.

        Loading a calibration can warn -- the beads were taken with EM gain
        and the data without, say, so the model may be mirrored against the
        data -- and a Python warning goes to a console a GUI user never sees.
        It goes to the run as a warning as well (`Context.warn`), which the
        panel keeps in view and the run puts in its text and its file.
        """
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model = self.model(settings, camera)
        for warning in caught:
            ctx.warn(str(warning.message))
            warnings.warn_explicit(warning.message, warning.category,
                                   warning.filename, warning.lineno)
        return model

    def open_source(self, settings, watch: bool = False, stop_event=None):
        """What the frames are read from: the file as the camera wrote it.  A
        fitter of several channels reads them through the channel layer
        instead (`channels.ChannelSource`), and everything after sees
        channels."""
        return _open(settings.source, watch=watch, stop_event=stop_event)

    def watch_blocks(self, source, path, **options):
        """A live fit's blocks of frames (`smappy.io.watch.watch_stack`'s
        stream): read from the path, whatever opened it.  A fitter whose
        source reads the frames its own way (the channel layer) reads them
        from the source."""
        from ..io.watch import watch_stack
        return watch_stack(path, **options)

    def view_camera(self, camera: CameraMetadata) -> CameraMetadata:
        """The camera of the space positions are reported in: the chip's,
        its ROI included -- for a channel layer too, whose positions are put
        back on the chip (`multichannel.MultiChannelEngine.flush`)."""
        return camera

    def engine(self, settings, camera: CameraMetadata, finder, model, source=None):
        """What consumes the frames.  One ROI per candidate by default; on *two channels* one
        engine per channel (`multichannel.SplitEngine`); the multi-channel fitters override this
        with one ROI per channel."""
        from ..pipeline import LocalizationEngine
        channels = getattr(settings, "channels", None)
        if channels is None or not getattr(channels, "two", False):
            return LocalizationEngine(camera, finder, model, settings.fit)
        from ..multichannel import SplitEngine
        if source is None:
            source = _open(replace(settings.source, live=False), watch=False)
        layout = channels.layout_for(camera, source.shape)
        base, shapes = (finder._finder, finder.shapes) if isinstance(finder, RegionFinder) \
            else (finder, None)
        finders = [ChannelRegionFinder(base, shapes, layout, c) if shapes else base
                   for c in range(layout.n_channels)]
        engine = SplitEngine(camera, finders, model, layout, settings.fit)
        engine.chip = channels.chip_layout(camera, source.shape)
        return engine

    def provenance(self, camera: CameraMetadata, finder, model, settings, source) -> dict:
        """The fitted file's record of how it was fitted (`pipeline.provenance`); a fitter
        without a peak finder or a PSF fit (DECODE) records its own."""
        return provenance(camera, finder, model, settings.fit, source=source)

    def papers(self, settings, model) -> List[Dict[str, str]]:
        """The papers this fit rests on, kept with the fitted file: the class's (`cites`) and, for a
        calibration file, what made it -- which the settings do not say and the file may not be there to
        ask later.  A calibration with a pupil model is uiPSF's."""
        out = citations.cited(self, settings)
        calibration = getattr(model, "calibration", None) or next(
            iter(getattr(model, "calibrations", None) or ()), None)
        try:
            from ..calibrate.depth import has_model
            pupil = calibration is not None and has_model(calibration)
        except Exception:
            pupil = False
        if pupil and all(c["key"] != UIPSF for c in out):
            out.append({"key": UIPSF, "what": "the PSF model learnt from beads (uiPSF)"})
        return out

    def carried_calibration(self, ctx: Context, settings) -> Optional[bytes]:
        """The calibration this run fits with, as the fitted file keeps it (`io.embedded`): the file the
        *calibration* field names once resolved (`with_calibration`), knots and pupil model, so that the
        localizations stand without it and serve as the calibration of another data set.  None for a
        fitter without a calibration; a calibration that cannot be copied is said, and the fit goes on
        with its path recorded as before."""
        if self.calibration_kind is None:
            return None
        path = getattr(settings.model, "calibration", "")
        if not path:
            return None
        try:
            return embedded.image(path)
        except Exception as error:
            ctx.warn(f"the calibration could not be kept in the fitted file ({error}): it records "
                     f"the path {path} alone")
            return None

    def calibration_problems(self, settings) -> List[str]:
        """How the calibration's beads were taken otherwise than this movie, as its file records it: the
        3D lens, the filter, a 4Pi's arms and mirrors (`io.calibration.microscope_differences`).  For
        the form, before a run; the run says the same when it loads the calibration."""
        path = getattr(getattr(settings, "model", None), "calibration", None)
        if self.calibration_kind is None or not path or not settings.source.path \
                or not Path(str(path)).is_file():
            return []
        from ..io.calibration import microscope_differences, recorded_microscope
        found = microscope_differences(recorded_microscope(path), self._microscope_summary(settings))
        return ["the calibration does not match the data's microscope: " + "; ".join(found)
                + ".  Use beads taken as the data were."] if found else []

    def setup_problems(self, settings) -> List[str]:
        """What about the instrument's setup is worth saying at a run beside what loading the model warns
        of; none by default."""
        return []

    def checks(self, ctx: Context, settings, locs: Localizations) -> List[str]:
        """Warnings about the fit as a whole, made when its last block is in and before its file
        is closed, so they are written into it with the others (``warnings``); none by default.
        DECODE's: localizations outside what its network was trained on."""
        return []

    def finder(self, settings, camera: Optional[CameraMetadata] = None):
        """What finds the candidates, in each channel on its own for a
        multi-channel fitter."""
        return settings.detection.finder(settings.fit.n_threads)

    def region_problem(self, settings, layout) -> Optional[str]:
        """`region_problem` for this fit's region on ``layout``, the channel layer it fits on (None
        on a whole chip): a line to warn with, or None."""
        region = getattr(settings, "region", None)
        if region is None or not region.active() or layout is None:
            return None
        return region_problem(list(region.shapes), layout)

    def region_layout(self, settings):
        """The channel layer this fit's region is judged on, for the form: the *two channels*'
        split on this file's frames, None on the whole chip; kept per file and settings, as the
        form asks with every change.  The fitters with a layer of their own override it."""
        if not settings.source.path:
            return None
        # everything but the region, which is what changes while it is drawn
        key = repr(replace(settings, region=FitRegionSettings()))
        if getattr(self, "_region_layout_key", None) != key:
            self._region_layout_value = self.layer_layout(settings)
            self._region_layout_key = key
        return self._region_layout_value

    def layer_layout(self, settings):
        """The channel layer this fit runs on, None on the whole chip (`region_layout`)."""
        channels = getattr(settings, "channels", None)
        if not getattr(channels, "two", False):
            return None
        source = _open(replace(settings.source, live=False), watch=False)
        return channels.layout_for(self._camera(settings), source.shape)

    def region_finder(self, settings, camera: Optional[CameraMetadata] = None):
        """`finder`, keeping only the candidates in the drawn region
        (`FitRegionSettings`) when there is one."""
        finder = self.finder(settings, camera)
        region = getattr(settings, "region", None)
        if region is not None and region.active():
            return RegionFinder(finder, list(region.shapes))
        return finder

    CAMERA_FIELDS = ("conversion", "offset", "pixelsize_um", "em_on", "emgain")

    def resolution(self, settings):
        """Everything known about this acquisition's camera, and from where.

        The `Resolution` the camera database produced, with the file's own
        metadata and the user's settings on top of it -- which is what both
        the hints below and the parameter view read, so that what the view
        shows is what the fit will use and not a second opinion.

        Cached on the source path, the camera settings and the database's
        revision (a camera added in the editor is seen at once), because this
        opens the acquisition and the GUI asks after every keystroke.
        """
        from ..camera_db import revision
        from ..microscope_db import revision as microscope_revision
        path = settings.source.path
        if not path:
            return None
        key = (path, settings.camera.camera, settings.camera.microscope, tuple(
            getattr(settings.camera, name) for name in self.CAMERA_FIELDS),
            settings.camera.pixelsize_y_um, revision(), microscope_revision())
        if getattr(self, "_camera_key", None) == key:
            return self._camera_value
        resolved = camera_resolution(settings)
        if resolved is None:
            return None
        self._camera_key, self._camera_value = key, resolved
        return resolved

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        """The database's cameras, read again (one may have been added); what
        the camera fields on *auto* will be; and a file whose camera the
        database does not know.  Best effort: working these out opens the
        file, which may be missing, half-written or not an image at all, and
        none of that is worth an error in a field still being typed."""
        state = FormState(choices={"camera.camera": _camera_choices(),
                                   "camera.microscope": _microscope_choices()})
        try:
            state.hints = self._hints(settings) or {}
        except Exception:
            pass
        try:
            state.notice = self._notice(settings)
        except Exception:
            pass
        try:
            if state.notice is None:
                state.notice = self._noise_notice(settings)
        except Exception:
            pass
        try:
            if state.notice is None:
                problems = self.calibration_problems(settings) + self.setup_problems(settings)
                state.notice = Notice("  ".join(problems)) if problems else None
        except Exception:
            pass
        try:
            self._calibration_form(settings, state)
        except Exception:
            pass
        try:
            state.titles = {"camera": self._camera_title(settings)}
        except Exception:
            pass
        try:
            details, shown = self._microscope_details(settings)
            if details is not None:
                state.hints["camera"] = details
                state.shown.update(shown)
        except Exception:
            pass
        channels = getattr(settings, "channels", None)
        if channels is not None:
            if self.channel_part == "none":
                state.shown["channels"] = False
            elif self.channel_part == "own":
                pass                             # a fitter's own channels part says itself
            else:
                two = self.channel_part == "two" or channels.two
                state.shown["channels.split"] = self.channel_part == "choice"
                for name in ("layout", "main_channel", "split_position"):
                    state.active[f"channels.{name}"] = two
                said = self._arrangement_line(settings) if two else None
                state.titles["channels"] = ("two channels" if two else "whole chip") + (
                    f", {said or channels.layout}" if two else "")
                # on *microscope* the entry says where the halves are, in the title and the
                # layout's hint; the main channel is a choice either way
                from ..calibrate.dual import arrangement_shown, main_channel_choices
                for name, flag in arrangement_shown(channels).items():
                    state.shown[f"channels.{name}"] = flag
                if two and said and channels.layout == "microscope":
                    state.hints["channels.layout"] = said
                if two:
                    state.choices["channels.main_channel"] = main_channel_choices(
                        channels, self._microscope_summary(settings))
                if self.channel_part == "two":
                    registration = settings.model.registration
                    state.titles["model.registration"] = registration_title(registration)
                    state.shown.update(registration_shown(registration))
        region = getattr(settings, "region", None)
        if region is not None:
            state.titles["region"] = region.summary()
            state.active["region.use"] = bool(region.shapes)
            if state.notice is None and region.active():
                try:
                    problem = self.region_problem(settings, self.region_layout(settings))
                except Exception:
                    problem = None
                if problem:
                    state.notice = Notice(problem)
        finish = getattr(settings, "finish", None)
        if finish is not None:
            # a step only where this fitter's table can take it: colours after
            # two channels, z after an elliptical Gaussian
            from .after_fit import shown
            model = getattr(settings, "model", None)
            channels = getattr(settings, "channels", None)
            can = {"two_channel": self.two_channel,
                   "widths": bool(getattr(model, "elliptical", False)),
                   "phase": self.phase,
                   # the halves of a 1C fit on two channels, for the overlay
                   "split": not self.two_channel and bool(getattr(channels, "two", False)),
                   # a field-dependent calibration: its centre spline and the bias subtracted
                   "field": self.field_dependent(settings),
                   # a network's pull toward the pixels, equalised
                   "network": self.network}
            state.shown.update({f"finish.{name}": on
                                for name, on in shown(finish, **can).items()})
            # the overlay's beads are fitted in this fitter's own arrangement (`finish`)
            state.shown["finish.overlay_channels.channels"] = False
            # the field correction's calibration is this fit's
            state.shown["finish.correction.calibration"] = False
            state.titles["finish"] = finish.summary(**can)
        return state

    #: the camera fields a chain asks at the top while the camera is unknown, by what is missing
    CAMERA_KEYS = {"conversion": ("conversion", "conversion"), "offset": ("offset", "offset"),
                   "pixelsize_um": ("pixelsize_um", "pixel size"),
                   "frame_time_ms": ("frame_time_ms", "frame time")}

    def camera_keys(self, settings) -> Dict[str, str]:
        """``{dotted field: label}`` a chain shows among its key parameters while this file's
        camera is not recognised: the microscope to choose, which brings its camera, and the
        numbers no one has said.  In a chain the camera part sits folded in a step, and a file
        the database does not know -- a crop saved again without Micro-Manager's metadata --
        stopped the run with a notice that pointed into it.  The microscope rather than the
        camera: it is what a user knows the data came from, and it brings the pixel too.  Empty
        for a recognised or chosen camera and a simulation."""
        from ..io.tiff import SIMULATED
        if settings.camera.camera:
            return {}
        resolved = self.resolution(settings)
        if resolved is None or resolved.camera is not None:
            return {}
        origin = (resolved.sources or {}).get("camera_name")
        if origin is not None and (origin.kind, origin.detail) == SIMULATED:
            return {}
        keys = {"camera.microscope": "microscope"}
        for name in resolved.missing:
            if name in self.CAMERA_KEYS:
                field_name, label = self.CAMERA_KEYS[name]
                keys[f"camera.{field_name}"] = label
        return keys

    def _notice(self, settings) -> Optional[Notice]:
        """A file whose camera the database does not know, said while it is
        chosen, with the way to add it.

        Said even when the fields are all typed in, for a file that names its
        camera: the numbers are then right for this file, and the next file
        from the same camera will need them typed again.  Not for a
        simulation, which says exactly what its camera is, nor for a bare
        TIFF whose numbers are typed in, which has nothing to be recognised
        by.
        """
        from ..io.tiff import SIMULATED
        resolved = self.resolution(settings)
        if resolved is None:
            return None
        origin = (resolved.sources or {}).get("camera_name")
        if origin is not None and (origin.kind, origin.detail) == SIMULATED:
            return None
        missing = [{"pixelsize_um": "pixel size"}.get(name, name)
                   for name in resolved.missing]           # as the form says
        if resolved.camera is None:
            if settings.camera.camera:
                return None            # a name the database no longer has
            device = resolved.values.get("camera_name")
            if not device and not missing:
                return None            # a bare TIFF, its numbers typed in
            text = (f"camera {device!r} is not in the camera database"
                    if device else "this file names no camera")
            text += (f": {', '.join(missing)} must be typed in below."
                     if missing else ".")
            if "pixel size" in missing:
                text += (f" Without a pixel size the nm positions use an "
                         f"assumed {DEFAULT_PIXELSIZE_NM:g} nm.")
            return Notice(text, "Add camera...", "camera editor")
        modal = [name for name, parameter in resolved.camera.parameters.items()
                 if parameter.state]
        if resolved.state is None and modal:
            unknown = [name for name in modal if name in missing]
            text = f"{resolved.camera_name}: this readout mode is not in the camera database"
            text += (f", so {', '.join(unknown)} "
                     f"{'is' if len(unknown) == 1 else 'are'} not known." if unknown
                     else "; the values below are used.")
            return Notice(text, "Add readout mode...", "camera editor")
        return None

    def _noise_notice(self, settings) -> Optional[Notice]:
        """With *per-pixel noise* on, what stands in its way, said before the run:
        no map for this readout mode, or a map that does not cover the file's frames
        (every channel of a split chip lies in them)."""
        if not getattr(settings.fit, "per_pixel_noise", False):
            return None
        resolved = self.resolution(settings)
        if resolved is None:
            return None
        camera = resolved.camera_metadata()
        try:
            from ..scmos import for_frames
            for_frames(camera, _open(settings.source, watch=False).shape[-2:])
        except Exception as error:
            return Notice(str(error))
        return None

    def _camera_title(self, settings) -> str:
        """The microscope part's title while it is folded: the microscope, its state, its camera
        and its pixel, in one line (`microscope_db.one_line`)."""
        from ..microscope_db import one_line
        resolved = self.resolution(settings)
        if resolved is None:
            return "microscope: no file"
        camera = resolved.camera_metadata()
        if camera.microscope:
            return one_line(camera.microscope)
        bits = [str(resolved.camera_name or resolved.values.get("camera_name") or "")]
        if camera.conversion is not None:
            bits.append(f"{camera.conversion:.3g} e-/ADU")
        sizes = camera.pixelsize_um_xy
        if sizes is not None:
            bits.append(f"{1000 * sizes[0]:.4g} nm" if sizes[0] == sizes[1]
                        else f"{1000 * sizes[0]:.4g}\u00d7{1000 * sizes[1]:.4g} nm")
        return "no microscope recognised \u00b7 " + " \u00b7 ".join(b for b in bits if b)

    def _microscope_details(self, settings):
        """``(details, shown)`` for the microscope control: the line, its status, the values the
        fit uses in a sentence and each one's source; and which rows the fit shows -- the read
        noise only without EM gain, where the fit uses it."""
        resolved = self.resolution(settings)
        if resolved is None:
            return None, {}                    # no file: the control says so by itself
        camera = resolved.camera_metadata()
        title = self._camera_title(settings)
        scope = resolved.microscope
        status = ("missing" if resolved.missing else
                  "fallback" if scope is not None and scope.fallback else
                  "unrecognised" if scope is None else "ok")
        sizes = camera.pixelsize_um_xy
        bits = []
        if camera.conversion is not None:
            bits.append(f"{camera.conversion:g} e-/ADU")
        if camera.offset is not None:
            bits.append(f"offset {camera.offset:g}")
        if camera.is_em:
            bits.append(f"EM gain {camera.emgain:g}" if camera.emgain else "EM gain ?")
        if sizes is not None:
            bits.append(f"pixel {1000 * sizes[0]:.4g} nm" if sizes[0] == sizes[1]
                        else f"pixel {1000 * sizes[0]:.4g}\u00d7{1000 * sizes[1]:.4g} nm")
        if resolved.missing:
            bits.append("missing: " + ", ".join(resolved.missing))
        sources = {name: str(resolved.sources[key]) for name, key in (
            ("conversion", "conversion"), ("offset", "offset"), ("em_on", "em_on"),
            ("emgain", "emgain"), ("pixelsize_um", "pixelsize_um"),
            ("read_noise_e", "read_noise_e")) if key in resolved.sources}
        if scope is not None:
            sources["microscope"] = ("the last one used: nothing in the file recognises one"
                                     if scope.fallback else f"recognised: {scope.name}")
            for warning in scope.warnings():
                sources["camera"] = warning
        shown = {"camera.read_noise_e": not camera.is_em,
                 "camera.emgain": camera.is_em}
        return {"line": title, "status": status, "values": ", ".join(bits),
                "sources": sources}, shown

    def _microscope_summary(self, settings) -> Optional[dict]:
        """This file's microscope, as a summary, or None."""
        try:
            resolved = self.resolution(settings)
            found = resolved.microscope if resolved is not None else None
            return found.summary() if found is not None else None
        except Exception:
            return None

    def _arrangement_line(self, settings) -> Optional[str]:
        """How the chip is split, in one line (`calibrate.dual.arrangement_line`), for this file's
        microscope."""
        from ..calibrate.dual import arrangement_line
        scope = None
        if settings.channels.layout == "microscope":
            scope = self._microscope_summary(settings)
            if scope is None:
                return None
        return arrangement_line(settings.channels, scope)

    def unknown_camera(self, settings) -> Optional[str]:
        """The question at Run for a camera that is in no database and
        whose numbers nobody typed, or None.

        The notice (`_notice`) says it while the file is chosen; this asks
        once more at Run, because a fit on a guessed gain and offset gives
        photon counts and precisions that are wrong by the factor of the
        guess, and nothing in the table says so afterwards.  Only while a
        value the fit needs comes from nowhere -- not from the database, the
        file or the form: once typed, or once the camera is added, no
        question.  Never for a simulation, which knows its camera.
        """
        from ..io.tiff import SIMULATED
        if settings.camera.camera:
            return None
        resolved = self.resolution(settings)
        if resolved is None or resolved.camera is not None:
            return None
        origin = (resolved.sources or {}).get("camera_name")
        if origin is not None and (origin.kind, origin.detail) == SIMULATED:
            return None
        if not resolved.missing:
            return None
        device = resolved.values.get("camera_name")
        which = f"This camera ({device})" if device else "This camera"
        return (f"{which} is not in the camera database: its gain and offset "
                "are guesses. Add it to the camera manager?\n\n"
                "Or cancel and type them into the camera fields.")

    def preflight(self, ctx: Context, settings):
        """A camera the database does not know, whose numbers are guesses:
        the editor that adds it, or Cancel (the default) to type them in."""
        text = self.unknown_camera(settings)
        if text is None:
            return self._source_question(settings)
        return PreflightQuestion(text, run_label="", choices=(
            PreflightChoice("Open camera editor", settings=settings,
                            window="camera editor",
                            help="add the camera, with its conversion and "
                                 "offset, so every file from it is read right"),))

    def _camera(self, settings) -> Optional[CameraMetadata]:
        """The camera as it stands: the file's metadata under the user's values.

        Never `require`d: a camera that is still missing a field has to hint
        at the fields it does know, not refuse the lot.
        """
        resolved = self.resolution(settings)
        return None if resolved is None else resolved.camera_metadata()

    def _hints(self, settings) -> Optional[Dict[str, Any]]:
        """What the camera fields left on *auto* will actually be."""
        camera = self._camera(settings)
        if camera is None:
            return None
        hints = {f"camera.{name}": getattr(camera, name)
                 for name in self.CAMERA_FIELDS}
        # the camera row on *auto* says which camera it found, as the values do
        hints["camera.camera"] = camera.camera_name or None
        sizes = camera.pixelsize_um_xy
        if sizes is not None:
            hints["camera.pixelsize_um"] = sizes[0]
            hints["camera.pixelsize_y_um"] = sizes[1]
        return hints

    def react(self, changed: str, settings) -> Optional[Dict[str, Any]]:
        if changed.endswith(("medium", "sample_index")):
            # the sample's index left *typed*: its number dropped, or *auto* would read it as typed again
            # (`calibrate.medium.settle`); a number typed over: *typed*
            prefix = changed.rsplit(".", 1)[0] + "." if "." in changed else ""
            part = settings
            for name in filter(None, prefix.split(".")):
                part = getattr(part, name, None)
            if hasattr(part, "sample_index") and hasattr(part, "medium"):
                return cleared(changed, part.medium, part.sample_index, prefix + "medium",
                               prefix + "sample_index") or None
        if self.calibration_kind in ("single", "dual") and changed.startswith("model."):
            m = settings.model
            sets = {f"model.{k}": v for k, v in react_source(changed[len("model."):], m).items()}
            if changed == "model.source" and m.in_situ and m._focus() == "calibrated":
                sets["model.sample.focus" if self.calibration_kind == "dual" else "model.focus"] = "edge"
            if sets:
                return sets
        if changed.endswith("cutoff_mode"):
            # the number is on the other mode's scale: its default instead
            prefix = changed[:-len("cutoff_mode")]
            part = settings
            for name in filter(None, prefix.split(".")):
                part = getattr(part, name)
            value = DetectionSettings.CUTOFF_DEFAULTS.get(part.cutoff_mode)
            return None if value is None else {prefix + "cutoff": value}
        if changed == "source.path" and settings.source.path:
            updates: Dict[str, Any] = {}
            # the output follows the source, but only while it is ours: a path
            # the user typed is theirs and survives choosing another input
            default = str(default_output_path(settings.source.path))
            if settings.output.path in ("", getattr(self, "_default_output", None)):
                updates["output.path"] = default
                self._default_output = default
            # a simulated split camera knows the map between its halves and
            # writes it beside its recipe: a two-colour fitter takes it, as a
            # file picked by hand, unless one was chosen
            transform = getattr(getattr(settings, "model", None), "registration", None) \
                if self.two_channel else None
            if transform is not None:
                from ..simulate.source import recipe_transform
                written = recipe_transform(settings.source.path)
                if written is not None and transform.path in (
                        "", getattr(self, "_default_transform", None)):
                    updates["model.registration.path"] = str(written)
                    updates["model.registration.map"] = "file"
                    self._default_transform = str(written)
            # a recipe drawn with a bead calibration: a spline fitter fits
            # with that calibration, unless one was chosen
            model = getattr(settings, "model", None)
            kind = self.calibration_kind or (
                "single" if isinstance(model, SplineModelSettings)
                else "dual" if isinstance(model, DualModelSettings) else None)
            if kind is not None:
                from ..simulate.source import recipe_calibration
                drawn = recipe_calibration(settings.source.path)
                if drawn is not None and drawn[0] == kind and model.start != MICROSCOPE and model.calibration in (
                        "", getattr(self, "_default_calibration", None)):
                    updates.update({f"model.{k}": v for k, v in model.starting(drawn[1]).items()})
                    updates.update(self.calibration_extras)
                    self._default_calibration = drawn[1]
                    if kind == "dual" and not model.in_situ:
                        # a split camera is drawn with the beads' splines as they are (`simulate.camera`)
                        updates["model.sample.focus"] = "calibrated"
                    if kind == "single":
                        # the focus the frames were drawn for, typed, else the beads' spline as it is
                        from ..simulate.source import recipe_sample
                        sample = recipe_sample(settings.source.path)
                        updates.update({"model.focus": "edge" if model.in_situ else "calibrated"}
                                       if sample is None else
                                       {"model.focus": "typed",
                                        "model.focus_nm": sample.focus_nm,
                                        "model.medium": sample.medium,
                                        "model.sample_index": sample.sample_index})
            # The camera is *not* copied in: a field on auto shows the file's
            # value as a grey hint (`describe`) and stays auto, so the run reads
            # the file it is given.  Copying turned the file's numbers into the
            # user's -- they then overrode a later *camera* choice, and the
            # next file inherited the last one's values.
            return updates or None
        return None

    # whether a network localizes, with no PSF model fitted: its table has a pixel grid to
    # equalise (*after the fit*'s pixel equalisation)
    network = False

    def field_dependent(self, settings) -> bool:
        """Whether this fit's calibration has a field (`field_splines`), for *after the fit*'s
        field correction; never for a fitter without one."""
        return False

    def finish(self, ctx: Context, settings, locs: Localizations) -> Finished:
        """What is run over the finished table before it is saved: the
        *after the fit* part (`after_fit.py`), nothing without one."""
        wanted = getattr(settings, "finish", None)
        if wanted is None:
            return Finished(locs)
        from .after_fit import with_session_merge
        from .overlay_channels import with_fitter
        # the overlay's beads are read with this fit's camera, in its arrangement
        wanted = replace(wanted, overlay_channels=with_fitter(wanted.overlay_channels, settings))
        return finish_localizations(locs, with_session_merge(wanted, ctx.session), ctx.report,
                                    warn=ctx.warn)

    def keep(self, result: Result) -> Optional[Dict[str, Any]]:
        """What *after the fit*'s steps kept -- a drift curve, a colour histogram -- by step, as
        a chain keeps its steps' (`after_fit.Finished.kept`); the fit writes the same into its
        file, so the curve a corrected table was corrected by is still there when it is opened."""
        return (result.data or {}).get("kept") or None

    def restore(self, saved: Dict[str, Any]) -> Optional[Result]:
        from ..chain import restore_kept
        return restore_kept(saved)

    def preview(self, ctx: Context, settings, frame: int = 0) -> Result:
        """Detect and fit one frame, and draw what came out.

        Detection is the part a threshold is set by, so it never depends on
        the fit: a missing or unreadable calibration costs the fitted markers
        and earns a line saying why, while the candidates are still drawn over
        the frame they were found in.
        """
        return self._frame_preview(ctx, settings, frame)

    def _frame_preview(self, ctx: Context, settings, frame: int = 0, unfitted: str = "") -> Result:
        """`preview`'s work; with ``unfitted`` the reason the frame cannot be fitted, said in place of a
        fit -- a two-channel fitter whose channels could not be cut, whose engine would otherwise be
        handed the plain stack and fail on it (an AttributeError on the source's `layout`)."""
        from ..camera import to_photons

        try:
            settings = self.with_calibration(settings)
        except ValueError:
            pass                       # the model says why, below, and the candidates still show
        src = settings.source
        if not src.path:
            raise ValueError("choose a source file")
        source = _open(src, watch=False)
        index = preview_index(ctx, frame, source.n_frames)
        # not `resolve`: that insists on a complete camera, and a preview is
        # how a threshold gets set -- a missing pixel size must not stand in
        # the way of looking at one frame.  What detection needs (conversion
        # and offset) still fails loudly if it is missing.
        camera = self._camera(settings)
        if camera is None:
            raise ValueError(f"could not read the camera from {src.path}")
        camera.require("conversion", "offset")
        fit = settings.fit
        finder = self.region_finder(settings, camera)

        raw = source.frame(index)
        if getattr(fit, "per_pixel_noise", False):
            # as the run reads them: each pixel's own offset off (the frame whole, cut after)
            from ..scmos import for_frames
            photons = for_frames(camera, raw.shape).to_photons(raw, camera.adu_to_photons)
        else:
            photons = to_photons(raw, camera)/camera.excess_noise
        channels = getattr(settings, "channels", None)
        layer = None
        if self.channel_part == "choice" and channels.two:
            # each channel on its own, drawn back on the frame
            split = self.engine(settings, camera, finder, None, source)
            layer = split.layout
            xy, filtered, cutoffs = split.detect(photons[None], first_frame=index)
            candidates = _Points(xy)
            cutoff = max(cutoffs)
            said = " and ".join(f"{k:.3g}" for k in cutoffs) + " (each channel)"
        else:
            candidates, filtered = finder(photons[None], first_frame=index)
            # what detection applied to this frame, from the finder's own code
            cutoff = float(finder.cutoffs(filtered)[0][0])
            said = f"{cutoff:.3g}"

        region = getattr(settings, "region", None)
        shapes = list(getattr(region, "shapes", []) or [])

        locs, trouble = None, ""
        # the focus in the sample found first, as a run finds it, and drawn beside the frame
        fitting, extra = settings, {}
        if unfitted:
            trouble = unfitted
        else:
            try:
                fitting = self.with_focus(ctx, settings, source, camera, finder)
                extra = self.focus_plots(settings, camera)
            except Exception as error:
                trouble = f"focus: {error}"
            try:
                model = self._model_telling(ctx, fitting, camera)
                engine = self.engine(fitting, camera, finder, model, source)
                engine.push(raw[None], first_frame=index)
                locs = engine.flush()
            except Exception as error:
                trouble = "; ".join(filter(None, [trouble, f"{type(error).__name__}: {error}"]))

        lines = [f"frame {index} of {source.n_frames}: {len(candidates)} candidates, "
                 f"cutoff {said} on the filtered image"]
        if locs is not None:
            lines.append(f"{len(locs)} fitted")
        if trouble:
            lines.append("not fitted -- " + trouble)
        problem = self.region_problem(settings, layer)
        if problem:
            lines.append(problem)
        text = "; ".join(lines)

        fitted = None
        if locs is not None and len(locs):
            # drawn over the frame, so in its pixels: a chip coordinate (the
            # camera ROI offset added when it is made) while the image drawn
            # is the ROI, so the offset comes off
            from ..locs import in_pixels
            offset = camera.roi_offset
            x, y = in_pixels(locs, "x_pix", "y_pix")
            fitted = (x - offset[0], y - offset[1])

        def plot(figure) -> None:
            """Detection on the left, the fit on the right: every peak the
            finder found, the filtered image the cutoff acts on, and only what
            was actually fitted."""
            # a row, a column or a grid, whichever shows the frames largest (`figure_layout`)
            peaks, filtered_ax, fits = arrange(figure, 3, photons.shape[-2:], extra_width_in=0.6)
            shown = np.percentile(photons, 99.8) or None

            peaks.imshow(photons, cmap="gray", vmax=shown)
            peaks.plot(candidates.x, candidates.y, "o", mfc="none", mec="lime",
                       ms=9, mew=1, label=f"{len(candidates)} peaks")
            peaks.set(title=f"frame {index}: peaks found")
            peaks.legend(fontsize=7, loc="upper right")
            draw_region(peaks, shapes, layer)

            # scaled to the cutoff, not to the brightest pixel: the question
            # this panel answers is how far the peaks sit above the threshold,
            # and a single bright molecule would otherwise flatten the rest
            top = 2*cutoff if np.isfinite(cutoff) and cutoff > 0 else None
            image = filtered_ax.imshow(filtered[0], cmap="viridis", vmin=0, vmax=top)
            bar = figure.colorbar(image, ax=filtered_ax, fraction=0.046)
            if top is not None:
                bar.ax.axhline(cutoff, color="red", lw=1.5)
            filtered_ax.plot(candidates.x, candidates.y, ".", color="red", ms=3)
            filtered_ax.set(title=f"{settings.detection.filter} filtered; "
                                  f"red line at the cutoff, {said}")

            fits.imshow(photons, cmap="gray", vmax=shown)
            if fitted is not None:
                fits.plot(*fitted, "+", color="gold", ms=9, mew=1.5,
                          label=f"{len(fitted[0])} fitted")
                fits.legend(fontsize=7, loc="upper right")
            fits.set(title="fitted" if locs is not None else "not fitted")

            for panel in (peaks, filtered_ax, fits):
                panel.title.set_fontsize(9)
                panel.tick_params(labelsize=8)
            if trouble:
                figure.suptitle("detection only -- " + trouble, fontsize=8,
                                color="#a05000")

        # the frame panel takes the fit region, drawn with the mouse (the
        # window's tools, `ShapeEdit`), written back into *fit region*
        edit = (ShapeEdit("region.shapes", panel=0, shapes=shapes)
                if getattr(settings, "region", None) is not None else None)
        return Result(text=text, settings=settings, plots=extra,
                      plot=Plot(draw=plot, panels=3, size=(15, 6), edit=edit,
                                relayout=lambda figure: best_grid(3, figure, photons.shape[-2:], 0.6)),
                      data={"frame": index, "candidates": len(candidates),
                            "cutoff": cutoff, "locs": locs, "error": trouble})

    def run(self, ctx: Context, settings) -> Result:
        from ..io.hdf5 import LocalizationWriter
        from ..live import camera_extent

        settings = self.with_calibration(settings, ctx)
        src = settings.source
        if not src.path:
            raise ValueError("choose a source file")
        for problem in self.setup_problems(settings):
            ctx.warn(problem)                    # kept in the fitted file with the run's other warnings
        source = self.open_source(settings, watch=src.live, stop_event=ctx.stop)
        camera = settings.camera.resolve(source)
        finder = self.region_finder(settings, camera)
        settings = self.with_focus(ctx, settings, source, camera, finder)
        model = self._model_telling(ctx, settings, camera)
        out = settings.output.resolve(src.path)

        # what the microscope recorded per frame, read with the pixels
        from ..frametags import FrameTags, acquisition
        tags = FrameTags()
        behind = [0]              # frames written and not yet read: the lag
        # fewer frames at once where the computer is shared with an acquisition
        # and its memory limit would not hold *frames per block* (`resources`):
        # speed only, never the result
        from ..resources import frames_per_block
        chunk = frames_per_block(src.chunk, getattr(source, "shape", None), read_ahead=2)
        if chunk < src.chunk:
            ctx.report(f"{chunk} frames per block, within the memory this computer shares")
        if src.live:
            from ..io.watch import WatchSettings
            # given `ctx.writer_finished`, the writer's word ends the watch
            # and *stop after* is never consulted (`smappy.io.watch`)
            def on_behind(frames: int) -> None:
                behind[0] = frames
            blocks = self.watch_blocks(source, src.path, chunk=chunk, start=src.start,
                                       stop=src.stop,
                                       settings=WatchSettings(timeout=src.live_timeout,
                                                              poll=LIVE_POLL_SECONDS),
                                       tags=tags, stop_event=ctx.stop,
                                       finished=ctx.writer_finished, idle_blocks=True,
                                       on_behind=on_behind)
            total = None                 # a growing stack has no end to count to
        else:
            stop = min(src.stop, source.n_frames) if src.stop else None
            source.tags = tags
            blocks = _until(source.frames(chunk=chunk, start=src.start, stop=stop),
                            ctx.stop)
            total = max((stop if stop is not None else source.n_frames) - src.start, 0)
        # the frames kept with the table: counted as they go past, so the
        # stack is read once, for the fit
        from ..rawframes import RawFrameKeeper
        keeper = RawFrameKeeper(settings.output.raw_frames, src.start,
                                None if src.live else src.start + total)
        blocks = keeper.watch(blocks)

        if camera.pixelsize_um is None:
            ctx.warn(f"no pixel size: x_nm and y_nm use an assumed "
                     f"{DEFAULT_PIXELSIZE_NM:g} nm per pixel, which the table "
                     f"records, so they divide back into camera pixels exactly")
        ctx.emit("start", {"extent": camera_extent(self.view_camera(camera), source.shape),
                           "path": out})
        record = self.provenance(camera, finder, model, settings, src.path)
        if self.calibration_kind is not None and "calibration" not in record:
            # a two-channel model is two splines and records neither: the file it came from
            record["calibration"] = {"file": str(settings.model.calibration)}
        carried = self.carried_calibration(ctx, settings)
        if carried is not None:
            record[embedded.KEY] = carried
        record["acquisition"] = acquisition(source)
        cites = self.papers(settings, model)
        record["fitter"] = methods.fitter_record(self, cites)
        writer = None
        if out is not None:
            writer = LocalizationWriter(out)
            writer.set_metadata(record)
        collected = Localizations()

        def sink(block: Localizations) -> None:
            if writer is not None:
                writer.append(block)
            if not collected.columns:
                collected.metadata.update(block.metadata)
            collected.extend(block)
            ctx.emit("block", block)

        started = time.perf_counter()
        warned = [False]

        def report(engine) -> None:
            """Where it has got to, how fast, and how much longer.

            A fit runs for minutes and the only thing on screen was a count of
            frames; the rate is what says whether it is worth waiting for, and
            is the number one compares between machines and settings.
            """
            s = engine.stats
            elapsed = time.perf_counter() - started
            rate = s["frames"] / elapsed if elapsed > 0 else 0.0
            where = f"frame {s['frames']:,}" + (f" of {total:,}" if total else "")
            left = ""
            if total and rate > 0 and s["frames"] < total:
                seconds = int((total - s["frames"]) / rate)
                left = f", {seconds // 60}:{seconds % 60:02d} left"
            lag = ""
            if behind[0] and rate > 0:
                seconds = behind[0] / rate
                lag = f"  {behind[0]:,} frames behind"
                if seconds > LIVE_BEHIND_WARN_SECONDS and not warned[0]:
                    warned[0] = True
                    ctx.warn(f"the fit cannot keep up with the camera: "
                             f"{behind[0]:,} frames (about {seconds:.0f} s) "
                             f"behind, at {rate:,.0f} frames/s; what is shown "
                             f"lags the acquisition, and catches up once it "
                             f"slows or ends")
            ctx.report(f"{where}  {rate:,.1f} frames/s{left}  "
                       f"{s['localizations']:,} localizations{lag}")
            # the same as numbers, for a program following the fit
            # (smappy-microclaw's metrics): frames are counted from frame 0
            ctx.emit("fitted", {"frames": src.start + s["frames"],
                                "localizations": s["localizations"],
                                "behind": behind[0]})

        tags_shown = [time.perf_counter(), -1]      # when, and at how many frames

        def live_tags() -> None:
            """The image tags so far, every `LIVE_TAGS_SECONDS`: into the live
            table's metadata (``("tags", table)``), and drawn -- the same
            figures as at the end (`image_tags.plots`) -- when *show image
            tags* names some (``("plots", {name: draw})``).

            A fit of 90 000 frames runs for many minutes, and a focus lock
            that has run into its limit is what one wants to see while it can
            still be done something about, not after.
            """
            now = time.perf_counter()
            if now - tags_shown[0] < LIVE_TAGS_SECONDS or len(tags) == tags_shown[1]:
                return
            tags_shown[:] = [now, len(tags)]
            table = tags.table()
            if len(table) < 2:                     # nothing has changed yet
                return
            ctx.emit("tags", table)
            if settings.output.show_tags:
                from .image_tags import names, plots as tag_plots
                shown = names(table, settings.output.show_tags)
                if shown:
                    frames = (np.asarray(collected["frame"])
                              if "frame" in collected else None)
                    ctx.emit("plots", tag_plots(table, shown, frames))

        def progress(engine) -> None:
            report(engine)
            live_tags()

        try:
            from ..pipeline import drive
            engine = self.engine(settings, camera, finder, model)
            if hasattr(engine, "overlap"):
                # a whole file: each block fitted while the next is found, the same table in the
                # same order; a live fit shows each block as soon as it is fitted
                engine.overlap = not src.live
            problem = self.region_problem(settings, getattr(engine, "layout", None))
            if problem:
                ctx.warn(problem)
            drive(engine, blocks, sink=sink, progress=progress, read_ahead=2,
                  flush_seconds=0.0 if src.live else None)
            record["frame_tags"] = tags.table()
            # the two channels a two-channel fit read, on the chip: what a registration from
            # this table is measured between (`calibrate.transform`)
            chip = getattr(engine, "chip", None)
            record["channels"] = chip.to_dict() if chip is not None else None
            for line in self.checks(ctx, settings, collected):
                ctx.warn(line)
            # kept with the localizations, so a file that was fitted against
            # a mismatched calibration says so whoever opens it
            record["warnings"] = list(ctx.warnings)
            if writer is not None:
                writer.set_metadata({"stats": dict(engine.stats),
                                     "frame_tags": record["frame_tags"],
                                     "acquisition": record["acquisition"]}
                                    | ({"warnings": record["warnings"]}
                                       if record["warnings"] else {})
                                    | ({"channels": record["channels"]}
                                       if record["channels"] else {}))
        finally:
            if writer is not None:
                writer.close()
        stats = dict(engine.stats)
        collected.metadata["stats"] = stats
        # the camera with it, the microscope it was recognised as included: a table fitted here
        # is read as the file it is saved to would be -- a registration of fitted beads spells
        # out *layout: microscope* from it, and without it *after the fit*'s overlay failed
        # (2026-11).  The calibration and DECODE's model too: *Field correction* draws the spline
        # the fit used again from them
        for key in ("fitter", "camera", "frame_tags", "acquisition", "warnings", "channels", "calibration",
                    embedded.KEY, "decode"):
            if record.get(key):
                collected.metadata[key] = record[key]
        seconds = time.perf_counter() - started
        rate = stats["frames"] / seconds if seconds > 0 else 0.0
        stopped = ctx.stop is not None and ctx.stop.is_set()
        text = (f"{stats['localizations']} localizations from {stats['frames']} frames"
                f" in {seconds:.1f} s ({rate:,.1f} frames/s)"
                + (", stopped early" if stopped else "")
                + (f", saved to {out}" if out else ""))

        # A stopped run keeps the raw fit and finishes nothing: whoever asked
        # wants the file now (MicroClaw allows ten seconds), and a drift
        # correction of part of an acquisition is not one anybody asked for.
        finished = (Finished(collected.compact()) if stopped
                    else self.finish(ctx, settings, collected.compact()))
        # the table in hand says what it was fitted from, as its file does: a
        # comparison with a simulation's truth finds the recipe by it
        finished.locs.metadata.setdefault("source", str(src.path))
        if finished.history:
            # the file says what was done to it, in the shape the session's
            # log uses, so reopening it shows these runs and their settings
            finished.locs.metadata["history"] = (
                list(collected.metadata.get("history") or []) + finished.history)
        if finished.changed and out is not None:
            # The streamed file is the raw fit -- written block by block,
            # which is what makes a crash cost only the last block -- and is
            # now one revision behind the table in hand.  It is rewritten
            # rather than corrected in place: the finishing steps add columns,
            # and an append-only writer cannot widen what it has written.
            ctx.report(f"writing the finished table to {out}")
            record["stats"] = stats
            record["history"] = finished.locs.metadata.get("history") or []
            from ..io.hdf5 import save_localizations
            save_localizations(out, finished.locs, record)
        raw = keeper.image(self.view_camera(camera), source=str(src.path),
                           name=f"{Path(str(src.path)).name}: raw frames",
                           layout=getattr(source, "layout", None))
        if raw is not None and out is not None:
            # last, after any rewrite above: that one starts the file again
            from ..io.hdf5 import save_images
            save_images(out, [raw])
        if finished.notes:
            text = "\n".join([text] + finished.notes)
        # in the text, so they are in the session's history and the file's
        # with it, beside the run they belong to
        if ctx.warnings:
            text = "\n".join([text] + [f"warning: {w}" for w in ctx.warnings])
        plots = dict(finished.plots)
        if record["frame_tags"] and settings.output.show_tags:
            from .image_tags import names, plots as tag_plots, summary
            shown = names(record["frame_tags"], settings.output.show_tags)
            plots.update(tag_plots(record["frame_tags"], shown,
                                   np.asarray(finished.locs["frame"])))
            if shown:
                text = "\n".join([text, summary(record["frame_tags"], shown)])
        if finished.kept and out is not None:
            # what the steps kept, in the file as `Session.remember` would put it there: the
            # drift curve a corrected table no longer says, without which the correction could
            # be neither undone nor applied to another file (*Transform*'s `drift_of`)
            from ..io.hdf5 import save_results
            save_results(out, {self.path: {
                "time": datetime.now().isoformat(timespec="seconds"), "text": text,
                "data": finished.kept,
                "settings": asdict(settings) if is_dataclass(settings) else None}})
        return Result(locs=finished.locs, text=text, plots=plots,
                      # the file holds this very table: written as it came,
                      # and again after the finishing steps if they changed it
                      data={"stats": stats, "kept": finished.kept},
                      written=None if out is None else str(out), saved=out is not None,
                      stopped=stopped, images=[raw] if raw is not None else [],
                      settings=settings, again=finished.again,
                      # with the run in the session's log: the table's own
                      # metadata has them, and a save writes the session's
                      log={"cites": cites,
                           **({"steps": finished.history} if finished.history else {})})


# how often a live fit looks for new frames.  Each block read is fitted at once
# (`drive`'s ``flush_seconds=0``) rather than when thousands of boxes have
# gathered or every 5 s, as before: the time from a frame written to its
# localizations was 2.8-3.3 s at the median and up to 6.7 s, which is too slow
# for anything that acts on the result.  A fitter that falls behind is handed
# up to ``chunk`` frames at a time, so it catches up in large blocks.
LIVE_POLL_SECONDS = 0.05
# a live fit this far behind the camera says so, once
LIVE_BEHIND_WARN_SECONDS = 5.0
# how often a running fit hands on its image tags and redraws their figures:
# drawing them is a few tens of milliseconds on the GUI thread, and a focus
# lock drifts over minutes, not seconds
LIVE_TAGS_SECONDS = 5.0


def _until(blocks, stop_event):
    """``blocks`` until ``stop_event`` is set; all of them without one."""
    for item in blocks:
        if stop_event is not None and stop_event.is_set():
            return
        yield item


def preview_index(ctx: Context, frame: int, n_frames: int) -> int:
    """The frame a preview shows: the one asked for, or the movie's nearest, with a warning -- shown in
    silence, the last frame was taken for the one asked for."""
    last = max(int(n_frames) - 1, 0)
    index = min(max(int(frame), 0), last)
    if index != frame:
        text = (f"frame {frame} is not in the movie, whose frames are 0 to {last}: "
                f"frame {index} is shown instead")
        if text not in ctx.warnings:            # a two-channel preview may be drawn twice
            ctx.warn(text)
    return index


def _open(src: SourceSettings, watch: bool, stop_event=None):
    if watch:
        from ..io.watch import WatchSettings, open_growing_stack
        return open_growing_stack(src.path, WatchSettings(timeout=src.live_timeout),
                                  stop_event=stop_event)
    from ..io.tiff import open_stack
    return open_stack(src.path)


# ------------------------------------------------------------------ the forms
#
# Every fitter's form is the same parts in the same order -- the frames, the
# camera, detection, the PSF model, the fit, the output -- and only the model
# is each fitter's own -- a two-channel model holds its registration, the map
# between the channels, beside the PSF it belongs with.  The parts are declared
# once, in halves rather than in one base: a dataclass lays out its bases'
# fields first, the most basic base first, so a part could sit between the two.
# A fitter that declares `model` again keeps it where the first half put it.  Saved workspaces and chains
# name the fields by these paths (``fit.roisize``), so they are the contract.
@dataclass
class _Reading:
    """The first half of every fitter's form: what is read and found."""
    source: SourceSettings = field(default_factory=SourceSettings)
    # folded, its title a one-line summary (`_FitPlugin._camera_title`): the
    # camera is read far more often than it is set
    camera: CameraSettings = param(default_factory=CameraSettings, label="microscope",
                                   collapsed=True, kind="microscope")
    # folded, its title how the chip is read: most fits read it whole
    channels: ChannelsSettings = param(default_factory=ChannelsSettings, label="channels",
                                       collapsed=True)
    detection: DetectionSettings = field(default_factory=DetectionSettings)
    # folded, its title what is drawn: most fits use the whole frame
    region: FitRegionSettings = param(default_factory=FitRegionSettings,
                                      label="fit region", collapsed=True)
    model: Any = None                    # each fitter's own part


@dataclass
class _Writing:
    """The second half: how it is fitted and where it goes."""
    fit: FitSettings = field(default_factory=FitSettings)
    output: OutputSettings = field(default_factory=OutputSettings)


@dataclass
class _Finishing:
    """What every fit does once its last frame is in (`after_fit.py`); folded,
    its title the steps that are on."""
    finish: FinishSettings = param(default_factory=FinishSettings,
                                   label="after the fit", collapsed=True)


#: The Gaussian fitters' fit box.  An in-focus spot needs no more: at a sigma of 1.3 px, 1000 photons
#: over 20, the error is 6.42 nm in 7 px and 6.36 nm in 13, and the box holds fewer neighbours.  Wide
#: spots do need more (14.1 nm against 12.3 at 2 px, and photons that scatter many times as much), so
#: what fits them asks for `WIDE_BOX`: astigmatic frames, beads, a prefit that measures the widths.
GAUSSIAN_BOX = 7
WIDE_BOX = FitSettings().roisize


def _gaussian_fit() -> FitSettings:
    return FitSettings(roisize=GAUSSIAN_BOX)


@dataclass
class GaussianFitSettings(_Finishing, _Writing, _Reading):
    model: GaussianModelSettings = field(default_factory=GaussianModelSettings)
    fit: FitSettings = field(default_factory=_gaussian_fit)


@dataclass
class SplineFitSettings(_Finishing, _Writing, _Reading):
    model: SplineModelSettings = field(default_factory=SplineModelSettings)


TRANSFORM_FILTER = ("Channel transformation (*_2ct.h5 *.h5 *.hdf5);;"
                    "All files (*)")

#: how a two-channel fitter takes the channel move (`smappy.channel_move`, gui-plan §4b)
MOVES = (("none", "none"), ("typed", "typed"), ("measured", "measured"))


# The move's fields, made by functions so that each registration part puts them after its own map
# (dataclass inheritance would put them first); DECODE's and the training's part is the move alone.
def _move():
    # measured by default (Jonas, 2026-11-23): a splitter moves between days, and a move left out pairs nothing;
    # where it cannot be measured the fit goes on with the registration as it is, and says so
    return param("measured", label="move", choices=MOVES,
                 help="none: the map as it is; typed: moved by the rows and columns below; "
                      "measured: from this movie, by the fit with x and y free per channel "
                      "(Preview shows it; kept beside the movie)")


def _rows():
    return param(0.0, label="moved by", unit="rows",
                 help="how far the second channel lies from where the map puts it, along the chip's rows")


def _columns():
    return param(0.0, label="and", unit="columns", beside=True, help="the same along the columns")


def _over_time(help="a smooth curve over the frames instead of one move: for a splitter that drifts "
                    "during the acquisition (the figure shows the drift either way)"):
    return param(False, label="over time", help=help)


def _learn():
    # a shift, or an affine -- the shift with a rotation, scale and shear, constant over the movie (Jonas,
    # 2026-11-23); either way one correction composed with the map
    return param("shift", label="learn", choices=(("shift", "shift"), ("affine", "affine")), beside=True,
                 help="shift: how far the second channel moved; affine: also how it turned, scaled and "
                      "sheared, learnt from the same pairs (for a splitter turned since the beads)")


def _blocks():
    return param(20, label="blocks", min=2, advanced=True,
                 help="blocks of frames spread over the movie the move is measured on")


def _block_frames():
    return param(50, label="frames a block", min=5, advanced=True, beside=True, help="frames in each block")


@dataclass
class ChannelMoveSettings:
    """How far a split camera's second channel moved on the chip since the beads, on top of their map:
    DECODE's and the DECODE training's part, whose map is always the calibration's, and what the
    fitters' *channel registration* hands `smappy.channel_move` (`move_of`)."""
    move: str = _move()
    rows: float = _rows()
    columns: float = _columns()
    over_time: bool = _over_time()
    learn: str = _learn()
    blocks: int = _blocks()
    block_frames: int = _block_frames()


MOVE_FIELDS = ("move", "rows", "columns", "over_time", "learn", "blocks", "block_frames")


@dataclass
class ChannelTransformSettings:
    """Gaussian 2D 2C's *channel registration*: where the second channel is.

    The *map* measured from this very movie -- its first frames fitted with a plain Gaussian, the
    pairs registered, the real fit run with the result -- or a file's: from *Calibrate transform*,
    a dual-colour bead calibration or an earlier run.  The movie is the usual case: a ratiometric
    experiment images every molecule twice and so carries its own registration; a file is for a
    splitter known to be stable, or data too sparse to register on.

    One part with the move (`ChannelMoveSettings`'s fields), because the two answer one question.
    Over a map measured from the movie a move measured once is the same Gaussians on the same movie,
    nothing; only *over time* adds to it, the channels drifting during the acquisition."""
    # the movie by default (the user's, 2026-11-05): a Gaussian fit has no bead calibration to bring a
    # map along, and the movie's own thousands of pairs measure it where the splitter is today
    map: str = param("movie", label="map", choices=(("movie", "from this movie"), ("file", "file")),
                     help="from this movie: fit its first frames with a plain Gaussian and register "
                          "the pairs; file: a transformation measured earlier")
    path: str = param("", label="transformation", kind="open_file",
                      file_filter=TRANSFORM_FILTER,
                      help="from Register/Calibrate transform, or a dual-colour "
                           "bead calibration")
    # A cap, not a target: what is wanted is enough *pairs*, and how many
    # frames that takes depends entirely on the sample and the dye.
    calibrate_frames: int = param(5000, label="at most", unit="frames", min=50,
                                  help="the most frames the calibration pass "
                                       "fits, however few localizations they "
                                       "give")
    calibrate_locs: int = param(10000, label="localizations wanted", min=500,
                                help="in the dimmer of the two channels, which "
                                     "is what limits the pairs; blocks are read "
                                     "until this is reached or the frame cap is")
    calibrate_blocks: int = param(10, label="spread over", unit="blocks", min=1,
                                  help="the frames are taken as this many "
                                       "evenly spaced blocks across the whole "
                                       "movie, not as one run at the start")
    # how a registration is measured, from the movie here and by *Calibrate transform*; where
    # the channels lie is the fitter's *channels* part's
    measure: RegisterSettings = param(default_factory=RegisterSettings, label="measuring",
                                      collapsed=True)
    calibrate_skip: int = param(500, label="skip the first", unit="frames", min=0,
                                help="the opening frames of a movie are not "
                                     "single molecules: everything is on at "
                                     "once and often saturated, and fitting "
                                     "that gives a registration nothing to "
                                     "pair")
    save_calibration: bool = param(True, label="save it", advanced=True,
                                   help="write the measured transformation "
                                        "beside the output, as *_2ct.h5")
    move: str = _move()
    rows: float = _rows()
    columns: float = _columns()
    over_time: bool = _over_time()
    learn: str = _learn()
    blocks: int = _blocks()
    block_frames: int = _block_frames()

    def load(self):
        from ..calibrate.transform import load_transform
        if not self.path and self.map == "movie":
            # reached only when the measurement from the movie failed, which says why beside this
            raise ValueError("a two-channel fit needs a transformation, and none was measured "
                             "from this movie")
        if not self.path:
            raise ValueError("a two-channel fit needs a transformation: choose a "
                             "file, or set the registration's map to 'from this movie'")
        return load_transform(self.path)


def _like(cls, name: str):
    """A field as ``cls`` declares it -- default and presentation -- for a part that asks the same."""
    f = cls.__dataclass_fields__[name]
    if f.default_factory is not MISSING:
        return field(default_factory=f.default_factory, metadata=f.metadata)
    return field(default=f.default, metadata=f.metadata)


@dataclass
class SplineTransformSettings:
    """Spline 3D 2C's *channel registration*: the calibration's map, a file's, or one measured from this
    movie, and the move on top; the PSFs are always the calibration's.

    *From this movie* (docs/psf-model-parts-plan.md, "two colours from a wrong map"): a bead calibration's
    map is often wrong for today's sample -- a splitter realigned, the camera moved -- by more than the
    move's vote reaches (±10 px).  The movie is measured as Gaussian 2D 2C measures it, each half fitted on
    its own and the pairs registered over the whole chip, whatever the shift (`calibrate.transform.
    register_channels`).  A Gaussian's centre is not the spline's, a few nm apart in z-dependent ways, so
    the *move*, measured with the spline model itself, still runs on top of it (not so over Gaussian 2D 2C's,
    where it would be the same Gaussians again)."""
    map: str = param("calibration", label="map",
                     choices=(("calibration", "the calibration's"), ("movie", "from this movie"), ("file", "file")),
                     help="the calibration's: the beads' own; from this movie: each half fitted, the pairs "
                          "registered, any shift; file: a _2ct.h5 in its place -- the calibration's PSFs in "
                          "every case")
    path: str = param("", label="transformation", kind="open_file", file_filter=TRANSFORM_FILTER,
                      help="a _2ct.h5 to use in place of the calibration's map")
    calibrate_frames: int = _like(ChannelTransformSettings, "calibrate_frames")
    calibrate_locs: int = _like(ChannelTransformSettings, "calibrate_locs")
    calibrate_blocks: int = _like(ChannelTransformSettings, "calibrate_blocks")
    measure: RegisterSettings = _like(ChannelTransformSettings, "measure")
    calibrate_skip: int = _like(ChannelTransformSettings, "calibrate_skip")
    save_calibration: bool = _like(ChannelTransformSettings, "save_calibration")
    move: str = _move()
    rows: float = _rows()
    columns: float = _columns()
    over_time: bool = _over_time()
    learn: str = _learn()
    blocks: int = _blocks()
    block_frames: int = _block_frames()

    def load(self):
        from ..calibrate.transform import load_transform
        if not self.path:
            raise ValueError("the registration's map is a file, and none is chosen")
        return load_transform(self.path)


def from_movie(settings) -> bool:
    """Whether the registration's map is measured from the movie (Gaussian 2D 2C's)."""
    return getattr(settings.model.registration, "map", "") == "movie"


def registration_file(registration) -> str:
    """The file the map is read from, or "" when it is the movie's or the calibration's."""
    return registration.path if getattr(registration, "map", "file") == "file" else ""


def move_of(registration) -> ChannelMoveSettings:
    """The move a *channel registration* asks for, as `smappy.channel_move` takes it.  Over Gaussian 2D 2C's
    map from the movie: none, or measured as a shift when *over time* asks for the drift; over Spline 3D
    2C's, as asked (the spline's centres are not the Gaussians' that measured the map)."""
    if getattr(registration, "map", "") == "movie" and not isinstance(registration, SplineTransformSettings):
        return ChannelMoveSettings(**{**{f: getattr(registration, f) for f in MOVE_FIELDS},
                                      "move": "measured" if registration.over_time else "none",
                                      "learn": "shift"})
    if isinstance(registration, ChannelMoveSettings):
        return registration
    return ChannelMoveSettings(**{f: getattr(registration, f) for f in MOVE_FIELDS})


def calibration_map(move: ChannelMoveSettings) -> SplineTransformSettings:
    """Spline 3D 2C's *channel registration* with the calibration's map and ``move`` on top: how
    DECODE and its training measure a move, with the spline model that made the map."""
    return SplineTransformSettings(**{f: getattr(move, f) for f in MOVE_FIELDS})


def move_shown(prefix: str, s) -> Dict[str, bool]:
    """Which of a part's move rows the form shows: the move typed or how it is measured; over a map
    from the movie only *over time* (and how it is measured, while it is on)."""
    movie = getattr(s, "map", "") == "movie" and not isinstance(s, SplineTransformSettings)
    measured = s.over_time if movie else s.move == "measured"
    return {f"{prefix}.move": not movie,
            f"{prefix}.rows": not movie and s.move == "typed", f"{prefix}.columns": not movie and s.move == "typed",
            f"{prefix}.over_time": movie or s.move == "measured", f"{prefix}.learn": not movie and s.move == "measured",
            f"{prefix}.blocks": measured, f"{prefix}.block_frames": measured}


def registration_title(s) -> str:
    """The part's title: where the map comes from, then the move on top of it."""
    if s.map == "movie":
        where = "from this movie"
    elif s.map == "calibration":
        where = "the calibration's"
    else:
        where = Path(s.path).name if s.path else "no file chosen"
    m = move_of(s)
    gaussian_movie = s.map == "movie" and not isinstance(s, SplineTransformSettings)
    moved = ("" if m.move == "none" else ", drift over time" if gaussian_movie
             else f", move {m.move}" + (" over time" if m.move == "measured" and m.over_time else ""))
    return f"channel registration: {where}{moved}"


def registration_shown(s) -> Dict[str, bool]:
    """Which rows of a fitter's *channel registration* the form shows: the map's own, then the move's."""
    shown = {"model.registration.path": getattr(s, "map", "file") == "file"}
    if hasattr(s, "calibrate_frames"):
        for name in ("calibrate_frames", "calibrate_locs", "calibrate_blocks", "calibrate_skip", "measure",
                     "save_calibration"):
            shown[f"model.registration.{name}"] = s.map == "movie"
    shown.update(move_shown("model.registration", s))
    return shown

# The links two channels can share, declared once for both two-channel
# models.  Fields made by functions rather than inherited, for the reason the
# forms are in halves: each model shows its own first field (the calibration,
# the start sigma) above them, and its own fifth link where it belongs.
def _link_xy():
    return param(True, label="link x, y",
                 help="one position for both channels, through the "
                      "registration; unlink only to check the transform")


def _link_photons(more: str = ""):
    return param(False, label="link photons",
                 help="off for two colours -- the photon ratio is what tells "
                      "the dyes apart" + more)


def _link_background():
    return param(False, label="link background", advanced=True,
                 help="one background for both halves; off: each half fits "
                      "its own")


def _photon_ratio(auto: str):
    return param(None, label="photon ratio", min=0, advanced=True,
                 help="secondary / main, used when the photons are linked; "
                      "auto: " + auto)


class _LinkedChannels:
    """What the two-channel models share beyond their fields."""

    # the field that links the model's own fifth parameter: z, or the width
    FIFTH_LINK = ""

    def shared(self) -> tuple:
        """Which of x, y, photons, background and the fifth parameter both
        channels fit as one."""
        return (self.link_xy, self.link_xy, self.link_photons,
                self.link_background, getattr(self, self.FIFTH_LINK))


@dataclass
class DualModelSettings(PSFSource, _LinkedChannels):
    """A dual-colour calibration, or one learnt from the movie starting from it (`calibrate.psf_source`), and
    which parameters the channels share."""
    FIFTH_LINK = "link_z"
    # *microscope* is a PSF per arm; the map between the channels it does not keep (`DualSplineFit.from_microscope`)
    source: str = param("", label=SOURCE_LABEL, choices=SOURCES, help=SOURCE_HELP)
    start_from: str = param("", label=START_LABEL, choices=STARTS, help=START_HELP)
    calibration: str = param("", label="calibration", kind="open_file",
                             file_filter="Dual-colour calibrations or fitted files (*.h5 *.hdf5)",
                             help="one from PSF calibration in Dual colour mode, or a fitted .h5, for the "
                                  "one it was fitted with; choosing one sets PSF model to file (the menu: all "
                                  "found for this file)")
    # both channels at once; read, and shown, only in situ
    learn: str = param(INSITU_LEARN, label="learn", choices=INSITU_LEARNS, help=LEARN_HELP)
    learn_order: Optional[int] = learn_order_field()
    # a pupil (Zernike) calibration only (`DualSplineFit._sample_form`): both PSFs drawn for the focus in the
    # sample (`calibrate.depth.dual_depth_calibration`), on the coverslip's edge found from the brighter channel's
    # spots before the fit; in situ, learnt from the movie's molecules in both channels
    # (`DualSplineFit.with_focus`).  Its own *learn* is never shown here: *learn* above is
    sample: SampleSettings = param(default_factory=SampleSettings,
                                   label="in the sample",
                                   help="a pupil calibration's two PSFs drawn for a focus in the sample: z "
                                        "is then the height above the coverslip")
    learn_registration: bool = param(False, label="learn registration",
                                     help="in situ: the map between the channels learnt from the molecules "
                                          "too, and fitted with; off: the calibration's (or the file's)")
    link_xy: bool = _link_xy()
    link_z: bool = param(True, label="link z",
                         help="one z for both channels: this is the sqrt(2)")
    link_photons: bool = _link_photons("; on for biplane")
    link_background: bool = _link_background()
    photon_ratio: Optional[float] = _photon_ratio(
        "the split the calibration's two PSFs carry")
    # where the second channel is: the calibration's own map or a file's; the channels'
    # rectangles are the *channels* part's
    # and how far it moved on the chip since the beads, on top of that map (gui-plan §4b)
    registration: SplineTransformSettings = param(default_factory=SplineTransformSettings,
                                                  label="channel registration", collapsed=True)

    def _focus(self) -> str:
        return self.sample.focus

    def load(self):
        from ..calibrate.dual import load_dual_color_calibration
        if not self.calibration:
            raise ValueError("a two-channel fit needs a dual-colour calibration")
        calibration = load_dual_color_calibration(self.calibration)
        # *auto* is resolved to typed before a fit (`DualSplineFit.with_focus`); what reads the calibration
        # before that -- its geometry, a registration measured -- reads the beads' splines
        if self.mode != "typed":
            return calibration
        from ..calibrate import depth
        if not depth.has_model(calibration.main):
            return calibration
        return depth.dual_at_depth(calibration, self.calibration, self.sample.focus_nm, self.sample.n_med())

    def model(self, calibration, camera: Optional[CameraMetadata] = None):
        from ..calibrate.depth import in_focus
        from ..io.calibration import warn_on_em_mismatch, warn_on_microscope_mismatch
        from ..psf import GlobalSplinePSF
        if camera is not None:
            warn_on_em_mismatch(calibration.main, camera.em_on)
            warn_on_microscope_mismatch(calibration.main, camera.microscope)
        # the secondary as the channel layer cuts it, flipped back along a mirror; a drawn pair's fits
        # start at its plane in focus, as Spline 3D's do
        return GlobalSplinePSF(calibration.layer_splines(), self.shared(), z_start_nm=in_focus(calibration.main))


@dataclass
class DualSplineFitSettings(_Finishing, _Writing, _Reading):
    model: DualModelSettings = field(default_factory=DualModelSettings)


# --------------------------------------------------------------- the fitters
@register("Localize/Gaussian 2D")
class GaussianFit(_FitPlugin):
    description = "Detect and fit with a free-width Gaussian PSF: x, y, photons, sigma."
    Settings = GaussianFitSettings
    cites = (Cite("10.1038/nmeth.1449", "the maximum likelihood fit and its precision"),
             Cite("10.1038/nmeth.4661", "the fitter it follows"),
             Cite("10.1038/nmeth.2488", "the camera's noise per pixel",
                  when={"fit.per_pixel_noise": True}))
    # 2: the camera's read noise in the likelihood (1 e- without EM gain)
    # 3: nm columns only; the pixel ones (`x_pix`, ...) are no longer written
    # 4: the dynamic cutoff's quantiles nearest-rank, as SMAP takes them
    # 5: a fit region on two channels a part of the sample: copied onto the other channel (`region_copies`)
    # 7: the fit box 7 px by default, 13 for *elliptical*
    version = "7"

    def model(self, settings, camera):
        return settings.model.model()

    def react(self, changed: str, settings) -> Optional[Dict[str, Any]]:
        if changed == "model.elliptical":
            # astigmatic spots are wide away from focus: the box follows, unless it was typed
            was, now = ((GAUSSIAN_BOX, WIDE_BOX) if settings.model.elliptical
                        else (WIDE_BOX, GAUSSIAN_BOX))
            return {"fit.roisize": now} if settings.fit.roisize == was else None
        return super().react(changed, settings)


class _LearnsAtRun:
    """In situ learns at Run alone: a Preview, asked for with every frame looked at, takes what a Run kept, and
    else fits without learning."""

    _may_learn = False

    def run(self, ctx: Context, settings) -> Result:
        self._may_learn = True
        try:
            return super().run(ctx, settings)
        finally:
            self._may_learn = False


_CARRIES: Dict[Any, Any] = {}       # (path, its date) -> the calibration there, or None without a pupil model


THEORY_LEFT = ("in situ: this fit's PSF is the microscope's optics in theory, uncalibrated -- only the focus and the "
               "blur were learnt, not the aberrations: z may be off by tens of nanometres or more.  Calibrate with "
               "beads for a z to rely on")


def carries_model(path):
    """The calibration at ``path`` (a dual one's main channel) if it has a pupil model to draw at depth or learn
    from (`calibrate.depth.has_model`), else None.  Kept per file: the form asks with every change."""
    from ..calibrate.depth import has_model
    try:
        key = (str(path), Path(path).stat().st_mtime)
    except (OSError, TypeError):
        return None
    if key not in _CARRIES:
        from ..calibrate.dual import load_dual_color_calibration
        from ..io.calibration import load_spline_calibration
        found = None
        for load in (load_spline_calibration, lambda p: load_dual_color_calibration(p).main):
            try:
                found = load(path)
                break
            except Exception:
                continue
        if len(_CARRIES) >= 8:
            _CARRIES.pop(next(iter(_CARRIES)))
        _CARRIES[key] = found if found is not None and has_model(found) else None
    return _CARRIES[key]


@register("Localize/Spline 3D")
class SplineFit(_LearnsAtRun, _FitPlugin):
    description = ("Detect and fit with an experimental spline PSF from a bead "
                   "calibration: adds z.")
    Settings = SplineFitSettings
    cites = (Cite("10.1038/nmeth.4661", "the spline PSF model and the fitter"),
             Cite("10.1038/s41592-024-02282-x", "the PSF model from a pupil, learnt or the microscope's (uiPSF)",
                  when={"model.source": ("microscope", "insitu")}),
             Cite("10.1038/nmeth.2488", "the camera's noise per pixel",
                  when={"fit.per_pixel_noise": True}))
    # 2: the camera's read noise in the likelihood (1 e- without EM gain)
    # 3: a SMAP calibration is x-flipped only if SMAP flipped its beads
    #    (`EMon`), no longer for any non-zero `emmirror` ("no mirror" is 2)
    # 4: nm columns only; the pixel ones (`x_pix`, ...) are no longer written
    # 5: the dynamic cutoff's quantiles nearest-rank, as SMAP takes them
    # 6: *focus* on auto by default: a pupil (Zernike) calibration is drawn for the focus in the
    #    sample, z the height above the coverslip (`calibrate.depth`)
    # 7: *focus in situ* holds a minimal bead model's γ, where it held a flat magnitude (`insitu_run.held_pupil`)
    # 8: a fit region on two channels a part of the sample: copied onto the other channel (`region_copies`)
    # 9: beads taken with the other EM gain than the data: the spline mirrored in x (`matched_to_em`)
    # 10: and *focus* on auto's spots mirrored into the beads' orientation (`depth.in_beads_orientation`)
    version = "12"
    calibration_kind = "single"

    def model(self, settings, camera):
        model = settings.model.model(camera, roisize=settings.fit.roisize)
        if model.field_dependent and self._corrected_afterwards(settings):
            # *after the fit*'s field correction: the centre spline, its bias subtracted afterwards
            import copy
            centre = copy.copy(model.calibration)
            centre.field_splines = None
            model = replace(model, calibration=centre)
        return model

    @staticmethod
    def _corrected_afterwards(settings) -> bool:
        finish = getattr(settings, "finish", None)
        return bool(getattr(finish, "field_correction", False))

    def field_dependent(self, settings) -> bool:
        from ..field_correction import has_field
        try:
            path = self.psf_start(settings)[1]
        except Exception:
            return False
        if not path:
            return False
        return has_field(path)

    def drawable(self, settings):
        """The calibration as it stands (*auto* resolved) if it has a pupil model to draw at depth (`carries_model`),
        else None: what *focus* draws from.  The microscope's pupil is not drawn for the form's sake: the word
        `MICROSCOPE` where there is one (`_microscope_choice`)."""
        try:
            where, path, _ = self.psf_start(settings)
        except Exception:
            return None
        if where == MICROSCOPE:
            return MICROSCOPE if self._microscope_choice(settings) else None
        return carries_model(path)

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        state = super().describe(ctx, settings)
        try:
            self._focus_form(settings, state)
        except Exception:
            pass
        try:
            self._theory_notice(settings, state)
        except Exception:
            pass
        # only where the focus is asked at all: a spline without a pupil model fits as calibrated anyway
        live = live_focus_notice(settings.source.live, settings.model.mode)
        if live is not None and state.shown.get("model.focus", False):
            state.notice = live
        return state

    def _theory_notice(self, settings, state) -> None:
        """A line under the form while the calibration is the microscope's optics in theory and nothing is
        learnt: a start fitted as if it were the microscope's PSF."""
        m = settings.model
        if state.notice is not None or m.start != MICROSCOPE or m.in_situ:
            return
        choice = self._microscope_choice(settings)
        if choice and "in theory" in choice[1]:
            state.notice = Notice("The microscope keeps no pupil: its optics are drawn in theory, without its "
                                  "aberrations.  Set PSF model to in situ to learn them from the movie, or "
                                  "calibrate with beads.", kind="info")

    def preflight(self, ctx: Context, settings):
        """The camera's question first; then, for in situ learning more than the focus that has not been learnt
        for these settings before, its cost -- minutes, where the focus alone takes seconds -- with the focus
        alone as the other answer."""
        asked = super().preflight(ctx, settings)
        m = settings.model
        if asked is not None or m.mode != "insitu" or m.learn == "blur" or not self._can_start(settings):
            return asked
        from ..calibrate import depth
        key = self._focus_key(settings)
        if depth.found(key) is not None or depth.kept(key) is not None:
            return None
        return PreflightQuestion(
            f"Learning the {LEARN_WORDS[m.learn]} in situ fits the movie's molecules in rounds before the fit: "
            f"several minutes, longer on a CPU.  It is kept for these settings, so it is learnt once.",
            run_label="Learn them", choices=(
                PreflightChoice("Learn the focus alone",
                                settings=replace(settings, model=replace(m, learn="blur")),
                                help="the calibration's aberrations, the focus and the blur learnt: seconds"),))

    def _focus_form(self, settings, state) -> None:
        """*focus* and its rows only for a calibration with a pupil model beside it: a bead average
        has no model to draw at another place.  *focus depth* is typed only on *typed*; on the coverslip's
        edge it shows what the last Preview or Run found for this file -- the edge, and what learning made
        of it -- if it found it."""
        from ..calibrate import depth
        m = settings.model
        drawable = self.drawable(settings)
        has = drawable is not None
        shown = has or m.focus == "typed" or m.in_situ
        drawn = shown and (m.in_situ or m.focus != "calibrated")
        state.shown["model.focus"] = shown
        state.shown["model.focus_nm"] = drawn
        state.shown["model.medium"] = drawn
        state.shown["model.sample_index"] = drawn
        state.active["model.focus_nm"] = m.focus == "typed"
        if m.focus != "typed":
            found = depth.found(self._focus_key(settings))
            hint = depth.focus_hint(m.mode, found)
            state.hints["model.focus_nm"] = (f"{hint}, found before" if found is not None
                                             else hint.replace("found from the movie", "found at Preview or Run"))
        if drawn and has:
            try:
                immersion = None
                if isinstance(drawable, str):           # the microscope's pupil, not drawn yet
                    from ..microscope_db import pupil_of
                    medium = (pupil_of(self._scope(settings)[0]) or {}).get("n_medium")
                else:
                    # recorded with the spline since November 2026 (`pupil.learnt_index`), else the model's
                    medium = depth.learnt_index(drawable)
                    immersion = depth.learnt_immersion(drawable)
                    if medium is None:
                        medium = depth.medium(depth.model_of(drawable))
                state.hints["model.medium"] = "as calibrated"
                stands = resolve("" if m.medium == "typed" else m.medium, None, medium, immersion)
                state.hints["model.sample_index"] = ("the immersion's" if stands == "matched" else
                                                     "as calibrated" if stands is None else stands)
                if medium is not None:
                    drawn = resolve(m.medium, m.sample_index, float(medium), immersion)
                    if state.notice is None and drawn != "matched" and differs(drawn, medium):
                        state.notice = Notice(mismatch_text(float(drawn), float(medium)), kind="info")
            except Exception:
                pass

    def _focus_key(self, settings) -> tuple:
        """What a focus found depends on: the movie and its range, the calibration, the sample's index,
        and -- for *auto*, which fits the movie's spots -- the detection, the fit box and the camera.  A
        Preview finds it once for these, and the Run after it uses it."""
        from ..calibrate.microscope_psf import path_for, record
        try:
            if self.psf_start(settings)[0] == MICROSCOPE:
                # the file it will be drawn into, without drawing it: the form asks with every change
                scope, em_on = self._scope(settings)
                settings = replace(settings, model=replace(settings.model,
                                                           calibration=str(path_for(record(scope), em_on))))
            else:
                settings = self.with_calibration(settings)
        except Exception:
            pass
        m, src = settings.model, settings.source

        def stamp(path):
            try:
                return (str(path), Path(path).stat().st_mtime)
            except OSError:
                return (str(path), None)
        # the mode, in the words the keys had before 2026-11-27, so that what was kept stays found
        mode = m.mode
        key = [mode, stamp(src.path), stamp(m.calibration), m.n_med()]
        if mode == "insitu" and m.learn != "blur":
            key.append({"phase": "aberrations", "apodisation": "everything"}[m.learn])
            if m.learn_order is not None:
                key.append(("order", int(m.learn_order)))
        if mode == "insitu" and holds_focus(m.focus):
            key.append(("typed", m.focus_nm))
        if mode == "auto":
            key += [src.start, src.stop, repr(settings.detection), settings.fit.roisize,
                    repr(getattr(settings, "region", None)), repr(settings.camera)]
        return tuple(key)

    @staticmethod
    def _unlearnt(settings):
        """``settings`` fitted with in situ's start as it is, at the focus learning would start from."""
        m = settings.model
        return replace(settings, model=replace(m, **m.unlearnt(),
                                               focus=m.focus if holds_focus(m.focus) else "edge"))

    def with_focus(self, ctx: Context, settings, source, camera, finder):
        """The focus on the coverslip's edge, or anything learnt, found before the fit and written in, so
        that the history and the file name what was fitted with, as the calibration on auto is named: the
        edge as the position, typed (`calibrate.depth.auto_focus`); in situ as the spline it learnt, kept
        in the configuration directory (`calibrate.depth.keep`), as the beads' focus.  Kept for the session
        (`calibrate.depth.remember`), so a Preview finds it once and the Run after it does not again; a Preview
        never learns (`_LearnsAtRun`).
        A calibration without a pupil model has nothing to draw: the edge fits it as calibrated."""
        from ..calibrate import depth
        m = settings.model
        mode = m.mode
        if mode not in ("auto", "insitu"):
            return settings
        from ..io.calibration import load_spline_calibration
        cal = load_spline_calibration(m.calibration)
        if not depth.has_model(cal):
            if mode == "auto":
                return replace(settings, model=replace(m, focus="calibrated"))
            raise ValueError("in situ starts from a pupil model, and this calibration carries none: start from one "
                             "made with the pupil (Zernike) method, or from the microscope")
        try:
            import torch  # noqa: F401 -- only asked whether it is there
        except ImportError:
            if mode == "auto":
                # the default must not stop a fit that worked before: said, and fitted as calibrated
                ctx.warn("focus on auto needs torch to draw the PSF in the sample (pip install "
                         "smappy-smlm[uipsf]): fitted as calibrated, z above the beads' focus")
                return replace(settings, model=replace(m, focus="calibrated"))
            raise ValueError("a focus in situ draws the PSF with uipsf, which needs torch: pip install "
                             "smappy-smlm[uipsf]")
        if settings.source.live:
            if mode == "auto":
                ctx.warn(LIVE_AUTO_FOCUS)
                return replace(settings, model=replace(m, focus="calibrated"))
            raise ValueError(LIVE_INSITU)
        if mode == "insitu" and not self._may_learn:
            key = self._focus_key(settings)
            if depth.found(key) is None and depth.kept(key) is None:
                ctx.report("in situ: learnt at Run; this Preview fits with what it starts from")
                return self.with_focus(ctx, self._unlearnt(settings), source, camera, finder)
        found = self.found_focus(ctx, settings, source, camera, finder, cal)
        if mode == "auto":
            return replace(settings, model=replace(m, focus="typed", focus_nm=round(found.focus_nm, 1)))
        from ..calibrate.microscope_psf import is_theory
        if (found.fallback or m.learn == "blur") and is_theory(cal):
            # allowed, but what is left has seen neither beads nor, for its aberrations, this movie
            ctx.warn(THEORY_LEFT)
        path = depth.kept_path(self._focus_key(settings))
        return replace(settings, model=replace(m, **m.fitted_with(path), focus="calibrated",
                                               focus_nm=round(found.focus_nm, 1)))

    def focus_plots(self, settings, camera) -> dict:
        from ..calibrate import depth
        if settings.model.mode not in ("auto", "insitu"):
            return {}
        found = depth.found(self._focus_key(settings))
        if found is None and settings.model.in_situ:             # a Preview before the Run that learns
            found = depth.found(self._focus_key(self._unlearnt(settings)))
        return {} if found is None or found.heights is None else {"focus": focus_plot(found, settings)}

    def found_focus(self, ctx: Context, settings, source, camera, finder, cal):
        """The focus the edge or in situ finds (`calibrate.depth.AutoDepth`), from this session's or
        an earlier one's, or found now with what it does said as it goes."""
        from ..calibrate import depth
        m = settings.model
        mode = m.mode
        key = self._focus_key(settings)
        found = depth.found(key) or (depth.kept(key) if mode == "insitu" else None)
        if found is not None:
            ctx.report(f"focus {found.method}: {found.focus_nm:.0f} nm above the coverslip, as found before")
            return depth.remember(key, found)
        if mode == "auto":
            images = sample_rois(source, camera, finder, settings.fit.roisize, settings.source)
            if not len(images):
                raise ValueError("no spots found in the frames the focus is looked for in: review "
                                 "detection, or type the focus")
            images = depth.in_beads_orientation(images, cal, camera.em_on)
            found = depth.auto_focus(cal, images, m.n_med(), n_threads=settings.fit.n_threads,
                                     report=ctx.report)
            ctx.report(f"focus from the edge: {found.focus_nm:.0f} nm above the coverslip, from the lowest "
                       f"of {found.n} localizations, {len(found.passes)} passes")
        else:
            # in situ starts where the edge puts it: seconds, where its own estimate takes minutes; a typed
            # focus is held where it was typed
            hold = holds_focus(m.focus)
            start = m.focus_nm if hold else None
            if not hold:
                try:
                    start = self.found_focus(ctx, self._unlearnt(settings), source, camera, finder,
                                             cal).focus_nm
                except ValueError:
                    pass
            found = depth.insitu_focus(cal, [settings.source.path], camera, m.n_med(), start,
                                       progress=ctx.report, cancel=ctx.stop, learn=m.learn, hold_focus=hold,
                                       order=m.learn_order)
            if start is not None and not hold:
                found.edge_nm = start
            if depth.keep(key, found) is None:
                raise ValueError("the focus learnt in situ could not be kept for the fit: see the "
                                 "configuration directory's sample_depth folder")
            learnt = ("" if m.learn == "blur" or found.fallback else f", the {LEARN_WORDS[m.learn]} learnt")
            ctx.report(f"focus in situ: {found.focus_nm:.0f} nm above the coverslip, blur "
                       f"{found.blur_nm:.0f} nm{learnt}, from {found.n} molecules")
        for note in found.notes:
            ctx.report(f"focus {found.method}: {note}")
        for message in found.messages:
            ctx.warn(f"focus {found.method}: {message}")
        return depth.remember(key, found)


def focus_plot(found, settings):
    """The heights the focus was found from, the coverslip at 0 and the plane in focus marked: a
    Preview's figure for *focus* on *auto* or *in situ*."""
    def draw(ax) -> None:
        h = np.asarray(found.heights, float)
        h = h[np.isfinite(h)]
        if len(h):
            low, high = np.quantile(h, [0.001, 0.999])
            ax.hist(h, bins=np.arange(min(low, -50.0), high + 25.0, 25.0), color="#4c72b0")
        ax.axvline(0.0, color="black", lw=1.5, label="coverslip")
        spline = getattr(found, "spline", None)
        record = ((spline.parameters or {}).get("sample_depth") or {}) if spline is not None else {}
        focus_height = record.get("in_focus_height_nm")
        if focus_height is None and found.method == "auto":
            from ..calibrate.depth import at_depth, in_focus
            from ..io.calibration import load_spline_calibration
            try:
                focus_height = in_focus(at_depth(load_spline_calibration(settings.model.calibration),
                                                 found.focus_nm, settings.model.n_med()))
            except Exception:
                focus_height = None
        if focus_height is not None:
            ax.axvline(focus_height, color="#c44e52", ls="--", lw=1.2, label="plane in focus")
        title = f"focus {found.method}: {found.focus_nm:.0f} nm"
        if found.blur_nm is not None:
            title += f", blur {found.blur_nm:.0f} nm"
        ax.set(xlabel="height above the coverslip (nm)", ylabel="localizations", title=title)
        ax.legend(frameon=False, fontsize=8)
    return draw


def channel_photons(frames, camera, settings, source) -> np.ndarray:
    """A `channels.ChannelSource`'s block (n, C, h, w) in photons, as the run reads it: with
    *per-pixel noise*, each pixel's own offset off, the map cut into the channels as the frames
    are (`scmos.for_layout`)."""
    from ..camera import to_photons
    if getattr(settings.fit, "per_pixel_noise", False):
        from ..scmos import for_layout
        noise = for_layout(camera, source.layout, source.base.shape[-2:])
        return noise.to_photons(frames, camera.adu_to_photons)
    return to_photons(frames, camera) / camera.excess_noise


class OneChannel:
    """A `channels.ChannelSource` read as one of its channels alone, (n, h, w): what `sample_rois` cuts spots from
    for a two-channel fitter's focus on *auto* (`DualSplineFit.with_focus`)."""

    def __init__(self, source, channel: int = 0):
        self.source, self.channel = source, channel
        self.n_frames = source.n_frames

    def frames(self, chunk: int = 100, start: int = 0, stop: Optional[int] = None):
        for first, block in self.source.frames(chunk=chunk, start=start, stop=stop):
            w, h = self.source.layout.sizes[self.channel]
            yield first, np.ascontiguousarray(block[:, self.channel, :h, :w])


#: the focus is found from the second channel where its spots hold this many times the main channel's light
BRIGHTER = 1.5


def spot_light(images: np.ndarray) -> float:
    """The median light of ``images`` [N, h, w], photons: each summed above the median of its border."""
    if not len(images):
        return 0.0
    border = np.ones(images.shape[1:], bool)
    border[1:-1, 1:-1] = False
    return float(np.median((images - np.median(images[:, border], 1)[:, None, None]).sum((1, 2))))


def sample_rois(source, camera, finder, roisize: int, src) -> np.ndarray:
    """The spots of `AUTO_FOCUS_BLOCKS` blocks of frames spread over the source's range, as the fit
    cuts them: photons with the read noise's variance added (`pipeline.with_readout`)."""
    from ..camera import to_photons
    from ..fit_rois import cut_rois
    from ..pipeline import with_readout
    stop = min(src.stop, source.n_frames) if src.stop else source.n_frames
    length = max(stop - src.start, 0)
    block = min(AUTO_FOCUS_BLOCK_FRAMES, length)
    if block == 0:
        return np.zeros((0, roisize, roisize), np.float32)
    starts = []
    for first in np.linspace(src.start, stop - block, AUTO_FOCUS_BLOCKS).astype(int):
        if not starts or first >= starts[-1] + block:        # a short movie is read once, not twice
            starts.append(int(first))
    parts = []
    for first in starts:
        frames = np.concatenate([b for _, b in source.frames(chunk=block, start=int(first),
                                                              stop=int(first) + block)])
        photons = to_photons(frames, camera) / camera.excess_noise
        candidates, _ = finder(photons, first_frame=int(first))
        parts.append(cut_rois(photons, candidates, roisize, first_frame=int(first)).images)
    images = np.concatenate(parts) if parts else np.zeros((0, roisize, roisize), np.float32)
    return with_readout(images, camera.readout_variance)


class _TwoChannelFit(_FitPlugin):
    """What both two-channel fitters share: one emitter, both halves.

    On the channel layer (`channels`, docs/4pi.md §9): the registration's
    halves are cut into two channel images, each searched with its own
    cutoff, the peaks paired (`multichannel.paired_candidates`); each pair
    gets a ROI in both channels and is fitted at once with the parameters the
    form links (`multichannel.MultiChannelEngine`).  The two differ
    only in where the registration comes from -- a dual-colour bead
    calibration, which brings the two PSFs with it, or a transformation alone
    -- so that is all each of them says (`read_registration`).

    The registration is read once per run or preview and handed to the
    channel layout, the model and the photon factors, which would each read
    the file otherwise.  It is kept with the path
    it came from, so that a preview with another file chosen meanwhile never
    gets a run's.
    """

    _loaded = None             # (path, registration) of the run in progress
    _active_move = None        # the channel move's change over time the run in progress follows (`channel_move`)
    _used = None               # the registration it fits with, the correction composed (`_with_move`)
    _moves: dict = {}          # measured moves by their key (`measure_move`), shared by the previews and runs
    two_channel = True
    channel_part = "two"

    def registration_path(self, settings) -> str:
        raise NotImplementedError

    # ----------------------------------------------------------- the channel move (gui-plan §4b)
    def channel_move(self, settings, report=lambda text: None):
        """``(ChannelMove or None, the measurement's data or None)`` the part asks for: none, typed, or
        measured -- from this instance's or the movie's cache (`channel_move.cached`), else now."""
        from ..channel_move import ChannelMove
        m = move_of(settings.model.registration)
        if m.move == "typed":
            move = ChannelMove.typed(m.columns, m.rows)
            return (None if move.is_zero() else move), None
        if m.move != "measured":
            return None, None
        key = self.move_key(settings)
        if key in self._moves:
            return self._moves[key]
        from .. import channel_move as cm
        found = cm.cached(settings.source.path, key)
        if found is not None:
            self._moves[key] = (found, None)
            return found, None
        try:
            move, data = self.measure_move(settings, report)
        except ValueError as error:
            # too few pairs, nothing fitted: the fit goes on with the registration as it is, and says so
            report(f"the channel move was not measured -- {error}; fitting with the registration as it is")
            self._moves[key] = (None, {"failed": str(error)})
            return None, {"failed": str(error)}
        cm.keep(settings.source.path, key, move)
        self._moves[key] = (move, data)
        return move, data

    def move_key(self, settings) -> str:
        """What the measurement depends on: the movie, the registration and the settings it runs with."""
        from ..channel_move import cache_key
        what = {"fitter": type(self).__name__, "move": asdict(move_of(settings.model.registration)), "model": asdict(settings.model),
                "detection": asdict(settings.detection) if hasattr(settings, "detection") else None,
                "frames": [settings.source.start, settings.source.stop], "camera": asdict(settings.camera),
                "channels": asdict(settings.channels) if hasattr(settings, "channels") else None}
        return cache_key(settings.source.path, self.registration_path(settings), what)

    def measure_move(self, settings, report=lambda text: None):
        """The channel move from this movie (`smappy.channel_move`): a vote of the two channels' peaks for
        the start, then the fit with x and y free per channel on blocks spread over the movie, its pairs'
        shifts combined -- constant, or over time.  Returns ``(ChannelMove, data for the figure)``."""
        from .. import channel_move as cm
        from ..detect import Candidates
        from ..locs import concat
        from ..multichannel import MultiChannelEngine
        from ..pipeline import drive
        m = move_of(settings.model.registration)
        source = self.open_source(settings)
        layout = source.layout
        camera = self._camera(settings)
        if camera is None:
            raise ValueError(f"could not read the camera from {settings.source.path}")
        camera.require("conversion", "offset")
        finder = self.finder(settings, camera)
        src = settings.source
        n = source.n_frames
        stop = min(src.stop, n) if src.stop else n
        length = max(int(m.block_frames), 1)
        starts = np.unique(np.linspace(src.start, max(stop - length, src.start), max(int(m.blocks), 1)).astype(int))
        # the start: each channel's peaks, voted on
        report("channel move: the channels' peaks")
        found = [[], []]
        for first in starts:
            for at, block in source.frames(chunk=length, start=int(first), stop=int(min(first + length, stop))):
                channels = channel_photons(block, camera, settings, source)
                for c, (w, h) in enumerate(layout.sizes):
                    found[c].append(finder(np.ascontiguousarray(channels[:, c, :h, :w]), first_frame=int(at))[0])

        def joined(parts):
            return Candidates(*(np.concatenate([getattr(p, f) for p in parts]) for f in ("frame", "x", "y", "value")))
        coarse, strength = cm.vote(joined(found[0]), joined(found[1]), layout)
        base = cm.ChannelMove(coarse[None], None, {"how": "vote"})
        # the fit, x and y free per channel, partners where the vote puts them
        report(f"channel move: about {coarse[1]:+.1f} rows, {coarse[0]:+.1f} columns by the peaks; fitting "
               f"{len(starts)} blocks with x, y free per channel")
        free = replace(settings, model=replace(settings.model, link_xy=False))
        engine = MultiChannelEngine(camera, finder, self.model(free, camera), layout, settings.fit,
                                    base.layer_drift(layout), detection="pairs",
                                    photon_factors=self.photon_factors(settings), frame_shape=source.base.shape[-2:])
        parts = []
        for first in starts:
            drive(engine, source.frames(chunk=length, start=int(first), stop=int(min(first + length, stop))),
                  sink=parts.append)
        parts = [p for p in parts if p is not None and len(p)]
        if not parts:
            raise ValueError("channel move: nothing was fitted in the blocks")
        locs = concat(parts)
        if "dx_nm_ch1" not in locs:
            raise ValueError("channel move: the fit gave no second-channel positions")
        # the better half by their lateral error, as Spline 4Pi's channel drift takes them
        err = np.asarray(locs["xy_err_nm"] if "xy_err_nm" in locs else locs["x_err_nm"], float)
        good = np.isfinite(err) & (err <= np.nanmedian(err))
        sizes, _ = camera.pixelsize_nm_or_default
        frame, shift, perr = cm.pair_shifts(locs[good], layout, sizes, base)
        if len(frame) < cm.MIN_PAIRS:
            raise ValueError(f"channel move: {len(frame)} well-fitted pairs, too few to measure it by; "
                             f"type the move, or fit more frames (blocks)")
        record = {"how": "measured", "vote_px": coarse.tolist(), "vote_strength": round(strength, 1),
                  "blocks": len(starts), "block_frames": length}
        z_all = np.asarray(locs["z_nm"], float)[good][cm.usable(locs[good])] if "z_nm" in locs else None
        linear = centre = None
        if m.learn == "affine":
            # where each pair's partner lies, its shift regressed on that, z a term of its own
            pos = cm.partner_positions(locs[good], layout, sizes, camera.roi_offset)[cm.usable(locs[good])]
            linear, centre, _, k, se_l, _ = cm.fit_affine(pos, shift, perr, z_all)
            shift = shift - (pos - centre) @ linear.T
            rot, scale = cm.rotation_scale(linear)
            record.update(rotation_mrad=round(rot * 1e3, 4), scale_ppm=round(scale * 1e6, 1),
                          linear_se=np.round(se_l, 6).tolist(), z_slope_px_per_um=np.round(k * 1e3, 4).tolist())
        if not m.over_time:
            # a constant move hides one that changes over the movie: each block's own, said when they spread more than
            # a quarter pixel.  Only the channels' move against each other: the sample's drift is the same in both
            block = np.searchsorted(starts, frame, side="right") - 1
            means = [np.median(shift[block == b], 0) for b in np.unique(block) if (block == b).sum() >= cm.MIN_PAIRS]
            if len(means) > 1:
                spread = float(np.max(np.ptp(np.asarray(means), 0)))
                if spread > cm.DRIFT_WARN_PX:
                    record["drift_px"] = round(spread, 3)
        if m.over_time:
            grid, curve, kept = cm.over_time(frame, shift, perr, float(starts[0]), float(min(starts[-1] + length, stop)))
            _, se, _ = cm.constant(shift, perr)
            move = cm.ChannelMove(curve, grid, {**record, "pairs": kept, "error_px": float(np.nanmax(se))},
                                  linear, centre)
        else:
            mean, se, kept = cm.constant(shift, perr)
            move = cm.ChannelMove(mean[None], None, {**record, "pairs": kept, "error_px": float(np.nanmax(se))},
                                  linear, centre)
        report(f"channel move: {move.line()}")
        return move, {"frame": frame, "shift": shift, "z_nm": z_all}

    def registration_record(self, settings, move) -> dict:
        """What the table keeps of the registration it was fitted with: the transformation used (the second
        channel's chip pixels onto the main's, the correction composed), where it came from, and the move."""
        used = self._used_last
        reg = settings.model.registration
        out = {"from": ("measured from this movie" if from_movie(settings)
                        else reg.path or getattr(settings.model, "calibration", "") or "")}
        if used is not None:
            out["transformation"] = np.asarray(used.transformation, float).tolist()
        if move is not None:
            out["channel_move"] = move.to_dict()
            if move.over_time:
                out["transformation_is"] = "at the move's mean; the channel move's curve about it frame by frame"
        return out

    _used_last = None

    def _with_move(self, settings, call, report=lambda text: None):
        """``call()`` with the channel move the part asks for in force; ``(result, move, data)``."""
        from .. import channel_move as cm
        move, data = self.channel_move(settings, report)
        loaded = self._loaded
        self._active_move, self._used = move, None
        if move is not None and loaded is not None:
            # the correction composed with the registration: the channel layout the fit cuts -- and records in
            # its table -- is the one it used.  A move over time keeps its change about the mean as the layer's
            # drift, frame by frame
            used = cm.corrected(loaded[1], move)
            self._loaded = (loaded[0], used)
            self._used = used
            self._active_move = (cm.ChannelMove(np.asarray(move.offsets, float) - move.mean, move.frames)
                                 if move.over_time else None)
        self._used_last = self._used if self._used is not None else (loaded[1] if loaded is not None else None)
        try:
            return call(), move, data
        finally:
            self._active_move = None
            self._loaded = loaded

    def read_registration(self, settings):
        raise NotImplementedError

    def measure(self, ctx: Context, settings):
        """A registration measured from the movie before the fit, or None."""
        found = self.measured(ctx, settings)
        return None if found is None else found.transform

    def measured(self, ctx: Context, settings, save: bool = False):
        """The `RegistrationResult` measured from this movie when *measure / calibrate from this
        movie* is ticked, else None: kept, so a preview pays for it once and the run that follows
        fits with the very registration the preview showed (`_calibrate`)."""
        if not from_movie(settings):
            return None
        return self._calibrate(ctx, settings, save=save)

    def registration(self, settings):
        """The registration: the one this run read, or off disk."""
        loaded = self._loaded
        if loaded is not None and loaded[0] == self.registration_path(settings):
            return loaded[1]
        return self.read_registration(settings)

    def _reading_once(self, settings, call, measured=None):
        """``call()`` with the registration read once beforehand.

        A file that cannot be read is not an error here: the steps that need
        it then try themselves and fail as they did, so a preview still draws
        the candidates and says why it could not fit them.
        """
        key = self.registration_path(settings)
        if measured is not None:
            self._loaded = (key, measured)
        else:
            try:
                self._loaded = (key, self.read_registration(settings))
            except Exception:
                self._loaded = None
        try:
            return call()
        finally:
            self._loaded = None

    def fitted_geometry(self, settings) -> Optional[dict]:
        """The split the fit reads when it is not the *channels* part's: the registration file's
        geometry, or None when the registration is measured from this movie with the part."""
        if from_movie(settings):
            return None
        return self._read_geometry(settings) or _geometry_of(settings.model.registration.path,
                                                             settings.model.registration.load)

    def _read_geometry(self, settings) -> Optional[dict]:
        """The geometry of the registration this run has read already (`_reading_once`), else None:
        a run reads its file once."""
        loaded = self._loaded
        if loaded is not None and loaded[0] == self.registration_path(settings):
            return dict(loaded[1].geometry)
        return None

    def arrangement_conflict(self, settings) -> Optional[str]:
        """A line when the *channels* part, chosen by hand, says another split than the file the fit
        reads its channels from, else None.

        A two-colour fit cuts the chip where its registration says (`channel_layout`), so a layout
        chosen by hand that disagrees is not used -- and was not said to be: a customer chose
        right-left and saw the fit read up-down (2026-11).  Said, not refused: the file's split
        is the one its registration was measured on, and fitting with another would pair the
        wrong spots."""
        asked = settings.channels
        by_hand = {k: v for k, v in (("layout", asked.layout), ("main", asked.main_channel))
                   if v != "microscope"}
        if not by_hand:
            return None
        try:
            geometry = self.fitted_geometry(settings) or {}
        except Exception:
            return None                      # no file yet, or unreadable: said elsewhere
        layout, main = geometry.get("layout"), geometry.get("main_channel")
        if ("layout" not in by_hand or layout is None or layout == asked.layout) and (
                "main" not in by_hand or main is None or main == asked.main_channel):
            return None
        said = ", ".join(bit for bit in (layout, main and f"main {main}") if bit)
        chosen = ", ".join(bit for bit in (by_hand.get("layout"),
                                           "main" in by_hand and f"main {by_hand['main']}") if bit)
        return (f"the {self.geometry_source} splits the chip {said}, and the fit reads it so; "
                f"the channels part's {chosen} is not used")

    #: what `fitted_geometry` comes from, in the conflict's words
    geometry_source = "registration file"

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        state = super().describe(ctx, settings)
        if move_of(settings.model.registration).move == "measured" and settings.source.path:
            # a move measured before says what it found, under the part's own name
            try:
                from ..channel_move import cached
                found = cached(settings.source.path, self.move_key(settings))
            except Exception:
                found = None
            if found is not None:
                state.hints["model.registration.over_time" if from_movie(settings)
                            else "model.registration.move"] = found.line()
        if state.notice is None:
            try:
                conflict = self.arrangement_conflict(settings)
            except Exception:
                conflict = None
            if conflict:
                state.notice = Notice(conflict)
        return state

    def run(self, ctx: Context, settings) -> Result:
        settings = self.with_calibration(settings, ctx)
        found = self.measured(ctx, settings, save=True)
        measured = None if found is None else found.transform

        def fit():
            conflict = self.arrangement_conflict(settings)
            if conflict:
                ctx.warn(conflict)
            return self._with_move(settings, lambda: super(_TwoChannelFit, self).run(ctx, settings), ctx.report)
        result, move, data = self._reading_once(settings, fit, measured)
        if found is not None:
            # a tab of the result, never a window of its own: a run without a GUI shows nothing
            from .registration import registration_plot
            result.plots = {"channel registration": registration_plot(found), **result.plots}
        if move is not None:
            result.text = f"{result.text}\n{move.line()}"
            result.data["channel_move"] = move.to_dict()
            if result.locs is not None:
                result.locs.metadata["channel_move"] = move.to_dict()
        if result.locs is not None:
            result.locs.metadata["registration_used"] = self.registration_record(settings, move)
            if data is not None:
                from ..channel_move import draw
                result.plots = {"channel move": draw(move, data), **result.plots}
        return result

    # ------------------------------------------------------------ calibrate
    def _calibrate(self, ctx: Context, settings, save: bool = True):
        """The registration measured from the movie, a `RegistrationResult`; saved beside the output
        when ``save`` and *save it* say so.

        Measured once per movie and the settings it depends on (`_measuring_key`), and kept: it
        fits up to thousands of frames, so a preview that measured it is not to be followed by a
        run -- or a second preview at another frame -- that measures it again."""
        key = self._map_key(settings)
        found = _MEASURED.get(key) if key is not None else None
        if found is None:
            found = self._measure_registration(ctx, settings)
            if key is not None:
                _MEASURED.clear()             # one movie's at a time: it holds every pair
                _MEASURED[key] = found
        else:
            ctx.report("the channel transformation as measured before, for these settings")
        if save and settings.model.registration.save_calibration:
            src = settings.source
            out = settings.output.resolve(src.path)
            if out is None:
                # saving the localizations is off, but the transformation was
                # still asked for: it belongs beside the movie it describes,
                # not in whatever directory the process happens to be in
                out = default_output_path(src.path)
            path = out.with_name(out.name.rsplit(".", 1)[0] + "_2ct.h5")
            found.save(path, overwrite=True)
            ctx.report(f"transformation saved to {path}")
        p = found.transform.parameters
        ctx.report(f"registered on {p['n_inliers']:,} pairs, residual "
                   f"dx {p['residual_dx_px']:.3f} px, dy {p['residual_dy_px']:.3f} px")
        return found

    def _measure_registration(self, ctx: Context, settings):
        """Fit frames spread over the movie plainly and register the pairs.

        Deliberately the *same* detection and camera settings as the real fit:
        the registration has to describe the peaks the fit will go on to pair,
        and a threshold set here and not there would register on a different
        population than it serves.
        """
        from ..calibrate.transform import register_channels

        from ..locs import concat

        src = settings.source
        source = _open(replace(src, live=False), watch=False)
        camera = settings.camera.resolve(source)
        # how the chip is split: the *channels* part's -- the microscope's, or chosen -- never
        # detected
        from ..calibrate.dual import resolve_arrangement
        channels = replace(settings.channels, split="two channels")
        told = resolve_arrangement(channels, getattr(camera, "microscope", None))
        chip = channels.chip_layout(camera, source.shape[-2:])
        ctx.report(f"the chip split {told.layout}, the main channel "
                   f"{told.main_channel}"
                   + ("" if settings.channels.layout != "microscope"
                      else f", as {camera.microscope.get('name')}'s entry says"))
        last = min(src.stop, source.n_frames) if src.stop else source.n_frames
        blocks = calibration_blocks(src.start, last,
                                    settings.model.registration.calibrate_frames,
                                    settings.model.registration.calibrate_blocks,
                                    settings.model.registration.calibrate_skip)
        ctx.report("calibrating the channel transformation")

        # a context of its own: the calibration pass must not push its blocks
        # into the live view the real fit is about to draw into
        quiet = Context(progress=lambda _: None)
        want = int(settings.model.registration.calibrate_locs)

        fitter = self._pass_fitter(settings)

        def fit_range(start, stop):
            # the two channels each detected and fitted on its own, with its own threshold --
            # what lets a dim channel be detected at all -- as a 1C fit on *two channels* does
            plain = GaussianFitSettings(
                source=replace(src, start=start, stop=stop, live=False),
                camera=settings.camera, channels=channels, detection=settings.detection,
                model=GaussianModelSettings(sigma=self._start_sigma(settings)),
                fit=settings.fit,
                output=OutputSettings(save=False, raw_frames=0))
            return fitter.run(quiet, plain).locs

        # One small block first, only to find out how dense this sample is.
        # Stopping early once the count is reached would be the obvious thing
        # and is wrong: on a bright dataset the very first block satisfies it,
        # and the frames then all come from one place -- which is exactly the
        # spreading this went to the trouble of arranging.  So the probe sets
        # how *many* frames are needed, and they are spread regardless.
        probe_start, probe_stop = blocks[0][0], min(blocks[0][0] + 100, last)
        probe = fit_range(probe_start, probe_stop)
        rate = (_dim_channel_count([probe])
                / max(probe_stop - probe_start, 1)) if probe is not None else 0
        if rate > 0:
            needed = int(min(max(want / rate, 100),
                             settings.model.registration.calibrate_frames))
            blocks = calibration_blocks(src.start, last, needed,
                                        settings.model.registration.calibrate_blocks,
                                        settings.model.registration.calibrate_skip)
        ctx.report(f"{rate:.0f} localizations per frame in the dimmer channel: "
                   f"taking {sum(b - a for a, b in blocks):,} frames in "
                   f"{len(blocks)} block(s) between {blocks[0][0]:,} and "
                   f"{blocks[-1][1]:,}")

        parts, used = [], 0
        for start, stop in blocks:
            part = fit_range(start, stop)
            used += stop - start
            if part is not None and len(part):
                parts.append(part)
        dim = _dim_channel_count(parts) if parts else 0
        if not parts:
            raise ValueError("the calibration pass found no localizations; check "
                             "the detection cutoff")
        locs = concat(parts) if len(parts) > 1 else parts[0]
        enough = "" if dim >= want else f" -- wanted {want:,}, the movie ran out"
        ctx.report(f"registering {len(locs):,} localizations from {used:,} frames "
                   f"({dim:,} in the dimmer channel{enough})")
        # in chip pixels, which the table records the size of
        from ..locs import in_pixels
        x, y = in_pixels(locs, "x_pix", "y_pix")
        result = register_channels(
            x, y, np.asarray(locs["frame"]), np.asarray(locs["camera_channel"]), chip,
            source.shape[-2:], camera.roi, settings=settings.model.registration.measure,
            progress=ctx.report, arrangement=told,
            precision=(in_pixels(locs, "xy_err_pix")
                       if "xy_err_nm" in locs else None))
        return result

    def _start_sigma(self, settings) -> float:
        """The Gaussian width the calibration pass's plain fit starts from, px."""
        return 1.3

    def _pass_fitter(self, settings) -> "_FitPlugin":
        """What fits the calibration pass's frames, each channel on its own: a free-width Gaussian, for a
        fitter that has no PSF of its channels."""
        return GaussianFit()

    def _map_key(self, settings) -> Optional[str]:
        """What a map measured from this movie is kept under (`_measuring_key`)."""
        return _measuring_key(settings, self._start_sigma(settings))

    # ----------------------------------------------------------- the channel layer
    def channel_layout(self, settings, base, camera: Optional[CameraMetadata] = None):
        """The two channels on this movie's frames (`calibrate.dual.ChannelTransform.layout`): the
        registration's halves on the chip, put on the movie's camera ROI, which may cut into them -- a
        calibration from one ROI applies to a movie from another, its pixels keeping their place in
        the halves (`ChannelLayout.on_camera`)."""
        import warnings
        registration = self.registration(settings)
        geometry = registration.geometry
        shape = tuple(base.shape[-2:])
        if geometry.get("coordinate_system") == "roi-local":
            if shape != tuple(geometry["image_shape"]):
                raise ValueError("ROI-local calibration requires the original bead image dimensions")
            roi = (0, 0)
        elif camera is None or camera.roi is None:
            warnings.warn("the movie has no camera ROI: a full-chip transformation is applied as if "
                          "the frames began at the chip's corner", stacklevel=2)
            roi = (0, 0)
        else:
            roi = camera.roi_offset
        return registration.layout().on_camera(roi, shape, cut_into=True)

    def open_source(self, settings, watch: bool = False, stop_event=None):
        """The movie read as its two channels (`channels.ChannelSource`): from here on nothing sees
        the halves of the chip."""
        from ..channels import ChannelSource
        base = _open(settings.source, watch=watch, stop_event=stop_event)
        camera = self._camera(settings)
        return ChannelSource.wrap(base, self.channel_layout(settings, base, camera))

    def watch_blocks(self, source, path, **options):
        return source.watch(**options)

    def layer_layout(self, settings):
        return self.open_source(settings).layout

    def region_finder(self, settings, camera: Optional[CameraMetadata] = None):
        # each channel is searched alone; the region, drawn on either channel and copied onto the
        # other, picks among the pairs at the main channel's place (`engine`)
        return self.finder(settings, camera)

    def photon_factors(self, settings) -> tuple:
        """The link's photon factor per channel (`multichannel.build_link`): the splitter's photon
        ratio over the split the secondary's PSF already carries -- one, for a spline pair and no
        ratio given; for a registration alone the beads' measured ratio, or one.

        A dual bead calibration's secondary spline carries the beads' split (`psf.photon_scales`):
        multiplying by the ratio again counted it twice.  The beads' measured ratio is the fallback
        only for a registration alone, which has no PSF to carry one; it reads a few per cent high
        against the splines' (0.274 for 0.252 at a fifth of the light)."""
        registration = self.registration(settings)
        ratio = settings.model.photon_ratio
        scale = 1.0
        if hasattr(registration, "secondary"):
            from ..psf import photon_scales
            scale = float(photon_scales(registration.layer_splines())[1])
            if ratio is None:
                ratio = scale
        if ratio is None:
            ratio = registration.parameters.get("secondary_main_brightness_ratio", 1.0)
        return (1.0, float(ratio) / scale)

    def engine(self, settings, camera, finder, model, source=None):
        from ..multichannel import MultiChannelEngine
        source = source if source is not None else self.open_source(settings)
        region = getattr(settings, "region", None)
        select = None
        if region is not None and region.active():
            # drawn on the frame, as for a whole-chip fit, on either channel and copied onto the
            # other (`channel_region`); the pairs are in channel 0's own pixels
            shapes, layout = channel_region(region.shapes, source.layout), source.layout

            def select(x, y):
                on = layout.on_frame(0, np.c_[x, y])
                return in_region(on[:, 0], on[:, 1], shapes)
        move = self._active_move
        drift = None if move is None else move.layer_drift(source.layout)
        return MultiChannelEngine(camera, finder, model, source.layout, settings.fit, drift,
                                  detection="pairs", photon_factors=self.photon_factors(settings),
                                  select=select, frame_shape=source.base.shape[-2:])

    def preview(self, ctx: Context, settings, frame: int = 0) -> Result:
        """`_layer_preview`; with the registration's *from this movie* ticked, on the registration measured
        from it, whose figures are a tab beside the frame's -- the check that it worked before a
        long fit is started on it.  The first preview pays for the measurement, the next ones
        and the run reuse it while the settings it depends on stay (`_calibrate`)."""
        try:
            settings = self.with_calibration(settings)
        except ValueError:
            pass
        found, failed = None, ""
        if from_movie(settings):
            try:
                found = self.measured(ctx, settings)
            except Exception as error:
                failed = str(error) or type(error).__name__
        measured = None if found is None else found.transform
        move_failed = ""

        def previewed():
            nonlocal move_failed
            try:
                return self._with_move(settings, lambda: self._layer_preview(ctx, settings, frame), ctx.report)
            except Exception as error:
                if move_of(settings.model.registration).move != "measured":
                    raise
                move_failed = str(error) or type(error).__name__
                return self._layer_preview(ctx, settings, frame), None, None
        result, move, data = self._reading_once(settings, previewed, measured)
        if move is not None:
            result.text = f"{result.text}\n{move.line()}"
            result.data["channel_move"] = move
            if move_of(settings.model.registration).move == "measured":
                from ..channel_move import draw
                result.plots = {**result.plots, "channel move": draw(move, data)}
        elif move_failed:
            result.text = f"{result.text}\nmeasuring the channel move failed -- {move_failed}"
        if found is not None:
            from .registration import CalibrateChannelTransform, registration_plot
            result.text = (f"{result.text}\nmeasured from the movie: "
                           f"{CalibrateChannelTransform._summary(found, None)}")
            result.plots = {**result.plots, "channel registration": registration_plot(found)}
            result.data["registration"] = found
        elif failed:
            result.text = f"{result.text}\nmeasuring the transformation failed -- {failed}"
        return result

    def _layer_preview(self, ctx: Context, settings, frame: int) -> Result:
        """One frame: each channel with the molecules found in it, with its own cutoff; on the frame
        -- both channels where they lie on the chip, where a fit region is drawn on either, as for
        a whole-chip fit -- the second channel's peaks put on the first by the registration, the cheapest check of it there
        is; and the fitted positions in both.  Without a registration, the frame as the camera
        wrote it."""
        from . import ShapeEdit
        src = settings.source
        if not src.path:
            raise ValueError("choose a source file")
        try:
            source = self.open_source(settings)
        except Exception as error:
            return self._frame_preview(ctx, settings, frame, unfitted=f"the channels not cut: {error}")
        layout = source.layout
        index = preview_index(ctx, frame, source.n_frames)
        camera = self._camera(settings)
        if camera is None:
            raise ValueError(f"could not read the camera from {src.path}")
        camera.require("conversion", "offset")
        raw = source.frame(index)
        channels = channel_photons(raw[None], camera, settings, source)
        finder = self.finder(settings, camera)
        found, cutoffs = [], []
        for c, (w, h) in enumerate(layout.sizes):
            candidates, filtered = finder(np.ascontiguousarray(channels[:, c, :h, :w]), first_frame=index)
            found.append(candidates)
            cutoffs.append(float(np.max(finder.cutoffs(filtered)[0])))
        # the main panel draws channel 1 where it lies on the frame, as the fit region is drawn
        own = layout.to_reference(1, np.c_[found[1].x, found[1].y].astype(float))
        projected = layout.on_frame(0, own)
        found_on_frame = layout.on_frame(0, np.c_[found[0].x, found[0].y].astype(float))
        found_1_on_frame = layout.on_frame(1, np.c_[found[1].x, found[1].y].astype(float))
        frame_h, frame_w = source.base.shape[-2:]
        text = (f"frame {index}: " + ", ".join(f"{len(f)} in channel {c + 1} (cutoff {k:.3g})"
                                                for c, (f, k) in enumerate(zip(found, cutoffs))))
        fitted, trouble = None, ""
        try:
            model = self.model(settings, camera)
            engine = self.engine(settings, camera, finder, model, source)
            engine.push(raw[None], index)
            fitted = engine.flush()
            text += (f"; {engine.stats['matched']} paired, {0 if fitted is None else len(fitted)} fitted"
                     + (f" ({engine.stats['duplicates']} fitted twice, kept once)"
                        if engine.stats.get("duplicates") else ""))
        except Exception as error:
            trouble = str(error)
            text += f"; not fitted -- {error}"
        problem = self.region_problem(settings, layout)
        if problem:
            text += f"; {problem}"
        (px, py), _ = camera.pixelsize_nm_or_default
        roi = np.array(camera.roi_offset, float)
        shapes = list(settings.region.shapes)

        def draw(figure):
            panels = arrange(figure, 2, (frame_h, frame_w), share=False)
            on_frame = None
            if fitted is not None and len(fitted):
                # the table is on the chip: less the ROI's corner, on the frame
                on_frame = np.c_[np.asarray(fitted["x_nm"]) / px,
                                 np.asarray(fitted["y_nm"]) / py] - roi
            for c, ax in enumerate(panels):
                w, h = layout.sizes[c]
                if c == 0:
                    # the whole frame, each channel where it lies on the chip, so that a region
                    # can be drawn on either: it is copied onto the other (`region_copies`)
                    top = max(float(np.percentile(channels[0, k, :hk, :wk], 99.8))
                              for k, (wk, hk) in enumerate(layout.sizes)) or None
                    for k, (wk, hk) in enumerate(layout.sizes):
                        ax.imshow(channels[0, k, :hk, :wk], cmap="gray", vmax=top,
                                  extent=layout.frame_extent(k))
                    ax.set_xlim(-0.5, frame_w - 0.5)
                    ax.set_ylim(frame_h - 0.5, -0.5)
                    ax.plot(found_on_frame[:, 0], found_on_frame[:, 1], "o", mfc="none",
                            color="C1", ms=8)
                    ax.plot(found_1_on_frame[:, 0], found_1_on_frame[:, 1], "o", mfc="none",
                            color="C1", ms=8)
                    ax.set_title("frame")
                else:
                    ax.imshow(channels[0, c, :h, :w], cmap="gray")
                    ax.plot(found[c].x, found[c].y, "o", mfc="none", color="C1", ms=8)
                    ax.set_title(f"channel {c + 1}")
                if on_frame is not None:
                    there = (on_frame if c == 0
                             else layout.to_channel(c, layout.from_frame(0, on_frame)))
                    ax.plot(there[:, 0], there[:, 1], "+", color="C3", ms=8)
                ax.set_xticks([])
                ax.set_yticks([])
            panels[0].plot(projected[:, 0], projected[:, 1], "x", color="C0", ms=6)
            draw_region(panels[0], shapes, layout)
        return Result(text=text, settings=settings,
                      plot=Plot(draw, panels=2, size=(7, 3.6),
                                edit=ShapeEdit("region.shapes", panel=0, shapes=shapes),
                                relayout=lambda figure: best_grid(2, figure, (frame_h, frame_w))),
                      data={"frame": index, "candidates": sum(len(f) for f in found),
                            "cutoff": tuple(cutoffs), "projected": projected,
                            "locs": fitted, "error": trouble})


@register("Localize/Spline 3D 2C")
class DualSplineFit(_LearnsAtRun, _TwoChannelFit):
    """The 3D two-channel workflow: one emitter, both halves of a split frame.

    Candidates are found in each channel and paired, each gets an ROI in both
    channels, and the pair is fitted at once with the parameters the form
    links -- SMAP's ``fit_global_dualchannel``.  Beyond x, y and z it
    yields ``ratio``, the fraction of the photons in the secondary channel,
    which is what separates the two dyes.
    """

    description = ("Detect and fit both halves of a split frame as one emitter, "
                   "sharing x, y and z: adds the photon ratio that tells the "
                   "two colours apart.")
    # 2: photons and ratio in photons, not in the beads' split; linked photons
    #    count that split once
    # 3: the PSFs normalised together; linked photons are the total
    # 4: a calibration's PSFs clipped at zero, not lifted: the background is
    #    the background (the version is the calibration's as much as the fit's)
    # 5: the camera's read noise in the likelihood; the calibration's photon
    #    shares from the light before clipping
    # 6: nm columns only; the pixel ones (`x_pix`, `dx_pix_ch1`, ...) are no
    #    longer written
    # 7: the dynamic cutoff's quantiles nearest-rank, as SMAP takes them
    # 8: a fit region drawn on one half applies to both
    # 9: on the channel layer (docs/4pi.md §9): positions in the main channel's own pixels from its
    #    corner on the chip, each channel searched alone, a box never across the seam
    # 10: *measure from this movie* with the calibration's arrangement, the vote across the seam only
    # 11: positions on the camera chip, where the main channel saw them (the ROI's corner added),
    #     as every fitter reports them; not counted from the main channel's corner
    # 12: the calibration pass a two-channel fit, its pairs one per channel, no seam measured
    # 13: a fit region on two channels a part of the sample: copied onto the other channel (`region_copies`), drawn on either
    # 14: *in the sample* on auto by default: a pupil (Zernike) dual calibration drawn for the focus found from
    #     the main channel's lowest localizations, z the height above the coverslip (`calibrate.depth`)
    # 16: a SMAP two-channel calibration's photons as photons: each half's own light at focus its share
    #     (`psf.signal_integral`), a linked N the total over both halves (Jonas, 2026-11-22)
    # 19: *map* from this movie measured with each half's spline, not a Gaussian (`_ChannelSplines`)
    # 20: in situ's molecules chosen by both channels (`insitu_dual.combined`), the coverslip's edge found in
    #     the brighter; the microscope's pupil or optics a start, without beads
    version = "20"
    cites = (Cite("10.1038/s41467-022-30719-4", "the global fit of two channels (globLoc)"),
             Cite("10.1038/nmeth.4661", "the spline PSF model and the fitter"),
             Cite("10.1038/s41592-024-02282-x", "the PSF model learnt from the data (uiPSF)",
                  when={"model.source": ("microscope", "insitu")}),
             Cite("10.1038/nmeth.2488", "the camera's noise per pixel",
                  when={"fit.per_pixel_noise": True}))
    Settings = DualSplineFitSettings
    calibration_kind = "dual"

    # ------------------------------------------------------- the microscope's PSFs, no beads
    def _split(self, settings):
        """How this file's chip is split (`calibrate.dual.split_geometry`'s form), by the *channels* part: what the
        microscope's two PSFs are drawn for."""
        from ..calibrate.dual import resolve_arrangement
        from ..calibrate.transform import _geometry
        camera = self.resolution(settings).camera_metadata()
        if camera.roi is not None:
            shape = (int(camera.roi[3]), int(camera.roi[2]))
        else:
            shape = tuple(_open(replace(settings.source, live=False), watch=False).shape[-2:])
        channels = replace(settings.channels, split="two channels")
        told = resolve_arrangement(channels, camera.microscope)
        return _geometry(channels.chip_layout(camera, shape), told, shape, camera.roi)

    def microscope_record(self, settings) -> dict:
        from ..calibrate.microscope_psf import dual_record
        split = self._split(settings)
        return dual_record(self._scope(settings)[0], split["layout"], split["main_channel"])

    def microscope_file(self, settings, rec: dict, draw: bool = True) -> Path:
        from ..calibrate.microscope_psf import dual_calibration_path, dual_path_for
        scope, em_on = self._scope(settings)
        split = self._split(settings)
        return dual_calibration_path(rec, split, em_on, scope) if draw else dual_path_for(rec, split, em_on)

    def from_microscope(self, settings, tell=lambda text: None):
        """No microscope keeps the map between its channels -- it is the splitter's, and moves: *the calibration's*
        is then the movie's."""
        m = settings.model
        if m.registration.map != "calibration":
            return settings
        tell("channel registration: from this movie, since the microscope keeps no map between its channels")
        return replace(settings, model=replace(m, registration=replace(m.registration, map="movie")))

    def _named(self, settings):
        """`with_calibration` for a key or a form: the microscope's PSFs named, never drawn."""
        try:
            if self.psf_start(settings)[0] == MICROSCOPE:
                path = self.microscope_file(settings, self.microscope_record(settings), draw=False)
                m = settings.model
                return self.from_microscope(replace(settings, model=replace(m, **m.starting(path))))
            return self.with_calibration(settings)
        except Exception:
            return settings

    def describe(self, ctx: Optional[Context], settings) -> FormState:
        state = super().describe(ctx, settings)
        try:
            self._sample_form(settings, state)
        except Exception:
            pass
        live = live_focus_notice(settings.source.live, settings.model.mode)
        if live is not None and state.shown.get("model.sample", False):
            state.notice = live
        return state

    def _focus_key(self, settings) -> tuple:
        """What a focus found on *auto* depends on: the movie and its range, the calibration, the sample's index,
        the detection, the fit box and the camera.  A Preview finds it once for these, the Run after it uses it."""
        settings = self._named(settings)
        m, src = settings.model, settings.source

        def stamp(path):
            try:
                return (str(path), Path(path).stat().st_mtime)
            except OSError:
                return (str(path), None)
        return ("2C", stamp(src.path), stamp(m.calibration), m.sample.n_med(), src.start, src.stop,
                repr(settings.detection), settings.fit.roisize, repr(getattr(settings, "region", None)),
                repr(settings.camera), repr(getattr(settings, "channels", None)))

    def _insitu_key(self, settings) -> tuple:
        """What a model learnt in situ from both channels depends on: the movie, the calibration it starts from
        and the map the molecules are paired by, the sample's index, what is learnt, whether each molecule has
        its own photon ratio (*link photons* off) and how the movie is read -- the channels, the camera.  The
        calibration on *auto* as it resolves, so that the preflight and the Run name the same."""
        settings = self._named(settings)
        m = settings.model

        def stamp(path):
            try:
                return (str(path), Path(path).stat().st_mtime)
            except OSError:
                return (str(path), None)
        return ("2C in situ", stamp(settings.source.path), stamp(m.calibration),
                # *learn* in the words before 2026-11-27, so that what was kept stays found
                stamp(registration_file(m.registration)) if m.registration.map != "movie"
                else ("movie", self._map_key(settings)),
                m.sample.n_med(), learn_word(m.learn),
                bool(m.learn_registration), bool(m.link_photons), repr(settings.camera),
                repr(getattr(settings, "channels", None))) + (
            (("typed", m.sample.focus_nm),) if holds_focus(m.sample.focus) else ()) + (
            (("order", int(m.learn_order)),) if m.learn_order is not None and learns_pupil(m.learn) else ())

    def kept_insitu(self, settings):
        """What this session or an earlier Run learnt in situ for these settings (`calibrate.depth.kept`), or None."""
        from ..calibrate import depth
        key = self._insitu_key(settings)
        return depth.found(key) or depth.kept(key, dual=True)

    def preflight(self, ctx: Context, settings):
        """The camera's question first; then, for *in situ* not learnt before for these settings, its cost --
        minutes: molecules found in both channels, a two-channel model learnt in rounds -- with the focus on
        auto as the other answer."""
        asked = super().preflight(ctx, settings)
        m = settings.model
        if asked is not None or m.mode != "insitu" or not self._can_start(settings) \
                or self.kept_insitu(settings) is not None:
            return asked
        what = f"the {LEARN_WORDS[m.learn]}"
        return PreflightQuestion(
            f"In situ learns {what} of both channels from the movie's molecules before the fit: minutes, longer "
            f"on a CPU.  It is kept for these settings, so it is learnt once.",
            run_label="Learn it", choices=(
                PreflightChoice("Fit without learning",
                                settings=self._unlearnt(settings),
                                help="the calibration's PSFs drawn at the focus -- the lowest localizations' "
                                     "edge, or typed: seconds"),))

    def _unlearnt(self, settings):
        """``settings`` fitted with in situ's start as it is, at the focus learning would start from."""
        m = settings.model
        focus = m.sample.focus if holds_focus(m.sample.focus) else "edge"
        fields = m.unlearnt()
        if fields["source"] == AUTO and settings.source.path and self.psf_start(settings)[0] == MICROSCOPE:
            fields["source"] = MICROSCOPE            # what in situ's *auto* fell back on; the fit's would not
        return replace(settings, model=replace(m, **fields, sample=replace(m.sample, focus=focus)))

    def _insitu(self, ctx: Context, settings, source, camera, finder):
        """*in situ* resolved before the fit, as Spline 3D's: the two-channel model learnt from this movie
        (`calibrate.depth.insitu_dual`), or kept from an earlier Run, written in as the calibration -- drawn at
        the focus it learnt, its registration the model's -- so that the history and the fitted file name what
        was fitted with.  A Preview never learns: it takes what a Run kept, else fits with the focus on auto.
        Where the aberrations learnt explain the molecules held out no better, the focus alone, with a warning."""
        from ..calibrate import depth
        m = settings.model
        if settings.source.live:
            raise ValueError(LIVE_INSITU)
        dual = self.registration(settings)
        if not depth.has_model(dual.main):
            raise ValueError("in situ starts from two pupils, and this calibration carries none: start from a dual "
                             "one made with the pupil (Zernike) method, or from the microscope")
        try:
            import torch  # noqa: F401 -- only asked whether it is there
        except ImportError:
            raise ValueError("in situ learns with uipsf, which needs torch: pip install smappy-smlm[uipsf]")
        key = self._insitu_key(settings)
        found = self.kept_insitu(settings)
        if found is not None:
            ctx.report(f"in situ: {found.focus_nm:.0f} nm above the coverslip, as learnt before")
        elif not self._may_learn:
            ctx.report("in situ: learnt at Run; this Preview fits without learning")
            return self.with_focus(ctx, self._unlearnt(settings), source, camera, finder)
        else:
            # in situ starts where the edge puts it: seconds, where its own estimate takes minutes; a typed
            # focus is held where it was typed
            hold = holds_focus(m.sample.focus)
            start = m.sample.focus_nm if hold else None
            if not hold:
                try:
                    start = self.with_focus(ctx, self._unlearnt(settings), source, camera,
                                            finder).model.sample.focus_nm
                except ValueError:
                    pass
            found = depth.insitu_dual(dual, [settings.source.path], camera, m.sample.n_med(), start,
                                      learn=m.learn, registration=m.learn_registration,
                                      share_per_molecule=not m.link_photons, progress=ctx.report, cancel=ctx.stop,
                                      hold_focus=hold, order=m.learn_order)
            if start is not None and not hold:
                found.edge_nm = start
            if depth.keep(key, found) is None:
                raise ValueError("the model learnt in situ could not be kept for the fit: see the configuration "
                                 "directory's sample_depth folder")
            learnt = ("" if m.learn == "blur" or found.fallback
                      else f", the {LEARN_WORDS[m.learn]} learnt")
            ctx.report(f"in situ: {found.focus_nm:.0f} nm above the coverslip, blur {found.blur_nm:.0f} nm"
                       f"{learnt}, from {found.n} molecules in both channels")
        for note in found.notes:
            ctx.report(f"in situ: {note}")
        for message in found.messages:
            ctx.warn(f"in situ: {message}")
        from ..calibrate.microscope_psf import is_theory
        if (found.fallback or m.learn == "blur") and is_theory(dual.main):
            ctx.warn(THEORY_LEFT)
        depth.remember(key, found)
        registration = m.registration
        if m.learn_registration and not found.fallback:
            # the map was learnt from the molecules: the kept calibration's, never the file it started from
            registration = replace(registration, map="calibration")
        return replace(settings, model=replace(m, **m.fitted_with(depth.kept_path(key)), registration=registration,
                                               sample=replace(m.sample, focus="calibrated",
                                                              focus_nm=round(found.focus_nm, 1))))

    def with_focus(self, ctx: Context, settings, source, camera, finder):
        """*focus* on *auto* found before the fit and written in as typed, as Spline 3D's is: from one channel --
        its spots, its spline and its pupil model drawn at depth (`calibrate.depth.auto_focus`) -- the lowest
        localizations' edge on the coverslip.  Both see the same edge, so the one that sees it well: the main
        channel, unless the other is `BRIGHTER`.  A calibration without a model, or no torch, fits as calibrated,
        said."""
        from ..calibrate import depth
        m = settings.model
        if m.mode == "insitu":
            return self._insitu(ctx, settings, source, camera, finder)
        if m.mode != "auto":
            return settings
        as_calibrated = replace(settings, model=replace(m, sample=replace(m.sample, focus="calibrated")))
        # the calibration as this run read it (`registration`, read once), the beads' splines on *auto*
        main = getattr(self.registration(settings), "main", None)
        if main is None or not depth.has_model(main):
            return as_calibrated
        try:
            import torch  # noqa: F401 -- only asked whether it is there
        except ImportError:
            ctx.warn("focus on auto needs torch to draw the PSFs in the sample (pip install smappy-smlm[uipsf]): "
                     "fitted as calibrated, z above the beads' focus")
            return as_calibrated
        if settings.source.live:
            ctx.warn(LIVE_AUTO_FOCUS)
            return as_calibrated
        key = self._focus_key(settings)
        found = depth.found(key)
        if found is not None:
            ctx.report(f"focus auto: {found.focus_nm:.0f} nm above the coverslip, as found before")
        else:
            each = [sample_rois(OneChannel(source, c), camera, settings.detection.finder(settings.fit.n_threads),
                                settings.fit.roisize, settings.source) for c in range(2)]
            if not any(len(images) for images in each):
                raise ValueError("no spots found in the frames the focus is looked for in: review detection, or "
                                 "type the focus")
            c = int(spot_light(each[1]) > BRIGHTER * spot_light(each[0]))
            # as the camera saw them, which is how the splines are kept: the layer turned a mirrored channel back
            axes = [axis for axis, flipped in zip((2, 1), source.layout.flips[c]) if flipped]
            images = np.ascontiguousarray(np.flip(each[c], axes)) if axes else each[c]
            spline = self.registration(settings).secondary if c else main
            images = depth.in_beads_orientation(images, spline, camera.em_on)
            found = depth.auto_focus(spline, images, m.sample.n_med(), n_threads=settings.fit.n_threads,
                                     report=ctx.report, learned=depth.model_of(main, channels=2), channel=c)
            ctx.report(f"focus on auto: {found.focus_nm:.0f} nm above the coverslip, from the lowest "
                       f"of {found.n} localizations in the {'second' if c else 'main'} channel, "
                       f"{len(found.passes)} passes")
            for note in found.notes:
                ctx.report(f"focus auto: {note}")
            for message in found.messages:
                ctx.warn(f"focus auto: {message}")
            depth.remember(key, found)
        return replace(settings, model=replace(m, sample=replace(m.sample, focus="typed",
                                                                  focus_nm=round(found.focus_nm, 1))))

    def focus_plots(self, settings, camera) -> dict:
        from ..calibrate import depth
        mode = settings.model.mode
        if mode not in ("auto", "insitu"):
            return {}
        found = depth.found(self._insitu_key(settings)) if mode == "insitu" else None
        if found is None:                       # the edge's: in situ's too, in a Preview before the Run that learns
            found = depth.found(self._focus_key(self._unlearnt(settings) if mode == "insitu" else settings))
        return {} if found is None or found.heights is None else {"focus": focus_plot(found, settings)}

    def _sample_form(self, settings, state) -> None:
        """*in the sample* only for a dual calibration that carries its pupil (Zernike) model
        (`calibrate.depth.sample_state`): the coverslip's edge, typed or the beads' focus, and what is learnt."""
        from ..calibrate.depth import found, sample_state
        m = settings.model
        microscope = False
        try:
            microscope = self.psf_start(settings)[0] == MICROSCOPE
            if microscope:                         # not drawn for the form's sake
                index = self.microscope_record(settings)["channels"][0]["optics"]["n_med"]
                from types import SimpleNamespace
                main = SimpleNamespace(source=None, parameters={"pupil": {"n_medium": index}})
            else:
                main = carries_model(self.with_calibration(settings).model.calibration)
        except Exception:
            main = None
        if microscope and main is not None and state.notice is None and m.registration.map == "calibration":
            state.notice = Notice("The microscope keeps no map between its two channels: it is measured from this "
                                  "movie (channel registration).", kind="info")
        mode = m.mode
        known = (found(self._focus_key(settings)) if mode == "auto" else
                 found(self._insitu_key(settings)) if mode == "insitu" else None)
        # the part as learning reads it: *learn* is the model's, above
        part = m.sample if not m.in_situ else replace(m.sample, learn=m.learn, focus=m.sample.focus
                                                      if holds_focus(m.sample.focus) else "edge")
        shown, active, hints = sample_state(main, part, prefix="model.sample.", found=known)
        shown["model.sample.learn"] = shown["model.sample.learn_order"] = False
        shown["model.sample"] = shown.pop("model.sample.focus")
        if known is not None and "model.sample.focus_nm" in hints:
            hints["model.sample.focus_nm"] += ", found before"
        state.shown.update(shown)
        state.active.update(active)
        state.hints.update(hints)
        state.shown["model.learn_registration"] = m.in_situ
        sample = settings.model.sample
        if state.notice is None and shown.get("model.sample.medium"):
            from ..calibrate.depth import index_notice
            text = index_notice(main, sample.medium, sample.sample_index)
            if text:
                state.notice = Notice(text, kind="info")

    def registration_path(self, settings) -> str:
        # the focus too: the PSFs read are drawn for it (`DualModelSettings.load`), and *auto* is resolved to a
        # typed focus after the registration was first read, which must not be kept for the fit
        sample = settings.model.sample
        drawn = f"|{sample.focus_nm}|{sample.n_med()}" if settings.model.mode == "typed" else ""
        # a map from the movie: what it was measured from, so that a move measured over it is its own
        movie = ""
        if from_movie(settings):
            import hashlib
            movie = "|movie:" + hashlib.sha1(str(self._map_key(settings)).encode()).hexdigest()[:12]
        return f"{settings.model.calibration}|{registration_file(settings.model.registration)}{drawn}{movie}"

    def read_registration(self, settings):
        """The dual-colour calibration: both PSFs, and its registration, the file's in place of it, or the one
        measured from this movie (kept by `_calibrate`; before it is measured, the calibration's -- what the
        form reads the halves from)."""
        from ..calibrate.dual import with_registration
        calibration = settings.model.load()
        if registration_file(settings.model.registration):
            return with_registration(calibration, settings.model.registration.load())
        if from_movie(settings):
            key = self._map_key(settings)
            found = _MEASURED.get(key) if key is not None else None
            if found is not None:
                return with_registration(calibration, found.transform)
        return calibration

    def _reading_once(self, settings, call, measured=None):
        # a map measured from the movie is a `ChannelTransform`: the calibration's PSFs with it
        if measured is not None and not hasattr(measured, "main"):
            from ..calibrate.dual import with_registration
            measured = with_registration(settings.model.load(), measured)
        return super()._reading_once(settings, call, measured)

    def _pass_fitter(self, settings) -> "_FitPlugin":
        """Each channel fitted with its own spline: the map is then measured between the positions the fit
        itself will find, where a Gaussian's centre sits a few nm off an asymmetric PSF's -- an offset that
        differs between the channels, so it lands in the map.  Optics in theory have no such asymmetry to add, and
        a z range that may not be the data's: plain Gaussians."""
        from ..calibrate.microscope_psf import is_theory
        calibration = settings.model.load()
        return GaussianFit() if is_theory(calibration.main) else _ChannelSplines(calibration)

    def _map_key(self, settings) -> Optional[str]:
        # the splines the pass fits with: the calibration (and its version) and the focus they are drawn for
        key = super()._map_key(settings)
        if key is None:
            return None
        path, sample = settings.model.calibration, settings.model.sample
        try:
            version = Path(path).stat().st_mtime_ns
        except (OSError, TypeError, ValueError):
            version = None
        drawn = (sample.focus_nm, sample.n_med()) if settings.model.mode == "typed" else None
        return repr((key, str(path), version, drawn))

    def _measure_registration(self, ctx: Context, settings):
        """Gaussian 2D 2C's measurement, the chip split as the calibration's PSFs were learnt -- its layout and
        main channel, which the map must keep (`calibrate.dual.with_registration`) -- whatever the *channels*
        part says."""
        try:
            geometry = settings.model.load().geometry
        except Exception:
            geometry = {}
        told = {k: geometry[k] for k in ("layout", "main_channel") if geometry.get(k)}
        if told:
            settings = replace(settings, channels=replace(settings.channels, **told))
        return super()._measure_registration(ctx, settings)

    geometry_source = "calibration"

    def fitted_geometry(self, settings) -> Optional[dict]:
        """The calibration's split: its PSFs belong to its halves.
        A registration file beside it must agree with it (`dual.with_registration`)."""
        return self._read_geometry(settings) or _geometry_of(settings.model.calibration,
                                                             settings.model.load)

    def model(self, settings, camera):
        return settings.model.model(self.registration(settings), camera)


class _ChannelSplines(GaussianFit):
    """The calibration pass of Spline 3D 2C's map from this movie: a fit on *two channels*
    (`multichannel.SplitEngine`) with each channel's own spline of a dual-colour calibration in place of
    the Gaussian.  Each spline is turned as its channel's pixels are cut (the layout's flips): the
    calibration keeps them as the camera saw them (`calibrate.dual.build_dual_calibration`), and the
    flip is the split engine's own, so it cannot disagree with the pixels it is fitted to.  Not a plugin
    of the menu: no ``@register``, used by `DualSplineFit._pass_fitter` only."""

    def __init__(self, calibration):
        super().__init__()
        self.calibration = calibration

    def model(self, settings, camera):
        from ..calibrate.depth import in_focus
        from ..io.calibration import warn_on_em_mismatch
        if camera is not None:
            warn_on_em_mismatch(self.calibration.main, camera.em_on)
        # the fits start at the plane in focus, as the 2C fit's do (`DualModelSettings.model`)
        return SplinePSF(self.calibration.main, z_start_nm=in_focus(self.calibration.main))

    def engine(self, settings, camera, finder, model, source=None):
        from ..calibrate.depth import in_focus
        from ..calibrate.dual import mirrored_spline
        split = super().engine(settings, camera, finder, model, source)
        for c, spline in enumerate((self.calibration.main, self.calibration.secondary)):
            for axis, flipped in zip((2, 1), split.layout.flips[c]):      # (x, y) flips; spline axes z, y, x
                if flipped:
                    spline = mirrored_spline(spline, axis=axis)
            split.engines[c].model = SplinePSF(spline, z_start_nm=in_focus(self.calibration.main))
        return split


# The split each registration or calibration file records, by path and modification time: the form
# asks with every change (`arrangement_conflict`), and a calibration is megabytes of splines.
_GEOMETRIES: Dict[Any, dict] = {}


def _geometry_of(path: str, load) -> dict:
    """``load().geometry`` for the file at ``path``, read once per version of it."""
    try:
        key = (str(Path(path).resolve()), Path(path).stat().st_mtime_ns)
    except (OSError, TypeError, ValueError):
        return dict(load().geometry)
    if key not in _GEOMETRIES:
        if len(_GEOMETRIES) > 16:
            _GEOMETRIES.clear()
        _GEOMETRIES[key] = dict(load().geometry)
    return _GEOMETRIES[key]


# The last registration measured from a movie, under what it was measured with (`_measuring_key`).
# Module-level, not the plugin's: the GUI's preview and run, a chain's step and the assistant each
# hold an instance of their own, and the run is the one that most needs the preview's.
_MEASURED: Dict[str, Any] = {}


def _measuring_key(settings, sigma: float) -> Optional[str]:
    """What the calibration pass reads, as one string: the movie (and its size and date, so a file
    written again is measured again), the frames, the camera, the detection, the fit and the
    registration's own settings.  Not where the fit writes nor whether the transformation is
    saved, which change nothing measured.  None when the movie cannot be found."""
    src = settings.source
    try:
        stat = Path(src.path).stat()
    except (OSError, TypeError, ValueError):
        return None
    # the map's own settings: the move on top of it changes nothing the pass measures
    transform = replace(settings.model.registration, path="", save_calibration=False,
                        **{f: getattr(ChannelMoveSettings(), f) for f in MOVE_FIELDS})
    return repr((str(Path(src.path).resolve()), stat.st_size, stat.st_mtime_ns,
                 replace(src, live=False), settings.camera, settings.channels,
                 settings.detection, settings.fit,
                 transform, float(sigma)))


# ----------------------------------------------------- two channels, no model



def _dim_channel_count(parts) -> int:
    """How many localizations the *dimmer* channel has, over the blocks so far.

    The dim channel is what limits the pairs -- a pair needs both -- so it is
    the thing to count, and counting the total instead would call a dataset
    finished on the strength of the bright channel alone.
    """
    counts = [0, 0]
    for part in parts:
        if part is None or not len(part):
            continue
        channel = np.asarray(part["camera_channel"])
        counts[0] += int(np.sum(channel == 0))
        counts[1] += int(np.sum(channel == 1))
    return min(counts)


def calibration_blocks(start: int, stop: int, frames: int, blocks: int,
                       skip: int = 0):
    """Which frames to measure the channel transformation on.

    Not the first `frames` of the movie.  A registration measured on the
    opening seconds describes the opening seconds: it sees whichever molecules
    happened to be blinking then, and in a sample that is not uniformly
    labelled that is a *part of the field*, which is exactly the thing a
    transformation must not be fitted on only part of.  Later frames also
    differ -- the bright population has bleached, the density has dropped, and
    any slow relative movement of the two channels has happened by then.

    So the same number of frames is taken as evenly spaced blocks across the
    whole movie.  Blocks rather than every n-th frame because reading is
    sequential and a stride would cost far more than it buys; the spread is
    what matters, not the interleaving.

    ``skip`` drops the opening frames, which are not single molecules at all:
    every fluorophore is still on, the frames are often saturated, and what a
    fit makes of them is a dense mat of spurious positions.  Measured on a
    real dataset, including the first hundred frames does not merely add noise
    -- the registration fails outright, because the vote is swamped and the
    projective fit that follows is handed collinear rubbish.  It is skipped
    rather than merely down-weighted because nothing there is usable.
    """
    start, stop = int(start), int(stop)
    if skip > 0 and stop - start > skip:
        start += int(skip)
    span = max(stop - start, 0)
    frames = max(int(frames), 1)
    if span <= frames:
        return [(start, stop)] if span else [(start, start + 1)]
    blocks = max(min(int(blocks), frames), 1)
    per = max(frames // blocks, 1)
    blocks = min(blocks, max(span // per, 1))
    # first block at the start, last one ending at the end, the rest between
    if blocks == 1:
        return [(start, start + per)]
    step = (span - per) / (blocks - 1)
    out = []
    for i in range(blocks):
        a = start + int(round(i * step))
        out.append((a, min(a + per, stop)))
    return out


@dataclass
class DualGaussianModelSettings(_LinkedChannels):
    """A free-width Gaussian per channel, and which parameters they share."""
    FIFTH_LINK = "link_sigma"
    sigma: float = param(1.2, label="start sigma", unit="px", min=0.1,
                         help="the PSF width both halves' fits start from; "
                              "each is fitted")
    link_xy: bool = _link_xy()
    link_photons: bool = _link_photons()
    link_background: bool = _link_background()
    link_sigma: bool = param(False, label="link width", advanced=True,
                             help="off: each half finds its own width, which it "
                                  "should -- they see different wavelengths and "
                                  "rarely share a focus")
    photon_ratio: Optional[float] = _photon_ratio(
        "the beads' ratio if the transformation is a bead calibration, "
        "otherwise 1")
    # where the second channel is: a file's map or the movie's; the channels' rectangles are
    # the *channels* part's
    registration: ChannelTransformSettings = param(default_factory=ChannelTransformSettings,
                                                   label="channel registration", collapsed=True)

    def model(self, channels: int = 2):
        from ..psf import GlobalGaussianPSF
        return GlobalGaussianPSF(sigma=self.sigma, shared=self.shared(),
                                 channels=channels)


@dataclass
class DualGaussianFitSettings(_Finishing, _Writing, _Reading):
    model: DualGaussianModelSettings = field(default_factory=DualGaussianModelSettings)
    fit: FitSettings = field(default_factory=_gaussian_fit)


@register("Localize/Gaussian 2D 2C")
class DualGaussianFit(_TwoChannelFit):
    """The 2D two-channel workflow: one emitter, both halves, no PSF model.

    `DualSplineFit` without the calibration.  Candidates are found in each
    channel and paired, each gets a ROI in both channels, and the pair is
    fitted at once with x and y shared through the registration -- so the two
    photon numbers that come back are one molecule's, split by colour.

    What it needs instead of a PSF model is the registration, and in a
    ratiometric experiment that can be had from the data: every molecule is
    already imaged twice in the same frame.  Ticking *calibrate from this
    movie* fits the first frames with a plain Gaussian, hands them to
    `smappy.calibrate.transform`, and uses what comes back -- SMAP's
    ``fit_dualcolor`` sequence (fit, ``RegisterLocs2``, refit) as one run.
    """

    description = ("Detect and fit both halves of a split frame as one emitter "
                   "with a Gaussian PSF, sharing x and y: adds the photon ratio "
                   "that tells the two colours apart.  No PSF calibration; the "
                   "registration can be measured from the movie itself.")
    # 2: linked photons are the total over both halves, not the main half's
    # 3: the camera's read noise in the likelihood (1 e- without EM gain)
    # 4: nm columns only; the pixel ones (`x_pix`, `sigma_pix_ch0`, ...) are
    #    no longer written
    # 5: the dynamic cutoff's quantiles nearest-rank, as SMAP takes them
    # 6: a fit region drawn on one half applies to both
    # 7: on the channel layer, as Spline 3D 2C's 9
    # 8: *calibrate from this movie* with the microscope's or the chosen arrangement, never
    #    detected; the vote across the seam only
    # 9: positions on the camera chip, as Spline 3D 2C's 11
    # 10: the calibration pass a two-channel fit, its pairs one per channel, no seam measured
    # 11: a fit region on two channels a part of the sample: copied onto the other channel (`region_copies`), drawn on either
    # 14: one *channel registration*, the map and the move; over the movie's own map no move unless over time
    # 15: the fit box 7 px by default
    version = "15"
    cites = (Cite("10.1038/s41467-022-30719-4", "the global fit of two channels (globLoc)"),
             Cite("10.1038/nmeth.1449", "the maximum likelihood fit and its precision"),
             Cite("10.1038/nmeth.2488", "the camera's noise per pixel",
                  when={"fit.per_pixel_noise": True}))
    Settings = DualGaussianFitSettings

    def model(self, settings, camera):
        return settings.model.model()

    def registration_path(self, settings) -> str:
        return registration_file(settings.model.registration)

    def read_registration(self, settings):
        """A transformation off disk, or the one in a dual-colour calibration."""
        return settings.model.registration.load()

    def _start_sigma(self, settings) -> float:
        return float(settings.model.sigma)

    def preflight(self, ctx: Context, settings):
        """No plain "start anyway": without a transformation the fit cannot
        pair the channels and fails at once, so the one useful answer besides
        cancelling (and choosing a file) is to measure it from the movie.
        A camera to add comes first (`_FitPlugin.preflight`)."""
        camera = super().preflight(ctx, settings)
        if camera is not None:
            return camera
        if from_movie(settings) or settings.model.registration.path:
            return None
        from dataclasses import replace as _replace
        calibrated = _replace(settings, model=_replace(
            settings.model, registration=_replace(settings.model.registration, map="movie")))
        return PreflightQuestion(
            "No transformation chosen: the two channels cannot be paired "
            "without one.  Measure it from the first frames of this movie, or "
            "cancel and choose a file.",
            choices=(PreflightChoice("Calibrate from this movie", calibrated),),
            run_label="")
