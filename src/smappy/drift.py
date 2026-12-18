"""Drift correction: estimate with COMET, apply to every localization.

Sample drift is a property of the *acquisition*, not of a subset of it, so the
two halves of drift correction want different data:

* **Estimating** it works best on a clean subset -- bright, well-fitted
  localizations -- because a badly localized point contributes noise to the
  overlap cost and nothing else.  That is exactly what the display filter
  already selects, so `estimate_drift` takes the same `select` a render does.
* **Applying** it is a coordinate correction and must reach *all*
  localizations, including the ones the filter hides.  A filter is a view;
  changing it later must not require re-running the correction.

The estimator is COMET (Cost-function Optimized Maximal Overlap drift
EsTimation, https://github.com/gpufit/Comet), used as a library -- it maximises
the spatiotemporal overlap of localizations, across time windows or, by
default here, along a smooth spline in time, which needs no fiducials and no
reference structure.  Its result is a per-frame drift table
whose row index *is* the frame number, so applying it is one fancy-index per
coordinate.

**The time-window fit is kept for comparison (2026-12).**  The spline fit
is the default and the one users run; the time-window fit (`spline=False`,
*method* "time windows") is COMET as published, kept to compare against
and for its quality control.  It reads one setting of its own, the window
size in frames; its other knobs (windows counted in localizations or as a
number, a running mean, Catmull-Rom joins, a cap per window, a looser
tolerance for the coarse steps, the exact kernel) went in 2026-12 at
COMET's defaults, but for the 6-sigma cutoff and the looser tolerance,
which move the curve by a fraction of a nanometre (`optimizer_ftol`).  Its
CUDA and torch backends went in 2026-10.  The two-stage fit went too: the
RCC prepass does that job more cheaply.

Not wrapped: COMET's own file I/O, plotting and molecule-set output.  We hand it
an array and get an array back; reading and writing stays with `io.hdf5`, so the
corrected file is an ordinary smappy file that the viewer opens unchanged.

Units: COMET works in nm.  A table in pixels is converted for the estimate and
the drift is divided back by the pixel size when applied, so the corrected table
keeps whatever units it had.
"""

from __future__ import annotations

import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .locs import Localizations
from .params import param

# the position columns a drift correction touches, and the drift axis each
# follows.  Deliberately not `peak_*`: those are detection positions, kept as
# the record of what was found where, not measurements of the structure.
# A fit's table has no `x_pix`; a file saved in pixels keeps its own beside
# the nm ones `io.formats.with_nm` adds, and they must move with them.
# z_env_nm is a 4Pi fit's envelope z (`plugins/fourpi_z.py`), the same
# position as z_nm measured another way: moved with it, a table corrected
# for drift says one z twice, and *4Pi z* run again on it keeps the
# correction -- its cavity phase, phase - k z_env, takes up the shift
# (docs/4pi.md §31)
_POSITION_COLUMNS = {"x_nm": 0, "x_pix": 0,
                     "y_nm": 1, "y_pix": 1,
                     "z_nm": 2, "z_env_nm": 2}

# The linear transformations COMET can fit per frame besides the shift: for
# each, which scales the cost divides out of a pair's difference (`_SCALES`)
# and its generators -- A(t) = I + sum_p theta_p(t) E_p, each theta_p a
# spline.  The generators are orthonormal up to a factor, so theta is read
# back from any A of the model by projection (`Drift.parameters`).  Nothing
# turns about x or y: a sample or a lens does not tilt, so the step after
# the xy models leaves z decoupled -- the xy affine map with a scale of z of
# its own -- before the full 3D one.
def _unit(r, c):
    e = np.zeros((3, 3))
    e[r, c] = 1.0
    return e


_SCALE_XY = np.diag([1.0, 1.0, 0.0])
_ROTATION_XY = _unit(1, 0) - _unit(0, 1)
_AFFINE_XY = tuple((f"a_{'xy'[r]}{'xy'[c]}", _unit(r, c))
                   for r in range(2) for c in range(2))
TRANSFORMATIONS = {
    "shift": ("", ()),
    "xy scale": ("xy", (("scale", _SCALE_XY),)),
    "xy scale + rotation": ("xy", (("scale", _SCALE_XY),
                                   ("rotation", _ROTATION_XY))),
    "xy affine": ("xy", _AFFINE_XY),
    "xy affine + z scale": ("xy+z", _AFFINE_XY + (("z_scale", _unit(2, 2)),)),
    "3D affine": ("3d", tuple((f"a_{'xyz'[r]}{'xyz'[c]}", _unit(r, c))
                              for r in range(3) for c in range(3))),
}
# How the cost measures a pair's difference (`csrc/drift.hpp`,
# `transformed_cost_and_gradient`): x and y in units of the xy part's
# scale, det(A_xy)^(1/2), and z in units of z's -- 1 where z is only
# shifted, A_zz where it is scaled on its own, and det(A)^(1/3) for both
# where the map mixes them.
_SCALES = ("xy", "xy+z", "3d")

# A curve whose rms about its mean is less than this many times its noise
# (`Drift.noise_nm`) is not told apart from no drift.  On simulations with
# none (docs/drift.md, "Wavy drift where there is none") the ratio had a
# median of 1.0 and a largest value of 1.7 over 144 curves' axes: there the
# curve *is* its noise.
SIGNIFICANT = 2.0

# What a drift curve is zero at (`Drift.referenced`): left as the estimator
# made it, or the first or the last frame.
REFERENCES = ("as estimated", "first frame", "last frame")


@dataclass
class DriftSettings:
    """COMET parameters.  The defaults suit a typical SMLM movie.

    The form's top rows are what a user sets: how far the sample drifts,
    how finely in time the curve follows it, z, and the error bar.  The rest
    is under *more*, and a setting the chosen method or this table never
    reads is not shown at all (`plugins.drift_comet.shown`): the time
    windows' settings only for the time-window fit, the transformation's
    only with one, a 4Pi table's only for a 4Pi table.
    """

    max_drift_nm: float = param(300.0, label="max drift", unit="nm", min=1,
                                help="the largest drift expected; also the "
                                     "radius within which localizations are "
                                     "paired")
    # The curve is held within twice the max drift (L-BFGS-B's box, upstream
    # COMET's `drift_max_bound_factor`), and that box is what stops a slow drift
    # larger than it: simulated, a smooth drift of 2-3x the max drift came back
    # within a few nm, chained from one time to the next through pairs that are
    # close, while a ramp of 5x stopped at the box (docs/drift.md, "When the drift
    # is larger than max drift").  z often drifts further than x and y -- a 4Pi's
    # stage -- so its box may be larger without widening the pair search, whose
    # cost grows with the cube of max drift.
    axial_max_drift_nm: Optional[float] = param(None, label="max axial drift",
                                                unit="nm", min=1,
                                                help="the largest z drift expected: "
                                                     "how far the curve may go in z; "
                                                     "auto: max drift",
                                                advanced=True)
    # Finer knots follow faster drift and are noisier: the noise grows by
    # about sqrt(2) per halving and falls with the density, so no one spacing
    # suits every movie -- 2000 frames, the default until 2026-12, was the
    # knee on the clathrin dataset (46 005 frames) and three coefficients on a
    # 5000-frame movie.  None (auto) chooses per estimate by cross-validation
    # between the halves of the field (`choose_knot_frames`): on simulations
    # it chose the spacing of least error, or one as good, in 27 of 27, and
    # never a finer one whose noise was larger than the drift it gained
    # (benchmarks/studies/drift_knots, docs/drift.md "Choosing the knot
    # spacing").
    spline_knot_frames: Optional[int] = param(
        None, label="knot spacing", unit="frames", min=10,
        help="frames between the spline's coefficients: the curve's time "
             "resolution; auto: the spacing whose curves from the two halves "
             "of the field agree best (`choose_knot_frames`)")
    # The time-window fit's one setting left in view, in frames: what the
    # knot spacing is to the spline fit.  COMET's other ways to count a
    # window (localizations per window, a number of windows) went in 2026-12
    # with the settings only the time-window fit read; it is kept to compare
    # with COMET as published, which counts frames by default.
    segmentation_var: int = param(500, label="window size", unit="frames", min=1,
                                  help="frames per time window: the curve's "
                                       "time resolution")
    use_z: Optional[bool] = param(None, label="correct z",
                                  help="auto: if the table has z")
    # An error bar: the estimate made again from each half of the field (DME's
    # split), so that how far the two halves' curves differ says how far the
    # curve is from the drift by chance -- twice its noise, since each half
    # has half the data.  Halves of the field are halves of the molecules,
    # which is what an honest split needs (docs/drift.md, "Two ways to be
    # wrong").  It costs as much again as the estimate.
    split_half: bool = param(True, label="error bar",
                             help="estimate again from each half of the "
                                  "field and show both: how far they differ "
                                  "is twice the curve's noise")

    # -- under *more* --------------------------------------------------------

    # Fit the drift as a cubic B-spline in time instead of one free vector per
    # time window.  Drift is smooth -- slow creep, occasionally a small jump --
    # so a curve with a coefficient every `spline_knot_frames` frames has far
    # fewer parameters than a window per 500 frames, and each coefficient is
    # constrained by every localization near it in time rather than by one
    # window's worth.  There is no time window and no interpolation afterwards:
    # every localization is placed at its own frame, and the fitted curve *is*
    # the per-frame drift.  B-splines are variation-diminishing, so the curve
    # cannot overshoot the way an interpolating cubic spline through noisy
    # window estimates does.  The time windows stay for comparison with COMET
    # as published (docs/drift.md).
    spline: bool = param(True, label="method",
                         choices=((True, "spline"), (False, "time windows")),
                         help="a smooth curve in time, or COMET's own fit: "
                              "one shift per time window, joined by a cubic "
                              "spline",
                         advanced=True)
    target_sigma_nm: float = param(15.0, label="target sigma", unit="nm",
                                   min=0.1,
                                   help="the finest width of the overlap "
                                        "Gaussian, where refinement stops",
                                   advanced=True)
    initial_sigma_nm: Optional[float] = param(None, label="initial sigma",
                                              unit="nm",
                                              help="the width the "
                                                   "refinement starts from; "
                                                   "auto: a third of max "
                                                   "drift",
                                              advanced=True)
    # Estimate from *merged* localizations: one entry per emitter blink rather
    # than one per frame.  20-35x faster (it removes exactly the dense, very
    # short-range pairs, which is where the pair count grows fastest) and less
    # noisy (docs/drift.md: 0.9 nm against 1.6-5 nm).  The blinks are the
    # Render tab's -- the session's merged table under each layer's filter,
    # linked with its settings -- so the estimate sees the blinks one looks
    # at (`plugins.drift_comet`).
    group: bool = param(True, label="merge blinks",
                        help="estimate from merged blinks, as the Render tab "
                             "merges them",
                        advanced=True)
    # How a table with no session's merged table is linked: a script's, or a
    # fit's table before it is the session's (*after the fit*).  Never shown:
    # None is the session's merge settings (`merge_from_session`), 50 nm and
    # 1 frame where there is no session, and what was used is recorded.
    group_dx_nm: Optional[float] = param(None, label="within", unit="nm", min=0,
                                         help="how close localizations in "
                                              "consecutive frames must be to be "
                                              "merged; auto: the session's merge "
                                              "settings",
                                         hidden=True)
    group_dt: Optional[int] = param(None, label="dark frames", unit="frames", min=0,
                                    help="how many dark frames a blink may skip; "
                                         "auto: the session's merge settings",
                                    hidden=True)
    # Each pair's Gaussian widened, per axis, by the two localizations' own
    # precisions and normalised as a density, so that a precise pair counts
    # more than an imprecise one (DME's weighting on COMET's cost).  It is
    # also what gives z a width of its own: a z precision three times the
    # lateral one widens z three times as much.  Measured on simulations
    # (docs/drift.md, "Precision weights and the width in z"): 10-20% less
    # error on every axis, and half the axial error where two fifths of the
    # localizations are out-of-focus fits pinned in z -- the case that
    # needed a hand-set z cut.  Spline fit, shift only.
    precision_weights: bool = param(True, label="precision weights",
                                    help="widen each pair's Gaussian by the "
                                         "two localizations' precisions, so "
                                         "imprecise ones count less; needs "
                                         "xy_err_nm, and z_err_nm for z",
                                    advanced=True)
    # The overlap Gaussian's width in z as a multiple of its lateral width,
    # the same for every pair; 1 is COMET's one width.  The precisions are in
    # each pair's width already (precision weights), so this scales only the
    # extra width the target sigma adds.  At 15 nm, 2 keeps z's width at the
    # 30 nm it had (z as good as before, x and y 20-40 % better); 1 cost z
    # 10-20 % on clathrin, 3 and the table's z/xy precision ratio no better
    # (docs/drift.md, "Target sigma on a filtered table").
    sigma_z_factor: float = param(2.0, label="z width", unit="x lateral",
                                  min=0.1, max=20,
                                  help="the overlap Gaussian's width in z as "
                                       "a multiple of its lateral width; 1 "
                                       "is one width for all axes (COMET's)",
                                  advanced=True)
    spline_penalty: float = param(0.0, label="spline penalty", min=0,
                                  help="extra penalty on the curve's "
                                       "bending; 0 is none",
                                  advanced=True)
    # A linear transformation per frame besides the shift, each of its
    # parameters a spline in time: for a sample that expands or creeps
    # differently in different places, or optics whose magnification
    # drifts (SMAP's driftcorrectionM fitted the scale alone).  The models,
    # from the least to the most free, are `TRANSFORMATIONS`; which of them
    # a dataset supports is for simulations and the data to say -- the more
    # parameters, the more an uneven density can pull on them.
    transformation: str = param("shift", label="transformation",
                                choices=tuple(TRANSFORMATIONS),
                                help="what changes over time besides the "
                                     "position; spline fit only",
                                advanced=True)
    # None: the drift's own knots.  A transformation of the optics changes
    # far more slowly than the stage drifts, and a coarser spline is fewer
    # parameters for the same data.
    transformation_knot_frames: Optional[int] = param(
        None, label="transformation knots", unit="frames", min=10,
        help="frames between the transformation's spline coefficients; "
             "auto: the knot spacing",
        advanced=True)
    # A pull towards no change, for parameters the data say little about:
    # the z entries over a few hundred nm of depth, or any of them in a
    # sparse selection.  0 is none; see `_TransformationFit` for the units.
    transformation_penalty: float = param(
        0.0, label="transformation penalty", min=0,
        help="pulls the transformation towards none where the data say "
             "little; 0 is none",
        advanced=True)
    # A coarse RCC pass first, and then COMET only has to find what RCC left
    # behind.  This is the lever when the estimate would take an afternoon:
    # COMET's cost is the pair count, which grows steeply with the search
    # radius, while RCC correlates rendered images and does not care how far it
    # looks.  So RCC takes out the hundreds of nanometres over
    # `rcc_prepass_max_drift_nm` and COMET refines the tens that are left over
    # a `max_drift_nm` of a few tens.  (It replaced COMET's "two stage", a
    # merged pass and then an unmerged one over a small radius, which did the
    # same with an expensive first pass, in 2026-12.)
    rcc_prepass: bool = param(False, label="RCC first",
                              help="correlate rendered time windows to take "
                                   "out the bulk of the drift, then run "
                                   "COMET over a small max drift",
                              advanced=True)
    rcc_prepass_windows: int = param(10, label="RCC windows", min=2,
                                     help="the time windows RCC correlates",
                                     advanced=True)
    # How far the prepass looks.  None is RCC's own default, which is the right
    # thing when the setting is turned on by hand; the preflight's offer puts
    # the max drift that was asked for here, since that is what the user
    # believes the stage did, and leaves `max_drift_nm` for the refinement.
    rcc_prepass_max_drift_nm: Optional[float] = param(None,
                                                      label="RCC max drift",
                                                      unit="nm",
                                                      help="auto: RCC's own "
                                                           "default",
                                                      advanced=True)
    # Check each time window's estimate against the overlap it would have with
    # no drift correction at all, and discard the ones that do not beat it --
    # the spline then bridges them.  Costs one extra pass over the pairs.
    # Time windows only: the spline fit has no windows to discard.
    quality_control: bool = param(False, label="quality control",
                                  help="discard time windows whose fit does "
                                       "not beat no correction",
                                  advanced=True)
    # A window is discarded when its fitted drift improves its own overlap by
    # less than this, relative to no correction at all.  0.0 keeps every window
    # whose estimate is better than nothing, which is the honest bar.
    min_lift: float = param(0.0, label="min lift",
                            help="how much a window's fit must improve its "
                                 "overlap over no correction to be kept",
                            advanced=True)
    # L-BFGS-B relative tolerance.  COMET's own is 1e3*eps (~2e-13), which buys
    # nothing here: loosening it to 1e-7 costs 0.14 nm rms (0.9 nm worst case)
    # on the drift curve -- far below any localization precision -- and cuts the
    # cost evaluations from 423 to 154.  Raise it towards 1e-13 to reproduce
    # upstream COMET exactly.
    optimizer_ftol: float = param(1e-7, label="ftol",
                                  help="relative change of the cost at "
                                       "which the optimizer stops",
                                  advanced=True)
    # A 4Pi table's ghosts -- a localization put a fringe away -- are a
    # period (~300 nm) off in z, beyond the overlap's reach at the target
    # sigma, so they pull little; on simulations with one in six on the
    # wrong fringe the estimate from the sure ones was 5 % closer to the
    # truth, and as good as from the right ones alone (docs/4pi.md §31).
    sure_fringe: float = param(0.9, label="sure fringe", min=0.0, max=1.0,
                               help="a 4Pi table's: estimate from the localizations "
                                    "whose fringe is at least this probable; all are "
                                    "corrected",
                               advanced=True)
    # z on knots of its own.  A 4Pi table's z, from the interference phase,
    # is ten times more precise than its x and y, and carries what *4Pi z*'s
    # cavity phase did not follow -- an apparent z drift of a nm or so over
    # hundreds of frames, the same for every molecule
    # (docs/4pi.md §31).  Finer knots follow it where x and y, with their
    # coarser precision, would only be made noisier.
    z_knot_frames: Optional[int] = param(None, label="z knot spacing", unit="frames",
                                         min=10,
                                         help="frames between the z curve's "
                                              "coefficients; auto: the knot spacing, "
                                              "an eighth of it for a 4Pi z",
                                         advanced=True)
    # Which frame the curve is zero at (`Drift.referenced`).  "as estimated"
    # changes nothing: the overlap cost does not see a constant offset, so
    # its gradient never moves the mean of what the optimizer starts at zero
    # -- the spline's coefficients, or the time windows' drifts -- and the
    # curve comes out close to zero mean.  The first or last frame is
    # for consecutive files corrected separately (SMAP's reference choice):
    # the earlier one referenced to its last frame and the later one to its
    # first meet where they join.
    reference: str = param("as estimated", label="reference",
                           choices=REFERENCES,
                           help="the frame the drift is zero at; first or "
                                "last frame for consecutive files",
                           advanced=True)


class Drift:
    """Per-frame drift in nm, indexed by frame number -- or on a time axis.

    ``drift[f]`` is ``(dx, dy, dz)``: how far the sample had moved in frame
    ``f``, so correcting a localization *subtracts* it.

    With ``times_s`` the curve is sampled at those times instead, and a
    localization is corrected by the curve interpolated linearly at its
    ``time_s`` (held at the ends).  That is the drift of an acquisition with
    no frames: MINFLUX, whose ``frame`` is only the rank in time, so that a
    per-frame curve would be one entry per localization, valid for one
    ordering of one table; the MBM beads give a point every two seconds.
    Such a curve takes no transformation.

    With a *transformation* (`DriftSettings.transformation`) each frame also
    has a matrix: ``matrix[f]`` is the 3x3 A_f, ``centre_nm`` the point it
    acts about, and a localization at x in frame f is corrected to
    ``centre + A_f (x - centre) - drift[f]``.  Without one ``matrix`` is None
    and the correction is the plain shift.
    """

    def __init__(self, drift_nm: np.ndarray, settings: Optional[DriftSettings] = None,
                 n_used: Optional[int] = None,
                 flagged_windows: Optional[np.ndarray] = None,
                 method: str = "comet", reference: str = "as estimated",
                 matrix: Optional[np.ndarray] = None,
                 centre_nm: Optional[np.ndarray] = None,
                 transformation: str = "shift",
                 times_s: Optional[np.ndarray] = None,
                 halves: Optional[np.ndarray] = None):
        drift = np.asarray(drift_nm, dtype=np.float64)
        if drift.ndim != 2 or drift.shape[1] != 3:
            raise ValueError(f"drift must be (n_frames, 3), got {drift.shape}")
        self.drift = drift
        if times_s is not None:
            times_s = np.asarray(times_s, dtype=np.float64).reshape(-1)
            if len(times_s) != len(drift):
                raise ValueError(f"{len(times_s)} times for {len(drift)} drift values")
            if len(times_s) > 1 and np.any(np.diff(times_s) <= 0):
                raise ValueError("the drift's times must increase")
            if matrix is not None:
                raise ValueError("a drift on a time axis takes no transformation")
        self.times_s = times_s
        self.settings = settings
        self.n_used = n_used  # localizations the estimate was made from
        # time windows quality control discarded; the curve is interpolated
        # across them, so they are a caveat on the result, not a hole in it
        self.flagged_windows = flagged_windows
        # which estimator made it -- "comet", "rcc", or "rcc+comet" for the
        # prepass -- so a table's metadata and a saved curve say so
        self.method = method
        # which frame the curve is zero at (`REFERENCES`)
        self.reference = reference
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=np.float64).reshape(-1, 3, 3)
            if len(matrix) != len(drift):
                raise ValueError(f"{len(matrix)} matrices for {len(drift)} frames")
        self.matrix = matrix
        self.centre_nm = (np.zeros(3) if centre_nm is None
                          else np.asarray(centre_nm, dtype=np.float64).reshape(3))
        # the model `matrix` was fitted with (`TRANSFORMATIONS`)
        self.transformation = transformation if matrix is not None else "shift"
        # the curves estimated from either half of the field (`split_halves`),
        # (2, n, 3) and centred on this one, or None
        if halves is not None:
            halves = np.asarray(halves, dtype=np.float64).reshape(2, -1, 3)
            if halves.shape[1] != len(drift):
                raise ValueError(f"halves of {halves.shape[1]} frames for a "
                                 f"drift of {len(drift)}")
        self.halves = halves
        # the axes whose curve ran into the limit the estimate holds it within,
        # {"z": 600.0}: the drift there is probably larger than was found
        # (`limit_warning`).  Set by the estimators, kept through a reference.
        self.limited: Dict[str, float] = {}

        # the knot spacing chosen on auto (`KnotChoice`), for the text; not
        # saved, as the settings it ran with say the spacing
        self.knot_choice = None

    def _like(self, drift, matrix, centre, reference=None, halves=None) -> "Drift":
        like = Drift(drift, self.settings, self.n_used, self.flagged_windows,
                     self.method, reference or self.reference, matrix, centre,
                     self.transformation, self.times_s, halves)
        like.limited = dict(self.limited)
        like.knot_choice = self.knot_choice
        return like

    def covering(self, n_frames: int) -> "Drift":
        """The curve held at its last value out to ``n_frames`` frames.

        A curve estimated from merged blinks ends at the last blink's frame,
        a few frames before the last localization of it; the spline is flat
        beyond its last knot anyway, so holding it there is what it says.
        """
        extra = int(n_frames) - len(self)
        if extra <= 0 or self.times_s is not None or not len(self):
            return self

        def held(a, axis=0):
            return None if a is None else np.concatenate(
                [a, np.repeat(np.take(a, [-1], axis=axis), extra, axis=axis)], axis=axis)
        return self._like(held(self.drift), held(self.matrix), self.centre_nm,
                          halves=held(self.halves, axis=1))

    def referenced(self, reference: str) -> "Drift":
        """The curve shifted to be zero at the first or the last frame.

        Only differences of drift are measured, so a constant may be added
        freely; it moves the whole file and nothing within it.  Two
        consecutive files corrected separately, the first to its last frame
        and the second to its first, then meet where one ended and the other
        began.  ``"as estimated"`` returns the curve as it is.  A
        transformation is made the identity there too: the correction
        becomes the one of that frame undone after it, A_r^-1 (A x - d + d_r).
        """
        if reference not in REFERENCES:
            raise ValueError(f"the reference is one of {', '.join(REFERENCES)}, "
                             f"not {reference!r}")
        if reference == "as estimated" or not len(self):
            return self
        r = 0 if reference == "first frame" else -1
        if self.matrix is None:
            # the halves move with the curve, so that they stay about it
            halves = None if self.halves is None else self.halves - self.drift[r]
            return self._like(self.drift - self.drift[r], None, None, reference,
                              halves)
        undo = np.linalg.inv(self.matrix[r])
        matrix = undo @ self.matrix
        drift = (self.drift - self.drift[r]) @ undo.T
        return self._like(drift, matrix, self.centre_nm, reference)

    def affine(self):
        """The correction as ``x -> A x + b`` per frame: (A, b), (n, 3, 3)
        and (n, 3); A is the identity without a transformation."""
        if self.matrix is None:
            return np.broadcast_to(np.eye(3), (len(self), 3, 3)), -self.drift
        c = self.centre_nm
        return self.matrix, c - self.matrix @ c - self.drift

    def then(self, other: "Drift", **kwargs) -> "Drift":
        """This correction followed by ``other``, one curve: the prepass and
        the two-stage fit, whose passes are drift of the same sample measured
        in sequence.  Without transformations the curves add; curves on a
        time axis add where they are sampled at the same times."""
        kwargs.setdefault("reference", other.reference)
        if (self.times_s is None) != (other.times_s is None) or (
                self.times_s is not None
                and not np.array_equal(self.times_s, other.times_s)):
            raise ValueError("only curves on the same axis add: both per frame, "
                             "or both at the same times")
        if self.times_s is not None:
            kwargs.setdefault("times_s", self.times_s)
        limited = {**self.limited, **other.limited}
        if self.matrix is None and other.matrix is None:
            joined = Drift(self.drift + other.drift, **kwargs)
            joined.limited = limited
            return joined
        a1, b1 = self.affine()
        a2, b2 = other.affine()
        matrix = a2 @ a1
        b = np.einsum("fij,fj->fi", a2, b1) + b2
        c = other.centre_nm if other.matrix is not None else self.centre_nm
        drift = c - matrix @ c - b
        kwargs.setdefault("transformation", other.transformation
                          if other.matrix is not None else self.transformation)
        joined = Drift(drift, matrix=matrix, centre_nm=c, **kwargs)
        joined.limited = limited
        return joined

    def parameters(self) -> Dict[str, np.ndarray]:
        """The transformation the sample underwent, per frame, by name
        (`TRANSFORMATIONS`): ``scale`` the relative change of its size (an
        expansion is positive), ``rotation`` the angle in radians,
        anticlockwise (for the small angles a drift has), ``a_xy`` an entry
        of the matrix minus the identity.  As the drift is how far the
        sample moved, this is the inverse of the correction ``matrix``.
        Empty without a transformation."""
        if self.matrix is None:
            return {}
        _, generators = TRANSFORMATIONS.get(self.transformation,
                                            TRANSFORMATIONS["3D affine"])
        delta = np.linalg.inv(self.matrix) - np.eye(3)
        return {name: np.einsum("fij,ij->f", delta, e) / float((e * e).sum())
                for name, e in generators}

    @property
    def noise_nm(self) -> Optional[np.ndarray]:
        """The curve's noise per axis, from its halves: the rms over frames
        of the difference of the two half-curves, each made zero mean, over
        two -- each half has half the data, so its noise is sqrt(2) the
        whole's, and the difference of two is sqrt(2) that again.  None
        without halves."""
        if self.halves is None or not len(self):
            return None
        a, b = self.halves
        difference = (a - a.mean(0)) - (b - b.mean(0))
        return np.sqrt(np.mean(difference ** 2, axis=0)) / 2.0

    def insignificant_axes(self) -> str:
        """The axes, as letters, whose curve is not told apart from no drift:
        its rms about its mean below `SIGNIFICANT` times its noise.  Empty
        without halves, and for an axis that is not corrected at all."""
        noise = self.noise_nm
        if noise is None:
            return ""
        spread = np.sqrt(np.mean((self.drift - self.drift.mean(0)) ** 2, axis=0))
        return "".join("xyz"[a] for a in range(3)
                       if np.any(self.drift[:, a]) and spread[a] < SIGNIFICANT * noise[a])

    def __len__(self) -> int:
        return self.drift.shape[0]

    @property
    def frames(self) -> np.ndarray:
        return np.arange(len(self))

    def at(self, times_s) -> np.ndarray:
        """The curve at ``times_s``, (n, 3): interpolated linearly between
        its samples and held at either end.  Only for a curve on a time axis."""
        if self.times_s is None:
            raise ValueError("this drift is per frame; it has no times")
        t = np.asarray(times_s, dtype=np.float64)
        if not len(self):
            return np.zeros((len(t), 3))
        return np.column_stack([np.interp(t, self.times_s, self.drift[:, axis])
                                for axis in range(3)])

    def __str__(self) -> str:
        span = self.drift.max(axis=0) - self.drift.min(axis=0)
        over = (f"{len(self)} frames" if self.times_s is None or not len(self) else
                f"{self.times_s[-1] - self.times_s[0]:.0f} s")
        text = (f"drift over {over}, range "
                f"x {span[0]:.0f} nm, y {span[1]:.0f} nm, z {span[2]:.0f} nm")
        parameters = self.parameters()
        if parameters:
            ranges = ", ".join(f"{name} {np.ptp(values) * 1e6:.0f}"
                               for name, values in parameters.items())
            text += (f"; {self.transformation} about ({self.centre_nm[0]:.0f}, "
                     f"{self.centre_nm[1]:.0f}) nm, range {ranges} ppm")
        noise = self.noise_nm
        if noise is not None:
            used = [a for a in range(3) if np.any(self.drift[:, a])] or [0, 1]
            text += ("; noise " + ", ".join(f"{'xyz'[a]} {noise[a]:.1f}" for a in used)
                     + " nm (from halves of the field)")
            flat = self.insignificant_axes()
            if flat:
                text += (f"; no drift above the noise in {', '.join(flat)}: "
                         f"correcting {'it' if len(flat) == 1 else 'them'} "
                         "adds noise rather than removing drift")
        if getattr(self, "knot_choice", None) is not None:
            text += f"; {self.knot_choice}"
        if self.flagged_windows is not None and len(self.flagged_windows):
            text += (f"; {len(self.flagged_windows)} time window(s) flagged and "
                     f"interpolated over: {list(self.flagged_windows)}")
        return text

    def apply(self, locs: Localizations,
              pixelsize_nm: Optional[float] = None, rows=None) -> Localizations:
        """Return a copy of the whole table with the drift subtracted.

        ``rows`` (a mask) limits it to part of the table -- one file of
        several, for *Transform*'s "drift of another file" -- and then the
        table's ``drift_correction`` record, which speaks for the whole
        table, is left to the caller.
        """
        mask = None if rows is None else np.asarray(rows, bool)
        if self.times_s is not None:
            if "time_s" not in locs:
                raise ValueError("this drift is on a time axis, and the table has no "
                                 "time_s; it has " + ", ".join(sorted(locs.columns)))
            times = np.asarray(locs["time_s"], dtype=np.float64)
            move = -self.at(times if mask is None else times[mask])
            frames = None
        else:
            frames = np.asarray(locs["frame"], dtype=np.int64)
            if mask is not None:
                frames = frames[mask]
            if len(frames) and (frames.min() < 0 or frames.max() >= len(self)):
                raise ValueError(
                    f"the table spans frames {frames.min()}..{frames.max()} but the "
                    f"drift covers 0..{len(self) - 1}; it was estimated from a "
                    f"different acquisition")
            # how far each localization moves, in nm: the drift alone, or
            # with a transformation the corrected position minus the old
            # one, which needs every axis's position at once
            move = -self.drift[frames]

        columns = dict(locs.columns)
        if self.matrix is not None:
            positions = np.zeros((len(move), 3))
            for axis, names in enumerate((("x_nm", "x_pix"), ("y_nm", "y_pix"),
                                          ("z_nm",))):
                for name in names:
                    if name in columns:
                        values = np.asarray(columns[name], dtype=np.float64)
                        if mask is not None:
                            values = values[mask]
                        if name.endswith("_pix"):
                            values = values * _pixelsize_nm(locs, pixelsize_nm, axis)
                        positions[:, axis] = values
                        break
            relative = positions - self.centre_nm
            move = move + np.einsum("fij,fj->fi", self.matrix[frames],
                                    relative) - relative
        corrected = []
        for name, axis in _POSITION_COLUMNS.items():
            if name not in columns:
                continue
            shift = move[:, axis]
            if name.endswith("_pix"):
                shift = shift / _pixelsize_nm(locs, pixelsize_nm, axis)
            values = np.asarray(columns[name], dtype=np.float64).copy()
            if mask is None:
                values += shift
            else:
                values[mask] += shift
            columns[name] = values.astype(np.asarray(columns[name]).dtype)
            corrected.append(name)

        metadata = dict(locs.metadata)
        if mask is not None:
            return Localizations(columns, metadata)
        metadata["drift_correction"] = {
            "method": self.method,
            "columns": corrected,
            "n_frames": len(self),
            "axis": "frame" if self.times_s is None else "time_s",
            "n_localizations_used": self.n_used,
            "flagged_windows": (None if self.flagged_windows is None
                                else [int(w) for w in self.flagged_windows]),
            "reference": self.reference,
            "transformation": self.transformation,
            "noise_nm": (None if self.noise_nm is None
                         else [round(float(v), 3) for v in self.noise_nm]),
            "insignificant_axes": self.insignificant_axes() or None,
            "settings": asdict(self.settings) if self.settings else None,
        }
        if self.matrix is not None:
            metadata["drift_correction"]["centre_nm"] = self.centre_nm.tolist()
        return Localizations(columns, metadata)

    def to_dict(self) -> dict:
        """The curve as plain data, to be kept with the file.

        The estimate, not the run: the settings and the counts are what makes
        the curve readable a week later, and the localizations it was made
        from are in the file already.
        """
        saved = {"drift_nm": self.drift.tolist(), "method": self.method,
                 "reference": self.reference,
                 "settings": asdict(self.settings) if self.settings else None,
                 "n_used": None if self.n_used is None else int(self.n_used),
                 "flagged_windows": (None if self.flagged_windows is None
                                     else [int(w) for w in self.flagged_windows])}
        if self.matrix is not None:
            saved.update(matrix=self.matrix.reshape(-1, 9).tolist(),
                         centre_nm=self.centre_nm.tolist(),
                         transformation=self.transformation)
        if self.times_s is not None:
            saved["times_s"] = self.times_s.tolist()
        if self.halves is not None:
            saved["halves"] = self.halves.round(3).tolist()
        return saved

    @classmethod
    def from_dict(cls, saved: dict, settings_class=None) -> "Drift":
        """Read back what `to_dict` wrote.

        The settings come back as a ``settings_class`` (default
        `DriftSettings`, COMET's; the fiducial fit passes its own) when they
        still fit one: a curve saved by a newer version may carry a field
        this one has never heard of, and that is a reason to drop the
        settings, not the curve.
        """
        settings_class = settings_class or DriftSettings
        values = saved.get("settings")
        settings = None
        if isinstance(values, dict):
            known = {f.name for f in dataclass_fields(settings_class)}
            try:
                settings = settings_class(**{k: v for k, v in values.items()
                                             if k in known})
            except TypeError:
                settings = None
        flagged = saved.get("flagged_windows")
        matrix = saved.get("matrix")
        return cls(np.asarray(saved.get("drift_nm", []), dtype=np.float64),
                   settings=settings, n_used=saved.get("n_used"),
                   flagged_windows=None if flagged is None
                   else np.asarray(flagged, dtype=np.int64),
                   method=str(saved.get("method") or "comet"),
                   reference=str(saved.get("reference") or "as estimated"),
                   matrix=None if matrix is None
                   else np.asarray(matrix, dtype=np.float64),
                   centre_nm=saved.get("centre_nm"),
                   transformation=str(saved.get("transformation") or "shift"),
                   times_s=saved.get("times_s"), halves=saved.get("halves"))

    def plot(self, ax=None):
        """Drift vs frame, the standard sanity check."""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("plotting the drift needs matplotlib: "
                              "pip install smappy-smlm[drift]") from None

        if ax is None:
            _, ax = plt.subplots()
        x = self.frames if self.times_s is None else self.times_s
        for axis, label in enumerate("xyz"):
            if np.any(self.drift[:, axis]):
                line, = ax.plot(x, self.drift[:, axis], label=label)
                if self.halves is not None:
                    # the error bar: how far the halves of the field disagree
                    for k, half in enumerate(self.halves):
                        ax.plot(x, half[:, axis], ls="--", lw=0.8,
                                color=line.get_color(), alpha=0.8,
                                label="halves" if axis == 0 and k == 0 else None)
        ax.set_xlabel("frame" if self.times_s is None else "time (s)")
        ax.set_ylabel("drift (nm)")
        ax.legend()
        return ax

    def plot_transformation(self, ax):
        """The transformation's parameters vs frame, in ppm: nm of movement
        per mm from the centre, which is what a scale change of 1e-6 and a
        rotation of a microradian both are."""
        for name, values in self.parameters().items():
            ax.plot(self.frames, values * 1e6, label=name)
        ax.axhline(0.0, color="0.7", lw=0.8, zorder=0)
        ax.set_xlabel("frame")
        ax.set_ylabel("transformation (ppm)")
        ax.legend()
        return ax

    def figure(self):
        """What a result shows: the drift, and under it the transformation
        when there is one (a `plugins.Plot` of two panels)."""
        if self.matrix is None:
            return self.plot
        from .plugins import Plot

        def draw(figure):
            top, bottom = figure.subplots(2, 1, sharex=True)
            self.plot(top)
            top.set_xlabel("")
            self.plot_transformation(bottom)

        return Plot(draw, panels=2, size=(6.0, 6.0))


# ------------------------------------------------------------- what it will cost
# Both the time and the memory of a drift estimate are set by one number: how
# many neighbour pairs there are within `max_drift_nm`.  Every cost evaluation
# is one `exp()` per pair, and the KD-tree search has to hold all of them at
# once.  The constants below are measured on an M1 Max (see docs/drift.md,
# "Where the time goes"); they are the right order on any CPU and are only ever used
# to decide whether to warn, never to change what is computed.
_SECONDS_PER_PAIR_EVALUATION = 2.1e-9   # the compiled kernel, across the cores
_SECONDS_PER_PAIR_SEARCH = 16e-9        # cKDTree.query_pairs
_SECONDS_PER_LOCALIZATION = 3e-7        # grouping, and applying the drift
# The sigma ladder runs a full L-BFGS-B at each level; 136 evaluations over 6
# levels measured on a 93 k-frame dataset, 154 over 6 on the clathrin one.
_EVALUATIONS_PER_SIGMA_LEVEL = 23
# scipy hands the pairs back as one int64 (N, 2) array and `pair_indices_kdtree`
# copies them into two int32 arrays, all three alive at once.  scipy builds that
# array from an internal vector, which can transiently double the 16 again, so
# this is a floor and not a worst case.
_BYTES_PER_PAIR = 24
# localizations the pair count is estimated from.  The count scales as N^2, so
# a sample answers for the whole: 60 k was within 0.1% of the true pair count
# on a 1.7 M-localization dataset, in under a tenth of a second.
_PAIR_SAMPLE = 60_000


@dataclass
class DriftCost:
    """What a drift estimate with given settings is going to cost.

    `seconds` and `memory_bytes` both follow from `n_pairs`, which is estimated
    rather than counted -- see `estimate_cost`.  They are an order-of-magnitude
    guide meant for deciding whether to start at all, not a promise.
    """

    n_localizations: int            # what the estimate runs on, after grouping
    n_pairs: float                  # neighbour pairs within max_drift_nm
    n_evaluations: int              # cost evaluations the sigma ladder will do
    seconds: float
    memory_bytes: float
    max_drift_nm: float
    machine_bytes: Optional[int] = None   # this computer's RAM, if known

    @property
    def fits_in_memory(self) -> bool:
        """Is there room for the pairs?  Unknown memory counts as room.

        Half the machine is the bar: the table, its index and the rendered
        view are already resident, and the pair estimate is a floor.
        """
        if self.machine_bytes is None:
            return True
        return self.memory_bytes < 0.5 * self.machine_bytes

    def question(self, slow_seconds: float = 300.0) -> Optional[str]:
        """What to put to the user before starting, or None to just start."""
        if not self.fits_in_memory:
            return (f"{self}\n\nThis will not fit in memory and will most "
                    f"likely die after a long time in swap.\n\n"
                    f"{_CHEAPER}\n\nRun it anyway?")
        if self.seconds > slow_seconds:
            return (f"{self}\n\n{_CHEAPER}\n\nRun it?")
        return None

    def __str__(self) -> str:
        return (f"{_count(self.n_localizations)} localizations, about "
                f"{_count(self.n_pairs)} neighbour pairs within "
                f"{self.max_drift_nm:g} nm: {_duration(self.seconds)} and at "
                f"least {_bytes(self.memory_bytes)} of memory"
                + ("" if self.machine_bytes is None
                   else f" ({_bytes(self.machine_bytes)} in this machine)"))


_CHEAPER = ("The pair count grows with the square of the localization count "
            "and steeply with the search radius, so the levers are a smaller "
            "max drift (it is the neighbour radius -- use what the stage "
            "actually drifts, not a safe-looking round number), grouping, and "
            "a tighter filter on what the estimate is made from.")


def estimate_cost(locs: Localizations, settings: Optional[DriftSettings] = None,
                  select=None, pixelsize_nm: Optional[float] = None) -> DriftCost:
    """What a drift estimate on this table will cost, without running it.

    Counting the pairs outright is the expensive part of the run itself, so
    they are counted on a sample and scaled: the count grows as N^2 for a
    fixed field, which holds to a fraction of a percent on real data.  The
    whole thing takes well under a second on millions of localizations, which
    is what lets it run before every drift correction rather than on request.
    """
    settings = settings or DriftSettings()
    index = _selection(locs, select)
    n_selected = int(len(index))
    machine = _machine_memory()
    if n_selected < 2 or "frame" not in locs:
        return DriftCost(n_selected, 0.0, 0, 0.0, 0.0,
                         settings.max_drift_nm, machine)

    x, y, z = _positions_nm(locs, pixelsize_nm, settings.use_z)
    coords = np.column_stack([x[index], y[index], z[index]])
    frames = np.asarray(locs["frame"], dtype=np.int64)[index]

    sample, ratio = _cost_sample(coords, frames, settings, pixelsize_nm)
    n_estimate = max(2, int(round(n_selected * ratio)))

    pairs = _pairs_in_radius(sample, settings.max_drift_nm, n_estimate)

    levels = _sigma_levels(settings)
    evaluations = levels * _EVALUATIONS_PER_SIGMA_LEVEL
    once = pairs * (_SECONDS_PER_PAIR_SEARCH + evaluations * _SECONDS_PER_PAIR_EVALUATION)
    seconds = once + len(locs) * _SECONDS_PER_LOCALIZATION
    if settings.spline and settings.spline_knot_frames is None:
        # auto: both halves (about half the pairs each) at every spacing
        # tried, the first with the whole ladder and the rest at the target
        # alone, each with a search of its own; the error bar is theirs
        n_tried = len(knot_candidates(int(frames.max()) + 1))
        seconds += pairs * (n_tried * _SECONDS_PER_PAIR_SEARCH
                            + (levels + n_tried - 1) * _EVALUATIONS_PER_SIGMA_LEVEL
                            * _SECONDS_PER_PAIR_EVALUATION)
    elif settings.split_half:
        # each half of the field has about half the pairs, so the error bar
        # costs as much again
        seconds += once
    return DriftCost(n_localizations=n_estimate, n_pairs=pairs,
                     n_evaluations=evaluations, seconds=seconds,
                     memory_bytes=pairs * _BYTES_PER_PAIR,
                     max_drift_nm=settings.max_drift_nm, machine_bytes=machine)


def _pairs_in_radius(sample: np.ndarray, radius: float, n_total: int) -> float:
    """Pairs within `radius` among `n_total` points, from a sample of them."""
    from scipy.spatial import cKDTree

    if len(sample) > _PAIR_SAMPLE:
        # a fixed seed, so the same table gives the same estimate every run
        rng = np.random.default_rng(0)
        sample = sample[rng.choice(len(sample), _PAIR_SAMPLE, replace=False)]
    if len(sample) < 2:
        return 0.0
    tree = cKDTree(sample)
    pairs = (tree.count_neighbors(tree, radius) - len(sample)) / 2.0
    return float(pairs) * (n_total / len(sample)) ** 2


def _cost_sample(coords: np.ndarray, frames: np.ndarray, settings: DriftSettings,
                 pixelsize_nm: Optional[float]) -> Tuple[np.ndarray, float]:
    """Positions to estimate the pair count from, and what grouping will do.

    With `group` on, the estimate runs on grouped localizations, which are both
    fewer and differently distributed -- grouping is exactly what removes the
    densest, shortest-range pairs.  So the sample is *grouped* too: a stretch
    of frames from the middle of the acquisition, which is a fair sample of the
    field because every frame images the same one.  The ratio it groups by is
    what the whole table will group by.
    """
    if not settings.group:
        return coords, 1.0

    lo, hi = int(frames.min()), int(frames.max())
    n_frames = hi - lo + 1
    span = max(1, int(n_frames * min(1.0, 4.0 * _PAIR_SAMPLE / max(len(frames), 1))))
    start = lo + max(0, (n_frames - span) // 2)
    taken = (frames >= start) & (frames < start + span)
    if taken.sum() < 2:
        return coords, 1.0

    slice_table = Localizations({"x_nm": coords[taken, 0], "y_nm": coords[taken, 1],
                                 "z_nm": coords[taken, 2], "frame": frames[taken]})
    grouped = _grouped(slice_table, settings, pixelsize_nm)
    if len(grouped) < 2:
        return coords, 1.0
    return (np.column_stack([grouped["x_nm"], grouped["y_nm"], grouped["z_nm"]]),
            len(grouped) / float(taken.sum()))


def _report_evaluation(progress: Optional[Progress], state: dict,
                       expected: int, sigma: float) -> None:
    """Say where the optimizer is, at most once a second.

    Once a second rather than every evaluation because each one is a queued
    signal into the GUI thread, and on a small dataset they arrive hundreds of
    times a second.
    """
    if progress is None:
        return
    now = time.time()
    if now - state["reported"] < 1.0:
        return
    state["reported"] = now
    done = state["evaluations"]
    each = (now - state["started"]) / done
    left = max(0.0, (expected - done) * each)
    progress(f"sigma {sigma:.0f} nm: evaluation {done} of about {expected}, "
             f"{each:.2g} s each, ~{_duration(left)} left")


def _sigma_levels(settings: DriftSettings) -> int:
    """How many times the refinement loop runs the optimizer.

    Exactly, for the spline fit: from the initial width down to the target in
    steps of 1.5.  For the time-window fit it is a lower bound -- COMET's own
    loop keeps narrowing past the target until a step changes the drift more
    than the one before, which cannot be known before the run -- and the
    estimate says "about" for that reason as well.
    """
    sigma = (settings.initial_sigma_nm if settings.initial_sigma_nm is not None
             else settings.max_drift_nm / 3.0)
    target = settings.target_sigma_nm
    levels = 1
    while sigma > target and levels < 100:
        sigma = max(sigma / 1.5, target)
        levels += 1
    return levels


def _machine_memory() -> Optional[int]:
    if os.name == "nt":
        # no sysconf on Windows, and without this the memory warning never came there
        import ctypes

        class _Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                        ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                        ("total_page", ctypes.c_ulonglong), ("available_page", ctypes.c_ulonglong),
                        ("total_virtual", ctypes.c_ulonglong), ("available_virtual", ctypes.c_ulonglong),
                        ("available_extended", ctypes.c_ulonglong)]
        status = _Status()
        status.length = ctypes.sizeof(_Status)
        try:
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.total)
        except (AttributeError, OSError):
            pass
        return None
    try:
        return int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, ValueError, OSError):
        return None


def _count(n: float) -> str:
    for limit, suffix in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if n >= limit:
            return f"{n / limit:.1f} {suffix}"
    return f"{n:.0f}"


def _bytes(n: float) -> str:
    for limit, suffix in ((1e9, "GB"), (1e6, "MB"), (1e3, "kB")):
        if n >= limit:
            return f"{n / limit:.1f} {suffix}"
    return f"{n:.0f} B"


def _duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 5400:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} hours"


# --------------------------------------------------------------------- running
def estimate_drift(locs: Localizations, settings: Optional[DriftSettings] = None,
                   select=None, pixelsize_nm: Optional[float] = None,
                   display: bool = False,
                   progress: Optional[Progress] = None, stop=None) -> Drift:
    """Estimate drift from the selected localizations, zero where the
    settings' *reference* says (`Drift.referenced`); the rest is
    `_estimate_drift`'s."""
    settings = settings or DriftSettings()
    select = sure_fringes(locs, select, settings.sure_fringe)
    asked = settings
    choice = None
    if settings.spline and settings.spline_knot_frames is None:
        choice = choose_knot_frames(locs, settings, select, pixelsize_nm,
                                    display, progress, stop)
        settings = replace(settings, spline_knot_frames=choice.frames)
    # the passes and the halves run this again, each without the error bar
    whole = replace(settings, split_half=False)
    drift = _estimate_drift(locs, whole, select, pixelsize_nm, display,
                            progress, stop)
    if settings.split_half:
        if drift.matrix is not None:
            _log(display, "no error bar with a transformation: the halves of "
                          "the field have different centres", progress)
        elif choice is not None and choice.halves is not None:
            # the choice fitted both halves at this spacing already
            drift.halves = np.stack([h - h.mean(0) + drift.drift.mean(0)
                                     for h in choice.halves])
        else:
            drift.halves = split_halves(
                drift, locs, select, pixelsize_nm,
                lambda half: _estimate_drift(locs, whole, half, pixelsize_nm,
                                             display, progress, stop),
                display, progress)
    # the settings it ran with -- the spacing chosen -- so a saved curve
    # says it; the caller's, with auto, are what a run again repeats
    drift.settings = settings if choice is not None else asked
    drift.knot_choice = choice
    return drift.referenced(settings.reference)


@dataclass
class KnotChoice:
    """What `choose_knot_frames` chose, and from what: the spacing, the
    score of every spacing tried (lower is better, in nm^2 less a constant),
    and each half's curve at the chosen one -- (2, n, 3), the error bar's,
    for free -- or None."""
    frames: int
    scores: Dict[int, float]
    halves: Optional[np.ndarray] = None

    def __str__(self) -> str:
        tried = sorted(self.scores)
        return (f"knots every {self.frames} frames (auto, of "
                f"{tried[-1]}..{tried[0]}: where the halves of the field agree best)")


#: auto knot spacing: the coarsest tried is the movie over this many, each
#: next half the last, down to `KNOT_FINEST` frames and at most
#: `KNOT_CANDIDATES` spacings
KNOT_COARSEST = 4
KNOT_FINEST = 100
KNOT_CANDIDATES = 6
#: the spacing when there is too little to choose from (a half too sparse)
KNOT_FALLBACK = 2000


def knot_candidates(n_frames: int) -> List[int]:
    """The spacings auto tries, coarsest first."""
    out = []
    k = n_frames / KNOT_COARSEST
    while len(out) < KNOT_CANDIDATES and k >= KNOT_FINEST:
        out.append(int(round(k)))
        k /= 2.0
    return out or [max(10, n_frames)]


def choose_knot_frames(locs: Localizations, settings: DriftSettings, select=None,
                       pixelsize_nm: Optional[float] = None, display: bool = False,
                       progress: Optional[Progress] = None, stop=None) -> KnotChoice:
    """The knot spacing at which the curve is closest to the drift, chosen by
    cross-validation between the two halves of the field.

    Each half's curve at a spacing k is the drift, plus a bias b(k) both
    halves share -- the drift k is too coarse to follow -- plus noise of its
    own, n(k), which grows as k gets finer.  Against the *other* half at the
    finest spacing f, the mean square |A_k - B_f|^2 is b(k)^2 + n(k)^2 +
    n(f)^2 (less b(f)^2, small): the last terms are the same for every k, so
    where it is least, bias and noise balance.  A curve from the whole field
    has half a half's noise variance, n(k)^2 = |A_k - B_k|^2 / 2, so a
    quarter of |A_k - B_k|^2 is taken off; the score is then the whole
    curve's mean square error less a constant, and a finer spacing is
    chosen only where the drift it follows is more than the noise it adds.

    The halves are DME's, as the error bar's (`split_halves`).  Each half
    is fitted at the coarsest spacing with the whole sigma ladder and at
    every finer one from the last curve, at the target sigma alone, so a
    spacing costs a fraction of a fit; the merging is done once.  The fits
    are of the shift: a transformation, or the time-window fit, takes the
    spacing the shift chose.
    """
    all_frames = np.asarray(locs["frame"], dtype=np.int64)
    n_frames = int(all_frames.max()) + 1 if len(all_frames) else 0
    candidates = knot_candidates(n_frames)
    index = _selection(locs, select)
    if settings.rcc_prepass:
        # choose on what COMET is left to find: RCC is seconds, and runs
        # again in the estimate itself
        locs = _rcc_prepass(locs, replace(settings, spline_knot_frames=candidates[0]),
                            index, pixelsize_nm, display, progress, stop,
                            rcc_only=True).apply(locs, pixelsize_nm)
    table = locs[index]
    if settings.group:
        table = _grouped(table, settings, pixelsize_nm, display, progress)
    fit = replace(settings, group=False, split_half=False, rcc_prepass=False,
                  transformation="shift", spline=True)
    halves = _half_rows(table, np.arange(len(table)), pixelsize_nm)
    if halves is None:
        _log(display, f"knot spacing: too few to choose, {KNOT_FALLBACK} frames",
             progress)
        return KnotChoice(KNOT_FALLBACK, {})
    _log(display, f"choosing the knot spacing from {', '.join(map(str, candidates))} "
                  "frames, on the halves of the field", progress)
    curves: Dict[int, List[np.ndarray]] = {k: [] for k in candidates}
    try:
        for rows in halves:
            start = None
            for k in candidates:
                step = replace(fit, spline_knot_frames=k)
                if start is not None:
                    step = replace(step, initial_sigma_nm=settings.target_sigma_nm)
                curve = _estimate_spline(table, step, rows, pixelsize_nm, False,
                                         progress, stop, start=start,
                                         n_frames=n_frames).drift
                curves[k].append(curve - curve.mean(0))
                start = curve
    except (ValueError, MemoryError) as error:
        _log(display, f"knot spacing: a half could not be estimated ({error}); "
                      f"{KNOT_FALLBACK} frames", progress)
        return KnotChoice(KNOT_FALLBACK, {})
    finest = candidates[-1]
    af, bf = curves[finest]
    scores = {}
    for k in candidates:
        a, b = curves[k]
        cross = 0.5 * (np.mean((a - bf) ** 2) + np.mean((b - af) ** 2))
        scores[k] = float(cross - 0.25 * np.mean((a - b) ** 2))
    chosen = min(scores, key=scores.get)
    choice = KnotChoice(chosen, scores, np.stack(curves[chosen]))
    _log(display, str(choice), progress)
    return choice


def _half_rows(locs: Localizations, index: np.ndarray,
               pixelsize_nm: Optional[float]) -> Optional[List[np.ndarray]]:
    """``index`` cut in two at the median of x or y, whichever it spreads
    further along: DME's halves (`split_halves`), or None for too few."""
    if len(index) < 4:
        return None
    x, y, _ = _positions_nm(locs, pixelsize_nm, False)
    x, y = x[index], y[index]
    along = x if np.var(x) >= np.var(y) else y
    cut = float(np.median(along))
    return [index[along < cut], index[along >= cut]]


def split_halves(drift: Drift, locs: Localizations, select,
                 pixelsize_nm: Optional[float], estimate: Callable[[np.ndarray], Drift],
                 display: bool = False, progress: Optional[Progress] = None
                 ) -> Optional[np.ndarray]:
    """The drift estimated again from each half of the field, (2, n, 3),
    each moved to ``drift``'s mean; None if a half is too little to
    estimate from.

    The field is cut at the median of x or y, whichever the selection
    spreads further along -- DME's split (Cnossen et al. 2021).  A cut in
    space is a cut between molecules, so the halves share no molecule and
    their difference is noise; halves at random over localizations would
    share each molecule's repeats and say the noise is smaller than it is
    (docs/drift.md, "Two ways to be wrong").  ``estimate(index)`` makes a
    curve from the rows ``index`` of ``locs``.
    """
    rows_of = _half_rows(locs, _selection(locs, select), pixelsize_nm)
    if rows_of is None:
        return None
    halves = []
    for k, rows in enumerate(rows_of):
        _log(display, f"error bar: half {k + 1} of 2, {len(rows):,} localizations",
             progress)
        try:
            half = estimate(rows)
        except (ValueError, MemoryError) as error:
            _log(display, f"no error bar: half {k + 1} could not be "
                          f"estimated ({error})", progress)
            return None
        halves.append(half.drift - half.drift.mean(0) + drift.drift.mean(0))
    return np.stack(halves)


def _estimate_drift(locs: Localizations, settings: Optional[DriftSettings] = None,
                    select=None, pixelsize_nm: Optional[float] = None,
                    display: bool = False,
                    progress: Optional[Progress] = None, stop=None) -> Drift:
    """Estimate drift from the selected localizations.

    ``select`` is what to estimate *from*: a `LocFilter`, a boolean mask, an
    index array, or None for everything.  The result covers every frame of the
    input table, not only the selected ones.

    ``stop`` (a `threading.Event`, the plugin's `Context.stop`) ends the
    spline fit at its next cost evaluation by raising `plugins.Stopped`: a
    curve refined half way is not one to correct a table with.  The legacy
    time-window fit only looks before it starts.
    """
    _check_stop(stop, "before it started")
    from ._comet import comet_run_kd   # vendored; see _comet/
    from ._comet.core import drift_optimizer
    from ._comet.core.qc_utils import flag_flawed_segments_by_lift
    from ._comet.core.cpu_wrapper import cpu_wrapper_chunked_approx

    settings = settings or DriftSettings()
    if settings.quality_control and settings.spline:
        raise ValueError("quality control flags time windows, and the spline "
                         "fit has none; pass spline=False (method: time "
                         "windows) to use it")
    # The pass first: it runs this function again with its flag off, so
    # whichever fit is asked for -- spline or time windows -- does the
    # pass's work.  With the spline checked first, the default, "RCC first"
    # was skipped without a word, and the slow-run dialogue's "RCC first,
    # then COMET within 50 nm" ran one fit over 50 nm and no RCC.
    if settings.rcc_prepass:
        return _rcc_prepass(locs, settings, select, pixelsize_nm, display,
                            progress, stop)
    if settings.spline:
        return _estimate_spline(locs, settings, select, pixelsize_nm, display,
                                progress, stop)
    if settings.transformation != "shift":
        raise ValueError("a transformation is fitted as a spline in time; "
                         "the time-window fit has only the shift (method "
                         "spline, or transformation shift)")

    # Opt in to the two changes made to the vendored COMET (docs/drift.md); its
    # own defaults are untouched for anyone importing it directly.  Pairs
    # beyond 6 sigma are skipped, each less than e^-9 of a coincident pair:
    # 1.3x faster, and what the spline fit always does.
    drift_optimizer.CPU_WRAPPER = cpu_wrapper_chunked_approx
    drift_optimizer.LBFGSB_OPTIONS = dict(drift_optimizer.LBFGSB_OPTIONS,
                                          ftol=float(settings.optimizer_ftol))
    drift_optimizer.LBFGSB_OPTIONS_COARSE = None

    # the drift must cover every frame of the table it will be applied to,
    # whatever subset it is estimated from
    all_frames = np.asarray(locs["frame"], dtype=np.int64)
    n_frames = int(all_frames.max()) + 1 if len(all_frames) else 0

    backend = "cpu_qc" if settings.quality_control else "cpu"
    drift_optimizer.LAST_QUALITY_CONTROL = None
    drift_optimizer.FLAG_SEGMENTS = lambda q_obs, q_null: flag_flawed_segments_by_lift(
        q_obs, q_null, settings.min_lift)

    source = locs[_selection(locs, select)]
    if settings.group:
        source = _grouped(source, settings, pixelsize_nm, display, progress)
    x, y, z = _positions_nm(source, pixelsize_nm, settings.use_z)
    dataset = np.column_stack([x, y, z,
                               np.asarray(source["frame"], dtype=np.float64)])
    if len(dataset) < 2:
        raise ValueError("need at least two localizations to estimate drift")
    # COMET reports through its own `display`; from here it is one long call,
    # so say what was handed to it before it starts
    _log(display, f"estimating drift from {len(dataset):,} localizations in "
                  f"time windows (neighbours within {settings.max_drift_nm:g} nm)",
         progress)

    # COMET's `display` is both its progress log and a blocking `plt.show()`;
    # we want the log, and to draw the drift ourselves when asked (Drift.plot)
    with _without_blocking_plots(display):
        drift = comet_run_kd(
            dataset,
            segmentation_mode=2,            # frames per window
            segmentation_var=settings.segmentation_var,
            max_drift_nm=settings.max_drift_nm,
            target_sigma_nm=settings.target_sigma_nm,
            initial_sigma_nm=settings.initial_sigma_nm,
            # COMET's defaults: no running mean, every localization, and the
            # windows joined by an interpolating cubic spline (its Catmull-Rom
            # held the first and last window flat)
            boxcar_width=1,
            interpolation_method="cubic",
            max_locs_per_segment=None,
            mode=backend,
            display=display,
            # an upfront pair-count estimate: the neighbour search runs over the
            # whole dataset at once, and is where too large a max_drift_nm turns
            # into minutes and gigabytes.  Better warned before than after.
            pair_indices_safety_check=True,
            # the estimate is made from a subset, but must cover every frame of
            # the table it will be applied to
            min_max_frames=(0, n_frames - 1),
            z_factor=float(settings.sigma_z_factor),
            axial_max_drift_nm=settings.axial_max_drift_nm,
        )
    quality = drift_optimizer.LAST_QUALITY_CONTROL
    found = Drift(drift[:, :3], settings, n_used=len(dataset),
                  flagged_windows=None if quality is None else quality["flagged"])
    # the windows' drifts are what the box holds; the curve through them is
    # close enough to them to say whether one met it
    found.limited = limits_reached(drift[:, :3].T, curve_limits(settings))
    return found


def _spline_basis(x, n_coefficients: int, lo: float, hi: float, degree: int = 3):
    """Cubic B-spline design matrix: row per point, column per coefficient."""
    from scipy.interpolate import BSpline

    interior = np.linspace(lo, hi, n_coefficients - degree + 1)
    knots = np.concatenate([np.full(degree, lo), interior, np.full(degree, hi)])
    return BSpline.design_matrix(np.clip(np.asarray(x, dtype=float), lo, hi),
                                 knots, degree)


def _estimate_spline(locs: Localizations, settings: DriftSettings, select,
                     pixelsize_nm: Optional[float], display: bool,
                     progress: Optional[Progress] = None, stop=None,
                     start: Optional[np.ndarray] = None,
                     n_frames: Optional[int] = None) -> "Drift":
    """Fit drift as a spline in time, with no segmentation at all.

    The optimizer's variables are the spline's coefficients; the cost and its
    gradient are COMET's, over the same neighbour pairs.  Each localization
    carries its own frame, so `mu` handed to the kernel is the drift *per
    frame*, and the chain rule to the coefficients is one matrix product.

    ``start`` is a per-frame curve to start from instead of none, projected
    onto this spline (`choose_knot_frames`, a finer spacing from a coarser
    one's curve), and ``n_frames`` the frames the curve covers when not the
    table's own.
    """
    from ._comet.core.cpu_wrapper import cpu_wrapper_chunked_approx
    from ._comet.core.pair_indices import pair_indices_kdtree
    from scipy.optimize import minimize

    if n_frames is None:
        all_frames = np.asarray(locs["frame"], dtype=np.int64)
        n_frames = int(all_frames.max()) + 1 if len(all_frames) else 0

    source = locs[_selection(locs, select)]
    if settings.group:
        source = _grouped(source, settings, pixelsize_nm, display, progress)
    x, y, z = _positions_nm(source, pixelsize_nm, settings.use_z)
    coords = np.ascontiguousarray(np.column_stack([x, y, z]), dtype=np.float32)
    frames = np.ascontiguousarray(source["frame"], dtype=np.int32)
    z_factor = float(settings.sigma_z_factor)
    variances = None
    if settings.precision_weights and settings.transformation == "shift":
        variances = precision_variances(source, bool(np.any(z)))
        if variances is None:
            _log(display, "no precision weights: the table has no xy_err_nm",
                 progress)

    # One uninterruptible scipy call that has to hold every pair at once, so
    # this is where too large a radius turns into swap and a dead process.
    # `estimate_cost` is what stands in front of it; say what is being asked
    # for, so a run that dies here says so in the log.
    _log(display, f"searching for neighbour pairs within "
                  f"{settings.max_drift_nm:g} nm among {len(coords):,} "
                  f"localizations", progress)
    idx_i, idx_j, ok = pair_indices_kdtree(coords, settings.max_drift_nm)
    if not ok:
        raise MemoryError("the neighbour search ran out of memory; reduce "
                          "max_drift_nm or use group=True")

    n_coefficients = _n_coefficients(n_frames, settings.spline_knot_frames)
    basis = _spline_basis(np.arange(n_frames), n_coefficients, 0.0, n_frames - 1.0)
    basis_t = basis.T.tocsr()
    transformed = settings.transformation != "shift"
    # z on knots of its own (`DriftSettings.z_knot_frames`): the variables
    # are then x and y's coefficients on the one basis and z's on the other,
    # (n_coefficients, 2) and (n_z,) flattened one after the other
    z_knots = z_knot_frames(settings, locs)
    split_z = (not transformed and bool(np.any(z))
               and _n_coefficients(n_frames, z_knots) != n_coefficients)
    if split_z:
        n_z = _n_coefficients(n_frames, z_knots)
        basis_z = _spline_basis(np.arange(n_frames), n_z, 0.0, n_frames - 1.0)
        basis_z_t = basis_z.T.tocsr()
    n_curve = n_coefficients * 2 + n_z if split_z else n_coefficients * 3
    _log(display, f"spline drift: {n_coefficients} coefficients over {n_frames} "
                  f"frames" + (f" ({n_z} in z)" if split_z else "")
                  + f", {len(idx_i):,} pairs"
                  + (", weighted by precision" if variances is not None else "")
                  + (f", z width {z_factor:.2f}x lateral" if z_factor != 1.0 else ""),
         progress)
    if transformed:
        model = _TransformationFit(settings, coords, n_frames, display, progress)
        coords = model.coords

    penalty = float(settings.spline_penalty)
    if penalty:
        # second differences of the coefficients: what "not oscillating" means
        d2 = np.diff(np.eye(n_coefficients), 2, axis=0)
        curvature = d2.T @ d2
        if split_z:
            d2 = np.diff(np.eye(n_z), 2, axis=0)
            curvature_z = d2.T @ d2

    def curve(flat):
        """The coefficients as the optimizer holds them -> the drift per
        frame, (n_frames, 3), and the coefficients themselves."""
        if not split_z:
            c = flat[:n_curve].reshape(n_coefficients, 3)
            return np.ascontiguousarray(basis @ c), c
        c = flat[:n_coefficients * 2].reshape(n_coefficients, 2)
        cz = flat[n_coefficients * 2:n_curve]
        return np.ascontiguousarray(np.column_stack([basis @ c, basis_z @ cz])), (c, cz)

    # Every evaluation costs the same -- one pass over the pairs -- so two of
    # them are enough to say how long the rest will take.  The total is only
    # approximate (L-BFGS-B decides when it is done), which the wording says.
    state = {"evaluations": 0, "started": time.time(), "reported": 0.0}
    expected = _sigma_levels(settings) * _EVALUATIONS_PER_SIGMA_LEVEL

    def objective(flat, sigma, factor):
        # raising here is how the optimizer is left: it has no stop of its own
        _check_stop(stop, f"at sigma {sigma:.0f} nm")
        mu, c = curve(flat)
        if transformed:
            value, gradient, extra = model.cost(
                flat[n_curve:], mu, frames, idx_i, idx_j, sigma,
                factor, penalty, z_factor)
        else:
            value, gradient = cpu_wrapper_chunked_approx(
                mu, coords, frames, idx_i, idx_j, sigma, factor,
                z_factor=z_factor, variances=variances)
        gradient = gradient.reshape(n_frames, 3)
        if split_z:
            c, cz = c
            lateral = basis_t @ gradient[:, :2]
            axial = basis_z_t @ gradient[:, 2]
            if penalty:
                value += penalty * float((c * (curvature @ c)).sum()
                                         + cz @ (curvature_z @ cz))
                lateral = lateral + 2.0 * penalty * (curvature @ c)
                axial = axial + 2.0 * penalty * (curvature_z @ cz)
            gradient = np.concatenate([np.asarray(lateral).ravel(),
                                       np.asarray(axial).ravel()])
        else:
            gradient = basis_t @ gradient
            if penalty:
                value += penalty * float((c * (curvature @ c)).sum())
                gradient = gradient + 2.0 * penalty * (curvature @ c)
        state["evaluations"] += 1
        _report_evaluation(progress, state, expected, sigma)
        if transformed:
            return value, np.concatenate([gradient.ravel(), extra])
        return value, gradient.ravel()

    sigma = (settings.initial_sigma_nm if settings.initial_sigma_nm is not None
             else settings.max_drift_nm / 3.0)
    target = settings.target_sigma_nm
    limit = curve_limits(settings)
    if split_z:
        per_axis = np.concatenate([np.tile(limit[:2], n_coefficients), np.full(n_z, limit[2])])
    else:
        per_axis = np.tile(limit, n_coefficients)
    # a transformation's own variables keep the lateral box they always had
    per_axis = np.concatenate([per_axis, np.full(model.n_variables if transformed else 0,
                                                 limit[0])])
    bounds = [(-b, b) for b in per_axis]
    coefficients = np.zeros(n_curve + (model.n_variables if transformed else 0))
    if start is not None and not transformed:
        coefficients[:n_curve] = _projected(start, basis, basis_z if split_z else None)
    while True:
        result = minimize(objective, coefficients, args=(sigma, 1.0), jac=True,
                          method="L-BFGS-B", bounds=bounds,
                          options={"ftol": settings.optimizer_ftol, "gtol": 1e-5,
                                   "maxls": 40})
        coefficients = result.x
        _log(display, f"  sigma {sigma:6.1f} nm: {result.nfev} evaluations, "
                      f"cost {result.fun:.6g}", progress)
        state["reported"] = 0.0          # the next evaluation line starts fresh
        if sigma <= target:
            break
        sigma = max(sigma / 1.5, target)

    drift, c = curve(coefficients)
    drift = np.asarray(drift)
    # a B-spline lies within its coefficients, so it is they that meet the box
    if split_z:
        reached = limits_reached([c[0][:, 0], c[0][:, 1], c[1]], limit)
    else:
        reached = limits_reached(c.T, limit)
    if not transformed:
        found = Drift(drift, settings, n_used=len(coords))
    else:
        found = Drift(drift, settings, n_used=len(coords),
                      matrix=model.matrices(coefficients[n_curve:]),
                      centre_nm=model.centre, transformation=settings.transformation)
    found.limited = reached
    return found


#: the box L-BFGS-B holds COMET's curve in, as a multiple of the max drift --
#: upstream's `drift_max_bound_factor`, the same in both fits
BOUND_FACTOR = 2.0
#: how near its box a curve must come to have run into it.  An estimate that
#: stopped there sits on it, to the rounding of the optimizer; one that only
#: came close is left alone.
LIMIT_SHARE = 0.98
AXES = ("x", "y", "z")


def curve_limits(settings: DriftSettings) -> np.ndarray:
    """How far COMET's curve may go per axis, nm: twice *max drift* in x and
    y, twice *max axial drift* (else *max drift*) in z."""
    axial = settings.axial_max_drift_nm or settings.max_drift_nm
    return BOUND_FACTOR * np.array([settings.max_drift_nm, settings.max_drift_nm, axial],
                                   dtype=float)


def limits_reached(values, limits) -> Dict[str, float]:
    """The axes whose values reach their limit: ``values`` one array per axis
    (x, y, z), ``limits`` one number per axis; ``{"z": 600.0}``."""
    reached = {}
    for axis, v, limit in zip(AXES, values, limits):
        v = np.asarray(v, dtype=float)
        if v.size and limit > 0 and np.nanmax(np.abs(v)) >= LIMIT_SHARE * limit:
            reached[axis] = float(limit)
    return reached


#: the setting that widens each limit an axis can run into: COMET's own, and
#: the RCC first pass's (`_rcc_prepass`, "RCC x")
LIMIT_FIELDS = {"x": "max_drift_nm", "y": "max_drift_nm", "xy": "max_drift_nm",
                "z": "axial_max_drift_nm", "RCC xy": "rcc_prepass_max_drift_nm",
                "RCC z": "axial_max_drift_nm"}
LIMIT_LABELS = {"max_drift_nm": "max drift", "axial_max_drift_nm": "max axial drift",
                "rcc_prepass_max_drift_nm": "RCC max drift"}


def limit_warning(drift: "Drift") -> str:
    """What to say about a curve that ran into its limit, "" when none did."""
    if not drift.limited:
        return ""
    axes = ", ".join(f"{axis} at {limit:g} nm" for axis, limit in drift.limited.items())
    names = dict.fromkeys(LIMIT_LABELS[LIMIT_FIELDS[axis]] for axis in drift.limited)
    return (f"the drift ran into the limit of what the estimate can find ({axes}): "
            "it is probably larger than was found -- run it again with a larger "
            + " and ".join(names))


def widened(settings, limited: Dict[str, float]):
    """``settings`` with every limit ``limited`` names doubled, and what
    changed, ``{field: new value}``: the settings to run again with."""
    from .rcc import RCCSettings

    changes = {}
    for axis in limited:
        name = LIMIT_FIELDS[axis]
        if not hasattr(settings, name) or name in changes:
            continue
        now = getattr(settings, name)
        if now is None:              # auto: what it stands for
            now = (RCCSettings().max_drift_nm if name == "rcc_prepass_max_drift_nm"
                   else settings.max_drift_nm)
        changes[name] = 2.0 * float(now)
    return replace(settings, **changes), changes


def _projected(curve: np.ndarray, basis, basis_z=None) -> np.ndarray:
    """The coefficients whose spline is closest to ``curve`` (n_frames, 3),
    flattened as `_estimate_spline`'s optimizer holds them: least squares
    on the B-spline basis, x and y (and z, unless ``basis_z``) together."""
    def fit(b, values):
        b = b.tocsr() if hasattr(b, "tocsr") else b
        normal = (b.T @ b).toarray() if hasattr(b, "toarray") else b.T @ b
        return np.linalg.lstsq(normal, np.asarray(b.T @ values), rcond=None)[0]
    curve = np.asarray(curve, dtype=float)
    if basis_z is None:
        return fit(basis, curve).ravel()
    return np.concatenate([fit(basis, curve[:, :2]).ravel(),
                           fit(basis_z, curve[:, 2]).ravel()])


def precision_variances(locs: Localizations, use_z: bool) -> Optional[np.ndarray]:
    """Each localization's precision squared per axis, (n, 3), for the
    precision weights; None where the table has no ``xy_err_nm``.

    z is zero where z is not corrected (the axis then carries nothing), and
    where z is but the table has no ``z_err_nm``.  A missing or non-finite
    precision counts as the median one, not as perfect.
    """
    if "xy_err_nm" not in locs or not len(locs):
        return None
    xy = np.asarray(locs["xy_err_nm"], dtype=np.float64)
    z = (np.asarray(locs["z_err_nm"], dtype=np.float64)
         if use_z and "z_err_nm" in locs else np.zeros(len(xy)))
    out = np.column_stack([xy, xy, z]) ** 2
    for axis in range(3):
        bad = ~np.isfinite(out[:, axis])
        if bad.any():
            good = out[~bad, axis]
            out[bad, axis] = np.median(good) if len(good) else 0.0
    return np.ascontiguousarray(out)


# A 4Pi table's z on auto: knots this many times closer than x and y's.  On
# Cell01 (docs/4pi.md §31) 250 frames against 2000 followed the cavity's
# wander that *4Pi z*'s 1000-frame windows left in z (correlation 0.84 with
# that wander measured in 100-frame windows), at a split-half noise of
# 0.29 nm in z against 0.16 -- and left x and y as they were.  *4Pi z*'s
# smooth curve (§37) leaves less, 0.95 nm on a simulation, and knots this
# close still follow it better: 0.74 nm against 1.08.
FOURPI_Z_KNOTS = 8


def sure_fringes(locs: Localizations, select, probability: float):
    """``select`` narrowed to the rows whose fringe is at least
    ``probability`` sure (*4Pi z*'s ``fringe_probability``); as it was for a
    table without one, or a probability of 0."""
    if not probability or "fringe_probability" not in locs:
        return select
    index = _selection(locs, select)
    sure = np.asarray(locs["fringe_probability"])[index] >= probability
    return index[sure]


def is_fourpi(locs: Optional[Localizations]) -> bool:
    """A table whose z is a 4Pi phase's, through *4Pi z*."""
    return locs is not None and "phase_rad" in locs and "fringe_probability" in locs


def z_knot_frames(settings: DriftSettings,
                  locs: Optional[Localizations] = None) -> Optional[int]:
    """The z curve's knot spacing: *z knot spacing*, or on auto the knot
    spacing -- an eighth of it for a 4Pi table (`FOURPI_Z_KNOTS`)."""
    if settings.z_knot_frames is not None:
        return int(settings.z_knot_frames)
    if settings.spline_knot_frames is None:     # auto, not chosen yet
        return None
    if is_fourpi(locs):
        return max(10, int(settings.spline_knot_frames) // FOURPI_Z_KNOTS)
    return int(settings.spline_knot_frames)


def _n_coefficients(n_frames: int, knot_frames: int) -> int:
    return max(4, int(round(n_frames / knot_frames)) + 3)


class _TransformationFit:
    """The transformation half of the spline fit (`DriftSettings.transformation`).

    A(t) = I + sum_p theta_p(t) E_p over the model's generators, each theta_p
    a cubic B-spline with its own knots.  Three choices keep the fit well
    posed:

    * **Zero mean.**  The overlap only sees how the transformation *changes*
      -- the cost divides out a transformation common to both frames of a
      pair (`csrc/drift.hpp`, `transformed_cost_and_gradient`) -- so a
      constant theta is free, as a constant drift is.  The coefficients are
      kept to zero mean by optimising in an orthonormal basis of the
      zero-sum vectors, rather than left to wander along that direction.
    * **Units of nm, per axis.**  theta is ~1e-4 where the drift
      coefficients are tens of nm; L-BFGS-B steps both with one scale.  So
      each variable is theta times the half-width of the data along the axis
      its generator multiplies -- how far it moves the outermost
      localizations.  Along z that is a few hundred nm, not the field's ten
      um: an entry acting on z was otherwise free to swing by thousands of
      ppm for a nanometre of movement, which the overlap cannot see.
    * **A pull towards no change** (*transformation penalty*), in those
      units: lambda S / (n sigma^2) times the sum of the squared variables,
      S the overlap at the start of the width step and n the number of
      variables.  Moving every variable by sigma costs lambda times the
      overlap, so a parameter the data pin down hardly feels it, and one
      they say little about stays near none.
    """

    def __init__(self, settings: DriftSettings, coords: np.ndarray,
                 n_frames: int, display: bool, progress):
        from scipy.linalg import null_space

        scales, generators = TRANSFORMATIONS[settings.transformation]
        positions = np.asarray(coords, dtype=np.float64)
        if scales != "xy" and not np.any(positions[:, 2]):
            raise ValueError(f"{settings.transformation} needs z: the table "
                             "has no z_nm, or correct z is off")
        lo, hi = positions.min(axis=0), positions.max(axis=0)
        # the midpoint of the data, as SMAP: the shift is free, so the centre
        # only decides how the correction splits into shift and transformation
        self.centre = (lo + hi) / 2.0
        self.coords = np.ascontiguousarray(positions - self.centre, dtype=np.float32)
        self.scales = scales
        self.generators = np.stack([e for _, e in generators])
        half = np.maximum((hi - lo) / 2.0, 1.0)
        # the half-width along the axes each generator multiplies (its columns)
        self.radius = np.array([half[np.any(e != 0, axis=0)].max()
                                for e in self.generators])
        knots = settings.transformation_knot_frames or settings.spline_knot_frames
        self.n_coefficients = _n_coefficients(n_frames, knots)
        self.basis = _spline_basis(np.arange(n_frames), self.n_coefficients,
                                   0.0, n_frames - 1.0)
        self.basis_t = self.basis.T.tocsr()
        self.zero_mean = null_space(np.ones((1, self.n_coefficients)))
        self.n_variables = len(self.generators) * (self.n_coefficients - 1)
        self.curvature = None
        if settings.spline_penalty:
            d2 = np.diff(np.eye(self.n_coefficients), 2, axis=0)
            self.curvature = d2.T @ d2
        self.prior = float(settings.transformation_penalty)
        # the pull is on the relative change, theta, in units of the widest
        # axis's: (radius_max / radius_p)^2 on the nm variables, so an entry
        # acting on a thin z is held a thousand times harder than one acting
        # across the field -- a change of a few hundred nm of depth is what
        # the data say least about
        self.prior_weights = (self.radius.max() / self.radius) ** 2
        self._overlap = {}    # sigma -> the overlap at the step's first evaluation
        _log(display, f"{settings.transformation}: {len(self.generators)} "
                      f"parameter(s), {self.n_coefficients} coefficients each, "
                      f"about ({self.centre[0]:.0f}, {self.centre[1]:.0f}) nm",
             progress)

    def _variables(self, flat):
        """(n_gen, n_coefficients - 1) in the zero-sum basis, nm."""
        return flat.reshape(len(self.generators), self.n_coefficients - 1)

    def _theta_coefficients(self, flat):
        return (self.zero_mean @ self._variables(flat).T) / self.radius

    def matrices(self, flat) -> np.ndarray:
        theta = self.basis @ self._theta_coefficients(flat)
        return np.eye(3) + np.einsum("fp,pij->fij", theta, self.generators)

    def _scale_factors(self, matrix):
        """g_xy, g_z per frame (the inverse scales the kernel divides out),
        and a function of their gradients that gives the gradient with
        respect to the matrix; None where a frame's transformation is no
        physical one."""
        xy = matrix[:, :2, :2]
        if self.scales == "3d":
            det = np.linalg.det(matrix)
            if np.any(det <= 0):
                return None
            g = det ** (-1.0 / 3.0)

            def chain(d_gxy, d_gz):
                # g = det(A)^(-1/3): dg/dA = -g/3 A^-T
                d = np.zeros_like(matrix)
                d += (((d_gxy + d_gz) * g / -3.0)[:, None, None]
                      * np.linalg.inv(matrix).transpose(0, 2, 1))
                return d
            return g, g, chain
        det = np.linalg.det(xy)
        zz = matrix[:, 2, 2]
        if np.any(det <= 0) or np.any(zz <= 0):
            return None
        g_xy = det ** -0.5
        g_z = 1.0 / zz if self.scales == "xy+z" else np.ones_like(zz)

        def chain(d_gxy, d_gz):
            d = np.zeros_like(matrix)
            d[:, :2, :2] = ((d_gxy * g_xy / -2.0)[:, None, None]
                            * np.linalg.inv(xy).transpose(0, 2, 1))
            if self.scales == "xy+z":
                d[:, 2, 2] = -d_gz / zz ** 2
            return d
        return g_xy, g_z, chain

    def cost(self, flat, mu, frames, idx_i, idx_j, sigma, factor, penalty,
             z_factor=1.0):
        """(cost, d/d mu per frame, d/d the transformation's variables), signs
        as the optimizer minimises them."""
        from . import _drift
        from ._comet.core.cpu_wrapper import CUTOFF_SIGMAS

        matrix = self.matrices(flat)
        scales = self._scale_factors(matrix)
        if scales is None:     # beyond any physical transformation
            return np.inf, np.zeros(mu.size), np.zeros(flat.size)
        g_xy, g_z, chain = scales
        params = np.ascontiguousarray(np.column_stack(
            [matrix.reshape(-1, 9), mu, g_xy, g_z]))
        total, gradient = _drift.transformed_cost_and_gradient(
            self.coords, frames, idx_i, idx_j, params, float(sigma),
            float(factor), float(CUTOFF_SIGMAS), z_factor=float(z_factor))
        gradient = -gradient
        d_matrix = (gradient[:, :9].reshape(-1, 3, 3)
                    + chain(gradient[:, 12], gradient[:, 13]))
        d_theta = np.einsum("fij,pij->fp", d_matrix, self.generators)
        # to the variables: theta coefficients = Z q / radius
        d_flat = (self.zero_mean.T @ (self.basis_t @ d_theta)).T / self.radius[:, None]
        value = -float(total)
        q = self._variables(flat)
        if penalty and self.curvature is not None:
            c = self.zero_mean @ q.T                         # (n_coef, n_gen), nm
            value += penalty * float((c * (self.curvature @ c)).sum())
            d_flat = d_flat + 2.0 * penalty * (self.zero_mean.T
                                               @ (self.curvature @ c)).T
        if self.prior:
            overlap = self._overlap.setdefault(float(sigma), abs(value))
            weight = (self.prior * overlap / (self.n_variables * sigma ** 2)
                      * self.prior_weights[:, None])
            value += float((weight * q * q).sum())
            d_flat = d_flat + 2.0 * weight * q
        return value, gradient[:, 9:12], d_flat.ravel()


# What a caller is told while this runs.  The GUI passes the plugin panel's
# `ctx.report`, the command line passes `print` through `display`.
Progress = Callable[[str], None]


def _check_stop(stop, where: str) -> None:
    """Raise `plugins.Stopped` if ``stop`` is set."""
    if stop is not None and stop.is_set():
        from .plugins import Stopped
        raise Stopped(f"COMET stopped {where}: nothing was corrected")


def _log(enabled: bool, message: str, progress: Optional[Progress] = None) -> None:
    if progress is not None:
        progress(message)
    if enabled:
        print(message)


def _rcc_prepass(locs: Localizations, settings: DriftSettings, select,
                 pixelsize_nm: Optional[float], display: bool,
                 progress: Optional[Progress] = None, stop=None,
                 rcc_only: bool = False) -> "Drift":
    """RCC for the bulk of the drift, then COMET for what is left of it.

    The two are drift of the same sample measured one after the other, so they
    add -- or, with a transformation, compose.  ``rcc_only``: the first pass
    alone (`choose_knot_frames` chooses on what it leaves).
    """
    from .rcc import RCCSettings, estimate_drift_rcc

    # no error bar of its own: it is a pass, and COMET's halves (if asked)
    # run the whole of this again
    rcc = RCCSettings(n_timepoints=settings.rcc_prepass_windows, split_half=False,
                      sure_fringe=settings.sure_fringe,
                      use_z=settings.use_z, group=settings.group,
                      group_dx_nm=settings.group_dx_nm, group_dt=settings.group_dt)
    if settings.rcc_prepass_max_drift_nm:
        rcc = replace(rcc, max_drift_nm=float(settings.rcc_prepass_max_drift_nm))
    if settings.axial_max_drift_nm:
        rcc = replace(rcc, axial_max_drift_nm=float(settings.axial_max_drift_nm))
    _log(display, f"pass 1 of 2: RCC over {rcc.n_timepoints} time windows, "
                  f"within {rcc.max_drift_nm:g} nm", progress)
    coarse = estimate_drift_rcc(locs, rcc, select, pixelsize_nm, display,
                                stop=stop)
    # a limit RCC ran into is widened by its own field (`LIMIT_FIELDS`)
    coarse.limited = {f"RCC {axis}": limit for axis, limit in coarse.limited.items()}
    if rcc_only:
        return coarse
    _log(display, f"pass 2 of 2: COMET within {settings.max_drift_nm:g} nm of "
                  "what RCC left", progress)
    fine = estimate_drift(coarse.apply(locs, pixelsize_nm),
                          replace(settings, rcc_prepass=False),
                          select, pixelsize_nm, display, progress, stop)
    return coarse.then(fine, settings=settings, n_used=fine.n_used,
                       flagged_windows=fine.flagged_windows, method="rcc+comet")


def correct_drift(locs: Localizations, settings: Optional[DriftSettings] = None,
                  select=None, pixelsize_nm: Optional[float] = None,
                  display: bool = False, progress: Optional[Progress] = None,
                  stop=None):
    """Estimate from the selection, correct everything.  Returns (locs, drift)."""
    drift = estimate_drift(locs, settings, select, pixelsize_nm, display,
                           progress, stop)
    _log(display, f"applying the drift to {len(locs):,} localizations", progress)
    return drift.apply(locs, pixelsize_nm), drift


# ----------------------------------------------------------------------- saving
def drift_corrected_path(path) -> Path:
    """``foo.hdf5`` -> ``foo_driftc.hdf5``."""
    path = Path(path)
    return path.with_name(path.stem + "_driftc" + (path.suffix or ".hdf5"))


def save_drift_corrected(path, locs: Localizations, drift: Drift) -> Path:
    """Write the corrected table, with the drift curve alongside it.

    The file is an ordinary smappy localization file -- the viewer and every
    other reader take it as it is -- plus a ``/drift`` group, so the correction
    that was applied can be inspected or undone later.
    """
    import h5py

    from .io.hdf5 import save_localizations

    from . import _comet

    path = save_localizations(path, locs)
    with h5py.File(path, "a") as f:
        group = f.create_group("drift")
        for axis, name in enumerate(("x_nm", "y_nm", "z_nm")):
            group.create_dataset(name, data=drift.drift[:, axis].astype(np.float32))
        if drift.times_s is None:
            group.create_dataset("frame", data=drift.frames.astype(np.int64))
        else:
            group.create_dataset("time_s", data=drift.times_s)
        group.attrs["reference"] = drift.reference
        if drift.matrix is not None:
            # the correction's matrix per frame and the point it acts about
            group.create_dataset("matrix", data=drift.matrix)
            group.attrs["centre_nm"] = drift.centre_nm
            group.attrs["transformation"] = drift.transformation
        # the estimator is somebody else's published method: say so in the file,
        # so a result can be traced -- and cited -- back to it
        if "comet" in drift.method:
            group.attrs["method"] = _comet.UPSTREAM
            group.attrs["method_version"] = _comet.__version__
        if "rcc" in drift.method:
            group.attrs["prepass" if "comet" in drift.method else "method"] = \
                "RCC (Wang et al. 2014)"
        if "comet" not in drift.method and "rcc" not in drift.method:
            # the beads' fits (fiducials, MBM) are no published estimator;
            # the name alone says what made the curve
            group.attrs["smappy_method"] = drift.method
    return path


def load_drift(path) -> Drift:
    """Read the drift curve stored next to a corrected table."""
    import h5py

    with h5py.File(path, "r") as f:
        group = f["drift"]
        drift = np.column_stack([group[name][()]
                                 for name in ("x_nm", "y_nm", "z_nm")])
        method = str(group.attrs.get("method", ""))
        prepass = "prepass" in group.attrs
        reference = str(group.attrs.get("reference", "as estimated"))
        matrix = group["matrix"][()] if "matrix" in group else None
        centre = group.attrs.get("centre_nm")
        transformation = str(group.attrs.get("transformation", "shift"))
        times = group["time_s"][()] if "time_s" in group else None
        kept = str(group.attrs.get("smappy_method", ""))
    name = kept or ("rcc+comet" if prepass else "rcc" if method.startswith("RCC")
                    else "comet")
    return Drift(drift, method=name, reference=reference, matrix=matrix,
                 centre_nm=centre, transformation=transformation, times_s=times)


# ---------------------------------------------------------------------- helpers
MERGE_DX_NM = 50.0      # the merge settings without a session: the session's
MERGE_DT = 1            # own defaults (`session.DEFAULT_GROUP_SETTINGS`)


def merge_values(session) -> Tuple[float, int]:
    """The distance and dark frames ``session`` merges blinks with, or the
    defaults without one.

    The session may merge by precision instead of a fixed distance; the
    drift estimate links by a fixed distance only (it needs no precision
    column, and works on a table in pixels), so it takes the largest distance
    that mode allows, `dx_max`.
    """
    merge = getattr(session, "group_settings", None)
    if merge is None:
        return MERGE_DX_NM, MERGE_DT
    dx = merge.dx if merge.link == "fixed" else merge.dx_max
    return float(dx), int(merge.dt)


def merge_from_session(settings, session):
    """``settings`` (`DriftSettings` or `RCCSettings`) with the merge distance
    and dark frames left on auto taken from ``session``: what a plugin runs
    with, and records, so that the log says the numbers that were used."""
    dx, dt = merge_values(session)
    changes = {}
    if settings.group_dx_nm is None:
        changes["group_dx_nm"] = dx
    if settings.group_dt is None:
        changes["group_dt"] = dt
    return replace(settings, **changes) if changes else settings


def _grouped(locs: Localizations, settings: "DriftSettings",
             pixelsize_nm: Optional[float], display: bool = False,
             progress: Optional[Progress] = None) -> Localizations:
    """Collapse each emitter's blink into one localization before estimating."""
    from .group import GroupSettings, group

    dx = MERGE_DX_NM if settings.group_dx_nm is None else settings.group_dx_nm
    dt = MERGE_DT if settings.group_dt is None else settings.group_dt
    if "x_nm" not in locs:  # a table in pixels; the linking radius is in nm
        dx /= _pixelsize_nm(locs, pixelsize_nm)
    _log(display, f"grouping {len(locs):,} localizations", progress)
    grouped, _ = group(locs, GroupSettings(dx=dx, dt=dt))
    _log(display, f"grouped {len(locs):,} localizations into {len(grouped):,} "
                  f"blinks", progress)
    return grouped


@contextmanager
def _without_blocking_plots(active: bool):
    """Let COMET log its progress without stopping in its own `plt.show()`.

    Its diagnostic figures are closed again; a drift curve is one line here
    (`Drift.plot`) and belongs where the caller decides to draw it.
    """
    if not active:
        yield
        return
    try:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError("plotting the drift needs matplotlib: "
                              "pip install smappy-smlm[drift]") from None
    except ImportError:
        yield
        return
    existing = set(plt.get_fignums())
    show = plt.show
    plt.show = lambda *args, **kwargs: None
    try:
        yield
    finally:
        plt.show = show
        for number in set(plt.get_fignums()) - existing:
            plt.close(number)


def _selection(locs: Localizations, select) -> np.ndarray:
    """A LocFilter, a boolean mask or an index array -> indices."""
    n = len(locs)
    if select is None:
        return np.arange(n)
    indices = getattr(select, "indices", None)  # a LocFilter
    if indices is not None:
        return np.asarray(indices)
    select = np.asarray(select)
    if select.dtype == bool:
        if select.shape != (n,):
            raise ValueError(f"mask has {select.shape[0]} entries, table has {n}")
        return np.flatnonzero(select)
    return select.astype(np.int64)


def _pixelsize_nm(locs: Localizations, pixelsize_nm: Optional[float],
                  axis: int = 0) -> float:
    """The pixel size along ``axis`` (0 x, 1 y), given or from the table's
    own provenance: a camera's pixels can differ in x and y (SMAP's
    117 x 127 nm), and `y_pix` moves by the second."""
    from .metadata import pixel_sizes
    value = pixelsize_nm
    if value is None:
        value = locs.metadata.get("pixelsize_nm")
    if value is None:
        camera = locs.metadata.get("camera") or {}
        micron = pixel_sizes(camera.get("pixelsize_um")
                             if isinstance(camera, dict) else None)
        value = None if micron is None else [m * 1000.0 for m in micron]
    if value is None:
        raise ValueError("this table is in pixels and its pixel size is not "
                         "recorded; pass pixelsize_nm=...")
    return pixel_sizes(value)[axis]


def _positions_nm(locs: Localizations, pixelsize_nm: Optional[float],
                  use_z: Optional[bool]):
    """x, y, z of the whole table in nm; z is zero for a 2D table."""
    if "x_nm" not in locs or "y_nm" not in locs:
        raise ValueError("no position attributes x_nm, y_nm; the table has "
                         + ", ".join(sorted(locs.keys())))
    x = np.asarray(locs["x_nm"], dtype=np.float64)
    y = np.asarray(locs["y_nm"], dtype=np.float64)

    has_z = "z_nm" in locs
    if use_z is None:
        use_z = has_z
    elif use_z and not has_z:
        raise ValueError("use_z=True but the table has no z_nm attribute")
    z = np.asarray(locs["z_nm"], dtype=np.float64) if use_z else np.zeros_like(x)
    return x, y, z
