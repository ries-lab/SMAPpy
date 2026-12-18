"""The methods of the PSF calibration window, one entry each: what it reads, runs, draws and saves.

The window (`psf_window`) shows one method at a time and knows none of them:
each entry says which of the window's sections it reads (`sections`), how a
run goes, its result pages, its bead table and how it
saves.  A method added later -- in situ learning from blinking molecules, a
field-dependent model -- is one more entry, not a branch through the window;
the window's *sample* only narrows which entries the method box lists
(`SAMPLE_METHODS`)
(`docs/uipsf/plan.md` §7.5).  No Qt here: a test or a script uses an entry
as the window does.

* **bead average**: the bead calibration's own (`core.collect_beads`,
  `build_calibration`; `dual.collect_dual_beads`, `build_dual_calibration`),
  its pages (`plots`) and its fit quality (`validation`), called, not copied.
* **pupil model (uiPSF)**: `pupil.run_calibration` and uipsf's figures.
* **in situ (blinking molecules)**: `insitu_run.run_insitu` on movies, uipsf's figures and the in situ
  pages (`insitu_views`); its table counts molecules by state, with no marks.
* **molecules on the coverslip** (`MoleculeStack`, `MoleculeElliptical`): `molecule_stack_run.run_molecule_stack`
  on z sweeps of molecules stuck to the glass, each detection at a known defocus; the pupil model's pages and
  its own (`molecule_views`), the table counting molecules by state.
* **elliptical Gaussian**: no PSF model at all, the curves of an elliptical Gaussian's widths in z
  (`elliptical`), for Astigmatic z rather than a fitter; saved as ``<name>_astigz.h5`` and never listed
  for the fitters' *auto*.

Both save the same way: with *save model*, beside the stacks under the bead
calibration's name, never over an existing file except the last run's own
when *Calibrate* starts from it (the same beads and settings, other marks).

A run goes in two steps, so that an afternoon's learning is never started by
accident: *Detect beads* (`detect`) finds the beads and says how many and,
for the pupil model, about how long learning them will take; *Calibrate*
learns from what was detected.  After a calibration the method's `finish`
adds what is shown with it -- the fit quality and the model against the data
(`model_views`) -- in the same worker, so neither waits for a button.

A bead's *mark* is the user's wish for the next *Calibrate*: "exclude" a
used bead, or, for the pupil model, "include" a rejected one (the bead
average has no way to force a bead in: its rejection is part of the
alignment).
"""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

from .core import doubles
from .model_views import SECTIONS

#: what only averaging reads, shown with the bead average's settings and hidden for the pupil model
AVERAGE_ONLY = ("max_xy_shift_px", "max_z_shift_nm", "alignment_range_nm", "registration_iterations",
                "rejection_mad", "smooth_z_nm", "smooth_xy_px", "min_beads")


@dataclass
class Page:
    """One result page: ``draw(figure, selected, excluded)`` draws it and may return a status line.
    A page that shows no bead of its own (the pupil, shared by all beads) does not follow the table's
    selection, and is not redrawn when it changes.  ``controls`` ({label: choices}) are choices the window
    puts above the page, the first one chosen at first, or a tick for a bool (its value the tick's start);
    a page with any is drawn as ``draw(figure, selected, excluded, chosen)``, ``chosen`` {label: value}."""
    title: str
    draw: Optional[Callable]
    follows_selection: bool = True
    controls: dict = field(default_factory=dict)
    table: Optional[Callable] = None           # instead of a figure: () -> (columns, rows[, row colours])


@dataclass
class Detected:
    """What *Detect beads* found: the method's own (``found``), a line saying so, and where each bead is,
    (stack, x, y, bead) in the pixels of the stacks as `read_stacks` reads them -- a pair twice."""
    found: object
    text: str
    positions: list = field(default_factory=list)
    seconds: Optional[float] = None                    # about how long calibrating will take, if known
    z_steps_nm: tuple = ()                             # the stacks' own z steps, for *z step* on auto


def file_z_steps(paths) -> tuple:
    """The distinct z steps (nm) the bead stacks' metadata give, rounded to 0.1 nm, for the *z step*
    field's auto to say after a detection: a wrong step in the metadata otherwise went unnoticed until
    the model's z was off.  Stacks without a usable step, and anything that is not a bead stack, add
    nothing."""
    from .input import discover_acquisitions, is_fourpi_scan, read_bead_stacks
    steps = set()
    for path in discover_acquisitions(paths):
        if is_fourpi_scan(path):
            continue
        try:
            steps.update(round(abs(st.dz), 1) for st in read_bead_stacks(path))
        except Exception:                               # no z step, a movie: nothing to say
            continue
    return tuple(sorted(steps))


class LearningProgress:
    """How far a run is, as a fraction, and about how long it has left, from the entries a method reports.

    An entry may say its ``fraction`` itself (the steps around learning do).  A learning stage does not
    know how many iterations it will take -- it stops when the objective stops falling -- so its fraction
    is how far the fall per iteration has come, on a log scale, from the first iteration's to the
    solver's tolerance (`GaussNewtonLBFGS`, 1e-3): an L-BFGS fit's gain falls roughly geometrically.  Never
    back: an iteration that gains more than the one before does not undo the bar.  The time left is the time so far scaled by what
    is left, from 5 % on: before that it says nothing worth reading."""
    #: (start, end) of each learning stage in the run's fraction; detection is a step of its own
    STAGES = {1: (0.0, 0.45), 2: (0.45, 0.9)}
    TOL = 1e-3

    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.started = clock()
        self.fraction: Optional[float] = None
        self._stage = None
        self._last = None
        self._first_gain = None

    def update(self, entry: dict) -> tuple:
        """(fraction or None, seconds left or None, a status line) after ``entry``; ``{"restart": True}``
        starts the bar and the clock again, for a step that follows another."""
        if entry.get("restart"):
            self.started, self.fraction, self._stage = self.clock(), None, None
            return None, None, "calibrating"
        if "fraction" in entry:
            self._advance(float(entry["fraction"]))
        if "message" in entry:
            return self.fraction, self.left(), entry["message"]
        stage = entry.get("stage")
        objective = entry.get("objective")
        if stage in self.STAGES and objective is not None:
            if stage != self._stage:
                self._stage, self._last, self._first_gain = stage, None, None
            objective = float(objective)
            if self._last is not None and objective < self._last:
                gain = self._last - objective
                self._first_gain = self._first_gain or gain
                done = math.log(self._first_gain / gain) / math.log(max(self._first_gain / self.TOL, 1.0 + 1e-9))
                start, end = self.STAGES[stage]
                self._advance(start + (end - start) * min(max(done, 0.0), 1.0))
            elif self._last is None:
                self._advance(self.STAGES[stage][0])
            self._last = objective
        name = {1: "low orders", 2: "all orders"}.get(stage, "learning")
        text = f"{name}: iteration {entry.get('iteration', 0)}" + (
            "" if objective is None else f", -log L {float(objective):.6g}")
        return self.fraction, self.left(), text

    def _advance(self, fraction: float) -> None:
        self.fraction = max(self.fraction or 0.0, min(max(fraction, 0.0), 1.0))

    def left(self) -> Optional[float]:
        if not self.fraction or self.fraction < 0.05:
            return None
        return (self.clock() - self.started) * (1 - self.fraction) / self.fraction


def memory_text(plan, dual: bool = False) -> str:
    """", at most 8.5 GB of the 14 GB free, 4 beads at a time": what `pupil.estimate_memory` found, for the
    line after *Detect beads*; empty where nothing could be measured.  On a CUDA card its own free memory,
    and a warning when even one bead does not fit there."""
    if plan is None or plan.peak_bytes is None:
        return ""
    what = "pairs" if dual else "beads"
    where = " on the graphics card" if getattr(plan, "on_card", False) else ""
    held = plan.peak_bytes / 1e9
    if plan.available_bytes is not None and plan.peak_bytes > plan.available_bytes:
        return (f", {held:.1f} GB for one {what[:-1]}, more than the {plan.available_bytes / 1e9:.1f} GB "
                f"free{where}: it will be slow -- fewer slices or a smaller box need less")
    free = "" if plan.available_bytes is None else f" of the {plan.available_bytes / 1e9:.1f} GB free{where}"
    return f", at most {held:.1f} GB{free}, {plan.chunk} {what if plan.chunk != 1 else what[:-1]} at a time"


def told_if_unfinished(run: "Run", fit) -> "Run":
    """``run`` with a warning when its ``fit`` (a uipsf `FitResult`) ended short of its optimum
    (`FitResult.unfinished`): a stalled fit had passed for a converged one."""
    warning = fit.unfinished()
    if warning:
        run.extra["warning"] = "; ".join(w for w in (run.extra.get("warning"), warning) if w)
    return run


def learnt_there(run: "Run", record: Optional[dict]) -> "Run":
    """``run`` with what learning it on a training host left to say (`remote.Learner.record`): where, in its
    summary (``extra["learnt_on"]``, `learnt_text`), and a host of another version in its warning."""
    if record:
        run.extra["learnt_on"] = record
        warnings = [w for w in (run.extra.get("warning"), record.get("warning")) if w]
        if warnings:
            run.extra["warning"] = "; ".join(warnings)
    return run


def learnt_text(run: "Run") -> str:
    from .remote import said
    text = said(run.extra.get("learnt_on"))
    return f"; {text}" if text else ""


def spill_text(spilled: int) -> str:
    """What a run that went beyond the graphics card's memory says after it (`uipsf.memory.cuda_spill`)."""
    if not spilled:
        return ""
    return (f"the graphics card's memory ran out and its driver used about {spilled / 1e9:.0f} GB of system "
            "memory instead, which makes learning slow: fewer beads, slices or a smaller box need less")


def duration(seconds: float) -> str:
    """"40 s", "3 min", "1.5 h": a duration as one reads it at a glance."""
    if seconds < 90:
        return f"{seconds:.0f} s"
    if seconds < 90 * 60:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


@dataclass
class Run:
    """What a method's run left: its own result, and what was saved."""
    result: object
    dual: bool
    saved: Optional[Path] = None
    extra: dict = field(default_factory=dict)          # a method's own: fit quality, the start model


def _save_path(paths, dual, previous: Optional[Run]):
    from .pupil import default_save_path
    if previous is not None and previous.saved is not None:
        return previous.saved, True                    # a warm Calibrate replaces its own run's files
    return default_save_path(paths, dual), False


def _not_yet(figure, text):
    ax = figure.subplots()
    ax.axis("off")
    ax.text(0.5, 0.5, text, ha="center", va="center")


def _positions(records) -> list:
    """(stack, x, y, bead) of every bead, each channel of a pair: `Detected.positions`."""
    out = []
    for i, record in enumerate(records):
        parts = record.get("channel_records") or record.get("channels")
        if parts:
            for part in parts:
                x, y = part.get("full_image_xy") or (part["x_px"], part["y_px"])
                out.append((int(part.get("stack", record.get("stack", 0))), float(x), float(y), i))
        else:
            out.append((int(record.get("stack", 0)), float(record["x_px"]), float(record["y_px"]), i))
    return out


def _detected_rows(columns, records, marks, brightness) -> list:
    """(values, greyed) per bead found, before any calibration: the method's own columns, those only a
    calibration fills left empty; state "found", "too dim" or "double?" (`core.judge_shapes`), and a mark
    "-> exclude on Calibrate".
    ``brightness(record)`` is what the method's *brightness* column shows."""
    out = []
    for i, record in enumerate(records):
        bright = bool(record.get("brightness_accepted", True))
        state = "found" if bright else str(record.get("brightness_reason", "too dim"))
        if record.get("double"):
            state = "double?"
        if marks.get(i):
            state = f"{state} -> {marks[i]} on Calibrate"
        values = {"bead": i, "stack": int(record.get("stack", 0)) + 1,
                  "x, y (px)": f"{record.get('x_px', '')}, {record.get('y_px', '')}",
                  "brightness": brightness(record), "state": state}
        out.append((tuple(values.get(c, "") for c in columns), not bright or i in marks))
    return out


def figure_pages(source, figures: dict) -> list:
    """Pages of uipsf's figures (`uipsf.diagnostics.figures`, or a dict of the same draws) of ``source``, a
    `Calibration` or a `LearnedPSF`: the pupil's in a choice of *units* (`PHASE_UNIT` first, the one shown),
    the aberration maps of a field-dependent model with *show* too (`aberration_map_page`); the bead plot
    left out, the window's own *Beads* page shows it."""
    from uipsf.diagnostics.figures import unit_choices
    pages = []
    for title, draw in figures.items():
        if title == "Beads":
            continue
        if title.startswith("Pupil and Zernikes"):
            pages.append(Page(title, lambda f, s, e, chosen, draw=draw: draw(f, units=chosen["units"]),
                              follows_selection=False, controls={"units": unit_choices()}))
        elif title.startswith("Aberration map"):
            tag = title.removeprefix("Aberration map").strip()
            pages.append(aberration_map_page(source, int(tag) - 1 if tag else 0, title))
        else:
            pages.append(Page(title, lambda f, s, e, draw=draw: draw(f), follows_selection=False))
    return pages


def aberration_map_page(source, channel: int = 0, title: str = "Aberration map") -> Page:
    """*Aberration map* of a field-dependent model (`uipsf.diagnostics.field.field_maps`): the total RMS
    wavefront and the modes across the field; *show* picks the families (those varying most first), *units*
    the phase's.  The maps are made once, when the page is made: the choices are their families."""
    from uipsf.diagnostics.field import field_maps, show_choices
    from uipsf.diagnostics.figures import draw_field_maps, unit_choices
    maps = field_maps(source, channel)

    def draw(figure, selected, excluded, chosen):
        draw_field_maps(figure, source, channel, show=chosen["show"], units=chosen["units"], maps=maps)
        if maps is None:
            return None
        rms = maps.rms * maps.wavelength_nm / (2 * np.pi)
        return (f"total RMS wavefront {rms.min():.0f} to {rms.max():.0f} nm over the {len(maps.points)} "
                f"used emitters' field (the maps reach only as far as they do)")
    return Page(title, draw, follows_selection=False,
                controls={"show": show_choices(maps), "units": unit_choices()})


def _model_page(run: Run) -> Page:
    """*Model vs data*: `model_views.draw_model_vs_data` of the run's views, a selected bead alone."""
    from .model_views import GLOBAL_CONTRAST, draw_model_vs_data

    def draw(figure, selected, excluded, chosen):
        views = run.extra.get("views")
        if views is None:
            _not_yet(figure, "the model against the data is drawn after calibrating")
            return None
        bead = selected[0] if selected else None
        return draw_model_vs_data(figure, views, bead, chosen["section"], average=chosen["average"],
                                  same_contrast=chosen[GLOBAL_CONTRAST])
    # average: the learnt average whatever the table's selection, so that a bead can be picked by its row
    # and compared with the average without losing the selection
    return Page("Model vs data", draw, controls={"section": SECTIONS, "average": False, GLOBAL_CONTRAST: False})


def _crlb_page(run: Run, calibration_of) -> Page:
    """*CRLB*: the precision the run's spline allows against z (`plots.draw_crlb`), as the bead average's.  A run
    not yet saved has no spline: it is sampled once as saving would (``calibration_of``) and kept with the run,
    never in its result, whose spline is the one Save writes with the window's *spline* settings."""
    from . import plots

    def draw(figure, selected, excluded):
        cal = getattr(run.result, "calibration", None)
        if cal is None:
            cal = run.extra.get("crlb spline")
            if cal is None:
                cal = calibration_of(run.result)
                run.result.calibration = None
                run.extra["crlb spline"] = cal
        return plots.draw_crlb(figure, run.result, dual=run.dual, calibration=cal)
    return Page("CRLB", draw, follows_selection=False)


def _counted(report, start: float, end: float):
    """A report that puts a step's own "i/n" messages into the run's fraction between ``start`` and
    ``end`` (`LearningProgress`), for steps that only count."""
    if report is None:
        return None

    def tell(text):
        counted = re.search(r"(\d+)/(\d+)", text)
        entry = {"message": text}
        if counted and int(counted.group(2)) > 0:
            entry["fraction"] = start + (end - start) * int(counted.group(1)) / int(counted.group(2))
        report(entry)
    return tell


class BeadAverage:
    key, label = "average", "bead average"
    # the window's sections this method reads
    sections = {"start from": False, "microscope": False, "model": False, "spline": False, "averaging": True}
    columns = ("bead", "stack", "x, y (px)", "brightness", "dz (nm)", "correlation", "residual", "state")
    marks_include = False
    has_stack = True
    has_halves = False              # no Zernikes to give an uncertainty of

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .core import collect_beads
        from .dual import collect_dual_beads
        beads = (collect_dual_beads if dual else collect_beads)(paths, inputs["detection"],
                                                                 _counted(progress, 0.0, 1.0))
        bright = sum(bool(r.get("brightness_accepted", True)) for r in beads.records)
        what = "pairs" if dual else "beads"
        return Detected(beads, f"{len(beads.records)} {what} found, {bright} bright enough to average; "
                               f"averaging takes seconds", _positions(beads.records))

    def detected_marks(self, detected: Detected) -> dict:
        """The beads marked doubles (`core.judge_shapes`), marked to be left out: let in again by hand."""
        return {b: "exclude" for b in doubles(detected.found.records)}

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _detected_rows(self.columns, detected.found.records, marks,
                              lambda r: f"{r.get('brightness_adu', float('nan')):.4g}")

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .core import build_calibration
        from .dual import build_dual_calibration
        excluded = sorted(b for b, wish in (marks or {}).items() if wish == "exclude")
        if previous is not None:
            beads = previous.result.beads
        elif detected is not None:
            beads = detected.found
        else:
            # no detection to have marked the doubles in the table: left out as it would have marked them
            beads = self.detect(paths, dual, inputs, progress).found
            excluded = sorted(set(excluded) | set(doubles(beads.records)))
        build = build_dual_calibration if dual else build_calibration
        result = build(beads, excluded=excluded, progress=_counted(progress, 0.0, 0.8))
        run = Run(result, dual)
        if inputs["run"].save_model:
            path, again = _save_path(paths, dual, previous)
            result.save(path, overwrite=again)
            run.saved = path
        return run

    def finish(self, run: Run, progress=None) -> Run:
        """The fit quality and the model against the data, kept with the run (`Run.extra`)."""
        from .model_views import average_views
        tell = progress or (lambda entry: None)
        tell({"message": "fitting the beads back with the " + ("two-channel" if run.dual else "spline") + " fitter",
              "fraction": 0.8})
        self.quality(run)
        tell({"message": "the model against the data", "fraction": 0.97})
        run.extra["views"] = average_views(run.result, run.dual)
        return run

    def save_as(self, run: Run, path) -> Path:
        run.result.save(path, overwrite=True)
        run.saved = Path(path)
        return run.saved

    def quality(self, run: Run):
        """The beads fitted back with the fitter the data will meet (`validation`), kept with the run."""
        from .validation import (aligned_midline_profiles, fit_bead_diagnostics, fit_paired_bead_diagnostics,
                                 paired_profiles)
        result = run.result
        if run.dual:
            fitted = fit_paired_bead_diagnostics(result)
            result.registration.refits = {"global": fitted}
            run.extra["quality"] = (fitted, paired_profiles(result))
        else:
            run.extra["quality"] = (fit_bead_diagnostics(result), aligned_midline_profiles(result))
        return run

    def pages(self, run: Run) -> list:
        from . import plots
        result, dual = run.result, run.dual

        def quality(figure, selected, excluded):
            found = run.extra.get("quality")
            if found is None:
                _not_yet(figure, "the fit quality is calculated after calibrating")
                return None
            if dual:
                return plots.draw_paired_fit_quality(figure, result, found[0], found[1], selected)
            return plots.draw_fit_quality(figure, found[0], found[1], selected)

        pages = [Page("Overview", lambda f, s, e: (plots.draw_pairs if dual else plots.draw_overview)(f, result, s, e))]
        if dual:
            pages.append(Page("Transformation", lambda f, s, e: plots.draw_transformation(f, result, s, e)))
        pages.append(_model_page(run))
        pages.append(Page("Fit quality", quality))
        if dual:
            pages.append(Page("Field diagnostics", lambda f, s, e: plots.draw_field(f, result, s, e)))
        pages.append(Page("Bead diagnostics", lambda f, s, e: plots.draw_beads(f, result, s, e, dual=dual)))
        pages.append(Page("CRLB", lambda f, s, e: plots.draw_crlb(f, result, dual=dual), follows_selection=False))
        return pages

    def rows(self, run: Run, marks: dict) -> list:
        """(values, greyed) per bead, as the bead calibration's table shows them."""
        result, out = run.result, []
        excluded = {b for b, wish in marks.items() if wish == "exclude"}
        accepted_t = getattr(result, "transform_accepted", None)
        for i, record in enumerate(result.beads.records):
            state = result.reasons[i]
            if accepted_t is not None and accepted_t[i] and state != "manual exclusion":
                state = "PSF + transformation" if result.accepted[i] else "transformation only: " + state
            wish = marks.get(i)
            if wish is not None and state != "manual exclusion":
                state = f"{state} -> {wish} on Calibrate"
            elif wish is None and state == "manual exclusion":
                state = f"{state} -> include on Calibrate"         # the exclusion withdrawn
            out.append(((i, record["stack"] + 1, f"{record['x_px']}, {record['y_px']}",
                         f"{record['brightness_adu']:.4g}",
                         f"{result.shifts[i, 0] * result.calibration.dz:.1f}",
                         f"{result.correlations[i]:.3f}", f"{result.residuals[i]:.3f}", state),
                        i in excluded or not result.accepted[i]))
        return out

    def initial_marks(self, run: Run) -> dict:
        """A run's own manual exclusions stay marked, so the next Calibrate keeps them out."""
        return {i: "exclude" for i, reason in enumerate(run.result.reasons) if reason == "manual exclusion"}

    def mark(self, run: Run, bead: int) -> str:
        return "exclude"

    def stacks(self, run: Run):
        """What the stack browser shows: the run's `ModelViews`, and anything with ``z_index_to_nm`` for
        its axial axis."""
        from .model_views import average_views
        views = run.extra.get("views") or average_views(run.result, run.dual)
        return views, run.result.calibration

    def summary(self, run: Run) -> str:
        result = run.result
        return (f"{int(np.sum(result.accepted))} of {len(result.beads.records)} beads used"
                + focal_text(getattr(result, "calibration", None)))


def _field_text(cal, spline) -> str:
    """With *field dependence*: how much astigmatism and coma vary over the emitters and whether it is real,
    per channel that has a field, and when the saved spline grid is too coarse for it
    (`field_splines.limit_warning`); "" without a field."""
    from uipsf.diagnostics import field_report
    text = ""
    for c in range(cal.model.n_channels):
        field = field_report(cal, c)
        if field is not None:
            text += "; " + ("" if cal.model.n_channels == 1 else f"channel {c + 1}: ") + field.summary()
    channels = [spline] if spline is None or not hasattr(spline, "main") else [spline, spline.main,
                                                                                  spline.secondary]
    limits = {(getattr(s, "parameters", None) or {}).get("field_warning") for s in channels} - {None}
    return text + "".join(f"; {w}" for w in sorted(limits))


def focal_text(spline) -> str:
    """"; focal separation ..." of a run's spline (`focal_planes`), where its PSF is narrowest in x and in y:
    whether the cylindrical lens or the camera moved since the last calibration; "" without a spline yet
    (a pupil model's is sampled for the CRLB page, or on saving) or where it cannot be told."""
    if spline is None:
        return ""
    from .focal_planes import of_calibration, summary_text
    try:
        return "; " + summary_text(of_calibration(spline))
    except Exception:                    # a number in the summary, never a reason to lose the summary
        return ""


class PupilModel:
    key, label = "pupil", "pupil model (uiPSF)"
    remote = True                  # learnt by uipsf: *run on* a training host (`calibrate.remote`)
    sections = {"start from": True, "microscope": True, "model": True, "spline": True, "averaging": False}
    columns = ("bead", "stack", "x, y (px)", "brightness", "state", "reason", "deviance", "photons",
               "xy offset (px)")
    marks_include = True
    has_stack = True
    has_halves = True

    def halves_needed(self, run: Run) -> Optional[str]:
        """Why *Uncertainty from halves* cannot run on ``run``, or None if it can."""
        from uipsf.diagnostics import MIN_BEADS
        used = len(run.result.cal.beads.used)
        if used < MIN_BEADS:
            return f"{used} used beads: halves need at least {MIN_BEADS}"
        return None

    def halves_seconds(self, run: Run, inputs: dict) -> Optional[float]:
        """About how long one split takes: its two halves are about one calibration of all the beads."""
        from .pupil import estimate_seconds
        try:
            return estimate_seconds(run.result.rois, inputs["optics"], inputs["model"])
        except Exception:                # an estimate, never a reason not to offer the run
            return None

    def halves(self, run: Run, inputs: dict, splits: int, progress=None, cancel=None):
        """`pupil.half_split_uncertainty` of the run, with the optics it was made with; kept on its
        calibration (``cal.halves``), and saved again into its files when it was saved, so the numbers
        are in the model file."""
        from .pupil import half_split_uncertainty
        optics = run.extra.get("inputs", inputs)["optics"]
        halves = half_split_uncertainty(run.result, optics, splits, progress=progress, cancel=cancel,
                                        run_on=inputs["run"].run_on)
        if halves is not None and run.saved is not None:
            self.save_as(run, run.saved)
        return halves

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .pupil import bead_rois, estimate_memory, estimate_seconds
        tell = progress or (lambda entry: None)
        tell({"message": "reading the stacks and finding the beads", "fraction": 0.0})
        rois = bead_rois(paths, inputs.get("camera"), dual=dual, settings=inputs["detection"])
        tell({"message": "timing the model on a few beads", "fraction": 0.7})
        seconds = estimate_seconds(rois, inputs["optics"], inputs["model"])
        tell({"message": "measuring the memory one bead takes", "fraction": 0.85})
        try:
            memory = memory_text(estimate_memory(rois, inputs["optics"], inputs["model"]), dual)
        except Exception:                # an estimate, never a reason not to offer the run
            memory = ""
        what = "pairs" if dual else "beads"
        return Detected(rois, f"{rois.batch.n_emitters} {what} to learn from ({'; '.join(rois.messages)}); "
                              f"learning takes about {duration(seconds)}{memory}", _positions(rois.records),
                        seconds)

    def detected_marks(self, detected: Detected) -> dict:
        """The beads marked doubles (`core.judge_shapes`), marked to be left out: let in again by hand."""
        return {b: "exclude" for b in doubles(detected.found.records)}

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _detected_rows(self.columns, detected.found.records, marks,
                              lambda r: r.get("brightness_reason", ""))

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from uipsf.memory import cuda_spill, reset_cuda_spill

        from .pupil import run_calibration
        reset_cuda_spill()
        done = run_calibration(paths, dual, inputs["optics"], inputs["model"], inputs["detection"],
                               inputs["spline"], inputs["run"], camera=inputs.get("camera"),
                               previous=None if previous is None else previous.result,
                               # after a detection the table's marks are the decisions, doubles unmarked by
                               # hand included; without one, None leaves the doubles out as it would mark them
                               decisions=dict(marks or {}) if detected is not None or previous is not None
                               else marks or None,
                               progress=progress, cancel=cancel, rois=None if detected is None else detected.found)
        record = done.cal.learnt_on
        run = Run(done, dual, done.saved,
                  extra={"spilled": record.get("spilled", 0) if record else cuda_spill()})
        from .pupil import bead_size_warning
        warning = bead_size_warning(inputs["model"])
        if warning:
            run.extra["warning"] = warning
        return learnt_there(told_if_unfinished(run, done.cal.result), record)

    def finish(self, run: Run, progress=None) -> Run:
        """The fit quality (Spline 3D on every bead) and the model against the data, kept with the run;
        nothing after a stopped run."""
        from .model_views import pupil_views
        if run.result.cal.result.stop_reason == "cancelled":
            return run
        tell = progress or (lambda entry: None)
        tell({"message": "fitting the beads back with the " + ("two-channel" if run.dual else "spline") + " fitter",
              "fraction": 0.9})
        self.quality(run)
        tell({"message": "the model against the data", "fraction": 0.97})
        run.extra["views"] = pupil_views(run.result)
        return run

    def save_as(self, run: Run, path) -> Path:
        from .pupil import calibration_of, save
        done = run.result
        done.saved = save(path, done.cal, calibration_of(done), overwrite=True)  # sampled if not saved yet
        run.saved = done.saved
        return run.saved

    def quality(self, run: Run):
        """Every bead refitted with the calibration by Spline 3D (`pupil.fit_quality`), kept with the run."""
        from .pupil import fit_quality
        run.extra["quality"] = fit_quality(run.result)
        return run

    def pages(self, run: Run) -> list:
        from uipsf.diagnostics import draw_beads, figures
        from uipsf.diagnostics.figures import zernike_table

        from . import plots
        cal = run.result.cal
        pages = []
        halves = getattr(cal, "halves", None)            # after *Uncertainty from halves*
        pages += figure_pages(cal, figures(cal, reference=run.result.start, halves=halves))
        pages.append(Page("Zernike table", None, follows_selection=False,
                          table=lambda: zernike_table(cal, reference=run.result.start, halves=halves)))
        from .pupil import calibration_of
        pages.append(_crlb_page(run, calibration_of))

        def quality(figure, selected, excluded):
            found = run.extra.get("quality")
            if found is None:
                _not_yet(figure, "the fit quality is calculated after calibrating")
                return None
            return plots.draw_pupil_fit_quality(figure, found, selected, excluded)

        pages.append(_model_page(run))
        pages.append(Page("Fit quality", quality))
        if any(r.field_xy is not None for r in cal.beads.rows):
            pages.append(Page("Beads", lambda f, s, e: draw_beads(f, cal, s)))
        return pages

    def rows(self, run: Run, marks: dict) -> list:
        table, records = run.result.cal.beads, run.result.rois.records
        out = []
        for i, row in enumerate(table.rows):
            record = records[i] if i < len(records) else {}
            final = row.final or {}
            state = row.state
            wish = marks.get(row.bead)
            if wish is not None and wish != row.manual:
                state = f"{state} -> {wish} on Calibrate"
            elif row.manual and wish is None:
                state = f"{state} -> automatic on Calibrate"         # a choice by hand withdrawn
            reason = row.reason
            if record.get("double") and row.state == "excluded":
                reason = f"double? (shape {record.get('shape', float('nan')):.2f})"
            out.append(((row.bead, record.get("stack", 0) + 1, f"{record.get('x_px', '')}, {record.get('y_px', '')}",
                         record.get("brightness_reason", ""), state, reason,
                         f"{final.get('deviance', row.scores.get('deviance', float('nan'))):.3f}",
                         f"{row.scores.get('photons', float('nan')):.2f}",
                         f"{row.scores.get('xy_offset_px', float('nan')):.2f}"),
                        row.state != "used"))
        return out

    def initial_marks(self, run: Run) -> dict:
        """A run's own choices by hand stay marked, so the next Calibrate keeps them: a bead excluded by
        hand stays out (and one included stays in) until it is unmarked."""
        return {row.bead: row.manual for row in run.result.cal.beads.rows if row.manual}

    def mark(self, run: Run, bead: int) -> str:
        return "exclude" if run.result.cal.beads.rows[bead].state == "used" else "include"

    def stacks(self, run: Run):
        """What the stack browser shows: the run's `ModelViews` and the spline, for its axial axis."""
        from .model_views import pupil_views
        from .pupil import calibration_of
        views = run.extra.get("views") or pupil_views(run.result)
        calibration = calibration_of(run.result)
        return views, getattr(calibration, "main", calibration)

    def summary(self, run: Run) -> str:
        cal = run.result.cal
        if cal.result.stop_reason == "cancelled":
            return "stopped, nothing saved"
        from uipsf.diagnostics.figures import model_text
        # γ, the ring, σ, the drift and the tilt, where the model has them
        numbers = model_text(cal)
        spill = spill_text(run.extra.get("spilled", 0))
        return (f"{len(cal.beads.used)} of {len(cal.beads.rows)} beads used" + (f"; {numbers}" if numbers else "")
                + _field_text(cal, getattr(run.result, "calibration", None)) + (f"; {spill}" if spill else "") + learnt_text(run)
                + focal_text(getattr(run.result, "calibration", None) or run.extra.get("crlb spline")))


class InSitu:
    """In situ: the pupil learnt from the blinking molecules of the data themselves (`insitu_run`).

    Its files are movies, not bead stacks; its sections the microscope, the model, *start from* and the
    spline as the pupil model's, and its own (*in situ*: the focus, the start's astigmatism, the coverslip,
    the rounds; the detection's settings under *more*).  One channel.  There is no table of molecules to
    mark: thousands of them are chosen by rules, not by hand, so the table counts them by state."""
    # its own label: its spline means something else than the others' -- valid at the imaging focus, z the
    # height in the sample
    key, label = "insitu", "pupil model (in situ)"
    remote = True                  # learnt by uipsf: *run on* a training host (`calibrate.remote`)
    sections = {"start from": True, "microscope": True, "model": True, "spline": True, "averaging": False,
                "in situ": True}
    columns = ("state", "units", "molecules")
    marks_include = False
    marks = False
    has_stack = False
    files = "movies"
    finds = "molecules"

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .insitu_run import movie_rois
        if dual:
            raise ValueError("in situ learning is one channel only, for now")
        rois = movie_rois(paths, inputs["detection"], inputs.get("camera"), progress=progress)
        used = len(rois.ids("used"))
        return Detected(rois, f"{used} frames of {len(np.unique(rois.units.blink[rois.ids('used')]))} molecules "
                              f"to learn from ({'; '.join(rois.messages)}); learning takes minutes a round",
                        _unit_positions(rois))

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _state_rows(detected.found.units, detected.found.state)

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .insitu_run import run_insitu
        rois = detected.found if detected is not None else (previous.result.rois if previous is not None else None)
        done = run_insitu(paths, inputs["optics"], inputs["model"], inputs["insitu"], inputs["detection"],
                          inputs["spline"], inputs["run"], camera=inputs.get("camera"), rois=rois,
                          progress=progress, cancel=cancel,
                          save_to=previous.saved if previous is not None else None)
        run = Run(done, False, done.saved)
        # what must not be missed -- a nominal γ held for want of the microscope's -- in the window's warning line
        warnings = [m.removeprefix("warning: ") for m in done.messages if m.startswith("warning: ")]
        if warnings:
            run.extra["warning"] = "; ".join(warnings)
        return learnt_there(told_if_unfinished(run, done.cal.result), done.cal.learnt_on)

    def finish(self, run: Run, progress=None) -> Run:
        """The model against the data per height, kept with the run; nothing after a stopped run."""
        from .insitu_views import model_vs_data
        if run.result.cal.result.stop_reason == "cancelled":
            return run
        (progress or (lambda entry: None))({"message": "the model against the data", "fraction": 0.97})
        run.extra["views"] = model_vs_data(run.result)
        return run

    def save_as(self, run: Run, path) -> Path:
        from .insitu_run import calibration_of
        from .pupil import save
        done = run.result
        done.saved = save(path, done.cal, calibration_of(done), overwrite=True)
        run.saved = done.saved
        return run.saved

    def pages(self, run: Run) -> list:
        from uipsf.diagnostics import figures
        from uipsf.diagnostics.figures import zernike_table

        from .insitu_views import draw_model_vs_data, draw_rounds, draw_z_bins
        from .model_views import GLOBAL_CONTRAST
        result = run.result
        cal = result.cal
        pages = [Page("z bins", lambda f, s, e: draw_z_bins(f, result.rois, result.run), follows_selection=False),
                 Page("Rounds and edge", lambda f, s, e: draw_rounds(f, result.run), follows_selection=False)]
        pages += figure_pages(cal, figures(cal, reference=result.start))
        pages.append(Page("Zernike table", None, follows_selection=False,
                          table=lambda: zernike_table(cal, reference=result.start)))
        from .insitu_run import calibration_of
        pages.append(_crlb_page(run, calibration_of))

        def versus(figure, selected, excluded, chosen):
            views = run.extra.get("views")
            if views is None:
                _not_yet(figure, "the model against the data is drawn after calibrating")
                return None
            return draw_model_vs_data(figure, views, same_contrast=chosen[GLOBAL_CONTRAST])
        pages.append(Page("Model vs data", versus, follows_selection=False, controls={GLOBAL_CONTRAST: False}))
        return pages

    def rows(self, run: Run, marks: dict) -> list:
        last = run.result.run.rounds[-1]
        return _state_rows(run.result.rois.units, last.state)

    def initial_marks(self, run: Run) -> dict:
        return {}

    def mark(self, run: Run, bead: int):
        return None

    def stacks(self, run: Run):
        return None, None

    def summary(self, run: Run) -> str:
        result = run.result
        if result.cal.result.stop_reason == "cancelled":
            return "stopped, nothing saved"
        focus = float(result.cal.shared()["geometry.focus"])
        twin = result.run.final.twin
        from uipsf.diagnostics.figures import model_text
        numbers = model_text(result.cal)            # σ and the tilt, where learnt
        text = (f"{len(result.cal.beads.used)} frames used, {len(result.run.rounds)} rounds{learnt_text(run)}, "
                f"focus {focus:.0f} nm"
                + (f", {numbers}" if numbers else "") + ("" if twin is None else f", twin test: {twin.verdict}"))
        return (text + "".join(f"; {w}" for w in result.messages)
                + _field_text(result.cal, getattr(result, "calibration", None)))

    def states(self, run: Run) -> dict:
        """Each unit's state, for its ring on the Stacks page: the last round's."""
        return {i: s.split(":")[0] for i, s in enumerate(run.result.run.rounds[-1].state)}

    def detected_states(self, detected: Detected) -> dict:
        return {i: s.split(":")[0] for i, s in enumerate(detected.found.state)}

    def positions(self, run: Run) -> list:
        return _unit_positions(run.result.rois)


def _unit_positions(rois) -> list:
    """(movie, x, y, unit, frame) of every unit: the stack browser rings each on its frame."""
    u = rois.units
    return [(int(u.source[i]), float(u.x_px[i]), float(u.y_px[i]), i, int(u.frames[i][0]))
            for i in range(len(u.reason))]


def _state_rows(units, state) -> list:
    """(values, greyed) per state: how many units (frames) and molecules (blinks) are in it."""
    kinds: dict = {}
    for i, s in enumerate(state):
        kinds.setdefault(s, set()).add(i)
    order = sorted(kinds, key=lambda s: (s.startswith("rejected"), s != "used", s != "held out", s))
    return [((s, len(kinds[s]), len({int(units.blink[i]) for i in kinds[s]})), s.startswith("rejected"))
            for s in order]


class EllipticalGaussian:
    """The widths of an elliptical Gaussian through focus (`elliptical`), for *Astigmatic z*: the beads
    are found as the bead average finds them, each plane fitted with the elliptical Gaussian, the beads
    put onto each other by their round spots and one defocus curve per axis fitted to them.  Seconds,
    one channel, no torch; its own section *elliptical Gaussian*, and the camera for photons and nm."""
    key, label = "elliptical", "elliptical Gaussian"
    sections = {"start from": False, "microscope": False, "model": False, "spline": False, "averaging": False,
                "elliptical": True}
    columns = ("bead", "stack", "x, y (px)", "brightness", "z0 (nm)", "residual (nm)", "state")
    marks_include = False
    has_stack = False
    listed = False                         # not a PSF: the fitters' *auto* must never pick it
    use_label = "Use in Astigmatic z"

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .core import collect_beads
        if dual:
            raise ValueError("the elliptical Gaussian calibration is one channel only")
        beads = collect_beads(paths, inputs["detection"], _counted(progress, 0.0, 1.0))
        bright = sum(bool(r.get("brightness_accepted", True)) for r in beads.records)
        return Detected(beads, f"{len(beads.records)} beads found, {bright} bright enough; calibrating takes "
                               f"seconds", _positions(beads.records))

    def detected_marks(self, detected: Detected) -> dict:
        """The beads marked doubles (`core.judge_shapes`), marked to be left out: let in again by hand."""
        return {b: "exclude" for b in doubles(detected.found.records)}

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _detected_rows(self.columns, detected.found.records, marks,
                              lambda r: f"{r.get('brightness_adu', float('nan')):.4g}")

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .elliptical import bead_residuals, bead_widths, calibrate_widths, save_path
        from .pupil import pixel_size_nm
        if previous is not None:
            beads = previous.result["beads"]
        elif detected is not None:
            beads = detected.found
        else:
            beads = self.detect(paths, dual, inputs, progress).found
        camera = inputs.get("camera")
        if camera is None:
            raise ValueError("the elliptical Gaussian calibration needs the camera: its pixel size for nm and "
                             "its conversion for photons -- give them under microscope")
        settings = inputs["elliptical"]
        tell = _counted(progress, 0.0, 1.0) or (lambda text: None)
        widths = bead_widths(beads, camera, pixel_size_nm(camera), settings, tell)
        # a bead too dim for the bead average is too dim here too
        dim = [i for i, r in enumerate(beads.records) if not r.get("brightness_accepted", True)]
        excluded = sorted({b for b, wish in (marks or {}).items() if wish == "exclude"} | set(dim))
        names = ", ".join(sorted({Path(str(s.get("path", ""))).name for s in beads.sources}))
        cal = calibrate_widths(widths, settings.higher_orders, excluded, source=names)
        result = {"beads": beads, "widths": widths, "calibration": cal, "excluded": excluded,
                  "manual": sorted(b for b, wish in (marks or {}).items() if wish == "exclude"),
                  "residuals": bead_residuals(widths, cal)}
        run = Run(result, False)
        if inputs["run"].save_model:
            path = previous.saved if previous is not None and previous.saved is not None else save_path(paths)
            run.saved = cal.save(path)
        return run

    def finish(self, run: Run, progress=None) -> Run:
        return run

    def save_as(self, run: Run, path) -> Path:
        run.saved = run.result["calibration"].save(path)
        return run.saved

    def pages(self, run: Run) -> list:
        from .elliptical import draw_widths, draw_z_back
        r = run.result
        return [Page("Widths in z", lambda f, s, e: draw_widths(f, r["widths"], r["calibration"], s, r["excluded"])),
                Page("z from the widths",
                     lambda f, s, e: draw_z_back(f, r["widths"], r["calibration"], s, r["excluded"]),
                     follows_selection=False)]

    def rows(self, run: Run, marks: dict) -> list:
        r = run.result
        widths, out = r["widths"], []
        for i, record in enumerate(r["beads"].records):
            if not record.get("brightness_accepted", True):
                state = str(record.get("brightness_reason", "too dim"))
            elif not np.isfinite(widths.z0_nm[i]):
                state = "widths never cross"
            elif i in r["manual"]:
                state = "manual exclusion"
            else:
                state = "used"
            wish = marks.get(i)
            if wish is not None and state != "manual exclusion":
                state = f"{state} -> {wish} on Calibrate"
            elif wish is None and state == "manual exclusion":
                state = f"{state} -> include on Calibrate"
            out.append(((i, record["stack"] + 1, f"{record['x_px']}, {record['y_px']}",
                         f"{record['brightness_adu']:.4g}", f"{widths.z0_nm[i]:.0f}",
                         f"{r['residuals'][i]:.2f}", state),
                        state != "used"))
        return out

    def initial_marks(self, run: Run) -> dict:
        return {i: "exclude" for i in run.result["manual"]}

    def mark(self, run: Run, bead: int) -> str:
        return "exclude"

    def stacks(self, run: Run):
        return None, None

    def summary(self, run: Run) -> str:
        cal = run.result["calibration"]
        return (f"{cal.beads} of {len(run.result['beads'].records)} beads used; rms residual "
                f"{cal.residual_nm[0]:.1f} / {cal.residual_nm[1]:.1f} nm in x / y")


def pages_of(cal, numbers: dict, excluded=(), mirror_steps: int = 1, fitted: bool = False,
             brightest=None) -> list:
    """A 4Pi bead run's pages from its saved model ``cal`` and its numbers, each a callable asked only when
    its page is drawn -- ``fits`` (`fourpi_beads.bead_fits`), ``sections`` (`fit_sections`), ``modulation``
    ({z_nm, data, model}), ``parameters`` (the table's rows), ``pupils`` (`pupil_values`) -- a fresh run's
    computed from its beads (`_FourPi.pages`), a saved one's read from its file (`saved_run`): one drawing
    for both.  ``fitted``: a model learnt from the beads (the pupil model), which has *Model vs data* and
    *Pupils*; ``brightest(used)`` the bead *Model vs data* shows when none is selected."""
    from .fourpi_beads import MODEL_PARTS, draw_against_stage, draw_fit, draw_model, draw_modulation, \
        draw_pupil_values
    excluded = list(excluded)

    def against_stage(figure, selected, excluded_now):
        fits = numbers["fits"]()
        if fits is None:
            return _not_yet(figure, "the beads are fitted back after calibrating")
        return draw_against_stage(figure, fits, selected, excluded)

    def model_vs_data(figure, selected, excluded_now, chosen):
        sections = numbers["sections"]()
        used = list(sections["used"])
        chosen_beads = [b for b in selected if b in used]
        bead = chosen_beads[0] if chosen_beads else (brightest(used) if brightest else used[0])
        return draw_fit(figure, sections, bead, int(chosen["mirror step"]) - 1,
                        same_contrast=chosen[GLOBAL_CONTRAST])

    def curves(figure, selected, excluded_now):
        m = numbers["modulation"]()
        return draw_modulation(figure, np.asarray(m["z_nm"], float), m["data"], m["model"],
                               cal.parameters.get("coherence"))

    pages = [Page("Model", lambda f, s, e, chosen: draw_model(f, cal, chosen["show"]), follows_selection=False,
                  controls={"show": MODEL_PARTS}),
             Page("z against the stage", against_stage),
             Page("Modulation", curves, follows_selection=False),
             Page("Parameters", None, follows_selection=False,
                  table=lambda: (("parameter", "value"), [tuple(r) for r in numbers["parameters"]()]))]
    if fitted:
        from .model_views import GLOBAL_CONTRAST
        pages.insert(1, Page("Model vs data", model_vs_data,
                             controls={"mirror step": tuple(str(m + 1) for m in range(mirror_steps)),
                                       GLOBAL_CONTRAST: False}))
        from uipsf.diagnostics.figures import unit_choices
        pages.append(Page("Pupils", lambda f, s, e, chosen: draw_pupil_values(f, numbers["pupils"](),
                                                                              chosen["units"]),
                          follows_selection=False, controls={"units": unit_choices()}))
    return pages


class _FourPi:
    """What the 4Pi mode's methods share: bead scans read through the channel layer -- quadrant files, or
    a DCIMG z stack of the four images on one chip -- their layout the mode's own section (*4Pi*), each bead
    found on channel 0 and every channel's box cut where the registration from the same scans puts it
    (`fourpi_beads.scan_beads`); the model saved as a 4Pi model for *Spline 4Pi* with its layout; and after
    it the beads fitted back with the saved model, z and the phase against the stage."""
    columns = ("bead", "stack", "x, y (px)", "brightness", "z slope", "z scatter (nm)", "state")
    marks_include = False
    has_stack = True                   # each bead's channels, frame by frame (`fourpi_beads.stack_views`)
    files = "bead scans"
    use_label = "Use in Spline 4Pi"
    listed = False                     # a 4Pi model: never one for Spline 3D's *auto*
    #: the learning's time, a start and a time per bead frame (slice x mirror step), None where it is not
    #: known.  The pupil model's measured on the Zenodo 4Pi beads, 21 slices x 3 steps, on a Mac's GPU
    #: (2026-10-29): 21, 31, 30, 73, 90 s for 252, 504, 1008, 2016, 2583 frames -- far from the 3.5 min per
    #: 505 frames the window had said, which was from before the learning was made faster
    START_SECONDS: float = 0.0
    SECONDS_PER_FRAME: Optional[float] = None

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .fourpi_beads import scan_beads
        camera = inputs.get("camera")
        if camera is None:
            raise ValueError("4Pi beads need the camera's conversion and offset: give them under microscope")
        tell = _counted(progress, 0.0, 1.0) or (lambda text: None)
        from .fourpi_beads import SCAN_REGISTRATIONS, brightness_outliers
        settings = inputs["fourpi"]
        beads, layout, registration = scan_beads(paths, settings, camera, tell)
        E, C, J, M = beads.data.shape[:4]
        rms = ", ".join(f"{r:.2f}" for r in registration.rms_px[1:])
        how = (f"the channels registered from {min(registration.pairs[1:])} pairs ({rms} px)"
               if settings.registration.source == "scans" else
               "the channels registered " + dict(SCAN_REGISTRATIONS)[settings.registration.source])
        outliers = brightness_outliers(beads, settings.brightness_range)
        found = {"beads": beads, "layout": layout, "registration": registration, "outliers": outliers,
                 "channels": self._layout_warning(paths, settings, camera)}
        text = (f"{E} beads in {C} channels, {J} slices x {M} phase step{'s' if M > 1 else ''}"
                + (f" ({len(outliers)} marked out by brightness)" if outliers else "")
                + f"; {how}" + (f".  {found['channels']}" if found["channels"] else ""))
        detected = Detected(found, text, [(r["stack"], r["x_px"], r["y_px"], i) for i, r in enumerate(beads.records)])
        detected.seconds = self.seconds(detected, self.detected_marks(detected))
        return detected

    @staticmethod
    def _layout_warning(paths, settings, camera) -> Optional[str]:
        """Where the microscope's entry and the scan's own record disagree about the channels
        (`fourpi_beads.layout_warning`)."""
        from ..io.tiff import open_stack
        from .fourpi_beads import layout_warning
        from .input import discover_acquisitions
        first = next(iter(discover_acquisitions([paths[0]])), paths[0])
        return layout_warning(settings, open_stack(first), camera)

    def seconds(self, detected: Detected, marks: dict) -> Optional[float]:
        """About how long learning the beads not marked out takes (`SECONDS_PER_FRAME`)."""
        if not self.SECONDS_PER_FRAME:
            return None
        beads = detected.found["beads"]
        E, C, J, M = beads.data.shape[:4]
        used = E - sum(1 for b, wish in marks.items() if wish == "exclude" and b < E)
        return self.START_SECONDS + self.SECONDS_PER_FRAME * used * J * M

    def detected_marks(self, detected: Detected) -> dict:
        """The beads *outlier factor* leaves out, marked so: in the table, and let in again by hand."""
        return {b: "exclude" for b in detected.found.get("outliers", ())}

    def detected_text(self, detected: Detected, marks: dict) -> str:
        """The detection's line with the time learning the beads as marked takes."""
        seconds = self.seconds(detected, marks)
        return detected.text + ("" if seconds is None else f"; learning takes about {duration(seconds)}")

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _detected_rows(self.columns, detected.found["beads"].records, marks,
                              lambda r: f"{r.get('brightness', float('nan')):.4g}")

    def finish(self, run: Run, progress=None) -> Run:
        """The beads fitted back with the model as saved: z and the phase of every bead against the stage.
        A pupil model's fringe period checked against the beads' own (`fourpi_beads.period_mismatch`),
        saved or not: a wrong emission under *microscope* gives a model that looks merely poor."""
        from .fourpi_beads import bead_fits
        tell = progress or (lambda entry: None)
        if run.result.get("fit") is not None:
            tell({"message": "checking the model's fringe period against the beads'", "fraction": 0.93})
            self.check_period(run)
        elif run.result["found"].get("channels"):
            run.extra["warning"] = run.result["found"]["channels"]
        cal = run.result.get("calibration")
        if cal is None:
            return run
        tell({"message": "fitting the beads back with the 4Pi model", "fraction": 0.95})
        run.extra["fits"] = bead_fits(run.result["found"]["beads"], cal)
        self._images(run)
        return run

    def check_period(self, run: Run) -> Optional[str]:
        """``run.extra["warning"]``: what `fourpi_beads.period_mismatch` says of the model's fringe period
        against the beads' own (`beads_period_nm`), and what `coverage_warning` said of where the beads
        learnt from lie; None where neither has anything to say."""
        from .fourpi_beads import beads_period_nm, period_mismatch
        warnings = [period_mismatch(self._calibration(run).period_nm, beads_period_nm(run.result["found"]["beads"]),
                                    run.result.get("wavelength_nm")),
                    run.result.get("coverage"),           # the learning beads' span (`coverage_warning`)
                    run.result["found"].get("channels"),  # the entry's channels against the record's
                    (getattr(run.result["fit"], "learnt_on", None) or {}).get("warning")]
        run.extra["warning"] = "  ".join(w for w in warnings if w) or None
        return run.extra["warning"]

    def _calibration(self, run: Run):
        """The pupil model's calibration: the saved one, or, with *save model* off, one written to a
        temporary file -- what the pages draw."""
        cal = run.result.get("calibration")
        if cal is None:
            from .fourpi_beads import save
            import tempfile
            s = run.result["settings"]
            cal = run.result["calibration"] = save(run.result["fit"], Path(tempfile.mkdtemp()) / "model_4pi.h5",
                                                   s.model_z_range_nm, s.model_dz_nm,
                                                   layout=run.result["found"]["layout"])
        return cal

    def _images(self, run: Run):
        """The learnt model's images of its beads (`fourpi_beads.fit_images`), once; None for a model that
        was not fitted to them (the bead average)."""
        fit = run.result.get("fit")
        if fit is None:
            return None
        if "images" not in run.extra:
            from .fourpi_beads import fit_images
            beads = run.result["found"]["beads"]
            used = [i for i in range(len(beads.records)) if i not in set(run.result["excluded"])]
            run.extra["images"] = fit_images(fit, beads, used)
        return run.extra["images"]

    def save_as(self, run: Run, path) -> Path:
        from .fourpi_beads import save
        s = run.result["settings"]
        run.result["calibration"] = save(run.result["fit"], path, s.model_z_range_nm, s.model_dz_nm,
                                         overwrite=True, layout=run.result["found"]["layout"])
        run.saved = Path(path)
        return run.saved

    def _sections(self, run: Run):
        """*Model vs data*'s numbers (`fourpi_beads.fit_sections`), once; None without a fit of the beads."""
        images = self._images(run)
        if images is None:
            return None
        if "sections" not in run.extra:
            from .fourpi_beads import fit_sections
            run.extra["sections"] = fit_sections(run.result["found"]["beads"], images)
        return run.extra["sections"]

    def kept(self, run: Run) -> dict:
        """What a saved run keeps of a 4Pi run to draw its pages again without the bead scans (`saved_run`):
        the beads fitted back, *Model vs data*'s sections, the modulation curves, the parameters' table, the
        pupils and the mirror steps -- a few hundred kB; the beads' boxes, tens of MB, come back with the
        scans.  Every page draws from the same numbers when the run is fresh (`pages_of`)."""
        from .fourpi_beads import modulation_of, parameter_rows, pupil_values
        cal = self._calibration(run)
        beads = run.result["found"]["beads"]
        data, model = modulation_of(beads, self._images(run), cal)
        fit = run.result.get("fit")
        return {"fits": run.extra.get("fits"), "sections": self._sections(run),
                "modulation": {"z_nm": np.asarray(beads.z_nm, float), "data": data, "model": model},
                "parameters": [list(r) for r in parameter_rows(run.result, cal)[1]],
                "pupils": pupil_values(fit) if fit is not None else None,
                "mirror_steps": int(beads.data.shape[3]), "excluded": [int(b) for b in run.result["excluded"]]}

    def pages(self, run: Run) -> list:
        """The pages, from the run's numbers as `kept` gives them, each computed only when its page is drawn."""
        from .fourpi_beads import modulation_of, parameter_rows, pupil_values
        cal = self._calibration(run)
        beads = run.result["found"]["beads"]
        fit = run.result.get("fit")
        light = beads.data.sum(axis=(1, 2, 3, 4, 5))
        cached = {}

        def once(name, make):
            if name not in cached:
                cached[name] = make()
            return cached[name]
        return pages_of(cal, numbers={
            "fits": lambda: run.extra.get("fits"),
            "sections": lambda: self._sections(run),
            "modulation": lambda: once("modulation", lambda: dict(zip(
                ("data", "model"), modulation_of(beads, self._images(run), cal)), z_nm=beads.z_nm)),
            "parameters": lambda: parameter_rows(run.result, cal)[1],
            "pupils": lambda: once("pupils", lambda: pupil_values(fit)),
        }, excluded=run.result["excluded"], mirror_steps=beads.data.shape[3], fitted=fit is not None,
            brightest=lambda used: used[int(np.argmax(light[used]))])

    def rows(self, run: Run, marks: dict) -> list:
        beads = run.result["found"]["beads"]
        fits = run.extra.get("fits") or {}
        out = []
        for i, record in enumerate(beads.records):
            state = "excluded" if i in run.result["excluded"] else "used"
            wish = marks.get(i)
            if wish is not None and state == "used":
                state = f"used -> {wish} on Calibrate"
            elif wish is None and state == "excluded":
                state = "excluded -> include on Calibrate"
            slope, scatter = fits.get("slope", {}).get(i, np.nan), fits.get("scatter", {}).get(i, np.nan)
            out.append(((i, record["stack"] + 1, f"{record['x_px']}, {record['y_px']}",
                         f"{record['brightness']:.4g}", f"{slope:.2f}", f"{scatter:.1f}", state),
                        state != "used"))
        return out

    def initial_marks(self, run: Run) -> dict:
        return {i: "exclude" for i in run.result["excluded"]}

    def mark(self, run: Run, bead: int) -> str:
        return "exclude"

    def stacks(self, run: Run):
        """Each bead's channels, frame by frame, with the learnt model's images of it where there are any
        (`fourpi_beads.stack_views`); the browser's axial axis is the beads' own stage z."""
        from .fourpi_beads import stack_views
        views = stack_views(run.result["found"]["beads"], self._images(run), run.result["excluded"])
        return views, run.result.get("calibration")

    def summary(self, run: Run) -> str:
        """The beads, the fringe period, and how much of the light interferes: the coherence a pupil model
        learnt (the fraction its optics do not explain away) and each model's modulation at focus -- of a
        bead average the beads' own (`fourpi.modulation`)."""
        from ..fourpi import modulation
        cal = run.result.get("calibration")
        n = len(run.result["found"]["beads"].records) - len(run.result["excluded"])
        if cal is None:
            return f"{n} beads learnt{learnt_text(run)}"
        text = f"{n} beads learnt{learnt_text(run)}; fringe period {cal.period_nm:.1f} nm"
        coherence = cal.parameters.get("coherence")
        if coherence is not None:
            text += "; coherence " + ", ".join(f"{c:.2f}" for c in coherence)
        return text + "; modulation at focus " + ", ".join(f"{m:.2f}" for m in modulation(cal))


class FourPiPupil(_FourPi):
    """The pupil model in the 4Pi mode: uiPSF's 4Pi pupil model learnt from the beads (`fourpi_beads.learn`),
    rendered at three phases and saved as I, A and B with the period it shows."""
    key, label = "fourpi_pupil", "pupil model (uiPSF), 4Pi"
    START_SECONDS, SECONDS_PER_FRAME = 15.0, 0.03
    remote = True                  # learnt by uipsf: *run on* a training host (`calibrate.remote`)
    sections = {"start from": False, "microscope": True, "model": False, "spline": False, "averaging": False,
                "4Pi": True}
    needs_torch = True

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .fourpi_beads import FourPiBeads as Beads, learn, magnitude_modes_of, save, steps_of
        from .pupil import default_save_path
        found = detected.found if detected is not None else self.detect(paths, dual, inputs, progress).found
        beads = found["beads"]
        excluded = sorted(b for b, wish in (marks or {}).items() if wish == "exclude")
        keep = [i for i in range(len(beads.records)) if i not in excluded]
        if not keep:
            raise ValueError("every bead is excluded")
        used = Beads(beads.data[keep], beads.roi_xy[keep], beads.z_nm, [beads.records[i] for i in keep])
        optics = inputs["optics"].resolved(inputs.get("camera"))
        if optics["pixel"] is None:
            raise ValueError("4Pi beads need the camera's pixel size")
        settings = inputs["fourpi"]
        n_med = inputs["optics"].sample_index(True, optics["n_immersion"])     # typed, or index-matched on auto
        from .fourpi_beads import coverage_warning
        from_scans = settings.registration.source == "scans"
        registration = found.get("registration")
        started = bool(from_scans and registration is not None and len(registration.pairs) > 1
                       and min(registration.pairs[1:]) >= 3)
        fit = learn(used, NA=optics["NA"], wavelength_nm=optics["wavelengths"][0], n_imm=optics["n_immersion"],
                    n_med=n_med,
                    pixel_size_nm=optics["pixel"], steps_rad=steps_of(settings, used.data.shape[3]),
                    spec=settings.psf, photons_per_observation=settings.photons_per_observation,
                    bead_radius_nm=settings.bead_diameter_nm / 2, progress=progress, cancel=cancel,
                    kind="vector" if settings.vectorial else "scalar",
                    magnitude_modes=magnitude_modes_of(settings), same_magnitude=settings.same_magnitude,
                    # maps from a field of beads or a file are kept: the scans' beads may all sit in one
                    # place, which fixes no turn or scale (docs/4pi.md §26)
                    maps=None if from_scans else found["layout"].maps,
                    # from the scans, learnt -- started from their registration where it is a map, not a
                    # shift: it saw every bead, the learning only those kept (docs/4pi.md §35)
                    start_maps=found["layout"].maps if started else None, run_on=inputs["run"].run_on)
        run = Run({"fit": fit, "found": found, "excluded": excluded, "settings": settings,
                   "wavelength_nm": optics["wavelengths"][0],
                   "coverage": coverage_warning(used, found["layout"], registration, started) if from_scans
                   else None}, False)
        learnt_there(run, getattr(fit, "learnt_on", None))
        if inputs["run"].save_model:
            path = previous.saved if previous is not None and previous.saved is not None else \
                default_save_path(paths, False).with_name(default_save_path(paths, False).stem + "_4pi.h5")
            run.saved = Path(path)
            run.result["calibration"] = save(fit, path, settings.model_z_range_nm, settings.model_dz_nm,
                                             overwrite=True, layout=found["layout"])
        return run



class FourPiAverage(_FourPi):
    """The bead average in the 4Pi mode: I, A and B solved from the beads themselves, a least squares per
    voxel over beads and channels (`fourpi.iab_from_beads`), no physical model.  A scan of one phase per
    slice; a model-independent check of the pupil model, and one with no PyTorch."""
    key, label = "fourpi_average", "bead average, 4Pi"
    sections = {"start from": False, "microscope": False, "model": False, "spline": False, "averaging": False,
                "4Pi": True}

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from ..fourpi import save_fourpi_calibration
        from .fourpi_beads import average_model
        from .pupil import default_save_path
        found = detected.found if detected is not None else self.detect(paths, dual, inputs, progress).found
        excluded = sorted(b for b, wish in (marks or {}).items() if wish == "exclude")
        settings = inputs["fourpi"]
        cal = average_model(found, excluded, settings)
        run = Run({"fit": None, "found": found, "excluded": excluded, "settings": settings,
                   "calibration": cal}, False)
        if inputs["run"].save_model:
            path = previous.saved if previous is not None and previous.saved is not None else \
                default_save_path(paths, False).with_name(default_save_path(paths, False).stem + "_4pi.h5")
            save_fourpi_calibration(path, cal, overwrite=True)
            run.saved = Path(path)
        return run

    def save_as(self, run: Run, path) -> Path:
        from ..fourpi import save_fourpi_calibration
        save_fourpi_calibration(path, run.result["calibration"], overwrite=True)
        run.saved = Path(path)
        return run.saved


class MoleculeStack:
    """The pupil model from molecules on the coverslip imaged through z sweeps (`molecule_stack_run`): each
    detection its own emitter at a known defocus, learnt in rounds with a z check after each, and saved as a
    bead model is -- a PSF at the coverslip against defocus, for Spline 3D.

    Its files are z sweeps of a blinking sample; its sections the microscope, the model, *start from* and the
    spline as the pupil model's, and its own (*molecules*: how many, and under *more* the detection and the
    molecules' height).  Thousands of molecules are chosen by rules, so the table counts them by state, as
    in situ's does."""
    key, label = "molecules", "pupil model (uiPSF)"
    remote = True                  # learnt by uipsf: *run on* a training host (`calibrate.remote`)
    sections = {"start from": True, "microscope": True, "model": True, "spline": True, "averaging": False,
                "molecules": True}
    columns = ("state", "units", "molecules")
    marks_include = False
    marks = False
    has_stack = False
    files = "z sweeps"
    finds = "molecules"

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .molecule_stack_run import estimate_seconds
        if dual:
            from .molecule_dual import dual_molecule_rois
            rois = dual_molecule_rois(paths, inputs["molecules"], inputs.get("camera"), progress=progress)
        else:
            from .molecule_stack import molecule_rois
            rois = molecule_rois(paths, inputs["molecules"], inputs.get("camera"), progress=progress)
        (progress or (lambda entry: None))({"message": "timing the model on a few molecules", "fraction": 0.95})
        seconds = estimate_seconds(rois, inputs["optics"], inputs["model"], inputs["molecules"])
        used = len(rois.ids("used"))
        return Detected(rois, f"{used} molecules in {rois.sweeps} sweeps to learn from "
                              f"({'; '.join(rois.messages)}); learning takes about {duration(seconds)}",
                        _unit_positions(rois), seconds)

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _state_rows(detected.found.units, detected.found.state)

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .molecule_stack_run import run_molecule_stack
        rois = detected.found if detected is not None else (previous.result.rois if previous is not None else None)
        done = run_molecule_stack(paths, inputs["optics"], inputs["model"], inputs["molecules"], inputs["spline"],
                                  inputs["run"], camera=inputs.get("camera"), rois=rois, progress=progress,
                                  cancel=cancel, save_to=previous.saved if previous is not None else None,
                                  dual=dual)
        run = Run(done, dual, done.saved)
        warnings = [m.removeprefix("warning: ") for m in done.messages if m.startswith("warning: ")]
        if warnings:
            run.extra["warning"] = "; ".join(warnings)
        return learnt_there(told_if_unfinished(run, done.cal.result), done.cal.learnt_on)

    def finish(self, run: Run, progress=None) -> Run:
        """The model against the data per defocus, kept with the run; nothing after a stopped run."""
        from .molecule_views import model_vs_data
        if run.result.cal.result.stop_reason == "cancelled":
            return run
        (progress or (lambda entry: None))({"message": "the model against the data", "fraction": 0.97})
        run.extra["views"] = model_vs_data(run.result)
        return run

    def save_as(self, run: Run, path) -> Path:
        from .molecule_stack_run import calibration_of
        from .pupil import save
        done = run.result
        done.saved = save(path, done.cal, calibration_of(done), overwrite=True)
        run.saved = Path(path)
        return run.saved

    def pages(self, run: Run) -> list:
        from uipsf.diagnostics import figures
        from uipsf.diagnostics.figures import zernike_table

        from .insitu_views import draw_model_vs_data
        from .molecule_views import draw_foci, draw_selection, draw_z_check
        from .model_views import GLOBAL_CONTRAST
        result = run.result
        cal = result.cal
        pages = [Page("Selection", lambda f, s, e: draw_selection(f, result.rois, result), follows_selection=False),
                 Page("z check", lambda f, s, e: draw_z_check(f, result), follows_selection=False),
                 Page("Foci and plane", lambda f, s, e: draw_foci(f, result), follows_selection=False)]
        pages += figure_pages(cal, figures(cal, reference=result.start))
        pages.append(Page("Zernike table", None, follows_selection=False,
                          table=lambda: zernike_table(cal, reference=result.start)))
        from .molecule_stack_run import calibration_of
        pages.append(_crlb_page(run, calibration_of))

        def versus(figure, selected, excluded, chosen):
            views = run.extra.get("views")
            if views is None:
                _not_yet(figure, "the model against the data is drawn after calibrating")
                return None
            return draw_model_vs_data(figure, views, same_contrast=chosen[GLOBAL_CONTRAST])
        pages.append(Page("Model vs data", versus, follows_selection=False, controls={GLOBAL_CONTRAST: False}))
        return pages

    def _state(self, run: Run) -> list:
        """Each unit's state after the run: the selection's, the last round's used ones "used", and those
        the learning or the z check dropped "rejected: in learning"."""
        used = set(np.asarray(run.result.used()).tolist())
        return ["used" if i in used else ("rejected: in learning" if s == "used" else s)
                for i, s in enumerate(run.result.rois.state)]

    def rows(self, run: Run, marks: dict) -> list:
        return _state_rows(run.result.rois.units, self._state(run))

    def initial_marks(self, run: Run) -> dict:
        return {}

    def mark(self, run: Run, bead: int):
        return None

    def stacks(self, run: Run):
        return None, None

    def summary(self, run: Run) -> str:
        result = run.result
        if result.cal.result.stop_reason == "cancelled":
            return "stopped, nothing saved"
        from uipsf.diagnostics.figures import model_text
        numbers = model_text(result.cal)
        text = (f"{len(result.cal.beads.used)} molecules used, {len(result.run.rounds)} rounds{learnt_text(run)}"
                + (f", {numbers}" if numbers else ""))
        text += "".join(f"; {m}" for m in result.messages if not m.startswith("warning: "))
        # with *field dependence*, as the beads' (`PupilModel.summary`)
        return (text + _field_text(result.cal, getattr(result, "calibration", None))
                + focal_text(getattr(result, "calibration", None) or run.extra.get("crlb spline")))

    def states(self, run: Run) -> dict:
        return {i: s.split(":")[0] for i, s in enumerate(self._state(run))}

    def detected_states(self, detected: Detected) -> dict:
        return {i: s.split(":")[0] for i, s in enumerate(detected.found.state)}

    def positions(self, run: Run) -> list:
        return _unit_positions(run.result.rois)


class MoleculeElliptical(EllipticalGaussian):
    """The elliptical Gaussian's width curves from molecules on the coverslip in z sweeps, for *Astigmatic
    z*: the molecules found and chosen as for the pupil model (`molecule_stack`), each fitted in the *fit
    box* with the elliptical Gaussian the data will be fitted with, its z the stage's less its file's focus
    (where the spots are round), and one defocus curve per axis fitted to all of them.  Seconds, no torch."""
    key = "molecules elliptical"
    sections = {"start from": False, "microscope": False, "model": False, "spline": False, "averaging": False,
                "elliptical": True, "molecules": True}
    columns = ("state", "units", "molecules")
    files = "z sweeps"
    finds = "molecules"
    marks = False

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .molecule_stack import molecule_rois
        if dual:
            raise ValueError("the elliptical Gaussian calibration is one channel only")
        rois = molecule_rois(paths, inputs["molecules"], inputs.get("camera"), progress=progress)
        used = len(rois.ids("used"))
        return Detected(rois, f"{used} molecules in {rois.sweeps} sweeps ({'; '.join(rois.messages)}); "
                              f"calibrating takes seconds", _unit_positions(rois))

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return _state_rows(detected.found.units, detected.found.state)

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .elliptical import bead_residuals, calibrate_widths, save_path
        from .molecule_stack import molecule_widths
        from .pupil import pixel_size_nm
        rois = (detected.found if detected is not None else previous.result["rois"] if previous is not None
                else self.detect(paths, dual, inputs, progress).found)
        settings = inputs["elliptical"]
        widths = molecule_widths(rois, pixel_size_nm(rois.camera), settings)
        names = ", ".join(sorted({Path(str(s.get("path", ""))).name for s in rois.sources}))
        cal = calibrate_widths(widths, settings.higher_orders, source=names)
        result = {"rois": rois, "widths": widths, "calibration": cal, "excluded": [], "manual": [],
                  "residuals": bead_residuals(widths, cal)}
        run = Run(result, False)
        if inputs["run"].save_model:
            path = previous.saved if previous is not None and previous.saved is not None else save_path(paths)
            run.saved = cal.save(path)
        return run

    def pages(self, run: Run) -> list:
        from .elliptical import draw_widths, draw_z_back
        from .molecule_views import draw_selection
        r = run.result
        return [Page("Widths in z", lambda f, s, e: draw_widths(f, r["widths"], r["calibration"]),
                     follows_selection=False),
                Page("z from the widths", lambda f, s, e: draw_z_back(f, r["widths"], r["calibration"]),
                     follows_selection=False),
                Page("Selection", lambda f, s, e: draw_selection(f, r["rois"]), follows_selection=False)]

    def rows(self, run: Run, marks: dict) -> list:
        return _state_rows(run.result["rois"].units, run.result["rois"].state)

    def initial_marks(self, run: Run) -> dict:
        return {}

    def mark(self, run: Run, bead: int):
        return None

    def summary(self, run: Run) -> str:
        cal = run.result["calibration"]
        return (f"{cal.beads} molecules used; rms residual {cal.residual_nm[0]:.1f} / {cal.residual_nm[1]:.1f} nm "
                f"in x / y")

    def detected_states(self, detected: Detected) -> dict:
        return {i: s.split(":")[0] for i, s in enumerate(detected.found.state)}

    def states(self, run: Run) -> dict:
        return {i: s.split(":")[0] for i, s in enumerate(run.result["rois"].state)}

    def positions(self, run: Run) -> list:
        return _unit_positions(run.result["rois"])


class FourPiInSitu(_FourPi):
    """In situ in the 4Pi mode: the 4Pi pupil model learnt from the movie's own molecules, started from a bead
    model (`fourpi_insitu.run_insitu`; docs/4pi.md §27).  Its files are movies; its section *4Pi in situ*
    names the bead model and, if there is one, the fit of the movie with it.  A share of the molecules is held
    out and judges the learnt model against the bead model: the summary says by how much it explains them
    better, the evidence that in situ helped on these data."""
    key, label = "fourpi_insitu", "pupil model (in situ), 4Pi"
    remote = True                  # learnt by uipsf: *run on* a training host (`calibrate.remote`)
    sections = {"start from": False, "microscope": False, "model": False, "spline": False, "averaging": False,
                "4Pi in situ": True}
    columns = ("state", "molecules")
    marks = False
    has_stack = False
    files = "movies"
    finds = "molecules"
    needs_torch = True

    def detect(self, paths, dual, inputs, progress=None) -> Detected:
        from .fourpi_insitu import detect
        if dual:
            raise ValueError("4Pi in situ reads the 4Pi mode's four channels")
        tell = _counted(progress, 0.0, 1.0) or (lambda text: None)
        settings = inputs["fourpi_insitu"]
        molecules, layout = detect(paths, settings, inputs.get("camera"),
                                   lambda entry: tell(entry.get("message", "")))
        n = len(molecules)
        held = round(settings.held_out * n)
        text = (f"{n} molecules (median {np.median(molecules.start['photons']):.0f} photons), {n - held} to "
                f"learn from and {held} held out; learning takes about {duration(0.6 * n)}")
        return Detected({"molecules": molecules, "layout": layout}, text, [])

    def detected_text(self, detected: Detected, marks: dict) -> str:
        return detected.text

    def detected_marks(self, detected: Detected) -> dict:
        return {}

    def detected_rows(self, detected: Detected, marks: dict) -> list:
        return [(("chosen", len(detected.found["molecules"])), False)]

    def run(self, paths, dual, inputs, progress=None, cancel=None, previous: Optional[Run] = None,
            marks: Optional[dict] = None, detected: Optional[Detected] = None) -> Run:
        from .fourpi_insitu import run_insitu
        from .pupil import default_save_path
        settings = inputs["fourpi_insitu"]
        found = detected.found if detected is not None else None
        save_to = None
        if inputs["run"].save_model:
            if previous is not None and previous.saved is not None:
                save_to = previous.saved
            else:
                base = default_save_path(paths, False)
                save_to = base.with_name(base.stem + "_insitu_4pi.h5")
        done = run_insitu(paths, settings, inputs.get("camera"), save_to=save_to, progress=progress, cancel=cancel,
                          molecules=found["molecules"] if found else None, layout=found["layout"] if found else None,
                          run_on=inputs["run"].run_on)
        run = Run({"insitu": done, "settings": settings, "calibration": done.calibration}, False, done.saved)
        from .fourpi_insitu import warnings_of
        warnings = warnings_of(done)
        if warnings:
            run.extra["warning"] = "; ".join(warnings)
        return learnt_there(run, done.fit.learnt_on)

    def finish(self, run: Run, progress=None) -> Run:
        return run

    def _calibration(self, run: Run):
        """The in-situ model's calibration: the saved one, or one written to a temporary file to draw."""
        done = run.result["insitu"]
        if done.calibration is None:
            import tempfile
            from .fourpi_insitu import save
            save(done, Path(tempfile.mkdtemp()) / "insitu_4pi.h5")
            done.saved = None
        return done.calibration

    def save_as(self, run: Run, path) -> Path:
        from .fourpi_insitu import save
        done = run.result["insitu"]
        save(done, path)
        run.result["calibration"] = done.calibration
        run.saved = Path(path)
        return run.saved

    def pages(self, run: Run) -> list:
        from types import SimpleNamespace

        from uipsf.diagnostics.figures import unit_choices

        from .fourpi_beads import MODEL_PARTS, draw_model, draw_pupils
        from .fourpi_insitu import draw_molecules, parameter_rows
        done = run.result["insitu"]
        cal = self._calibration(run)
        fit = SimpleNamespace(model=done.fit.model, shared=lambda: done.fit.shared)
        bead = SimpleNamespace(model=done.bead[0], shared=lambda: done.bead[1])
        return [Page("Pupils", lambda f, s, e, chosen: draw_pupils(f, fit, chosen["units"]), follows_selection=False,
                     controls={"units": unit_choices()}),
                Page("Bead model's pupils", lambda f, s, e, chosen: draw_pupils(f, bead, chosen["units"]),
                     follows_selection=False, controls={"units": unit_choices()}),
                Page("Model", lambda f, s, e, chosen: draw_model(f, cal, chosen["show"]), follows_selection=False,
                     controls={"show": MODEL_PARTS}),
                Page("Molecules", lambda f, s, e: draw_molecules(f, done), follows_selection=False),
                Page("Parameters", None, follows_selection=False, table=lambda: parameter_rows(done))]

    def rows(self, run: Run, marks: dict) -> list:
        done = run.result["insitu"]
        n = len(done.molecules)
        learnt = n - len(done.held)
        used = len(done.fit.kept)
        return [(("used", used), False), (("left out as poor fits", learnt - used), True),
                (("held out", len(done.held)), False)]

    def initial_marks(self, run: Run) -> dict:
        return {}

    def mark(self, run: Run, bead: int):
        return None

    def stacks(self, run: Run):
        return None, None

    def states(self, run: Run) -> dict:
        return {}

    def positions(self, run: Run) -> list:
        return []

    def summary(self, run: Run) -> str:
        done = run.result["insitu"]
        if done.fit.result is None or done.fit.result.stop_reason == "cancelled":
            return "stopped, nothing saved"
        coherence = ", ".join(f"{float(c):.2f}" for c in done.fit.shared["fourpi.coherence"])
        text = f"{len(done.fit.kept)} molecules learnt{learnt_text(run)}; coherence {coherence}"
        if done.calibration is not None:
            text += f"; fringe period {done.calibration.period_nm:.1f} nm"
        gain = done.gain_nats
        if gain is not None:
            text += (f"; on {len(done.held)} held-out molecules {abs(gain):.1f} nats per molecule "
                     f"{'better' if gain > 0 else 'worse'} than the bead model")
        other = done.other_fringe
        if other is not None:
            text += f", {other:.0%} of them on another fringe"
        apart = done.blinks_apart
        if apart is not None:
            text += (f"; their next frame's blink a fringe apart: {apart['bead']:.1%} with the bead model, "
                     f"{apart['in situ']:.1%} in situ")
        return text


#: what the window's *sample* box offers: what was imaged, first, before the method
SAMPLES = ("beads in a z stack", "molecules on the coverslip in a z stack",
           "blinking molecules in the sample (in situ)")

#: what the window's *mode* box offers: the channel geometry, beside the method that makes the PSF
MODES = ("Single channel", "Dual colour", "4Pi")

METHODS = (BeadAverage(), PupilModel(), InSitu(), EllipticalGaussian(), MoleculeStack(), MoleculeElliptical())

#: the methods each sample offers, by key, as the method box lists them -- the first the default: for beads
#: the pupil model (the user's, 2026-11-05), which models the PSF rather than averaging the beads' noise
SAMPLE_METHODS = {SAMPLES[0]: ("pupil", "average", "elliptical"),
                  SAMPLES[1]: ("molecules", "molecules elliptical"),
                  SAMPLES[2]: ("insitu",)}

#: the methods in the 4Pi mode, by the key of the method they are in the others
FOURPI = {"average": FourPiAverage(), "pupil": FourPiPupil(), "insitu": FourPiInSitu()}

#: the methods that run in one channel only
ONE_CHANNEL = ("insitu", "elliptical", "molecules elliptical")


def by_key(key: str):
    return next(m for m in METHODS if m.key == key)


def methods_of(sample: str) -> tuple:
    """The methods a sample offers, as the method box names them."""
    return tuple(by_key(k) for k in SAMPLE_METHODS[sample])


def base_of(method):
    """The method as the method box names it: a 4Pi entry's (`FOURPI`) the one it is in the other modes,
    any other method itself."""
    return by_key(next((key for key, entry in FOURPI.items() if entry is method), method.key))


def sample_of(method) -> str:
    """The sample a method (as the method box names it) learns from."""
    return next(s for s, keys in SAMPLE_METHODS.items() if method.key in keys)


def modes_of(method) -> tuple:
    """The modes a method (as the method box names it) can run in."""
    return tuple(m for m in MODES if for_mode(method, m) is not None)


def for_mode(method, mode: str):
    """The entry that runs ``method`` in ``mode``, or None where there is none: the 4Pi variant in the 4Pi
    mode, the method itself in the others -- except those of one channel (`ONE_CHANNEL`).  (sample, method,
    mode) picks one entry: no entry asks which sample it is, the method does (`SAMPLE_METHODS`)."""
    if mode == "4Pi":
        return FOURPI.get(method.key)
    if mode == "Dual colour" and method.key in ONE_CHANNEL:
        return None
    return method
