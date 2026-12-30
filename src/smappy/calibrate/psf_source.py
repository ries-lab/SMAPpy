"""Where a spline fitter's PSF model comes from: *PSF model*, one selector for Spline 3D, Spline 3D 2C and
Spline 4Pi.

It was one field, *calibration*, that stood for four things -- empty for *auto*, a path, a fitted file, the
word ``microscope`` -- with in situ learning a further field that a form without a calibration did not even
show, though that is when it is wanted most.  Now the source is chosen by name and the rest follows it:

* **auto** -- the calibration listed for the file's microscope and state (`calibration_list`);
* **file** -- a calibration, or a fitted file for the one it was fitted with;
* **microscope** -- the pupil kept in the microscope manager, else its optics in theory (`microscope_psf`);
* **in situ** -- learnt from this movie before the fit.  Learning needs a start, which is one of the other
  three (*start from*); *learn* says how much of it the molecules teach.  Learning exists only here: refining
  a bead calibration is *in situ*, *start from* *file* -- one way to do each thing.

The fitters differ only in the choices they offer: two channels have no microscope pupil to draw (it would
take one per channel, and the map between them), 4Pi has no list of calibrations and no theory yet.

A path given without a source is a file (`PSFSource.start`): a script, a chain or the assistant that names a
calibration need not say twice what it is.
"""
from __future__ import annotations

from typing import Any, Dict

from .depth import LEARN_CHOICES, focus_mode
from .microscope_psf import MICROSCOPE

AUTO, FILE, INSITU = "", "file", "insitu"
_AUTO, _FILE, _MICROSCOPE, _INSITU = ((AUTO, "auto"), (FILE, "file"), (MICROSCOPE, "microscope"),
                                      (INSITU, "in situ"))
#: *PSF model*'s and *start from*'s choices: one channel, two channels, 4Pi
SOURCES = (_AUTO, _FILE, _MICROSCOPE, _INSITU)
STARTS = SOURCES[:-1]
DUAL_SOURCES = (_AUTO, _FILE, _INSITU)
DUAL_STARTS = DUAL_SOURCES[:-1]
FOURPI_SOURCES = (_FILE, _INSITU)
#: *learn*'s choices while it is shown: in situ always learns something
INSITU_LEARNS = tuple(c for c in LEARN_CHOICES if c[0] != "nothing")
#: what in situ learns unless told: the aberrations, which the start -- theory above all -- may lack
INSITU_LEARN = "phase"

SOURCE_LABEL = "PSF model"
START_LABEL = "start from"
SOURCE_HELP = ("auto: the calibration listed for this file's microscope and state; file: a calibration, or a "
               "fitted file; microscope: the pupil in the microscope manager, else its optics in theory; "
               "in situ: learnt from this movie before the fit")
START_HELP = ("what in situ starts from; auto: a pupil calibration listed for this microscope, else the "
              "microscope's pupil, else its optics in theory")


class PSFSource:
    """What *PSF model* and the fields it governs mean together: mixed into a model settings dataclass with
    ``source``, ``start_from``, ``calibration`` and ``learn``."""

    def _focus(self) -> str:
        """The part's *focus*, wherever it keeps it."""
        return self.focus

    @property
    def in_situ(self) -> bool:
        return self.source == INSITU

    @property
    def start(self) -> str:
        """Where the model comes from, or in situ starts from: `AUTO`, `FILE` or `MICROSCOPE`."""
        return (self.start_from if self.in_situ else self.source) or (FILE if self.calibration else AUTO)

    @property
    def learning(self) -> str:
        """What is learnt from the movie: *learn* in situ, else nothing."""
        return self.learn if self.in_situ else "nothing"

    @property
    def mode(self) -> str:
        """How the focus is found: calibrated, typed, auto (the edge) or insitu (`depth.focus_mode`)."""
        return "insitu" if self.in_situ else focus_mode(self._focus(), "nothing")

    def starting(self, path) -> Dict[str, Any]:
        """The fields (for `replace`) once the start is the file at ``path``, still to be learnt from or not."""
        return {"start_from" if self.in_situ else "source": FILE, "calibration": str(path)}

    def unlearnt(self) -> Dict[str, Any]:
        """The fields (for `replace`) for in situ's start fitted as it is, as it was named."""
        return {"source": self.start, "start_from": AUTO}

    @staticmethod
    def fitted_with(path) -> Dict[str, Any]:
        """The fields (for `replace`) once the model is the file at ``path`` and nothing is left to learn."""
        return {"source": FILE, "start_from": AUTO, "calibration": str(path)}


def react(name: str, model: PSFSource) -> Dict[str, Any]:
    """What an edit of ``name`` (a field of the *model* part) sets beside it.  A path is kept only while it
    is what is read: one left under *auto* would be fitted with unseen."""
    if name == "source" and model.source == INSITU:
        return {"start_from": FILE} if model.calibration else {}
    if name in ("source", "start_from"):
        return {} if getattr(model, name) == FILE else {"calibration": ""}
    if name == "calibration":
        field, word = "start_from" if model.in_situ else "source", FILE if model.calibration else AUTO
        return {} if getattr(model, field) == word else {field: word}
    return {}
