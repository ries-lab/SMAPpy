"""Is a trained model suited to the data it localizes?  What a fit (or a preview) found, against what the
model was trained on: photons a frame, background a pixel, and for a Gaussian model the widths in the data's
pixels -- with a better shipped model, or the ranges to train one on, when it is not.

A network reports only what it learnt to: its photons stop at 1.2 times the training's top, its background
likewise and its width at 1.2 times the range's half beyond the middle (`netfit.network.Scaling`).  So data
brighter, wider or on more background than the training pile up at those caps (a share beyond the range),
and data dimmer than it are found less and their photons fall low (a low median).  On data the model was
trained for, the in-frame photons of the molecules on have their median at about 2.4 times the range's
bottom (a blink's first and last frames are partly lit) and 23 % of them below it: so the bottom is said to be
missed only when the median is below it (docs/decode/static-gaussian-models.md).

The judge reads the same few numbers from the model's file (`trained_for`, as `scripts/publish_model.py` lists
them for a shipped model) and from the table (`data_ranges`); `judge` says what is wrong, `better_shipped`
picks the shipped model of a kind whose ranges hold the data, and `suggestion` the ranges a training for the
data would draw -- a first estimate from a model that may be biased, which the Train window's prefit
(Gaussian 2D on the movie) measures again.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

#: a share of the localizations beyond the top of a range (photons, background) or outside the widths that
#: says the data reach past the training
BEYOND = 0.05
WIDTHS_OUTSIDE = 0.10
#: a range's ends counted that much wider before a value is outside it: the caps are 1.2 times the top
SLACK = 1.03
#: fewer localizations than this say nothing either way
MIN_LOCS = 20
#: the ranges a training for the data is suggested: photons from half the 10th percentile to twice the
#: 90th, background from half the 5th to twice the 95th (rather broader than too narrow, Jonas 2026-12-02)
PHOTONS_WIDEN, BACKGROUND_WIDEN = 2.0, 2.0
PHOTONS_FLOOR = 30.0


def _pair(v):
    return None if v is None else (float(v[0]), float(v[1]))


def trained_for(meta: dict) -> dict:
    """What a model file's record (`training.model_file.read_metadata`) says it was trained on:
    ``photons`` and ``background`` (lo, hi), ``widths_px`` (lo, hi) for a Gaussian model, ``pixel_nm``."""
    sim = ((meta.get("settings") or {}).get("simulation") or {})
    drew = meta.get("trained_on") or {}
    photons = _pair(sim.get("photons_range") or drew.get("photons_range"))
    if photons is None:
        mu = drew.get("photons_mu_sig") or ((sim.get("photons_mean"), sim.get("photons_sd"))
                                            if sim.get("photons_mean") else None)
        if mu and mu[0] is not None:
            # DECODE's normal flux: its mean and three spreads the top a fit is judged by, as before
            photons = (max(float(mu[0]) - 2 * float(mu[1]), 0.0), float(mu[0]) + 3 * float(mu[1]))
    out = {"photons": photons, "photons_top": "its mean and three spreads" if photons and not (
               sim.get("photons_range") or drew.get("photons_range")) else "the top of its range", "background": _pair(sim.get("background") or drew.get("background"))}
    psf = meta.get("psf") or {}
    if psf.get("sigma_nm") and psf.get("pixel_nm"):
        px = float(np.sqrt(np.prod(np.broadcast_to(np.asarray(psf["pixel_nm"], float), 2))))
        out["widths_px"] = (psf["sigma_nm"][0] / px, psf["sigma_nm"][1] / px)
        out["pixel_nm"] = px
    return {k: v for k, v in out.items() if v is not None}


@dataclass
class DataRanges:
    """Percentiles of what was found: photons a frame (10th, 50th, 90th), background a pixel (5th, 50th, 95th),
    widths in pixels (5th, 50th, 95th) or None, and how many localizations."""
    n: int
    photons: tuple | None = None
    background: tuple | None = None
    widths_px: tuple | None = None
    # the shares beyond each range, filled by `judge`
    shares: dict = field(default_factory=dict)


def data_ranges(photons=None, background=None, sigma_nm=None, pixel_nm=None) -> DataRanges:
    """`DataRanges` of a fit's columns (any may be None); ``sigma_nm`` with the data's ``pixel_nm`` (one
    number, or x and y) for the widths in pixels."""
    def pct(v, q):
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        return tuple(float(x) for x in np.percentile(v, q)) if len(v) else None
    n = max((len(np.ravel(v)) for v in (photons, background, sigma_nm) if v is not None), default=0)
    widths = None
    if sigma_nm is not None and pixel_nm is not None:
        px = float(np.sqrt(np.prod(np.broadcast_to(np.asarray(pixel_nm, float), 2))))
        widths = pct(np.asarray(sigma_nm, float) / px, (5, 50, 95))
    return DataRanges(n=int(n), photons=None if photons is None else pct(photons, (10, 50, 90)),
                      background=None if background is None else pct(background, (5, 50, 95)), widths_px=widths)


def shares(model: dict, photons=None, background=None, sigma_nm=None, pixel_nm=None) -> dict:
    """The share of the localizations beyond each of the model's ranges: ``photons_above``,
    ``background_above``, ``background_below``, ``widths_outside``."""
    out = {}
    if photons is not None and model.get("photons"):
        out["photons_above"] = float(np.mean(np.asarray(photons, float) > model["photons"][1] * SLACK))
    if background is not None and model.get("background"):
        b = np.asarray(background, float)
        out["background_above"] = float(np.mean(b > model["background"][1] * SLACK))
        out["background_below"] = float(np.mean(b < model["background"][0] / SLACK))
    if sigma_nm is not None and pixel_nm is not None and model.get("widths_px"):
        px = float(np.sqrt(np.prod(np.broadcast_to(np.asarray(pixel_nm, float), 2))))
        w = np.asarray(sigma_nm, float) / px
        lo, hi = model["widths_px"]
        out["widths_outside"] = float(np.mean((w < lo / SLACK) | (w > hi * SLACK)))
    return out


def judge(model: dict, data: DataRanges) -> list:
    """What is wrong, as sentences ([] for a model suited to the data, or too few localizations to say)."""
    if data.n < MIN_LOCS:
        return []
    said, s = [], data.shares
    ph, bg = model.get("photons"), model.get("background")
    if ph and data.photons:
        if s.get("photons_above", 0.0) > BEYOND:
            said.append(f"{s['photons_above']:.0%} of the localizations have more photons than the training drew "
                        f"({ph[1]:,.0f}, {model.get('photons_top', 'the top of its range')}): their photons and "
                        f"positions are extrapolated")
        elif data.photons[1] < ph[0]:
            said.append(f"the data are dimmer than the model was trained for: half the localizations have fewer "
                        f"than {data.photons[1]:,.0f} photons a frame, the training drew {ph[0]:,.0f} to "
                        f"{ph[1]:,.0f} -- dim molecules are missed")
    if bg and data.background:
        if s.get("background_above", 0.0) > BEYOND or data.background[1] > bg[1]:
            said.append(f"{s.get('background_above', 1.0):.0%} of the localizations have a background above the "
                        f"training's {bg[0]:g} to {bg[1]:g} photons a pixel (up to {data.background[2]:,.0f})")
        elif data.background[1] < bg[0]:
            said.append(f"the background is lower than the model was trained for: {data.background[1]:,.1f} photons "
                        f"a pixel (median), the training drew {bg[0]:g} to {bg[1]:g}")
    w = model.get("widths_px")
    if w and data.widths_px and s.get("widths_outside", 0.0) > WIDTHS_OUTSIDE:
        said.append(f"{s['widths_outside']:.0%} of the spots are narrower or wider than the model was trained for "
                    f"({w[0]:.2f} to {w[1]:.2f} pixels; the data {data.widths_px[0]:.2f} to {data.widths_px[2]:.2f})")
    return said


def holds(model: dict, data: DataRanges) -> bool:
    """Whether ``model``'s ranges hold the data's: its photons' median and 90th percentile, its background's
    median and 95th, its widths' 5th and 95th percentiles."""
    ph, bg, w = model.get("photons"), model.get("background"), model.get("widths_px")
    if ph and data.photons and not (ph[0] <= data.photons[1] and data.photons[2] <= ph[1]):
        return False
    if bg and data.background and not (bg[0] <= data.background[1] and data.background[2] <= bg[1]):
        return False
    return not (w and data.widths_px) or (w[0] / SLACK <= data.widths_px[0] and data.widths_px[2] <= w[1] * SLACK)


def better_shipped(entries: list, data: DataRanges, current: str = "") -> dict | None:
    """The shipped model (a registry entry with ``trained_for``) whose ranges hold the data, the one whose
    photons' middle (on a log scale) is nearest the data's median; None if none does or it is ``current``.
    The registry's widths are in the training's pixels, as the data's are (`gaussian_psf.as_widths`)."""
    if not data.photons:
        return None
    best, gap = None, np.inf
    for e in entries:
        t = e.get("trained_for") or {}
        model = {"photons": _pair(t.get("photons")), "background": _pair(t.get("background")),
                 "widths_px": _pair(t.get("widths_px"))}
        if not model["photons"] or not holds(model, data):
            continue
        g = abs(np.log(data.photons[1]) - 0.5 * np.log(model["photons"][0] * model["photons"][1]))
        if g < gap:
            best, gap = e, g
    return None if best is None or best.get("name") == current else best


@dataclass
class Suggestion:
    """The ranges a training for the data would draw: photons a frame, background a pixel, widths in pixels."""
    photons: tuple
    background: tuple | None = None
    widths_px: tuple | None = None

    def line(self) -> str:
        parts = [f"{self.photons[0]:,.0f} to {self.photons[1]:,.0f} photons a frame"]
        if self.background:
            parts.append(f"a background of {self.background[0]:,.0f} to {self.background[1]:,.0f} photons a pixel")
        if self.widths_px:
            parts.append(f"widths of {self.widths_px[0]:.2f} to {self.widths_px[1]:.2f} pixels")
        return ", ".join(parts)


def suggestion(data: DataRanges, model: dict | None = None) -> Suggestion | None:
    """The ranges to train on for ``data``: photons from half the 10th percentile to twice the 90th (at least
    `PHOTONS_FLOOR`), the background from half the 5th to twice the 95th; where the data pile at the model's
    caps their top is not known, so it goes to twice the cap.  None without photons."""
    if not data.photons:
        return None
    hi_cap = model.get("photons", (0, 0))[1] * 1.2 if model and model.get("photons") else np.inf
    top = data.photons[2] * PHOTONS_WIDEN
    if data.photons[2] >= hi_cap / SLACK:
        top = max(top, 2 * hi_cap)
    photons = (max(PHOTONS_FLOOR, data.photons[0] / PHOTONS_WIDEN), top)
    background = None
    if data.background:
        background = (max(data.background[0] / BACKGROUND_WIDEN, 0.5), data.background[2] * BACKGROUND_WIDEN)
    widths = None
    if data.widths_px:
        widths = (data.widths_px[0], data.widths_px[2])
        if model and model.get("widths_px"):
            widths = (min(widths[0], model["widths_px"][0]), max(widths[1], model["widths_px"][1]))
    return Suggestion(photons, background, widths)


@dataclass
class Verdict:
    """`check`'s answer: ``said`` (empty when the model suits the data), the data's ranges, a better shipped
    model's name and the ranges to train on; `lines` says it, `to_dict` keeps it with the table."""
    said: list
    data: DataRanges
    better: str = ""
    suggest: Suggestion | None = None

    @property
    def suited(self) -> bool:
        return not self.said

    def lines(self) -> list:
        if self.suited:
            return []
        out = [f"the model may not suit these data: {s}" for s in self.said]
        if self.better:
            out.append(f"try the shipped model {self.better!r} (shipped: {self.better}), trained for these data's range")
        elif self.suggest is not None:
            out.append(f"no shipped model holds these data: train one (Train a model...) on about "
                       f"{self.suggest.line()} -- the Train window measures them again from the movie")
        return out

    def to_dict(self) -> dict:
        return {"said": list(self.said), "data": asdict(self.data), "better": self.better,
                "suggest": asdict(self.suggest) if self.suggest is not None else None}


def check(meta: dict, photons=None, background=None, sigma_nm=None, pixel_nm=None, shipped: list | None = None,
          current: str = "") -> Verdict:
    """The verdict on a model (its file's record ``meta``) for what it found: the columns of its table, the
    data's pixel; ``shipped``: the registry's entries to offer one of (`shipped_models.entries`), ``current``
    the shipped name in use, if any."""
    model = trained_for(meta)
    data = data_ranges(photons, background, sigma_nm, pixel_nm)
    data.shares = shares(model, photons, background, sigma_nm, pixel_nm)
    said = judge(model, data)
    if not said:
        return Verdict([], data)
    best = better_shipped(shipped or [], data, current)
    return Verdict(said, data, better=best["name"] if best else "", suggest=suggestion(data, model))
