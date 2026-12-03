"""Is a trained model suited to the data it localizes?  What a fit (or a preview) found, against what the
model was trained on: photons a frame, background a pixel, and for a Gaussian model the widths in the data's
pixels -- with a better shipped model, or the ranges to train one on, when it is not.

A network reports only what it learnt to: its photons stop at 1.2 times the training's top, its background
likewise and its width at 1.2 times the range's half beyond the middle (`netfit.network.Scaling`).  So data
wider or on more background than the training pile up at those caps (a share beyond the range), and data
dimmer than it are found less and their photons fall low (a low median).  Data brighter than the training do
not show in the photons -- a model of 1 000 - 8 000 photons reported 6 500 at the median for spots of 14 000
and of 40 000 -- but in the positions: it takes a bright spot's wings for neighbours and localizes it several
times, so its precision fell from 0.99 to 0.65 and 0.30 while its recall stayed 1.  So the nearest
neighbours in the same frame are counted (`close_pairs`): on data a model was trained for it finds fewer
within a pixel than chance (it resolves no pair that close), 1 - 4 %; on spots brighter than its training
36 - 44 %.  A share within a pixel against the share 2 - 3 pixels away keeps lines and clusters of molecules
from looking alike (docs/decode/static-gaussian-models.md).  On data the model was
trained for, the in-frame photons of the molecules on have their median at about 2.4 times the range's
bottom (a blink's first and last frames are partly lit) and 23 % of them below it: so the bottom is said to be
missed only when the median is well below it, `DIMMER` (docs/decode/static-gaussian-models.md).

**The camera.**  An EM register doubles the variance of the photons it amplifies (`CameraMetadata.excess_noise`),
so EMCCD data at a mean of N photons and their positions are, in the first two moments, sCMOS data of N / 2
photons: the DECODE fitter hands a model trained without EM gain the EMCCD data's photons halved and doubles
what it reports, and a model trained with EM gain sCMOS data's photons doubled (`noise_scale`, `WindowEngine`).
On the static grid an sCMOS model on halved EMCCD data found what the EMCCD twin found, its range twice as many
photons (docs/decode/static-gaussian-models.md §5.4).  So a model's ranges are read in the data's photons
(`on_camera`): an sCMOS model of 1 000 - 8 000 photons holds EMCCD data of 2 000 - 16 000.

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
#: the data are dimmer than the training when the photons' median is below this share of its range's bottom.
#: On the static grid a dimmer tier found 0.15 - 0.35 more (Jaccard) once the median was below 0.8 times the
#: bottom, and between 0.8 and 1 at most 0.05 more and often less: GS4 at 1 000 photons (median 0.8 - 0.9 of
#: its bottom) still found 0.97, GS5 at 3 000 (0.9 - 1.0) 0.98 (docs/decode/static-gaussian-models.md)
DIMMER = 0.8
#: the ranges a training for the data is suggested: photons from half the 10th percentile to twice the
#: 90th, background from half the 5th to twice the 95th (rather broader than too narrow, Jonas 2026-12-02)
PHOTONS_WIDEN, BACKGROUND_WIDEN = 2.0, 2.0
PHOTONS_FLOOR = 30.0
#: bright spots split (`close_pairs`): more than this share of the localizations with another within a pixel in
#: the same frame, and more than this many times as many within a pixel as 2 - 3 pixels away.  Measured on the
#: static grid (docs/decode/static-gaussian-models.md): a model on data within its range at most 0.07 and 0.25
#: (it merges most true pairs nearer than a pixel: at 50 molecules a 40 x 40 pixels the truth has 0.094, the fit
#: 0.04); on spots 1.4 - 60 times brighter than its top 0.12 - 0.45 and 0.39 - 7.  Molecules on filaments, 12 lit
#: at once on each 64 pixels of four, give 0.08 and 0.4 once pairs nearer than 0.8 pixels are merged as a fit does
SPLIT_SHARE, SPLIT_RATIO = 0.10, 0.35
#: frames sampled for the nearest neighbours: enough for a share to a percent, fast on any table
SPLIT_FRAMES = 300


def close_pairs(frame, x_px, y_px, frames: int = SPLIT_FRAMES, seed: int = 0) -> tuple:
    """``(share, ratio)`` of the localizations' nearest neighbours in the same frame (positions in pixels): the
    share within one pixel, and how many are within one pixel against 2 - 3 pixels away; over ``frames``
    frames drawn at random.  ``(0, 0)`` for too few."""
    from scipy.spatial import cKDTree
    frame = np.asarray(frame)
    x, y = np.asarray(x_px, float), np.asarray(y_px, float)
    order = np.argsort(frame, kind="stable")
    _, starts, counts = np.unique(frame[order], return_index=True, return_counts=True)
    rng = np.random.default_rng(seed)
    pick = np.flatnonzero(counts > 1)
    if len(pick) > frames:
        pick = rng.choice(pick, frames, replace=False)
    near = []
    for k in pick:
        i = order[starts[k]:starts[k] + counts[k]]
        d, _ = cKDTree(np.c_[x[i], y[i]]).query(np.c_[x[i], y[i]], k=2)
        near.append(d[:, 1])
    if not near:
        return 0.0, 0.0
    d = np.concatenate(near)
    within, far = int(np.sum(d < 1.0)), int(np.sum((d >= 2.0) & (d < 3.0)))
    return float(within / len(d)), float(within / max(far, 1))


#: an EM register's excess noise, in variance, as `CameraMetadata.excess_noise` takes it
EM_EXCESS = 2.0


def _pair(v):
    return None if v is None else (float(v[0]), float(v[1]))


def excess_noise(meta: dict) -> float | None:
    """The excess noise of the camera a model was trained on (`EM_EXCESS` with EM gain, 1 without); None where
    its record does not say (DECODE's port's, a two-channel or 4Pi model's: their frames are not rescaled)."""
    meta = meta or {}
    cam = (meta.get("settings") or {}).get("camera")
    if not isinstance(cam, dict) or meta.get("channels"):
        return None
    return EM_EXCESS if cam.get("em_gain") else 1.0


def noise_scale(meta: dict, data_excess: float | None) -> float:
    """What the data's photons are multiplied by before the network, and what it reports divided by: the
    model's excess noise over the data's -- 0.5 for EMCCD data and a model trained on an sCMOS, 2 the other
    way, 1 for the same camera or where either is not known."""
    model = excess_noise(meta)
    return 1.0 if model is None or not data_excess else float(model) / float(data_excess)


def on_camera(model: dict, data_excess: float | None) -> dict:
    """``model``'s ranges (`trained_for`, or a registry entry's ``trained_for`` read alike) in the photons of
    data with ``data_excess``: photons and background times the data's excess noise over the model's
    (`noise_scale`'s inverse); unchanged where either is not known."""
    m = model.get("excess_noise")
    if not m or not data_excess or float(m) == float(data_excess):
        return model
    k = float(data_excess) / float(m)
    out = dict(model)
    for name in ("photons", "background"):
        if out.get(name):
            out[name] = (out[name][0] * k, out[name][1] * k)
    return out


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
    if excess_noise(meta) is not None:
        out["excess_noise"] = excess_noise(meta)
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


def shares(model: dict, photons=None, background=None, sigma_nm=None, pixel_nm=None, positions=None) -> dict:
    """The share of the localizations beyond each of the model's ranges: ``photons_above``,
    ``background_above``, ``background_below``, ``widths_outside``; with ``positions`` (frame, x, y in
    pixels) ``close_share`` and ``close_ratio`` (`close_pairs`)."""
    out = {}
    if positions is not None:
        out["close_share"], out["close_ratio"] = close_pairs(*positions)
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


def _split(data: DataRanges) -> bool:
    """Whether the model split the data's spots: too many close pairs (`SPLIT_SHARE`, `SPLIT_RATIO`)."""
    return data.shares.get("close_share", 0.0) > SPLIT_SHARE and data.shares.get("close_ratio", 0.0) > SPLIT_RATIO


def _background_capped(data: DataRanges, model: dict) -> bool:
    """Whether the data's background piles at the model's cap (1.2 times its top): spots far too bright for a
    model read as a background it cannot report, and their split pieces as fewer close pairs than `_split`
    wants (a dim model on spots 10 times its top, docs/decode/static-gaussian-models.md)."""
    bg = model.get("background")
    return bool(bg and data.background and data.background[2] >= 1.2 * bg[1] / SLACK)


def judge(model: dict, data: DataRanges) -> list:
    """What is wrong, as sentences ([] for a model suited to the data, or too few localizations to say)."""
    if data.n < MIN_LOCS:
        return []
    said, s = [], data.shares
    ph, bg = model.get("photons"), model.get("background")
    split = _split(data)
    if split:
        said.append(f"the spots are brighter than the model was trained for{f' (up to {ph[1]:,.0f} photons a frame)' if ph else ''}: "
                    f"it splits them, {s['close_share']:.0%} of the localizations have another within a pixel in the "
                    f"same frame -- most of those are false")
    if ph and data.photons:
        if split:
            pass
        elif s.get("photons_above", 0.0) > BEYOND:
            said.append(f"{s['photons_above']:.0%} of the localizations have more photons than the training drew "
                        f"({ph[1]:,.0f}, {model.get('photons_top', 'the top of its range')}): their photons and "
                        f"positions are extrapolated")
        elif data.photons[1] < DIMMER * ph[0]:
            said.append(f"the data are dimmer than the model was trained for: half the localizations have fewer "
                        f"than {data.photons[1]:,.0f} photons a frame, the training drew {ph[0]:,.0f} to "
                        f"{ph[1]:,.0f} -- dim molecules are missed")
    if bg and data.background:
        if s.get("background_above", 0.0) > BEYOND or data.background[1] > bg[1]:
            said.append(f"{s.get('background_above', 1.0):.0%} of the localizations have a background above the "
                        f"training's {bg[0]:g} to {bg[1]:g} photons a pixel (up to {data.background[2]:,.0f})"
                        + (" -- at the model's cap: the spots are likely brighter than it was trained for too"
                           if not split and _background_capped(data, model) else ""))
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


def better_shipped(entries: list, data: DataRanges, current: str = "", excess: float | None = None) -> dict | None:
    """The shipped model (a registry entry with ``trained_for``) whose ranges hold the data, the one whose
    photons' middle (on a log scale) is nearest the data's median; None if none does or it is ``current``.
    The registry's widths are in the training's pixels, as the data's are (`gaussian_psf.as_widths`); its
    photons in the data's camera's (`on_camera`, ``excess`` the data's excess noise)."""
    if not data.photons:
        return None
    best, gap = None, np.inf
    for e in entries:
        t = e.get("trained_for") or {}
        model = on_camera({"photons": _pair(t.get("photons")), "background": _pair(t.get("background")),
                           "widths_px": _pair(t.get("widths_px")), "excess_noise": t.get("excess_noise")}, excess)
        if not model["photons"] or not holds(model, data):
            continue
        g = abs(np.log(data.photons[1]) - 0.5 * np.log(model["photons"][0] * model["photons"][1]))
        if g < gap:
            best, gap = e, g
    return None if best is None or best.get("name") == current else best


def _brighter(data: DataRanges, model: dict) -> DataRanges:
    """The data as a split model's caps leave them: brighter than its top by at least its cap, the rest as found;
    for `better_shipped` to offer a model that reaches past them."""
    hi = model.get("photons", (0, 0))[1]
    # the next tier up, as a start: a model that splits those too is said to again
    return DataRanges(data.n, (hi, 1.5 * hi, 2.5 * hi), data.background, data.widths_px, data.shares)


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
    beyond = _split(data) or (model is not None and _background_capped(data, model))
    if data.photons[2] >= hi_cap / SLACK or beyond:
        # at the cap, or split: the data's own top is not known -- beyond the model's, how far the prefit says
        top = max(top, 2 * hi_cap if np.isfinite(hi_cap) else top)
    photons = (max(PHOTONS_FLOOR, data.photons[0] / PHOTONS_WIDEN), top)
    background = None
    if data.background:
        background = (max(data.background[0] / BACKGROUND_WIDEN, 0.5), data.background[2] * BACKGROUND_WIDEN)
        if model is not None and _background_capped(data, model):
            # the data's background is not known either: beyond the model's cap, as far as the photons'
            background = (background[0], max(background[1], 2 * 1.2 * model["background"][1]))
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
          current: str = "", positions=None, excess: float | None = None) -> Verdict:
    """The verdict on a model (its file's record ``meta``) for what it found: the columns of its table, the
    data's pixel, ``positions`` (frame, x, y in pixels) for split spots; ``shipped``: the registry's entries to
    offer one of (`shipped_models.entries`), ``current`` the shipped name in use, if any; ``excess``: the data's
    camera's excess noise (`CameraMetadata.excess_noise`), which the model's ranges are read in (`on_camera`;
    None: as the model has them)."""
    model = on_camera(trained_for(meta), excess)
    data = data_ranges(photons, background, sigma_nm, pixel_nm)
    data.shares = shares(model, photons, background, sigma_nm, pixel_nm, positions)
    said = judge(model, data)
    if not said:
        return Verdict([], data)
    # a split model's photons are not the data's, nor a capped background: no shipped model is judged from
    # them, only brighter ones
    beyond = _split(data) or _background_capped(data, model)
    def top(e):
        t = e.get("trained_for") or {}
        return (on_camera({"photons": _pair(t.get("photons")), "excess_noise": t.get("excess_noise")}, excess)
                .get("photons") or (0, 0))[1]
    best = better_shipped([e for e in (shipped or []) if not beyond or top(e) > model.get("photons", (0, np.inf))[1]],
                          data if not beyond else _brighter(data, model), current, excess)
    return Verdict(said, data, better=best["name"] if best else "", suggest=suggestion(data, model))
