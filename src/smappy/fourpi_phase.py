"""The cavity's phase of a 4Pi movie: a smooth curve in time, a map over the field, and the envelope's bias.

A molecule at height z has the phase ``k z + c(t) + F(x, y)``: c the cavity's phase as it drifts, F what it
differs by over the field.  The fit measures z a second time, from the spot's shape, and that envelope z is
``z + b(z)`` plus noise, b a bias of the model's shape that is the same over the whole field.  So

    phase - k z_env  =  c(t) + F(x, y) - k b(z) + noise        (wrapped)

and `fit_phase` finds the three together, on the wrapped phases (a von Mises likelihood: no fringe has to be
known first), by fitting each in turn to what the others leave until nothing moves.  `smappy.fourpi.unwrap`
then puts each phase on its fringe.  Measured on three movies (docs/4pi.md §37):

* **c is a smoothing spline** whose stiffness the data choose, not a mean per time window.  Windows of 1000
  frames cost 1-3.5 nm of z against it; a curve of ten parameters cost 2-4 nm, since a real cavity moves within
  a few hundred frames.  The stiffness is a *time scale*: swings of that period are halved, slower ones kept.
* **F is a polynomial**, up to a cubic, of the lowest order the data ask for: 0.9-2.4 rad over 12-19 um, the
  same over an hour while c drifted by radians.  Not free tiles: they follow the structure and leave holes.
* **b has to be in the fit**, or the sample's own relief looks like a field: on the Ries-lab Nup96 it doubled F.
  z never gets it: the phase is the better ruler.  Nor, by default, the choice of the fringe: the bias is
  measured where the envelope is sharp, and used to choose the fringes of all the others it put the same
  molecule's localizations in consecutive frames a fringe apart more often on tubulin (1.5 to 2.6 % of the
  pairs) and on no movie less often.

F and an envelope bias that varies over the field cannot be told apart here -- both are ``phase - k z_env`` --
and for choosing the fringe need not be.

**What is chosen is chosen on other molecules**: the field is cut into squares like a chess board, the model
fitted on the black ones and judged on the white, and the other way round.  Held-out *frames* would not do, as
a molecule blinks on over several, nor localizations at random.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

#: the field's polynomial orders by name
ORDERS = {"flat": 0, "plane": 1, "quadratic": 2, "cubic": 3}
#: the side of the chess board's squares, nm: several structures wide, a small part of a field
SQUARE_NM = 1000.0
#: an order (or the bias) is taken where it gains this many standard errors, over the squares, on held-out ones
GAIN_SIGMAS = 2.0
#: the map and the bias, and the choice of the order, take at most this many localizations, evenly over the
#: movie: their errors are far below a degree then, and the hour-long movies stay a matter of seconds.  The
#: curve in time uses every one
FIT_ON = 200_000
#: what a localization's phase - k z_env varies by at least, rad, whatever its errors say: without it the few
#: brightest, whose stated errors are a tenth of their scatter, would carry the fit
FLOOR_RAD = 0.25
#: the bias is fitted on localizations whose envelope error, as wide as the scatter shows, fits this many times
#: into half a period, and held beyond their 2nd-98th percentile in z.  By their error, not by how near their
#: fringe is: ghosts beyond the sample's edges can lie close to theirs, with z_env pulled to the sample, and
#: with them the bias bent towards the ghosts and made more of them (23 to 28 % on a simulated poor envelope)
SAFE = 3.0
#: the bias's prior, nm: its size, and how far it bends from one knot to the next
BIAS_NM, BIAS_BEND_NM = 40.0, 15.0


def _wrap(a):
    return np.angle(np.exp(1j * np.asarray(a, float)))


# ---------------------------------------------------------------- splines, and the curve in time

def _basis(x, lo: float, hi: float, n: int):
    """Cubic B-splines on ``n`` equal intervals of [lo, hi], x held at the ends: (len(x), n + 3), sparse."""
    from scipy.interpolate import BSpline
    h = (hi - lo) / n
    x = np.clip(np.asarray(x, float), lo, hi - 1e-9 * (hi - lo))
    return BSpline.design_matrix(x, lo + h * np.arange(-3, n + 4), 3).tocsr()


def _bends(m: int):
    """The second differences of m coefficients."""
    from scipy.sparse import diags
    return diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(m - 2, m)).tocsr()


@dataclass
class Curve:
    """A smooth curve over frames, held beyond its ends."""
    first: float
    last: float
    coefficients: np.ndarray
    time_scale: float
    parameters: float = float("nan")          # how many it amounts to: the trace of its hat matrix
    covariance: Optional[np.ndarray] = None

    def _at(self, frame):
        return _basis(frame, self.first, self.last, len(self.coefficients) - 3)

    def __call__(self, frame):
        return self._at(frame) @ self.coefficients

    def error(self, frame):
        B = self._at(frame)
        return np.sqrt(np.maximum(np.asarray(B.multiply(B @ self.covariance).sum(1)).ravel(), 0))


class _Time:
    """The unit phasors summed over bins of a quarter knot, which is all a curve needs of them: the hour-long
    movie's twelve million localizations become a few thousand sums, and trying a stiffness costs nothing."""

    def __init__(self, frame, weight):
        self.first, self.last = float(frame.min()), float(frame.max()) + 1.0
        span = self.last - self.first
        # knots no closer than 25 frames, than ten localizations, or than 1/1500 of the movie
        self.knot = max(25.0, 10.0 * span / len(frame), span / 1500.0)
        self.n = max(int(np.ceil(span / self.knot)), 1)
        self.knot = span / self.n
        bins = 4 * self.n
        self.bin = np.minimum(((frame - self.first) / span * bins).astype(int), bins - 1)
        self.bins = bins
        self.centre = self.first + (np.arange(bins) + 0.5) * span / bins
        self.weight = weight
        self.B = _basis(self.centre, self.first, self.last, self.n)
        self.D = _bends(self.n + 3)

    def sums(self, angle, weight=None):
        w = self.weight if weight is None else weight
        return (np.bincount(self.bin, w * np.cos(angle), self.bins)
                + 1j * np.bincount(self.bin, w * np.sin(angle), self.bins))

    def start(self, sums, weight):
        """The phase in windows of equal weight, about 60 localizations each, unwrapped."""
        total = np.bincount(self.bin, weight, self.bins)
        n = int(np.clip((weight > 0).sum() / 60, 1, self.n))
        group = np.minimum((np.cumsum(total) - total / 2) / total.sum() * n, n - 1).astype(int)
        s = np.bincount(group, sums.real, n) + 1j * np.bincount(group, sums.imag, n)
        w = np.bincount(group, total, n)
        centre = np.bincount(group, total * self.centre, n) / np.maximum(w, 1e-300)
        ok = np.abs(s) > 0
        return np.interp(self.centre, centre[ok], np.unwrap(np.angle(s[ok])))

    def fit(self, sums, time_scale: float, start, finish: bool = False, variance: float = 1.0) -> Curve:
        """The curve that maximises sum |S| cos(arg S - c) less its bending energy.  On data of r per frame
        (the likelihood's curvature) a penalty ``r (T / 2 pi)^4`` on the second derivative squared halves a
        swing of period T: that is how the time scale is a stiffness."""
        from scipy.sparse import diags, identity
        from scipy.sparse.linalg import splu, spsolve
        B, D = self.B, self.D
        rate = np.abs(sums).sum() / (self.last - self.first)
        penalty = rate * (time_scale / (2 * np.pi)) ** 4 / self.knot ** 3
        small = 1e-9 * max(np.abs(sums).sum() / self.n, 1e-12)
        P = penalty * (D.T @ D) + small * identity(self.n + 3)
        c = spsolve((B.T @ B + 1e-6 * (D.T @ D) + 1e-9 * identity(self.n + 3)).tocsc(), B.T @ start)
        size, angle = np.abs(sums), np.angle(sums)
        for _ in range(30):
            r = _wrap(angle - B @ c)
            A = (B.T @ diags(size * np.maximum(np.cos(r), 0.1)) @ B + P).tocsc()
            step = spsolve(A, B.T @ (size * np.sin(r)) - P @ c)
            c = c + step
            if np.abs(step).max() < 1e-4:
                break
        curve = Curve(self.first, self.last, c, float(time_scale))
        if finish:
            inverse = splu(A).solve(np.eye(len(c)))
            curve.covariance = inverse * variance
            curve.parameters = float(np.sum((B.T @ diags(size * np.maximum(np.cos(r), 0.1)) @ B).toarray()
                                            * inverse))
        return curve

    def scales(self):
        """The time scales to choose from: from three knots to four times the movie, a factor 1.6 apart."""
        lo, hi = 3 * self.knot, max(4 * (self.last - self.first), 4 * self.knot)
        return np.geomspace(lo, hi, max(int(np.ceil(np.log(hi / lo) / np.log(1.6))) + 1, 2))

    def choose(self, angle, fold) -> float:
        """The time scale whose curve, fitted on one fold, best predicts the other's phases."""
        parts = []
        for f in (0, 1):
            w = np.where(fold == f, self.weight, 0.0)
            if not w.any():
                return float(self.scales()[-1])
            parts.append((self.sums(angle, w), w))
        starts = [self.start(*p) for p in parts]
        best, score = None, -np.inf
        for scale in self.scales()[::-1]:                  # ties go to the stiffer
            s = sum(float(np.sum((parts[1 - f][0] * np.exp(-1j * (self.B @ self.fit(
                parts[f][0], scale, starts[f]).coefficients))).real)) for f in (0, 1))
            if s > score * (1 + 1e-9):
                best, score = float(scale), s
        return best


# ---------------------------------------------------------------- the field and the bias

def _powers(order: int):
    return [(i, d - i) for d in range(1, order + 1) for i in range(d + 1)]


@dataclass
class FieldMap:
    """The phase over the field: a polynomial in x and y on [-1, 1], zero on average over the localizations,
    held at the edges of the field it was fitted on."""
    centre: tuple = (0.0, 0.0)
    half: tuple = (1.0, 1.0)
    order: int = 0
    coefficients: np.ndarray = field(default_factory=lambda: np.zeros(0))
    mean: float = 0.0

    def unit(self, x, y):
        return (np.clip((np.asarray(x, float) - self.centre[0]) / self.half[0], -1, 1),
                np.clip((np.asarray(y, float) - self.centre[1]) / self.half[1], -1, 1))

    def design(self, x, y, order=None):
        u, v = self.unit(x, y)
        powers = _powers(self.order if order is None else order)
        return np.stack([u ** i * v ** j for i, j in powers], 1) if powers else np.zeros((u.size, 0))

    def __call__(self, x, y):
        if not self.order:
            return np.zeros(np.shape(x))
        return self.design(x, y) @ self.coefficients - self.mean


@dataclass
class EnvelopeBias:
    """What the envelope's z is off by at each height (nm, z the phase's), zero on average over the
    localizations it was fitted on and held beyond them."""
    low: float
    high: float
    coefficients: np.ndarray
    mean: float = 0.0

    def __call__(self, z_nm):
        z = np.asarray(z_nm, float)
        out = _basis(np.nan_to_num(z.ravel()), self.low, self.high,
                     len(self.coefficients) - 3) @ self.coefficients - self.mean
        return out.reshape(z.shape)


# ---------------------------------------------------------------- the model

@dataclass
class PhaseModel:
    """`fit_phase`'s answer: the cavity's phase anywhere, and what it was made from."""
    phase_per_nm: float
    curve: Curve
    map: FieldMap
    bias: Optional[EnvelopeBias]
    spread: float                      # robust sd of phase - k z_env about the model, rad
    tiles: Optional[dict] = None       # the field as measured, for the figure
    windows: Optional[dict] = None     # the phase in windows, for the figure
    bias_points: Optional[dict] = None
    note: str = ""

    def at(self, frame, x_nm=None, y_nm=None):
        """The phase to take off, unwrapped: the curve at the frame plus the map at the place."""
        out = self.curve(np.asarray(frame, float))
        return out if x_nm is None or not self.map.order else out + self.map(x_nm, y_nm)


class _Data:
    def __init__(self, phase, phase_err, z_env, z_env_err, frame, x, y, k):
        self.k = float(k)
        self.phase, self.z_env, self.frame = phase, z_env, frame
        self.x, self.y = x, y
        self.env_err = z_env_err
        self.weight = 1.0 / (phase_err ** 2 + (k * z_env_err) ** 2 + FLOOR_RAD ** 2)
        self.weight = self.weight / self.weight.mean()
        self.psi = phase - k * z_env

    def take(self, rows):
        out = object.__new__(_Data)
        out.k = self.k
        for name in ("phase", "z_env", "frame", "env_err", "weight", "psi"):
            setattr(out, name, getattr(self, name)[rows])
        out.x, out.y = ((None, None) if self.x is None else (self.x[rows], self.y[rows]))
        return out


def _squares(data: _Data):
    """The chess board: each localization's square and its colour."""
    if data.x is None:                        # no positions: stretches of time, the next best
        square = (np.arange(len(data.frame)) // 200).astype(int)
        return square, square % 2
    x, y = data.x - data.x.min(), data.y - data.y.min()
    side = max(min(SQUARE_NM, max(np.ptp(x), np.ptp(y)) / 6), 1e-6)
    i, j = np.floor(x / side).astype(int), np.floor(y / side).astype(int)
    return i * (j.max() + 1) + j, (i + j) % 2


def _heights(data: _Data, base, bias):
    """z from the phase on the fringe the envelope is nearest, how far the envelope is off it (nm, about the
    model with the bias), and whether its error makes the fringe a safe one (`SAFE`)."""
    k, period = data.k, 2 * np.pi / abs(data.k)
    z0 = (data.phase - base) / k
    b = 0.0 if bias is None else bias(z0 + np.round((data.z_env - z0) / period) * period)
    z = z0 + np.round((data.z_env - b - z0) / period) * period
    off = data.z_env - z - (0.0 if bias is None else bias(z))
    chi = off / data.env_err
    scale = max(1.4826 * float(np.median(np.abs(chi - np.median(chi)))), 1.0)
    return z, off, data.env_err * scale * SAFE < period / 2


def _fit_bias(data: _Data, z, off, use, previous) -> Optional[EnvelopeBias]:
    """The bias that the safe localizations' envelope shows, robustly: a spline with knots a quarter of a
    period apart, held small and smooth by its prior (`BIAS_NM`, `BIAS_BEND_NM`)."""
    if use.sum() < 200:
        return None
    zz = z[use]
    total = off[use] + (0.0 if previous is None else previous(zz))
    low, high = np.percentile(zz, [2, 98])
    period = 2 * np.pi / abs(data.k)
    if high - low < 20.0:
        return None
    n = max(int(np.ceil((high - low) / (period / 4))), 1)
    B = _basis(zz, low, high, n)
    D = _bends(n + 3)
    # each localization's say, nm^-2, by the scatter there is rather than the one its errors promise
    var = 1.0 / data.weight[use]
    c = np.zeros(n + 3)
    for _ in range(8):
        r = total - B @ c
        s2 = (1.4826 * np.median(np.abs(r) / np.sqrt(var))) ** 2 * var
        w = 1.0 / np.maximum(s2, 1.0) / (1 + r ** 2 / (4 * np.maximum(s2, 1.0)))       # Cauchy, at 2 sd
        A = (B.multiply(w[:, None]).T @ B).toarray()
        A += np.eye(n + 3) / BIAS_NM ** 2 + (D.T @ D).toarray() / BIAS_BEND_NM ** 2
        new = np.linalg.solve(A, B.T @ (w * total))
        moved, c = np.abs(new - c).max(), new
        if moved < 0.05:
            break
    out = EnvelopeBias(float(low), float(high), c)
    out.mean = float(np.average(out(zz), weights=w))
    return out


def _fit_map(data: _Data, angle, weight, design, start):
    """Newton on sum w cos(angle - P c): the map's coefficients with a constant of their own, which the curve
    takes up in its turn."""
    P = np.c_[design, np.ones(len(design))]
    c = np.r_[start, 0.0]
    for _ in range(20):
        r = _wrap(angle - P @ c)
        # the cosine's curvature, kept positive: a robust step that cannot run uphill
        A = (P * (weight * np.maximum(np.cos(r), 0.1))[:, None]).T @ P
        step = np.linalg.solve(A + 1e-9 * np.trace(A) * np.eye(len(A)), P.T @ (weight * np.sin(r)))
        c = c + step
        if np.abs(step).max() < 1e-4:
            break
    return c[:-1]


def _tilt(data: _Data, time: _Time, map0: FieldMap, angle, weight):
    """The plane to start from: the tilt, up to two fringes across the field either way, at which the phases
    of each stretch of time line up best.  Newton alone from a flat field found the wrong map in one of five
    trials at one fringe across the field, and in four of five at a fringe and a half."""
    rows = np.flatnonzero(weight > 0)
    if len(rows) > 20000:
        rows = rows[np.linspace(0, len(rows) - 1, 20000).astype(int)]
    n = int(np.clip(len(rows) / 100, 1, 200))
    order = np.argsort(data.frame[rows], kind="stable")
    window = np.empty(len(rows), int)
    window[order] = np.arange(len(rows)) * n // len(rows)
    u, v = map0.unit(data.x[rows], data.y[rows])
    w, a = weight[rows], angle[rows]

    def score(p, q):
        e = a - p * u - q * v
        return float(np.hypot(np.bincount(window, w * np.cos(e), n), np.bincount(window, w * np.sin(e), n)).sum())
    best = max(((score(p, q), p, q) for p in range(-7, 8) for q in range(-7, 8)), key=lambda s: s[0])
    for step in (0.5, 0.25):
        best = max(((score(best[1] + i * step, best[2] + j * step), best[1] + i * step, best[2] + j * step)
                    for i in (-1, 0, 1) for j in (-1, 0, 1)), key=lambda s: s[0])
    return np.array([best[2], best[1]]), best[0] - score(0.0, 0.0)          # in `_powers`' order: y, then x


def _solve(data: _Data, time: _Time, weight, map0: FieldMap, order: int, with_bias: bool, time_scale: float,
           begin=None, rounds: int = 12):
    """Curve, map and bias, each fitted to what the others leave, until the phase moves by under 0.003 rad."""
    coefficients = np.zeros(len(_powers(order)))
    bias = None
    if begin is not None:
        n = min(len(coefficients), len(begin[1]))
        coefficients[:n] = begin[1][:n]
        bias = begin[2] if with_bias else None
    design = map0.design(data.x, data.y, order) if order else np.zeros((len(data.psi), 0))
    curve, before = None, None
    shape = np.zeros(len(data.psi)) if bias is None or begin is None else None
    use = weight > 0
    for _ in range(rounds):
        F = design @ coefficients if order else 0.0
        if shape is None:
            z, off, safe = _heights(data, begin[0](data.frame) + F, bias)
            shape = -data.k * bias(z)
        angle = data.psi - shape - F
        sums = time.sums(angle, weight)
        # from where it stands, unwrapped afresh only the first time
        start = time.start(sums, weight) if curve is None else time.B @ curve.coefficients
        curve = time.fit(sums, time_scale, start)
        c = curve(data.frame)
        if order:
            coefficients = _fit_map(data, (data.psi - shape - c)[use], weight[use], design[use], coefficients)
            F = design @ coefficients
        if with_bias:
            z, off, safe = _heights(data, c + F, bias)
            bias = _fit_bias(data, z, off, use & safe, bias)
            shape = np.zeros(len(data.psi)) if bias is None else -data.k * bias(z)
        now = c + F
        if before is not None and np.abs(_wrap(now - before)).max() < 0.003:
            break
        before = now
        if not order and not with_bias:
            break
    return curve, coefficients, bias


def _predict(data: _Data, solved, map0, order):
    """cos of every localization's residual about the model: the likelihood's share of each, up to a factor."""
    curve, coefficients, bias = solved
    base = curve(data.frame)
    if order:
        base = base + map0.design(data.x, data.y, order) @ coefficients
    r = data.psi - base
    if bias is not None:
        z, _, _ = _heights(data, base, bias)
        r = r + data.k * bias(z)
    return np.cos(r)


def _better(new, old, weight, square) -> bool:
    """Whether ``new`` predicts held-out localizations better than ``old``: the gain per square, summed,
    above `GAIN_SIGMAS` of its standard error over the squares."""
    gain = np.bincount(square, weight * (new - old))
    gain = gain[np.bincount(square) > 0]
    return bool(gain.sum() > GAIN_SIGMAS * np.sqrt(len(gain) * np.var(gain)) and gain.sum() > 0)


def fit_phase(phase, phase_err, z_env_nm, z_env_err_nm, frame, phase_per_nm: float, x_nm=None, y_nm=None,
              time_scale: float = 0.0, order: Optional[int] = None, envelope_bias: bool = True,
              min_count: int = 20, report: Optional[Callable] = None) -> PhaseModel:
    """The cavity's phase of one file, from its localizations (module docstring).

    ``time_scale`` (frames) sets how stiff the curve in time is, 0 lets the data choose.  ``order`` is the
    field's polynomial order, 0 for one phase over the field, None to take the lowest that the data ask for;
    without positions the field is flat.  ``envelope_bias`` fits b(z), which is kept where it predicts better.
    Fewer than ``min_count`` usable localizations is an error; with few, what the data cannot show (an order,
    the bias, a fast drift) is not taken.
    """
    tell = report or (lambda text: None)
    phase, phase_err, z_env, z_err, frame = (np.asarray(v, float) for v in
                                             (phase, phase_err, z_env_nm, z_env_err_nm, frame))
    k = float(phase_per_nm)
    period = 2 * np.pi / abs(k)
    ok = (np.isfinite(phase) & np.isfinite(phase_err) & np.isfinite(z_env) & np.isfinite(z_err)
          & np.isfinite(frame) & (z_err > 0)
          # unsure by half a fringe or more, the envelope says nothing about the phase
          & (z_err < period / 2))
    placed = x_nm is not None and y_nm is not None
    if placed:
        x, y = np.asarray(x_nm, float), np.asarray(y_nm, float)
        ok &= np.isfinite(x) & np.isfinite(y)
    if ok.sum() < min_count:
        raise ValueError(f"only {int(ok.sum())} localizations have a phase and an envelope z good enough to "
                         f"follow the cavity's phase; it takes at least {min_count}")
    data = _Data(phase[ok], phase_err[ok], z_env[ok], z_err[ok], frame[ok], x[ok] if placed else None,
                 y[ok] if placed else None, k)
    square, fold = _squares(data)
    time = _Time(data.frame, data.weight)

    map0 = FieldMap()
    if placed:
        (xl, xh), (yl, yh) = (data.x.min(), data.x.max()), (data.y.min(), data.y.max())
        map0 = FieldMap(((xl + xh) / 2, (yl + yh) / 2), (max((xh - xl) / 2, 1e-6), max((yh - yl) / 2, 1e-6)))
    highest = (ORDERS["cubic"] if order is None else int(order)) if placed else 0

    def scale_for(angle):
        return float(time_scale) if time_scale else time.choose(angle, fold)

    # a first stiffness, with the steepest part of the field out of the way
    tilt = np.zeros(2)
    if highest:
        tell("the phase over the field")
        tilt, gained = _tilt(data, time, map0, data.psi, data.weight)
        if gained <= 0:
            tilt = np.zeros(2)
    scale = scale_for(data.psi - (map0.design(data.x, data.y, 1) @ tilt if highest else 0.0))

    # the order and the bias, judged on the squares the fit has not seen
    n = len(data.psi)
    rows = np.arange(n) if n <= FIT_ON else np.linspace(0, n - 1, FIT_ON).astype(int)
    part, part_square, part_fold = (data, square, fold) if n <= FIT_ON else \
        (data.take(rows), square[rows], fold[rows])
    part_time = time if n <= FIT_ON else _Time(part.frame, part.weight)
    use_bias = bool(envelope_bias)
    chosen = highest
    if (order is None and highest) or use_bias:
        def held_out(o, biased, begins):
            values, found = np.zeros(len(rows)), []
            for f in (0, 1):
                s = _solve(part, part_time, np.where(part_fold == f, part.weight, 0.0), map0, o, biased, scale,
                           begins[f])
                found.append(s)
                values[part_fold != f] = _predict(part, s, map0, o)[part_fold != f]
            return values, found
        two = len(np.unique(part_fold)) == 2 and len(rows) >= 200
        if not two:
            use_bias, chosen = False, (0 if order is None else highest)
        else:
            orders = range(highest + 1) if order is None else [highest]
            begins = [None, None]
            best = None
            for o in orders:
                tell("the phase over the field: " + next(name for name, v in ORDERS.items() if v == o))
                if o and best is None or o == 1:
                    begins = [(s[0], tilt, s[2]) for s in begins] if begins[0] is not None else \
                        [(_solve(part, part_time, np.where(part_fold == f, part.weight, 0.0), map0, 0, False,
                                 scale)[0], tilt, None) for f in (0, 1)]
                values, begins = held_out(o, use_bias, begins)
                if best is None or _better(values, best[0], part.weight, part_square):
                    best = (values, o, begins)
            chosen = best[1]
            if use_bias:
                plain, _ = held_out(chosen, False, [(s[0], s[1], None) for s in best[2]])
                use_bias = _better(best[0], plain, part.weight, part_square)

    tell("the cavity's phase over time")
    begin = None
    for o in sorted({min(1, chosen), min(2, chosen), chosen}):       # a higher order from the lower one's map
        if begin is None:
            begin = (None, tilt[:len(_powers(o))], None)
        begin = _solve(part, part_time, part.weight, map0, o, use_bias, scale, begin)
    curve, coefficients, bias = begin

    def angle_of(coefficients, curve, bias):
        F = map0.design(data.x, data.y, chosen) @ coefficients if chosen else np.zeros(len(data.psi))
        a = data.psi - F
        if bias is not None:
            z, _, _ = _heights(data, curve(data.frame) + F, bias)
            a = a + k * bias(z)
        return a, F
    if not time_scale:                        # the stiffness again, with the field and the bias gone
        angle, _ = angle_of(coefficients, curve, bias)
        again = scale_for(angle)
        if again != scale:
            scale = again
            curve, coefficients, bias = _solve(part, part_time, part.weight, map0, chosen, use_bias, scale,
                                               (curve, coefficients, bias))

    result = FieldMap(map0.centre, map0.half, chosen, coefficients)
    angle, F = angle_of(coefficients, curve, bias)
    if chosen:                                # the map about zero, its mean into the curve
        result.mean = float(np.average(F, weights=data.weight))
        angle, F = angle + result.mean, F - result.mean
    r = _wrap(angle - curve(data.frame) - result.mean)
    spread = 1.4826 * float(np.median(np.abs(r)))
    sums = time.sums(angle)
    variance = float(np.average(np.minimum(r ** 2, (3 * spread) ** 2) * data.weight)
                     / max(np.average(np.cos(r)), 0.1))
    curve = time.fit(sums, scale, curve(time.centre) + result.mean, finish=True, variance=variance)
    r = _wrap(angle - curve(data.frame))
    model = PhaseModel(k, curve, result, bias, spread)
    model.windows = _windows(data, angle, curve)
    if placed:
        model.tiles = _tiles(data, r + F, result)
    if bias is not None:
        model.bias_points = _bias_points(data, curve(data.frame) + F, bias)
    return model


# ---------------------------------------------------------------- what the figures show beside the fit

def _means(angle, weight, group, n: int):
    """Circular mean, its error and the count per group."""
    s = np.bincount(group, weight * np.cos(angle), n) + 1j * np.bincount(group, weight * np.sin(angle), n)
    w, w2 = np.bincount(group, weight, n), np.bincount(group, weight ** 2, n)
    counts = np.bincount(group, minlength=n)
    with np.errstate(invalid="ignore", divide="ignore"):
        length = np.clip(np.abs(s) / w, 1e-9, 1)
        error = np.sqrt(-2 * np.log(length)) / np.sqrt(w ** 2 / w2)
    return np.angle(s), error, counts


def _windows(data: _Data, angle, curve: Curve, most: int = 100):
    """The phase in at most ``most`` windows of equal length, the map and the bias taken off: what the curve
    is drawn through."""
    n = int(np.clip(len(angle) / 50, 1, most))
    span = curve.last - curve.first
    group = np.minimum(((data.frame - curve.first) / span * n).astype(int), n - 1)
    mean, error, counts = _means(angle, data.weight, group, n)
    centre = curve.first + (np.arange(n) + 0.5) * span / n
    at = curve(centre)
    ok = counts >= 20
    return {"frame": centre[ok], "phase_rad": (at + _wrap(mean - at))[ok], "error_rad": error[ok]}


def _tiles(data: _Data, angle, result: FieldMap, most: int = 12, min_count: int = 20):
    """The phase over the field in at most ``most`` tiles along x and y, about 100 localizations each where
    there are fewer, the curve and the bias taken off; NaN where under ``min_count`` lie."""
    n = int(np.clip(np.sqrt(len(angle) / 100), 2, most))
    u, v = result.unit(data.x, data.y)
    i, j = (np.minimum(((a + 1) / 2 * n).astype(int), n - 1) for a in (u, v))
    mean, error, counts = _means(angle, data.weight, j * n + i, n * n)
    centres = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(result.centre[0] + centres * result.half[0], result.centre[1] + centres * result.half[1])
    fitted = result(X.ravel(), Y.ravel())
    shown = np.where(counts >= min_count, fitted + _wrap(mean - fitted), np.nan)
    extent = [result.centre[0] - result.half[0], result.centre[0] + result.half[0],
              result.centre[1] - result.half[1], result.centre[1] + result.half[1]]
    return {"phase_rad": shown.reshape(n, n), "error_rad": error.reshape(n, n), "counts": counts.reshape(n, n),
            "fitted_rad": fitted.reshape(n, n), "extent_nm": extent}


def _bias_points(data: _Data, base, bias: EnvelopeBias, n: int = 24):
    """The envelope's z less the phase's in bins of z: medians of the safe localizations, beside the fit."""
    z, off, use = _heights(data, base, bias)
    edges = np.linspace(bias.low, bias.high, n + 1)
    where = np.digitize(z, edges) - 1
    total = off + bias(z)
    middle = np.array([np.median(total[use & (where == i)]) if np.sum(use & (where == i)) >= 20 else np.nan
                       for i in range(n)])
    centres = (edges[1:] + edges[:-1]) / 2
    return {"z_nm": centres, "bias_nm": middle, "fitted_nm": bias(centres)}
