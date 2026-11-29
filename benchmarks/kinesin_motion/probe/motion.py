"""Space-time velocity filtering of a movie: the probe's functions."""
import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, uniform_filter1d

OFFSET, GAIN = 100.0, 0.24   # M5 Fusion BT: ADU offset, photons per ADU


def photons(stack):
    return (np.asarray(stack, np.float32) - OFFSET) * GAIN


def remove_haze(s, sigma=6.0):
    """Subtract what is smooth in space, frame by frame: the haze (and the
    cell's slow shading) -- stuck spots stay, they are sharp."""
    return s - np.stack([gaussian_filter(f, sigma) for f in s])


def remove_static(s, half=10, how="median"):
    """Subtract each pixel's running median (or mean) over +-half frames:
    what stays put for longer than that goes (stuck spots, the cell)."""
    if how == "median":
        bg = median_filter(s, size=(2 * half + 1, 1, 1), mode="nearest")
    else:
        bg = uniform_filter1d(s, 2 * half + 1, axis=0, mode="nearest")
    return s - bg


def velocities(speeds_px, n_dir):
    v = [(0.0, 0.0)]
    for sp in speeds_px:
        for a in np.arange(n_dir) * 2 * np.pi / n_dir:
            v.append((sp * np.cos(a), sp * np.sin(a)))
    return np.array(v)


def bank(s, vel, n=8, psf_sigma=1.3):
    """Matched filter for a spot moving at each velocity (px/frame) over a
    window of n frames centred on t: the frames shifted back along v and
    summed, each blurred by the PSF.  In Fourier space with a running sum,
    so each velocity costs one inverse FFT per frame.  Returns the best
    response per voxel, its velocity index, and each velocity's response
    divided by its robust noise (a z-score)."""
    T, H, W = s.shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.rfftfreq(W)[None, :]
    psf = np.exp(-2 * (np.pi * psf_sigma) ** 2 * (fx ** 2 + fy ** 2)).astype(np.complex64)
    F = np.fft.rfft2(s) * psf
    t = np.arange(T)
    best = np.full(s.shape, -np.inf, np.float32)
    arg = np.zeros(s.shape, np.int16)
    lo, hi = n // 2, n - n // 2   # window t-lo .. t+hi-1
    for i, (vx, vy) in enumerate(vel):
        # frame s moved so the spot at t sits where it is at s: shift by -(s - t) v;
        # phase e^{-2pi i f.(x0)}: G_s = F_s * e^{+2pi i f.v s}; sum_s G_s, then * e^{-2pi i f.v t}
        ph = np.exp(2j * np.pi * (fx * vx + fy * vy)).astype(np.complex64)
        G = F * ph[None] ** t[:, None, None]
        C = np.concatenate([np.zeros_like(G[:1]), np.cumsum(G, axis=0)])
        a = np.clip(t - lo, 0, T); b = np.clip(t + hi, 0, T)
        S = (C[b] - C[a]) * np.conj(ph)[None] ** t[:, None, None]
        R = np.fft.irfft2(S, s=(H, W)).astype(np.float32)
        R /= (b - a)[:, None, None] ** 0.5          # equal noise near the ends
        med = np.median(R); mad = 1.4826 * np.median(np.abs(R - med))
        R = (R - med) / mad
        upd = R > best
        best[upd] = R[upd]; arg[upd] = i
    return best, arg


def peaks(best, arg, thr, r=2):
    """Local maxima of the best response in (t, y, x) above thr."""
    from scipy.ndimage import maximum_filter
    m = (best == maximum_filter(best, size=(3, 2 * r + 1, 2 * r + 1))) & (best > thr)
    t, y, x = np.nonzero(m)
    return t, y, x, best[t, y, x], arg[t, y, x]


def _response(F, t, ph, lo, hi, T, H, W):
    G = F * ph[None] ** t[:, None, None]
    C = np.concatenate([np.zeros_like(G[:1]), np.cumsum(G, axis=0)])
    a = np.clip(t - lo, 0, T); b = np.clip(t + hi, 0, T)
    S = (C[b] - C[a]) * np.conj(ph)[None] ** t[:, None, None]
    return np.fft.irfft2(S, s=(H, W)).astype(np.float32) / (b - a)[:, None, None] ** 0.5


def directed(s, speeds_px, n_dir=16, n=8, psf_sigma=1.3):
    """The odd part of the velocity response: R(v) - R(-v), each pair once.
    A flash in one frame, a stuck spot and the haze give the same response
    to v and -v and cancel; only what moves one way stays.  Returns the
    largest odd response per voxel (a z-score), the velocity it was found
    at (px/frame), and the even part there (R(v)+R(-v), how bright)."""
    T, H, W = s.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(W)[None, :]
    psf = np.exp(-2 * (np.pi * psf_sigma) ** 2 * (fx ** 2 + fy ** 2)).astype(np.complex64)
    F = np.fft.rfft2(s) * psf
    t = np.arange(T); lo, hi = n // 2, n - n // 2
    best = np.full(s.shape, -np.inf, np.float32)
    vbest = np.zeros(s.shape + (2,), np.float32)
    even = np.zeros(s.shape, np.float32)
    for sp in speeds_px:
        for a in np.arange(n_dir // 2) * 2 * np.pi / n_dir:
            vx, vy = sp * np.cos(a), sp * np.sin(a)
            ph = np.exp(2j * np.pi * (fx * vx + fy * vy)).astype(np.complex64)
            Rp = _response(F, t, ph, lo, hi, T, H, W)
            Rm = _response(F, t, np.conj(ph), lo, hi, T, H, W)
            D = Rp - Rm
            mad = 1.4826 * np.median(np.abs(D - np.median(D)))
            D /= mad
            for sign, Dd in ((1, D), (-1, -D)):
                upd = Dd > best
                best[upd] = Dd[upd]; vbest[upd] = (sign * vx, sign * vy)
                even[upd] = ((Rp + Rm) / mad)[upd]
    return best, vbest, even


def _window(C, ph, t, a_off, b_off, T, H, W):
    """Sum of frames t+a_off .. t+b_off-1, each moved to where the spot is
    at t, from the running sum C of the phase-shifted transforms."""
    a = np.clip(t + a_off, 0, T); b = np.clip(t + b_off, 0, T)
    S = (C[b] - C[a]) * np.conj(ph)[None] ** t[:, None, None]
    n = np.maximum(b - a, 1)
    return np.fft.irfft2(S, s=(H, W)).astype(np.float32) / n[:, None, None] ** 0.5


def persistent(s, vel, parts=((-4, -1), (-1, 2), (2, 5)), psf_sigma=1.3):
    """For each velocity, the response of each part of the window (frames
    relative to t), each a z-score; the score is the smallest of them: a
    spot must be there, where the velocity puts it, early, in the middle and
    late.  A flash, a spot that appears or one that goes dark fails one
    part.  Returns the best score per voxel and its velocity index."""
    T, H, W = s.shape
    fy = np.fft.fftfreq(H)[:, None]; fx = np.fft.rfftfreq(W)[None, :]
    psf = np.exp(-2 * (np.pi * psf_sigma) ** 2 * (fx ** 2 + fy ** 2)).astype(np.complex64)
    F = np.fft.rfft2(s) * psf
    t = np.arange(T)
    best = np.full(s.shape, -np.inf, np.float32); arg = np.zeros(s.shape, np.int16)
    for i, (vx, vy) in enumerate(vel):
        ph = np.exp(2j * np.pi * (fx * vx + fy * vy)).astype(np.complex64)
        G = F * ph[None] ** t[:, None, None]
        C = np.concatenate([np.zeros_like(G[:1]), np.cumsum(G, axis=0)])
        score = None
        for a_off, b_off in parts:
            R = _window(C, ph, t, a_off, b_off, T, H, W)
            R = (R - np.median(R)) / (1.4826 * np.median(np.abs(R - np.median(R))))
            score = R if score is None else np.minimum(score, R)
        upd = score > best
        best[upd] = score[upd]; arg[upd] = i
    return best, arg
