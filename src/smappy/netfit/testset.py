"""A fixed test set per context, drawn once and kept: every training and every variant is scored on
the same samples (decided 2026-11-12).

    python -m smappy.netfit testset OUT.npz --calibration CAL.h5 [--settings S.json] [--samples 2048]

Samples are drawn as training draws them (`simulate.draw_batch`: 3 frames, molecules blinking over
them, the camera) from the settings' simulation and camera, but on frames of ``frame_px`` 64 whatever
a variant trains on -- the networks are convolutional -- with each molecule's CRLB (`metrics.crlbs_torch`)
kept beside its truth.  A training scores its first ``test_samples`` (512) every epoch, for Follow and
the early stop; `evaluate` scores a converged model on all of them: at 2048 samples of 64 x 64 and 50
molecules a 40 x 40 pixels, about 260 000 molecules, the KS distance's counting noise is about 0.002.
"""
from __future__ import annotations

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from . import metrics
from .render import SplineRenderer
from .simulate import Batch, draw_batch

FRAME_PX = 64
SAMPLES = 2048


def draw(path, calibration, sim, cam, samples: int = SAMPLES, seed: int = 12345, device: str = "cpu"):
    from .train import _calibration, _sha256
    sim = replace(sim, frame_px=FRAME_PX)
    _, drawn = _calibration(calibration, bool(cam.em_gain))
    renderer = SplineRenderer(drawn, device)
    g = torch.Generator(device).manual_seed(seed)
    torch.manual_seed(seed)          # the EM register's gamma draws take no generator: the global state
    parts = [draw_batch(renderer, sim, cam, min(256, samples - a), g) for a in range(0, samples, 256)]
    k = max(p.xyz.shape[1] for p in parts)

    def pad(t, fill=0):
        out = torch.full((t.shape[0], k, *t.shape[2:]), fill, dtype=t.dtype, device=t.device)
        out[:, :t.shape[1]] = t
        return out
    frames = torch.cat([p.frames for p in parts]).cpu().numpy().astype(np.float32)
    xyz = torch.cat([pad(p.xyz) for p in parts]).cpu().numpy()
    photons = torch.cat([pad(p.photons) for p in parts]).cpu().numpy()
    mask = torch.cat([pad(p.mask, False) for p in parts]).cpu().numpy()
    background = torch.cat([p.background for p in parts]).cpu().numpy()
    photons_window = torch.cat([pad(p.photons_window) for p in parts]).cpu().numpy()
    background_window = torch.cat([p.background_window for p in parts]).cpu().numpy()
    frame = np.nonzero(mask)[0]
    crlb = metrics.crlbs_torch(renderer, photons[mask], background[frame], xyz[mask][:, 2], cam.pixel_nm, bool(cam.em_gain))
    # the window's bound: a molecule on in several frames, as a model reading them all could localize it
    crlb_pooled = metrics.crlbs_pooled(renderer, photons_window[mask], background_window[frame], xyz[mask][:, 2],
                                       cam.pixel_nm, bool(cam.em_gain))
    meta = {"simulation": asdict(sim), "camera": asdict(cam), "calibration": str(calibration),
            "calibration_sha256": _sha256(calibration), "seed": seed, "samples": samples,
            "molecules": int(mask.sum())}
    extra = {}
    if parts[0].motion is not None:      # moving molecules: each target's track over the window (`motion`)
        extra = {f"track_{key}": torch.cat([pad(p.motion[key], -1 if key == "track" else 0) for p in parts]).cpu().numpy()
                 for key in ("xy", "alive", "state", "track")}
    np.savez(path, frames=frames, xyz=xyz, photons=photons, mask=mask, background=background, crlb=crlb,
             photons_window=photons_window, background_window=background_window, crlb_pooled=crlb_pooled,
             meta=json.dumps(meta), **extra)
    return meta


def load(path, device="cpu", samples: int | None = None, window: int | None = None, shuffled: bool = False):
    """(Batch, truth for `metrics.evaluate`, meta) of the first ``samples`` samples; for a model
    reading ``window`` frames, fewer than the set holds, the middle ones (the targets are the
    middle frame's).  ``shuffled``: every frame but the middle one taken from the next sample, so the
    neighbours hold other molecules -- the same middle frames and molecules with no temporal
    information, what a model reading several frames does without it."""
    d = np.load(path)
    n = samples or len(d["frames"])
    t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a[:n]), dtype=dt, device=device)
    mask = np.asarray(d["mask"][:n])
    frames = t(d["frames"])
    if shuffled:
        mid = frames.shape[1] // 2
        other = torch.roll(frames, 1, 0)
        frames = torch.cat([other[:, :mid], frames[:, mid:mid + 1], other[:, mid + 1:]], 1)
    if window is not None and window < frames.shape[1]:
        mid = frames.shape[1] // 2
        frames = frames[:, mid - window // 2:mid + window // 2 + 1]
    batch = Batch(frames, t(d["xyz"]), t(d["photons"]), t(d["mask"], torch.bool), t(d["background"]))
    if "track_xy" in d:
        xy, alive, state = t(d["track_xy"]), t(d["track_alive"], torch.bool), t(d["track_state"], torch.long)
        if window is not None and window < xy.shape[2]:
            mid = xy.shape[2] // 2
            cut = slice(mid - window // 2, mid + window // 2 + 1)
            xy, alive, state = xy[:, :, cut], alive[:, :, cut], state[:, :, cut]
        batch.motion = {"xy": xy, "alive": alive, "state": state, "track": t(d["track_track"], torch.long)}
    frame = np.nonzero(mask)[0]
    m = int(mask.sum())
    truth = {"frame": frame, "xyz": np.asarray(d["xyz"][:n])[mask].astype(np.float64),
             "photons": np.asarray(d["photons"][:n])[mask], "crlb": np.asarray(d["crlb"])[:m]}
    if "crlb_pooled" in d:
        truth["crlb_pooled"] = np.asarray(d["crlb_pooled"])[:m]
        truth["frames_on"] = (np.asarray(d["photons_window"][:n])[mask] > 0).sum(1)
    return batch, truth, json.loads(str(d["meta"]))


def evaluate(model_path, path, device=None, threshold=None, extraction=None, shuffled: bool = False) -> dict:
    """A model scored on the whole test set (`metrics.evaluate`), as a training scores it per epoch;
    ``shuffled``: with the neighbouring frames of other samples (`load`)."""
    from . import extract
    from .predict import Predictor
    p = Predictor(model_path, device, threshold=threshold, extraction=extraction)
    batch, truth, meta = load(path, p.device, window=2 * p.window + 1, shuffled=shuffled)
    pixel_nm = tuple(meta["camera"]["pixel_nm"])
    outs = []
    with torch.no_grad():
        for a in range(0, len(batch.frames), 128):
            x = (batch.frames[a:a + 128] - p.scaling.input_offset) / p.scaling.input_scale
            outs.append(p.model(x))
    e = extract.extract(torch.cat(outs), p.scaling, p.threshold, p.extraction, p.scale,
                        layout=getattr(p.model, "layout", None))
    to = lambda v: v.detach().cpu().numpy().astype(np.float64)
    found = {"frame": to(e["frame"]).astype(np.int64), "xyz": np.c_[to(e["x"]), to(e["y"]), to(e["z_nm"])],
             "err": np.c_[to(e["x_err"]) * pixel_nm[0], to(e["y_err"]) * pixel_nm[1], to(e["z_err_nm"])]}
    out = metrics.evaluate(truth, found, pixel_nm)
    out.update(model=str(model_path), test_set=str(path), molecules=len(truth["frame"]), threshold=p.threshold,
               extraction=p.extraction, shuffled=shuffled)
    return out


def default_path(context: str) -> Path:
    import os
    data = Path(os.environ.get("DECODE_SMLM_DATA", Path.home() / ".cache" / "decode_smlm"))
    return data / "netfit" / "testsets" / f"{context}.npz"
