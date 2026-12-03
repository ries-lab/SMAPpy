"""What a training is: the simulation, the camera, and the parts, each by name.

A model file records all of it, so that a benchmark report says exactly what was trained
(`docs/decode/benchmark.md`, "A run"); the benchmark's run files name the same parts.  The defaults
began as version 1: DECODE's method as published, on the frames DECODE trains on (40 x 40, 3 frames),
with the example package's ranges -- what the port's `decode_B` was trained with.  Since then they
are step 4's base (`docs/decode.md` §10): DECODE's network details, the mixture's peak, and EMA,
offsets reaching 2 cells and a reported sigma (`docs/decode/poc-plan.md`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class SimulationSettings:
    """How training frames are drawn: a window of frames, emitters that blink over it, a background
    per frame.  Fresh for every batch (decided 2026-11-12): no pool of frames to overfit."""
    frame_px: int = 40                        # square frames, DECODE's size
    window: int = 3                           # frames a sample holds; the middle one is localized
    margin_px: float = 0.0                    # emitters drawn this far beyond the frame (DECODE: 0)
    # molecules on in a frame, per 40 x 40 pixels: a density, so that frames of another size hold as
    # many per area (DECODE's emitter_av is per frame, of its 40 x 40; the example package's 50)
    density_per_40px: float = 50.0
    lifetime_frames: float = 1.0              # mean on-time, exponential (DECODE's lifetime_avg)
    # above lifetime_frames: each sample's mean on-time drawn log-uniform between the two, a network for
    # every dye whose mean is in that range (a dye has one mean; a field of view one dye)
    lifetime_max_frames: float = 0.0
    # windows cut from one simulated movie, shifted by a frame each: a frame is drawn once and read by up
    # to `window` samples, so simulation, half of a 7-frame epoch, costs about 1/window of that; 1 draws
    # every sample on its own
    movie_windows: int = 1
    photons_mean: float = 7000.0              # flux while on, a full frame's photons
    photons_sd: float = 3000.0
    photons_min: float = 0.0                  # the flux drawn no lower (DECODE's intensity_th, unset there)
    # set: the flux drawn uniform between the two instead (DECODE-Plex's way, and the C = 2 sets')
    photons_range: tuple | None = None
    background: tuple = (20.0, 200.0)         # photons a pixel, uniform per frame
    # below 0: each frame's background drawn on its own (DECODE's way); from 0: one level a movie, each
    # frame that level times 1 + this times a normal -- a real movie's background drifts slowly, and a
    # network trained on jumps reads a jump as a molecule (plex-plan §15, the C = 1 pilot)
    background_jitter: float = -1.0
    # uneven backgrounds (plex-plan §16, 2026-11-22): this share of the movies gets a smooth field over the
    # frame, the level times 1 + c (2 f - 1), f in [0, 1] smooth over a few to 20 pixels, the contrast c
    # uniform up to ``background_contrast`` -- the mean kept, a pixel's background up to (1 + c) / (1 - c)
    # times another's (Fig. 2c's halves: 10).  The field is fixed over the movie, as a cell's is; the
    # target is the map.  0: flat, as before
    background_uneven: float = 0.0
    background_contrast: float = 0.8
    z_nm: tuple = (-800.0, 800.0)
    target_photons_min: float = 0.0           # a target is a molecule with at least this many photons in the frame
    # "box": each spot in the spline's square less 3 pixels, as SMAPpy's simulation draws it (version 1);
    # "whole": over the spline's whole grid, as DECODE-Plex and the C = 2 sets draw it (`render`)
    spots: str = "box"
    # a field-dependent calibration (`smappy.field_splines`): "on" draws each spot with the PSF where it is
    # on the chip and gives the network u, v maps (`field.FieldRecord`, `docs/decode/fd-plan.md`), "auto"
    # does so when the calibration has node splines, "off" draws the field's centre everywhere (version 1)
    field: str = "off"
    # moving molecules beside the blinkers (`motion`, docs/decode/tracks-plan.md): a dict of what differs from
    # `motion.DEFAULTS`, {} for all of them; None: none (version 1)
    motion: dict | None = None
    # close pairs on purpose (docs/decode/tracks-plan.md, step 6): a share ``share`` of the blinkers gets a
    # partner 0 - ``max_nm`` away, lit in the same frames (no blinking to tell them apart), its own flux and z;
    # None: none (version 1)
    pairs: dict | None = None


@dataclass
class ChannelSettings:
    """A split camera's two halves read as one molecule (`docs/decode/plex-plan.md` §16), from a dual
    calibration (`channels.TwoChannels`).  ``kind`` "" is one channel (C = 1); "4pi" a 4Pi microscope's
    phase channels, from a 4Pi model with its layout and maps (`netfit.fourpi`, docs/4pi.md §30)."""
    kind: str = ""                            # "", "biplane", "colour" or "4pi"
    # colour: the share of a molecule's light in channel 1, uniform between the two (one network for
    # any pair of dyes); biplane's shares are in its splines
    share: tuple = (0.0, 1.0)
    # colour, the dyes known -- their shares in channel 1 from a prefit or typed: each molecule one of
    # them, its share drawn normal around it with ``share_sd`` and kept inside ``share`` (None: uniform
    # over ``share``).  A dim molecule's share is then pulled towards its dye, not towards 1/2.
    dyes: list | None = None
    share_sd: float = 0.03
    # each channel's background range, photons a pixel, uniform per frame; None: the simulation's for both
    background: list | None = None
    # colour: what a molecule's two photon outputs are -- "counts", one per channel (DECODE-Plex's), or
    # "share", its total and the share in channel 1 (`network.Layout.share`)
    photon_out: str = "counts"
    # which of the calibration's halves is channel 0, the grid (`channels.TwoChannels.main`): 1 swaps
    # them.  Everything the network reads and puts out is in the grid's order -- a colour share is the
    # share in the grid's channel 1 -- and is put back in the calibration's where it is reported.
    main: int = 0
    # biplane: each plane's photons a count of its own (a molecule's count times 2 (1 - s) and 2 s, s
    # uniform over ``share``), as DECODE-Plex draws them -- a test of what linking the planes is worth
    unlinked: bool = False
    # 4Pi: the cavity's phase in each movie, uniform on the circle at its start, then a steady drift of up
    # to +-``cavity_rate_rad`` a frame (uniform per movie) and a random walk of ``cavity_walk_rad`` a frame
    # (`fourpi.cavity_drift`'s two parts); the prefit measures both on the data
    cavity_rate_rad: float = 0.002
    cavity_walk_rad: float = 0.005
    # 4Pi: the number of phase channels, the model's (set by the training from the calibration)
    count: int = 4

    @property
    def n(self) -> int:
        if self.kind == "4pi":
            return self.count
        return 2 if self.kind else 1

    @property
    def photons(self) -> int:
        """The photon counts a molecule has: one (C = 1, biplane), or one per channel (colour)."""
        return 2 if self.kind == "colour" or (self.kind == "biplane" and self.unlinked) else 1


@dataclass
class CameraModel:
    """The camera the frames are drawn for, in the photons the fitter converts its data to
    (`CameraMetadata.adu_to_photons`), so the network sees what it will be given: only the EM register and
    the read noise reach the frames (`simulate.camera`); the conversion and offset are recorded with the model."""
    conversion: float = 5.0                   # e- per ADU
    offset: float = 398.6                     # ADU
    em_gain: float = 100.0                    # 0: no EM register
    read_noise_e: float = 58.8
    qe: float = 1.0
    pixel_nm: tuple = (117.0, 127.0)          # x (columns), y (rows): for the metrics and the output

    @property
    def adu_to_photons(self) -> float:
        return self.conversion / self.em_gain if self.em_gain else self.conversion


@dataclass
class Part:
    """One part of the method, by name, with its settings."""
    name: str
    settings: dict = field(default_factory=dict)


@dataclass
class Parts:
    """The swappable parts (`docs/decode/benchmark.md`): version 1's are DECODE's."""
    # DECODE's network details (v1f): Kaiming init is most of their gain in Jaccard, +0.008 at 6 M
    # samples; the other four reach it 1 - 2 M samples sooner (2026-11-13, docs/decode/poc-plan.md).
    # Spelt out, not `TwoStageUNet`'s defaults, which stay version 1's so that a model saved before
    # is built as it was trained.
    backbone: Part = field(default_factory=lambda: Part("unet2", {
        "features": 48, "depth_frame": 2, "depth_union": 2, "upsample_kernel": 1, "pool_act": False,
        "out_conv": True, "init": "kaiming", "p_clamp": 8.0,
        # step 4's base (2026-11-15): offsets reaching 2 cells and a head that reports the sigmas, with the
        # loss's ``reported`` and the schedule's ``ema`` below.  Pixelation a third of v1f's (pixel_mod
        # 0.019 - 0.043 against 0.093 - 0.096 at 3 frames), the same detection, RMSE on the molecules both
        # found 43.3 / 52.0 nm against 43.5 / 52.7, and a claimed sigma whose likelihood beats the
        # mixture's recalibrated one (docs/decode/poc-plan.md).
        "offset_range": 2.0, "sigma_rep": True}))
    time_model: Part = field(default_factory=lambda: Part("frame_stack"))
    output: Part = field(default_factory=lambda: Part("offsets"))
    # mixture_peak, not DECODE's lookahead (2026-11-14): on all 54 models scored on test set B the same
    # Jaccard, error / CRLB 0.020 lower laterally and 0.046 axially, the pixelation (pixel_mod) 0.051
    # lower and half as different between seeds.
    extraction: Part = field(default_factory=lambda: Part("mixture_peak"))
    # ``reported`` (step 4's base): from epoch 5 the reported positions' likelihood under the mixture's
    # sigma (weight 0.1, `sigmix`) and under the reporting head's (weight 1; `loss.reported_term`).
    loss: Part = field(default_factory=lambda: Part("mixture", {
        "terms": ["count", "mixture", "background"],
        "reported": [{"head": "mixture", "weight": 0.1, "from_epoch": 5},
                     {"head": "rep", "weight": 1.0, "from_epoch": 5}]}))
    # The port's decode_B's: AdamW, the rate times 0.9 every 10 epochs, no gradient clipping, an
    # epoch of 32 768 samples (its pseudo_ds_size).  The epoch's size sets how fast the rate falls
    # per sample: at 10 000 netfit pixelated half as much again as the port and found fewer
    # molecules; at 32 768 it matched it (2026-11-13, docs/decode/poc-plan.md).
    schedule: Part = field(default_factory=lambda: Part("adamw_step", {
        "lr": 6e-4, "weight_decay": 0.1, "step_epochs": 10, "gamma": 0.9, "clip_norm": None,
        "batch": 64, "samples_per_epoch": 32768, "epochs": 1000, "test_samples": 512, "threshold": 0.5,
        # 6 M samples (2026-11-14): from 6 to 10 M the error / CRLB fell 0.003 - 0.017 and the Jaccard
        # not at all, where the early stop ran to 13 - 15 M; the port's 32 M was no better than 6 M.
        # bf16, compiled, channels-last on CUDA ("auto"): the same models within the seeds' noise, 11.4 ->
        # 7.4 s an epoch on an H100.  Batch 64: 256 lost Jaccard and precision for 15 % (docs/decode/poc-plan.md).
        "max_samples": 6e6, "precision": "auto", "compile": "auto", "channels_last": "auto",
        # the weights' exponential average, decay 0.999 a step, is what is scored and saved (step 4's base)
        "ema": 0.999}))


@dataclass
class TrainingSettings:
    simulation: SimulationSettings = field(default_factory=SimulationSettings)
    camera: CameraModel = field(default_factory=CameraModel)
    parts: Parts = field(default_factory=Parts)
    channels: ChannelSettings = field(default_factory=ChannelSettings)
    calibration: str | None = None
    test_set: str | None = None               # a fixed test set (`testset.py`); none: drawn from the seed
    seed: int = 0

    def to_dict(self) -> dict:
        return asdict(self)
