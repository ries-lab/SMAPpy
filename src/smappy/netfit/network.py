"""The network: backbones and the heads that turn features into per-pixel outputs.

**Version 1, ``unet2``** -- DECODE's architecture as published (Speiser et al. 2021, Fig. 1): each
frame of the window through one U-Net (the same weights for every frame), their features
concatenated (the ``frame_stack`` time model) and through a second U-Net, then the heads.  A U-Net
here: two 3 x 3 convolutions a level, ``features * 2^level`` channels, a stride-2 convolution down,
nearest-neighbour upsampling and a 3 x 3 convolution up, the skip concatenated.

**The outputs**, per pixel (``output`` part ``offsets``), ten channels in scaled units (`Scaling`):

====  ==========================================================  ===========
 0    p, that a molecule is near this pixel                        sigmoid
 1    photons / phot_max                                           sigmoid
 2-3  x and y offset from the pixel's centre, pixels               tanh (+-1)
 4    z / z_max                                                    tanh
 5-8  the uncertainties of 1-4, in the same units                  sigmoid * 3 + 0.001
 9    background / bg_max                                          sigmoid
====  ==========================================================  ===========

With ``sigma_rep`` (step 4, an honest sigma) three more: 10 - 12, the *reported* uncertainties of
x, y, z (same units, sigmoid * 3 + 0.001), from a head of their own on the features with their
gradient stopped -- the loss term that trains them (`loss.reported_term`) cannot move anything else.

**More than one channel** (C = 2, `docs/decode/plex-plan.md` §16): a slot holds ``P`` photon counts
-- one for biplane, a molecule's total, each plane's share held in its spline; one per channel for
colour -- so a slot is p, the P photons, x, y, z and their ``P + 3`` uncertainties, ``2 P + 7``
channels, and the background is one map per channel.  `Layout` says where each is; one channel and
one count is the table above, so a C = 1 model's output is read as it was saved.

**The phase** (``phase``, a 4Pi network, docs/4pi.md §30): three more channels at the end of each slot --
the mean direction of the slot's interference phase as a point on the circle, ``cos`` and ``sin`` (a
unit vector: the head's two outputs normalised), and the phase's sigma, ``kappa^-1/2`` of the von Mises
distribution the loss reads (`loss.terms`), from a log-concentration clamped to [-4, 14].  A phase as one
number through tanh, as DECODE_Internal's 4Pi branch had it, has an edge at +-pi where two nearly equal
phases are the output's opposite ends; the point on the circle has none.

**Slots** (``slots`` K > 1; step 4, close molecules): each cell holds K molecules, not one -- channels
``9 k`` to ``9 k + 8`` are slot k's p, photons, offsets, z and their four uncertainties, channel ``9 K``
the background (one slot is the table above).  Trained by the matched loss (`loss.matched_terms`),
which gives each true molecule one slot of its own, so that a cell can say "two" where DECODE's map
cannot (two molecules 0 - 100 nm apart share a pixel 40 % of the time, 2026-11-15).  Not with
``sigma_rep``: the matched loss trains each slot's sigma on its own molecule's error already.

**A finer output grid** (``out_scale`` 2, 2026-11-14): the union U-Net's features upsampled once more
and through one more block, so the maps have ``out_scale`` cells a pixel along each axis and every
molecule is placed from a cell whose centre is at most a quarter pixel away -- the pixelation (the
positions pulled toward the centres of the cells they are placed from, min/max of their histogram
0.73 - 0.83 in every variant of DECODE's details, 2026-11-14) is the grid's.  The offsets are then
+-1 cell, handed on in pixels; `centres` is where each cell's centre is, in pixels.

**Time models** (the ``time_model`` part; step 4, 2026-11-15) join the frames' features before the union
U-Net.  ``frame_stack`` (DECODE's) concatenates them, so the union's first convolution weighs each
frame by a fixed weight whatever it holds.  ``attention`` (as LUNAR's, Fu et al. 2026, along time per
pixel): the frames' features at a pixel are tokens, with a learned embedding of each frame's place in
the window, through a transformer layer (`TimeAttention`); the middle frame's token goes on -- so a
neighbouring frame counts as much as it shows the same molecule, which a fixed weight cannot say.
``convgru``: a convolutional GRU (`TimeGRU`) run forward to the middle frame and backward to it, the
two states going on -- the recurrent form, which suits live fitting.  "Time is not a shift"
(`docs/decode.md` §3.3): molecules do not move, so convolutions stay in space and time gets its own.

**Tracks** (``track``, `docs/decode/tracks-plan.md` steps 4 - 5): channels after all the others, so
that every reader of the outputs above is unchanged -- with ``offsets``, where this pixel's molecule was in
the frame before and will be in the frame after, relative to where it is (dx, dy to t - 1, then to t + 1,
pixels, ``tanh * reach_px``) and their four sigmas (pixels, sigmoid * 3 + 0.001); with ``presence``, the
chances it was alive in the frame before and in the frame after (sigmoid); with ``state`` S > 0, S logits
of its motion state (`motion`: still, walking, diffusing); with ``lag2``, offsets to t - 2 and t + 2 and their
sigmas, as the first; with ``anchor``, the offset to the track's mean position over the window and its two
sigmas -- defined where the molecule is dark or merged with another, so it holds a track together (step 5).
With K slots each output is there K times, slot-major within its block (slot k's offsets at ``trk + 4 k``),
so that two molecules a cell holds can move apart (step 6).  The loss reads them as more
factors of the same mixture component (`loss.terms`).

x is along the columns, y along the rows, as everywhere in SMAPpy.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

SIGMA_SCALE, SIGMA_FLOOR = 3.0, 1e-3
P0 = 0.03                     # p a pixel starts at: about 50 molecules on 40 x 40 pixels


@dataclass
class Scaling:
    """Network units: the input centred and scaled, the outputs as fractions of their range."""
    input_offset: float        # photons: the background's mean
    input_scale: float         # photons: a fiftieth of the mean flux
    phot_max: float            # mean flux + 8 sd
    z_max: float               # 1.2 * the largest |z|
    bg_max: float              # 1.2 * the largest background

    @classmethod
    def for_simulation(cls, sim, channels=None) -> Scaling:
        """From the simulation's ranges; with two channels (`settings.ChannelSettings`) their backgrounds'
        mean and largest, and with a uniform flux (``photons_range``) its mean and 1.2 times its top."""
        ranges = (channels.background if channels is not None and channels.background else None) or [sim.background]
        offset = sum(sum(r) / 2 for r in ranges) / len(ranges)
        if sim.photons_range is not None:
            mean, top = sum(sim.photons_range) / 2, 1.2 * max(sim.photons_range)
        else:
            mean, top = sim.photons_mean, sim.photons_mean + 8 * sim.photons_sd
        return cls(input_offset=float(offset), input_scale=float(mean / 50), phot_max=float(top),
                   z_max=float(1.2 * max(abs(v) for v in sim.z_nm)),
                   bg_max=float(1.2 * max(max(r) for r in ranges)))


_ACTIVATIONS = {"relu": nn.ReLU, "elu": nn.ELU}


def _block(c_in, c_out, act):
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), act(), nn.Conv2d(c_out, c_out, 3, padding=1), act())


class ResBlock(nn.Module):
    """``block`` "residual" (step 4's screen B): the same two 3 x 3 convolutions, their sum with the
    input (through a 1 x 1 convolution where the channels change) before the last activation."""

    def __init__(self, c_in, c_out, act):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), act(), nn.Conv2d(c_out, c_out, 3, padding=1))
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.act = act()

    def forward(self, x):
        return self.act(self.body(x) + self.skip(x))


class LayerNorm2d(nn.Module):
    """LayerNorm over the channels of each pixel, as ConvNeXt's."""

    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class ConvNeXtBlock(nn.Module):
    """``block`` "convnext" (step 4's screen B; Liu et al. 2022, doi:10.48550/arXiv.2201.03545): a 1 x 1
    convolution where the channels change, then a 7 x 7 depthwise convolution, LayerNorm, a 1 x 1
    expansion to four times the channels, GELU and back, added to its input.  The activation the
    network asks for is not used: the block's own is GELU."""

    def __init__(self, c_in, c_out, act=None, expand: int = 4, kernel: int = 7):
        super().__init__()
        self.proj = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.dw = nn.Conv2d(c_out, c_out, kernel, padding=kernel // 2, groups=c_out)
        self.norm = LayerNorm2d(c_out)
        self.mlp = nn.Sequential(nn.Conv2d(c_out, expand * c_out, 1), nn.GELU(), nn.Conv2d(expand * c_out, c_out, 1))

    def forward(self, x):
        x = self.proj(x)
        return x + self.mlp(self.norm(self.dw(x)))


def _dilated_block(c_in, c_out, act):
    """``block`` "dilated": the plain block with its second convolution dilated 2 -- a receptive field
    of 7 x 7 a block at the same weights (step 4's screen B, large kernels or dilations)."""
    return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1), act(), nn.Conv2d(c_out, c_out, 3, padding=2, dilation=2), act())


BLOCKS = {"plain": _block, "residual": ResBlock, "convnext": ConvNeXtBlock, "dilated": _dilated_block}


class Blur(nn.Module):
    """A fixed binomial low-pass, [1 2 1] x [1 2 1] / 16 per channel, before a stride-2 convolution
    (``blur``, BlurPool -- Zhang 2019, doi:10.48550/arXiv.1904.11486): what is downsampled has no
    frequencies above the coarser grid's, so the features move with the molecule rather than jump
    with the pixel grid -- aimed at pixelation (step 4's screen A)."""

    def __init__(self, channels):
        super().__init__()
        k = torch.tensor([1.0, 2.0, 1.0])
        self.register_buffer("kernel", (k[:, None] * k[None, :] / 16).expand(channels, 1, 3, 3).clone(), persistent=False)
        self.channels = channels

    def forward(self, x):
        x = nn.functional.pad(x, (1, 1, 1, 1), mode="reflect")
        return nn.functional.conv2d(x, self.kernel.to(x.dtype), groups=self.channels)


class UNet(nn.Module):
    """``upsample_kernel`` 3 (an activation after it) or 1 (DECODE's: linear); ``pool_act`` an activation
    after the stride-2 convolution (DECODE has none); ``out_conv`` a linear 1 x 1 convolution at the end,
    as DECODE's U-Nets end, so the features handed on are not cut at zero."""

    def __init__(self, c_in: int, features: int, depth: int, act, upsample_kernel: int = 3,
                 pool_act: bool = True, out_conv: bool = False, blur: bool = False, block: str = "plain"):
        super().__init__()
        f = [features * 2 ** level for level in range(depth + 1)]
        make = BLOCKS[block]
        self.first = make(c_in, f[0], act)
        self.down = nn.ModuleList(nn.Sequential(*([Blur(f[i])] if blur else []), nn.Conv2d(f[i], f[i], 2, stride=2),
                                                *([act()] if pool_act else []))
                                  for i in range(depth))
        self.enc = nn.ModuleList(make(f[i], f[i + 1], act) for i in range(depth))
        if upsample_kernel == 3:
            up = lambda i: nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"),
                                         nn.Conv2d(f[i + 1], f[i], 3, padding=1), act())
        else:
            up = lambda i: nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(f[i + 1], f[i], 1))
        self.up = nn.ModuleList(up(i) for i in reversed(range(depth)))
        self.dec = nn.ModuleList(make(2 * f[i], f[i], act) for i in reversed(range(depth)))
        self.out = nn.Conv2d(f[0], f[0], 1) if out_conv else nn.Identity()
        self.depth = depth

    def forward(self, x):
        skips = [self.first(x)]
        for down, enc in zip(self.down, self.enc):
            skips.append(enc(down(skips[-1])))
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            x = dec(torch.cat([up(x), skips.pop()], 1))
        return self.out(x)


def centres(n: int, scale: int = 1, device=None, dtype=torch.float32):
    """The centres of ``n`` output cells along an axis, in pixels (a pixel's centre at its index):
    ``(i + 0.5) / scale - 0.5`` -- the pixels' own at ``scale`` 1."""
    return (torch.arange(n, device=device, dtype=dtype) + 0.5) / scale - 0.5


def grid(h: int, w: int, scale: int = 1, device=None, dtype=torch.float32):
    """(rows, columns) of the cell centres of an (h, w) output, in pixels."""
    return torch.meshgrid(centres(h, scale, device, dtype), centres(w, scale, device, dtype), indexing="ij")


class Head(nn.Module):
    def __init__(self, features, c_out, act):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(features, features, 3, padding=1), act(), nn.Conv2d(features, c_out, 1))

    def forward(self, x):
        return self.net(x)


class TimeAttention(nn.Module):
    """``attention``: per pixel, the window's ``t`` feature vectors as tokens (plus a learned embedding of
    each one's place), one pre-norm transformer layer -- multi-head self-attention, then an MLP of
    twice the width, each added to its input -- and the middle frame's token out.  ``drop`` (training
    only, LUNAR's temporal dropout): each frame but the middle one hidden from the attention with this
    probability, so that the network does not lean on a neighbour being there."""

    CHUNK = 32768                   # sequences (pixels) per attention call; see forward

    def __init__(self, features: int, window: int, heads: int = 4, drop: float = 0.0):
        super().__init__()
        self.place = nn.Parameter(torch.zeros(window, features))
        self.norm1, self.norm2 = nn.LayerNorm(features), nn.LayerNorm(features)
        self.attn = nn.MultiheadAttention(features, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(features, 2 * features), nn.GELU(), nn.Linear(2 * features, features))
        self.drop = float(drop)
        self.out_channels = features

    def forward(self, f):
        """``f`` (b, t, F, h, w) -> (b, F, h, w)."""
        b, t, c, h, w = f.shape
        x = f.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c) + self.place
        hide = None
        if self.training and self.drop > 0:
            hide = torch.rand(b, 1, 1, t, device=f.device) < self.drop
            hide[..., t // 2] = False
            hide = hide.expand(b, h, w, t).reshape(b * h * w, t)
        y = self.norm1(x)
        # in pieces: a batch of 64 at 40 px is 102,400 sequences, past the 65,535 a CUDA grid takes in
        # the kernel torch picks on an H100 ("invalid configuration argument"; a 4090 took it whole)
        n = self.CHUNK
        x = x + torch.cat([self.attn(y[a:a + n], y[a:a + n], y[a:a + n], need_weights=False,
                                     key_padding_mask=None if hide is None else hide[a:a + n])[0]
                           for a in range(0, len(y), n)])
        x = x + self.mlp(self.norm2(x))
        return x[:, t // 2].reshape(b, h, w, c).permute(0, 3, 1, 2)


class ConvGRUCell(nn.Module):
    """A GRU whose gates are 3 x 3 convolutions (Ballas et al. 2016, doi:10.48550/arXiv.1511.06432)."""

    def __init__(self, features: int):
        super().__init__()
        self.gates = nn.Conv2d(2 * features, 2 * features, 3, padding=1)
        self.cand = nn.Conv2d(2 * features, features, 3, padding=1)

    def forward(self, x, h):
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, 1)
        return (1 - z) * h + z * torch.tanh(self.cand(torch.cat([x, r * h], 1)))


class TimeGRU(nn.Module):
    """``convgru``: one cell run from the first frame to the middle one and another from the last frame
    back to it; the two states, (b, 2 F, h, w), go on.  The middle frame is the last either reads, so
    both end on it.

    ``skip``: the middle frame's own features go on beside the states, (b, 3 F, h, w).  Without it, two
    runs of four (G7_s1, G7L_s0, 2026-11-16) sat at Jaccard 0 for 60-130 epochs before they learned,
    and never caught up: everything the union U-Net saw had passed through gates that start near
    their middle.  With it, the network has the frame stack's direct path from the first step.  Off by
    default so a model saved without it is built as it was trained.

    ``norm``: each frame's features normalised (a group norm, learnt scale and offset) before the cells
    read them -- the other way out of the stall, without the skip, whose models pixelated 2.5 times as
    much (0.043 against 0.016, 3 seeds and 2; 2026-11-16).  Under the Kaiming initialisation the frame
    features' spread depends on the seed (1.7 to 2.7 at seeds 0-3), and the seed that stalled, 1, had
    the largest: 15 % of its gates' inputs beyond 4, 23 % of its candidate's tanh saturated, where the
    seeds that learnt had 3-4 % and 13 %.  Normalised, every seed's gates start alike."""

    def __init__(self, features: int, window: int, skip: bool = False, norm: bool = False):
        super().__init__()
        self.fwd, self.bwd = ConvGRUCell(features), ConvGRUCell(features)
        self.skip = skip
        self.norm = nn.GroupNorm(min(8, features), features) if norm else None
        self.out_channels = (3 if skip else 2) * features

    def forward(self, f):
        b, t, c, h, w = f.shape
        mid = t // 2
        if self.norm is not None:
            f = self.norm(f.reshape(b * t, c, h, w)).reshape(b, t, c, h, w)
        hf = f.new_zeros(b, c, h, w)
        for i in range(mid + 1):
            hf = self.fwd(f[:, i], hf)
        hb = f.new_zeros(b, c, h, w)
        for i in range(t - 1, mid - 1, -1):
            hb = self.bwd(f[:, i], hb)
        return torch.cat([f[:, mid], hf, hb] if self.skip else [hf, hb], 1)


class TwoStageUNet(nn.Module):
    """``unet2``: a U-Net per frame, shared, then one over their concatenated features, then heads.

    With ``channels`` C > 1 (`docs/decode/plex-plan.md` §16, DECODE-Plex's arrangement): a per-frame
    U-Net for each channel, weights of its own, each reading its frame and the ``aux`` offset maps; the
    time model per channel; the channels' joined features and the offset maps into the union; ``photons``
    counts a slot and a background per channel (`Layout`).

    The arrangement's alternatives (plex-plan §7's study), the defaults DECODE-Plex's:

    * ``two_time``: the time model in each channel ("channel"), once over the channels' features joined
      frame by frame ("joined": it sees a blink in both channels at once), or both;
    * ``two_fuse`` "early": one per-frame U-Net reading both channels from its first layer, channel 1
      resampled onto channel 0's grid where the offset maps put each pixel's partner (bilinear) -- no
      network per channel; "late" (default) a network per channel;
    * ``two_aux``: the offset maps beside every per-frame network's input and the union's ("every"), or
      the union's alone ("union");
    * ``photon_share`` (colour): a slot's two photon outputs are its total and the share in channel 1,
      not a count per channel (`Layout.share`)."""

    def __init__(self, window: int = 3, features: int = 48, depth_frame: int = 2, depth_union: int = 2,
                 activation: str = "relu", upsample_kernel: int = 3, pool_act: bool = True, out_conv: bool = False,
                 init: str = "default", p_clamp: float | None = None, out_scale: int = 1,
                 blur: bool = False, block: str = "plain", offset_range: float = 1.0, sigma_rep: bool = False,
                 slots: int = 1, time_model: str = "frame_stack", time_settings: dict | None = None,
                 channels: int = 1, photons: int = 1, aux: int = 0, two_time: str = "channel",
                 two_fuse: str = "late", two_aux: str = "every", photon_share: bool = False, phase: bool = False,
                 track: dict | None = None):
        """``upsample_kernel``, ``pool_act``, ``out_conv`` (`UNet`), ``init`` "kaiming" (every convolution
        Kaiming-normal, fan in, as DECODE's ``init_custom``; "default" PyTorch's, about 2.4 times smaller)
        and ``p_clamp`` (p's logit clamped, DECODE: 8) are DECODE's details; ``out_scale`` the output
        grid's cells a pixel (the module's docstring); ``blur`` (`Blur`), ``block`` (`BLOCKS`) and
        ``offset_range`` (the offsets' reach, in cells: tanh times it) step 4's.  The first five are there to find which of them
        pixelation depends on (2026-11-12); the defaults here are version 1's, so that a model saved
        without them is built as it was trained -- a new training's are DECODE's (`settings.Parts`)."""
        super().__init__()
        act = _ACTIVATIONS[activation]
        self.window = window
        style = {"upsample_kernel": upsample_kernel, "pool_act": pool_act, "out_conv": out_conv, "blur": blur,
                 "block": block}
        self.offset_range = float(offset_range)
        self.channels, self.aux = int(channels), int(aux)
        # ``aux`` maps beside the frames: two channels' offset maps, or one channel's u, v (a
        # field-dependent PSF, `field.FieldRecord`), into the per-frame U-Nets (``two_aux`` "every") and the union
        if self.channels < 1 or self.aux < 0:
            raise ValueError(f"channels {channels}, aux {aux}: at least one channel, no negative maps")
        self.two_time, self.two_fuse, self.two_aux = two_time, two_fuse, two_aux
        if two_time not in ("channel", "joined", "both") or two_fuse not in ("late", "early") \
                or two_aux not in ("every", "union"):
            raise ValueError(f"two_time {two_time!r}, two_fuse {two_fuse!r}, two_aux {two_aux!r}")
        early = self.channels > 1 and two_fuse == "early"
        # each per-frame network's input: its frame (early: every channel's), and the maps where asked
        frame_in = (self.channels if early else 1) + (self.aux if two_aux == "every" and not early else 0)
        nets = 1 if early else self.channels
        # one channel keeps its modules' names, so a C = 1 model saved before is read as it was trained
        unet = lambda: UNet(frame_in, features, depth_frame, act, **style)
        if self.channels == 1:
            self.frame = unet()
        else:
            self.frames = nn.ModuleList(unet() for _ in range(nets))
        self.time_model = time_model
        own = nets if (self.channels == 1 or early or two_time != "joined") else 0
        if time_model == "frame_stack":
            times, per_channel = None, window * features
        elif time_model in TIME_MODELS:
            # made in the order the modules always were, so a seed gives a C = 1 network its old weights
            times = [TIME_MODELS[time_model](features, window, **(time_settings or {})) for _ in range(own)]
            per_channel = TIME_MODELS[time_model](features, window, **(time_settings or {})).out_channels \
                if not times else times[0].out_channels
        else:
            raise ValueError(f"time model {time_model!r}: frame_stack, {', '.join(TIME_MODELS)}")
        if self.channels == 1:
            self.time = times[0] if times is not None else None
        else:
            self.times = nn.ModuleList(times) if times else None
        # the joined time model (late fusion): over the channels' features frame by frame
        self.time_joined = None
        joined = own * per_channel
        if self.channels > 1 and not early and two_time in ("joined", "both"):
            if time_model == "frame_stack":
                joined += 0 if two_time == "both" else nets * per_channel       # a stack is a stack
            else:
                self.time_joined = TIME_MODELS[time_model](nets * features, window, **(time_settings or {}))
                joined += self.time_joined.out_channels
        joined += self.aux
        self.union = UNet(joined, features, depth_union, act, **style)
        self.p_clamp = p_clamp
        self.out_scale = int(out_scale)
        if self.out_scale not in (1, 2):
            raise ValueError(f"out_scale {out_scale}: 1 or 2")
        # nearest, then two 3 x 3 convolutions: each cell learns where it is in its pixel from its
        # neighbours, as the U-Net's own upsampling does
        self.refine = (nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), _block(features, features, act))
                       if self.out_scale == 2 else nn.Identity())
        self.slots = int(slots)
        if self.slots < 1 or (self.slots > 1 and sigma_rep):
            raise ValueError(f"slots {slots}: at least 1, and 1 with sigma_rep")
        k = self.slots
        self.photons = int(photons)
        if self.photons not in (1, self.channels):
            raise ValueError(f"photons {photons}: 1, or one per channel ({self.channels})")
        v = self.photons + 3
        self.heads = nn.ModuleDict({"p": Head(features, k, act), "phot_xyz": Head(features, v * k, act),
                                    "sigma": Head(features, v * k, act), "bg": Head(features, self.channels, act)})
        self.sigma_rep = bool(sigma_rep)
        self.photon_share = bool(photon_share)
        if self.photon_share and self.photons != 2:
            raise ValueError("photon_share: two photon outputs, a colour network's")
        self.phase = bool(phase)
        if self.phase:
            self.heads["phase"] = Head(features, 3 * k, act)
        tr = dict(track or {})
        unknown = set(tr) - {"offsets", "presence", "state", "reach_px", "lag2", "anchor", "sigma_floor_px"}
        if unknown:
            raise ValueError(f"track: unknown {sorted(unknown)}")
        self.track_reach = float(tr.get("reach_px", 4.0))
        # the track sigmas' floor, pixels: a still molecule's offsets are exactly 0, and with the positions'
        # floor (0.001) the network drove their sigma there, each small error then a huge gradient -- the
        # detached arm's detection stalled at Jaccard 0.44 and its test loss rose (2026-11-30); 0.05 px is ~6 nm
        self.track_floor = float(tr.get("sigma_floor_px", SIGMA_FLOOR))
        self.layout = Layout(slots=k, photons=self.photons, backgrounds=self.channels, reported=self.sigma_rep,
                             share=self.photon_share, phase=self.phase, track_off=bool(tr.get("offsets")),
                             track_pres=bool(tr.get("presence")), track_state=int(tr.get("state", 0)),
                             track_lag2=bool(tr.get("lag2")), track_anchor=bool(tr.get("anchor")))
        if self.sigma_rep:
            self.heads["sigma_rep"] = Head(features, 3, act)
        if self.layout.track_off:
            self.heads["trk_off"] = Head(features, 4 * k, act)
            self.heads["trk_sig"] = Head(features, 4 * k, act)
        if self.layout.track_pres:
            self.heads["trk_pres"] = Head(features, 2 * k, act)
        if self.layout.track_state:
            self.heads["trk_state"] = Head(features, self.layout.track_state * k, act)
        if self.layout.track_lag2:
            self.heads["trk_off2"] = Head(features, 4 * k, act)
            self.heads["trk_sig2"] = Head(features, 4 * k, act)
        if self.layout.track_anchor:
            self.heads["trk_anc"] = Head(features, 2 * k, act)
            self.heads["trk_anc_sig"] = Head(features, 2 * k, act)
        self.fold = 2 ** max(depth_frame, depth_union)        # frames must be a multiple of this
        if init == "kaiming":
            for m in self.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
        elif init != "default":
            raise ValueError(f"init {init!r}: default or kaiming")
        self._init_heads()

    def _init_heads(self, p0: float = P0):
        """Every head's last layer at zero output -- offsets 0, the scaled values and sigmas at their
        sigmoid's middle -- and p at ``p0``.  With PyTorch's default the y offset's tanh saturated at
        -1 in the first epochs of a training without gradient clipping and stayed there for 100 epochs
        (every position on the pixel's edge, KS 0.5; 2026-11-12); DECODE initialises its heads
        itself (``init_custom``)."""
        for head in self.heads.values():
            last = head.net[-1]
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        p0 = p0 / self.out_scale ** 2 / self.slots    # the same molecules over more cells and slots
        nn.init.constant_(self.heads["p"].net[-1].bias, math.log(p0 / (1 - p0)))

    def forward(self, x, windows: int = 1, aux=None):
        """``x`` (b, window, rows, columns) in network units -> (b, 9 K + 1, rows * s, columns * s), ``s``
        the ``out_scale``, K the ``slots`` (13 channels with ``sigma_rep``; `Layout`).

        With ``channels`` C > 1, ``x`` is (b, C, window, rows, columns) and ``aux`` the offset maps,
        (b, A, rows, columns) or (A, rows, columns) for every sample alike; with one channel and ``aux``
        maps (a field-dependent PSF's u, v), ``x`` as one channel's and ``aux`` alike.

        ``windows`` > 1: ``x`` is (n, window + windows - 1, rows, columns), n movies each read as
        ``windows`` windows shifted by a frame, and the output (n windows, ...), a movie's windows
        together.  Each frame goes through the per-frame U-Net once, not once for every window it is
        in, and the windows are cut from its features: the same numbers as the windows passed one by
        one -- nothing in the per-frame U-Net mixes samples -- for about 1 + (windows - 1) / window
        frames a window instead of window frames (training on cut movies, `simulate.draw_batch`'s
        ``movie_windows``, and the predictor's sliding window)."""
        if self.channels == 1 and not self.aux:
            joined = self._channel(self.frame, self.time, x, None, windows)
        elif self.channels == 1:
            n, _, h, w = x.shape
            if aux is None or aux.shape[-3] != self.aux:
                raise ValueError(f"{self.aux} input maps expected, got {None if aux is None else aux.shape[-3]}")
            aux = aux.to(x.dtype).expand(n, self.aux, h, w)
            own = self._channel(self.frame, self.time, x, aux if self.two_aux == "every" else None, windows)
            joined = torch.cat([own, aux.repeat_interleave(windows, 0)], 1)
        else:
            n, C, _, h, w = x.shape
            if C != self.channels or aux is None or aux.shape[-3] != self.aux:
                raise ValueError(f"{self.channels} channels and {self.aux} offset maps expected, "
                                 f"got {C} and {None if aux is None else aux.shape[-3]}")
            aux = aux.to(x.dtype).expand(n, self.aux, h, w)
            frame_aux = aux if self.two_aux == "every" else None
            if self.two_fuse == "early":
                # every channel beyond the first read where its offset maps put each pixel's partner
                both = torch.stack([x[:, 0]] + [self._resampled(x[:, c], aux[:, 2 * c - 2:2 * c])
                                                for c in range(1, C)], 2)            # (n, L, C, h, w)
                time = self.times[0] if self.times is not None else None
                per = [self._channel(self.frames[0], time, both, None, windows)]
            else:
                # each channel's per-frame features, (n windows, t, F, h, w), then its time model, the joined
                # one over them all, or both
                feats = [self._features(self.frames[c], x[:, c], frame_aux, windows) for c in range(C)]
                per = []
                if self.two_time != "joined" or self.time_model == "frame_stack":
                    times = self.times if self.times is not None else [None] * C
                    per += [self._time(times[c], f) for c, f in enumerate(feats)]
                if self.time_joined is not None:
                    per.append(self.time_joined(torch.cat(feats, 2)))
            # a movie's windows share its offset maps
            joined = torch.cat(per + [aux.repeat_interleave(windows, 0)], 1)
        u = self.refine(self.union(joined))
        # the heads in full precision, whatever the backbone ran in: in bf16 an output of z over
        # +-1000 nm resolves only about 4 nm (`train`'s ``precision``)
        with torch.autocast(u.device.type, enabled=False):
            return self._heads(u.float())

    def _channel(self, frame_net, time, x, aux, windows):
        """One channel's frames ``x`` (n, L, h, w) -- or (n, L, C, h, w), several read together -- through
        its per-frame U-Net (each frame with the offset maps ``aux`` (n, A, h, w) beside it) and its time
        model: (n windows, F', h, w)."""
        return self._time(time, self._features(frame_net, x, aux, windows))

    @staticmethod
    def _time(time, feats):
        n, t, c, h, w = feats.shape
        return feats.reshape(n, t * c, h, w) if time is None else time(feats)

    @staticmethod
    def _features(frame_net, x, aux, windows):
        """Frames (n, L, [C,] h, w) through a per-frame U-Net: (n windows, t, F, h, w)."""
        n, L = x.shape[:2]
        h, w = x.shape[-2:]
        t = L - windows + 1
        inp = x.reshape(n * L, -1, h, w)
        if aux is not None:
            inp = torch.cat([inp, aux.repeat_interleave(L, 0)], 1)
        feats = frame_net(inp).reshape(n, L, -1, h, w)
        if windows > 1:
            idx = torch.arange(windows, device=x.device)[:, None] + torch.arange(t, device=x.device)[None]
            feats = feats[:, idx]                                   # (n, windows, t, F, h, w)
        return feats.reshape(n * windows, t, -1, h, w)

    @staticmethod
    def _resampled(x, d):
        """Channel 1's frames ``x`` (n, L, h, w) read at each pixel ``p`` of channel 0 where its partner is,
        ``p + d(p)`` (``d`` (n, 2, h, w), x then y), bilinear, zero beyond the frame: (n, L, h, w)."""
        n, L, h, w = x.shape
        rows, cols = torch.meshgrid(torch.arange(h, device=x.device, dtype=x.dtype),
                                    torch.arange(w, device=x.device, dtype=x.dtype), indexing="ij")
        gx = (cols + d[:, 0]) / max(w - 1, 1) * 2 - 1
        gy = (rows + d[:, 1]) / max(h - 1, 1) * 2 - 1
        grid = torch.stack([gx, gy], -1).repeat_interleave(L, 0)             # (n L, h, w, 2)
        out = nn.functional.grid_sample(x.reshape(n * L, 1, h, w), grid, mode="bilinear", padding_mode="zeros",
                                        align_corners=True)
        return out.reshape(n, L, h, w)

    def _heads(self, u):
        values = self.heads["phot_xyz"](u)
        logit = self.heads["p"](u)
        if self.p_clamp is not None:
            logit = logit.clamp(-self.p_clamp, self.p_clamp)
        reach = self.offset_range / self.out_scale    # +-offset_range cells, in pixels
        sigma = torch.sigmoid(self.heads["sigma"](u)) * SIGMA_SCALE + SIGMA_FLOOR
        maps = []
        P = self.photons
        n = P + 3
        phase = self.heads["phase"](u) if self.phase else None
        for k in range(self.slots):
            v = values[:, n * k:n * k + n]
            xyz = torch.tanh(v[:, P:])
            if reach != 1:
                xyz = torch.cat([xyz[:, :2] * reach, xyz[:, 2:]], 1)
            maps += [torch.sigmoid(logit[:, k:k + 1]), torch.sigmoid(v[:, :P]), xyz, sigma[:, n * k:n * k + n]]
            if phase is not None:
                cs = phase[:, 3 * k:3 * k + 2]
                # the zero-initialised head points at phase 0 (1, 0) at first, not at the undefined (0, 0)
                cs = cs + torch.tensor([1.0, 0.0], device=cs.device, dtype=cs.dtype)[None, :, None, None]
                cs = cs / torch.linalg.vector_norm(cs, dim=1, keepdim=True).clamp_min(1e-6)
                maps += [cs, torch.exp(-0.5 * phase[:, 3 * k + 2:3 * k + 3].clamp(-4.0, 14.0))]
        maps.append(torch.sigmoid(self.heads["bg"](u)))
        if self.sigma_rep:
            maps.append(torch.sigmoid(self.heads["sigma_rep"](u.detach())) * SIGMA_SCALE + SIGMA_FLOOR)
        if self.layout.track_off:
            maps += [torch.tanh(self.heads["trk_off"](u)) * self.track_reach,
                     torch.sigmoid(self.heads["trk_sig"](u)) * SIGMA_SCALE + self.track_floor]
        if self.layout.track_pres:
            maps.append(torch.sigmoid(self.heads["trk_pres"](u)))
        if self.layout.track_state:
            maps.append(self.heads["trk_state"](u))
        if self.layout.track_lag2:
            maps += [torch.tanh(self.heads["trk_off2"](u)) * 2 * self.track_reach,
                     torch.sigmoid(self.heads["trk_sig2"](u)) * 2 * SIGMA_SCALE + self.track_floor]
        if self.layout.track_anchor:
            maps += [torch.tanh(self.heads["trk_anc"](u)) * 2 * self.track_reach,
                     torch.sigmoid(self.heads["trk_anc_sig"](u)) * 2 * SIGMA_SCALE + self.track_floor]
        return torch.cat(maps, 1)


@dataclass(frozen=True)
class Layout:
    """Where each of a network's output channels is (the module's docstring): ``slots`` K of
    ``2 photons + 7`` channels each -- p, the ``photons`` counts, x, y, z, then their sigmas in the same
    order -- the ``backgrounds`` maps, and with ``reported`` the reporting head's three sigmas."""
    slots: int = 1
    photons: int = 1
    backgrounds: int = 1
    reported: bool = False
    # colour's two photon outputs as the total and the share in channel 1, not a count per channel
    share: bool = False
    # 4Pi: each slot ends in its phase's cos, sin and sigma (`TwoStageUNet`'s ``phase``)
    phase: bool = False
    # tracks, after everything else (`TwoStageUNet`'s ``track``): offsets to t -+ 1 and their sigmas (8),
    # the chances alive at t -+ 1 (2), the motion state's logits (track_state)
    track_off: bool = False
    track_pres: bool = False
    track_state: int = 0
    track_lag2: bool = False
    track_anchor: bool = False

    @property
    def per_slot(self) -> int:
        return 2 * self.photons + 7 + 3 * self.phase

    def ph(self, k: int = 0) -> int:
        """Slot ``k``'s phase: cos, then sin, then its sigma (``phase`` only)."""
        return k * self.per_slot + 2 * self.photons + 7

    def p(self, k: int = 0) -> int:
        return k * self.per_slot

    def phot(self, k: int = 0) -> int:
        """The first of slot ``k``'s photon counts."""
        return k * self.per_slot + 1

    def xyz(self, k: int = 0) -> int:
        """Slot ``k``'s x; y and z follow."""
        return k * self.per_slot + 1 + self.photons

    def sig(self, k: int = 0) -> int:
        """The first of slot ``k``'s sigmas: the photons', then x, y, z."""
        return k * self.per_slot + 4 + self.photons

    def sig_xyz(self, k: int = 0) -> int:
        return self.sig(k) + self.photons

    @property
    def bg(self) -> int:
        return self.slots * self.per_slot

    @property
    def rep(self) -> int:
        """The reporting head's x sigma; y and z follow (``reported`` only)."""
        return self.bg + self.backgrounds

    @property
    def trk(self) -> int:
        """The first track channel: the offsets (dx, dy to t - 1, to t + 1), then their sigmas."""
        return self.bg + self.backgrounds + 3 * self.reported

    @property
    def trk_pres(self) -> int:
        """The chances alive at t - 1 and t + 1."""
        return self.trk + 8 * self.slots * self.track_off

    @property
    def trk_state(self) -> int:
        """The first motion-state logit."""
        return self.trk_pres + 2 * self.slots * self.track_pres

    @property
    def trk_lag2(self) -> int:
        """The offsets to t - 2 and t + 2, then their sigmas."""
        return self.trk_state + self.slots * self.track_state

    @property
    def trk_anchor(self) -> int:
        """The offset to the window's mean position, then its two sigmas."""
        return self.trk_lag2 + 8 * self.slots * self.track_lag2

    @property
    def channels(self) -> int:
        return self.trk_anchor + 4 * self.slots * self.track_anchor

    @classmethod
    def of(cls, out, layout: Layout | None = None) -> Layout:
        """``layout`` if given, else the one a network's output of C = 1 has: 9 channels a slot and the
        background, 13 channels one slot with ``sigma_rep``'s three."""
        if layout is not None:
            return layout
        c = out.shape[1]
        return cls(slots=1, reported=True) if c == 13 else cls(slots=(c - 1) // 9)


def slots_of(out, layout: Layout | None = None) -> int:
    """The slots a network's output holds (`Layout.of`)."""
    return Layout.of(out, layout).slots


BACKBONES = {"unet2": TwoStageUNet}
TIME_MODELS = {"attention": TimeAttention, "convgru": TimeGRU}


def build(parts, window: int, channels=None, field: bool = False) -> nn.Module:
    """The network the parts name: a backbone (``unet2``) with a time model (``frame_stack``, DECODE's,
    or one of `TIME_MODELS`).  The time model's ``frames`` setting is a record only: the window is the
    simulation's.  ``channels`` (`settings.ChannelSettings`) with a ``kind``: two channels, their offset
    maps and its photon counts.  ``field``: one channel with its u, v maps (a field-dependent PSF)."""
    tm = parts.time_model
    extra = {k: v for k, v in (tm.settings or {}).items() if k != "frames"}
    if channels is not None and channels.kind == "4pi":
        two = {"channels": channels.n, "photons": 1, "aux": 2 * (channels.n - 1), "phase": True}
    else:
        two = ({"channels": 2, "photons": channels.photons, "aux": 2, "photon_share": channels.photon_out == "share"}
               if channels is not None and channels.kind else {})
    if field:
        if two:
            raise ValueError("a field-dependent PSF is drawn for one channel only")
        two = {"aux": 2}
    return BACKBONES[parts.backbone.name](window=window, time_model=tm.name, time_settings=extra or None,
                                          **parts.backbone.settings, **two)


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
