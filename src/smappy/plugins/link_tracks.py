"""Link tracks: localizations of one particle in successive frames joined
into a track, ``track_id`` and ``track_length``.

The algorithm is `smappy.tracking.link` (its docstring has the decisions);
this is the thin wrapper.  SMAP's ``SimpleTracking`` (the Crocker-Grier
linker of ``mytrack.m``) is the reference for the settings: a maximum jump,
a memory of dark frames, a minimum length, 2D or 3D.  Where it departs:

* two linkers, an *algorithm* choice: the **simple** one (nearest first,
  the default -- on sparse tracks it finds the same links, ten times
  faster) and a **global assignment** per frame, which is Crocker and
  Grier's criterion solved by `linear_sum_assignment` rather than SMAP's
  enumeration of subnetworks, which gave up on "excessive combinatorics";
* the default maximum jump is **500 nm**, not 1000: a jump comparable to
  the distance between molecules is not one a fit of single molecules
  gives, and a large one only invites wrong links;
* each **file** is linked on its own, always, and each **channel** unless
  *per channel* is off (SMAP offered all, per layer or per channel);
* ``track_id`` is **-1** for a localization in no track and for a track
  shorter than the minimum, rather than such tracks being dropped from the
  numbering and their localizations keeping an old id; ids are 1, 2, ... in
  the order the tracks start;
* the localizations linked are those the layer's filter and the ROI keep;
  the rest of the files and channels the layer shows get -1, and the other
  files and channels keep their tracks, the new ones numbered above them
  (`region_runs.replaced_rows`, `merge_ids`) -- so two files on two layers
  are linked one after the other.  Always the localizations, never merged
  blinks: merging would join a slow particle's whole track into one blink.

* a third linker, **predicted offsets**, for a table of *Fit moving spots
  (network)*: each localization joined to the track that ends where the
  network says its molecule was in the frame before, the still ones linked
  apart (`track_net.link_cues`) -- the fitter's own linking, run again with
  other settings.  It counts in each colour's own frames (the fit's record,
  else every other frame where a colour keeps to one parity), and writes
  ``layer`` beside the ids.  Offered only where the table has the network's
  offsets and states.

The ids go to ``track_id`` unless *output column* names another -- to link
twice and compare, or to keep a MINFLUX ``tid`` beside a relinking.  It
writes a new column, ``track_id`` or one it wrote before (listed in
``metadata["track_columns"]``), never over a column of the table's own.
Everything that reads tracks takes them from any column, by default the
first of ``track_id``, ``tid``, ``track_id_true`` (`tracking.columns`).

A track is a region: ``track_id`` is an id column like ``cluster_id``, so
every ``per_region`` plugin runs per track, and *Segment regions* (*from an
id column*) makes ROIs of tracks.  Both columns are recipes with the rule
``max`` (`mathparse.remember`), so a merged blink keeps its track.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from . import Cite, layer_param, Context, FormState, Plot, Plugin, Result, Stopped, param, register
from ..group import TRACK_COLUMNS_KEY, length_column
from ..locs import Localizations
from ..region_runs import merge_ids, replaced_rows
from ..track_net import LINKERS

# tracks drawn in the figure at most: more is a tangle and seconds to draw
FIGURE_TRACKS = 3000


@dataclass
class OffsetLinkSettings:
    """*predicted offsets*: the network fitter's linking (`track_net.LinkOptions`), its fields as the fitter has
    them (*Fit moving spots (network)*, *tracks*); *memory* is Link tracks' own, for a moving track in both."""
    linker: str = param("states", label="linker", choices=LINKERS,
                        help="states: one layer, each track's motion state carried, run forwards and backwards "
                             "and the links both make kept; offsets: the still and the moving localizations "
                             "linked apart by the offsets alone")
    still_track_memory: int = param(2, label="still track memory", unit="frames", min=0,
                                    help="the most own frames from a still track's last localization to its "
                                         "next (memory is a moving track's)")
    link_cost: float = param(3.0, label="link cost", min=0.5,
                             help="no link costing more: minus the log of the states' density at the candidate, "
                                  "per pixel squared")
    layers: bool = param(True, label="still ones apart",
                         help="link the localizations the network calls still apart from the moving ones; off "
                              "for slow diffusers, which the network often calls still")
    max_still: float = param(0.4, label="still above", min=0.0, max=1.0,
                             help="the still probability above which a localization is in the still layer")
    still_memory: int = param(10, label="still memory", unit="frames", min=0,
                              help="own frames a still track may skip")
    gate: float = param(3.0, label="gate", unit="sigmas", min=0.5,
                        help="no link further from where the offset puts the molecule than this many of its sigmas")
    still_gate: float = param(5.0, label="still gate", unit="sigmas", min=0.5, help="the still layer's gate")
    cut: bool = param(True, label="cut at jumps and turns",
                      help="cut a track where it jumps (not between diffusing localizations) and where a walk "
                           "turns sharply")

    def options(self, memory: int):
        from ..track_net import link_options
        return link_options(self, memory, track_memory=memory)


ALGORITHMS = (("simple", "simple"), ("global", "global assignment"), ("offsets", "predicted offsets"))


@dataclass
class LinkTracksSettings:
    use_layer: str = layer_param("together")
    algorithm: str = param("simple", label="algorithm", choices=ALGORITHMS,
                           help="simple: nearest first; global: least squared jumps "
                                "per frame; predicted offsets: where the network says "
                                "each molecule was (Fit moving spots (network))")
    max_jump_nm: float = param(500.0, label="maximum jump", unit="nm", min=1.0,
                               help="the farthest a particle moves between the "
                                    "frames it is seen in")
    memory: int = param(2, label="memory", unit="frames", min=0,
                        help="dark frames a track survives")
    min_length: int = param(2, label="minimum length", min=1,
                            help="localizations in a track; shorter ones get "
                                 "track_id -1, in none")
    use_z: bool = param(True, label="in 3D", help="jumps in x, y and z when the "
                                                  "table has z_nm")
    per_channel: bool = param(True, label="per channel",
                              help="link each channel on its own")
    column: str = param("track_id", label="output attribute", advanced=True,
                        help="where the ids go; the lengths go to the same name "
                             "with _length for _id")
    offsets: OffsetLinkSettings = param(default_factory=OffsetLinkSettings, label="predicted offsets")


# the columns Link tracks wrote, so that it overwrites them and nothing else,
# and merging blinks keeps them whole numbers (`group.id_columns`); with the
# rule their lengths are named by
WRITTEN = TRACK_COLUMNS_KEY


def check_output(locs, column: str) -> str:
    """The output column, if Link tracks may write it: a new name, ``track_id``
    or one it wrote before -- never a column of the table's own, such as a
    MINFLUX trace (``tid``) or ``frame``."""
    column = (column or "").strip()
    if not column.isidentifier():
        raise ValueError(f"output attribute {column!r}: a name of letters, digits "
                         "and underscores")
    ours = set(locs.metadata.get(WRITTEN, [])) | {"track_id"}
    for name in (column, length_column(column)):
        if name in locs and column not in ours:
            raise ValueError(f"{name!r} is an attribute of the table's own; choose a "
                             "new output attribute")
    return column


@register("Analysis/Tracking/Link tracks")
class LinkTracks(Plugin):
    """Links localizations in successive frames into tracks: track_id and
    track_length, bridging dark frames."""

    Settings = LinkTracksSettings
    changes_locs = True
    cites = (Cite("10.1006/jcis.1996.0217", "the global assignment", when={"algorithm": "global"}),)
    # tracks are of localizations: a merged blink is a piece of a track
    grouping = "ungrouped"
    version = "6"
    # 4: from all visible layers together, or the one *layer* names, where it read layer 1
    # 5: *predicted offsets*, a table of Fit moving spots (network) relinked by its offsets
    # 6: *predicted offsets* by the motion states, forwards and backwards, as the fitter links

    def describe(self, ctx: Optional[Context], settings: LinkTracksSettings
                 ) -> FormState:
        from ..track_net import has_cues
        state = FormState()
        offsets = settings.algorithm == "offsets"
        state.shown["offsets"] = offsets
        from ..track_net import linker_shown
        for name, on in linker_shown(settings.offsets).items():
            state.shown[f"offsets.{name}"] = offsets and on
        if ctx is not None and ctx.session is not None:
            locs = ctx.locs
            state.active["use_z"] = "z_nm" in locs and not offsets
            state.active["per_channel"] = "channel" in locs
            state.active["max_jump_nm"] = not offsets
            # the network's offsets only where the table has them; the choice stays while it is on
            if not has_cues(locs) and not offsets:
                state.choices["algorithm"] = list(ALGORITHMS[:2])
        elif offsets:
            state.active["use_z"] = state.active["max_jump_nm"] = False
        return state

    def run(self, ctx: Context, settings: LinkTracksSettings) -> Result:
        from ..mathparse import remember
        from ..tracking import link_tracks
        locs = ctx.locs
        column = check_output(locs, settings.column)
        lengths_to = length_column(column)
        missing = [c for c in ("x_nm", "y_nm", "frame") if c not in locs]
        if missing:
            raise ValueError(f"linking needs {', '.join(missing)}: the table has "
                             f"{', '.join(sorted(locs.keys()))}")
        use = np.asarray(ctx.selection.mask, dtype=bool)
        n = len(locs)
        groups = (np.asarray(locs["filenumber"], np.int64) if "filenumber" in locs
                  else np.zeros(n, np.int64))
        if settings.per_channel and "channel" in locs:
            channel = np.asarray(locs["channel"], np.int64)
            _, channel = np.unique(channel, return_inverse=True)
            groups = groups * (int(channel.max(initial=0)) + 1) + channel
        groups = np.where(use, groups, -1)
        in_3d = settings.use_z and "z_nm" in locs

        def progress(fraction):
            if ctx.stopped:
                raise Stopped(f"linking stopped at {100 * fraction:.0f}%: nothing written")
            ctx.report(f"linking: {100 * fraction:.0f}%")

        layer = None
        if settings.algorithm == "offsets":
            in_3d = False
            track, layer = link_by_offsets(locs, groups, settings, progress)
        else:
            track, length = link_tracks(
                locs["x_nm"], locs["y_nm"], locs["frame"],
                locs["z_nm"] if in_3d else None, max_jump_nm=settings.max_jump_nm,
                memory=settings.memory, min_length=settings.min_length,
                algorithm=settings.algorithm, groups=groups, progress=progress)
        n_tracks = int(track.max(initial=0))
        tracked = int((track >= 0).sum())
        lengths = np.bincount(track[track >= 0])[1:] if n_tracks else np.zeros(0, np.int64)
        mean = float(lengths.mean()) if n_tracks else 0.0
        # the files and channels the layer shows are linked afresh; the
        # others keep their tracks (`replaced_rows`)
        replaced = replaced_rows(locs, locs, use)
        track, n_kept = merge_ids(locs[column] if column in locs else None, track,
                                  replaced)
        member = track >= 0                     # -1: in no track (`ids.NONE`)
        length = np.zeros(len(track), np.int64)
        length[member] = np.bincount(track[member])[track[member]]
        metadata = dict(locs.metadata)
        metadata[WRITTEN] = sorted(set(metadata.get(WRITTEN, [])) | {column})
        columns = {**locs.columns, column: track, lengths_to: length}
        if layer is not None:                   # the still layer, as the fitter marks it
            columns["layer"] = layer
        out = Localizations(columns, metadata)
        remember(out, column, "", grouped="max")
        remember(out, lengths_to, "", grouped="max")
        if layer is not None:
            remember(out, "layer", "", grouped="max")

        text = (f"{column}: {n_tracks} tracks of {tracked} localizations (mean length "
                f"{mean:.1f}), {int(use.sum()) - tracked} in none; "
                + (f"predicted offsets, gate {settings.offsets.gate:g} sigmas, memory "
                   f"{settings.memory} own frames" + (", the still ones apart"
                                                      if settings.offsets.layers else "")
                   if layer is not None else
                   f"{settings.algorithm}, maximum jump {settings.max_jump_nm:g} nm, "
                   f"memory {settings.memory}" + (", 3D" if in_3d else ""))
                + (f"; {n_kept} tracks of other files or channels kept"
                   if n_kept else ""))
        x = np.asarray(locs["x_nm"], float)
        y = np.asarray(locs["y_nm"], float)
        frame = np.asarray(locs["frame"], np.int64)
        return Result(locs=out, text=text, settings=settings,
                      data={"tracks": n_tracks, "tracked": tracked,
                            "mean_length": mean, "kept": n_kept},
                      plot=Plot(lambda figure: draw_tracks(figure, x, y, frame, track),
                                panels=2, size=(8, 3.6)))


def link_by_offsets(locs, groups, settings: LinkTracksSettings, progress=lambda f: None):
    """``(track, layer)``: each group (a file, a channel; -1 left out) linked by the network's offsets in its
    own frames (`track_net.link_cues`), ids numbered over the groups from 1, tracks shorter than *minimum
    length* -1.  Own frames: the fit's record (`track_fit.RECORD`), else every other frame where a colour keeps
    to one parity (`classify_tracks.own_frames_of`)."""
    from ..locs import table_pixel_sizes
    from ..track_classes import own_index
    from ..track_fit import RECORD
    from ..track_net import CUE_COLUMNS, has_cues, link_cues
    from .classify_tracks import colours_of, own_frames_of
    if not has_cues(locs):
        raise ValueError("predicted offsets need the network's offsets and states ("
                         + ", ".join(CUE_COLUMNS) + "): a table of Fit moving spots (network)")
    n = len(locs)
    px, py = table_pixel_sizes(locs)
    pixel = float(np.sqrt(px * py))
    colour = colours_of(locs)
    first, step, _ = own_frames_of(locs, colour, (locs.metadata or {}).get(RECORD), "auto")
    own = own_index(np.asarray(locs["frame"], np.int64), colour, first, step)
    x, y = np.asarray(locs["x_nm"], float) / pixel, np.asarray(locs["y_nm"], float) / pixel
    cues = {c: np.asarray(locs[c], float) for c in CUE_COLUMNS}
    options = settings.offsets.options(settings.memory)
    track = np.full(n, -1, np.int64)
    layer = np.zeros(n, np.int8)
    used = [g for g in np.unique(groups) if g >= 0]
    nxt = 1
    for k, g in enumerate(used):
        r = np.flatnonzero(groups == g)
        t, lay = link_cues(own[r], x[r], y[r], {c: v[r] for c, v in cues.items()}, options)
        if len(t):
            _, inv, cnt = np.unique(t, return_inverse=True, return_counts=True)
            keep = (t >= 0) & (cnt[inv] >= settings.min_length)
            if keep.any():
                _, dense = np.unique(t[keep], return_inverse=True)
                track[r[keep]] = dense + nxt
                nxt += int(dense.max()) + 1
            layer[r] = lay
        progress((k + 1) / len(used))
    return track, layer


def draw_tracks(figure, x, y, frame, track) -> None:
    """The tracks as lines, coloured by id; and how long they are."""
    from matplotlib.collections import LineCollection
    left, right = figure.subplots(1, 2, gridspec_kw={"width_ratios": [1.3, 1]})
    track = np.asarray(track, np.int64)
    shown = np.unique(track[track >= 0])    # kept ids need not be 1, 2, ...
    n_tracks = len(shown)
    if n_tracks > FIGURE_TRACKS:
        shown = np.sort(np.random.default_rng(0).choice(shown, FIGURE_TRACKS,
                                                        replace=False))
    rows = np.flatnonzero(np.isin(track, shown))
    rows = rows[np.lexsort((frame[rows], track[rows]))]
    t = track[rows]
    same = t[1:] == t[:-1]
    segments = np.stack([np.column_stack([x[rows][:-1], y[rows][:-1]]),
                         np.column_stack([x[rows][1:], y[rows][1:]])], axis=1)[same]
    lines = LineCollection(segments, linewidths=0.8, cmap="tab20")
    lines.set_array(t[:-1][same] % 20)
    left.add_collection(lines)
    if len(x):
        left.set_xlim(np.nanmin(x), np.nanmax(x))
        left.set_ylim(np.nanmin(y), np.nanmax(y))
    left.set_aspect("equal")
    left.set_xlabel("x (nm)")
    left.set_ylabel("y (nm)")
    left.set_title(f"{n_tracks} tracks" + (f" ({FIGURE_TRACKS} drawn)"
                                           if n_tracks > FIGURE_TRACKS else ""),
                   fontsize=9)
    lengths = np.bincount(track[track >= 0]) if n_tracks else np.zeros(0, int)
    lengths = lengths[lengths > 0]
    if len(lengths):
        right.hist(lengths, bins=np.arange(1, lengths.max() + 2) - 0.5
                   if lengths.max() <= 60 else 50, color="0.6")
    right.set_xlabel("localizations per track")
    right.set_ylabel("tracks")
