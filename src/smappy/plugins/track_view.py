"""*Track view*: one track as a kymograph, its path, and its position along
itself against time -- SMAP's DisplaySingleTrack, for widefield motor tracks.

A walker's localizations alone do not say what was missed: frames it was too
dim to fit, a partner in the other colour, another motor on the same
microtubule.  The kymograph is drawn from the raw movie along the track
(`smappy.kymograph`), so it shows what the camera saw; beside it the
localizations in x and y, and their position along the track's axis against
time, where walking, pauses and backsteps are the slope, the flats and the
steps down.

``per_region``: in the ROI manager it shows the track of an ROI of one track
(`ROI.ids` with *spatial* off, picked with the Regions tab's *shape* set to
*track*) and gives the region table its number of localizations, duration,
displacement and speed; on the view it shows the longest track the selection
holds, or the one *track* names.

**Two colours.**  A two-channel fit of a split camera keeps the half each
localization was seen in, ``camera_channel``; once *Overlay channels* has
moved the second half onto the first, both colours' localizations share the
first half's coordinates, and the kymograph reads the second half at the same
places in the sample through the inverse of that map -- the points mapped,
mirror included, never the image resampled (`raw_offset.chip_map`, which also
takes a ``_2ct.h5`` when the table records none).  Before an overlay each half
is its own coordinate system and a track's kymograph is of its own half only.
A track is one colour's; with *whole molecule* the view takes every track of
its molecule (*Classify tracks*' ``pair_id``, `molecule_rows`), so both
colours are drawn in the path and position panels and the line is fitted to
both -- an ROI of a pair, as the *Kinesin tracking* chain makes, would
otherwise show its longest track alone (2026-11-30).
Two colours are drawn by default as each colour's kymograph and the merged
one beside them, touching on one time axis, so a ridge is followed across
all three by eye (2026-11-30).

**Own frames.**  Under alternating excitation a colour's frames are every
other one, and a two-channel fit still finds a few spots in the off frames.
`kymograph.own_frames` reads which parity is whose from where each colour's
localizations of the whole file are (80 % on one parity), the kymograph's row
of an off frame repeats the colour's last own frame, and the panels draw each
colour's localizations at their own times: the colours interleave, nothing
assumes both are in every frame.

Departures from SMAP's DisplaySingleTrack: SMAP draws no kymograph (it reads
``xnmline`` from a line ROI and draws x and y against time and their
autocorrelation) and keeps only the longest gap-free stretch of a track; here
the whole track is drawn, gaps are what one wants to see, and the step-size
autocorrelation is *Find steps*' business.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import layer_param, Context, FormState, Plot, Plugin, Result, param, register
from .raw_offset import TIFF_FILTER, TRANSFORM_FILTER

CURVES = (("line", "fitted line"), ("path", "path"))
COLOURS = (("merged", "merged"), ("side by side", "each and merged"))
EXCITATION = (("auto", "auto"), ("every frame", "every frame"),
              ("alternating", "alternating"))
#: the kymograph is sampled every half pixel along the curve
STEP_PX = 0.5
#: frames read either side of the track when the frame time is not known
PAD_FRAMES = 20
#: a colour per camera channel in the panels, as in the merged kymograph
#: (`kymograph.MERGE`): green, magenta
CHANNEL_COLOURS = ("#1fa31f", "#c03cc0")
#: the fits' ticks on the kymograph: amber and cyan, apart from green,
#: magenta and the white of both; drawn this far to the right of the spot
MARK_COLOURS = ("#ffb000", "#20c8ff")
MARK_OFFSET_UM = 0.35


@dataclass
class TrackViewSettings:
    use_layer: str = layer_param("")
    id_column: str = param("", label="track id",
                           help="the column naming the tracks; auto: track_id, else the "
                                "first track column the table has")
    track: int = param(-1, label="track", min=-1,
                       help="on the view: -1 the longest in the selection, else this id")
    curve: str = param("line", label="kymograph along", choices=CURVES,
                       help="the track's fitted line, or its smoothed path for a curved track")
    smooth: int = param(5, label="path smoothing", unit="localizations", min=1,
                        under="curve",
                        help="the running mean over the positions that makes the path")
    margin_nm: float = param(300.0, label="margin", unit="nm", min=0.0,
                             help="how far the kymograph reaches beyond the track's ends")
    pad_s: float = param(1.0, label="time around", unit="s", min=0.0,
                         help="how long before and after the track the kymograph shows")
    width_px: int = param(1, label="width", unit="px", min=0, max=5,
                          help="averaged over 2 width + 1 pixels across the track")
    molecule: bool = param(True, label="whole molecule",
                           help="with Classify tracks' pair_id: the tracks of both colours "
                                "that make the track's molecule, not the track alone")
    colours: str = param("side by side", label="two colours", choices=COLOURS,
                         help="one green and magenta kymograph, or each colour's beside "
                              "the merged one")
    marks: bool = param(False, label="mark fits",
                        help="draw the localizations over the kymograph")
    excitation: str = param("auto", label="excitation", choices=EXCITATION, advanced=True,
                            help="auto: alternating when each colour's localizations keep to "
                                 "every other frame")
    movie: str = param("", label="raw frames", kind="open_file", file_filter=TIFF_FILTER,
                       advanced=True,
                       help="the movie the table was fitted from; auto: the one it records, "
                            "or a file of that name near the table")
    registration: str = param("", label="channel map", kind="open_file",
                              file_filter=TRANSFORM_FILTER, advanced=True,
                              help="the bead map (_2ct.h5); auto: the one Overlay channels "
                                   "moved the table with")


@register("Analysis/Tracking/Track view")
class TrackView(Plugin):
    """One track: a kymograph of the raw movie along it, its localizations
    along and across it, and its position along its axis against time; two
    colours overlaid."""

    Settings = TrackViewSettings
    changes_locs = False
    grouping = "ungrouped"
    per_region = True
    # 2: a two-colour molecule (pair_id) shown whole, both colours; the
    # margin 300 nm, not 800: the kymograph tight round the track
    version = "3"

    def describe(self, ctx: Context | None, settings: TrackViewSettings) -> FormState:
        state = FormState(active={"smooth": settings.curve == "path"})
        if ctx is not None and ctx.session is not None and len(ctx.locs):
            from ..tracking.columns import track_column_choices
            state.choices["id_column"] = track_column_choices(ctx.locs)
            state.active["colours"] = "camera_channel" in ctx.locs
            state.active["molecule"] = "pair_id" in ctx.locs
            state.active["track"] = not ctx.per_region
        return state

    def run(self, ctx: Context, settings: TrackViewSettings) -> Result:
        from .. import kymograph as K
        from ..metadata import table_frame_time
        from ..tracking.columns import track_column
        locs = ctx.locs
        for c in ("x_nm", "y_nm", "frame"):
            if c not in locs:
                raise ValueError(f"a track view needs {c}: the table has "
                                 + ", ".join(sorted(locs.keys())))
        column = track_column(locs, settings.id_column)
        rows, tid = pick_track(np.asarray(locs[column], np.int64),
                               np.asarray(ctx.selection.mask, bool),
                               None if ctx.per_region or settings.track < 0 else settings.track)
        if rows is None:
            if ctx.per_region:
                return Result(values={"n_locs": 0}, settings=settings)
            raise ValueError(f"no track of {column} in the selection"
                             + (f" with id {settings.track}" if settings.track >= 0 else ""))
        pair = None
        if settings.molecule and "pair_id" in locs and column != "pair_id":
            rows, pair = molecule_rows(np.asarray(locs[column], np.int64),
                                       np.asarray(locs["pair_id"], np.int64), rows)
        frame = np.asarray(locs["frame"], np.int64)[rows]
        order = np.argsort(frame, kind="stable")
        rows, frame = rows[order], frame[order]
        x = np.asarray(locs["x_nm"], np.float64)[rows]
        y = np.asarray(locs["y_nm"], np.float64)[rows]
        halves = "camera_channel" in locs
        key = ("camera_channel" if halves else "channel" if "channel" in locs else None)
        colour = (np.asarray(locs[key]).astype(np.int64)[rows] if key
                  else np.zeros(len(rows), np.int64))
        ft = table_frame_time(locs)
        scale = ft / 1000.0 if ft else 1.0
        unit = "s" if ft else "frames"
        t = frame * scale

        from ..locs import table_pixel_sizes
        sizes = table_pixel_sizes(locs)
        px = float(np.mean(sizes)) if sizes else 100.0
        points, s, normals, along = track_curve(x, y, t, settings.curve, settings.margin_nm,
                                                px, settings.smooth)
        speed, intercept = K.line_speed(t, along)
        across = across_track(x, y, points, normals)
        values = {"track": float(tid), "n_locs": float(len(rows)),
                  "pair": float(pair if pair is not None else -1),
                  "duration": float(t[-1] - t[0]),
                  "displacement_nm": float(np.hypot(x[-1] - x[0], y[-1] - y[0])),
                  "length_nm": float(np.ptp(along))}
        values["speed_nm_s" if ft else "speed_nm_frame"] = speed
        tracks = np.unique(np.asarray(locs[column], np.int64)[rows])
        who = (f"{column} {tid}" if len(tracks) < 2 else
               f"pair_id {pair} ({column} {', '.join(str(int(k)) for k in tracks)})")
        lines = [(f"{who}: {len(rows)} localizations over {values['duration']:.3g} "
                  f"{unit}, {values['displacement_nm']:.0f} nm end to end, "
                  f"{speed:.0f} nm/{'s' if ft else 'frame'} by a line fit")]

        kymo = None
        try:
            kymo = self._kymograph(ctx, settings, locs, points, normals, frame, colour,
                                   halves, sizes, scale, ft, rows, lines)
        except (FileNotFoundError, ValueError) as error:
            if isinstance(error, ValueError) and settings.excitation == "alternating":
                raise
            lines.append(f"no kymograph: {error}")
            ctx.warn(f"track view: no kymograph: {error}")

        seen = sorted(np.unique(colour).tolist())
        names = colour_names(locs, key, seen)

        def draw(figure):
            draw_track(figure, kymo, s, settings, x, y, t, along, colour, seen, names,
                       speed, intercept, unit, across=across)

        k = kymograph_panels(kymo, settings.colours)
        n = 2 + k
        curve = points[:: max(1, len(points) // 200)]
        overlays = [{"kind": "line", "points": curve.tolist(), "label": "kymograph"}]
        return Result(text="\n".join(lines), values=values,
                      plot=Plot(draw, panels=n, size=(2.6 * k + 7.2, 3.4)),
                      settings=settings, title="track view", overlays=overlays)

    def _kymograph(self, ctx, settings, locs, points, normals, frame, colour, halves,
                   sizes, scale, ft, rows, lines) -> dict | None:
        """The kymograph's images, one per half read, with their window of
        movie frames and the frames each row shows."""
        from ..io.tiff import open_stack
        from .raw_offset import (
            chip_map,
            find_raw,
            overlay_record,
            roi_corner,
            table_path,
        )
        raw = Path(settings.movie) if settings.movie else find_raw(locs, table_path(ctx, locs))
        if raw is None or not raw.exists():
            raise FileNotFoundError("the raw frames are not where the table says, nor near it: "
                                    "choose the movie under raw frames")
        source = open_stack(raw)
        pad = round(settings.pad_s / scale) if ft else PAD_FRAMES
        lo = max(int(frame.min()) - pad, 0)
        hi = min(int(frame.max()) + pad + 1, len(source))
        stack = np.concatenate([np.asarray(b, np.float32)
                                for _, b in source.frames(chunk=200, start=lo, stop=hi)])
        window = np.arange(lo, lo + len(stack))
        h, w = stack.shape[1:]
        regions = (locs.metadata.get("channels") or {}).get("regions")
        rects = ([tuple(float(v) for v in (r[0], r[1], r[0] + r[2], r[1] + r[3]))
                  for r in regions[:2]] if regions else [(0.0, 0.0, float(w), float(h))])
        corner = np.asarray(roi_corner(source, rects), np.float64)
        sizes = np.asarray(sizes if sizes else (100.0, 100.0), np.float64)

        overlaid = halves and (overlay_record(locs) is not None or bool(settings.registration))
        cmap = chip_map(locs, settings, sizes) if overlaid else None

        def reader(c):
            def to_frame(xy_nm):
                chip = xy_nm / sizes
                if cmap is not None and c == 1:
                    chip = cmap.to_secondary(chip)
                return chip - corner
            return to_frame
        # what is read: both halves once the second is overlaid; before, the
        # track's own half; on one camera every colour from the same pixels,
        # told apart by its frames
        colours = sorted(np.unique(colour).tolist())
        if overlaid:
            read = [0, 1]
        elif halves or len(colours) > 1:
            read = colours
        else:
            read = [None]
        own = self._own(ctx, locs, colour, frame, halves, read, settings.excitation, rows)
        images = kymograph_images(stack, window, points, normals,
                                  settings.width_px * float(sizes.mean()), float(sizes.mean()),
                                  {c: reader(c) for c in read}, own)
        if any(p is not None for p in own.values()):
            lines.append("alternating excitation: "
                         + ", ".join(f"channel {c} on {'odd' if p else 'even'} frames"
                                     for c, p in own.items() if p is not None))
        lines.append(f"kymograph of {raw.name}, frames {lo} to {hi - 1}"
                     + (", both halves through the channel map" if overlaid else ""))
        return {"images": images, "read": read, "t0": lo * scale, "t1": (hi - 1) * scale}

    def _own(self, ctx, locs, colour, frame, halves, read, excitation, rows) -> dict:
        """Each half's own frame parity, voted on by the whole file's
        localizations where the session has them (a track alone is often too
        short to tell), else by the track's."""
        from .. import kymograph as K
        if read == [None]:
            return {None: None}
        key = "camera_channel" if halves else "channel"
        table = getattr(getattr(ctx, "session", None), "locs", None)
        if table is not None and key in table and len(table):
            f_all = np.asarray(table["frame"], np.int64)
            c_all = np.asarray(table[key], np.int64)
            if "filenumber" in table and "filenumber" in locs and len(rows):
                same = (np.asarray(table["filenumber"])
                        == np.asarray(locs["filenumber"])[rows[0]])
                f_all, c_all = f_all[same], c_all[same]
            return K.own_frames(f_all, c_all, read, excitation)
        return K.own_frames(frame, colour, read, excitation)


def track_curve(x, y, t, curve: str, margin_nm: float, pixel_nm: float, smooth: int = 5):
    """The curve the kymograph is read along and each localization's place on
    it: ``(points, s, normals, along)``, all in nm, the points every
    `STEP_PX` pixel.  On the fitted line ``along`` is the exact projection;
    on the path, the arc length of the nearest point of the path resampled
    every twentieth of a pixel, finer than any localization's precision."""
    from .. import kymograph as K
    if curve == "path":
        points, s, normals = K.path_points(x, y, t, margin_nm, STEP_PX * pixel_nm, smooth)
        fine, fs, _ = K.path_points(x, y, t, margin_nm, pixel_nm / 20, smooth)
        return points, s, normals, K.project(x, y, fine, fs)
    points, s, normals = K.line_points(x, y, t, margin_nm, STEP_PX * pixel_nm)
    direction = points[-1] - points[0]
    direction /= np.linalg.norm(direction) or 1.0
    centre = points[0] - s[0] * direction
    return points, s, normals, (np.c_[x, y] - centre) @ direction


def across_track(x, y, points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """Each localization's signed distance across the curve, in nm: from its
    nearest curve point along that point's normal -- on the line the exact
    perpendicular offset, on the path to the step.  With ``along`` it is the
    track in its own frame, the long axis one coordinate."""
    from scipy.spatial import cKDTree
    xy = np.c_[x, y]
    _, i = cKDTree(points).query(xy)
    return np.einsum("ij,ij->i", xy - points[i], normals[i])


def kymograph_images(stack, window, points, normals, width_nm: float, pixel_nm: float,
                     readers: dict, own: dict) -> list:
    """One kymograph per colour: ``stack`` (the movie frames ``window``)
    read along the curve, ``width_nm`` either side across it one pixel apart,
    at the frame pixels ``readers[colour]`` turns nanometres into -- the
    colour's half, through the channel map -- and each row the colour's
    latest own frame (`kymograph.held`, ``own[colour]`` its parity)."""
    from .. import kymograph as K
    where = K.across_points(points, normals, width_nm, pixel_nm)
    images = []
    for c, to_frame in readers.items():
        px = to_frame(where.reshape(-1, 2)).reshape(where.shape)
        images.append(K.sample(stack, px)[K.held(window, own.get(c))])
    return images


def pick_track(ids: np.ndarray, mask: np.ndarray, wanted: int | None):
    """The rows of one track and its id: ``wanted`` among the selected rows,
    else the selected track with most rows; ``(None, None)`` when there is
    none.  An ROI of one track holds one; an ROI drawn round several gives
    its longest."""
    from ..ids import assigned
    use = mask & assigned(ids)
    if not use.any():
        return None, None
    if wanted is not None:
        rows = np.flatnonzero(use & (ids == wanted))
        return (rows, int(wanted)) if len(rows) else (None, None)
    values, counts = np.unique(ids[use], return_counts=True)
    tid = int(values[np.argmax(counts)])
    return np.flatnonzero(use & (ids == tid)), tid


def molecule_rows(ids: np.ndarray, pair_id: np.ndarray, rows: np.ndarray):
    """``(rows, pair)``: the rows of every track of the molecule ``rows``'
    track belongs to -- *Classify tracks*' ``pair_id``, which joins a track
    with those of the other colour it was found together with, as MINFLUX
    dual colour's does -- and that molecule's id; ``rows`` and None for a
    track in no molecule.  The whole table is searched, not the selection:
    an ROI of one track would otherwise show its partner only if it were
    drawn round both."""
    from ..ids import assigned
    mine = pair_id[rows]
    mine = mine[assigned(mine)]
    if not len(mine):
        return rows, None
    values, counts = np.unique(mine, return_counts=True)
    pair = int(values[np.argmax(counts)])
    return np.flatnonzero((pair_id == pair) & assigned(ids)), pair


def colour_names(locs, key: str | None, seen: list[int]) -> dict:
    """What the legend calls each colour value."""
    if key is None:
        return {c: "" for c in seen}
    return {c: f"{'channel' if key == 'camera_channel' else key} {c}" for c in seen}


def channel_colour(c: int, names: dict) -> str:
    """A colour's colour in the panels: green and magenta as in the merged
    kymograph; dark grey for a table without colours."""
    return CHANNEL_COLOURS[min(int(c), 1)] if names.get(c) else "0.25"


def kymograph_panels(kymo, colours: str) -> int:
    """How many kymographs are drawn: none without a movie, one of a single
    colour or merged, else each colour's and the merged one beside them."""
    if kymo is None:
        return 0
    k = len(kymo["images"])
    return k + 1 if colours == "side by side" and k > 1 else 1


def draw_track(figure, kymo, s, settings, x, y, t, along, colour, seen, names, speed,
               intercept, unit, across=None) -> None:
    """The kymographs (merged, or each colour's touching the merged one on a
    shared time axis), the track in its own frame
    -- along it upwards, across it sideways, so a walk is upright whatever
    its direction on the chip (x against y where ``across`` is not given) --
    and the position along the track against time, on one figure."""
    from .. import kymograph as K
    n_kymo = kymograph_panels(kymo, settings.colours)
    # the kymographs touch, sharing their time axis, which only the first
    # labels; the path and the position keep room for their own labels
    if n_kymo:
        # wspace is a share of the mean column, (n_kymo + 2) / 2 panels: about
        # 0.6 of a panel, room for the next panel's y label
        outer = figure.add_gridspec(1, 2, width_ratios=[n_kymo, 2],
                                    wspace=1.2 / (n_kymo + 2))
        first = figure.add_subplot(outer[0].subgridspec(1, n_kymo, wspace=0)[0])
        kymo_axs = [first] + [figure.add_subplot(g, sharey=first)
                              for g in list(outer[0].subgridspec(1, n_kymo, wspace=0))[1:]]
        rest = outer[1].subgridspec(1, 2, wspace=0.45)
        axs = kymo_axs + [figure.add_subplot(rest[0]), figure.add_subplot(rest[1])]
    else:
        axs = list(np.atleast_1d(figure.subplots(1, 2, gridspec_kw={"wspace": 0.45})))
    um = 1e-3
    extent = None
    if kymo is not None:
        extent = (s[0] * um, s[-1] * um, kymo["t1"], kymo["t0"])
        two = len(kymo["images"]) > 1
        pictures = []
        if n_kymo > 1 or not two:
            pictures = [(np.repeat(K.contrast(im)[..., None], 3, axis=2), c)
                        for im, c in zip(kymo["images"], kymo["read"])]
        if two:
            pictures.append((K.merged(kymo["images"]), None))
        for i, (ax, (picture, c)) in enumerate(zip(axs[:n_kymo], pictures)):
            ax.imshow(picture, aspect="auto", extent=extent, interpolation="nearest")
            ax.set_xlabel("along (µm)" if n_kymo > 1 else "along the track (µm)")
            if i == 0:
                ax.set_ylabel(f"time ({unit})")
            else:
                ax.tick_params(labelleft=False)
            if c is not None and two:
                title = names.get(c) or f"channel {c}"
            else:
                title = "merged" if two else "kymograph"
            ax.set_title(title, fontsize=8)
            if settings.marks:
                for v in seen:
                    if c is not None and v != c:
                        continue
                    m = colour == v
                    # beside the ridge, not on it, so the raw spot stays visible
                    ax.plot(along[m] * um + MARK_OFFSET_UM, t[m], "|", ms=3, mew=0.6,
                            color=MARK_COLOURS[min(int(v), 1)] if names[v]
                            else MARK_COLOURS[0])
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
    ax = axs[n_kymo]
    turned = across is not None
    h, v_ = (np.asarray(across), np.asarray(along)) if turned else (x, y)
    if len(seen) == 1:
        ax.plot(h * um, v_ * um, "-", lw=0.5, color="0.7", zorder=1)
        sc = ax.scatter(h * um, v_ * um, c=t, s=6, cmap="viridis", zorder=2)
        # a small bar inside the panel: one beside it would crowd the next
        # panel in a figure without a layout engine
        inset = ax.inset_axes([0.55, 0.92, 0.4, 0.035])
        bar = figure.colorbar(sc, cax=inset, orientation="horizontal")
        bar.set_label(f"time ({unit})", fontsize=6, labelpad=1)
        bar.ax.tick_params(labelsize=5, length=2, pad=1)
    else:
        for v in seen:
            m = colour == v
            ax.plot(h[m] * um, v_[m] * um, ".-", ms=3, lw=0.4, color=channel_colour(v, names),
                    label=names[v])
        ax.legend(fontsize=6, frameon=False)
    ax.set_aspect("equal", adjustable="datalim")
    if turned:
        ax.set_xlabel("across (µm)")
        ax.set_ylabel("along the track (µm)")
    else:
        ax.invert_yaxis()                   # y down, as the image is shown
        ax.set_xlabel("x (µm)")
        ax.set_ylabel("y (µm)")
    ax = axs[n_kymo + 1]
    for v in seen:
        m = colour == v
        ax.plot(t[m], along[m] * um, ".-", ms=3, lw=0.4, color=channel_colour(v, names),
                label=names[v] or None)
    if np.isfinite(speed):
        tt = np.array([t[0], t[-1]])
        ax.plot(tt, (speed * tt + intercept) * um, "--", lw=0.8, color="0.4",
                label=f"{speed:.0f} nm/{'s' if unit == 's' else 'frame'}")
    ax.set_xlabel(f"time ({unit})")
    ax.set_ylabel("along the track (µm)")
    ax.legend(fontsize=6, frameon=False)
