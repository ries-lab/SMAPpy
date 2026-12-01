"""*Tracking summary*: one movie's tracks as a movie with boxes round the
walkers, and as a row of numbers -- Jonas's step D of the kinesin tools,
after *Fit moving spots*.

The movie is the raw frames the table was fitted from, a split camera's two
halves put on top of each other by the bead map the localizations were
overlaid with (`raw_offset.chip_map`, as *Track view* reads them), green and
magenta, with a box round each walking track for as long as it walks: green
for one of the first colour alone, magenta of the second, white for a pair
that moves together.  It plays in the result window (`Plot.movie`,
`gui/movie_player.py`) at full quality and is written as a TIFF, an MP4 or a
GIF on request.  Its arrays are `smappy.track_summary`'s.

The numbers are one row per movie in `Result.data` -- what a batch's
``summary.csv`` collects, a column each -- with each colour's walkers'
speeds and run lengths as lists, which ``results.json`` keeps and
`track_summary.pool_batch` pools over the movies of a batch.

**Classes and pairs** are *Classify tracks*': ``track_class`` per
localization (its names in the table's ``track_classes``), which walkers
move with a partner (its region table of ``track_id``, ``dual``) and the
pairs' chance counts (``track_pairs``).  Without it a track is a walker
when *Fit moving spots*' walking test says so (the region table of
``track_id`` the fit left, else the test again with its defaults), the rest
"other", and every walker single.

Departures from SMAP's *Tracks_to_movie*: SMAP resamples the second half's
image onto the first with the transformation; here the second half is read
at the points the map sends the first half's pixels to, the inverse the
localizations were moved by, so the frames and the boxes cannot disagree.
SMAP marks the tracks' localizations in a third colour; here boxes follow
the walkers, interpolated between fits, coloured by what they are.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import layer_param, Context, FormState, Plot, Plugin, Result, param, register
from .raw_offset import TIFF_FILTER, TRANSFORM_FILTER

EXCITATION = (("auto", "auto"), ("every frame", "every frame"),
              ("alternating", "alternating"))
SHOWN = (("raw", "raw frames"), ("moving", "static layer removed"))
QUALITY = (("high", "high"), ("medium", "medium"), ("low", "small file"))
MOVIE_FILTER = "MP4 (*.mp4);;TIFF stack (*.tif);;GIF (*.gif)"
#: the fit whose region table says which tracks walk
FIT_LABEL = "Fit moving spots"
#: the classification whose region table says which walkers are dual
CLASSIFY_LABEL = "Classify tracks"
#: the colours' names in the figures, after the M5's dyes
COLOUR_NAMES = ("colour 1", "colour 2")
PANEL_COLOURS = ("#1fa31f", "#c03cc0")


@dataclass
class MovieOutputSettings:
    show: str = param("raw", label="frames", choices=SHOWN,
                      help="the camera frames as they are, or less each pixel's running "
                           "median: what moves, on black")
    box_nm: float = param(1000.0, label="box", unit="nm", min=100.0,
                          help="the side of the square round each walker")
    zoom: int = param(0, label="enlarge", min=0, max=12,
                      help="each camera pixel this many pixels wide in the movie; "
                           "auto: about 900 pixels across, even")
    fps: float = param(10.0, label="frame rate", unit="frames/s", min=0.5, max=100.0,
                       help="how fast the movie plays and is written")
    path: str = param("", label="save as", kind="save_file", file_filter=MOVIE_FILTER,
                      help="written on Run when given: .mp4, .tif (lossless) or .gif, "
                           "by the extension")
    quality: str = param("high", choices=QUALITY,
                         help="MP4: how faithful, against how large")
    stamp: bool = param(True, label="write time", help="the time on each frame, bottom left")
    scale_bar: bool = param(True, label="scale bar", help="a bar of a round length, bottom right")


@dataclass
class TrackSummarySettings:
    use_layer: str = layer_param("")
    id_column: str = param("", label="track id",
                           help="the column naming the tracks; auto: track_id, else the first "
                                "track column the table has")
    output: MovieOutputSettings = param(default_factory=MovieOutputSettings, label="movie")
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


@register("Analysis/Tracking/Tracking summary")
class TrackSummary(Plugin):
    """A movie's walkers boxed in the raw frames, green and magenta, and its
    tracks counted: per class per area and minute, dual walkers, speeds and
    run lengths per colour, the background."""

    Settings = TrackSummarySettings
    changes_locs = False
    grouping = "ungrouped"
    version = "1"

    def describe(self, ctx: Context | None, settings: TrackSummarySettings) -> FormState:
        state = FormState(active={"output.quality": settings.output.path.lower().endswith(".mp4")
                                  or not settings.output.path})
        if ctx is not None and ctx.session is not None and len(ctx.locs):
            from ..tracking.columns import track_column_choices
            state.choices["id_column"] = track_column_choices(ctx.locs)
            state.active["registration"] = "camera_channel" in ctx.locs
        return state

    def run(self, ctx: Context, settings: TrackSummarySettings) -> Result:
        from .. import kymograph as K
        from .. import track_summary as S
        from ..locs import table_pixel_sizes
        from ..metadata import table_frame_time
        from ..tracking.columns import track_column

        locs = ctx.locs
        for c in ("x_nm", "y_nm", "frame"):
            if c not in locs:
                raise ValueError(f"a tracking summary needs {c}: the table has "
                                 + ", ".join(sorted(locs.keys())))
        column = track_column(locs, settings.id_column)
        rows = np.arange(len(locs))
        if "filenumber" in locs and len(np.unique(locs["filenumber"])) > 1:
            first = np.asarray(locs["filenumber"])[0]
            rows = np.flatnonzero(np.asarray(locs["filenumber"]) == first)
            ctx.warn("tracking summary: one movie at a time -- the first file's")
        ids = np.asarray(locs[column], np.int64)[rows]
        frame = np.asarray(locs["frame"], np.int64)[rows]
        x = np.asarray(locs["x_nm"], np.float64)[rows]
        y = np.asarray(locs["y_nm"], np.float64)[rows]
        halves = "camera_channel" in locs
        key = "camera_channel" if halves else "channel" if "channel" in locs else None
        colour = (np.asarray(locs[key]).astype(np.int64)[rows] if key
                  else np.zeros(len(rows), np.int64))
        two = len(np.unique(colour)) > 1 or halves
        ft = table_frame_time(locs)
        sizes = table_pixel_sizes(locs) or (100.0, 100.0)
        px = float(np.mean(sizes))

        # --- the tracks: colour, walking, speed, partner
        tracks = track_table(ctx, locs, rows, column, ids, frame, x, y, colour, ft)
        walkers = tracks["ids"][tracks["walking"]]
        kinds = dual_kinds(tracks, region_values(ctx, locs, column, CLASSIFY_LABEL, "dual"))

        # --- the frames
        ctx.report("reading the movie")
        raw, stack, corner, rects = self._frames(ctx, settings, locs)
        colours = [0, 1] if two else [0]
        own = K.own_frames(frame, colour, colours, settings.excitation) if two else {0: None}
        pairs = S.frame_pairs(len(stack), own)
        alternating = any(p is not None for p in own.values())
        x0, y0, gw, gh = rects[0] if two else (corner[0], corner[1], stack.shape[2],
                                                stack.shape[1])
        gx, gy = np.meshgrid(np.arange(gw) + x0, np.arange(gh) + y0)
        cmap = None
        if two:
            from .raw_offset import chip_map, overlay_record
            if overlay_record(locs) is None and not settings.registration:
                raise ValueError("the two halves are not overlaid: run Fit moving spots with "
                                 "beads, or Overlay channels, or choose the channel map")
            cmap = chip_map(locs, settings, np.asarray(sizes, np.float64))
        to_frames = {0: lambda chip: chip - corner}
        if two:
            to_frames[1] = lambda chip: cmap.to_secondary(chip) - corner
            rows_, cols_ = S.overlap((gx, gy), to_frames[1], stack.shape[1:])
            gx, gy = gx[rows_, cols_], gy[rows_, cols_]
            x0, y0 = int(gx[0, 0]), int(gy[0, 0])
            gh, gw = gx.shape
        images = []
        for c in colours:
            ctx.report(f"colour {c + 1}: its frames on the first half's grid")
            images.append(S.colour_images(stack[pairs[c]], (gx, gy), to_frames[c]))
        del stack

        # --- static layer, cell, background; with *static layer removed* the
        # frames less it, in place
        cam = locs.metadata.get("camera") or {}
        statics, masks, backgrounds = [], [], []
        for c, im in enumerate(images):
            ctx.report(f"colour {c + 1}: the static layer")
            static, level, pedestal = S.static_layer(np.nan_to_num(im))
            if settings.output.show == "moving":
                im -= static                 # NaN off the frame stays NaN
            del static
            mask = S.cell_mask(pedestal, float(cam.get("offset") or 0.0))
            statics.append(level)
            masks.append(mask)
            backgrounds.append(to_photons(float(np.median(pedestal[mask])) if mask.any()
                                          else float("nan"), cam))
        frame_s = (ft / 1000.0) * (2 if alternating else 1) if ft else None

        # --- the movie
        # less the static layer, half the pixels are below 0, noise: black
        low = 50.0 if settings.output.show == "moving" else S.CONTRAST[0]
        channels = [S.scale_to_bytes(im, low) for im in images]
        del images
        mframe = S.movie_index(frame, own)
        # a co-moving pair one box, not one per colour's track
        box_ids, box_kinds = S.pair_boxes(
            ids, kinds, region_values(ctx, locs, column, CLASSIFY_LABEL, "pair"))
        boxes = S.box_paths(box_ids, mframe, x / sizes[0] - x0, y / sizes[1] - y0, box_kinds)
        o = settings.output
        movie = S.Movie(channels, boxes, pixel_nm=px,
                        zoom=o.zoom or S.auto_zoom(gw), box_nm=o.box_nm, frame_s=frame_s,
                        stamp=o.stamp, bar=o.scale_bar, fps=o.fps)

        # --- the numbers
        n_frames = len(pairs[0]) * (2 if alternating else 1)
        minutes = n_frames * ft / 60000.0 if ft else None
        data = summary_data(tracks, kinds, masks, backgrounds, minutes, px, colours, raw,
                            n_frames, locs.metadata.get("track_pairs"))
        lines = summary_lines(data, colours, alternating)
        written = None
        if o.path:
            ctx.report(f"writing {Path(o.path).name}")
            written = str(movie.write(o.path, quality=o.quality,
                                      description=f"Tracking summary of {raw.name}"))
            lines.append(f"movie written: {written}")

        busiest = movie.busiest()

        def still(ax, k=busiest):
            ax.imshow(movie.frame(k), interpolation="nearest")
            ax.set_axis_off()
            ax.set_title(f"{raw.name}, {movie.label(k)}: {len(walkers)} walkers in "
                         f"{len(movie.boxes)} boxes", fontsize=8)

        aspect = gh / max(gw, 1)
        header, rows = number_rows(data, colours)
        plots = {"table": Plot(lambda ax: draw_numbers(ax, header, rows),
                               size=(6.5, ROW_INCHES * (len(rows) + 1) + 0.2)),
                 "numbers": Plot(lambda figure: draw_summary(figure, data, colours),
                                 panels=3, size=(11, 3.4))}
        return Result(text="\n".join(lines), data=data, settings=settings,
                      plot=Plot(still, name="movie", size=(7, 7 * aspect + 0.4), movie=movie),
                      plots=plots, written=written, title=f"tracking summary of {raw.name}")

    def _frames(self, ctx, settings, locs):
        """``(path, frames, corner, rects)``: the whole raw movie (n, h, w),
        the chip pixel of its first pixel, and the halves' rectangles in chip
        pixels ``(x0, y0, w, h)``."""
        from ..io.tiff import open_stack
        from .raw_offset import find_raw, roi_corner, table_path
        raw = Path(settings.movie) if settings.movie else find_raw(locs, table_path(ctx, locs))
        if raw is None or not raw.exists():
            raise FileNotFoundError("the raw frames are not where the table says, nor near it: "
                                    "choose the movie under raw frames")
        source = open_stack(raw)
        stack = np.concatenate([np.asarray(b, np.float32) for _, b in source.frames(chunk=200)])
        h, w = stack.shape[1:]
        regions = (locs.metadata.get("channels") or {}).get("regions")
        rects = ([tuple(int(v) for v in r[:4]) for r in regions[:2]] if regions
                 else [(0, 0, w, h)])
        corner = np.asarray(roi_corner(source, [(r[0], r[1], r[0] + r[2], r[1] + r[3])
                                                for r in rects]), np.float64)
        return raw, stack, corner, rects


# ---------------------------------------------------------------------- the pieces
def region_values(ctx, locs, column: str, label: str, name: str) -> dict | None:
    """``{id: value}`` of column ``name`` of the region table ``label`` of the
    id ``column`` -- the session's, else the one the table's metadata keeps
    (a saved file read without a session) -- or None when there is none."""
    table = None
    session = getattr(ctx, "session", None)
    if session is not None:
        try:
            table = (session.id_regions.get(column) or {}).get(label)
        except Exception:           # noqa: BLE001 -- no region tables at all
            table = None
    if table is None:
        from ..region_table import RegionTable
        for doc in (locs.metadata.get("id_regions") or {}).get(column) or []:
            if isinstance(doc, dict) and doc.get("label") == label:
                table = RegionTable.from_dict(doc)
    if table is None or name not in table.values:
        return None
    return {int(float(i)): v for i, v in zip(table.ids, table.values[name]) if v is not None}


def class_names(locs) -> tuple:
    """The classes' names by code: the table's ``track_classes``, else
    *Classify tracks*' own (`track_summary.CLASSES`)."""
    from .. import track_summary as S
    named = locs.metadata.get("track_classes")
    if isinstance(named, dict):
        return tuple(str(named.get(k, named.get(str(k), k))) for k in range(len(named)))
    return tuple(str(n) for n in named) if named else S.CLASSES


def track_table(ctx, locs, rows, column, ids, frame, x, y, colour, ft) -> dict:
    """Per track: id, colour, class, walking, speed (nm/s, or nm/frame
    without a frame time), run length (nm).  The class from *Classify
    tracks*' ``track_class`` where the table has it (a walker is class 1);
    else a walker is one *Fit moving spots*' walking test passed (its region
    table, or the test again with its defaults) and the rest are "other"."""
    from .. import traces as T
    from .. import track_summary as S
    from ..ids import assigned
    use = assigned(ids)
    r = T.runs(ids, frame, use)
    xs, ys = x[r.order], y[r.order]
    t = frame[r.order] * (ft / 1000.0 if ft else 1.0)
    if "track_class" in locs:
        code = np.asarray(locs["track_class"], np.int64)[rows][r.order]
        classes = r.first(code) if len(r.ids) else np.zeros(0, np.int64)
        names = class_names(locs)
        walking = classes == S.WALKER
    else:
        known = region_values(ctx, locs, column, FIT_LABEL, "walking")
        if known is not None and all(int(i) in known for i in r.ids):
            walking = np.array([bool(known[int(i)]) for i in r.ids], bool)
        else:
            walking = np.asarray(T.walking(r, xs, ys, t), bool)
        names = ("other", "walker")
        classes = walking.astype(np.int64)
    vx, vy = T.line_velocity(r, xs, ys, t)
    return {"ids": np.asarray(r.ids, np.int64),
            "colour": r.first(colour[r.order]) if len(r.ids) else np.zeros(0, np.int64),
            "class": classes, "names": names, "walking": walking,
            "speed": np.hypot(vx, vy), "run_length": S.run_lengths(ids, x, y, r.ids),
            "clock": bool(ft)}


def dual_kinds(tracks, dual: dict | None) -> dict[int, int]:
    """Each walker's box: 0 or 1 its colour alone, 2 when ``dual`` (*Classify
    tracks*' ``dual`` per track: it moves with its partner) says so."""
    walkers = tracks["ids"][tracks["walking"]]
    colour = dict(zip(tracks["ids"].tolist(), tracks["colour"].tolist()))
    dual = dual or {}
    return {int(t): 2 if dual.get(int(t)) else int(min(colour[int(t)], 1)) for t in walkers}


def to_photons(adu: float, camera: dict) -> float:
    """A level in camera counts as photons: less the offset, times the
    conversion, over the EM gain when it is on."""
    if not np.isfinite(adu):
        return float("nan")
    conversion = float(camera.get("conversion") or 1.0)
    offset = float(camera.get("offset") or 0.0)
    gain = float(camera.get("emgain") or 1.0) if camera.get("em_on") else 1.0
    return (adu - offset) * conversion / max(gain, 1e-9)


def summary_data(tracks, kinds, masks, backgrounds, minutes, pixel_nm, colours, raw,
                 n_frames, pairs: dict | None = None) -> dict:
    """The row of one movie: per colour its cell's area, background, tracks
    per class per area and minute, walkers, dual share, speeds and run
    lengths (with their lists); the movie's frames and minutes; and the
    pairs with their chance counts (*Classify tracks*' ``track_pairs``)."""
    from .. import track_summary as S
    data = {"kind": S.KIND, "movie": raw.name, "frames": int(n_frames),
            "minutes": float(minutes) if minutes else float("nan"),
            "classes": list(tracks["names"])}
    if pairs:
        data["pairs"] = {k: float(v) for k, v in pairs.items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)}
    unit = "speeds_nm_s" if tracks["clock"] else "speeds_nm_frame"
    for c in colours:
        mine = tracks["colour"] == c
        walk = mine & tracks["walking"]
        area = float(masks[c].sum()) * (pixel_nm / 1000.0) ** 2
        counts = {name: int((mine & (tracks["class"] == k)).sum())
                  for k, name in enumerate(tracks["names"])}
        dual = sum(1 for t in tracks["ids"][walk] if kinds.get(int(t)) == 2)
        part = {"area_um2": area, "background_photons": backgrounds[c],
                "tracks": int(mine.sum()), "walkers": int(walk.sum()),
                "dual_walkers": int(dual),
                "dual_share": dual / walk.sum() if walk.sum() else float("nan"),
                **S.densities(counts, area, minutes)}
        if "stuck" in counts:
            part["stuck"] = counts["stuck"]
        speed, length = tracks["speed"][walk], tracks["run_length"][walk]
        part[unit.replace("speeds", "speed") + "_median"] = S.describe(speed)["median"]
        part["run_length_nm_median"] = S.describe(length)["median"]
        part[unit] = [float(v) for v in speed]
        part["run_lengths_nm"] = [float(v) for v in length]
        data[f"colour{c + 1}"] = part
    return data


def summary_lines(data: dict, colours, alternating: bool) -> list:
    lines = [f"{data['movie']}: {data['frames']} frames"
             + (f", {data['minutes']:.2f} min" if np.isfinite(data["minutes"]) else "")
             + (", alternating: a movie frame per pair" if alternating else "")]
    for c in colours:
        p = data[f"colour{c + 1}"]
        speed = p.get("speed_nm_s_median", p.get("speed_nm_frame_median"))
        lines.append(
            f"{COLOUR_NAMES[c] if len(colours) > 1 else 'tracks'}: cell {p['area_um2']:.0f} um^2, "
            f"background {p['background_photons']:.1f} photons/px; {p['tracks']} tracks, "
            f"{p['walkers']} walk ({p['walker_per_um2_min']:.3g} per um^2 and min), "
            + (f"{p['dual_share']:.0%} of them co-moving; "
               if len(colours) > 1 and np.isfinite(p["dual_share"]) else "")
            + f"speed {speed:.0f}, run {p['run_length_nm_median']:.0f} nm "
            "(medians)"
            + (f"; {p['stuck']} stuck" if "stuck" in p else ""))
    pairs = data.get("pairs")
    if pairs:
        lines.append(f"molecules in both colours: {pairs.get('together', 0):.0f}, "
                     f"{pairs.get('comoving', 0):.0f} co-moving; by chance (one colour shifted) "
                     f"{pairs.get('chance_together', float('nan')):.0f} and "
                     f"{pairs.get('chance_comoving', float('nan')):.0f}")
    elif len(colours) > 1:
        lines.append("dual chance unknown: the table has no pairs (Classify tracks)"
                     if "walker" in data.get("classes", ()) and "stuck" in data.get("classes", ())
                     else "no classification: walkers by Fit moving spots' test, every walker "
                          "single (run Classify tracks first)")
    return lines


def number_rows(data: dict, colours) -> tuple[list, list]:
    """``(header, rows)``: the movie's numbers as a table, a row per
    quantity and a column per colour -- the walkers, those moving with a
    partner in the other colour and their share, the stuck ones, each also
    per area and minute, and the background in the cell, the cytosolic
    haze's measure.  The pairs, which are of both colours, last, with their
    chance count."""
    names = [COLOUR_NAMES[c] if len(colours) > 1 else "tracks" for c in colours]
    parts = [data[f"colour{c + 1}"] for c in colours]

    def fmt(v, digits=3):
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return "-"
        return f"{v:.{digits}g}" if isinstance(v, float) else str(v)

    rows = [["walking tracks", *[fmt(p["walkers"]) for p in parts]],
            ["  per µm² and min", *[fmt(p.get("walker_per_um2_min")) for p in parts]]]
    if len(colours) > 1:
        # a share per colour, never a count: a colour counts its own walking
        # tracks in co-moving molecules, and the two counts differ (a partner
        # track not called a walker, a molecule's track broken in two) though
        # the molecules are the same -- they are counted once, below
        rows += [["  co-moving, share", *[fmt(p["dual_share"], 2) for p in parts]]]
    if any("stuck" in p for p in parts):
        rows += [["stuck tracks", *[fmt(p.get("stuck")) for p in parts]],
                 ["  per µm² and min", *[fmt(p.get("stuck_per_um2_min")) for p in parts]]]
    rows += [["all tracks", *[fmt(p["tracks"]) for p in parts]],
             ["background in the cell (photons/px)",
              *[fmt(p["background_photons"]) for p in parts]],
             ["cell area (µm²)", *[fmt(p["area_um2"], 4) for p in parts]]]
    pairs = data.get("pairs")
    if pairs and len(colours) > 1:
        for key, label in (("together", "molecules in both colours"),
                           ("comoving", "  co-moving")):
            if key in pairs:
                chance = pairs.get(f"chance_{key}")
                rows.append([label, fmt(int(pairs[key]))
                             + (f" (chance {int(chance)})" if chance is not None else ""),
                             *[""] * (len(colours) - 1)])
    return ["", *names], rows


#: a row of the numbers table, in inches: 9 pt text and a little air
ROW_INCHES = 0.2


def draw_numbers(ax, header: list, rows: list) -> None:
    """The numbers as a table on an empty axis, from its top.

    Each row is `ROW_INCHES` high whatever the axis: a table stretched over
    the whole axis spread its rows apart in a tall result window."""
    ax.set_axis_off()
    first = 0.5
    rest = (1.0 - first) / max(len(header) - 1, 1)
    height_in = ax.bbox.height / ax.figure.dpi if ax.bbox.height > 0 else 0.0
    share = (min(1.0, ROW_INCHES * (len(rows) + 1) / height_in) if height_in > 0 else 1.0)
    table = ax.table(cellText=rows, colLabels=header, cellLoc="right", colLoc="right",
                     colWidths=[first] + [rest] * (len(header) - 1),
                     bbox=[0, 1 - share, 1, share])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_linewidth(0.3)
        # lines between the rows only: a grid of boxes reads as a form
        cell.visible_edges = "B"
        if col == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
        if row == 0:
            cell.set_text_props(weight="bold")


def draw_summary(figure, data: dict, colours) -> None:
    """Speeds and run lengths of the walkers per colour, and the densities."""
    # room between panels for the y labels where no layout engine makes it
    axs = figure.subplots(1, 3, gridspec_kw={"wspace": 0.4})
    for c in colours:
        p = data[f"colour{c + 1}"]
        name = COLOUR_NAMES[c] if len(colours) > 1 else "walkers"
        speeds = np.asarray(p.get("speeds_nm_s", p.get("speeds_nm_frame", [])))
        for ax, v, scale in ((axs[0], speeds, 1e-3), (axs[1], np.asarray(p["run_lengths_nm"]), 1e-3)):
            v = v[np.isfinite(v)] * scale
            if len(v):
                ax.hist(v, bins=max(5, min(30, len(v) // 3)), histtype="step", lw=1.2,
                        color=PANEL_COLOURS[c] if len(colours) > 1 else "0.3",
                        label=f"{name} ({len(v)})")
    axs[0].set_xlabel("speed (µm/s)" if "speeds_nm_s" in data[f"colour{colours[0] + 1}"]
                      else "speed (µm/frame)")
    axs[1].set_xlabel("run length (µm)")
    for ax in axs[:2]:
        ax.set_ylabel("walkers")
        ax.legend(fontsize=7, frameon=False)
    ax = axs[2]
    names = [n for n in data.get("classes", ("other", "walker"))
             if any(data[f"colour{c + 1}"].get(f"{n}_per_um2_min", 0) for c in colours)
             or n == "walker"]
    width = 0.8 / len(colours)
    for j, c in enumerate(colours):
        p = data[f"colour{c + 1}"]
        ax.bar(np.arange(len(names)) + j * width, [p[f"{n}_per_um2_min"] for n in names],
               width, color=PANEL_COLOURS[c] if len(colours) > 1 else "0.4",
               label=COLOUR_NAMES[c] if len(colours) > 1 else None)
    ax.set_xticks(np.arange(len(names)) + width * (len(colours) - 1) / 2, names)
    ax.set_ylabel("tracks per µm² and minute")
    if len(colours) > 1:
        ax.legend(fontsize=7, frameon=False)
