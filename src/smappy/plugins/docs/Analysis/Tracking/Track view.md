---
version: "3"
covers: [smappy.plugins.track_view.TrackView.run, smappy.plugins.track_view.track_curve, smappy.plugins.track_view.kymograph_images, smappy.plugins.track_view.draw_track, smappy.plugins.track_view.pick_track, smappy.plugins.track_view.molecule_rows, smappy.plugins.track_view.across_track, smappy.kymograph.line_points, smappy.kymograph.path_points, smappy.kymograph.sample, smappy.kymograph.own_frames, smappy.kymograph.held, smappy.kymograph.merged]
---

## What it does

Shows one [track](plugin:Panels/Glossary) -- a motor walking along a
microtubule, say -- in three panels: a
[kymograph](plugin:Panels/Glossary) of the raw movie along the track, the
track's localizations in its own frame -- along it upwards, across it
sideways, coloured by time -- and their position along the track against
time.  Walking is a slope, a pause a flat stretch,
a backstep a step down; the slope of the dashed line fitted through the
positions is the track's mean speed.

The kymograph is drawn from the **raw frames**, not from the
localizations, so it shows what the camera saw: the frames in which the
motor was too dim to be fitted, a partner in the other colour, a second
motor on the same microtubule, the moment it landed and left.  It needs the
movie the table was fitted from -- found from the path the table records,
or near the table, or chosen under *raw frames*.  Without it the other two
panels are drawn and the text says why there is no kymograph.

It runs **per region**: in the ROI manager, on an ROI of one track (the
Regions tab's *shape* set to *track*, and a click on the track), it shows
that track and gives the [region table](plugin:Panels/Glossary) its number
of localizations (`n_locs`), its `duration` in seconds, its
`displacement_nm` from first to last localization, its `length_nm` along
its axis and its `speed_nm_s` from the line fit.  On the view it shows the
longest track in the selection, or the one *track* names.  It reads the
localizations, whatever the layer shows.  A track is one colour's; when
[Classify tracks](plugin:Analysis/Tracking/Classify tracks) has joined the
colours into molecules (`pair_id`), *whole molecule* shows every track of
the molecule, both colours -- an ROI of a pair, as the *Kinesin tracking*
chain makes, shows the pair, not its longest track.

Tracks come from [Link tracks](plugin:Analysis/Tracking/Link tracks), or
from *Fit moving spots*.

## How it works

```figure-setup
from smappy import kymograph as K
from smappy.plugins.track_view import (across_track, draw_track, kymograph_images, track_curve,
                                      TrackViewSettings)
from smappy.simulate import ground_truth
from smappy.simulate.camera import camera_truth, render
from smappy.simulate.settings import (AcquisitionSettings, CameraOutputSettings,
                                      ComponentSettings, MoleculeSettings, OpticsSettings,
                                      SceneSettings, StructureSettings)


def walkers(alternating):
    """Motors walking at 500 nm/s with pauses, 50 ms frames; under
    alternating excitation each carries one dye of each colour."""
    m = MoleculeSettings(motion="walking", track="plane", speed_um_s=0.5, speed_std_um_s=0.0,
                         pause_rate_s=0.5, resume_rate_s=1.0, detach_rate_s=0.0,
                         detach_paused_rate_s=0.0, sites=2, photons_1=600.0, photons_2=600.0,
                         p_colour1=0.5 if alternating else 1.0,
                         p_colour2=0.5 if alternating else 0.0,
                         bleach_frames_1=1e9, bleach_frames_2=1e9)
    s = SceneSettings(n_frames=160, frame_time_ms=50.0, field_um=8.0, background=30.0, seed=4,
                      optics=OpticsSettings(pixelsize_nm=100.0, sigma_nm=130.0),
                      acquisition=AcquisitionSettings(
                          excitation="alternating" if alternating else "simultaneous"),
                      camera=CameraOutputSettings(size_px=80, conversion=1.0, offset=0.0,
                                                  read_noise=1.0),
                      components=[ComponentSettings(name="walkers", structure=StructureSettings(
                          kind="molecules", density_um2=0.03), molecules=m)])
    truth = ground_truth(s)
    spots = camera_truth(truth)
    return render(truth).astype(np.float32), {k: np.asarray(v) for k, v in spots.columns.items()}


rng = np.random.default_rng(1)


def view(movie, spots, settings, tid):
    """What Track view draws for one simulated track, its localizations the
    true positions with 20 nm of noise; the movie is one camera, 100 nm pixels."""
    m = spots["track_id_true"] == tid
    order = np.argsort(spots["frame"][m], kind="stable")
    frame, colour = spots["frame"][m][order], spots["channel"][m][order] - 1
    x = spots["x_nm"][m][order] + rng.normal(0, 20, m.sum())
    y = spots["y_nm"][m][order] + rng.normal(0, 20, m.sum())
    t = frame * 0.05
    points, s, normals, along = track_curve(x, y, t, settings.curve, settings.margin_nm, 100.0)
    window = np.arange(movie.shape[0])
    read = sorted(set(colour.tolist()))
    own = K.own_frames(frame, colour, read)
    images = kymograph_images(movie, window, points, normals, settings.width_px * 100.0, 100.0,
                              {c: (lambda xy: xy / 100.0) for c in read}, own)
    speed, intercept = K.line_speed(t, along)
    return dict(kymo={"images": images, "read": read, "t0": 0.0, "t1": window[-1] * 0.05},
                s=s, settings=settings, x=x, y=y, t=t, along=along, colour=colour, seen=read,
                across=across_track(x, y, points, normals),
                names={c: f"channel {c}" if len(read) > 1 else "" for c in read},
                speed=speed, intercept=intercept, unit="s")


movie, spots = walkers(False)
```

**1. The curve.**  By default the kymograph is read along the track's
fitted line: the main axis of its positions (their first principal axis),
pointed the way the track moves, from *margin* before its first position
to *margin* beyond its last.  For a track that bends, *kymograph along*
set to *path* reads it along the track's own path instead: the positions
in time order, each averaged with its neighbours (*path smoothing*), the
path resampled evenly along its length and continued straight past both
ends.

**2. The kymograph.**  The movie is read every half pixel along the curve,
averaged over *width* pixels either side across it (a spot is about two
pixels wide, and a microtubule is not perfectly straight), for every frame
from *time around* before the track's first localization to as long after
its last.  Each row is a frame, each column a place along the curve.
Where the curve leaves the camera's field the kymograph is black.  With
*mark fits* each localization is ticked just to the right of where it was
fitted, so the spot itself stays visible.

**3. Along the track.**  Each localization's position along the curve --
on the line its projection onto it, on the path the length of path up to
its nearest point -- and across it, its distance from the nearest point of
the curve, on one side or the other.  The middle panel draws the track in
these two, along upwards: every track stands upright whatever its
direction on the camera, and a wobble or a step sideways -- a motor
changing protofilament, another microtubule -- reads directly.  The right
panel draws the position along against time.  A straight line through these by least
squares gives the speed; on a track with pauses this is the mean speed,
pauses included, below the walking speed.

```figure A simulated motor walking at 500 nm/s with a pause near 5.5 s, seen until it reaches the edge of the field (black, left). The pause is the vertical stretch of the kymograph and the flat in the right panel; the line fit's 420 nm/s is the mean speed with the pauses.
fig.set_size_inches(10.0, 3.0)
draw_track(fig, **view(movie, spots, TrackViewSettings(marks=True), 7))
```

**4. A curved track.**  A track that bends drifts off its fitted line: its
spot fades from the kymograph where it is farthest from the line, and the
speed read off the streak is wrong where the line meets the track at an
angle.  The path follows it.

```figure A spot moving at constant speed along a quarter circle of 1.5 µm radius. Read along the fitted line (left) the streak fades in the middle, where the arc is farthest from the line, and bends, as the line foreshortens the ends; read along the path (right) it is one even streak of constant slope.
yy, xx = np.mgrid[:50, :50]
phi = np.linspace(0, np.pi / 2, 60)
cx, cy = 10 + 15 * np.cos(phi), 10 + 15 * np.sin(phi)
arc = np.stack([200 * np.exp(-((xx - a) ** 2 + (yy - b) ** 2) / (2 * 1.3 ** 2))
                for a, b in zip(cx, cy)]) + rng.poisson(20, (60, 50, 50))
t_arc = np.arange(60) * 0.05
axs = fig.subplots(1, 2)
fig.set_size_inches(7.0, 3.0)
for ax, curve in zip(axs, ("line", "path")):
    p, s_arc, nrm, _ = track_curve(cx * 100, cy * 100, t_arc, curve, 500.0, 100.0)
    img = kymograph_images(arc, np.arange(60), p, nrm, 100.0, 100.0,
                           {None: lambda xy: xy / 100.0}, {None: None})[0]
    ax.imshow(K.contrast(img), cmap="gray", aspect="auto",
              extent=(s_arc[0] / 1000, s_arc[-1] / 1000, t_arc[-1], 0))
    ax.set_title(f"along the {'fitted line' if curve == 'line' else 'path'}", fontsize=8)
    ax.set_xlabel("along the track (µm)")
axs[0].set_ylabel("time (s)")
```

**5. Two colours.**  A two-colour movie on a split camera is fitted as
*two channels*, each localization keeping the half it was found in
(`camera_channel`), and *Overlay channels* moves the second half's
localizations onto the first with the bead
[registration](plugin:Panels/Glossary).  The kymograph then reads the
second half at the same places in the sample: the curve's points are taken
into the second half by the inverse of that registration, mirror included,
and the movie is read there -- the image itself is never resampled.  Both
colours are read whatever colour the track was found in, so the partner
the fit missed shows too.  *two colours* shows them *merged*, the first
half green and the second magenta, each scaled to its own brightness
(where both are bright the kymograph is white), or *each and merged*:
each colour's kymograph in grey and the merged one beside them, the three
touching on one time axis, so a ridge is followed across them by eye.  A
table not yet overlaid has each half in its own coordinates, and the
kymograph shows the track's own half only.  In the other panels each
colour's localizations are drawn in its colour.

**6. Alternating excitation.**  With the lasers switched on in turn
([alternating excitation](plugin:Panels/Glossary)) each colour is lit in
every other frame.  Which frames are whose is read from the localizations
of the whole file: a colour of which at least 80 % keep to the even (or
the odd) frames is alternating, and a colour too sparse to tell takes the
frames the other leaves.  In the kymograph a colour's row of an off frame
repeats its last own frame, so both colours fill every row in time order;
in the other panels each colour's localizations are at their own times.

```figure A motor carrying a dye of each colour, the two lasers alternating frame by frame on one camera: the merged kymograph is one white streak, each colour's rows from its own frames; the localizations of the two colours interleave along the track.
movie2, spots2 = walkers(True)
fig.set_size_inches(13.0, 3.2)
draw_track(fig, **view(movie2, spots2, TrackViewSettings(), 7))
```

## In detail

**The line.**  The centre $c$ is the mean of the positions and the
direction $u$ the first right singular vector of the centred positions.
$u$ is turned so that the least-squares slope of $(p_i - c) \cdot u$
against time is not negative: the speed comes out positive, a backstep is
a step down.  The curve runs over $s$ from the smallest projection less the
*margin* to the largest plus the margin, every half pixel; the normal is
$u$ turned by 90°.

**The path.**  The positions in time order are averaged with a running
mean of *path smoothing* localizations (fewer at the ends), repeated
points dropped, and resampled at even steps of arc length by linear
interpolation.  Each end is continued straight for the *margin*, in the
direction from the point a margin's length of path in (at most half the
path) to the end.  The normal at each point is the tangent, by central
differences, turned by 90°.  A localization's place along the path is the
arc length of the nearest point of the path resampled every twentieth of a
pixel.

**The sampling.**  At each curve point the frames are read at $2w + 1$
points, one pixel apart along the normal ($w$ is *width*), by bilinear
interpolation with a pixel's centre at its integer index, and averaged.
Reads off the frame are left out of the mean; a curve point with none on
the frame is shown black.  Rows are the movie frames from the track's
first frame less the *time around* (in frames, from the file's frame time;
20 frames when it is not known) to its last plus as many, cut to the
movie.

**The halves.**  The localizations' nanometres are divided by the table's
pixel size to give chip pixels; the second half's points are moved by the
inverse of the registration the table was overlaid with (or the
`_2ct.h5` under *channel map*), and the camera ROI's corner is subtracted
to give the pixels of the frame.

**Own frames.**  A colour's parity is decided from at least 8 of its
localizations, 80 % or more of them on one parity.  Of two colours, one
undecided takes the other's opposite; two on the same parity are no
alternation, and both get every frame.  *excitation* set to *every frame*
skips the vote; set to *alternating*, a colour left undecided is an error.

**Contrast.**  Each colour's kymograph is scaled between its 1st and 99.5th
percentile before it is shown, merged or alone.

## Parameters

### id_column
Leave on *auto* for `track_id` from Link tracks; choose another integer
column -- `tid`, `cluster_id` -- to view those as tracks.

### track
Only on the view: per region, the ROI's track is shown.

### curve
The fitted line is right for motors on a straight stretch of microtubule,
and is where the speed is measured most directly; the path for tracks that
bend by more than about a spot width over their length.

### smooth
Larger values make a smoother path on noisy localizations, but cut
corners on tight bends; 5 suits tracks of tens of localizations.

### margin_nm
About a spot width either side keeps the kymograph to the track itself
and shows where it landed and left; 0.5 to 1 µm shows what moves beside it
on the same microtubule too, at the cost of a busier picture.

### pad_s
A second shows whether the spot was there before the track began -- a
motor not yet fitted, or stuck before it walked.

### width_px
1 (three pixels across) suits a spot of about two pixels; 0 reads the
centre line only, sharper but noisier, and 2 or 3 keeps a spot that
wanders off a straight line.

### molecule
Off to look at one colour's track alone, when its partner in the other
colour is a chance neighbour rather than the same molecule.

### colours
*merged* alone for a narrower figure, when both colours are about as
bright; *each and merged* shows a much dimmer colour on its own scale too.

### marks
Shows which frames the fit found the spot in: gaps in the ticks where the
streak continues are frames the fit missed.

### excitation
*auto* is right for the usual alternation of two lasers frame by frame.
Set *every frame* when both lasers are on together and the vote is fooled
-- a movie whose colours happen to be fitted mostly on one parity.

### movie
Needed only when the movie has moved and is not beside the table or in a
folder of its recorded name next to it.

### registration
Needed only for a table not overlaid by *Overlay channels*, to read both
halves anyway.

## Output

The figure: the kymographs (with two colours each one's and the merged
one, touching), the
localizations along against across the track, and the position along the track against time with the line fit and its
speed.  The ROI image shows the curve the kymograph was read along.

The region table, per track: `track` (its id), `pair` (its molecule's
`pair_id` with *whole molecule*, -1 otherwise; `n_locs` and the rest are
then of the molecule's tracks together), `n_locs`, `duration` (s),
`displacement_nm` (first to last localization, straight), `length_nm` (the
spread of positions along the curve) and `speed_nm_s` (the line fit's
slope; `speed_nm_frame` when the frame time is not known).  A
`displacement_nm` much smaller than `length_nm` is a track that went and
came back; a walker's `speed_nm_s` below its walking speed is a track with
pauses.

## Differences from SMAP

The idea is SMAP's DisplaySingleTrack (Ries 2020), which draws a track's
positions along a line ROI against time and their autocorrelation, after
keeping only the longest stretch without a gap.  This plugin adds the
kymograph from the raw movie and the second colour, keeps the whole track
-- its gaps are what the kymograph is for -- and leaves the step sizes to
[Find steps](plugin:Analysis/Tracking/Find steps).

## References

* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data.  Nat Methods 17, 870--872 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
