---
version: "3"
covers: [smappy.plugins.fit_cme.CMEEvents.run, smappy.plugins.fit_cme.CMEEngine, smappy.cme.measure, smappy.cme.joint_fit, smappy.cme.refit, smappy.cme.psf_sigma, smappy.cme.track_rows, smappy.cme.extensions, smappy.cme.joins, smappy.cme.duplicates, smappy.cme.hotspot_splits, smappy.cme.gain_curve, smappy.cme.track_values, smappy.cme.cell_mask, smappy.cme.compound_tracks, smappy.simulate.cme.simulate_cme]
---

## What it does

In clathrin-mediated endocytosis (CME) a clathrin coat assembles at the
plasma membrane, grows into a pit, and leaves the membrane as a vesicle --
or falls apart early, as an *abortive* structure.  In a
[TIRF](plugin:Panels/Glossary) movie of fluorescent clathrin each event is
a spot that appears, brightens and disappears.  How long it lives and how
bright it gets is what the biology is read from.

*CME events* turns such a movie into one **track** per clathrin structure,
with its **intensity in every frame of its life** and in a few frames
**before and after** it.  The frames around a track tell whether it was
seen whole: a pit that was there before the track started, or is still
there after it ends, has no lifetime one can trust.  Its classes, lifetime
distributions and averaged traces are the next step's,
[CME analysis](plugin:Analysis/Tracking/CME analysis).

The method follows cmeAnalysis (Aguet et al. 2013,
[doi:10.1016/j.devcel.2013.06.019](https://doi.org/10.1016/j.devcel.2013.06.019)),
re-implemented from the paper, with the departures below.  It needs one
movie of one colour, its camera and frame time known, and the whole movie
in memory: the frames before a track are measured only once the track is
known.

## How it works

```figure-setup
from smappy import cme
from smappy.simulate.cme import simulate_cme, camera_of
from smappy.camera import to_photons
sim = simulate_cme(n_frames=100, shape=(80, 80), seed=3)
tr = sim["truth"]
cam = camera_of(sim["settings"])
# the peak finder stood in for by the true positions where a spot is bright
f, e = np.nonzero(tr["traces"].T > 150)
rng = np.random.default_rng(0)
x = tr["x_px"][e] + rng.normal(0, 0.1, len(e))
y = tr["y_px"][e] + rng.normal(0, 0.1, len(e))
out = cme.measure(to_photons(sim["counts"], cam), f, x, y, cme.CMEOptions(), 127.0, 2.0,
                  readvar=cam.readout_variance)
rows, v, ids = out["rows"], out["values"], out["ids"]
```

**1. Detect and link.**  The standard peak finder and free-width Gaussian
fit find the spots in every frame, with a lower cutoff (*cutoff* 1.0) than
the other fitters: a pit's first frames are dim, and what is noise is
sorted out later.  The spots are linked into tracks (*max jump*,
*memory*).

**2. The PSF's width.**  Every frame's intensity is fitted with one fixed
width, the most common width of the tracks: each track's median fitted
width, the peak of their distribution over the brighter half of the
tracks.  Wide, bright plaques do not pull it up.

**3. Every track in every frame, jointly.**  Each track has a row in every
frame from *frames around* before its first detection to as many
after its last.  Where it was detected, its position is its own (smoothed
over a few frames); in a gap it is interpolated; before and after it, held
at its first or last place.  In each frame, each row's amplitude is fitted
in a window of three sigma around it, each row with its own background, a
plane over the pixels nearest to it -- rows whose windows overlap
**together**, so two close pits share their light rather than each taking
the other's.  A spot's **significance** is
its amplitude over its standard error.

**4. Join, extend and split.**  A structure the peak finder lost for longer
than the linker's memory, though its light stayed significant, is joined
into one track again; so are two tracks on one structure (two peaks on a
large pit).  A track is extended into the significant frames next to its
first and last detection: a pit's dim beginning and last frames.  The
extension ends where the spot is at background in **two frames in a row**;
a single dim frame between significant ones stays in the track, so a
track's ends are not cut short by one noisy frame.  A gap in which the spot
drops to background, between at least five detections either side, splits
a track: two events at one place (a *hotspot*).

```figure Three simulated events measured in every frame: the truth (grey line) and the joint fit's photons, at detections (blue), in gaps (orange), in the frames the track was extended into (green) and in the frames before and after it (black).  The track starts and ends where the light does, and is at background around it.
fig.set_size_inches(7.5, 2.4)
axes = fig.subplots(1, 3)
from scipy.spatial import cKDTree
tree = cKDTree(np.c_[tr["x_px"], tr["y_px"]])
shown = 0
for i in np.argsort(-v["lifetime_s"]):
    if shown == 3:
        break
    if v["visibility"][i] != 0 or v["lifetime_s"][i] > 90:
        continue
    _, c = tree.query([v["x_px"][i], v["y_px"][i]])
    if tr["kind"][c] != 1:
        continue
    ax = axes[shown]; shown += 1
    m = rows["track"] == ids[i]
    fr, ph, me = rows["frame"][m], rows["photons"][m], rows["measured"][m]
    ax.plot(np.arange(sim["settings"].n_frames) * 2, tr["traces"][c], color="0.6", lw=1)
    for k, col in ((0, "C0"), (1, "C1"), (4, "C2"), (2, "k"), (3, "k")):
        s = me == k
        ax.plot(fr[s] * 2, ph[s], "o", ms=2.5, color=col)
    ax.set_xlim(fr.min() * 2 - 6, fr.max() * 2 + 6)
    ax.axhline(0, color="0.8", lw=0.6)
    ax.set(xlabel="time (s)", ylabel="photons" if shown == 1 else None)
fig.tight_layout()
```

**5. Brightness over the movie.**  The structures present throughout the
movie give its brightness over time: one level per structure and one factor
per frame, fitted by medians, smoothed.  It is always measured and shown;
*divide it out* divides the intensities by it.  On Jonas's movies the
structures grew brighter with the far-red laser's dose (twice as bright over
5 min at full power, unchanged without it) -- light that stalls the pits
and lets them gather clathrin, which is biology, not an artefact to remove.
So it is off by default.

**6. Each track measured.**  Its first and last frame, lifetime, its
maximum and its maximum over the first seconds, whether it is complete,
cut by the movie's start or end or present throughout, whether its
frames before and after are at background, and whether it is compound
(it starts or ends right beside another track that goes on, and light
moves between the two: a merge or a split).

**7. The cell.**  The cell is where structures appear: every significant
detection of the movie counted per pixel, smoothed over 1 µm, and the area
where that is above a tenth of its 95th percentile, holes filled.  Its
area is what *CME analysis* divides the initiations by.

## In detail

**The joint fit.**  For the rows of one frame whose windows overlap, the
model over the union of their windows is
$\sum_k A_k G_k(x, y) + b_{0j} + b_{1j} \Delta x_j + b_{2j} \Delta y_j$, with
$G_k$ a Gaussian of the fixed width integrated over the pixels of row $k$'s
window, and $j$ the row nearest to the pixel: each row has its own
background plane, over the pixels nearer to it than to any other.  In a
crowded cell at 1 s frames the overlapping windows join most of a frame
into one group (243 rows on DASC's control cell), and one plane cannot
follow the background across it.  It is linear in the amplitudes $A_k$ and
the backgrounds, solved
by least squares, then again weighted by the variance of the first
solution's model, $\max(\mu, 1) \cdot F + \sigma_r^2$ ($F$ the excess noise,
2 with EM gain; $\sigma_r^2$ the read noise in photons squared).  The
standard errors are the weighted fit's, scaled by the reduced chi-square
where it exceeds one: a cell's background is lumpy, and against the photon
noise alone most frames after a track were significant on Jonas's movies.
At empty places of a simulation, 4.4 % are significant at *significance*
0.05.  Rows closer than one sigma are one spot, fitted at their mean place,
and flagged (`overlap`) where one of them is another track's own frame.

**Significance.**  $p = 1 - \Phi(A / \sigma_A)$, one-sided.  cmeAnalysis
tests the amplitude against the residuals' scatter with a t-test; this asks
the same question with the scaled error.

**Extension and joining.**  Passes of joining and extending, until nothing
changes (at most 30).  A track's run of significant frames is read from the
frames measured beside it; where the run goes on to the last of them without
reaching background, the next pass measures four times as far on that side
(*frames around*, then 4, 16 and 64 times it, up to the movie's edge), so a
dim structure that the peak finder caught in only a few frames is followed
to its ends in a few passes.  Walking one *frames around* a pass, such
tracks on Jonas's movies (2-4 detections, alive for 150-290 frames) were
still growing when the passes ran out, and their ends were cut wherever
that happened.  Once a run ends, the frames beyond it are *frames around*
again.  A pass fits again only the groups of overlapping windows whose
rows changed, which gives the same numbers as fitting everything.

A run ends at two frames in a row that are not significant, or at a frame
whose spot is shared with another track.  A join needs the earlier track's
rows in every frame up to the later one's first detection, within *max
jump*, with no two in a row at background; or the two to overlap by up to
five frames with the later one going on after the earlier.  The later
piece must be significant at its own first detection: a piece the peak
finder found in noise beside a structure, joined to it, moved the track's
end to where there was no light.  Two tracks are one when their own rows
lie within one sigma of each other in at least half of the shorter one's
frames.

**Compound tracks.**  A track whose first detection lies within *compound
within* of another track present in that frame and the one before, or whose
last lies that near one present then and in the frame after.  The other
must also lose at least half of this track's brightness as this one starts,
or gain that much as it ends: in a crowded cell many structures start
beside another by chance (a quarter of DASC's had a neighbour within
414 nm), and place alone made a third of the tracks compound.

**The cell.**  The time median's brightness was tried first; on a crop
inside the cell it kept a quarter of it, the bright patches of membrane,
and its edge followed the pits on Jonas's movies.  Where the structures
appear needs no camera offset, and a crop without an edge comes out
whole.

**Departures from cmeAnalysis.**  Detection is SMAPpy's peak finder and
free-width fit, not cmeAnalysis' wavelet-filtered fixed-width detection; the
intensities come from the joint fixed-width fit in every frame, so detected
and undetected frames are measured alike.  Tracks are joined and extended
through significant frames, which cmeAnalysis does not do: on a real movie
(Jonas's third) a bright pit was missed for six frames and more again and
again, and every piece was "not at background".

## Parameters

### measure.buffer_frames
cmeAnalysis uses 5.  More frames give a surer verdict on whether a track
was seen whole but lose events near the movie's start and end: a complete
track needs this many frames on either side.

### measure.alpha
The same test decides a frame's spot in gaps, extensions, and the frames
before and after.  Lower it on a lumpy background if few tracks are at
background.

### detection.cutoff
1.0 by default, lower than the other fitters' 1.7: early, dim pits are
wanted, and false detections rarely link into tracks of two frames.

### gain.on
Leave it off unless the rise is known to be photophysical.  Compare movies
at different doses with it off, and read the curve in the output.

## Output

A table with one row per track and frame: `track_id`, `frame`, `x_nm`,
`y_nm` (smoothed, interpolated or held), `photons` (the joint fit's
amplitude, divided by the brightness curve when asked) and `photons_raw`,
`photons_err`, `background` (photons per pixel), `p_spot`, `significant`,
`overlap`, and `measured`: 0 detected, 1 a gap, 2 before the track, 3
after it, 4 a frame it was extended into.  An event's intensity profile is
its rows.  The tracks are a region table of `track_id` (*CME events*),
which [Segment regions](plugin:Analysis/Regions/Segment regions)' *from an
id column* turns into ROIs.

The figure shows the lifetimes of the complete tracks, each track's
maximum against its lifetime, and the brightness over the movie.  The text
says how many tracks are complete, cut and present throughout, how many
were joined, extended and split, and the brightness at the movie's end
against its start.

A good movie has most of its new tracks complete and at background before
and after.  Many tracks present throughout or "not at background" (in
*CME analysis*) point to long-lived structures, a crowded cell or a frame
rate too low for the events.

## References

* Aguet F, Antonescu CN, Mettlen M, Schmid SL, Danuser G (2013).  Advances
  in analysis of low signal-to-noise images link dynamin and AP2 to the
  functions of an endocytic checkpoint.  *Dev Cell* 26:279–291.
  [doi:10.1016/j.devcel.2013.06.019](https://doi.org/10.1016/j.devcel.2013.06.019)
  -- the buffers, categories, significance and the method this follows.
* Smith CS, Joseph N, Rieger B, Lidke KA. Fast, single-molecule localization
  that achieves theoretically minimum uncertainty. *Nature Methods* 7, 373-375
  (2010).
  [doi:10.1038/nmeth.1449](https://doi.org/10.1038/nmeth.1449)
  -- the maximum likelihood fit.
* Huang F, Hartwich TMP, Rivera-Molina FE, et al. Video-rate nanoscopy using
  sCMOS camera–specific single-molecule localization algorithms. *Nature
  Methods* 10, 653-658 (2013).
  [doi:10.1038/nmeth.2488](https://doi.org/10.1038/nmeth.2488)
  -- the camera's noise per pixel.
