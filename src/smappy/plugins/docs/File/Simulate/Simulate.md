---
version: "5"
covers: [smappy.plugins.simulate.Simulate.run, smappy.plugins.simulate.Simulate.describe, smappy.plugins.simulate.preset_values, smappy.plugins.simulate.component_state, smappy.simulate.scene.scene_truth, smappy.simulate.scene.active, smappy.simulate.scene.photophysics, smappy.simulate.scene.component_labels, smappy.simulate.scene.motion, smappy.simulate.structure.Structure.sample, smappy.simulate.structure._placements, smappy.simulate.kinetics.label, smappy.simulate.kinetics.blink, smappy.simulate.kinetics.off_time_for, smappy.simulate.kinetics.expected_blinks, smappy.simulate.kinetics._spread, smappy.simulate.kinetics.emission, smappy.simulate.localizations.drift_trace, smappy.simulate.localizations.localizations, smappy.simulate.localizations.mortensen, smappy.simulate.localizations.close_groups, smappy.simulate.camera.render, smappy.simulate.camera.camera_truth, smappy.simulate.camera.astigmatic_sigmas, smappy.simulate.source.write_recipe, smappy.simulate.source.dual_of, smappy.simulate.camera.split_layout, smappy.simulate.camera.psf_problem, smappy.simulate.camera.fourpi_model, smappy.simulate.camera.closed_form_fourpi, smappy.simulate.camera.cavity_phases, smappy.simulate.source.fourpi_path, smappy.fourpi.add_frames, smappy.simulate.camera.spline_for, smappy.simulate.molecules.molecule_component, smappy.simulate.molecules.make_paths, smappy.simulate.molecules.segments, smappy.simulate.molecules.mean_bound_s, smappy.simulate.molecules.walking_share, smappy.simulate.camera.background_plan, smappy.simulate.camera.lit_maps, smappy.simulate.cell.Footprint, smappy.simulate.cell.disc, smappy.simulate.camera.background_map, smappy.simulate.camera.defocused_sigma, smappy.simulate.camera.dual_transformation]
---

## What it does

To test an analysis you need data where the answer is known.  This plugin
makes such data: a **scene** of one or more **components** -- a structure
such as nuclear pores or filaments, labels spread evenly as a background or
as particles that diffuse, fiducial beads -- each labelled, blinking the way
a dye does, in a colour of its own -- or **molecules that bind, move and
leave**, as motor proteins in a cell do.  It gives the **localizations** a fit
would have produced, or the raw **camera frames** for a fitter to fit --
on one camera, or on a **split camera**, each molecule in two halves of the
chip, for the two-colour fit.

Start from a **preset**: a whole scene (nuclear pores, two-colour pores,
diffusing particles, ...) that fills every setting and puts the few that
matter most at the top, under *key parameters*.  Change those, run, and
look.  Everything else is folded below and can be changed too; the preset
then says *modified*, and *save...* keeps the scene as a preset of your own.

All outputs come from the same molecules.  With the same settings and
*seed*, the localizations and the frames describe the same fluorophores
blinking in the same frames, so a simulation looked at as localizations can
be fitted from its frames by changing only *simulate*.

Use it to:

* try the analysis plugins without a microscope (the tutorials do);
* see what a [labelling efficiency](plugin:Panels/Glossary) (also called
  degree of labelling: the fraction of target proteins that carry a detected
  label), a linkage error or a dye's blinking does to a picture or a
  measurement;
* test a fitter, a filter, a drift correction, a colour assignment or a
  tracking analysis against the [ground truth](plugin:Panels/Glossary) --
  where the molecules really were -- with
  [Ground Truth](plugin:Analysis/Measure/Ground Truth).

It is a model, not a microscope.  The spot is a Gaussian (or a measured
[PSF](plugin:Panels/Glossary), point spread function: the image one molecule
makes on the camera), the dye has one on-state and one off-state, and the
background is flat unless asked to vary.  A diffusing label of a structure
component is drawn where it is at its frame; only molecules (step 8b) are
smeared over the exposure.  What it tests is whether an analysis gets back
what was put in.

## How it works

```figure-setup
from smappy.simulate import (SimulationSettings, BlinkingSettings, LabellingSettings,
                             ground_truth, localizations, load_structure, render,
                             mortensen, jump_nm)
from smappy.simulate.kinetics import blink
from smappy.simulate.localizations import drift_trace
from smappy.simulate.scene import scene_truth
from smappy.simulate.settings import (ComponentSettings, MotionSettings,
                                      PlacementSettings, SceneSettings, StructureSettings)
settings = SimulationSettings(n_frames=5000, seed=2,
                              labelling=LabellingSettings(efficiency=0.5, linkage_nm=10))
truth = ground_truth(settings)
locs = localizations(truth)
# the structure's labels, drawn as ground_truth draws them first
labels = load_structure("demo").sample(np.random.default_rng(settings.seed))
x, y = np.asarray(locs["x_nm"]), np.asarray(locs["y_nm"])
```

**1. A preset, and its key parameters.**  A preset is a YAML file of all
the settings, shipped in `smappy/data/simulation_presets` or saved as your
own in the configuration folder (a file of yours with a shipped name wins).
Choosing one sets every setting, the ones it does not name to their
defaults, and shows the key parameters it lists -- for the pores the
labelling efficiency, the photons and the blinks; for diffusion the
diffusion coefficient, the density and the track length.  A key parameter is
the setting itself, shown a second time: editing it there edits the
component below.

**2. Components.**  The scene's components are listed under *components*;
select one to see its settings.  *+* adds a new one or one saved before
(*save...* keeps the selected one: a background, beads, a pore of your
own); untick one to leave it out.  Each component has

* **labels** of one of three kinds: *a structure* (step 3), *homogeneous* --
  labels at random over the scene's *field* at a *density*, spread over a
  *z range* -- or *beads*, at random in the field at their density;
* its own **labelling**, **photophysics** and **diffusion**;
* a **colour**, written into the localizations as `channel`, and, for a
  split camera, the **split ratio** of its photons that go to the second
  half.

**3. The structure.**  A structure is a file that says where the labels
are, in nanometres.  It is written in YAML, a plain-text format, as a list of
*elements*: single points (or a table of them), lines, circles, filled
polygons, or a grey-scale image whose brightness sets the density.  Points
are placed exactly where the file says.  The other elements are filled at a
*density* (labels per nm of line, or per nm² of area), with the number of
labels drawn at random around that density, so no two simulations are
alike.  The file can repeat the structure as *copies* over the field of
view, placed at random or on a grid, turned, tilted and jittered.  A
structure has no colour of its own: a structure in two colours is two
components.

The built-in structures are the files in `smappy/data/structures`, and each
one is also an example of the syntax:

* **demo** -- a slightly tilted ring 5 µm across, two crossing lines and a
  few scattered labels over 10 × 10 µm, in 3D.  The tutorials measure it.
  **ring** and **cross** are its two halves, the ring and the rest: the
  two colours of the preset *Ring and cross*.
* **npc** -- nuclear pore complexes labelled at Nup96: 32 labels per pore in
  two rings 50 nm apart in z, radius 53.7 nm
  ([Thevathasan et al. 2019](https://doi.org/10.1038/s41592-019-0574-9)),
  two pores per µm², each turned at random.
* **origami** -- rectangular [DNA origami](plugin:Panels/Glossary) with
  12 docking sites on a 20 nm grid, 4 × 3, one per µm², flat and turned at
  random in the plane, at least 300 nm apart: the test sample of
  [DNA-PAINT](plugin:Panels/Glossary)
  ([Schnitzbauer et al. 2017](https://doi.org/10.1038/nprot.2017.024)).  The
  preset *DNA-PAINT origami (20 nm grid)* images it as DNA-PAINT does:
  binding events about 5 frames long, some 13 per site, bright, and no
  bleaching -- the imager strands come back.
* **filaments** -- 40 straight filaments, 3 µm long, placed and turned at
  random.
* **pie** -- a resolution star after ThunderSTORM's
  ([Ovesný et al. 2014](https://doi.org/10.1093/bioinformatics/btu202)): 32
  wedges, 4 µm long, alternately labelled and empty.  The gap between two
  spokes narrows towards the centre -- a fifth of the radius, so 50 nm at
  255 nm from it -- and where the spokes merge is the resolution.  The
  labelled wedges rise in density by √2 each, from 25 to 4525 labels per
  µm², so the same picture shows where localizations start to overlap.

A new structure is a YAML file chosen with *from file*, or dropped into that
folder to become a built-in.

```figure The four built-in structures, as label positions.  The pores and filaments are copies of one element, each placed and turned anew; the pie's spokes rise in density going anticlockwise from the right.
fig.set_size_inches(7.5, 2.3)
axes = fig.subplots(1, 4, gridspec_kw={"wspace": 0.35})
for ax, name in zip(axes, ("demo", "filaments", "npc", "pie")):
    lab = load_structure(name).sample(np.random.default_rng(0))
    xy = lab.xyz
    if name == "npc":                     # a few pores, close up
        cx, cy = lab.poses["x_nm"][0], lab.poses["y_nm"][0]
        xy = xy[(abs(xy[:, 0] - cx) < 600) & (abs(xy[:, 1] - cy) < 600)]
    colour = {"color": "k"}
    ax.scatter(xy[:, 0] / 1000, xy[:, 1] / 1000, s=0.3 if name != "npc" else 2,
               linewidths=0, rasterized=True, **colour)
    if name == "npc":
        ax.set_xlim((cx - 600) / 1000, (cx + 600) / 1000)
        ax.set_ylim((cy - 600) / 1000, (cy + 600) / 1000)
    ax.set_aspect("equal"); ax.set_title(name, fontsize=9)
    ax.tick_params(labelsize=6)
axes[0].set_xlabel("x (µm)", fontsize=8)
```

**4. Where the copies go.**  A component's *placement* says where its
structure's copies are: *as the structure file says*; *set here* -- a
*number* (or a *density*) of copies over the scene's field, turned, tilted
and jittered as asked; or *where another component's are*.  The last is
what a structure labelled in two colours needs: each copy of the second
component is put exactly where a copy of the first is, turned as it is, but
with the second component's own geometry and labelling.  Two colours of one
pore, each pore at its own random place and turn, stay together.  In the
same way *photophysics as* lets a component blink as another does, so two
components of one dye cannot drift apart.

```figure Two components placed together: the pores of colour 1 set over the field, those of colour 2 placed where they are.  Close up on one pore, colour 1 drawn as rings and colour 2 as dots: the same pore in both colours, each labelled on its own (efficiency 0.6 and 0.5), so some labels carry both, some one, some neither.
fig.set_size_inches(6.5, 2.6)
first = ComponentSettings(name="NPC", channel=1, structure=StructureSettings(preset="npc"),
                          placement=PlacementSettings(mode="copies", n=40))
first.labelling.efficiency = 0.6
second = ComponentSettings(name="second", channel=2, structure=StructureSettings(preset="npc"),
                           placement=PlacementSettings(mode="same", same_as="NPC"))
second.labelling.efficiency = 0.5
two = scene_truth(SceneSettings(n_frames=200, seed=3, components=[first, second]))
fl = two.fluorophores
whole, near = fig.subplots(1, 2)
for k, colour in ((1, "#d62728"), (2, "#1f77b4")):
    pick = fl.channel == k
    whole.scatter(fl.xyz[pick, 0] / 1000, fl.xyz[pick, 1] / 1000, s=1, color=colour,
                  linewidths=0)
cx, cy = two.poses["NPC"]["x_nm"][0], two.poses["NPC"]["y_nm"][0]
for k, style in ((1, dict(s=70, facecolors="none", edgecolors="#d62728", linewidths=1.2)),
                 (2, dict(s=14, color="#1f77b4", linewidths=0))):
    pick = (fl.channel == k) & (abs(fl.xyz[:, 0] - cx) < 150) & (abs(fl.xyz[:, 1] - cy) < 150)
    near.scatter(fl.xyz[pick, 0] - cx, fl.xyz[pick, 1] - cy, label=f"colour {k}", **style)
whole.set_aspect("equal"); near.set_aspect("equal")
whole.set_xlabel("x (µm)", fontsize=8); near.set_xlabel("x - pore centre (nm)", fontsize=8)
near.legend(fontsize=7, frameon=False)
for ax in (whole, near):
    ax.tick_params(labelsize=7)
```

**5. Labelling.**  Not every label carries a fluorophore.  Each one does
with the *labelling efficiency*, and then carries one fluorophore -- or
another fixed number, or a random (Poisson) number around it.  A fluorophore
does not sit exactly on its label: an antibody or a linker holds it a few
nanometres away.  This *linkage error* comes in two kinds.  A *fixed* one
moves the fluorophore once, and all its blinks share the offset.  A *free*
one is drawn anew for every blink, as for a dye that turns on a flexible
linker.

**6. Photophysics.**  Each fluorophore switches between a dark state and a
bright state.  It stays dark for a random time (on average the *off time*)
and bright for a random time (on average the *on time*), and after each blink
it bleaches for good with the *bleaching probability*.  The same model serves
STORM, PALM and PAINT; PAINT is a long off time.  Switching happens at any
moment, not only at frame boundaries, so the first and last frames of a blink
are dimmer than the ones in between.  A bead is *always on*: one emission
from the first frame to the last, never bleached, its *photons per blink*
then per frame.

Nobody knows the off time of a dye, but one knows roughly how often a
molecule comes back in an experiment.  So the plugin asks for *blinks*, the
mean number of blinks per fluorophore **within the measurement**, and works
out the off time that gives it.  A fluorophore cannot blink more often than
$1/p$ times on average, $p$ the bleaching probability, and a request for more
is refused.

In a real dSTORM experiment one raises the activation as the dye bleaches,
to keep the number of molecules per frame steady.  The default *activation*,
*constant*, does the same: the blinks come out spread evenly over the
measurement.  *Decaying* keeps the rate fixed, so the blinks thin out as the fluorophores
bleach -- the more so, the higher the bleaching probability.
*Every blink until bleached* is SMAP's "Dye" model: every fluorophore shows
all its blinks, however long the measurement, spread evenly.  With one
blink each and a long on time it is a tracking experiment's fluorophore: on
once, for a track, then bleached.

```figure Left: the blinks of 30 fluorophores over the measurement (default settings, 5000 frames): each row one fluorophore, each tick a blink.  Right: how many of 5000 fluorophores are on per frame, for the three choices of *activation*, with a bleaching probability of 0.3 and 2.5 blinks: *decaying* thins out as the fluorophores bleach, the other two stay flat.
rng = np.random.default_rng(4)
fig.set_size_inches(7.5, 2.6)
left, right = fig.subplots(1, 2)
b = blink(30, 5000, BlinkingSettings(), rng)
left.scatter(b.start, b.owner, marker="|", s=40, color="k", lw=1)
left.set_xlim(0, 5000); left.set_ylim(-1, 30)
left.set_xlabel("frame", fontsize=8); left.set_ylabel("fluorophore", fontsize=8)
bins = np.linspace(0, 5000, 26)
for activation, color in (("constant", "#1f77b4"), ("decay", "#d62728"), ("all", "#2ca02c")):
    b = blink(5000, 5000, BlinkingSettings(activation=activation, bleaching=0.3,
                                           blinks=2.5), rng)
    on = np.histogram(b.start, bins)[0] * BlinkingSettings().on_time / np.diff(bins)
    right.step(bins[:-1], on, where="post", color=color, label=activation)
right.set_xlabel("frame", fontsize=8); right.set_ylabel("on per frame", fontsize=8)
right.legend(fontsize=7, frameon=False); right.set_ylim(0, None)
for ax in (left, right):
    ax.tick_params(labelsize=7)
```

**7. Photons.**  Each blink gets a total number of photons, drawn at random
around *photons per blink* with a spread of *std*.  The fluorophore emits
them at a steady rate while it is on, so each frame gets the share of the
time it was on in it.

**8. Diffusion**, if a component's *diffusion* is ticked: each of its labels
takes a random step every frame, larger the larger the diffusion
coefficient *D*, in 3D, or in the plane (a membrane) with *in z too*
unticked.  With a *second
state*, a label spends that fraction of the time diffusing with the second
state's coefficient instead; with *switching* above 0 it changes state as
it goes.  The table then carries what the tracking tools read as the truth:
`track_id_true`, which particle a localization belongs to, and `state_true`,
the state it was in.  The form says how far a particle jumps in a frame and
how far apart the particles on in a frame are, which is what
[Link tracks](plugin:Analysis/Tracking/Link tracks) is set by.

```figure Particles of the *Two-state diffusion* kind: 60 % of the time at D = 0.8 µm²/s and 40 % at 0.02 µm²/s, switching rarely.  Left, the tracks coloured by state: the slow parts stay put, the fast ones roam.  Right, the jumps between consecutive frames in each state, against what D and the precision give (lines): the simulation gives what was asked.
fig.set_size_inches(8, 3.4)
moving = ComponentSettings(
    name="particles", structure=StructureSettings(kind="homogeneous", density_um2=3.0),
    blinking=BlinkingSettings(activation="all", blinks=1, on_time=40, photons=60000,
                              photons_std=0),
    motion=MotionSettings(diffusion=True, d_um2_s=0.8, slow_fraction=0.4, d2_um2_s=0.02,
                          switch_probability=0.02))
tracks = localizations(scene_truth(SceneSettings(n_frames=400, seed=3, field_um=8.0,
                                                 background=5.0, components=[moving])))
tx, ty = np.asarray(tracks["x_nm"], float), np.asarray(tracks["y_nm"], float)
tframe, tid = np.asarray(tracks["frame"]), np.asarray(tracks["track_id_true"])
tstate = np.asarray(tracks["state_true"])
order = np.lexsort((tframe, tid))
step = (tid[order][1:] == tid[order][:-1]) & (np.diff(tframe[order]) == 1)
jumps = np.hypot(np.diff(tx[order]), np.diff(ty[order]))[step]
jump_state = tstate[order][:-1][step]
precision = float(np.median(tracks["xy_err_nm"]))
left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.2]})
for k, colour in ((0, "C0"), (1, "C3")):
    pick = tstate == k
    left.scatter(tx[pick] / 1000, ty[pick] / 1000, s=1, c=colour, linewidths=0)
left.set_aspect("equal"); left.set_xlabel("x (µm)", fontsize=8)
r = np.linspace(0, 400, 200)
for k, (d, colour) in enumerate(((0.8, "C0"), (0.02, "C3"))):
    right.hist(jumps[jump_state == k], bins=np.linspace(0, 400, 41), density=True,
               color=colour, alpha=0.4, label=f"D = {d} µm²/s")
    s2 = jump_nm(d, 10.0) ** 2 / 2 + 2 * precision ** 2      # per axis
    right.plot(r, r / s2 * np.exp(-r ** 2 / (2 * s2)), color=colour)
right.set_xlabel("jump between consecutive frames (nm)", fontsize=8)
right.set_yticks([]); right.legend(fontsize=7, frameon=False)
for ax in (left, right):
    ax.tick_params(labelsize=7)
```

**8b. Molecules that bind, move and leave**, a component whose *labels* are
*molecules*: what a widefield movie of motor proteins in a cell shows, the
benchmark for tracking them (the preset *Kinesin tracking (two colours)*).
Such a component is one class of molecules, set in its *molecules* part
instead of labelling, photophysics and motion:

* *density* molecules are bound in a frame on average.  Those bound at the
  start are there in frame 0; the others land at a steady rate, so the
  number stays the same.  A molecule lands at a point drawn evenly along the
  cell's *filaments* (microtubules) or *tubes* (endoplasmic reticulum), or
  anywhere on the membrane at the coverslip;
* *motion* says what it does while bound.  A *walking* molecule moves along
  its track at a *speed* of its own (*std* between molecules), toward the end
  the track grew to, pauses -- it is then *stuck* -- at the *pause rate* and
  walks on at the *resume rate*.  The speeds are a gamma distribution, so
  none is negative and few crawl.  At its track's end it waits there, stuck.
  A *stuck* molecule stays put; a *diffusing* one wanders with *D* along its
  track or on the membrane; a *cytosolic* one diffuses through the whole cell
  in 3D, the haze of fast molecules that never make a clean spot;
* it leaves at *detachment* (per second) while walking or diffusing and at
  *detachment, stuck* while paused or stuck: two rates, since they need not
  be equal;
* each molecule has *label sites* (2 for a dimer), each carrying colour 1's
  dye with *colour 1 per site*, colour 2's with *colour 2 per site*, else
  none.  With a low labelling most molecules show one colour, some both, and
  those with none are not drawn.  Each dye has *photons* per frame of its
  colour and bleaches after a random number of the frames it was excited in
  (*bleaching*, the mean).  Two dyes of one colour are one spot twice as
  bright, until one bleaches;
* every molecule is followed through the exposure in *blur steps*, and its
  spot drawn at each step it was bound in, so a fast one is a smear and one
  that lands mid-frame is dimmer -- [motion blur](plugin:Panels/Glossary).

The truth is kept per localization: `track_id_true` (the molecule, the same
in both colours), `state_true` (0 walking, 1 stuck, 2 diffusing, 3
cytosolic), `channel` (the dye's colour) and `n_dye1_true`, `n_dye2_true`
(the molecule's dyes).  The form says for each class how far it moves in a
frame and how long it stays.

```figure Molecules in an 8 µm field: walkers that pause (blue while walking, red while paused) and stuck molecules on the filaments (black), slow diffusers on the tubes (green).  Right, the walkers' true speed from frame to frame while walking, against the speeds they were drawn from, a gamma distribution of 0.6 ± 0.2 µm/s (line): the simulation gives what was asked.
fig.set_size_inches(8, 3.4)
from smappy.simulate.molecules import STATES
from smappy.simulate.settings import CellSettings, MoleculeSettings
def kind(name, density, **values):
    return ComponentSettings(name=name, structure=StructureSettings(kind="molecules",
                                                                    density_um2=density),
                             molecules=MoleculeSettings(sites=1, p_colour1=1.0, p_colour2=0.0,
                                                        bleach_frames_1=1e9, **values))
cell_scene = SceneSettings(n_frames=400, seed=4, field_um=8.0, frame_time_ms=50.0,
                           cell=CellSettings(filaments=6, tubes=12),
                           components=[kind("walkers", 0.15, motion="walking",
                                            speed_um_s=0.6, speed_std_um_s=0.2),
                                       kind("stuck", 0.1, motion="stuck"),
                                       kind("diffusing", 0.1, motion="diffusing",
                                            track="tubes", d_um2_s=0.05)])
cell_truth = scene_truth(cell_scene)
mxy = cell_truth.positions()[:, :2] / 1000
mstate, mtrack, mframe = cell_truth.state, cell_truth.track_id, cell_truth.emission.frame
left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.2]})
for curve in cell_truth.paths["filaments"]:
    left.plot(curve[:, 0] / 1000, curve[:, 1] / 1000, color="0.85", lw=0.6)
comp = cell_truth.fluorophores.component[cell_truth.emission.owner]
for c_, st_, colour, size in ((0, 0, "C0", 1), (0, 1, "C3", 6), (1, 1, "k", 6),
                              (2, 2, "C2", 1)):
    pick = (comp == c_) & (mstate == st_)
    left.scatter(mxy[pick, 0], mxy[pick, 1], s=size, c=colour, linewidths=0)
left.set_xlim(0, 8); left.set_ylim(0, 8)
left.set_aspect("equal"); left.set_xlabel("x (µm)", fontsize=8)
order = np.lexsort((mframe, mtrack))
o_xy, o_t, o_f, o_s = mxy[order], mtrack[order], mframe[order], mstate[order]
walk = (o_t[1:] == o_t[:-1]) & (np.diff(o_f) == 1) & (o_s[1:] == 0) & (o_s[:-1] == 0) \
    & (comp[order][1:] == 0)
speeds = np.hypot(*np.diff(o_xy, axis=0)[walk].T) / 0.05
right.hist(speeds, bins=np.linspace(0, 1.2, 49), color="C0", alpha=0.6, density=True)
from scipy.stats import gamma
v = np.linspace(0, 1.2, 200)
right.plot(v, gamma.pdf(v, 9.0, scale=0.6 / 9.0), "k", lw=0.8)      # shape (0.6 / 0.2)^2
right.set_xlabel("speed between frames while walking (µm/s)", fontsize=8)
right.set_yticks([])
for ax in (left, right):
    ax.tick_params(labelsize=7)
```

**9. Drift**, if *add drift* is ticked: the whole sample moves along a slow
random path over the measurement, so every localization and every spot is
off by where the sample was in its frame.

**10a. Localizations.**  For each frame a fluorophore was on in, the number
of photons detected is drawn around what it emitted (Poisson).  Below the
*detection limit* there is no localization.  The rest are placed at the true
position plus a random error whose size is the **localization precision** a
good fit would reach -- how precisely a spot of that many photons, on that
background, can be located.  The same precision is written into the table
as `xy_err_nm`, so the reported error is honest: a plugin that checks
precision against the data should find them equal.  Two fluorophores on in
the same frame closer than the *separation* would be one spot to a fitter;
by default both are removed (*close emitters*).

```figure What a simulation of the demo gives, close up on the ring.  Left: the labels (grey) and the fluorophores (black), at a labelling efficiency of 0.5 and a fixed linkage error of 10 nm: half the labels are empty, and a fluorophore sits near its label rather than on it.  Middle: the localizations, a cloud around each fluorophore.  Right: the error of each localization over the precision it reports, for those above 200 photons; it follows the standard normal (line), as an honest precision must.
fig.set_size_inches(7.5, 2.6)
a, b, c = fig.subplots(1, 3)
box = lambda xy: (xy[:, 0] > 2300) & (xy[:, 0] < 3300) & (xy[:, 1] > 3800) & (xy[:, 1] < 4800)
lab = labels.xyz[box(labels.xyz)]
fl = truth.fluorophores.xyz[box(truth.fluorophores.xyz)]
a.scatter(lab[:, 0], lab[:, 1], s=14, color="0.75", linewidths=0)
a.scatter(fl[:, 0], fl[:, 1], s=2, color="k", linewidths=0)
inside = box(np.column_stack([x, y]))
b.scatter(x[inside], y[inside], s=1, color="#d62728", linewidths=0, alpha=0.6)
for ax, title in ((a, "labels, fluorophores"), (b, "localizations")):
    ax.set_xlim(2300, 3300); ax.set_ylim(3800, 4800); ax.set_aspect("equal")
    ax.set_title(title, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
bright = np.asarray(locs["photons"]) > 200
true = truth.fluorophores.xyz[np.asarray(locs["emitter"])]
pull = ((x - true[:, 0]) / np.asarray(locs["xy_err_nm"]))[bright]
c.hist(pull, bins=np.linspace(-4, 4, 41), density=True, color="0.6")
t = np.linspace(-4, 4, 200)
c.plot(t, np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi), color="k")
c.set_xlabel("error / xy_err_nm, x", fontsize=8); c.tick_params(labelsize=7)
c.set_title(f"std {pull.std():.2f}", fontsize=9)
```

**10b. Camera frames.**  Here every spot is drawn onto a camera: the
fluorophore's photons spread over the pixels as a Gaussian of the *PSF
sigma* (astigmatic, whose shape changes with z, if *astigmatic* is ticked,
or a measured PSF from a *PSF calibration*), on the *background*, with the
camera's shot noise, read noise and gain.  Nothing is removed, however dim
or crowded: sorting that out is the fitter's job.  With *split camera*
ticked the frames have two halves, one above the other: each molecule in
both, its component's *split ratio* of the photons in the lower half, which
is placed by a known transformation (a slight turn, scale and shift) and
sees a PSF of its own (*second half's PSF*).  Which colour a molecule is
shows only in how its light splits -- what the two-colour fitters and
[Assign colours](plugin:Analysis/After fit/Assign colours) measure.
With a dual-colour *PSF calibration* (made by PSF calibration in Dual
colour mode) the split camera is that calibration's instead: its frame and
halves, side by side or one above the other, its two measured PSFs, and
the second half placed by its registration, mirror included -- each spot
where and as the two-colour spline fit's model puts it.  A one-camera
calibration with a split camera, or a dual-colour one without, is refused
with a line under the form.

With *4Pi* ticked the camera is a 4Pi microscope's: four phase images side
by side, each molecule in all four.  How its light divides between them
follows its z through the interference, and the cavity's phase, which
drifts at *cavity drift* (0.04 rad/s, as Liu and Huang measured).  With a
4Pi model as the *PSF calibration* (made by PSF calibration in the 4Pi
mode) the frames are drawn with that model, its channels where its layout
puts them and mapped by its registration.  Without one they are drawn with
a closed-form model: an elliptical Gaussian envelope of the *PSF sigma*, a
fringe of 260 nm, four channels of the frame's *size* each.  Tick
*astigmatic* for it, or the envelope cannot tell z from −z.  The preset
*4Pi pores (Nup96)* is such a scene.

The frames are not written out as images.  The plugin saves the
*simulation file*, `*.sim.yaml`, which is the recipe -- these settings and
the seed -- a few hundred bytes instead of hundreds of megabytes.  It is
shown among the key parameters while the output is camera frames; left
empty, the recipe is named after the preset, in the folder last opened.
Open it in a fitter as its file, as you would open a TIFF.  *Fit this*
under the form does both at once, without Run: it writes the recipe from
the settings as they are and opens it in the Localize tab's open fitter
(or Gaussian 2D); drawn with a *PSF calibration*, in Spline 3D with that
calibration filled in; for a split camera in Gaussian 2D 2C, or with a
dual-colour calibration in Spline 3D 2C with that calibration; for a 4Pi
camera in [Spline 4Pi](plugin:Localize/Spline 4Pi), its model filled in
(the closed-form one written beside the recipe as `<name>_4pi.h5`) with
the registration it was drawn with.  Astigmatic
Gaussian frames on one camera go to Gaussian 2D with *elliptical* ticked,
and its *after the fit* runs
[Astigmatic z](plugin:Analysis/After fit/Astigmatic z), which turns the two
widths into z, on the simulator's own curves, typed in.  Run and *Fit
this* always write the current settings over whatever file is there, so
what is fitted is never what an earlier run left.  The frames are drawn as the fitter reads them, identically
every time, and the fitter takes the camera's pixel size, conversion and
offset from it.  Tick *also write a TIFF* for other software.

**Two colours, straight into the two-colour fit.**  The simulation knows
the map between the split camera's halves exactly, so beside the recipe it
writes it as a transformation file, `<name>_2ct.h5`, the kind a two-colour
fitter reads.  A two-colour fitter given the recipe as its file takes that
transformation without being asked, instead of measuring it from the movie.
A dual-colour calibration carries its own registration, so then no such
file is written and Spline 3D 2C takes the calibration.
So two-colour pores as frames are: the preset *Two-colour pores*, *simulate*
set to *camera frames*, *split camera* ticked, *Fit this*, Run -- and
the fit assigns each localization its colour by how its light split, which
the table's truth (`channel`) can check.  While a scene in two colours is
simulated as camera frames, *split camera* is among the key parameters at
the top, and until it is ticked a line under the form says that the colours
are drawn on one camera as one: such frames go to a one-colour fitter,
which cannot tell them apart.

**The acquisition and the cell.**  Under *acquisition*, *excitation*
*alternating* lights one colour per frame in the *order* given ("1 2":
colour 1 in frame 0, colour 2 in frame 1, and so on), as a microscope that
switches its lasers does; a dye is then seen, and bleaches, only in its own
laser's frames, and a structure component of that colour is seen only then
too.  *illumination* says which dyes are lit: *widefield* lights the whole
cell from the first frame, so a dye bleaches whether or not its molecule is
bound, and one that lands late may come with its dyes already bleached in
the cytosol -- the labelling, and the share of dual-coloured molecules,
falls over the movie, at a rate the movie's overall fading shows.  *TIRF or
HILO* lights only what is near the coverslip, here the bound molecules: the
pool in the cell stays fresh and so does the labelling of those that land.  Each colour has its own background: the scene's *background* is colour
1's, *background, colour 2* the other's.  On a split camera each lies in its
colour's half, and with alternating excitation only while its laser is on.
*background varies by* makes the background uneven over the field, the same
in both colours, patches of about *over* across -- a cell of uneven height
and density.  A widefield microscope lights a disc of the sample, its field stop:
*lit disc, colour 1* and *lit disc, colour 2* are their radii about the field's
centre (each laser's may differ), the rim blurred over *disc edge*.
Nothing outside a colour's disc is excited -- no molecule there shines, and
the cell's background is not lit.  Under *cell*, a *cell radius* gives the
cell an outline, a circle wandering in a few smooth lobes (*roughness*):
molecules live only inside it, filaments and tubes end at its edge, and
its background is only there.  Outside the cell or the disc a colour's half
shows *outside*, the stray light leaking past the field stop, and while
another colour's laser is on, *other laser*, that laser's glow through the
filter.  *background fades over* lets the cell's background fade as its
laser lights it, autofluorescence and unbound dye bleaching.  On a split camera *halves* may be *side by side, mirrored*:
the left half the main one, the right a mirror image of it in x, as M5's
splitter makes them; the map written beside the recipe carries the mirror.
Colour 1's dye sends its light to the main half and colour 2's to the
other (the *split ratio* under the molecules part, for bleed-through).
Under *cell*, the cell is a slab above the coverslip, *thickness* thick, with
the *coverslip* at its place below the focal plane.  Its filaments and tubes
lie nearly flat at a height up to *filaments up to* and *tubes up to*, a few
degrees tilted (*tilt*).  With *out of focus* ticked under *optics* a spot
widens away from the focal plane -- a molecule 400 nm from it is 1.4 times as
wide and half as bright at its peak -- which is what makes most of the
cytosolic haze a diffuse glow, even for a 2D fit.

```figure Three frames of the same simulation as camera frames (counts), with the true positions of the spots on in each marked.  Some are dim -- the start or end of a blink -- and some overlap; all are drawn.
fig.set_size_inches(7.5, 2.6)
axes = fig.subplots(1, 3)
em = truth.emission
counts = np.bincount(em.frame, minlength=settings.n_frames)
third = settings.n_frames // 3                # the busiest frame of each third
busy = [k * third + int(np.argmax(counts[k * third:(k + 1) * third])) for k in range(3)]
px = truth.positions() / settings.optics.pixelsize_nm
for ax, f in zip(axes, busy):
    frame = render(truth, int(f), int(f) + 1)[0]
    ax.imshow(frame, cmap="gray", origin="lower")
    on = em.frame == f
    ax.scatter(px[on, 0], px[on, 1], s=60, facecolors="none", edgecolors="#ff7f0e", lw=0.8)
    ax.set_title(f"frame {f}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
```

## In detail

**A scene.**  The components switched on are simulated one after another
from one random generator, each through the stages above -- labels,
labelling, blinking, the free linkage error, the emission frame by frame,
then its diffusion -- and their emissions are merged and sorted by frame.
The drift is drawn last.  A scene of one component draws exactly the numbers
a single structure always drew.  A component placed *where another's are*
comes after it whatever the list's order.  A link to a component that is
not in the scene or is switched off, two components of one name, or links
that go round in a circle are refused, naming them.


**Molecules.**  For a class bound for $T$ seconds on average, molecules
land at the rate $\rho A / T$ ($\rho$ the *density*, $A$ the field's area),
which keeps $\rho A$ bound.  A walker lands walking and leaves walking at
$k_w$ (*detachment*), paused at $k_s$ (*detachment, stuck*), pauses at $a$
and resumes at $b$; its mean time bound $T_w$ solves
$T_w (a + k_w) - a T_s = 1$ and $T_s (b + k_s) - b T_w = 1$, and those bound at
the start are walking with the share of its life it walks.  A walker's
states are drawn in continuous time (an exponential time in each, then the
next state or detachment in proportion to their rates) and its position
follows from the time it has walked.  Diffusion steps are Gaussian with
variance $2 D \Delta t$ per axis and blur step $\Delta t$, reflected at a
track's ends and at the coverslip and the cell's top.  Within an exposure
$\tau$ a diffusing molecule wanders about its own mean by $D \tau / 3$ per
axis; where that is less than a quarter of its spot's variance (out of focus,
usually) the spot is drawn once, widened by that variance, rather than step
by step.  The position written as the truth is the mean over the steps it
was bound in, which is what a fit of the smear finds.  A dye bleaches after
a geometric number of excited frames of mean *bleaching*; its photons per
frame are a gamma draw of spread *spread* about *photons*, times the share
of the frame it was bound.  Tracks are worm-like chains in the plane, their
direction turning by a Gaussian angle of variance $s / L_p$ per step $s$ of
50 nm ($L_p$ the *persistence*), run 2 µm beyond the field so walkers leave
it rather than stopping at its edge.

**The cell and the lit discs.**  The outline's radius is
$R \left(1 + \sum_k a_k \cos(k \theta + \phi_k)\right)$ for $k$ = 2 to 5,
the $a_k$ Gaussian with a spread falling as $1/k$, scaled so the radius
wanders by *roughness* times $R$ (its standard deviation over $\theta$),
drawn from the seed alone so the background and the molecules see one cell;
a pixel on the outline is lit by the share of it inside.  A molecule's
*density* is then per µm² of the cell.  A point at distance $d$ from the
centre gets $\frac{1}{2} \mathrm{erfc}\left(\frac{d - r}{\sqrt{2} w}\right)$
of its laser, $r$ the lit disc's radius and $w$ the *disc edge*; a dye's
photons in a frame are multiplied by it.  A colour's half in its own frames is
$o + (b - o)\, e^{-n / F} M$: $o$ its *outside*, $b$ its background, $n$ the
frames its laser has lit so far, $F$ the *background fades over* (no fading
at 0) and $M$ the map of the lit cell -- outline, disc and varying
background multiplied, from 0 to 1.  In another laser's frames it is its
*other laser* level, flat.  A molecule with a *size* $s$ is drawn as a
Gaussian of variance $\sigma^2 + s^2$, its sizes log-normal about *size*
with *spread*.

**The background, and out of focus.**  The varying background is white
noise blurred by a Gaussian of *over*, scaled to unit spread $f$, and made
$e^{v f - v^2 / 2}$ with $v$ the *background varies by*: positive, with
mean 1.  It is drawn on the main half's pixels and read in the other half
through the map between them.  Out of focus a spot's width is
$\sigma(z) = \sigma_0 \sqrt{1 + (z / d)^2}$, $d$ the *focal depth* (400 nm by
default, close to an oil objective's for a far-red dye).

**Sampling a structure.**  A line of length $L$ gets a Poisson number of
labels with mean $\rho L$, uniform along it; a circle of radius $r$ gets
$2\pi r \rho$ on average; a polygon of area $A$ gets $\rho A$, uniform inside
it, spread evenly over its `z` range; an image pixel of brightness $g$
(scaled so the brightest pixel is 1) gets $\rho\, g\, a^2$ for an image pixel
of side $a$.  Every element can be blurred by its `width`, a Gaussian per
axis.  Explicit points are the same in every copy, the sampled elements are
drawn afresh for each.  Copies are placed uniformly in the `field` (with a
`min_distance` between them, if given) or on a grid, turned in the plane
(`rotation: random`) or in 3D (`random_3d`), tilted by up to `tilt` degrees,
and moved by up to `jitter` nm.  Each copy's position and turn are kept with
the table, in `metadata["copies"]`, by its number in the `copy` attribute, as
angles $\alpha, \beta, \gamma$ with the rotation
$R = R_z(\alpha)\, R_y(\beta)\, R_z(\gamma)$.

**Diffusion.**  Per axis a step is Gaussian with variance $2 D t$, $t$ the
*frame time*, with the state the label had in the frame before: the state
holds over the interval.  Only the frames a fluorophore emits in are needed.
With one state each, the step between two of them $k$ frames apart is one
Gaussian of variance $2 D t k$.  With two states and *switching*, the frames
between are walked one by one: in each, with the probability *switching*,
the state is drawn again from the two fractions -- possibly the same one --
so the fractions are exactly the time spent in each state.  A label starts
in a state drawn from the fractions.  The root-mean-square jump in one frame
is $\sqrt{2 d D t}$ in $d$ dimensions; the form shows it with the mean
distance between nearest neighbours, $1 / (2 \sqrt{\rho})$, $\rho$ the
labels on per µm² in a frame (the density times the labelling efficiency
times the fraction of frames a fluorophore is on).

**The off time from the number of blinks.**  A fluorophore blinks $G$ times
before it bleaches, geometric with $P(G \geq k) = (1-p)^{k-1}$.  Within a
measurement of $T$ frames an unbleached one would be activated $K$ times,
Poisson with mean $T / (t_\mathrm{off} + t_\mathrm{on})$.  It shows
$\min(G, K)$ blinks, whose mean is

$$E = \sum_{k \geq 1} (1-p)^{k-1}\, P(K \geq k) .$$

$E$ falls as the off time grows, and the plugin finds the $t_\mathrm{off}$
that makes $E$ equal to *blinks* by bisection.  With the bleaching
probability of 0.1 and 3 blinks wanted over 20 000 frames, the off time
comes out at about 5600 frames.  Setting *off time* directly overrides the
calculation.

**Spreading the blinks.**  With *constant* activation the blinks are first
drawn at the fixed rate, then their start times are mapped, in order, onto
as many times drawn uniformly over the measurement.  The mapping keeps each
fluorophore's own order, so its dark times come out longer early and shorter
late -- what raising the activation does.  If a squeezed dark time would put
a blink before the previous one had ended, it waits for the end.  *Every
blink until bleached* draws $G$ blinks with $p = 1/$*blinks* and spreads them
the same way, so the measurement's length plays no part.

**Photons.**  The total of a blink is drawn from a gamma distribution with
mean $\mu$ (*photons per blink*) and standard deviation $s$ (*photons std*):
shape $(\mu/s)^2$, which is never negative and is exactly $\mu$ when $s = 0$.
The fluorophore emits it at the rate total / *on time* while it is on.  So
a blink much longer than average gives more than *photons per blink*, and a
short one fewer.

**The precision.**  The lateral precision per axis is that of a
maximum-likelihood fit of a Gaussian spot
([Mortensen et al. 2010](https://doi.org/10.1038/nmeth.1447), their
eq. 5):

$$\sigma_x^2 = \frac{\sigma_a^2}{N} \left( 1 + \int_0^1 \frac{\ln t}{1 + t/\tau}\, dt \right)^{-1}, \qquad \sigma_a^2 = \sigma^2 + \frac{a^2}{12}, \qquad \tau = \frac{2\pi \sigma_a^2 b}{N a^2} ,$$

with $N$ the detected photons, $\sigma$ the *PSF sigma*, $a$ the *pixel size*
and $b$ the background in photons per pixel.  Without background the integral
is 0 and $\sigma_x^2 = \sigma_a^2/N$; the more the background dominates, the
closer the bracket comes to 0 and the larger the error.  With *EMCCD* ticked
the variance is doubled, the excess noise of the gain.  The z precision is
*z precision* times the lateral one (3 by default).  With *astigmatic*
ticked, $\sigma$ is the spot's width at its z (the geometric mean of the x
and y widths).  The noise added to each position is drawn from exactly these
precisions, and `sigma_nm` is the true width plus noise of the same size.

```figure The Mortensen precision against photons for three backgrounds (PSF sigma 130 nm, pixels 100 nm), and the $1/\sqrt{N}$ of no background at all (dashed).  The background matters most for dim spots.
fig.set_size_inches(5.5, 2.8)
ax = fig.subplots()
n = np.logspace(np.log10(50), 4, 100)
for bg, color in ((1, "#1f77b4"), (20, "#ff7f0e"), (100, "#d62728")):
    ax.loglog(n, mortensen(n, bg, 130.0, 100.0), color=color, label=f"{bg} photons/pixel")
ax.loglog(n, np.sqrt((130.0 ** 2 + 100.0 ** 2 / 12) / n), "k--", lw=0.8)
ax.set_xlabel("photons", fontsize=8); ax.set_ylabel("precision (nm)", fontsize=8)
ax.legend(fontsize=7, frameon=False); ax.tick_params(labelsize=7)
```

**Close emitters.**  Localizations on in the same frame within the
*separation* of each other are joined into groups, including chains of
pairs.  With *remove both*, every member of a group is dropped.  With *one
localization, averaged*, a group becomes one localization at the
photon-weighted mean of its members, with their photons added, carrying the
identity of the brightest and an `n_merged` attribute: what a single-emitter fit
of an unresolved pair converges to.

**The camera.**  A spot's photons are integrated over each pixel (the
difference of error functions of the pixel's edges), and pixel $k$ is centred
at $k \times$ *pixel size*, as the fitters assume.  Behind a cylindrical lens
each axis widens as a focused beam,
$\sigma_x(z) = \sigma \sqrt{1 + ((z - c)/d)^2}$ and
$\sigma_y(z) = \sigma \sqrt{1 + ((z + c)/d)^2}$, $c$ the *focal offset* and
$d$ the *focal depth*
([Huang et al. 2008](https://doi.org/10.1126/science.1153529)).  The expected
photons of each pixel, background included, are drawn as a Poisson count of
electrons; with an *EM gain* -- the electron multiplication of an EMCCD
camera -- that count is multiplied by a gamma of its size,
which doubles the variance.  The counts are electrons / *conversion* +
*offset* plus Gaussian *read noise*, rounded and clipped to 16 bits.  The
background is flat over a frame, and with its *std* it varies from frame to
frame.  The split camera's lower half is the upper one mapped by
`dual_transformation`: a turn of 0.4°, a scale of 1.004 and a shift of
(1.6, −0.9) pixels about the half's centre, written beside the recipe as
the `_2ct.h5` a two-colour fitter reads.  With a dual-colour calibration
the frame is the calibration's `image_shape`, the main half where its
geometry says, and the secondary spot at the calibration's `to_secondary`
of the main one, each evaluated from its own spline, as the fit evaluates
them (`multichannel.build_link`).  The truth table is on the chip, where
the main half's spot was drawn -- where Spline 3D 2C reports positions.
Each frame's noise has its own seed, so a frame is the same
whichever block of the stack it is drawn in.

**Drift.**  A random walk of 0.6 nm per frame and axis, plus a straight creep
of 80, −50 and 30 nm in x, y and z over the whole measurement.  It is added to
the true positions, so localizations and frames drift alike, and the path is
kept in `metadata["drift_truth"]`, one row per frame, for comparing a drift
correction with it.

```figure A drift path as *add drift* makes it, over 20 000 frames: the creep, with the random walk on top.
fig.set_size_inches(5.5, 2.4)
ax = fig.subplots()
d = drift_trace(20000, np.random.default_rng(1))
for k, (name, color) in enumerate(zip("xyz", ("#1f77b4", "#ff7f0e", "#2ca02c"))):
    ax.plot(d[:, k], color=color, lw=1, label=name)
ax.set_xlabel("frame", fontsize=8); ax.set_ylabel("drift (nm)", fontsize=8)
ax.legend(fontsize=7, frameon=False); ax.tick_params(labelsize=7)
```

## Parameters

### preset
A preset of yours is saved in the configuration folder's
`simulation_presets`, and only yours can be deleted.  A preset keeps every
setting, so *modified* means a value differs from it.

### output
*localizations* is quick and needs nothing else: the table appears at once,
replacing what is open (or beside it, with *add as a new file*).  *camera
frames* write the *simulation file* and open nothing unless *load the truth*
is ticked; fit the file to get localizations.

### camera.split
For the two-colour fit: give the components different *colours* and *split
ratios* -- 0.25 and 0.75 tell the colours apart well at a few thousand
photons; closer ratios make the assignment harder, which is what testing it
needs.

### n_frames
The number of blinks per fluorophore is set by *blinks* whatever the length,
so a longer measurement is a sparser one: fewer molecules on per frame.  A
short camera stack is dense -- lower the *labelling efficiency* to thin it.

### field_um
Homogeneous labels and beads fill it; copies set in a component are placed
in it.  A structure file's own copies keep the field the file gives.

### components
Each item is one kind of thing in the sample, its settings below.  Most
scenes need one or two: the structure, and perhaps a background or beads.

### components.channel
The localizations' `channel`.  Two components of one dye share a colour.

### components.placement.same_as
Both components must make the same number of copies: the first one's set
here or in its file, the second placed as it.

### components.labelling.efficiency
Real labelling reaches 0.5-0.7 for good antibodies or tags; 0.6 is a
reasonable value for the nuclear pores.

### components.labelling.linkage_nm
About 10 nm per axis for a primary and secondary antibody, a few nm for a
nanobody or a tag.

### components.blinking.blinks
The mean over *all* fluorophores, including those that bleach after one
blink.  It must stay below 1 / *bleaching probability*.

### components.blinking.off_time
Leave it on auto unless the dye's off time is known; set, it overrides
*blinks*.

### components.blinking.bleaching
With the geometric number of blinks this gives, many fluorophores blink once
and a few many times, as real dyes do.

### components.blinking.photons
A typical dSTORM dye (Alexa Fluor 647) gives a few thousand photons per blink;
a fluorescent protein a few hundred.  For a bead, always on, it is per frame.

### components.motion.d_um2_s
Single molecules tracked from fits want them sparse: keep the jump the form
shows below about a tenth of the distance between particles, where linking
is nearly perfect.  Raise it to see linking fail.

### components.motion.slow_fraction
0 gives one state.  A bound and a free population (D around 0.01 and 1
µm²/s) is the usual case to test a jump-distance or MSD analysis on.

### components.molecules.motion
One class per component: the kinesin preset has four -- walkers, stuck,
diffusing and the cytosolic haze -- each with its own density, so each can
be scored on its own and switched off to see what it costs.

### components.molecules.pause_rate_s
With *resume rate* it sets the share of a walker's time spent paused,
$a / (a + b)$ while it stays: 0.3 and 1 per second give 23 %.

### components.molecules.detach_rate_s
The mean run of a walker that never pauses is *speed* / *detachment*:
0.55 µm/s and 0.4 per second give about 1.4 µm, kinesin's typical run.

### components.molecules.p_colour1
Per site, so a dimer is dual-coloured with $2 p_1 p_2$; with 0.3 each,
about a fifth of the molecules seen show both colours.  The kinesin preset
labels a site with GFP at 0.6 and with the far-red dye at 0.3: GFP is part of
the protein, the dye a labelling that takes on some sites only.

### components.molecules.bleach_frames_1
Counted in the frames the dye is excited in: with alternating excitation a
dye lasts twice as long in time as with simultaneous.  With *widefield* illumination the count
runs from the first frame for every dye in the cell, so this also sets how
fast the whole movie fades: the share of a colour's light left after $n$ of
its frames is $e^{-n / b}$ for this $b$.  The kinesin preset's 650 comes from
that fading inside the illuminated circles of M5's movies, in both colours,
about a fifth over 140 frames of each laser
(`benchmarks/kinesin_sim/measure_movies.py`).

### acquisition.disc_1_um
M5's 488 nm laser lights a disc of about 14.4 µm radius, its 640 nm one
12.7 µm; make the frame larger than the disc (*size* times the pixel) to see
it end.  An analysis of such frames keeps to the disc, as one of a real movie
keeps to its illuminated circle.  How much of the frame the disc covers
still matters to it: a fitter's dynamic cutoff is set by the local maxima
of the whole frame, dark ones outside the disc included, so a disc that
fills the frame raises the cutoff and fewer spots are found.  The kinesin
preset's halves are 390 pixels square for that reason: the 488 nm disc then
covers 39 % of its half, as in movie 6's 490 by 304 pixel halves.

### acquisition.off_2
On M5 the far-red half sits at about 65 photons per pixel in the GFP frames
and the GFP half at about 8 in the far-red ones; with 0 a half is dark in the
other laser's frames and a fitter finds spots in its noise.

### cell.footprint_um
A little larger than the lit disc makes the disc's rim the cell's edge in
most places and the cell's own edge show in a few, as in M5's movies.

### components.molecules.size_nm
The kinesin preset's *aggregates*: still, bright and 300 nm across, seen in
GFP only -- spots a Gaussian fit takes for molecules and fits badly.

### acquisition.illumination
Molecules only; structure components bleach by their own photophysics.

### acquisition.excitation
The order may repeat a colour ("1 1 2") or leave one out ("1": colour 2
never excited).

### acquisition.background_variation
0.3 is a cell of moderately uneven thickness; at 1 the background spans
about a factor of 7 from its dark to its bright patches.

### cell.coverslip_nm
The focal plane is z = 0; set this to where the coverslip is, a few hundred
nm below it when focused on the cell's bottom.

### optics.defocus
Off, every spot has the in-focus width wherever it is in z, as the
simulator always drew a non-astigmatic spot.

### camera.split_arrangement
M5's database entry says the split is right-left and the reflected arm
mirrored; the left half is main, as SMAPpy takes it while the entry does not
say which arm is on which side.

### optics.calibration
The width and astigmatism settings are then not used for the frames.  The
localizations output still uses the Gaussian precision.

The field's menu also offers every pupil kept with a microscope -- M2's and
M5's come with smappy, and *PSF calibration*'s *Add to microscope...* adds
yours.  Choosing one draws it into a spline at its own emission and this
*pixel size*, kept as a file in smappy's settings folder, and the field then
names that file: the frames are drawn with the microscope's PSF, and *Fit
this* fits them with it.  Change the pixel size first: the spline is drawn
in the pixel it was chosen at.

### optics.sample.focus
Shown for a calibration made with the pupil (Zernike) method, or a
microscope's pupil.  *typed* draws the frames with the PSF of a molecule in
the sample with the focus *focus depth* above the coverslip, as
[Spline 3D](plugin:Localize/Spline 3D)'s *focus* draws it; the scene's z is
then the height above the coverslip, so a structure meant to sit in the
sample wants z from 0 up.  *beads' focus*, the default, draws the beads'
spline, z above its focus.  *coverslip edge* finds a focus in a movie, which a
simulation does not have, and nothing is learnt from frames that are drawn.  *Fit this* hands the same focus to
Spline 3D.

### optics.sample.focus_nm
A few hundred nm for a cell on the coverslip, more for a thick sample.  Its
effect is largest near the coverslip, where the light beyond the critical
angle reaches the objective only from the molecules close to it.

### optics.sample.medium
What the simulated sample is in: *auto* the index the calibration was learnt
with, *water* 1.33, *blinking buffer* 1.345, *index matched* the immersion's.
*Fit this* hands the same choice to Spline 3D.

### optics.sample.sample_index
In grey, the index the choice stands for; typing over it makes it *typed*.

### localizations.min_photons
Keep it low: the dim localizations are part of real data.  Filter them away
afterwards (at 200 photons, say) before anything about precision.

### localizations.min_separation_nm
About twice the *PSF sigma*: closer than that, a fitter sees one spot.

### localizations.emccd
For the localizations output only; the camera frames have their own *EM
gain*.

### camera.path
Ground Truth finds the simulation again by this path, so a fit whose file has
been moved or deleted has no truth to compare with.  Left empty, the recipe
is named after the preset and overwritten by the next run of it: give a name
to keep one.

### camera.conversion
With these defaults and *EM gain* 0 the camera is an sCMOS.  The fitter reads
conversion, offset and pixel size from the simulation file, so there is
nothing to match by hand.

## Output

**Localizations.**  A table in nanometres, replacing what is open (or added
as a new file with *add as a new file*):

* `frame`, `x_nm`, `y_nm`, `z_nm`, `photons`, `background`, `xy_err_nm`,
  `z_err_nm` and `sigma_nm`, as a fitter writes them;
* `channel`, the component's colour;
* the **truth**: `emitter` (which fluorophore), `component` (which
  component, by its place in the list), `copy` (which copy of its
  structure), `n_merged` when close emitters are averaged, and with
  diffusion `track_id_true` and `state_true`; with molecules also
  `n_dye1_true` and `n_dye2_true`, and `track_id_true` naming the molecule;
* in the metadata: the settings (`simulation_settings`, the preset's name
  among them), the components' names (`components`), the numbers of labels,
  fluorophores and blinks, each copy's position and turn (`copies`, per
  component when there are several), with drift the drift path
  (`drift_truth`), with alternating excitation the colour each frame saw
  (`excitation`), and with molecules the state codes (`states`), each class's
  molecules -- when each landed and left, its speed, its track, its dyes
  (`molecules`, all but the cytosolic) -- and the tracks themselves
  (`tracks`, polylines in nm), the cell's outline (`cell_outline`) and the
  lit discs (`lit_discs_um`).

The text says how many localizations came from how many fluorophores and
blinks, per component when there are several, and how many were too close
together.

**Camera frames.**  The *simulation file*; with *also write a TIFF*, the
frames beside it; with *load the truth*, a table of every spot drawn: `frame`,
the true `x_nm`, `y_nm`, `z_nm` (drift included), the `photons` it emitted in
that frame, the `background`, `channel`, `emitter`, `component`, `copy`, and
`neighbour_nm`, the distance to the nearest other spot on in the same frame;
for a split camera also its `ratio`, and the transformation between the
halves in the metadata; with molecules or diffusion the same truth columns
as the localizations.

**Comparing with the truth.**
[Ground Truth](plugin:Analysis/Measure/Ground Truth) scores a table against
its simulation.  It needs no truth table: from a fit of a `*.sim.yaml` (the
fitter writes the file into the table as its `source`) or from a simulated
table (which carries its `simulation_settings`), it simulates the same
molecules again and pairs each localization with its true spot.  Because the
precision is drawn honestly, a table simulated here should show an error
over reported precision close to 1.

## Differences from SMAP

Based on SMAP's `ROIManager/Segment/SimulateSites` (`simulatelocs.m`) and
`WorkflowModules/Loaders/SimulateCameraImages` (`simulatecamera.m`)
([Ries 2020](https://doi.org/10.1038/s41592-020-0938-1)).  The physics within
a blink is the same: an exponential on time starting anywhere in a frame,
the photons shared by the time on, Poisson counts per frame, $\sqrt{2}$ for
an EMCCD and z three times the lateral precision.

* **The precision.**  SMAP uses Mortensen's eq. 6, the error of an
  unweighted least-squares fit, with the PSF fixed at 100 nm.  Here it is
  eq. 5, maximum likelihood, with the *PSF sigma* and *pixel size* set: it
  agrees with SMAPpy's own fitter to 1-2 %, where eq. 6 was 10-23 % too
  pessimistic.
* **Blinking.**  SMAP's default model puts each fluorophore's blinks at
  independent random frames, their number drawn directly.  Here the number
  follows from the off time and bleaching, set from the blinks wanted in the
  measurement.  SMAP's "Dye" model is the option *every blink until
  bleached*; SMAP's version scrambles each fluorophore's order of blinks
  when it spreads them, this one keeps it.
* **Photons per blink** are gamma-distributed rather than normal and clipped
  at zero.
* **Close emitters.**  SMAP keeps them in its localizations.  Here they are
  removed or averaged, since a fitter could not have separated them; the
  camera frames keep them, as SMAP's do.
* **Dim localizations.**  SMAP raises every count below 10 photons to 10 and
  keeps it; here a localization below the *detection limit* is not found.
* **Structures** are YAML files of elements and copies, placed at random or
  on a grid, rather than one site per ROI on a grid.  An image is scaled by
  its brightest pixel, not by 255.
* **Scenes.**  SMAP simulates one structure per run; here several
  components, each with its own labelling and blinking, one placed with
  another, and diffusing particles, are one simulation.
* **Camera frames** are a recipe drawn as they are read.  SMAP Poisson-draws
  the photons for its localizations and then again for its frames, which
  doubles their variance; here they are drawn once.

## References

* Mortensen KI, Churchman LS, Spudich JA, Flyvbjerg H. Optimized
  localization analysis for single-molecule tracking and super-resolution
  microscopy. *Nat Methods* 7, 377 (2010) -- the precision, eq. 5.
  [doi:10.1038/nmeth.1447](https://doi.org/10.1038/nmeth.1447)
* Huang B, Wang W, Bates M, Zhuang X. Three-dimensional super-resolution
  imaging by stochastic optical reconstruction microscopy. *Science* 319, 810
  (2008) -- the astigmatic PSF.
  [doi:10.1126/science.1153529](https://doi.org/10.1126/science.1153529)
* Thevathasan JV, Kahnwald M, Cieśliński K, et al. Nuclear pores as versatile
  reference standards for quantitative superresolution microscopy. *Nat
  Methods* 16, 1045 (2019) -- the geometry of the `npc` structure.
  [doi:10.1038/s41592-019-0574-9](https://doi.org/10.1038/s41592-019-0574-9)
* Ries J. SMAP: a modular super-resolution microscopy analysis platform for
  SMLM data. *Nat Methods* 17, 870 (2020).
  [doi:10.1038/s41592-020-0938-1](https://doi.org/10.1038/s41592-020-0938-1)
