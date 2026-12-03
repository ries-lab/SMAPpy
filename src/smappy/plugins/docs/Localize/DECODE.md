---
version: "4"
covers: [smappy.plugins.fit_decode.field_warnings, smappy.training.suited.noise_scale, smappy.training.suited.on_camera, smappy.plugins.fit_decode.DecodeFit.fourpi_model, smappy.netfit.fourpi.FourPiPredictor, smappy.plugins.fit_decode.fourpi_calibration, smappy.training.predictors.fourpi, smappy.netfit.field.FieldRecord, smappy.plugins.fit_decode.DecodeFit, smappy.netfit.fit_two.TwoChannelPredictor, smappy.plugins.fit_decode.DecodeFit.channel_move, smappy.channel_move.ChannelMove, smappy.plugins.fit._TwoChannelFit.measure_move, smappy.netfit.fit_two.moved_calibration, smappy.plugins.fit_decode.two_channel_calibration, smappy.training.predictors.load, smappy.netfit.predict.Predictor, smappy.netfit.predict.auto_batch, smappy.plugins.fit_decode.DecodeFit.condition_warnings, smappy.plugins.fit_decode.torch_here, smappy.calibration_list.differences, smappy.plugins.fit_decode.model_summary, decode_smlm.predict.auto_batch, smappy.plugins.fit_decode.range_warnings, smappy.plugins.fit_decode.model_verdict, smappy.training.suited.check, smappy.training.suited.judge, smappy.training.suited.better_shipped, smappy.training.suited.suggestion, smappy.training.suited.close_pairs, smappy.plugins.fit_decode.frame_background_line, smappy.plugins.fit_decode.last_verdict, smappy.plugins.fit_decode.DecodeFit.checks, smappy.plugins.fit_decode.read_model, smappy.plugins.fit_decode._mirrored, smappy.window_engine.WindowEngine, smappy.pipeline.drive, smappy.training.model_file.read_metadata, smappy.plugins.fit_decode.remote_predictor, smappy.decode_remote.RemotePredictor, decode_smlm.serve.serve, decode_smlm.neuralfitter.models.model_speced_impl.SigmaMUNet, decode_smlm.neuralfitter.loss.GaussianMMLoss, decode_smlm.neuralfitter.post_processing.SpatialIntegration, decode_smlm.utils.param_io.autoset_scaling]
---

## What it does

DECODE (Speiser et al. 2021,
[doi:10.1038/s41592-021-01236-x](https://doi.org/10.1038/s41592-021-01236-x))
localizes molecules with a neural network instead of fitting a model of the
[PSF](plugin:Panels/Glossary) to each spot.  The network was trained on
frames simulated with this microscope's PSF, where the true positions are
known.  Given a frame, it says for every pixel how likely a molecule is
there, and where in the pixel, in z, how bright, and how uncertain each of
these is.

This helps most where spots overlap.  A fitter like
[Spline 3D](plugin:Localize/Spline 3D) needs each spot on its own in its fit
box, and at high density it misses or merges molecules.  The network has
learnt what two spots in one place look like.  On sparse data with bright
molecules a spline fit is as precise and needs no training.

The fitter needs a **trained model**, a `.safetensors` file.  A training
writes one into its job folder (`smappy-decode train`), and a model that the
original DECODE trained can be exported to one.  A model belongs to one
calibration, one camera and one range of brightness and background, the ones
it was trained on: it gives confident answers for data of another PSF too,
and they are wrong.  So the fitter checks what it can (below).

The network runs on PyTorch, which a plain `pip install smappy-smlm` does
not bring: `pip install "smappy-smlm[decode]"` does.  Without it the form
says so, and *run on* can still send the frames to a training host that
has it.

There is no peak finding and no fit box: the form has none of the other
fitters' detection and fit parts.

**Three kinds of model.**  A model is one of three networks, and the fitter
reads which from the file; there is nothing to choose here.

* **DECODE, optimised** -- SMAPpy's own network, the default for a new
  training.  It reads the same three frames as DECODE.  Trained alike, it
  finds as many molecules as DECODE and places them as precisely; its
  settings since then pixelate less (its positions crowd less towards pixel
  centres or edges) and report an uncertainty of their own, trained against
  the errors (docs/decode/poc-plan.md, netfit's steps 3 and 4).
* **DECODE** -- the original's network, ported: models trained before, and
  models the original DECODE trained.  Choose its `model.pt` as the *trained
  model*: the fitter converts it once, with the `param_run.yaml` beside it
  and the PSF calibration it names (found beside it, or the one `*3dcal.mat`
  there), which tells the fitter whether the beads were mirrored by an EM
  register.  `smappy-decode export-original` does the same on the command
  line.
* **DECODE-Plex** -- a two-channel model published with DECODE-Plex
  (Sha et al. 2026, [doi:10.64898/2026.07.24.740199](https://doi.org/10.64898/2026.07.24.740199)), as a baseline
  beside SMAPpy's own.  Choose the run's checkpoint (`*.ckpt`) as the
  *trained model*: the fitter converts it once, with the `param_run.yaml`
  beside it and the registration it was trained with (`*_trafo.mat`, found
  by the name the run's settings give, in the run's folder, the folders
  above it or a `calibration` folder beside them).  `smappy-decode
  export-plex` does the same on the command line.  Converted models are kept
  in SMAPpy's configuration folder, so the next fit reads them at once.
  Its frames are cut into the two channels and converted by DECODE-Plex's own
  steps, with its own registration, as the paper's notebooks do, and it gives
  the paper's localizations.  The channels must be the frame's halves, top and
  bottom, as the paper's movies were; none of the checks or the channels'
  move apply to it.

The form's line and *Model info...* name the kind.  DECODE and the optimised
models fit the same way: the same columns, the same checks, *run on* and
*frames per batch*.

**Two channels.**  An optimised model can read a split camera's two
channels as one molecule: two colours, or two focal planes (biplane).  It
is trained on a two-channel calibration, and its *two channels* part
appears in the form.  The fitter cuts each frame into the two channels
through the calibration's registration, the second channel resampled onto
the first's pixels (*transformed channels*).  It reports positions on the
calibration's main half, as [Spline 3D 2C](plugin:Localize/Spline 3D 2C)
does, with each channel's photons and background.  For two colours,
[Assign colours](plugin:Analysis/After fit/Assign colours) then tells the
dyes apart from the two counts, as *after the fit* does by default.

**4Pi.**  An optimised model can also read a 4Pi microscope's four phase
channels at once and give each molecule's interference phase beside x, y
and z.  It is trained on a 4Pi model -- the one
[Spline 4Pi](plugin:Localize/Spline 4Pi) fits with -- and its *4Pi* part
appears in the form.  The fitter cuts each frame into the channels exactly
as Spline 4Pi does, with the same *channels* and *registration* choices, and
reports what Spline 4Pi reports: positions where channel 0 saw the molecule,
z from the PSF's envelope (`z_nm` and `z_env_nm`), the phase and its error
(`phase_rad`, `phase_err_rad`), each channel's background.  *After the fit*
then runs [4Pi z](plugin:Analysis/After fit/4Pi z), which turns the phase into
z, as after Spline 4Pi.  On simulations the network reaches the phase's
CRLB and finds a third more molecules than Spline 4Pi where its fitting
boxes overlap; on the Ries-lab Nup96 it found a third more pores, the two
rings as far apart.

## How it works

**The frames become photons.**  The counts are converted with the camera:
the [offset](plugin:Panels/Glossary) taken off, times the
[conversion](plugin:Panels/Glossary), divided by the
[EM gain](plugin:Panels/Glossary).  A network trained on the data's kind of
camera sees these photons as they are: it learnt that camera's noise.  One
trained on the other kind sees them rescaled.  An EMCCD's gain register
doubles the variance of what it amplifies (its *excess noise*), so EMCCD data
of N photons, halved, have the noise of N / 2 photons on an sCMOS -- and
their positions the precision of N / 2 photons too, which is all the register
leaves.  So a model trained on an sCMOS sees EMCCD data halved, as a
likelihood fit divides them, and the photons and background it reports are
doubled back; a model trained with EM gain sees sCMOS data doubled.  The
positions and their errors are left as they are.  The shipped models are
trained on an sCMOS, and on EMCCD data each one's range is twice as many
photons.  The run's record keeps the factor (`noise_scale`).

**Each frame is seen with its neighbours.**  A model trained with a frame
window of three sees the frame before and after the one it localizes: a
molecule that is on in the next frame too is easier to tell from noise.  The
movie is read in blocks.  The last frames of a block are kept and put in
front of the next, and the frames whose later neighbours have not been read
yet wait for them.  So the localizations do not depend on the block size, and
a live fit of a file still being written gives the table the finished file
gives.  At the first and last frame of the movie that frame is repeated in
place of the neighbour it does not have, as DECODE did.

**The network.**  The frames are cut to a multiple of 8 pixels in each
direction, as the network's halvings need, and scaled as in training: the
middle of the training's background taken off, divided by a fiftieth of its
mean photons.  The network (`SigmaMUNet`) is two
[U-Nets](plugin:Panels/Glossary) in a row.  The first sees each of the three
frames alone, the same network for each; the second sees what the first made
of all three together, and so learns what a molecule on in two frames looks
like.  Four small heads read its output, and give, for every pixel:

* the probability that a molecule is there;
* its offset from the pixel's centre in x and y (at most a pixel either way),
  its z and its photons;
* an uncertainty for each of those four;
* the background.

**How it learnt.**  A training shows it simulated frames whose molecules it
knows, and adjusts it to make those molecules probable.  Its answer for a
frame is read as a [mixture model](plugin:Panels/Glossary): one bell curve a
pixel, centred on the position, z and photons the pixel predicts and as wide
as its uncertainties, weighted by its probability.  The loss -- the number a
training makes small -- is how improbable the true molecules are under that
mixture, plus how far the summed probabilities are from the number of
molecules in the frame, plus the background's squared error.  So a pixel's
uncertainty is learnt as the spread of its own errors, and its probability
as how often a molecule is there.  Molecules of fewer than 100 photons are
drawn in the training frames but not counted in the loss: the network is not
asked to find what is too dim to be found.

**Probabilities become localizations.**  A pixel whose probability is the
largest in its 3 × 3 neighbourhood and above *threshold* starts a
localization; its probability is summed with that of the four pixels it
shares an edge with, capped at 1.  A neighbouring pixel with a probability
above 0.6 starts a second one, so two molecules in adjacent pixels are both
kept.  Where the summed probability is above *threshold*, the position,
photons and uncertainties are read from the network's output at that pixel.

```figure-setup
import torch
from decode_smlm.neuralfitter.post_processing import SpatialIntegration

def blob(shape, centre, peak, width=0.7):
    yy, xx = np.mgrid[:shape[0], :shape[1]]
    return peak * np.exp(-((xx - centre[0]) ** 2 + (yy - centre[1]) ** 2) / (2 * width ** 2))

# a probability map as the network gives it: one molecule alone, spread over its pixel's
# neighbours; two in adjacent pixels; and a faint smear that is no molecule
shape = (12, 16)
p = blob(shape, (3.3, 4.6), 0.75) + blob(shape, (9.0, 6.0), 0.8, 0.45) + blob(shape, (10.0, 6.0), 0.7, 0.45) \
    + blob(shape, (13.0, 3.0), 0.09, 1.2)
p = np.clip(p, 0, 0.95).astype(np.float32)
summed = SpatialIntegration._nms(torch.from_numpy(p)[None], torch.add, 0.1, 0.6)[0].numpy()
```

```figure The probabilities a network gives (left) and what they become (right): a molecule's probability spread over its pixel and the next is summed into one localization (circled) where the summed value passes the threshold; two molecules in adjacent pixels, each above 0.6, stay two; the faint smear passes 0.1 but sums to too little to count at 0.5.
axes = fig.subplots(1, 2)
for ax, image, title in ((axes[0], p, "network's probability"), (axes[1], summed, "summed at the maxima")):
    shown = ax.imshow(image, cmap="magma", vmin=0, vmax=1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
yy, xx = np.nonzero(summed >= 0.5)
axes[1].scatter(xx, yy, s=120, facecolors="none", edgecolors="cyan", linewidths=1.5)
fig.colorbar(shown, ax=axes, shrink=0.8, label="probability")
```

**Positions go on the chip.**  The positions are put back on the frames as
they were read -- the crop and any flip undone -- and the camera ROI's corner
is added, as for every fitter.

**The network can run on a workstation.**  Without a GPU the network is slow:
a laptop's CPU localizes about one frame of 512 × 512 pixels a second, a GPU
50 to 250.  With *run on* set to a training host (*File > Preferences*,
*Training hosts*, the hosts the [training window](plugin:Panels/DECODE training)
trains on), everything but the network still happens here -- the movie is
read, cut to the camera ROI, turned into photons and cut into blocks -- and
each block is sent there over ssh, through the network, and its
localizations sent back.  The model file goes there at the start; it need
not be there before.  A two-channel model's frames are cut into its two
channels here, by the registration and the move, and only the network runs
there; the goodness and the bound are drawn here, the goodness over the
background map the network sends back.  The host needs a SMAPpy of this
version or later.  The table is the same as here, but for the last digits
where two GPUs round differently.  A live fit always runs here.

## In detail

**The crop.**  Frames whose sides are not a multiple of 8 lose up to 7
pixels of each side, split between the two edges (the extra one at the top
and the left).  Molecules on those edge pixels are not localized.

**The mirror.**  SMAPpy keeps a bead calibration in the orientation of the
camera its beads were taken with, and an EMCCD read out through its
EM register mirrors the image in x.  The model file records whether the
calibration's beads were taken with EM gain (`calibration_em_on`).  Data
taken the other way round -- beads without EM gain, data with it, as in
DECODE's example data -- are flipped before the network sees them, and the
positions flipped back.  Where either side does not say, nothing is flipped,
as Spline 3D does not flip.

**A PSF that varies over the chip.**  A calibration learnt with *field
dependence* holds a spline per node of a grid over the chip, and Spline 3D
fits each spot with the four nodes around it blended.  A network trained on
such a calibration with the field on (*DECODE, optimised*; the job's default
for one) was trained on spots drawn with that blend wherever they were on the
chip, and reads two more maps beside the frames: where each pixel is on the
chip, from the field's centre in units of 50 µm, as Fu et al.'s FD-DeepLoc
does ([Fu 2023](https://doi.org/10.1038/s41592-023-01775-5)).  The fitter
makes those maps from the camera ROI's corner, so one model serves any ROI;
when the ROI is not known it says that it takes the frames to start at the
chip's corner, and where the frames reach beyond the beads the field was
learnt on, that the network saw the edge's PSF there.  Such a model never
takes mirrored frames.  A model trained with the field's centre everywhere on
a calibration that varies says so too: away from the centre its z may be
biased.

**The check before a run.**  The network needs no calibration to
localize: the PSF it knows is the one it was trained on.  What matters is
that the data were taken under the same conditions as that calibration's
beads.  A model trained in SMAPpy keeps them: the microscope and its setup
version, the camera, the state of every device the PSF follows (the 3D lens,
the filters), and the channel's colour, from the
[microscope database](plugin:Panels/Microscope manager) as the calibration
list described the calibration.  The data's conditions come from the same
database.  Where they differ, the form says so under the model, and the
run's text and its file repeat it -- a warning, not a refusal: a model of
the same lens on another day may serve.  Where either side is not
recorded, nothing is said.  *Model info...* lists what the model file
says: its calibration, the conditions, where in the sample its PSF was drawn
(*PSF drawn for*: a focus depth, z the height above the coverslip, for a
pupil calibration trained with *in the sample*; else the beads', z above
their focus), the ranges it drew, how far it
trained and how well it did on its test set, with the differences from the
data first.  The check reads the model file's header only, without loading
the network.

**Is the model suited to the data?**  A network reports only what it learnt
to: its photons stop at 1.2 times the top of the photons it was trained on,
its background likewise, and a Gaussian model's width at 1.2 times its range's
half beyond the middle.  So data brighter or wider than the training pile up
there, and data dimmer than it are found less, their photons low.  After a run
the fit's photons, background and, for a Gaussian model, widths in the data's
pixels are compared with what the training drew -- in the data's photons, so
for a model trained on the other kind of camera its ranges are rescaled as the
frames are (an sCMOS model of 1 000 to 8 000 photons holds EMCCD data of
2 000 to 16 000):

* more than 5 % of the localizations brighter than the top of the training's
  photons (for DECODE's own models, its mean plus three spreads), or with a
  background above its range, or a background whose median is above or
  below it;
* the photons' median below 0.8 times the bottom of the training's range: on
  data the model was trained for the median is about 2.4 times the bottom (a
  blink's first and last frames are partly lit, and 23 % of the molecules on
  are below the bottom), so a median that low says the data are much dimmer
  and dim molecules are missed.  On simulated data a dimmer model found 15 --
  35 % more molecules there, and hardly any more where the median was between
  0.8 and 1 times the bottom;
* more than 10 % of the spots narrower or wider than the widths it was trained
  on, in pixels;
* spots split: a model on spots brighter than its training does not report
  more photons -- one trained on 1 000 to 8 000 reported about 6 500 for spots
  of 14 000 and of 40 000 -- but takes a bright spot's wings for neighbours and
  localizes it several times (its precision fell from 0.99 to 0.65 and 0.30).
  So the nearest neighbours in the same frame are counted, in a few hundred
  frames: more than 10 % of the localizations with another within a pixel,
  and more than 0.35 times as many within a pixel as 2 to 3 pixels away, says
  the spots are split.  On simulated data within its range a model finds at
  most 7 % within a pixel and a ratio of at most 0.25 (fewer than chance: it
  resolves no pair that close), on spots 1.4 to 60 times brighter than its top
  12 to 45 % and a ratio of 0.4 to 7.  Molecules on filaments stay below the
  share up to about 12 lit at once on 7 micrometres of each;
* a background piled at the model's cap: spots ten times brighter than a dim
  model's top are read as a background it cannot report, and their pieces lie
  too far apart for the split test.  So a background at the cap is said to
  mean brighter spots too.

Where spots are split or the background is capped, the photons found are not
the data's, so only brighter shipped models are offered.

Fewer than 20 localizations say nothing.  Each finding is a warning in the
run's text, and so in the session's history and the fitted file's `warnings`,
followed by what to do: a shipped model whose ranges hold the data (its
photons' median and 90th percentile, its background's median and 95th
percentile, its widths), the one whose photons' middle is nearest the data's
median; or, when none does, the ranges a training for the data would draw --
photons from half the 10th percentile to twice the 90th, the background from
half the 5th to twice the 95th, the widths the data's and the model's.  Those
come from a model that may be biased, so they are a first estimate: the
training window's prefit measures them again from the movie.  The form then
says the same under *trained model*, with a *Train a model...* button, until
another model is chosen or the table is fitted again.

**Before a run**, the Preview does the same on the frames it localized, and it
compares the frame's median with the background the model was trained on: on
frames of sparse molecules the median is the background, whatever the model
finds, so a model trained for another background is said before any fit.

**What the network ran on.**  The training's quantum efficiency and spurious
charge are taken off the photons as DECODE's camera model did.  The
network runs without TF32 on NVIDIA GPUs, which moved its output by 1.5 % of
a channel's range.  Different batch sizes round differently on the CPU, by
float32's last digits.

**The network's numbers.**  Two U-Nets of depth 2, 48 features each
(DECODE's defaults), three frames in.  The probability is a logistic
function of the network's value, clamped to plus or minus 8 before it (so
between 0.0003 and 0.9997); the offsets and z a hyperbolic tangent, so the
offset stays within a pixel and z within plus or minus `z_max`; the photons
and the background a logistic function times `phot_max` and `bg_max`; an
uncertainty a logistic function times 3, plus 0.001.  The scales come from
the training's ranges where its file does not set them (`autoset_scaling`):
the input offset the middle of the background range, the input scale a
fiftieth of the mean photons, `phot_max` the mean photons plus 8 spreads,
`z_max` 1.2 times the top of the z range, `bg_max` 1.2 times the top of the
background range.  A model file keeps the values it was trained with.

**The second molecule's 0.6.**  Of the summed probability's maxima, only
those of a pixel that is the largest of its 3 × 3 neighbourhood start a
localization; a pixel next to one, above 0.6 on its own, starts another.
DECODE's constant (`split_th`), unchanged: lower, a molecule spread over two
pixels would become two.

**The window.**  The localizations of each frame come from that frame and
its neighbours, the frames before and after only as context.  A jump in the
frame numbers, as in a live acquisition that skipped frames, is treated as
the end of one movie and the start of another.

## Differences from the original DECODE

The network, its training and its post-processing are DECODE v0.10.2's,
ported to current PyTorch: a model the original trained gives the original's
localizations on the same frames, and one the port trained scores as the
original's do (within the spread of two of its runs).  What can change the
numbers:

* **The mirror is decided, not assumed.**  The original took the frames as
  they came, and its example data -- beads without EM gain, a movie with it
  -- needed a flipped calibration made by hand.  Here a model file records
  its beads' EM state and the frames are flipped when the data's differs.
* **The calibration's centre.**  SMAPpy reads SMAP's calibrations with
  SMAP's 1-based centre and its own with its 0-based one; read the other way,
  a model trained on a SMAPpy calibration localized a pixel off.
* **No TF32.**  The original ran with PyTorch's default, which on recent
  NVIDIA GPUs computes the convolutions in TF32 and moved the output by
  1.5 % of a channel's range; the port turns it off for inference.

## Parameters

### model.path

A job folder's `model.safetensors` is rewritten after every epoch of a
training, so a training still running can be tried; take it from a finished
training for the fit that counts.

### model.threshold

0.1 is DECODE's Fit notebook's.  A low threshold keeps uncertain detections,
which carry their `prob`: filtering the table by `prob` afterwards (0.5 to
0.7) is the usual way to trade missed molecules against false ones, and can
be undone.

### model.batch

0 lets SMAPpy choose: on an NVIDIA GPU as many frames as half its free
memory holds, at 2.5 kB a pixel for a DECODE model (the network takes 1.8 kB
a pixel on CUDA, 2.1 on an Apple GPU) and 5 kB for an optimised one (4.7 on
an Apple GPU), up to 256; on a Mac's GPU at most 3 GB -- it has no
memory of its own and shares the computer's, and half of what macOS allows
it put a Mac into swap, one frame a second; 8 on the CPU.  Set a number if
the GPU runs out of memory, or the computer slows down, with others using it.
It changes the speed, never the localizations, beyond the last digits.

### model.run_on

Worth it when this computer has no GPU: the frames go there as photons, four
bytes a pixel, so a movie of 512 × 512 pixels needs about 50 MB a second at a
GPU's pace -- a wired network carries that, a slow one makes the network the
limit.  The example movie's 20 000 frames of 180 × 179 took 153 s on a
workstation's H100 from a laptop, 166 s on the laptop's own GPU.  *device*
then names the device there.  The workstations are added under *Training
hosts...*, at the foot of *model*: *File > Preferences*, *Training
hosts*, the same list the training window trains on
([how to connect one](plugin:Panels/Training hosts)).

### two_channels.calibration

The model file names the calibration it was trained on and its fingerprint;
empty takes that file where it is.  A copy elsewhere is fine; a different
calibration is refused, since the registration is part of what the network
learned.

### two_channels.move.move

A splitter moves between the bead calibration and the measurement, by a
pixel or more: DECODE-Plex's Fig. 2a movie lies 5.8 rows from where its
beads put the second channel.  Left out, the network sees each molecule as
two spots that do not pair.  It finds many more, and the colour shares
fall to 0 and 1.  A move is a translation, which the network handles
without new training.

*typed* takes the rows and columns below.  *measured* measures it from the
movie as [Spline 3D 2C](plugin:Localize/Spline 3D 2C) measures its own
*channel move*: that fitter, with x and y free in each channel, on the
model's own two-channel calibration, over blocks spread through the movie.
The spline model made the registration the network was trained on, so its
fit says where the second channel is; the network is not asked.  The move
is kept beside the movie, and *Preview* draws it before a long inference.
With *over time*, the network reads each block of frames with the move at
the block's middle frame.  The move used, and how it was found, is in the
run's text and in its file.
*measured* is the default; where the move cannot be measured, the fit goes
on with the registration as it is and says so.  *learn* > *affine* adds
a rotation, scale and shear of the map learnt from the same pairs (Spline
3D 2C's page says how); the network reads the turned map through its
offset maps.  The run's record keeps the transformation used
(`transformation_used`), the correction composed with the map.

### two_channels.goodness

`goodness` is each localization's neighbourhood -- 9 x 9 pixels in each
channel -- against every localization of the frame drawn back with the
calibration, over the background the network itself estimated, pixel by
pixel.  A level for the whole frame would count an uneven background's light
under a spot -- a cell, an out-of-focus nucleus -- against that spot.  It is the [Poisson](plugin:Panels/Glossary) deviance, scaled
so that 0 is noise alone.  Values of a few and more mark a neighbour the
network missed or merged, or a false molecule.  On simulated data it
removed false positives better than the reported sigma did.  Filter on it
after the fit.

### two_channels.bound

The bound computed from each localization's own fitted values (its photons,
background, z), with the frames read: what a perfect fit of that molecule
could reach.  A reported sigma well above it marks a position outlier.  On
simulated data it found the outliers better than goodness did
(plex-plan §16).

### fourpi.calibration

The 4Pi model the network was trained on gives the channels' geometry and
maps, and the phase's slope in z that *4Pi z* needs.  Empty takes the file the
model names, where it is on this computer.

### fourpi.channels

Where the four channels are on the frame, as in Spline 4Pi: on *auto* the
microscope's entry, else the 4Pi model's own rectangles.

### fourpi.registration

How the channels map onto the first, as in Spline 4Pi: by default the maps
kept with the 4Pi model, which is what the network was trained with.

### model

*Train a model...* opens the [training window](plugin:Panels/DECODE training)
with this fitter's movie, microscope, PSF calibration and *run on* filled in.

The menu beside *trained model* lists the models SMAPpy ships for 2D data of
static molecules: networks trained on Gaussians, each for a range of
brightness and background.  One is downloaded the first time a run uses it
(about 10 MB), kept in the configuration directory's `models` folder and
checked against the hash SMAPpy lists before every use.  The field then
reads `shipped: NAME`, which a saved chain or batch keeps.  A model trained
for the data in the training window usually does better; a shipped one
needs no training at all.

## Output

The table has the columns of every fitter -- `frame`, `x_nm`, `y_nm`, `z_nm`,
`photons`, `background`, their uncertainties `x_err_nm`, `y_err_nm`,
`xy_err_nm`, `z_err_nm`, `photons_err`, `background_err` -- and `prob`, the
network's probability that the localization is a molecule.  The
uncertainties are the network's own estimate of its error, not a CRLB from a
likelihood: they are right on average for data like the training's, and less
so for data unlike it.  On DECODE's example movie, a molecule localized in two
consecutive frames moved between them by what the two uncertainties say,
within 10 to 30 % at every size of uncertainty -- where Spline 3D's CRLB was
up to 2.5 times too small for the bright spots.

A two-channel model writes `photons_ch0` and `photons_ch1`, each channel's
photons (colour; their sum is `photons`; biplane gives one count, `photons`, the molecule's
total over both planes), and `background_ch0`
and `background_ch1`; `background` is the main channel's.  With its checks
it adds `goodness` and `crlb_x_nm`, `crlb_y_nm`, `crlb_z_nm`.  The move used,
typed or measured, is in the run's file, and a measured one is also in the
run's text.

A 4Pi model writes Spline 4Pi's columns: `phase_rad` and `phase_err_rad`,
`z_env_nm` and `z_env_err_nm` (the envelope's z, which `z_nm` is until *4Pi
z* replaces it with z from the phase), and `background_ch0` to
`background_ch3`; the table keeps the model's phase slope for *4Pi z*.

An optimised model also writes `x_err_mix_pix`, `y_err_mix_pix` (pixels)
and `z_err_mix_nm`: the uncertainty its probability maps imply, kept beside
the reported one for comparison.  The reported `x_err_nm` and so on are the
ones to use.

A model trained on Gaussians (the training window's *PSF* *Gaussian*, for 2D
data without beads) has no z: it writes `sigma_nm`, each spot's width (the
Gaussian's sigma, in the sample) as [Gaussian 2D](plugin:Localize/Gaussian 2D)
writes it, and its uncertainty `sigma_err_nm`, in place of `z_nm` and
`z_err_nm`.  A wide spot is out of focus, or two molecules on top of each
other; a bound on `sigma_nm` cuts both away.

Such a model is not tied to a microscope.  It sees pixels: it learnt
spots a range of pixels wide, and a Gaussian integrated over pixels of any
size is the same picture at its width in pixels.  So on a camera with
another pixel size it measures the width in the data's pixels, and
`sigma_nm` is that times the data's pixel: the range it covers in nm moves
with the pixel (a smaller pixel, narrower spots in nm).  The check before a
run says nothing about another microscope, camera or colour for it; what
matters is whether the spots' widths, photons and background are in what it
was trained on, which the Preview and the run check (above).

No `logl` or `iterations` is written: nothing is fitted.  The file records
the model, the device, the threshold, whether the frames were flipped and the
model's own metadata.

## References

* Speiser A, Müller LR, Hoess P, et al. Deep learning enables fast and
  dense single-molecule localization with high accuracy. *Nat Methods* 18,
  1082 (2021).
  [doi:10.1038/s41592-021-01236-x](https://doi.org/10.1038/s41592-021-01236-x)
* Sha H, et al. Multi-channel high-density single-molecule localization.
  bioRxiv (2026) -- DECODE-Plex, whose published models this fitter runs.
  [doi:10.64898/2026.07.24.740199](https://doi.org/10.64898/2026.07.24.740199)
* Fu S, Shi W, Luo T, et al. Field-dependent deep learning enables
  high-throughput whole-cell 3D super-resolution imaging. *Nat Methods* 20,
  459 (2023) -- FD-DeepLoc: the place on the chip as input maps, for a PSF
  that varies over the field.
  [doi:10.1038/s41592-023-01775-5](https://doi.org/10.1038/s41592-023-01775-5)
