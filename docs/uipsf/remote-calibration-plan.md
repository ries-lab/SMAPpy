# A PSF calibration learnt on a training host

Design, 2026-12-17, agreed and built (`calibrate/remote.py`, `calibrate/wire.py`).  *Train DECODE* and the DECODE fitter can use a
workstation of Preferences > Training hosts; the PSF calibration cannot, and it is slow on a laptop: a
pupil from about 1000 molecules took 70-110 min on the Mac and about 1 min on the H100.

## What the user sees

A *run on* choice in the *run* section of the window and the plugin (`RunSettings.run_on`): *this computer*
(the default) or a host, as in the DECODE fitter.  Nothing else changes: *Detect*, the marks, *Calibrate*,
*Stop*, the pages, *Save*, the file's name and place.  The calibration records where it was learnt.

| method | run on |
|---|---|
| pupil model, one channel and dual | offered |
| pupil model (in situ) | offered |
| molecules on the coverslip, one channel and dual | offered |
| 4Pi: pupil model, in situ | offered |
| bead average (4Pi too), elliptical Gaussian | not shown: seconds, no torch |

*Uncertainty from halves* is no method but a button on a finished pupil model, in one channel and dual
(4Pi has none); it runs where *run on* says too.

PyTorch is still needed on this computer: the spline is drawn and the pages are made here.

## Where the cut is

Not at the method (`psf_methods.*.run`), which reads files, the microscope database, the kept pupil and
*start from*, and saves: all of that stays here.  The cut is the learning itself, which each method reaches
with everything resolved:

* `calibrate_beads` and `half_splits` (beads)
* `focus_from_data` and `calibrate_insitu` (in situ)
* `learn_molecule_stack` (molecules on the coverslip)
* `learn_fourpi`; `learn_insitu` and `localise` of 4Pi in situ

`calibrate/remote.py`'s `Learner` runs one of these by name, here or on a host.  The worker accepts only the names on
this list.  The solver and the choice of modes are not touched.

## What travels

Sent: the cut regions, noise, optics, settings, and the start or previous model.  Back: the learnt
calibration with its history, bead table and diagnostics, which is all the pages and the save read.  The
movie, the stacks and their paths stay here.

Measured on ten simulated beads (17 px, 25 slices): 0.35 MB out, 1.2 MB back.  In situ is the large one;
only the regions of molecules a round can draw on are sent, not those the detection rejected.

Format: JSON for the structure and raw arrays beside it, no pickle.  An object is its class name and its
fields; only classes of `uipsf` and `smappy.calibrate` (and the few of smappy they hold) are made again, by
setting fields, so no code in the message runs.  Arrays that were on the GPU go to the receiving
computer's GPU, the rest to its CPU.

## The connection

One `ssh HOST "COMMAND learn-psf"` held open for the run, with the messages of `decode_remote`.  `learn-psf`
is a new subcommand of `smappy-decode`, so a host already set up needs only its SMAPpy updated.  The
worker lowers its priority and plans its memory on the host's GPU.

| event | what happens |
|---|---|
| progress | each entry sent back as it comes: the same bar and time left |
| *Stop* | sent to the worker; learning stops after the current iteration, as here |
| connection lost | noticed within about a minute; "lost the connection to gpuvm; nothing was saved: calibrate again, or run on this computer".  The detection and marks are kept.  The worker stops by itself |
| error on the host | its message, with the host's name |
| SMAPpy there too old for this | "gpuvm's SMAPpy cannot learn PSFs yet: update it there" |
| another version | refused before the data are sent, naming both, unless the host's *another version* tick is on; then it runs, with a warning kept with the calibration |

The version is the SMAPpy version and a checksum of `src/uipsf`: two development copies of one version can
differ, and the numbers with them.  The checksum covers the few modules of `smappy.calibrate` whose classes
travel as well.

**Held open, not a job left running** (agreed, 2026-12-17).  A training is a job folder because it takes
hours.  A calibration on a GPU takes minutes: no list of jobs, nothing left on the host.  The cost is that
closing the laptop during a run loses it.

## Tests

* The format gives back every kind of input and result, and refuses a class not on its list.
* Each method learnt through a real worker process on this computer (a fake ssh) against the same run
  directly: the same parameters within float32 tolerance, the same pages, a saved file that loads.
* Stop, a worker killed mid-run, an old worker, another version: the messages above.
* By hand: one bead and one in situ calibration on a host, against this computer.

Also: the help page, `CLAUDE.md`, the window's actions for the assistant, Preferences' text on hosts.

Measured on an RTX 4090 against the Mac's GPU (M-series, small simulated runs, 2026-12-17), the whole run with
detection, connection and save:

| run | Mac | host | largest difference in the spline, of its peak |
|---|---|---|---|
| 10 beads, 25 slices | 12 s | 8 s | 1e-5 |
| 47 molecules on the coverslip, dual | 18 s | 9 s | 3e-5 |
| in situ, 210 molecules asked, 2 rounds | 57 s | 13 s | 5e-4 |

Every learnt parameter agreed to a small part of its error bar.  The error bars of two parameters that lie on
their bound at zero (gamma and the ring's h in the bead run) did not: 0.007 against 0.003, 3 against 1 nm.  The
same run through a worker on the Mac gives the Mac's, so that is the two GPUs' rounding, not the sending.
*Stop* was obeyed after 0.6 s.

Full size, in situ with 1000 molecules asked (865 used, default Zernike order, 14 MB sent): 42 s on the RTX 4090,
339 s on an H100 that other jobs kept at 99 %.  A busy host can be slower than the laptop: the dual run above
took 245 s there.

**One run is not always the next, on the Mac**: the dual molecules learnt from the same data used 46, 47 or 48
of 50 in different runs there, as molecules whose fit runs away were rejected or not; the H100 gave 47 each
time, with the objective of one of the Mac's runs to 1e-6.  That is the learning's, not the sending's.

## Not in this change

The fitters' own *learn* (Spline 3D and 3D 2C, Train DECODE, Spline 4Pi in situ) reaches the same calls
and could get *run on* later.  The scanned-beam calibration has its own workflow.
