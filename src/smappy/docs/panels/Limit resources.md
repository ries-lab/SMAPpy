---
title: Limit resources
summary: SMAPpy's long work -- a Run, a fit, a batch -- uses fewer cores, a lower priority and less memory, so that other programs, an acquisition above all, keep up.  The window and the picture are never limited.  One switch, four tiers.
widget: smappy.gui.share_switch.ProfilesEditor
covers: [smappy.resources.apply, smappy.resources.job, smappy.resources.lower_thread, smappy.resources.frames_per_block, smappy.resources.limit_memory, smappy.undo.memory]
---

## What it does

Fitting is fast because it uses every core of the processor and reads
hundreds of camera frames at once.  On the computer that runs the
microscope this takes processor time and memory away from Micro-Manager and
the camera's driver.  The camera then fills its buffer faster than the
acquisition can empty it, and frames are lost.  This happens with a live
fit of the movie being recorded, and just as much with an older data set
fitted while the next one is acquired.  On a laptop the same fit makes the
mail and the browser slow.

So SMAPpy can **limit the resources its long work uses**.  There are four
*tiers*, from none to the most:

- *all of it*: every core, normal priority, no memory limit.  For a
  computer that only analyses.
- *leave a little*: one core left free and some memory, at normal priority.
  For a laptop or a desktop in daily use.
- *half*: half of the cores and of the memory, at a lower priority.
- *beside an acquisition*: two cores left free, half of the memory, at the
  lowest priority.  For the microscope computer while it acquires.

One switch, *limit resources*, turns the limit on and off.  On, it uses the
tier chosen as *when limited* in Preferences > General; off, *all of it*.
At the right of the control window's status bar it is a small gauge: a
click turns the limit on, and the gauge then says *limited* in orange, so
it is not forgotten; another click turns it off.  The gauge's needle shows
the tier, lower for less, and a right click on it chooses the tier.  The
same switch is a tick on Preferences > General, and under *more* in every
fitter's *source* part and in a workflow that fits, beside *frames per
block*.  It is never a setting of the fit, so chains and batches do not
save it.  The choice is kept for this computer, so the microscope computer
stays limited and an analysis computer stays at full speed.  A live fit
that MicroClaw starts turns the limit on itself.

**Only the long work is limited.**  That is a plugin's *Run*, a live fit, a
batch, and the work of the PSF calibration and DECODE training windows.
The window, the picture, scrolling and zooming, a *Preview* and a
*follow ROI* step always use the whole computer at normal priority.  They
are short and someone is waiting for them, and an acquisition does not
notice them.

## How it works

**Cores.**  The steps of a Run that split their work over threads -- the
fit, the filters, the peak finder, the drift and the neighbour searches --
start at most as many threads as the tier allows.  While a Run is going,
the same cap goes to numpy's and scipy's linear algebra and to torch, which
the network fitters use; these are shared by the whole program, so for
that time they are capped for the window too.  A fit that is running
follows a change of the tier from its next block of frames on.

**Priority.**  At a lower priority the operating system gives the processor
to every other program first.  SMAPpy's work then uses only the time that
is left over: on an idle computer that is still nearly all of it, and while
Micro-Manager is busy, it waits.  Only the threads doing the Run are
lowered, never the window's.  On macOS *lower* and *lowest* are the
*utility* and *background* classes; *background* runs on the efficiency
cores only and also lets other programs' disk access go first.  On Windows
they are the thread priorities *below normal* and *lowest*, and on Linux
*nice* 5 and 10.

**Memory.**  No operating system can ask a program to use less memory
without killing it at the limit, so the limit is SMAPpy's own budget, for
all of SMAPpy:

- A fit reads its frames in blocks (*frames per block*, 200 by default).
  On a full sCMOS chip a block and its copies are several GB.  Under the
  limit SMAPpy reads fewer frames at once.  This changes only the speed,
  never the localizations.
- The undo history is sized within the limit.
- Opening a large localization file asks which columns to read when the
  file would not fit in what the limit leaves.
- *Fit moving spots*, which holds the whole movie at once, asks before it
  starts on a movie larger than the memory there is.

The localization table itself is as large as it is: the limit does not
make a big data set smaller.

## In detail

The memory a fit may spend on its blocks is half the limit.  A block
counts four float32 copies of its frames (the frames as read, as photons,
filtered, and the detection's own), and the reader runs two blocks ahead,
so *frames per block* is cut to

$$n = \frac{0.5\, L}{4\, h\, w\, (2 + 4)}$$

frames, where $L$ is the limit in bytes and $h \times w$ a frame's
pixels.  It is never cut below one frame and never raised above the
setting.

The memory SMAPpy counts as available is the smaller of what the computer
has free and the limit minus what SMAPpy already holds.  The tier is
read where the threads start and where memory is spent, so a change takes
effect without a restart.  A thread a Run starts does not inherit its
priority on macOS or Windows, so each one SMAPpy starts sets its own.
Until December 2026 the limit lowered all of SMAPpy, and on a busy Mac
the picture then scrolled up to fifty times slower.

A batch, which runs as a program of its own, is limited as a whole.  It
reads the tier when it starts and again before each file.  Another SMAPpy
window started from a terminal is a program of its own too, and has its
own limit.  A DECODE training is a program of its own and is not limited.

## Controls

### limit resources

The switch.  Tick it when the microscope starts acquiring and untick it
when it stops.  It is the same switch as the gauge in the control
window's status bar and the tick under a fitter's *source*.

### when limited

The tier the switch turns on.  *Beside an acquisition* for a microscope
computer; *leave a little* or *half* for a computer that should stay
pleasant to work on while SMAPpy fits.

### more

Shows the four tiers side by side.  Set them once for this computer.

### cores left free

Cores the tier leaves to every other program.  Two are usually enough
for Micro-Manager and a camera driver.  A fast sCMOS writing to disk at
full frame rate may need more.  0 uses every core.

### priority

The priority of SMAPpy's long work.  *lower* and *lowest* cost little on
an idle computer.  On a Mac *lowest* runs only on the few efficiency
cores, so a fit is much slower even when nothing else runs; use *lower*
there unless an acquisition needs every bit of headroom.

### memory share

The share of the computer's memory SMAPpy plans with.  Leave the rest
for Micro-Manager's sequence buffer, which is often set to a large part of
the memory.  100 % sets no limit of SMAPpy's own.
