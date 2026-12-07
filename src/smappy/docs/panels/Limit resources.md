---
title: Limit resources
summary: SMAPpy uses fewer cores, a lower priority and less memory, so that an acquisition on the same computer loses no frames.  Off, it uses the whole computer.  One switch, two profiles.
widget: smappy.gui.share_switch.ProfilesEditor
covers: [smappy.resources.apply, smappy.resources.frames_per_block, smappy.resources.limit_memory, smappy.undo.memory]
---

## What it does

Fitting is fast because it uses every core of the processor and reads
hundreds of camera frames at once.  On the computer that runs the
microscope this takes processor time and memory away from Micro-Manager and
the camera's driver.  The camera then fills its buffer faster than the
acquisition can empty it, and frames are lost.  This happens with a live
fit of the movie being recorded, and just as much with an older data set
fitted while the next one is acquired.

So SMAPpy can **limit the resources it uses**.  One tick, *limit
resources*, switches between two profiles: *unlimited*, for a computer
that only analyses, and *limited*, for a computer with an acquisition
running beside it.  At the right of the control window's status bar it
is a small gauge: a click turns the limit on, and the gauge then says
*limited* in orange, so it is not forgotten; another click turns it off.
The same switch is a tick on
Preferences > General, and under *more* in every fitter's *source* part
and in a workflow that fits, beside *frames per block*.  It is never a
setting of the fit, so chains and batches do not save it.  The choice is
kept for this computer, so the microscope computer stays limited and an
analysis computer stays at full speed.  A live fit that MicroClaw starts
turns the limit on itself.

## How it works

**Cores.**  Every step that splits its work over threads, the fit, the
filters, the peak finder, the renderer, the drift and the neighbour
searches, starts at most as many threads as the profile allows.  The same
cap goes to numpy's and scipy's linear algebra and to torch, which the
network fitters use.  A fit that is running follows a flip of the switch
from its next block of frames on.

**Priority.**  With *low priority* the operating system gives the
processor to every other program first.  SMAPpy then uses only the time
that is left over: on an idle computer that is still all of it, and while
Micro-Manager is busy, it waits.  On Windows the process runs *below
normal*.  On macOS it runs in the background state, which also lets other
programs' disk access go first.  On Linux it is *nice*; there normal
priority comes back only when SMAPpy is started again.

**Memory.**  No operating system can ask a program to use less memory
without killing it at the limit, so the limit is SMAPpy's own budget:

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
has free and the limit minus what SMAPpy already holds.  The profile is
read where the threads start and where memory is spent, so a flip takes
effect without a restart.  A batch, which runs as a program of its own,
reads the switch when it starts and again before each file.  Another SMAPpy window started from a
terminal is a program of its own too, and has its own limit.

## Controls

### limit resources

The switch.  Tick it when the microscope starts acquiring and untick it
when it stops.  It is the same switch as the gauge in the control
window's status bar and the tick under a fitter's *source*.

### more

Shows the two profiles side by side.  Set them once for this computer.

### cores left free

Cores the profile leaves to every other program.  Two are usually enough
for Micro-Manager and a camera driver.  A fast sCMOS writing to disk at
full frame rate may need more.  0 under *unlimited* uses every core.

### low priority

Whether every other program gets the processor first.  This costs SMAPpy
almost nothing on an idle computer, so leave it on for *limited*.

### memory share

The share of the computer's memory SMAPpy plans with.  Leave the rest
for Micro-Manager's sequence buffer, which is often set to a large part of
the memory.  100 % sets no limit of SMAPpy's own.
