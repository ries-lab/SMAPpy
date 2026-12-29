# SMAPpy GUI and plugin architecture

The first step of porting SMAP from MATLAB.  Decisions taken 2026-09-04; the
reasoning is here so that it does not have to be re-derived.

## Decisions

* **Toolkit: PySide6 + pyqtgraph** (optional extra `gui`).  napari was
  considered and rejected: its Points layer draws hard-edged markers in an
  8-bit clamped framebuffer, so SMAP's rendering (per-localization Gaussian,
  quantile contrast and gamma applied *after* the sum) cannot be faked with it;
  we would render ourselves and push an image anyway, and napari owns the main
  window.  pyqtgraph gives `ImageItem`/`ViewBox`/`ROI` for 2D now and
  `pyqtgraph.opengl` or vispy for 3D later.  PySide6 is LGPL, which leaves
  SMAPpy's licence open (GPL, with commercial terms possible); PyQt would not.
* **GUI and function are separate.**  Every plugin is callable without the GUI
  and the GUI is generated from the plugin's declaration.  Nothing in
  `smappy.plugins` or `smappy.session` imports Qt.
* **Parameters are a dataclass.**  A plugin's `Settings` is the same object a
  script passes to it.  GUI information (label, unit, bounds, choices, which
  fields are shown by default) lives in `field(metadata=...)` via `param()`
  (`smappy.params`), on the field itself -- also for a settings class of an
  algorithm module such as `DriftSettings`, so that every plugin showing it
  shows it the same.  (A separate `params` dict per plugin was dropped in
  2026-10.)
* **Plugins receive a `Selection`**, not pre-filtered data: many plugins work
  on the filtered set but write back to all localizations (drift: estimate on
  the good ones, correct everything).  `Selection` is a boolean mask plus the
  layer / ROI it came from; the GUI builds it from the Render tab, a script
  builds it from a `LocFilter` or by hand.
* **Results go back through a `Result`**: new localizations (or none), text,
  a plot callback and the settings used.  The session replaces the table,
  pushes what it replaced onto the undo stack under the plugin's name, and
  appends to a history, like SMAP's `addhistory`.  The stack holds whole
  tables and is bounded by memory rather than by a step count, which is
  affordable because the columns a plugin did not touch are shared between
  the two tables -- see `smappy/undo.py`.
* **Layers.**  A `Layer` is a filter plus render and display settings over the
  same table; visible layers are rendered separately and added, as in SMAP.  A
  `Selection` names the layer it was built from.  Each layer keeps its own
  spatial index for now (cheap next to the render; share it if memory bites).
* **The control window's status bar** (2026-12): the message at the left,
  drawn by `gui/status_bar.py`'s line -- cut with "..." where it has no room,
  whole on hover, the last twenty a click away, Qt still holding it
  (`currentMessage`); at the right the mark (`gui/activity.py`): the spinner
  while anything runs, then how the last *proper action* ended -- a plugin's
  Run, *Measure all*, a file opened or saved, an error nobody caught -- grey
  when done, orange with warnings, red when it failed, until the next proper
  action; a Preview, a follow-ROI step or a redraw never replaces it.  A
  click opens the newest outcome not yet looked at (its panel, through
  `ControlWindow.reveal`, and its details); a right click lists the last ten.
  Last, *limit resources* as a gauge, *limited* in orange while on, its
  needle the tier, which a right click chooses (`share_switch.ShareChip`).
* **Layout**: two windows, the render view (most of the screen) and a compact
  control window with tabs Localize / Render / Analysis / ROI (open/save live
  in the File menu).  Inside a
  tab plugins are collapsible sections, one open at a time.  The Render tab
  filters one field at a time: quick buttons for the usual fields, a drop-down
  for the rest, a histogram whose shaded region is the range (dragged to the
  edge = no bound), and the numbers.  Below it an overview of the whole field
  of view, drawn as soon as a table arrives; a click there centres the image.
  *Invert* is the opposite colour at the same brightness (red -> cyan), with
  the box beside it choosing which of the two inversions: *SMAP* is
  `lutinvert`, `sum(c) - c`, so inverted `hot` runs black through teal and
  cyan to white; *grey* is the hue exactly half a turn away at the same
  lightness, so a layer over its own inverse goes grey where the two coincide
  and each keeps its intensity.  They agree on a ramp of one hue and part
  company as soon as a second channel comes up -- the grey one runs on to blue
  where SMAP's saturates at white.  SMAP's is the default, since that is what
  the pictures get compared against.  *White background*, under *more*, is a
  different inversion -- the one wanted once, at the end, for a figure: the
  brightness turned over and the hue kept, whatever the LUT, so `red` runs
  white to red, `hot` white through red and yellow to black (a dim red spot
  becomes a pale pink one, which is ink on paper and not a bug), and `gray` is
  black on white.  It is a property of the picture -- every layer takes it and
  the sum is turned over once, since a white ground added to a white ground
  swallows whatever is drawn on either.  *White background* over the *grey*
  inversion is the plain photographic negative.  A plugin section can be detached
  into its own window (the arrow on its title), so several stay open.  The
  render window has a toolbar, grouped: *ROI* -- left-click draws one
  (click, click; polygon: click per vertex, double-click closes; Escape
  cancels), right-click picks the kind or clears; while the kind is a line,
  its width is a spin box beside it, which resizes the line already drawn --
  then the view (reset, 3D, the layers' layout, the pixel size), and at the
  right edge the assistant's button and ⋯: *Save image...* (a TIFF
  re-rendered at a chosen pixel size, colour or float intensity, with the
  pixel size in the resolution tags), *PNG as displayed...*, the colour bar,
  the keys, *Help*.  The count of what is drawn is in the status bar.  The ROI is a `Region` (`regions.py`)
  in the session; a plugin's `Selection` is the layer's filter *inside* the
  ROI, and it is saved with the file.  A search box
  filters them; once there are many plugins a tree chooser is added for the
  long tail.  Each plugin tab shows the plugins pinned to it (the shipped
  ones from `data/default.gui.yaml`).  The **Plugins**
  menu is the whole tree as nested submenus and opens any of them in a window
  of its own -- pinning is a decision, and this is the way in for a plugin
  used once; *Find a plugin...* (Ctrl+Shift+P) is the same chooser.
* **Defaults**: *merge blinks* on, precision <= 25 nm, log-likelihood >= -2,
  z within +-500 nm, PSF size <= 180 nm for a 2D table, rendering sigma =
  0.5 x precision.  Bounds apply to the grouped and ungrouped table alike.
  Merging blinks (grouping) links within 50 nm and 1 dark frame in xy, as SMAP, and looks at
  x and y only: emitters that close in consecutive frames overlap in the raw
  data and were fitted as one anyway, so the z window that used to be offered
  only split real blinks whose fitted z scatters.  The *merge settings...* button beside *merge blinks* opens
  the dialog for these session-wide settings; OK regroups every layer.

* **Fitters are plugins assembled from parts.**  Source, camera, detection,
  PSF model, fit and output are each a small settings dataclass; a fitter's
  `Settings` has one field per part, which the form shows as a section.  Three
  wrappers so far, Gaussian 2D, Spline 3D and Spline 3D 2C; the first two
  differ only in the model part.  *Spline 3D 2C* is the two-channel workflow:
  it takes a dual-colour bead calibration, finds candidates over the whole
  split frame, combines the two halves' peaks into one list, cuts an ROI in
  each channel and fits the pair at once with x, y and z shared, so z gains
  the sqrt(2) of both channels and the photon ratio -- free, and the colour
  readout -- comes out per localization.  Which parameters are linked is on
  the form, as in SMAP.  *Live* is a checkbox in the source part: keep watching the file.
* **Long plugins stream.**  `run` gets a `stream(event, payload)` callback:
  `"start"` with the view extent, then `"block"` per finished block.  The GUI
  turns that into `Session.begin_live` / `Session.append`, so the image builds
  up during the fit; a script ignores it.
* **Plugins may react to edits.**  `react(changed, settings)` returns values
  to set: choosing a source fills the output path beside it.  The camera
  is not copied in: a field on *auto* shows, greyed, what the camera database
  and the file say (`hints`), and a camera the database does not know is
  added with the camera editor.

* **Several files, one table.**  Loading more files (File -> Add file, or
  several at once) concatenates them, as SMAP does, with a ``filenumber``
  column; unlike columns are joined with NaN (`locs.concat`).  Grouping does
  not link across files.  A layer picks files in its filter: the *file*
  quick button shows a tickable list of names instead of a histogram, and
  the mask composes with the bounds and the ROI, so plugins get it too.
* **Formats are a registry** (`io/formats.py`): SMAPpy HDF5, SMAP
  `_sml.mat` (v7.3 and older), MINFLUX exports (npy, zip, json; last
  iteration, valid only, m -> nm, ``frame`` is the rank in time), and csv
  (ThunderSTORM and SMAP headers recognised; otherwise a mapping dialog,
  also for positions in pixels).  A reader returns SMAPpy's columns and a
  `FileInfo`; SMAP frames become 0-based.
* **Image layers** (`images.py`): a layer is ``"locs"`` or ``"image"``; an
  image holds pixels with a pixel size and origin in nm (from the TIFF
  resolution tags, or asked for) and is resampled onto the view, so LUT,
  contrast and gamma apply unchanged.  Added from the layer strip's ``+``
  menu or File -> Open image; the Render tab shows pixel size, origin and
  a frame slider in place of the filter.

* **Analysis ROIs are part of the session.**  `smappy.roi_manager`'s project
  model (ROIs, review flags, finder provenance, evaluation runs) is backed by
  the session through `SessionROIs`: sources are the session's files, and the
  filters and grouping are the layer's, so an ROI sees what the image shows.
  The project travels in the localization file's metadata, so ROIs and their
  results are saved by *File -> Save* and come back -- geometry, review state,
  the selected ROI -- when the file is opened again.  A run whose data,
  filter or geometry has changed since is reported as outdated rather than
  silently reused.  This is separate from `session.roi`, the rectangle or
  line drawn in the 2D view; *Add the drawn region as an ROI* is the bridge
  between the two.  Choosing and judging ROIs happens in the ROI manager
  window: the file, the zoom and the ROI in three quadrants, the files and
  the ROIs in the fourth, a click in the zoom drafting an ROI that *Add*
  stores.  *Tiles* and a size lay a grid over the file so a dataset can be
  gone through systematically rather than by eye: a click on a tile's edge
  in the file image puts the zoom on it, the arrow keys walk to the next and
  previous one, and the grid follows the file's extent rather than being
  stored, so it never goes stale.  *Polygon* and *Direction* draw an ROI's own outline and its arrow
  in the ROI image.  The ROI tab keeps what applies to every ROI -- geometry, the
  finder, the evaluation.  There is no review step: an ROI counts from the
  moment it is made, and *use* is what excludes one.  Below the ROI list,
  *Per-region steps...* opens the same window the Regions tab does (there is
  one per session), and *plot the ROI's figures* opens the *ROI results*
  window: what the steps drew for the selected ROI, a tab per step and their
  figures
  as tabs inside it, redrawn in place by the next ROI so that stepping down
  the list compares like with like.  Only the evaluator whose tab is open is
  run for its figures, and only the figure whose tab is open is drawn.  The
  numbers come from the stored records, so scrolling costs nothing; a step
  whose result is out of date is measured again and kept, unless
  *measure again when out of date* is off, in which case it is shown as it was
  stored and labelled.  *Statistics* draws the site's localizations, which is
  what its three numbers cannot say: two hundred in a ring and two hundred in
  a smear count the same.  An ROI whose numbers were measured with data or
  parameters that have since changed is listed in amber, and Run in the
  per-region steps window runs only the steps that are out of
  date -- editing one evaluator's parameter costs that evaluator over the
  sites, not the whole pipeline over all of them.
* **The camera is recognised, not typed in.**  On opening an acquisition the
  camera database (`camera_db.py`, `data/cameras.json`) matches one tag of the
  file -- a serial number, a camera ID -- against its cameras, and reads the
  readout mode out of the metadata to get the two numbers Micro-Manager never
  records: the e-/ADU conversion and, for an iXon, the baseline.  What the
  file itself says wins over the database, and what is set in the Localize
  tab wins over both.  A camera that is not recognised is *chosen* rather than
  guessed at, under *camera* in that tab's camera section.  *Camera
  parameters...* opens a window listing every value the fit will use and where
  each came from -- this tag of this file, that readout mode, the database,
  your own setting -- which is the only way to see a conversion that is wrong,
  since a wrong one fits perfectly well.  Hidden until asked for.
* **A result's figures share one window.**  *Plot* opens a window per plugin,
  reused across runs; a plugin with several figures gets them as tabs of it,
  and a tab is torn off into its own window by double-clicking it (Ctrl+D),
  which is how two of them are compared.  Nothing is drawn until it is on
  screen: a run marks every tab stale -- greyed, so the last run's figure is
  not read as this one's -- and redraws only the tab being looked at and any
  torn off.  Beyond one figure there is also an *All* tab: every figure on one
  page as small multiples, each in a subfigure of it -- drawn when it is
  opened, like any other tab, so it costs nothing until it is wanted.  A
  plugin says what it draws with `Result.plot` / `Result.plots`;
  a figure of several panels is a `Plot(draw, panels=n, size=(w, h))`, handed
  the figure instead of one axis.  The window is Qt's rather than pyplot's, so
  a figure lives as long as the window it is in.
* **A tool's figure outlives the run that made it.**  A drift correction
  subtracts a curve and the corrected table no longer says what the curve
  was, so a plugin says what of its result is worth keeping (`Plugin.keep`,
  and `restore` to read it back) and the session writes it into the
  localization file beside the data.  Opening that file again enables *Plot*
  in the plugin's section and draws the curve, with the date of the run in
  the tooltip.  Both drift plugins do it; a plugin that keeps nothing offers
  its figure for as long as the session lasts, as before.
* **PSF calibration is a Qt window in this process** (`calibrate/psf_window.py`),
  opened from the Localize tab (and on its own by `smappy-calibrate`).  It
  holds only widgets: the work is `calibrate.psf_methods` -- for the bead
  average `calibrate.core` and `calibrate.dual`, whose plot pages are
  `calibrate.plots`, functions of the result and of the selected and
  excluded beads that draw onto a matplotlib figure.  Single channel and dual
  colour both run.  (It replaced the *Bead calibration* window,
  `calibrate/qt_gui.py`, retired in 2026-11.)  A saved calibration goes straight into the Spline 3D
  fitter's settings -- or, for a dual-colour one, into Spline 3D 2C's.

## Code map

    smappy/plugins/__init__.py   Plugin, Result, Selection, param(), registry
    smappy/plugins/drift_comet.py  the first plugin: COMET drift correction
    smappy/plugins/drift_rcc.py  RCC, the same contract
    smappy/plugins/fit.py        the parts, and the Gaussian 2D / Spline 3D / 3D 2C fitters
    smappy/dualfit.py            split frames: combining peaks, paired ROIs, the 2C engine
    smappy/session.py            Session: table, files, layers, ROI, undo, history (no Qt)
    smappy/undo.py               the undo/redo stack and what it is allowed to cost
    smappy/io/formats.py         readers: smappy, SMAP, MINFLUX, csv
    smappy/images.py             pixel images as layers
    smappy/regions.py            ROIs and their masks
    smappy/view3d.py             Projection, Slab, engine A, GPU glue (no Qt)
    smappy/gpu.py                the wgpu engine: compute splat, point sprites
    smappy/gui/view3d.py         the 3D window, its panel and mouse
    smappy/gui/roi_tab.py        the ROI tab: geometry, find, evaluate
    smappy/gui/roi_window.py     the ROI manager window: four quadrants
    smappy/calibrate/psf_window.py  PSF calibration in Qt: widgets only
    smappy/calibrate/plots.py    the bead average's pages, drawn onto a matplotlib Figure
    smappy/roi_manager/link.py   the ROI project backed by the session
    smappy/gui/params.py         Settings dataclass -> form widget, and back
    smappy/gui/widgets.py        CollapsibleSection
    smappy/gui/render_view.py    pyqtgraph view that re-renders on pan/zoom
    smappy/gui/render_tab.py     filter ranges, colour, contrast, gamma
    smappy/gui/plugin_panel.py   a plugin as a section: form, Run, result
    smappy/gui/figures.py        a result's figures: one window, a tab each
    smappy/gui/roi_site.py       the ROI results window: a tab per step
    smappy/camera_db.py          the camera database: identify, state, resolve
    smappy/gui/camera_view.py    every camera value, and where it came from
    smappy/plugins/drift_result.py  what a drift plugin keeps in the file
    smappy/gui/app.py            windows, menus, tabs; `smappy-gui`

## Plugin contract

```python
from dataclasses import dataclass
from smappy.plugins import Plugin, Result, Selection, param, register

@dataclass
class Settings:
    radius_nm: float = param(50.0, label="radius", unit="nm", min=0)
    mode: str = param("fast", choices=("fast", "exact"), advanced=True)

@register("Analysis/Cluster/DBSCAN")
class Dbscan(Plugin):
    description = "..."
    Settings = Settings
    def run(self, locs, selection, settings, progress=None) -> Result:
        ...
```

Scripting: `Dbscan()(locs, selection, radius_nm=30)` or
`Dbscan().run(locs, Selection.all(len(locs)), Settings())`.

## Next steps

1. Several ROIs, and the line ROI as a profile tool (SMAP's GUI Format).
2. Per-layer colour for multi-layer images; filter presets.
3. Localize: a stop button; flush fitted blocks on a timer as `LiveFit`
   does, so a sparse live acquisition shows up before 9000 ROIs are in.
4. Tree chooser over the registry; entry points so other packages register plugins.
5. 3D view (`pyqtgraph.opengl`), then retire `viewer.py`.

## 3D viewer: plan (decided 2026-09-05)

### Model

`Projection` (no Qt): rotation (three angles, kept as a 3x3 matrix), the
point the view turns about, zoom (nm per screen pixel), perspective focal
length (None = orthographic), and the **slab**: a box in data coordinates
with centre, size (x, y, z) and an in-plane rotation, which is the 3D ROI.
The slab and the projection are session state next to the ROI, so a script
can set them and every engine and every panel reads the same object.

`Slab.mask(x, y, z)` selects; `Projection.apply(x, y, z)` returns
`(x', y', depth)` in view coordinates, with perspective as a scale by
`1 / (1 + depth / f)`.

### Engines, one interface

    engine.render(layers, projection, fov, preview=False) -> rgb, planes

* **A (first)**: rotate the slab's selected points, then `render_locs` on
  `(x', y')` with each point's own sigma -- the 2D kernel, the layer's
  render and display settings, the same sum-of-Gaussians image as the 2D
  window.  Depth cues as weights and colour: attenuation
  `exp(-depth / lambda)`, colour by depth; later slice opacity (K renders
  composited front to back) and perspective.  Runs on the render worker;
  while the mouse drags, a preview at half resolution and at most ~2 M
  points, the exact image on release.
* **GPU (later)**: instanced quads with the same erf kernel in the shader,
  accumulated additively into a float framebuffer, display pass or readback.
  Library decided then: vispy (OpenGL, deprecated on macOS) or pygfx/wgpu
  (Metal).  Tested image-for-image against A.
* Point-cloud mode (sprites, alpha) comes with the GPU engine.

### Window and controls

A separate 3D window (toolbar: save, presets top/front/side, reset), with
the slab and view controls in a window of their own beside it -- the image
is what one looks at, and it gets the whole window.  Over the image: the
same scale bar as the 2D view, and a tripod of the *box's* own x, y and z,
projected as the data is, so an axis pointing at the viewer is short.
Layers, filters and display stay in the Render tab and drive both windows.
Mouse: left-drag rotates, shift + left-drag or middle-drag pans, wheel
zooms, ctrl + wheel moves the slab along the depth axis, shift + wheel
changes its thickness, alt + wheel (or page up / down) moves the eye and the
centre of rotation along the line of sight.  A drag turns about the middle
of the screen, at the depth the view was framed at, so after a pan to
another part of a large field the turn stays where one is looking; *rotate
about the screen centre* off turns about the slab's centre instead.

The slab has three handles that edit the same box:
1. the 2D window: a rectangle ROI is the footprint; a line ROI is a rotated
   footprint (length x width) whose long axis is x' (SMAP's way); z from
   the layer's z filter until set otherwise;
2. the 3D window: the box is drawn, its faces drag, wheel modifiers above;
3. the side panel: three range sliders with numbers, azimuth / elevation /
   roll dials, presets, and a depth histogram of the slab's localizations.

### Status

Phases 1 and 2 are in (`view3d.py`, `gui/view3d.py`; View -> 3D view,
Ctrl+3): projection and slab in the session, slab from the 2D ROI
(following it until edited by hand), engine A on its own worker with the
half-resolution 2 M-point preview while dragging, the box with draggable
face handles, the mouse as above, the side panel with ranges, angle, dials,
presets, fit, depth attenuation, slice opacity (front-to-back compositing
on the linear planes, exact sum at 0), perspective (a tick and a distance in
µm, ten box lengths by default), colour by depth, a depth histogram, and *plugins use the slab* (the slab as the `Selection`'s
ROI, only while the 3D window is open: closing it lifts the cut, reopening
puts it back, since a restriction nobody can see is one nobody remembers).  Save: PNG as shown, or a TIFF of the slab at a pixel size, colour or
float intensity, with projection and slab in the ImageJ metadata.

Phase 3 is in (`gpu.py`; wgpu a dependency since 0.5.8, the extra ``[gpu]`` before): the GPU engine on wgpu-py
(Metal on macOS, Vulkan / DX12 elsewhere, headless).  A table is uploaded
once (x, y, z, precision, weight, colour value); a compute shader projects,
clips to the slab, derives the sigma as `SigmaSettings` does, and splats the
C++ kernel (same erf integral, same ROI, same normalisation) into 64-bit
fixed-point accumulators with atomics -- exact, where 16-bit float blending
rounds and 32-bit float blending is not offered by this wgpu build.  The
planes come back to the CPU for the display step.  Tested against the CPU
engine image-for-image (< 1e-3 of the maximum in 2D; < 0.02 in RGB tilted
with attenuation, colour by depth and slices).  Depth is defined by the
slab's corners in both engines, so colour scale, slices and attenuation do
not move with the filter.  The points mode draws alpha sprites, back to
front for up to 2 M points, coloured by the field or depth through the LUT.
The 3D panel picks CPU / GPU / GPU points / GPU spheres, point size (nm,
default the shown points' median precision) and alpha (0.05: a point cloud
piles thousands of sprites onto one pixel).  *Spheres* draws
every localization as an opaque shaded sphere impostor (a ray-sphere
intersection per fragment, true depth into a depth buffer shared by all
layers, so overlapping spheres form a surface), then screen-space ambient
occlusion (16 hemisphere samples, 4x4 blur) and Phong shading in a compute
pass.  The occlusion radius defaults to three sphere radii or a twentieth
of the box, whichever is larger: one 10 nm sphere's contact shadow is
invisible at the zoom a whole box is seen at, and the cavities worth seeing
are the cloud's.  Fill-rate bound: ~0.1 s for 2 M points at 900x900.

Measured on an M1 Pro, 5 M points, 900x900: CPU (8 cores) 0.10 s, GPU
0.08 s after a one-time 0.09 s upload -- the gain is rotation without any
re-upload or CPU projection, and scaling to tens of millions; the CPU
engine stays the default.

### Phases

1. `Projection` + slab, slab from the 2D ROI, engine A with rotation, zoom,
   pan and depth attenuation, the window with the mouse, the side panel
   (ranges, dials, presets).  Tests: a rotated render of a known structure
   equals the 2D render of the rotated table; the slab mask; preview vs
   full agree in the limit.
2. Slice opacity, perspective, colour by depth, draggable box faces,
   depth histogram, save at pixel size (TIFF/PNG), a 3D `Selection` for
   plugins (the slab as ROI).
3. GPU engine and point-cloud mode.
