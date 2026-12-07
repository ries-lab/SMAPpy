---
version: "1"
covers: [smappy.plugins.mark_region.MarkRegion, smappy.plugins.mark_region.mark, smappy.plugins.mark_region.image_region, smappy.masks.image_mask, smappy.masks.otsu_threshold]
---

## What it does

Writes an attribute onto every localization: 1 if it lies inside a region,
0 if not.  The region is the ROI drawn in the render window, the ROI
manager's included [ROIs](plugin:Panels/Glossary), or an **image above a
threshold** -- a widefield picture of mitochondria, a cell outline, any
image layer.  The attribute is called
`in_mask` unless named otherwise.

Nothing is removed or hidden.  What the attribute is for is decided
afterwards:

* **a filter** on it, in the Render tab, shows the localizations inside
  only (`in_mask` from 0.5);
* **per cluster or per ROI**, [Region statistics](plugin:Analysis/Measure/Region statistics)
  with `in_mask` ticked gives its mean in each region -- the share of the
  region's localizations inside the mask -- beside the other numbers, so
  the clusters on the mitochondria and those off them can be told apart and
  compared;
* **in a script**, a column like any other.

To drop or hide the localizations outside a region instead, use
[Remove Localizations](plugin:Analysis/Process/Remove Localizations), which
reads the same regions.

## How it works

**The drawn ROI and the ROIs** are the shapes as they are: a localization
inside the shape is inside.  For the ROI manager's ROIs, inside any
included ROI of its file.

**An image** is a mask without any shape being drawn.  Each localization
reads the image pixel it lies on -- the image's own place and pixel size,
as the render window draws it -- and is inside where that pixel is at or
above the threshold.  A localization beyond the image's edge is outside.
The mask can have any shape: a network with holes, many pieces.

**The threshold** is Otsu's (Otsu 1979) unless typed: the level that
splits the image's pixel values best into two groups, dim and bright.  It
suits a picture with a clear background and foreground.  For a picture
whose bright part is small, or uneven in brightness across the field, type
it -- or clean the image first with
[Process image](plugin:Analysis/Process/Process image) (background
subtraction, local contrast) and use the processed image.

```figure-setup
from smappy.images import ImageData
from smappy.masks import image_mask, otsu_threshold
rng = np.random.default_rng(2)
yy, xx = np.mgrid[0:60, 0:60]
# a curved tube, as a widefield picture of one mitochondrion would show it
centre = 30 + 12 * np.sin(xx / 9.0)
data = 80 + 900 * np.exp(-((yy - centre) / 4.0) ** 2) + rng.normal(0, 25, (60, 60))
image = ImageData(data.astype(np.float32), pixelsize=100.0, name="widefield")
# localizations: most along the tube, some everywhere
n_on, n_off = 3000, 1500
x_on = rng.uniform(0, 6000, n_on)
y_on = (30 + 12 * np.sin(x_on / 900.0)) * 100 + rng.normal(0, 120, n_on)
x = np.concatenate([x_on, rng.uniform(0, 6000, n_off)])
y = np.concatenate([y_on, rng.uniform(0, 6000, n_off)])
inside, level = image_mask(x, y, image)
```

```figure Left: the image, with Otsu's threshold as a contour.  Right: the localizations, coloured by the attribute written -- inside the mask (1) and outside it (0).
fig.set_size_inches(7.5, 3.2)
a, b = fig.subplots(1, 2)
a.imshow(image.data, cmap="gray", origin="lower", extent=(0, 6000, 0, 6000))
a.contour(image.data, levels=[level], colors="C1", origin="lower", extent=(0, 6000, 0, 6000))
a.set_title(f"image, threshold {level:.0f}", fontsize=9)
b.scatter(x[~inside], y[~inside], s=1, color="0.6", label="0: outside")
b.scatter(x[inside], y[inside], s=1, color="C1", label="1: inside")
b.set_aspect("equal"); b.set_xlim(0, 6000); b.set_ylim(0, 6000)
b.legend(fontsize=7, markerscale=6, loc="upper right")
b.set_title("in_mask", fontsize=9)
for ax in (a, b):
    ax.tick_params(labelsize=7)
```

## In detail

The image's plane shown is read (a stack's current plane).  A
localization at $(x, y)$ in nm falls on pixel
$\left(\lfloor (x - x_0)/p_x \rfloor, \lfloor (y - y_0)/p_y \rfloor\right)$,
with $(x_0, y_0)$ the outer corner of the image and $p_x$, $p_y$ its pixel
size; nearest pixel, no interpolation.

Otsu's threshold is computed over a histogram of 256 bins of the plane's
finite values: for every level, the pixels below and above it form two
classes with weights $w_0$, $w_1$ and means $\mu_0$, $\mu_1$, and the level
with the largest $w_0 w_1 (\mu_0 - \mu_1)^2$ is taken.  When a range of
levels splits the pixels alike (an empty stretch of the histogram between
the two groups), the middle of it is taken, not its first bin, which would
sit on the edge of the dim pixels' noise.

The attribute is a number, 1 or 0, merged by its **mean** when blinks are
merged: a blink of localizations on both sides of the edge carries the
share of them inside.  Running again replaces it.

## Parameters

### region
*the drawn ROI* needs an ROI in the render window, *all included ROIs* at
least one used ROI in the ROI manager, *an image above a threshold* an image
open in the session.

### image.image
Empty takes the image the first image layer shows.  Any image the session
has open: a widefield picture opened with File > Open, or one that
[Process image](plugin:Analysis/Process/Process image) made from it.

### image.threshold
Check Otsu's on the preview: it says how many localizations would be inside.
A share near 0 or 100 % means the threshold did not find the structure.

### image.level
In the image's own values, as the image layer's contrast shows them.

### attribute
Keep `in_mask` unless two masks are kept side by side -- `on_mito` and
`in_nucleus`, say.  A measured attribute (`photons`, ...) is refused, since
it would be overwritten.

## Output

The attribute on every localization, and a line saying how many are inside
and what share that is.  A warning when none or every one is inside, which
usually means the region or the threshold is not what was meant.

## References

* Otsu N (1979). A threshold selection method from gray-level histograms.
  *IEEE Trans Syst Man Cybern* 9:62–66.
  [doi:10.1109/TSMC.1979.4310076](https://doi.org/10.1109/TSMC.1979.4310076)
