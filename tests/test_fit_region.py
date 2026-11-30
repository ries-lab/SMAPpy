"""The fit region: shapes drawn on the preview's frame decide which
candidates are fitted."""
import numpy as np
import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
from matplotlib import pyplot as plt    # noqa: E402

from smappy.plugins import Context                                   # noqa: E402
from smappy.plugins.fit import GaussianFit, in_region                # noqa: E402
from smappy.session import Session                                   # noqa: E402
from test_preview import settings_for, stack                         # noqa: E402,F401

# the stack's four emitters, (x, y) in frame pixels
EMITTERS = ((12, 10), (40, 10), (20, 34), (48, 34))


def rect(kind, x0, y0, x1, y1, shape="rectangle"):
    return {"kind": kind, "shape": shape, "points": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]}


def test_include_shapes_add_up_and_exclude_shapes_cut_out():
    x = np.array([5.0, 15.0, 25.0, 35.0])
    y = np.zeros(4)
    assert in_region(x, y, []).all()                               # no shapes: all
    left = rect("include", 0, -1, 20, 1)
    right = rect("include", 30, -1, 40, 1)
    assert in_region(x, y, [left]).tolist() == [True, True, False, False]
    assert in_region(x, y, [left, right]).tolist() == [True, True, False, True]
    hole = rect("exclude", 10, -1, 20, 1)
    assert in_region(x, y, [left, right, hole]).tolist() == [True, False, False, True]
    assert in_region(x, y, [hole]).tolist() == [True, False, True, True]  # only out


def fitted_xy(stack, shapes, use=True):
    settings = settings_for(GaussianFit, stack)
    settings.region.shapes = shapes
    settings.region.use = use
    settings.output.path = str(stack.with_suffix(".h5"))
    locs = GaussianFit().run(Context(), settings).locs
    return np.column_stack([np.asarray(locs["x_nm"]) / 100, np.asarray(locs["y_nm"]) / 100])


def near(xy, emitter):
    return bool((np.hypot(xy[:, 0] - emitter[0], xy[:, 1] - emitter[1]) < 2).any())


def test_only_the_emitters_in_the_region_are_fitted(stack):
    top = rect("include", 0, 0, 60, 22)
    xy = fitted_xy(stack, [top])
    assert near(xy, EMITTERS[0]) and near(xy, EMITTERS[1])
    assert not near(xy, EMITTERS[2]) and not near(xy, EMITTERS[3])
    left_out = fitted_xy(stack, [rect("exclude", 30, 0, 60, 22)])
    assert not near(left_out, EMITTERS[1])
    assert all(near(left_out, e) for e in (EMITTERS[0], EMITTERS[2], EMITTERS[3]))
    # unticked: the shapes are kept and the whole frame is fitted
    assert all(near(fitted_xy(stack, [top], use=False), e) for e in EMITTERS)


def test_the_preview_declares_its_frame_drawable_and_finds_only_inside(stack):
    settings = settings_for(GaussianFit, stack)
    settings.region.shapes = [rect("include", 0, 0, 30, 22)]
    result = GaussianFit().preview(Context(), settings, frame=0)
    assert result.data["candidates"] == 1
    edit = result.plot.edit
    assert edit.field == "region.shapes" and edit.panel == 0
    assert edit.shapes == settings.region.shapes
    plt.close("all")


def test_a_shape_drawn_on_the_preview_goes_into_the_form(stack):
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui.figures import FigurePane
    from smappy.gui.plugin_panel import PluginPanel

    session = Session()
    panel = PluginPanel(GaussianFit, session)
    panel.form.set_values({"source.path": str(stack), "camera.conversion": 1.0,
                           "camera.offset": 100.0, "camera.pixelsize_um": 0.1,
                           "camera.em_on": False})
    result = panel.plugin.preview(session.context(), panel.form.value(), frame=0)
    panel._show_figures = False
    panel._job = "preview"
    panel._on_done(result)
    pane = FigurePane()
    pane.offer(result.plot)
    pane.draw()
    editor = pane.region_editor
    assert not editor.isHidden() and editor.ax is pane.figure.axes[0]
    editor.arm("exclude")
    drag(editor, (30, 0), (60, 22))
    value = panel.form.value()
    assert value.region.shapes == [rect("exclude", 30, 0, 60, 22)]
    assert "1 left out" in panel.form.fields["region"].fields["shapes"].label.text()
    assert editor.armed() is None                       # one press, one shape
    editor.undo()
    assert panel.form.value().region.shapes == []
    plt.close("all")


# ------------------------------------------------------------ a split chip: copied through the channels
def halves(mirrored=False):
    from smappy.channels import ChannelLayout
    return ChannelLayout([(30, 0, 30, 48), (0, 0, 30, 48)],
                         flips=[(False, False), (mirrored, False)])


def test_a_shape_on_one_channel_is_copied_where_that_sample_lies_in_the_other():
    from smappy.plugins.fit import region_copies
    shape = rect("include", 8, 5, 16, 15)                       # on the left channel, channel 2
    copy, = region_copies([shape], halves())
    np.testing.assert_allclose(np.sort(np.asarray(copy["points"])[:, 0]), [38, 38, 46, 46])
    assert copy["kind"] == "include" and copy["copied_from"] == 1
    # mirrored: the left channel's x runs the other way, and so does the copy
    copy, = region_copies([shape], halves(mirrored=True))
    np.testing.assert_allclose(np.sort(np.asarray(copy["points"])[:, 0]), [43, 43, 51, 51])


def test_a_strip_along_the_seam_crops_both_channels_inner_edges():
    """The usual *leave out*: the DoG's artefacts and scattered light along the boundary.  Each
    side's part is copied onto the other: mirrored, inner edge onto inner edge."""
    from smappy.plugins.fit import channel_region
    strip = rect("exclude", 27, 0, 33, 48)
    judged = channel_region([strip], halves(mirrored=True))
    x = np.array([24.0, 28.0, 31.0, 36.0])
    assert in_region(x, np.full(4, 10.0), judged).tolist() == [True, False, False, True]
    # not mirrored, the inner edge of the left is the outer edge of the right
    judged = channel_region([strip], halves())
    assert not in_region(np.array([2.0]), np.array([10.0]), judged)[0]


def test_a_two_channel_fit_fits_both_channels_in_a_region_drawn_on_one(stack):
    """A *fit in* rectangle on one half of a split chip fitted that half alone (2026-11)."""
    settings = settings_for(GaussianFit, stack)
    settings.channels.split = "two channels"
    settings.channels.layout, settings.channels.main_channel = "right-left", "right"
    settings.region.shapes = [rect("include", 4, 2, 24, 20)]   # the left half's top: (12, 10)
    settings.output.save = False
    locs = GaussianFit().run(Context(), settings).locs
    xy = np.column_stack([np.asarray(locs["x_nm"]) / 100, np.asarray(locs["y_nm"]) / 100])
    assert near(xy, EMITTERS[0]) and near(xy, EMITTERS[1])     # and its copy on the right: (40, 10)
    assert not near(xy, EMITTERS[2]) and not near(xy, EMITTERS[3])
    assert set(np.unique(locs["camera_channel"])) == {0, 1}


def test_a_region_that_leaves_a_channel_nothing_is_said():
    from smappy.plugins.fit import region_problem
    assert region_problem([rect("include", 4, 2, 24, 20)], halves()) is None
    assert region_problem([rect("exclude", 0, 0, 30, 48)], halves()) \
        .startswith("the fit region leaves nothing of channels 1 and 2")
    off = rect("include", 70, 0, 80, 10)                       # beside the frame: no channel
    assert "channels 1 and 2" in region_problem([off], halves())
    assert region_problem([off], None) is None                 # a whole-chip fit: not asked


def test_the_form_says_when_the_region_leaves_a_channel_nothing(stack):
    settings = settings_for(GaussianFit, stack)
    settings.channels.split = "two channels"
    settings.channels.layout, settings.channels.main_channel = "right-left", "right"
    settings.region.shapes = [rect("exclude", 0, 0, 60, 48)]
    notice = GaussianFit().describe(None, settings).notice
    assert notice is not None and "leaves nothing" in notice.text


def event(editor, x, y, button=1, key=None, dblclick=False):
    """A matplotlib mouse event at data (x, y) on the editor's panel, as the canvas would send it."""
    from types import SimpleNamespace
    sx, sy = editor.ax.transData.transform((x, y))
    return SimpleNamespace(inaxes=editor.ax, xdata=float(x), ydata=float(y), x=sx, y=sy, button=button,
                           key=key, dblclick=dblclick)


def drag(editor, start, end, button=1):
    editor._button_press(event(editor, *start, button))
    editor._motion_notify(event(editor, *end, button))
    editor._button_release(event(editor, *end, button))


def _edited_pane(stack, shapes):
    """A Preview's figure with the region editor, its shapes written into a list as the form would."""
    pytest.importorskip("PySide6")
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui.figures import FigurePane
    settings = settings_for(GaussianFit, stack)
    settings.region.shapes = shapes
    result = GaussianFit().preview(Context(), settings, frame=0)
    kept = []
    result.plot.edit.on_change = kept.append
    pane = FigurePane()
    pane.offer(result.plot)
    pane.draw()
    return pane.region_editor, kept


def test_a_drag_with_no_button_pressed_draws_nothing(stack):
    editor, kept = _edited_pane(stack, [])
    drag(editor, (5, 5), (25, 20))
    assert kept == [] and editor.shapes == []
    plt.close("all")


def test_a_drawn_rectangle_is_resized_by_its_handle_and_moved_by_its_inside(stack):
    editor, kept = _edited_pane(stack, [rect("include", 0, 0, 30, 22)])
    editor._button_press(event(editor, 15, 10))                 # selects it, shows its handles
    editor._button_release(event(editor, 15, 10))
    assert editor.selected == 0 and kept == []
    drag(editor, (30, 11), (40, 11))                            # its right edge's handle dragged out
    assert kept[-1] == [rect("include", 0, 0, 40, 22)]
    drag(editor, (20, 10), (25, 15))                            # its inside: moved whole
    assert kept[-1] == [rect("include", 5, 5, 45, 27)]
    editor._button_press(event(editor, 55, 45))                 # on no shape: let go
    assert editor.selected is None
    plt.close("all")


def test_a_polygon_is_drawn_by_its_corners_and_edited_by_them(stack):
    editor, kept = _edited_pane(stack, [])
    editor.set_button_shape("exclude", "polygon")
    assert editor.buttons["exclude"].text() == "leave out: polygon"
    editor.arm("exclude")
    for x, y in ((5, 5), (25, 5), (15, 20), (5, 5)):           # the first corner again closes it
        editor._button_press(event(editor, x, y))
        editor._button_release(event(editor, x, y))
    assert kept[-1] == [{"kind": "exclude", "shape": "polygon", "points": [[5, 5], [25, 5], [15, 20]]}]
    assert editor.armed() is None and editor.selected == 0
    drag(editor, (15, 20), (15, 30))                            # a corner dragged
    assert kept[-1][0]["points"] == [[5, 5], [25, 5], [15, 30]]
    plt.close("all")


def test_the_right_click_menu_changes_a_shape_its_kind_and_deletes_it(stack):
    editor, kept = _edited_pane(stack, [rect("include", 0, 0, 30, 22)])
    menu = editor.menu_for(0)
    action = {a.text(): a for a in menu.actions()}
    action["ellipse"].trigger()
    assert kept[-1] == [rect("include", 0, 0, 30, 22, shape="ellipse")]
    {a.text(): a for a in editor.menu_for(0).actions()}["leave out"].trigger()
    assert kept[-1][0]["kind"] == "exclude" and kept[-1][0]["shape"] == "ellipse"
    {a.text(): a for a in editor.menu_for(0).actions()}["delete"].trigger()
    assert kept[-1] == []
    editor.undo()
    assert kept[-1][0]["kind"] == "exclude"
    # on empty space the menu offers clear all, never clearing at once
    empty = {a.text(): a for a in editor.menu_for(None).actions()}
    assert set(empty) == {"clear all regions", "undo"} and kept[-1] != []
    empty["clear all regions"].trigger()
    assert kept[-1] == []
    plt.close("all")


def test_an_ellipse_keeps_what_lies_inside_it_and_not_its_corners():
    from smappy.drawn_region import in_region, make, mask
    ellipse = make("include", "ellipse", [[0, 0], [20, 10]])
    assert in_region(np.array([10.0, 1.0, 10.0]), np.array([5.0, 1.0, 0.0]), [ellipse]).tolist() == \
        [True, False, True]
    m = mask([ellipse], (11, 21))
    assert m[5, 10] and m[0, 10] and m[5, 0] and not m[0, 0] and not m[10, 20]
    # a hole cut by an ellipse out of a rectangle
    hole = make("exclude", "ellipse", [[8, 3], [12, 7]])
    assert not in_region(np.array([10.0]), np.array([5.0]), [rect("include", 0, 0, 20, 10), hole])[0]


def test_old_shapes_and_an_old_box_region_still_load():
    from smappy.drawn_region import RegionSettings, normalise
    old = {"kind": "include", "points": [[0, 0], [4, 0], [4, 4], [0, 4]]}
    triangle = {"kind": "exclude", "points": [[0, 0], [4, 0], [2, 3]]}
    assert [s["shape"] for s in normalise([old, triangle])] == ["rectangle", "polygon"]
    assert RegionSettings(shapes=[old]).shapes[0]["shape"] == "rectangle"
    box, = normalise((10, 20, 5, 4))                           # (x, y, width, height): pixels 10..14, 20..23
    assert box == rect("include", 10, 20, 14, 23)


def test_the_mask_keeps_the_same_candidates_as_the_shapes():
    from smappy.drawn_region import keep, make, mask
    shapes = [make("include", "ellipse", [[3.2, 2.7], [40.6, 30.1]]), rect("exclude", 10, 10, 20, 15),
              {"kind": "exclude", "points": [[25, 5], [35, 8], [30, 20]]}]
    gy, gx = np.mgrid[0:40, 0:50]
    assert (keep(gx.ravel(), gy.ravel(), mask(shapes, (40, 50))) ==
            in_region(gx.ravel(), gy.ravel(), shapes)).all()


def test_a_region_mask_on_a_mirrored_channel_is_cut_as_the_frames_are():
    from smappy.drawn_region import channel_masks, keep
    layout = halves(mirrored=True)
    shape = rect("include", 35, 5, 45, 15)                      # on channel 0, the right half
    masks = channel_masks([shape], layout)
    assert masks.shape == (2, 48, 30)
    gy, gx = np.mgrid[0:48, 0:30]
    for c in range(2):                                         # the mask agrees with the shapes judged on the frame
        assert (masks[c].ravel() == keep(gx.ravel(), gy.ravel(), [shape], layout, c)).all()
    assert masks[1].sum() == masks[0].sum() > 0
