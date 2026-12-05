import numpy as np

from smappy.tracking.stitch import StitchOptions, fill_gaps, stitch


def _walker(frames, v=0.5, y0=0.0):
    f = np.asarray(frames)
    return f, v * f, np.full(len(f), y0, float)


def _cues(n, v=0.5, walk=0.8, still=0.1, diff=0.1):
    return {"off_dx_px": np.full(n, -v), "off_dy_px": np.zeros(n), "off_sx_px": np.full(n, 0.1),
            "off_sy_px": np.full(n, 0.1), "p_still": np.full(n, still), "p_walk": np.full(n, walk),
            "p_diff": np.full(n, diff)}


def test_a_walker_cut_in_three_with_a_gap_is_joined_into_one_track():
    f, x, y = _walker(np.r_[0:10, 10:20, 21:30])
    tid = np.r_[[0] * 10, [1] * 10, [2] * 9]
    out = stitch(tid, f, x, y, _cues(len(f)))
    assert len(np.unique(out)) == 1 and out[0] >= 0


def test_two_walkers_on_parallel_lines_are_not_joined_across():
    # walker A frames 0-9 at y=0, walker B starts at frame 10 at y=5 px: the motion puts A's next place at y=0
    fa, xa, ya = _walker(np.arange(10))
    fb, xb, yb = _walker(np.arange(10, 20), y0=5.0)
    f, x, y = np.r_[fa, fb], np.r_[xa, xb], np.r_[ya, yb]
    out = stitch(np.r_[[0] * 10, [1] * 10], f, x, y, _cues(20))
    assert out[0] != out[-1]


def test_a_walker_reversing_direction_is_not_joined_when_both_walk():
    fa, xa, ya = _walker(np.arange(10))
    fb = np.arange(10, 20)
    xb = xa[-1] - 0.5 * (fb - 9)                  # back the way it came
    f, x, y = np.r_[fa, fb], np.r_[xa, xb], np.r_[ya, np.zeros(10)]
    cues = _cues(20)
    cues["off_dx_px"][10:] = 0.5                  # moving to -x
    out = stitch(np.r_[[0] * 10, [1] * 10], f, x, y, cues, options=StitchOptions(direction=20.0))
    assert out[0] != out[-1]


def test_diffusing_ends_are_left_alone_when_asked():
    f, x, y = _walker(np.r_[0:10, 11:20])
    tid = np.r_[[0] * 10, [1] * 9]
    cues = _cues(len(f), walk=0.1, still=0.1, diff=0.8)
    joined = stitch(tid, f, x, y, cues)
    kept = stitch(tid, f, x, y, cues, options=StitchOptions(max_diff=0.3))
    assert len(np.unique(joined)) == 1
    assert len(np.unique(kept)) == 2


def test_a_still_localization_on_a_walkers_line_fills_its_gap_and_a_stuck_neighbour_does_not():
    f, x, y = _walker(np.arange(10))
    tid = np.zeros(10, np.int64)
    tid[4] = -1                                   # the walker's own localization at frame 4, called still
    # a stuck molecule 3 px off the line, in frames 0 - 9
    fs, xs, ys = np.arange(10), np.full(10, 2.0), np.full(10, 3.0)
    F, X, Y = np.r_[f, fs], np.r_[x, xs], np.r_[y, ys]
    T = np.r_[tid, np.full(10, -1)]
    still = np.r_[np.arange(10) == 4, np.ones(10, bool)]
    out = fill_gaps(T, F, X, Y, still, np.full(20, 0.2), gate=3.0, max_gap=2)
    assert out[4] == 0
    assert (out[10:] == -1).all()
