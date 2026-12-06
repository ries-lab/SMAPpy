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


def test_two_interleaved_pieces_of_one_walker_are_joined_and_a_neighbour_beside_it_is_not():
    from smappy.tracking.stitch import stitch_lines
    rng = np.random.default_rng(0)
    f = np.arange(30)
    x, y = 0.4 * f + rng.normal(0, 0.1, 30), rng.normal(0, 0.1, 30)
    tid = np.zeros(30, np.int64)
    tid[12:] = 1
    tid[[14, 17, 19]] = 0                         # piece 0 keeps a few frames inside piece 1's run: interleaved
    # a neighbour 1.5 px off, walking the other way, frames 10 - 25
    fn = np.arange(10, 26)
    xn, yn = 12 - 0.4 * (fn - 10) + rng.normal(0, 0.1, 16), 1.5 + rng.normal(0, 0.1, 16)
    out = stitch_lines(np.r_[tid, np.full(16, 2)], np.r_[f, fn], np.r_[x, xn], np.r_[y, yn],
                       loc_err=np.full(46, 0.1))
    assert len(np.unique(out[:30])) == 1
    assert out[30] != out[0]


def _segment_cues(state, n):
    p = np.zeros((n, 3))
    p[:, state] = 1.0
    return {"p_still": p[:, 0], "p_walk": p[:, 1], "p_diff": p[:, 2]}


def test_segments_join_a_diffuser_across_a_jump_its_own_jumps_make_likely_and_not_a_far_one():
    from smappy.tracking.stitch import stitch_segments
    rng = np.random.default_rng(1)
    steps = rng.normal(0, 0.5, (40, 2))
    steps[20] = [0.6, 0.0]                        # an ordinary jump at the break
    pos = np.cumsum(steps, 0)
    f = np.r_[0:20, 21:41]                        # one frame missing between the two segments
    tid = np.r_[[0] * 20, [1] * 20]
    near = stitch_segments(tid, f, pos[:, 0], pos[:, 1], _segment_cues(2, 40), loc_err=np.full(40, 0.05))
    far = pos.copy()
    far[20:] += [4.5, 0.0]                        # nine of its own step sizes away
    apart = stitch_segments(tid, f, far[:, 0], far[:, 1], _segment_cues(2, 40), loc_err=np.full(40, 0.05))
    assert len(np.unique(near)) == 1
    assert len(np.unique(apart)) == 2


def test_segments_join_a_walker_and_the_still_pause_on_its_line_but_not_a_still_spot_beside_it():
    from smappy.tracking.stitch import stitch_segments
    rng = np.random.default_rng(2)
    f = np.arange(20)
    x = np.where(f < 12, 0.4 * f, 0.4 * 11.5) + rng.normal(0, 0.05, 20)
    y = rng.normal(0, 0.05, 20)
    tid = np.r_[[0] * 12, [1] * 8]
    cues = {k: np.r_[_segment_cues(1, 12)[k], _segment_cues(0, 8)[k]] for k in ("p_still", "p_walk", "p_diff")}
    joined = stitch_segments(tid, f, x, y, cues, loc_err=np.full(20, 0.05))
    y2 = y.copy()
    y2[12:] += 2.0
    kept = stitch_segments(tid, f, x, y2, cues, loc_err=np.full(20, 0.05))
    assert len(np.unique(joined)) == 1
    assert len(np.unique(kept)) == 2


def test_a_pause_inside_a_walk_is_split_off_and_a_frame_called_still_is_not():
    from smappy.tracking.stitch import split_pauses
    f = np.arange(30)
    p = np.full(30, 0.1)
    p[10:18] = 0.9                                # an eight-frame pause
    p[24] = 0.9                                   # one frame called still inside the walk
    out = split_pauses(np.zeros(30, np.int64), f, p)
    assert len(np.unique(out[10:18])) == 1 and out[10] != out[0]
    assert (out[:10] == 0).all() and (out[18:] == 0).all()


def _state_cues(n, still, walk, diff, v=0.0):
    return {"off_dx_px": np.full(n, -v), "off_dy_px": np.zeros(n), "off_sx_px": np.full(n, 0.15),
            "off_sy_px": np.full(n, 0.15), "p_still": np.full(n, still), "p_walk": np.full(n, walk),
            "p_diff": np.full(n, diff)}


def test_states_keep_a_walker_whole_through_frames_called_still_and_leave_a_stuck_neighbour_apart():
    from smappy.tracking.states import StateOptions, link_states, link_states_both
    rng = np.random.default_rng(3)
    f = np.arange(40)
    x, y = 0.5 * f + rng.normal(0, 0.05, 40), rng.normal(0, 0.05, 40)
    cw = _state_cues(40, 0.1, 0.85, 0.05, v=0.5)
    # the walker called still, its offset lost -- once its line is known (two such frames at the 9th and 10th
    # localization are cut at the tuned cost, `StateOptions.max_cost` 3: a link's price for fewer wrong joins)
    for k in (13, 14, 20, 27, 28, 29):
        cw["p_still"][k], cw["p_walk"][k], cw["off_dx_px"][k] = 0.7, 0.25, 0.0
    # a stuck molecule beside the walk's middle, 0.4 px off the line
    fs = np.arange(40)
    xs, ys = 10.0 + rng.normal(0, 0.05, 40), 0.4 + rng.normal(0, 0.05, 40)
    cs = _state_cues(40, 0.9, 0.05, 0.05)
    cue = {k: np.r_[cw[k], cs[k]] for k in cw}
    for link, more in ((link_states, {}), (link_states, {"lookahead": 2}), (link_states_both, {})):
        out = link(np.r_[f, fs], np.r_[x, xs], np.r_[y, ys], cue, loc_err=np.full(80, 0.05),
                   options=StateOptions(**more))
        assert len(np.unique(out[:40])) == 1, (link.__name__, more)
        assert len(np.unique(out[40:])) == 1 and out[40] != out[0], (link.__name__, more)


def test_the_line_veto_cuts_a_walk_carried_onto_a_stuck_molecule_and_leaves_a_straight_walk_whole():
    from smappy.tracking.cut import cut_lines
    rng = np.random.default_rng(5)
    f = np.arange(30)
    x = np.where(f < 15, 0.5 * f, 7.0 + 0.4) + rng.normal(0, 0.05, 30)     # walks, then sits beside its line
    y = np.where(f < 15, 0.0, 0.4) + rng.normal(0, 0.05, 30)
    pw = np.where(f < 15, 0.9, 0.1)
    out = cut_lines(np.zeros(30, int), f, x, y, loc_err=np.full(30, 0.05), p_walk=pw)
    assert len(np.unique(out)) == 2 and abs(np.flatnonzero(np.diff(out))[0] + 1 - 15) <= 1
    straight = cut_lines(np.zeros(30, int), f, 0.5 * f + rng.normal(0, 0.05, 30), rng.normal(0, 0.05, 30),
                         loc_err=np.full(30, 0.05), p_walk=np.full(30, 0.9))
    assert len(np.unique(straight)) == 1
