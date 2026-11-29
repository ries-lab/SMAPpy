"""The space-time motion filter (`smappy.motion_filter`) on small synthetic
movies with known spots: a walker is found at its velocity, a stuck spot
and a blinking one are not, and the frames shuffled find nothing."""
import numpy as np

from smappy import motion_filter as mf

SIGMA = 1.2      # px
BG = 13.0        # photons per pixel, the far-red half


def _spot(xx, yy, cx, cy, n):
    return n / (2 * np.pi * SIGMA ** 2) * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * SIGMA ** 2))


def movie(T=60, size=64, walkers=(), stuck=(), flashes=(), seed=0):
    """Photons: Poisson background plus walkers (x0, y0, vx, vy, photons),
    stuck spots (x, y, photons) and flashes (x, y, frame, photons)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size].astype(float)
    m = np.full((T, size, size), BG)
    for t in range(T):
        for x0, y0, vx, vy, n in walkers:
            m[t] += _spot(xx, yy, x0 + vx * t, y0 + vy * t, n)
        for x, y, n in stuck:
            m[t] += _spot(xx, yy, x, y, n)
        for x, y, f, n in flashes:
            if t == f:
                m[t] += _spot(xx, yy, x, y, n)
    return rng.poisson(m).astype(np.float32)


def score_of(m, speeds=(0.2, 0.4, 0.6, 0.8)):
    s = mf.remove_background(m)
    s /= mf.noise_map(s)
    return mf.motion_score(s, mf.velocity_bank(speeds, 16, zero=True))


def test_the_window_parts_are_three_runs_of_three_frames_centred_on_t():
    assert mf.window_parts() == ((-4, -1), (-1, 2), (2, 5))
    assert mf.window_parts(2, 4) == ((-3, 1), (1, 5))


def test_a_walker_scores_high_where_it_is_and_at_its_velocity():
    v = (0.45, -0.25)
    r = score_of(movie(walkers=[(15, 40, v[0], v[1], 200)]))
    for t in (10, 30, 50):
        x, y = 15 + v[0] * t, 40 + v[1] * t
        peak = np.unravel_index(np.argmax(r.score[t]), r.score[t].shape)
        assert abs(peak[0] - y) <= 1 and abs(peak[1] - x) <= 1
        assert r.score[t][peak] > 10
        found = r.velocities[r.index[t][peak]]
        assert np.hypot(*(found - v)) < 0.2


def test_the_window_running_off_the_movie_scores_minus_infinity():
    r = score_of(movie(T=20, walkers=[(15, 40, 0.4, 0, 200)]))
    assert np.isneginf(r.score[:4]).all() and np.isneginf(r.score[-4:]).all()
    assert np.isfinite(r.score[4:-4]).all()


def test_a_stuck_spot_and_flashes_are_not_found_as_walkers():
    m = movie(stuck=[(32, 32, 400)], flashes=[(20, 20, f, 600) for f in range(5, 55, 7)])
    r = score_of(m)
    peaks = mf.find_peaks(r, 6.0)
    path = mf.link_paths(peaks)
    assert not mf.walking_paths(peaks, path)["walking"].any()


def test_the_detector_finds_the_walkers_and_their_velocities():
    walkers = [(10, 12, 0.5, 0.2, 150), (50, 50, -0.3, -0.4, 150), (12, 50, 0.6, -0.1, 150)]
    peaks, path, walk, _ = mf.detect_walkers(movie(walkers=walkers, seed=3), (0.2, 0.4, 0.6, 0.8))
    assert len(walk["id"]) == 3
    for x0, y0, vx, vy, _n in walkers:
        # the path whose points lie on this walker's line
        best = min(range(3), key=lambda i: np.mean(np.hypot(
            peaks["x"][path == walk["id"][i]] - (x0 + vx * peaks["t"][path == walk["id"][i]]),
            peaks["y"][path == walk["id"][i]] - (y0 + vy * peaks["t"][path == walk["id"][i]]))))
        assert abs(walk["vx"][best] - vx) < 0.05 and abs(walk["vy"][best] - vy) < 0.05


def test_shuffled_frames_find_no_walker():
    m = movie(walkers=[(10, 12, 0.5, 0.2, 150), (50, 50, -0.3, -0.4, 150)], seed=4)
    _, _, walk, _ = mf.detect_walkers(mf.shuffle_frames(m, 1), (0.2, 0.4, 0.6, 0.8))
    assert len(walk["id"]) == 0


def test_the_static_median_removes_a_stuck_spot_and_keeps_a_walker():
    m = movie(walkers=[(10, 32, 0.5, 0, 300)], stuck=[(50, 20, 300)], T=40)
    s = mf.remove_background(m)
    t = 20
    assert s[t, 20, 50] < 0.2 * s[t, 32, 20]


def test_own_frames_picks_one_colours_frames():
    assert mf.own_frames([1, 2, 1, 2, 1], 2).tolist() == [1, 3]


def test_the_velocity_projection_colours_a_walker_by_its_direction():
    r = score_of(movie(walkers=[(10, 32, 0.5, 0, 300)]))
    rgb = mf.velocity_projection(r)
    assert rgb.shape == (64, 64, 3)
    on = rgb[32, 25]
    assert on.max() > 0.5 and on[0] > on[1] and on[0] > on[2]      # moving +x: red
    assert rgb[5, 5].max() < 0.2


def test_a_kymograph_of_a_walker_shows_a_line_at_its_speed():
    m = movie(walkers=[(10, 32, 0.5, 0, 300)])
    t = np.arange(10, 50)
    img, pos, f = mf.kymograph(m, 10 + 0.5 * t, np.full(len(t), 32.0), t)
    ridge = pos[np.argmax(img, axis=1)]
    slope = np.polyfit(f, ridge, 1)[0]
    assert abs(slope - 0.5) < 0.05
