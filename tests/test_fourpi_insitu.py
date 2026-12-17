"""4Pi in situ, SMAPpy's side: the molecules chosen from a fit and cut in every channel
(`calibrate/fourpi_insitu.py`; docs/4pi.md §27).  The learning is uipsf's
(`tests/uipsf_tests/test_fourpi_insitu.py`)."""

from types import SimpleNamespace

import numpy as np

from smappy import fourpi
from smappy.calibrate.fourpi_insitu import FourPiInSituSettings, alone, choose, cut
from smappy.channels import from_corners
from smappy.io.tiff import ImageSource


def _table(n, rng, frames=200):
    return {"x_nm": rng.uniform(1000, 5000, n), "y_nm": rng.uniform(1000, 5000, n),
            "z_env_nm": rng.uniform(-600, 600, n), "photons": rng.lognormal(7, 0.5, n),
            "phase_rad": rng.uniform(-3, 3, n), "frame": rng.integers(0, frames, n)}


def test_molecules_are_chosen_bright_alone_inside_the_range_and_spread_evenly_over_z():
    rng = np.random.default_rng(0)
    locs = _table(20000, rng, frames=20000)
    s = FourPiInSituSettings(molecules=800, z_margin_nm=100, z_bins=4)
    index = choose(locs, 600.0, s)
    assert len(index) == 800 and len(np.unique(index)) == 800
    z, photons = locs["z_env_nm"][index], locs["photons"][index]
    assert np.all(np.abs(z) <= 500) and photons.min() >= np.median(locs["photons"])
    counts = np.histogram(z, np.linspace(-500, 500, 5))[0]
    assert counts.min() >= 190
    odd = choose(locs, 600.0, s, frames=lambda f: f % 2 == 1)
    assert np.all(locs["frame"][odd] % 2 == 1)


def test_a_molecule_with_a_neighbour_in_its_frame_is_not_alone():
    x = np.array([0.0, 500.0, 5000.0, 0.0])
    frame = np.array([1, 1, 1, 2])
    assert alone(x, np.zeros(4), frame, 1000.0).tolist() == [False, False, True, True]


def test_a_neighbour_in_the_frame_beside_counts_but_the_molecules_own_blink_going_on_does_not():
    x = np.array([0.0, 30.0, 600.0, 5000.0, 5020.0])
    frame = np.array([10, 11, 12, 20, 21])
    # 0 and 1 are one blink over two frames; 2 blinks beside 1 a frame later; 3 and 4 another blink, far off
    assert alone(x, np.zeros(5), frame, 1000.0, frames=1, same=100.0).tolist() == [True, False, False, True, True]
    assert alone(x, np.zeros(5), frame, 1000.0).all()          # in its own frame alone, each is


class _Frames(ImageSource):
    def frame(self, index):
        return self.stack[index]


def test_each_molecule_is_cut_in_every_channel_where_the_layout_maps_it():
    """Molecules drawn on a strip of four channels, two mirrored and one shifted by a fraction of a pixel:
    every box is centred on its molecule in every channel, and the remainder in channel 0 is the start's
    x, y."""
    cal = fourpi.model_calibration()
    layout = from_corners([0, 70, 140, 210], [0] * 4, 64, 64, flip_x=[0, 0, 1, 1])
    m = np.eye(3)
    m[0, 2], m[1, 2] = 0.6, -0.4
    layout = layout.with_maps([np.eye(3), np.eye(3), m, np.eye(3)])
    rng = np.random.default_rng(1)
    n = 40
    x, y = rng.uniform(12, 50, (2, n))
    frame = np.arange(n)
    frames = fourpi.render_frames(cal, layout, frame, x, y, np.zeros(n), 20000, phase0=np.zeros(n),
                                  n_frames=n, background=0.0)
    camera = SimpleNamespace(conversion=1.0, offset=0.0, adu_to_photons=1.0, roi_offset=(0, 0),
                             require=lambda *a: None)
    source = _Frames(files=[], shape=frames.shape[1:], dtype=np.float32, n_frames=n, n_frames_declared=n,
                     mm_metadata=None, summary=None)
    source.stack = frames
    px = 100.0
    locs = {"x_nm": layout.on_frame(0, np.c_[x, y])[:, 0] * px, "y_nm": layout.on_frame(0, np.c_[x, y])[:, 1] * px,
            "z_env_nm": np.zeros(n), "photons": np.full(n, 20000.0), "frame": frame}
    got = cut(source, layout, locs, np.arange(n), camera, 11, (px, px))
    assert len(got) == n
    assert np.allclose(got.start["xyz"][:, 0], (x - np.rint(x)) * px)
    assert np.allclose(got.start["xyz"][:, 1], (y - np.rint(y)) * px)
    summed = got.data.sum(0)                                   # every box's light, (C, 11, 11)
    for c in range(4):
        cy, cx = np.unravel_index(np.argmax(summed[c]), summed[c].shape)
        assert (cy, cx) == (5, 5)
    assert np.allclose(got.roi_xy[:, 0], np.rint(np.c_[x, y]))


def test_a_pupil_model_saved_without_its_recipe_is_refused_with_the_way_out(tmp_path):
    # P1's tubulin model (docs/4pi.md §26, §29) was saved the day before pupil models kept their recipe
    import pytest

    from smappy.calibrate.fourpi_insitu import bead_model_of
    cal = fourpi.model_calibration(size=15, z_range_nm=300.0)
    cal.parameters = {"method": "uiPSF v2 4Pi bead model"}
    fourpi.save_fourpi_calibration(tmp_path / "old_4pi.h5", cal)
    with pytest.raises(ValueError, match="learn it again"):
        bead_model_of(tmp_path / "old_4pi.h5")
    cal.parameters = {"method": "IAB from a bead scan"}
    fourpi.save_fourpi_calibration(tmp_path / "average_4pi.h5", cal, overwrite=True)
    with pytest.raises(ValueError, match="bead average"):
        bead_model_of(tmp_path / "average_4pi.h5")


def test_a_better_held_out_likelihood_with_z_on_other_fringes_or_a_moved_period_is_still_warned_of():
    # the 2017-11-28 tubulin (docs/4pi.md §29): 97 nats a molecule better, 15 % on another fringe, 294 -> 282.5 nm
    from smappy.calibrate.fourpi_insitu import FourPiInSituRun, warnings_of
    rng = np.random.default_rng(0)
    z = rng.uniform(-400, 400, 100)
    moved = z + 20 + np.where(rng.random(100) < 0.15, 294.2, 0.0)
    bead = SimpleNamespace(period_nm=294.2)

    def run(z_insitu, objective, period):
        return FourPiInSituRun(None, None, bead, None, np.arange(100), {"bead": 1000.0, "in situ": objective},
                               None, calibration=SimpleNamespace(period_nm=period),
                               held_z={"bead": z, "in situ": z_insitu})

    assert warnings_of(run(z + 20, 900.0, 293.0)) == []
    tubulin = run(moved, 900.0 - 9700, 282.5)
    assert 0.1 < tubulin.other_fringe < 0.2
    text = " ".join(warnings_of(tubulin))
    assert "another fringe" in text and "period moved" in text and "no better" not in text
    assert "no better" in " ".join(warnings_of(run(z, 1000.0, 294.2)))


def test_spline_4pi_says_when_a_registration_would_replace_the_maps_an_in_situ_model_learnt(tmp_path):
    from smappy.fourpi import model_calibration, save_fourpi_calibration
    from smappy.plugins.fit_4pi import (
        FourPiFit,
        FourPiFitSettings,
        FourPiModelSettings,
        FourPiRegistrationSettings,
    )

    def notice(parameters, source):
        cal = model_calibration()
        cal.parameters = parameters
        path = tmp_path / f"{len(list(tmp_path.iterdir()))}_4pi.h5"
        save_fourpi_calibration(path, cal)
        settings = FourPiFitSettings(model=FourPiModelSettings(
            calibration=str(path), registration=FourPiRegistrationSettings(source=source, path="maps.json")))
        state = FourPiFit().describe(None, settings)
        return state.notice.text if state.notice is not None else ""

    in_situ = {"method": "uiPSF v2 4Pi in-situ model", "free": ["ch1.transform", "fourpi.offset"]}
    assert "learnt the channels' maps" in notice(in_situ, "file")
    assert "learnt the channels' maps" in notice({"method": "uiPSF v2 4Pi in-situ model"}, "beads")
    assert "learnt the channels' maps" not in notice(in_situ, "model")
    assert "learnt the channels' maps" not in notice({"method": "uiPSF v2 4Pi in-situ model",
                                                      "free": ["fourpi.coherence"]}, "file")
    assert "learnt the channels' maps" not in notice({"method": "uiPSF v2 4Pi pupil model"}, "file")


def test_learning_the_channels_only_frees_every_maps_the_misalignment_and_the_interference():
    from smappy.calibrate.fourpi_insitu import OFFSET_LOOSE_NM, learnt
    shared = dict.fromkeys(["pupil.phase", "psf.sigma", "fourpi.offset", "fourpi.coherence", "fourpi.balance",
                            "fourpi.delta", "fourpi.share", "ch1.transform", "ch2.transform", "ch3.transform"])
    assert FourPiInSituSettings().learn == "channels"
    assert learnt(FourPiInSituSettings(learn="everything"), shared) == {}
    out = learnt(FourPiInSituSettings(learn="channels"), shared)
    assert set(out["free"]) == set(shared) - {"pupil.phase", "psf.sigma"}
    assert out["offset_sigma_nm"] == OFFSET_LOOSE_NM


def test_other_fringes_are_not_warned_of_where_the_molecules_own_next_blinks_say_in_situ_is_right():
    # the Vienna Nup96 (docs/4pi.md §39): in situ moved 11 % of the molecules to other fringes, and kept a
    # molecule's consecutive blinks on one fringe where the bead model, wrong away from its beads, split them
    from smappy.calibrate.fourpi_insitu import FourPiInSituRun, warnings_of
    rng = np.random.default_rng(0)
    n, period = 1000, 285.0
    truth = rng.uniform(-400, 400, n)
    wrong = rng.random(n) < 0.11                       # where the bead model's fringe is off
    bead_z = truth + np.where(wrong, period, 0.0)
    nxt = rng.random(n) < 0.5                          # half blink on in the next frame
    split = wrong & (rng.random(n) < 0.6)              # ... where the bead model often fits that blink right
    bead_next = np.where(split, truth, bead_z) + rng.normal(0, 5, n)

    def run(insitu_z, insitu_next):
        return FourPiInSituRun(None, None, SimpleNamespace(period_nm=period), None, np.arange(n),
                               {"bead": 1000.0, "in situ": 0.0}, None,
                               calibration=SimpleNamespace(period_nm=period),
                               held_z={"bead": bead_z, "in situ": insitu_z},
                               held_pairs={"bead": (bead_z[nxt], bead_next[nxt]),
                                           "in situ": (insitu_z[nxt], insitu_next[nxt])})

    right = run(truth, truth + rng.normal(0, 5, n))
    assert right.other_fringe > 0.05 and right.blinks_prefer_insitu
    assert right.blinks_apart["in situ"] == 0.0 and right.blinks_apart["bead"] > 0.03
    assert warnings_of(right) == []
    # in situ on other fringes, its blinks split as often as the bead model's: still warned of
    off = truth + np.where(rng.random(n) < 0.11, -period, 0.0)
    doubtful = run(off, off + np.where(rng.random(n) < 0.12, period, 0.0))
    assert not doubtful.blinks_prefer_insitu
    text = " ".join(warnings_of(doubtful))
    assert "another fringe" in text and "blink a fringe apart" in text


def test_a_molecules_next_blink_is_the_nearest_localization_within_the_distance_a_frame_later():
    from smappy.calibrate.fourpi_insitu import next_blinks
    locs = {"x_nm": np.array([0.0, 30.0, 500.0, 1000.0, 1000.0, 3000.0]),
            "y_nm": np.zeros(6), "frame": np.array([5, 6, 6, 5, 7, 6])}
    # 0 blinks on at 30 nm (row 1, not row 2); 3 has nothing a frame later; 5 is in the last frame
    assert next_blinks(locs, [0, 3, 5], 100.0).tolist() == [1, -1, -1]
