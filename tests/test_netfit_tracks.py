"""netfit's tracks pilot (docs/decode/tracks-plan.md): moving molecules in the simulator, the track outputs and
their loss, close pairs on purpose, and the slots' extraction."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from smappy.io.calibration import SplineCalibration
from smappy.netfit import extract, loss, motion, network
from smappy.netfit.render import SplineRenderer
from smappy.netfit.settings import CameraModel, Part, Parts, SimulationSettings
from smappy.netfit.simulate import draw_batch, emitters

CAM = CameraModel(conversion=5.0, offset=398.6, em_gain=100.0, read_noise_e=58.8, qe=1.0, pixel_nm=(117.0, 127.0))


def _calibration():
    _z, y, x = np.mgrid[:21, :17, :17].astype(float)
    v = np.exp(-.5 * ((x - 8.5) ** 2 + (y - 8.5) ** 2) / 1.3 ** 2) / (2 * np.pi * 1.3 ** 2)
    from smappy.calibrate.core import spline_coefficients
    return SplineCalibration(spline_coefficients(v), 50., 10., x0=8.0, psf=v, parameters={})


def _batch(seed=0, **motion_settings):
    sim = SimulationSettings(frame_px=40, window=7, density_per_40px=20.0, movie_windows=4,
                             target_photons_min=100.0, motion=motion_settings)
    g = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    return draw_batch(SplineRenderer(_calibration()), sim, CAM, 16, g)


def test_moving_targets_sit_on_their_tracks_at_the_middle_frame_and_move_as_their_state_says():
    b = _batch()
    m, mid = b.motion, 3
    assert torch.allclose(m["xy"][:, :, mid][b.mask], b.xyz[..., :2][b.mask])
    alive = m["alive"][:, :, mid + 1] & b.mask
    step = (m["xy"][:, :, mid + 1] - m["xy"][:, :, mid]).norm(dim=-1)[alive]
    state = m["state"][:, :, mid][alive]
    # still molecules (blinkers, stuck ones, paused walkers) barely move; walkers within their speed range
    assert step[state == motion.STILL].median() < 0.05
    walking = step[state == motion.WALKING]
    assert len(walking) and walking.median() > 0.2 and walking.max() <= 1.5 * 1.01 + 1e-6


def test_planted_crossings_put_a_walker_within_the_closest_approach_of_another_molecule():
    b = _batch(seed=1, cross_share=1.0, cross_pairs=[3, 3], cross_px=1.0, density_per_40px=0.1)
    # with almost no other tracked molecules, each movie's walkers pass a partner within 1 px somewhere
    xy, alive = b.motion["xy"], b.motion["alive"]
    close = 0
    for s in range(len(b.frames)):
        k = b.mask[s] & alive[s].all(1)
        p = xy[s][k]                                                     # (n, T, 2)
        if len(p) < 2:
            continue
        d = (p[:, None] - p[None]).norm(dim=-1).amin(-1)               # closest approach over the window
        close += int((torch.triu(d < 1.05, 1)).sum())
    assert close >= len(b.frames) // 2


def test_close_pairs_are_drawn_lit_together_within_their_distance():
    sim = SimulationSettings(window=5, density_per_40px=20.0, pairs={"share": 1.0, "max_nm": 240.0, "pixel_nm": 120.0})
    g = torch.Generator().manual_seed(2)
    sample, x, y, _z, _flux, per = emitters(sim, 64, g, "cpu")
    n = len(sample) // 2
    d = torch.hypot(x[n:] - x[:n], y[n:] - y[:n])
    assert torch.equal(sample[n:], sample[:n]) and d.max() <= 2.0 + 1e-6
    assert torch.equal(per[n:] > 0, per[:n] > 0)


def _parts(track=None, slots=1):
    bb = {"features": 8, "depth_frame": 1, "depth_union": 1, "slots": slots, "track": track}
    return Parts(backbone=Part("unet2", bb), time_model=Part("frame_stack", {}),
                 loss=Part("mixture", {"track": {}}))


def test_track_outputs_come_after_every_other_channel_once_per_slot():
    m = network.build(_parts({"offsets": True, "state": 3}, slots=2), 7)
    lay = m.layout
    plain = network.Layout(slots=2)
    assert lay.trk == plain.channels and lay.channels == plain.channels + 2 * (8 + 3)
    assert lay.trk_state == lay.trk + 2 * 8
    out = m(torch.zeros(1, 7, 16, 16))
    assert out.shape[1] == lay.channels


@pytest.mark.parametrize("pruned", ["presence", "lag2", "anchor"])
def test_a_model_with_the_pilots_pruned_outputs_is_refused_with_why(pruned):
    with pytest.raises(ValueError, match="no longer read"):
        network.build(_parts({"offsets": True, "state": 3, pruned: True}), 7)
    # written as off, as the pilot's settings did, it is no output at all
    assert network.build(_parts({"offsets": True, "state": 3, pruned: False}), 7).layout.channels == \
        network.build(_parts({"offsets": True, "state": 3}), 7).layout.channels


def test_the_track_factors_teach_the_offsets_on_the_mixtures_held_weights():
    b = _batch(seed=3)
    sc = network.Scaling.for_simulation(SimulationSettings())
    track = {"offsets": True, "state": 3, "sigma_floor_px": 0.05}
    torch.manual_seed(0)
    m = network.build(_parts(track), 7)
    x = (b.movie - sc.input_offset) / sc.input_scale
    out = m(x, b.movie_windows)
    mixture = loss.terms(out, b, sc, layout=m.layout, track={})["mixture"]
    # the pilot's jobs wrote "joint": false, which is what is done; the joint form is gone
    assert torch.allclose(mixture, loss.terms(out, b, sc, layout=m.layout, track={"joint": False})["mixture"])
    with pytest.raises(ValueError, match="joint track loss was removed"):
        loss.terms(out, b, sc, layout=m.layout, track={"joint": True})
    mixture.sum().backward()
    assert m.heads["trk_off"].net[-1].weight.grad.abs().sum() > 0
    assert m.heads["trk_state"].net[-1].weight.grad.abs().sum() > 0
    # the floor holds the offsets' sigma off zero
    assert out[:, m.layout.trk + 4:m.layout.trk + 8].min() >= 0.05 - 1e-6


def test_slot_peak_gives_two_molecules_where_two_slots_place_them_apart_or_move_them_differently():
    lay = network.Layout(slots=2, track_off=True)
    out = torch.zeros(1, lay.channels, 20, 20)
    out[:, lay.sig(0):lay.sig(0) + 4] = 0.5
    out[:, lay.sig(1):lay.sig(1) + 4] = 0.5
    for i in (5, 12, 16):
        out[0, lay.p(0), i, i] = out[0, lay.p(1), i, i] = 0.5
    out[0, lay.xyz(0), 12, 12], out[0, lay.xyz(1), 12, 12] = -0.4, 0.4              # apart: two
    out[0, lay.trk + 4, 16, 16], out[0, lay.trk + 6, 16, 16] = -1.0, 1.0           # together, one moves: two
    sc = network.Scaling(100.0, 100.0, 10000.0, 100.0, 300.0)
    e = extract.extract(out, sc, 0.5, "slot_peak", 1, layout=lay)
    found = sorted((round(float(x), 1), round(float(y), 1)) for x, y in zip(e["x"], e["y"]))
    assert found == [(5.0, 5.0), (11.6, 12.0), (12.4, 12.0), (16.0, 16.0), (16.0, 16.0)]
