"""The cavity's phase of a 4Pi movie: a smooth curve in time and a map over the field (docs/4pi.md §37).

Simulated 4Pi fits (`smappy.simulate.fourpi_drift`) with a known map, cavity and envelope bias.
"""
import numpy as np
import pytest

from smappy.fourpi import cavity_phase, unwrap
from smappy.fourpi_phase import fit_phase
from smappy.locs import Localizations
from smappy.plugins import Context, settings_from
from smappy.plugins.fourpi_z import FourPiZ, FourPiZSettings
from smappy.simulate import simulate_fourpi_drift

FIELD = 10000.0


def wrap(a):
    return np.angle(np.exp(1j * np.asarray(a)))


def cubic(span_rad):
    """A map with every order in it, ``span_rad`` from its lowest to its highest over the field."""
    def shape(x, y):
        u, v = np.asarray(x) / FIELD * 2 - 1, np.asarray(y) / FIELD * 2 - 1
        return 0.7 * u - 0.5 * v + 0.4 * u * v + 0.5 * v ** 2 - 0.4 * u ** 3
    g = np.meshgrid(np.linspace(0, FIELD, 50), np.linspace(0, FIELD, 50))
    size = np.ptp(shape(*g))
    return lambda x, y: shape(x, y) * span_rad / size


def columns(locs):
    return [np.asarray(locs[c], float) for c in ("phase_rad", "phase_err_rad", "z_env_nm", "z_env_err_nm")]


def fitted(locs, truth, placed=True, **settings):
    where = [np.asarray(locs[c], float) for c in ("x_nm", "y_nm")] if placed else [None, None]
    return fit_phase(*columns(locs), np.asarray(locs["frame"]), truth.phase_per_nm, *where, **settings)


def missed(model, locs, truth):
    """The found phase less the true one, per localization, about its mean (the zero of z is free)."""
    e = wrap(model.at(locs["frame"], np.asarray(locs["x_nm"], float), np.asarray(locs["y_nm"], float))
             - truth.cavity_rad[np.asarray(locs["frame"])] - truth.field_rad)
    return e - e.mean()


def wrong(z_nm, truth):
    """The share of localizations on a fringe that is not theirs."""
    period = 2 * np.pi / abs(truth.phase_per_nm)
    return float(np.mean(np.abs(np.asarray(z_nm, float) - truth.xyz_nm[:, 2]) > period / 2))


def z_with(locs, truth, phase0):
    return unwrap(*columns(locs), phase0, truth.phase_per_nm).z_nm


@pytest.mark.parametrize("fringes", [0.7, 1.5])
def test_a_map_over_more_than_half_a_fringe_comes_back_and_the_fringes_are_as_right_as_with_the_true_phase(fringes):
    locs, truth = simulate_fourpi_drift(n_frames=4000, per_frame=10, seed=1, field_rad=cubic(fringes * 2 * np.pi))
    result = FourPiZ().run(Context(locs=locs), FourPiZSettings())
    model = fitted(locs, truth)
    assert model.map.order == 3
    assert missed(model, locs, truth).std() < 0.04               # 2 nm, the curve's error in time included
    best = wrong(z_with(locs, truth, truth.cavity_rad[np.asarray(locs["frame"])] + truth.field_rad), truth)
    flat = wrong(FourPiZ().run(Context(locs=locs), FourPiZSettings(field="flat")).locs["z_nm"], truth)
    assert wrong(result.locs["z_nm"], truth) < best + 0.002
    assert flat > best + 0.01


def test_a_flat_field_is_found_flat_and_made_no_worse():
    for seed in range(3):
        locs, truth = simulate_fourpi_drift(n_frames=3000, per_frame=8, seed=seed)
        model = fitted(locs, truth)
        flat = fitted(locs, truth, order=0)
        assert missed(model, locs, truth).std() < missed(flat, locs, truth).std() + 0.005


def test_the_curve_in_time_is_nearer_the_cavity_than_windows_of_a_thousand_frames():
    locs, truth = simulate_fourpi_drift(n_frames=8000, per_frame=10, seed=2)
    frame = np.asarray(locs["frame"])
    windows = wrap(cavity_phase(*columns(locs), frame, truth.phase_per_nm).at - truth.cavity_rad[frame])
    assert missed(fitted(locs, truth), locs, truth).std() < 0.7 * windows.std()


def test_a_typed_time_scale_sets_how_stiff_the_curve_is():
    locs, truth = simulate_fourpi_drift(n_frames=4000, per_frame=8, seed=2)
    soft, stiff = (fitted(locs, truth, order=0, time_scale=t).curve for t in (200, 4000))
    assert (soft.time_scale, stiff.time_scale) == (200, 4000)
    assert soft.parameters > 5 * stiff.parameters


def test_the_samples_relief_seen_through_a_biased_envelope_is_not_taken_for_a_map():
    """A sample that climbs along x and an envelope that stretches z: phase - k z_env then differs along x,
    though the cavity does not."""
    def bias(z):
        return 0.2 * np.asarray(z)
    locs, truth = simulate_fourpi_drift(n_frames=4000, per_frame=10, seed=3, envelope_scale=1.0,
                                        envelope_bias_nm=bias)
    # keep what lies near a plane climbing 500 nm across the field
    climb = (truth.xyz_nm[:, 0] / FIELD - 0.5) * 500
    near = np.abs(truth.xyz_nm[:, 2] - truth.drift_nm[np.asarray(locs["frame"]), 2] - climb) < 120
    part = locs[near]
    leaked, model = fitted(part, truth, envelope_bias=False), fitted(part, truth)

    def size(m):
        return float(np.std(m.map(np.asarray(part["x_nm"], float), np.asarray(part["y_nm"], float))))
    assert size(leaked) > 0.3
    assert size(model) < 0.35 * size(leaked)
    z = np.linspace(-150, 150, 7)
    found = model.bias(z)
    assert np.abs((found - found.mean()) - (bias(z) - bias(z).mean())).max() < 12


def test_z_is_the_corrected_phase_on_its_fringe_and_a_second_run_starts_from_the_fit():
    locs, truth = simulate_fourpi_drift(n_frames=2000, per_frame=8, seed=4, field_rad=cubic(3.0))
    run = FourPiZ().run(Context(locs=locs), FourPiZSettings(z_scale=0.75))
    out, k = run.locs, truth.phase_per_nm
    corrected, fringe = np.asarray(out["phase_corrected_rad"], float), np.asarray(out["fringe"])
    assert np.abs(corrected).max() <= np.pi + 1e-6
    assert np.issubdtype(fringe.dtype, np.integer)
    z = (corrected / k + fringe * 2 * np.pi / abs(k)) * 0.75
    assert np.allclose(z, np.asarray(out["z_nm"], float), atol=0.01)
    assert np.allclose(wrap(np.asarray(out["phase_rad"], float) - np.asarray(out["cavity_phase_rad"], float)
                            - corrected), 0, atol=1e-5)
    assert np.array_equal(out["phase_rad"], locs["phase_rad"])
    again = FourPiZ().run(Context(locs=out), FourPiZSettings(z_scale=0.75)).locs
    assert np.allclose(again["z_nm"], out["z_nm"], atol=0.01)


def test_a_table_without_positions_gets_one_phase_over_the_field():
    locs, truth = simulate_fourpi_drift(n_frames=2000, per_frame=8, seed=5)
    table = Localizations({c: v for c, v in locs.columns.items() if c not in ("x_nm", "y_nm")}, locs.metadata)
    result = FourPiZ().run(Context(locs=table), FourPiZSettings())
    assert result.data["cavity"][0]["field_order"] == 0
    assert [f.name for f in result.figures()] == [""]
    assert wrong(result.locs["z_nm"], truth) < 0.07


def test_each_file_has_a_map_of_its_own():
    maps = (cubic(4.0), lambda x, y: -cubic(4.0)(x, y))
    parts = [simulate_fourpi_drift(n_frames=2000, per_frame=10, seed=6 + i, field_rad=m) for i, m in enumerate(maps)]
    together = Localizations(
        {c: np.concatenate([p[0][c] for p in parts]) for c in parts[0][0].columns}
        | {"filenumber": np.repeat([0, 1], [len(p[0]) for p in parts])}, parts[0][0].metadata)
    out = FourPiZ().run(Context(locs=together), FourPiZSettings()).locs
    alone = [FourPiZ().run(Context(locs=p[0]), FourPiZSettings()).locs for p in parts]
    assert np.allclose(out["z_nm"], np.concatenate([a["z_nm"] for a in alone]), atol=0.01)


def test_settings_saved_with_time_windows_still_load():
    settings = settings_from(FourPiZSettings, {"window_frames": 500, "smoothing": 2, "z_scale": 0.8})
    assert (settings.time_scale, settings.field, settings.z_scale) == (0.0, "auto", 0.8)


def test_merged_blinks_keep_a_corrected_phase_averaged_as_an_angle_and_a_whole_fringe():
    from smappy.group import combine
    locs = Localizations({"frame": np.arange(2), "x_nm": np.zeros(2), "y_nm": np.zeros(2),
                          "phase_corrected_rad": np.array([np.pi - 0.1, -np.pi + 0.1]),
                          "phase_err_rad": np.full(2, 0.1), "fringe": np.array([1, 2])}, {})
    merged = combine(locs, np.ones(2, int))
    assert abs(abs(float(merged["phase_corrected_rad"][0])) - np.pi) < 1e-5
    assert merged["fringe"][0] == 1 and np.issubdtype(np.asarray(merged["fringe"]).dtype, np.integer)


def test_the_field_figure_has_tiles_for_a_few_thousand_localizations_and_they_agree_with_the_true_map():
    truth_map = cubic(4.0)
    locs, truth = simulate_fourpi_drift(n_frames=1500, per_frame=4, seed=8, field_rad=truth_map)
    tiles = fitted(locs, truth).tiles
    seen = np.isfinite(tiles["phase_rad"])
    assert seen.mean() > 0.6
    x0, x1, y0, y1 = tiles["extent_nm"]
    n = len(seen)
    x, y = (lo + (np.arange(n) + 0.5) / n * (hi - lo) for lo, hi in ((x0, x1), (y0, y1)))
    X, Y = np.meshgrid(x, y)                       # rows along y
    assert np.corrcoef(tiles["phase_rad"][seen], truth_map(X, Y)[seen])[0, 1] > 0.9
