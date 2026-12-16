"""Acquisitions of Abbelight's software: bare TIFFs, with everything about them in files beside them."""
import json

import numpy as np
import pytest
import tifffile

from smappy.datasets import find
from smappy.io import formats
from smappy.io.abbelight import is_abbelight, open_abbelight
from smappy.io.singles import is_single_image_set
from smappy.io.tiff import open_stack, resolve_camera

T0 = 1795081301.0
SHAPE = (40, 60)


def history(*changes):
    return [{"frameIdx": 0, "timestamp": t, "value": v} for t, v in changes]


def write_movie(folder, name, n, dt=0.1, shape=SHAPE, t0=T0, value=100):
    tifffile.imwrite(folder / f"{name}.tif", np.full((n, *shape), value, np.uint16), bigtiff=True,
                     photometric="minisblack", metadata=None)
    times = (name[:-len("ROI")] if name.endswith("ROI") else name + "_") + "Timestamp.txt"
    (folder / times).write_text("Frame,Camera\n" + "".join(f"{k + 1},{t0 + k * dt:.8f}\n" for k in range(n)))


def recorded(folder, images, n_frames, shape=SHAPE, system="SAFe180NanoSingle2D", exposure=0.1):
    """An acquisition as the ``.abl`` lists it; its paths are the acquisition computer's."""
    there = f"F:/Documents/STORM test/{folder.name}"
    return {"Name": folder.name, "Path": there, "Date time": "2026-11-19T10:41:40",
            "Dynamics params file id": "{%s}" % folder.name, "Pixel nano size (nm)": 97, "hardware_System": system,
            "TIRF position": 107276, "z stack": False,
            "Cameras": [{"Camera index": 0, "Camera binning": 1, "Exposure time (sec)": exposure,
                         "Readout speed (sec)": 0.0431234, "Sensor height (px)": 2304, "Sensor width (px)": 2304}],
            "Saved images": [{"Camera index": 0, "Files": [
                {"File path": f"{there}/{name}.tif", "Image height (px)": shape[0], "Image width (px)": shape[1],
                 "Nb frame": n} for name, n in zip(images, n_frames)]}]}


def write_params(folder, percent=((T0, 100),)):
    (folder / "AcquisitionDynamicsParams.json").write_text(json.dumps({
        "Id": "{%s}" % folder.name,
        "Light source": {"LASER_0_On": history((T0, False)), "LASER_0_PowerPercentage": history((T0, 30)),
                         "LASER_3_On": history((T0, True)), "LASER_3_PowerPercentage": history(*percent)}}))


@pytest.fixture
def project(tmp_path):
    """One movie with the software's localizations and their picture, and a scenario of two positions, each a
    snapshot and a movie."""
    single = tmp_path / "Acquisition-1"
    single.mkdir()
    write_movie(single, "ROI", 10)
    write_params(single, percent=((T0 - 5, 1), (T0, 100), (T0 + 0.45, 50)))
    (single / "modality.json").write_text(json.dumps({
        "features": {"color": "single", "imagingType": "twoDimensional"}, "pixel size": 97,
        "references": {"Objective-0-Transmitted": {"manufacturer": "Evident", "reference": "100x Evi",
                                                   "magnification": 100, "numerical aperture": 1.4900000095367432}}}))
    tifffile.imwrite(single / "image_Nano-2D(15nmPix).tif", np.zeros((50, 50), np.float32))

    scenario = tmp_path / "Acquisition-2"
    scenario.mkdir()
    names, frames = [], []
    for p in range(2):
        for k, n in enumerate((1, 6)):
            names.append(f"00h00m{6 * p + k:02d}s058_[638]_Epi_Z0_XY{p}_ROI")
            frames.append(n)
            write_movie(scenario, names[-1], n, dt=0.05, value=100 + 10 * p + k)
    write_params(scenario, percent=((T0, 5.4),))
    step = lambda n, exposure, power: {"type": "imaging", "nbFrame": n, "exposure": exposure,  # noqa: E731
                                       "filterWheel": [{"filterId": 4, "wheelId": "Transmitted"}],
                                       "lasers": [{"id": 0, "isTurnedOn": False, "power": 0},
                                                  {"id": 3, "isTurnedOn": True, "power": power}]}
    (scenario / "scenario.ablscenario").write_text(json.dumps({
        "type": "sequence", "children": [step(1, 100, 1), step(6, 50, 100), {"type": "move", "positions": []}]}))
    (tmp_path / "test.abl").write_text(json.dumps({"Name": "test", "Sequences": [
        {"Acquisition": [recorded(single, ["ROI"], [10])]},
        {"Acquisition": [recorded(scenario, names, frames, system="", exposure=0.044)]}]}))
    return tmp_path


def test_a_movie_brings_its_camera_and_microscope_from_the_files_beside_it(project):
    source = open_stack(project / "Acquisition-1" / "ROI.tif")
    assert source.n_frames == 10 and source.shape == SHAPE
    found = resolve_camera(source)
    assert found.camera.name == "Abbelight ORCA-Fusion"
    camera = found.camera_metadata()
    camera.require()
    assert camera.pixelsize_um == pytest.approx(0.097)
    assert camera.exposure_ms == 100 and camera.frame_time_ms == pytest.approx(100.0, abs=0.01)
    assert list(camera.roi) == [(2304 - 60) // 2, (2304 - 40) // 2, 60, 40]      # the chip's centre
    assert found.microscope.name == "Abbelight SAFe 180"
    assert found.microscope.values["NA"] == 1.49 and found.microscope.values["modality"] == "2D"
    assert source.summary["abbelight.NA"] == 1.49
    assert source.summary["abbelight.laser_3.percent"] == 100           # the last setting before the start
    assert source.summary["abbelight.laser_0.percent"] == 0             # set to 30 %, but off


def test_a_laser_changed_during_the_movie_is_a_tag_of_the_frames_after_it(project):
    from smappy.frametags import FrameTags
    source = open_stack(project / "Acquisition-1")
    source.tags = FrameTags()
    for _ in source.frames():
        pass
    table = source.tags.table()
    assert table["LASER_3_PowerPercentage"].tolist() == [100] * 5 + [50] * 5
    assert table["ElapsedTime-ms"][-1] == pytest.approx(900, abs=0.01)


def test_a_folder_opens_its_movie_not_the_snapshot_nor_the_rendered_picture(project):
    # read as one image per frame, the raw image and the 15 nm picture were one movie
    assert [f.name for f in open_stack(project / "Acquisition-1").files] == ["ROI.tif"]
    assert not is_single_image_set(project / "Acquisition-1")
    source = open_stack(project / "Acquisition-2")
    assert source.n_frames == 6 and source.frame(0)[0, 0] == 101         # the first position's movie
    found = [p.relative_to(project.resolve()).as_posix() for p in find([project], "images")]
    assert len(found) == 5 and not any("image_" in f for f in found)


def test_a_scenarios_images_take_the_settings_of_their_own_step(project):
    files = sorted((project / "Acquisition-2").glob("*.tif"))
    snapshot, movie = (open_stack(f).summary for f in files[2:])          # the second position
    assert (snapshot["Exposure-ms"], snapshot["abbelight.laser_3.percent"]) == (100, 1)
    # 50 ms by the scenario and the frames' times, where the .abl has 44
    assert (movie["Exposure-ms"], movie["abbelight.laser_3.percent"]) == (50, 100)
    assert movie["Abbelight-ActualInterval-ms"] == pytest.approx(50, abs=0.01)
    assert movie["abbelight.position"] == 1 and movie["abbelight.filter.Transmitted"] == 4
    assert movie["abbelight.model"] == "SAFe180"                          # its own entry leaves it empty


def test_without_its_project_file_a_movie_still_says_its_pixel_and_frame_time(project):
    (project / "test.abl").unlink()
    path = project / "Acquisition-1" / "ROI.tif"
    assert is_abbelight(path)
    camera = resolve_camera(open_stack(path)).camera_metadata()
    assert camera.pixelsize_um == pytest.approx(0.097)
    assert camera.conversion is None                       # no sensor size, so no camera: said, not guessed


def test_other_peoples_tiffs_are_not_abbelights(project, tmp_path):
    tifffile.imwrite(tmp_path / "run.tif", np.zeros((5, 8, 8), np.uint16))
    assert not is_abbelight(tmp_path / "run.tif")
    # nor is one put into an acquisition's folder
    tifffile.imwrite(project / "Acquisition-1" / "crop.tif", np.zeros((5, 8, 8), np.uint16))
    assert not is_abbelight(project / "Acquisition-1" / "crop.tif")


HEADER = '"id","frame","x [nm]","y [nm]","intensity [photon]","uncertainty_xy [nm]"\n'


def test_its_localizations_lie_on_a_fit_of_its_movie(project):
    import smappy
    folder = project / "Acquisition-1"
    rng = np.random.default_rng(1)
    x, y = np.array([12.3, 41.6]), np.array([8.2, 30.7])                # pixel centres at whole numbers
    yy, xx = np.mgrid[:SHAPE[0], :SHAPE[1]]
    spots = sum(5000 / (2 * np.pi * 1.2 ** 2) * np.exp(-((xx - a) ** 2 + (yy - b) ** 2) / (2 * 1.2 ** 2))
                for a, b in zip(x, y))
    frames = (rng.poisson(np.broadcast_to(spots + 20, (10, *SHAPE))) / 0.24 + 100).astype(np.uint16)
    tifffile.imwrite(folder / "ROI.tif", frames, bigtiff=True, photometric="minisblack", metadata=None)
    fit = smappy.fit(folder / "ROI.tif")
    fit_x, fit_y = np.sort(fit["x_nm"])[[2, -3]], np.sort(fit["y_nm"])[[2, -3]]

    # as Abbelight writes them: from the image's lower left corner, y running up, frames from 1
    corner = np.array([(2304 - 60) // 2, (2304 - 40) // 2]) * 97.0
    (folder / "Nano-2D_drifted.csv").write_text(HEADER + "".join(
        f"{k},{f},{fx - corner[0]:.3f},{SHAPE[0] * 97 - (fy - corner[1]):.3f},9000,4\n"
        for k, (f, fx, fy) in enumerate([(1, fit_x[0], fit_y[0]), (10, fit_x[1], fit_y[1])])))
    locs, info = formats.load(folder / "Nano-2D_drifted.csv")
    assert info.format == "Abbelight" and info.pixelsize_nm == 97
    assert info.frame_time_ms == pytest.approx(100, abs=0.01)
    assert locs["frame"].tolist() == [0, 9]
    assert np.allclose(locs["x_nm"], fit_x, atol=0.05) and np.allclose(locs["y_nm"], fit_y, atol=0.05)


def test_the_drift_corrected_table_is_put_in_order_without_its_empty_rows(project):
    path = project / "Acquisition-1" / "Nano-2D_stable.csv"
    path.write_text(HEADER + "1,3,100,200,900,5\n2,2,110,210,800,5\n3,1,nan,nan,700,5\n4,9,120,220,600,5\n")
    locs, info = formats.load(path)
    assert locs["frame"].tolist() == [1, 2, 8] and locs["photons"].tolist() == [800, 900, 600]
    assert info.metadata["abbelight"] == {"y_flipped": True, "drift_corrected": True}


def test_an_empty_table_says_so_and_one_without_its_images_is_left_as_written(project, tmp_path):
    folder = project / "Acquisition-1"
    (folder / "Nano-2D_stable.csv").write_text("")
    with pytest.raises(ValueError, match="no localizations"):
        formats.load(folder / "Nano-2D_stable.csv")
    away = tmp_path / "away"
    away.mkdir()
    path = away / "Nano-2D_drifted.csv"
    path.write_text(HEADER + "1,1,100,200,900,5\n")
    assert formats.reader_for(path).name == "csv"                        # nothing tells it from ThunderSTORM's
    with pytest.warns(UserWarning, match="left as Abbelight writes it"):
        locs, _ = formats.load(path, reader=formats.reader_named("Abbelight"))
    assert locs["y_nm"][0] == 200 and locs["frame"][0] == 0


def test_the_load_plugin_warns_of_a_table_left_upside_down(tmp_path):
    from smappy.plugins import Context
    from smappy.plugins.file import LoadAuto, LoadSettings
    path = tmp_path / "Nano-2D_drifted.csv"
    path.write_text(HEADER + "1,1,100,200,900,5\n")
    ctx = Context(locs=None)
    with pytest.warns(UserWarning):
        LoadAuto().run(ctx, LoadSettings(path=str(path), format="Abbelight"))
    assert "running up" in ctx.warnings[0]


def test_opening_an_acquisition_folder_twice_gives_the_same_movie(project):
    assert open_abbelight(project / "Acquisition-2").files == open_stack(project / "Acquisition-2").files
