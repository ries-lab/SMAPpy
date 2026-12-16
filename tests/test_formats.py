"""Readers: each format lands in smappy's columns; tables of unlike columns join."""
import json
import zipfile

import h5py
import numpy as np
import pytest

from smappy.images import ImageData, load_image
from smappy.io.formats import guess_csv_mapping, load, reader_for
from smappy.locs import Localizations, concat
from smappy.render import FieldOfView
from smappy.session import Session


def test_smap_sml_v73(tmp_path):
    path = tmp_path / "run_sml.mat"
    n = 50
    with h5py.File(path, "w") as f:            # the shape MATLAB's -v7.3 writes
        loc = f.create_group("saveloc/loc")
        loc["xnm"] = np.arange(n, dtype=np.float32)[None]
        loc["ynm"] = np.ones((1, n), np.float32)
        loc["frame"] = np.arange(1, n + 1, dtype=np.float64)[None]
        loc["phot"] = np.full((1, n), 500, np.float32)
        loc["locprecnm"] = np.full((1, n), 8, np.float32)
        loc["LLrel"] = np.zeros((1, n), np.float32)
        loc["filenumber"] = np.ones((1, n), np.float32)
        info = f.create_group("saveloc/file/info")
        info["cam_pixelsize_um"] = np.array([[0.1]])
    locs, meta = load(path)
    assert reader_for(path).name == "SMAP"
    assert set(locs) == {"x_nm", "y_nm", "frame", "photons", "xy_err_nm", "logl_rel"}
    assert locs["frame"][0] == 0 and locs["frame"].dtype == np.int64   # 1-based -> 0-based
    assert meta.pixelsize_nm == 100.0 and meta.n == n



def test_a_smap_files_pixel_size_lets_drift_move_its_pixel_columns(tmp_path):
    # a SMAP table keeps xpix beside xnm, and drift moves both: the pixel
    # size has to be where drift looks, not only in the SMAP block
    from smappy.drift import Drift
    path = tmp_path / "run_sml.mat"
    n = 4
    with h5py.File(path, "w") as f:
        loc = f.create_group("saveloc/loc")
        loc["xnm"] = np.full((1, n), 1170, np.float32)
        loc["ynm"] = np.full((1, n), 1170, np.float32)
        loc["xpix"] = np.full((1, n), 10, np.float32)
        loc["ypix"] = np.full((1, n), 10, np.float32)
        loc["frame"] = np.arange(1, n + 1, dtype=np.float64)[None]
        # x and y pixels of their own sizes, as on some of SMAP's setups
        f.create_group("saveloc/file/info")["cam_pixelsize_um"] = np.array([[0.117, 0.127]])
    locs, info = load(path)
    assert info.pixelsize_nm == 117.0
    drift = np.zeros((n, 3))
    drift[:, 0] = 11.7 * np.arange(n)
    drift[:, 1] = 12.7 * np.arange(n)
    moved = Drift(drift).apply(locs)
    assert np.allclose(moved["x_nm"], 1170 - drift[:, 0])
    assert np.allclose(moved["x_pix"], 10 - np.arange(n) / 10)
    assert np.allclose(moved["y_pix"], 10 - np.arange(n) / 10)


def test_a_smap_files_camera_lands_in_the_camera_metadata(tmp_path):
    import scipy.io as sio
    n = 3
    loc = {"xnm": np.arange(n, dtype=float), "ynm": np.zeros(n),
           "frame": np.arange(1.0, n + 1)}
    info = {"cam_pixelsize_um": [0.117, 0.127], "conversion": 15.8,
            "offset": 196.0, "emgain": 100.0, "EMon": True,
            "roi": [271.0, 170.0, 200.0, 200.0], "exposure": 200.0,
            "timediff": 200.0, "comment": "a string, passed over"}
    v5 = tmp_path / "v5_sml.mat"
    sio.savemat(v5, {"saveloc": {"loc": loc, "file": {"info": info}}})
    v73 = tmp_path / "v73_sml.mat"
    with h5py.File(v73, "w") as f:            # the shape MATLAB's -v7.3 writes
        for k, v in loc.items():
            f[f"saveloc/loc/{k}"] = np.asarray(v)[None]
        for k, v in info.items():
            f[f"saveloc/file/info/{k}"] = (np.array([[v]], np.uint8) if k == "EMon"
                                           else np.frombuffer(v.encode(), np.uint8
                                                              ).astype(np.uint16)[None]
                                           if isinstance(v, str)
                                           else np.atleast_2d(v))
    for path in (v5, v73):
        camera = load(path)[0].metadata["camera"]
        assert camera == {"pixelsize_um": [0.117, 0.127], "conversion": 15.8,
                          "offset": 196.0, "emgain": 100.0, "em_on": True,
                          "roi": [271, 170, 200, 200], "exposure_ms": 200.0,
                          "frame_time_ms": 200.0}, path.name

def test_minflux_npy_and_zip(tmp_path):
    n, k = 30, 3
    itr = np.zeros((n, k), dtype=[("itr", "i4"), ("loc", "f8", (3,)), ("eco", "f8"),
                                  ("efo", "f8"), ("cfr", "f8"), ("dcr", "f8")])
    itr["loc"][:, -1, :2] = np.random.default_rng(0).random((n, 2)) * 1e-6   # metres
    itr["eco"][:, -1] = 400
    rec = np.zeros(n, dtype=[("itr", itr.dtype, (k,)), ("tim", "f8"), ("tid", "i8"), ("vld", "?")])
    rec["itr"] = itr
    rec["tim"] = np.arange(n)[::-1] * 1e-3                 # reverse time: gets sorted
    rec["tid"] = np.arange(n) // 10
    rec["vld"] = True
    rec["vld"][0] = False
    np.save(tmp_path / "m.npy", rec)
    locs, info = load(tmp_path / "m.npy")
    assert len(locs) == n - 1 and "z_nm" not in locs and info.format == "MINFLUX"
    assert locs["x_nm"].max() < 1000 and np.all(np.diff(locs["time_s"]) >= 0)
    # no sequence in an export: the bound for the default 100 nm pattern
    assert np.allclose(locs["xy_err_nm"], 100 / (2 * np.sqrt(2 * 400)))
    with zipfile.ZipFile(tmp_path / "m.zip", "w") as z:
        z.write(tmp_path / "m.npy", "export.npy")
    assert len(load(tmp_path / "m.zip")[0]) == n - 1


def test_csv_thunderstorm_and_mapping(tmp_path):
    path = tmp_path / "ts.csv"
    path.write_text('"id","frame","x [nm]","y [nm]","sigma [nm]","intensity [photon]","uncertainty [nm]"\n'
                    '1,1,100.5,200.5,150,800,9\n2,3,110.5,210.5,160,900,8\n')
    assert guess_csv_mapping(['x [nm]', 'y [nm]']) == {'x [nm]': 'x_nm', 'y [nm]': 'y_nm'}
    locs, info = load(path)
    assert len(locs) == 2 and locs["photons"][1] == 900 and locs["frame"][1] == 2
    # frames from 0: quoted, as ThunderSTORM writes them, its headers once matched no conversion
    assert info.metadata["conversion"] == "ThunderSTORM" and locs["frame"][0] == 0
    bare = tmp_path / "bare.csv"
    bare.write_text("1.5,2.5,7\n3.5,4.5,8\n")
    with pytest.raises(ValueError):
        load(bare)
    locs, _ = load(bare, mapping={"column 1": "x_nm", "column 2": "y_nm", "column 3": "frame"},
                   units="px", pixelsize_nm=100)
    assert locs["x_nm"][1] == 350 and locs["frame"][0] == 7


def test_concat_fills_missing_columns():
    a = Localizations({"x_nm": np.ones(3, np.float32), "frame": np.arange(3)}, {})
    b = Localizations({"x_nm": np.zeros(2, np.float32), "z_nm": np.ones(2, np.float32)}, {})
    c = concat([a, b])
    assert len(c) == 5 and np.isnan(c["z_nm"][:3]).all() and c["frame"].dtype.kind == "i"
    assert (c["frame"][3:] == 0).all()


def test_session_joins_files_and_layers_pick_them():
    a = Localizations({"x_nm": np.arange(10, dtype=np.float32), "y_nm": np.zeros(10, np.float32),
                       "frame": np.arange(10)}, {})
    b = Localizations({"x_nm": np.arange(5, dtype=np.float32), "y_nm": np.ones(5, np.float32),
                       "frame": np.arange(5)}, {})
    from smappy.io.formats import FileInfo
    s = Session()
    s.add_file(a, FileInfo("a", "/a", "test"))
    s.add_file(b, FileInfo("b", "/b", "test"), append=True)
    assert s.file_names() == ["a", "b"] and len(s.locs) == 15
    assert set(np.unique(s.locs["filenumber"])) == {0, 1}
    layer = s.layers[0]
    layer.set_files([1])
    assert len(s.selection(0)) == 5
    layer.set_files(None)
    assert len(s.selection(0)) == 15
    s.undo()
    assert len(s.locs) == 10 and s.file_names() == ["a"]


def test_image_layer_resamples_and_reads_pixel_size(tmp_path):
    import tifffile
    img = np.arange(16, dtype=np.uint16).reshape(4, 4)
    tifffile.imwrite(tmp_path / "wf.tif", img, imagej=True, resolution=(10, 10),
                     metadata={"unit": "um"})                       # 100 nm pixels
    data = load_image(tmp_path / "wf.tif")
    assert data.pixelsize == 100.0 and data.bounds == (0, 0, 400, 400)
    rendered = data.resample(FieldOfView(0, 0, 50.0, 8, 8))     # 2 view pixels per image pixel
    assert rendered.weight[0, 0] == 0 and rendered.weight[1, 2] == 1 and rendered.weight[7, 7] == 15
    outside = data.resample(FieldOfView(1000, 1000, 50.0, 4, 4))
    assert outside.weight.sum() == 0
    s = Session()
    layer = s.add_image(data)
    assert layer.is_image and s.full_view()[0][1] >= 400
    rgb, _ = layer.render(FieldOfView(0, 0, 100.0, 4, 4))
    assert rgb.shape == (4, 4, 3)


def test_remove_file_renumbers_and_keeps_layer_choices():
    from smappy.io.formats import FileInfo
    s = Session()
    for i in range(3):
        t = Localizations({"x_nm": np.full(4, i, np.float32), "y_nm": np.zeros(4, np.float32),
                           "frame": np.arange(4)}, {})
        s.add_file(t, FileInfo(f"f{i}", f"/f{i}", "t"), append=i > 0)
    layer = s.add_layer()
    layer.set_files([2])
    s.remove_file(1)
    assert s.file_names() == ["f0", "f2"] and len(s.locs) == 8
    assert set(np.unique(s.locs["filenumber"])) == {0, 1}
    assert len(s.selection(1)) == 4 and s.locs["x_nm"][s.selection(1).mask].min() == 2
    s.undo()
    assert len(s.locs) == 12


def test_smap_keeps_its_axial_precision_over_the_fits_crlb(tmp_path):
    """zerr and locprecznm both map to z_err_nm; read in file order, the
    later silently replaced the other."""
    path = tmp_path / "z_sml.mat"
    n = 10
    with h5py.File(path, "w") as f:
        loc = f.create_group("saveloc/loc")
        loc["xnm"] = np.arange(n, dtype=np.float32)[None]
        loc["ynm"] = np.ones((1, n), np.float32)
        loc["frame"] = np.arange(1, n + 1, dtype=np.float64)[None]
        loc["locprecznm"] = np.full((1, n), 30, np.float32)
        loc["zerr"] = np.full((1, n), 99, np.float32)       # written after it
    locs, _ = load(path)
    assert np.all(locs["z_err_nm"] == 30)


def test_a_tab_separated_file_and_a_last_header_ending_in_n(tmp_path):
    """A .tsv was registered but only , and ; were split; and the header line
    lost a trailing 'n' when the file had no final newline."""
    for name, sep in (("t.tsv", "\t"), ("s.csv", ";"), ("c.csv", ",")):
        path = tmp_path / name
        path.write_text(sep.join(["frame", "x [nm]", "y [nm]", "sigman"]) + "\n"
                        + sep.join(["1", "10.5", "20.5", "3"]))
        locs, _ = load(path, mapping={"frame": "frame", "x [nm]": "x_nm",
                                      "y [nm]": "y_nm", "sigman": "sigma_nm"})
        assert locs["x_nm"][0] == pytest.approx(10.5), name
        assert "sigma_nm" in locs, name


def test_a_matlab_string_keeps_its_letters():
    """strip('\\\\x00') stripped the letters x and 0 from a string's ends."""
    from smappy.io.formats import _h5_scalar
    import io
    buffer = io.BytesIO()
    with h5py.File(buffer, "w") as f:
        f["name"] = np.frombuffer(b"x0box\x00\x00", np.uint8).astype(np.uint16)[:, None]
        assert _h5_scalar(f, "name") == "x0box"


def test_a_picasso_file_is_said_to_be_one_not_failed_on(tmp_path):
    """Its /locs is one compound dataset: it passed as smappy and then broke
    with an h5py TypeError."""
    from smappy.io.hdf5 import load_localizations
    path = tmp_path / "picasso_locs.hdf5"
    table = np.zeros(5, dtype=[("frame", "u4"), ("x", "f4"), ("y", "f4")])
    with h5py.File(path, "w") as f:
        f["locs"] = table
    with pytest.raises(ValueError, match="Picasso"):
        load_localizations(path)
    assert reader_for(path).name != "smappy HDF5" if _has_reader(path) else True


def _has_reader(path):
    try:
        reader_for(path)
        return True
    except ValueError:
        return False
