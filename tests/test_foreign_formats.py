"""Other programs' files, read and written: text tables (with saved
conversions), Picasso's HDF5 and DECODE's, and the Export plugin."""
import json

import h5py
import numpy as np
import pytest

from smappy import plugins
from smappy.io import formats
from smappy.io.conversions import Conversion, conversion_for, save_conversion
from smappy.locs import Localizations
from smappy.plugins import Context, Selection


def table(n=6, pixelsize=100.0):
    rng = np.random.default_rng(3)
    return Localizations({
        "x_nm": rng.uniform(200, 3000, n).astype(np.float32),
        "y_nm": rng.uniform(200, 3000, n).astype(np.float32),
        "z_nm": rng.normal(0, 100, n).astype(np.float32),
        "frame": np.arange(n, dtype=np.int64),
        "photons": np.full(n, 1500, np.float32),
        "background": np.full(n, 12, np.float32),
        "x_err_nm": np.full(n, 8, np.float32), "y_err_nm": np.full(n, 10, np.float32),
        "xy_err_nm": np.full(n, 9, np.float32), "z_err_nm": np.full(n, 25, np.float32),
        "sigma_nm": np.full(n, 140, np.float32),
        "cluster_id": (np.arange(n) % 3).astype(np.int32),
        "chi2": rng.uniform(0, 1, n).astype(np.float32),
    }, {"pixelsize_nm": pixelsize})


@pytest.fixture(autouse=True)
def own_config(tmp_path, monkeypatch):
    """Saved conversions go to a directory of the test's own."""
    monkeypatch.setenv("SMAPPY_CONFIG_DIR", str(tmp_path / "config"))


# ------------------------------------------------------------------- text

@pytest.mark.parametrize("suffix", [".csv", ".tsv"])
def test_an_exported_csv_reads_back_with_every_column(tmp_path, suffix):
    locs = table()
    path = formats.writer_named("csv").save(locs, tmp_path / f"t{suffix}")
    back, info = formats.load(path)
    assert set(back.keys()) >= set(locs.keys())        # chi2 and cluster_id too
    for name in locs.keys():
        assert np.allclose(back[name], locs[name], atol=1e-3), name
    assert back["frame"].dtype.kind == "i" and back["cluster_id"].dtype.kind == "i"


def test_thunderstorms_names_write_frames_from_one_and_read_back_from_zero(tmp_path):
    locs = table()
    path = formats.writer_named("csv").save(locs, tmp_path / "ts.csv", names="ThunderSTORM")
    header = path.read_text().splitlines()[0].split(",")
    assert "x [nm]" in header and "intensity [photon]" in header and "chi2" in header
    first = path.read_text().splitlines()[1].split(",")
    assert int(first[header.index("frame")]) == 1
    back, info = formats.load(path)
    assert info.metadata["conversion"] == "ThunderSTORM"
    assert list(back["frame"]) == list(locs["frame"])
    assert np.allclose(back["photons"], locs["photons"])


def test_only_the_chosen_columns_are_written(tmp_path):
    path = formats.writer_named("csv").save(table(), tmp_path / "t.csv",
                                            columns=["x_nm", "y_nm", "frame"])
    assert path.read_text().splitlines()[0] == "x_nm,y_nm,frame"


def test_a_table_in_pixels_or_microns_is_read_in_nanometres(tmp_path):
    path = tmp_path / "px.csv"
    path.write_text("X,Y,Z,T,keep\n1.5,2,30,1,7\n3,4,40,2,8\n")
    mapping = {"X": "x_nm", "Y": "y_nm", "Z": "z_nm", "T": "frame"}
    locs, _ = formats.load(path, mapping=mapping, units="px", pixelsize_nm=110.0,
                           first_frame=1)
    assert np.allclose(locs["x_nm"], [165, 330]) and np.allclose(locs["y_nm"], [220, 440])
    assert np.allclose(locs["z_nm"], [30, 40])          # a pixel has no depth
    assert list(locs["frame"]) == [0, 1] and list(locs["keep"]) == [7, 8]
    microns, _ = formats.load(path, mapping=mapping, units="um")
    assert np.allclose(microns["x_nm"], [1500, 3000]) and np.allclose(microns["z_nm"], [3e4, 4e4])


def test_a_saved_conversion_is_found_again_by_the_headers(tmp_path):
    path = tmp_path / "vutara.csv"
    path.write_text("probe,x_um,y_um,frm\n1,1.5,2.0,1\n2,3.0,4.0,2\n")
    with pytest.raises(ValueError, match="no column for x_nm"):
        formats.load(path)
    save_conversion(Conversion(name="Vutara", headers=["x_um", "y_um", "frm"],
                               mapping={"x_um": "x_nm", "y_um": "y_nm", "frm": "frame"},
                               units="um", first_frame=1))
    assert conversion_for(["probe", "x_um", "y_um", "frm"]).name == "Vutara"
    assert conversion_for(["x_um", "y_um"]) is None       # it wants all three
    locs, info = formats.load(path)
    assert np.allclose(locs["x_nm"], [1500, 3000]) and list(locs["frame"]) == [0, 1]
    assert list(locs["probe"]) == [1, 2] and info.metadata["conversion"] == "Vutara"


# ---------------------------------------------------------------- Picasso

def test_the_picasso_file_has_picassos_fields_in_pixels_and_its_metadata(tmp_path):
    locs = table(pixelsize=100.0)
    path = formats.writer_named("Picasso").save(locs, tmp_path / "p.hdf5", group="cluster_id")
    with h5py.File(path, "r") as f:
        rows = f["locs"][...]
        info = json.loads(f["metadata"][()])
    assert isinstance(rows, np.ndarray) and rows.dtype.names[:9] == (
        "frame", "x", "y", "photons", "sx", "sy", "bg", "lpx", "lpy")
    assert {"ellipticity", "net_gradient", "z", "lpz", "group"} <= set(rows.dtype.names)
    assert rows.dtype["frame"] == np.uint32
    assert np.allclose(rows["x"], locs["x_nm"] / 100) and np.allclose(rows["lpy"], 0.1)
    assert np.allclose(rows["z"], locs["z_nm"])           # nm, as Picasso has it
    assert list(rows["group"]) == list(locs["cluster_id"])
    assert info[0]["Pixelsize"] == 100.0 and {"Width", "Height", "Frames"} <= set(info[0])
    assert info[0]["Width"] > rows["x"].max() and info[0]["Frames"] == len(locs)
    assert (tmp_path / "p.yaml").exists()


def test_the_rows_picasso_would_refuse_are_left_out_and_counted(tmp_path):
    locs = table()
    locs.columns["x_err_nm"][1] = np.nan
    locs.columns["photons"][2] = -1
    said = []
    path = formats.writer_named("Picasso").save(locs, tmp_path / "p.hdf5", report=said.append)
    with h5py.File(path, "r") as f:
        assert len(f["locs"]) == len(locs) - 2
    assert said and said[0].startswith("2 localizations left out")


def test_a_picasso_file_reads_in_nanometres_with_its_picks(tmp_path):
    rows = np.zeros(3, dtype=[("frame", "u4"), ("x", "f4"), ("y", "f4"), ("photons", "f4"),
                              ("lpx", "f4"), ("lpy", "f4"), ("sx", "f4"), ("sy", "f4"),
                              ("bg", "f4"), ("net_gradient", "f4"), ("group", "i4")])
    rows["frame"], rows["x"], rows["y"] = [0, 4, 9], [10, 11, 12], [20, 21, 22]
    rows["lpx"], rows["lpy"], rows["sx"], rows["group"] = 0.1, 0.2, 1.2, [1, 1, 2]
    path = tmp_path / "picasso.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", data=rows)
    # an older Picasso: the metadata in the .yaml beside the file
    (tmp_path / "picasso.yaml").write_text("Width: 64\nHeight: 64\nFrames: 10\n---\nPixelsize: 130\n")
    assert formats.reader_for(path).name == "Picasso"
    locs, info = formats.load(path)
    assert info.pixelsize_nm == 130
    assert np.allclose(locs["x_nm"], [1300, 1430, 1560])
    assert np.allclose(locs["x_err_nm"], 13) and np.allclose(locs["xy_err_nm"], np.hypot(13, 26) / np.sqrt(2))
    assert np.allclose(locs["sigma_nm"], 156)
    assert list(locs["pick_id"]) == [1, 1, 2] and "net_gradient" in locs
    assert list(locs["frame"]) == [0, 4, 9]


PICASSO_PX = 130.0


def picasso_files(folder, version="1.0", info=None):
    """The same localizations as an older Picasso writes them, in camera
    pixels, and as 1.0 does, in nm and marked: ``(old, new)``."""
    n = 5
    rng = np.random.default_rng(1)
    pixels = {"x": rng.uniform(5, 60, n), "y": rng.uniform(5, 60, n), "lpx": np.full(n, 0.04),
              "lpy": np.full(n, 0.05), "sx": np.full(n, 1.0), "sy": np.full(n, 1.1)}
    same = {"frame": np.arange(n), "photons": np.full(n, 900.0), "bg": np.full(n, 7.0),
            "z": rng.normal(0, 200, n), "lpz": np.full(n, 20.0), "group": np.arange(n) % 2}
    info = info or [{"Generated by": "Picasso Localize", "Width": 64, "Height": 64,
                     "Frames": 10, "Pixelsize": PICASSO_PX}]
    paths = []
    for name, scale in (("old", 1.0), ("new", PICASSO_PX)):
        columns = {**same, **{k: v * scale for k, v in pixels.items()}}
        integer = {"frame": "u4", "group": "i4"}
        rows = np.zeros(n, dtype=[(k, integer.get(k, "f4")) for k in columns])
        for key, values in columns.items():
            rows[key] = values
        paths.append(folder / f"{name}.hdf5")
        with h5py.File(paths[-1], "w") as f:
            f.create_dataset("locs", data=rows)
            f.create_dataset("metadata", data=json.dumps(info))
            if name == "new":
                f.attrs["picasso_format"] = version
                f.attrs["picasso_version"] = "1.0.0"
    return paths


def test_a_picasso_1_0_file_in_nm_reads_as_the_same_localizations_in_pixels(tmp_path):
    from smappy.locs import in_pixels
    old, new = picasso_files(tmp_path)
    (a, info_a), (b, info_b) = formats.load(old), formats.load(new)
    assert info_a.pixelsize_nm == info_b.pixelsize_nm == PICASSO_PX
    names = [name for name in a.keys() if not name.endswith("_pix")]
    assert {"x_nm", "y_nm", "x_err_nm", "xy_err_nm", "sigma_nm", "sigma_y_nm", "z_nm",
            "z_err_nm", "pick_id"} <= set(names)
    assert set(names) == set(b.keys())
    for name in names:
        assert np.allclose(a[name], b[name]), name
    # the pixel size is kept, so the pixels are still to be had
    assert np.allclose(in_pixels(a, "x_pix"), in_pixels(b, "x_pix"))


@pytest.mark.parametrize("version", ["1.7", b"1.0", "1.10"])
def test_a_later_minor_picasso_format_opens_in_nm(tmp_path, version):
    old, new = picasso_files(tmp_path, version)
    assert np.allclose(formats.load(new)[0]["x_nm"], formats.load(old)[0]["x_nm"])


@pytest.mark.parametrize("version, said", [
    ("2.0", "new.hdf5 is in Picasso's format 2.0"), ("0.9", "format 0.9"),
    ("one", "'one', which is not a version"), (1.0 + 1j, "not a version")])
def test_a_picasso_format_not_known_is_refused_by_its_version(tmp_path, version, said):
    _, new = picasso_files(tmp_path, version)
    with pytest.raises(ValueError, match=said):
        formats.load(new)


def test_a_picasso_1_0_file_is_written_back_in_pixels_with_its_filter_ranges(tmp_path):
    """The export has no format marker, so Picasso 1.0 multiplies its lengths
    by the pixel size -- the Filter ranges of its metadata among them."""
    picks = {"Shape": "Circle", "Centers": [[1300.0, 2600.0]], "Diameter (nm)": 200.0,
             "picasso_format": "1.0"}
    info = [{"Step": "Localize", "Width": 64, "Height": 64, "Frames": 10,
             "Pixelsize": PICASSO_PX, "x": [1, 2]},
            {"Step": "Filter", "x": [130.0, 1300.0], "lpx_mean": [0, 13.0],
             "area": [16900.0, 33800.0], "convexhull": [0.0, PICASSO_PX ** 3],
             "photons": [100, 5000], "z": [-300, 300]},
            {"Step": "Pick", "Picks": "stored in the .hdf5 file (/pick_regions/2)"}]
    old, new = picasso_files(tmp_path, info=info)
    with h5py.File(new, "a") as f:
        f.create_group("pick_regions").create_dataset("2", data=json.dumps(picks))
    locs, _ = formats.load(new)
    path = formats.writer_named("Picasso").save(locs, tmp_path / "back.hdf5")
    with h5py.File(path, "r") as back, h5py.File(old, "r") as before:
        assert "picasso_format" not in back.attrs
        for name in ("x", "y", "lpx", "lpy", "sx", "sy", "z", "lpz"):
            assert np.allclose(back["locs"][name], before["locs"][name]), name
        written = json.loads(back["metadata"][()])
    assert written[0] == info[0]                        # no Filter step: not touched
    assert written[1] == {"Step": "Filter", "x": [1.0, 10.0], "lpx_mean": [0, 0.1],
                          "area": [1.0, 2.0], "convexhull": [0.0, 1.0],
                          "photons": [100, 5000], "z": [-300, 300]}
    assert written[2]["Picks"] == picks                 # nm, as its own marker says
    assert written[3]["Pixelsize"] == PICASSO_PX
    # and read again: the same positions
    assert np.allclose(formats.load(path)[0]["x_nm"], locs["x_nm"])


def blinks_session(dark=True):
    """20 blinks of known length: three localizations in frames f, f+1 and
    f+3 (one dark frame, which merging bridges), so len 4 and n 3; or, with
    ``dark`` off, f..f+2, len 3."""
    from smappy.session import Session
    rng = np.random.default_rng(0)
    n = 60
    x = np.repeat(rng.uniform(500, 5000, 20), 3) + rng.normal(0, 2, n)
    y = np.repeat(rng.uniform(500, 5000, 20), 3) + rng.normal(0, 2, n)
    steps = [0, 1, 3] if dark else [0, 1, 2]
    frame = np.repeat(np.arange(0, 200, 10), 3) + np.tile(steps, 20)
    locs = Localizations({"x_nm": x, "y_nm": y, "frame": frame,
                          "photons": np.full(n, 500.0), "xy_err_nm": np.full(n, 10.0),
                          "cluster_id": np.repeat(np.arange(1, 21), 3)},
                         {"pixelsize_nm": 100.0})
    from smappy.mathparse import remember
    remember(locs, "cluster_id", "", grouped="max")     # as Find clusters writes it
    return Session(locs)


@pytest.mark.parametrize("dark", [True, False])
def test_merged_blinks_are_written_as_picassos_linked_table_with_len_and_n(tmp_path, dark):
    session = blinks_session(dark)
    ctx = session.context()
    export(ctx, tmp_path, "linked.hdf5", localizations="all", grouping="grouped")
    with h5py.File(tmp_path / "linked.hdf5", "r") as f:
        rows = f["locs"][...]
    assert len(rows) == 20
    assert list(rows["n"]) == [3] * 20
    assert list(rows["len"]) == [4 if dark else 3] * 20   # first to last frame
    assert rows.dtype["len"] == np.int32 and rows.dtype["n"] == np.int32
    assert np.allclose(rows["photon_rate"], 500.0)        # photons summed, per localization
    back, _ = formats.load(tmp_path / "linked.hdf5")
    assert list(back["len"]) == list(rows["len"]) and list(back["n"]) == [3] * 20
    # and written again as read: Picasso's own linked table
    again = formats.writer_named("Picasso").save(back, tmp_path / "again.hdf5")
    with h5py.File(again, "r") as f:
        assert list(f["locs"]["len"]) == list(rows["len"])


def test_localizations_are_written_without_len_and_n_as_picassos_unlinked_files(tmp_path):
    ctx = blinks_session().context()
    export(ctx, tmp_path, "locs.hdf5", localizations="all", grouping="ungrouped")
    with h5py.File(tmp_path / "locs.hdf5", "r") as f:
        names = f["locs"].dtype.names
    assert "frame" in names and not {"len", "n", "photon_rate"} & set(names)


def test_without_the_localizations_len_is_taken_as_n_and_said(tmp_path):
    session = blinks_session()
    grouped, _ = session.table(0, "grouped")
    said = []
    path = formats.writer_named("Picasso").save(grouped, tmp_path / "p.hdf5",
                                                report=said.append)
    with h5py.File(path, "r") as f:
        assert list(f["locs"]["len"]) == [3] * 20
    assert any(line.startswith("len written as n") for line in said)


def test_a_file_from_picasso_keeps_its_metadata_list_and_gets_smappys_steps(tmp_path):
    """Picasso -> smappy -> Picasso: the list Picasso wrote is kept, and this
    program's entry is appended -- last, where Picasso reads a key first."""
    rows = np.zeros(4, dtype=[("frame", "u4"), ("x", "f4"), ("y", "f4"), ("photons", "f4"),
                              ("sx", "f4"), ("sy", "f4"), ("bg", "f4"),
                              ("lpx", "f4"), ("lpy", "f4")])
    rows["frame"], rows["x"], rows["y"] = [0, 1, 5, 9], [10, 11, 12, 13], [20, 21, 22, 23]
    rows["photons"], rows["sx"], rows["sy"], rows["lpx"], rows["lpy"] = 900, 1, 1, 0.1, 0.1
    original = [{"Generated by": "Picasso Localize", "Width": 64, "Height": 64,
                 "Frames": 10, "Pixelsize": 130},
                {"Generated by": "Picasso Render : Undrift RCC", "Segmentation": 1000}]
    source = tmp_path / "from_picasso.hdf5"
    with h5py.File(source, "w") as f:
        f.create_dataset("locs", data=rows)
        f.create_dataset("metadata", data=json.dumps(original))
    from smappy.session import Session
    session = Session()
    session.load(source)
    ctx = session.context()
    export(ctx, tmp_path, "back.hdf5", localizations="all", grouping="ungrouped")
    with h5py.File(tmp_path / "back.hdf5", "r") as f:
        info = json.loads(f["metadata"][()])
    assert info[:2] == original
    mine = info[-1]
    assert len(info) == 3 and mine["Generated by"].startswith("smappy")
    assert mine["Pixelsize"] == 130 and mine["Width"] == 64 and mine["Frames"] == 10
    assert [s["what"] for s in mine["Steps"]][:1] == ["load"]
    # the .yaml beside it says the same, one document per step
    import yaml
    docs = list(yaml.safe_load_all((tmp_path / "back.yaml").read_text()))
    assert docs == info
    # and read again, the last step's pixel size is the one used, as in Picasso
    from smappy.io.picasso import from_info
    assert from_info(original + [{"Pixelsize": 100}], "Pixelsize") == 100


def test_picasso_group_offers_every_id_also_on_merged_blinks():
    """`cluster_id` and `molecule_id` are recipes: floats on merged blinks,
    and still offered; the frame and the merge's own numbers are not."""
    from smappy.plugins.file import picasso_groups
    session = blinks_session()
    grouped, _ = session.table(0, "grouped")
    grouped.columns["molecule_id"] = grouped["cluster_id"].astype(np.float32)
    assert grouped["cluster_id"].dtype.kind == "f"
    offered = picasso_groups(grouped)
    assert {"cluster_id", "molecule_id"} <= set(offered)
    assert not {"frame", "group_id", "n_in_group", "x_nm"} & set(offered)
    plugin = plugins.get("File/Export/Localizations")
    ctx = session.context()
    state = plugin().describe(ctx, plugin.Settings(path="a.hdf5"))
    assert "cluster_id" in [value for value, _ in state.choices["group"]]


def test_an_id_on_merged_blinks_is_written_as_picassos_whole_numbered_group(tmp_path):
    session = blinks_session()
    export(session.context(), tmp_path, "g.hdf5", localizations="all",
           grouping="grouped", group="cluster_id")
    with h5py.File(tmp_path / "g.hdf5", "r") as f:
        rows = f["locs"][...]
    assert rows.dtype["group"] == np.int32
    assert sorted(rows["group"]) == list(range(1, 21))


@pytest.mark.parametrize("chunks", [None, (1000,)])
def test_a_picasso_table_made_and_never_written_is_refused_not_read_as_zeros(tmp_path, chunks):
    # 1.5 kB declaring 16.6 million rows, all of them HDF5's fill value
    fields = [("frame", "f8"), ("x", "f8"), ("y", "f8"), ("lpx", "f8"), ("lpy", "f8")]
    path = tmp_path / "converted.hdf5"
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", shape=(16_599_295,), dtype=fields, chunks=chunks)
    assert path.stat().st_size < 10_000
    assert formats.reader_for(path).name == "Picasso"
    with pytest.raises(ValueError, match="declares 16,599,295 localizations but holds none"):
        formats.load(path)
    # written, even with zeros, and empty: read as they are
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", data=np.zeros(3, dtype=fields), chunks=chunks and (1,))
    assert len(formats.load(path)[0]) == 3
    with h5py.File(path, "w") as f:
        f.create_dataset("locs", shape=(0,), dtype=fields)
    assert len(formats.load(path)[0]) == 0


def test_this_programs_own_hdf5_is_not_taken_for_picassos(tmp_path):
    path = formats.save(table(), tmp_path / "mine.hdf5")
    assert formats.reader_for(path).name == "smappy HDF5"


# ----------------------------------------------------------------- DECODE

def decode_file(path, xy_unit="px"):
    """As decode.utils.emitter_io.save_h5 writes one: an empty dataset for
    what was not predicted."""
    with h5py.File(path, "w") as f:
        f.create_group("meta").attrs.update({"xy_unit": xy_unit,
                                             "px_size": np.array([100.0, 120.0])})
        f.create_group("decode").attrs.update({"version": "0.10.0"})
        g = f.create_group("data")
        g["xyz"] = np.array([[1.0, 2.0, -50.0], [3.0, 4.0, 60.0]], np.float32)
        g["xyz_sig"] = np.array([[0.1, 0.1, 20.0], [0.2, 0.2, 30.0]], np.float32)
        g.create_dataset("xyz_cr", data=h5py.Empty("f"))
        g["phot"] = np.array([1000.0, 2000.0], np.float32)
        g.create_dataset("phot_cr", data=h5py.Empty("f"))
        g["phot_sig"] = np.array([30.0, 40.0], np.float32)
        g["frame_ix"] = np.array([0, 3])
        g["id"] = np.array([-1, -1])
        g["prob"] = np.array([0.9, 0.5], np.float32)
        g["bg"] = np.array([5.0, 6.0], np.float32)
        g.create_dataset("bg_cr", data=h5py.Empty("f"))
        g["bg_sig"] = np.array([1.0, 1.0], np.float32)
    return path


def test_a_decode_file_reads_x_and_y_from_pixels_and_z_as_it_is(tmp_path):
    """DECODE's x is the rows, SMAPpy's y: its first coordinate and pixel size are y's."""
    path = decode_file(tmp_path / "fit.h5")
    assert formats.reader_for(path).name == "DECODE"
    locs, info = formats.load(path)
    assert np.allclose(locs["y_nm"], [100, 300]) and np.allclose(locs["x_nm"], [240, 480])
    assert np.allclose(locs["z_nm"], [-50, 60])
    assert np.allclose(locs["y_err_nm"], [10, 20]) and np.allclose(locs["x_err_nm"], [12, 24])
    assert np.allclose(locs["z_err_nm"], [20, 30])
    assert list(locs["frame"]) == [0, 3] and np.allclose(locs["prob"], [0.9, 0.5])
    assert np.allclose(locs["photons_err"], [30, 40])
    assert "x_crlb_nm" not in locs and "photons_crlb" not in locs   # empty in the file
    assert info.pixelsize_nm == 110


def test_decode_crlbs_are_kept_as_standard_deviations(tmp_path):
    path = decode_file(tmp_path / "fit.h5", xy_unit="nm")
    with h5py.File(path, "a") as f:
        del f["data/xyz_cr"]
        f["data/xyz_cr"] = np.array([[4.0, 9.0, 100.0], [16.0, 25.0, 400.0]], np.float32)
    locs, _ = formats.load(path)
    assert np.allclose(locs["y_nm"], [1, 3])            # already in nm
    assert np.allclose(locs["y_crlb_nm"], [2, 4]) and np.allclose(locs["x_crlb_nm"], [3, 5])
    assert np.allclose(locs["z_crlb_nm"], [10, 20])


def test_a_decode_plex_file_reads_each_channel_as_a_column_of_its_own(tmp_path):
    """DECODE-Plex writes phot, bg, their sigmas and bounds and prob_code N x 2:
    read whole they were 2-D "columns" that broke merging."""
    path = decode_file(tmp_path / "plex.h5")
    with h5py.File(path, "a") as f:
        g = f["data"]
        for name in ("phot", "phot_sig", "phot_cr", "bg", "bg_sig"):
            del g[name]
        g["phot"] = np.array([[600.0, 400.0], [1500.0, 500.0]], np.float32)
        g["phot_sig"] = np.array([[30.0, 40.0], [5.0, 12.0]], np.float32)
        g["phot_cr"] = np.array([[9.0, 16.0], [25.0, 144.0]], np.float32)
        g["bg"] = np.array([[5.0, 7.0], [6.0, 8.0]], np.float32)
        g["bg_sig"] = np.array([[1.0, 2.0], [1.0, 2.0]], np.float32)
        g["prob_code"] = np.array([[0.9, 0.1], [np.nan, 0.6]], np.float32)
    locs, _ = formats.load(path)
    assert all(np.ndim(locs[c]) == 1 for c in locs)
    assert np.allclose(locs["photons_ch0"], [600, 1500]) and np.allclose(locs["photons_ch1"], [400, 500])
    assert np.allclose(locs["photons"], [1000, 2000])                      # the sum, as the fitter's
    assert np.allclose(locs["photons_ch1_err"], [40, 12])
    assert np.allclose(locs["photons_err"], [50, 13])                      # in quadrature
    assert np.allclose(locs["photons_ch1_crlb"], [4, 12]) and np.allclose(locs["photons_crlb"], [5, 13])
    assert np.allclose(locs["background"], [5, 6]) and np.allclose(locs["background_ch1"], [7, 8])
    assert np.allclose(locs["background_ch1_err"], [2, 2])
    assert np.allclose(locs["prob_code_ch1"], [0.1, 0.6]) and np.isnan(locs["prob_code_ch0"][1])
    assert "prob_code" not in locs


def test_a_decode_plex_table_merges(tmp_path):
    """What broke on 51 M rows: merging with a NaN in a per-channel column."""
    from smappy.group import GroupSettings, group
    path = decode_file(tmp_path / "plex.h5")
    with h5py.File(path, "a") as f:
        g = f["data"]
        del g["phot"]
        g["phot"] = np.array([[600.0, 400.0], [1500.0, 500.0]], np.float32)
        g["prob_code"] = np.array([[0.9, 0.1], [np.nan, 0.6]], np.float32)
        g["xyz"][1] = g["xyz"][0]          # one place, adjacent frames: one blink
        del g["frame_ix"]
        g["frame_ix"] = np.array([0, 1])
    locs, _ = formats.load(path)
    grouped, _ = group(locs, GroupSettings())
    assert len(grouped) == 1 and np.isclose(grouped["photons"][0], 3000)
    assert np.isclose(grouped["prob_code_ch0"][0], 0.9)                    # the one with a value


def test_a_reader_that_leaves_a_column_with_two_values_per_row_is_refused(tmp_path, monkeypatch):
    from smappy.io import decode
    path = decode_file(tmp_path / "fit.h5")
    real = decode.load

    def wide(p):
        locs, info = real(p)
        locs.columns["photons"] = np.stack([locs["photons"]] * 2, 1)
        return locs, info
    monkeypatch.setattr(formats.reader_for(path), "load", wide)
    with pytest.raises(ValueError, match=r"photons \(2, 2\)"):
        formats.load(path)


# ----------------------------------------------------------------- export

def export(ctx, tmp_path, name="out.csv", **settings):
    plugin = plugins.get("File/Export/Localizations")()
    return plugin.run(ctx, plugin.Settings(path=str(tmp_path / name), **settings))


def test_export_writes_what_is_shown_or_everything(tmp_path):
    locs = table()
    mask = np.array([True, False, True, False, True, False])
    ctx = Context(locs=locs, selection=Selection(mask))
    export(ctx, tmp_path, "shown.csv")
    export(ctx, tmp_path, "all.csv", localizations="all")
    assert len(formats.load(tmp_path / "shown.csv")[0]) == 3
    assert len(formats.load(tmp_path / "all.csv")[0]) == 6


def test_export_writes_the_ticked_columns_and_picasso_by_the_name(tmp_path):
    ctx = Context(locs=table())
    export(ctx, tmp_path, "few.tsv", columns=["x_nm", "y_nm", "frame"])
    assert (tmp_path / "few.tsv").read_text().splitlines()[0] == "x_nm\ty_nm\tframe"
    result = export(ctx, tmp_path, "p.hdf5", group="cluster_id")
    assert "Picasso" in result.text
    assert formats.reader_for(tmp_path / "p.hdf5").name == "Picasso"


def test_export_shows_columns_for_text_and_a_group_for_picasso():
    plugin = plugins.get("File/Export/Localizations")
    describe = plugin().describe
    assert describe(None, plugin.Settings(path="a.csv")).shown == \
        {"columns": True, "group": False}
    assert describe(None, plugin.Settings(path="a.hdf5")).shown == \
        {"columns": False, "group": True}


def test_export_writes_merged_blinks_when_asked(tmp_path):
    from smappy.session import Session
    rng = np.random.default_rng(0)
    n = 40                         # 20 blinks of two frames each
    x = np.repeat(rng.uniform(0, 5000, 20), 2) + rng.normal(0, 2, n)
    y = np.repeat(rng.uniform(0, 5000, 20), 2) + rng.normal(0, 2, n)
    frame = np.repeat(np.arange(0, 60, 3), 2) + np.tile([0, 1], 20)
    session = Session(Localizations({"x_nm": x, "y_nm": y, "frame": frame,
                                     "photons": np.full(n, 500.0),
                                     "xy_err_nm": np.full(n, 10.0)}))
    ctx = session.context()
    export(ctx, tmp_path, "blinks.csv", localizations="all", grouping="grouped")
    export(ctx, tmp_path, "locs.csv", localizations="all", grouping="ungrouped")
    assert len(formats.load(tmp_path / "blinks.csv")[0]) == 20
    assert len(formats.load(tmp_path / "locs.csv")[0]) == 40


def test_load_is_a_button_for_the_window_only():
    plugin = plugins.get("File/Load/Load")
    assert plugin.window == "open files"
    with pytest.raises(ValueError, match="File/Load/Auto"):
        plugin().run(Context(), plugin.Settings())


def test_the_export_panel_lists_the_tables_columns_to_tick(tmp_path):
    """All ticked is [] -- every column, also one a later table adds --
    and unticking one leaves the rest; the list is hidden for Picasso."""
    pytest.importorskip("PySide6")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication
    QApplication.instance() or QApplication([])
    from smappy.gui.plugin_panel import PluginPanel
    from smappy.session import Session
    panel = PluginPanel(plugins.get("File/Export/Localizations"), Session(table()))
    field = panel.form.fields["columns"]
    names = [field.list.item(i).data(Qt.UserRole) for i in range(field.list.count())]
    assert set(names) >= set(table().keys())       # and what merging blinks wrote
    assert field.value() == []
    field.list.item(names.index("chi2")).setCheckState(Qt.Unchecked)
    assert "chi2" not in field.value() and "x_nm" in field.value()
    assert panel.form.value().columns == field.value()
    panel.form.fields["path"].set(str(tmp_path / "p.hdf5"))
    panel._react("path")
    assert panel.form.row_layouts["columns"].isRowVisible(field) is False
    assert panel.form.row_layouts["group"].isRowVisible(panel.form.fields["group"])
