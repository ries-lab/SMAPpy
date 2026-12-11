"""Reading a TIFF stack that an acquisition left unfinished."""
import numpy as np
import tifffile

from smappy.io.tiff import open_stack


def test_a_last_page_that_is_not_a_frame_is_neither_counted_nor_read(tmp_path):
    # An acquisition stopped while writing leaves a last page that is not a whole frame; a block that
    # reached it failed to stack.  The frames before it are all there.
    path = tmp_path / "movie_MMStack_Pos0.ome.tif"
    frames = np.arange(5 * 8 * 8, dtype=np.uint16).reshape(5, 8, 8)
    with tifffile.TiffWriter(path) as w:
        for f in frames:
            w.write(f, contiguous=False)
        w.write(np.zeros((1, 1), np.uint16), contiguous=False)
    src = open_stack(path)
    assert src.n_frames == 5
    blocks = list(src.frames(chunk=2, start=3))
    assert [b.shape for _, b in blocks] == [(2, 8, 8)]
    assert np.array_equal(np.concatenate([b for _, b in src.frames(chunk=3)]), frames)


def _series(tmp_path, n=(5, 4)):
    """A Micro-Manager-named series of files with ``n`` frames each, every pixel its frame's number."""
    frames = np.arange(sum(n), dtype=np.uint16)[:, None, None] * np.ones((1, 6, 7), np.uint16)
    paths, k = [], 0
    for i, count in enumerate(n):
        path = tmp_path / ("movie_MMStack_Pos0" + (f"_{i}" if i else "") + ".ome.tif")
        with tifffile.TiffWriter(path) as w:
            for f in frames[k:k + count]:
                w.write(f, contiguous=False)
        paths.append(path)
        k += count
    return paths, frames


def _index_map(monkeypatch, shuffle=True, broken=False):
    """tifffile's ``micromanager_metadata`` with an ``IndexMap`` as Micro-Manager writes one: an entry per
    frame, the page offset last, allocated longer than used (zeros).  tifffile cannot write the header."""
    def metadata(tf):
        offsets = np.array([p.offset for p in tf.pages], np.uint32) + (8 if broken else 0)
        rows = np.zeros((len(offsets) + 3, 5), np.uint32)
        rows[:len(offsets), 2], rows[:len(offsets), 4] = np.arange(len(offsets)), offsets
        if shuffle:
            rows[:len(offsets)] = rows[:len(offsets)][::-1]
        return {"Summary": {}, "IndexMap": rows}
    monkeypatch.setattr(tifffile.TiffFile, "micromanager_metadata", property(metadata))
    monkeypatch.setattr(tifffile.TiffFile, "is_micromanager", property(lambda tf: True), raising=False)


def test_frames_are_counted_and_read_through_micro_managers_index_map(tmp_path, monkeypatch):
    # Walking the pages to count them cost 28 s for 34 GB on iCloud Drive; the map in each file's
    # header gives the count and where each frame is
    paths, frames = _series(tmp_path)
    _index_map(monkeypatch)
    src = open_stack(paths[0])
    assert src.n_frames == 9 and src.offsets is not None and [len(o) for o in src.offsets] == [5, 4]
    assert np.array_equal(np.concatenate([b for _, b in src.frames(chunk=2)]), frames)
    across = list(src.frames(chunk=10, start=3, stop=7))
    assert across[0][0] == 3 and np.array_equal(across[0][1], frames[3:7])
    assert np.array_equal(src.frame(8), frames[8])


def test_a_map_that_does_not_point_at_the_pages_is_not_trusted(tmp_path, monkeypatch):
    paths, frames = _series(tmp_path)
    _index_map(monkeypatch, broken=True)
    src = open_stack(paths[0])
    assert src.offsets is None and src.n_frames == 9
    assert np.array_equal(src.frame(6), frames[6])


# ------------------------------------------------------------ without Micro-Manager's metadata
def test_a_cropped_ome_tiff_still_gives_its_pixel_frame_time_exposure_and_detector(tmp_path):
    # Fiji's crop keeps the OME-XML and drops Micro-Manager's tags: what the header says is read
    from smappy.io.tiff import resolve_camera
    path = tmp_path / "cell_MMStack_Pos0.ome.tif"
    frames = np.zeros((4, 8, 8), np.uint16)
    tifffile.imwrite(path, frames, ome=True, metadata={
        "axes": "TYX", "PhysicalSizeX": 0.127, "PhysicalSizeY": 0.127, "TimeIncrement": 2.0,
        "TimeIncrementUnit": "s", "Plane": {"ExposureTime": [0.05] * 4, "ExposureTimeUnit": ["s"] * 4}})
    src = open_stack(path)
    assert src.header["pixelsize_um"] == 0.127
    assert src.header["frame_time_ms"] == 2000.0
    assert src.header["exposure_ms"] == 50.0
    r = resolve_camera(src)
    assert r.values["pixelsize_um"] == 0.127 and r.values["frame_time_ms"] == 2000.0
    assert r.sources["pixelsize_um"].detail == "the file's OME / ImageJ header"
    assert sorted(r.missing) == ["conversion", "offset"]       # no header says those


def test_an_imagej_stack_gives_its_frame_interval_and_its_pixel_in_microns(tmp_path):
    path = tmp_path / "cell.tif"
    tifffile.imwrite(path, np.zeros((3, 8, 8), np.uint16), imagej=True, resolution=(1 / 0.16, 1 / 0.16),
                     metadata={"axes": "TYX", "unit": "micron", "finterval": 2, "fps": 30})
    src = open_stack(path)
    assert src.header["pixelsize_um"] == 0.16
    assert src.header["frame_time_ms"] == 2000.0           # finterval, not the playback fps


def test_a_screens_resolution_is_no_pixel_size(tmp_path):
    # 72 dpi, the default of many writers, would be a pixel of 353 um
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.zeros((2, 8, 8), np.uint16), resolution=(72, 72), resolutionunit=2)
    assert "pixelsize_um" not in open_stack(path).header


def test_the_header_reader_finds_the_ome_pixel_size(tmp_path):
    from smappy.io.tiff import header_values
    path = tmp_path / "movie.ome.tif"
    tifffile.imwrite(path, np.zeros((2, 8, 8), np.uint16), ome=True,
                     metadata={"axes": "TYX", "PhysicalSizeX": 0.1, "PhysicalSizeY": 0.1})
    with tifffile.TiffFile(path) as tf:
        assert header_values(tf)["pixelsize_um"] == 0.1
