"""The ROI manager's ROIs to a file and back onto another data set (`roi_manager.rois_file`)."""
import json

import pytest

from smappy import plugins
from smappy.roi_manager.rois_file import KIND, add_rois, read_rois, write_rois
from test_roi_session import _manager, _table, rois_of


def test_rois_go_to_a_file_with_their_shape_and_keywords_and_come_back_as_new_rois(tmp_path):
    project, source = rois_of(_table(), _table(seed=1))
    first, other = list(project.sources)
    square = project.add_roi(first, [2000, 2000])
    drawn = project.add_roi(first, [6000, 6000],
                            polygon=[[5000, 5000], [7000, 5000], [7000, 7000], [5000, 7000]])
    drawn.annotations = {"quality": "good"}
    drawn.frames = [100, 900]
    drawn.use = False
    path = write_rois(tmp_path / "set.json", project, [square.id, drawn.id])
    saved = json.loads(path.read_text())
    assert saved["kind"] == KIND and saved["units"] == "nm" and len(saved["rois"]) == 2

    added = add_rois(project, other, read_rois(path))
    assert [r.file_id for r in added] == [other, other]
    assert {r.id for r in added}.isdisjoint({square.id, drawn.id})
    assert [r.number for r in added] == [3, 4]                    # numbered on, never shared
    copy = added[1]
    assert copy.polygon == drawn.polygon and copy.frames == [100, 900] and copy.use is False
    assert copy.annotations == {"quality": "good"}
    # one undo step takes the whole load back
    project.undo()
    assert not project.rois_of(other)


def test_replace_removes_the_files_rois_first_and_a_foreign_file_is_refused(tmp_path):
    project, source = rois_of(_table())
    file_id = next(iter(project.sources))
    a = project.add_roi(file_id, [2000, 2000])
    path = write_rois(tmp_path / "one.json", project, [a.id])
    project.add_roi(file_id, [4000, 4000])
    add_rois(project, file_id, read_rois(path), replace=True)
    assert len(project.rois_of(file_id)) == 1
    (tmp_path / "other.json").write_text(json.dumps({"rois": []}))
    with pytest.raises(ValueError, match="not an ROI file"):
        read_rois(tmp_path / "other.json")
    with pytest.raises(ValueError, match="no ROIs"):
        write_rois(tmp_path / "none.json", project, [])


def test_the_plugins_save_the_chosen_rois_and_load_them_onto_the_file_shown(tmp_path):
    project, source = rois_of(_table())
    session = project.session
    file_id = next(iter(project.sources))
    a = project.add_roi(file_id, [2000, 2000])
    b = project.add_roi(file_id, [6000, 6000])
    b.use = False
    path = tmp_path / "used.json"
    result = session.run(plugins.get("File/Export/ROIs")(), plugins.settings_from(
        plugins.get("File/Export/ROIs").Settings, {"path": str(path), "rois": "used"}))
    assert result.data["rois"] == 1
    result = session.run(plugins.get("File/Load/ROIs")(), plugins.settings_from(
        plugins.get("File/Load/ROIs").Settings, {"path": str(path)}))
    assert result.data["rois"] == 1 and len(project.rois_of(file_id)) == 3
    assert result.rois and result.rois[0].center == a.center


def test_the_roi_lists_menus_offer_saving_and_loading(tmp_path):
    session, window = _manager(tmp_path)
    file_id = next(iter(session.rois.sources))
    roi = session.rois.add_roi(file_id, [2000, 2000])
    labels = [a.text() for a in window.header_menu().actions()]
    assert "Save ROIs to a file..." in labels and "Load ROIs from a file..." in labels
    assert any(a.text().startswith("Save") for a in window.list_menu([roi.id], roi.id).actions())
    window.save_rois([roi.id], str(tmp_path / "w.json"))
    window.load_rois(str(tmp_path / "w.json"))
    assert len(session.rois.rois_of(file_id)) == 2
    window.close()
