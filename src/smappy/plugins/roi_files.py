"""The ROI manager's ROIs saved to a file, and read back onto another data set.

The work is `smappy.roi_manager.rois_file`'s; these are the two doors to it a chain, a batch and
the assistant use -- and the GUI, from the ROI list's right-click menu (*Save ROIs...*,
*Load ROIs...*), with no button of their own: the ROIs of a file are saved with it anyway, and
these are for the rarer case of carrying them to another.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from . import Context, Plugin, Result, param, register

ROI_FILTER = "ROIs (*.json)"


def _project(ctx: Context):
    project = ctx.rois
    if project is None or ctx.session is None:
        raise ValueError("no ROI manager: open localizations first")
    return project


@dataclass
class SaveRoisSettings:
    path: str = param("", label="file", kind="save_file", file_filter=ROI_FILTER,
                      help="the .json file the ROIs go to")
    rois: str = param("selected", label="ROIs",
                      choices=(("selected", "the selected (all when none is)"),
                               ("used", "used (ticked)"), ("all", "all")),
                      help="which of the ROI manager's ROIs")


@register("File/Export/ROIs")
class SaveRois(Plugin):
    """Save the ROI manager's ROIs -- their shapes, keywords, lines and ranges -- to a file, to
    use them on another data set."""

    name = "Save ROIs"
    Settings = SaveRoisSettings
    changes_locs = False
    version = "1"

    def run(self, ctx: Context, settings: SaveRoisSettings) -> Result:
        from ..roi_manager.rois_file import write_rois
        project = _project(ctx)
        if not settings.path:
            raise ValueError("name the file the ROIs go to")
        ordered = [i for i in project.ordered_ids() if i in project.rois]
        if settings.rois == "selected":
            picked = set(project.chosen())
            ids = [i for i in ordered if i in picked]
        elif settings.rois == "used":
            ids = [i for i in ordered if project.rois[i].use]
        else:
            ids = ordered
        written = write_rois(settings.path, project, ids)
        return Result(text=f"{len(ids)} ROIs saved to {written}",
                      data={"rois": len(ids), "path": str(written)}, settings=settings)


@dataclass
class LoadRoisSettings:
    path: str = param("", label="file", kind="open_file", file_filter=ROI_FILTER,
                      help="a file Save ROIs wrote")
    replace: bool = param(False, label="replace",
                          help="remove the file's ROIs before adding these")


@register("File/Load/ROIs")
class LoadRois(Plugin):
    """Add ROIs saved by Save ROIs to the file the ROI manager shows."""

    name = "Load ROIs"
    Settings = LoadRoisSettings
    changes_locs = False
    version = "1"

    def run(self, ctx: Context, settings: LoadRoisSettings) -> Result:
        from ..roi_manager.rois_file import add_rois, default_file, read_rois
        project = _project(ctx)
        if not settings.path:
            raise ValueError("choose the ROI file to load")
        document = read_rois(settings.path)
        file_id = default_file(project)
        if file_id is None:
            raise ValueError("no file in the ROI manager to add the ROIs to")
        added = add_rois(project, file_id, document, replace=settings.replace,
                         label=f"Load ROIs from {Path(settings.path).name}")
        name = getattr(project.sources.get(file_id), "name", file_id)
        return Result(text=f"{len(added)} ROIs from {Path(settings.path).name} added to {name}",
                      data={"rois": len(added), "file": name}, rois=added, settings=settings)
