---
version: "1"
covers: [smappy.plugins.roi_files.LoadRois, smappy.roi_manager.rois_file.read_rois, smappy.roi_manager.rois_file.add_rois]
---

## What it does

Adds ROIs that [Save ROIs](plugin:File/Export/ROIs) wrote to the file the
ROI manager shows: the regions of one data set, used on another.  In the GUI
the same is on the right-click menu of the ROI manager's list header
(*Load ROIs from a file...*).

## How it works

**Onto the file shown.**  The ROIs are added to the file the ROI manager
shows (or the only one open), at the places in nm they had.  Each is a new
ROI, numbered on from the ROIs the file has; nothing measured comes with
them.  The whole load is one step of the ROI manager's undo.

**Their shape and what was set on them** come back as saved: polygon or
ellipse, keywords, named lines, angle, frame and z ranges, *use*, comment.

## Parameters

### path
A file Save ROIs wrote; any other JSON is refused with the reason.

### replace
Ticked, the file's own ROIs are removed first, so that the file holds the
loaded ones only -- one undo brings them back.

## Output

The ROIs in the ROI manager, and a line saying how many were added to which
file.
