---
version: "1"
covers: [smappy.plugins.roi_files.SaveRois, smappy.roi_manager.rois_file.write_rois, smappy.roi_manager.rois_file.rois_document]
---

## What it does

Saves the ROI manager's [ROIs](plugin:Panels/Glossary) to a file of their own,
so that the same regions can be used on another data set: the same 24 µm
square on every field of a sample, or a region drawn once on one acquisition
and wanted on the next.  [Load ROIs](plugin:File/Load/ROIs) reads them back.

A file's ROIs are saved with its localizations anyway, whenever the file is
saved.  This is only for carrying them somewhere else.  In the GUI the same
is on the right-click menu of the ROI manager's list (*Save ROIs to a
file...*); this plugin is the way for a chain, a batch or the assistant.

## How it works

**What is saved.**  Each ROI's shape and place in nm -- its centre, and its
polygon or ellipse when it has one of its own -- and what was set on it:
its keywords, its named lines, its angle, its frame and z ranges, its ids,
whether it is used, and its comment.  With them the project's ROI shape and
size, which an ROI without a shape of its own takes.

**What is not.**  What was measured in the ROIs: results belong to the data
they were measured on, and the ROIs are new where they are loaded.

**The file** is JSON, readable as text; each ROI also notes the number and
the file it had, for the record.

## Parameters

### rois
*the selected* is what the ROI manager has selected, or every ROI when none
is -- as every action on the ROIs chooses.  *used* takes the ROIs ticked to
use, *all* every one.

### path
A `.json` file.  A file that is there already is asked about before it is
replaced.

## Output

The file, and a line saying how many ROIs went into it.
