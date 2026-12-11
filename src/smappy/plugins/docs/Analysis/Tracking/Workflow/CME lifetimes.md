---
version: "1"
covers: [smappy.chain.ChainPlugin.run, smappy.plugins.fit_cme.CMEEvents.run, smappy.plugins.cme_analysis.CMEAnalysis.run]
---

## What it does

Takes a [TIRF](plugin:Panels/Glossary) movie of fluorescent clathrin from
the raw frames to one row of numbers: how many
[clathrin-coated pits](plugin:Panels/Glossary) and
[abortive structures](plugin:Panels/Glossary) start per µm² and minute,
how long they live, and how bright they get -- with each event's intensity
over time kept, and an ROI per track in the ROI manager, each with its kind
as a keyword: CCP, abortive, visitor or plaque.

It is a [chain](plugin:Panels/Glossary): the plugins it runs, one after the
other, each with its own settings in a section of this panel, inside the
folded *steps* section.  The settings at the top are those that differ
between data sets:

* *movie* -- the raw movie (a batch sets it to each of its files);
* *frames before and after* -- how many frames around each track are
  measured to tell whether it was seen whole;
* *divide out brightness* -- divide the intensities by the structures'
  brightness over the movie (off: shown only);
* *threshold* -- the brightness that makes a pit; 0 finds it from the
  movie, a typed one compares conditions at a control's.

## How it works

1. [CME events](plugin:Localize/CME events) finds the structures, links
   them into tracks and measures each in every frame of its life and around
   it.
2. *Layers* shows every row of the table: the frames before and after a
   track would otherwise be filtered out.
3. [CME analysis](plugin:Analysis/Tracking/CME analysis) sorts the tracks
   into categories and classes and measures lifetimes, densities and
   cohorts.
4. [Segment regions](plugin:Analysis/Regions/Segment regions) makes an ROI
   of each classified track, drawn as the track, with the keyword list
   *structure*: CCP, abortive, visitor, or plaque for a structure there from
   the movie's start to its end.  In the ROI manager, *annotate* shows the
   list; *Filter ROIs* with `structure == "abortive"` keeps one kind.

## Output

The steps' outputs: the fitted table saved beside the movie, the classes on
the localizations, the tracks as region tables of `track_id`, the ROIs, and
*CME analysis*' row of numbers, which a batch writes one per movie.
