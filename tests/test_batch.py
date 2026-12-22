"""A chain over many files: resolved, validated strictly, each file processed
alone, its numbers and figures written, and a re-run skipping what is done."""
import csv
import json
from dataclasses import dataclass, field

import numpy as np
import pytest
import yaml

from smappy import batch, chain
from smappy.batch import BatchError, Input, Job, Output
from smappy.chain import ChainSpec, Step
from smappy.io.hdf5 import load_localizations, save_localizations
from smappy.plugins import Plugin, Result, param, register

from test_batch_foundations import blinks


def chain_spec(**extra):
    return ChainSpec(steps=[
        Step(plugin="Analysis/Process/Layers", label="filter",
             values={"layers": [{"grouped": False, "start": "empty",
                                 "bounds": [{"field": "xy_err_nm", "hi": 20}]}],
                     "remove": True}),
        Step(plugin="Analysis/Process/Math Parser", label="flag",
             values={"field": "bright", "expression": "photons > 500"}),
        Step(plugin="Analysis/Measure/Localization Statistics", label="stats",
             values={"source": "all", "bins": 20}),
    ], **extra)


@pytest.fixture
def folder(tmp_path):
    data = tmp_path / "data"
    for n, (a, b) in enumerate([(5, 40), (5, 25), (10, 60)]):
        locs = blinks(seed=n)
        locs.columns["xy_err_nm"] = np.repeat(np.linspace(a, b, 40), 4)
        (data / f"cell{n}").mkdir(parents=True)
        save_localizations(data / f"cell{n}" / "locs.h5", locs)
    return data


def write(tmp_path, job):
    path = tmp_path / "job.batch.yaml"
    batch.write_job(job, path)
    return batch.read_job(path)


def test_a_job_file_reads_back_as_it_was_written(tmp_path, folder):
    job = Job(chain=chain_spec(), inputs=[Input(folder=str(folder), exclude=["*bead*"]),
                                          Input(file=str(folder / "cell0" / "locs.h5"),
                                                overrides={"stats.bins": 10})],
              output=Output(figures="svg"), overrides={"flag.field": "b"}, name="t")
    back = write(tmp_path, job)
    assert back.to_dict() == job.to_dict()
    # a chain given by file is written by file
    chain.write(chain_spec(), tmp_path / "c.chain.yaml")
    raw = yaml.safe_load((tmp_path / "job.batch.yaml").read_text())
    raw["chain"] = "c.chain.yaml"
    (tmp_path / "j2.batch.yaml").write_text(yaml.safe_dump(raw))
    assert batch.read_job(tmp_path / "j2.batch.yaml").to_dict()["chain"].endswith("c.chain.yaml")


def test_inputs_resolve_to_one_list_with_names_that_do_not_collide(tmp_path, folder):
    job = Job(chain=chain_spec(), inputs=[Input(folder=str(folder)),
                                          Input(file=str(folder / "cell1" / "locs.h5"))],
              output=Output(folder=str(folder / "out")))
    (folder / "out" / "old").mkdir(parents=True)
    save_localizations(folder / "out" / "old" / "locs_proc.h5", blinks())
    items = batch.resolve_inputs(job, "localizations")
    assert [i.name for i in items] == ["cell0_locs", "cell1_locs", "cell2_locs"]
    job.inputs[0].exclude = ["cell2/*"]
    assert [i.name for i in batch.resolve_inputs(job, "localizations")] == \
        ["cell0_locs", "cell1_locs"]


def test_validation_is_strict_where_reading_is_tolerant(tmp_path, folder):
    job = Job(chain=chain_spec(), inputs=[Input(folder=str(folder))])
    assert batch.validate(job) == []
    job.chain.steps[2].values["binz"] = 3
    job.chain.steps[1].values["where"] = "everywhere"
    job.overrides = {"stats.bins": "many", "nope.x": 1}
    messages = [str(p) for p in batch.validate(job)]
    assert any("no field 'binz'" in m for m in messages)
    assert any("'everywhere' is not one of" in m for m in messages)
    assert any("stats.bins: 'many' is not a number" in m for m in messages)
    assert any("no field 'nope.x'" in m for m in messages)
    empty = Job(chain=chain_spec(), inputs=[Input(folder=str(tmp_path / "empty_dir"))])
    (tmp_path / "empty_dir").mkdir()
    assert any("nothing to process" in str(p) for p in batch.validate(empty))
    missing = Job(chain=ChainSpec(steps=[Step(plugin="Analysis/Gone")]),
                  inputs=[Input(folder=str(folder))])
    assert any("not installed" in str(p) for p in batch.validate(missing))


def test_a_batch_processes_each_file_alone_and_writes_what_it_found(tmp_path, folder):
    job = write(tmp_path, Job(
        chain=chain_spec(), name="t",
        inputs=[Input(folder=str(folder)),
                Input(file=str(folder / "cell2" / "locs.h5"),
                      overrides={"filter": {"remove": False}})]))
    lines = []
    report = batch.run(job, emit=lambda *f: lines.append(f))
    out = tmp_path / "job_output"
    assert report["status"] == "complete"
    assert [f["status"] for f in report["files"]] == ["done"] * 3
    assert lines[0] == ("JOBS", 3) and lines[-1][0] == "REPORT"

    # the processed table, with the chain's entry at the end of its log
    kept = load_localizations(out / "cell0_locs" / "locs_proc.h5")
    assert len(kept) == 4 * np.sum(np.linspace(5, 40, 40) <= 20)
    assert "bright" in kept
    history = kept.metadata["history"]
    assert history[-1]["what"] == "Analysis/Chains/Unsaved chain"
    assert [s["label"] for s in history[-1]["steps"]] == ["filter", "flag", "stats"]
    # a file's own override: cell2 was filtered but nothing was removed
    all_of_it = load_localizations(out / "cell2_locs" / "locs_proc.h5")
    assert len(all_of_it) == 160

    record = json.loads((out / "cell0_locs" / "results.json").read_text())
    assert record["status"] == "done" and record["n_localizations"] == len(kept)
    assert record["steps"][2]["data"]["n"] == len(kept)
    assert any(p.endswith(".png") for p in record["output"]["figures"])
    with (out / "summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["status"] for r in rows] == ["done"] * 3
    assert int(rows[0]["stats.n"]) == len(kept)
    assert json.loads((out / "batch_report.json").read_text())["status"] == "complete"


def test_a_rerun_skips_what_is_done_and_redoes_what_changed(tmp_path, folder):
    # one trend panel: the page's twelve automatic ones, drawn after every run, were most of this test's time
    job = write(tmp_path, Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
                              output=Output(figures="none", trends=["n_localizations"])))
    batch.run(job)
    again = batch.run(job)
    assert [f["status"] for f in again["files"]] == ["unchanged"] * 3
    job.inputs.append(Input(file=str(folder / "cell1" / "locs.h5"),
                            overrides={"stats.bins": 30}))
    # a second mention of cell1 gives it overrides: that file, and only it, again
    assert [f["status"] for f in batch.run(job)["files"]] == ["unchanged", "done",
                                                              "unchanged"]
    # the job's override reaches the other two; cell1 has had 30 of its own
    job.overrides = {"stats.bins": 30}
    assert [f["status"] for f in batch.run(job)["files"]] == ["done", "unchanged", "done"]
    # the summary still has every row after a run that skipped them all
    batch.run(job)
    with (tmp_path / "job_output" / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 3


def test_one_bad_file_costs_that_file(tmp_path, folder):
    (folder / "cell1" / "locs.h5").write_bytes(b"not hdf5")
    job = write(tmp_path, Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
                              output=Output(figures="none")))
    report = batch.run(job)
    assert [f["status"] for f in report["files"]] == ["done", "failed", "done"]
    assert report["status"] == "partial"
    record = json.loads((tmp_path / "job_output" / "cell1_locs" / "results.json").read_text())
    assert record["status"] == "failed" and "Traceback" in record["traceback"]


@register("Test/Batch/Slow")
class Slow(Plugin):
    changes_locs = False
    def preflight(self, ctx, settings):
        return "this takes an afternoon"

    def run(self, ctx, settings):
        return Result(text="ran")


def test_a_preflight_question_skips_the_file_unless_the_job_says_otherwise(tmp_path, folder):
    spec = ChainSpec(steps=[Step(plugin="Test/Batch/Slow")])
    job = write(tmp_path, Job(chain=spec, inputs=[Input(file=str(folder / "cell0" / "locs.h5"))],
                              output=Output(figures="none")))
    report = batch.run(job)
    assert report["files"][0]["status"] == "skipped"
    assert "afternoon" in report["files"][0]["message"]
    job.preflight = "proceed"
    assert batch.run(job)["files"][0]["status"] == "done"
    job.preflight = "abort"
    assert batch.run(job, force=True)["status"] == "aborted"


# A stand-in for a fit: a plugin that makes its table from a source file and
# writes its own file, as `Localize/*` do -- without fitting anything.

@dataclass
class _Source:
    path: str = param("", kind="open_file")


@dataclass
class _Out:
    save: bool = True
    path: str = ""


@dataclass
class FakeFitSettings:
    source: _Source = field(default_factory=_Source)
    output: _Out = field(default_factory=_Out)


@register("Localize/Test Fake")
class FakeFit(Plugin):
    changes_locs = True
    Settings = FakeFitSettings

    def run(self, ctx, settings):
        from pathlib import Path
        from smappy.plugins.fit import default_output_path
        n = len(Path(settings.source.path).read_text())      # "images" of any size
        out = Path(settings.output.path or default_output_path(settings.source.path))
        locs = blinks(n_emitters=n)
        save_localizations(out, locs)
        return Result(locs=locs, text=f"{len(locs)} fitted", written=str(out))


def test_images_in_means_the_first_step_is_given_each_file_and_its_fit_is_the_one_file(tmp_path):
    """The chain's table is written into the fit's own file, as the fitter run by hand leaves
    one: no processed copy beside it, and nothing to delete while it is saved."""
    images = tmp_path / "images"
    images.mkdir()
    for n in (3, 5):
        (images / f"acq{n}.tif").write_text("x" * n)
    spec = ChainSpec(steps=[Step(plugin="Localize/Test Fake", label="fit"),
                            Step(plugin="Analysis/Process/Math Parser", label="flag",
                                 values={"field": "one", "expression": "photons > 0"})])
    job = write(tmp_path, Job(chain=spec, inputs=[Input(folder=str(images))],
                              output=Output(figures="none", fitted="output",
                                            delete_fitted=True)))
    assert batch.validate(job) == []
    report = batch.run(job)
    assert [f["status"] for f in report["files"]] == ["done", "done"]
    out = tmp_path / "job_output"
    processed = load_localizations(out / "acq3" / "acq3_locs.hdf5")
    assert len(processed) == 12 and "one" in processed
    assert not (out / "acq3" / "acq3_proc.h5").exists()
    record = json.loads((out / "acq5" / "results.json").read_text())
    assert record["output"]["locs"] == record["output"]["fitted"]
    assert not record["output"].get("fitted_deleted") and record["n_localizations"] == 20


def test_a_fit_that_only_measures_keeps_no_table_when_asked(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    (images / "acq3.tif").write_text("xxx")
    spec = ChainSpec(steps=[Step(plugin="Localize/Test Fake", label="fit")])
    job = write(tmp_path, Job(chain=spec, inputs=[Input(folder=str(images))],
                              output=Output(figures="none", fitted="output", locs=False,
                                            delete_fitted=True)))
    report = batch.run(job)
    assert [f["status"] for f in report["files"]] == ["done"]
    folder = tmp_path / "job_output" / "acq3"
    assert not list(folder.glob("*.h5")) and not list(folder.glob("*.hdf5"))
    record = json.loads((folder / "results.json").read_text())
    assert record["output"]["fitted_deleted"]


def test_the_command_line_validates_runs_and_describes(tmp_path, folder, capsys):
    from smappy.cli.batch import main
    job = Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
              output=Output(figures="none"))
    path = tmp_path / "job.batch.yaml"
    batch.write_job(job, path)
    assert main(["validate", str(path)]) == 0
    assert main(["run", str(path), "--limit", "1"]) == 0
    out = capsys.readouterr().out
    assert "SMAPPY_JOBS\t1" in out and "SMAPPY_DONE\t1/1" in out
    assert main(["describe", "Analysis/Process/Layers"]) == 0
    assert "remove: bool" in capsys.readouterr().out
    chain.write(chain_spec(), tmp_path / "c.chain.yaml")
    assert main(["describe", str(tmp_path / "c.chain.yaml")]) == 0
    assert "stats.bins = 20" in capsys.readouterr().out
    job.chain.steps[0].values["nonsense"] = 1
    batch.write_job(job, path)
    assert main(["validate", str(path)]) == 2
    assert main(["run", str(path)]) == 2


def test_a_real_fit_then_an_analysis_over_two_stacks(tmp_path):
    import tifffile
    from smappy.plugins.fit import GaussianFit, GaussianFitSettings, CameraSettings, \
        DetectionSettings
    from smappy.plugins import settings_values
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:48, 0:48]
    for name in ("a", "b"):
        frames = []
        for _ in range(12):
            clean = np.zeros((48, 48))
            for _ in range(3):
                cx, cy = rng.uniform(8, 40, 2)
                clean += 3000.0 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 2.0)
            frames.append((rng.poisson(clean) + 100).astype(np.uint16))
        (tmp_path / "raw").mkdir(exist_ok=True)
        tifffile.imwrite(tmp_path / "raw" / f"{name}.tif", np.stack(frames))
    fit = GaussianFitSettings(
        camera=CameraSettings(conversion=1.0, offset=100.0, pixelsize_um=0.1),
        detection=DetectionSettings(cutoff_mode="absolute", cutoff=40.0))
    values = {k: v for k, v in settings_values(fit).items()
              if k.startswith(("camera.", "detection."))}
    spec = ChainSpec(steps=[
        Step(plugin="Localize/Gaussian 2D", label="fit", values=values),
        Step(plugin="Analysis/Measure/Localization Statistics", label="stats",
             values={"source": "all"})])
    job = write(tmp_path, Job(chain=spec, inputs=[Input(folder=str(tmp_path / "raw"))],
                              output=Output(fitted="beside_image")))
    assert batch.validate(job) == []
    report = batch.run(job)
    assert [f["status"] for f in report["files"]] == ["done", "done"], report["files"]
    # one file, the fit's own, with the chain's steps in it
    assert not (tmp_path / "job_output" / "a" / "a_proc.h5").exists()
    processed = load_localizations(tmp_path / "raw" / "a_locs.hdf5")
    assert 30 <= len(processed) <= 36
    assert [e["what"] for e in processed.metadata["history"]][-1] == \
        "Analysis/Chains/Unsaved chain"


def test_the_documented_examples_are_valid():
    from pathlib import Path
    examples = Path(__file__).resolve().parents[1] / "docs" / "examples"
    for path in sorted(examples.glob("*.chain.yaml")):
        _, problems = batch.validate_chain(chain.read(path))
        assert problems == [], (path.name, [str(p) for p in problems])
    job = batch.read_job(examples / "cells.batch.yaml")
    # everything but the example's own data folder, which is not on this machine
    assert [p for p in batch.validate(job) if "inputs" not in p.where] == []


def test_a_watch_runs_the_files_there_are_and_each_new_one_once_complete(tmp_path, folder):
    """The folder is watched; a file written during the watch is run once it
    is complete, and a smappy file whose writer has not closed it waits,
    however quiet it is.  Stopping writes the report."""
    import threading
    import time
    from smappy.io.hdf5 import LocalizationWriter
    job = write(tmp_path, Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
                              output=Output(figures="none", trends=["n_localizations"])))
    events, stop = [], threading.Event()
    done = lambda: [e[2] for e in events if e[0] == "DONE"]
    watcher = threading.Thread(target=lambda: events.append(
        ("RETURN", batch.watch(job, settle=0.3, poll=0.1, stop=stop,
                               emit=lambda *f: events.append(f)))))
    watcher.start()
    deadline = time.time() + 60
    while len(done()) < 3 and time.time() < deadline:
        time.sleep(0.05)
    assert len(done()) == 3

    (folder / "cell9").mkdir()
    writer = LocalizationWriter(folder / "cell9" / "locs.h5")
    writer.append(blinks(seed=9))                 # written, and still open
    time.sleep(1.0)
    assert len(done()) == 3                       # quiet, but its writer is not done
    writer.close()
    while len(done()) < 4 and time.time() < deadline:
        time.sleep(0.05)
    assert str(done()[-1]).endswith("cell9_locs")
    time.sleep(0.5)
    assert len(done()) == 4                       # each once
    stop.set()
    watcher.join(30)
    report = events[-1][1]
    assert report["status"] == "stopped"
    assert sorted(f["name"] for f in report["files"]) == \
        ["cell0_locs", "cell1_locs", "cell2_locs", "cell9_locs"]
    out = tmp_path / "job_output"
    with (out / "summary.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 4
    assert json.loads((out / "batch_report.json").read_text())["status"] == "stopped"

    # a second watch on the same folder skips what is done
    again = batch.watch(job, settle=0.3, poll=0.1, idle=0.5)
    assert {f["status"] for f in again["files"]} == {"unchanged"}


def test_a_watch_fits_a_movie_that_began_with_one_frame_and_passes_a_snapshot_over(
        tmp_path, monkeypatch):
    """A movie just begun has as few frames as a snapshot: it is counted once
    it has ended, not on the first look."""
    import threading
    import time
    import tifffile
    from smappy import datasets
    from smappy.batch import Item
    data = tmp_path / "data"

    def acquire(name, frames, ended):
        (data / name).mkdir(parents=True, exist_ok=True)
        path = data / name / f"{name}_MMStack_Pos0.ome.tif"
        tifffile.imwrite(path, np.zeros((frames, 4, 4), np.uint16), photometric="minisblack")
        if ended:
            (data / name / datasets.MM_END).write_text("{}")
        return path
    ran = []

    def process(cls, job, item: Item, where, force, emit):
        ran.append(item.path.name)
        return {"input": str(item.path), "name": item.name, "status": "done"}, None
    monkeypatch.setattr(batch, "_process", process)
    monkeypatch.setattr(batch, "publish", lambda job, report: None)
    acquire("Pos0_BFP_1", 1, True)
    acquire("Pos0_Loc_2_1", 1, False)
    job = Job(chain=ChainSpec(steps=[Step(plugin="Localize/Gaussian 2D", label="fit")]),
              inputs=[Input(folder=str(data))], output=Output(folder=str(tmp_path / "out")))
    events, stop = [], threading.Event()
    watcher = threading.Thread(target=lambda: batch.watch(
        job, settle=0.3, poll=0.05, stop=stop, emit=lambda *f: events.append(f)))
    watcher.start()
    skipped = lambda: [e for e in events if e[0] == "SKIP"]
    deadline = time.time() + 30
    while not skipped() and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.5)
    assert ran == []                               # quiet, but not ended
    acquire("Pos0_Loc_2_1", 3, True)
    while not ran and time.time() < deadline:
        time.sleep(0.02)
    time.sleep(0.3)
    stop.set()
    watcher.join(30)
    assert ran == ["Pos0_Loc_2_1_MMStack_Pos0.ome.tif"]
    assert len(skipped()) == 1 and "fewer than 2 frames" in skipped()[0][3]


def test_a_file_is_complete_when_it_has_stopped_changing(tmp_path):
    path = tmp_path / "a.tif"
    path.write_bytes(b"x" * 10)
    seen = {}
    old = path.stat().st_mtime
    assert not batch.is_complete(path, seen, settle=5, now=old + 1)
    assert batch.is_complete(path, seen, settle=5, now=old + 6)
    path.write_bytes(b"x" * 20)                   # grew: wait again
    new = path.stat().st_mtime
    assert not batch.is_complete(path, seen, settle=5, now=new + 1)


def test_the_summary_page_lists_every_file_with_its_figures_and_numbers(tmp_path, folder):
    job = write(tmp_path, Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
                              # a pattern, but not stats.*: that is 76 panels, 10 s of drawing
                              output=Output(trends=["stats.distributions.photons.*", "n_localizations"])))
    batch.run(job)
    out = tmp_path / "job_output"
    page = (out / "index.html").read_text()
    for name in ("cell0_locs", "cell1_locs", "cell2_locs"):
        assert f'href="{name}/results.json"' in page
        thumbs = list((out / name / "thumbnails").glob("*.png"))
        assert thumbs and all(f"{name}/thumbnails/{t.name}" in page for t in thumbs)
    assert page.count('class="status done"') == 3
    assert "stats.n" in page and (out / "trends.png").exists()
    assert 'http-equiv="refresh"' not in page     # finished: no reloading
    from smappy.batch_page import trend_columns
    rows = batch.summary_rows(job, json.loads((out / "batch_report.json").read_text()))
    assert trend_columns(rows, ["n_localizations"]) == ["n_localizations"]
    automatic = trend_columns(rows, [])
    assert 0 < len(automatic) <= 12 and "status" not in automatic
    assert "n_localizations" in automatic        # differs between the cells


@pytest.mark.slow
def test_the_watch_command_ends_cleanly_on_a_stop_line(tmp_path, folder):
    """What the batch window does: start `smappy-batch watch`, then write
    `stop` to its stdin; it finishes, writes its report and exits with 0."""
    import os
    import subprocess
    import sys
    import time
    job = Job(chain=chain_spec(), inputs=[Input(folder=str(folder))],
              output=Output(figures="none"))
    path = tmp_path / "job.batch.yaml"
    batch.write_job(job, path)
    environment = dict(os.environ, PYTHONUTF8="1")
    process = subprocess.Popen([sys.executable, "-m", "smappy.cli.batch", "watch", str(path),
                                "--settle", "0.2", "--poll", "0.2"],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                               env=environment)
    lines = []
    deadline = time.time() + 120
    while sum(line.startswith("SMAPPY_DONE") for line in lines) < 3 and time.time() < deadline:
        lines.append(process.stdout.readline())
    process.stdin.write("stop\n")
    process.stdin.flush()
    rest, _ = process.communicate(timeout=60)
    assert process.returncode == 0
    assert lines[0].startswith("SMAPPY_WATCHING")
    assert "SMAPPY_REPORT" in rest
    report = json.loads((tmp_path / "job_output" / "batch_report.json").read_text())
    assert report["status"] == "stopped" and len(report["files"]) == 3
    assert (tmp_path / "job_output" / "index.html").exists()
