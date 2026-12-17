"""The learning of a PSF calibration, here or on a training host: the *run on* of the PSF calibration.

A pupil learnt from a thousand molecules takes an hour on a laptop and about a minute on a workstation's GPU.  The
workstations are those *Train DECODE* uses (Preferences > Training hosts, `training.jobs.Host`); the design is
``docs/uipsf/remote-calibration-plan.md``.

**Only the learning moves.**  Reading the files, finding the beads, the microscope database, the model it starts
from, the spline and the saved file are this computer's whatever *run on* says; each method comes down to one or
a few calls into uipsf with everything resolved, and those calls (`CALLS`) are what a `Learner` makes, here or
there.  So a calibration learnt on a host is made by the same code from the same numbers, and the movie never
leaves this computer.

**The worker** is ``<host command> learn-psf`` (`serve`) over one ``ssh`` held open for the run, with the messages
of `decode_remote`: it says first what it is (``INFO``: its version, the checksum of its code, its device), then
gets ``CALL`` (a name of `CALLS` and its arguments, `wire`) and answers with ``PROG`` per progress entry and
``DONE`` or ``ERRR``; ``STOP`` is *Stop*.  The pipe's end stops it: a laptop that closes leaves nothing running
there.  A run held open rather than a job left there (*Train DECODE*'s way): it takes minutes, and a lost
one is one more press of *Calibrate*.

**The version is the code's** (`code_checksum`), not the number alone: objects are sent as their fields, and two
development copies of one version can differ in those and in what they compute.  A host with other code is
refused before anything is sent, unless its *another SMAPpy version* tick is on; then the run says so.
"""
from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Optional

from ..decode_remote import read_message, write_message

#: the learning calls a host makes, by name, and the module each is in; nothing else can be asked of it
CALLS = {"calibrate_beads": "uipsf.workflows", "half_splits": "uipsf.diagnostics",
         "focus_from_data": "uipsf.workflows.insitu_rounds", "calibrate_insitu": "uipsf.workflows.insitu_rounds",
         "learn_molecule_stack": "uipsf.workflows.molecule_stack", "learn_fourpi": "uipsf.workflows.fourpi",
         "learn_insitu": "uipsf.workflows.fourpi_insitu", "localise": "uipsf.workflows.fourpi_insitu"}
HERE = "here"
#: ssh notices a connection that is gone within this many seconds times `ALIVE_COUNT`
ALIVE_S, ALIVE_COUNT = 15, 3
#: a worker whose computer went away has this long to end its iteration, then it is ended
GRACE_S = 60


class RemoteLearnError(RuntimeError):
    """A learning on a host that failed, or the connection to it."""


@functools.lru_cache(maxsize=1)
def code_checksum() -> str:
    """A checksum of the code a learning runs and sends: uipsf's, and the modules of smappy whose classes
    travel with it (`wire.MODULES`).  Line ends as Unix's, so a Windows checkout agrees."""
    import uipsf
    root = Path(uipsf.__file__).parent
    here = Path(__file__).parent
    files = sorted(root.rglob("*.py"), key=lambda p: p.relative_to(root).as_posix())
    files += [here / name for name in ("pupil.py", "insitu.py", "wire.py")]
    total = hashlib.sha256()
    for path in files:
        total.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return total.hexdigest()[:12]


def where_choices() -> list:
    """*run on*'s choices: this computer, and the training hosts of Preferences."""
    from ..training import jobs
    return [(HERE, "this computer")] + [(h.name, h.name) for h in jobs.hosts()]


class Learner:
    """Makes the learning calls (`CALLS`) of one run, here or on the host ``run_on`` names: ``learn(name,
    *args, **kwargs)`` as the function itself, ``progress`` and ``cancel`` among its keywords.  The connection
    is opened at the first call and closed at the end of the ``with``.

    ``record`` is what a calibration keeps of where it was learnt, None for this computer: the host, its
    device and version, ``warning`` where its code is another, ``spilled`` the bytes its graphics card used of
    the system's memory (`uipsf.memory.cuda_spill`)."""

    def __init__(self, run_on: str = HERE, popen=None):
        self.host, self.process, self.record = None, None, None
        self._popen = popen
        if run_on and run_on != HERE:
            from ..training import jobs
            self.host = jobs.host(run_on)
            if self.host is None:
                raise ValueError(f"no training host {run_on!r}: add it in Preferences > Training hosts, or run "
                                 f"on this computer")

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __call__(self, name: str, *args, **kwargs):
        if self.host is None:
            # looked up at the call, so that a test's stand-in is found
            return getattr(importlib.import_module(CALLS[name]), name)(*args, **kwargs)
        if name not in CALLS:
            raise ValueError(f"{name} is not a learning")
        progress, cancel = kwargs.pop("progress", None), kwargs.pop("cancel", None)
        tell = progress or (lambda entry: None)
        if self.process is None:
            tell({"message": f"connecting to {self.host.name}"})
            self._open()
        from uipsf.device import default_device

        from . import wire
        # a computer without a GPU has the model on its CPU; the host is there for its GPU
        message = wire.pack({"name": name, "args": args, "kwargs": kwargs}, to_gpu=default_device().type == "cpu")
        tell({"message": f"sending {_size(len(message))} to {self.host.name}"})
        return self._call(message, tell, cancel)

    # ------------------------------------------------------------- the connection
    def _open(self) -> None:
        from ..training.remote import SSH_OPTIONS
        command = ["ssh", *SSH_OPTIONS, "-o", f"ServerAliveInterval={ALIVE_S}", "-o",
                   f"ServerAliveCountMax={ALIVE_COUNT}", self.host.ssh, f"{self.host.command} learn-psf"]
        popen = self._popen or subprocess.Popen               # looked up at the call: a test replaces it
        try:
            self.process = popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except FileNotFoundError as e:
            raise RemoteLearnError("no ssh on this computer") from e
        self._said: list = []
        self._lock = threading.Lock()                  # STOP is written from another thread
        self._reader = threading.Thread(target=self._collect, args=(self.process.stderr,), daemon=True)
        self._reader.start()
        try:
            tag, payload = read_message(self.process.stdout)
        except (EOFError, OSError, ValueError):
            tag, payload = None, b""
        if tag != b"INFO":
            raise RemoteLearnError(self._refused())
        self._check(json.loads(payload))

    def _check(self, info: dict) -> None:
        """The host's code against this computer's, before anything is sent."""
        from .. import __version__
        name = self.host.name
        self.record = {"host": name, "device": str(info.get("device", "")), "smappy": str(info.get("smappy", ""))}
        if info.get("code") == code_checksum():
            return
        theirs = info.get("smappy")
        what = (f"{name} has SMAPpy {theirs}, this computer {__version__}" if theirs != __version__ else
                f"{name} has another copy of SMAPpy {theirs} than this computer: its learning code differs")
        if not self.host.allow_other_version:
            raise RemoteLearnError(f"{what}; nothing was sent.  Update the older one, or tick another "
                                   f"SMAPpy version for {name} in Preferences > Training hosts")
        self.record["warning"] = f"{what}; the model is the one {name}'s version learns"

    def _collect(self, stream) -> None:
        for line in iter(stream.readline, b""):
            self._said = (self._said + [line.decode("utf-8", "replace").rstrip()])[-20:]

    def _last_words(self) -> str:
        self._reader.join(timeout=2)
        return next((line.strip() for line in reversed(self._said) if line.strip()), "")

    def _refused(self) -> str:
        """Why no worker answered: a SMAPpy there from before this command, else what ssh or the shell said."""
        said = self._last_words()
        if any("invalid choice" in line and "learn-psf" in line for line in self._said):
            return f"{self.host.name}'s SMAPpy cannot learn a PSF yet: update SMAPpy there"
        return f"{self.host.name}: " + (said or "it did not answer")

    def _lost(self) -> str:
        """Why the answers stopped: the connection (ssh ends with 255), or the worker."""
        try:
            code = self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            code = None
        said = self._last_words()
        again = "Nothing was saved: calibrate again, or run on this computer"
        if code in (None, 255):
            return f"lost the connection to {self.host.name}" + (f" ({said})" if said else "") + f".  {again}"
        return f"the learning on {self.host.name} ended early" + (f": {said}" if said else "") + f".  {again}"

    def _send(self, tag: bytes, payload: bytes = b"") -> None:
        with self._lock:
            write_message(self.process.stdin, tag, payload)

    def _call(self, message: bytes, tell, cancel):
        from . import wire
        over = threading.Event()

        def watch():
            while not over.wait(0.2):
                if cancel.is_set():
                    try:
                        self._send(b"STOP")
                    except (OSError, ValueError):
                        pass                           # gone: the reader says so
                    return
        try:
            try:
                self._send(b"CALL", message)
                if cancel is not None:
                    threading.Thread(target=watch, daemon=True).start()
                while True:
                    tag, payload = read_message(self.process.stdout)
                    if tag != b"PROG":
                        break
                    tell(wire.unpack(payload))
            except (BrokenPipeError, EOFError, ConnectionError) as e:
                raise RemoteLearnError(self._lost()) from e
        finally:
            over.set()
        if tag is None:
            raise RemoteLearnError(self._lost())
        if tag == b"ERRR":
            said = json.loads(payload)
            # a refusal of the data (too few beads) reads as it does here
            if said["type"] == "ValueError":
                raise ValueError(said["message"])
            raise RemoteLearnError(f"{self.host.name}: {said['type']}: {said['message']}")
        if tag != b"DONE":
            raise RemoteLearnError(f"{self.host.name} answered {tag!r}")
        answer = wire.unpack(payload)
        if answer.get("spilled"):
            self.record["spilled"] = max(int(answer["spilled"]), self.record.get("spilled", 0))
        return answer["result"]

    def close(self) -> None:
        """The worker told to end, and given no time to: what it could still be doing nobody waits for."""
        process, self.process = self.process, None
        if process is None:
            return
        for stream in (process.stdin, process.stdout):
            try:
                stream.close()                         # the end of its input stops the worker
            except OSError:
                pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def said(record: Optional[dict]) -> str:
    """"learnt on gpuvm, on the graphics card (NVIDIA H100 PCIe)"; "" for this computer."""
    return "" if not record else ", ".join(p for p in (f"learnt on {record['host']}", record.get("device")) if p)


def _size(n: int) -> str:
    return f"{n / 1e6:.0f} MB" if n >= 1e7 else f"{n / 1e6:.1f} MB"


def trimmed(rois, states=None):
    """In situ's ``rois`` (`insitu.InSituROIs`) as a learning reads them: no paths, no camera, and the regions of
    only the molecules it can look at -- those detection did not reject, or those in ``states``."""
    from dataclasses import replace

    import numpy as np

    from .wire import Rows
    keep = np.array([r is None for r in rois.units.reason] if states is None else [s in states for s in rois.state],
                    bool)
    units = replace(rois.units, regions=Rows(rois.units.regions, keep), masks=Rows(rois.units.masks, keep))
    return replace(rois, units=units, sources=[], camera=None, messages=[])


# ------------------------------------------------------------------ the host's side

def serve(stdin=None, stdout=None) -> int:
    """The worker: one run's learning calls, over stdin and stdout, until the input ends (module docstring).
    stdout carries the messages alone: what the libraries print goes to stderr."""
    if stdout is None:
        stdout = os.fdopen(os.dup(sys.stdout.fileno()), "wb")
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    stdin = stdin if stdin is not None else sys.stdin.buffer
    if hasattr(os, "nice"):
        os.nice(5)                                     # someone works at the workstation
    from uipsf.device import describe
    from uipsf.memory import cuda_spill, reset_cuda_spill

    from .. import __version__
    from . import wire
    write_message(stdout, b"INFO", json.dumps({"smappy": __version__, "code": code_checksum(),
                                               "device": describe()}).encode())
    cancel, calls = threading.Event(), queue.SimpleQueue()

    def listen():
        while True:
            try:
                tag, payload = read_message(stdin)
            except (EOFError, OSError, ValueError):
                tag, payload = None, b""
            if tag == b"STOP":
                cancel.set()
            elif tag == b"CALL":
                calls.put(payload)
            else:                                      # the end: the other computer is gone, or done with us
                cancel.set()
                calls.put(None)
                end = threading.Timer(GRACE_S, os._exit, args=(1,))
                end.daemon = True
                end.start()
                return
    threading.Thread(target=listen, daemon=True).start()
    while True:
        payload = calls.get()
        if payload is None:
            return 0
        try:
            request = wire.unpack(payload)
            name = request["name"]
            if name not in CALLS:
                raise RuntimeError(f"{name!r} is not a learning")
            kwargs = dict(request["kwargs"])
            # only where the function takes them: the focus search has neither
            function = getattr(importlib.import_module(CALLS[name]), name)
            takes = inspect.signature(function).parameters
            if "progress" in takes:
                kwargs["progress"] = lambda entry: write_message(stdout, b"PROG", wire.pack(entry))
            if "cancel" in takes:
                kwargs["cancel"] = cancel
            reset_cuda_spill()
            result = function(*request["args"], **kwargs)
            write_message(stdout, b"DONE", wire.pack({"result": result, "spilled": int(cuda_spill() or 0)}))
        except BrokenPipeError:
            return 1
        except Exception as error:                     # said to the other computer, which stops
            traceback.print_exc()
            try:
                write_message(stdout, b"ERRR", json.dumps({"type": type(error).__name__,
                                                           "message": str(error)}).encode())
            except OSError:
                return 1
