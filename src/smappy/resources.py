"""How much of the computer SMAPpy's long work may use: four tiers, from all
of it to a share that leaves an acquisition room.

A microscope computer fits while it acquires -- a live fit of the movie being
written, or an older data set fitted in the meantime -- and SMAPpy left to
itself takes every core and as much memory as a block of frames asks for, so
Micro-Manager drops frames.  An analysis computer wants the opposite, and a
laptop something between.  So there are four *tiers* (`TIERS`): *all of it*,
*leave a little*, *half* and *beside an acquisition*, each a `Profile` set
under Preferences > General > more, one of them chosen there and kept per
machine in the configuration file.  The switch *limit resources* (the control
window's status bar, a fitter's *source*) moves between *all of it* and the
limited tier last chosen (`limited_tier`).

**Only jobs are limited** (2026-12).  A job is work that runs long and that
someone started: a plugin's Run, a live fit, a batch, the PSF window's and the
training window's work (`job`).  The window, the renderer, a Preview and
everything a click asks for keep every core at normal priority.  Until then
the profile lowered the whole process, and on a Mac the background state put
the window on the efficiency cores alone: scrolling the picture turned 50
times slower on a busy machine, the thing the limit was meant to spare.

A profile says three things, and each is enforced where it can be:

* **cores** -- a cap on a job's threads.  "0 threads" means the cap in every
  C++ extension called from a job's thread (`set_job_limits` and
  `set_in_job`, which `parallel.hpp`'s `resolve_threads` reads at each call,
  so a running fit follows a change from its next block), in a job's Python
  thread pools (`threads`, and `carry` for the threads a job starts), and in
  BLAS and torch while any job runs (both are one pool for the process).
* **priority** -- normal, lower or lowest, for a job's threads alone.  Lower
  hands the processor to everything else first and still uses what is left,
  which is what an acquisition needs and costs little on an idle machine.  On
  macOS the QoS classes *utility* and *background* (background runs on the
  efficiency cores only and throttles disk access); on Windows the thread
  priorities *below normal* and *lowest*; on Linux nice 5 and 10.  A thread a
  job starts does not inherit them on macOS or Windows, so `carry` and the C++
  workers set their own (`lower_this_thread`).
* **memory** -- no operating system offers a soft cap (a hard one kills the
  process at the limit, worse than slowing the acquisition), so the limit is
  SMAPpy's own budget, for the whole process: `limit_memory` clips what
  `undo.memory` reports, which sizes the undo history and the column check
  when a file is loaded, and `frames_per_block` shrinks a fit's blocks of
  frames -- 200 frames of a full sCMOS chip are several GB -- which changes
  speed, never the result.  The localization table itself is as large as it
  is.

Nothing here runs on import: a script gets every core, and its work is a job
only inside ``with resources.job():`` after `apply()`, which the GUI's
`make_app` and `smappy-batch` call (the batch, all of it a job, again before
each file, `follow`).
"""
from __future__ import annotations

import ctypes
import os
import sys
import threading
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from typing import Callable, Optional, Tuple

FULL = "full"
LITTLE = "little"
HALF = "half"
ACQUISITION = "acquisition"
TIERS = (FULL, LITTLE, HALF, ACQUISITION)
LIMITED = TIERS[1:]
TIER_LABELS = {FULL: "all of it", LITTLE: "leave a little", HALF: "half",
               ACQUISITION: "beside an acquisition"}
# the names before tiers (one switch, two profiles), kept for callers and old files
SHARED = ACQUISITION
PROFILES = TIERS
_KEY = "resources"                # in the configuration file: {"tier", "limited", "<tier>_profile"}

NORMAL, LOWER, LOWEST = "normal", "lower", "lowest"
PRIORITIES = (NORMAL, LOWER, LOWEST)
_LEVEL = {NORMAL: 0, LOWER: 1, LOWEST: 2}

# the C++ extensions that split work over threads (`csrc/parallel.hpp`)
EXTENSIONS = ("_fit3d", "_drift", "_group", "_neighbours", "_render", "_cme")

# A fit holds a block of frames as read, as photons and filtered, and the reader
# runs `read_ahead` blocks ahead: about this many float32 copies of a block at
# once (measured from `pipeline.drive`: the raw block, photons, the filtered
# image and the detection's own, and slack for the fit's boxes).
COPIES_PER_BLOCK = 4
# the share of the budget a fit's blocks may take; the rest is the table's,
# the renderer's and the window's
BLOCK_SHARE = 0.5


@dataclass
class Profile:
    """What SMAPpy's jobs may use under one tier."""
    free_cores: int = 0               # cores left to everything else; 0: use all
    priority: str = NORMAL            # a job's threads: normal, lower or lowest
    memory_share: float = 1.0         # of the physical memory; 1: no limit of SMAPpy's own

    @classmethod
    def from_dict(cls, raw) -> "Profile":
        raw = dict(raw or {})
        if "priority" not in raw and "low_priority" in raw:      # before tiers: a tick
            raw["priority"] = LOWEST if raw["low_priority"] else NORMAL
        known = {f.name for f in fields(cls)}
        p = cls(**{k: v for k, v in raw.items() if k in known})
        if p.priority not in PRIORITIES:
            p.priority = NORMAL
        return p

    @property
    def low_priority(self) -> bool:
        return self.priority != NORMAL


def cores() -> int:
    """Logical cores: what "one per core" counts, as the C++ does."""
    return max(os.cpu_count() or 1, 1)


DEFAULTS = {FULL: Profile(),
            # a core for the mail and the browser, some memory for them
            LITTLE: Profile(free_cores=1, memory_share=0.85),
            HALF: Profile(free_cores=cores() // 2, priority=LOWER, memory_share=0.5),
            # two cores for Micro-Manager and the camera's driver, the other half
            # of the memory for its sequence buffer, and the processor theirs first
            ACQUISITION: Profile(free_cores=2, priority=LOWEST, memory_share=0.5)}

_applied: Optional[Profile] = None   # what `apply` last set; None: nothing yet (every core)
_local = threading.local()           # .job: this thread works for a job
_jobs = 0                            # jobs running, for BLAS and torch
_jobs_lock = threading.Lock()


# ------------------------------------------------------------- the settings

def _stored() -> dict:
    from . import config
    return dict(config.get(_KEY, {}) or {})


def _store(data: dict) -> None:
    from . import config
    config.set(_KEY, data)


def tier() -> str:
    """The tier chosen on this computer."""
    data = _stored()
    name = data.get("tier")
    if name in TIERS:
        return name
    return ACQUISITION if data.get("shared") else FULL     # before tiers: the switch


def limited_tier() -> str:
    """The tier *limit resources* turns on: the limited one last chosen."""
    data = _stored()
    name = data.get("limited")
    if name in LIMITED:
        return name
    return tier() if tier() in LIMITED else ACQUISITION


def set_limited_tier(name: str) -> None:
    """The tier the switch turns on, chosen without turning it on."""
    if name not in LIMITED:
        raise ValueError(f"no limited tier {name!r}: one of {', '.join(LIMITED)}")
    data = _stored()
    data["limited"] = name
    _store(data)


def set_tier(name: str) -> Profile:
    """Choose the tier, kept for the next start, and apply it at once."""
    if name not in TIERS:
        raise ValueError(f"no tier {name!r}: one of {', '.join(TIERS)}")
    data = _stored()
    data["tier"] = name
    data.pop("shared", None)
    if name in LIMITED:
        data["limited"] = name
    _store(data)
    return apply()


def shared() -> bool:
    """Whether SMAPpy is limited (the switch): any tier but *all of it*."""
    return tier() != FULL


def set_shared(on: bool) -> Profile:
    """Flip the switch: the limited tier last chosen, or all of it."""
    return set_tier(limited_tier() if on else FULL)


def profile(name: Optional[str] = None) -> Profile:
    """The tier ``name``'s profile, or the chosen tier's."""
    name = name or tier()
    data = _stored()
    raw = data.get(f"{name}_profile")
    if raw is None and name == ACQUISITION:
        raw = data.get("shared_profile")                     # before tiers
    return Profile.from_dict(raw) if raw is not None else Profile(**asdict(DEFAULTS[name]))


def set_profile(name: str, value: Profile) -> None:
    data = _stored()
    data[f"{name}_profile"] = asdict(value)
    _store(data)
    if _applied is not None:
        apply()


def active() -> Profile:
    """What applies to jobs now: the last profile `apply`ed, or every core when nothing was."""
    return _applied if _applied is not None else DEFAULTS[FULL]


# ----------------------------------------------------------------- threads

def in_job() -> bool:
    """Whether this thread works for a job."""
    return bool(getattr(_local, "job", False))


def threads(p: Optional[Profile] = None) -> int:
    """How many threads a parallel step may start: under ``p``, the cores less
    those it leaves free, at least one; without, the active profile's in a job
    and every core outside one."""
    if p is None:
        if not in_job():
            return cores()
        p = active()
    return max(cores() - max(int(p.free_cores), 0), 1)


def _extensions():
    import importlib
    for name in EXTENSIONS:
        try:
            yield importlib.import_module(f"smappy.{name}")
        except ImportError:
            continue                  # an extension not built: nothing of it runs either


def _set_extensions(n: int, level: int) -> None:
    """Every extension: all cores outside a job, ``n`` (0: all) and ``level`` in one."""
    for module in _extensions():
        if hasattr(module, "set_default_threads"):
            module.set_default_threads(0)
        if hasattr(module, "set_job_limits"):       # built before jobs: no limit, as it was
            module.set_job_limits(int(n), int(level))


def _mark_extensions(on: bool) -> None:
    for module in _extensions():
        if hasattr(module, "set_in_job"):
            module.set_in_job(bool(on))


_blas_limiter = None


def _set_blas(n: Optional[int]) -> None:
    """BLAS (numpy, scipy) to ``n`` threads, or as it was with None."""
    global _blas_limiter
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        return
    if _blas_limiter is not None:
        _blas_limiter.restore_original_limits()
        _blas_limiter = None
    if n is not None:
        _blas_limiter = threadpool_limits(limits=int(n))


def limit_torch() -> None:
    """torch to the profile's threads while a job runs, its own otherwise, if it
    is loaded.  Called by `apply`, by a job's start and end and by whoever loads
    a network (`training.predictors.load`), since torch is only imported when
    one is used.  One pool for the process: a job caps it for the window too."""
    global _torch_own
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if _torch_own is None:
            _torch_own = torch.get_num_threads()
        n = threads(active()) if _jobs else cores()
        # every core: torch's own choice, not one per logical core -- a different
        # count changes the order of its sums, and a network's output with it
        torch.set_num_threads(_torch_own if n >= cores() else min(n, _torch_own))
    except Exception:              # noqa: BLE001 -- a thread count is no reason to fail a fit
        pass


_torch_own = None                  # torch's threads before `limit_torch` first touched them


# ---------------------------------------------------------------- priority

_QOS = {1: 0x11, 2: 0x09}          # QOS_CLASS_UTILITY, QOS_CLASS_BACKGROUND
_QOS_DEFAULT = 0x15
_WIN_PRIORITY = {1: -1, 2: -2}     # THREAD_PRIORITY_BELOW_NORMAL, _LOWEST
_NICE = {1: 5, 2: 10}


def _this_process():
    """Windows' handle of this process, typed: a bare int would be passed as a
    32-bit C int where a 64-bit HANDLE is expected."""
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    return ctypes.c_void_p(current())


def _this_thread():
    current = ctypes.windll.kernel32.GetCurrentThread
    current.restype = ctypes.c_void_p
    return ctypes.c_void_p(current())


def lower_thread(priority: str) -> Callable[[], Optional[str]]:
    """Lower the calling thread to ``priority``; returns what puts it back, which
    returns a sentence when that could not be done, else None.  Never raises: a
    priority is no reason to fail a fit."""
    level = _LEVEL.get(priority, 0)
    if level == 0:
        return lambda: None
    try:
        if sys.platform == "darwin":
            libc = ctypes.CDLL(None)
            before = int(libc.qos_class_self())
            libc.pthread_set_qos_class_self_np(_QOS[level], 0)

            def back():
                libc.pthread_set_qos_class_self_np(before or _QOS_DEFAULT, 0)
            return back
        if sys.platform.startswith("win"):
            kernel = ctypes.windll.kernel32
            before = int(kernel.GetThreadPriority(_this_thread()))
            kernel.SetThreadPriority(_this_thread(), _WIN_PRIORITY[level])

            def back():
                kernel.SetThreadPriority(_this_thread(), before)
            return back
        tid = threading.get_native_id()
        before = os.getpriority(os.PRIO_PROCESS, tid)
        if before < _NICE[level]:
            os.setpriority(os.PRIO_PROCESS, tid, _NICE[level])

        def back():
            try:
                os.setpriority(os.PRIO_PROCESS, tid, before)
            except OSError:           # an unprivileged thread cannot be raised again
                return "this thread keeps its lower priority until it ends"
        return back
    except Exception as error:        # noqa: BLE001
        print(f"smappy.resources: the priority could not be changed ({error})", file=sys.stderr)
        return lambda: None


def thread_priority() -> Optional[int]:
    """The calling thread's priority as the system says it: macOS's QoS class,
    Windows' thread priority, Linux's nice; None where it cannot be told."""
    try:
        if sys.platform == "darwin":
            return int(ctypes.CDLL(None).qos_class_self())
        if sys.platform.startswith("win"):
            return int(ctypes.windll.kernel32.GetThreadPriority(_this_thread()))
        return os.getpriority(os.PRIO_PROCESS, threading.get_native_id())
    except Exception:                 # noqa: BLE001
        return None


# ------------------------------------------------------------------ memory

def memory_limit(p: Optional[Profile] = None, total: Optional[int] = None) -> Optional[int]:
    """Bytes SMAPpy may use under the profile, or None without a limit of its own."""
    p = p or active()
    share = float(p.memory_share)
    if share >= 1.0:
        return None
    if total is None:
        from .undo import system_memory
        total = system_memory()[0]
    return max(int(total * max(share, 0.05)), 512 * 2 ** 20)


def resident() -> Optional[int]:
    """Bytes this process holds in memory now, or None where it cannot be told."""
    try:
        if sys.platform.startswith("win"):
            class Counters(ctypes.Structure):
                _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                            ("PeakWorkingSetSize", ctypes.c_size_t),
                            ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t),
                            ("PeakPagefileUsage", ctypes.c_size_t)]
            counters = Counters()
            counters.cb = ctypes.sizeof(Counters)
            if ctypes.windll.psapi.GetProcessMemoryInfo(_this_process(), ctypes.byref(counters),
                                                        ctypes.c_ulong(counters.cb)):
                return int(counters.WorkingSetSize)
            return None
        if sys.platform == "darwin":
            class Info(ctypes.Structure):          # mach_task_basic_info
                _fields_ = [("virtual_size", ctypes.c_uint64),
                            ("resident_size", ctypes.c_uint64),
                            ("resident_size_max", ctypes.c_uint64),
                            ("user_time", ctypes.c_int32 * 2),
                            ("system_time", ctypes.c_int32 * 2),
                            ("policy", ctypes.c_int32),
                            ("suspend_count", ctypes.c_int32)]
            libc = ctypes.CDLL(None)
            task = ctypes.c_uint32.in_dll(libc, "mach_task_self_")
            info = Info()
            count = ctypes.c_uint32(ctypes.sizeof(Info) // 4)
            if libc.task_info(task, 20, ctypes.byref(info), ctypes.byref(count)) == 0:
                return int(info.resident_size)
            return None
        with open("/proc/self/statm", encoding="ascii") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except Exception:                  # noqa: BLE001
        return None


def limit_memory(total: int, available: int,
                 p: Optional[Profile] = None) -> Tuple[int, int]:
    """``(total, available)`` as SMAPpy may count them under the profile: the
    total no more than the limit, and available no more than what the limit
    leaves above what this process already holds."""
    limit = memory_limit(p, total)
    if limit is None:
        return total, available
    held = resident() or 0
    return min(total, limit), max(min(available, limit - held), 0)


def frames_per_block(chunk: int, frame_shape, read_ahead: int = 2,
                     p: Optional[Profile] = None) -> int:
    """A fit's frames per block, fewer where the profile's memory would not hold
    ``chunk`` of them: the blocks in flight (read ahead and being worked on) in
    `BLOCK_SHARE` of the limit.  Never below 1; ``chunk`` unchanged without a limit."""
    limit = memory_limit(p)
    if limit is None or not frame_shape:
        return int(chunk)
    frame = 4 * int(__import__("numpy").prod(frame_shape))
    fits = int(BLOCK_SHARE * limit // max(frame * (read_ahead + COPIES_PER_BLOCK), 1))
    return max(min(int(chunk), fits), 1)


# ------------------------------------------------------------------- apply

def apply(p: Optional[Profile] = None) -> Profile:
    """Make the profile (the chosen tier's by default) what this process's jobs
    do: their threads' cap and priority in every extension, and BLAS and torch
    if a job runs.  Memory needs no step: it is read where it is spent."""
    global _applied
    p = p or profile()
    n = threads(p)
    _set_extensions(0 if n >= cores() else n, _LEVEL.get(p.priority, 0))
    _applied = p
    _limit_pools()
    return p


def _limit_pools() -> None:
    """BLAS and torch, one pool each for the process: the job's cap while any runs."""
    n = threads(active())
    _set_blas(n if _jobs and n < cores() else None)
    limit_torch()


def _enter_thread() -> Callable[[], None]:
    """This thread works for a job from now: its cap and priority.  Returns what ends it."""
    if in_job():
        return lambda: None
    _local.job = True
    _mark_extensions(True)
    back = lower_thread(active().priority)

    def leave():
        back()
        _mark_extensions(False)
        _local.job = False
    return leave


@contextmanager
def job():
    """Run the block as a job: limited by the active profile, the cap and the
    priority on this thread and the threads it starts (the C++ ones themselves,
    a pool's through `carry`).  Nested, the outer one counts."""
    global _jobs
    if in_job():
        yield
        return
    leave = _enter_thread()
    with _jobs_lock:
        _jobs += 1
        _limit_pools()
    try:
        yield
    finally:
        with _jobs_lock:
            _jobs -= 1
            _limit_pools()
        leave()


def carry() -> Optional[Callable[[], None]]:
    """For a thread pool started here (``ThreadPoolExecutor(initializer=carry())``):
    its threads work for this thread's job, if it has one; None if not.  A pool's
    threads end with it, so they are never put back."""
    return _enter_thread if in_job() else None


def carried(target: Callable) -> Callable:
    """``target`` run as part of this thread's job in a thread of its own, if this
    thread has one; else ``target`` itself."""
    if not in_job():
        return target

    def run(*args, **kwargs):
        leave = _enter_thread()
        try:
            return target(*args, **kwargs)
        finally:
            leave()
    return run


def follow() -> None:
    """Apply the switch again if it was flipped in another SMAPpy since this one
    applied it: a batch, a program of its own, calls this between files, so the
    control window's tick reaches it.  Nothing in a process that never applied."""
    if _applied is None:
        return
    from . import config
    config.load(reload=True)
    if profile() != _applied:
        apply()                       # the C++ workers follow; a job's own thread keeps its start


def summary(p: Optional[Profile] = None) -> str:
    """One line for a tooltip or a log: what the profile allows a job on this machine."""
    p = p or active()
    parts = [f"{threads(p)} of {cores()} cores"]
    limit = memory_limit(p)
    if limit is not None:
        parts.append(f"at most {limit / 2 ** 30:.1f} GB")
    if p.priority != NORMAL:
        parts.append(f"{p.priority} priority")
    return ", ".join(parts)
