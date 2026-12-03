"""How much of the computer SMAPpy may use: all of it, or a share that leaves
an acquisition room.

A microscope computer fits while it acquires -- a live fit of the movie being
written, or an older data set fitted in the meantime -- and SMAPpy left to
itself takes every core and as much memory as a block of frames asks for, so
Micro-Manager drops frames.  An analysis computer wants the opposite.  So
there are two *profiles*, ``full`` and ``shared``, and one switch between
them (*limit resources*, in the control window's status bar, a fitter's
*source* and Preferences), kept per machine in the configuration file: the profiles under
Preferences > General, the switch where it is flipped when the microscope
starts.

A profile says three things, and each is enforced where it can be:

* **cores** -- a cap on the threads.  "0 threads" means `threads()` in every
  C++ extension (`set_default_threads`, which `parallel.hpp`'s
  `resolve_threads` reads at each call, so a running fit follows from its next
  block), in BLAS through threadpoolctl, in torch, and in the Python thread
  pools that size themselves (`dynamic_layer`, the Voronoi renderer).
* **priority** -- low priority hands the processor to everything else first
  and still uses what is left, which is what an acquisition needs and costs
  nothing on an idle machine.  Below normal on Windows; on macOS the
  background state (``PRIO_DARWIN_BG``), which also throttles disk access and
  is the one setting that can be switched back without root; ``nice`` on
  Linux, where an unprivileged process cannot raise it again, so switching
  back takes a restart there (`set_priority` says so).
* **memory** -- no operating system offers a soft cap (a hard one kills the
  process at the limit, worse than slowing the acquisition), so the limit is
  SMAPpy's own budget: `limit_memory` clips what `undo.memory` reports, which
  sizes the undo history and the column check when a file is loaded, and
  `frames_per_block` shrinks a fit's blocks of frames -- the memory a fit
  takes, 200 frames of a full sCMOS chip being several GB -- which changes
  speed, never the result.  The localization table itself is as large as it
  is.

Nothing here runs on import: a script gets every core unless it calls
`apply()`, which the GUI's `make_app` and `smappy-batch` do (the batch again
before each file, `follow`).
"""
from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import asdict, dataclass, fields
from typing import Optional, Tuple

FULL = "full"
SHARED = "shared"
PROFILES = (FULL, SHARED)
_KEY = "resources"                # in the configuration file: {"shared": bool, "full_profile": {...}, "shared_profile": {...}}

# the C++ extensions that split work over threads (`csrc/parallel.hpp`)
EXTENSIONS = ("_fit3d", "_drift", "_group", "_neighbours", "_render")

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
    """What SMAPpy may use under one profile."""
    free_cores: int = 0               # cores left to everything else; 0: use all
    low_priority: bool = False
    memory_share: float = 1.0         # of the physical memory; 1: no limit of SMAPpy's own

    @classmethod
    def from_dict(cls, raw) -> "Profile":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in dict(raw or {}).items() if k in known})


DEFAULTS = {FULL: Profile(),
            # two cores for Micro-Manager and the camera's driver, the other half
            # of the memory for its sequence buffer
            SHARED: Profile(free_cores=2, low_priority=True, memory_share=0.5)}

_applied: Optional[Profile] = None   # what `apply` last set; None: nothing yet (every core)
_lowered_for_good = False            # Linux: nice cannot be undone without privilege


# ------------------------------------------------------------- the settings

def _stored() -> dict:
    from . import config
    return dict(config.get(_KEY, {}) or {})


def _store(data: dict) -> None:
    from . import config
    config.set(_KEY, data)


def shared() -> bool:
    """Whether the computer is shared with an acquisition (the switch)."""
    return bool(_stored().get("shared", False))


def profile(name: Optional[str] = None) -> Profile:
    """The profile ``name``, or the active one."""
    name = name or (SHARED if shared() else FULL)
    raw = _stored().get(f"{name}_profile")
    return Profile.from_dict(raw) if raw is not None else Profile(**asdict(DEFAULTS[name]))


def set_profile(name: str, value: Profile) -> None:
    data = _stored()
    data[f"{name}_profile"] = asdict(value)
    _store(data)
    if _applied is not None:
        apply()


def set_shared(on: bool) -> Profile:
    """Flip the switch, kept for the next start, and apply it at once."""
    data = _stored()
    data["shared"] = bool(on)
    _store(data)
    return apply()


def active() -> Profile:
    """What applies now: the last profile `apply`ed, or every core when nothing was."""
    return _applied if _applied is not None else DEFAULTS[FULL]


# ----------------------------------------------------------------- threads

def cores() -> int:
    """Logical cores: what "one per core" counts, as the C++ does."""
    return max(os.cpu_count() or 1, 1)


def threads(p: Optional[Profile] = None) -> int:
    """How many threads a parallel step may start: the cores less those left free, at least one."""
    p = p or active()
    return max(cores() - max(int(p.free_cores), 0), 1)


def _set_extensions(n: int) -> None:
    import importlib
    for name in EXTENSIONS:
        try:
            module = importlib.import_module(f"smappy.{name}")
        except ImportError:
            continue                  # an extension not built: nothing of it runs either
        setter = getattr(module, "set_default_threads", None)
        if setter is not None:        # built before this existed: one per core, as it was
            setter(int(n))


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
    """torch to the profile's threads, if it is loaded.  Called by `apply` and by
    whoever loads a network (`training.predictors.load`), since torch is only
    imported when one is used."""
    global _torch_own
    torch = sys.modules.get("torch")
    if torch is None:
        return
    try:
        if _torch_own is None:
            _torch_own = torch.get_num_threads()
        n = threads()
        # every core: torch's own choice, not one per logical core -- a different
        # count changes the order of its sums, and a network's output with it
        torch.set_num_threads(_torch_own if n >= cores() else min(n, _torch_own))
    except Exception:              # noqa: BLE001 -- a thread count is no reason to fail a fit
        pass


_torch_own = None                  # torch's threads before `limit_torch` first touched them


# ---------------------------------------------------------------- priority

_BELOW_NORMAL = 0x4000             # Windows' BELOW_NORMAL_PRIORITY_CLASS
_NORMAL = 0x20
_PRIO_DARWIN_PROCESS = 4
_PRIO_DARWIN_BG = 0x1000


def _this_process():
    """Windows' handle of this process, typed: a bare int would be passed as a
    32-bit C int where a 64-bit HANDLE is expected."""
    current = ctypes.windll.kernel32.GetCurrentProcess
    current.restype = ctypes.c_void_p
    return ctypes.c_void_p(current())


def set_priority(low: bool) -> Optional[str]:
    """This process's scheduling priority: low or normal.  A sentence when it
    could not be done as asked, else None."""
    global _lowered_for_good
    try:
        if sys.platform.startswith("win"):
            kernel = ctypes.windll.kernel32
            if not kernel.SetPriorityClass(_this_process(),
                                           ctypes.c_ulong(_BELOW_NORMAL if low else _NORMAL)):
                return "the priority could not be changed"
            return None
        if sys.platform == "darwin":
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.setpriority(_PRIO_DARWIN_PROCESS, 0, _PRIO_DARWIN_BG if low else 0) != 0:
                return "the priority could not be changed"
            return None
        if low:
            if os.getpriority(os.PRIO_PROCESS, 0) < 10:
                os.setpriority(os.PRIO_PROCESS, 0, 10)
                _lowered_for_good = True
            return None
        if _lowered_for_good:
            try:
                os.setpriority(os.PRIO_PROCESS, 0, 0)
                _lowered_for_good = False
            except OSError:
                return "normal priority comes back when SMAPpy is started again"
        return None
    except Exception as error:      # noqa: BLE001
        return f"the priority could not be changed ({error})"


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
    """Make the profile (the active one by default) what this process does:
    threads everywhere, priority.  Memory needs no step: it is read where it is spent."""
    global _applied
    p = p or profile()
    n = threads(p)
    every = n >= cores()
    _set_extensions(0 if every else n)
    _set_blas(None if every else n)
    _applied = p
    limit_torch()
    problem = set_priority(p.low_priority)
    if problem:
        print(f"smappy.resources: {problem}", file=sys.stderr)
    return p


def follow() -> None:
    """Apply the switch again if it was flipped in another SMAPpy since this one
    applied it: a batch, a program of its own, calls this between files, so the
    control window's tick reaches it.  Nothing in a process that never applied."""
    if _applied is None:
        return
    from . import config
    config.load(reload=True)
    if profile() != _applied:
        apply()


def summary(p: Optional[Profile] = None) -> str:
    """One line for a tooltip or a log: what the profile allows on this machine."""
    p = p or active()
    parts = [f"{threads(p)} of {cores()} cores"]
    limit = memory_limit(p)
    if limit is not None:
        parts.append(f"at most {limit / 2 ** 30:.1f} GB")
    if p.low_priority:
        parts.append("low priority")
    return ", ".join(parts)
