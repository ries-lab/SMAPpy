"""A learning's arguments and its result as bytes: what `calibrate.remote` sends to a training host and back.

**Not pickle**, which runs whatever code the bytes name when they are read.  Here an object is its class's
name and its fields, and reading one makes the class without calling it and sets the fields -- so the classes
are the ones this program has, of `uipsf` and the few modules of smappy it learns with (`MODULES`), and
anything else is refused on either side.  Every object a learning takes or returns is of that kind: settings,
a batch, a model (components holding configuration and tensors, `uipsf`'s functional core), a fit's record;
a function or a lambda among them is an error when it is written, not a surprise when it is read.

The layout: an 8-byte length, a JSON text, then the arrays' bytes one after another.  In the JSON a value is
itself, or ``{"#": i}`` the i-th node: a list, tuple, set, dict, array, tensor or object.  Nodes rather than
nesting because one object may be held in several places (a grid by the pupil, the PSF and its transform), and
has to be one object again.

**Where a tensor goes**: one on a GPU to the reader's default device, one on the CPU to its CPU -- the solver
keeps its float64 algebra on the CPU, and Apple's GPU has no float64 at all.  A model built on a computer
without a GPU is on its CPU altogether, and would be learnt on the host's CPU; ``to_gpu`` marks what of the
model, its grid and its parameters a GPU would hold (`GPU_MODULES`), for the request only.

torch is imported when a message is packed or read, never with this module.
"""
from __future__ import annotations

import importlib
import json
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np

#: the modules a class may come from: a package's name with a dot after it, or a module's own
MODULES = ("uipsf.", "smappy.calibrate.pupil", "smappy.calibrate.insitu", "smappy.calibrate.wire")
#: whose tensors a computer with a GPU holds there: the model and its parameters, not a batch (the learning
#: moves it itself) nor a fit's record, which is on the CPU everywhere
GPU_MODULES = ("uipsf.model", "uipsf.optics", "uipsf.params")
LENGTH = struct.Struct("<Q")


class WireError(ValueError):
    """Something that cannot be sent, or a message this SMAPpy cannot read."""


@dataclass
class Rows:
    """An array of which only the rows ``keep`` (a bool per row) are sent; it is read back as a plain array,
    the others zero.  In situ's regions of the molecules the detection rejected, most of a dense movie's, are
    never looked at by the learning."""
    array: Any
    keep: Any


def _allowed(module: str) -> bool:
    return any(module == m or (m.endswith(".") and module.startswith(m)) for m in MODULES)


def _torch():
    import torch
    return torch


class _Writer:
    def __init__(self, to_gpu: bool):
        self.to_gpu = to_gpu
        self.nodes, self.parts, self.size = [], [], 0
        self.known, self.alive = {}, []          # id -> node; the objects themselves, so no id is used twice

    def bytes_of(self, array: np.ndarray) -> int:
        """``array``'s bytes put at the end; where they start."""
        start = self.size
        data = np.ascontiguousarray(array).tobytes()
        self.parts.append(data)
        self.size += len(data)
        return start

    def value(self, o, where: str, model: bool = False):
        if o is None or type(o) in (bool, int, float, str):
            return o
        if id(o) in self.known:
            return {"#": self.known[id(o)]}
        i = len(self.nodes)
        self.nodes.append(None)
        self.known[id(o)] = i
        self.alive.append(o)
        self.nodes[i] = self.node(o, where, model)
        return {"#": i}

    def node(self, o, where: str, model: bool) -> list:
        kind = type(o)
        if kind in (list, tuple, set, frozenset):
            return [kind.__name__, [self.value(v, f"{where}[{k}]", model) for k, v in enumerate(o)]]
        if kind is dict:
            return ["dict", [[self.value(k, f"{where} key", model), self.value(v, f"{where}[{k!r}]", model)]
                             for k, v in o.items()]]
        if kind is Rows:
            keep = np.asarray(o.keep, bool)
            return ["rows", self.value(np.asarray(o.array)[keep], where), self.value(keep, where)]
        if isinstance(o, np.generic):
            a = np.asarray(o)
            self._plain(a, where)
            return ["scalar", a.dtype.str, self.bytes_of(a)]
        if kind is np.ndarray:
            if o.dtype == object:
                return ["objects", list(o.shape), [self.value(v, where, model) for v in o.ravel()]]
            self._plain(o, where)
            return ["array", o.dtype.str, list(o.shape), self.bytes_of(o)]
        torch = _torch()
        if isinstance(o, torch.Tensor):
            gpu = o.device.type != "cpu" or (self.to_gpu and model and o.dtype not in
                                             (torch.float64, torch.complex128))
            a = o.detach().cpu().resolve_conj().resolve_neg().numpy()
            return ["tensor", a.dtype.str, list(a.shape), self.bytes_of(a), bool(gpu)]
        if isinstance(o, torch.device):
            return ["device", o.type != "cpu" or (self.to_gpu and model)]
        if isinstance(o, torch.dtype):
            return ["dtype", str(o).removeprefix("torch.")]
        if not _allowed(kind.__module__) or not hasattr(o, "__dict__") or isinstance(o, type):
            raise WireError(f"{where} is a {kind.__module__}.{kind.__qualname__}, which is not sent to a host")
        held = model or kind.__module__.startswith(GPU_MODULES)
        return ["object", kind.__module__, kind.__qualname__,
                [[k, self.value(v, f"{where}.{k}", held)] for k, v in vars(o).items()]]

    @staticmethod
    def _plain(a: np.ndarray, where: str) -> None:
        if a.dtype.kind not in "biufcSUmM":
            raise WireError(f"{where} is an array of {a.dtype}, which is not sent to a host")


def pack(value, to_gpu: bool = False) -> bytes:
    """``value`` as a message; a `WireError` names what in it cannot be sent."""
    writer = _Writer(to_gpu)
    root = writer.value(value, "it")
    text = json.dumps({"root": root, "nodes": writer.nodes}).encode()
    return b"".join([LENGTH.pack(len(text)), text, *writer.parts])


class _Reader:
    def __init__(self, nodes: list, data: memoryview, device):
        self.nodes, self.data = nodes, data
        self.made: dict = {}
        self._device = device

    @property
    def device(self):
        """The reader's default device, asked for only once a tensor wants it."""
        if self._device is None:
            from uipsf.device import default_device
            self._device = default_device()
        elif isinstance(self._device, str):
            self._device = _torch().device(self._device)
        return self._device

    def value(self, v):
        if not isinstance(v, dict):
            return v
        i = v["#"]
        if i not in self.made:
            self.node(i)
        return self.made[i]

    def array(self, dtype: str, shape, start: int) -> np.ndarray:
        dt = np.dtype(dtype)
        if dt.hasobject:
            raise WireError("an array of objects is not read from a host")
        n = int(np.prod(shape, dtype=np.int64))
        return np.frombuffer(self.data, dt, n, start).reshape(shape).copy()      # writable, the message let go

    def node(self, i: int) -> None:
        kind, *rest = self.nodes[i]
        made = self.made
        # what can hold itself is made before what it holds
        if kind == "list":
            made[i] = out = []
            out.extend(self.value(v) for v in rest[0])
        elif kind in ("tuple", "set", "frozenset"):
            made[i] = {"tuple": tuple, "set": set, "frozenset": frozenset}[kind](self.value(v) for v in rest[0])
        elif kind == "dict":
            made[i] = out = {}
            for k, v in rest[0]:
                out[self.value(k)] = self.value(v)
        elif kind == "rows":
            kept, keep = self.value(rest[0]), self.value(rest[1])
            made[i] = out = np.zeros((len(keep), *kept.shape[1:]), kept.dtype)
            out[keep] = kept
        elif kind == "scalar":
            made[i] = self.array(rest[0], (), rest[1])[()]
        elif kind == "array":
            made[i] = self.array(*rest)
        elif kind == "objects":
            made[i] = out = np.empty(int(np.prod(rest[0], dtype=np.int64)), object)
            for k, v in enumerate(rest[1]):
                out[k] = self.value(v)
            made[i] = out.reshape(rest[0])
        elif kind == "tensor":
            made[i] = self.tensor(*rest)
        elif kind == "device":
            made[i] = self.device if rest[0] else _torch().device("cpu")
        elif kind == "dtype":
            found = getattr(_torch(), rest[0], None)
            if not isinstance(found, _torch().dtype):
                raise WireError(f"no tensor type {rest[0]!r}")
            made[i] = found
        elif kind == "object":
            made[i] = out = object.__new__(_class(rest[0], rest[1]))
            for k, v in rest[2]:
                object.__setattr__(out, k, self.value(v))           # frozen dataclasses too
        else:
            raise WireError(f"no such kind of value: {kind!r}")

    def tensor(self, dtype, shape, start, gpu):
        torch = _torch()
        t = torch.from_numpy(self.array(dtype, shape, start))
        if not gpu:
            return t
        if self.device.type == "mps" and t.dtype in (torch.float64, torch.complex128):
            return t                                     # CUDA has float64, Apple's GPU none
        return t.to(self.device)


def _class(module: str, name: str) -> type:
    """The class of that name, only where it is one of ours and defined in that module."""
    if not _allowed(module):
        raise WireError(f"{module}.{name} is not read from a host")
    try:
        found: Any = importlib.import_module(module)
        for part in name.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError) as error:          # its reason too: an installation half built, say
        raise WireError(f"no {module}.{name} in this SMAPpy ({error})") from error
    if not isinstance(found, type) or found.__module__ != module:
        raise WireError(f"{module}.{name} is not a class")
    return found


def unpack(message: bytes, device=None):
    """What `pack` was given.  ``device``: where the GPU's tensors go (default `uipsf.device.default_device`)."""
    view = memoryview(message)
    if len(view) < LENGTH.size:
        raise WireError("an empty message")
    n = LENGTH.unpack(view[:LENGTH.size])[0]
    head = json.loads(bytes(view[LENGTH.size:LENGTH.size + n]))
    return _Reader(head["nodes"], view[LENGTH.size + n:], device).value(head["root"])
