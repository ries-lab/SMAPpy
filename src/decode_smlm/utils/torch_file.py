"""Reading the files the original DECODE saved with ``torch.save``, on any torch, running nothing in them.

DECODE v0.10.2's published ``model.pt`` is in torch's old format (before 1.6: a sequence of pickles
and then the tensors' bytes, not a zip).  torch 2.16 no longer reads that format with
``weights_only=True`` and offers ``weights_only=False`` instead, which runs whatever code the file
holds -- and a model is a file people pass around.  So the old format is read here: an unpickler
that knows an `OrderedDict`, a tensor and the storages' types and refuses every other name, which
is all a state dict or a checkpoint needs.  A zip goes to torch, with ``weights_only=True``.
"""
from __future__ import annotations

import os
import pickle
from collections import OrderedDict
from pathlib import Path

import torch

_MAGIC = 0x1950A86A20F9469CFC6C       # torch.serialization.MAGIC_NUMBER of the old format
_PROTOCOL = 1001
_STORAGES = {"DoubleStorage": torch.float64, "FloatStorage": torch.float32, "HalfStorage": torch.float16,
             "BFloat16Storage": torch.bfloat16, "LongStorage": torch.int64, "IntStorage": torch.int32,
             "ShortStorage": torch.int16, "CharStorage": torch.int8, "ByteStorage": torch.uint8,
             "BoolStorage": torch.bool}


def load(path: str | Path, map_location="cpu"):
    """What ``torch.save`` wrote to ``path``: tensors, containers, numbers and strings, nothing that runs.

    ``map_location`` is a zip's; the old format's tensors come on the CPU, from where
    ``load_state_dict`` copies them to the model's device.
    """
    with open(path, "rb") as f:
        if f.read(4) != b"PK\x03\x04":
            f.seek(0)
            return _load_old(f, path)
    return torch.load(path, map_location=map_location, weights_only=True)


class _RebuildTensor:
    """``torch._utils._rebuild_tensor_v2``.  An object without attributes, not a function: a pickle
    can set attributes on what it names."""
    __slots__ = ()

    def __call__(self, storage, offset, size, stride, requires_grad=False, hooks=None, metadata=None):
        # as_strided refuses what would reach outside the storage
        return storage.as_strided(size, stride, offset).requires_grad_(bool(requires_grad))


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, size: int):
        super().__init__(f)
        self.storages: dict[str, torch.Tensor] = {}
        self.left = size                # bytes the file can still hold: checked before any memory is taken

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return OrderedDict
        if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
            return _RebuildTensor()
        if module == "torch" and name in _STORAGES:
            return _STORAGES[name]
        raise pickle.UnpicklingError(f"it names {module}.{name}, which is not part of a model's weights")

    def persistent_load(self, saved_id):
        kind, dtype, key, _location, numel, view = saved_id
        if kind != "storage" or view is not None:
            raise pickle.UnpicklingError(f"it holds a {kind} of a kind that is not read")
        if key not in self.storages:
            self.left -= numel * dtype.itemsize
            if numel < 0 or self.left < 0:
                raise EOFError("it is shorter than its tensors")
            self.storages[key] = torch.empty(numel, dtype=dtype)      # filled by _load_old, after the pickle
        return self.storages[key]


def _load_old(f, path):
    size = os.fstat(f.fileno()).st_size
    try:
        if _Unpickler(f, 0).load() != _MAGIC or _Unpickler(f, 0).load() != _PROTOCOL:
            raise pickle.UnpicklingError("it was not written by torch.save")
        if not _Unpickler(f, 0).load().get("little_endian", True):
            raise pickle.UnpicklingError("it was written on a big-endian machine")
        reader = _Unpickler(f, size)
        result = reader.load()
        keys = _Unpickler(f, 0).load()
        if set(keys) != set(reader.storages):
            raise pickle.UnpicklingError("its tensors and its list of them differ")
        for key in keys:
            storage = reader.storages[key]
            numel = int.from_bytes(f.read(8), "little")
            data = storage.view(torch.uint8).numpy()
            if numel != len(storage) or f.readinto(data) != data.nbytes:
                raise EOFError("it is shorter than its tensors")
    except Exception as e:          # a pickle of something else can fail in any way
        raise ValueError(f"{path} could not be read as a model saved by torch: {e}") from e
    return result
