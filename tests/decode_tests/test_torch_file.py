"""torch's old file format read without torch: DECODE's published model.pt is in it, and torch 2.16
reads it only by running what it holds."""
import os
import pickle
from collections import OrderedDict

import pytest
import torch

from decode_smlm.utils import torch_file
from decode_smlm.utils.checkpoint import CheckPoint


def _old(obj, path):
    torch.save(obj, path, _use_new_zipfile_serialization=False)
    assert path.read_bytes()[:2] != b"PK"
    return path


def _same(a, b):
    assert list(a) == list(b)
    for k in a:
        assert a[k].dtype == b[k].dtype and a[k].shape == b[k].shape and torch.equal(a[k], b[k]), k


@pytest.mark.parametrize("old", [True, False])
def test_a_state_dict_comes_back_from_either_format(tmp_path, old):
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4))
    path = tmp_path / "model.pt"
    _old(net.state_dict(), path) if old else torch.save(net.state_dict(), path)
    again = torch_file.load(path)
    _same(net.state_dict(), again)
    assert isinstance(again, OrderedDict)
    net.load_state_dict(again)


def test_views_of_one_storage_and_every_number_type_come_back(tmp_path):
    base = torch.arange(24.).reshape(4, 6)
    d = {"base": base, "turned": base.T, "part": base[1:3, ::2], "empty": torch.empty(0, 3), "one": torch.tensor(5.)}
    d.update({str(t): torch.tensor([0, 1, 3]).to(t) for t in torch_file._STORAGES.values()})
    again = torch_file.load(_old(d, tmp_path / "d.pt"))
    _same(d, again)
    again["base"][1, 2] = -1                  # still one storage
    assert again["turned"][2, 1] == -1 and again["part"][0, 1] == -1


def test_a_checkpoint_in_the_old_format_loads(tmp_path):
    net = torch.nn.Linear(3, 2)
    opt = torch.optim.Adam(net.parameters())
    net(torch.ones(1, 3)).sum().backward()
    opt.step()
    path = _old({"step": 7, "model_state": net.state_dict(), "optimizer_state": opt.state_dict(),
                 "lr_sched_state": {"last_epoch": 7}, "log": [{"loss": 0.5}]}, tmp_path / "ckpt.pt")
    ckpt = CheckPoint.load(path)
    assert ckpt.step == 7 and ckpt.log == [{"loss": 0.5}]
    _same(net.state_dict(), ckpt.model_state)
    opt.load_state_dict(ckpt.optimizer_state)


class _Runs:
    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return os.mkdir, (str(self.marker),)


def test_code_in_a_file_is_refused_and_not_run(tmp_path):
    marker = tmp_path / "ran"
    path = _old({"weight": torch.ones(2), "extra": _Runs(marker)}, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="mkdir"):
        torch_file.load(path)
    (tmp_path / "bare.pt").write_bytes(pickle.dumps(_Runs(marker)))     # before the format's own header
    with pytest.raises(ValueError, match="mkdir"):
        torch_file.load(tmp_path / "bare.pt")
    assert not marker.exists()


def test_a_file_cut_short_or_not_torchs_is_refused(tmp_path):
    whole = _old({"weight": torch.ones(1000)}, tmp_path / "model.pt").read_bytes()
    for n, content in enumerate((whole[:-100], whole[:200], b"", b"not a model", pickle.dumps(3))):
        path = tmp_path / f"{n}.pt"
        path.write_bytes(content)
        with pytest.raises(ValueError, match="could not be read"):
            torch_file.load(path)


class _Reaching:
    """A tensor of 1000 numbers over a storage of 2."""
    def __init__(self, storage):
        self.storage = storage

    def __reduce__(self):
        return torch._utils._rebuild_tensor_v2, (self.storage, 0, (1000,), (1,), False, OrderedDict())


def test_a_tensor_reaching_outside_its_storage_is_refused(tmp_path):
    path = _old({"weight": _Reaching(torch.ones(2).storage())}, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="storage"):
        torch_file.load(path)
