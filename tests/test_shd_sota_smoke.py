"""Seconds-long CPU smoke test of the DA-SNN trainer and committee builder.

Uses a tiny synthetic SHD-format file (no real data). Checks: split run with
every augmentation selects on validation and reads test once; a distilled
student loads the first run as teacher; a full-train run uses the final
epoch; the committee builder selects members on validation only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
h5py = pytest.importorskip("h5py")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "shd_sota"))


def _fake_shd(path: Path, n: int, speakers, seed: int) -> None:
    rng = np.random.default_rng(seed)
    vl = h5py.vlen_dtype(np.dtype("float32"))
    vu = h5py.vlen_dtype(np.dtype("uint16"))
    labels = rng.integers(0, 20, n)
    with h5py.File(path, "w") as f:
        t = f.create_dataset("spikes/times", (n,), dtype=vl)
        u = f.create_dataset("spikes/units", (n,), dtype=vu)
        for i in range(n):
            t[i] = np.sort(rng.uniform(0, 0.15, 150)).astype(np.float32)
            u[i] = np.clip(labels[i] * 30 + rng.integers(0, 60, 150), 0, 699).astype(np.uint16)
        f.create_dataset("labels", data=labels.astype(np.uint16))
        f.create_dataset("extra/speaker", data=np.asarray([speakers[i % len(speakers)] for i in range(n)], dtype=np.uint16))


def test_model_shapes_and_hard_delays() -> None:
    from model import DASNN, NetConfig
    for neuron, rec in (("adlif", [True, False]), ("lif", [False, False])):
        m = DASNN(NetConfig(n_in=20, hidden=[16, 16], neuron=neuron, recurrent=rec, max_delay=5))
        x = (torch.rand(3, 12, 20) < 0.2).float()
        out = m(x)
        assert out.shape == (3, 20)
        out.sum().backward()
        assert m.layers[0].syn.pos.grad is not None
        m.set_hard(True)
        k = m.layers[0].syn.kernel()
        assert torch.allclose((k != 0).sum(-1).float().max(), torch.tensor(1.0))


def test_delay_is_a_shift() -> None:
    from model import DelayLinear
    d = DelayLinear(1, 1, 6)
    with torch.no_grad():
        d.weight.fill_(1.0)
        d.pos.fill_(3.0)
    d.hard = True
    x = torch.zeros(1, 1, 10)
    x[0, 0, 2] = 1.0
    y = d(x)
    assert int(y[0, 0].argmax()) == 5


def test_place_delay_is_translation_equivariant() -> None:
    from model import DASNN, NetConfig, PlaceDelay
    torch.manual_seed(0)
    for stride in (1, 2):
        pd = PlaceDelay(n_ch=24, n_filters=3, kernel=5, stride=stride, max_delay=4)
        x = (torch.rand(2, 24, 10) < 0.3).float()
        x[:, :6] = 0
        x[:, -6:] = 0  # keep activity away from the array ends
        y = pd(x).view(2, 3, pd.P, 10)
        ys = pd(torch.roll(x, stride, dims=1)).view(2, 3, pd.P, 10)
        assert torch.allclose(ys[:, :, 1:], y[:, :, :-1], atol=1e-6)
    m = DASNN(NetConfig(n_in=24, hidden=[3 * 12, 16], neuron="lif", place_filters=3, place_kernel=5,
                        place_stride=2, max_delay=4))
    out = m((torch.rand(2, 10, 24) < 0.2).float())
    assert out.shape == (2, 20)
    out.sum().backward()
    assert m.layers[0].syn.pos.grad is not None


def test_augment_preserves_shape() -> None:
    import augment as A
    g = torch.Generator().manual_seed(0)
    x = torch.rand(4, 30, 28).round()
    cfg = A.AugConfig(ch_shift=2, ch_warp=0.1, t_stretch=0.1, t_shift=3, blend_p=1.0, drop_bin=0.1, ch_mask=3, t_mask=3)
    y = A.apply(x, cfg, g, partner=x.flip(0))
    assert y.shape == x.shape
    for pol in ("none", "warp3", "warp5", "shift3", "warpshift5"):
        assert all(v.shape == x.shape for v in A.tta_views(x, pol))


def test_trainer_end_to_end(tmp_path: Path) -> None:
    import train
    import committee
    data = tmp_path / "shd"
    data.mkdir()
    _fake_shd(data / "shd_train.h5", 80, [0, 1, 2, 3, 6, 7, 8], 0)
    _fake_shd(data / "shd_test.h5", 30, [4, 5, 0], 1)
    out, ck = tmp_path / "res", tmp_path / "ck"
    common = ["--data-dir", str(data), "--cache-dir", str(tmp_path / "cache"), "--t-max-ms", "200",
              "--hidden", "16,16", "--rec", "0,1", "--max-delay", "5", "--epochs", "3", "--batch-size", "16",
              "--warmup", "1", "--select-from", "0.3", "--out", str(out), "--ckpt-dir", str(ck), "--device", "cpu"]
    aug = ["--ch-shift", "2", "--ch-warp", "0.1", "--t-stretch", "0.1", "--t-shift", "2", "--blend", "0.5",
           "--mixup", "0.5", "--drop-bin", "0.05", "--ch-mask", "3", "--t-mask", "2"]
    for s in (1, 2, 3):
        assert train.main(common + aug + ["--seed", str(s), "--tag", "t", "--tta", "warp3"]) == 0
    rec = json.loads((out / "t" / "seed_1.json").read_text())
    assert rec["status"] == "done" and rec["test"]["evaluated_once"] is True
    assert rec["selected"]["epoch"] >= 1
    assert rec["split"]["val_speakers"]
    z = np.load(out / "t" / "seed_1_probs.npz")
    assert z["test_probs"].shape == (30, 20) and z["val_probs"].shape[1] == 20
    assert train.main(common + ["--seed", "4", "--tag", "kd", "--teacher", str(ck / "t" / "seed_1.pt"),
                                str(ck / "t" / "seed_2.pt"), "--no-test", "--screen-policies", "--adv", "0.5"]) == 0
    rec = json.loads((out / "kd" / "seed_4.json").read_text())
    assert rec["test"]["evaluated_once"] is False and "val_policy_screen" in rec
    assert train.main(common + ["--seed", "5", "--tag", "full", "--full-train", "--loss", "logprob"]) == 0
    assert train.main(common + ["--seed", "8", "--tag", "place", "--no-test", "--place-filters", "2",
                                "--place-kernel", "5", "--place-stride", "4"]) == 0
    rec = json.loads((out / "full" / "seed_5.json").read_text())
    assert rec["mode"] == "full-train" and rec["selected"]["epoch"] == 3
    ssa = ["--arch", "ssa", "--ssa-d", "16", "--ssa-heads", "2", "--ssa-win", "4", "--dropout", "0.2",
           "--label-smoothing", "0.1", "--drop-ch", "0.1", "--select-final", "--tag", "ssa"]
    assert train.main(common + ssa + ["--seed", "6", "--tta", "warpshift5"]) == 0
    rec = json.loads((out / "ssa" / "seed_6.json").read_text())
    assert rec["selected"]["epoch"] == 3 and rec["test"]["evaluated_once"] is True
    assert train.main(common + ["--seed", "7", "--tag", "kd2", "--no-test", "--teacher", str(ck / "t" / "seed_1.pt"),
                                str(ck / "ssa" / "seed_6.pt"), "--teacher-temp", "0.2", "0.8"]) == 0
    mixed = committee.build([out / "t", out / "ssa"], sizes=(2,))
    assert mixed["single"]["n_seeds"] == 4
    res = committee.build(out / "t", sizes=(1, 3))
    assert res["single"]["n_seeds"] == 3
    assert "3" in res["committees"]
