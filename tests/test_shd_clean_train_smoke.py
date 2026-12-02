"""End-to-end smoke test of the clean trainer on a tiny synthetic SHD-format file.

No real data is read. Checks that a run with EMA, delays and QAT finishes,
selects on validation, evaluates the test file once and writes the JSON.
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
sys.path.insert(0, str(ROOT / "experiments" / "shd_clean"))


def _fake_shd(path: Path, n: int, speakers, seed: int) -> None:
    rng = np.random.default_rng(seed)
    vl = h5py.vlen_dtype(np.dtype("float32"))
    vu = h5py.vlen_dtype(np.dtype("uint16"))
    labels = rng.integers(0, 20, n)
    with h5py.File(path, "w") as f:
        t = f.create_dataset("spikes/times", (n,), dtype=vl)
        u = f.create_dataset("spikes/units", (n,), dtype=vu)
        for i in range(n):
            k = 200
            # class-dependent channel band so the task is learnable
            t[i] = np.sort(rng.uniform(0, 0.3, k)).astype(np.float32)
            u[i] = np.clip(labels[i] * 30 + rng.integers(0, 60, k), 0, 699).astype(np.uint16)
        f.create_dataset("labels", data=labels.astype(np.uint16))
        f.create_dataset("extra/speaker", data=np.asarray([speakers[i % len(speakers)] for i in range(n)], dtype=np.uint16))


def test_train_end_to_end(tmp_path: Path) -> None:
    import train

    _fake_shd(tmp_path / "shd_train.h5", 120, [0, 1, 2, 3, 6, 7], 1)
    _fake_shd(tmp_path / "shd_test.h5", 40, [4, 5, 0], 2)
    rc = train.main(["--data-dir", str(tmp_path), "--cache-dir", str(tmp_path / "cache"), "--hidden", "16",
                     "--epochs", "4", "--batch-size", "32", "--t-max-ms", "300", "--max-delay", "5",
                     "--qat", "--ema", "0.9", "--warmup", "1", "--aug-ch-shift", "1", "--aug-time-stretch", "0.1",
                     "--device", "cpu", "--tag", "smoke", "--out", str(tmp_path / "out"),
                     "--ckpt-dir", str(tmp_path / "ckpt")])
    assert rc == 0
    d = json.loads((tmp_path / "out" / "smoke" / "seed_1.json").read_text())
    assert d["status"] == "done"
    assert d["test"]["evaluated_once"] is True
    assert d["selected"]["weights"] in ("raw", "ema")
    assert any(h["ema_val_acc"] is not None for h in d["history"])
    assert d["int_exact_val"]["agreement_with_torch_int_mode_first256"] == 1.0
    assert (tmp_path / "ckpt" / "smoke" / "seed_1.pt").exists()


def test_train_fold_fixed_epoch_softmax_readout(tmp_path: Path) -> None:
    import train

    _fake_shd(tmp_path / "shd_train.h5", 100, [0, 1, 2, 3, 6, 7, 8, 9, 10, 11], 3)
    _fake_shd(tmp_path / "shd_test.h5", 30, [4, 5, 0], 4)
    rc = train.main(["--data-dir", str(tmp_path), "--hidden", "12", "--no-delays", "--epochs", "4",
                     "--batch-size", "25", "--t-max-ms", "300", "--split", "fold", "--val-fold", "2",
                     "--qat", "--qat-start", "0.5", "--ema", "0.9", "--warmup", "1",
                     "--readout-loss", "softmax_sum", "--rate-target", "0.05", "--rate-lambda", "1.0",
                     "--select-epoch", "3", "--select-weights", "ema", "--no-test",
                     "--device", "cpu", "--tag", "fold", "--out", str(tmp_path / "out")])
    assert rc == 0
    d = json.loads((tmp_path / "out" / "fold" / "seed_1.json").read_text())
    assert d["split"]["val_fold"] == 2 and len(d["split"]["val_speakers"]) == 2
    assert d["selected"]["epoch"] == 3 and d["selected"]["weights"] == "ema"
    assert d["test"]["evaluated_once"] is False
    assert d["int_exact_val"]["agreement_with_torch_int_mode_first256"] == 1.0


def test_train_all_speakers_fixed_epoch(tmp_path: Path) -> None:
    import train

    _fake_shd(tmp_path / "shd_train.h5", 80, [0, 1, 2, 3, 6, 7, 8, 9, 10, 11], 5)
    _fake_shd(tmp_path / "shd_test.h5", 30, [4, 5, 0], 6)
    with pytest.raises(SystemExit):
        train.main(["--data-dir", str(tmp_path), "--split", "all", "--device", "cpu"])
    rc = train.main(["--data-dir", str(tmp_path), "--hidden", "10", "--no-delays", "--epochs", "6",
                     "--batch-size", "20", "--t-max-ms", "300", "--split", "all", "--qat", "--qat-start", "0.5",
                     "--ema", "0.9", "--warmup", "1", "--readout-loss", "softmax_sum", "--state-bits", "18",
                     "--select-epoch", "4", "--device", "cpu", "--tag", "all", "--out", str(tmp_path / "out")])
    assert rc == 0
    d = json.loads((tmp_path / "out" / "all" / "seed_1.json").read_text())
    assert d["split"]["n_val"] == 0 and d["split"]["n_train"] == 80
    assert d["selected"]["epoch"] == 4 and d["selected"]["weights"] == "ema"
    assert len(d["history"]) == 4  # stops at the fixed epoch
    assert d["test"]["evaluated_once"] is True
    assert d["test"]["acc"] == d["test"]["int_exact_acc"]
    assert d["model_config"]["state_bits"] == 18
