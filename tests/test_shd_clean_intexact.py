"""The integer-mode training forward must equal the numpy integer path.

Also checks that the v17 fast forward used by the clean re-run computes the
same function as the original SRNNv17.forward.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments" / "shd_clean"))
sys.path.insert(0, str(ROOT / "experiments"))

from models import NetConfig, ShdNet  # noqa: E402
import intsim  # noqa: E402


def _rand_model(neuron: str, reset: str, hidden, delays: bool, rec: bool, seed: int, bits: int = 16) -> ShdNet:
    torch.manual_seed(seed)
    cfg = NetConfig(n_in=24, hidden=list(hidden), neuron=neuron, recurrent=rec, delays=delays,
                    max_delay=6, reset=reset, sum_start=2, state_bits=bits)
    m = ShdNet(cfg)
    with torch.no_grad():
        for l in m.layers:
            l.ff.weight.w.mul_(6.0)  # strong drive so that neurons spike and adapt
            if l.rec is not None:
                l.rec.w.mul_(3.0)
            if neuron == "adapt":
                l.a.uniform_(-40, 90)
                l.b.uniform_(0, 60)
    m.set_sigma(0.3)
    for d in m.delay_modules():
        d.hard = True
    m.set_int_mode(True)
    m.eval()
    return m


@pytest.mark.parametrize("neuron,reset,hidden,delays,rec,bits", [
    ("rtl", "hard", (16,), False, True, 16),
    ("shift", "soft", (16,), True, False, 16),
    ("adapt", "hard", (16,), True, True, 16),
    ("adapt", "hard", (16,), True, True, 18),
    ("adapt", "hard", (16,), True, True, 12),
    ("adapt", "hard", (12, 10), True, True, 16),
])
def test_int_mode_matches_numpy(neuron, reset, hidden, delays, rec, bits):
    m = _rand_model(neuron, reset, hidden, delays, rec, seed=3, bits=bits)
    g = torch.Generator().manual_seed(5)
    x = torch.randint(0, 4, (9, 30, 24), generator=g).float() * (torch.rand(9, 30, 24, generator=g) < 0.3)
    with torch.no_grad():
        _, st = m(x)
    exp = intsim.export_model(m, {})
    score, rasters, stats = intsim.run(exp, x.numpy().astype(np.int64), return_spikes=True)
    assert sum(int(r.sum()) for r in rasters) > 0, "test needs spiking activity"
    np.testing.assert_array_equal(st["score"].numpy().astype(np.int64), score)
    counts = st["spike_counts"].numpy()
    np.testing.assert_array_equal(counts[:, 0], rasters[0].sum(axis=(1, 2)))


def test_rtl_neuron_is_stock_pe():
    """With neuron='rtl', one PE step equals lif_neuron_pe.v arithmetic."""
    m = _rand_model("rtl", "hard", (8,), False, False, seed=1)
    exp = intsim.export_model(m, {})
    assert set(exp["layers"][0]["kv"]) == {3}
    # hand-run the PE on one neuron and compare
    x = np.zeros((1, 6, 24), dtype=np.int64)
    x[0, :, 0] = 1
    w = np.asarray(exp["layers"][0]["w_ff"])[0, 0]
    v = 0
    expected = []
    for _ in range(6):
        v_new = intsim.wrap16(np.int64(v - (v >> 3) + w))
        s = int(v_new >= 64)
        v = 0 if s else int(v_new)
        expected.append(s)
    _, rasters, _ = intsim.run(exp, x, return_spikes=True)
    assert rasters[0][0, :, 0].tolist() == expected


def test_v17_fast_forward_matches_original():
    import benchmark_shd_v17 as v17
    from v17_clean import FastSRNNv17

    torch.manual_seed(0)
    ref = v17.SRNNv17(n_hidden=12, n_layers=2, sum_start=3)
    fast = FastSRNNv17(n_hidden=12, n_layers=2, sum_start=3)
    fast.load_state_dict(ref.state_dict())
    x = (torch.rand(4, 20, v17.N_INPUT) < 0.05).float()
    g1 = torch.Generator().manual_seed(9)
    g2 = torch.Generator().manual_seed(9)
    with torch.no_grad():
        a = ref(x, gen=g1)
        b = fast(x, gen=g2)
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert abs(fast.firing_rate - ref.last_firing_rate) < 1e-6
