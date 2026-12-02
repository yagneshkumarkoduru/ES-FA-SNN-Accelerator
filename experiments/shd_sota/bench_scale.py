"""Throughput and memory pilot for the neuron-count ladder (no data, no accuracy).

Builds a place-tied delay network on 700 cochlear channels:
  layer 1: PlaceDelay, F1 filters, kernel 12, stride 1  -> F1 * 700 neurons
  layer 2: PlaceDelay over layer 1, F2 filters, kernel 12, stride 4, grouped -> F2 * 175 neurons
  readout: mean over place of layer 2, delayed synapses to 20 classes
and times forward + backward on random spikes (T = 100) for the largest batch
that fits, per scale. The same network with a dense first layer is impossible
above about 1e5 neurons (weights grow with neurons squared), which is why
the ladder needs a tied or sparse architecture for every neuron type.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn

from model import DelayLinear, NetConfig, PlaceDelay, SpikingLayer


class LadderNet(nn.Module):
    def __init__(self, f1: int, f2: int, groups: int, neuron: str, n_ch: int = 700, D: int = 25):
        super().__init__()
        cfg = NetConfig(n_in=n_ch, neuron=neuron, max_delay=D, dropout=0.0)
        s1 = PlaceDelay(n_ch, f1, 12, 1, D)
        s2 = PlaceDelay(s1.P, f2, 12, 4, D, in_filters=f1, groups=groups)
        self.l1 = SpikingLayer(n_ch, s1.n_units, cfg, False, syn=s1)
        self.l2 = SpikingLayer(s1.n_units, s2.n_units, cfg, False, syn=s2)
        self.f2, self.p2 = f2, s2.P
        self.readout = DelayLinear(f2, 20, D)
        self.neurons = s1.n_units + s2.n_units

    def forward(self, x):
        h, _ = self.l1(x.transpose(1, 2))
        h, _ = self.l2(h)
        h = h.reshape(h.shape[0], self.f2, self.p2, -1).mean(2)
        return self.readout(h).mean(-1)


def run(f1, f2, groups, neuron, dev, budget_s=60.0, max_batch=256):
    torch.manual_seed(0)
    m = LadderNet(f1, f2, groups, neuron).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    params = sum(p.numel() for p in m.parameters())
    res = {"f1": f1, "f2": f2, "groups": groups, "neuron": neuron, "neurons": m.neurons, "params": params}
    for b in (256, 128, 64, 32, 16, 8, 4, 2, 1):
        if b > max_batch:
            continue
        try:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            x = (torch.rand(b, 100, 700, device=dev) < 0.02).float()
            y = torch.randint(0, 20, (b,), device=dev)
            it, t0 = 0, None
            while True:
                loss = nn.functional.cross_entropy(m(x), y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                torch.cuda.synchronize()
                it += 1
                if it == 2:
                    t0 = time.time()
                if t0 and (time.time() - t0 > budget_s or it >= 12):
                    break
            dt = (time.time() - t0) / (it - 2)
            res.update(batch=b, s_per_step=round(dt, 4), s_per_sample=round(dt / b, 6),
                       peak_gb=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       s_per_shd_epoch=round(dt / b * 8156, 1))
            return res
        except torch.cuda.OutOfMemoryError:
            opt.zero_grad(set_to_none=True)
            continue
    res["error"] = "OOM at batch 1"
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--neurons", default="lif,adlif")
    p.add_argument("--scales", default="", help="comma list of ladder indices (0, 1, 2); default all")
    a = p.parse_args()
    dev = torch.device("cuda")
    # about 50k, 500k, 5M neurons: neurons = 700 F1 + 175 F2 with F2 = F1
    ladder = [(57, 57, 1), (571, 571, 1), (5712, 5712, 714)]  # groups must divide the filter count
    if a.scales:
        ladder = [ladder[int(i)] for i in a.scales.split(",")]
    out = []
    for f1, f2, g in ladder:
        for neuron in a.neurons.split(","):
            r = run(f1, f2, g, neuron, dev, max_batch=256 if f1 < 1000 else 4)
            print(json.dumps(r), flush=True)
            out.append(r)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"label": "MEASURED (synthetic spikes, throughput and memory only)",
                                 "gpu": torch.cuda.get_device_name(0), "rows": out}, indent=1))


if __name__ == "__main__":
    main()
