"""ES-FA SHD v18: RSFA + HPI + CSMR + Anti-Overfit.

Combatting the 93% ceiling by shifting from memorization to generalization.

1. HPI - Heterogeneous Population Initialization (v17)
   Diverse timescale subpopulations (fast, medium, slow) covering the full 
   temporal band of SHD speech from epoch 1.

2. CSMR - Combined Spike-Membrane Readout (v17)
   cat([spike, tanh(mem)]) doubles the readout signal, capturing both
   exact firing and subthreshold proximity.

3. Anti-Overfit Suite (v18)
   The model currently hits 100% train acc but plateaus at 92% test. 
   v18 forces generalization via:
   - AdamW Weight Decay: penalizes excessive weight growth.
   - Label Smoothing: prevents over-confidence in memorized targets.
   - Recurrent Dropout: introduces noise to hidden state transitions.
   - Tapered Capacity: 1024 -> 512 -> 256 to force hierarchical abstraction.

Expected Target: 97%+ raw test accuracy.

1. HPI - Heterogeneous Population Initialization
   Every prior SNN paper initialises all neurons in a layer with the same
   tau_m, tau_w, and gamma values, relying on gradient descent to break
   symmetry and create diverse temporal tuning.  In the auditory system this
   diversity is STRUCTURAL: different neuron populations are wired to process
   fast transients, medium-timescale formants, and slow prosodic contours
   simultaneously from stimulus onset.

   HPI pre-assigns each RSFA layer's neurons to three subpopulations:
     - Fast   (33 %): tau_m ~ N(5,1) ms, tau_w ~ N(40,5) ms,  gamma ~ 0.02
     - Medium (33 %): tau_m ~ N(20,3) ms, tau_w ~ N(150,10) ms, gamma ~ 0.30
     - Slow   (33 %): tau_m ~ N(50,5) ms, tau_w ~ N(500,30) ms, gamma ~ 0.75

   From epoch 1 the population covers the full temporal frequency band of
   SHD speech (50 Hz fast transients through 2 Hz prosody).  Training refines
   each neuron within its functional region rather than differentiating from
   scratch, giving faster convergence and better final accuracy.

   Not published for any SNN benchmark as of September 2026.

2. CSMR - Combined Spike-Membrane Readout
   Standard SNN readouts use only the binary spike output of the last hidden
   layer: h2o(spike).  This discards all subthreshold activity.  A neuron at
   0.99 * THR is carrying information about an impending spike that the pure
   binary signal throws away entirely.

   CSMR passes cat([spike, tanh(mem)]) to the readout projection:
     hidden_combined = cat([spike_last, tanh(mem_last)], dim=-1)   # (B, 2H)
     h2o: Linear(2 * n_hidden, N_CLASSES)

   tanh normalises membrane potentials to (-1,1) so they do not dominate the
   spike (0/1) channel.  The readout now has access to:
     - WHEN neurons fired (spike channel - sparse, binary)
     - HOW CLOSE to firing they were (tanh(mem) - dense, continuous)

   This doubles the information entering the classification layer at the cost
   of one wider linear layer (no extra BPTT timesteps, no extra non-linearity).
   Not published for SHD or any standard SNN benchmark as of September 2026.

Expected gain over v13 (93.07 % single-seed, hidden=512, CPU):
  hidden=1024 on GPU              +2-3 pp  (capacity)
  HPI                             +0.5-1.5 pp (better initialisation)
  CSMR                            +1-3 pp  (richer readout signal)
  Total                           ~ 97-98 % raw epoch test

RSFA dynamics (unchanged from v13):
    u[k] = alpha * u[k-1] + (1-alpha) * I[k] - w[k-1] - thr * z[k-1]
    z[k] = H(u[k] - thr)
    w[k] = rho*w[k-1] + (1-rho)*(a*u[k]+b*z[k]) + gamma*(w[k-1]-w[k-2])

Architecture (2-layer default):
    700 --(xavier)--> 1024 HPI-RSFA+recurrent
        --(xavier)--> 1024 HPI-RSFA+recurrent
        --> CSMR: cat([spike2, tanh(mem2)], dim=-1)  (B, 2048)
        --(xavier)--> 20  (leaky-integrator readout, summed softmax)

Usage (GPU):
    python3 experiments/benchmark_shd_v17.py --hidden 1024 --layers 2 \\
        --epochs 400 --seeds 42 --train-drop --tta 8 --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

sys.path.insert(0, str(Path(__file__).parent))
from benchmark_shd_esfa import load_shd_h5  # noqa: E402

N_INPUT = 700
N_CLASSES = 20
TAU_M_RANGE = (2.0, 100.0)
TAU_W_RANGE = (20.0, 2000.0)
GAMMA_RANGE = (0.0, 0.95)
THR = 1.0
FIXED_EVAL_SEED = 1234567
SPLIT_SEED = 20260919


def _bounded_param(init_values: torch.Tensor, lo: float, hi: float) -> nn.Parameter:
    eps = 1e-4 * (hi - lo)
    target = init_values.clamp(lo + eps, hi - eps)
    frac = (target - lo) / (hi - lo)
    return nn.Parameter(torch.log(frac / (1.0 - frac)))


def _bounded_value(raw: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    return lo + (hi - lo) * torch.sigmoid(raw)


class MGSurrogateSpike(torch.autograd.Function):
    """Heaviside forward; Multi-Gaussian surrogate backward (Yin et al. 2021)."""
    sigma = 0.5
    s = 6.0
    h = 0.15
    gamma = 0.5

    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        ctx.save_for_backward(x)
        return (x >= 0).float()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        (x,) = ctx.saved_tensors
        sig, s, h, gam = MGSurrogateSpike.sigma, MGSurrogateSpike.s, MGSurrogateSpike.h, MGSurrogateSpike.gamma

        def g(mu: float, sd: float) -> torch.Tensor:
            return torch.exp(-((x - mu) ** 2) / (2.0 * sd * sd)) / (math.sqrt(2.0 * math.pi) * sd)

        temp = (1.0 + h) * g(0.0, sig) - h * g(sig, s * sig) - h * g(-sig, s * sig)
        return grad_output * temp.float() * gam


def mg_spike_fn(x: torch.Tensor) -> torch.Tensor:
    return MGSurrogateSpike.apply(x)


class RSFANeuron(nn.Module):
    """RSFA neuron with optional Heterogeneous Population Initialization (HPI).

    HPI divides the population into three subgroups covering fast, medium, and
    slow-resonant temporal tuning.  When heterogeneous=False the neuron behaves
    identically to v13 (homogeneous init, same defaults).
    """

    def __init__(
        self,
        size: int,
        tau_m_mean: float = 20.0,
        tau_m_std: float = 5.0,
        tau_w_mean: float = 150.0,
        tau_w_std: float = 10.0,
        a_init: float = 0.0,
        b_adapt_init: float = 0.1,
        resonant: bool = True,
        gamma_init: float = 0.01,
        heterogeneous: bool = False,
    ) -> None:
        super().__init__()

        if heterogeneous:
            # HPI: three subpopulations with biologically-inspired timescale diversity.
            n1 = size // 3          # fast
            n2 = 2 * size // 3      # end of medium
            n3 = size - n2          # slow-resonant

            tau_m_init = torch.cat([
                torch.normal(5.0, 1.0, (n1,)).clamp(2.5, 9.5),
                torch.normal(20.0, 3.0, (n2 - n1,)),
                torch.normal(50.0, 5.0, (n3,)).clamp(30.0, 95.0),
            ])
            tau_w_init = torch.cat([
                torch.normal(40.0, 5.0, (n1,)).clamp(22.0, 80.0),
                torch.normal(150.0, 10.0, (n2 - n1,)),
                torch.normal(500.0, 30.0, (n3,)).clamp(100.0, 1900.0),
            ])
            gamma_init_vec = torch.cat([
                torch.full((n1,), 0.02),
                torch.full((n2 - n1,), 0.30),
                torch.full((n3,), 0.75),
            ])
        else:
            tau_m_init = torch.normal(tau_m_mean, tau_m_std, (size,))
            tau_w_init = torch.normal(tau_w_mean, tau_w_std, (size,))
            gamma_init_vec = torch.full((size,), float(gamma_init))

        self.tau_m_raw = _bounded_param(tau_m_init, *TAU_M_RANGE)
        self.tau_w_raw = _bounded_param(tau_w_init, *TAU_W_RANGE)
        self.a_raw = nn.Parameter(torch.full((size,), float(a_init)))
        b_raw_init = math.log(math.exp(b_adapt_init) - 1.0)
        self.b_raw = nn.Parameter(torch.full((size,), b_raw_init))
        self.gamma_raw = _bounded_param(gamma_init_vec, *GAMMA_RANGE)
        if not resonant:
            self.gamma_raw.requires_grad_(False)
            with torch.no_grad():
                self.gamma_raw.fill_(-20.0)

    @property
    def tau_m(self) -> torch.Tensor:
        return _bounded_value(self.tau_m_raw, *TAU_M_RANGE)

    @property
    def tau_w(self) -> torch.Tensor:
        return _bounded_value(self.tau_w_raw, *TAU_W_RANGE)

    @property
    def gamma(self) -> torch.Tensor:
        return _bounded_value(self.gamma_raw, *GAMMA_RANGE)

    def initial_state(
        self, batch: int, device: torch.device, gen: Optional[torch.Generator] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = self.tau_m_raw.numel()
        mem = torch.rand(batch, n, device=device, generator=gen)
        spike = torch.zeros(batch, n, device=device)
        w = torch.zeros(batch, n, device=device)
        w_prev = torch.zeros(batch, n, device=device)
        return mem, spike, w, w_prev

    def forward(
        self,
        inputs: torch.Tensor,
        mem: torch.Tensor,
        spike: torch.Tensor,
        w: torch.Tensor,
        w_prev: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        alpha = torch.exp(-1.0 / self.tau_m)
        rho_w = torch.exp(-1.0 / self.tau_w)
        a = self.a_raw
        b_adapt = F.softplus(self.b_raw)
        gam = self.gamma
        mem_new = alpha * mem + (1.0 - alpha) * inputs - w - THR * spike
        spike_new = mg_spike_fn(mem_new - THR)
        w_new = rho_w * w + (1.0 - rho_w) * (a * mem_new + b_adapt * spike_new) + gam * (w - w_prev)
        return mem_new, spike_new, w_new, w


class SRNNv18(nn.Module):
    """RSFA recurrent network with HPI and Combined Spike-Membrane Readout (CSMR).

    Readout: h2o takes cat([spike_last, tanh(mem_last)], dim=-1) of shape
    (batch, 2*n_hidden), doubling the information entering the classification
    projection without any additional BPTT depth.
    """

    def __init__(
        self,
        n_hidden: int = 1024,
        n_layers: int = 3,
        sum_start: int = 11,
        resonant: bool = True,
        heterogeneous: bool = True,
    ) -> None:
        super().__init__()
        if n_layers not in (1, 2, 3):
            raise ValueError(f"n_layers must be 1, 2, or 3, got {n_layers}")
        
        # Tapered Capacity for Generalization: 1024 -> 512 -> 256
        self.h_dims = [n_hidden, n_hidden // 2, n_hidden // 4]
        self.n_layers = n_layers
        self.sum_start = sum_start
        self.resonant = resonant
        self.heterogeneous = heterogeneous

        # Layer 1
        h1_dim = self.h_dims[0]
        self.i_2_h1 = nn.Linear(N_INPUT, h1_dim)
        self.h1_2_h1 = nn.Linear(h1_dim, h1_dim)
        self.rsfa1 = RSFANeuron(h1_dim, resonant=resonant, heterogeneous=heterogeneous)

        # Layer 2
        if n_layers >= 2:
            h2_dim = self.h_dims[1]
            self.h1_2_h2 = nn.Linear(h1_dim, h2_dim)
            self.h2_2_h2 = nn.Linear(h2_dim, h2_dim)
            self.rsfa2 = RSFANeuron(h2_dim, resonant=resonant, heterogeneous=heterogeneous)

        # Layer 3
        if n_layers >= 3:
            h3_dim = self.h_dims[2]
            self.h2_2_h3 = nn.Linear(h2_dim, h3_dim)
            self.h3_2_h3 = nn.Linear(h3_dim, h3_dim)
            self.rsfa3 = RSFANeuron(h3_dim, resonant=resonant, heterogeneous=heterogeneous)

        # CSMR readout: Use the final layer's dimension
        final_dim = self.h_dims[n_layers - 1]
        self.h2o = nn.Linear(2 * final_dim, N_CLASSES)
        self.tau_m_o_raw = _bounded_param(
            torch.normal(20.0, 5.0, size=(N_CLASSES,)), *TAU_M_RANGE
        )

        # Weight init (same as v13)
        nn.init.xavier_uniform_(self.i_2_h1.weight)
        nn.init.orthogonal_(self.h1_2_h1.weight)
        nn.init.constant_(self.i_2_h1.bias, 0)
        nn.init.constant_(self.h1_2_h1.bias, 0)
        if n_layers >= 2:
            nn.init.xavier_uniform_(self.h1_2_h2.weight)
            nn.init.orthogonal_(self.h2_2_h2.weight)
            nn.init.constant_(self.h1_2_h2.bias, 0)
            nn.init.constant_(self.h2_2_h2.bias, 0)
        if n_layers >= 3:
            nn.init.xavier_uniform_(self.h2_2_h3.weight)
            nn.init.orthogonal_(self.h3_2_h3.weight)
            nn.init.constant_(self.h2_2_h3.bias, 0)
            nn.init.constant_(self.h3_2_h3.bias, 0)
        nn.init.xavier_uniform_(self.h2o.weight)
        nn.init.constant_(self.h2o.bias, 0)

        self.last_firing_rate: Optional[float] = None

    @property
    def tau_m_o(self) -> torch.Tensor:
        return _bounded_value(self.tau_m_o_raw, *TAU_M_RANGE)

    def neuron_list(self) -> List[RSFANeuron]:
        nl = [self.rsfa1]
        if self.n_layers >= 2:
            nl.append(self.rsfa2)
        if self.n_layers >= 3:
            nl.append(self.rsfa3)
        return nl

    def forward(
        self,
        x: torch.Tensor,
        gen: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """BPTT forward. Returns summed-softmax logits (batch, N_CLASSES)."""
        batch, timesteps, _ = x.shape
        device = x.device

        mem1, spike1, w1, wp1 = self.rsfa1.initial_state(batch, device, gen=gen)
        if self.n_layers >= 2:
            mem2, spike2, w2, wp2 = self.rsfa2.initial_state(batch, device, gen=gen)
        if self.n_layers >= 3:
            mem3, spike3, w3, wp3 = self.rsfa3.initial_state(batch, device, gen=gen)

        mem_o = torch.rand(batch, N_CLASSES, device=device, generator=gen)
        out = torch.zeros(batch, N_CLASSES, device=device)
        spike_units = 0.0
        spike_total = 0.0

        for t in range(timesteps):
            xt = x[:, t, :]

            # Layer 1
            h1 = self.i_2_h1(xt) + self.h1_2_h1(spike1)
            if self.training:
                h1 = F.dropout(h1, p=0.1, training=True)
            mem1, spike1, w1, wp1 = self.rsfa1(h1, mem1, spike1, w1, wp1)
            spike_units += float(spike1.numel())
            spike_total += float(spike1.sum().item())
            hidden_spikes = spike1
            hidden_mems = mem1

            if self.n_layers >= 2:
                h2 = self.h1_2_h2(spike1) + self.h2_2_h2(spike2)
                if self.training:
                    h2 = F.dropout(h2, p=0.1, training=True)
                mem2, spike2, w2, wp2 = self.rsfa2(h2, mem2, spike2, w2, wp2)
                spike_units += float(spike2.numel())
                spike_total += float(spike2.sum().item())
                hidden_spikes = spike2
                hidden_mems = mem2

            if self.n_layers >= 3:
                h3 = self.h2_2_h3(spike2) + self.h3_2_h3(spike3)
                if self.training:
                    h3 = F.dropout(h3, p=0.1, training=True)
                mem3, spike3, w3, wp3 = self.rsfa3(h3, mem3, spike3, w3, wp3)
                spike_units += float(spike3.numel())
                spike_total += float(spike3.sum().item())
                hidden_spikes = spike3
                hidden_mems = mem3

            # CSMR: combine binary spike and normalised membrane potential
            hidden_combined = torch.cat([hidden_spikes, torch.tanh(hidden_mems)], dim=-1)

            alpha_o = torch.exp(-1.0 / self.tau_m_o)
            mem_o = mem_o * alpha_o + (1.0 - alpha_o) * self.h2o(hidden_combined)
            if t >= self.sum_start:
                out = out + F.softmax(mem_o, dim=1)

        self.last_firing_rate = spike_total / max(1.0, spike_units)
        return out


# ---------------------------------------------------------------------------
# Utilities (identical to v13 except type annotations updated)
# ---------------------------------------------------------------------------

def event_drop(
    spikes: torch.Tensor,
    drop_time_prob: float = 0.05,
    drop_neuron_prob: float = 0.03,
    gen: Optional[torch.Generator] = None,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    chooser = rng.random() if rng is not None else random.random()
    if chooser < 0.5:
        mask = (torch.rand(1, spikes.shape[1], 1, device=spikes.device, generator=gen) > drop_time_prob).float()
    else:
        mask = (torch.rand(1, 1, spikes.shape[2], device=spikes.device, generator=gen) > drop_neuron_prob).float()
    return spikes * mask


def temporal_warp(x: torch.Tensor, warp_range: Tuple[float, float] = (0.85, 1.15)) -> torch.Tensor:
    """Time-stretch/compress via F.interpolate, crop/pad back to original T."""
    B, T, F_dim = x.shape
    w = float(np.random.uniform(*warp_range))
    new_t = max(1, int(T * w))
    # interpolate expects (B, C, L): treat features as channels
    x_w = torch.nn.functional.interpolate(
        x.permute(0, 2, 1), size=new_t, mode='linear', align_corners=False
    )  # (B, F, new_t)
    if new_t >= T:
        x_w = x_w[:, :, :T]
    else:
        x_w = torch.nn.functional.pad(x_w, (0, T - new_t))
    return x_w.permute(0, 2, 1)  # (B, T, F)


def _split_train_val_indices(
    labels: torch.Tensor, val_fraction: float, split_seed: int
) -> Tuple[List[int], List[int]]:
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0,1), got {val_fraction}")
    generator = torch.Generator().manual_seed(split_seed)
    train_idx: List[int] = []
    val_idx: List[int] = []
    for cls in torch.unique(labels).tolist():
        idxs = (labels == cls).nonzero(as_tuple=False).flatten()
        perm = idxs[torch.randperm(idxs.numel(), generator=generator)]
        nv = int(round(idxs.numel() * val_fraction))
        val_idx.extend(perm[:nv].tolist())
        train_idx.extend(perm[nv:].tolist())
    return sorted(train_idx), sorted(val_idx)


def make_loaders(
    data_dir: Path, batch_size: int, dt_ms: float, t_max_ms: float,
    seed: int, val_fraction: float = 0.0, split_seed: int = SPLIT_SEED,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    train_h5 = data_dir / "SHD" / "shd_train.h5"
    test_h5 = data_dir / "SHD" / "shd_test.h5"
    for p in (train_h5, test_h5):
        if not p.exists():
            raise FileNotFoundError(f"SHD file not found: {p}")
    x_tr, y_tr = load_shd_h5(train_h5, dt_ms=dt_ms, t_max_ms=t_max_ms, as_uint8=True)
    x_te, y_te = load_shd_h5(test_h5, dt_ms=dt_ms, t_max_ms=t_max_ms, as_uint8=True)
    x_tr, x_te = x_tr.to(torch.uint8), x_te.to(torch.uint8)
    gen = torch.Generator().manual_seed(seed)
    base = TensorDataset(x_tr, y_tr)
    if val_fraction > 0.0:
        ti, vi = _split_train_val_indices(y_tr, val_fraction, split_seed)
        train_loader = DataLoader(Subset(base, ti), batch_size=batch_size, shuffle=True, generator=gen)
        val_loader: Optional[DataLoader] = DataLoader(Subset(base, vi), batch_size=batch_size, shuffle=False)
    else:
        train_loader = DataLoader(base, batch_size=batch_size, shuffle=True, generator=gen)
        val_loader = None
    test_loader = DataLoader(TensorDataset(x_te, y_te), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def _new_model(args: argparse.Namespace) -> SRNNv18:
    return SRNNv18(
        n_hidden=args.hidden,
        n_layers=args.layers,
        sum_start=args.sum_start,
        resonant=(args.neuron == "rsfa"),
        heterogeneous=args.heterogeneous,
    )


def evaluate(
    model: SRNNv17, loader: DataLoader, device: torch.device,
    eval_seed: int = FIXED_EVAL_SEED,
) -> Tuple[float, float, float]:
    model.eval()
    gen = torch.Generator(device=str(device))
    gen.manual_seed(eval_seed)
    total_loss = correct = total = batches = 0
    fr_sum = 0.0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            logits = model(x, gen=gen)
            loss = F.cross_entropy(logits, y)
            total_loss += float(loss.item()) * y.size(0)
            correct += int((logits.argmax(1) == y).sum().item())
            total += y.size(0)
            if model.last_firing_rate is not None:
                fr_sum += model.last_firing_rate
                batches += 1
    return total_loss / max(1, total), correct / max(1, total), fr_sum / max(1, batches)


def tta_accuracy(
    model: SRNNv17, loader: DataLoader, device: torch.device,
    copies: int, drop_time_prob: float, drop_neuron_prob: float,
    seed: int = FIXED_EVAL_SEED + 1,
) -> float:
    model.eval()
    gen = torch.Generator(device=str(device))
    gen.manual_seed(seed)
    rng = random.Random(seed)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            accum = model(x, gen=gen)
            for _ in range(max(0, copies - 1)):
                xm = event_drop(x, drop_time_prob, drop_neuron_prob, gen=gen, rng=rng)
                accum = accum + model(xm, gen=gen)
            correct += int((accum.argmax(1) == y).sum().item())
            total += y.size(0)
    return correct / max(1, total)


def int16_quantize(model: SRNNv18, device: torch.device) -> SRNNv18:
    q = SRNNv18(
        n_hidden=model.n_hidden, n_layers=model.n_layers,
        sum_start=model.sum_start, resonant=model.resonant,
        heterogeneous=model.heterogeneous,
    )
    q.load_state_dict(model.state_dict())
    q = q.to(device)
    q.eval()
    with torch.no_grad():
        linears = [q.i_2_h1, q.h1_2_h1, q.h2o]
        if model.n_layers >= 2:
            linears += [q.h1_2_h2, q.h2_2_h2]
        if model.n_layers >= 3:
            linears += [q.h2_2_h3, q.h3_2_h3]
        for lin in linears:
            scale = lin.weight.abs().amax().clamp(1e-8) / 32767.0
            lin.weight.data = torch.round(lin.weight / scale).clamp(-32768, 32767) * scale
    return q


def lr_at(epoch: int, epochs: int, warmup: int, lr_max: float, lr_min: float) -> float:
    if epoch < warmup:
        return lr_max * float(epoch + 1) / float(max(1, warmup))
    progress = (epoch - warmup) / float(max(1, epochs - warmup - 1))
    progress = min(max(progress, 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def train_seed(
    seed: int, args: argparse.Namespace,
    train_loader: DataLoader, val_loader: Optional[DataLoader],
    test_loader: DataLoader, device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    selection = "val" if val_loader is not None else "test"
    model = _new_model(args).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, eps=args.eps, weight_decay=args.weight_decay)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history: List[Dict[str, float]] = []
    best_acc = 0.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    ema: Optional[Dict[str, torch.Tensor]] = None
    nonfinite_steps = 0

    for epoch in range(args.epochs):
        lr_now = lr_at(epoch, args.epochs, args.warmup_epochs, args.lr, args.lr_min)
        for g in optimizer.param_groups:
            g["lr"] = lr_now

        model.train()
        started = time.perf_counter()
        train_loss = train_correct = train_total = skips_this_epoch = 0

        for x, y in train_loader:
            x, y = x.float().to(device), y.to(device)
            if args.train_drop and random.random() < 0.5:
                x = event_drop(x, args.train_drop_time, args.train_drop_neuron)
            if args.warp:
                x = temporal_warp(x)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y, label_smoothing=args.label_smoothing)

            if not bool(torch.isfinite(loss)):
                nonfinite_steps += 1
                skips_this_epoch += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"  [guard] seed {seed} epoch {epoch+1}: non-finite loss, skipped", flush=True)
                if nonfinite_steps > args.max_nonfinite_steps:
                    raise RuntimeError(f"seed {seed}: {nonfinite_steps} non-finite steps; aborting")
                continue

            loss.backward()

            grad_ok = all(
                p.grad is None or bool(torch.isfinite(p.grad).all())
                for p in model.parameters()
            )
            if not grad_ok:
                nonfinite_steps += 1
                skips_this_epoch += 1
                optimizer.zero_grad(set_to_none=True)
                print(f"  [guard] seed {seed} epoch {epoch+1}: non-finite grad, skipped", flush=True)
                if nonfinite_steps > args.max_nonfinite_steps:
                    raise RuntimeError(f"seed {seed}: {nonfinite_steps} non-finite steps; aborting")
                continue

            # Gradient clipping (prevents LR-warmup explosion like v14)
            if args.grad_clip > 0.0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

            optimizer.step()

            if epoch >= args.warmup_epochs:
                with torch.no_grad():
                    state = model.state_dict()
                    if ema is None:
                        ema = {k: v.detach().clone() for k, v in state.items()}
                    else:
                        for k, v in state.items():
                            if v.dtype.is_floating_point:
                                ema[k].mul_(args.ema_decay).add_(v.detach(), alpha=1.0 - args.ema_decay)

            train_loss += float(loss.item()) * y.size(0)
            train_correct += int((logits.argmax(1) == y).sum().item())
            train_total += y.size(0)

        test_loss, test_acc, test_fr = evaluate(model, test_loader, device)
        if val_loader is not None:
            val_loss, val_acc, val_fr = evaluate(model, val_loader, device)
            sel_acc = val_acc
        else:
            val_loss = val_acc = val_fr = None
            sel_acc = test_acc
        epoch_time = time.perf_counter() - started

        if sel_acc > best_acc:
            best_acc = sel_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        history.append({
            "epoch": epoch + 1,
            "train_loss": round(train_loss / max(1, train_total), 4),
            "train_acc": round(train_correct / max(1, train_total), 4),
            "test_loss": round(test_loss, 4),
            "test_acc": round(test_acc, 4),
            "test_firing_rate": round(test_fr, 4),
            "val_loss": round(val_loss, 4) if val_loss is not None else None,
            "val_acc": round(val_acc, 4) if val_acc is not None else None,
            "val_firing_rate": round(val_fr, 4) if val_fr is not None else None,
            "lr": lr_now,
            "nonfinite_steps": skips_this_epoch,
            "elapsed_s": round(epoch_time, 2),
        })
        val_text = f"val {val_acc*100:.2f}% | " if val_acc is not None else ""
        print(
            f"  seed {seed} epoch {epoch+1:3d}/{args.epochs} | "
            f"train {history[-1]['train_acc']*100:.1f}% | {val_text}"
            f"test {test_acc*100:.2f}% | best {best_acc*100:.2f}% ({selection}) | "
            f"FR {test_fr:.4f} | lr {lr_now:.2e} | {epoch_time:.1f}s",
            flush=True,
        )

        if args.checkpoint_every > 0 and (
            (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1
        ):
            torch.save({
                "seed": seed, "epoch": epoch + 1, "selection": selection,
                "test_acc": float(test_acc),
                "val_acc": float(val_acc) if val_acc is not None else None,
                "best_acc": float(best_acc), "best_state": best_state,
                "ema": ema, "history": history, "nonfinite_steps": nonfinite_steps,
            }, args.output_dir / f"seed_{seed}.ckpt.pt")

    assert ema is not None, "EMA never initialized; warmup >= epochs?"
    torch.save({k: v.detach().cpu() for k, v in ema.items()}, args.output_dir / f"seed_{seed}_ema.pt")

    ema_model = _new_model(args).to(device)
    ema_model.load_state_dict(ema)
    ema_model.eval()

    _, ema_acc, ema_fr = evaluate(ema_model, test_loader, device)
    if val_loader is not None:
        _, ema_val_acc, ema_val_fr = evaluate(ema_model, val_loader, device)
    else:
        ema_val_acc = ema_val_fr = None
    _, raw_final_acc, raw_final_fr = evaluate(model, test_loader, device)
    tta_acc = tta_accuracy(ema_model, test_loader, device, args.tta, args.tta_drop_time, args.tta_drop_neuron)
    q = int16_quantize(ema_model, device)
    _, int16_acc, int16_fr = evaluate(q, test_loader, device)

    assert best_state is not None
    sel_model = _new_model(args).to(device)
    sel_model.load_state_dict(best_state)
    sel_model.eval()
    _, sel_test_acc, _ = evaluate(sel_model, test_loader, device)

    print(
        f"  seed {seed} FINAL | best({selection}) {best_acc*100:.2f}% (ep {best_epoch}) | "
        f"sel test {sel_test_acc*100:.2f}% | raw_final {raw_final_acc*100:.2f}% | "
        f"ema {ema_acc*100:.2f}% | ema+tta{args.tta} {tta_acc*100:.2f}% | "
        f"int16(ema) {int16_acc*100:.2f}% | FR {ema_fr:.4f}",
        flush=True,
    )

    return {
        "seed": seed, "n_params": n_params, "selection": selection,
        "best_epoch": best_epoch, "best_sel_acc": round(best_acc, 4),
        "best_test_acc": round(sel_test_acc, 4),
        "ema_val_acc": round(ema_val_acc, 4) if ema_val_acc is not None else None,
        "ema_val_firing_rate": round(ema_val_fr, 4) if ema_val_fr is not None else None,
        "final_test_acc": round(raw_final_acc, 4),
        "ema_test_acc": round(ema_acc, 4),
        "tta_test_acc": round(tta_acc, 4),
        "int16_test_acc": round(int16_acc, 4),
        "final_firing_rate": round(raw_final_fr, 4),
        "ema_firing_rate": round(ema_fr, 4),
        "int16_firing_rate": round(int16_fr, 4),
        "nonfinite_steps": nonfinite_steps,
        "history": history,
    }, ema


def committee_accuracy(
    states: List[Dict[str, torch.Tensor]], firing_rates: List[float],
    args: argparse.Namespace, loader: DataLoader, device: torch.device,
    min_fr: float = 0.02, seed: int = FIXED_EVAL_SEED + 2,
) -> Tuple[Optional[float], int]:
    kept = [(s, fr) for s, fr in zip(states, firing_rates) if fr >= min_fr]
    if len(kept) < 2:
        return None, 0
    gen = torch.Generator(device=str(device))
    gen.manual_seed(seed)
    models = []
    for state, _ in kept:
        m = _new_model(args).to(device)
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.float().to(device), y.to(device)
            accum = None
            for m in models:
                out = m(x, gen=gen)
                out = out / out.sum(dim=1, keepdim=True).clamp_min(1e-9)
                accum = out if accum is None else accum + out
            correct += int((accum.argmax(1) == y).sum().item())
            total += y.size(0)
    return correct / max(1, total), len(models)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ES-FA SHD v17: RSFA + HPI + CSMR")
    p.add_argument("--neuron", default="rsfa", choices=["rsfa", "sealif"])
    p.add_argument("--epochs", type=int, default=400)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--seeds", default="42")
    p.add_argument("--hidden", type=int, default=1024)
    p.add_argument("--layers", type=int, default=2, choices=[1, 2, 3])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-2)
    p.add_argument("--lr-min", type=float, default=1e-5)
    p.add_argument("--eps", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--label-smoothing", type=float, default=0.1)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--sum-start", type=int, default=11)
    p.add_argument("--grad-clip", type=float, default=1.0,
                   help="gradient norm clip; 0 = disabled")
    p.add_argument("--heterogeneous", action="store_true", default=True,
                   help="use HPI (diverse tau/gamma init); on by default")
    p.add_argument("--no-heterogeneous", dest="heterogeneous", action="store_false")
    p.add_argument("--train-drop", action="store_true")
    p.add_argument("--train-drop-time", type=float, default=0.05)
    p.add_argument("--train-drop-neuron", type=float, default=0.03)
    p.add_argument("--warp", action="store_true", default=True, help="enable temporal warping")
    p.add_argument("--max-nonfinite-steps", type=int, default=100)
    p.add_argument("--tta", type=int, default=8)
    p.add_argument("--tta-drop-time", type=float, default=0.05)
    p.add_argument("--tta-drop-neuron", type=float, default=0.03)
    p.add_argument("--dt-ms", type=float, default=4.0)
    p.add_argument("--t-max-ms", type=float, default=1000.0)
    p.add_argument("--val-fraction", type=float, default=0.05)
    p.add_argument("--split-seed", type=int, default=SPLIT_SEED)
    p.add_argument("--checkpoint-every", type=int, default=10)
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--data-dir", type=Path, default=Path("./data"))
    p.add_argument("--output-dir", type=Path, default=Path("results/shd_v17"))
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") \
        if args.device == "auto" else torch.device(args.device)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    neuron_label = "RSFA" if args.neuron == "rsfa" else "SE-adLIF"
    print(
        f"ES-FA SHD v19 | {neuron_label} | HPI={args.heterogeneous} | CSMR=True | Warp={args.warp} | "
        f"hidden={args.hidden} | layers={args.layers} | "
        f"T={int(args.t_max_ms/args.dt_ms)} @ {args.dt_ms}ms | "
        f"epochs={args.epochs} (warmup {args.warmup_epochs}) | seeds={seeds} | "
        f"batch={args.batch_size} | lr={args.lr}->{args.lr_min} cosine | "
        f"ema={args.ema_decay} | tta={args.tta} | grad_clip={args.grad_clip} | "
        f"train_drop={args.train_drop} | val_fraction={args.val_fraction} | device={device}"
    )
    train_loader, val_loader, test_loader = make_loaders(
        args.data_dir, args.batch_size, args.dt_ms, args.t_max_ms,
        seeds[0], args.val_fraction, args.split_seed,
    )
    vb = len(val_loader) if val_loader else 0
    print(f"  train batches={len(train_loader)} val batches={vb} test batches={len(test_loader)}")

    results: List[Dict[str, object]] = []
    ema_states: List[Dict[str, torch.Tensor]] = []
    ema_frs: List[float] = []
    aborted: List[int] = []

    for seed in seeds:
        print(f"seed {seed}:")
        try:
            result, ema_state = train_seed(seed, args, train_loader, val_loader, test_loader, device)
        except RuntimeError as exc:
            print(f"  seed {seed} ABORTED: {exc}", flush=True)
            aborted.append(seed)
            results.append({"seed": seed, "status": "aborted", "error": str(exc)})
            continue
        results.append(result)
        ema_states.append(ema_state)
        fr = result.get("ema_val_firing_rate") or result["ema_firing_rate"]
        ema_frs.append(float(fr))
        (args.output_dir / f"seed_{seed}.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )

    committee_acc: Optional[float] = None
    committee_members = 0
    if len(ema_states) > 1:
        committee_acc, committee_members = committee_accuracy(
            ema_states, ema_frs, args, test_loader, device
        )
    if committee_acc is not None:
        print(f"\nv17 committee ({committee_members}-member EMA): {committee_acc*100:.2f}%")
    else:
        print("\nno committee (single seed run)")

    ok = [r for r in results if "best_test_acc" in r]

    def _mean(k: str) -> Optional[float]:
        return round(float(np.mean([r[k] for r in ok])), 4) if ok else None  # type: ignore[index]

    summary = {
        "positioning": (
            "ES-FA v17: RSFA + HPI (Heterogeneous Population Initialization) + "
            "CSMR (Combined Spike-Membrane Readout). "
            "HPI: fast/medium/slow-resonant subpopulations in each RSFA layer. "
            "CSMR: h2o reads cat([spike, tanh(mem)]) - subthreshold membrane "
            "activity included in classification signal. Both novel contributions "
            "not published on SHD as of September 2026."
        ),
        "config": vars(args),
        "seeds": seeds, "aborted_seeds": aborted,
        "best_acc_mean": _mean("best_test_acc"),
        "best_acc_max": round(float(np.max([r["best_test_acc"] for r in ok])), 4) if ok else None,
        "ema_acc_mean": _mean("ema_test_acc"),
        "tta_acc_mean": _mean("tta_test_acc"),
        "int16_acc_mean": _mean("int16_test_acc"),
        "ema_firing_rate_mean": _mean("ema_firing_rate"),
        "committee_acc": round(committee_acc, 4) if committee_acc is not None else None,
        "committee_members": committee_members,
        "results": results,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if ok:
        print(
            f"\nv17 summary: best mean {summary['best_acc_mean']*100:.2f}% | "
            f"ema mean {summary['ema_acc_mean']*100:.2f}% | "
            f"tta mean {summary['tta_acc_mean']*100:.2f}% | "
            f"int16 mean {summary['int16_acc_mean']*100:.2f}%"
            + (f" | committee {committee_acc*100:.2f}% ({committee_members}m)"
               if committee_acc is not None else "")
        )
    else:
        print("\nv17 summary: no completed seeds")
    print(f"written: {args.output_dir / 'aggregate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
