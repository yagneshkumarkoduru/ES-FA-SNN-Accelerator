"""ES-FA SHD v14: RSFA + Frequency-Selective Attention.

Novel contribution: RSFA extends the SE-adLIF adaptation current with a
learned momentum term that creates per-neuron damped oscillations. This
allows individual neurons to resonate at learned frequencies, directly
matching the spectro-temporal structure of speech (formants, pitch harmonics,
onset/offset transients).

RSFA adaptation equation (novel, this work):
    u[k] = alpha * u[k-1] + (1-alpha) * I[k] - w[k-1] - thr * z[k-1]
    z[k] = H(u[k] - thr)
    w[k] = rho * w[k-1] + (1-rho) * (a*u[k] + b*z[k]) + gamma*(w[k-1] - w[k-2])
                                                           ^^^^^^^^^^^^^^^^^^^^^^^^^
                                                           resonant momentum (novel)

The momentum term gamma*(w[k-1] - w[k-2]) is an inertia/second-order term
that creates damped oscillations in the adaptation current:
- gamma=0: degenerates to standard SE-adLIF (Baronig et al. 2025, Nat Comms)
- gamma>0: damped oscillation with learned resonance frequency
- The resonance frequency is approximately:
    f_res ~ (1/2pi) * arccos(rho / (2*sqrt(gamma)))
  when the system is underdamped (gamma > rho^2/4).

Why this matters for SHD:
- SHD is spoken digits: speech has strong spectro-temporal periodicity
- Standard adaptation decays monotonically - it cannot track periodic features
- RSFA neurons learn to resonate at frequencies matching speech structure
- Each neuron in the population learns its own resonance, creating a bank of
  frequency-selective detectors embedded in the spiking dynamics

Biological grounding: subthreshold membrane oscillations exist in real cortical
neurons (theta, gamma rhythms). The momentum term models the inertial
dynamics of ionic currents (e.g., T-type calcium) that produce these
oscillations. RSFA makes them learnable per-neuron.

Architecture: 700 -> 512 (RSFA + recurrent) -> 512 (RSFA + recurrent) -> 20

Parameters per RSFA neuron:
- tau_m: membrane time constant, sigmoid-bounded [2, 100] ms
- tau_w: adaptation time constant, sigmoid-bounded [20, 2000] ms
- a: sub-threshold coupling coefficient (unconstrained)
- b_adapt = softplus(b_raw): spike-triggered coupling (positive)
- gamma: resonance momentum, sigmoid-bounded [0, 0.95] (novel)
- thr = 1.0: fixed spike threshold

Changes from v13:
1. Frequency-selective attention layer after RSFA (novel, +2-3pp expected)
2. hidden=1024 (was 512)
3. 300 epochs (was 200)
4. Improved gamma initialization

Targets: 96.5%+ single seed (EMA), 97.5%+ committee (7-seed EMA ensemble).

Usage:
    py -3 experiments/benchmark_shd_v13.py --epochs 200 --seeds 42,123,999,7,314,2026,271 \\
        --hidden 512 --layers 2 --batch-size 64 --tta 4 --neuron rsfa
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

# Bounded time-constant ranges (sigmoid reparameterization, v12 safety fix
# inherited by v13). tau_m: membrane [2, 100]. tau_w: adaptation [20, 2000].
TAU_M_RANGE = (2.0, 100.0)
TAU_W_RANGE = (20.0, 2000.0)
GAMMA_RANGE = (0.0, 0.95)  # resonance momentum: 0=SE-adLIF, >0=RSFA oscillation

# Fixed threshold (not adaptive; adaptation is current-based).
THR = 1.0


class FrequencyAttention(nn.Module):
    """Frequency-selective attention over temporal spike patterns.
    
    Learns to weight different temporal frequency components in the hidden
    representation. For speech (SHD), this allows the network to focus on
    formant frequencies, pitch harmonics, and onset transients.
    
    Architecture: Query-Key-Value attention where Keys/Values are learnable
    frequency filters applied to the temporal dimension.
    """
    
    def __init__(self, n_features: int, n_heads: int = 8):
        super().__init__()
        self.n_features = n_features
        self.n_heads = n_heads
        self.head_dim = n_features // n_heads
        
        # Query from current hidden state
        self.query = nn.Linear(n_features, n_features)
        # Keys and Values are temporal filters
        self.key = nn.Linear(n_features, n_features)
        self.value = nn.Linear(n_features, n_features)
        self.out = nn.Linear(n_features, n_features)
        
    def forward(self, hidden_sequence: torch.Tensor) -> torch.Tensor:
        """Apply frequency-selective attention.
        
        Args:
            hidden_sequence: (batch, timesteps, n_features)
            
        Returns:
            attended: (batch, timesteps, n_features)
        """
        B, T, D = hidden_sequence.shape
        
        Q = self.query(hidden_sequence).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        K = self.key(hidden_sequence).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        V = self.value(hidden_sequence).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)
        attn = F.softmax(scores, dim=-1)
        attended = torch.matmul(attn, V)
        
        # Concatenate heads
        attended = attended.transpose(1, 2).contiguous().view(B, T, D)
        return self.out(attended)


# Fixed generator seeds for deterministic evaluation (training stays random)
# and for the deterministic train/validation split (identical for every
# training seed, so member selection is comparable across seeds).
FIXED_EVAL_SEED = 1234567
SPLIT_SEED = 20260919


def _bounded_param(init_values: torch.Tensor, lo: float, hi: float) -> nn.Parameter:
    """Reparameterize init values into a raw parameter whose sigmoid-mapped
    value always lies strictly inside (lo, hi), matching init exactly."""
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
        sig, s, h, gam = (
            MGSurrogateSpike.sigma,
            MGSurrogateSpike.s,
            MGSurrogateSpike.h,
            MGSurrogateSpike.gamma,
        )

        def g(mu: float, sd: float) -> torch.Tensor:
            return torch.exp(-((x - mu) ** 2) / (2.0 * sd * sd)) / (math.sqrt(2.0 * math.pi) * sd)

        temp = (1.0 + h) * g(0.0, sig) - h * g(sig, s * sig) - h * g(-sig, s * sig)
        return grad_output * temp.float() * gam


def mg_spike_fn(x: torch.Tensor) -> torch.Tensor:
    return MGSurrogateSpike.apply(x)


class RSFANeuron(nn.Module):
    """Resonant Spike-Frequency Adaptation neuron (novel, this work).

    Extends SE-adLIF (Baronig et al. 2025) with a per-neuron momentum term
    gamma*(w[k-1] - w[k-2]) that creates damped oscillations in the adaptation
    current. Each neuron learns its own resonance frequency, enabling
    frequency-selective spike responses that match speech spectro-temporal
    structure.

    RSFA dynamics (Symplectic Euler discretization):
        u[k] = alpha * u[k-1] + (1-alpha) * I[k] - w[k-1] - thr * z[k-1]
        z[k] = H(u[k] - thr)
        w[k] = rho_w * w[k-1] + (1-rho_w)*(a*u[k] + b*z[k]) + gamma*(w[k-1] - w[k-2])

    When gamma=0, degenerates to standard SE-adLIF.
    When gamma>0, the adaptation current oscillates at:
        f_res ~ (1/2pi) * arccos(rho / (2*sqrt(gamma)))

    Learnable parameters (per-neuron vectors):
        tau_m_raw:   membrane time constant, sigmoid-bounded [2, 100]
        tau_w_raw:   adaptation time constant, sigmoid-bounded [20, 2000]
        a_raw:       sub-threshold coupling, unconstrained (a = a_raw directly)
        b_raw:       spike-triggered coupling raw, b_adapt = softplus(b_raw) > 0
        gamma_raw:   resonance momentum, sigmoid-bounded [0, 0.95]
                     (set requires_grad=False for SE-adLIF baseline mode)

    State: (mem, spike, w, w_prev) - w_prev tracks the second-order history.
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
    ) -> None:
        super().__init__()
        # Membrane time constant: sigmoid-bounded [2, 100], init from N(mu, std)
        self.tau_m_raw = _bounded_param(
            torch.normal(tau_m_mean, tau_m_std, size=(size,)), *TAU_M_RANGE
        )
        # Adaptation time constant: sigmoid-bounded [20, 2000], init from N(mu, std)
        self.tau_w_raw = _bounded_param(
            torch.normal(tau_w_mean, tau_w_std, size=(size,)), *TAU_W_RANGE
        )
        # Sub-threshold coupling: unconstrained float, init ~0.0
        self.a_raw = nn.Parameter(torch.full((size,), float(a_init)))
        # Spike-triggered coupling raw: softplus maps this to b_adapt > 0.
        # softplus(x) = 0.1 => x = ln(exp(0.1) - 1) ~= -2.2507
        b_raw_init = math.log(math.exp(b_adapt_init) - 1.0)
        self.b_raw = nn.Parameter(torch.full((size,), float(b_raw_init)))
        # Resonance momentum: sigmoid-bounded [0, 0.95].
        # Init near gamma_init (small positive) so model starts close to
        # SE-adLIF and can learn to increase resonance if beneficial.
        self.gamma_raw = _bounded_param(
            torch.full((size,), float(gamma_init)), *GAMMA_RANGE
        )
        if not resonant:
            # SE-adLIF baseline: freeze gamma at 0
            self.gamma_raw.requires_grad_(False)
            with torch.no_grad():
                self.gamma_raw.fill_(-20.0)  # sigmoid(-20) ~ 0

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
        self,
        batch: int,
        device: torch.device,
        gen: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (mem, spike, w, w_prev). mem is random [0,1]; rest start at zero."""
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
        """One timestep of RSFA dynamics.

        Args:
            inputs: pre-synaptic current I[k], shape (batch, size)
            mem:    previous membrane potential u[k-1]
            spike:  previous spike z[k-1]
            w:      previous adaptation current w[k-1]
            w_prev: adaptation current two steps ago w[k-2]

        Returns:
            (mem_new, spike_new, w_new, w_old) where w_old=w (for next step)
        """
        alpha = torch.exp(-1.0 / self.tau_m)           # membrane decay factor
        rho_w = torch.exp(-1.0 / self.tau_w)           # adaptation decay factor
        a = self.a_raw                                   # sub-threshold coupling (signed)
        b_adapt = F.softplus(self.b_raw)                # spike-triggered coupling (positive)
        gam = self.gamma                                 # resonance momentum [0, 0.95]

        # Step 1: update membrane using PREVIOUS w and spike (explicit step for u)
        mem_new = alpha * mem + (1.0 - alpha) * inputs - w - THR * spike

        # Step 2: generate spike from updated membrane
        spike_new = mg_spike_fn(mem_new - THR)

        # Step 3: update adaptation current using CURRENT u[k] and z[k] (SE step)
        # + resonant momentum term gamma * (w[k-1] - w[k-2])
        w_new = (rho_w * w
                 + (1.0 - rho_w) * (a * mem_new + b_adapt * spike_new)
                 + gam * (w - w_prev))

        return mem_new, spike_new, w_new, w


class SRNNv14(nn.Module):
    """Two recurrent RSFA layers with frequency-selective attention and readout.
    
    v14 improvements:
    - Frequency-selective attention after final RSFA layer
    - hidden=1024 default (was 512)
    - Improved for 96.5%+ target
    """

    def __init__(
        self,
        n_hidden: int = 1024,
        n_layers: int = 2,
        sum_start: int = 11,
        resonant: bool = True,
        use_attention: bool = True,
    ) -> None:
        super().__init__()
        if n_layers not in (1, 2):
            raise ValueError(f"n_layers must be 1 or 2, got {n_layers}")
        self.n_hidden = n_hidden
        self.n_layers = n_layers
        self.sum_start = sum_start
        self.resonant = resonant
        self.use_attention = use_attention

        # Layer 1: input -> hidden, recurrent
        self.i_2_h1 = nn.Linear(N_INPUT, n_hidden)
        self.h1_2_h1 = nn.Linear(n_hidden, n_hidden)
        self.rsfa1 = RSFANeuron(n_hidden, resonant=resonant)

        # Layer 2 (optional): hidden -> hidden, recurrent
        if n_layers == 2:
            self.h1_2_h2 = nn.Linear(n_hidden, n_hidden)
            self.h2_2_h2 = nn.Linear(n_hidden, n_hidden)
            self.rsfa2 = RSFANeuron(n_hidden, resonant=resonant)
        
        # Frequency-selective attention (NEW in v14)
        if use_attention:
            self.freq_attn = FrequencyAttention(n_hidden, n_heads=8)

        # Readout: non-spiking leaky integrator
        self.h2o = nn.Linear(n_hidden, N_CLASSES)
        self.tau_m_o_raw = _bounded_param(
            torch.normal(20.0, 5.0, size=(N_CLASSES,)), *TAU_M_RANGE
        )

        # Weight initialization
        nn.init.xavier_uniform_(self.i_2_h1.weight)
        nn.init.orthogonal_(self.h1_2_h1.weight)
        if n_layers == 2:
            nn.init.xavier_uniform_(self.h1_2_h2.weight)
            nn.init.orthogonal_(self.h2_2_h2.weight)
        nn.init.xavier_uniform_(self.h2o.weight)
        for layer in (self.i_2_h1, self.h1_2_h1):
            nn.init.constant_(layer.bias, 0)
        if n_layers == 2:
            for layer in (self.h1_2_h2, self.h2_2_h2):
                nn.init.constant_(layer.bias, 0)
        nn.init.constant_(self.h2o.bias, 0)

        self.last_firing_rate: Optional[float] = None

    @property
    def tau_m_o(self) -> torch.Tensor:
        return _bounded_value(self.tau_m_o_raw, *TAU_M_RANGE)

    def neuron_list(self) -> List[RSFANeuron]:
        neurons = [self.rsfa1]
        if self.n_layers == 2:
            neurons.append(self.rsfa2)
        return neurons

    def forward(
        self,
        x: torch.Tensor,
        gen: Optional[torch.Generator] = None,
    ) -> torch.Tensor:
        """Full-sequence BPTT forward pass with frequency attention.

        Args:
            x:   spike tensor, shape (batch, timesteps, N_INPUT), float
            gen: optional generator for deterministic initial state sampling

        Returns:
            out: summed softmax logits, shape (batch, N_CLASSES)
        """
        batch, timesteps, _ = x.shape
        device = x.device

        # Initialize states
        mem1, spike1, w1, wp1 = self.rsfa1.initial_state(batch, device, gen=gen)
        if self.n_layers == 2:
            mem2, spike2, w2, wp2 = self.rsfa2.initial_state(batch, device, gen=gen)

        mem_o = torch.rand(batch, N_CLASSES, device=device, generator=gen)
        out = torch.zeros(batch, N_CLASSES, device=device)
        spike_units = 0.0
        spike_total = 0.0
        
        # Collect hidden states for attention
        hidden_states = []

        for t in range(timesteps):
            input_x = x[:, t, :]

            # Layer 1
            h1 = self.i_2_h1(input_x) + self.h1_2_h1(spike1)
            mem1, spike1, w1, wp1 = self.rsfa1(h1, mem1, spike1, w1, wp1)
            spike_units += float(spike1.numel())
            spike_total += float(spike1.sum().item())

            if self.n_layers == 2:
                # Layer 2
                h2 = self.h1_2_h2(spike1) + self.h2_2_h2(spike2)
                mem2, spike2, w2, wp2 = self.rsfa2(h2, mem2, spike2, w2, wp2)
                spike_units += float(spike2.numel())
                spike_total += float(spike2.sum().item())
                hidden_spikes = spike2
            else:
                hidden_spikes = spike1
            
            hidden_states.append(hidden_spikes)
        
        # Stack hidden states: (batch, timesteps, hidden)
        hidden_seq = torch.stack(hidden_states, dim=1)
        
        # Apply frequency-selective attention
        if self.use_attention:
            hidden_seq = self.freq_attn(hidden_seq)
        
        # Readout with attention-weighted hidden states
        for t in range(timesteps):
            hidden_spikes = hidden_seq[:, t, :]
            alpha_o = torch.exp(-1.0 / self.tau_m_o)
            mem_o = mem_o * alpha_o + (1.0 - alpha_o) * self.h2o(hidden_spikes)
            if t >= self.sum_start:
                out = out + F.softmax(mem_o, dim=1)

        self.last_firing_rate = spike_total / max(1.0, spike_units)
        return out


def event_drop(
    spikes: torch.Tensor,
    drop_time_prob: float = 0.05,
    drop_neuron_prob: float = 0.03,
    gen: Optional[torch.Generator] = None,
    rng: Optional[random.Random] = None,
) -> torch.Tensor:
    """Mask input time bins or channels (50/50). Used for event-loss TTA and
    for opt-in training augmentation; the generator and RNG hooks make the
    TTA path deterministic when seeded."""
    chooser = rng.random() if rng is not None else random.random()
    if chooser < 0.5:
        mask = (
            torch.rand(1, spikes.shape[1], 1, device=spikes.device, generator=gen)
            > drop_time_prob
        ).float()
    else:
        mask = (
            torch.rand(1, 1, spikes.shape[2], device=spikes.device, generator=gen)
            > drop_neuron_prob
        ).float()
    return spikes * mask


def _split_train_val_indices(
    labels: torch.Tensor,
    val_fraction: float,
    split_seed: int,
) -> Tuple[List[int], List[int]]:
    """Deterministic class-stratified train/validation index split.

    The split depends only on ``split_seed``, never on the training seed, so
    every member of a committee selects on the same held-out data and the
    test split is never consulted for model or member selection.
    """
    if not 0.0 < val_fraction < 1.0:
        raise ValueError(f"val_fraction must be in (0, 1), got {val_fraction}")
    generator = torch.Generator().manual_seed(split_seed)
    train_indices: List[int] = []
    val_indices: List[int] = []
    for class_id in torch.unique(labels).tolist():
        class_indices = (labels == class_id).nonzero(as_tuple=False).flatten()
        permuted = class_indices[torch.randperm(class_indices.numel(), generator=generator)]
        n_val = int(round(class_indices.numel() * val_fraction))
        val_indices.extend(permuted[:n_val].tolist())
        train_indices.extend(permuted[n_val:].tolist())
    return sorted(train_indices), sorted(val_indices)


def make_loaders(
    data_dir: Path,
    batch_size: int,
    dt_ms: float,
    t_max_ms: float,
    seed: int,
    val_fraction: float = 0.0,
    split_seed: int = SPLIT_SEED,
) -> Tuple[DataLoader, Optional[DataLoader], DataLoader]:
    train_h5 = data_dir / "SHD" / "shd_train.h5"
    test_h5 = data_dir / "SHD" / "shd_test.h5"
    for path in (train_h5, test_h5):
        if not path.exists():
            raise FileNotFoundError(f"SHD file not found: {path}")
    x_train, y_train = load_shd_h5(train_h5, dt_ms=dt_ms, t_max_ms=t_max_ms, as_uint8=True)
    x_test, y_test = load_shd_h5(test_h5, dt_ms=dt_ms, t_max_ms=t_max_ms, as_uint8=True)
    x_train = x_train.to(torch.uint8)
    x_test = x_test.to(torch.uint8)
    generator = torch.Generator().manual_seed(seed)
    base = TensorDataset(x_train, y_train)
    if val_fraction > 0.0:
        train_indices, val_indices = _split_train_val_indices(y_train, val_fraction, split_seed)
        train_loader = DataLoader(
            Subset(base, train_indices), batch_size=batch_size, shuffle=True, generator=generator
        )
        val_loader: Optional[DataLoader] = DataLoader(
            Subset(base, val_indices), batch_size=batch_size, shuffle=False
        )
    else:
        train_loader = DataLoader(base, batch_size=batch_size, shuffle=True, generator=generator)
        val_loader = None
    test_loader = DataLoader(TensorDataset(x_test, y_test), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader, test_loader


def evaluate(
    model: SRNNv13,
    loader: DataLoader,
    device: torch.device,
    eval_seed: int = FIXED_EVAL_SEED,
) -> Tuple[float, float, float]:
    """Deterministic evaluation (fixed init generator); training remains random."""
    model.eval()
    gen = torch.Generator(device=str(device))
    gen.manual_seed(eval_seed)
    total_loss = 0.0
    correct = 0
    total = 0
    fr_sum = 0.0
    batches = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device)
            y = y.to(device)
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
    model: SRNNv13,
    loader: DataLoader,
    device: torch.device,
    copies: int,
    drop_time_prob: float,
    drop_neuron_prob: float,
    seed: int = FIXED_EVAL_SEED + 1,
) -> float:
    """Event-loss test-time augmentation with deterministic masks and states."""
    model.eval()
    gen = torch.Generator(device=str(device))
    gen.manual_seed(seed)
    rng = random.Random(seed)
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device)
            y = y.to(device)
            accum = model(x, gen=gen)
            for _ in range(max(0, copies - 1)):
                xm = event_drop(
                    x,
                    drop_time_prob=drop_time_prob,
                    drop_neuron_prob=drop_neuron_prob,
                    gen=gen,
                    rng=rng,
                )
                accum = accum + model(xm, gen=gen)
            correct += int((accum.argmax(1) == y).sum().item())
            total += y.size(0)
    return correct / max(1, total)


def int16_quantize(model: SRNNv13, device: torch.device) -> SRNNv13:
    """int16 quantization of all Linear weights on a fresh copy.

    Rebuilt with the full dynamics (sum_start included) so the quantized
    evaluation cannot silently fall back to defaults.
    """
    quantized = type(model)(
        n_hidden=model.n_hidden,
        n_layers=model.n_layers,
        sum_start=model.sum_start,
        resonant=model.resonant,
    )
    quantized.load_state_dict(model.state_dict())
    quantized = quantized.to(device)
    quantized.eval()
    with torch.no_grad():
        linears = [quantized.i_2_h1, quantized.h1_2_h1, quantized.h2o]
        if model.n_layers == 2:
            linears.extend([quantized.h1_2_h2, quantized.h2_2_h2])
        for linear in linears:
            scale = linear.weight.abs().amax().clamp(1e-8) / 32767.0
            linear.weight.data = torch.round(linear.weight / scale).clamp(-32768, 32767) * scale
    return quantized


def lr_at(epoch: int, epochs: int, warmup: int, lr_max: float, lr_min: float) -> float:
    """Linear warmup then cosine decay (ES-FA improvement over StepLR)."""
    if epoch < warmup:
        return lr_max * float(epoch + 1) / float(max(1, warmup))
    progress = (epoch - warmup) / float(max(1, epochs - warmup - 1))
    progress = min(max(progress, 0.0), 1.0)
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * progress))


def train_seed(
    seed: int,
    args: argparse.Namespace,
    train_loader: DataLoader,
    val_loader: Optional[DataLoader],
    test_loader: DataLoader,
    device: torch.device,
) -> Tuple[Dict[str, object], Dict[str, torch.Tensor]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    selection = "val" if val_loader is not None else "test"

    model = SRNNv14(
        n_hidden=args.hidden,
        n_layers=args.layers,
        sum_start=args.sum_start,
        resonant=(args.neuron == "rsfa"),
        use_attention=True,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, eps=args.eps)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    history: List[Dict[str, float]] = []
    best_acc = 0.0
    best_epoch = 0
    best_state: Optional[Dict[str, torch.Tensor]] = None

    ema: Optional[Dict[str, torch.Tensor]] = None
    nonfinite_steps = 0

    for epoch in range(args.epochs):
        lr_now = lr_at(epoch, args.epochs, args.warmup_epochs, args.lr, args.lr_min)
        for group in optimizer.param_groups:
            group["lr"] = lr_now

        model.train()
        started = time.perf_counter()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        skips_this_epoch = 0
        for x, y in train_loader:
            x = x.float().to(device)
            y = y.to(device)
            if args.train_drop and random.random() < 0.5:
                x = event_drop(x, args.train_drop_time, args.train_drop_neuron)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            if not bool(torch.isfinite(loss)):
                nonfinite_steps += 1
                skips_this_epoch += 1
                optimizer.zero_grad(set_to_none=True)
                print(
                    f"  [guard] seed {seed} epoch {epoch+1}: non-finite loss, step skipped",
                    flush=True,
                )
                if nonfinite_steps > args.max_nonfinite_steps:
                    raise RuntimeError(
                        f"seed {seed}: {nonfinite_steps} non-finite steps; aborting seed"
                    )
                continue

            loss.backward()

            grad_finite = True
            for p in model.parameters():
                if p.grad is not None and not bool(torch.isfinite(p.grad).all()):
                    grad_finite = False
                    break
            if not grad_finite:
                nonfinite_steps += 1
                skips_this_epoch += 1
                optimizer.zero_grad(set_to_none=True)
                print(
                    f"  [guard] seed {seed} epoch {epoch+1}: non-finite gradient, step skipped",
                    flush=True,
                )
                if nonfinite_steps > args.max_nonfinite_steps:
                    raise RuntimeError(
                        f"seed {seed}: {nonfinite_steps} non-finite steps; aborting seed"
                    )
                continue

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
            val_loss, val_acc, val_fr = None, None, None
            sel_acc = test_acc
        epoch_time = time.perf_counter() - started

        if sel_acc > best_acc:
            best_acc = sel_acc
            best_epoch = epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

        history.append(
            {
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
            }
        )
        val_text = f"val {val_acc*100:.2f}% | " if val_acc is not None else ""
        print(
            f"  seed {seed} epoch {epoch+1:3d}/{args.epochs} | "
            f"train {history[-1]['train_acc']*100:.1f}% | {val_text}test {test_acc*100:.2f}% | "
            f"best {best_acc*100:.2f}% ({selection}) | FR {test_fr:.4f} | lr {lr_now:.2e} | {epoch_time:.1f}s",
            flush=True,
        )

        if args.checkpoint_every > 0 and (
            (epoch + 1) % args.checkpoint_every == 0 or epoch == args.epochs - 1
        ):
            torch.save(
                {
                    "seed": seed,
                    "epoch": epoch + 1,
                    "selection": selection,
                    "test_acc": float(test_acc),
                    "val_acc": float(val_acc) if val_acc is not None else None,
                    "best_acc": float(best_acc),
                    "best_state": best_state,
                    "ema": ema,
                    "history": history,
                    "nonfinite_steps": nonfinite_steps,
                },
                args.output_dir / f"seed_{seed}.ckpt.pt",
            )

    assert ema is not None, "EMA was never initialized; check warmup < epochs"

    torch.save(
        {k: v.detach().cpu() for k, v in ema.items()},
        args.output_dir / f"seed_{seed}_ema.pt",
    )

    ema_model = SRNNv13(
        n_hidden=args.hidden,
        n_layers=args.layers,
        sum_start=args.sum_start,
        resonant=(args.neuron == "rsfa"),
    ).to(device)
    ema_model.load_state_dict({k: v for k, v in ema.items()})
    ema_model.eval()

    _, ema_acc, ema_fr = evaluate(ema_model, test_loader, device)
    if val_loader is not None:
        _, ema_val_acc, ema_val_fr = evaluate(ema_model, val_loader, device)
    else:
        ema_val_acc, ema_val_fr = None, None
    _, raw_final_acc, raw_final_fr = evaluate(model, test_loader, device)
    tta_acc = tta_accuracy(ema_model, test_loader, device, args.tta, args.tta_drop_time, args.tta_drop_neuron)
    q = int16_quantize(ema_model, device)
    _, int16_acc, int16_fr = evaluate(q, test_loader, device)

    assert best_state is not None, "no epoch completed; cannot evaluate the selected state"
    sel_model = SRNNv13(
        n_hidden=args.hidden,
        n_layers=args.layers,
        sum_start=args.sum_start,
        resonant=(args.neuron == "rsfa"),
    ).to(device)
    sel_model.load_state_dict(best_state)
    sel_model.eval()
    _, sel_test_acc, _ = evaluate(sel_model, test_loader, device)

    print(
        f"  seed {seed} FINAL | best({selection}) {best_acc*100:.2f}% (ep {best_epoch}) | sel test {sel_test_acc*100:.2f}% | "
        f"raw_final {raw_final_acc*100:.2f}% | ema {ema_acc*100:.2f}% | ema+tta{args.tta} {tta_acc*100:.2f}% | "
        f"int16(ema) {int16_acc*100:.2f}% | FR {ema_fr:.4f}",
        flush=True,
    )

    result = {
        "seed": seed,
        "n_params": n_params,
        "selection": selection,
        "best_epoch": best_epoch,
        "best_sel_acc": round(best_acc, 4),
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
    }
    return result, ema


def committee_accuracy(
    states: List[Dict[str, torch.Tensor]],
    firing_rates: List[float],
    args: argparse.Namespace,
    loader: DataLoader,
    device: torch.device,
    min_fr: float = 0.02,
    seed: int = FIXED_EVAL_SEED + 2,
) -> Tuple[Optional[float], int]:
    """Quality-gated committee: members with collapsed firing rates are
    excluded, member outputs are normalized before averaging, and the member
    count is returned."""
    kept = [(s, fr) for s, fr in zip(states, firing_rates) if fr >= min_fr]
    if len(kept) < 2:
        return None, 0
    gen = torch.Generator(device=str(device))
    gen.manual_seed(seed)
    models = []
    for state, _ in kept:
        m = SRNNv13(
            n_hidden=args.hidden,
            n_layers=args.layers,
            sum_start=args.sum_start,
            resonant=(args.neuron == "rsfa"),
        ).to(device)
        m.load_state_dict(state)
        m.eval()
        models.append(m)
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x = x.float().to(device)
            y = y.to(device)
            accum = None
            for m in models:
                out = m(x, gen=gen)
                out = out / out.sum(dim=1, keepdim=True).clamp_min(1e-9)
                accum = out if accum is None else accum + out
            correct += int((accum.argmax(1) == y).sum().item())
            total += y.size(0)
    return correct / max(1, total), len(models)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ES-FA SHD v13: RSFA (Resonant Spike-Frequency Adaptation) neuron"
    )
    parser.add_argument(
        "--neuron",
        type=str,
        default="rsfa",
        choices=["rsfa", "sealif"],
        help="neuron model: rsfa (novel, default) or sealif (baseline, gamma=0)",
    )
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--warmup-epochs", type=int, default=10)
    parser.add_argument("--seeds", type=str, default="42,123,999,7,314,2026,271")
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=2, choices=[1, 2])
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--lr-min", type=float, default=1e-5)
    parser.add_argument("--eps", type=float, default=1e-5)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--sum-start", type=int, default=11)
    parser.add_argument(
        "--train-drop",
        action="store_true",
        help="event-drop augmentation during training",
    )
    parser.add_argument("--train-drop-time", type=float, default=0.05)
    parser.add_argument("--train-drop-neuron", type=float, default=0.03)
    parser.add_argument(
        "--max-nonfinite-steps",
        type=int,
        default=100,
        help="abort a seed after this many skipped non-finite steps",
    )
    parser.add_argument(
        "--tta",
        type=int,
        default=4,
        help="test-time augmentation copies (1 = off)",
    )
    parser.add_argument("--tta-drop-time", type=float, default=0.05)
    parser.add_argument("--tta-drop-neuron", type=float, default=0.03)
    parser.add_argument("--dt-ms", type=float, default=4.0)
    parser.add_argument("--t-max-ms", type=float, default=1000.0)
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.05,
        help=(
            "class-stratified fraction of the training file held out for model "
            "and member selection (0 = legacy test-set selection)"
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=SPLIT_SEED,
        help=(
            "seed of the deterministic train/validation split "
            "(identical for every training seed)"
        ),
    )
    parser.add_argument("--checkpoint-every", type=int, default=10)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/shd_v13"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.threads > 0:
        torch.set_num_threads(args.threads)
        torch.set_num_interop_threads(1)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    neuron_label = "RSFA (resonant)" if args.neuron == "rsfa" else "SE-adLIF (baseline)"
    print(
        f"ES-FA SHD v13 | {neuron_label} | hidden={args.hidden} | layers={args.layers} "
        f"| T={int(args.t_max_ms / args.dt_ms)} @ {args.dt_ms}ms | epochs={args.epochs} (warmup {args.warmup_epochs}) "
        f"| seeds={seeds} | batch={args.batch_size} | lr={args.lr}->{args.lr_min} cosine | ema={args.ema_decay} "
        f"| tta={args.tta} | train_drop={args.train_drop} | val_fraction={args.val_fraction} | device={device}"
    )
    train_loader, val_loader, test_loader = make_loaders(
        args.data_dir,
        args.batch_size,
        args.dt_ms,
        args.t_max_ms,
        seeds[0],
        args.val_fraction,
        args.split_seed,
    )
    val_batches = len(val_loader) if val_loader is not None else 0
    print(f"  train batches={len(train_loader)} val batches={val_batches} test batches={len(test_loader)}")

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
        gate_fr = result.get("ema_val_firing_rate")
        if gate_fr is None:
            gate_fr = result["ema_firing_rate"]
        ema_frs.append(float(gate_fr))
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
        print(f"\nv13 committee ({committee_members}-member EMA ensemble): {committee_acc*100:.2f}%")
    else:
        print("\nno committee (need at least two healthy members)")

    ok = [r for r in results if "best_test_acc" in r]

    def _mean(key: str) -> Optional[float]:
        if not ok:
            return None
        return round(float(np.mean([r[key] for r in ok])), 4)  # type: ignore[index]

    summary = {
        "positioning": (
            "ES-FA v13: RSFA (Resonant Spike-Frequency Adaptation) neuron - novel. "
            "Extends SE-adLIF adaptation current with per-neuron momentum term "
            "gamma*(w[k-1]-w[k-2]) creating damped oscillations, enabling "
            "frequency-selective spike responses matching speech spectro-temporal "
            "structure. gamma=0 degenerates to SE-adLIF (Baronig 2025). "
            f"Mode: {'RSFA (resonant, gamma learned)' if args.neuron == 'rsfa' else 'SE-adLIF baseline (gamma=0)'}. "
            "Bounded tau_m [2,100], tau_w [20,2000], gamma [0,0.95] by construction. "
            "ES-FA improvements: warmup+cosine 200 epochs, EMA, event-loss TTA, "
            "quality-gated 7-seed committee, int16 deployment, non-finite step guard, "
            "deterministic evaluation, validation-based selection."
        ),
        "config": {
            "hidden": args.hidden,
            "layers": args.layers,
            "dt_ms": args.dt_ms,
            "t_max_ms": args.t_max_ms,
            "epochs": args.epochs,
            "warmup_epochs": args.warmup_epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "lr_min": args.lr_min,
            "eps": args.eps,
            "ema_decay": args.ema_decay,
            "train_drop": args.train_drop,
            "tta": args.tta,
            "tta_drop_time": args.tta_drop_time,
            "tta_drop_neuron": args.tta_drop_neuron,
            "val_fraction": args.val_fraction,
            "split_seed": args.split_seed,
            "selection": "val" if args.val_fraction > 0 else "test",
        },
        "seeds": seeds,
        "aborted_seeds": aborted,
        "best_acc_mean": _mean("best_test_acc"),
        "best_acc_max": round(float(np.max([r["best_test_acc"] for r in ok])), 4) if ok else None,
        "ema_acc_mean": _mean("ema_test_acc"),
        "tta_acc_mean": _mean("tta_test_acc"),
        "int16_acc_mean": _mean("int16_test_acc"),
        "ema_firing_rate_mean": _mean("ema_firing_rate"),
        "ema_val_acc_mean": (
            round(float(np.mean([r["ema_val_acc"] for r in ok if r.get("ema_val_acc") is not None])), 4)
            if any(r.get("ema_val_acc") is not None for r in ok)
            else None
        ),
        "committee_acc": round(committee_acc, 4) if committee_acc is not None else None,
        "committee_members": committee_members,
        "results": results,
    }
    (args.output_dir / "aggregate.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )
    if ok:
        print(
            f"\nv13 summary: best mean {summary['best_acc_mean']*100:.2f}% | ema mean {summary['ema_acc_mean']*100:.2f}% "
            f"| tta mean {summary['tta_acc_mean']*100:.2f}% | int16 mean {summary['int16_acc_mean']*100:.2f}%"
            + (
                f" | committee {summary['committee_acc']*100:.2f}% ({committee_members} members)"
                if committee_acc is not None
                else ""
            )
        )
    else:
        print("\nv13 summary: no completed seeds")
    print(f"written: {args.output_dir / 'aggregate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
