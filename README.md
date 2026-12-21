# ES-FA: Parameterizable Event-Driven Spiking Neural Network Accelerator with On-Chip STDP Learning for Edge Physical Intelligence

[![CI](https://github.com/yagneshkumarkoduru/ES-FA-SNN-Accelerator/actions/workflows/ci.yml/badge.svg)](https://github.com/yagneshkumarkoduru/ES-FA-SNN-Accelerator/actions)
[![Target](https://img.shields.io/badge/Architecture-Generic%20ASIC%20%7C%20Multi--FPGA-blue.svg)](#3-implementation-versions-architecture)
[![Synthesizable RTL](https://img.shields.io/badge/Synthesizable%20RTL-Verilog-059669.svg)](implementations/v1_synthesizable_rtl_verilog/)
[![C99 Engine](https://img.shields.io/badge/C99-Cycle--Accurate%20Engine-d97706.svg)](implementations/v2_c99_cycle_accurate_engine/)
[![.NET 9 HAL & SD-FA](https://img.shields.io/badge/.NET%209-HAL%20%26%20SD--FlashAttention-512bd4.svg)](implementations/v3_csharp_net9_hal_sd_flashattention/)
[![Theory](https://img.shields.io/badge/Theory-LIF%20%26%20STDP%20Derivations-0284c7.svg)](docs/LIF_DYNAMICS_AND_STDP_THEORY.md)
[![Paper](https://img.shields.io/badge/Preprint-SHD%20speaker--disjoint-7c3aed.svg)](paper/main.pdf)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Author:** [Koduru Yagnesh Kumar](https://github.com/yagneshkumarkoduru)  
**Independent Research**  
**Domain:** Neuromorphic Computing, Hardware-Software Co-Design, Edge AI Acceleration  
**Platform:** Parameterizable Multi-Core ASIC (28nm/7nm standard cell) / vendor-neutral FPGA  

---


> All research branches are merged into `main`: the preprint and large-model results (`paper/`, `results/shd_sota/`), the small integer model (`results/shd_clean_small/`) and the iCE40UP5K core (`hardware/silicon/`, `results/silicon/`).

## 1. Research Overview & Problem Formulation

Edge-deployed physical intelligence systems—such as autonomous micro-drones, quadruped robots, and active prosthetic interfaces—require milliwatt-scale sensory perception and closed-loop control under tight real-time latencies ($<10\text{ ms}$). Conventional deep neural networks (e.g., standard CNNs, MLPs) perform continuous multiply-accumulate (MAC) operations regardless of input signal variation, leading to prohibitive dynamic power consumption and thermal throttling.

**ES-FA (Event-Driven Spiking FPGA/ASIC Accelerator)** resolves this bottleneck via an end-to-end hardware-software co-designed neuromorphic architecture:
1. **Synthesizable RTL**: Parameterizable multi-core array ([`implementations/v1_synthesizable_rtl_verilog/`](implementations/v1_synthesizable_rtl_verilog/)) with 4-stage pipelined LIF PEs, dual-bank BRAM arbitration, and on-chip STDP plasticity.
2. **C99 Cycle-Accurate Engine**: ANSI C99 bit-exact engine ([`implementations/v2_c99_cycle_accurate_engine/`](implementations/v2_c99_cycle_accurate_engine/)) with gate-level toggle energy telemetry ($4.43\text{ pJ/SOP}$ model). The previously cited $59.9\text{ GSOP/s}$ throughput figure is withdrawn pending one reconciled measurement run (see `docs/paper/RESEARCH_PAPER.md` and `EVIDENCE.md`).
3. **.NET 9 HAL & Spike-Driven FlashAttention**: High-throughput driver ([`implementations/v3_csharp_net9_hal_sd_flashattention/`](implementations/v3_csharp_net9_hal_sd_flashattention/)) streaming millions of packets/second with measured sub-microsecond dispatch latency and multiplier-free transformer attention.
4. **Comprehensive Theoretical Derivations**: Complete biophysical and VLSI mathematical proofs in [`docs/LIF_DYNAMICS_AND_STDP_THEORY.md`](docs/LIF_DYNAMICS_AND_STDP_THEORY.md).
5. **Architectural Comparison Guide**: In-depth implementation matrix and benchmark analysis in [`docs/IMPLEMENTATION_VERSIONS.md`](docs/IMPLEMENTATION_VERSIONS.md).
6. **Full Research Paper Manuscript**: IEEE TVLSI / TCAS-I manuscript available in LaTeX ([`docs/paper/ES_FA_SNN_Accelerator_TVLSI.tex`](docs/paper/ES_FA_SNN_Accelerator_TVLSI.tex)) and Markdown ([`docs/paper/RESEARCH_PAPER.md`](docs/paper/RESEARCH_PAPER.md)).

---

## 2. Mathematical Modeling & Training Formulation

```
                     Input Spikes S_j[t]
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│              Banked Synaptic Memory (BRAM)                │
│             W_ij (INT8 Quantized Synapses)                │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼
┌───────────────────────────────────────────────────────────┐
│               4-Stage Pipelined LIF PE                    │
│                                                           │
│  Stage 1: Latch State & Fetch Synapse Weight W_ij         │
│  Stage 2: Discrete Leak & Synaptic Integration:           │
│           V_temp = beta * V[t-1] + sum(W_ij * S_j[t])     │
│  Stage 3: Threshold Evaluation & Hard Reset:              │
│           S_i[t] = 1 if V_temp >= V_th else 0             │
│           V[t]   = V_temp * (1 - S_i[t])                  │
│  Stage 4: Writeback Updated V[t] to Dual-Port BRAM        │
└─────────────────────────────┬─────────────────────────────┘
                              │
                              ▼ Output Spikes S_i[t]
```

### 2.1 Discrete-Time Leaky Integrate-and-Fire (LIF) Dynamics

Each neuron $i$ updates its membrane potential $V_i[t]$ at discrete time step $t$ according to:

$$V_i[t] = \beta V_i[t-1] + \sum_{j=1}^{N_{\text{in}}} W_{ij} S_j[t] - V_{\text{th}} S_i[t]$$

Where:
- $\beta = \exp(-\Delta t / \tau_{\text{mem}}) \in (0, 1)$: Discrete membrane decay factor (configured as fixed-point $Q1.15$ in RTL).
- $W_{ij} \in [-128, 127]$: INT8 quantized synaptic weight from presynaptic neuron $j$.
- $S_j[t] \in \{0, 1\}$: Binary spike event emitted by presynaptic neuron $j$.
- $V_{\text{th}}$: Firing threshold voltage.
- $S_i[t] = \Theta(V_i[t] - V_{\text{th}})$: Heaviside step function emitting an event spike upon threshold crossing.

### 2.2 Surrogate Gradient Backpropagation

Because the Heaviside step $\Theta(\cdot)$ has zero derivative almost everywhere and undefined derivative at $0$, backpropagation through time (BPTT) utilizes a smooth **fast-sigmoid surrogate gradient**:

$$\sigma(x) = \frac{x}{1 + k|x|}, \quad \frac{\partial S}{\partial V} \approx \frac{1}{(1 + k |V - V_{\text{th}}|)^2}$$

Where $k = 25.0$ controls the sharpness of the surrogate derivative during gradient descent.

### 2.3 Multi-Objective Hardware-Aware Loss

To explicitly penalize high dynamic switching power and memory bandwidth saturation, the loss function couples classification cross-entropy with empirical spike frequency and memory access penalties:

$$\mathcal{L} = \mathcal{L}_{\text{task}}(y, \hat{y}) + \lambda_{\text{sparse}} \left( \frac{1}{T \cdot N} \sum_{t=1}^T \sum_{i=1}^N S_i[t] \right) + \lambda_{\text{mem}} \mathcal{E}_{\text{access}}$$

- $\lambda_{\text{sparse}} = 1.0 \times 10^{-4}$: Enforces high temporal sparsity without compromising classification accuracy.
- $\lambda_{\text{mem}} = 5.0 \times 10^{-6}$: Constrains dual-port BRAM concurrent bank conflicts.

---

## 3. Implementation Versions Architecture

The accelerator features three implementation targets providing unified functional equivalence from standard cell ASIC synthesis to cycle-accurate system simulation and low-overhead host bridges. Complete architectural details and benchmark matrices are provided in [`docs/IMPLEMENTATION_VERSIONS.md`](docs/IMPLEMENTATION_VERSIONS.md).

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                       ES-FA IMPLEMENTATION ARCHITECTURE                                │
├─────────────────────────┬─────────────────────────────┬────────────────────────────────┤
│ Synthesizable RTL       │ C99 Cycle-Accurate Engine   │ .NET 9 HAL Driver &            │
│ (Verilog)               │                             │ SD-FlashAttention              │
├─────────────────────────┼─────────────────────────────┼────────────────────────────────┤
│ • 4-stage LIF PE array  │ • Bit-exact fixed-point     │ • Zero-allocation buffer pool  │
│ • Banked BRAM arbiter   │ • Gate toggle energy model  │ • Lock-free concurrent DMA     │
│ • On-chip STDP engine   │ • 4.43 pJ/SOP (model)       │ • Packet streaming + telemetry │
│ • no ASIC energy figure │ • Memory contention counters│ • Multiplier-free attention    │
│ 📁 implementations/v1_  │ 📁 implementations/v2_      │ 📁 implementations/v3_         │
└─────────────────────────┴─────────────────────────────┴────────────────────────────────┘
```

### 3.1 Implementation Matrix

| Implementation | Target Substrate | Algorithmic Formulation | Precision Mode | Primary Performance Metric | Source Code |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Synthesizable RTL** | ASIC (28nm/16nm) & FPGA (vendor-neutral) | 4-Stage Pipelined LIF + STDP Plasticity | INT16 State, INT8 Weight | no ASIC measurement (an earlier 0.42 pJ/SOP, 250 MHz estimate has no ledger entry and is withdrawn); ECP5 routed estimate 132.29 MHz | [`implementations/v1_synthesizable_rtl_verilog/`](implementations/v1_synthesizable_rtl_verilog/) |
| **C99 Cycle-Accurate Engine** | High-Performance Simulation & SIL | Bit-Exact Fixed-Point + BRAM Profiler | INT16 State, INT8 Weight | **$4.43\text{ pJ/SOP}$** (model) | [`implementations/v2_c99_cycle_accurate_engine/`](implementations/v2_c99_cycle_accurate_engine/) |
| **.NET 9 HAL & SD-FlashAttention** | Modern Edge Host & Edge Inference | Lock-free DMA Pipe + SD-FlashAttention | Zero-Alloc Span, Ternary Attention | **$8.97\text{ Mpps}$**, **$55.7\text{ ns}$** dispatch (measured 2026-09-16, host-dependent) | [`implementations/v3_csharp_net9_hal_sd_flashattention/`](implementations/v3_csharp_net9_hal_sd_flashattention/) |

---

## 4. Hardware Microarchitecture & Synthesis

The synthesizable RTL implementation is structured into modular hardware subsystems located under [`implementations/v1_synthesizable_rtl_verilog/`](implementations/v1_synthesizable_rtl_verilog/) and [`hardware/`](hardware/):

| Subsystem | RTL Source File | Microarchitectural Implementation & Invariant |
| :--- | :--- | :--- |
| **Neuron State BRAM** | [`hardware/memory/neuron_bram.v`](hardware/memory/neuron_bram.v) | Dual-port synchronous RAM; Port A serves scheduled state reads; Port B handles PE writebacks. |
| **Synaptic Weight Bank** | [`implementations/v1_synthesizable_rtl_verilog/bram_bank_arbiter.v`](implementations/v1_synthesizable_rtl_verilog/bram_bank_arbiter.v) | 2-bank INT8 memory with fair arbiter resolving concurrent access collisions. |
| **Pipelined LIF PE** | [`implementations/v1_synthesizable_rtl_verilog/lif_pe_core.v`](implementations/v1_synthesizable_rtl_verilog/lif_pe_core.v) | 4-stage fixed-point datapath (`STATE_WIDTH=16`) executing leak, integration, threshold, and reset. |
| **STDP Plasticity Core**| [`implementations/v1_synthesizable_rtl_verilog/stdp_weight_updater.v`](implementations/v1_synthesizable_rtl_verilog/stdp_weight_updater.v) | On-chip synthesizable Hebbian LTP/LTD plasticity engine within $\pm 32$-cycle window. |
| **Spike Router** | [`hardware/routing/spike_router.v`](hardware/routing/spike_router.v) | Filters inactive zero-events and routes active spike payloads to downstream processing queues. |
| **Approx-Priority Queue** | [`hardware/scheduler/event_queue.v`](hardware/scheduler/event_queue.v) | BRAM-backed FIFO with 2-element head timestamp comparator for oldest-first event scheduling. |
| **Top-Level Accelerator** | [`implementations/v1_synthesizable_rtl_verilog/esfa_top_core.v`](implementations/v1_synthesizable_rtl_verilog/esfa_top_core.v) | Integrates router, scheduler, dual-bank BRAM arbiter, PE array, and STDP engine. |

### 4.1 Open-source CAD verification (NEW 2026-09-16)

The RTL core is verified without vendor tools and without a board:
Icarus Verilog simulation **PASS** (pipelined membrane accumulation,
threshold firing through the bank arbiter, and the STDP weight writeback
with the expected weight), Yosys synthesis maps the core to **890 cells**
on ECP5 (LUT4 308, TRELLIS_FF 395), and nextpnr-ecp5 routes it with a
maximum-frequency estimate of **132.29 MHz at a 50 MHz target**.

```powershell
py -3 hardware_validation/open_cad/run_open_cad.py
```

Report: `out/open_cad_report.json`; flow docs:
[`hardware_validation/open_cad/README.md`](hardware_validation/open_cad/README.md).
Boundary: open-source toolchain evidence only (no vendor signoff, no board
measurement, no power measurement).

---

## 5. Quantitative Experimental Results

### 5.1 SHD (Spiking Heidelberg Digits) keyword spotting, speaker-disjoint protocol

**Headline (where ES-FA wins).** ES-FA is not the most accurate SHD system.
Its advantage is the operating point: a 37,396-parameter integer spiking
network, selected without touching the test file, runs bit-exactly on an
event-driven core that fits a 5,280-cell Lattice iCE40UP5K (4,244 logic
cells) at 91.34 +/- 1.80% test accuracy. Published FPGA SHD designs above 90%
use 20,488 to 40,521 lookup tables (4.8x to 9.5x more logic, counting iCE40
cells against Xilinx LUTs). Float models of the same size reach about 2 points
more and the best test-selected models about 4 points more. Comparison data:
`results/pareto/published_shd.json`; figures in `paper/figures/`.

Preprint: [`paper/main.pdf`](paper/main.pdf) (source `paper/main.tex`,
markdown `paper/PAPER.md`, reproduction map `paper/REPRODUCE.md`). Full
ledger: [`EVIDENCE.md`](EVIDENCE.md), section "Current status (2026-12-21)".

Protocol: validation = whole training speakers 6 and 7, every choice made on
validation (or speaker-fold cross-validation for the small model), one test
read per final model. All numbers MEASURED on the official SHD test file
(2,264 samples), mean +/- SD over seeds.

| Model | Test accuracy | Notes |
|---|---|---|
| Delay networks, three split recipes | 95.55 +/- 0.54 / 94.80 +/- 0.72 / 94.31 +/- 0.36 (6 seeds each) | re-tuned published components; the pre-written validation rule chose the 94.31 recipe |
| Full-train LIF 512x2 | 95.56 +/- 0.25 (7 seeds) | final-epoch rule fixed in advance |
| Distilled single model | 95.63 +/- 0.18 (split), 95.82 +/- 0.23 (full-train), 3 seeds | recipe fixed before the test read |
| Validation-chosen committees | 95.85 / 96.02 / 95.76 (3 / 5 / 7 members) | temperature scaling fitted on validation |
| Place-tied first layer (our contribution) | 95.44 +/- 0.88 vs 95.55 +/- 0.54 dense (paired -0.11 +/- 1.05) | no accuracy gain; 373x fewer first-layer synaptic parameters |
| Small integer model, 37,396 parameters (`results/shd_clean_small/`) | 91.34 +/- 1.80 (5 seeds) | integer; selected by speaker-fold CV; runs bit-exactly on the iCE40 core |
| Same model on the iCE40UP5K event-driven core (`hardware/silicon/`, ADAPT = 1, P = 4) | **91.34 +/- 1.80** (bit-exact on all 2,264 test inputs, 5 seeds) | 4,244 / 5,280 LC, 25 EBR, 2 SPRAM, 4 DSP; 28.4 ms per utterance at 16 MHz (SIMULATION, no board) |
| Lower-activity models on the same core | 90.06 +/- 1.43 (1.34 M accumulates), 87.11 +/- 1.79 (0.61 M accumulates, 9.8 ms) | rate penalty and binary input, bit-exact |
| Two-layer 2x96 small model (43,796 parameters) | 91.28 +/- 1.48 (held-out fold), 92.57 +/- 1.28 (all speakers, CV epoch) | pre-registered finals; needs a two-layer core |

The project target of 96.5% is not met by any model type.

Published reference points, with their protocols (numbers as printed in the
papers): SpikCommander 95.88 +/- 0.39 (no validation split); SE-adLIF 95.81
+/- 0.56 (test-selected) and 93.79 +/- 0.76 (random 20% validation split);
DCLS delays 95.07 (95% CI +/- 0.24, test used as validation); DelRec 93.73
+/- 0.69 (20% validation, arXiv v2); EventProp 93.5 +/- 0.7
(leave-one-speaker-out CV). Citations in `paper/refs.bib`.

Novelty: everything behind the 94.3-96.0% numbers is published (learned
delays, LIF / SE-adLIF neurons, shift / blend / warp augmentation, mixup,
TTA, committees, distillation) and is reported as a re-tuned baseline. The
place-tied delay layer is ours; its pre-registered ablation shows parity, not
a gain, and the derivation's prediction that channel warping is redundant
failed (removing warp costs 2.08 +/- 0.65 points).

Withdrawn or not results: the 2026-09/10 campaign numbers (single models up
to 93.95%, committees 94.48-95.27%) were obtained while reading the test file
and with test-selected committee members; they are indexed in
`results/shd_legacy/` and are not results. Earlier RPLIF / PLIF / snntorch
comparisons (77.87 / 74.26 / 70.02%) remain in `EVIDENCE.md` as history.

#### 5.1.1 Hardware efficiency

All energy figures in this repository are MODEL estimates (C engine,
4.43 pJ/SOP); there is no board or silicon power measurement.

### 5.2 Comparative Benchmark Matrix (MNIST-era, retained for reference)

The original MNIST benchmark (784→128→64→10 LIF network) is retained for
comparison against the original baseline. **For external comparisons, use SHD results above.**

| Execution Strategy | Accuracy | Spike Sparsity | Synaptic Memory Accesses | Energy Proxy | Reduction |
|:---|:---:|:---:|:---:|:---:|:---:|
| Baseline Dense | 95.70% | 56.48% | 112,062,995 | 22,604,296 | *Baseline* |
| **ES-FA Hardware-Aware (`exp1`)** | **95.70%** | **56.48%** | **17,604,666** | **4,592,863** | **79.68% (MODEL)** |

Values are estimator-model proxies, not board power. See [`EVIDENCE.md`](EVIDENCE.md).

### 5.3 EDP Frontier and On-Chip STDP

Combined with event-driven clock-gating, the architecture establishes a superior
**Energy-Delay Product (EDP)** operating frontier:

- **$6.3\times$ EDP reduction** vs synchronous INT8 systolic arrays (MODEL output from `analysis/stdp_and_edp_benchmark.py`)
- **On-chip STDP plasticity**: single-cycle $\pm 32$-cycle window, $Q1.7$ fixed-point

---

## 6. Hardware Simulation & Validation Guide

### 6.1 Implementation Reproduction Commands

```bash
# Synthesizable RTL Testbench (Icarus Verilog)
iverilog -o esfa_sim implementations/v1_synthesizable_rtl_verilog/*.v
vvp esfa_sim

# C99 Cycle-Accurate Simulation & SD-FlashAttention Benchmark
python implementations/v2_c99_cycle_accurate_engine/run_c_engine_benchmark.py

# .NET 9 High-Performance HAL & DMA Driver Benchmark
dotnet run --project implementations/v3_csharp_net9_hal_sd_flashattention/ESFA.Net9.csproj -c Release

# Mathematical Reference Model for SD-FlashAttention
python implementations/v3_csharp_net9_hal_sd_flashattention/sd_flashattention_engine.py
```

### 6.2 Xilinx Vivado & xsim Cycle-Accurate Validation

Run automated xsim HDL simulation regressions and batch FPGA synthesis for the vendor-neutral FPGA board:

```powershell
# Run HDL simulator regression (xvlog / xelab / xsim)
python hardware_validation/fpga_board/scripts/run_hw_validation.py --model-id baseline_paper1 --scheduler-mode both --clock-mhz 100 --skip-vivado

# Run full Vivado synthesis & timing implementation
python hardware_validation/fpga_board/scripts/run_hw_validation.py --model-id baseline_paper1 --scheduler-mode both --clock-mhz 100
```

All cycle metrics, synthesis utilization reports, and timing slack logs are persisted to:
`results/hardware_validation/<model-id>/<mode>/<run-id>/`

---

## 7. Repository Directory Map

```text
ES-FA-SNN-Accelerator/
├── README.md                                    # Master architectural specification
├── docs/
│   ├── LIF_DYNAMICS_AND_STDP_THEORY.md         # Mathematical derivations of LIF, STDP & SD-FA
│   ├── IMPLEMENTATION_VERSIONS.md              # Architectural matrix & version comparison
│   └── paper/
│       ├── ES_FA_SNN_Accelerator_TVLSI.tex     # Complete IEEE TVLSI manuscript LaTeX
│       └── RESEARCH_PAPER.md                   # Full IEEE journal manuscript markdown
├── implementations/
│   ├── v1_synthesizable_rtl_verilog/           # Synthesizable Verilog RTL Core
│   │   ├── lif_pe_core.v                       # 4-stage pipelined LIF PE datapath
│   │   ├── bram_bank_arbiter.v                 # Dual-bank BRAM memory arbiter
│   │   ├── stdp_weight_updater.v               # On-chip synthesizable STDP plasticity engine
│   │   ├── esfa_top_core.v                     # Master top-level RTL wrapper
│   │   ├── tb_esfa_rtl.v                       # Simulation testbench
│   │   └── README.md                           # Microarchitecture & synthesis specs
│   ├── v2_c99_cycle_accurate_engine/           # ANSI C99 Bit-Exact Cycle Engine
│   │   ├── snn_engine.c / snn_engine.h         # Cycle-accurate multi-core simulator
│   │   ├── spike_attention.c                   # Event-driven FlashAttention kernel
│   │   ├── spike_attn_bench.exe                # Compiled native benchmark binary
│   │   ├── run_c_engine_benchmark.py           # Automated execution & telemetry script
│   │   └── README.md                           # C-engine architectural documentation
│   └── v3_csharp_net9_hal_sd_flashattention/   # .NET 9 HAL Driver & SD-FlashAttention
│       ├── EsfaDriverNet9.cs                   # Zero-alloc lock-free DMA HAL driver
│       ├── SpikeDrivenFlashAttention.cs        # Multiplier-free SD-FlashAttention kernel
│       ├── Program.cs                          # Benchmark console runner
│       ├── sd_flashattention_engine.py         # Python NumPy reference model
│       ├── ESFA.Net9.csproj                    # .NET 9 SDK project configuration
│       └── README.md                           # HAL driver & kernel specification
├── hardware/                                   # Extended modular RTL components
├── hardware_validation/fpga_board/                  # vendor-neutral FPGA board batch flow & regression
├── p1_training/                                # SNN training & QAT export modules
├── p2_hardware_model/                          # Cycle, energy, and BRAM access estimators
├── experiments/                                # Hardware-aware loss & architecture sweeps
├── results/plots/                              # Publication-grade trade-off & raster plots
└── output/                                     # LaTeX reports & synthesis outputs
```

---

## 8. Physical Intelligence Integration & Synergies

- **Heterogeneous Coupling with CCE-QOS**: Pairs with [CCE-QOS](https://github.com/yagneshkumarkoduru/CCE-QOS) QUBO compiler to optimize multi-core SRAM allocation and task scheduling across hybrid NPU/SNN heterogeneous accelerators.
- **Ultra-Low-Latency Sensorimotor Control**: Provides event-driven reflex processing for high-speed dynamic actuators, such as the [Robotic Hydro-Suspension System](https://github.com/yagneshkumarkoduru/Robotic-Hydro-Suspension).

---

## 9. Author & Citation

**Koduru Yagnesh Kumar**  
GitHub: [@yagneshkumarkoduru](https://github.com/yagneshkumarkoduru)  
Portfolio: [yagneshkumarkoduru.vercel.app](https://yagneshkumarkoduru.vercel.app/)  

```bibtex
@misc{koduru2026esfa,
  author = {Koduru, Yagnesh Kumar},
  title  = {ES-FA: Parameterizable Event-Driven Spiking Neural Network Accelerator with On-Chip STDP Learning for Edge Physical Intelligence},
  year   = {2026},
  note   = {Research manuscript draft; not peer reviewed},
  url    = {https://github.com/yagneshkumarkoduru/ES-FA-SNN-Accelerator}
}
```
