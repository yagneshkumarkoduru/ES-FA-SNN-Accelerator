# ES-FA inference datapath: simulated silicon evidence (SIMULATION)

Everything in this folder is **simulation**. Nothing was fabricated or run on
a board. Numbers produced here are tagged SIMULATION (gate-level / post-layout
power analysis, place-and-route timing) or MODEL (access-count x liberty
energy, extrapolation) and must never be quoted as measured.

## What was built

* `rtl/esfa_core.v`: event-driven, time-multiplexed SNN inference core.
  Parameters: `N_IN` inputs, `N_HID` recurrent LIF neurons, `N_OUT` leaky
  integrator readout neurons, `P` neurons per clock (lanes), `W_W`-bit signed
  integer weights, `V_W`-bit saturating membranes, leak `v - (v >>> 3)`
  (decay 1 - 2^-3), subtractive reset. Weight memory is external
  (synchronous read, one `P*W_W`-bit word per cycle). Hidden spikes are kept
  as a compact (word, mask) list, so recurrent and readout work is
  proportional to the number of spikes (event driven), not to `N_HID`.
* `rtl/esfa_ram.v`: state memories; with `ESFA_ICG` every word is clock
  gated with the SKY130 ICG cell (`sky130_fd_sc_hd__dlclkp_1`).
* `rtl/esfa_top_ice40.v`: iCE40UP5K top with the weights in the four
  SB_SPRAM256KA blocks and a narrow host port.
* `sim/esfa_ref.py`: bit-exact Python integer reference (same arithmetic,
  same event order) and stimulus generator from real SHD test samples.
* `tb/tb_esfa_core.v`: cycle-accurate testbench, works on RTL and on any
  gate-level netlist; checks class and all 20 readout accumulators.

Evaluated size: 140 inputs (700 SHD channels pooled by 5), 128 recurrent
hidden, 20 outputs, int8 weights, 37,376 weights (4,672 x 64-bit words),
P = 8, 10 ms bins, T = 100 steps, binary input events.

## Flow (all open source, user space, WSL2 Ubuntu 24.04)

| Step | Tool |
|---|---|
| RTL simulation | Icarus Verilog 13.0 |
| Synthesis to SKY130 HD (tt_025C_1v80) | Yosys 0.71 |
| Floorplan, placement, CTS, routing, RC extraction | OpenROAD (litex-hub build f12e2f47) with the ORFS `sky130hd` platform files |
| Gate-level simulation | Verilator 5.054 with cell models derived from the SKY130 liberty (cross-checked bit-exact against the Python reference on every simulated sample) |
| Power | OpenSTA 3.2.0 `report_power` with per-net activity from the gate-level VCD and the OpenRCX SPEF |
| Weight SRAM | OpenRAM `sky130_sram_1rw1r_64x256_8` liberty (from ORFS `sky130ram`) |
| FPGA fit | Yosys `synth_ice40` + nextpnr-ice40 (OSS CAD Suite) |

Scripts: `flow/rtl_sim.sh`, `flow/asic.sh` (synth + PnR), `flow/power_run.sh`
(gate-level sim + VCD + OpenSTA + SRAM energy), `flow/ice40.sh`. Tool
locations are set in `flow/env.sh` (overridable); `SHD_TEST_H5` must point at
the official `shd_test.h5`.

## What the simulation captures

* Cycle-exact latency of the real datapath on real SHD test inputs.
* Switching activity of every net of the placed-and-routed netlist (including
  clock-tree, hold and resizer buffers) during a full SHD inference.
* Extracted wire parasitics (OpenRCX) for switching power and timing.
* Standard-cell internal power and leakage from the SKY130 tt liberty.

## What it does NOT capture

* Weights are **random integers** (not trained; the esfa-clean weights were
  not available). Accuracy of these weights is chance level and is not a
  result. Energy depends on activity, so results are reported at three
  hidden spike rates (2 %, 5 %, 10 % spikes per neuron per step, calibrated
  on SHD train samples).
* The weight SRAM is not placed and routed with the core. Its energy is
  read-count x the per-access energy in the OpenRAM liberty (an analytical,
  not silicon-characterised, model), plus macro leakage. Interconnect between
  core and macros is not modelled.
* No I/O pads, host interface, off-chip traffic, or voltage regulation.
* Typical corner (tt, 25 C, 1.8 V) only; no IR drop, no glitch power
  (zero-delay simulation), no process variation.
* FPGA numbers are a fit (utilisation and static timing), not a power
  measurement.

## Results (2026-12-21, RTL at commit aea8618)

| Item | Value | Class | Artifact |
|---|---|---|---|
| iCE40UP5K fit (Yosys 0.68 + nextpnr-ice40 0.11, SG48, 5 seeds) | 4,454 / 5,280 logic cells, 8 / 30 EBR, 4 / 4 SPRAM, 0 DSP; timing PASS at 20 MHz on every seed, Fmax 21.77-22.47 MHz | SIMULATION (fit + static timing) | `results/silicon/ice40up5k_fit.json` |
| RTL vs integer reference, full SHD test set, random weights at 2 / 5 / 10 % hidden rate (clock-gated RAM variant) | 2,264 / 2,264 bit-exact (class and all 20 accumulators) at each rate; 48,183 / 55,776 / 68,285 mean cycles per input | SIMULATION (Verilator 5.054) | `results/silicon/conformance_fixicg_r0{2,5}.json`, `conformance_fixicg_r10.json` |
| Same, plain RAM variant, 5 % | 2,264 / 2,264 bit-exact | SIMULATION | `results/silicon/conformance_fix_r05.json` |
| Before the fix (commit d201d38) | 96 / 603 and 105 / 659 completed inputs with mismatching accumulators (readout row of one or two hidden spikes skipped) | SIMULATION | `results/silicon/conformance_prefix_bug_r05.json` |

Latency: 55,776 cycles mean at 5 % hidden rate is 2.8 ms per 1 s input at
20 MHz (MODEL: cycles / clock).

Not completed: the SKY130 place-and-route runs (`flow/asic.sh`) stopped in
global routing (net topology errors) or were terminated, so there is no ASIC
area, timing or power result. The datapath implements plain LIF with a fixed
shift, saturation and subtractive reset; the trained small model
(branch research/esfa-clean) uses learned shifts, an adaptation state,
reset to zero and 16-bit wrap-around, so it cannot yet run bit-exactly on
this core and no accuracy is claimed for the core.

## Trained model on the core (ADAPT = 1, 2026-12-21)

`rtl/esfa_core.v` has a second build, `ADAPT = 1`, that implements the trained
integer ShiftAdapt neuron of `experiments/shd_clean` exactly: wrap-around
16-bit synaptic sums, reset to zero, per-neuron leak shifts kv (3 bit) and
adaptation state w with kw (4 bit), a and b (8 bit, one 8x16 multiply per lane
mapped to an SB_MAC16), and a 20-bit readout with per-class shifts ko. The v
memory holds the base value v - (v >>> kv) - w, so the synaptic adds of a step
produce the same sum modulo 2^16 as the reference. Parameters and ko are
loaded through `cfg_*` ports (in the iCE40 top: after the weight words on the
byte port, 3 words per parameter word, then the ko words).

| Item | Value | Class | Artifact |
|---|---|---|---|
| RTL vs integer reference, all 2,264 SHD test inputs, 5 trained seeds (final 2, F5, 37,396 parameters), P = 8 and P = 4 | 10 / 10 runs bit-exact (class and all 20 scores on every input); RTL test accuracy 92.45 / 88.16 / 91.87 / 91.83 / 92.40 = 91.34 +/- 1.80 | SIMULATION (Verilator) | `results/silicon/trained_conformance.json` |
| Cycles per 1 s utterance, P = 4 | 453,700 mean over seeds (per seed 446k-457k), maximum 740,162 | SIMULATION | same |
| iCE40UP5K fit, ADAPT = 1, P = 4 (5 seeds) | 4,244 / 5,280 LC (80 %), 25 / 30 EBR, 4 / 8 DSP, 2 / 4 SPRAM; Fmax 17.02-18.17 MHz (timing met at 12 MHz target) | SIMULATION (fit + static timing) | `results/silicon/ice40up5k_fit_adapt_p4.json` |
| Latency at 16 MHz | 28.4 ms mean, 46.3 ms worst case per 1 s utterance (MODEL: cycles / clock) | MODEL | derived |
| ADAPT = 1, P = 8 | does not fit (8,232 LC, 155 %) | SIMULATION | - |
| Top level (byte-port load of weights, parameters and ko, then inference) | classes match the reference on the first samples tested (`tb/tb_top_ice40.v`) | SIMULATION (Icarus, iCE40 SPRAM model) | see EVIDENCE.md |
| ADAPT = 0 (random-weight LIF demonstrator) after the refactor, P = 8 | 4,854 LC, 8 EBR, 4 SPRAM, Fmax 24.6-25.5 MHz; RTL still bit-exact vs `esfa_ref.py` on all test inputs | SIMULATION | `results/silicon/ice40up5k_fit.json` |

Commands: `SIM=verilator LANES=4 bash flow/trained_sim.sh <name> <export.json> 16`;
`ADAPT=1 LANES=4 bash flow/ice40.sh <out> 12 '1 2 3 4 5'`.
No board, power or energy measurement was made.
