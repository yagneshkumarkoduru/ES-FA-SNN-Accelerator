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
