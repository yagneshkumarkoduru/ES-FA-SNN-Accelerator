# Gated event/delta execution of spiking attention

Markdown rendering of `paper/sgfa_section.tex` (section of the ES-FA paper).
Author: Yagnesh Kumar Koduru, Independent Researcher. Every number is MEASURED
and traceable to `results/` (see `paper/REPRODUCE.md`).

A trained spiking network can be executed in more than one exact way. In the
event-driven mode used to count synaptic operations in the spiking-transformer
literature, every active input of a layer accumulates its weight column at
every time step. In the delta mode of delta and sigma-delta networks (Neil et
al. 2017; O'Connor and Welling 2017), the layer holds its previous
pre-activation and accumulates only the inputs that changed. Neither mode
dominates on spikes: for a spike train of rate r without temporal correlation,
the change density is 2r(1 - r), which exceeds r whenever r < 1/2 (Qin 2026).
This section measures a simple remedy on a spiking self-attention network
trained on SHD: choose the cheaper mode per time step and per component, with
identical outputs.

**Contribution and scope.** The contribution is narrow and we label it
incremental (see "Relation to prior work"). (i) An exact gate that, at every
time step and for every spike-fed component of a spiking-attention block,
executes either the event-driven or the delta update, decided from two
popcounts known before the component runs. (ii) The exact delta update of
causal windowed spiking self-attention (scores and outputs), which combines
the change of the query with the slide of the key window. (iii) A measurement
of both on nine trained five-seed models, in executed accumulates and in
single-core CPU time with the decision cost charged, and a test beyond SHD on
four released, trained convolutional SNNs for event-camera data (see "Beyond
SHD"), which bounds where the gate pays. The network that is
executed (Spikformer-style self-attention, adaptive LIF neurons, training
recipe) consists of published components and is reported as a re-tuned
baseline, not as our method.

## Method

**Spike-fed linear components.** Let x_t be the input of a linear component
y_t = W x_t at step t (binary except at the input projection, which sees pooled
spike counts), with x_0 = 0. Write ||.||_0 for the number of nonzero entries and
m for the fan-out. The two exact executions and their accumulate counts are

- event: y_t = sum over i with x_{t,i} != 0 of x_{t,i} W[:, i]; cost
  C_ev(t) = m ||x_t||_0;
- delta: y_t = y_{t-1} + sum over i with x_{t,i} != x_{t-1,i} of
  (x_{t,i} - x_{t-1,i}) W[:, i]; cost C_de(t) = m ||x_t - x_{t-1}||_0.

For binary inputs ||x_t - x_{t-1}||_0 = popcount(x_t xor x_{t-1}). The gate
executes the mode with the smaller count, C_gate(t) = min(C_ev(t), C_de(t)),
per sample, per step and per component. Both counts are available before the
component runs, so the rule is causal. Batch normalisation after each
projection is affine at inference and acts on the held pre-activation. The
delta mode keeps y_{t-1} in state whether or not the event mode ran at t - 1,
so the modes interleave freely; in exact arithmetic all three executions give
the same y_t.

**Causal windowed spiking self-attention.** Per head, with binary q_t, k_t,
v_t and window W, the core computes scores s_{t,j} = q_t . k_{t-j} for
j = 0..W-1 and output o_t = sum_j s_{t,j} v_{t-j} (keys before the start are
zero), as in Spikformer's softmax-free attention restricted to a causal window.
Since s_{t-1,j-1} = q_{t-1} . k_{t-j}, the window slide gives the exact
recurrences

    s_{t,j} = s_{t-1,j-1} + (q_t - q_{t-1}) . k_{t-j},          j >= 1
    o_t     = o_{t-1} + sum_{j=1}^{W-1} (s_{t,j} - s_{t-1,j-1}) v_{t-j}
              + s_{t,0} v_t - s_{t-1,W-1} v_{t-W}

The event cost of the core is ||q_t||_0 W_t + sum_j [s_{t,j} != 0] ||v_{t-j}||_0
with W_t = min(t + 1, W); the delta cost is ||q_t - q_{t-1}||_0 (W_t - 1) +
||q_t||_0 for the scores plus, for the outputs, one term ||v_{t-j}||_0 per
nonzero score change, for the new key and for the key leaving the window. All
quantities are integers; no multiplication by a weight occurs in the core.

**What is counted.** One accumulate is one addition of a weight (or integer
score) into an output element. The counter (`count_ops`) is checked against a
literal incremental implementation in the unit tests. Counts exclude neuron
state updates (reported separately), popcounts and held-state memory traffic;
the CPU measurement includes the latter two for the linear components.

## Experimental setup

**Data and protocol.** SHD (Cramer et al. 2022), official files, 10 ms bins
over 1 s (T = 100), five-channel pooling to 140 inputs. Two training speakers
(1217 samples, 15 %) form a speaker-disjoint validation set; every choice was
made on validation; final-epoch weights, no checkpoint selection; the test file
(2264 samples, 81 % from two speakers absent from the training file) is read
once per final model. Five studies ran in sequence and later studies were
designed after earlier test numbers were known; within each study the test was
read once.

**Model and training.** One spiking-attention block (d = 128, 4 heads, causal
window 16, MLP ratio 2) between an input projection and a 20-class readout; LIF
or adaptive LIF neurons (Baronig et al. 2025) in every spiking layer;
surrogate-gradient training (Neftci et al. 2019) with AdamW, one-cycle learning
rate (peak 2e-3), batch 128, 120 epochs (80 in study 1), label smoothing 0.1,
weight decay 0.05, spike dropout 0.2, channel-shift, time-stretch and
channel-drop augmentation (Nowotny et al. 2025). Core: SSA (above) or SDSA (Yao
et al. 2023). Headline model: 158,484 parameters. Training on AWS g4dn.xlarge
(NVIDIA T4); total cloud cost of all SG-FA runs, including the inference-only
test beyond SHD (USD 0.39), about USD 7.2 (14.5 instance-hours, estimated from
the run ledger at list or launch spot prices).

## Results

Table 1 and Figure 1 give executed accumulates per test sample for all nine
five-seed final models. On the headline adaptive-LIF model the gate executes
1.24x fewer accumulates than always-delta (per seed 1.234 to 1.239; 1.225 to
1.242 for the CUDA-backend reproduction) and 1.48x fewer than event-driven
execution. Over the nine models the gate saves 1.21x to 1.37x over
always-delta and 1.43x to 1.91x over event-driven execution. Accuracy is
unchanged by construction: 93.84 +/- 0.46 % (study 3) and 93.90 +/- 0.57 %
(study 4, same configuration and seeds, different neuron kernel; per-seed
differences up to 1 pp from floating-point summation order).

Table 1. Executed synaptic accumulates per SHD test sample (millions, mean of
5 seeds); accuracy identical in all modes. dloss: delta-friendliness loss
(weight 0.5); adLIF: adaptive LIF.

| Model | Test acc. (%) | Event | Delta | Gated | Gate vs event | Gate vs delta |
|---|---|---|---|---|---|---|
| S1 SSA, LIF | 92.29 +/- 0.49 | 2.931 | 1.984 | 1.550 | 1.89x | 1.28x |
| S1 SSA, LIF, dloss | 92.52 +/- 0.69 | 2.899 | 1.893 | 1.514 | 1.91x | 1.25x |
| S1 SDSA, LIF | 92.13 +/- 0.39 | 2.527 | 1.959 | 1.494 | 1.69x | 1.31x |
| S2 SSA, LIF | 93.33 +/- 0.45 | 2.268 | 1.946 | 1.465 | 1.55x | 1.33x |
| S2 SDSA, LIF | 93.00 +/- 0.55 | 1.948 | 1.871 | 1.361 | 1.43x | 1.37x |
| S3 SSA, LIF, delays | 93.10 +/- 0.68 | 2.289 | 1.788 | 1.456 | 1.57x | 1.23x |
| S3 SSA, adLIF, delays | 93.50 +/- 0.30 | 2.444 | 2.075 | 1.708 | 1.43x | 1.21x |
| S3 SSA, adLIF (headline) | 93.84 +/- 0.46 | 2.340 | 1.958 | 1.584 | 1.48x | 1.24x |
| S4 SSA, adLIF, CUDA | 93.90 +/- 0.57 | 2.340 | 1.969 | 1.592 | 1.47x | 1.24x |

![Figure 1](figures/sgfa_gate_factor.png)

Figure 1. Reduction of executed accumulates by the gate over always-delta
(circles) and event-driven (squares) execution; right column: test accuracy.

**Wall-clock time.** A fresh adaptive-LIF model (40 epochs, seed 0, validation
87.4 %, test accuracy not read) was trained, the inputs of its five spike-fed
linear components were recorded on the 2264 test samples, and each component
was executed four ways on one core of an Intel Xeon Platinum 8259CL (C, -O3
-march=native, bit-packed spikes, best of three repetitions): event, delta,
gated (popcounts computed and charged every step) and a scalar dense
reference. All modes agree with dense to 5.7e-6 (float32 summation order). The
gated execution is 1.16x faster than always-delta and 1.76x faster than
event-driven over the five components; on the readout, where delta wins 99 % of
steps, the decision costs 0.9 %. No claim is made against an optimised dense
kernel or a GPU.

Table 2. Single-core CPU time per test sample (microseconds, T = 100).

| Component (n -> m) | Density | Change | Event | Delta | Gated | vs event | vs delta |
|---|---|---|---|---|---|---|---|
| Q,K,V proj. (128 -> 384) | 0.147 | 0.145 | 97.4 | 90.7 | 69.2 | 1.41x | 1.31x |
| Output proj. (128 -> 128) | 0.144 | 0.058 | 29.9 | 14.5 | 14.4 | 2.07x | 1.01x |
| MLP 1 (128 -> 256) | 0.271 | 0.153 | 128.1 | 70.4 | 61.1 | 2.09x | 1.15x |
| MLP 2 (256 -> 128) | 0.173 | 0.112 | 77.2 | 51.2 | 49.6 | 1.56x | 1.03x |
| Readout (128 -> 20) | 0.364 | 0.075 | 25.0 | 8.2 | 8.3 | 3.00x | 0.99x |
| Total | | | 357.4 | 235.0 | 202.6 | 1.76x | 1.16x |

![Figure 2](figures/sgfa_wallclock.png)

Figure 2. Single-core CPU time of event-driven, always-delta and gated
execution (data of Table 2).

## Analysis

Figure 3 breaks the headline model down by component. The gate matters where
neither mode wins consistently. The input of the Q, K and V projections changes
almost as often as it fires (change density 0.145 against spike density 0.147),
so always-delta is more expensive than event-driven there (0.664 M against
0.610 M accumulates), while the gate is cheaper than both (0.473 M; 1.40x over
delta) because individual steps differ. Where inputs persist (readout, output
projection) delta wins almost every step and the gate adds at most 1.07x. The
attention core is about 2 % of the executed accumulates; its gate factor is
1.23x for SSA and 1.00x for SDSA. Most of the saving therefore comes from
spike-fed linear layers and would carry over to non-attention spiking
networks; the attention-specific recurrences are exact but small in this
model. For the SSA core, the delta count depends on which scores changed, known
only after the score update, so the reported minimum is an oracle for that
component; a deployable rule would decide from ||q_t||_0 and
||q_t - q_{t-1}||_0. Given its 2 % share, this changes network totals by well
under 1 %.

![Figure 3](figures/sgfa_components.png)

Figure 3. Executed accumulates per test sample by component, headline model
(study 4, mean of 5 seeds).

Two training-side attempts to make the network more delta-friendly failed. A
loss penalising step-to-step spike changes cut gated attention-block
accumulates by 1.3 % at weight 0.5 with accuracy inside the seed spread, and by
1.46x at weight 8 at a cost of 2.3 pp validation accuracy. A spike-rate penalty
trades accuracy for operations (1.86x fewer at -0.9 pp validation) and was
rejected by the selection rule fixed in advance.

## Beyond SHD: released convolutional SNNs on event-camera data

To test the gate on networks we did not train, we applied it, inference only,
to the checkpoints released by the authors of SEW-ResNet (Fang et al. 2021):
three DVS128 Gesture models (Amir et al. 2017; SEW-ResNet with ADD connections,
a plain spiking CNN and a spiking ResNet; seven 32-channel blocks, 130,426
parameters, last-epoch checkpoints) and their CIFAR10-DVS SEW-ResNet (Li et al.
2017; 1.19 M parameters; the only released CIFAR10-DVS checkpoint, selected by
its authors at maximum test accuracy). All four run T = 16 steps on
2 x 128 x 128 event frames, integrated with SpikingJelly (Fang et al. 2023) from
the official dataset releases. We re-implemented the networks in plain PyTorch
with state-dict-compatible names (the original code depends on a compiled
extension that no longer builds) and loaded the weights without executing
pickled code. The re-implementation reproduces the test accuracy logged by the
authors for the same checkpoints exactly on DVS128 Gesture (96.88, 90.63 and
89.24 % on 288 test samples) and within 0.2 pp on CIFAR10-DVS (74.6 against
74.4 % on 1000 samples), which checks the model and the data pipeline. Accuracy
is not a result here; the networks are theirs. Counting follows the Method
section: a nonzero (event) or changed (delta) input element of a convolution
costs one accumulate per output it reaches (output channels times in-bounds
kernel taps). Table 3 also reports the best fixed mode per layer, chosen with
hindsight, which separates the value of deciding per step from that of deciding
per layer.

Table 3. Executed accumulates per test sample (millions) of released, trained
SNNs; reduction by the gate against each fixed policy and against the best
fixed mode per layer (vs layer). Accuracy: ours (re-implementation) / logged by
the checkpoint's authors. The SHD row is the headline model of Table 1.

| Model (data) | Acc. (%) | Event | Delta | Gated | vs event | vs delta | vs layer |
|---|---|---|---|---|---|---|---|
| SEW-ResNet ADD (Gesture) | 96.88 / 96.88 | 234.5 | 307.2 | 221.2 | 1.06x | 1.39x | 1.05x |
| Plain SNN (Gesture) | 90.63 / 90.63 | 231.3 | 312.0 | 223.2 | 1.04x | 1.40x | 1.04x |
| Spiking ResNet (Gesture) | 89.24 / 89.24 | 192.3 | 248.1 | 178.1 | 1.08x | 1.39x | 1.08x |
| SEW-ResNet ADD (CIFAR10-DVS) | 74.6 / 74.4 | 840.4 | 1326.8 | 834.6 | 1.01x | 1.59x | 1.00x |
| SSA adLIF (SHD, study 4) | 93.90 | 2.340 | 1.969 | 1.592 | 1.47x | 1.24x | 1.19x |

![Figure 4](figures/sgfa_beyond.png)

Figure 4. Reduction of executed accumulates by the gate against always-delta
(circles), event-driven (squares) and the best fixed mode per layer
(triangles).

The result bounds the claim. On the event-camera networks the better fixed
policy is event-driven execution, not delta: in the high-resolution layers,
which dominate the cost, spikes are sparse (2 to 7 % of inputs) and not
temporally persistent, so the change density exceeds the spike density by a
factor of about 1.2 to 1.8, as expected from the 2r(1 - r) argument. Delta wins
mainly in some deep, low-resolution layers, where up to 90 % of inputs are
active, and these layers carry few accumulates. The gate therefore saves 1.39x
to 1.59x against always-delta but only 1.01x to 1.08x against event-driven
execution, and almost all of that is a per-layer choice (the per-step decision
adds 0 to 8 %). On SHD, by contrast, the per-step decision is worth 1.16x to
1.21x over the best fixed mode per layer across the nine final models. The
gate's guarantee is that it is never worse than the better fixed policy in
executed accumulates; how much it gains depends on how often the cheaper mode
changes from step to step.

In single-core CPU time (C, the first 16 Gesture or 4 CIFAR10-DVS test samples,
all layers, outputs checked against a direct convolution to a relative error of
3e-6), the gated execution of these convolutional networks was slower than
event-driven execution: 60.9 against 40.9 ms per sample for SEW-ResNet on
Gesture (0.67x; 0.64x to 0.67x over the three Gesture models) and 206.0 against
166.9 ms on CIFAR10-DVS (0.81x), while still faster than always-delta on
CIFAR10-DVS (1.16x). Our benchmark computes the two counts by an extra pass over
the integer activation map, which at 2 to 3 % density costs about as much as
the sparse accumulation it is meant to save. The SHD linear layers used
bit-packed spikes and hardware popcounts, where the decision is cheap (Table
2). A deployable gate needs the counts for free, for example produced by the
neuron update that writes the spikes; we did not measure such an
implementation.

## Relation to prior work and novelty

Delta execution of linear layers on activation changes is established: delta
networks (Neil et al. 2017), sigma-delta networks (O'Connor and Welling 2017),
the exact residual update of binary networks for video (Pan et al. 2018),
DeltaCNN (Parger et al. 2022) and, in silicon, DeltaKWS (Chen et al. 2025).
SpikON (Chen and Yang 2026) applies W s_t = W s_{t-1} + W (s_t - s_{t-1}) to SNN
spikes and derives when the difference is sparser, but always uses delta where
it applies. The break-even condition is published: Eventful Transformers
(Dutson et al. 2023) note that delta attention saves work only when fewer than
half of the tokens change, and Qin (2026) gives the 2r(1 - r) density. Eventful
Transformers also update attention scores and outputs incrementally, for float
tokens, global attention and a lossy token gate, not inside windowed attention.
DeltaCNN picks a kernel per tile from the number of updated pixels but always
works on differences; Bishop (Xu et al. 2025) routes spiking-transformer
bundles between dense and sparse cores by density, not between event and delta
execution. We did not find an exact per-step, per-component gate between
event-driven and delta execution of spiking layers, nor an exact delta update
of causal windowed spiking self-attention (search of 2026-12-21; absence from a
search is not proof). Verdict: incremental. Both modes and their break-even
point are known, and the gate is the natural rule once both costs are
available; its value is a measured 1.21x to 1.37x saving over the stronger of
the two fixed policies at identical outputs on the SHD spiking-attention
models, falling to 1.01x to 1.08x on released convolutional SNNs for
event-camera data. The project name
(SpikeGated-FlashAttention) is historical; there is no IO-aware tiling as in
FlashAttention (Dao et al. 2022).

## Limitations

The gate pays substantially only where the cheaper mode changes from step to
step, as on the SHD attention models; on the released event-camera
convolutional networks it is within 8 % of the better fixed policy and, with our
scan-based decision, slower on a CPU. Spiking transformers with released
multi-step checkpoints on event data were not available to us, and several
widely used spiking transformers on static images run a single time step, where
a step-to-step gate does not apply. Savings are counted in accumulates and
single-core CPU time; there is no GPU, FPGA or silicon measurement, held-state
memory cost is charged only in the CPU benchmarks, and the SSA core's count is
an oracle. The network's
accuracy is not a contribution: it ties SE-adLIF's held-out-validation number
(93.79 +/- 0.76 %, random 20 % validation split, 0.45 M parameters; Baronig et
al. 2025) and is below SpikCommander (95.88 +/- 0.39 % over five seeds without
a validation split; Wang et al. 2026). Learnable delays (Hammouamri et al. 2024)
on the input projection did not move from their initialisation and lowered
validation accuracy.

**Reproducibility.** See `paper/REPRODUCE.md`.

## References

- Baronig, M., Ferrand, R., Sabathiel, S., Legenstein, R. Advancing spatio-temporal processing through adaptation in spiking neural networks. Nature Communications 16:5776, 2025. doi:10.1038/s41467-025-60878-z. arXiv:2408.07517.
- Chen, P., Yang, X. SpikON: A Dual-Parallel and Efficient Accelerator for Online Spiking Neural Networks Learning. ISLPED 2026. arXiv:2606.30926.
- Chen, Q., Kim, K., Gao, C., Zhou, S., Jang, T., Delbruck, T., Liu, S.-C. DeltaKWS: A 65nm 36nJ/Decision Bio-Inspired Temporal-Sparsity-Aware Digital Keyword Spotting IC With 0.6V Near-Threshold SRAM. IEEE TCASAI 2(1):79-87, 2025. doi:10.1109/TCASAI.2024.3507694.
- Cramer, B., Stradmann, Y., Schemmel, J., Zenke, F. The Heidelberg Spiking Data Sets for the Systematic Evaluation of Spiking Neural Networks. IEEE TNNLS 33(7):2744-2757, 2022. doi:10.1109/TNNLS.2020.3044364.
- Dao, T., Fu, D. Y., Ermon, S., Rudra, A., Re, C. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS 2022. arXiv:2205.14135.
- Dutson, M., Li, Y., Gupta, M. Eventful Transformers: Leveraging Temporal Redundancy in Vision Transformers. ICCV 2023. arXiv:2308.13494.
- Amir, A., Taba, B., Berg, D., Melano, T., McKinstry, J., Di Nolfo, C., Nayak, T., Andreopoulos, A., Garreau, G., Mendoza, M., Kusnitz, J., Debole, M., Esser, S., Delbruck, T., Flickner, M., Modha, D. A Low Power, Fully Event-Based Gesture Recognition System. CVPR 2017, 7388-7397. doi:10.1109/CVPR.2017.781.
- Fang, W., Yu, Z., Chen, Y., Huang, T., Masquelier, T., Tian, Y. Deep Residual Learning in Spiking Neural Networks. NeurIPS 2021. arXiv:2102.04159. Checkpoints: figshare 14752998.
- Fang, W., Chen, Y., Ding, J., Yu, Z., Masquelier, T., Chen, D., Huang, L., Zhou, H., Li, G., Tian, Y. SpikingJelly: An open-source machine learning infrastructure platform for spike-based intelligence. Science Advances 9(40):eadi1480, 2023. doi:10.1126/sciadv.adi1480.
- Hammouamri, I., Khalfaoui-Hassani, I., Masquelier, T. Learning Delays in Spiking Neural Networks using Dilated Convolutions with Learnable Spacings. ICLR 2024. arXiv:2306.17670.
- Li, H., Liu, H., Ji, X., Li, G., Shi, L. CIFAR10-DVS: An Event-Stream Dataset for Object Classification. Frontiers in Neuroscience 11:309, 2017. doi:10.3389/fnins.2017.00309.
- Neftci, E. O., Mostafa, H., Zenke, F. Surrogate Gradient Learning in Spiking Neural Networks. IEEE Signal Processing Magazine 36(6):51-63, 2019. doi:10.1109/MSP.2019.2931595.
- Neil, D., Lee, J. H., Delbruck, T., Liu, S.-C. Delta Networks for Optimized Recurrent Network Computation. ICML 2017, PMLR 70:2584-2593. arXiv:1612.05571.
- Nowotny, T., Turner, J. P., Knight, J. C. Loss shaping enhances exact gradient learning with Eventprop in spiking neural networks. Neuromorphic Computing and Engineering 5(1):014001, 2025. doi:10.1088/2634-4386/ada852.
- O'Connor, P., Welling, M. Sigma Delta Quantized Networks. ICLR 2017. arXiv:1611.02024.
- Pan, B., Lin, W., Fang, X., Huang, C., Zhou, B., Lu, C. Recurrent Residual Module for Fast Inference in Videos. CVPR 2018. arXiv:1802.09723.
- Parger, M., Tang, C., Twigg, C. D., Keskin, C., Wang, R., Steinberger, M. DeltaCNN: End-to-End CNN Inference of Sparse Frame Differences in Videos. CVPR 2022. arXiv:2203.03996.
- Qin, J. Collapse or Preserve: Data-Dependent Temporal Aggregation for Spiking Neural Network Acceleration. arXiv:2603.13810, 2026.
- Wang, J., Yu, L., Shen, X., Guo, S., Zhou, C., Zhao, L., Zhong, Y., Zhang, Z., Ma, Z. SpikCommander: A High-performance Spiking Transformer with Multi-view Learning for Efficient Speech Command Recognition. AAAI 2026. arXiv:2511.07883.
- Xu, B., Yin, Y., Iyer, V., Li, P. Bishop: Sparsified Bundling Spiking Transformers on Heterogeneous Cores with Error-Constrained Pruning. arXiv:2505.12281, 2025.
- Yao, M., Hu, J., Zhou, Z., Yuan, L., Tian, Y., Xu, B., Li, G. Spike-driven Transformer. NeurIPS 2023. arXiv:2307.01694.
- Zhou, Z., Zhu, Y., He, C., Wang, Y., Yan, S., Tian, Y., Yuan, L. Spikformer: When Spiking Neural Network Meets Transformer. ICLR 2023. arXiv:2209.15425.
