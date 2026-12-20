# SHD SOTA push (branch research/esfa-sota)

Target set by the owner: SHD test accuracy above 96.5% for a single model and
for 3-, 5- and 7-member committees, under the clean protocol. That is above
every published clean result (93.5-93.8%). Results land in
`results/shd_sota/` and `EVIDENCE.md`.

## 1. Survey of the strongest SHD methods and their protocols

| Method | SHD test | Protocol | Key ingredients |
|---|---|---|---|
| SpikCommander (AAAI 2026) | 95.88 +/- 0.39 over 5 seeds (96.41 is one seed) | no validation set | spiking attention, 0.19M params |
| PfA-SNN, Sun et al., Neural Networks 2025 | 96.26 (secondary source only; primary text not checked) | unspecified | parameter-free attention (delays not confirmed) |
| Event SSM, Schoene et al. 2024 | 95.9 +/- 0.9 | unspecified | state-space model, not an SNN |
| SE-adLIF, Baronig et al. 2025 | 95.81 +/- 0.56 (test-selected); **93.79 +/- 0.76 with held-out validation** (SHD*, random 20% of train held out, not speaker-disjoint, 20 seeds) | both reported | adaptive LIF with symplectic Euler, 2 recurrent layers, dropout 0.15, no augmentation |
| DCLS delays, Hammouamri et al. 2024 | 95.07 (95% CI +/- 0.24) | test used as validation | 140 channels (pool 5), 10 ms bins, 2 x 256 LIF (tau 1.005 steps), per-synapse Gaussian delay up to 250 ms with sigma annealed to 0.5, BN, dropout 0.4, softmax summed over time |
| DelRec, Queant et al. 2025 (arXiv 2509.24852 v2) | **93.73 +/- 0.69** (20% of train held out, 10 seeds) | clean | recurrent axonal delays + DCLS feedforward delays, blend + shift augmentation, 150 epochs |
| EventProp + loss shaping, Nowotny et al. 2025 | **93.5 +/- 0.7 clean** (n = 8) | 10-fold leave-one-speaker-out CV; final models trained on the full train file, test read once | input delay line, channel shift +-40 of 700, same-class blend |
| Ours, v17 RSFA (old, test-informed) | 92.56 +/- 1.10 over 8 seeds at the final epoch (max 94.61) | random 5% validation, recipe developed on test | recurrent RSFA, 2 x 512, T = 250 |

Observations that shape the design:
* 81% of the SHD test file comes from two speakers (4 and 5) that never occur
  in the train file. Generalisation to unseen speakers is the problem; the
  random-sample validation used before saturated at 99% and could not rank
  checkpoints. Our validation holds out whole speakers (6 and 7, 14.9%).
* Learned synaptic delays are the largest single architectural gain in the
  published record (DCLS, DelRec, EventProp delay line).
* Speaker-variation augmentation (channel shift, blend) is what the clean
  results rely on.
* Nobody publishes clean SHD committees.

## 2. Design (experiments/shd_sota; re-implemented published components, see section 4)

* **DA-SNN**: per-synapse learnable delays (Gaussian taps annealed to
  sigma_min, implemented in-house as a causal conv1d over a dense (out, in, D)
  kernel; `--eval-hard` gives integer delays) combined with symplectic-Euler
  adaptive LIF neurons (learned tau_u, tau_w, a, b per neuron), optional
  recurrence per layer, BN, dropout, summed-softmax readout through delayed
  synapses.
* **Speaker-variation augmentation** on the binned raster: channel shift,
  channel warp (vocal-tract-length analogue: stretch of the cochlear axis
  around a random anchor), time stretch and shift, same-class blend with
  centre-of-mass alignment, cross-class mixup, bin dropout, channel and time
  masks.
* **Self-distillation**: a student trained with a KL term toward the averaged
  outputs of a committee of teachers evaluated on the same augmented
  training batch. Teachers are trained on the same training speakers only.
* **Committees**: members chosen by validation accuracy (top-N and greedy),
  plus the unselected first-N committee and the mean over every N-subset.
* **Full-train variant** (secondary, labelled separately): retrain on the
  whole train file with the schedule and weight choice fixed from the
  split-mode validation runs and read test once at the final epoch, as in
  the EventProp protocol.

## 3. Protocol

* Split mode: validation = speakers 6 and 7 of the train file (fixed rule in
  `experiments/shd_clean/data.py`). Checkpoint = best validation accuracy over
  raw and EMA weights in the second half of training.
* TTA policy and delay form are chosen on validation in screening runs
  (`--screen-policies`, no test read) and then fixed for the final runs.
* Screening runs use `--no-test`. Each final run reads the test file once.
* Committees use only stored validation probabilities for every choice; the
  members' stored test probabilities come from their single test read.

## 4. Novelty status of the first push (owner novelty rules, 2026-12-02)

Nothing in the 95.5-96.0% results is a new ES-FA contribution. Every gain
comes from published methods, re-tuned, or from engineering (width, epochs,
TTA, committees). The itemised statement with citations is in `EVIDENCE.md`,
section "Novelty statement".

## 5. Contribution under test: place-tied delay synapses from the cochlea model

**Derivation.** SHD was generated with a hydrodynamic basilar-membrane model
(Cramer et al. 2020, appendix A.1, following Sieroka et al. 2006). The model
uses stiffness S(x) = C0 exp(-alpha x) - a and a constant effective mass m,
with C0 = 1e9 g s^-2 cm^-2, a = 35, alpha = 3.0 cm^-1 and m = 0.05 g cm^-2.

1. The local resonance m w^2 = S(x) gives the resonance place
   x(w) = -(1/alpha) ln((m w^2 + a) / C0).
2. A vocal-tract-length change scales formants, w -> lambda w. This gives
   x(lambda w) - x(w) = -(2/alpha) ln(lambda) + eps,
   with |eps| <= (1/alpha) a / (m w^2).
3. The paper's table lists a = 35 with unit kg s^-2 cm^-2, next to C0 in
   g s^-2 cm^-2. Read literally (a = 3.5e4 in g units), sqrt(a/m) is
   837 rad/s (133 Hz), and eps is about 0.024 cm at 500 Hz and 0.006 cm at
   1 kHz. That is about 1 raw channel if the 700 channels span about 3.5 cm;
   the length is not in the text extracted so far. Read as 35 in g units,
   sqrt(a/m) is 26 rad/s (4.2 Hz) and eps is below 6e-4 cm above 100 Hz.
   In both readings a speaker's vocal-tract length acts on this front end as
   a translation of the spike raster along the channel axis, the same at
   every frequency above a few hundred Hz. It is not a stretch. Toward the
   low-frequency (apical) end the map deviates, which the first reading
   makes visible.

Two consequences follow:

- **(i) Linear warp is mis-specified.** The linear channel warp used in A2
  (`--ch-warp`, a stretch around a random anchor) does not correspond to
  any vocal-tract change on this front end.
- **(ii) A place-tied layer is equivariant by construction.** Take a first
  layer whose synapse weight and delay depend only on the place offset
  between input channel and unit (`PlaceDelay`: F filters of K channels by
  D delay taps, applied at every place with stride s). This layer commutes
  with the translation, up to the stride and the array ends. Batch norm is
  shared per filter to keep this property. The first hidden layer is then
  VTL-equivariant by construction rather than by augmentation.

The hardware benefit for ES-FA: layer-1 synapse memory falls from
C x H weight+delay pairs (140 x 512 = 71,680) to F x K (16 x 12 = 192).

**Closest prior art.**

| Work | What it does | How this differs |
|---|---|---|
| Mertins and Rademacher, ICASSP 2006 | Wavelet front end turns VTL warping into an approximate translation, then translation-invariant features | Here the translation is exact for this cochlea model, and the invariance sits in learnable spiking delay synapses rather than in fixed features |
| Umesh et al. 1999 | Scale transform | Same distinction |
| Anden and Mallat 2014 | Scattering along log-frequency | Same distinction |
| Khalfaoui-Hassani et al. 2023 (2D DCLS); Hammouamri et al. 2023 (1D delays on SHD) | Learnable spacings and delays | They do not tie delays across cochlear place |
| Conv recurrent SNN with delays on SHD (arXiv 2604.15997) | Convolutional SNN with delays | Recurrent delays, no derivation from the cochlea model |

The principle (VTL change as a log-frequency translation, exploited by a
translation-invariant model) is published. What is new here, if the
ablation holds:

- the exactness result for the SHD cochlea;
- the place-tied learnable-delay spiking layer;
- the measured memory reduction.

Novelty risk: medium.

**Fixed before any run:** K = 12, s = 4, F = 16, chosen by hand with no
validation or test look. Every other setting is the f_r1 recipe, seeds
11-16, split protocol, TTA warpshift5. Comparisons, stated before launch:

| Comparison | Measures |
|---|---|
| abl_place vs f_r1 | The contribution: dense layer 1 replaced, everything else equal |
| abl_place_nowarp vs abl_place | Consequence (i) on the place-tied model |
| abl_dense_nowarp vs f_r1 | Consequence (i) on the dense model |

The gain is claimed only if the test mean over 6 seeds exceeds f_r1 by more
than the paired seed SD. The arms are reported side by side whatever the
outcome.

**Outcome (runs finished 2026-12-02, collected and evaluated 2026-12-21;
`results/shd_sota/ablation/ablation_table.json`).** abl_place 95.44 +/- 0.88
vs f_r1 95.55 +/- 0.54, paired -0.11 +/- 1.05: no gain by the rule above.
abl_place_nowarp - abl_place = -1.14 +/- 0.81 and abl_dense_nowarp - f_r1 =
-2.08 +/- 0.65: consequence (i) is refuted, the warp augmentation helps both
models. Exploratory: abl_place_nowarp - abl_dense_nowarp = +0.83 +/- 0.75.
Interpretation in `paper/main.tex`, Section 6.

## 6. Generality and scale (owner directive 2026-12-02): direction and costed ladder plan

### 6.1 Candidate mechanism: sensor-group-tied delay synapses

This generalises section 5. If the sensor physics says that a nuisance
variation acts on the input as a group, tie each synapse (weight and
delay) along that group. The layer is then equivariant by construction,
and its synapse memory does not grow with the number of neurons.

| Sensor | Nuisance | Group action on the input | Tying |
|---|---|---|---|
| Cochlea (SHD, SSC, GSC through a cochlea front end) | Vocal-tract length | Translation along place (section 5 derivation) | Place |
| Cochlea | Speaking rate t -> g t | Translation in log t | Geometrically spaced delay taps tied across scale |
| Event camera (DVS-Gesture, CIFAR10-DVS) | Position | Translation in x, y | Place; this is convolution, and is published |
| Event camera | Motion speed | Time scaling, a translation in log t | Same log-delay tying as speaking rate |

What would be new is the log-time (scale) tying of learnable spiking
delays and its derivation from the sensor. Closest prior art: SITHCon
(Jacques et al. 2022, log-compressed time with scale-invariant
convolution, non-spiking) and scale-equivariant CNNs (Sosnovik et al.
2020). Spatial tying alone is published (convolutional SNNs with delays).

Weighed against the audit's suggestion (weight-shared ensembles that differ
only in leak or input shift):

- A weight-shared ensemble over input shifts is test-time augmentation over
  the same group. We already use it as TTA (warpshift5, +0.27 on
  validation), and it is published.
- A place-tied layer contains that ensemble inside one forward pass.
- An ensemble over leaks is a discrete sample of the time-scale group.
  Log-time tying makes that sample continuous and learnable.
- The audit idea is therefore a special case of 6.1 and is kept as its
  cheap baseline arm.

### 6.2 Ladder pilot (MEASURED, run 20261202-115705, g6.xlarge L4 24 GB, on-demand 0.8048 USD/h)

Network: layer 1 is PlaceDelay with F1 filters, K = 12, stride 1, over 700
channels. Layer 2 is PlaceDelay with F2 filters, stride 4. The readout is a
place mean followed by delayed synapses. Input is synthetic spikes with
T = 100; the measurement is forward plus backward with Adam at the largest
batch that fits. Artifact: `results/shd_sota/ladder_pilot_20261202-115705/bench.log`.

| Neurons | Neuron | Params | Batch | Seconds per sample | Peak GB | SHD epoch on 1 L4 |
|---|---|---|---|---|---|---|
| 49,875 | LIF | 81,852 | 128 | 0.061 | 14.3 | 496 s |
| 49,875 | adLIF | 281,352 | 64 | 0.063 | 12.4 | 513 s |
| 499,625 | LIF | 7.9 M | 4 | 1.41 | 17.7 | 3.2 h |
| 499,625 | adLIF | 9.9 M | 8 | 1.47 | 17.3 | 3.3 h |
| 4,998,000 | both | 1.1 M (grouped layer 2) | not measured | about 14 (MODEL, linear in neurons) | about 45 at batch 1 (MODEL) | about 32 h (MODEL) |

The 5M rung did not run, for two reasons:

- The first attempt failed on a grouping assertion (fixed in de0a384).
- The g6e.xlarge (L40S 48 GB) relaunch was refused for capacity on
  on-demand as well.

The per-step Python time loop of `SpikingLayer` is memory-bound at this
width. The dense 690k-parameter f_r1 model runs at about 14 s per epoch.

### 6.3 Costed plan for the full ladder (MODEL estimates from 6.2; not launched)

Arms per dataset and scale:

- LIF, adLIF, SE-adLIF, PLIF, learnable delays without tying;
- ours with tying, and ours with tying over a shuffled channel axis (the
  ablation that removes the physics while keeping the architecture);
- the shift/leak ensemble baseline.

That is 8 arms x 3 seeds x 100 epochs. All arms share the tied or grouped
architecture, because dense layers are impossible above about 1e5 neurons:
weights grow with neurons squared.

| Rung | SHD, current kernel, L4 on-demand | SHD with a fused LIF scan kernel (assumed 20x, to be measured) | SSC with fused kernel (about 9x SHD data) | DVS-Gesture with fused kernel (MODEL, 128x128 pooled to 32x32) |
|---|---|---|---|---|
| 50k | 24 runs x 13.8 h = 331 GPU-h, about 266 USD | about 13 USD | about 120 USD | about 30 USD |
| 500k | 24 x 320 h = 7,700 GPU-h, about 6,200 USD | about 310 USD | about 2,800 USD | about 700 USD |
| 5M | needs 48-80 GB GPUs; about 77,000 GPU-h at L4 speed | about 3,900 USD on L40S-class (g6e on-demand 1.861 USD/h) if capacity exists | about 35,000 USD | about 9,000 USD |

Spot prices would be about 0.3-0.5x of these, but G-family spot capacity
was refused all day.

Conclusion: the ladder as specified is far above the USD 100 allotment.
The first step must be engineering: a fused CUDA or Triton LIF/adLIF scan
kernel, plus truncated or chunked backpropagation through time. That step
costs about USD 5 to build and pilot, and its speed-up must be measured
before the ladder is re-costed. After that, the affordable next batch is
the 50k rung on SHD and DVS-Gesture with all arms, at about USD 45-60.
