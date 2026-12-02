# SHD SOTA push (branch research/esfa-sota)

Target set by the owner: SHD test accuracy above 96.5% for a single model and
for 3-, 5- and 7-member committees, under the clean protocol. That is above
every published clean result (93.5-93.8%). Results land in
`results/shd_sota/` and `EVIDENCE.md`.

## 1. Survey of the strongest SHD methods and their protocols

| Method | SHD test | Protocol | Key ingredients |
|---|---|---|---|
| SpikCommander (2025/26) | 96.41 | no validation set (test-selected) | spiking attention, 0.19M params |
| Pfa-SNN, Sun et al. 2025 | 96.26 +/- 0.08 | unspecified | delays + parameter-free attention |
| Event SSM, Schoene et al. 2024 | 95.9 +/- 0.9 | unspecified | state-space model, not an SNN |
| SE-adLIF, Baronig et al. 2025 | 95.81 +/- 0.56 (test-selected); **93.79 +/- 0.76 clean** (SHD*, 20% of train held out, 20 seeds) | both reported | adaptive LIF with symplectic Euler, 2 recurrent layers, dropout 0.15, no augmentation |
| DCLS delays, Hammouamri et al. 2024 | 95.07 +/- 0.24 | test used as validation | 140 channels (pool 5), 10 ms bins, 2 x 256 LIF (tau 1.005 steps), per-synapse Gaussian delay up to 250 ms with sigma annealed to 0.5, BN, dropout 0.4, softmax summed over time |
| DelRec, 2025 | **93.73 +/- 0.69 clean** (20% of train held out, 10 seeds) | clean | recurrent axonal delays + DCLS feedforward delays, blend + shift augmentation, 150 epochs |
| EventProp + loss shaping, Nowotny et al. 2025 | **93.5 +/- 0.7 clean** (n = 8) | 10-fold leave-one-speaker-out CV; final models trained on the full train file, test read once | input delay line, channel shift +-40 of 700, same-class blend |
| Ours, v17 RSFA (old) | 94.61 best seed (final epoch, not a mean), 92.67 val-picked | random 5% validation | recurrent RSFA, 2 x 512, T = 250 |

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

## 2. In-house design (experiments/shd_sota)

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
