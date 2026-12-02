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
