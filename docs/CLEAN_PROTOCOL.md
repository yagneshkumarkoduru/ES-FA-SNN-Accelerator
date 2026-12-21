# SHD clean protocol and in-house small-model family

Status: work in progress on branch `research/esfa-clean`. Results tables are
filled from `results/shd_clean/*/aggregate.json`; every number below has a
JSON behind it.

## 1. Why the old numbers are not clean

The v17 to v23 single-model numbers in `EVIDENCE.md` (93.60 raw, 93.95
EMA+TTA8) were read from the test file: `benchmark_shd_v17.py` evaluates test
after every epoch and its "best test" and final readings were what got
reported. The script does carve a 5% validation split, but it is a random
sample of the train file. That split shares speakers (and near-identical
repetitions) with training and saturates: in the seed 42 1024x2 run the
validation accuracy is 94.1-99.5% over epochs 125-400 (most epochs above
98%) while test moves between 86.7% and 93.7%, and the validation-selected
checkpoint (epoch 177, val 99.51%) scores 90.95% on test against 93.60% at
the final epoch (`results/cloud_v17_20260924_185307`, local, git-ignored). A random-sample split therefore cannot rank
checkpoints, which is why the old campaign fell back on the test file.

## 2. Split

SHD ships only a train file (8,156 samples) and a test file (2,264 samples).
The test file contains speakers that never occur in the train file, so test
accuracy measures generalisation to unseen speakers. The validation set must
reproduce that shift, so we hold out whole training speakers
(speaker-disjoint split):

* Rule (fixed before any run, `data.choose_val_speakers`): among subsets of at
  most two training speakers, take the one whose share of training samples is
  closest to 15%; ties go to fewer speakers, then smaller ids. Only the train
  file is used for the decision.
* The chosen speakers, sample counts and a hash of the validation indices are
  written into every result JSON (`split` block).
* `--split random` (stratified random 15%) exists only for comparison and is
  not used for any reported model.

## 3. Selection and test discipline

* Hyperparameter screens run with `--no-test`: the test raster is never
  evaluated.
* Within a run, the checkpoint is the best validation accuracy (tie: lower
  validation loss) among epochs in which the model is in its deployable form
  (delays hardened, integer mode for QAT runs).
* Test is evaluated once per final model, at the end of the run, and written
  to the seed JSON with `evaluated_once: true`. For integer models the same
  checkpoint is also run through the numpy integer path; both readings come
  from the same single selected checkpoint.
* At least three seeds per reported configuration; mean, std and every seed
  are in `aggregate.json`.

## 4. Speaker-fold cross-validation (from 2026-12-02, small-model batch 2)

The first small-model final (90.26 +/- 1.35 test, `EVIDENCE.md`) showed that a
single two-speaker validation split ranks checkpoints coarsely: per-seed
validation accuracy barely tracked test. From batch 2 on, and fixed before
any test read of batch 2:

* Folds (`data.speaker_folds`, train file only): the 10 training speakers are
  sorted by sample count and paired largest with smallest, giving 5 folds of
  two speakers each: [2, 6], [3, 11], [0, 7], [1, 10], [8, 9] (1445-1720
  samples per fold). `--split fold --val-fold k` holds out fold k.
* Configuration choice: every screened configuration is trained once per fold
  (screening seeds 300 + k, `--no-test`). `cv_select.py` averages the per-epoch
  EMA validation accuracy over the 5 folds (so every training sample is a
  validation sample exactly once), restricts it to deployable epochs, smooths
  it with a 5-epoch moving average, scores the configuration by the maximum
  and records the argmax epoch E*.
* Checkpoint rule: the final runs deploy the EMA weights of epoch E*
  (`--select-epoch E* --select-weights ema`); there is no per-run selection on
  the two held-out speakers.
* Final runs: seeds 1-5, seed s holds out fold s - 1 (same training-set size as
  in the cross-validation), test evaluated once per seed.

## 5. Batch 3 rules (fixed 2026-12-02, before any batch-3 test read)

* Screen 4 trains six configurations on the same 5 speaker folds and screening
  seeds (300 + fold) as screen 3, all with QAT, the softmax-sum readout loss and
  strong augmentation: 2x96, 1x150, 1x128 + rate penalty, 2x96 + rate penalty,
  1x150 + rate penalty, and 1x128 with an 18-bit state (`--state-bits 18`,
  wrap-around at 18 instead of 16 bits). The candidate set for the final is
  these six plus screen 3's F5 (1x128, same folds and seeds); the choice and E*
  follow section 4 (`cv_select.py`, highest CV score).
* Two finals are run for the chosen configuration and both are reported:
  - **Final A (held-out fold):** seeds 1-5, seed s holds out fold s - 1, EMA
    weights at E* (as in section 4).
  - **Final B (all speakers):** seeds 1-5, trained on all 10 training speakers
    (`--split all`), same schedule (the cosine learning-rate schedule is set by
    the same total epoch count), EMA weights at epoch E*, training stops at E*.
    There is no validation set and nothing is chosen per run; E* and the
    configuration come only from the cross-validation. This is closer to how
    published SHD results train (full training file).
  Neither final is chosen over the other after seeing test; both are reported.

## 6. Batch 4 rules (fixed 2026-12-21, before any batch-4 test read)

Purpose: efficiency operating points for the event-driven FPGA core (one
recurrent layer, binary or count input) plus the pre-registered batch-3
finals. Entry: `cloud/entry_small_batch4.sh`.

* Batch-3 finals of G1 exactly as in section 5 (Final A and Final B, E* = 276).
* Final A of G3 (1x128 + rate penalty, E* = 300 from screen 4). It is an
  additional operating point (fewer hidden spikes), not a replacement for the
  section-5 choice.
* Screen 5 (validation only, `--no-test`, folds 0-4, seeds 300 + fold):
  B1 = F5 with `--binary-input` (each active (step, channel) is one event),
  B2 = G3 with `--binary-input`. Each configuration's own E* comes from
  `cv_select.py` on the screen-5 results; Final A of B1 and of B2 is run at
  that E*, on the instance, without looking at test.
* Reporting: every final is reported as its own point on the accuracy versus
  synaptic-operations (and FPGA cycles) plane. No point is chosen over another
  after seeing test, and the small-model headline stays final 2 (F5) unless a
  point is better on validation and on the pre-stated axis; all are listed.
