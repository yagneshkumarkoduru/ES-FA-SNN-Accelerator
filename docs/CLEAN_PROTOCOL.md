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
