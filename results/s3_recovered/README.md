# Runs recovered from the cloud run bucket (2026-12-02)

These 20 SHD training runs finished on cloud instances and uploaded their
results to the project's S3 run bucket, but their result folders were never
copied into this repository. They were recovered read-only on 2026-12-02.

Each folder is named by run ID and holds:

- `shd_console.log`: the full console log of the run (config line, per-epoch
  train/val/test lines, FINAL line).
- `shd_results.zip/` (and `shd_results_latest.zip/` where present): the JSON
  members of the run's results zip (`seed_*.json`, `aggregate.json`).
  Checkpoints (`.pt`) were left in S3.

Runs: 20260917-205308, 20260920-222241, 20260922-172704, 20260923-160305,
20260924-045618, 20260924-144335, 20260927-203821, 20260928-203557,
20261001-182007, 20261002-084558, 20261002-084746, 20261004-205850,
20261008-155944, 20261008-160131, 20261008-160333, 20261008-160420,
20261008-160558, 20261008-160721, 20261008-160822, 20261008-163201.

## Best seed (not a result): run 20261008-160721, seed 42

Correction 2026-12-21: this is the maximum over the 8 seeds of the 512x2
recipe under the fixed final-epoch rule (seed mean 92.56% +/- 1.10), and the
recipe was developed while reading the test file. It is not a headline.

Config (from the console log): v17 training, RSFA neuron, HPI and CSMR on,
hidden 512 x 2 layers, T=250 at 4.0 ms, 400 epochs, batch 64, lr 0.01 to 1e-5
cosine, EMA 0.999, TTA 8, val_fraction 0.05.

| Readout on the official SHD test split | Accuracy |
|---|---|
| Final epoch, EMA weights + TTA8 (fixed protocol) | **94.61%** |
| Final epoch, raw weights | 94.39% |
| Final epoch, EMA weights | 94.21% |
| Final epoch, EMA weights, int16 | 94.17% |
| Checkpoint picked on the validation split (epoch 284) | 92.67% |

The 94.61% readout uses the same fixed protocol as the earlier 93.95% headline
(final epoch, EMA, TTA8). No epoch was chosen by looking at test accuracy.
It is the best seed among the runs that used this protocol, so it is a best-seed
reading, not a seed mean and not a result. Source: `20261008-160721/shd_results.zip/results/shd_v23_rsfa/seed_42.json`
(`tta_test_acc`, `ema_test_acc`, `final_test_acc`, `best_test_acc`).

## Values that must not be quoted as test accuracy

- Run 20261001-182007, seed 999 reaches 95.14% test at epoch 460, but that is
  the per-epoch test peak (chosen on test). Its validation-picked checkpoint
  scores 92.80% and its final EMA+TTA8 92.67%.
- `best_sel_acc`, `val_acc` and `ema_val_acc` are the 5% validation split drawn
  from training speakers and often reach 99 to 100%.
- `elapsed_s` is seconds per epoch; values between 96 and 100 are common.
