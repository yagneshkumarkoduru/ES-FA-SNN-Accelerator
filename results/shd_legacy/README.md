# Legacy SHD runs, 2026-09 to 2026-10 (collected read-only from S3 on 2026-12-21)

`s3/<run-id>/` holds, for every run under the bucket prefix `shd/<run-id>/`,
the console log and the JSON members of its results zips
(`shd_results.zip.d/` = final upload, `shd_results_latest.zip.d/` = last
heartbeat upload). Model checkpoints inside the zips and the code bundles
were not downloaded. `s3/committee_reports/` are the October committee
reports; `s3_tools/` the scripts that ran on the committee instance.
`shd/staging/` (a GTSRB traffic-sign model, another project) is excluded.

`legacy_runs.json` / `legacy_runs.md` index every run and seed
(`python experiments/legacy_runs_table.py <download_dir>`).

Status: SIMULATION, not a clean protocol. These recipes were developed while
the test file was evaluated every epoch, the 5 % validation split shares
speakers with training, and committee members were chosen on test accuracy
(`docs/CLEAN_PROTOCOL.md`, section 1). Fixed-rule final-epoch readings are
indexed for completeness only; they are superseded by the speaker-disjoint
results in `results/shd_sota/`.

Do not quote as test accuracy: `best_sel_acc`, `val_acc`, `ema_val_acc`
(validation split), `elapsed_s` (seconds per epoch), or the per-epoch test
peak (for example 95.14 % in run 20261001-182007, chosen on test). The
"96.14 %" figure that circulated earlier belongs to the GTSRB model.

Fixed-rule summary (final epoch, EMA + 8-copy event-drop TTA, complete runs):
v17 RSFA+HPI+CSMR 512x2 400 ep: 92.56 +/- 1.10 (n = 8, max 94.61);
1024x2 400 ep: 93.12 +/- 0.73 (n = 5, max 93.95); SE-adLIF 1024x2 400 ep:
92.49 +/- 0.57 (n = 2).
