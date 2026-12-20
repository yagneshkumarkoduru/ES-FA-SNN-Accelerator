#!/bin/bash
# Pilot for the DA-SNN SOTA push: proves the pipeline end to end and measures
# seconds per epoch for candidate sizes, alone and with concurrent jobs.
# Screening only (--no-test): the test file is never evaluated in the pilot.
set -euo pipefail
. /opt/run/code/cloud/sota_common.sh
AUG="--ch-shift 8 --ch-warp 0.1 --t-stretch 0.1 --t-shift 5 --blend 0.5 --drop-bin 0.02"
J=$RUN_OUT/jobs_speed.tsv
: > $J
printf 'sp_lif256\t--tag sp_lif256 --neuron lif --hidden 256,256 --epochs 3 --no-test\n' >> $J
printf 'sp_ad256\t--tag sp_ad256 --hidden 256,256 --epochs 3 --no-test\n' >> $J
printf 'sp_ad256aug\t--tag sp_ad256aug --hidden 256,256 --epochs 3 --no-test %s\n' "$AUG" >> $J
printf 'sp_ad512r\t--tag sp_ad512r --hidden 512,512 --rec 0,1 --epochs 3 --no-test\n' >> $J
printf 'sp_ad256x3\t--tag sp_ad256x3 --hidden 256,256,256 --epochs 3 --no-test\n' >> $J
run_jobs $J 1
J=$RUN_OUT/jobs_conc.tsv
: > $J
for s in 1 2 3; do printf 'cc3_%s\t--tag cc3 --seed %s --hidden 256,256 --epochs 3 --no-test %s\n' $s $s "$AUG" >> $J; done
run_jobs $J 3
# learning sanity: 60 epochs, plain vs augmented, concurrently (validation only)
if [ "${PILOT_LEARN:-1}" = 1 ]; then
J=$RUN_OUT/jobs_learn.tsv
: > $J
printf 'ln_plain\t--tag ln_plain --hidden 256,256 --epochs 60 --no-test --screen-policies\n' >> $J
printf 'ln_aug\t--tag ln_aug --hidden 256,256 --epochs 60 --no-test --screen-policies %s\n' "$AUG" >> $J
printf 'ln_lifaug\t--tag ln_lifaug --neuron lif --hidden 256,256 --epochs 60 --no-test --screen-policies %s\n' "$AUG" >> $J
run_jobs $J 3
fi
python3 - <<'PY'
import json, os, glob, statistics as st
res = os.path.join(os.environ["RUN_OUT"], "results")
rows = {}
for f in sorted(glob.glob(res + "/*/seed_*.json")):
    d = json.load(open(f))
    secs = [h["seconds"] for h in d["history"]]
    key = os.path.basename(os.path.dirname(f)) + "/" + os.path.basename(f)
    last = [h for h in d["history"] if "raw_val_acc" in h]
    rows[key] = {"status": d["status"], "params": d["params"]["total"], "sec_per_epoch": secs,
                 "sec_median_after_first": st.median(secs[1:]) if len(secs) > 1 else secs[0],
                 "selected": d.get("selected"), "last_val": last[-1] if last else None,
                 "val_policy_screen": d.get("val_policy_screen"), "test_evaluated": d["test"]["evaluated_once"]}
json.dump({"pilot": "shd sota da-snn", "commit": os.environ.get("ESFA_GIT_COMMIT"),
           "gpu": open(os.path.join(os.environ["RUN_OUT"], "gpu.txt")).read(), "runs": rows},
          open(os.path.join(os.environ["RUN_OUT"], "summary.json"), "w"), indent=1)
print(json.dumps({k: (v["sec_median_after_first"], v["selected"]) for k, v in rows.items()}, indent=1))
PY
