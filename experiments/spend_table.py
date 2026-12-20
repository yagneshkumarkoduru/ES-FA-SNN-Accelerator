"""Estimate the AWS spend of every ES-FA cloud run of 2026-12-02 from the run ledger.

Inputs (committed): results/ledger_esfa/<run-id>-{launch,start,end,...}.json and
results/ledger_esfa/s3_last_write.json (last write under <run-id>/out/ in S3; the
listing was taken in local time, UTC+05:30, and is converted here).
Instance hours = end record (or, without one, the last S3 write + 2 minutes) minus
the launch time. Prices: spot price recorded by the launcher; on-demand list
prices from the AWS Pricing API, us-east-1 (g6.xlarge 0.8048 USD/h, g4dn.xlarge
0.526 USD/h). Runs with neither an end record nor any output are counted at
3 minutes (they were terminated by hand during bootstrap). EBS and S3 costs are
not included (cents). MODEL: an estimate, not an invoice.

usage: python experiments/spend_table.py
"""
import datetime as dt
import glob
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
L = os.path.join(ROOT, "results", "ledger_esfa")
ON_DEMAND = {"g6.xlarge": 0.8048, "g4dn.xlarge": 0.526, "g6e.xlarge": 1.861}


def t(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def main():
    last = json.load(open(os.path.join(L, "s3_last_write.json")))
    rows = []
    for f in sorted(glob.glob(os.path.join(L, "*-launch.json"))):
        d = json.load(open(f))
        rid = d["run_id"]
        t0 = t(d["launched_utc"])
        endf = os.path.join(L, f"{rid}-end.json")
        intr = os.path.join(L, f"{rid}-spot-interruption.json")
        if os.path.exists(endf):
            t1, how = t(json.load(open(endf))["utc"]), "end record"
        elif os.path.exists(intr):
            t1, how = t(json.load(open(intr))["utc"]), "spot interruption record"
        elif last.get(rid, {}).get("last_out_write_utc"):
            # s3 ls printed local time (UTC+05:30) although the string carries 'Z'
            t1 = t(last[rid]["last_out_write_utc"]) - dt.timedelta(hours=5, minutes=30) + dt.timedelta(minutes=2)
            how = "last S3 write + 2 min"
        else:
            t1, how = t0 + dt.timedelta(minutes=3), "no output: 3 min"
        hours = max(0.0, (t1 - t0).total_seconds() / 3600)
        price = float(d["price_per_h"]) if d["market"] == "spot" else ON_DEMAND[d["instance_type"]]
        rows.append({"run_id": rid, "project": d["project"], "instance": d["instance_type"], "market": d["market"],
                     "usd_per_h": price, "hours": round(hours, 3), "usd": round(hours * price, 2),
                     "end_basis": how, "purpose": d["reason"]})
    tot = {}
    for r in rows:
        tot[r["project"]] = round(tot.get(r["project"], 0) + r["usd"], 2)
    out = {"class": "MODEL (estimate from ledger times and list/spot prices; not an AWS invoice)",
           "runs": rows, "total_usd_by_project": tot, "total_usd": round(sum(tot.values()), 2),
           "total_hours": round(sum(r["hours"] for r in rows), 2)}
    json.dump(out, open(os.path.join(ROOT, "results", "spend_2026-12.json"), "w"), indent=1)
    for r in rows:
        print(f"{r['run_id']:28s} {r['instance']:11s} {r['market']:9s} {r['hours']:6.2f} h {r['usd']:6.2f} USD  {r['end_basis']}")
    print(tot, out["total_usd"], out["total_hours"])


def legacy():
    """2026-09/10 runs (no ledger): duration from first to last S3 write of each run
    prefix (results/ledger_esfa/s3_shd_listing_localtime.txt), device from the console
    header; priced at on-demand c6i.8xlarge 1.36 USD/h (cpu) or g5.xlarge 1.006 USD/h
    (cuda). An upper-bound MODEL: spot use and idle gaps are not known."""
    import collections
    import re
    ts = collections.defaultdict(list)
    for ln in open(os.path.join(L, "s3_shd_listing_localtime.txt")):
        p = ln.split()
        if len(p) < 4:
            continue
        rid = p[3].split("/")[1]
        if re.match(r"2026\d{4}-\d{6}$", rid):
            ts[rid].append(dt.datetime.fromisoformat(p[0] + " " + p[1]))
    rows, tot = [], {"cpu": 0.0, "cuda": 0.0}
    for rid, v in sorted(ts.items()):
        h = (max(v) - min(v)).total_seconds() / 3600
        log = os.path.join(ROOT, "results", "shd_legacy", "s3", rid, "shd_console.log")
        dev = None
        if os.path.exists(log):
            m = re.search(r"device=(\w+)", open(log, errors="replace").read(200000))
            dev = m.group(1) if m else None
        if dev not in tot:
            continue
        usd = h * (1.36 if dev == "cpu" else 1.006)
        tot[dev] += usd
        rows.append({"run_id": rid, "device": dev, "hours": round(h, 2), "usd": round(usd, 2)})
    out = {"class": "MODEL (upper-bound estimate; no ledger existed for these runs)", "runs": rows,
           "usd_cpu": round(tot["cpu"], 2), "usd_cuda": round(tot["cuda"], 2),
           "usd_total": round(tot["cpu"] + tot["cuda"], 2)}
    json.dump(out, open(os.path.join(ROOT, "results", "spend_2026-09_10_legacy.json"), "w"), indent=1)
    print("legacy", out["usd_cpu"], out["usd_cuda"], out["usd_total"], len(rows))


if __name__ == "__main__":
    main()
    legacy()
