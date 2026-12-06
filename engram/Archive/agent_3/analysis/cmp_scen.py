"""Compare scenarios.csv of experiments: python cmp_scen.py exp_dir1 exp_dir2 ... [--cols a,b]"""
import csv, sys
args = [a for a in sys.argv[1:] if not a.startswith("--")]
cols = "ratio,second_mean,second_p99,ttft_mean,exposed_mean,exposed_p99,prefill_queue_mean".split(",")
for a in sys.argv[1:]:
    if a.startswith("--cols="): cols = a[7:].split(",")
data = {e: {r["scenario"]: r for r in csv.DictReader(open(f"{e}/results/scenarios.csv"))} for e in args}
scen = list(next(iter(data.values())).keys())
for s in scen:
    print(s)
    for e in args:
        r = data[e].get(s)
        if r: print(f"   {e.split('/')[-1]:>10} " + " ".join(f"{c[:10]}={float(r[c]):7.3f}" for c in cols))
