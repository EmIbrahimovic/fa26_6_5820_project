"""Approximate KV throughput per time bin (each flow spread uniformly over its transfer) and
number of active KV flows per source rack. usage: python netutil.py <exp_dir> <scenario> [bin=1] [ipr=8]"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
B = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
ipr = int(sys.argv[4]) if len(sys.argv) > 4 else 8
thr = defaultdict(float); act = defaultdict(lambda: defaultdict(float))
for r in rows:
    s, e, kv = float(r['transfer_start']), float(r['transfer_end']), float(r['kv_bytes'])
    rack = int(r['prefill_inst']) // ipr
    if e <= s: continue
    rate = kv / (e - s)
    b = int(s // B)
    while b * B < e:
        lo, hi = max(s, b * B), min(e, (b + 1) * B)
        thr[b] += rate * (hi - lo)
        act[b][rack] += (hi - lo) / B
        b += 1
for b in sorted(thr):
    print(f"t={b*B:5.1f} KV={thr[b]/B/1e9:6.1f} GB/s  flows/rack=" + " ".join(f"{k}:{v:5.1f}" for k, v in sorted(act[b].items())))
