"""Prefill batch efficiency (ms per token) by batch fill, and busy time spent in batches that
started while the instance had a queue (burst periods). usage: python batch_eff.py <exp_dir> <scenario>"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
b = defaultdict(list)
for r in rows:
    b[(r['prefill_inst'], round(float(r['prefill_start']), 9))].append(r)
bins = defaultdict(lambda: [0, 0.0, 0])
qbusy = qtok = 0.0
for (inst, st), v in b.items():
    tok = sum(int(r['prompt_tokens']) for r in v)
    t = float(v[0]['prefill_time'])
    queued = any(float(r['prefill_start']) - float(r['arrival']) > 0.05 for r in v)
    if queued:
        qbusy += t; qtok += tok
    k = min(tok // 2048, 3)
    bins[k][0] += tok; bins[k][1] += t; bins[k][2] += 1
for k in sorted(bins):
    tok, t, n = bins[k]
    print(f"fill {k*2048:5d}-{(k+1)*2048 if k < 3 else 8192:5d}: batches={n:4d} busy={t:6.1f}s ms/tok={t/tok*1000:.4f}")
tt = sum(v[0] for v in bins.values()); bt = sum(v[1] for v in bins.values())
print(f"all: busy={bt:.1f}s ms/tok={bt/tt*1000:.4f};  queued batches: busy={qbusy:.1f}s ms/tok={qbusy/qtok*1000:.4f}")
