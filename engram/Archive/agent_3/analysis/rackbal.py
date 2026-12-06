"""Committed-but-undelivered KV GB per source rack over time (bytes whose transfer has started or is
pending, approximated as uniform delivery over [transfer_start, transfer_end]). usage: rackbal.py exp scen [bin]"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
B = float(sys.argv[3]) if len(sys.argv) > 3 else 2.0
T = max(float(r['transfer_end']) for r in rows)
out = []
t = 0.0
imb = []
while t < T:
    rem = defaultdict(float)
    for r in rows:
        s, e, kv = float(r['transfer_start']), float(r['transfer_end']), float(r['kv_bytes'])
        if s <= t < e:
            rem[int(r['prefill_inst']) // 8] += kv * (e - t) / (e - s)
    a, b = rem.get(0, 0) / 1e9, rem.get(1, 0) / 1e9
    if a + b > 5: imb.append(abs(a - b) / (a + b))
    out.append(f"t={t:5.1f} rack0={a:6.1f}GB rack1={b:6.1f}GB")
    t += B
print("\n".join(out))
print("mean |imbalance| when >5GB in flight:", sum(imb) / max(1, len(imb)))
