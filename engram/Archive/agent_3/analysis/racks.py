"""KV GB per (src rack -> dst rack) and per time window. usage: python racks.py <exp_dir> <scenario> [ipr=8]"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
ipr = int(sys.argv[3]) if len(sys.argv) > 3 else 8
m = defaultdict(float)
for r in rows:
    m[(int(r['prefill_inst'])//ipr, int(r['decode_inst'])//ipr)] += float(r['kv_bytes'])/1e9
print(" ".join(f"{a}->{b}:{v:.0f}GB" for (a, b), v in sorted(m.items())))
