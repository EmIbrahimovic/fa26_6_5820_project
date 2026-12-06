"""Prefill batch statistics from a requests CSV (whole-prompt mode).
usage: python batches.py <exp_dir> <scenario>"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
b = defaultdict(list)
for r in rows:
    b[(r['prefill_inst'], round(float(r['prefill_start']), 9))].append(r)
busy = sum(float(v[0]['prefill_time']) for v in b.values())
toks = [sum(int(r['prompt_tokens']) for r in v) for v in b.values()]
sizes = [len(v) for v in b.values()]
print(f"batches={len(b)} busy={busy:.1f}s mean_tokens/batch={sum(toks)/len(toks):.0f} mean_prompts/batch={sum(sizes)/len(sizes):.2f}")
per = defaultdict(float)
for (inst, _), v in b.items(): per[inst] += float(v[0]['prefill_time'])
print("busy per inst:", " ".join(f"{k}:{v:.0f}" for k, v in sorted(per.items(), key=lambda x: int(x[0]))))
