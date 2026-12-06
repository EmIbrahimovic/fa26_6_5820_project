"""Where do small prompts spend prefill time? usage: python smallpf.py <exp_dir> <scenario> [max_tok=512] [reserved insts]"""
import csv, sys
from collections import defaultdict
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
mx = int(sys.argv[3]) if len(sys.argv) > 3 else 512
res = set(sys.argv[4].split(",")) if len(sys.argv) > 4 else {"1", "9"}
b = defaultdict(list)
for r in rows:
    b[(r['prefill_inst'], round(float(r['prefill_start']), 9))].append(r)
st = defaultdict(lambda: [0, 0.0, 0.0, 0.0, 0])
for key, v in b.items():
    tok = sum(int(r['prompt_tokens']) for r in v)
    big = max(int(r['prompt_tokens']) for r in v)
    for r in v:
        if int(r['prompt_tokens']) <= mx:
            s = st["res" if key[0] in res else "unres"]
            s[0] += 1; s[1] += float(r['prefill_time']); s[2] += tok; s[3] += float(r['prefill_start']) - float(r['arrival']); s[4] += big
for k, (n, pf, tok, q, big) in st.items():
    print(f"{k}: n={n} pf={pf/n:.3f} batch_tokens={tok/n:.0f} largest_in_batch={big/n:.0f} q={q/n:.3f}")
