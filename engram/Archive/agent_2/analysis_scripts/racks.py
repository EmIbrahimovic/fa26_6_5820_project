import csv, sys, collections
sc=sys.argv[1]
for d in sys.argv[2:]:
    rows=list(csv.DictReader(open(f'{d}/results/requests/{sc}.csv')))
    src=collections.Counter(); dst=collections.Counter(); pi=collections.Counter()
    for r in rows:
        kv=float(r['kv_bytes'])/1e9
        src[int(r['prefill_inst'])//8]+=kv; dst[int(r['decode_inst'])//8]+=kv; pi[int(r['prefill_inst'])]+=kv
    print(d.split('/')[-1], 'src', {k:round(v) for k,v in sorted(src.items())}, 'dst', {k:round(v) for k,v in sorted(dst.items())}, 'per-pinst', [round(pi[i]) for i in sorted(pi)])
