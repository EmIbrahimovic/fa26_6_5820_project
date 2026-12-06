import csv, sys, collections
sc=sys.argv[1]
for d in sys.argv[2:]:
    rows=list(csv.DictReader(open(f'{d}/results/requests/{sc}.csv')))
    b={}
    for r in rows:
        b[(r['prefill_inst'], r['prefill_start'])]=(float(r['prefill_time']), b.get((r['prefill_inst'], r['prefill_start']),(0,0))[1]+int(r['prompt_tokens']))
    tot=sum(v[0] for v in b.values()); tok=sum(v[1] for v in b.values())
    per=collections.Counter()
    for (p,_),v in b.items(): per[int(p)]+=v[0]
    print(d.split('/')[-1], 'batches',len(b),'busy %.1f s'%tot, 'tok/s %.0f'%(tok/tot), 'per-inst', [round(per[i],1) for i in sorted(per)])
