import csv, sys, collections
sc,t0,t1=sys.argv[1],float(sys.argv[2]),float(sys.argv[3])
for d in sys.argv[4:]:
    rows=list(csv.DictReader(open(f'{d}/results/requests/{sc}.csv')))
    b={}
    for r in rows:
        b[(int(r['prefill_inst']), float(r['prefill_start']))]=float(r['prefill_time'])
    busy=collections.Counter()
    for (p,s),t in b.items():
        e=s+t; busy[p]+=max(0,min(e,t1)-max(s,t0))
    last=collections.Counter()
    for (p,s),t in b.items():
        if s<t1+20: last[p]=max(last[p], s+t) if s>=t0 else last[p]
    print(d.split('/')[-1], 'busy frac', [round(busy[p]/(t1-t0),2) for p in sorted(busy)])
