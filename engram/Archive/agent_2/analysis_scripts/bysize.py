import csv, sys
sc = sys.argv[1]
for d in sys.argv[2:]:
    rows = list(csv.DictReader(open(f'{d}/results/requests/{sc}.csv')))
    bins=[(0,512),(512,2048),(2048,4096),(4096,1e9)]
    out=[]
    for lo,hi in bins:
        s=[r for r in rows if lo<int(r['prompt_tokens'])<=hi]
        q=sum(float(r['prefill_start'])-float(r['arrival']) for r in s)/len(s)
        st=sum(float(r['second_token_latency']) for r in s)/len(s)
        out.append(f'<= {hi:.0f}: n={len(s)} q={q:.2f} stl={st:.2f}')
    print(d.split('/')[-1], ' | '.join(out))
