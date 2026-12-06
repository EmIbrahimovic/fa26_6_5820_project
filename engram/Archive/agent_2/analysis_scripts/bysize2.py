import csv, sys
sc = sys.argv[1]; bins=[float(x) for x in sys.argv[2].split(',')]
for d in sys.argv[3:]:
    rows = list(csv.DictReader(open(f'{d}/results/requests/{sc}.csv')))
    out=[]; lo=0
    for hi in bins+[1e9]:
        s=[r for r in rows if lo<int(r['prompt_tokens'])<=hi]
        if s:
            m=lambda k: sum(float(r[k]) for r in s)/len(s)
            q=sum(float(r['prefill_start'])-float(r['arrival']) for r in s)/len(s)
            out.append(f'<={hi:.0f}: n={len(s)} q={q:.2f} exp={m("exposed_transfer"):.2f} stl={m("second_token_latency"):.2f}')
        lo=hi
    print(d.split('/')[-1], ' | '.join(out))
