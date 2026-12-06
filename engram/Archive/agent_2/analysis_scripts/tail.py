import csv, sys
for f in sys.argv[1:]:
    rows = list(csv.DictReader(open(f)))
    rows.sort(key=lambda r: -float(r['second_token_latency']))
    k = max(1,len(rows)//100)
    print(f.split('/')[-1], 'p99 set (top 2%):')
    for r in rows[:2*k:max(1,k//5)]:
        print('  arr=%.2f tok=%s q=%.2f pf=%.2f exp=%.2f stl=%.2f' % (float(r['arrival']), r['prompt_tokens'], float(r['prefill_start'])-float(r['arrival']), float(r['prefill_time']), float(r['exposed_transfer']), float(r['second_token_latency'])))
