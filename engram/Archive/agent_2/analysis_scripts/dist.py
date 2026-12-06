import csv, sys
rows = list(csv.DictReader(open(sys.argv[1])))
toks = sorted(int(r['prompt_tokens']) for r in rows)
n=len(toks)
print('prompt pct', [toks[int(p*n)] for p in (0,.1,.25,.5,.75,.9,.95,.99)], toks[-1])
print('total tokens', sum(toks))
# work share by size
for th in (512,1024,2048,4096,8192):
    s=[t for t in toks if t<=th]; print(th, len(s)/n, sum(s)/sum(toks))
# arrivals per second
arr=[float(r['arrival']) for r in rows]
T=int(arr[-1])+1
cnt=[0]*T; tk=[0]*T
for r in rows:
    i=int(float(r['arrival'])); cnt[i]+=1; tk[i]+=int(r['prompt_tokens'])
print('dur',arr[-1])
print('rps per s', cnt)
print('ktok per s', [x//1000 for x in tk])
# queue wait over time
qs=[0]*T; stl=[0]*T
for r in rows:
    i=int(float(r['arrival'])); qs[i]+=float(r['prefill_start'])-float(r['arrival']); stl[i]+=float(r['second_token_latency'])
print('mean q per s', [round(qs[i]/max(cnt[i],1),1) for i in range(T)])
print('mean stl per s', [round(stl[i]/max(cnt[i],1),1) for i in range(T)])
