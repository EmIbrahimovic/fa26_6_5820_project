import csv, sys, math
E='engram/workspace/experiments/'
def load(exp, sc):
    return {int(r['id']): r for r in csv.DictReader(open(f'{E}{exp}/results/requests/{sc}.csv'))}
sc=sys.argv[1]; a=load(sys.argv[2],sc); b=load(sys.argv[3],sc)
f=lambda r,k: float(r[k])
def comp(r):
    arr=f(r,'arrival'); ps=f(r,'prefill_start'); pe=f(r,'prefill_end'); te=f(r,'transfer_end'); st=f(r,'second_token')
    return dict(q=ps-arr, pf=pe-ps, exp=max(te-pe,0), dec=st-max(te,pe), tot=st-arr, xfer=te-f(r,'transfer_start'), P=f(r,'prompt_tokens'))
ca={i:comp(r) for i,r in a.items()}; cb={i:comp(r) for i,r in b.items()}
for k in ['q','pf','exp','dec','tot','xfer']:
    print(k, 'A=%.3f B=%.3f'%(sum(c[k] for c in ca.values())/len(ca), sum(c[k] for c in cb.values())/len(cb)))
# by prompt size buckets
bk=[0,512,1024,2048,4096,8192,1e9]
for lo,hi in zip(bk,bk[1:]):
    ids=[i for i in ca if lo<=ca[i]['P']<hi]
    if not ids: continue
    print('P[%d,%d) n=%d  totA=%.3f totB=%.3f expA=%.3f expB=%.3f'%(lo,hi,len(ids),sum(ca[i]['tot'] for i in ids)/len(ids),sum(cb[i]['tot'] for i in ids)/len(ids),sum(ca[i]['exp'] for i in ids)/len(ids),sum(cb[i]['exp'] for i in ids)/len(ids)))
# over time windows
ids=sorted(ca, key=lambda i: f(a[i],'arrival'))
n=len(ids); W=10
for w in range(W):
    s=ids[w*n//W:(w+1)*n//W]
    print('win%d t=%.1f  totA=%.3f totB=%.3f qA=%.3f'%(w,f(a[s[0]],'arrival'),sum(ca[i]['tot'] for i in s)/len(s),sum(cb[i]['tot'] for i in s)/len(s),sum(ca[i]['q'] for i in s)/len(s)))
