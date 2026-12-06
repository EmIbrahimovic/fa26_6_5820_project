import csv, sys
sys.path.insert(0,'.')
E='engram/workspace/experiments/'
sc=sys.argv[1]
def load(exp):
    return list(csv.DictReader(open(f'{E}{exp}/results/requests/{sc}.csv')))
def spine(a,b,key,ns=4):
    h = (a * 1_000_003 + b * 7_919 + key * 104_729) & 0xFFFFFFFF
    h ^= h >> 13
    h = (h * 0x5BD1E995) & 0xFFFFFFFF
    h ^= h >> 15
    return h % ns
for exp in sys.argv[2:]:
    R=load(exp)
    # bytes per link over transfer intervals, bucket time 0.5s
    from collections import defaultdict
    T=defaultdict(float); busy=defaultdict(float)
    tmax=max(float(r['transfer_end']) for r in R)
    srcr=defaultdict(float); dstr=defaultdict(float); sp=defaultdict(float); dn=defaultdict(float)
    for r in R:
        a=int(r['prefill_inst']); b=int(r['decode_inst']); kv=float(r['kv_bytes'])
        ra=a//8; rb=b//8; s=spine(a,b,int(r['id']))
        srcr[ra]+=kv; dstr[rb]+=kv; sp[(ra,s)]+=kv; dn[b]+=kv
    print(exp, 'src racks', {k:round(v/1e9) for k,v in sorted(srcr.items())}, 'dst racks', {k:round(v/1e9) for k,v in sorted(dstr.items())})
    print('  spines(src,s)', {k:round(v/1e9) for k,v in sorted(sp.items())})
    vals=sorted(dn.values()); print('  per-decode GB min/max', round(vals[0]/1e9), round(vals[-1]/1e9))
    # throughput timeline: GB delivered per 1s window (assume uniform over transfer)
    W=defaultdict(float)
    for r in R:
        t0=float(r['transfer_start']); t1=float(r['transfer_end']); kv=float(r['kv_bytes'])
        if t1<=t0: continue
        t=t0
        while t<t1:
            nt=min(t1, int(t)+1.0)
            W[int(t)]+=kv*(nt-t)/(t1-t0); t=nt
    print('  GB/s by sec', ' '.join('%d:%.0f'%(k,W[k]/1e9) for k in sorted(W)))
