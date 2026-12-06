import csv, sys, glob, os
def load(p):
    with open(p) as f:
        return list(csv.DictReader(f))
def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs)-1, int(p*len(xs)))]
d = sys.argv[1]
for p in sorted(glob.glob(os.path.join(d, 'results/requests/*.csv'))):
    rows = load(p)
    n = len(rows)
    f = lambda k: [float(r[k]) for r in rows]
    stl = f('second_token_latency'); ttft = f('ttft')
    qd = [float(r['prefill_start'])-float(r['arrival']) for r in rows]
    pt = f('prefill_time'); ex = f('exposed_transfer')
    dec = [float(r['second_token'])-max(float(r['prefill_end']), float(r['transfer_end'])) for r in rows]
    mean = lambda xs: sum(xs)/len(xs)
    early = sum(r['bind_mode']=='early' for r in rows)/n
    print(f"{os.path.basename(p)[:-4]:24s} n={n} stl={mean(stl):.3f} p99={q(stl,.99):.3f} | q={mean(qd):.3f} pf={mean(pt):.3f} exp={mean(ex):.3f} dec={mean(dec):.3f} early={early:.2f} tok={mean(f('prompt_tokens')):.0f}")
