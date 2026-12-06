"""Per-size-class and per-time breakdown of a requests CSV.
usage: python breakdown.py <exp_dir> <scenario>"""
import csv, sys, math
exp, sc = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(f"{exp}/results/requests/{sc}.csv")))
f = lambda r, k: float(r[k])
def stats(rs, label):
    if not rs: return
    n = len(rs)
    q = sum(f(r,'prefill_start')-f(r,'arrival') for r in rs)/n
    pt = sum(f(r,'prefill_time') for r in rs)/n
    ex = sum(f(r,'exposed_transfer') for r in rs)/n
    s2 = sorted(f(r,'second_token_latency') for r in rs)
    tr = sum(f(r,'transfer_end')-f(r,'transfer_start') for r in rs)/n
    print(f"{label:>14} n={n:5d} q={q:6.3f} pf={pt:6.3f} exp={ex:6.3f} xfer={tr:6.3f} mean={sum(s2)/n:6.3f} p99={s2[min(n-1,int(0.99*n))]:6.3f}")
stats(rows, "all")
edges = [0, 512, 1024, 2048, 4096, 8192, 16384, 1e9]
for lo, hi in zip(edges, edges[1:]):
    stats([r for r in rows if lo < f(r,'prompt_tokens') <= hi], f"({lo},{hi}]")
if len(sys.argv) > 3:
    T = float(sys.argv[3])
    tmax = max(f(r,'arrival') for r in rows)
    b = 0
    while b*T <= tmax:
        stats([r for r in rows if b*T <= f(r,'arrival') < (b+1)*T], f"t{b*T:.0f}")
        b += 1
