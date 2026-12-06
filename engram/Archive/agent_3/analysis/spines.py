"""OFFLINE analysis only (the policy never uses the hash): KV GB per (src rack, spine) uplink and
(dst rack, spine) downlink for salt 0, using the topology's ECMP hash. usage: spines.py exp scen"""
import csv, sys
from collections import defaultdict
sys.path.insert(0, ".")
from sim.config import load_config
from sim.topology import Topology
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
topo = Topology(load_config())
up, dn = defaultdict(float), defaultdict(float)
for r in rows:
    a, b = int(r['prefill_inst']), int(r['decode_inst'])
    if topo.path_kind(a, b) != "cross": continue
    k = topo.ecmp_spine(a, b, int(r['id']))
    up[(topo.rack_of(a), k)] += float(r['kv_bytes']) / 1e9
    dn[(topo.rack_of(b), k)] += float(r['kv_bytes']) / 1e9
def show(d, name):
    racks = sorted({x for x, _ in d})
    for rk in racks:
        v = [d.get((rk, k), 0) for k in range(topo.n_spines)]
        print(f"{name} rack{rk}: " + " ".join(f"{x:6.0f}" for x in v) + f"   max/mean={max(v)/(sum(v)/len(v)):.3f}")
show(up, "up"); show(dn, "down")
