"""VQ delivery-estimate accuracy: predicted transfer duration kv/est_bw vs actual, by size.
usage: python vq_acc.py <exp_dir> <scenario>"""
import csv, sys
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
edges = [0, 1024, 2048, 4096, 8192, 1e9]
for lo, hi in zip(edges, edges[1:]):
    rs = [r for r in rows if lo < int(r['prompt_tokens']) <= hi]
    if not rs: continue
    pred = [float(r['kv_bytes'])/float(r['est_bw']) for r in rs]
    act = [float(r['transfer_end'])-float(r['transfer_start']) for r in rs]
    big = [(p, a) for p, a in zip(pred, act) if a > 2.0]
    print(f"({lo},{hi}] n={len(rs)} pred={sum(pred)/len(rs):6.2f} act={sum(act)/len(rs):6.2f}  (act>2s: n={len(big)} pred={sum(p for p,_ in big)/max(1,len(big)):6.2f} act={sum(a for _,a in big)/max(1,len(big)):6.2f})")
