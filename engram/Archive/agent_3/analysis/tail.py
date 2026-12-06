"""Top-K latency requests. usage: python tail.py <exp_dir> <scenario> [K]"""
import csv, sys
rows = list(csv.DictReader(open(f"{sys.argv[1]}/results/requests/{sys.argv[2]}.csv")))
K = int(sys.argv[3]) if len(sys.argv) > 3 else 20
rows.sort(key=lambda r: -float(r['second_token_latency']))
for r in rows[:K]:
    a = float(r['arrival'])
    print(f"id={r['id']:>5} arr={a:7.2f} tok={r['prompt_tokens']:>6} pinst={r['prefill_inst']:>3} q={float(r['prefill_start'])-a:6.2f} pf={float(r['prefill_time']):5.2f} exp={float(r['exposed_transfer']):6.2f} lat={float(r['second_token_latency']):6.2f}")
