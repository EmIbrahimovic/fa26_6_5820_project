"""Mean-only and p99-only geo-mean ratios vs min(early, late) (from refs.json), all 9 scenarios and
excluding the lottery-heavy mc/synth. usage: python decomp.py exp_dir [exp_dir ...]"""
import csv, json, math, sys
ref = json.load(open("engram/refs.json"))["dev"]
for e in sys.argv[1:]:
    rows = {r["scenario"]: r for r in csv.DictReader(open(f"{e}/results/scenarios.csv"))}
    out = []
    for excl in ((), ("mc_oversub8_bg60", "synth_long_poisson")):
        lm = lp = 0.0; k = 0
        for s, r in rows.items():
            if s in excl: continue
            m0 = min(ref["early"][s]["second_mean"], ref["late"][s]["second_mean"])
            p0 = min(ref["early"][s]["second_p99"], ref["late"][s]["second_p99"])
            lm += math.log(float(r["second_mean"]) / m0); lp += math.log(float(r["second_p99"]) / p0); k += 1
        out.append(f"mean {math.exp(lm/k):.4f} p99 {math.exp(lp/k):.4f}")
    print(f"{e.split('/')[-1]:>8}: all9 [{out[0]}]  excl mc/synth [{out[1]}]")
