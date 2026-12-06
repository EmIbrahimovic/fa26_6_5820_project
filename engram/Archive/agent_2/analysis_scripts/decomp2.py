import math,csv,sys,json
R='/Users/emira/Projects/fa26_6_5820_project/engram/'
ref=json.load(open(R+'refs.json'))['dev']
LOT={'synth_long_poisson','mc_oversub8_bg60'}
for e in sys.argv[1:]:
    rows=list(csv.DictReader(open(R+'workspace/experiments/'+e+'/results/scenarios.csv')))
    lm=lp=0; lm7=lp7=0; n7=0
    for r in rows:
        s=r['scenario']
        bm=min(ref['early'][s]['second_mean'],ref['late'][s]['second_mean'])
        bp=min(ref['early'][s]['second_p99'],ref['late'][s]['second_p99'])
        a=math.log(float(r['second_mean'])/bm); b=math.log(float(r['second_p99'])/bp)
        lm+=a; lp+=b
        if s not in LOT: lm7+=a; lp7+=b; n7+=1
    n=len(rows)
    print(e, 'all: mean %.4f p99 %.4f | excl lottery: mean %.4f p99 %.4f' % (math.exp(lm/n), math.exp(lp/n), math.exp(lm7/n7), math.exp(lp7/n7)))
