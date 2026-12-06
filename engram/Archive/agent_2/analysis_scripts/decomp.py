import math,csv,sys,os
R='/Users/emira/Projects/fa26_6_5820_project/engram/'
import json
ref=json.load(open(R+'refs.json'))
for e in sys.argv[1:]:
    d=R+'workspace/experiments/'+e
    rows=list(csv.DictReader(open(d+'/results/scenarios.csv')))
    sc={}
    for l in open(d+'/score.txt'):
        k,_,v=l.partition(':')
        try: sc[k.strip()]=float(v)
        except: pass
    rest=[k for k in sc if k not in ('score','wall_s','synth_long_poisson','mc_oversub8_bg60')]
    g=math.exp(sum(math.log(sc[k]) for k in rest)/len(rest))
    print(e, 'score %.4f'%sc['score'], 'excl synth/mc %.4f'%g)
