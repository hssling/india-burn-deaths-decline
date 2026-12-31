"""Score the simulation tests against the pass marks fixed in docs/model_plan.md."""
import json,glob,numpy as np
res={}; bad=[]
for sc in 'ABCDE':
    o=[r for f in sorted(glob.glob(f'outputs/sim_{sc}_*.json')) for r in json.load(open(f))]; rf={r['i']:r for f in glob.glob(f'outputs/refit/sim_{sc}_*.json') for r in json.load(open(f))}; o=[rf.get(r['i'],r) for r in o]
    if rf: print(sc,'refitted with twice the draws:',{k:(round(v['rhat'],3),round(v['neff'])) for k,v in rf.items()})
    n=len(o); assert n==40 and len({r['i'] for r in o})==40,(sc,n)
    bad+=[(sc,r['i'],round(r['rhat'],3),round(r['neff'])) for r in o if r['rhat']>1.05 or r['neff']<200]
    cov=sum(r['R'][0]<=r['truth']<=r['R'][2] for r in o); fl=sum(r['D'][0]>0 or r['D'][2]<0 for r in o); e=np.array([r['R'][1]-r['truth'] for r in o])
    ok={'A':cov>=34 and abs(e.mean())<=.10,'B':fl<=4,'C':fl>=32,'D':cov>=32,'E':None}[sc]; res[sc]=ok
    print(f"{sc}: covered {cov}/40, flagged {fl}/40, mean error {e.mean():+.3f} (sd {e.std():.3f}), mean width {np.mean([r['R'][2]-r['R'][0] for r in o]):.2f}, max rhat {max(r['rhat'] for r in o):.3f}, min ess {min(r['neff'] for r in o):.0f}, divergences {sum(r['div'] for r in o)} -> {'no pass mark' if ok is None else 'PASS' if ok else 'FAIL'}")
print('data sets breaking the convergence rule:',bad or 'none')
print('A, B and C all pass:',all(res[k] for k in 'ABC') and not bad,'| D passes:',res['D'])
