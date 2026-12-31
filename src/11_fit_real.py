"""Fit the real data. usage: 11_fit_real.py SEX RHO. Refuses to run unless simulation tests A, B and C passed."""
import sys,json,importlib,numpy as np
sys.path.insert(0,'src'); M=importlib.import_module('08_model')
from numpyro.diagnostics import summary
t=open('outputs/10_simulation_score.txt',encoding='utf-8').read(); assert 'A, B and C all pass: True' in t,'simulation tests not passed'
sex,rho=sys.argv[1],float(sys.argv[2]); d=M.load(sex); N=importlib.import_module('08c_nuts'); G=N.fit(d,rho,2026,warm=1000,draw=2000,chains=4,accept=.95,threads=2); div=G.pop('_div'); G.pop('_steps')
g={k:v.reshape((-1,)+v.shape[2:]) for k,v in G.items()}; g['R']=M.post(g,d['sP'],d['sC'],rho)
sm=summary(G,group_by_chain=True); q=lambda v:np.percentile(v,[2.5,50,97.5]); pc=lambda v:np.round(100*(np.exp(q(v))-1),1).tolist()
raw=lambda a:round(100*(a[:,-1].sum()/a[:,0].sum()-1),1)
half=np.log1p(.5*np.expm1(g['GP']))                      # real fall equal to half the observed police fall
tip=100*(1-np.exp(g['GP']-half))                          # shared recording loss that would leave only that
o=dict(sex=sex,rho=rho,sP=d['sP'],sC=d['sC'],raw_police=raw(d['P']),real=pc(g['R']),police=pc(g['GP']),cert=pc(g['GC']),D_log=np.round(q(g['D']),3).tolist(),
  p_real_over_half=round(float((g['R']<half).mean()),4),tipping_pct=np.round(q(tip),1).tolist(),beta=np.round(q(g['beta']),2).tolist(),
  rhat=round(float(max(np.max(v['r_hat']) for v in sm.values())),3),ess=round(float(min(np.min(v['n_eff']) for v in sm.values()))),div=div)
o['go_rule']=bool(np.percentile(g['R']-half,97.5)<0); json.dump(o,open(f'outputs/fit_{sex}_{rho}.json','w'),indent=1); print(json.dumps(o))
