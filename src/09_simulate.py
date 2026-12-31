"""Simulation tests A-E. usage: 09_simulate.py SCENARIO NSIM FIRST_SEED [OUTDIR DRAWS]. Score with 10_score.py. The generator is written separately from the model."""
import sys,json,time,numpy as np,importlib
sys.path.insert(0,'src'); M=importlib.import_module('08_model')
from numpyro.diagnostics import summary
sc=sys.argv[1]; n=int(sys.argv[2]); s0=int(sys.argv[3]); real=M.load('F'); N=importlib.import_module('08c_nuts'); out=[]; t0=time.time(); T=9; xx=np.arange(T)/8
OUT=sys.argv[4] if len(sys.argv)>4 else 'outputs'; base=real['P'][:,:2].mean(1)+1; ratio=np.where(real['ok'].any(1),(real['C'].sum(1)+1)/(np.where(real['ok'],real['P'],0).sum(1)+1),.5)
for i in range(n):
    r=np.random.default_rng(1000*(ord(sc)-64)+s0+i); S=len(base)
    R=np.log1p(-r.uniform(0,.8)) if sc in 'AD' else {'B':np.log(.25),'C':np.log(.8),'E':np.log(.8)}[sc]
    path=np.r_[0,np.cumsum(r.dirichlet(np.ones(8)*3))]*R; path[4:6]+=r.normal(0,.08)            # uneven yearly path
    if sc in 'AD':
        L=np.linalg.cholesky([[1,.5],[.5,1]]); w=np.cumsum(L@r.normal(size=(2,8)),1)/np.sqrt(8); dP=np.r_[0,real['sP']*w[0]]; dC=np.r_[0,real['sC']*w[1]]
    elif sc=='B': dP=dC=np.zeros(T)
    elif sc=='C': dP=np.log(.4)*xx; dC=np.zeros(T)
    else: dP=dC=np.log(.35)*xx
    dev=(lambda s:r.standard_t(3,S)*s/np.sqrt(3)) if sc=='D' else (lambda s:r.normal(0,s,S))
    u,vp,vc=dev(.35),dev(.25),dev(.4); wt=base/base.sum(); truth=path[-1]+np.log((wt*np.exp(u)).sum())
    lp=np.log(base)[:,None]+path+dP+(u+vp)[:,None]*xx; lc=np.log(base*ratio)[:,None]+path+dC+(u+vc)[:,None]*xx+.6*real['z']
    nb=lambda mu,f:r.poisson(mu*r.gamma(1/f**2,f**2,mu.shape))
    P=nb(np.exp(lp),.18); C=nb(np.exp(lc),.4)
    if sc=='D': k=r.random(C.shape)<.05; C=np.where(k,r.binomial(C,.3),C)
    t1=time.time(); d=dict(real,P=P.astype(float),C=np.where(real['ok'],C,0).astype(float)); G=N.fit(d,.5,1000*ord(sc)+s0+i,draw=int(sys.argv[5]) if len(sys.argv)>5 else 750)
    g={k:v.reshape((-1,)+v.shape[2:]) for k,v in G.items() if k[0]!='_'}; g['R']=M.post(g,d['sP'],d['sC'],.5,s0+i)
    q=lambda k:np.percentile(g[k],[2.5,50,97.5]).tolist(); sm=summary({k:G[k] for k in ('mPT','D','GP','tu','tp','tc')},group_by_chain=True)
    out.append(dict(i=s0+i,truth=float(truth),R=q('R'),D=q('D'),GP=q('GP'),rhat=float(max(v['r_hat'] for v in sm.values())),neff=float(min(v['n_eff'] for v in sm.values())),div=G['_div']))
    json.dump(out,open(f'{OUT}/sim_{sc}_{s0}.json','w')); print(sc,s0+i,'rhat %.3f ess %.0f div %d'%(out[-1]['rhat'],out[-1]['neff'],out[-1]['div']),'steps %.0f'%G['_steps'],f'{time.time()-t1:.0f}s',flush=True)
