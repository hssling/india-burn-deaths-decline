"""Checks after the main fit (exploratory). usage: 12_checks.py SEX drift|base|drop. Yearly totals the model predicts against the real ones; harsher drift (x1.5); without the five false-zero states."""
import sys,importlib,numpy as np
sys.path.insert(0,'src'); M=importlib.import_module('08_model'); N=importlib.import_module('08c_nuts')
sex,mode=sys.argv[1:3]; d=M.load(sex)
if mode=='drift': d.update(sP=1.5*d['sP'],sC=1.5*d['sC'])
if mode=='drop': k=np.array([s not in ('AS','JH','MH','UP','WB') for s in d['S']]); d.update(S=[s for s,q in zip(d['S'],k) if q],**{v:d[v][k] for v in ('P','C','ok','z')})
G=N.fit(d,.5,7,warm=800,draw=1000,chains=4,accept=.95,threads=2); g={k:v.reshape((-1,)+v.shape[2:]) for k,v in G.items() if k[0]!='_'}; g['R']=M.post(g,d['sP'],d['sC'],.5)
q=lambda v:np.percentile(v,[2.5,50,97.5]); pc=lambda v:np.round(100*np.expm1(q(v)),1).tolist(); half=np.log1p(.5*np.expm1(g['GP']))
rh=max(abs(G[k].mean(1).std(0,ddof=1)/G[k].std()) for k in ('GP','GC','D')); print(sex,mode,'real',pc(g['R']),'police',pc(g['GP']),'cert',pc(g['GC']),'D',np.round(q(g['D']),2).tolist(),'go',bool(np.percentile(g['R']-half,97.5)<0),'P(real fall > half) %.3f'%(g['R']<half).mean(),'div',G['_div'],'between-chain sd/sd %.2f'%rh)
print('  raw police %.1f%%'%(100*(d['P'][:,-1].sum()/d['P'][:,0].sum()-1)),'noise police',np.round(q(g['fp']),2).tolist(),'certificates',np.round(q(g['fc']),2).tolist())
if mode=='base':
    r=np.random.default_rng(1); T=9; x=np.arange(T)/8-.5; n=len(g['D']); z0=np.zeros((n,1)); c=lambda v:v-v.mean(1,keepdims=True); mP=c(np.hstack([z0,g['mP']])); mC=c(np.hstack([z0,g['mP']+g['dd']]))
    for nm,l,f,Y,ok in (('police',g['a'][...,None]+mP[:,None]+g['kp'][...,None]*x,g['fp'],d['P'],np.ones_like(d['ok'])),('certificates',g['b'][...,None]+mC[:,None]+g['kc'][...,None]*x+g['beta'][:,None,None]*d['z'],g['fc'],d['C'],d['ok'])):
        k=(1/(f**2+1e-4))[:,None,None]; y=r.poisson(np.exp(l)*r.gamma(np.broadcast_to(k,l.shape))/k)*ok; t=y.sum(1); lo,md,hi=np.percentile(t,[2.5,50,97.5],axis=0); O=(Y*ok).sum(0); cl,ch=np.percentile(y,[2.5,97.5],axis=0)
        print('  ',nm,'yearly totals inside 95%%: %d/9; cells inside 95%%: %.0f%%'%(((O>=lo)&(O<=hi)).sum(),100*(((Y>=cl)&(Y<=ch))[ok]).mean())); print('     real     ',O.astype(int).tolist()); print('     predicted',md.astype(int).tolist())
        res=np.log((Y+.5)/(np.exp(l).mean(0)+.5)); big=np.abs(np.where(ok,(Y-np.exp(l).mean(0)),0)); ii=np.dstack(np.unravel_index(np.argsort(-big.ravel())[:5],big.shape))[0]; print('     largest misses',[(d['S'][i],2016+int(j),int(Y[i,j]),int(np.exp(l[:,i,j]).mean())) for i,j in ii])
