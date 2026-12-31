"""Post hoc fits asked for in review. usage: 17_posthoc.py SEX no2021|end2019|noz|down"""
import sys,json,importlib,numpy as np,pandas as pd
sys.path.insert(0,'src'); M=importlib.import_module('08_model'); N=importlib.import_module('08c_nuts')
sex,mode=sys.argv[1:3]; d=M.load(sex)
if mode=='no2021': d['ok']=d['ok'].copy(); d['ok'][:,[4,5]]=False; d['C']=np.where(d['ok'],d['C'],0)
if mode=='noz': d['z']=d['z']*0
if mode=='end2019':
    P=pd.read_csv('data/police_long.csv').query('sex==@sex').groupby(['cause','year']).n.sum(); Q=pd.read_csv('data/mccd_long.csv').query('sex==@sex').groupby(['cause','year']).n.sum(); f=lambda s,c:np.log(s[c,2019]/s[c,2016])
    nb=lambda y:Q['allinj',y]-Q['burns',y]; d['sP']=float(np.sqrt(np.mean([f(P,c)**2 for c in M.PC]))); d['sC']=float(np.sqrt(np.mean([f(Q,c)**2 for c in('drown','fall','selfharm','assault')]+[np.log(nb(2019)/nb(2016))**2])))
    for k in 'PC': d[k]=d[k][:,:4]
    d['ok']=d['ok'][:,:4]; d['z']=d['z'][:,:4]
if mode in('no2021','end2019','noz'):                                         # keep z centred on the cells in use; drop states with none
    m=np.array([r[o].mean() if o.any() else 0 for r,o in zip(d['z'],d['ok'])]); d['z']=np.where(d['ok'],d['z']-m[:,None],0)
G=N.fit(d,.5,11,warm=800,draw=1000,chains=4,accept=.95,threads=2); g={k:v.reshape((-1,)+v.shape[2:]) for k,v in G.items() if k[0]!='_'}; g['R']=M.post(g,d['sP'],d['sC'],.5)
q=lambda v:np.percentile(v,[2.5,50,97.5]); pc=lambda v:np.round(100*np.expm1(q(v)),1).tolist(); half=np.log1p(.5*np.expm1(g['GP'])); ch=G['GP'].mean(1).std()/G['GP'].std()
out=[]
for lam in ((0,.1,.2,.3) if mode=='down' else (0,)):                          # equal downward mean in both drifts shifts R by a constant; police/certificate difference unchanged
    R=g['R']-np.log(1-lam); out.append(dict(sex=sex,mode=mode,mean_loss=lam,sP=round(d['sP'],3),sC=round(d['sC'],3),real=pc(R),police=pc(g['GP']),cert=pc(g['GC']),D=np.round(q(g['D']),2).tolist(),p=round(float((R<half).mean()),3),go=bool(np.percentile(R-half,97.5)<0),div=G['_div'],chain=round(float(ch),2)))
json.dump(out,open(f'outputs/17_{sex}_{mode}.json','w'),indent=1); [print(json.dumps(o)) for o in out]
