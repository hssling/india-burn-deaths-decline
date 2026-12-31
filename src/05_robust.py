"""Exploratory follow-up after 04 (not pre-set): erratic states, leave-one-out, police floor."""
import pandas as pd,numpy as np
from scipy.stats import spearmanr
x=pd.read_csv('data/analysis_panel.csv'); f=x[x.sex=='F']
b=f.pivot(index='st',columns='year',values='burns'); inj=f.pivot(index='st',columns='year',values='allinj'); po=f.pivot(index='st',columns='year',values='pol')
big=b.sum(axis=1).sort_values(ascending=False).index[:18]
print('CERT burns women'); print(b.loc[big].astype(int).to_string()); print('CERT all injury women'); print(inj.loc[big].astype(int).to_string())
def ch(t,a,e): return np.log((t[list(e)].sum(axis=1)+.5)/(t[list(a)].sum(axis=1)+.5))
for a,e in (((2016,2017,2018),(2022,2023,2024)),((2016,2017),(2023,2024)),((2016,2017,2018,2019),(2021,2022,2023,2024))):
    k=(b[list(a)].sum(axis=1)>=50)&(po[list(a)].sum(axis=1)>=50); X=ch(po,a,e)[k]; Y=(ch(b,a,e)-ch(inj,a,e))[k]
    r=spearmanr(X,Y); L=[spearmanr(X.drop(s),Y.drop(s))[0] for s in X.index]; print(a[0],a[-1],e[0],e[-1],len(X),'rho %.2f p=%.3f leave-one-out %.2f..%.2f'%(r[0],r[1],min(L),max(L)))
z={'North':['DL','HR','PB','HP','CH','UP','UK','RJ','JK'],'West':['MH','GJ','GA','DN','MP'],'South':['KA','TN','KL','AP','TG','PY','AN','LD'],'East':['BR','JH','OD','WB','CG'],'NE':['AS','AR','MN','ML','MZ','NL','SK','TR']}
for sex in 'FM':
  g=x[x.sex==sex]; B=g.pivot(index='st',columns='year',values='burns').fillna(0); Q=g.pivot(index='st',columns='year',values='pol').fillna(0)
  o=pd.DataFrame({'police':Q.sum(),'cert':B.sum(),'floor_state':np.maximum(B,Q).sum()})
  o['floor_region']=sum(np.maximum(B.reindex(v).fillna(0).sum(),Q.reindex(v).fillna(0).sum()) for v in z.values()); o['missed%_state']=100*(1-o.police/o.floor_state); o['missed%_region']=100*(1-o.police/o.floor_region); print(sex); print(o.round(1).to_string())
print('West Bengal certified burns row:',b.loc['WB'].tolist(), 'injury', inj.loc['WB'].tolist())
