"""Pre-set tests 1-6. Base 2016-18, end 2022-24."""
import pandas as pd,numpy as np
from scipy.stats import spearmanr
rng=np.random.default_rng(1)
m=pd.read_csv('data/mccd_long.csv').pivot_table(index=['st','sex','year'],columns='cause',values='n',aggfunc='sum')
p=pd.read_csv('data/police_long.csv').pivot_table(index=['st','sex','year'],columns='cause',values='n',aggfunc='sum').fillna(0)
p['pol']=p.a_fire+p.s_fire; p['pol_ns']=p.a_fire-p.a_short+p.s_fire
x=m.join(p[['pol','pol_ns','a_fire','s_fire','s_hang','s_poison','s_drown','a_unknown','a_misc','a_drown','a_fall','a_elec']],how='inner').reset_index()
W={'b':(2016,2018),'e':(2022,2024)}
def agg(v,sex,w): 
    q=x[(x.sex==sex)&x.year.between(*W[w])]; return q.groupby('st')[v].sum()
def tab(sex,num='burns',pol='pol',lo=50):
    d=pd.DataFrame({k+w:agg(v,sex,w) for k,v in (('m',num),('p',pol),('inj','allinj')) for w in 'be'}).fillna(0)
    d=d[(d.mb>=lo)&(d.pb>=lo)]; d['dm']=np.log((d.me+.5)/(d.mb+.5)); d['dp']=np.log((d.pe+.5)/(d.pb+.5)); d['dsh']=d.dm-np.log(d.inje/d.injb); return d
def slope(X,Y,w): 
    f=lambda i:np.polyfit(X[i],Y[i],1,w=np.sqrt(w[i]))[0]; n=len(X); b=[f(rng.integers(0,n,n)) for _ in range(4000)]; return f(np.arange(n)),*np.percentile(b,[2.5,97.5])
for sex in 'FM':
  for pol in ('pol','pol_ns'):
    d=tab(sex,pol=pol); w=1/(1/d.mb+1/(d.me+.5)+1/d.pb+1/(d.pe+.5)); 
    for lab in ('dm','dsh'):
        s=slope(d.dp.values,d[lab].values,w.values); r=spearmanr(d.dp,d[lab])
        print(f'T1 {sex} {pol:6} {lab:3} n={len(d)} slope {s[0]:.2f} ({s[1]:.2f} to {s[2]:.2f}) rho {r[0]:.2f} p={r[1]:.3f} | pooled police {100*(d.pe.sum()/d.pb.sum()-1):.0f}% cert {100*(d.me.sum()/d.mb.sum()-1):.0f}%')
d=tab('F',lo=20); d['ratio_b']=d.mb/d.pb; d['ratio_e']=d.me/d.pe; d['police%']=100*(np.exp(d.dp)-1); d['cert%']=100*(np.exp(d.dm)-1)
print(d[['pb','pe','police%','mb','me','cert%','ratio_b','ratio_e']].sort_values('pb',ascending=False).round(2).to_string())
q=x.groupby(['sex','year'])[['burns','allinj','pol','s_hang','s_poison','s_drown','s_fire','a_unknown','a_misc']].sum()
q['burn%inj']=100*q.burns/q.allinj; q['cert/pol']=q.burns/q.pol; print(q.round(2).to_string())
P=p.reset_index().groupby(['sex','year']).sum(numeric_only=True); f=P.loc['F']; 
fall=f.pol[2014]-f.pol[2024]; up={k:max(0,f[k][2024]-f[k][2014]) for k in ('a_unknown','a_misc','a_drown','a_elec','a_fall')}
print('T3 fall in women',fall,'rises',up); f=f.assign(allsui=f.s_fire+f.s_hang+f.s_poison+f.s_drown); print((f[['s_fire','s_hang','s_poison','s_drown','allsui']]).to_string())
x.to_csv('data/analysis_panel.csv',index=False)
