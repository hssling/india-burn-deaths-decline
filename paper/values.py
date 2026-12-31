"""Every number used in the paper, computed from data/ and outputs/."""
import json,numpy as np,pandas as pd
n=lambda x:f'{x:,.0f}'; p0=lambda x:f'{abs(x):.0f}%'; sg=lambda x:('+' if x>0 else '−' if round(x)<0 else '')+f'{abs(x):.0f}%'
P=pd.read_csv('data/police_long.csv').groupby(['sex','cause','year']).n.sum(); mm=pd.read_csv('data/mccd_long.csv').groupby(['sex','cause','year']).n.sum()
A=pd.read_csv('data/age_change.csv').set_index(['source','cause','sex','age']); PA=pd.read_csv('data/police_age.csv').set_index(['year','cause','sex','age']).n
def pol(s,c,y): return P[s,'a_fire',y]+P[s,'s_fire',y] if c=='burn' else P[s,c,y]
def cer(s,c,y): return mm[s,'allinj',y]-mm[s,'burns',y] if c=='nonburn' else mm[s,c,y]
ch=lambda f,s,c,a=2016,b=2024:100*(f(s,c,b)/f(s,c,a)-1)
F={(s,r):json.load(open(f'outputs/fit_{s}_{r}.json')) for s,r in (('F',0.0),('F',0.5),('F',0.9),('M',0.5))}
iv=lambda v:f'{abs(v[1]):.0f}% (95% interval {rng(v)})'
def rng(v): return f'{abs(v[2]):.0f}% to {abs(v[0]):.0f}%' if v[2]<0 else f'from a {abs(v[0]):.0f}% fall to a {v[2]:.0f}% rise'
real,polm,cerm=F['F',.5]['real'],F['F',.5]['police'],F['F',.5]['cert']; tip=F['F',.5]['tipping_pct']
rc=lambda src,c,s,a:100*A.rate_change[src,c,s,a]
# bound: treat the whole fall in the oldest group as lost recording, and apply it at every age
def bound(src,c,s,a,o): return 100*((1+A.rate_change[src,c,s,a])/(1+A.rate_change[src,c,s,o])-1)
bP=bound('police','fire','F','18-29','60+'); bC=bound('certificates','burns','F','15-34','55+')
allP=100*(pol('F','a_fire',2024)/(1+A.rate_change['police','fire','F','60+'])/pol('F','a_fire',2016)-1)          # counts, all ages, accidental fire
burnshare=lambda y:100*mm['F','burns',y]/mm['F','allinj',y]
age=lambda y:pd.read_csv('data/mccd_age_burns.csv').query('sex=="F" and age!="NS" and year==@y').set_index('age').n
sh=lambda y,ks:100*age(y)[ks].sum()/age(y).sum(); young=lambda y:sh(y,['15-24','25-34']); old=lambda y:sh(y,['55-64','65-69','70+'])
sui4=lambda y:sum(P['F',c,y] for c in ('s_fire','s_hang','s_poison','s_drown'))
up=max(rc('police',c,'F','60+') for c in ('drown','fall','elec')); bUp=100*((1+A.rate_change['police','fire','F','18-29'])*(1+up/100)/(1+A.rate_change['police','fire','F','60+'])-1)   # true rate in oldest assumed to rise as much as the fastest-rising comparison cause
PH={m:json.load(open(f'outputs/17_F_{m}.json')) for m in ('no2021','end2019','noz','down')}
NB=pd.read_csv('data/mccd_age_nonburn.csv').query('sex=="F"').set_index(['year','age']).n; AG={'0-14':['0','1-4','5-14'],'15-34':['15-24','25-34'],'35-54':['35-44','45-54'],'55+':['55-64','65-69','70+']}
_n=lambda g,y:sum(NB[y,a] for a in AG[g])
def nb(g): r=A.loc[('certificates','burns','F',g)]; return 100*(_n(g,2024)/_n(g,2016)/((1+r.count_change)/(1+r.rate_change))-1)          # change in rate, certified non-burn injuries
def bs(g,y): b=age(y)[AG[g]].sum(); return 100*b/(b+_n(g,y))
if __name__=='__main__':
    print('bounds young if all old fall is lost recording',bP,bC,'all ages',allP); print('burn share of certified injury deaths',burnshare(2016),burnshare(2024)); print('young share',young(2016),young(2024),'old',old(2016),old(2024)); print('4 methods',sui4(2016),sui4(2024))
    print('women/men police',pol('F','burn',2016)/pol('M','burn',2016),pol('F','burn',2024)/pol('M','burn',2024))
    for s in 'FM': print(s,{c:round(ch(pol,s,c),1) for c in ('burn','a_fire','s_fire','a_drown','a_fall','a_elec','s_hang')},{c:round(ch(cer,s,c),1) for c in ('burns','drown','fall','selfharm','nonburn')})
    print('comparison causes min/max rate change women 18-29',[round(rc('police',c,'F','18-29'),1) for c in ('drown','fall','elec')],'60+',[round(rc('police',c,'F','60+'),1) for c in ('drown','fall','elec')])
import re
def chk(f): 
    t=open(f'outputs/12_checks_F_{f}.txt',encoding='utf-8').read(); g=lambda k:[float(x) for x in re.search(k+r' \[(.*?)\]',t)[1].split(',')]; return g('real'),g('police'),g('cert'),float(re.search(r'half\) ([\d.]+)',t)[1]),'go True' in t
SIM={m[0]:list(map(float,m[1:])) for m in re.findall(r'^([A-E]): covered (\d+)/40, flagged (\d+)/40, mean error ([+-][\d.]+) \(sd ([\d.]+)\), mean width ([\d.]+)',open('outputs/10_simulation_score.txt',encoding='utf-8').read(),re.M)}
sgi=lambda v:f'{sg(v[1])} ({sg(v[0])} to {sg(v[2])})'
LONG=open('outputs/14_long.txt',encoding='utf-8').read()
def lng(sex,a):
    m=re.search(rf'{a}-2024: police all (-?[\d.]+)%, same states police (-?[\d.]+)%, certs (-?[\d.]+)%; without short circuit (-?[\d.]+)%',LONG.split('\nM police')[0 if sex=='F' else 1]); return list(map(float,m.groups()))
dropped={'AS','JH','MH','UP','WB'}; ms=pd.read_csv('data/mccd_long.csv').query("sex=='F' and cause=='burns' and st not in @dropped").groupby('year').n.sum(); cert5=100*(ms[2024]/ms[2016]-1)
