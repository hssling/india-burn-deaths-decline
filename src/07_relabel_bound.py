"""Test 3 completed. How much of the fall in women's police burn deaths could be hidden elsewhere? Dowry deaths = victims, all methods (Crime in India 2016 Table 3A.2(i); 2019 Table 3A.2(i); 2024 Vol I, PDF p. 343)."""
import pandas as pd
p=pd.read_csv('data/police_long.csv'); f=p[p.sex=='F'].groupby(['cause','year']).n.sum().unstack(); burn=f.loc['a_fire']+f.loc['s_fire']
dow={2016:7628,2019:7162,2024:5811}
for a,b in ((2014,2024),(2016,2024),(2016,2019)):
    fall=burn[a]-burn[b]; r={k:int(f.loc[k,b]-f.loc[k,a]) for k in ('a_unknown','a_misc','a_expl','a_elec')}
    if a in dow and b in dow: r['dowry']=dow[b]-dow[a]
    pre=sum(max(0,r[k]) for k in ('a_unknown','a_misc') ) + max(0,r.get('dowry',0)); ext=sum(max(0,v) for v in r.values())
    print(f'{a}-{b}: fall {fall} ({100*fall/burn[a]:.0f}%), changes {r}; pre-set bound {100*pre/fall:.0f}%, wider bound {100*ext/fall:.0f}%')
# every state separately: sum of positive state-level rises, a much harsher bound
s=p[p.sex=='F'].pivot_table(index=['st','cause'],columns='year',values='n',aggfunc='sum').fillna(0)
for a,b in ((2014,2024),(2016,2024)):
    A=lambda k:(s.xs(k,level='cause')[b]-s.xs(k,level='cause')[a])
    bf=-(A('a_fire')+A('s_fire')); up=(A('a_unknown')+A('a_misc')).clip(lower=0); cap=pd.concat([up,bf.clip(lower=0)],axis=1).min(axis=1)
    print(a,b,'state-by-state harsh bound',round(100*cap.sum()/bf.sum()),'%; top',cap.sort_values(ascending=False).head(5).astype(int).to_dict())
