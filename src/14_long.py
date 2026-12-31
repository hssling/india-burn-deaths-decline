"""Sensitivity: 2014-2015 added; comparison causes; police definition without short-circuit fires; same-state totals."""
import pandas as pd,numpy as np
p=pd.read_csv('data/police_long.csv'); m=pd.read_csv('data/mccd_long.csv'); e=pd.concat([pd.read_csv(f'data/extra_2014_2015/mccd_{y}_burns.csv') for y in (2014,2015)])
b=pd.concat([e,m[m.cause=='burns'][['year','st','sex','n']]]); out={'HR','JK','UP','WB'}        # no column in 2014-15 (HR,JK,UP); false zeros (WB)
for s in 'FM':
    q=p[p.sex==s].pivot_table(index='year',columns='cause',values='n',aggfunc='sum'); po=q.a_fire+q.s_fire
    keep=lambda d:d[(d.sex==s)&~d.st.isin(out)]; pk=keep(p[p.cause.isin(['a_fire','s_fire'])]).groupby('year').n.sum(); ck=keep(b).groupby('year').n.sum()
    print(s,'police all',po.to_dict()); print('  same states police',pk.to_dict()); print('  same states certs ',ck.astype(int).to_dict())
    for a in (2014,2015,2016): print('  %d-2024: police all %.1f%%, same states police %.1f%%, certs %.1f%%; without short circuit %.1f%%; accident %.1f%%, suicide by fire %.1f%%'%(a,100*(po[2024]/po[a]-1),100*(pk[2024]/pk[a]-1),100*(ck[2024]/ck[a]-1),100*((po-q.a_short)[2024]/(po-q.a_short)[a]-1),100*(q.a_fire[2024]/q.a_fire[a]-1),100*(q.s_fire[2024]/q.s_fire[a]-1)))
    print('  comparison causes 2016-2024 %:',{c:round(100*(q[c][2024]/q[c][2016]-1)) for c in ('a_drown','a_fall','a_elec','s_hang','s_poison','s_drown')})
    k=m[m.sex==s].pivot_table(index='year',columns='cause',values='n',aggfunc='sum'); k['nonburn']=k.allinj-k.burns; print('  certs %:',{c:round(100*(k[c][2024]/k[c][2016]-1)) for c in ('burns','drown','fall','selfharm','assault','nonburn','allinj')},'burns share',(100*k.burns/k.allinj).round(1).to_dict())
    print('  fire suicide, all four suicide methods',q.s_fire.to_dict(),(q.s_fire+q.s_hang+q.s_poison+q.s_drown).to_dict(),'hanging',q.s_hang.to_dict())
r=p[p.cause.isin(['a_fire','s_fire'])].groupby(['year','sex']).n.sum().unstack(); print('women per man, police',(r.F/r.M).round(2).to_dict()); c=b.groupby(['year','sex']).n.sum().unstack(); print('women per man, certs',(c.F/c.M).round(2).to_dict())
