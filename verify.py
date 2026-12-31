"""Independent check: recomputes the reported results from data/ and outputs/ without values.py or tables.py, and compares them with docs/reported_results.json."""
import csv,json,re,collections as C
def rows(f): return list(csv.DictReader(open(f,encoding='utf-8')))
P,Q=C.Counter(),C.Counter()
for r in rows('data/police_long.csv'): P[r['sex'],r['cause'],int(r['year'])]+=int(float(r['n'] or 0))
bad={'AS','JH','MH','UP','WB'}; Q5=C.Counter()
for r in rows('data/mccd_long.csv'):
    k=(r['sex'],r['cause'],int(r['year'])); n=int(float(r['n'] or 0)); Q[k]+=n; Q5[k]+=n*(r['st'] not in bad)
g=C.Counter({(r['source'],r['cause'],r['sex'],r['age'],y):float(r[y]) for r in rows('data/age_change.csv') for y in ('n2016','n2024','rate_change')})
J=json.load(open('docs/reported_results.json',encoding='utf-8')); T,TB,AB=set(J['statements']),J['tables'],[None,None,J['table_A3']]; used=set(); ok=n=0
def has(s):
    global ok,n
    n+=1; h=s in T; used.add(s); ok+=h
    if not h: print('NOT AS REPORTED:',s)
c=lambda x:f'{x:,}'; pc=lambda a,b:round(100*(b-a)/a); s=lambda x:('+' if x>0 else '−')+f'{abs(x)}%'
B=lambda x,y:P[x,'a_fire',y]+P[x,'s_fire',y]; w=[B('F',y) for y in range(2014,2025)]
has(f"fell from {c(B('F',2016))} in 2016 to {c(B('F',2024))} in 2024 ({s(pc(B('F',2016),B('F',2024)))}"); has(f"fell from {c(B('F',2016))} to {c(B('F',2024))} in police records")
has(f"fell from {c(Q['F','burns',2016])} to {c(Q['F','burns',2024])} ({s(pc(Q['F','burns',2016],Q['F','burns',2024]))}), or by {-pc(Q5['F','burns',2016],Q5['F','burns',2024])}% without"); has(f"from {c(Q['F','burns',2016])} to {c(Q['F','burns',2024])} in certificates")
assert all(a>b for a,b in zip(w,w[1:])); assert B('F',2024)/B('F',2016)<.27
has(f"{B('F',2016)/B('M',2016):.1f} burn deaths in women for each one in men in 2016, and {B('F',2024)/B('M',2024):.1f} in 2024"); has(f"{round(100*Q['F','burns',2016]/Q['F','allinj',2016])}% of certified injury deaths in women in 2016 and {round(100*Q['F','burns',2024]/Q['F','allinj',2024])}% in 2024")
m=['s_fire','s_hang','s_poison','s_drown']; su=lambda y:sum(P['F',k,y] for k in m); has(f"fell from {c(P['F','s_fire',2016])} to {c(P['F','s_fire',2024])}, while suicides by hanging rose from {c(P['F','s_hang',2016])} to {c(P['F','s_hang',2024])}"); has(f"rose from {c(su(2016))} to {c(su(2024))}")
fall=B('F',2016)-B('F',2024); ch={k:P['F',k,2024]-P['F',k,2016] for k in ('a_unknown','a_misc','a_expl','a_elec')}; assert ch['a_unknown']<0 and ch['a_misc']<0; has(f"at most {round(100*sum(max(0,v) for v in ch.values())/fall)}% of the fall"); has(f"fall was {-pc(B('F',2016),B('F',2019))}% in police records but {-pc(Q['F','burns',2016],Q['F','burns',2019])}% in certificates")
f4=B('F',2014)-B('F',2024); c4={k:P['F',k,2024]-P['F',k,2014] for k in ch}; has(f"limits were {round(100*sum(max(0,c4[k]) for k in ('a_unknown','a_misc'))/f4)}% and {round(100*sum(max(0,v) for v in c4.values())/f4)}%")
F={k:json.load(open(f'outputs/fit_{k}.json')) for k in ('F_0.0','F_0.5','F_0.9','M_0.5')}; a=F['F_0.5']; R=lambda x:round(abs(x))
has(f"estimated real fall was {R(a['real'][1])}% (95% interval {R(a['real'][2])}% to {R(a['real'][0])}%)"); has(f"lost {R(a['tipping_pct'][1])}% ({R(a['tipping_pct'][0])}% to {R(a['tipping_pct'][2])}%)"); mm=F['M_0.5']['real']; has(f"estimated fall was {R(mm[1])}% with an interval from a {R(mm[0])}% fall to a {R(mm[2])}% rise")
d=re.search(r'F drift real \[(.*?)\]',open('outputs/12_checks_F_drift.txt').read())[1].split(','); has(f"(police {s(pc(B('F',2016),B('F',2019)))}, certificates {s(pc(Q['F','burns',2016],Q['F','burns',2019]))})"); has(f"allowed ({R(float(d[2]))}% to {R(float(d[0]))}%)"); has(f"widened to {R(float(d[2]))}% to {R(float(d[0]))}%")
r=lambda *k:g[k+('rate_change',)]; o,o2=r('police','fire','F','60+'),r('certificates','burns','F','55+'); y,y2=r('police','fire','F','18-29'),r('certificates','burns','F','15-34')
has(f"fell by {R(100*y)}% at ages 18–29 and by {R(100*o)}% at 60 and over"); has(f"fell by {R(100*y2)}% at ages 15–34 and by {R(100*o2)}% at 55 and over"); has(f"fallen by {R(100*((1+y)/(1+o)-1))}% at ages 18–29 in police records and by {R(100*((1+y2)/(1+o2)-1))}% at ages 15–34")
up=max(r('police',k,'F','60+') for k in ('drown','fall','elec')); has(f"risen by {R(100*up)}%, as electrocution did, the fall at ages 18–29 would still have been {R(100*((1+y)*(1+up)/(1+o)-1))}%")
z=[100*r('police',k,'F','18-29') for k in ('drown','fall','elec')]; has(f"between {s(round(min(z)))} and {s(round(max(z)))}")
ag=C.Counter(); tot=C.Counter()
for q in rows('data/mccd_age_burns.csv'):
    if q['sex']=='F' and q['age']!='NS': ag[q['age'],int(q['year'])]+=int(q['n']); tot[int(q['year'])]+=int(q['n'])
sh=lambda k,yr:round(100*sum(ag[i,yr] for i in k)/tot[yr]); Y=('15-24','25-34'); O=('55-64','65-69','70+'); has(f"for {sh(Y,2016)}% of certified burn deaths in women in 2016 and {sh(Y,2024)}% in 2024"); has(f"rose from {sh(O,2016)}% to {sh(O,2024)}%"); has(f"{sum(ag[i,2024] for i in Y)} burn deaths among women aged 15–34")
cell=lambda t,l:next(x for x in t if x[0]==l)
def eq(got,want):
    global ok,n
    n+=1; h=list(got)==list(want); ok+=h
    if not h: print('TABLE',got,want)
nbn=C.Counter()
for q in rows('data/mccd_age_nonburn.csv'):
    if q['sex']=='F': nbn[q['age'],int(q['year'])]+=int(q['n'])
eq([sum(v for (a_,yr),v in nbn.items() if yr==t_) for t_ in (2016,2024)],[Q['F','allinj',t_]-Q['F','burns',t_] for t_ in (2016,2024)])
popg=lambda b:(1+g['certificates','burns','F',b,'n2024']/g['certificates','burns','F',b,'n2016']-1)/(1+r('certificates','burns','F',b)); nr=lambda k,b:round(100*(sum(nbn[i,2024] for i in k)/sum(nbn[i,2016] for i in k)/popg(b)-1))
has(f"changed by {s(nr(Y,'15-34'))} in women aged 15–34 and {s(nr(O,'55+'))} at 55 and over"); bsh=lambda yr:round(100*sum(ag[i,yr] for i in Y)/(sum(ag[i,yr] for i in Y)+sum(nbn[i,yr] for i in Y))); has(f"accounted for {bsh(2016)}% of certified injury deaths in women aged 15–34 in 2016 and {bsh(2024)}% in 2024")
dn=json.load(open('outputs/17_F_down.json'))[2]; en=json.load(open('outputs/17_F_end2019.json'))[0]; assert dn['mean_loss']==.2 and not dn['go'] and en['D'][0]>0; has(f"estimated real fall was {R(dn['real'][1])}% and the rule was not met"); has(f"falls of {R(en['police'][1])}% in police records and {R(en['cert'][1])}% in certificates")
assert all(json.load(open(f'outputs/17_F_{m_}.json'))[0]['go'] for m_ in ('no2021','noz'))
# tables
for l,fn in (('Police: all burns',B),*[(l,lambda x,yr,k=k:P[x,k,yr]) for l,k in (('Accidental fire','a_fire'),('Suicide by fire','s_fire'),('Police: drowning','a_drown'),('Police: falls','a_fall'),('Police: electrocution','a_elec'),('Police: suicide by hanging','s_hang'))],('Certificates: burns',lambda x,yr:Q[x,'burns',yr]),('Certificates: all other injuries',lambda x,yr:Q[x,'allinj',yr]-Q[x,'burns',yr])):
    eq(cell(TB[0],l)[1:],[v for x in 'FM' for v in (c(fn(x,2016)),c(fn(x,2024)),s(pc(fn(x,2016),fn(x,2024))))])
iv=lambda q:f"{s(round(q[1]))} ({s(round(q[0]))} to {s(round(q[2]))})"
for l,k in (('Women, main analysis','F_0.5'),('Drifts unrelated','F_0.0'),('Drifts closely related (0.9)','F_0.9'),('Men, main analysis','M_0.5')): eq(cell(TB[1],l)[1:4],[iv(F[k][q]) for q in ('police','cert','real')])
pa=C.Counter()
for q in rows('data/police_age.csv'): pa[q['cause'],q['sex'],q['age'],int(q['year'])]+=int(float(q['n']))
for l,k in (('Under 14','<14'),('14–17','14-17'),('18–29','18-29'),('30–44','30-44'),('45–59','45-59'),('60 and over','60+')): eq(cell(TB[2],l)[1:3]+[cell(TB[2],l)[5]],[c(pa['fire','F',k,2016]),c(pa['fire','F',k,2024]),s(round(100*r('police','fire','F',k)))]); rt=cell(TB[2],l); eq([abs(float(rt[4])/float(rt[3])-1-r('police','fire','F',k))<.02],[True])
G={'Under 15':[k for k in {i[0] for i in ag} if k not in Y+O+('35-44','45-54')],'15–34':Y,'35–54':('35-44','45-54'),'55 and over':O}
for l,k in G.items(): u=[sum(ag[i,yr] for i in k) for yr in (2016,2024)]; eq(cell(TB[2],l)[1:3],[c(u[0]),c(u[1])])
for yr in range(2014,2025): eq(cell(AB[2],str(yr))[1:],[v for x in 'FM' for v in (c(P[x,'a_fire',yr]),c(P[x,'s_fire',yr]),c(Q[x,'burns',yr]) if yr>2015 else '')])
eq([sum(P[x,k,yr] for yr in (2016,)) for x,k in (('F','a_fire'),)],[sum(pa['fire','F',k,2016] for k in ('<14','14-17','18-29','30-44','45-59','60+'))])
print(f'{ok}/{n} checks passed; statements not checked: {len(T-used)}'); assert ok==n and T==used
