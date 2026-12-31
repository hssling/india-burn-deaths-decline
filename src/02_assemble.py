"""Assemble state x sex x year series: certificates (MCCD Table 4) and police (ADSI accidents + Table 2.13)."""
import csv,re,glob,fitz,pandas as pd
A='AP,AN,AR,AS,BR,CH,CG,DL'.split(',')
R='LD,MP,MH,MN,ML,MZ,NL,OD,PY,PB,RJ,SK,TN,TG,TR,UK,UP,WB'.split(',')
def cols(y):
    y=int(y)
    if y<=2019: return A+'DN,DD,GA,GJ,HR,HP,JH,KA,KL'.split(',')+R
    if y==2020: return A+'DN,GA,GJ,HR,HP,JH,KA,KL'.split(',')+R
    if y<=2022: return A+'DN,DD,GA,GJ,HR,HP,JK,JH,KA,KL'.split(',')+['LA']+R
    return A+'DN,GA,GJ,HR,HP,JK,JH,KA,KL'.split(',')+['LA']+R
KEY=[('burns',r'Burns and Corr'),('fire_ext',r'Exposure to smoke'),('selfharm',r'Intentional self'),('assault',r'Assault'),('undet',r'undetermined intent'),('drown',r'Accidental drowning'),('fall',r'Accidental Falls'),('allinj',r'(?i)^XIX|injury, ?poisoning and certain')]
out=[]
for f in sorted(glob.glob('data/mccd_20*.csv')):
    r=list(csv.reader(open(f,encoding='utf8'))); y=int(r[0][0]); c=cols(y); got={}
    for i,x in enumerate(r):
        if x[3]!='M': continue
        k=next((k for k,p in KEY if re.search(p,x[4])),None)
        if i==len(r)-3: k='allcause'
        if not k or k in got: continue
        t=r[i:i+3]; assert [q[3] for q in t]==['M','F','T'],(y,k)
        v=[list(map(int,q[9:])) for q in t]
        if any(q[6]!='1' for q in t) or len(v[0])!=len(c): print('SKIP',y,k,[q[6] for q in t],len(v[0]),len(c)); continue
        gap=int(t[2][5])-int(t[0][5])-int(t[1][5])  # from 2021 totals include transgender / not stated
        assert abs(gap)<=max(5,.002*int(t[2][5])),(y,k,gap)
        if gap: print('total minus M+F',y,k,gap)
        bad=[c[j] for j in range(len(c)) if v[0][j]+v[1][j]!=v[2][j]]; 
        if bad and not gap: print('sex sum',y,k,bad)
        got[k]=1
        for s,q in zip('MF',v[:2]): out+=[(y,st,s,k,n) for st,n in zip(c,q)]
    print(y,sorted(got))
m=pd.DataFrame(out,columns='year st sex cause n'.split()); m['st']=m.st.replace({'DD':'DN','LA':'JK'})
m=m.groupby(['year','st','sex','cause'],as_index=False).n.sum(); m.to_csv('data/mccd_long.csv',index=False)
# police suicides
N={'ANDHRA PRADESH':'AP','ARUNACHAL PRADESH':'AR','ASSAM':'AS','BIHAR':'BR','CHHATTISGARH':'CG','GOA':'GA','GUJARAT':'GJ','HARYANA':'HR','HIMACHAL PRADESH':'HP','JAMMU & KASHMIR':'JK','JHARKHAND':'JH','KARNATAKA':'KA','KERALA':'KL','MADHYA PRADESH':'MP','MAHARASHTRA':'MH','MANIPUR':'MN','MEGHALAYA':'ML','MIZORAM':'MZ','NAGALAND':'NL','ODISHA':'OD','PUNJAB':'PB','RAJASTHAN':'RJ','SIKKIM':'SK','TAMIL NADU':'TN','TELANGANA':'TG','TRIPURA':'TR','UTTAR PRADESH':'UP','UTTARAKHAND':'UK','WEST BENGAL':'WB','CHANDIGARH':'CH','LAKSHADWEEP':'LD','PUDUCHERRY':'PY','LADAKH':'JK'}
def nm(s):
    s=re.sub(r'\s+',' ',s).strip()
    if s in N: return N[s]
    if s.startswith('A &') : return 'AN'
    if s.startswith('D &') or s.startswith('DAMAN') or s.startswith('DADRA'): return 'DN'
    if s.startswith('DELHI'): return 'DL'
P={2014:278,2015:283,2016:283,2017:283,2018:285,2019:283,2020:285,2021:285,2022:285,2023:285,2024:286}
S=[]
for y,p in P.items():
    t=fitz.open(f'../data_raw/ncrb/ADSI_{y}.pdf')
    for q,labs in ((p-1,['sleep','s_drown','s_fire']),(p,['gun','s_hang','s_poison'])):
        x=re.sub(r'\s+',' ',t[q].get_text()); tot=re.search(r'ALL INDIA\)((?: \d+){12})',x); tot=list(map(int,tot[1].split())); seen={}
        for g in re.finditer(r'(?:^| )\d{1,2} ([A-Z][A-Z &(),]+?(?:\(UT\))?)[ *#@$+]*((?: \d+){12})(?= )',x):
            k=nm(g[1]); 
            if k is None:
                if 'TOTAL' not in g[1]: print('name?',y,g[1])
                continue
            v=list(map(int,g[2].split())); seen.setdefault(k,[0]*12); seen[k]=[a+b for a,b in zip(seen[k],v)]
        chk=[sum(v[i] for v in seen.values()) for i in range(12)]
        if chk!=tot: print('TOTAL MISMATCH',y,labs,len(seen),chk,tot)
        for k,v in seen.items():
            for i,l in enumerate(labs): S+=[(y,k,'M',l,v[4*i]),(y,k,'F',l,v[4*i+1])]
s=pd.DataFrame(S,columns='year st sex cause n'.split())
d=pd.read_csv('../shared_adsi_panel/data/adsi_panel_35.csv'); d=d[(d.measure=='died')&d.sex.isin(['male','female'])]
C={'Accidental Fire (Total)':'a_fire','Accidental Fire (Electrical Short Circuit)':'a_short','Accidental Fire (Cooking Gas Cylinder/Stove B':'a_cook','Accidental Fire (Other Causes)':'a_other','Drowning (Total)':'a_drown','Falls (Total)':'a_fall','Electrocution':'a_elec','Causes Not Known':'a_unknown','Other than above Causes':'a_misc','Accidental Explosion (Total)':'a_expl'}
d['c']=d.cause.map(lambda z: next((v for k,v in C.items() if z.startswith(k[:44])),None)); d=d.dropna(subset='c')
d['st']=d.unit.map(lambda u:{'JAMMU & KASHMIR (incl. LADAKH)':'JK','DNH & DD':'DN','A & N ISLANDS':'AN'}.get(u) or nm(u)); assert d.st.notna().all()
d=d.assign(sex=d.sex.str[0].str.upper(),cause=d.c)[['year','st','sex','cause','n']]
pd.concat([s,d]).groupby(['year','st','sex','cause'],as_index=False).n.sum().to_csv('data/police_long.csv',index=False)
print('police',s.shape,d.shape, d[(d.cause=='a_fire')].groupby(['year','sex']).n.sum().unstack().T.to_string())
