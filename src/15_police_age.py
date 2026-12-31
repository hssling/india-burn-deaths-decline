"""ADSI: accidental fire deaths by age and sex, all India, 2014-2024 (Table 1.6/1.7/1.8 by year). Each age must have M+F+T = total; ages must sum to the panel's sex totals."""
import fitz,re,pandas as pd,sys; from concurrent.futures import ProcessPoolExecutor
AG=['<14','14-17','18-29','30-44','45-59','60+']; C={'fire':r'Accidental Fire \(Total\)|Fire \(Total\)','drown':r'Drowning \(Total\)','fall':r'Falls \(Total\)','elec':r'Electrocution'}
def one(y):
    d=fitz.open(f'../data_raw/ncrb/ADSI_{y}.pdf'); got={}
    for i in range(20,min(len(d),140)):
        t=re.sub(r'\s+',' ',d[i].get_text())
        if not re.search(r'(?i)age.?group',t) and not re.search(r'(?i)below 14|below 18|years',t): continue
        for c,p in C.items():
            m=re.search('(?:'+p+r')((?: +\d+){12})(?= )',t)
            if m:
                v=list(map(int,m[1].split()))
                if all(v[k]+v[k+1]+v[k+2]==v[k+3] for k in (0,4,8)) : got.setdefault(c,[]).append((i+1,v))
    return y,got
if __name__=='__main__':
    P=pd.read_csv('data/police_long.csv'); P=P.groupby(['year','sex','cause']).n.sum(); K={'fire':'a_fire','drown':'a_drown','fall':'a_fall','elec':'a_elec'}; out=[]
    with ProcessPoolExecutor(4) as ex: R=list(ex.map(one,range(2014,2025)))
    for y,g in R:
        for c in C:
            ok=False; L=g.get(c,[])
            for a in range(len(L)):
                for b in range(a+1,len(L)):
                    v=L[a][1]+L[b][1]; m,f=sum(v[0::4]),sum(v[1::4])
                    if (m,f)==(P[y,'M',K[c]],P[y,'F',K[c]]) and not ok: ok=True; out+=[(y,c,s,g_,v[4*j+o]) for j,g_ in enumerate(AG) for s,o in (('M',0),('F',1))]
            if not ok: print('NOT MATCHED',y,c,[(p,v,) for p,v in L][:4],'panel',P[y,'M',K[c]],P[y,'F',K[c]])
    d=pd.DataFrame(out,columns=['year','cause','sex','age','n']); d.to_csv('data/police_age.csv',index=False); print('matched cells',d.groupby('cause').year.nunique().to_dict())
    for c in C:
        q=d[d.cause==c].pivot_table(index=['sex','age'],columns='year',values='n',aggfunc='sum').reindex(pd.MultiIndex.from_product([list('FM'),AG])); 
        for a in (2014,2016):
            if a in q and 2024 in q: q[f'%{a}']=(100*(q[2024]/q[a]-1)).round(1)
        print(c); print(q.to_string())
