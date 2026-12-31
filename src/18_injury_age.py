"""MCCD Table 6: women's certified deaths from injuries other than burns, by age, 2016 and 2024. The injury chapter row is found by its printed total (must equal Table 4) and must sum across ages."""
import fitz,re,pandas as pd
A=['0','1-4','5-14','15-24','25-34','35-44','45-54','55-64','65-69','70+','NS']; G={'0-14':A[:3],'15-34':A[3:5],'35-54':A[5:7],'55+':A[7:10]}
m=pd.read_csv('data/mccd_long.csv').query("cause=='allinj'").groupby(['year','sex']).n.sum(); b=pd.read_csv('data/mccd_age_burns.csv').set_index(['year','sex','age']).n; c=pd.read_csv('data/age_change.csv').query("source=='certificates'").set_index(['sex','age']); out=[]
for y,f in ((2016,'../meta_suicide_reconciliation_india/data/raw/SRS Cause of death/Annual_Report_on_MCCD_2016.pdf'),(2024,'../data_raw/downloads_2026_11/mccd_2024.pdf')):
    d=fitz.open(f)
    for sx in 'FM':
        hit=set()
        for i in range(len(d)//3,len(d)):
            t=re.sub(r'\s+',' ',d[i].get_text())
            if not re.search(r'TABLE 6',t,re.I): continue
            for q in re.finditer(rf'\b{sx} ((?:\d+ ){{11}}){m[y,sx]}\b',t):
                v=tuple(map(int,q[1].split()))
                if sum(v)==m[y,sx]: hit.add((i+1,v))
        assert len({v for _,v in hit})==1,(y,sx,m[y,sx],hit); v=next(iter(hit)); print(y,sx,'PDF page',v[0],'total',m[y,sx]); out+=[(y,sx,a,n-b[y,sx,a]) for a,n in zip(A,v[1])]
r=pd.DataFrame(out,columns=['year','sex','age','n']); r.to_csv('data/mccd_age_nonburn.csv',index=False); r=r.set_index(['year','sex','age']).n
for sx in 'FM':
    for g,k in G.items():
        n0,n1=r[2016,sx][k].sum(),r[2024,sx][k].sum(); pop=(1+c.loc[(sx,g)].count_change)/(1+c.loc[(sx,g)].rate_change); print(sx,g,n0,n1,'count %+.0f%%'%(100*(n1/n0-1)),'rate %+.1f%%'%(100*(n1/n0/pop-1)),'| burns rate %+.0f%%'%(100*c.loc[(sx,g)].rate_change),'burn share %.1f%% to %.1f%%'%(100*c.loc[(sx,g)].n2016/(c.loc[(sx,g)].n2016+n0),100*c.loc[(sx,g)].n2024/(c.loc[(sx,g)].n2024+n1)))
