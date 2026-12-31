"""MCCD Table 6: certified burn deaths (T20-T32) by age and sex, all India, 2016-2024. Every row must sum to its printed total and match Table 4."""
import fitz,re,csv,sys
S='../meta_suicide_reconciliation_india/data/raw/SRS Cause of death/Annual_Report_on_MCCD_%d.pdf'
def rows(y):
    d=fitz.open(S%y if y<2023 else f'../data_raw/downloads_2026_11/mccd_{y}.pdf')
    for i in range(len(d)//3,len(d)):
        t=d[i].get_text()
        if re.search('Burns and',t) and re.search(r'TABLE\s*6',t,re.I):
            W=d[i].get_text('words'); b=next(w for w in W if w[4]=='Burns'); yb=b[1]
            L={}
            for w in W:
                if yb-6<w[1]<yb+45: 
                    k=next((q for q in L if abs(q-w[1])<3),w[1]); L.setdefault(k,[]).append(w)
            return i+1,[(round(k-yb,1),[w[4] for w in sorted(L[k])]) for k in sorted(L)],[l for l in t.splitlines() if re.search(r'\d+\s*[-–]\s*\d+|Age|Below|above|N\.?\s*S|stated',l,re.I)][:24],d[i].rotation
    return None
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    import pandas as pd; A=['0','1-4','5-14','15-24','25-34','35-44','45-54','55-64','65-69','70+','NS']; Y=range(2016,2025); out=[]
    m=pd.read_csv('data/mccd_long.csv'); T4=m[m.cause=='burns'].groupby(['year','sex']).n.sum()
    with ProcessPoolExecutor(4) as ex: R=dict(zip(Y,ex.map(rows,Y)))
    for y in Y:
        for r,sx in zip(R[y][1][:3],'MFT'):
            t=r[1]; v=[int(x.replace(',','')) for x in t[t.index(sx)+1:]]; assert len(v)==12 and sum(v[:-1])==v[-1],(y,sx,v)
            if sx!='T': assert v[-1]==T4[y,sx],(y,sx,v[-1],T4[y,sx]); out+=[(y,sx,a,n) for a,n in zip(A,v)]
    d=pd.DataFrame(out,columns=['year','sex','age','n']); d.to_csv('data/mccd_age_burns.csv',index=False); print('all rows sum and match Table 4')
    G={'0-14':A[:3],'15-34':A[3:5],'35-54':A[5:7],'55+':A[7:10],'NS':['NS']}; d['g']=d.age.map({a:g for g,l in G.items() for a in l})
    q=d.groupby(['sex','g','year']).n.sum().unstack(); q['chg%']=(100*(q[2024]/q[2016]-1)).round(1); print(q.to_string())
    k=d[d.age!='NS'].groupby(['sex','year','g']).n.sum().unstack(); print((100*k.div(k.sum(1),axis=0)).round(1).to_string())
    e=d.pivot_table(index=['sex','age'],columns='year',values='n',sort=False); print((100*(e[2024]/e[2016]-1)).round(1).unstack(0).to_string())
