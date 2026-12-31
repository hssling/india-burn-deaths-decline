"""Rates by age and sex, 2016 and 2024. Population: official projections, Table 18 (1 March; MoHFW Technical Group 2020), linear between 2016, 2021 and 2026, moved to 1 July."""
import fitz,re,numpy as np,pandas as pd
d=fitz.open('../data_raw/Population_Projections_2011_2036_TGPP.pdf'); AG=['0-4','5-9','10-14','15-19','20-24','25-29','30-34','35-39','40-44','45-49','50-54','55-59','60-64','65-69','70-74','75-79','80+']; pop={}
t=re.sub(r'(?<=\d),(?=\d)','',re.sub(r'\s+',' ',d[164].get_text()+' '+d[165].get_text())); assert 'TABLE-18' in t; h=t.index('Age group 2026 2031 2036')
for u,ys in ((t[:h],(2011,2016,2021)),(t[h:],(2026,2031,2036))):
    for a in AG+['Total']:
        m=re.search(r' '+re.escape(a)+r' ((?:\d+ ){8}\d+)',u); assert m,(ys,a); v=list(map(int,m[1].split()))
        for k,y in enumerate(ys): pop[y,a]=v[3*k:3*k+3]
for y in (2016,2021,2026): 
    for j in range(3): assert abs(sum(pop[y,a][j] for a in AG)-pop[y,'Total'][j])<=12,(y,j)
def P(a,s,year):
    x=year+.33; lo,hi=(2016,2021) if x<2021 else (2021,2026); w=(x-lo)/5; j={'M':1,'F':2}[s]; return (1-w)*pop[lo,a][j]+w*pop[hi,a][j]
def band(lo,hi,s,y):                                   # ages lo..hi-1, splitting 5-year groups evenly
    t=0
    for i,a in enumerate(AG):
        b=5*i; e=b+5 if i<16 else 200; ov=max(0,min(hi,e)-max(lo,b)); t+=P(a,s,y)*(1 if i==16 and ov>0 else ov/5 if i<16 else 0)
    return t
B={'<14':(0,14),'14-17':(14,18),'18-29':(18,30),'30-44':(30,45),'45-59':(45,60),'60+':(60,200)}; M={'0-14':(0,15),'15-34':(15,35),'35-54':(35,55),'55+':(55,200)}
if __name__=='__main__':
    p=pd.read_csv('data/police_age.csv').set_index(['year','cause','sex','age']).n; m=pd.read_csv('data/mccd_age_burns.csv'); mg={'0':'0-14','1-4':'0-14','5-14':'0-14','15-24':'15-34','25-34':'15-34','35-44':'35-54','45-54':'35-54','55-64':'55+','65-69':'55+','70+':'55+'}
    m['g']=m.age.map(mg); m=m.dropna(subset='g').groupby(['year','sex','g']).n.sum(); R=[]
    for s in 'FM':
        for a,(l,h) in B.items():
            f=band(l,h,s,2024)/band(l,h,s,2016)
            for c in ('fire','drown','fall','elec'):
                n0,n1=p[2016,c,s,a],p[2024,c,s,a]; R.append(('police',c,s,a,n0,n1,1e5*n0/band(l,h,s,2016)/1e3,1e5*n1/band(l,h,s,2024)/1e3,n1/n0/f-1,n1/n0-1))
        for a,(l,h) in M.items():
            n0,n1=m[2016,s,a],m[2024,s,a]; f=band(l,h,s,2024)/band(l,h,s,2016); R.append(('certificates','burns',s,a,n0,n1,1e5*n0/band(l,h,s,2016)/1e3,1e5*n1/band(l,h,s,2024)/1e3,n1/n0/f-1,n1/n0-1))
    r=pd.DataFrame(R,columns='source cause sex age n2016 n2024 rate2016 rate2024 rate_change count_change'.split()); r.to_csv('data/age_change.csv',index=False)
    r['rate_change']*=100; r['count_change']*=100; print(r.round(2).to_string())
    t=lambda s,y: sum(P(a,s,y) for a in AG); print('women, population growth %.1f%%'%(100*(t('F',2024)/t('F',2016)-1)),'ages 60+ %.1f%%'%(100*(band(60,200,'F',2024)/band(60,200,'F',2016)-1)))
    for s in 'FM':                                      # difference in differences by age: fire against the mean of the three comparison causes
        q=r[(r.source=='police')&(r.sex==s)].set_index(['cause','age']); L=lambda c,a:np.log1p(q.rate_change[c,a]/100); net={a:L('fire',a)-np.mean([L(c,a) for c in ('drown','fall','elec')]) for a in B}
        print(s,'fire change relative to comparison causes, by age %',{a:round(100*np.expm1(v),1) for a,v in net.items()},'young(18-29)/old(60+) ratio: fire %.2f, comparison %.2f'%(np.exp(L('fire','18-29')-L('fire','60+')),np.exp(np.mean([L(c,'18-29')-L(c,'60+') for c in ('drown','fall','elec')]))))
