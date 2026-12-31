"""MCCD 2014, Table 4 (three-page layout): burns T20-T32 by state and sex."""
import fitz,sys,csv
t=fitz.open(sys.argv[1]); P=[t[i] for i in (105,106,107)]
W=[p.get_text('words') for p in P]
y0=[next(w for w in ws if w[4]=='Burns')[1] for ws in W]; print('row heights',[round(v,1) for v in y0])
S=['AP,AN,AR,AS,BR,CH,CG,DL,DN,DD,GA','GJ,HP,JH,KA,KL,LD,MP,MH,MN,ML,MZ','NL,OD,PY,PB,RJ,SK,TN,TG,TR,UK,WB']
step=[]; out=[]; tot={'M':5774,'F':9279,'T':15053}; V={}
for ws,y in zip(W,y0):
    n=sorted([(w[1],w[0],int(w[4])) for w in ws if w[4].isdigit() and y-4<w[1]<y+45])
    rows=[]
    for q in n:
        if rows and q[0]-rows[-1][0][0]<3: rows[-1].append(q)
        else: rows.append([q])
    rows=[[c for _,_,c in sorted(r,key=lambda z:z[1])] for r in rows if len(r)>=10]; step.append(rows[:3])
for k,sx in enumerate('MFT'):
    a=step[0][k]; a=a[-12:]; v=a[1:]+step[1][k][-11:]+step[2][k][-11:]; V[sx]=v
    print(sx,'printed',a[0],'expected',tot[sx],'sum',sum(v),len(v)); assert a[0]==tot[sx]==sum(v) and len(v)==33
assert [i+j for i,j in zip(V['M'],V['F'])]==V['T']
c=','.join(S).split(',')
with open('data/extra_2014_2015/mccd_2014_burns.csv','w',newline='') as f: csv.writer(f).writerows([('year','st','sex','n')]+[(2014,s,x,n) for x in 'MF' for s,n in zip(c,V[x])])
print({s:n for s,n in zip(c,V['F']) if n>150})
