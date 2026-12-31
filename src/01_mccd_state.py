"""MCCD Table 4: certified deaths by state, sex and cause, 2016-2024."""
import fitz,re,sys,csv
from collections import defaultdict
y,p,out=sys.argv[1:4]; t=fitz.open(p)
def lines(pg):
    L=defaultdict(list)
    for w in pg.get_text('words'): L[round((w[1]+w[3])/2)].append(w)
    ys=sorted(L); G=[]
    for q in ys:
        if G and q-G[-1][0]<=2: G[-1][1].extend(L[q]); G[-1][0]=q
        else: G.append([q,list(L[q])])
    return [(q,sorted(ws)) for q,ws in G]
def rows(pg,left):
    R=[]
    for q,ws in lines(pg):
        s=[w[4] for w in ws]
        best=None
        for i,c in enumerate(s):
            if c in('M','F','T') or re.fullmatch(r'.*\)?[MFT]',c) and left and i+1<len(s) and s[i+1].isdigit():
                n=[]
                seq=s[i+1:] if left else s[:i][::-1]
                for v in seq:
                    v=v.replace(',','')
                    if v.isdigit(): n.append(int(v))
                    else: break
                if len(n)>=14: best=(c[-1],n if left else n[::-1],' '.join(s[:i] if left else s[i+1:]))
        if best: R.append((q,)+best)
    return R
NAMES=None; res=[]; bad=0; k=0
pages=[i for i in range(len(t)//4,len(t)-1) if 'Andhra Pradesh' in t[i].get_text() and 'All States' in t[i].get_text() and re.search(r'TABLE\s*4',t[i].get_text(),re.I)]
for i in pages:
    a=rows(t[i],True); b=rows(t[i+1],False)
    if len(a)!=len(b): print(y,'page',i+1,'row mismatch',len(a),len(b)); bad+=1
    for j,(qa,sx,n,lab) in enumerate(a):
        m=[r for r in b if r[1]==sx and abs(r[0]-qa)<=6]
        m=min(m,key=lambda r:abs(r[0]-qa),default=None)
        ok=m is not None and n[0]==sum(n[1:])+sum(m[2])
        res.append([y,i+1,j,sx,lab,n[0],int(ok),len(n)-1,len(m[2]) if m else 0]+n[1:]+(m[2] if m else []))
print(y,'pages',len(pages),'rows',len(res),'sum ok',sum(r[6] for r in res),'cols',set((r[7],r[8]) for r in res))
with open(out,'w',newline='',encoding='utf8') as f: csv.writer(f).writerows(res)
for r in res:
    if re.search(r'(?i)burns and|smoke|X00|T20',r[4]) or (r[3]=='F' and res[res.index(r)-1][4].lower().find('burns and')>=0): print(r[:9])
