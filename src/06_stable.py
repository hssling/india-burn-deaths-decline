"""Exploratory: national fall after dropping states whose certificate tables have false zeros."""
import pandas as pd
x=pd.read_csv('data/analysis_panel.csv'); big=x.groupby('st').burns.sum(); big=big[big>=200].index
z=x[x.st.isin(big)&((x.burns==0)|(x.allinj==0))]; print('zero cells:',[(a,b,int(c)) for a,b,c in z[['st','sex','year']].itertuples(index=False)])
drop=sorted(set(z.st)); print('dropped',drop)
for lab,k in (('all states',x),('without false-zero states',x[~x.st.isin(drop)]),('and without KA,DL',x[~x.st.isin(drop+['KA','DL'])])):
  for s in 'FM':
    g=k[k.sex==s].groupby('year')[['pol','burns','allinj']].sum(); c=lambda v:100*(v[2024]/v[2016]-1); sh=g.burns/g.allinj
    print(f'{lab:28}{s} police {c(g.pol):.0f}% cert {c(g.burns):.0f}% cert injuries {c(g.allinj):+.0f}% burns share {100*sh[2016]:.1f}->{100*sh[2024]:.1f}%')
