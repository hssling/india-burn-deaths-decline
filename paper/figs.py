"""Figures, drawn only from data/ and values.py."""
import os
for _d in ('paper/fig','paper/submission_Burns'): os.makedirs(_d,exist_ok=True)
import sys; sys.path.insert(0,'paper'); import numpy as np,pandas as pd,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, values as v
plt.rcParams.update({'font.family':'Arial','font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'xtick.major.width':.6,'ytick.major.width':.6,'axes.edgecolor':'#666666'})
BLUE,ORANGE,INK,GREY='#257de0','#f47230','#191919','#666666'
def save(f,n): 
    f.savefig(f'paper/fig/{n}.png',dpi=600); f.savefig(f'paper/fig/{n}.pdf'); f.savefig(f'paper/fig/{n}.tif',dpi=1000,pil_kwargs=dict(compression='tiff_lzw')); plt.close(f)
f,ax=plt.subplots(1,2,figsize=(7.48,2.9),sharey=True,layout='constrained'); Y=range(2014,2025); C=range(2016,2025)
for a,s,t in zip(ax,'FM',('A  Women','B  Men')):
    p=[v.pol(s,'burn',y)/1e3 for y in Y]; c=[v.cer(s,'burns',y)/1e3 for y in C]
    a.plot(Y,p,color=BLUE,lw=2,marker='o',ms=5,mec='white',mew=.8); a.plot(C,c,color=ORANGE,lw=2,marker='s',ms=5,mec='white',mew=.8); a.set_title(t,loc='left',fontweight='bold',fontsize=9)
    a.set_xticks(range(2014,2025,2)); a.set_ylim(0,20); a.set_yticks(range(0,21,5)); a.grid(axis='y',color='#e6e6e6',lw=.6); a.set_axisbelow(True); a.tick_params(length=2)
    a.text(2017.3,p[3]+(1.1 if s=='F' else .9),'Police records',color=INK); a.text(2016,4.6 if s=='F' else 3.1,'Death certificates',color=INK)
ax[0].set_ylabel('Burn deaths (thousands)'); save(f,'Figure_1')
f,ax=plt.subplots(1,2,figsize=(7.48,2.9),sharex=True,layout='constrained')
B=['<14','14-17','18-29','30-44','45-59','60+']; L=['Under 14','14–17','18–29','30–44','45–59','60 and over']; a=ax[0]
for i,(b,l) in enumerate(zip(B,L)):
    o=[v.rc('police',c,'F',b) for c in ('drown','fall','elec')]; a.plot(o,[i]*3,ls='',marker='o',ms=5,mfc='white',mec=GREY,mew=1); a.plot(v.rc('police','fire','F',b),i,'o',color=BLUE,ms=8,mec='white',mew=.8)
a.set_yticks(range(6),L); a.set_title('A  Police records: accidental deaths',loc='left',fontweight='bold',fontsize=9)
a.plot([],[],'o',color=BLUE,ms=8,mec='white',label='Fire'); a.plot([],[],ls='',marker='o',ms=5,mfc='white',mec=GREY,label='Drowning, falls,\nelectrocution'); a.legend(frameon=False,loc='center left',bbox_to_anchor=(.64,.63),fontsize=7.5,handletextpad=.3,borderaxespad=0)
a=ax[1]; B=['0-14','15-34','35-54','55+']; a.set_yticks(range(4),['Under 15','15–34','35–54','55 and over'])
for i,b in enumerate(B): x=v.rc('certificates','burns','F',b); a.plot(v.nb(b),i,'s',mfc='white',mec=GREY,mew=1,ms=5); a.plot(x,i,'s',color=ORANGE,ms=7.5,mec='white',mew=.8); L=b=='0-14'; a.text(x-6 if L else x+6,i,v.sg(x),va='center',ha='right' if L else 'left',color=INK)
for i,b in enumerate(['<14','14-17','18-29','30-44','45-59','60+']): ax[0].text(v.rc('police','fire','F',b)+6,i-.02,v.sg(v.rc('police','fire','F',b)),va='center',color=INK) if b!='60+' else ax[0].text(v.rc('police','fire','F',b)-6,i,v.sg(v.rc('police','fire','F',b)),va='center',ha='right',color=INK)
a.plot([],[],'s',color=ORANGE,ms=7.5,mec='white',label='Burns'); a.plot([],[],ls='',marker='s',ms=5,mfc='white',mec=GREY,label='All other injuries'); a.legend(frameon=False,loc='center left',bbox_to_anchor=(.6,.8),fontsize=7.5,handletextpad=.3,borderaxespad=0)
a.set_title('B  Death certificates',loc='left',fontweight='bold',fontsize=9)
for a in ax: a.axvline(0,color=GREY,lw=.8); a.set_xlim(-100,100); a.invert_yaxis(); a.set_xlabel('Change in death rate, 2016 to 2024 (%)'); a.set_xticks(range(-100,101,50),['−100','−50','0','+50','+100']); a.tick_params(axis='y',length=0); a.margins(y=.1)
save(f,'Figure_2')
