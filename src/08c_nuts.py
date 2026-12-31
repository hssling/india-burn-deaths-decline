"""Compiled version of the model in 08_model.py: hand-written gradient and a NUTS sampler (multinomial, diagonal metric,
Stan-style warm-up). Checked against 08_model.py by 08d_check.py. Order: a,b,G,e,log tu,log tp,log tc,kp,zc,beta,log fp,log fc."""
import numpy as np,numba as nb
from concurrent.futures import ThreadPoolExecutor
J=nb.njit(cache=False,nogil=True,fastmath=False)
@J
def lgdg(z):
    p=1.;s=0.
    for i in range(8): p*=z+i; s+=1/(z+i)
    w=z+8;q=1/w;q2=q*q;l=np.log(w)
    return (w-.5)*l-w+.9189385332046727+q*(1/12-q2*(1/360-q2*(1/1260-q2*(1/1680-q2/1188))))-np.log(p), l-.5*q-q2*(1/12-q2*(1/120-q2*(1/252-q2*(1/240-q2/132))))-s
@J
def lpg(th,P,C,ok,z,sP,sC,rho,la,lb,g):
    n,T=P.shape; K=T-1; i=2*n; ie=i+K; it=ie+K; ik=it+3; iz=ik+n; ib=iz+n
    if not np.all(np.isfinite(th)) or np.max(np.abs(th[it:it+3]))>20 or np.max(np.abs(th[ib+1:ib+3]))>20: g[:]=0; return -np.inf
    tu,tp,tc=np.exp(th[it]),np.exp(th[it+1]),np.exp(th[it+2]); beta=th[ib]; fp,fc=np.exp(th[ib+1]),np.exp(th[ib+2])
    h=tu*tu+tp*tp; w=tu*tu/h; q=w*tp*tp; s=np.sqrt(tc*tc+q); sd=np.sqrt(sP**2+sC**2-2*rho*sP*sC)/np.sqrt(K)
    mP=np.zeros(T); mC=np.zeros(T); c=0.
    for t in range(K): c+=th[ie+t]; mP[t+1]=th[i+t]; mC[t+1]=th[i+t]+sd*c
    mP-=mP.mean(); mC-=mC.mean()
    L=0.; g[:]=0; SP=np.zeros(T); SC=np.zeros(T); KC=np.zeros(n); kP=1/(fp*fp+1e-4); kC=1/(fc*fc+1e-4); dkP=0.; dkC=0.
    lP,pP=lgdg(kP); lC,pC=lgdg(kC); LP=np.log(kP); LC=np.log(kC)
    for j in range(n):
        kp=th[ik+j]; kc=w*kp+s*th[iz+j]
        for t in range(T):
            x=t/K-.5; e=th[j]+mP[t]+kp*x; m=np.exp(e); y=P[j,t]; l,p=lgdg(y+kP); lm=np.log(m+kP); r=y-(y+kP)*m/(m+kP)
            L+=l-lP+kP*LP+y*e-(y+kP)*lm; dkP+=p-pP+LP+1-lm-(y+kP)/(m+kP); g[j]+=r; SP[t]+=r; g[ik+j]+=r*x
            if ok[j,t]:
                e=th[n+j]+mC[t]+kc*x+beta*z[j,t]; m=np.exp(e); y=C[j,t]; l,p=lgdg(y+kC); lm=np.log(m+kC); r=y-(y+kC)*m/(m+kC)
                L+=l-lC+kC*LC+y*e-(y+kC)*lm; dkC+=p-pC+LC+1-lm-(y+kC)/(m+kC); g[n+j]+=r; SC[t]+=r; KC[j]+=r*x; g[ib]+=r*z[j,t]
        g[ik+j]+=w*KC[j]; g[iz+j]+=s*KC[j]
    SP-=SP.mean(); SC-=SC.mean(); c=0.
    for t in range(K-1,-1,-1): c+=SC[t+1]; g[i+t]+=SP[t+1]+SC[t+1]; g[ie+t]+=sd*c
    A=0.;B=0.;S2=0.
    for j in range(n):
        kp=th[ik+j]; zc=th[iz+j]; A+=KC[j]*kp; B+=KC[j]*zc; S2+=kp*kp; L-=.5*zc*zc+.5*((th[j]-la[j])/1.5)**2+.5*((th[n+j]-lb[j])/1.5)**2
        g[iz+j]-=zc; g[ik+j]-=kp/h; g[j]-=(th[j]-la[j])/2.25; g[n+j]-=(th[n+j]-lb[j])/2.25
    L-=.5*n*np.log(h)+.5*S2/h; dh=-.5*n/h+.5*S2/h**2; dw=2*w*(1-w)
    g[it]+=A*dw+B*q*(1-w)/s+dh*2*tu*tu; g[it+1]+=-A*dw+B*q*w/s+dh*2*tp*tp; g[it+2]+=B*tc*tc/s
    for v,k in ((tu,it),(tp,it+1),(tc,it+2)): L+=-.5*(v/.7)**2+np.log(v); g[k]+=1-(v/.7)**2
    for t in range(K): L-=.5*(th[i+t]/3)**2+.5*th[ie+t]**2; g[i+t]-=th[i+t]/9; g[ie+t]-=th[ie+t]
    L-=.5*((beta-.5)/.5)**2; g[ib]-=(beta-.5)/.25
    g[ib+1]+=dkP*(-2*fp*fp*kP*kP)+1-fp*fp; g[ib+2]+=dkC*(-2*fc*fc*kC*kC)+1-fc*fc; L+=-.5*fp*fp+th[ib+1]-.5*fc*fc+th[ib+2]
    return L
@J
def turn(rho,r1,r2,V): return np.sum(V*r1*rho)<=0 or np.sum(V*r2*rho)<=0
@J
def traj(th,g,lp,eps,V,maxd,A):
    """One NUTS transition, iterative tree building with momentum checkpoints."""
    d=th.size; r=np.random.standard_normal(d)/np.sqrt(V); H0=lp-.5*np.sum(V*r*r)
    tl=th.copy();rl=r.copy();gl=g.copy();tr=th.copy();rr=r.copy();gr=g.copy(); best=th.copy();bg=g.copy();bl=lp; W=0.;rho=r.copy(); acc=0.;ns=0;div=False
    ck=np.zeros((maxd+1,d));cr=np.zeros((maxd+1,d))
    for depth in range(maxd):
        right=np.random.random()<.5; sg=1. if right else -1.
        if right: x=tr.copy();p=rr.copy();gg=gr.copy()
        else: x=tl.copy();p=rl.copy();gg=gl.copy()
        sW=-np.inf; sb=x.copy();sg_=gg.copy();sl=0.; srho=np.zeros(d); bad=False
        for k in range(2**depth):
            p+=.5*sg*eps*gg; x+=sg*eps*V*p; l=lpg(x,*A,gg); p+=.5*sg*eps*gg; ns+=1
            dH=l-.5*np.sum(V*p*p)-H0
            if not np.isfinite(dH): dH=-np.inf
            acc+=min(1.,np.exp(dH)) if dH<0 else 1.
            if dH<-1000: bad=True;div=True;break
            nw=np.logaddexp(sW,dH)
            if np.log(np.random.random())<dH-nw: sb[:]=x;sg_[:]=gg;sl=l
            sW=nw; srho+=p
            # sub-tree checks: even leaves store a checkpoint, odd leaves test every completed sub-tree
            b=k>>1; mx=0
            while b: mx+=b&1; b>>=1
            if k%2==0: ck[mx]=p; cr[mx]=srho
            else:
                nt=0;b=k
                while b&1: nt+=1;b>>=1
                for c in range(mx,mx-nt,-1):
                    if turn(srho-cr[c]+ck[c],ck[c],p,V): bad=True;break
                if bad: break
        if bad: break
        if np.log(np.random.random())<sW-W: best[:]=sb;bg[:]=sg_;bl=sl
        W=np.logaddexp(W,sW); rho+=srho
        if right: tr=x;rr=p;gr=gg
        else: tl=x;rl=p;gl=gg
        if turn(rho,rl,rr,V): break
    return best,bg,bl,acc/max(ns,1),ns,div
@J
def chain(seed,th,warm,draw,target,A):
    np.random.seed(seed); d=th.size; V=np.ones(d)*.01; g=np.zeros(d); lp=lpg(th,*A,g); out=np.zeros((draw,d)); steps=0;dv=0
    eps=.1; mu=np.log(10*eps); Hb=0.;lb=0.;m=0; ends=[]; w=25;p=75                                   # windows double: 25,50,100,...
    while p+w<=warm-50:
        if p+3*w>warm-50: w=warm-50-p
        p+=w; ends.append(p); w*=2
    s1=np.zeros(d);s2=np.zeros(d);c=0
    for i in range(warm+draw):
        th,g,lp,ac,ns,div=traj(th,g,lp,eps,V,10,A)
        if i<warm:
            m+=1; Hb=(1-1/(m+10))*Hb+(target-ac)/(m+10); le=mu-np.sqrt(m)/.05*Hb; k=m**-.75; lb=k*le+(1-k)*lb; eps=np.exp(le)
            if 75<=i<warm-50: s1+=th; s2+=th*th; c+=1
            if (i+1) in ends:
                v=(s2-s1*s1/c)/(c-1); V=c/(c+5)*v+1e-3*5/(c+5); s1[:]=0;s2[:]=0;c=0; eps=np.exp(lb); mu=np.log(10*eps);Hb=0.;lb=0.;m=0
            if i==warm-1: eps=np.exp(lb)
        else: out[i-warm]=th; steps+=ns; dv+=div
    return out,steps,dv
def pack(d,rho,la,lb): return (np.ascontiguousarray(d['P']),np.ascontiguousarray(d['C']),np.ascontiguousarray(d['ok']),np.ascontiguousarray(d['z']),d['sP'],d['sC'],float(rho),np.asarray(la),np.asarray(lb))
def fit(d,rho=.5,seed=0,warm=600,draw=750,chains=4,accept=.9,threads=1):
    P,C,ok=d['P'],d['C'],d['ok']; n,T=P.shape; K=T-1; la=np.log(P.mean(1)+.5); lb=np.log(np.array([r[o].mean() if o.any() else 0 for r,o in zip(C,ok)])+.5); A=pack(d,rho,la,lb)
    def one(c):
        r=np.random.default_rng([seed,c]); th=np.concatenate([la,lb,r.normal(0,.3,2*K),np.log([.35,.35,.35])+r.normal(0,.3,3),r.normal(0,.1,2*n),[.5],np.log([.3,.4])+r.normal(0,.3,2)]); return chain(int(r.integers(2**31)),th,warm,draw,accept,A)
    with ThreadPoolExecutor(threads) as ex: R=list(ex.map(one,range(chains)))
    X=np.stack([r[0] for r in R]); G=unpack(X,n,K,d['sP'],d['sC'],rho); G['_steps']=sum(r[1] for r in R)/(chains*draw); G['_div']=int(sum(r[2] for r in R)); return G
def unpack(X,n,K,sP,sC,rho):
    i=2*n;ie=i+K;it=ie+K;ik=it+3;iz=ik+n;ib=iz+n; G=dict(a=X[...,:n],b=X[...,n:i],mPT=X[...,ie-1],kp=X[...,ik:iz],beta=X[...,ib],fp=np.exp(X[...,ib+1]),fc=np.exp(X[...,ib+2]))
    G['mP']=X[...,i:ie]; G['dd']=np.sqrt(sP**2+sC**2-2*rho*sP*sC)*np.cumsum(X[...,ie:it],-1)/np.sqrt(K); G['D']=G['dd'][...,-1]
    tu,tp,tc=np.moveaxis(np.exp(X[...,it:it+3]),-1,0); G.update(tu=tu,tp=tp,tc=tc); h=tu**2+tp**2
    G['kc']=G['kp']*(tu**2/h)[...,None]+np.sqrt(tc**2+tu**2*tp**2/h)[...,None]*X[...,iz:ib]
    lw=G['a']-.5*G['kp']; w=np.exp(lw-lw.max(-1,keepdims=True)); w/=w.sum(-1,keepdims=True); nat=lambda s:np.log((w*np.exp(s)).sum(-1))
    G['GP']=G['mPT']+nat(G['kp']); G['GC']=G['mPT']+G['D']+nat(G['kc']); return G
