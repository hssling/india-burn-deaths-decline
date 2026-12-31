"""Joint two-source model of burn deaths. See docs/model_plan.md."""
import numpy as np,pandas as pd,jax,jax.numpy as jnp,numpyro,numpyro.distributions as D
from numpyro.infer import MCMC,NUTS,init_to_median
numpyro.enable_x64()
Y=list(range(2016,2025)); nT=len(Y)
PC=['a_drown','a_fall','a_elec','s_hang','s_poison','s_drown']
def load(sex):
    p=pd.read_csv('data/police_long.csv'); p=p[(p.sex==sex)&p.year.isin(Y)].pivot_table(index=['st','year'],columns='cause',values='n',aggfunc='sum')
    m=pd.read_csv('data/mccd_long.csv'); m=m[m.sex==sex].pivot_table(index=['st','year'],columns='cause',values='n',aggfunc='sum')
    S=sorted(p.index.get_level_values(0).unique()); ix=pd.MultiIndex.from_product([S,Y]); g=lambda d:d.reindex(ix).to_numpy(float).reshape(len(S),nT)
    P=g(p.a_fire+p.s_fire); C=g(m.burns); I=g(m.allinj); nb=I-C
    med=np.array([np.median(r[r>0]) if (r>0).any() else 0 for r in np.nan_to_num(C)])
    ok=~np.isnan(C)&(np.nan_to_num(I)>0)&~((np.nan_to_num(C)==0)&(med[:,None]>=5))
    z=np.log(np.where(np.nan_to_num(nb)>0,nb,1)+1.); zm=np.array([zz[o].mean() if o.any() else 0 for zz,o in zip(z,ok)]); z=np.where(ok,z-zm[:,None],0)
    assert not np.isnan(P).any()
    N=lambda d,c,y:d[c].xs(y,level=1).sum()
    m['nonburn']=m.allinj-m.burns
    lp=[np.log(N(p,c,2024)/N(p,c,2016)) for c in PC]; lc=[np.log(N(m,c,2024)/N(m,c,2016)) for c in ('drown','fall','selfharm','assault','nonburn')]
    return dict(S=S,P=P,C=np.where(ok,C,0),ok=ok,z=z,sP=float(np.sqrt(np.mean(np.square(lp)))),sC=float(np.sqrt(np.mean(np.square(lc)))),lp=lp,lc=lc)
x=jnp.arange(nT)/(nT-1)
def lgam(z):
    """log gamma for z>0: shift by 8, then Stirling series. Much faster gradient than jax gammaln; checked in 08b_check.py."""
    p=1.
    for i in range(8): p=p*(z+i)
    w=z+8; q=1/w; q2=q*q
    return (w-.5)*jnp.log(w)-w+.9189385332046727+q*(1/12-q2*(1/360-q2*(1/1260-q2*(1/1680-q2/1188))))-jnp.log(p)
def nb_lp(y,eta,k):
    """Negative binomial log likelihood, log mean eta, size k, without the constant log(y!)."""
    return lgam(y+k)-lgam(k)+k*jnp.log(k)+y*eta-(y+k)*jnp.logaddexp(eta,jnp.log(k))
def model(P,C,ok,z,sP,sC,rho,la,lb):
    """Sampled in terms of mP=m+dP and dd=dC-dP. With a flat prior on m this is the planned model exactly: mP is independent
    of the drifts, and dP given dd is a fixed normal, drawn afterwards in post(). Intercepts are centred for speed."""
    n=P.shape[0]; xc=x-.5; ctr=lambda v:v-v.mean()
    a=numpyro.sample('a',D.Normal(la,1.5)); b=numpyro.sample('b',D.Normal(lb,1.5))
    G=numpyro.sample('mP',D.Normal(0,3.).expand([nT-1])); e=numpyro.sample('e',D.Normal(0,1).expand([nT-1]))
    sd=jnp.sqrt(sP**2+sC**2-2*rho*sP*sC); mP=jnp.concatenate([jnp.zeros(1),G]); dd=jnp.concatenate([jnp.zeros(1),sd*jnp.cumsum(e)/jnp.sqrt(nT-1.)])
    tu,tp,tc=[numpyro.sample(k,D.HalfNormal(.7)) for k in ('tu','tp','tc')]
    # state slopes kp=u+vp, kc=u+vc (u shared): written as kp, then kc given kp; same joint normal
    h=tu**2+tp**2; kp=numpyro.sample('kp',D.Normal(0,jnp.sqrt(h)).expand([n]))
    zc=numpyro.sample('zc',D.Normal(0,1).expand([n])); kc=numpyro.deterministic('kc',kp*tu**2/h+jnp.sqrt(tc**2+tu**2*tp**2/h)*zc)   # certificates say little about kc, so it is not centred
    beta=numpyro.sample('beta',D.Normal(.5,.5)); fp,fc=[numpyro.sample(k,D.HalfNormal(1.)) for k in ('fp','fc')]
    numpyro.factor('Py',nb_lp(P,a[:,None]+ctr(mP)+kp[:,None]*xc,1/(fp**2+1e-4)).sum())
    numpyro.factor('Cy',(ok*nb_lp(C,b[:,None]+ctr(mP+dd)+kc[:,None]*xc+beta*z,1/(fc**2+1e-4))).sum())
    wt=jax.nn.softmax(a-.5*kp); nat=lambda s:jax.nn.logsumexp(s,b=wt)          # weights: expected police deaths in 2016
    numpyro.deterministic('mPT',mP[-1]); numpyro.deterministic('D',dd[-1])
    numpyro.deterministic('GP',mP[-1]+nat(kp)); numpyro.deterministic('GC',mP[-1]+dd[-1]+nat(kc))
def post(g,sP,sC,rho,seed=0):
    """Real change R = mP(2024) - dP(2024) + state part. dP given dC-dP, and shared slopes u given (kp,kc), are exact normal draws."""
    r=np.random.default_rng(seed); g={k:np.asarray(g[k]) for k in ('D','mPT','kp','kc','tu','tp','tc','a')}
    v=sP**2+sC**2-2*rho*sP*sC; k=(rho*sP*sC-sP**2)/v; s=np.sqrt(max(sP**2-k**2*v,0)); dP=k*g['D']+s*r.normal(size=g['D'].shape)
    q=1/np.array([g['tu'],g['tp'],g['tc']])**2; vu=1/q.sum(0); mu=vu[:,None]*(g['kp']*q[1][:,None]+g['kc']*q[2][:,None]); u=mu+np.sqrt(vu)[:,None]*r.normal(size=mu.shape)
    lw=g['a']-.5*g['kp']; w=np.exp(lw-lw.max(1,keepdims=True)); w/=w.sum(1,keepdims=True)
    return g['mPT']-dP+np.log((w*np.exp(u)).sum(1))
def args(d,rho=.5):
    ok=d['ok']; la=np.log(d['P'].mean(1)+.5); c=np.array([r[o].mean() if o.any() else 0 for r,o in zip(d['C'],ok)]); 
    return tuple(jnp.asarray(v) for v in (d['P'],d['C'],ok,d['z'],d['sP'],d['sC'],rho,la,np.log(c+.5)))
def sampler(warm=500,draw=500,chains=2,accept=.9): return MCMC(NUTS(model,target_accept_prob=accept,init_strategy=init_to_median),num_warmup=warm,num_samples=draw,num_chains=chains,chain_method='vectorized',progress_bar=False,jit_model_args=True)
