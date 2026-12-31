"""Check the compiled model against the numpyro model: same log density differences and gradients at random points."""
import sys,importlib,numpy as np,jax,jax.numpy as jnp,time; sys.path.insert(0,'src'); M=importlib.import_module('08_model'); N=importlib.import_module('08c_nuts')
from numpyro.infer.util import initialize_model
d=M.load('F'); a=M.args(d); n=len(d['S']); K=8; mi=initialize_model(jax.random.PRNGKey(0),M.model,model_args=a)
keys=[('a',n),('b',n),('mP',K),('e',K),('tu',1),('tp',1),('tc',1),('kp',n),('zc',n),('beta',1),('fp',1),('fc',1)]
def tod(t):
    o={};i=0
    for k,m in keys: o[k]=t[i] if m==1 else t[i:i+m]; i+=m
    return o
U=jax.jit(jax.value_and_grad(lambda t:-mi.potential_fn(tod(t)))); r=np.random.default_rng(1); A=N.pack(d,.5,a[7],a[8]); off=[];ge=0
for i in range(8):
    t=np.concatenate([a[7],a[8],r.normal(0,.5,16),r.normal(-1,.7,3),r.normal(0,.4,2*n),[r.normal(.5,.3)],r.normal(-1,.5,2)]); g=np.zeros(t.size); l=N.lpg(t,*A,g); L,Gj=U(jnp.asarray(t)); off.append(l-float(L)); ge=max(ge,np.max(np.abs(g-np.asarray(Gj))/(1+np.abs(g))))
print('constant offset spread',np.ptp(off),'largest relative gradient error',ge); assert np.ptp(off)<1e-6 and ge<1e-7; print('OK')
