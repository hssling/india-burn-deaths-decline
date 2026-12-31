"""Check the fast negative binomial formula against scipy."""
import sys,importlib,numpy as np; from scipy.stats import nbinom; from scipy.special import gammaln
sys.path.insert(0,'src'); M=importlib.import_module('08_model')
r=np.random.default_rng(0); y=np.r_[0,1,2,r.integers(0,3000,400)].astype(float); eta=r.normal(4,2,y.size); k=np.exp(r.uniform(-1,9.2,y.size))
d=np.asarray(M.nb_lp(y,eta,k))-gammaln(y+1)-nbinom.logpmf(y,k,k/(k+np.exp(eta))); print('largest difference',abs(d).max()); assert abs(d).max()<1e-6
