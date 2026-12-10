# Part E probe: persistent, never-published demand info; linear Markov eqs with Kalman beliefs.
# E-stability of each linear eq via the map T(b) = implied belief slope given perceived slope b.
import numpy as np
from scipy.optimize import brentq
import importlib.util, sys, os
_PD=os.path.join(os.path.dirname(os.path.abspath(__file__)),'probe_dynamic.py')
spec=importlib.util.spec_from_file_location("pd",_PD)
src=open(_PD).read().split("for rho in")[0]
ns={}; exec(src,ns); resid=ns['resid']
for rho in [0.0,0.5,0.9,0.99]:
    for sn in [0.3,1.0,3.0]:
        T=lambda b: resid(b,rho=rho,sn=sn)[0]+b
        bs=np.linspace(0.01,40,4000); r=[T(b)-b for b in bs]
        roots=[brentq(lambda x:T(x)-x,bs[i],bs[i+1]) for i in range(len(bs)-1) if r[i]*r[i+1]<0]
        out=[]
        for b in roots:
            h=1e-6*max(1,b); d=(T(b+h)-T(b-h))/(2*h)
            out.append(f"b={b:.4f} ({'conv' if b<1 else 'backfire'}) T'={d:.3f} {'E-stable' if d<1 else 'E-unstable'}")
        print(f"rho={rho} sn={sn}: "+" | ".join(out))
