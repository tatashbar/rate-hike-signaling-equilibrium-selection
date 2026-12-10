# Own check of point C: q_M versus q* (paper's beta, kappa, sigma), using the paper's closed forms.
import sys; sys.path.insert(0,'../papers/signaling-hikes-paper/code')
from closed_forms import qM, qstar, rhobar
from mpmath import mpf, mp
import numpy as np
for s,rho,a in [('0.1','0.9','0.1'),('0.05','0.9','1')]:
    D,q=qM(mpf(s),mpf(rho),mpf(a)); print('s=%s rho=%s a=%s: q_M=%.4f q*=%.4f'%(s,rho,a,float(q),float(qstar(mpf(s),mpf(rho)))))
for s in [0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.8,0.95]:
    bad=0; tot=0; worst=None
    for rho in np.linspace(0.02,0.99,98):
        for a in np.exp(np.linspace(np.log(0.01),np.log(100),41)):
            _,q=qM(mpf(s),mpf(rho),mpf(a)); qs=qstar(mpf(s),mpf(rho))
            if q==mp.inf or qs>=1: continue
            tot+=1
            if q>=qs: bad+=1; worst=worst or (round(rho,2),round(a,3),float(q),float(qs))
    print('s=%.2f: %d of %d grid points (rho in [0.02,0.99], a in [0.01,100], q*<1, q_M finite) have q_M>=q*  %s'%(s,bad,tot,worst or ''))
