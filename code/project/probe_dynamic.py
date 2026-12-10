# Probe: persistent, never-revealed demand info. Linear Markov eq in deviations from public prior.
# stage: kap^2 (b-1)^2 y^2 + lam (d - y + nu)^2 + beta v rho^2 (d - b y)^2 ; y=r-p, d=theta-p
import numpy as np
from scipy.optimize import brentq
def resid(b, kap=0.3, lam=0.5, beta=0.99, rho=0.9, se=1.0, sn=1.0):
    # given b, iterate v and P to fixed point, return b_implied - b
    v, P = 1.0, 1.0
    for _ in range(4000):
        D = kap**2*(b-1)**2 + lam + beta*v*rho**2*b**2
        ct = (lam + beta*v*rho**2*b)/D; cn = lam/D
        var_y = ct**2*P + cn**2*sn**2
        Ppost = P - (ct*P)**2/var_y
        Pn = rho**2*Ppost + se**2
        # value coefficient on d^2: loss at optimum, y=ct d + cn nu
        # L = kap^2(b-1)^2 y^2 + lam(d-y+nu)^2 + beta v rho^2 (d-b y)^2 ; coefficient on d^2:
        vn = kap**2*(b-1)**2*ct**2 + lam*(1-ct)**2 + beta*v*rho**2*(1-b*ct)**2
        if abs(vn-v)<1e-13 and abs(Pn-P)<1e-13: break
        v, P = 0.5*v+0.5*vn, Pn
    return ct*P/var_y - b, ct, cn, P, v
for rho in [0.0,0.5,0.9,0.99]:
    for sn in [0.3,1.0,3.0]:
        bs=np.linspace(0.01,30,6000); r=[resid(b,rho=rho,sn=sn)[0] for b in bs]
        roots=[brentq(lambda x: resid(x,rho=rho,sn=sn)[0],bs[i],bs[i+1]) for i in range(len(bs)-1) if r[i]*r[i+1]<0]
        print(f"rho={rho} sn={sn} roots b={['%.4f'%x for x in roots]}")
