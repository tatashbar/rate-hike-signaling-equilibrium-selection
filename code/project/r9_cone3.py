# Proposition I with the PROVED lambda range (a/(1+a),1)=(1/2,1) at a=1: for which f does D3 follow, given only |T2|<=eps?
from fractions import Fraction as Fr
import sys; sys.path.insert(0,'.')
from r9_cone2 import cone,b,k
from r2_qcurve import qstar
from r3_qM import qM
for rho in (0.5,0.7,0.9):
    rr=Fr(str(rho)); qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]; psis=k/(b*rr)
    for eps in (Fr(0),Fr(1,10**4),Fr(1,10**3),Fr(5,10**3)):
        best=None
        for i in range(0,101):
            f=i/100; q=Fr(qm+f*(qs-qm)).limit_denominator(10**9)
            res=cone(rr,q,Fr(1,2),Fr(1),eps,eps)
            if res is None: break
            S,L,z=res
            if S<psis and L>-psis and z>=0: best=(f,float(q),float(S/psis),float(z))
            else: break
        print(rho,'eps=',float(eps),'D3 for f in [0,%s]'%(best[0] if best else None), best)
