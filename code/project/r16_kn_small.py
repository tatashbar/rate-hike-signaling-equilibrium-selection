# Round 16: the inverse bound on smaller Krawczyk boxes. The widening of J(X) in r15_kn.py was linear in r
# (rows of X near p = 0, where the zero point m0 is near 0), not a kink hull. So shrink r, re-certify, re-bound.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk
from r15_kn import kn
res=[]
pts=[(0.5,0.1,32,40,'r13_x_32_40.npy'),(0.5,0.1,64,80,'r13_x_64_80.npy')]+[(rr,ff,32,40,'r14_x_%s_%s.npy'%(rr,ff)) for rr in (0.5,0.7,0.9) for ff in (0.1,0.4,0.7,0.95)]
for (rho,f,Np,K,xf) in pts:
    R=Fr(str(rho)); M=Disc(rho=R,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xf)
    for r0 in (1e-12,1e-13):
        ok,lhs,FX,kinds,secs,resid,aB=krawczyk(M,x,np.full(len(x),r0))
        if not ok: continue
        o=dict(rho=rho,f=f,grid='%d/%d'%(Np,K),r=r0,kraw_ratio=float((lhs/r0).max()),**kn(M,x,r0)); break
    else: o=dict(rho=rho,f=f,grid='%d/%d'%(Np,K),r=None,fail=True)
    res.append(o); print(json.dumps(o),flush=True)
json.dump(res,open('r16_kn_small.json','w'),indent=1)
