# Round 17: certify the 64/160 point (the operator on which bound_assist2 measures eps), shrink the box (Lemma K'),
# and bound ||(I-DT_N)^{-1}|| in the norms w = 1/4, kappa, 1.
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk,mr_mat
from r16_shrink import shrink,bounds
Np,K=int(sys.argv[1]),int(sys.argv[2]); xf=sys.argv[3]; r0=float(sys.argv[4])
t=time.time(); M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load(xf)
for i in range(6):   # polish the float centre with the discrete Newton step (the stored centre is re-solved here)
    Fv,J,_=M.F(IA.c(x)); r=Fv.mid
    if abs(r).max()<1e-15: break
    x=x-np.linalg.solve(J.mid,r)
np.save('r17_x_%d_%d.npy'%(Np,K),x)
ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,np.full(len(x),r0))
o=dict(grid='%d/%d'%(Np,K),r0=r0,kraw_ok=ok,kraw_ratio=float((lhs/r0).max()),residual=res)
print(json.dumps(o),flush=True)
if ok:
    A,r,aB,hist=shrink(M,x,r0,it=10)
    X=IA(x-r,x+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX); Id=np.eye(len(x)); aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
    o.update(r_final=float(r.max()),w_quarter=bounds(M,A,aB,0.25),w_kappa=bounds(M,A,aB,float(M.k.hi)),unscaled=bounds(M,A,aB,1.0),secs=time.time()-t)
print(json.dumps(o),flush=True)
json.dump(o,open('r17_kn_%d_%d.json'%(Np,K),'w'),indent=1)
