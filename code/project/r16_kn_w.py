# Round 16: the shrunk-box inverse bound in the norm max(||Pi||, w||X||) for w = 1/4 (exact in binary) and w = kappa.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import mr_mat
from r16_shrink import shrink,bounds
out=[]
for (Np,K,xf,r0) in ((32,40,'r13_x_32_40.npy',1e-9),(64,80,'r13_x_64_80.npy',1e-10)):
    M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load(xf)
    A,r,aB,hist=shrink(M,x,r0,it=10)
    X=IA(x-r,x+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX); Id=np.eye(len(x)); aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
    o=dict(grid='%d/%d'%(Np,K),r_final=float(r.max()),w_quarter=bounds(M,A,aB,0.25),w_kappa=bounds(M,A,aB,float(M.k.hi)),unscaled=bounds(M,A,aB,1.0))
    out.append(o); print(json.dumps(o),flush=True)
json.dump(out,open('r16_kn_w.json','w'),indent=1)
