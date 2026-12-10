# Float Newton iteration toward the fixed point of the semi-discrete map T~ (f = 1.08, rho = 1/2, 31 priors),
# from the certified M_N point, with A = (mid DT~(x0) - I)^-1 (var_enc, S = 2000) and Richardson-extrapolated
# midpoints of the rigorous enclosure of T~(x) - x (par_enc at S and 2S).  The centre only needs to be accurate;
# rigour comes from the final Krawczyk test.
import sys,json,time,numpy as np
sys.path.insert(0,'../project'); sys.path.insert(0,'.')
from fractions import Fraction as Fr
from r13_solve import qof
from node_disc import NodeDisc
import par_enc
import os; F=float(os.environ.get('F','1.08')); RHO=float(os.environ.get('RHO','0.5'))
M=NodeDisc(rho=Fr(RHO).limit_denominator(100),q=qof(RHO,F),Np=31,K=321,Na=643); A=np.load('kc2_A_%g_%g.npy'%(RHO,F))
S=int(sys.argv[1]); its=int(sys.argv[2])
def mid(x,S):
    R=par_enc.run(M,x,S,3,1); v=lambda a: 0.5*(a.lo+a.hi)
    return np.concatenate([v(R['dP']),v(R['dX'])])
x=np.load(os.environ.get('X0','nodeN_x_%g_%g_31_321.npy'%(RHO,F)))
for it in range(its):
    t=time.time(); m1=mid(x,S); m2=mid(x,2*S); d=2*m2-m1
    step=A@d; print(it,'|mid d| S,2S,extrap',np.abs(m1).max(),np.abs(m2).max(),np.abs(d).max(),'|A d|',np.abs(step).max(),'richardson gap',np.abs(m2-m1).max(),round(time.time()-t),'s',flush=True)
    x=x-step; np.save('kc2_x%d_%g_%g.npy'%(it+1,RHO,F),x)
