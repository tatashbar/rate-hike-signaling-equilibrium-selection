import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r12_Tstar_iv import qstar,qM
def qof(rho,f):
    qs=qstar(0.5,0.99,0.1,1.0,rho); qm=qM(0.5,0.99,0.1,1.0,rho,1.0)[0]; return Fr(qm+f*(qs-qm)).limit_denominator(10**9)
def init(Np):
    g=json.load(open('r6_gap_results.json')); d=[x for x in g if x['a']==1.0 and x['rho']==0.5 and abs(x['frac']-0.1)<1e-9][0]
    pg=np.linspace(-1,1,Np); return np.concatenate([np.interp(pg,d['pg'],d['Pi']),np.interp(pg,d['pg'],d['X'])])
def newton(M,x,it=8):
    for i in range(it):
        t=time.time(); Fv,J,k=M.F(IA.c(x)); r=Fv.mid; print(' newton',i,'|F|=%.2e'%abs(r).max(),'%.1fs'%(time.time()-t),flush=True)
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    return x,k
if __name__=='__main__':
    Np=int(sys.argv[1]) if len(sys.argv)>1 else 32; K=int(sys.argv[2]) if len(sys.argv)>2 else 60; Na=2*K+1
    q=qof(0.5,0.1); M=Disc(q=q,Np=Np,K=K,Na=Na)
    x,k=newton(M,init(Np))
    np.save('r13_x_%d_%d.npy'%(Np,K),x); print('kinds',''.join(c[0] for c in k))
