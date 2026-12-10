# Round 14: rerun every round-13 Krawczyk certificate with the two rounding fixes (mr_mat, g_lambda asserts).
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk
from r13_batch import init
def cert(M,x,r0):
    ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,np.full(len(x),r0))
    return dict(ok=ok,ratio=float((lhs/r0).max()),normB=float(aB.sum(1).max()))
out=[]
which=sys.argv[1]
if which=='grids':
    for Np,K,r0 in ((32,40,1e-9),(32,80,1e-9),(48,60,1e-10),(64,40,1e-10),(64,80,1e-10)):
        M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load('r13_x_%d_%d.npy'%(Np,K))
        o=dict(grid='%d/%d'%(Np,K),r=r0,**cert(M,x,r0)); out.append(o); print(o,flush=True)
else:
    rho=float(which)
    for d in json.load(open('r13_batch_%s.json'%rho)):
        rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,d['f']),Np=32,K=40,Na=81); x=init(rho,d['f'],32,float(rr/(1-rr)))
        for i in range(10):
            Fv,J,k=M.F(IA.c(x)); r=Fv.mid
            if abs(r).max()<1e-14: break
            x=x-np.linalg.solve(J.mid,r)
        np.save('r14_x_%s_%s.npy'%(rho,d['f']),x)
        o=dict(rho=rho,f=d['f'],r=d['r'],**cert(M,x,d['r'])); out.append(o); print(o,flush=True)
json.dump(out,open('r14_recert_%s.json'%which,'w'),indent=1)
