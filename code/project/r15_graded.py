# Round 15: M_N with graded anchored steps (power ga). Solve, Krawczyk-certify, and compute the
# continuous-map defect (Theorem F machinery, r14_enc.py) at the new point.
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk, read_off
from r13_batch import init
from r14_enc import Enc, summary
def one(rho,f,ga,Np=32,K=40,S=1000):
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1,ga=ga); x=init(rho,f,Np,float(rr/(1-rr)))
    for i in range(12):
        Fv,J,k=M.F(IA.c(x)); r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    np.save('r15_x_%s_%s_g%d.npy'%(rho,f,ga),x)
    out=dict(rho=rho,f=f,ga=ga,Np=Np,K=K,newton_res=float(abs(r).max()))
    for r0 in (1e-9,1e-10,1e-11):
        ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,np.full(len(x),r0))
        out.update(r=r0,ok=ok,ratio=float((lhs/r0).max()))
        if ok: out.update(read_off(M,IA(x-r0,x+r0))); break
    R=Enc(Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1),x).run(S,2); out.update(summary(R))
    print(json.dumps(out),flush=True); return out
if __name__=='__main__':
    rho=float(sys.argv[1]); ga=int(sys.argv[2]); fs=[float(v) for v in sys.argv[3].split(',')]
    res=[one(rho,f,ga) for f in fs]; json.dump(res,open('r15_graded_%s_g%d.json'%(rho,ga),'w'),indent=1)
