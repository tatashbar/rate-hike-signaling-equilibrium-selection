# Round 13: discrete certificates (Krawczyk) across the gap: rho in {0.5,0.7,0.9}, f in {0.1,0.4,0.7,0.95}; Np=32, K=40.
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import krawczyk, read_off
def init(rho,f,Np,Pb):
    g=json.load(open('r6_gap_results.json')); d=[x for x in g if x['a']==1.0 and abs(x['rho']-rho)<1e-9 and abs(x['frac']-f)<1e-9][0]
    pg=np.linspace(-Pb,Pb,Np); return np.concatenate([np.interp(pg,d['pg'],d['Pi']),np.interp(pg,d['pg'],d['X'])])
def one(rho,f,Np=32,K=40):
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); Pb=float(rr/(1-rr))
    x=init(rho,f,Np,Pb)
    for i in range(10):
        Fv,J,k=M.F(IA.c(x)); r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    out=dict(rho=rho,f=f,Np=Np,K=K,newton_res=float(abs(r).max()))
    for r0 in (1e-9,1e-10,1e-11):
        try:
            ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,np.full(len(x),r0))
        except Exception as e:
            out.update(error=str(e)); ok=False; break
        out.update(r=r0,ok=ok,ratio=float((lhs/r0).max()),normB=float(aB.sum(1).max()),kinds=''.join(c[0] for c in kinds))
        if ok:
            out.update(read_off(M,IA(x-r0,x+r0))); break
    print(json.dumps(out),flush=True); return out
if __name__=='__main__':
    rho=float(sys.argv[1]); res=[one(rho,f) for f in (0.1,0.4,0.7,0.95)]
    json.dump(res,open('r13_batch_%s.json'%rho,'w'),indent=1)
