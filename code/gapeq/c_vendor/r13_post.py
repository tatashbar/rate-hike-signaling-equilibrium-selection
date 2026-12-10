# Round 13 post-processing: re-solve each batch case, re-enclose in the certified box, and read off
# z_min = min slope of X + sigma*Pi (the D3 condition itself) and a sharper D3(iii) margin (cells split in 32).
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA, Dual
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import read_off
from r13_batch import init
def iii_fine(M,X,sub=32):
    n=M.n; Pi=X[:n]; s=(Pi[1:]-Pi[:-1])/M.dp; Pd=M.PiD(Pi); worst=np.inf
    for c in range(n-1):
        a,b=float(M.pc.lo[c]),float(M.pc.hi[c+1])
        t=np.linspace(a,b,sub+1); lo=np.nextafter(t[:-1],-np.inf); hi=np.nextafter(t[1:],np.inf)
        p=IA(lo,hi)
        up_=M.interp(Pd,Dual.const(M.R*(p+1.0),n)).v; dn_=M.interp(Pd,Dual.const(M.R*(p-1.0),n)).v
        rhs=M.b*(up_-dn_)*0.5; lhs=(1.0+M.sg*M.k)*s[c]
        worst=min(worst,float((lhs-rhs).lo.min()))
    return worst
def one(rho,f,r0,Np=32,K=40):
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=init(rho,f,Np,float(rr/(1-rr)))
    for i in range(10):
        Fv,J,k=M.F(IA.c(x)); r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    Bx=IA(x-r0,x+r0); ro=read_off(M,Bx)
    Jm=J.mid; n=len(x); inv=np.linalg.inv(-Jm)   # F = T - I, so -J = I - DT
    return dict(rho=rho,f=f,z_min=ro['z_min'],PC_dev=ro['PC_dev'],iii_fine=iii_fine(M,Bx),inv_norm=float(np.abs(inv).sum(1).max()),
                Pi1=float(np.interp(1.0,np.linspace(-float(rr/(1-rr)),float(rr/(1-rr)),Np),x[:Np])))
if __name__=='__main__':
    rho=float(sys.argv[1]); B=json.load(open('r13_batch_%s.json'%rho)); out=[]
    for d in B:
        if d.get('ok'): o=one(rho,d['f'],d['r']); print(json.dumps(o),flush=True); out.append(o)
    json.dump(out,open('r13_post_%s.json'%rho,'w'),indent=1)
