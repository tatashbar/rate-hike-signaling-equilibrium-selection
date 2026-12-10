"""Float continuation of the odd branch of M_N (32/40, a=1) in rho at fixed f, then in f at fixed rho; counts frozen
at the converged centre, then symmetrised; reports the leading odd and even eigenvalues of DT_N.
Usage: python3 -I brho.py rho_path f_path   e.g.  "0.7,0.72,...,0.8" "0.95"  (the last rho is held for the f path)"""
import sys,os,json,time
PROJ=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),'..','project'); sys.path.insert(0,PROJ)   # code/project
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA
from r13_disc import Disc
from r13_solve import qof
HERE=os.path.dirname(os.path.abspath(__file__))
n=32; N=64; perm=np.concatenate([np.arange(n)[::-1],n+np.arange(n)[::-1]]); R=lambda v:-v[perm]
h=n//2; Qo=np.zeros((N,2*h)); Qe=np.zeros((N,2*h))
for b in (0,1):
    for i in range(h): Qo[b*n+i,b*h+i]=1; Qo[b*n+n-1-i,b*h+i]=-1; Qe[b*n+i,b*h+i]=1; Qe[b*n+n-1-i,b*h+i]=1
def mk(rho,f,x0):
    rr=Fr(str(rho)); M=Disc(rho=rr,q=qof(rho,f),Np=32,K=40,Na=81); M.segs={}; M.F(IA.c(x0)); return M
def solve(rho,f,x,it=15):
    M=mk(rho,f,x)
    for i in range(it):
        try: Fv,J,k=M.F(IA.c(x))
        except (AttributeError,ValueError,IndexError,TypeError): M=mk(rho,f,x); Fv,J,k=M.F(IA.c(x))
        r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    return M,x,float(abs(r).max()),J.mid
def blocks(Jm):
    DT=Jm+np.eye(N); eo=np.linalg.eigvals(0.5*Qo.T@DT@Qo); ee=np.linalg.eigvals(0.5*Qe.T@DT@Qe)
    return float(np.abs(eo).max()),sorted(ee,key=lambda z:-abs(z))[0]
def step(rho,f,x):
    t=time.time(); M,x,res,_=solve(rho,f,x); M,x,res,_=solve(rho,f,x); x=0.5*(x+R(x)); M,x,res,Jm=solve(rho,f,x)
    ro,le=blocks(Jm); rec=dict(rho=rho,f=f,q=float(qof(rho,f)),res=res,odd=ro,even=[float(le.real),float(le.imag)],secs=time.time()-t)
    print(json.dumps(rec),flush=True); np.save(os.path.join(HERE,'x_%s_%.4f.npy'%(rho,f)),x); return x
if __name__=='__main__':
    rhos=[float(v) for v in sys.argv[1].split(',')]; fs=[float(v) for v in sys.argv[2].split(',')]
    x=np.load(os.environ.get('X0',os.path.join(PROJ,'r14_x_%s_%s.npy')%(rhos[0],fs[0])))
    for rho in rhos: x=step(rho,fs[0],x)
    for f in fs[1:]: x=step(rhos[-1],f,x)
