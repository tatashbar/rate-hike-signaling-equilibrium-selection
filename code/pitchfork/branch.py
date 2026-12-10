"""Float continuation of the odd branch of M_N (32/40, rho=1/2, a=1) in f, counts frozen at the converged centre
(the paper's definition), and the leading even/odd eigenvalues of DT_N. Saves x for every f."""
import sys,os,json,time
PROJ=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','project'); sys.path.insert(0,PROJ)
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
def mk(f,x0):
    M=Disc(rho=Fr(1,2),q=qof(0.5,f),Np=32,K=40,Na=81); M.segs={}; M.F(IA.c(x0)); return M
def solve(f,x,freeze_at=None,it=12):
    M=mk(f,x if freeze_at is None else freeze_at)
    for i in range(it):
        try: Fv,J,k=M.F(IA.c(x))
        except (AttributeError,ValueError,IndexError):
            M=mk(f,x); Fv,J,k=M.F(IA.c(x))
        r=Fv.mid
        if abs(r).max()<1e-14: break
        x=x-np.linalg.solve(J.mid,r)
    return M,x,float(abs(r).max()),J.mid
def blocks(Jm):
    DT=Jm+np.eye(N); Ao=0.5*Qo.T@DT@Qo; Ae=0.5*Qe.T@DT@Qe
    eo=np.linalg.eigvals(Ao); ee=np.linalg.eigvals(Ae)
    return float(np.abs(eo).max()),sorted(ee,key=lambda z:-abs(z))[0]
if __name__=='__main__':
    fs=[float(v) for v in sys.argv[1:]] if len(sys.argv)>1 else [round(0.40+0.01*i,3) for i in range(31)]
    x=np.load(os.environ.get('X0',PROJ+'/r14_x_0.5_0.4.npy')); out=[]
    for f in fs:
        t=time.time()
        M,x,res,_=solve(f,x)            # counts frozen at previous solution
        M,x,res,Jm=solve(f,x,freeze_at=x)   # re-freeze at the converged centre, re-solve
        x=0.5*(x+R(x))                   # symmetrise (removes rounding asymmetry)
        M,x,res,Jm=solve(f,x,freeze_at=x)
        ro,le=blocks(Jm)
        rec=dict(f=f,res=res,odd=ro,even=[float(le.real),float(le.imag)],odd_dev=float(abs(x-R(x)).max()),Pi0=float(0.5*(x[15]+x[16])),secs=time.time()-t)
        print(json.dumps(rec),flush=True); out.append(rec); np.save(os.path.join(HERE,'xodd_%.4f.npy'%f),x)
    json.dump(out,open(os.path.join(HERE,'branch_%s.json'%('_'.join(sys.argv[1:3]) if len(sys.argv)>1 else 'scan')),'w'),indent=1)
