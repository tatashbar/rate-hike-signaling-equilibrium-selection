# Round 13: Krawczyk test for the discretized model M_N at rho=1/2, f=0.1, and the D3 read-off.
import sys,json,time; sys.path.insert(0,'.')
import numpy as np
from r13_ia import IA, _up, _dn
from r13_disc import Disc
from r13_solve import qof
eps=np.finfo(float).eps
def mr_mat(A,B):
    """A float (m,k) times IA B (k,...) -> rigorous IA."""
    Bm=B.mid; Br=_up(_up((B.hi-B.lo)*0.5)+eps*np.abs(Bm))
    C=A@Bm; k=A.shape[1]; aA=np.abs(A)
    # round 14 fix: both float products are inflated by (1+(k+4)eps), which covers their rounding and that of this line
    g=1.0+(k+4)*eps
    err=_up((aA@Br)*g+(k+2)*eps*(aA@np.abs(Bm))*g+1e-300)
    return IA(_dn(C-err),_up(C+err))
def krawczyk(M,x,r):
    t=time.time()
    F0,J0,_=M.F(IA.c(x),box=True); A=np.linalg.inv(J0.mid)
    X=IA(x-r,x+r); FX,JX,kinds=M.F(X,box=True)
    AF=mr_mat(A,F0)                         # A F(xbar)
    AJ=mr_mat(A,JX)                         # A J(X)
    n=len(x); Id=np.eye(n)
    B=IA(_dn(Id-AJ.hi),_up(Id-AJ.lo))       # I - A J(X)
    aB=np.maximum(np.abs(B.lo),np.abs(B.hi))
    Br=_up(aB@r*(1+(n+2)*eps)+1e-300)        # |I - A J| r
    lhs=_up(np.maximum(np.abs(AF.lo),np.abs(AF.hi))+Br)   # |K - xbar| <=
    ok=bool(np.all(lhs<r))
    return ok,lhs,FX,kinds,time.time()-t,float(np.abs(F0.mid).max()),aB
def read_off(M,X):
    n=M.n; Pi=X[:n]; dp=M.dp
    s=(Pi[1:]-Pi[:-1])/dp                    # cell slopes (IA)
    ds=s[1:]-s[:-1]
    Ups=float(_up(np.maximum(np.abs(ds.lo),np.abs(ds.hi)).sum()*(1+n*eps)))
    psis=M.psis
    # D3 (iii): (1+sigma kappa) s_c >= beta rho (Pi(rho(p+1)) - Pi(rho(p-1)))/(2 rho) * ... for p in cell c
    from r13_ia import Dual
    Pd=M.PiD(Pi); worst=np.inf
    for c in range(n-1):
        pint=IA(M.pc[c].lo,M.pc[c+1].hi)
        up_=M.interp(Pd,Dual.const(M.R*(pint+1.0),n)).v; dn_=M.interp(Pd,Dual.const(M.R*(pint-1.0),n)).v
        rhs=M.b*M.R*(up_-dn_)/(M.R*2.0)
        lhs=(1.0+M.sg*M.k)*s[c]
        worst=min(worst,float((lhs-rhs).lo))
    Xs=X[n:]; z=((Xs[1:]-Xs[:-1])+M.sg*(Pi[1:]-Pi[:-1]))/dp     # slopes of X + sigma Pi
    # Phillips identity check X = (Pi - beta Pbar)/kappa  (Proposition PC) at the nodes
    Pbar=(M.Wbar*IA(Pi.lo[None,:],Pi.hi[None,:])).sum(1); pc=Xs-(Pi-M.b*Pbar)/M.k
    return dict(z_min=float(z.lo.min()),PC_dev=float(max(np.abs(pc.lo).max(),np.abs(pc.hi).max())),slope_lo=float(s.lo.min()),slope_hi=float(s.hi.max()),psis=float(psis.mid),
                S_over_psi=float((s.hi.max())/psis.lo),L_over_psi=float((s.lo.min())/psis.hi),
                Ups_over_psi=Ups/float(psis.lo),D3iii_margin=worst)
if __name__=='__main__':
    Np=int(sys.argv[1]); K=int(sys.argv[2]); r0=float(sys.argv[3]) if len(sys.argv)>3 else 1e-9
    M=Disc(q=qof(0.5,0.1),Np=Np,K=K,Na=2*K+1); x=np.load('r13_x_%d_%d.npy'%(Np,K))
    r=np.full(len(x),r0)
    ok,lhs,FX,kinds,secs,res,aB=krawczyk(M,x,r)
    print('Np=%d K=%d r=%.1e: Krawczyk %s  max(lhs/r)=%.3e  ||I-AJ||_inf=%.3e  residual %.1e  (%.0fs)'%(Np,K,r0,'PASS' if ok else 'FAIL',(lhs/r).max(),aB.sum(1).max(),res,secs),flush=True)
    if ok:
        X=IA(x-r,x+r); ro=read_off(M,X); print(json.dumps(ro,indent=1))
        json.dump(dict(Np=Np,K=K,r=r0,ok=ok,ratio=float((lhs/r).max()),normB=float(aB.sum(1).max()),residual=res,**ro,kinds=''.join(c[0] for c in kinds)),open('r13_kraw_%d_%d.json'%(Np,K),'w'),indent=1)
