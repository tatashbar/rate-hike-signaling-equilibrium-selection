"""Rigorous: every matrix A in an interval matrix [A] has a real eigenvalue in (la, lb), via a sign change of
det(lambda I - A).  For lambda in {la, lb}: B = lambda I - A = Bm + Delta, |Delta| <= Br.  If rho(|Bm^{-1}| Br) < 1
then det(I + Bm^{-1}Delta) > 0 for every such Delta (the set is connected, contains Delta = 0 and has no singular
member), so sign det B = sign det Bm, which is read off rigorously by interval Gaussian elimination on Bm."""
import numpy as np, sys, os
PROJ=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,PROJ)   # this folder (code/project)
from r13_ia import IA,_up,_dn
eps=np.finfo(float).eps
def up_mm(P,Q):   # nonnegative float matrices, product rounded up
    k=P.shape[1]; return _up(P@Q*(1+(k+2)*eps)+1e-300)
def sign_det_point(Bm):
    """interval Gaussian elimination with partial pivoting on a float matrix; returns +1/-1, or 0 if undecided"""
    m=Bm.shape[0]; lo=Bm.copy(); hi=Bm.copy(); sgn=1
    for k in range(m):
        mid=0.5*(lo[k:,k]+hi[k:,k]); p=k+int(np.argmax(np.abs(mid)))
        if p!=k: lo[[k,p]]=lo[[p,k]]; hi[[k,p]]=hi[[p,k]]; sgn=-sgn
        piv=IA(lo[k,k],hi[k,k])
        if piv.lo<=0<=piv.hi: return 0
        if piv.hi<0: sgn=-sgn
        if k==m-1: break
        col=IA(lo[k+1:,k],hi[k+1:,k]); fac=col/piv
        rowk=IA(lo[k,k+1:][None,:],hi[k,k+1:][None,:])
        sub=IA(fac.lo[:,None],fac.hi[:,None])*rowk
        new=IA(lo[k+1:,k+1:],hi[k+1:,k+1:])-sub
        lo[k+1:,k+1:]=new.lo; hi[k+1:,k+1:]=new.hi
    return sgn
def det_sign_family(Alo,Ahi,lam):
    """sign of det(lam I - A), the same for every A in [Alo,Ahi], or 0 if not certified; also returns the margin"""
    m=Alo.shape[0]; I=np.eye(m)
    Blo=_dn(lam*I-Ahi); Bhi=_up(lam*I-Alo)                        # lam I - A, outward (lam exact float)
    Bm=0.5*Blo+0.5*Bhi; Br=_up(np.maximum(Bhi-Bm,Bm-Blo)*(1+2*eps))
    Y=np.linalg.inv(Bm)
    # E = I - Bm Y, rigorous bound on |E|
    C=Bm@Y; Er=_up(np.abs(I-C)+(m+2)*eps*(np.abs(Bm)@np.abs(Y))*(1+(m+4)*eps)+1e-300)
    nE=float(_up(Er.sum(1).max()*(1+m*eps)))
    if nE>=1: return 0,None
    # Bm^{-1} = Y (I-E)^{-1}; entrywise |Bm^{-1}| <= |Y| + |Y| (sum_{k>=1}|E|^k) <= |Y| + (nE/(1-nE)) * rowsums(|Y|) 1^T
    aY=np.abs(Y); c=float(_up(nE/(1-nE)*(1+4*eps)))
    Binv_abs=_up(aY+c*np.outer(aY.sum(1)*(1+m*eps),np.ones(m)))
    Mabs=up_mm(Binv_abs,Br)
    # rho(Mabs) <= max_i (Mabs u)_i / u_i for any u > 0 (Collatz-Wielandt); u = float Perron vector, floored
    ev,V=np.linalg.eig(Mabs); u=np.abs(V[:,np.argmax(np.abs(ev))].real); u=np.maximum(u,1e-3*u.max())
    for _ in range(50): u=np.maximum(Mabs@u,1e-12*u.max()); u/=u.max()
    u=np.maximum(u,1e-6)
    cw=float(_up((up_mm(Mabs,u[:,None])[:,0]/u).max()*(1+4*eps)))
    if cw>=1: return 0,cw
    s=sign_det_point(Bm)
    return s,cw
def real_eig_above(Alo,Ahi,la,lb):
    sa,ca=det_sign_family(Alo,Ahi,la); sb,cb=det_sign_family(Alo,Ahi,lb)
    return dict(la=la,lb=lb,sign_a=sa,sign_b=sb,cw_a=ca,cw_b=cb,ok=bool(sa!=0 and sb!=0 and sa!=sb))
if __name__=='__main__':
    Alo=np.load(sys.argv[1]); Ahi=np.load(sys.argv[2]); Am=(Alo+Ahi)/2
    ev=np.linalg.eigvals(Am); lt=float(ev[np.argmax(np.abs(ev))].real); print('lt',lt)
    for la in (1+0.5*(lt-1),1+0.2*(lt-1),1+0.05*(lt-1)):
        print(real_eig_above(Alo,Ahi,la,lt+0.5))
