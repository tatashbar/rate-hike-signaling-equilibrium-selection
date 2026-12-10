# Round 15: rigorous bound on ||(I - DT_N)^{-1}|| on the Krawczyk box, in two norms:
#   unscaled  max(||Pi||,||X||)  and  kappa-scaled  max(||Pi||, kappa||X||)   (S = diag(1,kappa)).
# ||J^{-1}|| <= ||A|| / (1 - ||I - A J(X)||), all norms taken after conjugation by S.
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import mr_mat
eps=np.finfo(float).eps
def kn(M,x,r0):
    n=M.n; N=len(x); r=np.full(N,r0)
    F0,J0,_=M.F(IA.c(x),box=True); A=np.linalg.inv(J0.mid)
    X=IA(x-r,x+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX)
    Id=np.eye(N); aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
    out={}
    for name,kap in (('unscaled',1.0),('scaled',float(M.k.hi) if hasattr(M.k,'hi') else 0.1)):
        s=np.ones(N); s[n:]=kap          # S = diag(s); conj: S M S^{-1} -> M_ij s_i / s_j
        si=np.ones(N); si[n:]=1.0/kap
        # rigorous: inflate each product by a few ulps; kap=0.1 is not exact in binary, so use outward factors
        fac=np.outer(s,si); facu=_up(fac*(1+4*eps)); 
        nB=float(_up((_up(aB*facu)).sum(1).max()*(1+(N+2)*eps)))
        nA=float(_up((_up(np.abs(A)*facu)).sum(1).max()*(1+(N+2)*eps)))
        out[name]=dict(normA=nA,normIminusAJ=nB,bound=float(_up(nA/_dn(1.0-nB))) if nB<1 else None,float_estimate=float(np.abs(np.linalg.inv(J0.mid)*fac).sum(1).max()))
    return out
if __name__=='__main__':
    res=[]
    for (rho,f,Np,K,xf) in [(0.5,0.1,32,40,'r13_x_32_40.npy'),(0.5,0.1,64,80,'r13_x_64_80.npy')]+[(rr,ff,32,40,'r14_x_%s_%s.npy'%(rr,ff)) for rr in (0.5,0.7,0.9) for ff in (0.1,0.4,0.7,0.95)]:
        R=Fr(str(rho)); M=Disc(rho=R,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xf)
        r0=1e-9 if Np==32 else 1e-10
        if xf.startswith('r14_'): r0=[d['r'] for d in json.load(open('r14_recert_%s.json'%rho)) if d['f']==f][0]   # same radius as the round-14 certificate
        o=dict(rho=rho,f=f,grid='%d/%d'%(Np,K),r=r0,**kn(M,x,r0)); res.append(o); print(json.dumps(o),flush=True)
    json.dump(res,open('r15_kn.json','w'),indent=1)
