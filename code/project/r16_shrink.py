# Round 16: shrink the certified box by Krawczyk iteration, then re-bound the inverse.
# If x* in X then x* in K(X) cap X, and K(X) subset xbar +- lhs(X). Iterate with the vector radius r_{k+1} = min(r_k, lhs(X_k)).
import sys,json; sys.path.insert(0,'.')
import numpy as np
from fractions import Fraction as Fr
from r13_ia import IA,_up,_dn
from r13_disc import Disc
from r13_solve import qof
from r13_krawczyk import mr_mat
eps=np.finfo(float).eps
def shrink(M,x,r0,it=8):
    N=len(x); r=np.full(N,r0)
    F0,J0,_=M.F(IA.c(x),box=True); A=np.linalg.inv(J0.mid); AF=mr_mat(A,F0)
    aAF=np.maximum(np.abs(AF.lo),np.abs(AF.hi)); hist=[]
    for k in range(it):
        X=IA(x-r,x+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX); Id=np.eye(N)
        aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
        lhs=_up(aAF+_up(aB@r*(1+(N+2)*eps)+1e-300))
        hist.append((float(r.max()),float(aB.sum(1).max())))
        r=np.minimum(r,lhs)
    return A,r,aB,hist
def bounds(M,A,aB,kap):
    N=A.shape[0]; n=M.n; s=np.ones(N); s[n:]=kap; fac=np.outer(s,1.0/s); facu=_up(fac*(1+4*eps))
    nB=float(_up((_up(aB*facu)).sum(1).max()*(1+(N+2)*eps))); nA=float(_up((_up(np.abs(A)*facu)).sum(1).max()*(1+(N+2)*eps)))
    return dict(normA=nA,normIminusAJ=nB,bound=float(_up(nA/_dn(1.0-nB))) if nB<1 else None)
if __name__=='__main__':
    pts=[(0.5,0.1,32,40,'r13_x_32_40.npy',1e-9),(0.5,0.1,64,80,'r13_x_64_80.npy',1e-10)]
    for rr in (0.5,0.7,0.9):
        for d in json.load(open('r14_recert_%s.json'%rr)): pts.append((rr,d['f'],32,40,'r14_x_%s_%s.npy'%(rr,d['f']),d['r']))
    out=[]
    for (rho,f,Np,K,xf,r0) in pts:
        R=Fr(str(rho)); M=Disc(rho=R,q=qof(rho,f),Np=Np,K=K,Na=2*K+1); x=np.load(xf)
        A,r,aB,hist=shrink(M,x,r0)
        # final: J on the final box
        X=IA(x-r,x+r); _,JX,_=M.F(X,box=True); AJ=mr_mat(A,JX); Id=np.eye(len(x)); aB=np.maximum(np.abs(_dn(Id-AJ.hi)),np.abs(_up(Id-AJ.lo)))
        o=dict(rho=rho,f=f,grid='%d/%d'%(Np,K),r_cert=r0,r_final=float(r.max()),hist=hist,unscaled=bounds(M,A,aB,1.0),scaled=bounds(M,A,aB,float(M.k.hi)))
        out.append(o); print(json.dumps(o),flush=True)
    json.dump(out,open('r16_shrink.json','w'),indent=1)
